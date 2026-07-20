"""
ncnn inference engine — async, multi-stream worker pool for production.

Built for MANY concurrent camera streams on a weak CPU (Cortex-A7/A53 @ 1 GHz).
One ncnn.Net is shared by a pool of worker threads (create_extractor() is
thread-safe for read-only inference), and a fair scheduler feeds them.

KEY DESIGN POINTS
- Model: ncnn INT8 (.param/.bin) with raw detector heads (cls, reg, obj).
- Decoding + NMS handled here (FCOS-style, per-class greedy NMS).
- Async API: `submit(frame, stream_id, callback)` returns immediately with a
  Future; the callback (if given) fires on a worker thread when done.
- Fair, latest-frame-wins scheduling: each stream keeps at most ONE pending
  frame. A newer frame from the same camera drops the stale one, and streams are
  served round-robin so a fast camera can't starve a slow one. This is exactly
  what you want for live video — never build a stale backlog.
- Blocking API preserved: `infer(frame)` and the legacy `_frcnn_infer(frame)`
  block for the result and are safe to call concurrently from per-stream threads.
- ARMv7 (Cortex-A7) friendly ncnn options: no fp16, no Winograd; sgemm on for
  the 1x1 pointwise convs that now dominate the depthwise-separable model.

Class names and input settings load from classes.json (written by export_pnnx.py)
next to the .param file. Model paths / thresholds override via env vars.
"""
import os
import json
import itertools
import threading
from collections import deque
from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np

try:
    import ncnn
except ImportError as _e:
    raise ImportError(
        "ncnn python bindings are required: pip install ncnn"
    ) from _e


# ---------------------------------------------------------------------------
# Defaults (env-overridable for Docker / systemd deployments)
# ---------------------------------------------------------------------------
NCNN_PARAM_PATH = os.environ.get('NCNN_PARAM_PATH', './runs/export/detector_int8.param')
NCNN_BIN_PATH = os.environ.get('NCNN_BIN_PATH', './runs/export/detector_int8.bin')

NCNN_INPUT_SIZE = int(os.environ.get('NCNN_INPUT_SIZE', '320'))
NCNN_INPUT_CHANNELS = int(os.environ.get('NCNN_INPUT_CHANNELS', '3'))
NCNN_STRIDE = int(os.environ.get('NCNN_STRIDE', '16'))

NCNN_CONF_THRESHOLD = float(os.environ.get('NCNN_CONF_THRESHOLD', '0.30'))
NCNN_NMS_IOU = float(os.environ.get('NCNN_NMS_IOU', '0.5'))
NCNN_MAX_DET = int(os.environ.get('NCNN_MAX_DET', '100'))

# Worker threads = CPU cores by default. Each worker runs ONE single-threaded
# ncnn inference, so N workers process N streams in parallel — the right split
# for multi-camera throughput (vs. one multi-threaded inference at a time).
NCNN_WORKERS = int(os.environ.get('NCNN_WORKERS', str(max(1, os.cpu_count() or 1))))
# Threads *inside* each inference. Keep at 1 for multi-stream; raise only if you
# run a single stream and want lower per-frame latency.
NCNN_INFER_THREADS = int(os.environ.get('NCNN_INFER_THREADS', '1'))

# Backwards-compat: some callers imported these names directly.
_MODEL_CLASS_NAMES: dict = {}
_COCO_NAMES = _MODEL_CLASS_NAMES


# ---------------------------------------------------------------------------
# Fair, latest-frame-wins scheduler
# ---------------------------------------------------------------------------
class _Job:
    __slots__ = ('frame', 'stream_id', 'future', 'callback')

    def __init__(self, frame, stream_id, future, callback):
        self.frame = frame
        self.stream_id = stream_id
        self.future = future
        self.callback = callback

    def supersede(self):
        """A newer frame replaced this one before a worker picked it up.
        Resolve the future with an empty result (dropped frame) — the callback
        is intentionally NOT fired for dropped frames."""
        if not self.future.done():
            self.future.set_result([])


class _StreamScheduler:
    """Round-robin over streams; one latest pending frame per stream."""

    def __init__(self):
        self._pending: dict = {}      # stream_id -> _Job (newest only)
        self._ready = deque()         # stream_ids with a pending job (FIFO = fair)
        self._queued = set()          # membership test for _ready
        self._cv = threading.Condition()
        self._closed = False

    def submit(self, job: _Job):
        with self._cv:
            if self._closed:
                raise RuntimeError('scheduler is closed')
            stale = self._pending.get(job.stream_id)
            if stale is not None:
                stale.supersede()                 # drop older frame from same stream
            self._pending[job.stream_id] = job
            if job.stream_id not in self._queued:
                self._queued.add(job.stream_id)
                self._ready.append(job.stream_id)
            self._cv.notify()

    def next(self):
        """Block until a job is available; return None when closed and drained."""
        with self._cv:
            while not self._ready and not self._closed:
                self._cv.wait()
            if not self._ready:                   # closed + drained
                return None
            sid = self._ready.popleft()
            self._queued.discard(sid)
            return self._pending.pop(sid, None)

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify_all()


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
class NcnnDetector:
    """Thread-safe INT8 detector serving many concurrent camera streams.

    Typical async use (one camera per stream_id):
        det = NcnnDetector()
        det.submit(frame, stream_id="cam-3", callback=on_detections)

    Or blocking (safe to call from many threads at once):
        dets = det.infer(frame)
    """

    def __init__(self, param_path=None, bin_path=None,
                 input_size=NCNN_INPUT_SIZE, channels=NCNN_INPUT_CHANNELS,
                 stride=NCNN_STRIDE, conf_threshold=NCNN_CONF_THRESHOLD,
                 nms_iou=NCNN_NMS_IOU, max_det=NCNN_MAX_DET,
                 num_workers=NCNN_WORKERS, infer_threads=NCNN_INFER_THREADS):
        self.param_path = param_path or NCNN_PARAM_PATH
        self.bin_path = bin_path or NCNN_BIN_PATH
        self.input_size = input_size
        self.channels = channels
        self.stride = stride
        self.grid = input_size // stride
        self.conf_threshold = conf_threshold
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.num_workers = max(1, num_workers)
        self.infer_threads = max(1, infer_threads)

        self.class_names: dict = {}
        self._sched = _StreamScheduler()
        self._threads: list = []
        self._blk_ids = itertools.count()   # unique ids for blocking callers
        self._grid_centers = self._make_grid_centers()

        self._load_classes()
        self._net, self.input_name, self.output_names = self._load_net()
        for _ in range(self.num_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True)
            t.start()
            self._threads.append(t)
        print(f'[NCNN] Ready. workers={self.num_workers} '
              f'infer_threads={self.infer_threads} '
              f'input={self.input_size}x{self.input_size}x{self.channels}', flush=True)

    # ---- loading -------------------------------------------------------
    def _load_classes(self):
        global _MODEL_CLASS_NAMES, _COCO_NAMES
        classes_path = Path(self.param_path).parent / 'classes.json'
        if not classes_path.exists():
            print(f'[NCNN] WARNING: classes.json not found at {classes_path}; '
                  f'class names will show as indices.', flush=True)
            return
        try:
            with open(classes_path) as f:
                meta = json.load(f)
            self.class_names = {i: n for i, n in enumerate(meta['class_names'])}
            # keep legacy module globals in sync
            _MODEL_CLASS_NAMES = self.class_names
            _COCO_NAMES = self.class_names
            print(f'[NCNN] Loaded {len(self.class_names)} classes: '
                  f'{list(self.class_names.values())}', flush=True)
        except Exception as e:
            print(f'[NCNN] WARNING: could not parse classes.json: {e}', flush=True)

    def _load_net(self):
        if not (os.path.exists(self.param_path) and os.path.exists(self.bin_path)):
            raise FileNotFoundError(
                f'[NCNN] model files not found: {self.param_path} / {self.bin_path}')

        input_name, output_names = self._probe_blob_names(self.param_path)
        if len(output_names) != 3:
            print(f'[NCNN] WARNING: expected 3 output blobs (cls/reg/obj), '
                  f'got {len(output_names)}: {output_names}', flush=True)

        net = ncnn.Net()
        opt = net.opt
        # Options tuned for the ARMv7 (Cortex-A7) floor; A53 also benefits.
        opt.num_threads = self.infer_threads
        opt.use_int8_inference = True
        opt.use_vulkan_compute = False
        opt.use_winograd_convolution = False   # extra memory traffic hurts on A7/A53
        opt.use_sgemm_convolution = True       # wins for the 1x1 pointwise convs
        opt.use_fp16_packed = False            # not available pre-ARMv8.2
        opt.use_fp16_storage = False
        opt.use_fp16_arithmetic = False
        opt.use_packing_layout = True
        net.load_param(self.param_path)
        net.load_model(self.bin_path)
        print(f'[NCNN] Loaded {self.param_path} '
              f'(in={input_name!r} outs={output_names!r})', flush=True)
        return net, input_name, output_names

    @staticmethod
    def _probe_blob_names(param_path):
        """Read .param to find the input blob and the un-consumed output blobs."""
        with open(param_path) as f:
            lines = f.read().strip().split('\n')
        if len(lines) < 3:
            return 'in0', []
        consumed, produced, inputs = set(), [], []
        for line in lines[2:]:
            parts = line.split()
            if len(parts) < 4:
                continue
            ltype, in_count, out_count = parts[0], int(parts[2]), int(parts[3])
            ins = parts[4:4 + in_count]
            outs = parts[4 + in_count:4 + in_count + out_count]
            consumed.update(ins)
            produced.extend(outs)
            if ltype == 'Input':
                inputs.extend(outs)
        output_names = [b for b in produced if b not in consumed]
        return (inputs[0] if inputs else 'in0'), output_names

    def _make_grid_centers(self):
        g = self.grid
        ys, xs = np.meshgrid(np.arange(g), np.arange(g), indexing='ij')
        centers = np.stack([(xs + 0.5) * self.stride, (ys + 0.5) * self.stride], axis=-1)
        return centers.reshape(-1, 2).astype(np.float32)

    # ---- public API ----------------------------------------------------
    def submit(self, frame: np.ndarray, stream_id='default', callback=None) -> Future:
        """Queue a frame for inference. Returns immediately with a Future.

        stream_id : identifies the camera. Only the newest frame per stream is
                    kept — older unpicked frames from the same stream are dropped
                    (their Future resolves to []). Use a UNIQUE stream_id per
                    camera; do not share one id across cameras.
        callback  : optional callable(stream_id, detections) fired on a worker
                    thread when the frame is processed (not fired for dropped
                    frames). Keep it fast or hand off to your own queue.
        """
        fut: Future = Future()
        self._sched.submit(_Job(frame, stream_id, fut, callback))
        return fut

    def infer(self, frame: np.ndarray, timeout: float = 10.0) -> list:
        """Blocking single-frame inference. Safe to call concurrently — each call
        gets a unique internal stream id so callers never drop one another."""
        sid = ('__blocking__', next(self._blk_ids))
        return self.submit(frame, stream_id=sid).result(timeout=timeout)

    def close(self):
        self._sched.close()
        for t in self._threads:
            t.join(timeout=2.0)

    # ---- worker --------------------------------------------------------
    def _worker_loop(self):
        while True:
            job = self._sched.next()
            if job is None:
                break
            if job.future.done():                 # already superseded
                continue
            try:
                dets = self._run(job.frame)
            except Exception as exc:              # noqa: BLE001 — report, keep serving
                if not job.future.done():
                    job.future.set_exception(exc)
                continue
            if not job.future.done():
                job.future.set_result(dets)
            if job.callback is not None:
                try:
                    job.callback(job.stream_id, dets)
                except Exception as cb_exc:       # noqa: BLE001
                    print(f'[NCNN] callback raised for stream {job.stream_id!r}: '
                          f'{cb_exc}', flush=True)

    def _run(self, frame: np.ndarray) -> list:
        orig_h, orig_w = frame.shape[:2]
        if self.channels == 1:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (self.input_size, self.input_size),
                                 interpolation=cv2.INTER_LINEAR)
            mat = ncnn.Mat.from_pixels(resized, ncnn.Mat.PixelType.PIXEL_GRAY,
                                       self.input_size, self.input_size)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.input_size, self.input_size),
                                 interpolation=cv2.INTER_LINEAR)
            mat = ncnn.Mat.from_pixels(resized, ncnn.Mat.PixelType.PIXEL_RGB,
                                       self.input_size, self.input_size)
        # Mean=0, scale=1/255 — matches training preprocessing (done in C++).
        mat.substract_mean_normalize([0.0] * self.channels,
                                     [1.0 / 255.0] * self.channels)

        ex = self._net.create_extractor()         # thread-safe per call
        ex.input(self.input_name, mat)
        outputs = []
        for name in self.output_names:
            ret, out_mat = ex.extract(name)
            if ret != 0:
                raise RuntimeError(f'ncnn extract failed for blob {name!r}')
            outputs.append(np.array(out_mat).copy())

        cls_out, reg_out, obj_out = self._disambiguate(outputs)
        return self._decode(cls_out, reg_out, obj_out, orig_w, orig_h)

    # ---- postprocessing ------------------------------------------------
    def _disambiguate(self, payload):
        """Map the 3 head tensors to (cls, reg, obj).
        obj is the 1-channel tensor. cls vs reg (both 4-channel here) are told
        apart by sign: reg is post-ReLU (>= 0), cls are logits (can be negative)."""
        cls_out = reg_out = obj_out = None
        for arr in payload:
            if arr.shape[0] == 1:
                obj_out = arr
            elif arr.min() < -0.01:
                cls_out = arr
            elif cls_out is None:
                cls_out = arr
            else:
                reg_out = arr
        if cls_out is None or reg_out is None or obj_out is None:
            # Fall back to declared graph order (cls, reg, obj).
            cls_out, reg_out, obj_out = payload[0], payload[1], payload[2]
        return cls_out, reg_out, obj_out

    @staticmethod
    def _sigmoid(x):
        return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                        np.exp(x) / (1.0 + np.exp(x)))

    def _nms(self, boxes, scores):
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)
            order = order[1:][iou <= self.nms_iou]
        return keep

    def _decode(self, cls_out, reg_out, obj_out, orig_w, orig_h) -> list:
        cls_flat = cls_out.reshape(cls_out.shape[0], -1).T   # [G, NC]
        reg_flat = reg_out.reshape(4, -1).T                  # [G, 4]
        obj_flat = obj_out.reshape(-1)                       # [G]

        cls_probs = self._sigmoid(cls_flat)
        obj_probs = self._sigmoid(obj_flat)[:, None]
        scores_all = cls_probs * obj_probs                   # [G, NC]

        best_cls = scores_all.argmax(axis=1)
        best_scr = scores_all.max(axis=1)

        keep_mask = best_scr >= self.conf_threshold
        if not keep_mask.any():
            return []

        centers = self._grid_centers[keep_mask]
        reg = reg_flat[keep_mask] * self.stride
        cls_idx = best_cls[keep_mask]
        score = best_scr[keep_mask]

        x1 = centers[:, 0] - reg[:, 0]
        y1 = centers[:, 1] - reg[:, 1]
        x2 = centers[:, 0] + reg[:, 2]
        y2 = centers[:, 1] + reg[:, 3]
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, self.input_size)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, self.input_size)
        boxes[:, [0, 2]] *= orig_w / self.input_size
        boxes[:, [1, 3]] *= orig_h / self.input_size

        valid = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
        if not valid.any():
            return []
        boxes, cls_idx, score = boxes[valid], cls_idx[valid], score[valid]

        dets = []
        for c in np.unique(cls_idx):
            m = cls_idx == c
            keep = self._nms(boxes[m], score[m])
            sel_boxes, sel_scores = boxes[m][keep], score[m][keep]
            cls_name = self.class_names.get(int(c), str(int(c)))
            for b, s in zip(sel_boxes, sel_scores):
                dets.append({
                    'bbox': [int(b[0]), int(b[1]), int(b[2]), int(b[3])],
                    'score': float(s),
                    'cls_name': cls_name,
                })
        if len(dets) > self.max_det:
            dets.sort(key=lambda d: d['score'], reverse=True)
            dets = dets[:self.max_det]
        return dets


# ---------------------------------------------------------------------------
# Module-level default detector + backward-compatible helpers
# ---------------------------------------------------------------------------
_default_detector: 'NcnnDetector | None' = None
_default_lock = threading.Lock()


def get_detector() -> NcnnDetector:
    """Lazily build (once) and return the process-wide default detector."""
    global _default_detector
    if _default_detector is not None:
        return _default_detector
    with _default_lock:
        if _default_detector is None:
            _default_detector = NcnnDetector()
    return _default_detector


def submit(frame, stream_id='default', callback=None) -> Future:
    """Async submit against the default detector. See NcnnDetector.submit."""
    return get_detector().submit(frame, stream_id=stream_id, callback=callback)


def infer(frame, timeout: float = 10.0) -> list:
    """Blocking inference against the default detector."""
    return get_detector().infer(frame, timeout=timeout)


def _frcnn_infer(frame: np.ndarray) -> list:
    """Legacy blocking entry point kept for drop-in compatibility with counter.py.
    Returns [{'bbox': [x1,y1,x2,y2], 'score': float, 'cls_name': str}, ...] in
    ORIGINAL frame pixel coordinates."""
    try:
        return get_detector().infer(frame)
    except FileNotFoundError as e:
        print(str(e), flush=True)
        return []
