"""On-device RKNN inference for the Orange Pi 5 Pro (RK3588S) — multi-stream.

Install on the board (aarch64 / arm64):
    pip install rknn-toolkit-lite2          # since v2.3, pip install works

This module provides:
  - RknnDetector: an async, multi-camera engine. It holds a POOL of RKNNLite
    contexts, one pinned to each NPU core (RK3588 has 3), so several camera
    streams run truly in parallel on the NPU. A single RKNNLite context is NOT
    thread-safe for concurrent inference, hence one context per worker.
  - A fair, latest-frame-wins scheduler (each stream keeps only its newest
    pending frame; streams are served round-robin so no camera starves another).
  - A CLI main() for a quick single-image smoke test, built on the same engine.

Decode (sigmoid -> grid -> ltrb -> per-class NMS) runs on the CPU after the NPU
returns the three raw head tensors.

==================  TWO CRITICAL GOTCHAS  ==================
1. INPUT FORMAT: the RKNN model has mean=0/std=255 baked in, so it expects RAW
   uint8 RGB pixels in [0,255]. Do NOT divide by 255 — the NPU does it. Feed an
   HWC uint8 RGB array.
2. OUTPUT LAYOUT: assumes RKNN returns (cls, reg, obj) NCHW in graph order.
   obj is identified by its 1-channel size; cls/reg fall back to graph order.
===========================================================

Usage (CLI smoke test):
    python infer_rknn.py --rknn detector.rknn --classes classes.json --image test.jpg

Usage (as a library, many cameras):
    from infer_rknn import RknnDetector
    det = RknnDetector("detector.rknn", "classes.json")
    det.submit(frame_rgb_or_bgr, stream_id="cam-1", callback=on_dets)
"""
import json
import argparse
import itertools
import threading
from collections import deque
from concurrent.futures import Future

import cv2
import numpy as np
from rknnlite.api import RKNNLite


def sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


def dispatch_outputs(outputs, num_classes, G):
    """Map the three head tensors to cls/reg/obj.

    obj is unambiguous (1 channel) -> pulled out by its element count. cls and
    reg share a channel count here, so the remaining two go by graph order
    (ONNX export order is cls, reg, obj — RKNN preserves it)."""
    obj_o = None
    others = []
    for o in outputs:
        arr = np.asarray(o)
        if arr.reshape(-1).size == G:          # 1 channel -> objectness
            obj_o = arr.reshape(1, G)
        else:
            others.append(arr)
    assert obj_o is not None and len(others) == 2, \
        f"unexpected outputs; shapes={[np.asarray(o).shape for o in outputs]}"
    cls_o = others[0].reshape(num_classes, G)  # graph order: cls first
    reg_o = others[1].reshape(4, G)            # reg second
    return cls_o, reg_o, obj_o


def decode(cls_o, reg_o, obj_o, orig_w, orig_h, meta, conf_th, iou_th):
    """Decode raw heads -> list of (x1, y1, x2, y2, score, cls_idx) tuples."""
    input_size = meta["input_size"]
    stride = meta["stride"]
    grid = input_size // stride

    cls_p = sigmoid(cls_o).T                 # [G, NC]
    obj_p = sigmoid(obj_o).reshape(-1)       # [G]
    reg_p = reg_o.T                          # [G, 4]

    scores = cls_p * obj_p[:, None]
    best_cls = scores.argmax(1)
    best_scr = scores.max(1)

    ys, xs = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    centers = np.stack([(xs + 0.5) * stride, (ys + 0.5) * stride], -1).reshape(-1, 2)

    mask = best_scr >= conf_th
    if not mask.any():
        return []
    c = centers[mask]
    reg = reg_p[mask] * stride
    cls_idx = best_cls[mask]
    scr = best_scr[mask]

    x1 = c[:, 0] - reg[:, 0]; y1 = c[:, 1] - reg[:, 1]
    x2 = c[:, 0] + reg[:, 2]; y2 = c[:, 1] + reg[:, 3]
    boxes = np.stack([x1, y1, x2, y2], 1).clip(0, input_size)
    boxes[:, [0, 2]] *= orig_w / input_size
    boxes[:, [1, 3]] *= orig_h / input_size

    out = []
    for cl in np.unique(cls_idx):
        m = cls_idx == cl
        b, s = boxes[m], scr[m]
        idxs = s.argsort()[::-1]
        while len(idxs):
            i = idxs[0]
            out.append((int(b[i, 0]), int(b[i, 1]), int(b[i, 2]), int(b[i, 3]),
                        float(s[i]), int(cl)))
            if len(idxs) == 1:
                break
            rest = idxs[1:]
            xx1 = np.maximum(b[i, 0], b[rest, 0]); yy1 = np.maximum(b[i, 1], b[rest, 1])
            xx2 = np.minimum(b[i, 2], b[rest, 2]); yy2 = np.minimum(b[i, 3], b[rest, 3])
            w = np.clip(xx2 - xx1, 0, None); h = np.clip(yy2 - yy1, 0, None)
            inter = w * h
            ai = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1])
            ar = (b[rest, 2] - b[rest, 0]) * (b[rest, 3] - b[rest, 1])
            iou = inter / (ai + ar - inter + 1e-7)
            idxs = rest[iou <= iou_th]
    return out


# ---------------------------------------------------------------------------
# Fair, latest-frame-wins scheduler (same design as ncnn_engine)
# ---------------------------------------------------------------------------
class _Job:
    __slots__ = ('frame', 'stream_id', 'future', 'callback')

    def __init__(self, frame, stream_id, future, callback):
        self.frame = frame
        self.stream_id = stream_id
        self.future = future
        self.callback = callback

    def supersede(self):
        if not self.future.done():
            self.future.set_result([])


class _StreamScheduler:
    def __init__(self):
        self._pending = {}
        self._ready = deque()
        self._queued = set()
        self._cv = threading.Condition()
        self._closed = False

    def submit(self, job):
        with self._cv:
            if self._closed:
                raise RuntimeError('scheduler is closed')
            stale = self._pending.get(job.stream_id)
            if stale is not None:
                stale.supersede()
            self._pending[job.stream_id] = job
            if job.stream_id not in self._queued:
                self._queued.add(job.stream_id)
                self._ready.append(job.stream_id)
            self._cv.notify()

    def next(self):
        with self._cv:
            while not self._ready and not self._closed:
                self._cv.wait()
            if not self._ready:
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
# RK3588 exposes 3 NPU cores. One RKNNLite context per core lets us run 3
# inferences in parallel; pinning avoids the runtime bouncing a context between
# cores.
_NPU_CORES = [RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1, RKNNLite.NPU_CORE_2]


class RknnDetector:
    """Async, multi-camera RKNN engine backed by a pool of core-pinned contexts."""

    def __init__(self, rknn_path='detector.rknn', classes_path='classes.json',
                 num_contexts=3, conf_threshold=0.30, nms_iou=0.5):
        self.rknn_path = rknn_path
        self.conf_threshold = conf_threshold
        self.nms_iou = nms_iou

        self.meta = json.load(open(classes_path))
        self.class_names = self.meta['class_names']
        self.num_classes = self.meta['num_classes']
        self.input_size = self.meta['input_size']
        self.stride = self.meta['stride']
        self.grayscale = self.meta.get('input_channels', 3) == 1
        self.G = (self.input_size // self.stride) ** 2

        self.num_contexts = max(1, num_contexts)
        self._sched = _StreamScheduler()
        self._threads = []
        self._blk_ids = itertools.count()

        # One RKNNLite context per worker, each pinned to a distinct NPU core.
        self._contexts = []
        for i in range(self.num_contexts):
            rknn = RKNNLite()
            if rknn.load_rknn(self.rknn_path) != 0:
                raise RuntimeError(f'load_rknn failed for {self.rknn_path}')
            core = _NPU_CORES[i % len(_NPU_CORES)]
            if rknn.init_runtime(core_mask=core) != 0:
                raise RuntimeError(f'init_runtime failed for context {i}')
            self._contexts.append(rknn)

        # Each worker owns exactly one context (contexts are not thread-safe).
        for i in range(self.num_contexts):
            t = threading.Thread(target=self._worker_loop, args=(self._contexts[i],),
                                 daemon=True)
            t.start()
            self._threads.append(t)
        print(f'[RKNN] Ready. contexts={self.num_contexts} '
              f'input={self.input_size}x{self.input_size} '
              f'classes={self.class_names}', flush=True)

    # ---- public API ----------------------------------------------------
    def submit(self, frame, stream_id='default', callback=None) -> Future:
        """Queue a frame (BGR or gray, any resolution). Returns a Future.
        Only the newest frame per stream_id is kept; older unpicked frames are
        dropped (Future resolves to []). callback(stream_id, dets) fires on a
        worker thread when done. dets are dicts (see _run)."""
        fut: Future = Future()
        self._sched.submit(_Job(frame, stream_id, fut, callback))
        return fut

    def infer(self, frame, timeout: float = 10.0) -> list:
        """Blocking single-frame inference; safe to call concurrently."""
        sid = ('__blocking__', next(self._blk_ids))
        return self.submit(frame, stream_id=sid).result(timeout=timeout)

    def close(self):
        self._sched.close()
        for t in self._threads:
            t.join(timeout=2.0)
        for rknn in self._contexts:
            try:
                rknn.release()
            except Exception:
                pass

    # ---- worker --------------------------------------------------------
    def _worker_loop(self, rknn):
        while True:
            job = self._sched.next()
            if job is None:
                break
            if job.future.done():
                continue
            try:
                dets = self._run(rknn, job.frame)
            except Exception as exc:
                if not job.future.done():
                    job.future.set_exception(exc)
                continue
            if not job.future.done():
                job.future.set_result(dets)
            if job.callback is not None:
                try:
                    job.callback(job.stream_id, dets)
                except Exception as cb_exc:
                    print(f'[RKNN] callback raised for stream {job.stream_id!r}: '
                          f'{cb_exc}', flush=True)

    def _preprocess(self, frame):
        """BGR/gray frame -> NHWC uint8 [1,H,W,C] the NPU expects (no /255)."""
        size = self.input_size
        if self.grayscale:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            inp = cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
            inp = inp[:, :, None]                       # HWC, 1 channel
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inp = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        return np.expand_dims(inp, 0)                   # NHWC

    def _run(self, rknn, frame) -> list:
        orig_h, orig_w = frame.shape[:2]
        inp = self._preprocess(frame)
        outputs = rknn.inference(inputs=[inp], data_format="nhwc")
        cls_o, reg_o, obj_o = dispatch_outputs(outputs, self.num_classes, self.G)
        tuples = decode(cls_o, reg_o, obj_o, orig_w, orig_h, self.meta,
                        self.conf_threshold, self.nms_iou)
        return [{'bbox': [x1, y1, x2, y2], 'score': s,
                 'cls_name': self.class_names[c]}
                for (x1, y1, x2, y2, s, c) in tuples]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rknn", default="detector.rknn")
    ap.add_argument("--classes", default="classes.json")
    ap.add_argument("--image", required=True)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--contexts", type=int, default=1,
                    help="NPU contexts (cores) to spin up. 1 is plenty for a "
                         "single-image test; use 3 for multi-stream throughput.")
    ap.add_argument("--out", default="rknn_out.jpg")
    args = ap.parse_args()

    det = RknnDetector(args.rknn, args.classes, num_contexts=args.contexts,
                       conf_threshold=args.conf, nms_iou=args.iou)

    bgr = cv2.imread(args.image)
    assert bgr is not None, f"failed to load {args.image}"

    dets = det.infer(bgr)
    print(f"{len(dets)} detections")
    for d in dets:
        x1, y1, x2, y2 = d['bbox']
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(bgr, f"{d['cls_name']} {d['score']:.2f}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(args.out, bgr)
    print(f"saved -> {args.out}")
    det.close()


if __name__ == "__main__":
    main()
