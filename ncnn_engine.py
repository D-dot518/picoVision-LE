"""
ncnn inference engine — threaded worker pool for production deployments.

Designed as a drop-in for any multi-threaded application. Loads the exported ncnn
model lazily on the first inference call and maintains a worker pool for
thread-safe concurrent inference.

Class names and input settings are loaded from classes.json (written by
export_pnnx.py) in the same directory as the .param file. Override model
paths via environment variables for Docker deployments.

KEY DESIGN POINTS:
- Model: ncnn INT8 (.param/.bin) with raw detector heads (cls, reg, obj).
- Decoding + NMS handled here (FCOS-style, per-class greedy NMS).
- Worker pool: ncnn.Net.create_extractor() per call is thread-safe for
  read-only inference, so one Net instance serves all workers.
- Classes: auto-loaded from classes.json sidecar at startup.
"""
import json
import os
import threading
import queue
import time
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
# Model paths and configuration
# ---------------------------------------------------------------------------
# Override via env vars for Docker deployments
NCNN_PARAM_PATH = os.environ.get(
    'NCNN_PARAM_PATH', './runs/export/detector_int8.param'
)
NCNN_BIN_PATH = os.environ.get(
    'NCNN_BIN_PATH', './runs/export/detector_int8.bin'
)

# Must match what was used in training (config.py).
NCNN_INPUT_SIZE = int(os.environ.get('NCNN_INPUT_SIZE', '320'))
NCNN_INPUT_CHANNELS = int(os.environ.get('NCNN_INPUT_CHANNELS', '3'))
NCNN_STRIDE = 16
NCNN_GRID_SIZE = NCNN_INPUT_SIZE // NCNN_STRIDE   # 20

# Detection parameters
NCNN_CONF_THRESHOLD = float(os.environ.get('NCNN_CONF_THRESHOLD', '0.30'))
NCNN_NMS_IOU = float(os.environ.get('NCNN_NMS_IOU', '0.5'))
NCNN_MAX_DET = 100

# Class names — loaded from classes.json at model startup.
# Keys are 0-indexed class indices; values are class name strings.
_MODEL_CLASS_NAMES: dict = {}

# Backwards-compat alias for any external code referencing the old name
_COCO_NAMES = _MODEL_CLASS_NAMES

# Number of CPU workers — ncnn Net is thread-safe for create_extractor() calls,
# so the same worker pool design from the ONNX engine works here.
_N_WORKERS = max(1, os.cpu_count() or 1)

# ---------------------------------------------------------------------------
# Module-level state (mirrors the ONNX engine's globals)
# ---------------------------------------------------------------------------
_ncnn_net: 'ncnn.Net | None' = None
_infer_queue: 'queue.Queue | None' = None
_ncnn_lock = threading.Lock()
_workers_started = False

# Input/output blob names — discovered at load time from the param file.
# PNNX-converted models typically use names like "in0" for input and
# numeric names for outputs. We probe the model to find them.
_ncnn_input_name: str = 'in0'
_ncnn_output_names: list = []

# Grid centers for decoding — precomputed once.
_grid_centers: np.ndarray | None = None


def _load_classes_json(param_path: str):
    """Populate _MODEL_CLASS_NAMES from the classes.json sidecar file.

    Looks in the same directory as the .param file. Logs a warning if missing
    but does not crash — class names will fall back to string indices.
    """
    global _MODEL_CLASS_NAMES, _COCO_NAMES
    classes_path = Path(param_path).parent / "classes.json"
    if not classes_path.exists():
        print(f'[NCNN] WARNING: classes.json not found at {classes_path}. '
              f'Class names will show as indices.', flush=True)
        return
    try:
        with open(classes_path) as f:
            meta = json.load(f)
        _MODEL_CLASS_NAMES = {i: n for i, n in enumerate(meta["class_names"])}
        _COCO_NAMES = _MODEL_CLASS_NAMES
        print(f'[NCNN] Loaded {len(_MODEL_CLASS_NAMES)} classes: '
              f'{list(_MODEL_CLASS_NAMES.values())}', flush=True)
    except Exception as e:
        print(f'[NCNN] WARNING: could not parse classes.json: {e}', flush=True)


def _precompute_grid_centers():
    """[G, 2] grid cell centers in pixel coords of the 320x320 input."""
    global _grid_centers
    G = NCNN_GRID_SIZE
    ys, xs = np.meshgrid(
        np.arange(G), np.arange(G), indexing='ij'
    )
    centers = np.stack([(xs + 0.5) * NCNN_STRIDE, (ys + 0.5) * NCNN_STRIDE], axis=-1)
    _grid_centers = centers.reshape(-1, 2).astype(np.float32)


def _probe_blob_names(param_path: str) -> tuple:
    """Read .param to find input and output blob names.
    Returns (input_name, output_names_list).

    ncnn .param format:
      line 1: magic number
      line 2: layer_count blob_count
      lines: <layer_type> <layer_name> <input_count> <output_count> <inputs...> <outputs...> [params]

    Inputs are layers of type 'Input'. Outputs are blobs not consumed by any layer.
    """
    with open(param_path, 'r') as f:
        lines = f.read().strip().split('\n')

    if len(lines) < 3:
        return 'in0', []

    consumed = set()
    produced = []
    input_names = []

    for line in lines[2:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        layer_type = parts[0]
        in_count = int(parts[2])
        out_count = int(parts[3])
        ins = parts[4:4 + in_count]
        outs = parts[4 + in_count:4 + in_count + out_count]
        consumed.update(ins)
        produced.extend(outs)
        if layer_type == 'Input':
            input_names.extend(outs)

    output_names = [b for b in produced if b not in consumed]
    input_name = input_names[0] if input_names else 'in0'
    return input_name, output_names


def _infer_worker():
    """One worker: pull (input_tensor, result_queue) tuples, run ncnn, post back."""
    while True:
        job = _infer_queue.get()
        if job is None:                   # poison pill
            break
        ncnn_mat, result_q = job
        try:
            ex = _ncnn_net.create_extractor()
            ex.input(_ncnn_input_name, ncnn_mat)
            outputs = []
            for out_name in _ncnn_output_names:
                ret, out_mat = ex.extract(out_name)
                if ret != 0:
                    raise RuntimeError(f'ncnn extract failed for blob {out_name}')
                # Convert ncnn.Mat -> numpy. The Mat is freed when the
                # extractor goes out of scope, so copy now.
                outputs.append(np.array(out_mat).copy())
            result_q.put(('ok', outputs))
        except Exception as exc:
            result_q.put(('err', exc))
        finally:
            _infer_queue.task_done()


def _get_ncnn_net() -> 'ncnn.Net | None':
    """Lazy-load the ncnn model and start the worker pool. Idempotent + thread-safe."""
    global _ncnn_net, _infer_queue, _workers_started
    global _ncnn_input_name, _ncnn_output_names

    if _ncnn_net is not None:
        return _ncnn_net

    with _ncnn_lock:
        if _ncnn_net is not None:
            return _ncnn_net
        if not os.path.exists(NCNN_PARAM_PATH) or not os.path.exists(NCNN_BIN_PATH):
            print(f'[NCNN] ERROR: model files not found at {NCNN_PARAM_PATH} / {NCNN_BIN_PATH}',
                  flush=True)
            return None

        try:
            # Load class metadata from the sidecar before anything else
            _load_classes_json(NCNN_PARAM_PATH)

            # Probe blob names from the param file
            _ncnn_input_name, _ncnn_output_names = _probe_blob_names(NCNN_PARAM_PATH)
            print(f'[NCNN] Input blob: {_ncnn_input_name!r}', flush=True)
            print(f'[NCNN] Output blobs: {_ncnn_output_names!r}', flush=True)
            if len(_ncnn_output_names) != 3:
                print(f'[NCNN] WARNING: expected 3 output blobs (cls/reg/obj), '
                      f'got {len(_ncnn_output_names)}. Decoding may fail.', flush=True)

            net = ncnn.Net()
            # Performance options for old CPUs:
            # - opt.num_threads = 1 per worker (worker pool handles parallelism)
            # - opt.use_int8_inference = True (use INT8 kernels for INT8 layers)
            # - opt.use_vulkan_compute = False (CPU-only target)
            # - opt.use_winograd_convolution = False (Winograd hurts on A53 due to
            #     extra memory traffic; the dense conv kernel is faster)
            # - opt.use_sgemm_convolution = True (helps on Sandy Bridge with SSE4.2)
            net.opt.num_threads = 1
            net.opt.use_int8_inference = True
            net.opt.use_vulkan_compute = False
            net.opt.use_winograd_convolution = False
            net.opt.use_sgemm_convolution = True
            net.opt.use_fp16_packed = False    # not available pre-ARMv8.2
            net.opt.use_fp16_storage = False
            net.opt.use_fp16_arithmetic = False
            net.opt.use_packing_layout = True  # ncnn's internal channel packing

            net.load_param(NCNN_PARAM_PATH)
            net.load_model(NCNN_BIN_PATH)

            _ncnn_net = net
            _precompute_grid_centers()

            print(f'[NCNN] Loaded model. Workers={_N_WORKERS}, '
                  f'input={NCNN_INPUT_SIZE}x{NCNN_INPUT_SIZE}x{NCNN_INPUT_CHANNELS}',
                  flush=True)

            # Start worker pool
            _infer_queue = queue.Queue(maxsize=_N_WORKERS * 2)
            for _ in range(_N_WORKERS):
                t = threading.Thread(target=_infer_worker, daemon=True)
                t.start()
            _workers_started = True

        except Exception as exc:
            print(f'[NCNN] ERROR loading model: {exc}', flush=True)
            _ncnn_net = None

    return _ncnn_net


# ---------------------------------------------------------------------------
# Postprocessing: decode raw head outputs into final detections
# ---------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x)),
    )


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list:
    """Per-class greedy NMS. Returns kept indices."""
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
        order = order[1:][iou <= iou_thresh]
    return keep


def _decode_heads(cls_out: np.ndarray, reg_out: np.ndarray, obj_out: np.ndarray,
                  orig_w: int, orig_h: int) -> list:
    """
    Decode the raw detector heads into a list of detections.

    cls_out: [NUM_CLASSES, G, G]   class logits (before sigmoid)
    reg_out: [4, G, G]             l/t/r/b distances in stride units
    obj_out: [1, G, G]             objectness/centerness logits

    Returns list of {'bbox': [x1,y1,x2,y2], 'score': float, 'cls_name': str}.
    Boxes are in ORIGINAL frame pixel coordinates.
    """
    # Flatten to [G, C]
    cls_flat = cls_out.reshape(cls_out.shape[0], -1).T   # [G, 4]
    reg_flat = reg_out.reshape(4, -1).T                  # [G, 4]
    obj_flat = obj_out.reshape(-1)                       # [G]

    # Combined confidence = sigmoid(cls) * sigmoid(obj), per FCOS
    cls_probs = _sigmoid(cls_flat)
    obj_probs = _sigmoid(obj_flat)[:, None]              # [G, 1]
    scores_all = cls_probs * obj_probs                   # [G, 4]

    # Best class per grid cell
    best_cls = scores_all.argmax(axis=1)                 # [G]
    best_scr = scores_all.max(axis=1)                    # [G]

    # Filter by confidence early
    keep_mask = best_scr >= NCNN_CONF_THRESHOLD
    if not keep_mask.any():
        return []

    centers = _grid_centers[keep_mask]                   # [P, 2] in 320x320 pixel coords
    reg = reg_flat[keep_mask] * NCNN_STRIDE              # back to pixels in 320x320
    cls_idx = best_cls[keep_mask]
    score = best_scr[keep_mask]

    # ltrb distances -> xyxy
    x1 = centers[:, 0] - reg[:, 0]
    y1 = centers[:, 1] - reg[:, 1]
    x2 = centers[:, 0] + reg[:, 2]
    y2 = centers[:, 1] + reg[:, 3]
    boxes_320 = np.stack([x1, y1, x2, y2], axis=1)
    boxes_320[:, [0, 2]] = boxes_320[:, [0, 2]].clip(0, NCNN_INPUT_SIZE)
    boxes_320[:, [1, 3]] = boxes_320[:, [1, 3]].clip(0, NCNN_INPUT_SIZE)

    # Rescale to original frame coords
    sx = orig_w / NCNN_INPUT_SIZE
    sy = orig_h / NCNN_INPUT_SIZE
    boxes = boxes_320.copy()
    boxes[:, [0, 2]] *= sx
    boxes[:, [1, 3]] *= sy

    # Drop degenerate
    valid = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
    if not valid.any():
        return []
    boxes = boxes[valid]
    cls_idx = cls_idx[valid]
    score = score[valid]

    # Per-class NMS
    dets = []
    for c in np.unique(cls_idx):
        m = cls_idx == c
        keep = _nms(boxes[m], score[m], NCNN_NMS_IOU)
        sel_boxes = boxes[m][keep]
        sel_scores = score[m][keep]
        cls_name = _MODEL_CLASS_NAMES.get(int(c), str(int(c)))
        for b, s in zip(sel_boxes, sel_scores):
            dets.append({
                'bbox': [int(b[0]), int(b[1]), int(b[2]), int(b[3])],
                'score': float(s),
                'cls_name': cls_name,
            })

    # Cap total detections (post-NMS)
    if len(dets) > NCNN_MAX_DET:
        dets.sort(key=lambda d: d['score'], reverse=True)
        dets = dets[:NCNN_MAX_DET]
    return dets


# ---------------------------------------------------------------------------
# Public API — same signature as the old _frcnn_infer
# ---------------------------------------------------------------------------

def _frcnn_infer(frame: np.ndarray) -> list:
    """
    Submit one frame to the inference worker pool and return detections.
    Returns list of dicts: {'bbox': [x1,y1,x2,y2], 'score': float, 'cls_name': str}
    Boxes are in ORIGINAL frame pixel coordinates.

    Name is kept as `_frcnn_infer` for drop-in compatibility with the rest of
    counter.py. The implementation is now ncnn INT8, not Faster-RCNN ONNX.
    """
    net = _get_ncnn_net()
    if net is None:
        return []

    orig_h, orig_w = frame.shape[:2]

    # Preprocess: BGR -> RGB, resize to 320x320, normalize to [0,1]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (NCNN_INPUT_SIZE, NCNN_INPUT_SIZE),
                         interpolation=cv2.INTER_LINEAR)

    # ncnn.Mat.from_pixels_resize is faster but we already resized for clarity.
    # The factory we use: from_pixels expects uint8 HWC input. We then normalize
    # via substract_mean_normalize so the per-channel mean/scale apply on the
    # uint8->float conversion, all in C++ (much faster than numpy ops).
    mat_in = ncnn.Mat.from_pixels(
        resized, ncnn.Mat.PixelType.PIXEL_RGB,
        NCNN_INPUT_SIZE, NCNN_INPUT_SIZE
    )
    # Mean=0, scale=1/255 (matches our training preprocessing)
    mean_vals = [0.0] * NCNN_INPUT_CHANNELS
    norm_vals = [1.0 / 255.0] * NCNN_INPUT_CHANNELS
    mat_in.substract_mean_normalize(mean_vals, norm_vals)

    # Submit to worker pool
    result_q: queue.Queue = queue.Queue(maxsize=1)
    try:
        _infer_queue.put((mat_in, result_q), timeout=5.0)
        status, payload = result_q.get(timeout=10.0)
    except queue.Full:
        print('[NCNN] Inference queue full — dropping frame', flush=True)
        return []
    except queue.Empty:
        print('[NCNN] Inference timeout', flush=True)
        return []

    if status == 'err':
        print(f'[NCNN] Inference error: {payload}', flush=True)
        return []

    # outputs come in the order they were registered in _ncnn_output_names.
    # Our model has three heads but we don't know which PNNX-assigned name
    # corresponds to cls/reg/obj. We disambiguate by shape:
    #   cls: (4, 20, 20)
    #   reg: (4, 20, 20)   <- same shape as cls; have to use ordering or content
    #   obj: (1, 20, 20)   <- distinguishable
    # Strategy: obj is the one with 1 channel. cls vs reg: cls values are
    # logits (can be negative, range ~[-10, 5]); reg values are post-ReLU+clamp
    # so always in [0, MAX_REG=8]. We use that to tell them apart.
    cls_out = reg_out = obj_out = None
    for arr in payload:
        if arr.shape[0] == 1:
            obj_out = arr
        else:
            # 4-channel head: cls or reg
            # reg is always non-negative (ReLU+clamp); cls can be negative
            if arr.min() < -0.01:
                cls_out = arr
            else:
                # Could be either; if cls happens to be all-positive in this batch,
                # use ordering as fallback (cls comes first in the model)
                if cls_out is None:
                    cls_out = arr
                else:
                    reg_out = arr
    # Final fallback if disambiguation failed
    if cls_out is None or reg_out is None or obj_out is None:
        print('[NCNN] WARNING: could not disambiguate output heads by shape/sign. '
              'Falling back to declared order (cls, reg, obj).', flush=True)
        cls_out, reg_out, obj_out = payload[0], payload[1], payload[2]

    return _decode_heads(cls_out, reg_out, obj_out, orig_w, orig_h)
