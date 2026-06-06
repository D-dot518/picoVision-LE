"""Standalone test script for picoVision-LE (ncnn inference).

Loads the ncnn model directly (no threading) and runs
inference on:
  - a single image:      python test_model.py --image path/to/img.jpg
  - a folder of images:  python test_model.py --dir path/to/folder
  - a video file:        python test_model.py --video path/to/video.mp4
  - an RTSP stream:      python test_model.py --rtsp rtsp://user:pass@ip/stream
  - your webcam:         python test_model.py --webcam

Outputs:
  - With --show: opens a window with detections drawn.
  - With --save out/: writes annotated frames to that folder.
  - Always: prints per-frame timing + detection summary to stdout.

This script is standalone — it does not import the training codebase. Class
names and model settings are loaded from classes.json (written by export_pnnx.py)
in the same directory as the .param file.

This script intentionally bypasses ncnn_engine.py's worker pool and threading.
It's for verifying the model itself works, in isolation. If detections look
right here but wrong in the full backend, the problem is integration, not the
model.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import ncnn
except ImportError:
    print("ERROR: ncnn not installed. Run: pip install ncnn", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Defaults — overridden at runtime from classes.json sidecar
# ---------------------------------------------------------------------------
DEFAULT_PARAM = "./runs/export/detector_qat.ncnn.param"
DEFAULT_BIN   = "./runs/export/detector_qat.ncnn.bin"

# Stride and grid size are auto-detected from the actual model output shape.
STRIDE = 16
GRID_SIZE = 20


def _load_classes_metadata(param_path: str):
    """Load class names and model settings from classes.json sidecar.

    Looks for classes.json in the same directory as the .param file (written
    by export_pnnx.py). Falls back to generic names if not found.

    Returns (class_names, num_classes, input_size, input_channels).
    """
    classes_path = Path(param_path).parent / "classes.json"
    if classes_path.exists():
        with open(classes_path) as f:
            meta = json.load(f)
        names = meta["class_names"]
        return names, meta["num_classes"], meta.get("input_size", 320), meta.get("input_channels", 3)
    print(f"WARNING: classes.json not found at {classes_path}.")
    print(f"  Run export_pnnx.py to generate it, or class names will be generic.")
    n = 4
    return [f"class_{i}" for i in range(n)], n, 320, 3


def _make_color_palette(n: int) -> dict:
    """Generate n perceptually-distinct BGR colors via HSV hue spacing."""
    palette = {}
    for i in range(n):
        hue = int(i * 180 / max(n, 1))
        bgr = cv2.cvtColor(np.uint8([[[hue, 200, 200]]]), cv2.COLOR_HSV2BGR)[0][0]
        palette[i] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return palette


# Initial load from the default param path. Re-loaded in main() if --param differs.
CLASS_NAMES, NUM_CLASSES, INPUT_SIZE, INPUT_CHANNELS = _load_classes_metadata(DEFAULT_PARAM)
CLASS_COLORS = _make_color_palette(NUM_CLASSES)


# ---------------------------------------------------------------------------
# Postprocessing (same logic as ncnn_engine.py, simplified)
# ---------------------------------------------------------------------------

_GRID_CACHE = {}

def get_grid_centers(grid_size, stride):
    key = (grid_size, stride)
    if key not in _GRID_CACHE:
        ys, xs = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing="ij")
        centers = np.stack([(xs + 0.5) * stride, (ys + 0.5) * stride], axis=-1)
        _GRID_CACHE[key] = centers.reshape(-1, 2).astype(np.float32)
    return _GRID_CACHE[key]


def sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


def nms(boxes, scores, iou_thresh):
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


def decode(cls_out, reg_out, obj_out, orig_w, orig_h, conf_th, iou_th):
    """Decode raw heads -> list of (x1, y1, x2, y2, score, cls_idx) in original frame coords.

    Auto-detects grid_size and stride from the actual output tensor shape.
    """
    # Output shape: [C, H, W] where H == W == grid_size
    _, gh, gw = cls_out.shape
    assert gh == gw, f"non-square grid: {gh}x{gw}"
    grid_size = gh
    stride = INPUT_SIZE // grid_size

    centers_grid = get_grid_centers(grid_size, stride)

    cls_flat = cls_out.reshape(NUM_CLASSES, -1).T   # [G, 4]
    reg_flat = reg_out.reshape(4, -1).T             # [G, 4]
    obj_flat = obj_out.reshape(-1)                   # [G]

    cls_p = sigmoid(cls_flat)
    obj_p = sigmoid(obj_flat)[:, None]
    scores_all = cls_p * obj_p

    best_cls = scores_all.argmax(axis=1)
    best_scr = scores_all.max(axis=1)

    mask = best_scr >= conf_th
    if not mask.any():
        return []

    centers = centers_grid[mask]
    reg = reg_flat[mask] * stride   # back to 320-space pixels
    cls_idx = best_cls[mask]
    scr = best_scr[mask]

    x1 = centers[:, 0] - reg[:, 0]
    y1 = centers[:, 1] - reg[:, 1]
    x2 = centers[:, 0] + reg[:, 2]
    y2 = centers[:, 1] + reg[:, 3]
    boxes_320 = np.stack([x1, y1, x2, y2], axis=1)
    boxes_320[:, [0, 2]] = boxes_320[:, [0, 2]].clip(0, INPUT_SIZE)
    boxes_320[:, [1, 3]] = boxes_320[:, [1, 3]].clip(0, INPUT_SIZE)

    # Rescale to original frame
    sx = orig_w / INPUT_SIZE
    sy = orig_h / INPUT_SIZE
    boxes = boxes_320.copy()
    boxes[:, [0, 2]] *= sx
    boxes[:, [1, 3]] *= sy

    valid = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
    boxes = boxes[valid]; cls_idx = cls_idx[valid]; scr = scr[valid]

    # Per-class NMS
    out = []
    for c in np.unique(cls_idx):
        m = cls_idx == c
        keep = nms(boxes[m], scr[m], iou_th)
        for k in keep:
            b = boxes[m][k]
            out.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]),
                        float(scr[m][k]), int(c)))
    out.sort(key=lambda d: d[4], reverse=True)
    return out


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class Detector:
    def __init__(self, param_path, bin_path, num_threads=4):
        if not os.path.exists(param_path) or not os.path.exists(bin_path):
            raise FileNotFoundError(f"Model files not found: {param_path} / {bin_path}")

        self.net = ncnn.Net()
        self.net.opt.num_threads = num_threads
        self.net.opt.use_int8_inference = False
        self.net.opt.use_vulkan_compute = False
        self.net.opt.use_winograd_convolution = False
        self.net.opt.use_sgemm_convolution = True
        self.net.opt.use_fp16_packed = False
        self.net.opt.use_fp16_storage = False
        self.net.opt.use_fp16_arithmetic = False
        self.net.opt.use_packing_layout = True

        self.net.load_param(param_path)
        self.net.load_model(bin_path)

        self.input_name, self.output_names = self._probe_blobs(param_path)
        print(f"[init] input blob: {self.input_name}")
        print(f"[init] output blobs: {self.output_names}")
        if len(self.output_names) != 3:
            print(f"[init] WARNING: expected 3 output blobs, got {len(self.output_names)}")

    @staticmethod
    def _probe_blobs(param_path):
        with open(param_path, "r") as f:
            lines = f.read().strip().split("\n")
        consumed = set()
        produced = []
        input_names = []
        for line in lines[2:]:
            parts = line.split()
            if len(parts) < 4:
                continue
            lt = parts[0]
            ic = int(parts[2]); oc = int(parts[3])
            ins  = parts[4:4 + ic]
            outs = parts[4 + ic:4 + ic + oc]
            consumed.update(ins)
            produced.extend(outs)
            if lt == "Input":
                input_names.extend(outs)
        outputs = [b for b in produced if b not in consumed]
        return (input_names[0] if input_names else "in0"), outputs

    def infer(self, frame_bgr, conf_th=0.30, iou_th=0.5):
        """Returns list of (x1,y1,x2,y2,score,cls_idx) and per-stage timings."""
        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        t_pre = time.perf_counter()

        mat = ncnn.Mat.from_pixels(
            resized, ncnn.Mat.PixelType.PIXEL_RGB, INPUT_SIZE, INPUT_SIZE
        )
        mat.substract_mean_normalize([0.0] * INPUT_CHANNELS,
                                      [1.0 / 255.0] * INPUT_CHANNELS)

        ex = self.net.create_extractor()
        ex.input(self.input_name, mat)
        raw_outs = []
        for out_name in self.output_names:
            ret, out_mat = ex.extract(out_name)
            if ret != 0:
                raise RuntimeError(f"ncnn extract failed for {out_name}")
            raw_outs.append(np.array(out_mat).copy())
        t_inf = time.perf_counter()

        # One-time shape debug
        if not getattr(self, "_printed_shapes", False):
            print(f"[debug] raw output shapes (blob order):")
            for nm, arr in zip(self.output_names, raw_outs):
                print(f"  {nm}: shape={arr.shape}, min={arr.min():.3f}, max={arr.max():.3f}")
            self._printed_shapes = True

        # Disambiguate cls/reg/obj by shape and sign
        cls_out = reg_out = obj_out = None
        for arr in raw_outs:
            if arr.shape[0] == 1:
                obj_out = arr
            elif arr.min() < -0.01:
                cls_out = arr
            else:
                if cls_out is None:
                    cls_out = arr
                else:
                    reg_out = arr
        if cls_out is None or reg_out is None or obj_out is None:
            cls_out, reg_out, obj_out = raw_outs[0], raw_outs[1], raw_outs[2]

        dets = decode(cls_out, reg_out, obj_out, orig_w, orig_h, conf_th, iou_th)
        t_post = time.perf_counter()

        return dets, {
            "preprocess_ms": (t_pre - t0) * 1000,
            "inference_ms":  (t_inf - t_pre) * 1000,
            "postprocess_ms":(t_post - t_inf) * 1000,
            "total_ms":      (t_post - t0) * 1000,
        }


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw(frame, dets):
    for (x1, y1, x2, y2, score, c) in dets:
        color = CLASS_COLORS.get(c, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASS_NAMES[c]} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def summarize(dets):
    from collections import Counter
    if not dets:
        return "no detections"
    counts = Counter(CLASS_NAMES[d[5]] for d in dets)
    return ", ".join(f"{n}×{c}" for n, c in counts.items())


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def iter_images_in_dir(d):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in sorted(Path(d).iterdir()):
        if p.suffix.lower() in exts:
            yield p


def run_on_image(det, img_path, conf_th, iou_th, show, save_dir):
    frame = cv2.imread(str(img_path))
    if frame is None:
        print(f"  FAILED to load {img_path}")
        return
    dets, t = det.infer(frame, conf_th, iou_th)
    print(f"  {img_path.name}: {summarize(dets)} | "
          f"pre={t['preprocess_ms']:.1f}ms inf={t['inference_ms']:.1f}ms "
          f"post={t['postprocess_ms']:.1f}ms total={t['total_ms']:.1f}ms")
    out = draw(frame.copy(), dets)
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(save_dir) / f"det_{img_path.name}"), out)
    if show:
        cv2.imshow("detector", out)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            return "quit"


def run_on_video(det, source, conf_th, iou_th, show, save_dir, max_frames=None):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"FAILED to open video source: {source}")
        return
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if save_dir:
        out_path = Path(save_dir) / "annotated.mp4"
        writer = cv2.VideoWriter(str(out_path),
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (w, h))
        print(f"  writing annotated video -> {out_path}")

    timings = []
    n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        dets, t = det.infer(frame, conf_th, iou_th)
        timings.append(t["total_ms"])
        out = draw(frame.copy(), dets)
        if writer:
            writer.write(out)
        if show:
            cv2.imshow("detector", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
        if n % 30 == 0:
            avg = sum(timings[-30:]) / min(len(timings), 30)
            print(f"  frame {n}: {summarize(dets)} | avg total/frame = {avg:.1f}ms ({1000/avg:.1f} fps)")
        if max_frames and n >= max_frames:
            break

    cap.release()
    if writer: writer.release()
    if timings:
        avg = sum(timings) / len(timings)
        print(f"\n--- {n} frames processed ---")
        print(f"avg total/frame: {avg:.1f}ms  ({1000/avg:.1f} fps)")
        print(f"min: {min(timings):.1f}ms  max: {max(timings):.1f}ms")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="picoVision-LE — ncnn inference test")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=str, help="path to a single image")
    src.add_argument("--dir",   type=str, help="folder of images")
    src.add_argument("--video", type=str, help="path to a video file")
    src.add_argument("--rtsp",  type=str, help="RTSP URL")
    src.add_argument("--webcam", action="store_true", help="use webcam 0")

    p.add_argument("--param", default=DEFAULT_PARAM)
    p.add_argument("--bin",   default=DEFAULT_BIN)
    p.add_argument("--conf",  type=float, default=0.30, help="confidence threshold")
    p.add_argument("--iou",   type=float, default=0.5,  help="NMS IoU threshold")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--show",  action="store_true", help="open a preview window")
    p.add_argument("--save",  type=str, default=None,
                   help="write annotated outputs to this folder")
    p.add_argument("--max-frames", type=int, default=None,
                   help="stop video after N frames")
    args = p.parse_args()

    # Re-load class metadata from the actual param path (may differ from DEFAULT_PARAM)
    global CLASS_NAMES, NUM_CLASSES, INPUT_SIZE, INPUT_CHANNELS, CLASS_COLORS
    CLASS_NAMES, NUM_CLASSES, INPUT_SIZE, INPUT_CHANNELS = _load_classes_metadata(args.param)
    CLASS_COLORS = _make_color_palette(NUM_CLASSES)
    print(f"Classes ({NUM_CLASSES}): {CLASS_NAMES}")

    print(f"Loading model: {args.param}")
    det = Detector(args.param, args.bin, num_threads=args.threads)
    print(f"Conf threshold: {args.conf}  NMS IoU: {args.iou}\n")

    # Warm-up: first inference is always slow (lazy kernel init)
    warmup = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    print("Warming up... ", end="", flush=True)
    _, tw = det.infer(warmup, args.conf, args.iou)
    print(f"first run = {tw['total_ms']:.1f}ms")
    _, tw = det.infer(warmup, args.conf, args.iou)
    print(f"second run = {tw['total_ms']:.1f}ms (use this as the realistic baseline)\n")

    if args.image:
        run_on_image(det, Path(args.image), args.conf, args.iou, args.show, args.save)
    elif args.dir:
        for p_ in iter_images_in_dir(args.dir):
            if run_on_image(det, p_, args.conf, args.iou, args.show, args.save) == "quit":
                break
    elif args.video:
        run_on_video(det, args.video, args.conf, args.iou, args.show, args.save, args.max_frames)
    elif args.rtsp:
        run_on_video(det, args.rtsp, args.conf, args.iou, args.show, args.save, args.max_frames)
    elif args.webcam:
        run_on_video(det, 0, args.conf, args.iou, args.show, args.save, args.max_frames)

    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()