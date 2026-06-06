"""End-to-end diagnostic for the trained detector.

Tests the ORIGINAL PyTorch FP32 model on an image, bypassing all of:
  - PNNX conversion
  - ncnn loading
  - INT8 quantization

If detection works here, the model trained correctly and the bug is in the
deployment chain. If detection FAILS here, fix training first.

Usage:
    python diagnose.py --image path/to/test.jpg
    python diagnose.py --image path/to/test.jpg --ckpt runs/checkpoints/qat_best.pt
    python diagnose.py --image path/to/test.jpg --ckpt runs/checkpoints/fp_best.pt --no-qat

The script prints raw tensor stats at each stage so you can see exactly
where the values look wrong.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from model import build_model


def load_model(ckpt_path, is_qat):
    """Build model, optionally apply QAT structure, load weights."""
    model = build_model()
    model.eval()
    model.fuse_model()

    if is_qat:
        # QAT checkpoints have fake-quant ops baked in; need the structure to load
        model.train()
        from torch.ao.quantization import prepare_qat
        from train import get_ncnn_qat_qconfig
        model.qconfig = get_ncnn_qat_qconfig()
        prepare_qat(model, inplace=True)
        model.eval()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded checkpoint: {ckpt_path} (val={ckpt.get('val', 'unknown'):.4f})")

    if is_qat:
        # Strip fake-quant for clean inference (matches deploy-time behavior)
        for name, module in model.named_modules():
            if hasattr(module, "activation_post_process"):
                module.activation_post_process = nn.Identity()
            if hasattr(module, "weight_fake_quant"):
                module.weight_fake_quant = nn.Identity()
        model.quant = nn.Identity()
        model.dequant_cls = nn.Identity()
        model.dequant_reg = nn.Identity()
        model.dequant_obj = nn.Identity()

    return model


def preprocess(img_path, channels):
    """Load + preprocess EXACTLY as dataset.py does during training."""
    if channels == 1:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    assert img is not None, f"failed to load {img_path}"

    orig_h, orig_w = img.shape[:2]
    img_resized = cv2.resize(img, (C.INPUT_SIZE, C.INPUT_SIZE), interpolation=cv2.INTER_LINEAR)

    if channels == 1:
        t = torch.from_numpy(img_resized).float().unsqueeze(0) / 255.0
    else:
        t = torch.from_numpy(img_resized.transpose(2, 0, 1)).float() / 255.0
    return t.unsqueeze(0), orig_w, orig_h


def decode(cls_out, reg_out, obj_out, orig_w, orig_h, conf_th, iou_th):
    """Decode head outputs to detections."""
    # All inputs are torch tensors with shape [1, C, H, W]
    _, _, gh, gw = cls_out.shape
    assert gh == gw
    grid_size = gh
    stride = C.INPUT_SIZE // grid_size

    cls_logits = cls_out[0].cpu().numpy()        # [4, H, W]
    reg_pred   = reg_out[0].cpu().numpy()        # [4, H, W]
    obj_logits = obj_out[0].cpu().numpy()        # [1, H, W]

    print(f"\n[decode] grid={grid_size}x{grid_size}, stride={stride}")
    print(f"  cls logits: shape={cls_logits.shape} min={cls_logits.min():.3f} max={cls_logits.max():.3f}")
    print(f"  reg pred:   shape={reg_pred.shape} min={reg_pred.min():.3f} max={reg_pred.max():.3f}")
    print(f"  obj logits: shape={obj_logits.shape} min={obj_logits.min():.3f} max={obj_logits.max():.3f}")

    # sigmoid
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))
    num_cls = cls_logits.shape[0]
    cls_p = sigmoid(cls_logits).reshape(num_cls, -1).T   # [G, NUM_CLASSES]
    obj_p = sigmoid(obj_logits).reshape(-1)               # [G]
    reg_p = reg_pred.reshape(4, -1).T                     # [G, 4]

    scores_all = cls_p * obj_p[:, None]             # [G, 4]
    best_cls = scores_all.argmax(axis=1)
    best_scr = scores_all.max(axis=1)

    print(f"  combined score range: min={best_scr.min():.3f} max={best_scr.max():.3f}")
    print(f"  cells with score > 0.5: {(best_scr > 0.5).sum()}/{len(best_scr)}")
    print(f"  cells with score > 0.3: {(best_scr > 0.3).sum()}/{len(best_scr)}")
    print(f"  cells with score > 0.1: {(best_scr > 0.1).sum()}/{len(best_scr)}")
    print(f"  cells with score > 0.01: {(best_scr > 0.01).sum()}/{len(best_scr)}")

    # Grid centers in 320x320 pixels
    ys, xs = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing="ij")
    grid_centers = np.stack([(xs + 0.5) * stride, (ys + 0.5) * stride], axis=-1).reshape(-1, 2)

    mask = best_scr >= conf_th
    if not mask.any():
        print(f"  No detections above {conf_th}")
        return [], best_scr, scores_all

    centers = grid_centers[mask]
    reg = reg_p[mask] * stride
    cls_idx = best_cls[mask]
    score = best_scr[mask]

    x1 = centers[:, 0] - reg[:, 0]
    y1 = centers[:, 1] - reg[:, 1]
    x2 = centers[:, 0] + reg[:, 2]
    y2 = centers[:, 1] + reg[:, 3]
    boxes_320 = np.stack([x1, y1, x2, y2], axis=1).clip(0, C.INPUT_SIZE)

    sx = orig_w / C.INPUT_SIZE
    sy = orig_h / C.INPUT_SIZE
    boxes = boxes_320.copy()
    boxes[:, [0, 2]] *= sx
    boxes[:, [1, 3]] *= sy

    # Simple NMS per class
    out = []
    for c in np.unique(cls_idx):
        m = cls_idx == c
        b = boxes[m]; s = score[m]
        # naive NMS
        idxs = s.argsort()[::-1]
        keep = []
        while len(idxs) > 0:
            i = idxs[0]
            keep.append(i)
            if len(idxs) == 1: break
            rest = idxs[1:]
            xx1 = np.maximum(b[i, 0], b[rest, 0])
            yy1 = np.maximum(b[i, 1], b[rest, 1])
            xx2 = np.minimum(b[i, 2], b[rest, 2])
            yy2 = np.minimum(b[i, 3], b[rest, 3])
            w = np.maximum(0, xx2 - xx1); h = np.maximum(0, yy2 - yy1)
            inter = w * h
            area_i = (b[i, 2]-b[i, 0]) * (b[i, 3]-b[i, 1])
            area_r = (b[rest, 2]-b[rest, 0]) * (b[rest, 3]-b[rest, 1])
            iou = inter / (area_i + area_r - inter + 1e-7)
            idxs = rest[iou <= iou_th]
        for k in keep:
            out.append((int(b[k, 0]), int(b[k, 1]), int(b[k, 2]), int(b[k, 3]),
                        float(s[k]), int(c)))
    return out, best_scr, scores_all


def _make_color_palette(n: int) -> dict:
    """Generate n perceptually-distinct BGR colors via HSV hue spacing."""
    import numpy as np
    palette = {}
    for i in range(n):
        hue = int(i * 180 / max(n, 1))
        bgr = cv2.cvtColor(np.uint8([[[hue, 200, 200]]]), cv2.COLOR_HSV2BGR)[0][0]
        palette[i] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return palette


def visualize(img_path, dets, output_path):
    img = cv2.imread(str(img_path))
    class_names = C.CLASS_NAMES
    colors = _make_color_palette(len(class_names))
    for (x1, y1, x2, y2, score, c) in dets:
        color = colors.get(c, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{class_names[c]} {score:.2f}"
        cv2.putText(img, label, (x1, max(y1-5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.imwrite(str(output_path), img)
    print(f"\nSaved annotated image -> {output_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="path to a test image")
    p.add_argument("--ckpt", default="runs/checkpoints/qat_best.pt",
                   help="checkpoint to test")
    p.add_argument("--no-qat", action="store_true",
                   help="checkpoint is FP (not QAT). Set this if testing fp_best.pt")
    p.add_argument("--conf", type=float, default=0.30)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--out", default="diagnose_out.jpg")
    args = p.parse_args()

    print("=" * 60)
    print("DIAGNOSTIC: PyTorch model -> raw inference -> decode")
    print("=" * 60)
    print(f"Config: INPUT_SIZE={C.INPUT_SIZE}, INPUT_CHANNELS={C.INPUT_CHANNELS}, "
          f"NUM_CLASSES={C.NUM_CLASSES}")
    print(f"Class names: {C.CLASS_NAMES}")
    print(f"Image: {args.image}")
    print()

    is_qat = not args.no_qat
    print(f"Loading model (QAT={'yes' if is_qat else 'no'})...")
    model = load_model(args.ckpt, is_qat=is_qat)

    print(f"\nPreprocessing image...")
    x, ow, oh = preprocess(args.image, C.INPUT_CHANNELS)
    print(f"  original size: {ow}x{oh}")
    print(f"  input tensor: shape={tuple(x.shape)} min={x.min():.3f} max={x.max():.3f} mean={x.mean():.3f}")

    print(f"\nRunning inference...")
    with torch.no_grad():
        cls_out, reg_out, obj_out = model(x)
    print(f"  cls output shape: {tuple(cls_out.shape)}")
    print(f"  reg output shape: {tuple(reg_out.shape)}")
    print(f"  obj output shape: {tuple(obj_out.shape)}")

    dets, best_scr, scores_all = decode(cls_out, reg_out, obj_out, ow, oh,
                                          args.conf, args.iou)

    print(f"\nDetections (conf >= {args.conf}): {len(dets)}")
    for d in dets[:20]:
        print(f"  cls={C.CLASS_NAMES[d[5]]:8s} score={d[4]:.3f} box=[{d[0]:4d},{d[1]:4d},{d[2]:4d},{d[3]:4d}]")
    if len(dets) > 20:
        print(f"  ... and {len(dets)-20} more")

    # Per-class score histogram
    print(f"\nPer-class max scores in this frame:")
    for c, name in enumerate(C.CLASS_NAMES):
        per_class = scores_all[:, c]
        print(f"  {name:8s}: max={per_class.max():.3f}  cells>0.1: {(per_class > 0.1).sum()}")

    visualize(args.image, dets, args.out)


if __name__ == "__main__":
    main()
