"""Export trained detector to ONNX for RKNN conversion (RK3588 / Orange Pi 5 Pro).

Path:  PyTorch checkpoint  ->  ONNX (this script)  ->  RKNN (convert_rknn.py)

RKNN does its OWN int8 quantization (PTQ with a calibration set), so we export a
*float* ONNX graph. For the QAT checkpoint we strip PyTorch's fake-quant ops
first (their scales were calibrated for ncnn, not RKNN, so they don't transfer —
but the QAT-tuned weights are still fine and slightly more quant-robust). The FP
checkpoint produces an essentially equivalent RKNN model and is simpler.

Run this in your TRAINING environment (needs torch + your repo).

Usage:
    python export_onnx.py                  # export qat_best.pt (default)
    python export_onnx.py --fp             # export fp_best.pt instead
    python export_onnx.py --ckpt path.pt   # explicit checkpoint
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn

import config as C
from model import build_model


def load_fp(ckpt_path: Path):
    model = build_model()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_qat(ckpt_path: Path):
    """Rebuild the QAT graph, load weights, then strip fake-quant so the exported
    ONNX is plain float conv/relu (same stripping logic as export_pnnx.py)."""
    model = build_model()
    model.eval()
    model.fuse_model()
    model.train()
    from torch.ao.quantization import prepare_qat
    from train import get_ncnn_qat_qconfig
    model.qconfig = get_ncnn_qat_qconfig()
    prepare_qat(model, inplace=True)
    model.eval()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])

    # Remove fake-quant -> plain float graph
    for _, module in model.named_modules():
        if hasattr(module, "activation_post_process"):
            module.activation_post_process = nn.Identity()
        if hasattr(module, "weight_fake_quant"):
            module.weight_fake_quant = nn.Identity()
    model.quant = nn.Identity()
    model.dequant_cls = nn.Identity()
    model.dequant_reg = nn.Identity()
    model.dequant_obj = nn.Identity()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp", action="store_true",
                    help="Export the FP checkpoint instead of the QAT one")
    ap.add_argument("--ckpt", default=None, help="Override checkpoint path")
    ap.add_argument("--out", default=str(C.EXPORT_DIR / "detector.onnx"))
    ap.add_argument("--opset", type=int, default=19,
                    help="rknn-toolkit2 recommends opset 19 for RK3588")
    args = ap.parse_args()

    if args.fp:
        ckpt = Path(args.ckpt) if args.ckpt else C.CKPT_DIR / "fp_best.pt"
        print(f"Loading FP checkpoint:  {ckpt}")
        model = load_fp(ckpt)
    else:
        ckpt = Path(args.ckpt) if args.ckpt else C.CKPT_DIR / "qat_best.pt"
        print(f"Loading QAT checkpoint: {ckpt}")
        model = load_qat(ckpt)

    dummy = torch.randn(1, C.INPUT_CHANNELS, C.INPUT_SIZE, C.INPUT_SIZE)

    with torch.no_grad():
        cls, reg, obj = model(dummy)
    print(f"  output shapes: cls={tuple(cls.shape)} "
          f"reg={tuple(reg.shape)} obj={tuple(obj.shape)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["images"],
        output_names=["cls", "reg", "obj"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes=None,          # fixed 1x3x320x320 — best for the NPU
    )
    print(f"\nSaved ONNX -> {out_path} (opset {args.opset})")
    print(f"Outputs (NCHW): cls[1,{C.NUM_CLASSES},{C.GRID_SIZE},{C.GRID_SIZE}]  "
          f"reg[1,4,{C.GRID_SIZE},{C.GRID_SIZE}]  obj[1,1,{C.GRID_SIZE},{C.GRID_SIZE}]")
    print("Next: copy detector.onnx + classes.json to your x86 PC and run convert_rknn.py")


if __name__ == "__main__":
    main()
