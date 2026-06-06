"""Export trained model to ncnn via PNNX.

PNNX replaces the old onnx2ncnn path. It takes a TorchScript model and emits
ncnn .param/.bin files directly. The conversion is cleaner because PNNX
understands PyTorch ops natively, instead of round-tripping through ONNX.

Also writes a classes.json sidecar next to the exported model files. This
file carries the class names, input size, and stride so that standalone
inference scripts (test_model.py, ncnn_engine.py) can load it without
depending on the training codebase.

Usage:
    python export_pnnx.py            # exports FP and QAT models
    python export_pnnx.py --skip-qat # FP only
"""
import argparse
import json
import subprocess
from pathlib import Path

import torch
import torch.nn as nn

import config as C
from model import build_model


def trace_and_save(model, output_path: Path):
    """TorchScript-trace the model and save."""
    model.eval().cpu()
    dummy = torch.randn(1, C.INPUT_CHANNELS, C.INPUT_SIZE, C.INPUT_SIZE)
    traced = torch.jit.trace(model, dummy)
    traced.save(str(output_path))
    print(f"  Traced TorchScript -> {output_path}")
    return dummy


def run_pnnx(pt_path: Path, input_shape):
    """Run pnnx on a traced .pt file. Produces .ncnn.param and .ncnn.bin."""
    # PNNX expects inputshape like '[1,3,320,320]' (no spaces).
    shape_str = "[" + ",".join(str(s) for s in input_shape) + "]"
    cmd = ["pnnx", str(pt_path), f"inputshape={shape_str}"]
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("  PNNX stdout:", result.stdout)
        print("  PNNX stderr:", result.stderr)
        raise RuntimeError("pnnx failed")
    print(result.stdout.split("\n")[-3:])  # tail of pnnx output


def export_fp(fp_ckpt: Path):
    print("=== Exporting FP32 model via PNNX ===")
    model = build_model()
    ckpt = torch.load(fp_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])

    pt_path = C.EXPORT_DIR / "detector_fp32.pt"
    trace_and_save(model, pt_path)
    run_pnnx(pt_path, [1, C.INPUT_CHANNELS, C.INPUT_SIZE, C.INPUT_SIZE])


def export_qat(qat_ckpt: Path):
    print("\n=== Exporting QAT model via PNNX ===")
    model = build_model()
    model.eval()
    model.fuse_model()
    model.train()

    from torch.ao.quantization import prepare_qat
    from train import get_ncnn_qat_qconfig
    model.qconfig = get_ncnn_qat_qconfig()
    prepare_qat(model, inplace=True)
    model.eval()

    ckpt = torch.load(qat_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"  Loaded QAT checkpoint from {qat_ckpt}")

    # Strip the fake-quant ops so the traced graph is plain float
    for name, module in model.named_modules():
        if hasattr(module, "activation_post_process"):
            module.activation_post_process = nn.Identity()
        if hasattr(module, "weight_fake_quant"):
            module.weight_fake_quant = nn.Identity()
    model.quant = nn.Identity()
    model.dequant_cls = nn.Identity()
    model.dequant_reg = nn.Identity()
    model.dequant_obj = nn.Identity()

    pt_path = C.EXPORT_DIR / "detector_qat.pt"
    trace_and_save(model, pt_path)
    run_pnnx(pt_path, [1, C.INPUT_CHANNELS, C.INPUT_SIZE, C.INPUT_SIZE])


def save_classes_metadata(export_dir: Path):
    """Write classes.json alongside the exported model files.

    Inference scripts (test_model.py, ncnn_engine.py) load this file to get
    class names without depending on the training codebase.
    """
    meta = {
        "class_names": C.CLASS_NAMES,
        "num_classes": C.NUM_CLASSES,
        "input_size": C.INPUT_SIZE,
        "input_channels": C.INPUT_CHANNELS,
        "stride": C.STRIDE,
    }
    path = export_dir / "classes.json"
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Saved class metadata -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp-ckpt", default=str(C.CKPT_DIR / "fp_best.pt"))
    parser.add_argument("--qat-ckpt", default=str(C.CKPT_DIR / "qat_best.pt"))
    parser.add_argument("--skip-qat", action="store_true")
    args = parser.parse_args()

    export_fp(Path(args.fp_ckpt))

    if not args.skip_qat and Path(args.qat_ckpt).exists():
        export_qat(Path(args.qat_ckpt))

    save_classes_metadata(C.EXPORT_DIR)

    print("\n=== PNNX output files ===")
    for p in sorted(C.EXPORT_DIR.glob("*.ncnn.*")):
        print(f"  {p}")
    print(f"  {C.EXPORT_DIR / 'classes.json'}")

    print("\n=== Next steps for INT8 ===")
    print("PNNX produces FP32 ncnn .param/.bin. To get INT8:")
    print()
    print("# 1. Make an image list for ncnn2table calibration (~100 representative images):")
    print(f"#    find /path/to/train/images -name '*.jpg' | shuf | head -100 > calib_list.txt")
    print()
    print("# 2. Generate calibration table using ncnn's own calibrator:")
    print(f"#    ncnn2table {C.EXPORT_DIR}/detector_qat.ncnn.param \\")
    print(f"#               {C.EXPORT_DIR}/detector_qat.ncnn.bin \\")
    print(f"#               calib_list.txt {C.EXPORT_DIR}/detector.table \\")
    norm = ",".join([f"{1/255.0:.6f}"] * C.INPUT_CHANNELS)
    mean = ",".join(["0"] * C.INPUT_CHANNELS)
    print(f"#               mean=[{mean}] norm=[{norm}] \\")
    print(f"#               shape=[{C.INPUT_SIZE},{C.INPUT_SIZE},{C.INPUT_CHANNELS}] \\")
    print(f"#               pixel=RGB thread=4 method=kl")
    print()
    print("# 3. Quantize to INT8:")
    print(f"#    ncnn2int8 {C.EXPORT_DIR}/detector_qat.ncnn.param \\")
    print(f"#              {C.EXPORT_DIR}/detector_qat.ncnn.bin \\")
    print(f"#              {C.EXPORT_DIR}/detector_int8.param \\")
    print(f"#              {C.EXPORT_DIR}/detector_int8.bin \\")
    print(f"#              {C.EXPORT_DIR}/detector.table")


if __name__ == "__main__":
    main()
