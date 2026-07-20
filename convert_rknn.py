"""Convert detector.onnx -> detector.rknn for RK3588 (Orange Pi 5 Pro / RK3588S).

Run on an x86_64 Linux PC, NOT on the Orange Pi. Install the toolkit:

    pip install rknn-toolkit2            # Python 3.8-3.12, x86_64 Linux
                                         # (v2.3+; pip install works since v2.2)

INT8 calibration:
  RKNN quantizes with its own PTQ, so supply ~100-300 representative images in
  dataset.txt (one image path per line). Draw them from your TRAINING images so
  the calibration distribution matches deployment:

    find /path/to/train -name '*.jpg' | shuf | head -200 > dataset.txt

Normalization MUST match training. dataset.py feeds pixel/255 on RGB with no
mean subtraction, so we bake mean=0 / std=255 into the model:
    RKNN computes (x - mean) / std = (x - 0) / 255 = x/255
This means the RKNN model expects RAW uint8 RGB [0,255] at inference time — the
NPU does the /255 internally. (See infer_rknn.py.)

Usage:
    python convert_rknn.py --onnx detector.onnx --out detector.rknn --dataset dataset.txt
    python convert_rknn.py --no-quant            # FP16 baseline for A/B accuracy check
"""
import argparse
from rknn.api import RKNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="detector.onnx")
    ap.add_argument("--out", default="detector.rknn")
    ap.add_argument("--dataset", default="dataset.txt",
                    help="calibration image list, one path per line")
    ap.add_argument("--channels", type=int, default=3,
                    help="set 1 if you trained grayscale (INPUT_CHANNELS=1)")
    ap.add_argument("--no-quant", action="store_true",
                    help="export FP16 (no INT8) — larger/slower, useful as accuracy baseline")
    ap.add_argument("--target", default="rk3588",
                    help="RK3588S on the Orange Pi 5 Pro uses target 'rk3588'")
    ap.add_argument("--mmse", action="store_true",
                    help="use mmse quant algorithm (slower build, often better accuracy)")
    args = ap.parse_args()

    mean = [[0] * args.channels]
    std = [[255] * args.channels]

    rknn = RKNN(verbose=True)
    rknn.config(
        mean_values=mean,
        std_values=std,
        target_platform=args.target,
        quantized_dtype="asymmetric_quantized-8",       # int8, RK3588 default
        quantized_algorithm="mmse" if args.mmse else "normal",
        optimization_level=3,
    )

    print("--> Loading ONNX")
    if rknn.load_onnx(model=args.onnx) != 0:
        raise SystemExit("load_onnx failed")

    print("--> Building")
    do_quant = not args.no_quant
    if rknn.build(do_quantization=do_quant,
                  dataset=args.dataset if do_quant else None) != 0:
        raise SystemExit("build failed")

    print("--> Exporting RKNN")
    if rknn.export_rknn(args.out) != 0:
        raise SystemExit("export_rknn failed")
    print(f"\nSaved -> {args.out}")

    # Optional: quick accuracy sanity check of quantization error per layer.
    # rknn.accuracy_analysis(inputs=['some_image.jpg'], target=None)

    rknn.release()


if __name__ == "__main__":
    main()
