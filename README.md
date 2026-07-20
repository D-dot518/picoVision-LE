# picoVision-LE

A compact, fast object detector designed for INT8 deployment on low-power CPUs (ARM Cortex-A7 / A53 at ~1 GHz, x86 SSE4.2). **LE** stands for *Low End* — built to run efficiently on old hardware without sacrificing accuracy. Accepts any COCO-format dataset — classes are auto-detected from the annotation JSON.

> **Performance** — using the INT8 ncnn model via the provided inference engine, picoVision-LE achieves around **20 ms per frame** on an **RK3328** (ARM Cortex-A53) and on an **Intel Core i3 (2nd gen)**. Note: COCO mAP was not benchmarked because training was done on a 6 GB RTX 3050, which is too memory-constrained for the full COCO dataset. Accuracy on custom datasets is solid for a model of this size.

## Architecture

- **Backbone**: 4-stage convolutional backbone, stride 16, channels `[16, 32, 48, 96]`. The stem and stage 0 use dense 3×3 convs; **stages 1–3 use depthwise-separable blocks** (3×3 depthwise + 1×1 pointwise). This cuts the deep-stage MACs ~6–8× — roughly **2.5× less total compute** than the all-dense design — which is the main win on a 1 GHz Cortex-A7/A53. Set `SEPARABLE_FROM_STAGE` in `config.py` to shift the dense/separable boundary.
- **Head**: Decoupled head with three branches — classification, regression (l/t/r/b), and objectness. Kept **dense** on purpose (localization quality is precision-sensitive).
- **Detection style**: Anchor-free, FCOS-style center sampling
- **Losses**: Sigmoid focal loss (classification) · GIoU (regression) · BCE (objectness)
- **Training**: Two-stage — FP32 pretraining followed by QAT. The QAT qconfig uses **symmetric per-channel weight quantization**, which is what keeps the depthwise layers precise under INT8.
- **Deployment**: Exported to ncnn (via PNNX) for INT8 CPU inference, and to RKNN for the RK3588 NPU.

> **Note:** the depthwise-separable backbone is an architecture change from earlier all-dense checkpoints. Existing `.pt` checkpoints will not load — retrain the FP + QAT stages.

## Requirements

Install Python dependencies:

```bash
pip install -r requirements.txt
```

The export pipeline also requires the **pnnx** binary. Download it from the [PNNX releases page](https://github.com/pnnx/pnnx/releases) and place it on your `PATH`.

## Dataset Format

The project uses the standard COCO annotation format. Expected directory layout:

```text
YOUR_DATASET_FOLDER/
  train/
    _annotations.coco.json
    image1.jpg
    image2.jpg
    ...
  valid/
    _annotations.coco.json
    image1.jpg
    ...
  test/          (optional)
    _annotations.coco.json
    ...
```

Classes are **auto-detected** from `train/_annotations.coco.json` at import time. Categories are sorted by their COCO `id` and mapped to contiguous 0-indexed class indices. You do not need to edit any class lists manually.

Roboflow, CVAT, Label Studio, and most annotation tools can export in this format directly.

## Configuration

Open `config.py` and set your dataset root:

```python
DATA_ROOT = Path("./YOUR_DATASET_FOLDER")
```

That is the only required change. Everything else — class names, class count, category ID mapping — is derived automatically from the COCO JSON.

Optional settings you may want to adjust:

| Setting | Default | Description |
| --- | --- | --- |
| `INPUT_CHANNELS` | `3` | `3` for RGB, `1` for grayscale |
| `BATCH_SIZE` | `32` | Reduce if you run out of GPU memory |
| `EPOCHS_FP` | `80` | FP32 pretraining epochs |
| `EPOCHS_QAT` | `15` | QAT fine-tuning epochs |
| `DEVICE` | `"cuda"` | `"cpu"` if no GPU |
| `CONF_THRESHOLD` | `0.30` | Detection confidence threshold |
| `NMS_IOU_THRESHOLD` | `0.5` | NMS IoU threshold |

## Training

Run the full two-stage training pipeline (FP32 → QAT):

```bash
python train.py
```

**Options:**

```bash
# FP32 pretraining only (no QAT)
python train.py --skip-qat

# Skip FP32 stage, jump straight to QAT from an existing checkpoint
python train.py --resume-fp runs/checkpoints/fp_best.pt
```

Checkpoints are saved to `runs/checkpoints/`:

- `fp_best.pt` — best FP32 model (by validation loss)
- `fp_epoch_NNN.pt` — checkpoint after each FP32 epoch
- `qat_best.pt` — best QAT model
- `qat_epoch_NNN.pt` — checkpoint after each QAT epoch

## Export to ncnn

After training, export the model to ncnn format:

```bash
python export_pnnx.py
```

This produces in `runs/export/`:

- `detector_fp32.pt` + `detector_fp32.ncnn.param` + `detector_fp32.ncnn.bin` — FP32 model
- `detector_qat.pt` + `detector_qat.ncnn.param` + `detector_qat.ncnn.bin` — QAT model (better quality)
- `classes.json` — class names and model metadata (used by inference scripts)

**Options:**

```bash
python export_pnnx.py --skip-qat           # FP32 only
python export_pnnx.py --fp-ckpt path/to/fp_best.pt
python export_pnnx.py --qat-ckpt path/to/qat_best.pt
```

### INT8 Quantization (optional, for maximum CPU performance)

After PNNX export, use ncnn's calibration tools to produce an INT8 model:

```bash
# 1. Build a calibration image list (~100 representative training images)
find YOUR_DATASET_FOLDER/train -name "*.jpg" | shuf | head -100 > calib_list.txt

# 2. Generate the calibration table
ncnn2table runs/export/detector_qat.ncnn.param \
           runs/export/detector_qat.ncnn.bin \
           calib_list.txt runs/export/detector.table \
           mean=[0,0,0] norm=[0.003922,0.003922,0.003922] \
           shape=[320,320,3] pixel=RGB thread=4 method=kl

# 3. Quantize to INT8
ncnn2int8 runs/export/detector_qat.ncnn.param \
          runs/export/detector_qat.ncnn.bin \
          runs/export/detector_int8.param \
          runs/export/detector_int8.bin \
          runs/export/detector.table
```

## Inference

### PyTorch diagnostic (verify training worked)

Tests the original PyTorch model directly — no ncnn, no quantization. Use this first to confirm the model learned correctly before going through the export chain.

```bash
python diagnose.py --image path/to/test.jpg
python diagnose.py --image path/to/test.jpg --ckpt runs/checkpoints/fp_best.pt --no-qat
python diagnose.py --image path/to/test.jpg --ckpt runs/checkpoints/qat_best.pt
```

If detections look correct here but not after export, the bug is in the deployment chain. If they look wrong here, fix training first.

### ncnn inference (standalone test)

Tests the exported ncnn model on various input sources:

```bash
# Single image
python test_model.py --image path/to/img.jpg --show

# Folder of images
python test_model.py --dir path/to/folder --save output/

# Video file
python test_model.py --video path/to/video.mp4 --show --save output/

# RTSP stream
python test_model.py --rtsp rtsp://user:pass@ip/stream --show

# Webcam
python test_model.py --webcam --show
```

**Options:**

```bash
--param   Path to .ncnn.param file (default: runs/export/detector_qat.ncnn.param)
--bin     Path to .ncnn.bin file   (default: runs/export/detector_qat.ncnn.bin)
--conf    Confidence threshold (default: 0.30)
--iou     NMS IoU threshold (default: 0.5)
--threads Number of CPU threads (default: 4)
--show    Open a preview window
--save    Save annotated output to this folder
```

Class names are loaded automatically from `classes.json` next to the `.param` file.

### Production engine — multiple concurrent camera streams

Both engines (`ncnn_engine.py` for CPU, `infer_rknn.py` for the RK3588 NPU) expose the same async, multi-stream API built around a **fair, latest-frame-wins scheduler**:

- Each camera uses a distinct `stream_id`. Only that camera's **newest** frame is kept — if frames arrive faster than they're processed, stale ones are dropped (their `Future` resolves to `[]`) so you never build a backlog on live video.
- Streams are served **round-robin**, so a fast camera can't starve a slow one.
- The ncnn engine shares one `Net` across a pool of `NCNN_WORKERS` threads (one single-threaded inference each — the right split for multi-camera throughput). The RKNN engine holds one `RKNNLite` context **per NPU core** (RK3588 has 3), running up to 3 inferences in parallel.

**Async (non-blocking) — one camera per stream:**

```python
from ncnn_engine import NcnnDetector       # or: from infer_rknn import RknnDetector

det = NcnnDetector()                        # RknnDetector("detector.rknn", "classes.json")

def on_detections(stream_id, dets):
    ...  # runs on a worker thread; keep it fast

det.submit(frame, stream_id="cam-3", callback=on_detections)   # returns immediately
# dets: [{'bbox': [x1, y1, x2, y2], 'score': float, 'cls_name': str}, ...]
```

**Blocking — safe to call concurrently from per-stream threads** (each call gets a unique internal id, so concurrent callers never drop one another):

```python
dets = det.infer(frame)                     # blocks for this frame's result

# Legacy drop-in still works:
from ncnn_engine import _frcnn_infer
dets = _frcnn_infer(frame)
```

Override ncnn model paths / tuning via environment variables:

```bash
export NCNN_PARAM_PATH=/path/to/detector_int8.param
export NCNN_BIN_PATH=/path/to/detector_int8.bin
export NCNN_CONF_THRESHOLD=0.35
export NCNN_NMS_IOU=0.5
export NCNN_WORKERS=4          # worker threads (default: CPU cores)
export NCNN_INFER_THREADS=1    # threads per inference (raise only for single-stream latency)
```

## Project Structure

```text
config.py          — Central configuration (set DATA_ROOT here)
model.py           — Detector, Backbone, DetectionHead
dataset.py         — CocoDataset loader + augmentations
loss.py            — Focal loss, GIoU, objectness (FCOS-style)
train.py           — Two-stage training: FP32 + QAT
export_pnnx.py     — Export to ncnn via PNNX + writes classes.json
diagnose.py        — PyTorch model diagnostic (bypasses ncnn)
test_model.py      — Standalone ncnn inference (image/video/RTSP/webcam)
ncnn_engine.py     — Threaded production inference engine
requirements.txt   — Python dependencies
runs/
  checkpoints/     — Saved model checkpoints
  export/          — Exported ncnn model files + classes.json
  logs/            — Training logs
```
