"""Central configuration for picoVision-LE.

Classes are auto-detected from the COCO annotation JSON at import time —
you only need to set DATA_ROOT below. No manual class editing required.
"""
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Data — COCO format
# ---------------------------------------------------------------------------
# Expected layout:
#   DATA_ROOT/
#     train/
#       _annotations.coco.json    (annotations + images in same folder)
#       image1.jpg ...
#     valid/
#       _annotations.coco.json
#       *.jpg
#     test/                       (optional)
#
DATA_ROOT = Path("./YOUR_DATASET_FOLDER")
TRAIN_ANN = DATA_ROOT / "train" / "_annotations.coco.json"
VAL_ANN   = DATA_ROOT / "valid" / "_annotations.coco.json"
TRAIN_IMG_DIR = DATA_ROOT / "train"
VAL_IMG_DIR   = DATA_ROOT / "valid"

INPUT_SIZE = 320
INPUT_CHANNELS = 3              # set 3 for RGB, 1 for grayscale


def _load_classes_from_coco(ann_path: Path):
    """Read category metadata from a COCO JSON and build class mappings.

    Sorts categories by category_id (ascending) and maps them to contiguous
    0-indexed class indices. This is deterministic and handles non-contiguous
    COCO IDs (e.g. 1, 3, 7) without any manual configuration.

    Returns (class_names, num_classes, coco_id_to_class_idx).
    Returns ([], 0, {}) if the file does not exist yet.
    """
    if not ann_path.exists():
        print(f"[config] WARNING: annotation file not found at {ann_path}.")
        print(f"[config]   Set DATA_ROOT in config.py to your dataset folder.")
        return [], 0, {}
    try:
        with open(ann_path) as f:
            data = json.load(f)
    except Exception as e:
        print(f"[config] WARNING: could not parse {ann_path}: {e}")
        return [], 0, {}

    cats = sorted(data.get("categories", []), key=lambda c: c["id"])
    if not cats:
        print(f"[config] WARNING: no categories found in {ann_path}")
        return [], 0, {}

    class_names = [c["name"] for c in cats]
    mapping = {c["id"]: i for i, c in enumerate(cats)}
    print(f"[config] Auto-detected {len(class_names)} classes from {ann_path.name}: {class_names}")
    return class_names, len(cats), mapping


CLASS_NAMES, NUM_CLASSES, COCO_CATEGORY_ID_TO_CLASS = _load_classes_from_coco(TRAIN_ANN)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
BACKBONE_CHANNELS = [16, 32, 48, 96]
BACKBONE_BLOCKS   = [1, 2, 3, 3]
HEAD_CHANNELS = 64
REG_BRANCH_CHANNELS = 32
 
STRIDE = 16
GRID_SIZE = INPUT_SIZE // STRIDE   # 20
 
MAX_REG = 8.0    # in stride units, so up to 128px from grid center
 
# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
DEVICE = "cuda"
BATCH_SIZE = 32           # tune for 6GB VRAM
NUM_WORKERS = 4
EPOCHS_FP = 80
EPOCHS_QAT = 15
LR_FP = 1e-3
LR_QAT = 1e-4
WEIGHT_DECAY = 5e-4
WARMUP_EPOCHS = 3
USE_AMP = True
 
W_CLS = 1.0
W_REG = 2.0
W_OBJ = 2.0               # bumped from 1.0 to push obj logits harder
                          # (with binary 0/1 target, obj loss can reach near-zero
                          # on confident predictions, so we want strong gradient)
 
CENTER_RADIUS = 1.5
 
CONF_THRESHOLD = 0.30
NMS_IOU_THRESHOLD = 0.5
MAX_DETECTIONS = 100
 
# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
OUT_DIR = Path("./runs")
CKPT_DIR = OUT_DIR / "checkpoints"
EXPORT_DIR = OUT_DIR / "export"
LOG_DIR = OUT_DIR / "logs"
 
for d in (CKPT_DIR, EXPORT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)
 