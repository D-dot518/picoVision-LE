"""COCO-format dataset loader for any COCO-annotated dataset.

Expects a standard COCO instances JSON:
  {
    "images":    [{"id", "file_name", "width", "height"}, ...],
    "annotations": [{"id", "image_id", "category_id", "bbox":[x,y,w,h], "area", "iscrowd"}, ...],
    "categories": [{"id", "name"}, ...]
  }

Boxes are in COCO format [x, y, w, h] (pixel coords of the original image).
We convert to xyxy and remap category_id -> contiguous 0-indexed class index
using COCO_CATEGORY_ID_TO_CLASS auto-built in config.py from the JSON.

Uses pycocotools for JSON loading (handles crowd annotations, missing fields, etc.).
"""
from pathlib import Path
from typing import List, Tuple
import random

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from pycocotools.coco import COCO

import config as C


class CocoDataset(Dataset):
    def __init__(self, ann_file: Path, img_dir: Path, augment: bool = True):
        self.img_dir = Path(img_dir)
        self.augment = augment

        print(f"Loading COCO annotations: {ann_file}")
        self.coco = COCO(str(ann_file))

        # Show category metadata so the user can verify the mapping
        cats = self.coco.loadCats(self.coco.getCatIds())
        print(f"  Categories in JSON: {[(c['id'], c['name']) for c in cats]}")
        print(f"  Mapping (cat_id -> class_idx): {C.COCO_CATEGORY_ID_TO_CLASS}")
        unknown = [c for c in cats if c["id"] not in C.COCO_CATEGORY_ID_TO_CLASS]
        if unknown:
            print(f"  WARNING: categories not in mapping (will be dropped): {unknown}")

        # Filter to only images that contain at least one annotation of our classes.
        # Keeping background-only images during training doesn't help an anchor-free
        # detector and slows things down.
        wanted_cat_ids = list(C.COCO_CATEGORY_ID_TO_CLASS.keys())
        img_ids_with_anns = set()
        for cat_id in wanted_cat_ids:
            img_ids_with_anns.update(self.coco.getImgIds(catIds=[cat_id]))
        self.img_ids = sorted(img_ids_with_anns)
        print(f"  {len(self.img_ids)} images with target-class annotations")

    def __len__(self):
        return len(self.img_ids)

    def _load_anns(self, img_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (boxes [N,4] xyxy, labels [N]) for one image. Filters out
        unwanted categories and crowd annotations."""
        ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=False)
        anns = self.coco.loadAnns(ann_ids)
        boxes, labels = [], []
        for a in anns:
            cat_id = a["category_id"]
            if cat_id not in C.COCO_CATEGORY_ID_TO_CLASS:
                continue
            x, y, w, h = a["bbox"]
            if w < 2 or h < 2:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(C.COCO_CATEGORY_ID_TO_CLASS[cat_id])
        return (
            np.array(boxes, dtype=np.float32).reshape(-1, 4),
            np.array(labels, dtype=np.int64),
        )

    def _augment(self, img: np.ndarray, boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = img.shape[:2]

        # Horizontal flip (50%)
        if random.random() < 0.5:
            img = img[:, ::-1].copy()
            if len(boxes):
                boxes = boxes.copy()
                x1 = boxes[:, 0].copy()
                boxes[:, 0] = w - boxes[:, 2]
                boxes[:, 2] = w - x1

        # Brightness/contrast jitter (mild — different from night sim)
        if random.random() < 0.5:
            alpha = 1.0 + (random.random() - 0.5) * 0.4   # 0.8 - 1.2
            beta = (random.random() - 0.5) * 30           # -15 to +15
            img = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)

        # Night simulation (30% chance, only applies to RGB)
        # Training data may be mostly daytime; this synthesizes night-like conditions
        # so the model generalizes to night deployment. Combines:
        #   1. Strong gamma > 1 (darkens highlights more than shadows -> compressed dynamic range)
        #   2. Global brightness drop
        #   3. Color cast: either warm (sodium-vapor street lighting) or cool (LED/moonlight)
        #   4. Sensor noise (high-ISO grain)
        if C.INPUT_CHANNELS == 3 and random.random() < 0.3:
            img = self._night_simulate(img)

        return img, boxes

    def _night_simulate(self, img: np.ndarray) -> np.ndarray:
        """Approximate the look of a daytime image captured at night.

        Done in float32 for numerical headroom, then clipped back to uint8.
        Order matters: gamma -> brightness -> color cast -> noise (noise is sensor-stage,
        comes after all the optical effects).
        """
        f = img.astype(np.float32) / 255.0

        # 1. Gamma: pulls midtones and highlights down hard
        gamma = random.uniform(2.0, 3.5)
        f = np.power(f, gamma)

        # 2. Global brightness scale
        f *= random.uniform(0.4, 0.7)

        # 3. Color cast — pick one of two lighting types
        if random.random() < 0.5:
            # Warm sodium-vapor (boost R/G, drop B)
            f[..., 0] *= random.uniform(1.0, 1.15)   # R
            f[..., 1] *= random.uniform(0.95, 1.05)  # G
            f[..., 2] *= random.uniform(0.6, 0.85)   # B
        else:
            # Cool LED / moonlight (boost B, drop R)
            f[..., 0] *= random.uniform(0.7, 0.9)    # R
            f[..., 1] *= random.uniform(0.85, 1.0)   # G
            f[..., 2] *= random.uniform(1.0, 1.15)   # B

        f = np.clip(f, 0, 1)

        # 4. Sensor noise — gaussian, slightly stronger in shadows
        # Realistic high-ISO noise has variance proportional to signal in shadows,
        # but uniform gaussian is a decent first-order approximation.
        noise_std = random.uniform(0.01, 0.04)
        noise = np.random.randn(*f.shape).astype(np.float32) * noise_std
        f = np.clip(f + noise, 0, 1)

        return (f * 255.0).astype(np.uint8)


    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        info = self.coco.loadImgs([img_id])[0]
        img_path = self.img_dir / info["file_name"]

        if C.INPUT_CHANNELS == 1:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        else:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img is None:
            raise RuntimeError(f"Failed to load {img_path}")

        orig_h, orig_w = img.shape[:2]
        boxes, labels = self._load_anns(img_id)

        if self.augment:
            img, boxes = self._augment(img, boxes)

        # Resize to INPUT_SIZE (stretch — fine for fixed cameras)
        img = cv2.resize(img, (C.INPUT_SIZE, C.INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        if len(boxes):
            sx = C.INPUT_SIZE / orig_w
            sy = C.INPUT_SIZE / orig_h
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, C.INPUT_SIZE)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, C.INPUT_SIZE)
            keep = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
            boxes = boxes[keep]
            labels = labels[keep]

        if C.INPUT_CHANNELS == 1:
            img_t = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        else:
            img_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        boxes_t = torch.from_numpy(boxes).float()
        labels_t = torch.from_numpy(labels).long()
        return img_t, boxes_t, labels_t


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    boxes = [b[1] for b in batch]
    labels = [b[2] for b in batch]
    return imgs, boxes, labels


def build_class_balanced_sample_weights(ds: 'CocoDataset') -> torch.Tensor:
    """Build per-image weights for a WeightedRandomSampler.

    For each image, weight is boosted by the inverse frequency of the rarest
    class it contains. This causes images with rare classes to be drawn
    ~5-15x more often, dramatically increasing the model's exposure to them
    per epoch without any other pipeline changes.
    """
    # Count class frequencies across the whole dataset
    class_counts = {i: 0 for i in range(C.NUM_CLASSES)}
    image_classes = []  # per-image set of class ids present
    for img_id in ds.img_ids:
        _, labels = ds._load_anns(img_id)
        cls_set = set(labels.tolist()) if len(labels) else set()
        image_classes.append(cls_set)
        for c in cls_set:
            class_counts[c] += 1

    print(f"[sampler] image counts per class: {class_counts}")
    # Per-class weight = 1 / sqrt(count). sqrt softens the boost so we don't
    # overwhelmingly upsample buses to the point of overfitting on their 68 images.
    cls_weight = {c: 1.0 / max(1, class_counts[c]) ** 0.5 for c in range(C.NUM_CLASSES)}
    print(f"[sampler] per-class weight: { {k: f'{v:.4f}' for k,v in cls_weight.items()} }")

    # Per-image weight = max of contained-class weights. Images with the rare
    # class get the boosted weight.
    weights = torch.zeros(len(ds))
    for i, cls_set in enumerate(image_classes):
        if cls_set:
            weights[i] = max(cls_weight[c] for c in cls_set)
        else:
            weights[i] = 1e-6   # near-zero so we essentially never sample empty images
    return weights


def build_train_dataset():
    return CocoDataset(C.TRAIN_ANN, C.TRAIN_IMG_DIR, augment=True)


def build_val_dataset():
    return CocoDataset(C.VAL_ANN, C.VAL_IMG_DIR, augment=False)