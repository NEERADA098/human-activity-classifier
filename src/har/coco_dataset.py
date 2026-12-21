"""PyTorch Dataset over data/manifests/splits.csv. Images are only opened in __getitem__, never in __init__.

Augmentation runs only for split "train" with augment=True; val and test always use the deterministic pipeline.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset

from har.augment import Augmenter
from har.preprocess import Mode, prepare, to_normalized_tensor

LABELS = {"standing": 0, "walking": 1}
SPLITS = ("train", "val", "test")


def load_boxes(paths: Sequence[Path]) -> dict[str, tuple[float, float, float, float]]:
    """coco_id -> COCO box (x, y, w, h) from selection CSVs with a space-separated 'bbox' column."""
    boxes: dict[str, tuple[float, float, float, float]] = {}
    for path in paths:
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                x, y, w, h = (float(v) for v in r["bbox"].split())
                boxes[r["coco_id"]] = (x, y, w, h)
    return boxes


class CocoStillDataset(Dataset[tuple[torch.Tensor, int, str]]):
    """Returns (tensor [3, 224, 224], label 0=standing / 1=walking, coco_id) for one split."""

    def __init__(self, splits_csv: Path, split: str, image_root: Path, mode: Mode = "crop",
                 box_csvs: Sequence[Path] = (), augment: bool = False, seed: int = 42) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        with splits_csv.open(newline="") as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        self.image_root = image_root
        self.mode = mode
        self.augmenter = Augmenter(seed) if augment and split == "train" else None
        needs_box = mode in ("crop", "crop_square")
        self.boxes = load_boxes(box_csvs) if needs_box else {}
        missing = [r["coco_id"] for r in self.rows if needs_box and r["coco_id"] not in self.boxes]
        if missing:
            raise ValueError(f"no box for {len(missing)} images, e.g. {missing[:3]}")

    def __len__(self) -> int:
        return len(self.rows)

    def path(self, i: int) -> Path:
        r = self.rows[i]
        return self.image_root / r["class"] / f"{int(r['coco_id']):012d}.jpg"

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, str]:
        r = self.rows[i]
        with Image.open(self.path(i)) as img:
            small = prepare(img, self.boxes.get(r["coco_id"]), self.mode)
        if self.augmenter is not None:
            small = self.augmenter(small)
        return to_normalized_tensor(small), LABELS[r["class"]], r["coco_id"]
