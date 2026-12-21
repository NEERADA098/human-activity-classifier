"""PyTorch Dataset over data/manifests/splits.csv. Images are only opened in __getitem__, never in __init__."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset

from har.preprocess import Mode, preprocess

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
                 box_csvs: Sequence[Path] = ()) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        with splits_csv.open(newline="") as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        self.image_root = image_root
        self.mode = mode
        self.boxes = load_boxes(box_csvs) if mode == "crop" else {}
        missing = [r["coco_id"] for r in self.rows if mode == "crop" and r["coco_id"] not in self.boxes]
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
            x = preprocess(img, self.boxes.get(r["coco_id"]), self.mode)
        return x, LABELS[r["class"]], r["coco_id"]
