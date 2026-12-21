"""Frozen MobileNetV3-Large (IMAGENET1K_V2) 960-d pooled features (avgpool output, before the classifier)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import mobilenet_v3_large

from har.model import WEIGHTS
from har.preprocess import Mode, prepare, to_normalized_tensor


def backbone() -> nn.Module:
    net = mobilenet_v3_large(weights=WEIGHTS)
    return nn.Sequential(net.features, net.avgpool, nn.Flatten()).eval()


@torch.no_grad()
def extract(rows: Sequence[dict[str, str]], image_root: Path, boxes: dict[str, tuple[float, float, float, float]],
            mode: Mode, device: torch.device, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """(features, features of the horizontally flipped image), each [len(rows), 960], deterministic preprocessing."""
    model = backbone().to(device)
    plain, flipped = [], []
    for start in range(0, len(rows), batch_size):
        xs, xf = [], []
        for r in rows[start:start + batch_size]:
            with Image.open(image_root / r["class"] / f"{int(r['coco_id']):012d}.jpg") as img:
                small = prepare(img, boxes.get(r["coco_id"]), mode)
            xs.append(to_normalized_tensor(small))
            xf.append(to_normalized_tensor(ImageOps.mirror(small)))
        plain.append(model(torch.stack(xs).to(device)).cpu().numpy())
        flipped.append(model(torch.stack(xf).to(device)).cpu().numpy())
    return np.concatenate(plain), np.concatenate(flipped)
