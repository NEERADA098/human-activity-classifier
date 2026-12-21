"""Person detection for crop mode (docs/DECISIONS.md, D8 addendum): torchvision COCO detectors + prominent-person policy."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torchvision.models import detection as tvd

PERSON = 1  # COCO category id of "person" in torchvision detection outputs
CHOSEN = "fasterrcnn_mobilenet_v3_large_320_fpn"  # by the D8 addendum rule (experiments/detector_comparison.md)
CANDIDATES: dict[str, tuple[Callable[..., nn.Module], Any]] = {
    "ssdlite320_mobilenet_v3_large": (tvd.ssdlite320_mobilenet_v3_large, tvd.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1),
    "fasterrcnn_mobilenet_v3_large_320_fpn": (tvd.fasterrcnn_mobilenet_v3_large_320_fpn,
                                              tvd.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1),
    "fasterrcnn_mobilenet_v3_large_fpn": (tvd.fasterrcnn_mobilenet_v3_large_fpn,
                                          tvd.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1),
}

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def load_detector(name: str, device: torch.device) -> nn.Module:
    builder, weights = CANDIDATES[name]
    return builder(weights=weights).eval().to(device)


def weights_file(name: str) -> Path:
    url = CANDIDATES[name][1].url
    return Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rgb_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 RGB -> float [3, H, W] in 0..1 (the detectors normalise and resize internally)."""
    return torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).permute(2, 0, 1).float().div_(255)


@torch.no_grad()
def detect_persons(model: nn.Module, image: torch.Tensor, conf: float = 0.5) -> list[tuple[Box, float]]:
    """Person detections with score >= conf for one image tensor [3, H, W] in 0..1 (moved to the model's device)."""
    device = next(model.parameters()).device
    out = model([image.to(device)])[0]
    keep = (out["labels"] == PERSON) & (out["scores"] >= conf)
    boxes, scores = out["boxes"][keep].cpu().tolist(), out["scores"][keep].cpu().tolist()
    return [(tuple(b), float(s)) for b, s in zip(boxes, scores)]  # type: ignore[misc]


def prominent(dets: list[tuple[Box, float]]) -> Box | None:
    """Highest score x box area; None if there is no detection."""
    if not dets:
        return None
    return max(dets, key=lambda d: d[1] * max(0.0, d[0][2] - d[0][0]) * max(0.0, d[0][3] - d[0][1]))[0]


def iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def xywh_to_xyxy(b: tuple[float, float, float, float]) -> Box:
    return (b[0], b[1], b[0] + b[2], b[1] + b[3])


def xyxy_to_xywh(b: Box) -> tuple[float, float, float, float]:
    return (b[0], b[1], b[2] - b[0], b[3] - b[1])
