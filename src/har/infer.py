"""Load the final model (docs/DECISIONS.md, D8) and predict P(walking).

Two checkpoint formats in models/final/:
  "har_full_state_dict" (har_crop.pt): backbone + head weights; no download needed.
  "har_head_only" (har_full_head.pt): only the 960->1 head; the backbone is rebuilt from torchvision IMAGENET1K_V2
  (downloaded to the torch hub cache on first use).
Both carry a "config" dict (mode, threshold, margin, labels, chosen C, reference logits for a self-check).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from torch import nn
from torchvision.models import mobilenet_v3_large

from har.model import WEIGHTS
from har.preprocess import Mode, preprocess

FEATURE_DIM = 960


class HarClassifier(nn.Module):
    """Frozen MobileNetV3-Large features -> avgpool -> Linear(960, 1). forward() returns P(walking)."""

    def __init__(self, pretrained_backbone: bool = False, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        net = mobilenet_v3_large(weights=WEIGHTS if pretrained_backbone else None)
        self.features, self.avgpool = net.features, net.avgpool
        self.head = nn.Linear(FEATURE_DIM, 1)
        self.config: dict[str, Any] = dict(config or {})
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.avgpool(self.features(x)), 1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """[N, 3, 224, 224] normalized -> [N] logit of 'walking'."""
        return self.head(self.embed(x)).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[N, 3, 224, 224] normalized -> [N] probability of 'walking'."""
        return torch.sigmoid(self.logits(x))


def load_model(path: Path, mode: Mode) -> HarClassifier:
    """Rebuild the final model for `mode` ("crop" or "full") from a models/final checkpoint, in eval mode on CPU."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    if config["mode"] != mode:
        raise ValueError(f"{path} was fitted for mode {config['mode']!r}, not {mode!r}")
    if ckpt["format"] == "har_full_state_dict":
        model = HarClassifier(pretrained_backbone=False, config=config)
        model.load_state_dict(ckpt["state_dict"])
    elif ckpt["format"] == "har_head_only":
        if config["backbone_weights"] != WEIGHTS.name:
            raise ValueError(f"head expects backbone {config['backbone_weights']}, have {WEIGHTS.name}")
        model = HarClassifier(pretrained_backbone=True, config=config)
        model.head.load_state_dict(ckpt["head"])
    else:
        raise ValueError(f"unknown checkpoint format {ckpt['format']!r}")
    return model.eval()


@torch.no_grad()
def predict_image(model: HarClassifier, img: Image.Image, box: Sequence[float] | None = None) -> float:
    """P(walking) for one PIL image; `box` is the person box (x, y, w, h), required in crop mode."""
    x = preprocess(img, box, model.config["mode"], model.config["margin"]).unsqueeze(0)
    return float(model(x)[0])
