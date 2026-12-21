"""MobileNetV3-Large with a 1-logit head (logit > 0 means walking) and two training stages.

Backbone = model.net.features (17 blocks). Head = model.net.classifier: the pretrained Linear(960, 1280), Hardswish,
Dropout and a new Linear(1280, 1).
  stage "head":     backbone frozen; every backbone BatchNorm stays in eval mode, even in model.train().
  stage "finetune": additionally the last 3 feature blocks are trainable and their BatchNorm layers train normally.
"""
from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

WEIGHTS = MobileNet_V3_Large_Weights.IMAGENET1K_V2  # torchvision's DEFAULT for this model (see docs/DATA_SOURCES.md)
FINETUNE_BLOCKS = 3
Stage = Literal["head", "finetune"]


class ActivityNet(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.net = mobilenet_v3_large(weights=WEIGHTS if pretrained else None)
        last = self.net.classifier[-1]
        assert isinstance(last, nn.Linear)
        head = nn.Linear(last.in_features, 1)
        nn.init.normal_(head.weight, std=0.01)  # tiny logits at start: initial BCE loss close to ln 2 = 0.693
        nn.init.zeros_(head.bias)
        self.net.classifier[-1] = head
        self.stage: Stage = "head"
        self.set_stage("head")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.net.classifier.parameters())

    def finetune_blocks(self) -> nn.Module:
        return self.net.features[-FINETUNE_BLOCKS:]

    def set_stage(self, stage: Stage) -> None:
        if stage not in ("head", "finetune"):
            raise ValueError(f"unknown stage {stage!r}")
        self.stage = stage
        for p in self.net.features.parameters():
            p.requires_grad = False
        if stage == "finetune":
            for p in self.finetune_blocks().parameters():
                p.requires_grad = True
        for p in self.head_parameters():
            p.requires_grad = True
        self.train(self.training)  # re-apply the BatchNorm rule

    def train(self, mode: bool = True) -> "ActivityNet":
        super().train(mode)
        trainable_bn = {id(m) for m in self.finetune_blocks().modules()} if self.stage == "finetune" else set()
        for m in self.net.features.modules():
            if isinstance(m, nn.BatchNorm2d) and id(m) not in trainable_bn:
                m.eval()  # frozen BatchNorm: running mean/var never updated
        return self

    def optimizer(self, head_lr: float = 1e-3, backbone_lr: float = 1e-4,
                  weight_decay: float = 1e-4) -> torch.optim.AdamW:
        groups = [{"params": self.head_parameters(), "lr": head_lr}]
        if self.stage == "finetune":
            groups.append({"params": list(self.finetune_blocks().parameters()), "lr": backbone_lr})
        return torch.optim.AdamW(groups, weight_decay=weight_decay)


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
