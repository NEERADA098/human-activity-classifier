"""Printed sanity report on real TRAIN images (val and test are not touched):
initial loss, overfitting 16 images for 100 steps, frozen BatchNorm unchanged, trainable parameter counts,
and refusal of the test split.

Usage (from repo root): .venv/bin/python scripts/sanity_check_model.py
"""
from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.model import ActivityNet, count_trainable  # noqa: E402
from har.train import Paths, RunConfig, check_split, make_dataset, pick_device, pos_weight_from, seed_everything  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
log = logging.getLogger("sanity")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed_everything(42)
    device = pick_device()
    paths = Paths(MANIFESTS / "splits.csv", ROOT / "data" / "raw" / "coco",
                  [MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"],
                  ROOT / "outputs" / "checkpoints", ROOT / "experiments" / "curves")
    ds = make_dataset(paths, "train", "crop", augment=False, seed=42)
    g = torch.Generator().manual_seed(42)
    idx = torch.randperm(len(ds), generator=g)[:32].tolist()
    items = [ds[i] for i in idx]
    x = torch.stack([it[0] for it in items]).to(device)
    y = torch.tensor([it[1] for it in items], dtype=torch.float32, device=device)
    log.info("device %s; batch of 32 train images (crop mode, no augmentation): %d walking", device, int(y.sum()))

    model = ActivityNet().to(device)
    pw = pos_weight_from(ds)
    with torch.no_grad():
        model.eval()
        logits = model(x)
        plain = nn.BCEWithLogitsLoss()(logits, y).item()
        weighted = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device))(logits, y).item()
    log.info("1. initial loss: unweighted %.4f (ln 2 = %.4f); with pos_weight %.4f: %.4f; logits min %.4f max %.4f",
             plain, math.log(2), pw, weighted, logits.min().item(), logits.max().item())

    head_params = sum(p.numel() for p in model.net.classifier.parameters())
    total = sum(p.numel() for p in model.parameters())
    log.info("2. parameters: total %d; trainable in head stage %d; classifier (head) %d; equal: %s", total,
             count_trainable(model), head_params, count_trainable(model) == head_params)
    probe = ActivityNet()
    probe.set_stage("finetune")
    log.info("   trainable in finetune stage %d (head + last 3 feature blocks %d)", count_trainable(probe),
             head_params + sum(p.numel() for p in probe.net.features[-3:].parameters()))

    before = {n: b.detach().cpu().clone() for n, b in model.net.features.named_buffers() if "running" in n}
    x16, y16 = x[:16], y[:16]
    model.train()
    opt = model.optimizer()
    crit = nn.BCEWithLogitsLoss()
    trace = {}
    for step in range(1, 101):
        opt.zero_grad()
        loss = crit(model(x16), y16)
        loss.backward()
        opt.step()
        if step in (1, 10, 25, 50, 75, 100):
            trace[step] = round(loss.item(), 4)
    model.eval()
    with torch.no_grad():
        final = crit(model(x16), y16).item()
    log.info("3. overfit 16 train images, head stage, 100 steps (unweighted BCE, train mode): %s; final eval-mode "
             "loss %.5f; below 0.05: %s", trace, final, final < 0.05)
    after = {n: b.detach().cpu() for n, b in model.net.features.named_buffers() if "running" in n}
    same = all(torch.equal(before[k], after[k]) for k in before)
    log.info("4. frozen backbone BatchNorm running_mean/var bit-identical after head training: %s (%d buffers)",
             same, len(before))
    for label, call in (("check_split('test')", lambda: check_split("test")),
                        ("RunConfig(val_split='test')", lambda: RunConfig("crop", "head", 42, val_split="test"))):
        try:
            call()
            log.info("5. %s: NOT refused", label)
        except ValueError as exc:
            log.info("5. %s refused: %s", label, exc)


if __name__ == "__main__":
    main()
