"""Visual and numeric check of preprocessing on TRAIN images only (never val or test).

Saves outputs/figures/preprocess_check.png (git-ignored): per class, 12 random train images, crop mode in one row
and full mode in the row below, un-normalized for viewing. Prints shape, dtype, min, max, mean and std of one batch
of 32 random train images in each mode.

Usage (from repo root): .venv/bin/python scripts/check_preprocess.py
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.coco_dataset import LABELS, CocoStillDataset  # noqa: E402
from har.preprocess import denormalize  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
BOX_CSVS = [MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"]
SPLIT = "train"  # this script must never touch val or test
log = logging.getLogger("check_preprocess")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "figures" / "preprocess_check.png")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    ds = {m: CocoStillDataset(MANIFESTS / "splits.csv", SPLIT, ROOT / "data" / "raw" / "coco", m, BOX_CSVS)
          for m in ("crop", "full")}
    assert all(r["split"] == SPLIT for d in ds.values() for r in d.rows)
    rows = ds["crop"].rows
    rng = random.Random(args.seed)
    picks = {c: rng.sample([k for k, r in enumerate(rows) if r["class"] == c], args.per_class) for c in LABELS}

    fig, axes = plt.subplots(2 * len(LABELS), args.per_class, figsize=(args.per_class * 1.6, 2 * len(LABELS) * 1.8))
    for ax in axes.flat:
        ax.axis("off")
    for ci, cls in enumerate(LABELS):
        for j, k in enumerate(picks[cls]):
            for mi, mode in enumerate(("crop", "full")):
                x, label, coco_id = ds[mode][k]
                ax = axes[2 * ci + mi, j]
                ax.imshow(denormalize(x).permute(1, 2, 0).numpy())
                ax.set_title(f"{cls} {mode}\n{coco_id}", fontsize=6)
    fig.suptitle(f"Preprocessing check, TRAIN only, seed {args.seed}: crop (upper row) and full (lower row) per class "
                 "— research/educational use only, do not share", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    plt.close(fig)
    log.info("wrote %s", args.out.relative_to(ROOT))

    batch_idx = random.Random(args.seed).sample(range(len(rows)), args.batch)
    for mode in ("crop", "full"):
        xb = torch.stack([ds[mode][k][0] for k in batch_idx])
        labels = [ds[mode].rows[k]["class"] for k in batch_idx]
        log.info("%s batch: shape %s dtype %s min %.4f max %.4f mean %.4f std %.4f | per-channel mean %s | labels %s",
                 mode, tuple(xb.shape), xb.dtype, xb.min().item(), xb.max().item(), xb.mean().item(), xb.std().item(),
                 [round(v, 4) for v in xb.mean(dim=(0, 2, 3)).tolist()],
                 {c: labels.count(c) for c in LABELS})


if __name__ == "__main__":
    main()
