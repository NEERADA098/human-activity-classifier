"""Visual check of TRAIN augmentation in "crop" mode (train split only; val and test are never touched).

Saves outputs/figures/augment_check.png (git-ignored): 4 random train images (2 per class, seed 42), each shown
un-augmented and in 8 augmented versions.

Usage (from repo root): .venv/bin/python scripts/check_augment.py
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.coco_dataset import LABELS, CocoStillDataset  # noqa: E402
from har.preprocess import denormalize  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
BOX_CSVS = [MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"]
SPLIT = "train"  # never val or test
log = logging.getLogger("check_augment")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versions", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "figures" / "augment_check.png")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    def make(augment: bool) -> CocoStillDataset:
        return CocoStillDataset(MANIFESTS / "splits.csv", SPLIT, ROOT / "data" / "raw" / "coco", "crop", BOX_CSVS,
                                augment=augment, seed=args.seed)
    plain, aug = make(False), make(True)
    assert all(r["split"] == SPLIT for r in plain.rows)
    rng = random.Random(args.seed)
    picks = [k for c in LABELS for k in rng.sample([k for k, r in enumerate(plain.rows) if r["class"] == c], 2)]

    fig, axes = plt.subplots(len(picks), args.versions + 1, figsize=((args.versions + 1) * 1.7, len(picks) * 1.9))
    for row, k in enumerate(picks):
        x, _, coco_id = plain[k]
        axes[row, 0].imshow(denormalize(x).permute(1, 2, 0).numpy())
        axes[row, 0].set_title(f"{plain.rows[k]['class']} {coco_id}\noriginal", fontsize=6)
        for j in range(args.versions):
            axes[row, j + 1].imshow(denormalize(aug[k][0]).permute(1, 2, 0).numpy())
            axes[row, j + 1].set_title(f"aug {j + 1}", fontsize=6)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"Augmentation check, TRAIN only, crop mode, seed {args.seed} — research/educational use only, "
                 "do not share", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    plt.close(fig)
    log.info("wrote %s (%d images x %d augmented versions)", args.out.relative_to(ROOT), len(picks), args.versions)


if __name__ == "__main__":
    main()
