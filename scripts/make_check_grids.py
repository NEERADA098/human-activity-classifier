"""Visual check: a grid of the middle frame of N randomly chosen clips per class. Clips are only read.

Usage (from repo root): .venv/bin/python scripts/make_check_grids.py --classes stand walk
Outputs outputs/figures/<class>_check.png. These images contain HMDB51 frames: do not commit or share them.
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "raw_files.csv"
FIG_DIR = ROOT / "outputs" / "figures"
log = logging.getLogger("grids")


def middle_frame(path: Path) -> tuple[object, int, int]:
    """Return (RGB frame, index read, frame count). Reads sequentially: seeking in AVI can be inexact."""
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target = max(0, n // 2)
        frame, idx = None, -1
        while idx < target:
            ok, f = cap.read()
            if not ok:
                break
            frame, idx = f, idx + 1
        if frame is None:
            raise RuntimeError(f"could not read any frame from {path}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), idx, n
    finally:
        cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=["stand", "walk"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cols", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = list(csv.DictReader(MANIFEST.open()))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for cls in args.classes:
        names = sorted(r["path"] for r in rows if r["class"] == cls)
        chosen = random.Random(args.seed).sample(names, args.n)
        nrows = -(-args.n // args.cols)
        fig, axes = plt.subplots(nrows, args.cols, figsize=(args.cols * 3.6, nrows * 3.2))
        for ax in axes.flat:
            ax.axis("off")
        for ax, rel in zip(axes.flat, chosen):
            img, idx, n = middle_frame(ROOT / rel)
            ax.imshow(img)
            name = Path(rel).name
            half = len(name) // 2
            ax.set_title(f"{name[:half]}\n{name[half:]}\nframe {idx}/{n}", fontsize=6.5)
        fig.suptitle(f"HMDB51 '{cls}': middle frame of {args.n} random clips (seed {args.seed}) — "
                     f"research/educational use only, do not share", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        out = FIG_DIR / f"{cls}_check.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        log.info("%s: wrote %s (%d tiles)", cls, out.relative_to(ROOT), len(chosen))
        log.info("  chosen: %s", ", ".join(Path(c).name for c in chosen))


if __name__ == "__main__":
    main()
