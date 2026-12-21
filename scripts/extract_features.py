"""Cache frozen MobileNetV3-Large features for the 209 CV images (train+val pool; test never read).

For each mode ("crop", "full"): outputs/features/<mode>.npz with coco_id, label, X (960-d) and X_flip (features of
the horizontally flipped image). Runs on CPU for bit-reproducible output.

Usage (from repo root): .venv/bin/python scripts/extract_features.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.coco_dataset import LABELS, load_boxes  # noqa: E402
from har.cv import load_pool  # noqa: E402
from har.features import extract  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
log = logging.getLogger("extract_features")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "features")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with (MANIFESTS / "cv_folds.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    pool_ids = {r["coco_id"] for r in load_pool(MANIFESTS / "splits.csv")}
    if {r["coco_id"] for r in rows} != pool_ids:
        raise SystemExit("cv_folds.csv does not match the train+val pool")
    boxes = load_boxes([MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"])
    torch.manual_seed(0)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("crop", "full"):
        t0 = time.perf_counter()
        X, X_flip = extract(rows, ROOT / "data" / "raw" / "coco", boxes, mode, torch.device("cpu"))  # type: ignore[arg-type]
        out = args.out_dir / f"{mode}.npz"
        np.savez(out, coco_id=np.array([r["coco_id"] for r in rows]),
                 label=np.array([LABELS[r["class"]] for r in rows]), X=X, X_flip=X_flip)
        log.info("%s: X %s X_flip %s, mean %.4f, flip-vs-plain mean abs diff %.4f, %.1fs -> %s", mode, X.shape,
                 X_flip.shape, X.mean(), np.abs(X - X_flip).mean(), time.perf_counter() - t0, out.relative_to(ROOT))


if __name__ == "__main__":
    main()
