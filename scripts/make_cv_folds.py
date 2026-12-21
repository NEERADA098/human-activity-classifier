"""Write data/manifests/cv_folds.csv: grouped, stratified 5-fold CV over the pooled train+val images (test excluded).

Usage (from repo root): .venv/bin/python scripts/make_cv_folds.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.cv import load_pool, make_folds  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
log = logging.getLogger("cv_folds")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--out", type=Path, default=MANIFESTS / "cv_folds.csv")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    pool = load_pool(MANIFESTS / "splits.csv")
    log.info("pool: %d images %s (from splits %s)", len(pool), dict(Counter(r["class"] for r in pool)),
             dict(Counter(r["split"] for r in pool)))
    folds = make_folds(pool, args.n_splits, args.seed)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["coco_id", "class", "group", "source_split_v1", "fold"])
        for r in pool:
            w.writerow([r["coco_id"], r["class"], r["group"], r["split"], folds[r["coco_id"]]])
    for k in range(args.n_splits):
        c = Counter(r["class"] for r in pool if folds[r["coco_id"]] == k)
        log.info("fold %d: %3d images, standing %3d, walking %3d", k, sum(c.values()), c["standing"], c["walking"])
    series = {r["coco_id"]: folds[r["coco_id"]] for r in pool if r["group"].startswith("series_")}
    log.info("series group folds: %s", series)
    log.info("wrote %s", args.out.relative_to(ROOT))


if __name__ == "__main__":
    main()
