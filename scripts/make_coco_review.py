"""COCO candidates: perceptual-hash near-duplicate check over all pairs, and labeled review sheets. Changes no data.

Reads data/manifests/coco_candidates.csv and data/manifests/coco_all_candidates.csv (for file names and boxes).
Each tile: short id, class, source split, license id, a caption snippet; the person box is drawn in yellow.

Usage (from repo root): .venv/bin/python scripts/make_coco_review.py
Outputs (git-ignored): outputs/candidates/coco_<class>_sheetNN.png, coco_review_index.csv, coco_near_duplicates.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.near_dup import phash  # noqa: E402

RAW = ROOT / "data" / "raw" / "coco"
TILES_PER_SHEET = 24
COLS = 6
log = logging.getLogger("coco_review")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "coco_candidates.csv")
    ap.add_argument("--all", type=Path, default=ROOT / "data" / "manifests" / "coco_all_candidates.csv")
    ap.add_argument("--max-distance", type=int, default=6, help="Hamming distance (of 64 bits) counted as a match")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "candidates")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with args.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with args.all.open(newline="") as f:
        meta = {r["coco_id"]: r for r in csv.DictReader(f)}
    images = {}
    for r in rows:
        img = cv2.imread(str(RAW / r["class"] / meta[r["coco_id"]]["file_name"]))
        if img is None:
            raise SystemExit(f"cannot read image {r['coco_id']}")
        images[r["coco_id"]] = img

    # near-duplicates over all pairs
    h = np.array([phash(images[r["coco_id"]]) for r in rows], dtype=np.uint64)
    pairs = []
    for i in range(len(h) - 1):
        d = np.bitwise_count(h[i] ^ h[i + 1:])
        pairs.extend((i, i + 1 + int(k), int(d[k])) for k in np.nonzero(d <= 10)[0])
    log.info("%d images hashed; pairs by distance (<= 10 bits): %s", len(rows), dict(sorted(Counter(d for *_, d in pairs).items())))
    matches = [p for p in pairs if p[2] <= args.max_distance]
    kinds = Counter(("same class" if rows[i]["class"] == rows[j]["class"] else "cross class",
                     "same split" if rows[i]["source_split"] == rows[j]["source_split"] else "train-val")
                    for i, j, _ in matches)
    log.info("matches at <= %d bits: %d %s", args.max_distance, len(matches), dict(kinds))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "coco_near_duplicates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["distance", "coco_id_a", "class_a", "split_a", "coco_id_b", "class_b", "split_b"])
        for i, j, d in sorted(pairs, key=lambda p: p[2]):
            w.writerow([d, rows[i]["coco_id"], rows[i]["class"], rows[i]["source_split"],
                        rows[j]["coco_id"], rows[j]["class"], rows[j]["source_split"]])
    for i, j, d in sorted(matches, key=lambda p: p[2]):
        log.info("  d=%d  %s %s %s  <->  %s %s %s", d, rows[i]["coco_id"], rows[i]["class"], rows[i]["source_split"],
                 rows[j]["coco_id"], rows[j]["class"], rows[j]["source_split"])

    # review sheets
    index = []
    rows_per_sheet = TILES_PER_SHEET // COLS
    for cls in sorted({r["class"] for r in rows}):
        group = [r for r in rows if r["class"] == cls]
        n_sheets = -(-len(group) // TILES_PER_SHEET)
        for s in range(n_sheets):
            part = group[s * TILES_PER_SHEET:(s + 1) * TILES_PER_SHEET]
            fig, axes = plt.subplots(rows_per_sheet, COLS, figsize=(COLS * 3.3, rows_per_sheet * 3.4))
            for ax in axes.flat:
                ax.axis("off")
            for k, (ax, r) in enumerate(zip(axes.flat, part)):
                tile_id = f"{cls[0].upper()}{s * TILES_PER_SHEET + k + 1:03d}"
                img = images[r["coco_id"]].copy()
                x, y, bw, bh = (float(v) for v in meta[r["coco_id"]]["bbox"].split())
                cv2.rectangle(img, (round(x), round(y)), (round(x + bw), round(y + bh)), (0, 255, 255), 3)
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                snippet = r["captions"].split(" | ")[0][:48]
                ax.set_title(f"{tile_id} {cls} {r['source_split']} lic {r['license_id']}\n{snippet}", fontsize=7)
                index.append({"id": tile_id, "coco_id": r["coco_id"], "class": cls, "source_split": r["source_split"],
                              "license_id": r["license_id"], "sheet": s + 1})
            fig.suptitle(f"COCO {cls} candidates: sheet {s + 1}/{n_sheets} (yellow = person box) — "
                         "research/educational use only, do not share", fontsize=11)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            out = args.out_dir / f"coco_{cls}_sheet{s + 1:02d}.png"
            fig.savefig(out, dpi=90)
            plt.close(fig)
        log.info("%s: %d tiles on %d sheets: outputs/candidates/coco_%s_sheet01..%02d.png", cls, len(group), n_sheets,
                 cls, n_sheets)
    with (args.out_dir / "coco_review_index.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    log.info("wrote coco_review_index.csv (%d tiles) and coco_near_duplicates.csv (%d pairs <= 10 bits)",
             len(index), len(pairs))


if __name__ == "__main__":
    main()
