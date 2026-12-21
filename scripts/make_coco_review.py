"""COCO candidates: perceptual-hash near-duplicate check over all pairs, and labeled review sheets. Changes no data.

Reads data/manifests/coco_candidates.csv and data/manifests/coco_all_candidates.csv (for file names and boxes).
Each tile: short id, class, source split, license id, a caption snippet; the person box is drawn in yellow.

With --new-only, tile ids already in coco_review_index.csv are kept; only images not in it get new ids
(continuing per class, e.g. W134) and sheets named coco_<class>_new_sheetNN.png. The duplicate check always covers all images.

Usage (from repo root):
    .venv/bin/python scripts/make_coco_review.py
    .venv/bin/python scripts/make_coco_review.py --new-only \
        --all data/manifests/coco_all_candidates.csv data/manifests/coco_walking_expansion.csv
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
    ap.add_argument("--all", type=Path, nargs="+", default=[ROOT / "data" / "manifests" / "coco_all_candidates.csv"],
                    help="selection CSVs with file names and boxes")
    ap.add_argument("--new-only", action="store_true", help="keep existing tile ids; sheets only for new images")
    ap.add_argument("--max-distance", type=int, default=6, help="Hamming distance (of 64 bits) counted as a match")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "candidates")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with args.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    meta: dict[str, dict[str, str]] = {}
    for path in args.all:
        with path.open(newline="") as f:
            meta.update({r["coco_id"]: r for r in csv.DictReader(f)})
    index_path = args.out_dir / "coco_review_index.csv"
    index: list[dict[str, object]] = []
    if args.new_only:
        with index_path.open(newline="") as f:
            index = list(csv.DictReader(f))
    known = {str(e["coco_id"]) for e in index}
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
    if known:
        involving_new = [p for p in pairs if rows[p[0]]["coco_id"] not in known or rows[p[1]]["coco_id"] not in known]
        log.info("pairs <= 10 bits involving a new image: %d", len(involving_new))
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
    rows_per_sheet = TILES_PER_SHEET // COLS
    name = "new_sheet" if args.new_only else "sheet"
    for cls in sorted({r["class"] for r in rows}):
        group = [r for r in rows if r["class"] == cls and r["coco_id"] not in known]
        start = max((int(str(e["id"])[1:]) for e in index if e["class"] == cls), default=0)
        if not group:
            continue
        n_sheets = -(-len(group) // TILES_PER_SHEET)
        for s in range(n_sheets):
            part = group[s * TILES_PER_SHEET:(s + 1) * TILES_PER_SHEET]
            fig, axes = plt.subplots(rows_per_sheet, COLS, figsize=(COLS * 3.3, rows_per_sheet * 3.4))
            for ax in axes.flat:
                ax.axis("off")
            for k, (ax, r) in enumerate(zip(axes.flat, part)):
                tile_id = f"{cls[0].upper()}{start + s * TILES_PER_SHEET + k + 1:03d}"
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
            out = args.out_dir / f"coco_{cls}_{name}{s + 1:02d}.png"
            fig.savefig(out, dpi=90)
            plt.close(fig)
        log.info("%s: %d tiles (from %s%03d) on %d sheets: outputs/candidates/coco_%s_%s01..%02d.png", cls, len(group),
                 cls[0].upper(), start + 1, n_sheets, cls, name, n_sheets)
    with index_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    log.info("wrote coco_review_index.csv (%d tiles) and coco_near_duplicates.csv (%d pairs <= 10 bits)",
             len(index), len(pairs))


if __name__ == "__main__":
    main()
