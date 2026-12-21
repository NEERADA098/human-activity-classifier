"""Build the option B train/val/test split of reviewed COCO keepers and print a verification report.

Rules (docs/DECISIONS.md, D6):
  pool = decision "keep" in data/manifests/review_decisions.csv;
  caps before splitting (random.Random(seed)): at most 3 of the 5 known tennis-court images,
  walking umbrella images <= 25% of the walking pool; every drop is logged in data/manifests/dropped.csv;
  groups: W091 + W109 are one group, every other image its own group; a group is never split;
  test = 25 per class by group (seed), the rest about 80/20 train/val, stratified by class (seed).
Images are only read by the perceptual-hash check; none is displayed.

Usage (from repo root): .venv/bin/python scripts/make_splits.py
Outputs: data/manifests/splits.csv, data/manifests/dropped.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.coco_splits import SPLITS, Item, apply_caps, assign_splits, make_groups  # noqa: E402
from har.near_dup import phash  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
RAW = ROOT / "data" / "raw" / "coco"
TENNIS_IDS = ["W141", "W144", "W160", "W167", "W172"]
SERIES = [["W091", "W109"]]
SPLIT_COLUMNS = ["coco_id", "class", "split", "group", "source_split", "license_id", "has_umbrella_caption"]
log = logging.getLogger("make_splits")


def has_word(captions: str, word: str) -> bool:
    return any(w.startswith(word) for w in re.findall(r"[a-z]+", captions.lower()))


def load_pool(decisions: Path, candidates: Path) -> list[Item]:
    with candidates.open(newline="") as f:
        cand = {r["coco_id"]: r for r in csv.DictReader(f)}
    with decisions.open(newline="") as f:
        keep = [d for d in csv.DictReader(f) if d["decision"] == "keep"]
    return [Item(d["coco_id"], d["id"], d["class"], cand[d["coco_id"]]["source_split"],
                 cand[d["coco_id"]]["license_id"], has_word(cand[d["coco_id"]]["captions"], "umbrella"))
            for d in sorted(keep, key=lambda d: int(d["coco_id"]))]


def report(items: list[Item], split: dict[str, str], max_bits: int) -> None:
    classes = sorted({i.cls for i in items})
    log.info("\n== Counts per split and class")
    for s in SPLITS:
        log.info("  %-5s %s", s, {c: sum(split[i.coco_id] == s and i.cls == c for i in items) for c in classes})
    log.info("\n== Umbrella share per split and class (image has 'umbrella' in any caption)")
    for s in SPLITS:
        parts = []
        for c in classes:
            sub = [i for i in items if split[i.coco_id] == s and i.cls == c]
            u = sum(i.has_umbrella for i in sub)
            parts.append(f"{c} {u}/{len(sub)} = {100 * u / len(sub):.1f}%")
        log.info("  %-5s %s", s, " | ".join(parts))
    log.info("\n== License id counts per split")
    for s in SPLITS:
        log.info("  %-5s %s", s, dict(sorted(Counter(int(i.license_id) for i in items if split[i.coco_id] == s).items())))
    log.info("\n== Source split per split: %s", {s: dict(Counter(i.source_split for i in items if split[i.coco_id] == s))
                                                for s in SPLITS})
    hashes = []
    for i in items:
        img = cv2.imread(str(RAW / i.cls / f"{int(i.coco_id):012d}.jpg"))
        if img is None:
            raise SystemExit(f"cannot read image {i.coco_id}")
        hashes.append(phash(img))
    h = np.array(hashes, dtype=np.uint64)
    labels = np.array([split[i.coco_id] for i in items])
    pairs = []
    for a in range(len(h) - 1):
        d = np.bitwise_count(h[a] ^ h[a + 1:])
        for k in np.nonzero((d <= max_bits) & (labels[a + 1:] != labels[a]))[0]:
            pairs.append((items[a], items[a + 1 + int(k)], int(d[k])))
    log.info("\n== Perceptual hash: %d images; pairs in different splits with distance <= %d bits: %d",
             len(items), max_bits, len(pairs))
    for a, b, d in pairs:
        log.info("  d=%d  %s (%s, %s)  <->  %s (%s, %s)", d, a.coco_id, a.cls, split[a.coco_id], b.coco_id, b.cls,
                 split[b.coco_id])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, default=MANIFESTS / "review_decisions.csv")
    ap.add_argument("--candidates", type=Path, default=MANIFESTS / "coco_candidates.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-per-class", type=int, default=25)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--max-tennis", type=int, default=3)
    ap.add_argument("--max-umbrella-share", type=float, default=0.25)
    ap.add_argument("--hash-bits", type=int, default=10)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    pool = load_pool(args.decisions, args.candidates)
    log.info("pool (decision keep): %s", dict(sorted(Counter(i.cls for i in pool).items())))
    items, dropped = apply_caps(pool, TENNIS_IDS, args.max_tennis, args.max_umbrella_share, args.seed)
    log.info("dropped %d before splitting: %s", len(dropped), dict(Counter(r.split(":")[0] for _, r in dropped)))
    for i, reason in dropped:
        log.info("  %s coco %s: %s", i.review_id, i.coco_id, reason)
    log.info("after caps: %s", dict(sorted(Counter(i.cls for i in items).items())))

    group = make_groups(items, SERIES)
    split = assign_splits(items, group, args.test_per_class, args.val_fraction, args.seed)

    with (MANIFESTS / "dropped.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["coco_id", "review_id", "class", "reason"])
        w.writerows([i.coco_id, i.review_id, i.cls, r] for i, r in sorted(dropped, key=lambda x: x[0].review_id))
    order = {s: k for k, s in enumerate(SPLITS)}
    with (MANIFESTS / "splits.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SPLIT_COLUMNS)
        w.writeheader()
        for i in sorted(items, key=lambda i: (order[split[i.coco_id]], i.cls, int(i.coco_id))):
            w.writerow({"coco_id": i.coco_id, "class": i.cls, "split": split[i.coco_id], "group": group[i.coco_id],
                        "source_split": i.source_split, "license_id": i.license_id,
                        "has_umbrella_caption": int(i.has_umbrella)})
    log.info("wrote data/manifests/splits.csv (%d rows) and data/manifests/dropped.csv (%d rows)", len(items),
             len(dropped))
    series = {i.review_id: (group[i.coco_id], split[i.coco_id]) for i in items if i.review_id in {"W091", "W109"}}
    log.info("W091/W109: %s", series)
    report(items, split, args.hash_bits)


if __name__ == "__main__":
    main()
