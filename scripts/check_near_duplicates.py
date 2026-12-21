"""Find near-duplicate frames across splits with a perceptual hash. Reads data/manifests/manifest.csv; changes nothing.

Writes outputs/candidates/near_duplicates.csv (git-ignored) with every cross-split pair within --max-distance bits.

Usage (from repo root): .venv/bin/python scripts/check_near_duplicates.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.near_dup import cross_split_matches, phash  # noqa: E402

log = logging.getLogger("near_dup")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "manifest.csv")
    ap.add_argument("--root", type=Path, default=ROOT, help="manifest paths are relative to this folder")
    ap.add_argument("--max-distance", type=int, default=6, help="Hamming distance (of 64 bits) counted as a match")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "candidates" / "near_duplicates.csv")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.manifest.exists():
        raise SystemExit(f"{args.manifest} not found; run scripts/extract_frames.py first")

    with args.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    hashes = []
    for r in rows:
        img = cv2.imread(str(args.root / r["path"]))
        if img is None:
            raise SystemExit(f"cannot read {r['path']}")
        hashes.append(phash(img))
    matches = cross_split_matches(hashes, [r["split"] for r in rows], args.max_distance)
    log.info("%d frames hashed; cross-split pairs with distance <= %d: %d", len(rows), args.max_distance, len(matches))
    log.info("pairs by distance: %s", dict(sorted(Counter(d for _, _, d in matches).items())))
    log.info("pairs by split pair: %s", dict(Counter(tuple(sorted((rows[i]["split"], rows[j]["split"])))
                                                     for i, j, _ in matches)))
    for i, j, d in matches[:20]:
        log.info("  d=%2d  %s  <->  %s", d, rows[i]["path"], rows[j]["path"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["distance", "path_a", "split_a", "clip_a", "path_b", "split_b", "clip_b"])
        for i, j, d in sorted(matches, key=lambda m: m[2]):
            w.writerow([d, rows[i]["path"], rows[i]["split"], rows[i]["clip_file"],
                        rows[j]["path"], rows[j]["split"], rows[j]["clip_file"]])
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
