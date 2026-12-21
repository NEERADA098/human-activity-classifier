"""Scan data/raw/own_clips/, check every clip opens with OpenCV, and write data/manifests/clips.csv.

Clip names: <label>_<person>_<location>_<nn>.<ext>, label in standing, walking, demo.
Nothing is written if a file is misnamed, does not decode, or duplicates another file.

Usage (from repo root): .venv/bin/python scripts/scaffold_clips_manifest.py
"""
from __future__ import annotations

import argparse
import collections
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.own_clips import scaffold_clips_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", type=Path, default=ROOT / "data" / "raw" / "own_clips")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "manifests" / "clips.csv")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.clips_dir.is_dir():
        raise SystemExit(f"{args.clips_dir} does not exist; put clips there first")
    rows = scaffold_clips_manifest(args.clips_dir, args.out)
    counts = collections.Counter(str(r["label"]) for r in rows)
    logging.info("clips per label: %s", dict(sorted(counts.items())))
    logging.info("persons: %s", sorted({str(r["person"]) for r in rows}))
    logging.info("locations: %s", sorted({str(r["location"]) for r in rows}))


if __name__ == "__main__":
    main()
