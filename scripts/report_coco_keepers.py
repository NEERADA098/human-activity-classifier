"""Report reviewed COCO keepers: counts per class by source split and license id, and the umbrella share. Changes nothing.

Reads data/manifests/review_decisions.csv (decisions by tile id and coco_id) and data/manifests/coco_candidates.csv.

Usage (from repo root): .venv/bin/python scripts/report_coco_keepers.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("coco_keepers")


def mentions(caption: str, word: str) -> bool:
    return any(w.startswith(word) for w in re.findall(r"[a-z]+", caption.lower()))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, default=ROOT / "data" / "manifests" / "review_decisions.csv")
    ap.add_argument("--candidates", type=Path, default=ROOT / "data" / "manifests" / "coco_candidates.csv")
    ap.add_argument("--word", default="umbrella")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with args.candidates.open(newline="") as f:
        cand = {r["coco_id"]: r for r in csv.DictReader(f)}
    with args.decisions.open(newline="") as f:
        decisions = list(csv.DictReader(f))
    log.info("decisions per class: %s", dict(Counter((d["class"], d["decision"]) for d in decisions)))
    keep = [cand[d["coco_id"]] for d in decisions if d["decision"] == "keep"]
    for cls in sorted({k["class"] for k in keep}):
        rows = [k for k in keep if k["class"] == cls]
        caps = [c for k in rows for c in k["captions"].split(" | ")]
        imgs = sum(any(mentions(c, args.word) for c in k["captions"].split(" | ")) for k in rows)
        log.info("\n%s keepers: %d", cls, len(rows))
        log.info("  by source split: %s", dict(sorted(Counter(k["source_split"] for k in rows).items())))
        log.info("  by license id:   %s", dict(sorted(Counter(int(k["license_id"]) for k in rows).items())))
        log.info("  '%s': %d of %d images (%.1f%%) have >= 1 caption with it; %d of %d captions (%.1f%%)", args.word,
                 imgs, len(rows), 100 * imgs / len(rows), sum(mentions(c, args.word) for c in caps), len(caps),
                 100 * sum(mentions(c, args.word) for c in caps) / len(caps))


if __name__ == "__main__":
    main()
