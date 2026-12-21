"""Spot-check sheet of first-pass review decisions, for the owner to verify. Changes no data.

Samples --n reviewed items (half keep, half reject; classes mixed) with --seed, shuffles them, and shows each
image with its tile id, decision and first caption.

Usage (from repo root): .venv/bin/python scripts/make_spot_check.py
Output (git-ignored): outputs/candidates/spot_check.png and spot_check.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
import textwrap
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "coco"
COLS = 6
log = logging.getLogger("spot_check")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, default=ROOT / "data" / "manifests" / "review_decisions.csv")
    ap.add_argument("--candidates", type=Path, default=ROOT / "data" / "manifests" / "coco_candidates.csv")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "candidates")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with args.candidates.open(newline="") as f:
        cand = {r["coco_id"]: r for r in csv.DictReader(f)}
    with args.decisions.open(newline="") as f:
        decisions = [d for d in csv.DictReader(f) if d["decision"] in ("keep", "reject")]
    rng = random.Random(args.seed)
    keep = [d for d in decisions if d["decision"] == "keep"]
    reject = [d for d in decisions if d["decision"] == "reject"]
    chosen = rng.sample(keep, args.n // 2) + rng.sample(reject, args.n - args.n // 2)
    rng.shuffle(chosen)
    log.info("sampled %d: %s", len(chosen), dict(Counter((d["class"], d["decision"]) for d in chosen)))

    rows = -(-len(chosen) // COLS)
    fig, axes = plt.subplots(rows, COLS, figsize=(COLS * 3.3, rows * 3.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, d in zip(axes.flat, chosen):
        c = cand[d["coco_id"]]
        file_name = f"{int(c['coco_id']):012d}.jpg"
        img = cv2.imread(str(RAW / c["class"] / file_name))
        if img is None:
            raise SystemExit(f"cannot read {c['class']}/{file_name}")
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        caption = "\n".join(textwrap.wrap(c["captions"].split(" | ")[0], 44)[:2])
        color = "darkgreen" if d["decision"] == "keep" else "darkred"
        ax.set_title(f"{d['id']} {d['class']}: {d['decision'].upper()}\n{caption}", fontsize=7.5, color=color)
    fig.suptitle(f"Spot check of first-pass decisions (claude-first-pass): {len(chosen)} random reviewed items, "
                 f"seed {args.seed} — research/educational use only, do not share", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "spot_check.png"
    fig.savefig(out, dpi=90)
    plt.close(fig)
    with (args.out_dir / "spot_check.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "class", "decision", "coco_id"])
        w.writeheader()
        w.writerows({k: d[k] for k in ("id", "class", "decision", "coco_id")} for d in chosen)
    log.info("wrote %s and spot_check.csv: %s", out.relative_to(ROOT), ", ".join(d["id"] for d in chosen))


if __name__ == "__main__":
    main()
