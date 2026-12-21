"""Contact sheets of extracted frames for label review: 24 labeled tiles per image, one set per split and label.

Reads data/manifests/manifest.csv; changes no frames. Each tile shows a short id, the label and the clip file.
Outputs (git-ignored): outputs/candidates/frames_<split>_<label>_sheet<NN>.png and frames_index.csv (id -> path).

Usage (from repo root): .venv/bin/python scripts/make_contact_sheets.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.own_clips import LABELS  # noqa: E402
from har.splits import SPLITS  # noqa: E402

TILES_PER_SHEET = 24
COLS = 6
log = logging.getLogger("contact_sheets")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "manifest.csv")
    ap.add_argument("--root", type=Path, default=ROOT, help="manifest paths are relative to this folder")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "candidates")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not args.manifest.exists():
        raise SystemExit(f"{args.manifest} not found; run scripts/extract_frames.py first")
    with args.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    index: list[dict[str, str]] = []
    rows_per_sheet = TILES_PER_SHEET // COLS
    for split in SPLITS:
        for label in LABELS:
            group = [r for r in rows if r["split"] == split and r["label"] == label]
            n_sheets = -(-len(group) // TILES_PER_SHEET)
            for s in range(n_sheets):
                part = group[s * TILES_PER_SHEET:(s + 1) * TILES_PER_SHEET]
                fig, axes = plt.subplots(rows_per_sheet, COLS, figsize=(COLS * 3.2, rows_per_sheet * 3.0))
                for ax in axes.flat:
                    ax.axis("off")
                for k, (ax, r) in enumerate(zip(axes.flat, part)):
                    tile_id = f"{split}-{label[0].upper()}{s * TILES_PER_SHEET + k + 1:03d}"
                    img = cv2.imread(str(args.root / r["path"]))
                    if img is None:
                        raise SystemExit(f"cannot read {r['path']}")
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    ax.set_title(f"{tile_id}  {r['label']}\n{r['clip_file']}", fontsize=7)
                    index.append({"id": tile_id, "label": r["label"], "split": split,
                                  "clip_file": r["clip_file"], "path": r["path"]})
                fig.suptitle(f"{split} / {label}: sheet {s + 1}/{n_sheets}", fontsize=11)
                fig.tight_layout(rect=(0, 0, 1, 0.96))
                out = args.out_dir / f"frames_{split}_{label}_sheet{s + 1:02d}.png"
                fig.savefig(out, dpi=100)
                plt.close(fig)
                log.info("wrote %s (%d tiles)", out, len(part))
    out_index = args.out_dir / "frames_index.csv"
    with out_index.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "label", "split", "clip_file", "path"])
        w.writeheader()
        w.writerows(index)
    log.info("wrote %s (%d tiles)", out_index, len(index))


if __name__ == "__main__":
    main()
