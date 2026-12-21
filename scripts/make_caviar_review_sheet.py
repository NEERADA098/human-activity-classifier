"""Review sheet: random padded person crops from CAVIAR for chosen movement values. Changes no data.

Boxes are sampled uniformly (seed 42) from all objects whose movement equals each value, with no filtering.
XML frame number n is taken as the n-th decoded video frame (0-based). The annotated box is drawn
inside each crop so misalignment is visible.

Usage (from repo root):
    .venv/bin/python scripts/make_caviar_review_sheet.py --values walking inactive
Output (git-ignored): outputs/candidates/caviar_movement_sheet.png and caviar_movement_index.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAD = 0.25  # fraction of the longer box side added on every side
COLS = 8
log = logging.getLogger("caviar_sheet")


def load_boxes(xml_path: Path) -> list[dict[str, object]]:
    out = []
    for frame in ET.parse(xml_path).getroot().iter("frame"):
        for o in frame.iter("object"):
            box = o.find("box")
            mv = o.findtext("hypothesislist/hypothesis/movement")
            if box is None or mv is None:
                continue
            out.append({"clip": xml_path.parent.name, "frame": int(frame.get("number", "-1")), "obj": o.get("id"),
                        "movement": mv.strip(), **{k: int(float(box.get(k, "0"))) for k in ("xc", "yc", "w", "h")}})
    return out


def read_frames(video: Path, numbers: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    out: dict[int, np.ndarray] = {}
    idx = -1
    while len(out) < len(numbers) and cap.grab():
        idx += 1
        if idx in numbers:
            ok, f = cap.retrieve()
            if ok:
                out[idx] = f
    cap.release()
    return out


def crop(frame: np.ndarray, b: dict[str, object]) -> np.ndarray:
    xc, yc, w, h = (int(b[k]) for k in ("xc", "yc", "w", "h"))  # type: ignore[call-overload]
    x0, y0, x1, y1 = xc - w // 2, yc - h // 2, xc + (w + 1) // 2, yc + (h + 1) // 2
    pad = max(4, round(PAD * max(w, h)))
    H, W = frame.shape[:2]
    cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    img = frame.copy()
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 1)
    return cv2.cvtColor(img[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "data" / "raw" / "caviar")
    ap.add_argument("--values", nargs="+", required=True, help="exact movement values, e.g. walking inactive")
    ap.add_argument("--per-value", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "candidates")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    boxes = [b for x in sorted(args.dir.glob("*/*.xml")) for b in load_boxes(x)]
    wider = sum(int(b["w"]) > int(b["h"]) for b in boxes)  # type: ignore[call-overload]
    log.info("%d boxes; w > h in %d (%.1f%%)", len(boxes), wider, 100 * wider / len(boxes))
    rng = random.Random(args.seed)
    chosen: list[dict[str, object]] = []
    for value in args.values:
        pool = [b for b in boxes if b["movement"] == value]
        if len(pool) < args.per_value:
            raise SystemExit(f"movement={value!r}: only {len(pool)} boxes")
        picked = rng.sample(pool, args.per_value)
        chosen.extend(picked)
        log.info("movement=%s: sampled %d of %d boxes", value, len(picked), len(pool))

    by_clip: dict[str, set[int]] = defaultdict(set)
    for b in chosen:
        by_clip[str(b["clip"])].add(int(b["frame"]))  # type: ignore[call-overload]
    frames = {clip: read_frames(next((args.dir / clip).glob("*.mpg")), nums) for clip, nums in by_clip.items()}

    rows = -(-len(chosen) // COLS)
    fig, axes = plt.subplots(rows, COLS, figsize=(COLS * 2.2, rows * 2.6))
    for ax in axes.flat:
        ax.axis("off")
    index = []
    for i, (ax, b) in enumerate(zip(axes.flat, chosen), 1):
        tile_id = f"K{i:02d}"
        f = frames[str(b["clip"])].get(int(b["frame"]))  # type: ignore[call-overload]
        if f is None:
            raise SystemExit(f"frame {b['frame']} not decoded from {b['clip']}")
        ax.imshow(crop(f, b), interpolation="nearest")
        ax.set_title(f"{tile_id} {b['movement']}\n{b['clip']}\nframe {b['frame']} h={b['h']} w={b['w']}", fontsize=6.5)
        index.append({"id": tile_id, **b})
    fig.suptitle(f"CAVIAR movement review: {args.per_value} random boxes per value {args.values} (seed {args.seed}); "
                 "yellow = annotated box", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "caviar_movement_sheet.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    with (args.out_dir / "caviar_movement_index.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    log.info("wrote %s and caviar_movement_index.csv (%d tiles)", out.relative_to(ROOT), len(index))


if __name__ == "__main__":
    main()
