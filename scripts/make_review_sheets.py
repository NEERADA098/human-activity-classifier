"""Review sheets: 2 frames per clip (at 33% and 66% of its length), 24 labeled tiles per image. Clips are only read.

Only full-body (f), single-person (np1) clips from the manifest are used. Each tile shows a short id,
class, source and clip file name. Also computes a Laplacian-variance sharpness score per frame
(variance of the edge filter response: higher = sharper).

Usage (from repo root):
    .venv/bin/python scripts/make_review_sheets.py --name stand_candidates \\
        --classes wave clap turn talk shake_hands smoke --id-prefix C --max-sheets 12
    .venv/bin/python scripts/make_review_sheets.py --name walk --classes walk --n-clips 100 --id-prefix W

Outputs (git-ignored; contain HMDB51 frames, do not commit or share):
    outputs/candidates/<name>_sheet<NN>.png
    outputs/candidates/<name>_index.csv   (id, class, source, filename, frame index, sharpness)
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
import statistics
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.hmdb51_names import parse_clip_name  # noqa: E402

MANIFEST = ROOT / "data" / "manifests" / "raw_files.csv"
OUT_DIR = ROOT / "outputs" / "candidates"
POSITIONS = (0.33, 0.66)
TILES_PER_SHEET = 24
COLS = 6
log = logging.getLogger("review_sheets")


def read_frames(path: Path, fractions: tuple[float, ...]) -> tuple[list[np.ndarray], list[int], int]:
    """Return BGR frames at the given fractions of the clip, their indices, and the frame count.

    Reads sequentially: seeking in AVI can be inexact.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        targets = [min(n - 1, max(0, round(f * (n - 1)))) for f in fractions]
        frames: dict[int, np.ndarray] = {}
        idx = -1
        while idx < max(targets):
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx in targets:
                frames[idx] = frame
        if len(frames) != len(set(targets)):
            raise RuntimeError(f"{path.name}: read {idx + 1} of {n} frames, targets {targets} not all reached")
        return [frames[t] for t in targets], targets, n
    finally:
        cap.release()


def sharpness(frame: np.ndarray) -> float:
    """Laplacian variance on the grayscale frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output name, e.g. stand_candidates or walk")
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--id-prefix", required=True, help="letter for tile ids, e.g. C or W")
    ap.add_argument("--n-clips", type=int, help="random sample of this many clips (default: all)")
    ap.add_argument("--max-sheets", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with MANIFEST.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["class"] in args.classes]
    clips = []
    for r in sorted(rows, key=lambda r: (r["class"], r["filename"])):
        c = parse_clip_name(r["filename"], r["class"])
        if c.body == "f" and c.people == "np1":
            clips.append((r, c))
    log.info("%s: %d f+np1 clips in manifest for classes %s", args.name, len(clips), args.classes)

    rng = random.Random(args.seed)
    max_clips = args.max_sheets * TILES_PER_SHEET // len(POSITIONS)
    n = min(len(clips), args.n_clips or len(clips), max_clips)
    chosen = rng.sample(clips, n)  # sample() also shuffles, so classes mix across sheets
    if n < len(clips):
        log.info("sampled %d of %d clips (seed %d)", n, len(clips), args.seed)

    tiles: list[dict[str, object]] = []
    images: list[np.ndarray] = []
    for k, (r, c) in enumerate(chosen, 1):
        frames, idxs, count = read_frames(ROOT / r["path"], POSITIONS)
        for frame, idx, suffix in zip(frames, idxs, "ab"):
            tiles.append({
                "id": f"{args.id_prefix}{k:03d}{suffix}", "class": c.action, "source": c.source,
                "camera": c.camera, "filename": c.filename, "frame_index": idx, "frame_count": count,
                "width": frame.shape[1], "height": frame.shape[0], "sharpness": round(sharpness(frame), 2),
            })
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_sheets = -(-len(tiles) // TILES_PER_SHEET)
    rows_per_sheet = TILES_PER_SHEET // COLS
    for s in range(n_sheets):
        fig, axes = plt.subplots(rows_per_sheet, COLS, figsize=(COLS * 3.6, rows_per_sheet * 3.4))
        for ax in axes.flat:
            ax.axis("off")
        part = range(s * TILES_PER_SHEET, min(len(tiles), (s + 1) * TILES_PER_SHEET))
        for ax, i in zip(axes.flat, part):
            t = tiles[i]
            ax.imshow(images[i])
            name = str(t["filename"])
            half = len(name) // 2
            ax.set_title(f"{t['id']}  {t['class']}  [{t['source']}]\n{name[:half]}\n{name[half:]}  "
                         f"f{t['frame_index']}/{t['frame_count']}", fontsize=6.5)
        fig.suptitle(f"HMDB51 {args.name}: sheet {s + 1}/{n_sheets}, frames at 33% (a) and 66% (b), seed {args.seed}"
                     " — research/educational use only, do not share", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        out = OUT_DIR / f"{args.name}_sheet{s + 1:02d}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        log.info("wrote %s (%d tiles)", out.relative_to(ROOT), len(part))

    index = OUT_DIR / f"{args.name}_index.csv"
    with index.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tiles[0].keys()))
        w.writeheader()
        w.writerows(tiles)
    log.info("wrote %s (%d tiles from %d clips, %d distinct sources)", index.relative_to(ROOT), len(tiles),
             len(chosen), len({c.source for _, c in chosen}))

    sizes = sorted({(int(t["width"]), int(t["height"])) for t in tiles})
    log.info("frame sizes (w x h): %s", sizes)
    log.info("sharpness (Laplacian variance) per class:")
    groups: dict[str, list[float]] = {}
    for t in tiles:
        groups.setdefault(str(t["class"]), []).append(float(t["sharpness"]))
    groups[f"ALL {args.name}"] = [float(t["sharpness"]) for t in tiles]
    for cls, vals in groups.items():
        log.info("  %-24s frames=%4d mean=%8.1f median=%8.1f", cls, len(vals), statistics.mean(vals),
                 statistics.median(vals))


if __name__ == "__main__":
    main()
