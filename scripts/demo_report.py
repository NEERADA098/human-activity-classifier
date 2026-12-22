"""Summarise a demo run of scripts/infer_video.py: per-second timeline and a sheet of 8 evenly spaced frames.

Inputs: the --frames-csv written by infer_video.py and the annotated output video.
Output: printed timeline; outputs/figures/demo_frames.png (git-ignored).

Usage (from repo root):
  .venv/bin/python scripts/demo_report.py --frames-csv outputs/videos/demo_frames.csv \
      --video outputs/videos/demo_annotated.mp4
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def timeline(rows: list[dict[str, str]]) -> list[tuple[int, int, float, float, float]]:
    """(second, frames, share WALKING, mean confidence of shown label, share NO PERSON) per whole second."""
    by_sec: dict[int, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_sec[int(math.floor(float(r["time_s"])))].append(r)
    out = []
    for sec in sorted(by_sec):
        g = by_sec[sec]
        conf = [float(r["confidence"]) for r in g if r["confidence"]]
        out.append((sec, len(g), sum(r["label"] == "WALKING" for r in g) / len(g),
                    float(np.mean(conf)) if conf else float("nan"), sum(r["label"] == "NO PERSON" for r in g) / len(g)))
    return out


def frame_sheet(video: Path, out: Path, n: int = 8, cols: int = 4, width: int = 480) -> list[int]:
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int).tolist()
    tiles = []
    for i in idx:
        f = frames[i]
        t = cv2.resize(f, (width, round(width * f.shape[0] / f.shape[1])))
        cv2.putText(t, f"frame {i}", (8, t.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(t)
    rows = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    return idx


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-csv", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--sheet", type=Path, default=ROOT / "outputs" / "figures" / "demo_frames.png")
    ap.add_argument("--md", type=Path, default=None, help="optional: also write the timeline as markdown")
    ap.add_argument("--note", default="", help="text placed above the table in --md")
    args = ap.parse_args(argv)
    with args.frames_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"{'second':>6} {'frames':>6} {'WALKING':>8} {'mean conf':>9} {'NO PERSON':>9}")
    for sec, n, walk, conf, none in timeline(rows):
        print(f"{sec:>6} {n:>6} {walk:>8.2f} {conf:>9.2f} {none:>9.2f}")
    walk_all = sum(r["label"] == "WALKING" for r in rows) / len(rows)
    none_all = sum(r["label"] == "NO PERSON" for r in rows) / len(rows)
    print(f"overall: {len(rows)} frames, WALKING {walk_all:.3f}, NO PERSON {none_all:.3f}")
    if args.md:
        lines = ["# Demo run: per-second timeline (crop mode)", "", args.note, "",
                 "| Second | Frames | Share WALKING | Mean confidence of shown label | Share NO PERSON |",
                 "|---|---|---|---|---|"]
        lines += [f"| {s} | {n} | {w:.2f} | {c:.2f} | {z:.2f} |" for s, n, w, c, z in timeline(rows)]
        lines += ["", f"Overall: {len(rows)} frames, WALKING {walk_all:.3f}, NO PERSON {none_all:.3f}.", ""]
        args.md.write_text("\n".join(lines))
        print(f"wrote {args.md}")
    idx = frame_sheet(args.video, args.sheet)
    print(f"wrote {args.sheet} (frames {idx})")


if __name__ == "__main__":
    main()
