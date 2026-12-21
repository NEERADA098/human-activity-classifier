"""Split own clips into train/val/test, extract balanced JPEG frames, write data/manifests/manifest.csv.

Only standing/walking clips are used; demo clips are never extracted. Settings: configs/data.yaml.
Frames: data/processed/frames/<split>/<label>/<clip_stem>_<frame_index>.jpg (refuses to run if that folder is not empty).

Usage (from repo root): .venv/bin/python scripts/extract_frames.py
"""
from __future__ import annotations

import argparse
import logging
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.config import load_data_config  # noqa: E402
from har.dataset import BuildResult, build_frame_dataset  # noqa: E402
from har.own_clips import LABELS  # noqa: E402
from har.splits import SPLITS  # noqa: E402

log = logging.getLogger("extract_frames")


def report(res: BuildResult) -> None:
    log.info("demo clips excluded: %d %s", len(res.excluded_demo), res.excluded_demo)
    if res.no_frames:
        log.warning("clips too short to give any frame: %s", res.no_frames)
    log.info("frames per split and class (before -> after balancing):")
    for s in SPLITS:
        parts = [f"{lab} {res.counts_before[(s, lab)]} -> {res.counts_after[(s, lab)]}" for lab in LABELS]
        log.info("  %-5s %s", s, " | ".join(parts))
    per_clip: dict[str, Counter[str]] = defaultdict(Counter)
    for r in res.rows:
        per_clip[r["split"]][r["clip_file"]] += 1
    log.info("frames per clip after balancing (clips with frames, min / median / max):")
    for s in SPLITS:
        v = list(per_clip[s].values())
        if v:
            log.info("  %-5s %3d clips, %d / %g / %d", s, len(v), min(v), statistics.median(v), max(v))
    clips_per = Counter((split, r_label) for clip, split in res.clip_splits.items()
                        for r_label in [clip.split("_", 1)[0]])
    log.info("clips per split and class: %s", {f"{s}/{lab}": clips_per[(s, lab)] for s in SPLITS for lab in LABELS})
    persons: dict[str, set[str]] = defaultdict(set)
    locations: dict[str, set[str]] = defaultdict(set)
    for r in res.rows:
        persons[r["split"]].add(r["person"])
        locations[r["split"]].add(r["location"])
    for s in SPLITS:
        log.info("  %-5s persons=%s locations=%s", s, sorted(persons[s]), sorted(locations[s]))
    for name, groups in (("person", persons), ("location", locations)):
        for a in SPLITS:
            for b in SPLITS[SPLITS.index(a) + 1:]:
                shared = groups[a] & groups[b]
                if shared:
                    log.warning("%s(s) in both %s and %s: %s", name, a, b, sorted(shared))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-csv", type=Path, default=ROOT / "data" / "manifests" / "clips.csv")
    ap.add_argument("--clips-dir", type=Path, default=ROOT / "data" / "raw" / "own_clips")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--frames-dir", type=Path, default=ROOT / "data" / "processed" / "frames")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "manifest.csv")
    ap.add_argument("--root", type=Path, default=ROOT, help="manifest paths are relative to this folder")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.clips_csv.exists():
        raise SystemExit(f"{args.clips_csv} not found; run scripts/scaffold_clips_manifest.py first")
    cfg = load_data_config(args.config)
    log.info("config: %s", cfg)
    if not cfg.test_locations and not cfg.test_persons:
        raise SystemExit(f"set test_locations and/or test_persons in {args.config} first")
    res = build_frame_dataset(args.clips_csv, args.clips_dir, cfg, args.frames_dir, args.manifest, args.root)
    report(res)


if __name__ == "__main__":
    main()
