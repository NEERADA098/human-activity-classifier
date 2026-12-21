"""Build the frame dataset from own clips: split, plan frames, balance, extract JPEGs, write the manifest."""
from __future__ import annotations

import csv
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from har.config import DataConfig
from har.frames import read_frames, resize_long_side, select_frame_indices
from har.own_clips import LABELS, read_clips_manifest
from har.splits import SPLITS, assign_splits, balance_classes, groups_in_multiple_splits

MANIFEST_COLUMNS = ["path", "label", "clip_file", "group_id", "person", "location", "split"]
JPEG_QUALITY = 95
log = logging.getLogger(__name__)


@dataclass
class BuildResult:
    rows: list[dict[str, str]]
    counts_before: Counter[tuple[str, str]]
    counts_after: Counter[tuple[str, str]]
    clip_splits: dict[str, str]
    excluded_demo: list[str]
    no_frames: list[str] = field(default_factory=list)


def _frame_count_and_fps(path: Path) -> tuple[int, float]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()


def build_frame_dataset(clips_csv: Path, clips_dir: Path, cfg: DataConfig, frames_dir: Path,
                        manifest_out: Path, root: Path) -> BuildResult:
    """Paths in the manifest are written relative to root."""
    clips = read_clips_manifest(clips_csv)
    demo = sorted(c["clip_file"] for c in clips if c["role"] == "demo")
    dataset = [c for c in clips if c["role"] != "demo"]
    bad = [c["clip_file"] for c in dataset if c["label"] not in LABELS]
    if bad:
        raise SystemExit(f"non-demo clips with unknown label: {bad}")
    log.info("clips: %d dataset, %d demo (excluded)", len(dataset), len(demo))
    if not dataset:
        raise SystemExit("no standing/walking clips in the clips manifest")
    if frames_dir.exists() and any(frames_dir.iterdir()):
        raise SystemExit(f"{frames_dir} is not empty; move or delete it first (not done automatically)")

    clip_splits = assign_splits(dataset, cfg)
    clip_counts = Counter((clip_splits[c["clip_file"]], c["label"]) for c in dataset)
    missing = [f"{s}/{lab}" for s in SPLITS for lab in LABELS if clip_counts[(s, lab)] == 0]
    if missing:
        raise SystemExit(f"no clips for {missing} (clips per split/label: {dict(clip_counts)}). "
                         "Record more clips or adjust test_locations/test_persons in the config.")

    planned: list[dict[str, str]] = []
    no_frames: list[str] = []
    for c in sorted(dataset, key=lambda c: c["clip_file"]):
        n, fps = _frame_count_and_fps(clips_dir / c["clip_file"])
        indices = select_frame_indices(fps, n, cfg.frame_spacing_s, cfg.max_frames_per_clip)
        if not indices:
            no_frames.append(c["clip_file"])
            log.warning("%s: too short (%d frames at %.2f fps), no frames taken", c["clip_file"], n, fps)
        stem = Path(c["clip_file"]).stem
        split = clip_splits[c["clip_file"]]
        for idx in indices:
            rel = frames_dir / split / c["label"] / f"{stem}_{idx}.jpg"
            planned.append({"path": rel.relative_to(root).as_posix(), "label": c["label"],
                            "clip_file": c["clip_file"], "group_id": stem, "person": c["person"],
                            "location": c["location"], "split": split, "frame_index": str(idx)})

    counts_before = Counter((r["split"], r["label"]) for r in planned)
    rows: list[dict[str, str]] = []
    for split in SPLITS:
        rows.extend(balance_classes([r for r in planned if r["split"] == split]))
    counts_after = Counter((r["split"], r["label"]) for r in rows)
    empty = [f"{s}/{lab}" for s in SPLITS for lab in LABELS if counts_after[(s, lab)] == 0]
    if empty:
        raise SystemExit(f"no frames for {empty} after balancing (clips too short?)")
    overlap = groups_in_multiple_splits(rows)
    if overlap:
        raise AssertionError(f"clips in more than one split: {overlap}")

    by_clip: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_clip[r["clip_file"]].append(r)
    for i, (clip_file, clip_rows) in enumerate(sorted(by_clip.items()), 1):
        frames = read_frames(clips_dir / clip_file, [int(r["frame_index"]) for r in clip_rows])
        for r in clip_rows:
            out = root / r["path"]
            out.parent.mkdir(parents=True, exist_ok=True)
            img = resize_long_side(frames[int(r["frame_index"])], cfg.max_long_side)
            if not cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                raise RuntimeError(f"failed to write {out}")
        log.info("extracted %d/%d clips (%s: %d frames)", i, len(by_clip), clip_file, len(clip_rows))

    rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["label"], r["clip_file"], int(r["frame_index"])))
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s: %d frames", manifest_out, len(rows))
    return BuildResult(rows, counts_before, counts_after, clip_splits, demo, no_frames)
