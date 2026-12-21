"""End-to-end on synthetic clips: scaffold -> extract -> near-duplicates -> contact sheets."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import load_script, make_video

from har.near_dup import cross_split_matches, phash

CONFIG = """test_locations: [office]
test_persons: []
frame_spacing_s: 1.5
max_frames_per_clip: 12
max_long_side: 128
val_fraction: 0.2
seed: 42
"""


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    clips = tmp_path / "data" / "raw" / "own_clips"
    seed = 0
    # walking clips are longer than standing ones, so walking has more frames before balancing
    for label, seconds in (("standing", 6), ("walking", 10)):
        for person, location, n in (("p1", "home", 1), ("p1", "home", 2), ("p2", "park", 1),
                                    ("p2", "park", 2), ("p3", "office", 1)):
            seed += 1
            make_video(clips / f"{label}_{person}_{location}_{n:02d}.avi", seconds, size=(200, 150), seed=seed)
    make_video(clips / "demo_p1_home_01.avi", 10, size=(200, 150), seed=99)
    (tmp_path / "data.yaml").write_text(CONFIG)
    return tmp_path


def run_pipeline(root: Path) -> list[dict[str, str]]:
    load_script("scaffold_clips_manifest").main(
        ["--clips-dir", str(root / "data/raw/own_clips"), "--out", str(root / "data/manifests/clips.csv")])
    load_script("extract_frames").main(
        ["--clips-csv", str(root / "data/manifests/clips.csv"), "--clips-dir", str(root / "data/raw/own_clips"),
         "--config", str(root / "data.yaml"), "--frames-dir", str(root / "data/processed/frames"),
         "--manifest", str(root / "data/manifests/manifest.csv"), "--root", str(root)])
    with (root / "data/manifests/manifest.csv").open() as f:
        return list(csv.DictReader(f))


def test_pipeline_end_to_end(project: Path) -> None:
    rows = run_pipeline(project)
    assert rows and list(rows[0]) == ["path", "label", "clip_file", "group_id", "person", "location", "split"]

    # demo clips excluded
    assert not any("demo" in r["clip_file"] for r in rows)
    assert not list((project / "data/processed/frames").rglob("demo_*"))

    # no clip (group) in more than one split; test split is exactly the test location
    splits_per_group: dict[str, set[str]] = {}
    for r in rows:
        splits_per_group.setdefault(r["group_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in splits_per_group.values())
    assert {r["location"] for r in rows if r["split"] == "test"} == {"office"}
    assert "office" not in {r["location"] for r in rows if r["split"] != "test"}
    assert {r["split"] for r in rows} == {"train", "val", "test"}

    # class balance within each split
    counts = Counter((r["split"], r["label"]) for r in rows)
    for split in ("train", "val", "test"):
        assert counts[(split, "standing")] == counts[(split, "walking")] > 0

    # files exist, are resized, and frames of one clip are >= 1.5 s apart (10 fps -> 15 frames)
    by_clip: dict[str, list[int]] = {}
    for r in rows:
        path = project / r["path"]
        assert path.parent.parts[-2:] == (r["split"], r["label"])
        img = cv2.imread(str(path))
        assert img is not None and max(img.shape[:2]) == 128
        by_clip.setdefault(r["clip_file"], []).append(int(path.stem.rsplit("_", 1)[1]))
    for idx in by_clip.values():
        idx.sort()
        assert all(b - a >= 15 for a, b in zip(idx, idx[1:]))
        assert idx[0] >= 10


def test_extract_refuses_non_empty_frames_dir(project: Path) -> None:
    (project / "data/processed/frames").mkdir(parents=True)
    (project / "data/processed/frames/old.jpg").write_bytes(b"x")
    with pytest.raises(SystemExit):
        run_pipeline(project)
    assert (project / "data/processed/frames/old.jpg").exists()


def test_near_duplicates_and_contact_sheets(project: Path) -> None:
    rows = run_pipeline(project)
    out = project / "outputs" / "candidates"
    load_script("check_near_duplicates").main(
        ["--manifest", str(project / "data/manifests/manifest.csv"), "--root", str(project),
         "--out", str(out / "near_duplicates.csv")])
    assert (out / "near_duplicates.csv").exists()
    load_script("make_contact_sheets").main(
        ["--manifest", str(project / "data/manifests/manifest.csv"), "--root", str(project), "--out-dir", str(out)])
    assert list(out.glob("frames_train_standing_sheet*.png"))
    with (out / "frames_index.csv").open() as f:
        assert len(list(csv.DictReader(f))) == len(rows)


def test_phash_finds_cross_split_copies_only() -> None:
    rng = np.random.default_rng(0)
    a = cv2.resize(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8), (160, 120), interpolation=cv2.INTER_NEAREST)
    b = cv2.resize(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8), (160, 120), interpolation=cv2.INTER_NEAREST)
    a_small = cv2.resize(a, (80, 60), interpolation=cv2.INTER_AREA)   # same picture, resized
    hashes = [phash(a), phash(b), phash(a_small), phash(a)]
    splits = ["train", "train", "test", "train"]
    pairs = {(i, j) for i, j, _ in cross_split_matches(hashes, splits, max_distance=6)}
    assert pairs == {(0, 2), (2, 3)}   # a/a copy in the same split is not reported; b matches nothing
