from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest
from conftest import make_video

from har.own_clips import CLIPS_COLUMNS, parse_own_clip_name, scaffold_clips_manifest


def test_parse_valid_names() -> None:
    c = parse_own_clip_name("walking_anna_kitchen_03.mov")
    assert (c.label, c.person, c.location, c.index) == ("walking", "anna", "kitchen", 3)
    assert parse_own_clip_name("standing_p-2_park_1.MP4").person == "p-2"
    assert parse_own_clip_name("demo_bob_office_12.mp4").label == "demo"


@pytest.mark.parametrize("name", [
    "running_anna_kitchen_01.mp4",      # unknown label
    "walking_anna_kitchen.mp4",         # missing number
    "walking_an_na_kitchen_01.mp4",     # '_' inside person
    "walking_anna_kitchen_01.txt",      # not a video extension
    "walking_anna_kitchen_xx.mp4",      # number not numeric
    "Walking_anna_kitchen_01.mp4",      # label is lower case only
])
def test_parse_invalid_names(name: str) -> None:
    with pytest.raises(ValueError):
        parse_own_clip_name(name)


def test_scaffold_writes_manifest_with_demo_role(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    make_video(clips / "standing_p1_home_01.avi", 4, seed=1)
    make_video(clips / "walking_p1_home_01.avi", 3, fps=20, seed=2)
    make_video(clips / "demo_p1_home_01.avi", 2, seed=3)
    out = tmp_path / "clips.csv"
    scaffold_clips_manifest(clips, out)
    with out.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CLIPS_COLUMNS
        rows = {r["clip_file"]: r for r in reader}
    assert rows["demo_p1_home_01.avi"]["role"] == "demo"
    assert rows["standing_p1_home_01.avi"]["role"] == "dataset"
    w = rows["walking_p1_home_01.avi"]
    assert (w["width"], w["height"], float(w["fps"]), float(w["duration_s"])) == ("160", "120", 20.0, 3.0)
    assert len(w["sha256"]) == 64


def test_scaffold_refuses_bad_name_and_writes_nothing(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    make_video(clips / "standing_p1_home_01.avi", 3)
    make_video(clips / "standing p1 home.avi", 3)
    out = tmp_path / "clips.csv"
    with pytest.raises(SystemExit):
        scaffold_clips_manifest(clips, out)
    assert not out.exists()


def test_scaffold_refuses_undecodable_and_duplicate_files(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "standing_p1_home_01.mp4").write_bytes(b"not a video")
    with pytest.raises(SystemExit):
        scaffold_clips_manifest(clips, tmp_path / "a.csv")

    clips2 = tmp_path / "clips2"
    make_video(clips2 / "standing_p1_home_01.avi", 3)
    shutil.copy(clips2 / "standing_p1_home_01.avi", clips2 / "standing_p1_home_02.avi")
    with pytest.raises(SystemExit):
        scaffold_clips_manifest(clips2, tmp_path / "b.csv")
