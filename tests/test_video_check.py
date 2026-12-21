"""D9 diagnostic helpers: clip sampling, frame stepping, box buckets, rate summary, shrinking."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from conftest import make_video
from har.video_check import (every_nth_frame, height_bucket, rate_summary, sample_clips, shrink_to_box_height,
                             touches_bottom)


def test_sample_clips_seeded_and_order_independent() -> None:
    paths = [Path(f"clip_{i:03d}.avi") for i in range(100)]
    a = sample_clips(paths, 10, 42)
    assert a == sample_clips(list(reversed(paths)), 10, 42)
    assert len(set(a)) == 10 and a != sample_clips(paths, 10, 43)
    assert len(sample_clips(paths[:3], 10)) == 3


def test_every_nth_frame_indices(tmp_path: Path) -> None:
    video = make_video(tmp_path / "v.avi", seconds=2.3, fps=10)  # 23 frames
    assert [i for i, _ in every_nth_frame(video, 5)] == [0, 5, 10, 15, 20]


def test_height_bucket_and_bottom() -> None:
    assert height_bucket(39, 100) == "<0.4"
    assert height_bucket(40, 100) == "0.4-0.7"
    assert height_bucket(70, 100) == "0.4-0.7"
    assert height_bucket(71, 100) == ">0.7"
    assert touches_bottom(95, 100) and touches_bottom(100, 100)
    assert not touches_bottom(94.9, 100)


def test_rate_summary() -> None:
    s = rate_summary([0.0, 0.0, 0.5, 1.0])
    assert s["n"] == 4 and s["median"] == 0.25 and s["share_ge_05"] == 0.5
    assert s["q25"] == 0.0 and s["q75"] == pytest.approx(0.625)


def test_shrink_to_box_height() -> None:
    img = Image.new("RGB", (640, 480))
    small, box = shrink_to_box_height(img, (100, 40, 80, 400), 100)
    assert small.size == (160, 120)
    assert box == pytest.approx((25, 10, 20, 100))
    same, box2 = shrink_to_box_height(img, (0, 0, 50, 90), 100)
    assert same is img and box2 == (0, 0, 50, 90)
