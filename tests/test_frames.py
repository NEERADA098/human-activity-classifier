from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import make_video

from har.frames import read_frames, resize_long_side, select_frame_indices


@pytest.mark.parametrize("fps", [10.0, 24.0, 29.97, 30.0, 60.0])
@pytest.mark.parametrize("seconds", [2.1, 3.0, 4.0, 7.3, 20.0, 120.0])
def test_frame_spacing_and_margins(fps: float, seconds: float) -> None:
    n = int(seconds * fps)
    idx = select_frame_indices(fps, n, spacing_s=1.5, max_frames=12)
    assert len(idx) <= 12
    assert idx == sorted(idx)
    for a, b in zip(idx, idx[1:]):
        assert (b - a) / fps >= 1.5
    if idx:
        assert idx[0] / fps >= 1.0                 # first second skipped
        assert (n - 1 - idx[-1]) / fps >= 1.0      # last second skipped


def test_frame_count_uses_available_span() -> None:
    # 20 s at 30 fps: usable span is about 18 s, so floor(18 / 1.5) + 1 = 12 frames (the cap)
    assert len(select_frame_indices(30.0, 600, 1.5, 12)) == 12
    # 5 s at 10 fps: span 29 frames, gap 15 -> 2 frames
    assert select_frame_indices(10.0, 50, 1.5, 12) == [10, 39]


def test_too_short_clip_gives_no_frames() -> None:
    assert select_frame_indices(30.0, 59, 1.5, 12) == []   # under 2 s
    assert select_frame_indices(0.0, 100, 1.5, 12) == []


def test_read_frames_returns_requested_indices(tmp_path: Path) -> None:
    path = make_video(tmp_path / "v.avi", 3, fps=10)
    frames = read_frames(path, [10, 19])
    assert sorted(frames) == [10, 19]
    assert frames[10].shape == (120, 160, 3)
    with pytest.raises(RuntimeError):
        read_frames(path, [500])


def test_resize_long_side() -> None:
    img = np.zeros((1080, 1920, 3), np.uint8)
    assert resize_long_side(img, 640).shape == (360, 640, 3)
    portrait = np.zeros((1920, 1080, 3), np.uint8)
    assert resize_long_side(portrait, 640).shape == (640, 360, 3)
    small = np.zeros((100, 200, 3), np.uint8)
    assert resize_long_side(small, 640) is small   # never enlarged
