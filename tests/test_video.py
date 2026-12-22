"""Video inference (D8): smoothing, no-person path, frame counts, on synthetic videos."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import ROOT, load_script
from har.detect import CHOSEN, Box, load_detector, weights_file
from har.infer import load_model
from har.video import Smoother, count_frames, make_detect_fn, run_video

FINAL = ROOT / "models" / "final"


def write_video(path: Path, frames: list[np.ndarray], fps: float = 10.0) -> Path:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    return path


def moving_rectangle(n: int = 12, size: tuple[int, int] = (240, 160)) -> list[np.ndarray]:
    w, h = size
    frames = []
    for i in range(n):
        f = np.full((h, w, 3), 90, np.uint8)
        x = 20 + 8 * i
        cv2.rectangle(f, (x, 30), (x + 40, 140), (230, 230, 230), cv2.FILLED)
        frames.append(f)
    return frames


def blank(n: int = 8) -> list[np.ndarray]:
    return [np.zeros((160, 240, 3), np.uint8) for _ in range(n)]


def bright_box(rgb: np.ndarray) -> Box | None:
    """Fake detector: bounding box of bright pixels (the rectangle), else None."""
    ys, xs = np.nonzero(rgb.max(axis=2) > 200)
    return None if len(xs) == 0 else (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def test_smoother_ema_and_reset() -> None:
    s = Smoother(3)  # alpha = 0.5
    assert s.update(1.0) == 1.0
    assert s.update(0.0) == pytest.approx(0.5)
    assert s.update(0.0) == pytest.approx(0.25)
    s.reset()
    assert s.update(0.2) == pytest.approx(0.2)
    one = Smoother(1)
    assert [one.update(p) for p in (0.1, 0.9, 0.3)] == [0.1, 0.9, 0.3]
    with pytest.raises(ValueError):
        Smoother(0)


def test_crop_moving_rectangle_frame_count(tmp_path: Path) -> None:
    video = write_video(tmp_path / "rect.avi", moving_rectangle(12))
    s = run_video(video, tmp_path / "out.mp4", load_model(FINAL / "har_crop.pt", "crop"), bright_box)
    assert s.frames_in == s.frames_out == 12 == count_frames(tmp_path / "out.mp4")
    assert s.no_person_share == 0.0 and s.mean_fps > 0
    assert s.codec in ("avc1", "mp4v")


def test_no_person_path_resets_and_counts(tmp_path: Path) -> None:
    frames = moving_rectangle(4) + blank(3) + moving_rectangle(4)
    video = write_video(tmp_path / "gap.avi", frames)
    s = run_video(video, tmp_path / "out.mp4", load_model(FINAL / "har_crop.pt", "crop"), bright_box)
    assert s.frames_in == s.frames_out == 11
    assert s.no_person_share == pytest.approx(3 / 11)


def test_blank_video_with_real_detector(tmp_path: Path) -> None:
    if not weights_file(CHOSEN).exists():
        pytest.skip("detector weights not in the torch hub cache")
    video = write_video(tmp_path / "blank.avi", blank(5))
    detect = make_detect_fn(load_detector(CHOSEN, __import__("torch").device("cpu")), 0.5)
    s = run_video(video, tmp_path / "out.mp4", load_model(FINAL / "har_crop.pt", "crop"), detect)
    assert s.frames_in == s.frames_out == 5 and s.no_person_share == 1.0


def test_full_mode_no_detector_and_max_frames(tmp_path: Path) -> None:
    video = write_video(tmp_path / "rect.avi", moving_rectangle(10))
    model = load_model(FINAL / "har_full_head.pt", "full")
    s = run_video(video, tmp_path / "out.mp4", model, None, max_frames=6)
    assert s.frames_in == s.frames_out == 6 and s.no_person_share == 0.0


def test_crop_mode_requires_detector(tmp_path: Path) -> None:
    video = write_video(tmp_path / "rect.avi", moving_rectangle(2))
    with pytest.raises(ValueError):
        run_video(video, tmp_path / "out.mp4", load_model(FINAL / "har_crop.pt", "crop"), None)


def test_cli_full_mode(tmp_path: Path) -> None:
    video = write_video(tmp_path / "rect.avi", moving_rectangle(5))
    cli = load_script("infer_video")
    cli.main(["--video", str(video), "--output", str(tmp_path / "cli.mp4"), "--mode", "full", "--device", "cpu"])
    assert count_frames(tmp_path / "cli.mp4") == 5


def test_writer_sized_from_decoded_frames_and_frames_recorded(tmp_path: Path) -> None:
    portrait = [np.full((240, 160, 3), 90, np.uint8) for _ in range(6)]  # upright portrait frames (H > W)
    for i, f in enumerate(portrait):
        cv2.rectangle(f, (40, 40 + 5 * i), (100, 200), (230, 230, 230), cv2.FILLED)
    video = write_video(tmp_path / "portrait.avi", portrait)
    out = tmp_path / "out.mp4"
    s = run_video(video, out, load_model(FINAL / "har_crop.pt", "crop"), bright_box)
    cap = cv2.VideoCapture(str(out))
    ok, first = cap.read()
    cap.release()
    assert ok and first.shape[:2] == (240, 160)  # same orientation as the input
    assert s.frames_in == s.frames_out == len(s.frames) == 6
    assert [f.index for f in s.frames] == list(range(6))
    assert all(f.label in ("WALKING", "STANDING") and 0.5 <= f.conf <= 1 for f in s.frames)


def test_empty_video_raises(tmp_path: Path) -> None:
    bad = tmp_path / "empty.avi"
    bad.write_bytes(b"not a video")
    with pytest.raises((ValueError, FileNotFoundError)):
        run_video(bad, tmp_path / "out.mp4", load_model(FINAL / "har_full_head.pt", "full"), None)


def test_demo_timeline_per_second() -> None:
    report = load_script("demo_report")
    rows = [{"time_s": "0.0", "label": "WALKING", "confidence": "0.9"},
            {"time_s": "0.5", "label": "STANDING", "confidence": "0.7"},
            {"time_s": "1.2", "label": "NO PERSON", "confidence": ""}]
    t = report.timeline(rows)
    assert t[0] == (0, 2, 0.5, pytest.approx(0.8), 0.0)
    assert t[1][:3] == (1, 1, 0.0) and np.isnan(t[1][3]) and t[1][4] == 1.0
