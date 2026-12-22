"""Motion cue (D10): estimator arithmetic, and synthetic videos through run_video with a fake detector."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import ROOT
from har.detect import Box
from har.infer import load_model
from har.motion import SPEED_THRESHOLD, UNDEFINED, MotionEstimator, fused_walking
from har.video import run_video

FINAL = ROOT / "models" / "final"
W, H, RECT_H = 480, 200, 110  # frame size and rectangle ("person") height in px


def box_at(x: float, y: float = 40.0, h: float = 100.0, w: float = 40.0) -> Box:
    return (x, y, x + w, y + h)


# ---------- estimator ----------

def test_static_box_is_standing_with_zero_speed() -> None:
    m = MotionEstimator(fps=25)
    readings = [m.update(box_at(100)) for _ in range(30)]
    assert readings[0] == UNDEFINED
    assert all(r.defined and r.speed == 0.0 and r.scale_rate == 0.0 and not r.walking for r in readings[7:])


def test_known_lateral_speed() -> None:
    # 3 px per frame at 25 fps on a 100 px tall box = 0.75 body-heights per second
    m = MotionEstimator(fps=25)
    r = [m.update(box_at(100 + 3 * i)) for i in range(30)][-1]
    assert r.speed == pytest.approx(0.75) and r.walking


def test_slow_drift_below_threshold_is_standing() -> None:
    # 0.4 px per frame at 25 fps on 100 px = 0.10 body-heights per second, below 0.2
    m = MotionEstimator(fps=25)
    r = [m.update(box_at(100 + 0.4 * i)) for i in range(30)][-1]
    assert r.speed == pytest.approx(0.10) and not r.walking


def test_zero_mean_jitter_cancels_in_signed_median() -> None:
    # +-3 px of random box jitter on a 300 px box at 30 fps: per-frame magnitudes reach 0.6 body-heights/s,
    # but the signed median stays far below the threshold
    rng = np.random.default_rng(0)
    m = MotionEstimator(fps=30)
    speeds = []
    for _ in range(300):
        j = rng.uniform(-3, 3, 4)
        r = m.update((200 + j[0], 50 + j[1], 300 + j[2], 350 + j[3]))
        if r.defined:
            speeds.append(max(r.speed, r.scale_rate))  # type: ignore[type-var]
    assert max(speeds) < SPEED_THRESHOLD


def test_walking_towards_camera_detected_by_scale_rate() -> None:
    # box grows 2% per frame around a fixed centre at 25 fps: ln(1.02) * 25 = 0.495 per second
    m = MotionEstimator(fps=25)
    for i in range(30):
        h = 100 * 1.02 ** i
        r = m.update((200 - h / 4, 100 - h / 2, 200 + h / 4, 100 + h / 2))
    assert r.speed == pytest.approx(0.0, abs=1e-9)
    assert r.scale_rate == pytest.approx(math.log(1.02) * 25) and r.walking


def test_window_needs_half_its_samples_and_resets_without_person() -> None:
    m = MotionEstimator(fps=10)  # window 5 samples, at least 3
    assert m.window == 5 and m.min_samples == 3
    out = [m.update(box_at(100 + 10 * i)) for i in range(4)]  # 0, 1, 2, 3 samples
    assert [r.defined for r in out] == [False, False, False, True]
    assert m.update(None) == UNDEFINED
    assert not m.update(box_at(200)).defined  # window cleared


def test_fused_rule() -> None:
    assert fused_walking(True, 0.1) and fused_walking(False, 0.6)
    assert not fused_walking(False, 0.5) and not fused_walking(False, 0.2)


# ---------- synthetic videos through the real pipeline (fake detector, real classifier) ----------

def write_video(path: Path, frames: list[np.ndarray], fps: float) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for f in frames:
        writer.write(f)
    writer.release()
    return path


def scene(rect_x: int, background_shift: int = 0) -> np.ndarray:
    """Grey textured background (vertical stripes) with a bright 40 x RECT_H rectangle."""
    f = np.full((H, W, 3), 90, np.uint8)
    for x in range(-W, 2 * W, 40):
        xs = x + background_shift
        cv2.rectangle(f, (xs, 0), (xs + 10, H), (120, 120, 120), cv2.FILLED)
    cv2.rectangle(f, (rect_x, 45), (rect_x + 40, 45 + RECT_H - 1), (235, 235, 235), cv2.FILLED)
    return f


def bright_box(rgb: np.ndarray) -> Box | None:
    """Fake person detector: bounding box of the bright pixels."""
    ys, xs = np.nonzero(rgb.max(axis=2) > 200)
    return None if len(xs) == 0 else (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


@pytest.fixture(scope="module")
def crop_model():  # type: ignore[no-untyped-def]
    return load_model(FINAL / "har_crop.pt", "crop")


def defined(frames):  # type: ignore[no-untyped-def]
    return [f for f in frames if f.speed is not None]


def test_video_static_rectangle_gives_standing(tmp_path: Path, crop_model) -> None:  # type: ignore[no-untyped-def]
    video = write_video(tmp_path / "static.avi", [scene(200) for _ in range(20)], fps=10)
    s = run_video(video, None, crop_model, bright_box, motion=True)
    assert s.frames_in == 20 and s.frames_out == 0
    d = defined(s.frames)
    assert len(d) == 17  # the first 3 frames have fewer than half a window of samples
    assert all(f.speed == pytest.approx(0.0, abs=1e-9) and f.motion_walk is False for f in d)
    # the shown label is the fused one: WALKING only where the image model says so
    assert all((f.label == "WALKING") == bool(f.image_walk) for f in s.frames)


def test_video_rectangle_at_known_speed_gives_walking(tmp_path: Path, crop_model) -> None:  # type: ignore[no-untyped-def]
    # 4 px per frame at 10 fps on a 110 px rectangle = 40 / 110 = 0.364 body-heights per second
    video = write_video(tmp_path / "moving.avi", [scene(40 + 4 * i) for i in range(30)], fps=10)
    s = run_video(video, tmp_path / "moving_out.mp4", crop_model, bright_box, motion=True)
    assert s.frames_in == s.frames_out == 30
    d = defined(s.frames)
    assert len(d) == 27
    assert all(f.speed == pytest.approx(40 / RECT_H, abs=0.01) and f.motion_walk for f in d)
    assert all(f.label == "WALKING" for f in d)  # fused: motion alone is enough
    assert s.walking_share >= 27 / 30


def test_video_camera_pan_reads_as_walking_limitation(tmp_path: Path, crop_model) -> None:  # type: ignore[no-untyped-def]
    """Documents the D10 limitation: a STANDING person filmed by a panning camera moves in the image, so the motion
    cue says walking. Here the whole scene (background and person) shifts 4 px per frame."""
    video = write_video(tmp_path / "pan.avi", [scene(40 + 4 * i, background_shift=4 * i) for i in range(30)], fps=10)
    s = run_video(video, None, crop_model, bright_box, motion=True)
    d = defined(s.frames)
    assert d and all(f.motion_walk for f in d)  # wrong by design: static camera assumed


def test_motion_needs_crop_mode(tmp_path: Path) -> None:
    video = write_video(tmp_path / "v.avi", [scene(200) for _ in range(3)], fps=10)
    with pytest.raises(ValueError, match="crop mode"):
        run_video(video, None, load_model(FINAL / "har_full_head.pt", "full"), None, motion=True)
