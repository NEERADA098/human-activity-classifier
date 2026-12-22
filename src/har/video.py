"""Frame-by-frame video inference with overlay (D8): detector -> prominent person -> crop -> classifier -> smoothing.

Optional motion cue (D10, `motion=True`, crop mode only): the shown label is the fused decision (image OR motion).
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image

from har.detect import Box, detect_persons, prominent, rgb_to_tensor, xyxy_to_xywh
from har.infer import HarClassifier
from har.motion import MotionEstimator, fused_walking
from har.preprocess import preprocess

log = logging.getLogger(__name__)
DetectFn = Callable[[np.ndarray], Box | None]  # RGB frame -> prominent person box (x1, y1, x2, y2) or None
FPS_WINDOW = 30
WALK_COLOUR, STAND_COLOUR, NONE_COLOUR = (60, 200, 60), (0, 165, 255), (60, 60, 230)  # BGR


class Smoother:
    """Exponential moving average of P(walking) over about `n` frames: alpha = 2 / (n + 1); n = 1 means no smoothing."""

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError("smoothing window must be >= 1")
        self.alpha = 2.0 / (n + 1)
        self.value: float | None = None

    def update(self, p: float) -> float:
        self.value = p if self.value is None else self.alpha * p + (1 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


def make_detect_fn(detector: torch.nn.Module, conf: float) -> DetectFn:
    return lambda rgb: prominent(detect_persons(detector, rgb_to_tensor(rgb), conf))


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, str]:
    """Try H.264 ('avc1'), fall back to 'mp4v'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for code in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            return writer, code
        writer.release()
        log.info("codec %s not available, trying the next one", code)
    raise RuntimeError(f"cannot open a video writer for {path}")


def count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def _text(frame: np.ndarray, text: str, org: tuple[int, int], colour: tuple[int, int, int], scale: float) -> None:
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = org
    cv2.rectangle(frame, (x - 4, y - h - 6), (x + w + 4, y + base + 2), (0, 0, 0), cv2.FILLED)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, box: Box | None, label: str | None, conf: float | None, fps: float,
                 show_box: bool, extra: str | None = None) -> None:
    """Draw in place: person box, label with confidence (%) or NO PERSON, an optional second line; FPS top right."""
    scale = max(0.5, frame.shape[0] / 720)
    if label is None:
        _text(frame, "NO PERSON", (10, int(30 * scale) + 10), NONE_COLOUR, scale)
    else:
        colour = WALK_COLOUR if label == "WALKING" else STAND_COLOUR
        if show_box and box is not None:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, max(2, int(2 * scale)))
        text = label if conf is None else f"{label} {100 * conf:.0f}%"
        _text(frame, text, (10, int(30 * scale) + 10), colour, scale)
    if extra:
        _text(frame, extra, (10, int(70 * scale) + 10), (255, 255, 255), scale * 0.6)
    fps_text = f"FPS {fps:.1f}"
    (w, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, 2)
    _text(frame, fps_text, (frame.shape[1] - w - 14, int(30 * scale) + 10), (255, 255, 255), scale * 0.8)


@dataclass
class FrameResult:
    index: int
    box: Box | None
    label: str | None  # shown label: "WALKING", "STANDING" or None (no person); fused decision when motion is on
    conf: float | None  # image model's smoothed probability of the shown label; None when motion is on
    p_walk: float | None = None  # image model's smoothed P(walking); None without a person
    speed: float | None = None  # motion cue, body-heights per second (None: motion off or undefined)
    scale_rate: float | None = None  # motion cue, per second
    image_walk: bool | None = None  # variant (a); None without a person
    motion_walk: bool | None = None  # variant (b); None without a person or with motion off


@dataclass
class VideoSummary:
    frames_in: int
    frames_out: int
    mean_fps: float
    device: str
    no_person_share: float
    codec: str
    walking_share: float
    fps_in: float = 0.0
    frames: list[FrameResult] = field(default_factory=list)


@torch.no_grad()
def run_video(video: Path, output: Path | None, model: HarClassifier, detect_fn: DetectFn | None,
              threshold: float = 0.5, smooth: int = 5, max_frames: int | None = None,
              device: torch.device = torch.device("cpu"), motion: bool = False) -> VideoSummary:
    """Annotate `video` into `output` (None: no video is written, frames_out = 0).

    Crop mode needs detect_fn; full mode passes None (no detector). motion=True (crop mode only) adds the D10 motion
    cue and shows the fused decision (image OR motion).
    """
    mode = model.config["mode"]
    if mode == "crop" and detect_fn is None:
        raise ValueError("crop mode needs a person detector")
    if motion and mode != "crop":
        raise ValueError("the motion cue needs person boxes: use crop mode")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    # The writer is opened on the first frame, sized from the decoded frame itself: with rotation metadata
    # (portrait phone clips) OpenCV returns upright frames but may report the unrotated width/height.
    writer: cv2.VideoWriter | None = None
    codec = ""
    frames: list[FrameResult] = []
    model = model.to(device).eval()
    smoother = Smoother(smooth)
    mover = MotionEstimator(fps_in) if motion else None
    times: deque[float] = deque(maxlen=FPS_WINDOW)
    all_times: list[float] = []
    n_in = no_person = walking = 0
    try:
        while max_frames is None or n_in < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None and output is not None:
                writer, codec = open_writer(output, fps_in, (frame.shape[1], frame.shape[0]))
            n_in += 1
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            box = detect_fn(rgb) if mode == "crop" else None  # type: ignore[misc]
            reading = mover.update(box) if mover else None
            label = conf = p = None
            image_walk = motion_walk = None
            if mode == "crop" and box is None:
                smoother.reset()
                no_person += 1
            else:
                x = preprocess(Image.fromarray(rgb), xyxy_to_xywh(box) if box else None, mode,
                               model.config["margin"])
                p = smoother.update(float(model(x.unsqueeze(0).to(device))[0]))
                image_walk = p > threshold
                if reading is not None:
                    motion_walk = reading.walking
                    walk = fused_walking(reading.walking, p, threshold)
                else:
                    walk = image_walk
                walking += walk
                label = "WALKING" if walk else "STANDING"
                if reading is None:
                    conf = p if walk else 1 - p
            dt = time.perf_counter() - t0
            times.append(dt)
            all_times.append(dt)
            if writer is not None:
                extra = None
                if reading is not None:
                    sp = "n/a" if reading.speed is None else f"{reading.speed:.2f}"
                    sc = "n/a" if reading.scale_rate is None else f"{reading.scale_rate:.2f}"
                    pw = "" if p is None else f" | image P(walk) {p:.2f}"
                    extra = f"mode fused (image OR motion) | speed {sp} body-h/s | scale {sc}/s{pw}"
                draw_overlay(frame, box, label, conf, len(times) / sum(times), show_box=mode == "crop", extra=extra)
                writer.write(frame)
            frames.append(FrameResult(n_in - 1, box, label, conf, p,
                                      reading.speed if reading else None, reading.scale_rate if reading else None,
                                      image_walk, motion_walk))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if n_in == 0:
        raise ValueError(f"no frames could be read from {video}")
    n_out = count_frames(output) if output is not None else 0
    classified = n_in - no_person
    return VideoSummary(frames_in=n_in, frames_out=n_out,
                        mean_fps=len(all_times) / sum(all_times) if all_times else 0.0, device=device.type,
                        no_person_share=no_person / n_in if n_in else 0.0, codec=codec,
                        walking_share=walking / classified if classified else 0.0, fps_in=fps_in, frames=frames)
