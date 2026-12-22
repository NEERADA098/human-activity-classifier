"""Motion cue for video (docs/DECISIONS.md, D10): how fast the person box moves, in body-heights per second.

For each pair of consecutive frames that both have a person box:
  vx, vy = box-centre displacement x fps / mean box height     (body-heights per second, signed)
  vs     = ln(h_t / h_{t-1}) x fps                              (scale change per second, signed)
Over the last 0.5 s of such samples the median of each signed component is taken: detector jitter is roughly
zero-mean and cancels in a signed median, while steady motion does not. speed = |(median vx, median vy)|,
scale rate = |median vs|. WALKING if max(speed, scale rate) >= 0.2.

The threshold 0.2 comes from physical reasoning (D10), not from data: walking at about 1.3 m/s is about 0.7
body-heights/s across the image; standing sway is below about 0.05. A static camera is assumed: panning moves the
box and reads as walking.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from har.detect import Box

WINDOW_S = 0.5
SPEED_THRESHOLD = 0.2  # body-heights per second; fixed in D10, never tuned on benchmark clips


@dataclass(frozen=True)
class MotionReading:
    speed: float | None  # body-heights per second (None: not enough samples)
    scale_rate: float | None  # per second
    walking: bool  # decision of the motion-only variant (b); False when undefined

    @property
    def defined(self) -> bool:
        return self.speed is not None


UNDEFINED = MotionReading(None, None, False)


class MotionEstimator:
    """Feed one prominent-person box (or None) per frame; get the motion reading for that frame."""

    def __init__(self, fps: float, window_s: float = WINDOW_S, threshold: float = SPEED_THRESHOLD) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = fps
        self.threshold = threshold
        self.window = max(1, round(window_s * fps))  # samples covering window_s (one sample per frame interval)
        self.min_samples = max(1, math.ceil(self.window / 2))
        self.samples: deque[tuple[float, float, float]] = deque(maxlen=self.window)
        self.prev: Box | None = None

    def reset(self) -> None:
        self.samples.clear()
        self.prev = None

    def update(self, box: Box | None) -> MotionReading:
        if box is None:  # no person: clear the window (D10)
            self.reset()
            return UNDEFINED
        if self.prev is not None:
            self.samples.append(self._sample(self.prev, box))
        self.prev = box
        if len(self.samples) < self.min_samples:
            return UNDEFINED
        arr = np.asarray(self.samples)
        mx, my, ms = np.median(arr, axis=0)
        speed, scale = float(math.hypot(mx, my)), float(abs(ms))
        return MotionReading(speed, scale, max(speed, scale) >= self.threshold)

    def _sample(self, a: Box, b: Box) -> tuple[float, float, float]:
        ha, hb = max(a[3] - a[1], 1.0), max(b[3] - b[1], 1.0)
        h = (ha + hb) / 2
        dx = ((b[0] + b[2]) - (a[0] + a[2])) / 2
        dy = ((b[1] + b[3]) - (a[1] + a[3])) / 2
        return (dx * self.fps / h, dy * self.fps / h, math.log(hb / ha) * self.fps)


def fused_walking(motion_walking: bool, p_walking_smoothed: float, threshold: float = 0.5) -> bool:
    """Variant (c): WALKING if the motion cue says walking or the image model does (D8 rule: P > threshold)."""
    return motion_walking or p_walking_smoothed > threshold
