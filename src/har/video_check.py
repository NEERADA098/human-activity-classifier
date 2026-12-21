"""Helpers for the D9 video-domain diagnostic and the resolution-sensitivity check."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np
from PIL import Image

HEIGHT_BUCKETS = ("<0.4", "0.4-0.7", ">0.7")


def sample_clips(paths: Sequence[Path], n: int, seed: int = 42) -> list[Path]:
    """random.Random(seed).sample over the sorted paths (order-independent input)."""
    ordered = sorted(paths)
    return random.Random(seed).sample(ordered, min(n, len(ordered)))


def every_nth_frame(path: Path, step: int = 5) -> Iterator[tuple[int, np.ndarray]]:
    """(frame index, BGR frame) for frame indices 0, step, 2*step, ... (decodes every frame, keeps every step-th)."""
    cap = cv2.VideoCapture(str(path))
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                yield i, frame
            i += 1
    finally:
        cap.release()


def height_bucket(box_h: float, frame_h: float) -> str:
    f = box_h / frame_h
    return HEIGHT_BUCKETS[0] if f < 0.4 else HEIGHT_BUCKETS[1] if f <= 0.7 else HEIGHT_BUCKETS[2]


def touches_bottom(y2: float, frame_h: float, frac: float = 0.05) -> bool:
    """Box bottom within `frac` of the frame bottom (legs possibly cut off)."""
    return y2 >= frame_h * (1 - frac)


def rate_summary(rates: Sequence[float]) -> dict[str, float]:
    r = np.asarray(rates, dtype=float)
    return {"n": float(len(r)), "median": float(np.median(r)), "q25": float(np.percentile(r, 25)),
            "q75": float(np.percentile(r, 75)), "share_ge_05": float((r >= 0.5).mean())}


def shrink_to_box_height(img: Image.Image, box: Sequence[float],
                         target_h: float = 100.0) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Resize so the (x, y, w, h) box is about target_h px tall; return the image and the box scaled to it.

    Only shrinks: an image whose box is already <= target_h is returned unchanged.
    """
    x, y, w, h = box
    s = target_h / h
    if s >= 1:
        return img, (x, y, w, h)
    new_w, new_h = max(1, round(img.width * s)), max(1, round(img.height * s))
    sx, sy = new_w / img.width, new_h / img.height
    return img.resize((new_w, new_h), Image.BILINEAR), (x * sx, y * sy, w * sx, h * sy)
