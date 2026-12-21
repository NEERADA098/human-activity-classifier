"""Frame selection, reading and resizing for own clips."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def select_frame_indices(fps: float, frame_count: int, spacing_s: float, max_frames: int,
                         skip_s: float = 1.0) -> list[int]:
    """Evenly spaced frame indices, at least spacing_s apart, skipping the first and last skip_s seconds.

    Works in whole frames: the minimum gap is rounded up, so the gap is never shorter than spacing_s.
    Returns [] if the clip is too short to leave any frame after skipping.
    """
    if fps <= 0 or frame_count <= 0:
        return []
    margin = math.ceil(skip_s * fps - 1e-9)
    min_gap = max(1, math.ceil(spacing_s * fps - 1e-9))
    first, last = margin, frame_count - 1 - margin
    if last < first:
        return []
    span = last - first
    count = min(max_frames, span // min_gap + 1)
    if count == 1:
        return [(first + last) // 2]
    return [first + i * span // (count - 1) for i in range(count)]


def read_frames(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    """Read the given frame indices (BGR) by decoding sequentially; seeking can be inexact in some formats."""
    wanted = set(indices)
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(path))
    try:
        for idx in range(max(indices) + 1 if indices else 0):
            if not cap.grab():
                break
            if idx in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    out[idx] = frame
    finally:
        cap.release()
    missing = sorted(wanted - set(out))
    if missing:
        raise RuntimeError(f"{path.name}: could not read frames {missing}")
    return out


def resize_long_side(img: np.ndarray, max_long_side: int) -> np.ndarray:
    """Shrink so the longer side is at most max_long_side; never enlarges."""
    h, w = img.shape[:2]
    scale = max_long_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
