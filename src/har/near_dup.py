"""Perceptual hash (DCT pHash, 64 bits) and cross-split near-duplicate search. OpenCV + numpy only."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def phash(img_bgr: np.ndarray) -> int:
    """64-bit pHash: grayscale 32x32, DCT, low-frequency 8x8 block, each bit = coefficient > median (DC excluded)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    block = cv2.dct(small)[:8, :8].flatten()
    bits = block > np.median(block[1:])
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def cross_split_matches(hashes: Sequence[int], splits: Sequence[str],
                        max_distance: int) -> list[tuple[int, int, int]]:
    """Return (i, j, hamming distance) for pairs in different splits with distance <= max_distance, i < j."""
    h = np.array(hashes, dtype=np.uint64)
    s = np.array(splits)
    out: list[tuple[int, int, int]] = []
    for i in range(len(h) - 1):
        d = np.bitwise_count(h[i] ^ h[i + 1:])
        hits = np.nonzero((d <= max_distance) & (s[i + 1:] != s[i]))[0]
        out.extend((i, i + 1 + int(k), int(d[k])) for k in hits)
    return out
