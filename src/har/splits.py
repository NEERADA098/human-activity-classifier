"""Grouped train/val/test split of own clips, and per-split class balancing (docs/DECISIONS.md, D3)."""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Mapping, Sequence, TypeVar

from har.config import DataConfig

SPLITS = ("train", "val", "test")
T = TypeVar("T")


def assign_splits(clips: Sequence[Mapping[str, str]], cfg: DataConfig) -> dict[str, str]:
    """Map clip_file -> split.

    Test: location in cfg.test_locations or person in cfg.test_persons.
    The rest: per label, shuffled with cfg.seed; round(n * val_fraction) clips go to val
    (at least 1 and at most n-1 when n >= 2), the others to train.
    """
    if any(c["role"] == "demo" for c in clips):
        raise ValueError("demo clips must not be split")
    out: dict[str, str] = {}
    rest: dict[str, list[str]] = defaultdict(list)
    for c in clips:
        if c["location"] in cfg.test_locations or c["person"] in cfg.test_persons:
            out[c["clip_file"]] = "test"
        else:
            rest[c["label"]].append(c["clip_file"])
    rng = random.Random(cfg.seed)
    for label in sorted(rest):
        names = sorted(rest[label])
        rng.shuffle(names)
        n = len(names)
        n_val = min(max(1, round(n * cfg.val_fraction)), n - 1) if n >= 2 else 0
        for i, name in enumerate(names):
            out[name] = "val" if i < n_val else "train"
    return out


def evenly_subsample(items: Sequence[T], k: int) -> list[T]:
    """Keep k items spread evenly over the sequence (order preserved)."""
    n = len(items)
    if not 0 <= k <= n:
        raise ValueError(f"cannot keep {k} of {n}")
    return [items[i * n // k] for i in range(k)]


def balance_classes(rows: Sequence[Mapping[str, str]]) -> list[Mapping[str, str]]:
    """Within one split: evenly subsample the larger class down to the size of the smaller one.

    Rows should be sorted (by clip, then frame) so subsampling spreads across clips.
    """
    by_label: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    if not by_label:
        return []
    k = min(len(v) for v in by_label.values())
    kept: list[Mapping[str, str]] = []
    for label in sorted(by_label):
        kept.extend(evenly_subsample(by_label[label], k))
    return kept


def groups_in_multiple_splits(rows: Sequence[Mapping[str, str]]) -> dict[str, set[str]]:
    """Return group_id -> splits for every group that appears in more than one split (should be empty)."""
    seen: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        seen[r["group_id"]].add(r["split"])
    return {g: s for g, s in seen.items() if len(s) > 1}
