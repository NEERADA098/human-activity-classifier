"""Option B split of reviewed COCO keepers: caps before splitting, grouped test hold-out, stratified train/val.

Every random step uses its own random.Random(seed), and inputs are sorted first, so output depends only on the seed.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Item:
    coco_id: str
    review_id: str
    cls: str
    source_split: str
    license_id: str
    has_umbrella: bool


def apply_caps(pool: list[Item], tennis_ids: list[str], max_tennis: int, max_umbrella_share: float,
               seed: int) -> tuple[list[Item], list[tuple[Item, str]]]:
    """Option B caps on walking, before splitting. Returns (kept, [(dropped item, reason)]).

    1. Keep at most max_tennis of the walking images whose review_id is in tennis_ids (random drop).
    2. Drop random walking umbrella images until they are <= max_umbrella_share of the walking pool.
    """
    rng = random.Random(seed)
    by_review = {i.review_id: i for i in pool}
    dropped: list[tuple[Item, str]] = []
    tennis = sorted((by_review[t] for t in tennis_ids if t in by_review), key=lambda i: i.review_id)
    for i in rng.sample(tennis, max(0, len(tennis) - max_tennis)):
        dropped.append((i, f"tennis-court cap: keep {max_tennis} of {len(tennis)}"))
    gone = {i.coco_id for i, _ in dropped}
    walking = [i for i in pool if i.cls == "walking" and i.coco_id not in gone]
    umbrella = sorted((i for i in walking if i.has_umbrella), key=lambda i: int(i.coco_id))
    non_umbrella = len(walking) - len(umbrella)
    allowed = int(max_umbrella_share * non_umbrella / (1 - max_umbrella_share))  # u / (u + n) <= share
    for i in rng.sample(umbrella, max(0, len(umbrella) - allowed)):
        dropped.append((i, f"umbrella cap: walking umbrella <= {max_umbrella_share:.0%}"))
    gone = {i.coco_id for i, _ in dropped}
    return [i for i in pool if i.coco_id not in gone], dropped


def make_groups(items: list[Item], series: list[list[str]]) -> dict[str, str]:
    """coco_id -> group name. Each listed series (review ids) is one group; every other image is its own group."""
    by_review = {i.review_id: i for i in items}
    group = {i.coco_id: f"img{i.coco_id}" for i in items}
    for members in series:
        present = [by_review[m] for m in members if m in by_review]
        for i in present:
            group[i.coco_id] = "series_" + "_".join(members)
    return group


def _take(groups: list[tuple[str, int]], target: int) -> set[str]:
    """Take groups in the given order while they fit; skip any group that would overshoot the target."""
    taken, n = set(), 0
    for g, size in groups:
        if n + size <= target:
            taken.add(g)
            n += size
    if n != target:
        raise ValueError(f"could not reach exactly {target} images with whole groups (got {n})")
    return taken


def assign_splits(items: list[Item], group: dict[str, str], test_per_class: int, val_fraction: float,
                  seed: int) -> dict[str, str]:
    """coco_id -> split. Test: test_per_class images per class, whole groups, random with seed.
    Remaining: about val_fraction of each class's images to val (whole groups), the rest to train."""
    sizes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    classes_of_group: dict[str, set[str]] = defaultdict(set)
    for i in items:
        sizes[i.cls][group[i.coco_id]] += 1
        classes_of_group[group[i.coco_id]].add(i.cls)
    mixed = sorted(g for g, c in classes_of_group.items() if len(c) > 1)
    if mixed:
        raise ValueError(f"groups span more than one class: {mixed}")

    split_of_group: dict[str, str] = {}
    test_rng, val_rng = random.Random(seed), random.Random(seed)
    for cls in sorted(sizes):
        groups = sorted(sizes[cls].items())
        test_rng.shuffle(groups)
        for g in _take(groups, test_per_class):
            split_of_group[g] = "test"
    for cls in sorted(sizes):
        rest = sorted((g, n) for g, n in sizes[cls].items() if g not in split_of_group)
        val_rng.shuffle(rest)
        n_val = round(val_fraction * sum(n for _, n in rest))
        val = _take(rest, n_val)
        for g, _ in rest:
            split_of_group[g] = "val" if g in val else "train"
    return {i.coco_id: split_of_group[group[i.coco_id]] for i in items}
