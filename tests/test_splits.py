from __future__ import annotations

from collections import Counter

import pytest

from har.config import DataConfig
from har.splits import assign_splits, balance_classes, evenly_subsample, groups_in_multiple_splits


def cfg(**kw: object) -> DataConfig:
    base = dict(test_locations=("office",), test_persons=("carl",), frame_spacing_s=1.5,
                max_frames_per_clip=12, max_long_side=640, val_fraction=0.2, seed=42)
    base.update(kw)
    return DataConfig(**base)  # type: ignore[arg-type]


def clip(label: str, person: str, location: str, n: int) -> dict[str, str]:
    return {"clip_file": f"{label}_{person}_{location}_{n:02d}.mov", "label": label, "person": person,
            "location": location, "role": "dataset"}


def test_test_split_by_location_or_person() -> None:
    clips = [clip("standing", "anna", "office", 1), clip("walking", "carl", "home", 1),
             *[clip(lab, "anna", "home", i) for lab in ("standing", "walking") for i in range(10)]]
    s = assign_splits(clips, cfg())
    assert s["standing_anna_office_01.mov"] == "test"   # test location
    assert s["walking_carl_home_01.mov"] == "test"      # test person
    rest = Counter((c["label"], s[c["clip_file"]]) for c in clips[2:])
    assert rest == {("standing", "train"): 8, ("standing", "val"): 2,
                    ("walking", "train"): 8, ("walking", "val"): 2}


def test_split_is_deterministic_and_every_clip_has_one_split() -> None:
    clips = [clip(lab, p, "home", i) for lab in ("standing", "walking") for p in ("a", "b") for i in range(7)]
    s1, s2 = assign_splits(clips, cfg()), assign_splits(list(reversed(clips)), cfg())
    assert s1 == s2
    assert set(s1) == {c["clip_file"] for c in clips}
    assert assign_splits(clips, cfg(seed=1)) != s1


def test_small_label_gets_one_val_clip() -> None:
    clips = [clip("standing", "a", "home", i) for i in range(2)]
    assert sorted(assign_splits(clips, cfg()).values()) == ["train", "val"]


def test_demo_clips_rejected() -> None:
    with pytest.raises(ValueError):
        assign_splits([{**clip("demo", "a", "home", 1), "role": "demo"}], cfg())


def test_evenly_subsample() -> None:
    assert evenly_subsample(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert evenly_subsample(list(range(7)), 7) == list(range(7))
    assert evenly_subsample(list(range(7)), 0) == []
    with pytest.raises(ValueError):
        evenly_subsample([1, 2], 3)


def test_balance_classes_equalizes_counts() -> None:
    rows = [{"label": "standing", "i": str(i)} for i in range(5)] + [{"label": "walking", "i": str(i)} for i in range(13)]
    kept = balance_classes(rows)
    assert Counter(r["label"] for r in kept) == {"standing": 5, "walking": 5}
    assert [r["i"] for r in kept if r["label"] == "walking"] == ["0", "2", "5", "7", "10"]


def test_groups_in_multiple_splits() -> None:
    rows = [{"group_id": "a", "split": "train"}, {"group_id": "a", "split": "train"},
            {"group_id": "b", "split": "train"}, {"group_id": "b", "split": "test"}]
    assert groups_in_multiple_splits(rows) == {"b": {"train", "test"}}


# ---- COCO option B split (har.coco_splits, scripts/make_splits.py) ----

import csv as _csv  # noqa: E402
from pathlib import Path  # noqa: E402

from har import coco_splits  # noqa: E402  (module import: its assign_splits differs from har.splits')
from har.coco_splits import Item, apply_caps, make_groups  # noqa: E402

TENNIS = ["W141", "W144", "W160", "W167", "W172"]


def coco_pool() -> list[Item]:
    items = [Item(str(1000 + k), f"S{k:03d}", "standing", "train2017", str(1 + k % 7), k % 9 == 0) for k in range(1, 81)]
    items += [Item(str(5000 + k), f"W{k:03d}", "walking", "val2017" if k > 170 else "train2017", str(1 + k % 6),
                   k % 3 == 0 and f"W{k:03d}" not in TENNIS) for k in range(91, 181)]
    return items


def build(seed: int = 42) -> tuple[list[Item], dict[str, str], dict[str, str]]:
    items, _ = apply_caps(coco_pool(), TENNIS, 3, 0.25, seed)
    group = make_groups(items, [["W091", "W109"]])
    return items, group, coco_splits.assign_splits(items, group, 25, 0.2, seed)


def test_coco_caps() -> None:
    kept, dropped = apply_caps(coco_pool(), TENNIS, 3, 0.25, 42)
    ids = {i.review_id for i in kept}
    assert len(ids & set(TENNIS)) == 3
    walking = [i for i in kept if i.cls == "walking"]
    assert sum(i.has_umbrella for i in walking) <= 0.25 * len(walking)
    assert {i.coco_id for i, _ in dropped}.isdisjoint({i.coco_id for i in kept})
    assert all(i.cls == "walking" for i, _ in dropped)


def test_coco_every_id_in_exactly_one_split() -> None:
    items, _, split = build()
    assert sorted(split) == sorted(i.coco_id for i in items)   # dict: one split per id, none missing
    by_split = {s: {c for c, sp in split.items() if sp == s} for s in ("train", "val", "test")}
    assert not (by_split["train"] & by_split["val"] or by_split["train"] & by_split["test"]
                or by_split["val"] & by_split["test"])


def test_coco_group_never_split() -> None:
    items, group, split = build()
    series = {g for g in group.values() if g.startswith("series_")}
    assert series == {"series_W091_W109"}
    splits_per_group: dict[str, set[str]] = {}
    for c, g in group.items():
        splits_per_group.setdefault(g, set()).add(split[c])
    assert all(len(s) == 1 for s in splits_per_group.values())


def test_coco_test_is_25_per_class_and_val_about_20_percent() -> None:
    items, _, split = build()
    counts = Counter((i.cls, split[i.coco_id]) for i in items)
    assert counts[("standing", "test")] == counts[("walking", "test")] == 25
    for cls in ("standing", "walking"):
        rest = counts[(cls, "train")] + counts[(cls, "val")]
        assert counts[(cls, "val")] == round(0.2 * rest)


def test_coco_same_seed_same_output() -> None:
    assert build(42) == build(42)
    assert build(42)[2] != build(7)[2]


def test_committed_splits_csv() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "manifests" / "splits.csv"
    if not path.exists():
        pytest.skip("splits.csv not built")
    with path.open() as f:
        rows = list(_csv.DictReader(f))
    ids = [r["coco_id"] for r in rows]
    assert len(ids) == len(set(ids))                      # each id once, so in exactly one split
    groups: dict[str, set[str]] = {}
    for r in rows:
        groups.setdefault(r["group"], set()).add(r["split"])
    assert all(len(s) == 1 for s in groups.values())
    test = Counter(r["class"] for r in rows if r["split"] == "test")
    assert test == {"standing": 25, "walking": 25}
