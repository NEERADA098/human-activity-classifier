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
