"""Protocol v2 (D7): CV folds keep groups together, never contain test images, and are reproducible."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from conftest import ROOT
from har.cv import bootstrap_ci, load_pool, make_folds, metrics, nested_cv
from har.keypoints import NAMES, pose_features

MANIFESTS = ROOT / "data" / "manifests"
SPLITS = MANIFESTS / "splits.csv"
FOLDS = MANIFESTS / "cv_folds.csv"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_ids() -> set[str]:
    return {r["coco_id"] for r in read(SPLITS) if r["split"] == "test"}


test_ids.__test__ = False  # helper, not a test


def test_pool_is_train_plus_val_only() -> None:
    pool = load_pool(SPLITS)
    assert {r["split"] for r in pool} == {"train", "val"}
    assert len(pool) == sum(r["split"] in ("train", "val") for r in read(SPLITS))
    assert not {r["coco_id"] for r in pool} & test_ids()


def test_make_folds_refuses_test_rows() -> None:
    rows = read(SPLITS)
    with pytest.raises(ValueError):
        make_folds(rows)


def test_no_test_id_anywhere() -> None:
    tid = test_ids()
    assert tid, "splits.csv should still define a test split"
    assert not {r["coco_id"] for r in read(FOLDS)} & tid
    for mode in ("crop", "full"):
        path = ROOT / "outputs" / "features" / f"{mode}.npz"
        if path.exists():
            assert not set(np.load(path)["coco_id"].tolist()) & tid


def test_fold_groups_never_split() -> None:
    folds_of: dict[str, set[str]] = defaultdict(set)
    for r in read(FOLDS):
        folds_of[r["group"]].add(r["fold"])
    assert all(len(f) == 1 for f in folds_of.values())
    assert any(g.startswith("series_") for g in folds_of)


def test_same_seed_identical_folds_and_matches_file() -> None:
    pool = load_pool(SPLITS)
    a, b = make_folds(pool, 5, 42), make_folds(pool, 5, 42)
    assert a == b
    assert a == {r["coco_id"]: int(r["fold"]) for r in read(FOLDS)}
    assert sorted(set(a.values())) == [0, 1, 2, 3, 4]


def test_synthetic_groups_stay_together() -> None:
    pool = [{"coco_id": str(i), "class": "walking" if i % 3 == 0 else "standing", "group": f"g{i // 4}",
             "split": "train"} for i in range(80)]
    folds = make_folds(pool, 5, 7)
    by_group: dict[str, set[int]] = defaultdict(set)
    for r in pool:
        by_group[r["group"]].add(folds[r["coco_id"]])
    assert all(len(v) == 1 for v in by_group.values())


def test_nested_cv_out_of_fold_with_extra_and_imputation() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] > 0).astype(int)
    X[3, 1] = np.nan
    oof, chosen = nested_cv(X, y, np.arange(60), np.arange(60) % 5, X_extra=X.copy(), impute=True)
    assert not np.isnan(oof).any() and len(chosen) == 5
    assert metrics(y, oof)["acc"] > 0.8


def test_bootstrap_ci_contains_point_and_is_seeded() -> None:
    y = np.array([0, 1] * 20)
    p = np.linspace(0, 1, 40)
    a, b = bootstrap_ci(y, p, n=200, seed=1), bootstrap_ci(y, p, n=200, seed=1)
    assert a == b
    for point, lo, hi in a.values():
        assert lo <= point <= hi or np.isclose(lo, point) or np.isclose(hi, point)


def test_pose_features_definitions() -> None:
    pts = {"left_shoulder": (40, 20), "right_shoulder": (60, 20), "left_hip": (45, 60), "right_hip": (55, 60),
           "left_knee": (40, 90), "right_knee": (60, 80), "left_ankle": (30, 120), "right_ankle": (70, 100)}
    kp: list[float] = []
    for n in NAMES:
        kp += [*pts[n], 2] if n in pts else [0, 0, 0]
    f = pose_features({"keypoints": kp, "bbox": [0, 0, 100, 200]})
    assert f["ankle_sep_x_over_torso"] == pytest.approx(40 / 40)
    assert f["ankle_dy_over_leg"] == pytest.approx(20 / 50)
    assert f["hip_over_shoulder_width"] == pytest.approx(10 / 20)
    assert f["knee_ankle_dy_over_boxh"] == pytest.approx(25 / 200)
    assert f["hip_knee_dy_over_boxh"] == pytest.approx(25 / 200)
    kp[3 * NAMES.index("left_ankle") + 2] = 1  # labelled but not visible -> missing
    assert np.isnan(pose_features({"keypoints": kp, "bbox": [0, 0, 100, 200]})["ankle_sep_x_over_torso"])
