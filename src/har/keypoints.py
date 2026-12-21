"""Diagnostic (b) only: pose features from human-annotated COCO keypoints. Not available on video.

A keypoint counts as present only if its visibility flag v == 2 (labelled and visible). Definitions:
  torso  = distance(shoulder midpoint, hip midpoint)
  leg    = distance(hip midpoint, ankle midpoint)
  ankle_sep_x_over_torso    = |x_left_ankle - x_right_ankle| / torso
  ankle_dy_over_leg         = |y_left_ankle - y_right_ankle| / leg
  hip_over_shoulder_width   = distance(left hip, right hip) / distance(left shoulder, right shoulder)
  knee_ankle_dy_over_boxh   = mean over sides with both points of (y_ankle - y_knee) / box height
  hip_knee_dy_over_boxh     = mean over sides with both points of (y_knee - y_hip) / box height
A feature is NaN when any point it needs is missing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
         "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
         "right_ankle"]
FEATURES = ["ankle_sep_x_over_torso", "ankle_dy_over_leg", "hip_over_shoulder_width", "knee_ankle_dy_over_boxh",
            "hip_knee_dy_over_boxh"]

Point = tuple[float, float] | None


def load_annotations(ann_dir: Path, wanted: dict[str, str]) -> dict[str, dict]:
    """coco_id -> its single non-crowd person annotation. wanted: coco_id -> source split ('train2017'/'val2017')."""
    out: dict[str, dict] = {}
    for source in sorted(set(wanted.values())):
        ids = {int(c) for c, s in wanted.items() if s == source}
        with (ann_dir / f"person_keypoints_{source}.json").open() as f:
            anns = json.load(f)["annotations"]
        per: dict[int, list[dict]] = {}
        for a in anns:
            if a["image_id"] in ids and not a["iscrowd"]:
                per.setdefault(a["image_id"], []).append(a)
        for i in ids:
            if len(per.get(i, [])) != 1:
                raise ValueError(f"image {i}: expected 1 non-crowd person, found {len(per.get(i, []))}")
            out[str(i)] = per[i][0]
    return out


def points(ann: dict) -> dict[str, Point]:
    k = ann["keypoints"]
    return {n: (float(k[3 * j]), float(k[3 * j + 1])) if k[3 * j + 2] == 2 else None for j, n in enumerate(NAMES)}


def _mid(a: Point, b: Point) -> Point:
    return None if a is None or b is None else ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _dist(a: Point, b: Point) -> float | None:
    return None if a is None or b is None else math.hypot(a[0] - b[0], a[1] - b[1])


def _ratio(num: float | None, den: float | None) -> float:
    return float("nan") if num is None or den is None or den <= 0 else num / den


def _side_mean(vals: Iterable[float | None]) -> float | None:
    v = [x for x in vals if x is not None]
    return sum(v) / len(v) if v else None


def pose_features(ann: dict) -> dict[str, float]:
    p = points(ann)
    box_h = float(ann["bbox"][3])
    sh, hp = _mid(p["left_shoulder"], p["right_shoulder"]), _mid(p["left_hip"], p["right_hip"])
    an = _mid(p["left_ankle"], p["right_ankle"])
    la, ra = p["left_ankle"], p["right_ankle"]

    def dy(top: str, bottom: str) -> float | None:
        a, b = p[top], p[bottom]
        return None if a is None or b is None else b[1] - a[1]

    return {
        "ankle_sep_x_over_torso": _ratio(None if la is None or ra is None else abs(la[0] - ra[0]), _dist(sh, hp)),
        "ankle_dy_over_leg": _ratio(None if la is None or ra is None else abs(la[1] - ra[1]), _dist(hp, an)),
        "hip_over_shoulder_width": _ratio(_dist(p["left_hip"], p["right_hip"]),
                                          _dist(p["left_shoulder"], p["right_shoulder"])),
        "knee_ankle_dy_over_boxh": _ratio(_side_mean([dy("left_knee", "left_ankle"), dy("right_knee", "right_ankle")]),
                                          box_h),
        "hip_knee_dy_over_boxh": _ratio(_side_mean([dy("left_hip", "left_knee"), dy("right_hip", "right_knee")]), box_h),
    }


def feature_matrix(anns: dict[str, dict], coco_ids: list[str]) -> np.ndarray:
    return np.array([[pose_features(anns[c])[f] for f in FEATURES] for c in coco_ids], dtype=float)
