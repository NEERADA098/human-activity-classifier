"""Shortcut check from box geometry only (TRAIN and VAL rows; test rows are never loaded; no image is opened).

(a) Mean padding fraction of the 224x224 square in "crop" mode per class (train), and how often "crop_square"
    had to shrink below the expanded box (train and val).
(b) Single-feature logistic-regression baselines (fit on train, evaluated on val): box width/height,
    box height/image height, box area/image area.

Usage (from repo root): .venv/bin/python scripts/report_box_baselines.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.coco_dataset import LABELS  # noqa: E402
from har.preprocess import expand_box  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
SELECTION = [MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"]
ALLOWED = ("train", "val")
log = logging.getLogger("box_baselines")


def load_rows() -> list[dict[str, object]]:
    meta: dict[str, dict[str, str]] = {}
    for path in SELECTION:
        with path.open(newline="") as f:
            meta.update({r["coco_id"]: r for r in csv.DictReader(f)})
    with (MANIFESTS / "splits.csv").open(newline="") as f:
        splits = [r for r in csv.DictReader(f) if r["split"] in ALLOWED]  # test rows dropped here
    rows = []
    for r in splits:
        m = meta[r["coco_id"]]
        x, y, w, h = (float(v) for v in m["bbox"].split())
        rows.append({"split": r["split"], "class": r["class"], "box": (x, y, w, h),
                     "W": int(m["width"]), "H": int(m["height"])})
    assert {r["split"] for r in rows} <= set(ALLOWED)
    return rows


def padding_fraction(r: dict[str, object]) -> float:
    left, top, right, bottom = expand_box(r["box"], 0.15, r["W"], r["H"])  # type: ignore[arg-type]
    cw, ch = right - left, bottom - top
    return 1 - cw * ch / max(cw, ch) ** 2


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = load_rows()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    log.info("rows loaded: train %d, val %d (test not loaded)", len(train), len(val))

    log.info("\n(a) padding fraction of the 224x224 square, mode 'crop', train split")
    for cls in LABELS:
        fr = [padding_fraction(r) for r in train if r["class"] == cls]
        log.info("  %-9s n=%3d mean %.3f median %.3f min %.3f max %.3f", cls, len(fr), statistics.mean(fr),
                 statistics.median(fr), min(fr), max(fr))
    for split, sub in (("train", train), ("val", val)):
        shrunk = {c: 0 for c in LABELS}
        cuts_box = {c: 0 for c in LABELS}
        for r in sub:
            _, _, w, h = r["box"]  # type: ignore[misc]
            if math.ceil(max(w, h) * 1.3) > min(r["W"], r["H"]):  # type: ignore[operator]
                shrunk[str(r["class"])] += 1
            if max(w, h) > min(r["W"], r["H"]):  # type: ignore[operator]
                cuts_box[str(r["class"])] += 1
        log.info("  crop_square, %s: square shrunk below the expanded box %s; square cuts into the person box "
                 "itself %s", split, shrunk, cuts_box)

    features = {
        "box width / box height": lambda r: r["box"][2] / r["box"][3],
        "box height / image height": lambda r: r["box"][3] / r["H"],
        "box area / image area": lambda r: r["box"][2] * r["box"][3] / (r["W"] * r["H"]),
    }
    y_tr = np.array([LABELS[str(r["class"])] for r in train])
    y_va = np.array([LABELS[str(r["class"])] for r in val])
    log.info("\n(b) single-feature logistic regression, fit on train, evaluated on val")
    log.info("  val class counts: standing %d, walking %d; always-'standing' val accuracy %.3f",
             (y_va == 0).sum(), (y_va == 1).sum(), (y_va == 0).mean())
    for name, f in features.items():
        x_tr = np.array([[f(r)] for r in train])
        x_va = np.array([[f(r)] for r in val])
        for cls in LABELS:
            v = x_tr[y_tr == LABELS[cls], 0]
            log.info("  %s, train %s: mean %.3f median %.3f", name, cls, v.mean(), np.median(v))
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x_tr, y_tr)
        pred = model.predict(x_va)
        rec = recall_score(y_va, pred, average=None, labels=[0, 1])
        cm = confusion_matrix(y_va, pred, labels=[0, 1])
        log.info("  -> %s: train acc %.3f | val acc %.3f | val recall standing %.3f walking %.3f | "
                 "val confusion [[st->st, st->wa], [wa->st, wa->wa]] = %s", name, model.score(x_tr, y_tr),
                 model.score(x_va, y_va), rec[0], rec[1], cm.tolist())


if __name__ == "__main__":
    main()
