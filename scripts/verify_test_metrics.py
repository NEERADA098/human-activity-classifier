"""Recompute the test metrics from experiments/test_predictions.csv alone and compare them with test_results.md.

Reads only the saved per-image probabilities (no image, no model, no lock change). Recomputes accuracy, balanced
accuracy, ROC AUC, per-class precision/recall/F1, confusion matrices, their 95% bootstrap CIs (2000 resamples,
seed 42, same procedure as scripts/evaluate_test.py) and the paired accuracy difference crop - full, then prints
MATCH / MISMATCH for every number in the results file.

The box width/height baseline cannot be checked: its probabilities are not stored in the predictions CSV.

Usage (from repo root): .venv/bin/python scripts/verify_test_metrics.py
Exit code 0 if every checkable number matches, 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.evaluation import bootstrap, paired_accuracy_difference, resample_indices  # noqa: E402

THRESH, N_BOOT, SEED = 0.5, 2000, 42
LABELS = {"standing": 0, "walking": 1}
NOT_IN_CSV = "Baseline: box width/height LR"
CM_KEYS = ("cm_st_st", "cm_st_wa", "cm_wa_st", "cm_wa_wa")


def fmt(t: tuple[float, float, float]) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def fmt_n(t: tuple[float, float, float]) -> str:
    return f"{t[0]:.0f} [{t[1]:.0f}, {t[2]:.0f}]"


def load_predictions(path: Path) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """-> (y, {variant: (score, pred)}), rows in the original order (sorted by coco_id)."""
    with path.open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["coco_id"]))
    if any(r["split"] != "test" for r in rows):
        raise ValueError("predictions CSV contains non-test rows")
    y = np.array([LABELS[r["label"]] for r in rows])
    p_gt = np.array([float(r["p_walking_crop_annotated"]) for r in rows])
    p_det = np.array([float(r["p_walking_crop_detector"]) if r["p_walking_crop_detector"] else np.nan for r in rows])
    p_full = np.array([float(r["p_walking_full"]) for r in rows])
    # no detection = wrong prediction, worst-case score for AUC (as in evaluate_test.py)
    det_pred = np.where(np.isnan(p_det), 1 - y, (p_det > THRESH).astype(int))
    det_score = np.where(np.isnan(p_det), 1 - y, p_det)
    variants = {
        "Crop, annotated boxes (primary)": (p_gt, (p_gt > THRESH).astype(int)),
        "Crop, detector boxes": (det_score, det_pred),
        "Full (secondary)": (p_full, (p_full > THRESH).astype(int)),
        "Baseline: always standing": (np.zeros(len(y)), np.zeros(len(y), dtype=int)),
    }
    return y, variants


def parse_tables(md: str) -> dict[str, dict[str, list[str]]]:
    """section heading -> variant (first cell) -> remaining cells, for every markdown table row."""
    out: dict[str, dict[str, list[str]]] = {}
    section = ""
    for line in md.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        elif line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out.setdefault(section, {})[cells[0]] = cells[1:]
    return out


def paired_line(md: str) -> str | None:
    for line in md.splitlines():
        if line.startswith("Paired bootstrap"):
            return line.split("**")[1]
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, default=ROOT / "experiments" / "test_predictions.csv")
    ap.add_argument("--results", type=Path, default=ROOT / "experiments" / "test_results.md")
    args = ap.parse_args(argv)

    y, variants = load_predictions(args.predictions)
    idx = resample_indices(y, N_BOOT, SEED)
    res = {name: bootstrap(y, s, p, idx) for name, (s, p) in variants.items()}
    diff = paired_accuracy_difference(y, variants["Crop, annotated boxes (primary)"][1],
                                      variants["Full (secondary)"][1], idx)
    md = args.results.read_text()
    tables = parse_tables(md)
    print(f"{len(y)} test predictions (standing {(y == 0).sum()}, walking {(y == 1).sum()}); "
          f"{len(idx)} of {N_BOOT} bootstrap resamples with both classes, seed {SEED}")

    checks: list[tuple[str, str, str, str]] = []  # (where, metric, recomputed, reported)
    for name, r in res.items():
        computed = {
            "Overall": [fmt(r["acc"]), fmt(r["bal_acc"]), fmt(r["auc"])],
            "Per class": [fmt(r[f"{m}_{c}"]) for c in ("standing", "walking") for m in ("precision", "recall", "f1")],
            "Confusion matrices": [fmt_n(r[k]) for k in CM_KEYS],
        }
        metric_names = {
            "Overall": ["accuracy", "balanced accuracy", "ROC AUC"],
            "Per class": [f"{m} {c}" for c in ("standing", "walking") for m in ("precision", "recall", "F1")],
            "Confusion matrices": ["standing→standing", "standing→walking", "walking→standing", "walking→walking"],
        }
        for section, values in computed.items():
            reported = tables.get(section, {}).get(name)
            for i, v in enumerate(values):
                checks.append((f"{section} | {name}", metric_names[section][i], v,
                               reported[i] if reported and i < len(reported) else "(missing)"))
    checks.append(("Paired difference", "accuracy crop(annotated) - full", fmt(diff), paired_line(md) or "(missing)"))

    width = max(len(c[0]) + len(c[1]) for c in checks) + 3
    n_bad = 0
    for where, metric, comp, rep in checks:
        ok = comp == rep
        n_bad += not ok
        print(f"{'MATCH   ' if ok else 'MISMATCH'} {(where + ' | ' + metric):<{width}} recomputed {comp:<24} "
              f"reported {rep}")
    print(f"NOT CHECKED  {NOT_IN_CSV}: its probabilities are not stored in {args.predictions.name}")
    print(f"\n{len(checks) - n_bad} of {len(checks)} numbers match; {n_bad} mismatch.")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
