"""Protocol v2 (docs/DECISIONS.md, D7): grouped 5-fold CV on pooled train+val, nested logistic regression, bootstrap CIs.

The test split never enters: load_pool keeps only train and val rows of splits.csv.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from har.coco_dataset import LABELS

POOL_SPLITS = ("train", "val")
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]  # inverse regularization strength C; sklearn 1.10 takes alphas = 1/C


def load_pool(splits_csv: Path) -> list[dict[str, str]]:
    """Train and val rows of splits.csv, sorted by coco_id. Test rows are dropped on read."""
    with splits_csv.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in POOL_SPLITS]
    return sorted(rows, key=lambda r: int(r["coco_id"]))


def make_folds(pool: Sequence[dict[str, str]], n_splits: int = 5, seed: int = 42) -> dict[str, int]:
    """coco_id -> fold (0..n_splits-1), StratifiedGroupKFold on class with the group column."""
    if any(r["split"] not in POOL_SPLITS for r in pool):
        raise ValueError("only train and val rows may enter cross-validation")
    y = [LABELS[r["class"]] for r in pool]
    groups = [r["group"] for r in pool]
    folds: dict[str, int] = {}
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(cv.split(np.zeros(len(pool)), y, groups)):
        for i in te:
            folds[pool[i]["coco_id"]] = k
    return folds


def nested_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, fold: np.ndarray, X_extra: np.ndarray | None = None,
              impute: bool = False, seed: int = 42, inner_splits: int = 5) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold P(walking) for every row, and the C chosen in each outer fold.

    Outer folds: `fold`. On each outer training part: optional median imputation and StandardScaler fit there only;
    X_extra (e.g. flipped features, same row order) is added as extra training samples sharing each row's group;
    LogisticRegressionCV (L2, Cs=CS, class_weight balanced) with inner StratifiedGroupKFold. Held-out rows use X only.
    """
    oof = np.full(len(y), np.nan)
    chosen: list[float] = []
    for k in sorted(set(fold.tolist())):
        tr, te = fold != k, fold == k
        X_tr, y_tr, g_tr = X[tr], y[tr], groups[tr]
        if X_extra is not None:
            X_tr = np.vstack([X_tr, X_extra[tr]])
            y_tr, g_tr = np.concatenate([y_tr, y_tr]), np.concatenate([g_tr, g_tr])
        X_te = X[te]
        if impute:
            imp = SimpleImputer(strategy="median").fit(X_tr)
            X_tr, X_te = imp.transform(X_tr), imp.transform(X_te)
        scaler = StandardScaler().fit(X_tr)
        X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)
        inner = list(StratifiedGroupKFold(inner_splits, shuffle=True, random_state=seed).split(X_tr, y_tr, g_tr))
        model = LogisticRegressionCV(alphas=[1 / c for c in CS], cv=inner, l1_ratios=(0.0,), class_weight="balanced",
                                     scoring="neg_log_loss", max_iter=10000)  # l1_ratio 0 = L2
        model.fit(X_tr, y_tr)
        oof[te] = model.predict_proba(X_te)[:, 1]
        chosen.append(float(1 / np.ravel(model.alpha_)[0]))  # chosen C
    return oof, chosen


def metrics(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob > threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    rec = recall_score(y, pred, labels=[0, 1], average=None, zero_division=0)
    return {
        "acc": float((pred == y).mean()),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "auc": float(roc_auc_score(y, prob)) if len(set(y.tolist())) == 2 else float("nan"),
        "recall_standing": float(rec[0]), "recall_walking": float(rec[1]),
        "cm_st_st": float(cm[0, 0]), "cm_st_wa": float(cm[0, 1]), "cm_wa_st": float(cm[1, 0]), "cm_wa_wa": float(cm[1, 1]),
    }


def bootstrap_ci(y: np.ndarray, prob: np.ndarray, n: int = 2000, seed: int = 42,
                 threshold: float = 0.5) -> dict[str, tuple[float, float, float]]:
    """metric -> (point estimate, 2.5th, 97.5th percentile) over n resamples of images (with replacement)."""
    point = metrics(y, prob, threshold)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx].tolist())) < 2:
            continue
        for k, v in metrics(y[idx], prob[idx], threshold).items():
            samples[k].append(v)
    return {k: (point[k], float(np.percentile(samples[k], 2.5)), float(np.percentile(samples[k], 97.5)))
            for k in point}
