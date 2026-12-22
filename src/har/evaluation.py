"""One-shot test evaluation helpers (D8): run lock, metrics with bootstrap CIs, Wilson intervals."""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)


class LockExistsError(RuntimeError):
    """The test evaluation lock already exists: the test split has been evaluated before."""


def acquire_lock(lock: Path, commit: str, dirty: bool, force: bool = False, reason: str | None = None,
                 now: datetime | None = None) -> None:
    """Create the lock before any test image is read; refuse if it exists unless force with a non-empty reason.

    A forced run appends its time, commit and reason to the existing lock instead of replacing it.
    """
    if force and not (reason and reason.strip()):
        raise ValueError("--force needs --reason \"...\"")
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    tree = "dirty" if dirty else "clean"
    if lock.exists():
        if not force:
            raise LockExistsError(f"{lock} exists: the test split was already evaluated. Refusing to run again.")
        with lock.open("a") as f:
            f.write(f"forced re-run: {stamp} | git commit {commit} ({tree}) | reason: {reason.strip()}\n")  # type: ignore[union-attr]
        return
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)  # atomic: fails if another run created it meanwhile
    with os.fdopen(fd, "w") as f:
        f.write(f"test evaluation started: {stamp}\ngit commit: {commit} (working tree {tree})\n")
        if force:
            f.write(f"forced: reason: {reason.strip()}\n")  # type: ignore[union-attr]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Proportion k/n with its Wilson 95% interval; (nan, nan, nan) when n == 0."""
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def full_metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Accuracy, balanced accuracy, ROC AUC (from score), per-class precision/recall/F1, confusion-matrix cells."""
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    out = {
        "acc": float((pred == y).mean()),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "auc": float(roc_auc_score(y, score)) if len(set(y.tolist())) == 2 else math.nan,
    }
    for i, cls in enumerate(("standing", "walking")):
        out[f"precision_{cls}"], out[f"recall_{cls}"], out[f"f1_{cls}"] = float(p[i]), float(r[i]), float(f[i])
    out.update({"cm_st_st": float(cm[0, 0]), "cm_st_wa": float(cm[0, 1]), "cm_wa_st": float(cm[1, 0]),
                "cm_wa_wa": float(cm[1, 1])})
    return out


def resample_indices(y: np.ndarray, n: int, seed: int) -> list[np.ndarray]:
    """n bootstrap resamples over images; resamples containing one class only are skipped (AUC undefined)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx].tolist())) == 2:
            out.append(idx)
    return out


def bootstrap(y: np.ndarray, score: np.ndarray, pred: np.ndarray,
              indices: list[np.ndarray]) -> dict[str, tuple[float, float, float]]:
    """metric -> (point estimate, 2.5th percentile, 97.5th percentile) over the given resamples."""
    point = full_metrics(y, score, pred)
    samples: dict[str, list[float]] = {k: [] for k in point}
    for idx in indices:
        for k, v in full_metrics(y[idx], score[idx], pred[idx]).items():
            samples[k].append(v)
    return {k: (point[k], float(np.percentile(samples[k], 2.5)), float(np.percentile(samples[k], 97.5)))
            for k in point}


def paired_accuracy_difference(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                               indices: list[np.ndarray]) -> tuple[float, float, float]:
    """Accuracy(a) - accuracy(b) on the same images, with a paired bootstrap 95% CI (same resamples for both)."""
    ca, cb = (pred_a == y).astype(float), (pred_b == y).astype(float)
    diffs = [float(ca[i].mean() - cb[i].mean()) for i in indices]
    return float(ca.mean() - cb.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
