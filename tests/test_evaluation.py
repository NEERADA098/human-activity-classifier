"""Test-evaluation lock and metric helpers, on synthetic temp folders and arrays (no test images are read)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from har.evaluation import (LockExistsError, acquire_lock, bootstrap, full_metrics, paired_accuracy_difference,
                            resample_indices, wilson)

T0 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)


def test_lock_created_with_timestamp_and_commit(tmp_path: Path) -> None:
    lock = tmp_path / "exp" / "test_eval.lock"
    acquire_lock(lock, "abc123", dirty=False, now=T0)
    text = lock.read_text()
    assert "2026-12-22T10:00:00+00:00" in text and "abc123" in text and "clean" in text


def test_lock_refuses_second_run(tmp_path: Path) -> None:
    lock = tmp_path / "test_eval.lock"
    acquire_lock(lock, "abc123", dirty=False, now=T0)
    before = lock.read_text()
    with pytest.raises(LockExistsError):
        acquire_lock(lock, "def456", dirty=False)
    assert lock.read_text() == before


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_force_requires_reason(tmp_path: Path, reason: str | None) -> None:
    lock = tmp_path / "test_eval.lock"
    acquire_lock(lock, "abc123", dirty=False, now=T0)
    with pytest.raises(ValueError):
        acquire_lock(lock, "def456", dirty=True, force=True, reason=reason)
    with pytest.raises(ValueError):
        acquire_lock(tmp_path / "other.lock", "def456", dirty=False, force=True, reason=reason)
    assert not (tmp_path / "other.lock").exists()


def test_force_with_reason_appends(tmp_path: Path) -> None:
    lock = tmp_path / "test_eval.lock"
    acquire_lock(lock, "abc123", dirty=False, now=T0)
    acquire_lock(lock, "def456", dirty=True, force=True, reason="crashed before writing results",
                 now=datetime(2026, 12, 22, 11, 0, tzinfo=timezone.utc))
    lines = lock.read_text().splitlines()
    assert lines[0].startswith("test evaluation started: 2026-12-22T10:00:00")
    assert "def456" in lines[-1] and "dirty" in lines[-1] and "crashed before writing results" in lines[-1]


def test_wilson_known_values() -> None:
    p, lo, hi = wilson(5, 10)
    assert p == 0.5 and lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    assert wilson(0, 5)[1] == 0.0 and wilson(5, 5)[2] == 1.0
    assert all(np.isnan(v) for v in wilson(0, 0))


def test_full_metrics_and_bootstrap() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.7, 0.4, 0.8, 0.9])
    pred = (score > 0.5).astype(int)
    m = full_metrics(y, score, pred)
    assert m["acc"] == pytest.approx(4 / 6) and m["recall_walking"] == pytest.approx(2 / 3)
    assert m["precision_walking"] == pytest.approx(2 / 3) and m["auc"] == pytest.approx(8 / 9)
    assert (m["cm_st_st"], m["cm_st_wa"], m["cm_wa_st"], m["cm_wa_wa"]) == (2, 1, 1, 2)
    idx = resample_indices(y, 300, 42)
    assert idx and all(len(set(y[i].tolist())) == 2 for i in idx)
    assert resample_indices(y, 300, 42)[0].tolist() == idx[0].tolist()
    ci = bootstrap(y, score, pred, idx)
    assert ci["acc"][1] <= ci["acc"][0] <= ci["acc"][2]


def test_paired_difference() -> None:
    y = np.array([0, 1] * 10)
    a, b = y.copy(), y.copy()
    b[:4] = 1 - b[:4]
    point, lo, hi = paired_accuracy_difference(y, a, b, resample_indices(y, 500, 1))
    assert point == pytest.approx(0.2) and lo <= point <= hi and lo > 0
