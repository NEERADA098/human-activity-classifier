"""scripts/verify_test_metrics.py: with one reported number changed, exactly that one mismatches (all others match)."""
from __future__ import annotations

from pathlib import Path

from conftest import ROOT, load_script

RESULTS = ROOT / "experiments" / "test_results.md"


def test_reported_metrics_match_and_tampering_is_caught(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    verify = load_script("verify_test_metrics")
    tampered = tmp_path / "test_results.md"
    tampered.write_text(RESULTS.read_text().replace("| 0.760 [0.640, 0.880] |", "| 0.780 [0.640, 0.880] |", 1))
    assert verify.main(["--results", str(tampered)]) == 1
    assert "52 of 53 numbers match; 1 mismatch." in capsys.readouterr().out
