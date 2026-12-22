"""scripts/eval_video_benchmark.py (D10): ground-truth handling, metrics, and an end-to-end synthetic clip."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import ROOT, load_script
from har.infer import load_model
from test_motion import H, W, bright_box, scene

bench = load_script("eval_video_benchmark")
Interval = bench.Interval


def write_csv(path: Path, rows: list[str]) -> Path:
    path.write_text("clip,start_s,end_s,label\n" + "".join(r + "\n" for r in rows))
    return path


def test_exclusion_around_label_changes() -> None:
    ivs = [Interval(0, 3, 0), Interval(3, 6, 1), Interval(6, 8, 1)]
    assert bench.change_times(ivs) == [3]  # same label at 6 s: no change
    t = np.arange(0, 8, 0.25)
    truth, excl = bench.label_frames(t, ivs)
    assert list(t[excl]) == [2.5, 2.75, 3.0, 3.25, 3.5]
    assert truth[t == 2.0] == 0 and truth[t == 4.0] == 1


def test_gap_between_intervals_is_unlabelled_and_both_edges_excluded() -> None:
    ivs = [Interval(0, 2, 0), Interval(3, 5, 1)]
    assert bench.change_times(ivs) == [2, 3]
    t = np.arange(0, 5, 0.5)
    truth, excl = bench.label_frames(t, ivs)
    assert truth[t == 2.5] == -1
    assert list(t[excl]) == [1.5, 2.0, 2.5, 3.0, 3.5]


def test_manifest_validation(tmp_path: Path) -> None:
    assert bench.load_intervals(write_csv(tmp_path / "empty.csv", [])) == {}
    with pytest.raises(ValueError, match="label"):
        bench.load_intervals(write_csv(tmp_path / "bad.csv", ["a.mp4,0,2,running"]))
    with pytest.raises(ValueError, match="overlapping"):
        bench.load_intervals(write_csv(tmp_path / "ov.csv", ["a.mp4,0,2,standing", "a.mp4,1,3,walking"]))
    with pytest.raises(ValueError, match="start_s < end_s"):
        bench.load_intervals(write_csv(tmp_path / "neg.csv", ["a.mp4,2,2,standing"]))


def clip(truth: list[int], preds: dict[str, list[int]], fps: float = 2.0) -> object:
    n = len(truth)
    return bench.ClipResult("x", fps, np.arange(n) / fps, np.array(truth), np.zeros(n, bool), np.ones(n, bool),
                            {k: np.array(v) for k, v in preds.items()}, np.zeros(n), False)


def test_metrics_and_bootstrap() -> None:
    truth = [0, 0, 0, 0, 1, 1, 1, 1]
    c = clip(truth, {"a": [0, 0, 0, 0, 0, 0, 0, 0], "b": [0, 0, 1, 1, 1, 1, 1, 1], "c": [0, 0, 1, 1, 1, 1, 1, 1]})
    res = bench.evaluate([c], n_boot=200)
    assert res["n_blocks"] == 4  # 8 frames at 2 fps = 4 one-second blocks
    assert res["a"]["acc"][0] == 0.5 and res["a"]["bal_acc"][0] == 0.5 and res["a"]["recall_walking"][0] == 0
    assert res["c"]["acc"][0] == 0.75 and res["c"]["recall_standing"][0] == 0.5
    assert res["diff_c_minus_a_acc"][0] == pytest.approx(0.25)
    lo, hi = res["c"]["acc"][1:3]
    assert lo <= 0.75 <= hi


def test_end_to_end_synthetic_clip(tmp_path: Path) -> None:
    # rectangle stands for 3 s, then moves 8 px/frame (0.73 body-heights/s) for 3 s, at 10 fps
    fps = 10
    frames = [scene(100) for _ in range(30)] + [scene(100 + 8 * (i + 1)) for i in range(30)]
    video = tmp_path / "fixed_standwalk.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for f in frames:
        writer.write(f)
    writer.release()
    ivs = bench.load_intervals(write_csv(tmp_path / "gt.csv", ["fixed_standwalk.avi,0,3,standing",
                                                               "fixed_standwalk.avi,3,6,walking"]))
    model = load_model(ROOT / "models" / "final" / "har_crop.pt", "crop")
    import torch
    c = bench.run_clip(video, ivs["fixed_standwalk.avi"], model, bright_box, torch.device("cpu"), set())
    assert c.eligible.sum() == 60 - 11  # 11 frames within 0.5 s of the change at 3.0 s
    res = bench.evaluate([c], n_boot=200)
    assert res["b"]["acc"][0] == 1.0 and res["b"]["bal_acc"][0] == 1.0  # motion-only is exact here
    assert res["c"]["recall_walking"][0] == 1.0  # fused keeps every motion detection
    groups = bench.group_clips([c])
    assert list(groups) == ["fixed", "all"]
    bench.write_md(tmp_path / "bench.md", groups, {g: res for g in groups}, "test", "cpu", tmp_path / "fig.png")
    bench.make_figure(tmp_path / "fig.png", [c])
    md = (tmp_path / "bench.md").read_text()
    assert "## Fixed camera (headline)" in md and "## Moving camera" not in md and "(c) fused" in md
    assert (tmp_path / "fig.png").stat().st_size > 0


def test_main_refuses_empty_manifest(tmp_path: Path) -> None:
    # a manifest without labelled clips: nothing is evaluated, nothing is written (never touches the real manifest)
    empty = write_csv(tmp_path / "empty.csv", [])
    out, fig = tmp_path / "out.md", tmp_path / "fig.png"
    assert bench.main(["--manifest", str(empty), "--out", str(out), "--figure", str(fig)]) == 2
    assert not out.exists() and not fig.exists()


def test_camera_type_from_file_name_prefix() -> None:
    assert bench.camera_type("fixed_1.mp4") == "fixed" and bench.camera_type("moving_2.mp4") == "moving"
    with pytest.raises(ValueError, match="fixed_ or moving_"):
        bench.camera_type("movng_2.mp4")
