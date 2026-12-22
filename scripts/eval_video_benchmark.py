"""Evaluate image-only, motion-only and fused labels on the labelled video benchmark (docs/DECISIONS.md, D10).

Clips: data/raw/benchmark/<clip> (git-ignored). Ground truth: data/manifests/video_benchmark.csv with columns
clip, start_s, end_s, label (walking | standing); a frame at t = index / fps belongs to [start_s, end_s).
The manifest must be committed and unchanged (the commit is recorded), so labels are fixed before results are seen.

Evaluation unit: frames with a detected person, excluding frames within 0.5 s of each change of label between
consecutive intervals. Variants: (a) image-only (smoothing 5, threshold 0.5, D8); (b) motion-only (speed or scale
rate >= 0.2 body-heights/s); (c) fused = (a) OR (b). Headline: (c) on fixed-camera clips (D10 addendum);
moving-camera clips (file name prefix moving_) are reported separately, and all clips pooled. Metrics: frame accuracy,
balanced accuracy and per-class recall pooled over clips, with 95% block-bootstrap CIs over 1-second blocks
(2000 resamples, seed 42), the paired difference (c) - (a), and per-clip results.

Writes experiments/video_benchmark.md and docs/figures/video_benchmark_timeline.png (a chart; no video frames).

Usage (from repo root): .venv/bin/python scripts/eval_video_benchmark.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.detect import CHOSEN, load_detector, resolve_device  # noqa: E402
from har.infer import HarClassifier, load_model  # noqa: E402
from har.motion import SPEED_THRESHOLD, WINDOW_S  # noqa: E402
from har.video import DetectFn, make_detect_fn, run_video  # noqa: E402

MARGIN_S, N_BOOT, SEED, SMOOTH, IMAGE_THRESHOLD = 0.5, 2000, 42, 5, 0.5
LABELS = {"standing": 0, "walking": 1}
VARIANTS = {"c": "(c) fused: image OR motion", "a": "(a) image-only", "b": "(b) motion-only"}
CAMERA_TYPES = ("fixed", "moving")
GROUP_TITLES = {"fixed": "Fixed camera (headline)", "moving": "Moving camera (static-camera limitation)",
                "all": "All clips (pooled)"}
COLOURS = {0: "#257de0", 1: "#f47230"}  # standing blue, walking orange (validated pair, dataviz skill palette)
NONE_GREY, EXCL_GREY, INK, INK2, GRID = "#c2c2c2", "#e7e7e7", "#191919", "#666666", "#e7e7e7"
log = logging.getLogger("eval_video_benchmark")


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    label: int


@dataclass
class ClipResult:
    name: str
    fps: float
    t: np.ndarray  # frame times (s)
    truth: np.ndarray  # -1 unlabelled, 0 standing, 1 walking
    excluded: np.ndarray  # bool: within MARGIN_S of a label change
    person: np.ndarray  # bool
    pred: dict[str, np.ndarray]  # variant -> 0/1 (meaningful where person)
    speed: np.ndarray  # max(speed, scale rate); nan where undefined
    seen_before: bool

    @property
    def eligible(self) -> np.ndarray:
        return (self.truth >= 0) & self.person & ~self.excluded


# ---------- ground truth ----------

def load_intervals(path: Path) -> dict[str, list[Interval]]:
    out: dict[str, list[Interval]] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["clip", "start_s", "end_s", "label"]:
            raise ValueError(f"{path}: columns must be clip,start_s,end_s,label, got {reader.fieldnames}")
        for i, r in enumerate(reader, start=2):
            if r["label"] not in LABELS:
                raise ValueError(f"{path}:{i}: label must be walking or standing, got {r['label']!r}")
            a, b = float(r["start_s"]), float(r["end_s"])
            if not 0 <= a < b:
                raise ValueError(f"{path}:{i}: need 0 <= start_s < end_s")
            out.setdefault(r["clip"], []).append(Interval(a, b, LABELS[r["label"]]))
    for clip, ivs in out.items():
        ivs.sort(key=lambda iv: iv.start)
        for x, y in zip(ivs, ivs[1:]):
            if y.start < x.end:
                raise ValueError(f"{path}: overlapping intervals in {clip}")
    return out


def change_times(intervals: list[Interval]) -> list[float]:
    """Times around which frames are excluded: both edges of every boundary where the label changes."""
    out: list[float] = []
    for x, y in zip(intervals, intervals[1:]):
        if x.label != y.label:
            out += [x.end] if math.isclose(x.end, y.start) else [x.end, y.start]
    return out


def label_frames(t: np.ndarray, intervals: list[Interval], margin: float = MARGIN_S) -> tuple[np.ndarray, np.ndarray]:
    truth = np.full(len(t), -1)
    for iv in intervals:
        truth[(t >= iv.start) & (t < iv.end)] = iv.label
    excluded = np.zeros(len(t), bool)
    for c in change_times(intervals):
        excluded |= np.abs(t - c) <= margin
    return truth, excluded


# ---------- running the pipeline ----------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_clip(path: Path, intervals: list[Interval], model: HarClassifier, detect_fn: DetectFn,
             device: torch.device, seen_hashes: set[str]) -> ClipResult:
    s = run_video(path, None, model, detect_fn, IMAGE_THRESHOLD, SMOOTH, device=device, motion=True)
    t = np.array([f.index / s.fps_in for f in s.frames])
    truth, excluded = label_frames(t, intervals)
    person = np.array([f.box is not None for f in s.frames])
    pred = {"a": np.array([bool(f.image_walk) for f in s.frames], int),
            "b": np.array([bool(f.motion_walk) for f in s.frames], int)}
    pred["c"] = pred["a"] | pred["b"]
    speed = np.array([np.nan if f.speed is None else max(f.speed, f.scale_rate or 0.0) for f in s.frames])
    return ClipResult(path.name, s.fps_in, t, truth, excluded, person, pred, speed, sha256(path) in seen_hashes)


# ---------- metrics ----------

def counts(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """[n standing, correct standing, n walking, correct walking]."""
    return np.array([(y == 0).sum(), ((y == 0) & (p == 0)).sum(), (y == 1).sum(), ((y == 1) & (p == 1)).sum()],
                    float)


def from_counts(c: np.ndarray) -> dict[str, float]:
    """c[..., 4] -> accuracy, balanced accuracy (nan without both classes), recall per class."""
    n_st, k_st, n_wa, k_wa = (c[..., i] for i in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        r_st, r_wa = k_st / n_st, k_wa / n_wa
        return {"acc": (k_st + k_wa) / (n_st + n_wa), "bal_acc": (r_st + r_wa) / 2, "recall_standing": r_st,
                "recall_walking": r_wa}


def block_counts(clips: list[ClipResult]) -> dict[str, np.ndarray]:
    """variant -> [n_blocks, 4] counts per 1-second block (clip, floor(t)) over eligible frames."""
    out: dict[str, list[np.ndarray]] = {v: [] for v in VARIANTS}
    for c in clips:
        e = c.eligible
        sec = np.floor(c.t[e]).astype(int)
        for s in np.unique(sec):
            m = sec == s
            for v in VARIANTS:
                out[v].append(counts(c.truth[e][m], c.pred[v][e][m]))
    return {v: np.array(rows).reshape(-1, 4) for v, rows in out.items()}


def evaluate(clips: list[ClipResult], n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, object]:
    blocks = block_counts(clips)
    n_blocks = len(blocks["a"])
    point = {v: from_counts(b.sum(0)) for v, b in blocks.items()}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, (n_boot, n_blocks)) if n_blocks else np.zeros((0, 0), int)
    boot = {v: from_counts(b[idx].sum(1)) for v, b in blocks.items()}  # each metric: [n_boot]

    def ci(x: np.ndarray) -> tuple[float, float, int]:
        ok = x[~np.isnan(x)]
        return (float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5)), int(len(ok))) if len(ok) else \
            (math.nan, math.nan, 0)

    res: dict[str, object] = {"n_blocks": n_blocks, "n_boot": n_boot}
    for v in VARIANTS:
        res[v] = {m: (float(point[v][m]), *ci(boot[v][m])) for m in point[v]}
    for m in ("acc", "bal_acc"):
        res[f"diff_c_minus_a_{m}"] = (float(point["c"][m] - point["a"][m]), *ci(boot["c"][m] - boot["a"][m]))
    return res


# ---------- outputs ----------

def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def manifest_commit(path: Path) -> str:
    rel = path.resolve().relative_to(ROOT)
    if git("status", "--porcelain", "--", str(rel)):
        raise SystemExit(f"{rel} has uncommitted changes: commit the labels before evaluating (D10)")
    commit = git("log", "-1", "--format=%H", "--", str(rel))
    if not commit:
        raise SystemExit(f"{rel} is not committed: commit the labels before evaluating (D10)")
    return commit


def f3(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def fci(t: tuple[float, float, float, int]) -> str:
    return f"{f3(t[0])} [{f3(t[1])}, {f3(t[2])}]"


def camera_type(clip: str) -> str:
    """Camera type from the file name prefix (D10 addendum): fixed_ or moving_."""
    for t in CAMERA_TYPES:
        if clip.startswith(f"{t}_"):
            return t
    raise ValueError(f"clip {clip!r}: name must start with fixed_ or moving_ (D10 addendum)")


def group_clips(clips: list[ClipResult]) -> dict[str, list[ClipResult]]:
    """fixed (headline), moving (limitation), all (pooled); empty groups are left out."""
    groups = {t: [c for c in clips if camera_type(c.name) == t] for t in CAMERA_TYPES}
    groups["all"] = list(clips)
    return {g: cs for g, cs in groups.items() if cs}


def write_md(path: Path, groups: dict[str, list[ClipResult]], results: dict[str, dict], commit: str, device: str,
             figure: Path) -> None:
    def tot(cs: list[ClipResult], f) -> int:  # type: ignore[no-untyped-def]
        return int(sum(f(c).sum() for c in cs))

    def secs(cs: list[ClipResult], f) -> float:  # type: ignore[no-untyped-def]
        return float(sum(f(c).sum() / c.fps for c in cs))

    names = list(groups)
    L = ["# Video benchmark: image-only, motion-only and fused (D10)", "",
         f"Generated by `scripts/eval_video_benchmark.py`; protocol pre-registered in `docs/DECISIONS.md` (D10 and "
         f"its addendum). Ground truth: `data/manifests/video_benchmark.csv` at commit `{commit}`. Detector "
         f"`{CHOSEN}` (prominent person, score >= 0.5), image model `models/final/har_crop.pt` (smoothing {SMOOTH}, "
         f"threshold {IMAGE_THRESHOLD}), motion threshold {SPEED_THRESHOLD} body-heights/s over {WINDOW_S} s (not "
         f"tuned). Device {device}. Clips are the owner's recordings (git-ignored, not committed). Camera type comes "
         "from the file name prefix. Headline: (c) fused on the fixed-camera clips.", "",
         "## Frames", "",
         "| Frames | " + " | ".join(GROUP_TITLES[g] for g in names) + " |", "|---|" + "---|" * len(names)]
    rows = [
        ("All frames", lambda c: np.ones(len(c.t), bool)),
        ("Labelled (inside an interval)", lambda c: c.truth >= 0),
        ("Labelled, no person detected (not evaluated)", lambda c: (c.truth >= 0) & ~c.person),
        (f"Labelled, within {MARGIN_S} s of a label change (not evaluated)",
         lambda c: (c.truth >= 0) & c.person & c.excluded),
        ("**Evaluated**", lambda c: c.eligible),
        ("Evaluated standing", lambda c: c.eligible & (c.truth == 0)),
        ("Evaluated walking", lambda c: c.eligible & (c.truth == 1)),
        ("Evaluated, motion undefined ((b) says standing)", lambda c: c.eligible & np.isnan(c.speed)),
    ]
    for label, f in rows:
        L.append(f"| {label} | " + " | ".join(str(tot(groups[g], f)) for g in names) + " |")
    L.append("| Evaluated seconds (frames / fps) | " + " | ".join(f"{secs(groups[g], lambda c: c.eligible):.1f}"
                                                               for g in names) + " |")
    for g in names:
        res = results[g]
        L += ["", f"## {GROUP_TITLES[g]}", "",
              f"Clips: {', '.join(f'`{c.name}`' for c in groups[g])}. Brackets: 95% block bootstrap over "
              f"{res['n_blocks']} one-second blocks, {res['n_boot']} resamples, seed {SEED}.", "",
              "| Variant | Frame accuracy | Balanced accuracy | Recall standing | Recall walking |",
              "|---|---|---|---|---|"]
        for v, name in VARIANTS.items():
            r = res[v]
            L.append(f"| {name} | {fci(r['acc'])} | {fci(r['bal_acc'])} | {fci(r['recall_standing'])} | "
                     f"{fci(r['recall_walking'])} |")
        L += ["", f"Paired difference (c) minus (a), same resamples: accuracy {fci(res['diff_c_minus_a_acc'])}; "
              f"balanced accuracy {fci(res['diff_c_minus_a_bal_acc'])}. Balanced-accuracy CIs use the "
              f"{res['c']['bal_acc'][3]} of {res['n_boot']} resamples that contain both classes."]
    L += ["", "## Per clip", "",
          "| Clip | Camera | Frames | No person (labelled) | Near label change | Evaluated (standing / walking) | "
          "Evaluated s | Acc. (c) | Acc. (a) | Acc. (b) | Bal. acc. (c) | Bal. acc. (a) | Bal. acc. (b) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in groups["all"]:
        e = c.eligible
        y = c.truth[e]
        m = {v: from_counts(counts(y, c.pred[v][e])) for v in VARIANTS}
        flag = " (demo take: image-only output seen before D10)" if c.seen_before else ""
        L.append(f"| `{c.name}`{flag} | {camera_type(c.name)} | {len(c.t)} | {((c.truth >= 0) & ~c.person).sum()} | "
                 f"{((c.truth >= 0) & c.person & c.excluded).sum()} | {e.sum()} ({(y == 0).sum()} / "
                 f"{(y == 1).sum()}) | {e.sum() / c.fps:.1f} | "
                 + " | ".join(f3(m[v]["acc"]) for v in "cab") + " | "
                 + " | ".join(f3(m[v]["bal_acc"]) for v in "cab") + " |")
    L += ["", f"Figure: [{figure.name}](../docs/figures/{figure.name}) (per-clip timelines; no video frames).", "",
          "## Limitations (stated in D10 before any clip was processed)", "",
          "- A static camera is assumed: panning or zooming moves the box and reads as walking "
          "(`tests/test_motion.py` documents this with a synthetic pan). The moving-camera clips are reported "
          "separately for this reason.",
          "- Walking on the spot or on a treadmill reads as standing to the motion cue.",
          "- If the prominent person switches between two people, the box jumps; the median reduces but does not "
          "remove this.",
          "- Few clips, recorded by one person in one setting: the results describe this setting only. Frames "
          "within a block are strongly correlated, which the block bootstrap accounts for only within one-second "
          "blocks.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs as (start index, length)."""
    out, start = [], None
    for i, v in enumerate(np.append(mask, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - start))
            start = None
    return out


def make_figure(path: Path, clips: list[ClipResult]) -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": NONE_GREY, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig = plt.figure(figsize=(11, 3.2 * len(clips)))
    subfigs = np.atleast_1d(fig.subfigures(len(clips), 1, hspace=0.08))
    rows = [("truth", "Ground truth"), ("a", "(a) image-only"), ("b", "(b) motion-only"), ("c", "(c) fused")]
    for k, c in enumerate(clips):
        ax, sp = subfigs[k].subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.12})
        dt = 1 / c.fps
        for j, (key, _) in enumerate(rows):
            y0 = len(rows) - 1 - j
            vals = c.truth if key == "truth" else np.where(c.person, c.pred[key], -1)
            for code, colour in ((0, COLOURS[0]), (1, COLOURS[1]), (-1, NONE_GREY)):
                spans = [(c.t[s], n * dt) for s, n in runs(vals == code)]
                ax.broken_barh(spans, (y0 + 0.12, 0.76), facecolors=colour, linewidth=0)
        for s, n in runs(c.excluded & (c.truth >= 0)):
            ax.axvspan(c.t[s], c.t[s] + n * dt, color=EXCL_GREY, alpha=0.6, hatch="///", linewidth=0, zorder=3)
        ax.set_yticks([len(rows) - 1 - j + 0.5 for j in range(len(rows))], [r[1] for r in rows])
        ax.set_ylim(0, len(rows))
        ax.set_xlim(0, c.t[-1] + dt)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        flag = "  (demo take, image output seen before D10)" if c.seen_before else ""
        ax.set_title(f"{c.name}  ({camera_type(c.name)} camera){flag}", loc="left", fontsize=10, color=INK)
        ok = ~np.isnan(c.speed)
        sp.plot(c.t[ok], np.clip(c.speed[ok], 0, 2.0), color=INK2, linewidth=1.5)
        sp.axhline(SPEED_THRESHOLD, color=COLOURS[1], linewidth=1.2, linestyle="--")
        sp.text(c.t[-1] + dt, SPEED_THRESHOLD, f" threshold {SPEED_THRESHOLD}", va="center", fontsize=8, color=INK2)
        sp.set_xlim(0, c.t[-1] + dt)
        sp.set_ylim(0, 2.0)
        sp.set_ylabel("motion\n(body-h/s)")
        if k == len(clips) - 1:
            sp.set_xlabel("time (s)")
        sp.grid(axis="y", color=GRID, linewidth=0.6)
        for side in ("top", "right"):
            sp.spines[side].set_visible(False)
    handles = [Patch(color=COLOURS[0], label="standing"), Patch(color=COLOURS[1], label="walking"),
               Patch(color=NONE_GREY, label="no person / unlabelled"),
               Patch(facecolor=EXCL_GREY, hatch="///", label=f"not evaluated (within {MARGIN_S} s of a label change)")]
    fig.legend(handles=handles, loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 1.0))
    fig.text(0.01, -0.03, "Motion = max(box-centre speed, scale change rate), median over 0.5 s; values above 2 are "
             "drawn at 2. A chart only: no video frames.", fontsize=8, color=INK2, va="top")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "video_benchmark.csv")
    ap.add_argument("--clips-dir", type=Path, default=ROOT / "data" / "raw" / "benchmark")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "video_benchmark.md")
    ap.add_argument("--figure", type=Path, default=ROOT / "docs" / "figures" / "video_benchmark_timeline.png")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(0)

    intervals = load_intervals(args.manifest)
    if not intervals:
        log.error("%s has no labelled clips: nothing to evaluate (add clips to %s and their intervals first)",
                  args.manifest, args.clips_dir)
        return 2
    for name in intervals:
        camera_type(name)
    commit = manifest_commit(args.manifest)
    missing = [c for c in intervals if not (args.clips_dir / c).exists()]
    if missing:
        raise SystemExit(f"clips listed in the manifest but not in {args.clips_dir}: {missing}")
    device = resolve_device(args.device)
    model = load_model(ROOT / "models" / "final" / "har_crop.pt", "crop")
    detect_fn = make_detect_fn(load_detector(CHOSEN, device), 0.5)
    demo_dir = ROOT / "data" / "raw" / "demo"
    seen = {sha256(p) for p in demo_dir.iterdir() if p.is_file() and not p.name.startswith(".")} \
        if demo_dir.exists() else set()
    clips = []
    for name, ivs in sorted(intervals.items()):
        log.info("running %s (%d intervals) ...", name, len(ivs))
        clips.append(run_clip(args.clips_dir / name, ivs, model, detect_fn, device, seen))
    groups = group_clips(clips)
    results = {g: evaluate(cs) for g, cs in groups.items()}
    for g, res in results.items():
        log.info("== %s ==", GROUP_TITLES[g])
        for v, name in VARIANTS.items():
            r = res[v]
            log.info("%-30s accuracy %s | balanced accuracy %s | recall standing %s | recall walking %s", name,
                     fci(r["acc"]), fci(r["bal_acc"]), fci(r["recall_standing"]), fci(r["recall_walking"]))
        log.info("paired (c) - (a): accuracy %s | balanced accuracy %s", fci(res["diff_c_minus_a_acc"]),
                 fci(res["diff_c_minus_a_bal_acc"]))
    make_figure(args.figure, clips)
    write_md(args.out, groups, results, commit, device.type, args.figure)
    log.info("wrote %s and %s", args.out, args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
