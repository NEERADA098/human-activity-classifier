"""Efficiency of the final models: per-frame latency, parameter counts, model file sizes, peak memory.

Latency is measured per frame on decoded frames of one video (looped if shorter than needed): 10 warm-up frames,
then 100 timed frames; mean and 95th percentile (p95) in milliseconds. Timed components:
  detector alone         RGB frame -> person boxes (fasterrcnn_mobilenet_v3_large_320_fpn, D8 addendum)
  classifier, crop mode  RGB frame + person box -> crop/pad/resize/normalise -> MobileNetV3 + head -> P(walking)
  classifier, full mode  RGB frame -> pad/resize/normalise -> MobileNetV3 + head -> P(walking)
  crop pipeline          BGR frame -> RGB -> detector -> prominent person -> crop -> classifier -> smoothing
                         (the timed part of scripts/infer_video.py; decoding, overlay and writing excluded)
Each device runs in its own child process, so its peak memory (peak resident set size of that process, from
getrusage) is not mixed with the other device. On MPS, memory held by the GPU driver is reported separately.

Usage (from repo root):
  .venv/bin/python scripts/measure_efficiency.py --video <clip>            # MPS (if available) and CPU
Writes experiments/efficiency.md.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.detect import CHOSEN, detect_persons, load_detector, prominent, rgb_to_tensor, weights_file, xyxy_to_xywh  # noqa: E402
from har.infer import HarClassifier, load_model  # noqa: E402
from har.model import WEIGHTS  # noqa: E402
from har.preprocess import preprocess  # noqa: E402
from har.video import Smoother  # noqa: E402

FINAL = ROOT / "models" / "final"
WARMUP, TIMED = 10, 100
log = logging.getLogger("measure_efficiency")


def peak_rss_mb() -> float:
    """Peak resident set size of this process so far (ru_maxrss is bytes on macOS, KiB on Linux)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def read_frames(video: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    frames: list[np.ndarray] = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            if not frames:
                raise ValueError(f"cannot read frames from {video}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop a short clip
            continue
        frames.append(f)
    cap.release()
    return frames


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def time_per_frame(fn: Callable[[int], object], device: torch.device) -> dict[str, float]:
    """fn(i) processes frame i; WARMUP untimed calls, then TIMED timed calls -> mean and p95 in ms."""
    for i in range(WARMUP):
        fn(i)
    sync(device)
    ms = []
    for i in range(WARMUP, WARMUP + TIMED):
        t0 = time.perf_counter()
        fn(i)
        sync(device)
        ms.append(1000 * (time.perf_counter() - t0))
    return {"mean_ms": float(np.mean(ms)), "p95_ms": float(np.percentile(ms, 95)), "n": len(ms)}


@torch.no_grad()
def measure_device(video: Path, device_name: str) -> dict[str, object]:
    torch.manual_seed(0)
    device = torch.device(device_name)
    rss_start = peak_rss_mb()
    bgr = read_frames(video, WARMUP + TIMED)
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in bgr]
    detector = load_detector(CHOSEN, device)
    crop = load_model(FINAL / "har_crop.pt", "crop").to(device)
    full = load_model(FINAL / "har_full_head.pt", "full").to(device)
    margin = crop.config["margin"]

    def classify(model: HarClassifier, img: np.ndarray, box: tuple[float, float, float, float] | None) -> float:
        x = preprocess(Image.fromarray(img), box, model.config["mode"], margin)
        return float(model(x.unsqueeze(0).to(device))[0])

    boxes = [prominent(detect_persons(detector, rgb_to_tensor(f), 0.5)) for f in rgb]  # untimed, for crop inputs
    h, w = rgb[0].shape[:2]
    crop_boxes = [xyxy_to_xywh(b) if b is not None else (0.0, 0.0, float(w), float(h)) for b in boxes]
    smoother = Smoother(5)

    def pipeline(i: int) -> float | None:
        img = cv2.cvtColor(bgr[i], cv2.COLOR_BGR2RGB)
        box = prominent(detect_persons(detector, rgb_to_tensor(img), 0.5))
        if box is None:
            smoother.reset()
            return None
        return smoother.update(classify(crop, img, xyxy_to_xywh(box)))

    timed_with_person = sum(b is not None for b in boxes[WARMUP:])
    if timed_with_person < TIMED:
        log.warning("only %d of %d timed frames contain a person: the pipeline skips the classifier on the others, "
                    "so its latency is not comparable with detector + classifier", timed_with_person, TIMED)
    out: dict[str, object] = {
        "device": device.type,
        "frame_size": f"{w}x{h}",
        "frames_with_person": timed_with_person,
        "frames_total": TIMED,
        "detector": time_per_frame(lambda i: detect_persons(detector, rgb_to_tensor(rgb[i]), 0.5), device),
        "classifier_crop": time_per_frame(lambda i: classify(crop, rgb[i], crop_boxes[i]), device),
        "classifier_full": time_per_frame(lambda i: classify(full, rgb[i], None), device),
        "pipeline_crop": time_per_frame(pipeline, device),
        "torch_threads": torch.get_num_threads(),
        "peak_rss_after_imports_mb": rss_start,
        "peak_rss_mb": peak_rss_mb(),
    }
    if device.type == "mps":
        out["mps_driver_allocated_mb"] = torch.mps.driver_allocated_memory() / 2**20
    return out


def param_counts() -> dict[str, dict[str, int]]:
    crop = load_model(FINAL / "har_crop.pt", "crop")
    det = load_detector(CHOSEN, torch.device("cpu"))
    total = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    grad = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)  # noqa: E731
    return {
        "classifier": {"total": total(crop), "fitted_by_us": total(crop.head), "requires_grad": grad(crop)},
        "detector": {"total": total(det), "fitted_by_us": 0, "requires_grad": grad(det)},
    }


def file_sizes() -> dict[str, float]:
    backbone = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.url.rsplit("/", 1)[-1]
    paths = {
        "models/final/har_crop.pt (backbone + head, crop mode)": FINAL / "har_crop.pt",
        "models/final/har_full_head.pt (head only, full mode)": FINAL / "har_full_head.pt",
        f"torch hub cache: {backbone.name} (backbone weights used by full mode)": backbone,
        f"torch hub cache: {weights_file(CHOSEN).name} (detector weights)": weights_file(CHOSEN),
    }
    return {k: (p.stat().st_size / 2**20 if p.exists() else float("nan")) for k, p in paths.items()}


def write_md(path: Path, video: Path, runs: list[dict], params: dict, sizes: dict) -> None:
    def cell(r: dict, k: str) -> str:
        return f"{r[k]['mean_ms']:.1f} / {r[k]['p95_ms']:.1f}"

    rows = [("Detector alone", "detector"), ("Classifier alone, crop mode", "classifier_crop"),
            ("Classifier alone, full mode", "classifier_full"), ("Full crop pipeline", "pipeline_crop")]
    head = " | ".join(f"{r['device'].upper()} mean / p95 (ms)" for r in runs)
    L = ["# Efficiency of the final models", "",
         f"Generated by `scripts/measure_efficiency.py`. Machine: {platform.machine()}, macOS "
         f"{platform.mac_ver()[0] or 'n/a'}, Python {platform.python_version()}, torch {torch.__version__}. "
         f"Input: decoded frames of one local clip, `{video.name}` ({runs[0]['frame_size']}; not committed), "
         f"{WARMUP} warm-up frames then {TIMED} timed frames per component; batch of 1. "
         "A person was detected in " + ", ".join(f"{r['frames_with_person']}/{r['frames_total']} timed frames on "
                                                 f"{r['device'].upper()}" for r in runs) + ".", "",
         "## Latency per frame", "",
         f"| Component | {head} |", "|---|" + "---|" * len(runs)]
    L += [f"| {name} | " + " | ".join(cell(r, k) for r in runs) + " |" for name, k in rows]
    L += ["", "Equivalent throughput of the full crop pipeline (1000 / mean ms): " +
          ", ".join(f"{r['device'].upper()} {1000 / r['pipeline_crop']['mean_ms']:.1f} FPS" for r in runs) + ".",
          "",
          "- Detector alone: RGB frame to person boxes (torchvision's resize and normalisation included).",
          "- Classifier alone: from the RGB frame (and, in crop mode, a person box from an untimed detector pass) "
          "through crop or pad, resize to 224, normalisation, MobileNetV3-Large and the linear head.",
          "- Full crop pipeline: the timed part of `scripts/infer_video.py` (BGR to RGB, detector, prominent "
          "person, crop, classifier, smoothing). Decoding, drawing the overlay and writing the video are excluded.",
          f"- CPU runs used {runs[-1]['torch_threads']} torch threads.",
          "", "## Parameters", "",
          "| Model | Total parameters | Trained in this project | requires_grad flag as loaded |",
          "|---|---|---|---|",
          f"| Classifier (MobileNetV3-Large features + linear head; same network in both modes) | "
          f"{params['classifier']['total']:,} | {params['classifier']['fitted_by_us']:,} (linear head 960 -> 1) | "
          f"{params['classifier']['requires_grad']:,} |",
          f"| Person detector (`{CHOSEN}`, COCO weights, not retrained) | {params['detector']['total']:,} | "
          f"{params['detector']['fitted_by_us']:,} | {params['detector']['requires_grad']:,} |",
          "", "Trainable parameters in this project: only the linear head (961 = 960 weights + 1 bias), fitted as a "
          "logistic regression (D8); the backbone and the detector are used as downloaded. No gradient is computed at "
          "inference (`torch.no_grad`); torchvision leaves the requires_grad flag on for the detector's weights as "
          "loaded, which does not mean they are trained.",
          "", "## Model files", "", "| File | Size (MiB) |", "|---|---|"]
    L += [f"| {k} | {v:.2f} |" for k, v in sizes.items()]
    L += ["", "## Peak memory", "",
          "Peak resident set size (RSS) of the measuring process, one process per device; it includes Python, "
          "torch, OpenCV, both classifiers, the detector and the decoded frames.", "",
          "| Device | Peak RSS after imports (MiB) | Peak RSS at end (MiB) | MPS driver-allocated memory at end (MiB) |",
          "|---|---|---|---|"]
    L += [f"| {r['device'].upper()} | {r['peak_rss_after_imports_mb']:.0f} | {r['peak_rss_mb']:.0f} | "
          f"{r['mps_driver_allocated_mb']:.0f} |" if "mps_driver_allocated_mb" in r else
          f"| {r['device'].upper()} | {r['peak_rss_after_imports_mb']:.0f} | {r['peak_rss_mb']:.0f} | n/a |"
          for r in runs]
    L += ["", "On Apple silicon the GPU shares memory with the CPU; memory held by the MPS driver may not be fully "
          "counted in RSS, so it is listed separately. One clip on one machine; numbers vary from run to run.", ""]
    path.write_text("\n".join(L))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--devices", default="mps,cpu", help="comma-separated; mps is skipped if unavailable")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "efficiency.md")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)  # internal: measure one device, print JSON
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.child:
        print(json.dumps(measure_device(args.video, args.child)))
        return

    runs = []
    for dev in args.devices.split(","):
        if dev == "mps" and not torch.backends.mps.is_available():
            log.info("MPS not available, skipped")
            continue
        log.info("measuring on %s (child process) ...", dev)
        res = subprocess.run([sys.executable, __file__, "--video", str(args.video), "--child", dev],
                             capture_output=True, text=True, check=True)
        r = json.loads(res.stdout.strip().splitlines()[-1])
        runs.append(r)
        for k in ("detector", "classifier_crop", "classifier_full", "pipeline_crop"):
            log.info("  %-16s mean %7.1f ms | p95 %7.1f ms", k, r[k]["mean_ms"], r[k]["p95_ms"])
        log.info("  peak RSS %.0f MiB (after imports %.0f MiB)%s", r["peak_rss_mb"], r["peak_rss_after_imports_mb"],
                 f" | MPS driver-allocated {r['mps_driver_allocated_mb']:.0f} MiB" if "mps_driver_allocated_mb" in r
                 else "")
    params, sizes = param_counts(), file_sizes()
    log.info("parameters: %s", params)
    for k, v in sizes.items():
        log.info("file %s: %.2f MiB", k, v)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_md(args.out, args.video, runs, params, sizes)
    log.info("wrote %s", args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out)


if __name__ == "__main__":
    main()
