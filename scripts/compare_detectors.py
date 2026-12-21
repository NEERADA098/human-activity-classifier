"""Compare person detectors on the 209 train+val images by the pre-declared rule (D8 addendum); test split never read.

Writes experiments/detector_comparison.md. Accuracy-type numbers are computed on CPU (deterministic); speed is
measured on device auto and on CPU (detector only, batch 1, decoded image, 5 warm-up runs then 50 images).

Usage (from repo root): .venv/bin/python scripts/compare_detectors.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.coco_dataset import load_boxes  # noqa: E402
from har.cv import load_pool  # noqa: E402
from har.detect import (CANDIDATES, detect_persons, iou, load_detector, prominent, resolve_device,  # noqa: E402
                        rgb_to_tensor, sha256, weights_file, xywh_to_xyxy, xyxy_to_xywh)
from har.infer import load_model  # noqa: E402
from har.preprocess import preprocess  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
CONF, IOU_MIN, RECALL_MIN, N_TIME, N_WARM = 0.5, 0.5, 0.95, 50, 5
log = logging.getLogger("compare_detectors")


def fps(model: torch.nn.Module, images: list[torch.Tensor], device: torch.device) -> float:
    model.to(device)
    sync = torch.mps.synchronize if device.type == "mps" else (lambda: None)
    for img in images[:N_WARM]:
        detect_persons(model, img, CONF)
    sync()
    times = []
    for img in images[:N_TIME]:
        t0 = time.perf_counter()
        detect_persons(model, img, CONF)  # returns CPU lists, so the device work has finished
        sync()
        times.append(time.perf_counter() - t0)
    return 1.0 / float(np.mean(times))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "detector_comparison.md")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(0)

    with (MANIFESTS / "cv_folds.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["coco_id"] for r in rows} != {r["coco_id"] for r in load_pool(MANIFESTS / "splits.csv")}:
        raise SystemExit("cv_folds.csv does not match the train+val pool")
    gt = load_boxes([MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"])
    pils, tensors = [], []
    for r in rows:
        with Image.open(ROOT / "data" / "raw" / "coco" / r["class"] / f"{int(r['coco_id']):012d}.jpg") as img:
            pils.append(img.convert("RGB"))
        tensors.append(rgb_to_tensor(np.asarray(pils[-1])))
    auto = resolve_device("auto")
    crop_model = load_model(ROOT / "models" / "final" / "har_crop.pt", "crop")

    @torch.no_grad()
    def labels(boxes: list[tuple[float, float, float, float]], idx: list[int]) -> np.ndarray:
        x = torch.stack([preprocess(pils[i], boxes[k], "crop", crop_model.config["margin"]) for k, i in enumerate(idx)])
        return (crop_model.logits(x) > 0).numpy()

    base = labels([gt[r["coco_id"]] for r in rows], list(range(len(rows))))
    results = []
    for name in CANDIDATES:
        model = load_detector(name, torch.device("cpu"))
        wf = weights_file(name)
        hits, best_ious, n_dets, prom = 0, [], [], []
        for r, img in zip(rows, tensors):
            dets = detect_persons(model, img, CONF)
            g = xywh_to_xyxy(gt[r["coco_id"]])
            best = max((iou(b, g) for b, _ in dets), default=0.0)
            hits += best >= IOU_MIN
            best_ious.append(best)
            n_dets.append(len(dets))
            prom.append(prominent(dets))
        found = [i for i, p in enumerate(prom) if p is not None]
        det_labels = labels([xyxy_to_xywh(prom[i]) for i in found], found)  # type: ignore[arg-type]
        flips = int((det_labels != base[found]).sum())
        res = {
            "name": name, "recall": hits / len(rows), "hits": hits, "mean_iou": float(np.mean(best_ious)),
            "mean_dets": float(np.mean(n_dets)), "no_person": len(rows) - len(found), "flips": flips,
            "n_found": len(found), "prom_iou": float(np.mean([iou(prom[i], xywh_to_xyxy(gt[rows[i]["coco_id"]]))
                                                             for i in found])),
            "size_mb": wf.stat().st_size / 1e6, "sha256": sha256(wf), "file": wf.name,
            "fps_auto": fps(model, tensors, auto), "fps_cpu": fps(model, tensors, torch.device("cpu")),
        }
        results.append(res)
        log.info("%s: recall %.3f (%d/%d) | mean best IoU %.3f | mean persons/img %.2f | no person %d | "
                 "prominent-box IoU %.3f | label flips %d/%d (%.3f) | FPS %s %.1f, cpu %.1f | %.1f MB %s",
                 name, res["recall"], hits, len(rows), res["mean_iou"], res["mean_dets"], res["no_person"],
                 res["prom_iou"], flips, len(found), flips / len(found), auto.type, res["fps_auto"], res["fps_cpu"],
                 res["size_mb"], res["sha256"])

    qualified = [r for r in results if r["recall"] >= RECALL_MIN]
    chosen = max(qualified, key=lambda r: r["fps_auto"]) if qualified else max(results, key=lambda r: r["recall"])
    reason = (f"fastest on {auto.type} among candidates with recall >= {RECALL_MIN}" if qualified
              else f"no candidate reached recall {RECALL_MIN}; highest recall")
    log.info("chosen: %s (%s)", chosen["name"], reason)

    lines = [
        "# Person-detector comparison (D8 addendum rule; 209 train+val images, test split not read)",
        "",
        "Generated by `scripts/compare_detectors.py`.",
        "",
        f"- Recall: an image counts as found if it has at least one person detection with score >= {CONF} and "
        f"IoU >= {IOU_MIN} with the annotated COCO box. Accuracy-type numbers were computed on CPU.",
        f"- FPS: detector only, batch 1, decoded image, torchvision's own resize and normalise included; "
        f"{N_WARM} warm-up runs, then the mean time over {N_TIME} images. Device auto = {auto.type}.",
        "- Label flip rate: the share of images (with a prominent person) whose final crop-model label "
        "(`models/final/har_crop.pt`) changes when the annotated box is replaced by the detector's prominent-person "
        "box. **This is a sensitivity measure on training images, not an accuracy estimate.**",
        "- **Caveat:** the detectors were trained on COCO train2017, which contains 206 of these 209 images, so "
        "these boxes are optimistic compared with unseen video.",
        "",
        f"| Detector | Recall | Mean best IoU | Persons / image | No person | Prominent-box IoU | Label flip rate "
        f"| FPS ({auto.type}) | FPS (cpu) | Weights MB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['name']} | {r['recall']:.3f} ({r['hits']}/{len(rows)}) | {r['mean_iou']:.3f} | "
                     f"{r['mean_dets']:.2f} | {r['no_person']} | {r['prom_iou']:.3f} | "
                     f"{r['flips'] / r['n_found']:.3f} ({r['flips']}/{r['n_found']}) | {r['fps_auto']:.1f} | "
                     f"{r['fps_cpu']:.1f} | {r['size_mb']:.1f} |")
    lines += ["", "Weights files (torch hub cache, not committed):", ""]
    lines += [f"- `{r['file']}`: SHA256 `{r['sha256']}`" for r in results]
    lines += ["", f"**Chosen: `{chosen['name']}`**: {reason}.", ""]
    args.out.write_text("\n".join(lines))
    log.info("wrote %s", args.out.resolve().relative_to(ROOT))


if __name__ == "__main__":
    main()
