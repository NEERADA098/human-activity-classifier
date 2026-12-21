"""D9 diagnostics: walking rate on HMDB51 walk clips (crop and full), and resolution sensitivity on train+val.

No model change, no tuning, test split never read. Runs on CPU (deterministic). Frames are classified one by one,
no smoothing, threshold 0.5. Writes experiments/video_domain_check.md (committed) and
outputs/candidates/video_check_sheet.png (git-ignored; HMDB frames are never committed).

Usage (from repo root): .venv/bin/python scripts/check_video_domain.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.coco_dataset import load_boxes  # noqa: E402
from har.cv import load_pool  # noqa: E402
from har.detect import CHOSEN, detect_persons, load_detector, prominent, rgb_to_tensor, xyxy_to_xywh  # noqa: E402
from har.infer import HarClassifier, load_model  # noqa: E402
from har.preprocess import preprocess  # noqa: E402
from har.video_check import (HEIGHT_BUCKETS, every_nth_frame, height_bucket, rate_summary,  # noqa: E402
                             sample_clips, shrink_to_box_height, touches_bottom)

MANIFESTS = ROOT / "data" / "manifests"
FINAL = ROOT / "models" / "final"
N_CLIPS, STEP, SEED, CONF, THRESH, TARGET_H, N_SHEET = 60, 5, 42, 0.5, 0.5, 100.0, 24
log = logging.getLogger("video_domain")


@torch.no_grad()
def prob(model: HarClassifier, img: Image.Image, box: tuple[float, float, float, float] | None) -> float:
    return float(model(preprocess(img, box, model.config["mode"], model.config["margin"]).unsqueeze(0))[0])


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def video_part(crop: HarClassifier, full: HarClassifier, lines: list[str]) -> list[dict]:
    clips = sample_clips(list((ROOT / "data" / "raw" / "hmdb51" / "walk").glob("*.avi")), N_CLIPS, SEED)
    detector = load_detector(CHOSEN, torch.device("cpu"))
    recs: list[dict] = []
    for clip in clips:
        for idx, bgr in every_nth_frame(clip, STEP):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            box = prominent(detect_persons(detector, rgb_to_tensor(rgb), CONF))
            r = {"clip": clip.name, "frame": idx, "H": rgb.shape[0], "W": rgb.shape[1], "box": box,
                 "p_full": prob(full, pil, None), "p_crop": None}
            if box is not None:
                r["p_crop"] = prob(crop, pil, xyxy_to_xywh(box))
                r["box_h"] = box[3] - box[1]
                r["bucket"] = height_bucket(r["box_h"], r["H"])
                r["bottom"] = touches_bottom(box[3], r["H"])
            recs.append(r)
    n = len(recs)
    sizes = sorted({(r["W"], r["H"]) for r in recs})
    log.info("HMDB51 walk: %d clips, %d sampled frames (every %dth); frame sizes %s", len(clips), n, STEP, sizes)
    lines += ["## 1. HMDB51 walk clips (walking rate on video; NOT accuracy)", "",
              f"- {len(clips)} of 548 clips (`random.Random({SEED}).sample` over the sorted list), every {STEP}th "
              f"frame: **{n} frames**. Frame sizes (W x H): {', '.join(f'{w}x{h}' for w, h in sizes)}.",
              "- Every frame shows walking, so the walking rate is the share of frames correctly called walking "
              "(recall for walking). It says nothing about false walking calls on standing people.",
              "- Frames are classified independently: no smoothing, threshold 0.5, CPU.", ""]

    with_p = [r for r in recs if r["p_crop"] is not None]
    no_person = n - len(with_p)
    per_clip: dict[str, dict[str, list[bool]]] = defaultdict(lambda: {"crop": [], "full": []})
    for r in recs:
        per_clip[r["clip"]]["full"].append(r["p_full"] > THRESH)
        if r["p_crop"] is not None:
            per_clip[r["clip"]]["crop"].append(r["p_crop"] > THRESH)
    lines += ["| Mode | Frames classified | Per-frame walking rate | Clips | Per-clip rate: median [IQR] | "
              "Clips with rate >= 0.5 | No-person frames |", "|---|---|---|---|---|---|---|"]
    for mode in ("crop", "full"):
        key = f"p_{mode}"
        used = with_p if mode == "crop" else recs
        rate = float(np.mean([r[key] > THRESH for r in used]))
        clip_rates = [float(np.mean(v[mode])) for v in per_clip.values() if v[mode]]
        s = rate_summary(clip_rates)
        np_txt = f"{no_person}/{n} ({pct(no_person / n)})" if mode == "crop" else "n/a (no detector)"
        lines.append(f"| {mode} | {len(used)} | {rate:.3f} ({sum(r[key] > THRESH for r in used)}/{len(used)}) | "
                     f"{int(s['n'])} | {s['median']:.3f} [{s['q25']:.3f}, {s['q75']:.3f}] | "
                     f"{s['share_ge_05']:.3f} ({round(s['share_ge_05'] * s['n'])}/{int(s['n'])}) | {np_txt} |")
        log.info("%s: per-frame walking rate %.3f over %d frames | clips %d, median %.3f IQR [%.3f, %.3f], "
                 "share >= 0.5 %.3f | no-person %s", mode, rate, len(used), s["n"], s["median"], s["q25"], s["q75"],
                 s["share_ge_05"], np_txt)
    no_clip = sum(1 for v in per_clip.values() if not v["crop"])
    lines += ["", f"Crop-mode rates are over frames with a detected person; {no_clip} clip(s) had no detected "
              "person in any sampled frame and are left out of the crop per-clip distribution.", ""]

    box_h = [r["box_h"] for r in with_p]
    lines += ["### Crop mode by detected person box", "",
              f"Median person box height: **{np.median(box_h):.0f} px** (IQR {np.percentile(box_h, 25):.0f}-"
              f"{np.percentile(box_h, 75):.0f} px); median frame height {np.median([r['H'] for r in with_p]):.0f} px. "
              "For comparison, training crops come from COCO boxes at least 35% of image height.", "",
              "| Group | Frames | Walking rate |", "|---|---|---|"]
    groups: list[tuple[str, list[dict]]] = [(f"box height / frame height {b}", [r for r in with_p if r["bucket"] == b])
                                            for b in HEIGHT_BUCKETS]
    groups += [("box bottom within 5% of frame bottom (legs possibly cut off)", [r for r in with_p if r["bottom"]]),
               ("box bottom higher up", [r for r in with_p if not r["bottom"]])]
    for name, g in groups:
        rate_txt = f"{np.mean([r['p_crop'] > THRESH for r in g]):.3f}" if g else "n/a"
        lines.append(f"| {name} | {len(g)} | {rate_txt} |")
        log.info("crop %-60s frames %4d walking rate %s", name, len(g), rate_txt)
    log.info("median person box height %.0f px", np.median(box_h))
    lines.append("")
    return recs


def resolution_part(crop: HarClassifier, full: HarClassifier, lines: list[str]) -> None:
    with (MANIFESTS / "cv_folds.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["coco_id"] for r in rows} != {r["coco_id"] for r in load_pool(MANIFESTS / "splits.csv")}:
        raise SystemExit("cv_folds.csv does not match the train+val pool")
    boxes = load_boxes([MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"])
    res: dict[str, list[tuple[float, float]]] = {"crop": [], "full": []}
    orig_h, unchanged = [], 0
    for r in rows:
        with Image.open(ROOT / "data" / "raw" / "coco" / r["class"] / f"{int(r['coco_id']):012d}.jpg") as img:
            img = img.convert("RGB")
        box = boxes[r["coco_id"]]
        orig_h.append(box[3])
        small, sbox = shrink_to_box_height(img, box, TARGET_H)
        unchanged += small is img
        for mode, model in (("crop", crop), ("full", full)):
            b0, b1 = (box, sbox) if mode == "crop" else (None, None)
            res[mode].append((prob(model, img, b0), prob(model, small, b1)))
    lines += ["## 2. Resolution sensitivity on the 209 train+val images (sensitivity measure, NOT accuracy)", "",
              f"Each image is shrunk (bilinear) so the annotated person box is about {TARGET_H:.0f} px tall (original "
              f"box heights: median {np.median(orig_h):.0f} px, range {min(orig_h):.0f}-{max(orig_h):.0f} px; "
              f"{unchanged} image(s) left unchanged because the box was already <= {TARGET_H:.0f} px), then passed "
              "through the normal pipeline with the box scaled accordingly. These are training images for both "
              "heads.", "",
              "| Mode | Label flip rate vs original | Mean change in P(walking) | Mean absolute change | "
              "Walking rate original -> shrunk |", "|---|---|---|---|---|"]
    for mode in ("crop", "full"):
        p0, p1 = (np.array(v) for v in zip(*res[mode]))
        flips = int(((p0 > THRESH) != (p1 > THRESH)).sum())
        lines.append(f"| {mode} | {flips / len(p0):.3f} ({flips}/{len(p0)}) | {np.mean(p1 - p0):+.3f} | "
                     f"{np.mean(np.abs(p1 - p0)):.3f} | {np.mean(p0 > THRESH):.3f} -> {np.mean(p1 > THRESH):.3f} |")
        log.info("resolution %s: flips %d/%d, mean dP %+.4f, mean |dP| %.4f, walking rate %.3f -> %.3f", mode, flips,
                 len(p0), np.mean(p1 - p0), np.mean(np.abs(p1 - p0)), np.mean(p0 > THRESH), np.mean(p1 > THRESH))
    lines.append("")


def contact_sheet(recs: list[dict], out: Path) -> None:
    pick = random.Random(SEED).sample(recs, min(N_SHEET, len(recs)))
    tiles = []
    for r in pick:
        frame = dict(every_nth_frame(ROOT / "data" / "raw" / "hmdb51" / "walk" / r["clip"], STEP))[r["frame"]]
        if r["box"] is None:
            text, colour = "NO PERSON", (60, 60, 230)
        else:
            walk = r["p_crop"] > THRESH
            text = f"{'WALKING' if walk else 'STANDING'} {100 * (r['p_crop'] if walk else 1 - r['p_crop']):.0f}%"
            colour = (60, 200, 60) if walk else (0, 165, 255)
            x1, y1, x2, y2 = (int(round(v)) for v in r["box"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        tile = cv2.resize(frame, (320, round(320 * frame.shape[0] / frame.shape[1])))
        tile = cv2.copyMakeBorder(tile, 0, max(0, 240 - tile.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:240]
        cv2.rectangle(tile, (0, 0), (320, 22), (0, 0, 0), cv2.FILLED)
        cv2.putText(tile, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        cv2.putText(tile, f"{r['clip'][:34]} f{r['frame']}", (4, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    log.info("wrote %s (%d frames, git-ignored)", out.relative_to(ROOT), len(pick))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "video_domain_check.md")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(0)
    crop, full = load_model(FINAL / "har_crop.pt", "crop"), load_model(FINAL / "har_full_head.pt", "full")
    lines = ["# Video-domain diagnostic (D9)", "",
             "Generated by `scripts/check_video_domain.py`. Final models from D8, unchanged; nothing here is used "
             f"for tuning. Crop mode uses the chosen detector `{CHOSEN}` (prominent person, score >= {CONF}). "
             "The test split was not read.", ""]
    recs = video_part(crop, full, lines)
    resolution_part(crop, full, lines)
    contact_sheet(recs, ROOT / "outputs" / "candidates" / "video_check_sheet.png")
    args.out.write_text("\n".join(lines))
    log.info("wrote %s", args.out.resolve().relative_to(ROOT))


if __name__ == "__main__":
    main()
