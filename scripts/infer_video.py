"""Annotate a video with STANDING / WALKING using the final model (docs/DECISIONS.md, D8).

crop mode: person detector (fasterrcnn_mobilenet_v3_large_320_fpn, chosen in the D8 addendum) -> prominent person
-> training crop (15% margin, pad to square, 224, ImageNet normalisation) -> classifier. full mode: whole frame,
no detector. P(walking) is smoothed with an exponential moving average over about --smooth frames; when no person
is found the frame shows NO PERSON and the smoothing restarts.

--motion (crop mode only; optional extension, D10): adds the motion cue (box-centre speed in body-heights per
second and box scale change rate, over the last 0.5 s; walking if >= 0.2) and shows the fused decision
(WALKING if the motion cue or the image model says walking). A static camera is assumed.

Usage (from repo root):
  .venv/bin/python scripts/infer_video.py --video clip.mp4 --output outputs/videos/clip_annotated.mp4
  .venv/bin/python scripts/infer_video.py --video clip.mp4 --output out.mp4 --motion
  .venv/bin/python scripts/infer_video.py --video clip.mp4 --output out.mp4 --mode full \
      --checkpoint models/final/har_full_head.pt
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.detect import CHOSEN, load_detector, resolve_device  # noqa: E402
from har.infer import load_model  # noqa: E402
from har.video import make_detect_fn, run_video  # noqa: E402

DEFAULT_CKPT = {"crop": ROOT / "models" / "final" / "har_crop.pt", "full": ROOT / "models" / "final" / "har_full_head.pt"}
log = logging.getLogger("infer_video")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode", choices=("crop", "full"), default="crop")
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: models/final/har_crop.pt or har_full_head.pt")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--smooth", type=int, default=5, help="EMA window in frames (1 = no smoothing)")
    ap.add_argument("--device", default="auto", help="auto (MPS if available, else CPU), cpu or mps")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--det-conf", type=float, default=0.5, help="minimum person-detection score")
    ap.add_argument("--frames-csv", type=Path, default=None,
                    help="optional: write per-frame results (frame, time_s, label, confidence, box, P(walking), "
                         "motion speed)")
    ap.add_argument("--motion", action="store_true",
                    help="crop mode only: add the motion cue and show the fused decision (D10)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(0)

    device = resolve_device(args.device)
    model = load_model(args.checkpoint or DEFAULT_CKPT[args.mode], args.mode)
    if args.motion and args.mode != "crop":
        ap.error("--motion needs crop mode (person boxes)")
    detect_fn = make_detect_fn(load_detector(CHOSEN, device), args.det_conf) if args.mode == "crop" else None
    log.info("video %s | mode %s%s | device %s | detector %s | threshold %.2f | smooth %d", args.video, args.mode,
             " + motion (fused)" if args.motion else "", device.type, CHOSEN if detect_fn else "none",
             args.threshold, args.smooth)
    s = run_video(args.video, args.output, model, detect_fn, args.threshold, args.smooth, args.max_frames, device,
                  motion=args.motion)
    log.info("frames in %d | frames out %d (re-read from the output file) | mean FPS %.1f (%s) | "
             "device %s | no-person frames %.1f%% | %s among classified frames %.1f%% | codec %s | output %s",
             s.frames_in, s.frames_out, s.mean_fps, "detector + classifier" if detect_fn else "classifier only",
             s.device, 100 * s.no_person_share, "fused WALKING" if args.motion else "walking",
             100 * s.walking_share, s.codec, args.output)
    if args.frames_csv:
        args.frames_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.frames_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "time_s", "label", "confidence", "x1", "y1", "x2", "y2", "p_walking",
                        "speed_bh_s", "scale_rate_s"])
            opt = lambda v, f: "" if v is None else format(v, f)  # noqa: E731
            for r in s.frames:
                b = [f"{v:.1f}" for v in r.box] if r.box else ["", "", "", ""]
                w.writerow([r.index, f"{r.index / s.fps_in:.3f}", r.label or "NO PERSON", opt(r.conf, ".4f"), *b,
                            opt(r.p_walk, ".4f"), opt(r.speed, ".4f"), opt(r.scale_rate, ".4f")])
        log.info("per-frame results: %s", args.frames_csv)
    if s.frames_out != s.frames_in:
        raise SystemExit(f"output has {s.frames_out} frames, expected {s.frames_in}")


if __name__ == "__main__":
    main()
