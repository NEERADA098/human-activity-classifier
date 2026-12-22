# Video inference speed on this Mac

Measured with `scripts/infer_video.py` on one local HMDB51 walk clip (`BIG_FISH_walk_f_nm_np1_fr_med_23.avi`, 432x240, 78 frames; not committed; research use only, D9) with default settings (threshold 0.5, smoothing 5). FPS = 1 / mean per-frame time. The timer starts after a frame is decoded and stops after its prediction: it includes the person detector, crop and classifier in crop mode, and the classifier only in full mode. Decoding, drawing the overlay and writing the output video are not included. Machine: Apple M4, macOS 26.5.1, Python 3.13.11, torch 2.16.0. Detector: `fasterrcnn_mobilenet_v3_large_320_fpn` (D8 addendum).

| Mode | Device requested (used) | Frames in / out | Mean FPS | No-person frames |
|---|---|---|---|---|
| crop | auto (mps) | 78 / 78 | 15.7 | 0.0% |
| crop | cpu (cpu) | 78 / 78 | 14.3 | 0.0% |
| full | auto (mps) | 78 / 78 | 78.5 | n/a |
| full | cpu (cpu) | 78 / 78 | 90.6 | n/a |

Command: `.venv/bin/python scripts/infer_video.py --video <clip> --output <out.mp4> --mode <crop|full> --device <auto|cpu>`. One short clip on one machine; numbers vary from run to run.
