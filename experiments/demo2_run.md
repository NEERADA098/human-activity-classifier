# Demo run, take 2: per-second timeline (crop mode)

Demo take 2. Owner's own clip (data/raw/demo/, not committed): 1088x720, 29.98 fps, 1280 frames, 42.70 s, landscape, no rotation metadata. Owner's note: recorded about 4-5 m from the camera, brisk walking, loose kurti and pants. Settings identical to take 1 (experiments/demo_run.md): `scripts/infer_video.py --mode crop --smooth 5 --device auto` (MPS), threshold 0.50, detector fasterrcnn_mobilenet_v3_large_320_fpn. Output 1280/1280 frames re-read with OpenCV, codec avc1 (H.264). Mean FPS 17.5 (detector + classifier, MPS). Full mode on the same clip: 1280/1280 frames, mean FPS 69.1 (classifier only, MPS), WALKING in 0.0% of frames. A qualitative check on a single clip, not an evaluation.

Median detected person box height as a fraction of frame height (720 px), over frames where a person was detected (crop-mode per-frame output): take 1 0.887 (IQR 0.848-0.941, 1719 of 1720 frames); take 2 0.911 (IQR 0.867-0.976, 1048 of 1280 frames).

| Second | Frames | Share WALKING | Mean confidence of shown label | Share NO PERSON |
|---|---|---|---|---|
| 0 | 30 | 0.00 | n/a | 1.00 |
| 1 | 30 | 0.00 | n/a | 1.00 |
| 2 | 30 | 0.00 | n/a | 1.00 |
| 3 | 30 | 0.00 | 0.93 | 0.40 |
| 4 | 30 | 0.00 | 0.95 | 0.00 |
| 5 | 30 | 0.00 | 0.96 | 0.00 |
| 6 | 30 | 0.00 | 0.96 | 0.00 |
| 7 | 30 | 0.00 | 0.94 | 0.00 |
| 8 | 30 | 0.00 | 0.97 | 0.00 |
| 9 | 30 | 0.00 | 0.94 | 0.00 |
| 10 | 30 | 0.00 | 0.96 | 0.00 |
| 11 | 30 | 0.00 | 0.97 | 0.00 |
| 12 | 30 | 0.00 | 0.98 | 0.00 |
| 13 | 30 | 0.00 | 0.98 | 0.00 |
| 14 | 30 | 0.00 | 0.97 | 0.00 |
| 15 | 30 | 0.00 | 0.94 | 0.00 |
| 16 | 30 | 0.00 | 0.97 | 0.00 |
| 17 | 30 | 0.00 | 0.96 | 0.00 |
| 18 | 30 | 0.00 | 0.96 | 0.00 |
| 19 | 30 | 0.00 | 0.92 | 0.00 |
| 20 | 30 | 0.00 | 0.91 | 0.67 |
| 21 | 30 | 0.00 | n/a | 1.00 |
| 22 | 30 | 0.00 | n/a | 1.00 |
| 23 | 30 | 0.00 | 0.94 | 0.90 |
| 24 | 30 | 0.00 | 0.96 | 0.00 |
| 25 | 30 | 0.00 | 0.95 | 0.00 |
| 26 | 30 | 0.00 | 0.95 | 0.00 |
| 27 | 30 | 0.00 | 0.95 | 0.00 |
| 28 | 30 | 0.00 | 0.96 | 0.00 |
| 29 | 30 | 0.00 | 0.95 | 0.13 |
| 30 | 30 | 0.00 | 0.94 | 0.30 |
| 31 | 30 | 0.00 | 0.96 | 0.00 |
| 32 | 30 | 0.00 | 0.96 | 0.00 |
| 33 | 30 | 0.00 | 0.96 | 0.00 |
| 34 | 30 | 0.00 | 0.97 | 0.00 |
| 35 | 30 | 0.00 | 0.96 | 0.00 |
| 36 | 30 | 0.00 | 0.98 | 0.00 |
| 37 | 30 | 0.00 | 0.97 | 0.00 |
| 38 | 30 | 0.00 | 0.97 | 0.00 |
| 39 | 30 | 0.00 | 0.97 | 0.00 |
| 40 | 30 | 0.00 | 0.90 | 0.00 |
| 41 | 30 | 0.00 | 0.88 | 0.33 |
| 42 | 20 | 0.00 | 0.91 | 0.00 |

Overall: 1280 frames, WALKING 0.000, NO PERSON 0.181. "n/a": no frame in that second had a detected person, so there is no confidence to average.
