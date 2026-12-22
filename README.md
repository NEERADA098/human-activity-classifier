# Human Activity Classifier: Standing vs Walking

A binary image classifier that labels a person as **standing** or **walking**, plus a script that runs it frame by frame on video with OpenCV.

## Contents

1. [Overview](#overview)
2. [Results at a glance](#results-at-a-glance)
3. [Quick start](#quick-start)
4. [Data](#data)
5. [Method](#method)
6. [What did not work and why](#what-did-not-work-and-why)
7. [Evaluation](#evaluation)
8. [Error analysis](#error-analysis)
9. [Limitations](#limitations)
10. [Video inference](#video-inference)
11. [Video benchmark](#video-benchmark)
12. [Efficiency](#efficiency)
13. [Development process](#development-process)
14. [Licences and acknowledgements](#licences-and-acknowledgements)

A shorter technical write-up is in [docs/REPORT.md](docs/REPORT.md). Every decision, with its evidence, is logged in [docs/DECISIONS.md](docs/DECISIONS.md) (D1-D10).

## Overview

- **Task:** given an image or a video frame with a person, say whether the person is standing or walking.
- **Model:** a frozen, ImageNet-pretrained MobileNetV3-Large backbone with one linear layer on top. The layer is fitted as a regularised logistic regression on 209 hand-checked COCO photos.
- **Outcome:** 0.760 accuracy [95% CI 0.640, 0.880] on a 50-image test set that was evaluated once. This is clearly better than always guessing "standing" (0.500), but **not** clearly better than a one-number baseline that uses only the shape of the person's box (0.780).

## Results at a glance

**Test set, evaluated once** (50 images: 25 standing, 25 walking; threshold 0.5; brackets are 95% bootstrap confidence intervals). Source: [experiments/test_results.md](experiments/test_results.md).

| Variant | Accuracy | Balanced accuracy | ROC AUC |
|---|---|---|---|
| Crop, annotated boxes (primary) | 0.760 [0.640, 0.880] | 0.760 [0.638, 0.878] | 0.856 [0.742, 0.950] |
| Crop, detector boxes | 0.740 [0.620, 0.860] | 0.740 [0.614, 0.860] | 0.874 [0.768, 0.960] |
| Full image (secondary) | 0.740 [0.620, 0.860] | 0.740 [0.617, 0.861] | 0.821 [0.689, 0.929] |
| Baseline: always standing | 0.500 [0.360, 0.640] | 0.500 | 0.500 |
| Baseline: box width/height only | 0.780 [0.660, 0.880] | 0.780 [0.660, 0.883] | 0.810 [0.673, 0.925] |

**Cross-validation on train+val** (209 images; 5-fold grouped, stratified; every number is out-of-fold). These figures were used to choose the design before the test set was opened. Source: [experiments/cv_diagnostics.md](experiments/cv_diagnostics.md).

| Method | Accuracy | Balanced accuracy | ROC AUC |
|---|---|---|---|
| Frozen features, crop | 0.713 [0.651, 0.770] | 0.706 [0.643, 0.766] | 0.792 [0.731, 0.848] |
| Frozen features, full image | 0.689 [0.627, 0.751] | 0.687 [0.623, 0.749] | 0.738 [0.669, 0.806] |
| Box width/height only | 0.660 [0.593, 0.722] | 0.640 [0.573, 0.704] | 0.693 [0.617, 0.762] |
| COCO keypoints (diagnostic; human-annotated, not available on video) | 0.675 [0.612, 0.737] | 0.654 [0.587, 0.718] | 0.704 [0.628, 0.775] |
| Always standing | 0.603 [0.536, 0.670] | 0.500 | 0.500 |

## Quick start

Requirements: Python 3.13 (developed on an Apple-silicon Mac). The code uses Apple's MPS GPU backend when available and the CPU otherwise.

```bash
python3.13 -m venv .venv
.venv/bin/pip install --no-cache-dir -r requirements.txt
.venv/bin/python -m pytest -q
```

Some tests need the local COCO images or the cached detector weights, and they skip themselves when those are missing.

Annotate a video file (crop mode, the default, uses the person detector):

```bash
.venv/bin/python scripts/infer_video.py --video path/to/clip.mp4 --output outputs/videos/clip_annotated.mp4
```

Full-image mode (no detector):

```bash
.venv/bin/python scripts/infer_video.py --video path/to/clip.mp4 --output outputs/videos/clip_full.mp4 \
    --mode full --checkpoint models/final/har_full_head.pt
```

Other options:
- `--threshold 0.5`
- `--smooth 5`: exponential moving average over about 5 frames; 1 means no smoothing.
- `--device auto|cpu|mps`
- `--max-frames N`
- `--det-conf 0.5`

On first use, torchvision downloads the pretrained weights into its cache: the detector for crop mode, and the backbone for full mode. The script prints a summary at the end: frames in and out (the output is re-opened to count its frames), mean FPS, device, and the share of frames with no person.

**Webcam input is not supported:** `--video` must be a file path.

## Data

**Source: an MS COCO 2017 subset.** Everything below is from [docs/DECISIONS.md](docs/DECISIONS.md) (D5, D6) and [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

- **Candidates.**
  - **Automatic filter** (`scripts/select_coco_candidates.py`): exactly one annotated person, both ankles visible, a person box at least 35% of the image height and 8% of its area, and captions that say "standing" or "walking".
  - **Result:** 481 candidate images (181 walking, 300 standing).
- **Labels.**
  - **First pass.** An AI assistant reviewed every image on contact sheets: 421 candidates, all except standing S241-S300, which were left out.
  - **Owner spot check.** 30 random decisions: 28 agreed and 2 were borderline.
  - **Result:** 117 walking and 151 standing keepers. Decisions are committed in `data/manifests/review_decisions.csv`.
- **Shortcut caps.** 34 of 117 walking keepers mention an umbrella in a caption, against 16 of 151 standing keepers. Several walking photos are on tennis courts. The split therefore caps umbrella images at 25% of walking and tennis-court images at 3 (option B in the D6 addendum).
- **Splits** (`scripts/make_splits.py`, seed 42).
  - **Test:** 50 images (25 standing, 25 walking).
  - **Train+val:** 209 images (126 standing, 83 walking).
  - **Groups:** two walking photos from the same photo series are grouped so they always stay together.
  - **Near-duplicate check:** a perceptual hash compares images across splits. The script prints the result, but it is not recorded in `experiments/` or `docs/`.
- **Licences.**
  - COCO annotations are CC BY 4.0.
  - Each image keeps its own Flickr licence. Licence ids 1-6 are Creative Commons 2.0, and ids 1-3 are NonCommercial. The licence id of every image is recorded locally.
  - The images are used for research and education only.
- **The images are NOT redistributed.** No COCO image is committed or published. The repository holds only image ids, labels, scripts and results.

**Rebuilding the data and results**, in order, from the repo root (`.venv/bin/python scripts/...`):

1. Download `annotations_trainval2017.zip` from http://images.cocodataset.org/annotations/annotations_trainval2017.zip. Extract `person_keypoints_{train,val}2017.json` and `captions_{train,val}2017.json` into `data/raw/coco/annotations/`.
2. `select_coco_candidates.py`, then `fetch_coco_candidates.py`: choose and download the first candidates.
3. `make_coco_review.py`: build the review sheets. The labels themselves are already in `data/manifests/review_decisions.csv`.
4. Walking expansion:
   - `select_coco_candidates.py --classes walking --splits train2017 --min-positive 1 --extra-exclude umbrella --out data/manifests/coco_walking_expansion.csv`
   - `fetch_coco_candidates.py --candidates data/manifests/coco_walking_expansion.csv --append --per-class 120 --val-per-class 0 --max-mb 30`
5. `report_coco_keepers.py` and `make_spot_check.py`: keeper counts, shortcut counts and the spot-check sheet.
6. `make_splits.py`: writes `data/manifests/splits.csv` and `dropped.csv`.
7. `make_cv_folds.py`: writes `data/manifests/cv_folds.csv`.
8. `extract_features.py`: writes frozen features to `outputs/features/` (git-ignored).
9. `run_cv_diagnostics.py`: writes `experiments/cv_diagnostics.md`.
10. `fit_final_model.py`: writes `models/final/`.
11. `compare_detectors.py`: writes `experiments/detector_comparison.md`.
12. `check_video_domain.py`: needs local HMDB51 walk clips; writes `experiments/video_domain_check.md`.
13. `evaluate_test.py`: refuses to run because `experiments/test_eval.lock` exists. The test set has been used once.
14. `make_architecture_figure.py`: writes `docs/figures/architecture.png`.
15. `verify_test_metrics.py`: recomputes the test metrics from `experiments/test_predictions.csv` and compares them with `experiments/test_results.md`.
16. `measure_efficiency.py --video <clip>`: writes `experiments/efficiency.md`.
17. `eval_video_benchmark.py`: needs labelled clips in `data/raw/benchmark/`; writes `experiments/video_benchmark.md` and `docs/figures/video_benchmark_timeline.png`.

## Method

![Architecture](docs/figures/architecture.png)

- **Crop.** The person box is enlarged by 15% of its width on each side and 15% of its height top and bottom, then clamped to the image. The crop is padded to a square with the ImageNet mean colour and resized to 224x224. Full mode skips the crop.
- **Features.** MobileNetV3-Large with torchvision's `IMAGENET1K_V2` weights, frozen. Its average-pooled output gives a 960-number feature vector.
- **Head.** An L2-regularised logistic regression with balanced class weights, fitted on standardised features. It is trained on all 209 train+val images plus their mirror images (418 rows).
  - The regularisation strength C is chosen by 5-fold cross-validation scored with log-loss. A mirror image always stays in the same fold as its original.
  - The standardisation is folded into a single PyTorch `Linear(960, 1)` layer, so inference needs no scikit-learn. `scripts/fit_final_model.py` checks the folded layer against scikit-learn's output, and a test re-checks the saved files.
- **Decision.** P(walking) = sigmoid(logit). The label is "walking" if P > 0.5.
- **Files.** The design was fixed in writing before the test set was opened (D8).
  - `models/final/har_crop.pt`: backbone plus head.
  - `models/final/har_full_head.pt`: head only.
  - Details are in [models/final/MODEL_CARD.md](models/final/MODEL_CARD.md).
- **Person detector** for crop mode on video. torchvision's `fasterrcnn_mobilenet_v3_large_320_fpn` was chosen by a rule written down beforehand: the fastest of three candidates with person recall of at least 0.95 ([experiments/detector_comparison.md](experiments/detector_comparison.md)). From its detections, the script takes the "prominent person": the highest score x box area among detections with score >= 0.5.

## What did not work and why

- **HMDB51 "stand" class (D1, D2).** The folder is the action "stand up" (people rising or crouching), not static standing: at most 2-3 of 30 sampled frames showed someone standing still. Standing look-alikes from other classes were mostly stage performers and babies. They were also sharper than the walking frames (mean Laplacian variance 525.9 vs 406.2), a cue a model could learn instead of pose.
- **CAVIAR (D4).** A top-down lobby camera with tiny people (median box height 23 px in 384x288 frames). Its labels are walking/inactive/active, not standing/walking.
- **Own recordings.** A pipeline for self-recorded clips was built and tested (D2, D3), with splits grouped by person and location. Recording enough clips of different people and places was not possible for this submission, so COCO stills became the primary data (D5).
- **`crop_square` preprocessing.** A square crop around the box, with no padding, was tried and dropped. It cut into the person box much more often for standing than for walking images, which would have leaked a class-dependent cue. The counts were printed by `scripts/report_box_baselines.py` but are not recorded in `experiments/` or `docs/`.
- **End-to-end training, protocol v1 (D7).** Twelve runs trained the head (1.23M parameters) or fine-tuned the last blocks on 167 images, choosing the checkpoint on a 42-image validation set. In all 12 runs the validation loss was lowest after epoch 1 and then rose while the training loss fell. Mean validation accuracy was 0.500-0.587, below always-standing at 0.595 ([experiments/summary.md](experiments/summary.md)). The results are kept in `experiments/results.csv` as the v1 record.
- **Protocol change (D7).** Model selection moved from the single small validation split to 5-fold grouped cross-validation on the pooled 209 images. The model became a frozen backbone with a cross-validated linear head. The test split was not touched during any of this.

## Evaluation

- **Cross-validation.** This was used for every design decision. Frozen crop features reached 0.713 accuracy [0.651, 0.770] and 0.792 ROC AUC [0.731, 0.848], ahead of the box-shape baseline (0.660 accuracy) and always-standing (0.603).
- **Test.** The test set was evaluated once, with the models frozen and a lock file (`experiments/test_eval.lock`, with timestamp and commit) that blocks a second run.
  - The primary model reached 0.760 accuracy [0.640, 0.880], and its recall was 0.760 for both standing and walking.
  - Crop minus full, on the same images: accuracy difference 0.020 [-0.100, 0.140]. The test cannot separate the two.
  - The detector found a person in all 50 test images.
  - Full per-class precision, recall, F1, confusion matrices and umbrella subsets are in [experiments/test_results.md](experiments/test_results.md) and [docs/figures/confusion_matrices.png](docs/figures/confusion_matrices.png).
  - To check these numbers without the images: `.venv/bin/python scripts/verify_test_metrics.py` recomputes every metric and CI from `experiments/test_predictions.csv` and prints MATCH/MISMATCH against the results file (the box width/height baseline cannot be checked this way, because its probabilities are not saved).
- **Plain statement:** the model did **not** clearly beat the box-shape baseline. On the test set the baseline's accuracy (0.780) is slightly higher and the model's ROC AUC (0.856 vs 0.810) slightly higher. With 50 images the confidence intervals overlap almost completely, so the test cannot separate them.

## Error analysis

The 12 test errors of the primary model (crop, annotated boxes) were looked at **after** the numbers were fixed. Nothing in the model or protocol was changed in response.

- **6 walking images called standing:**
  - 3 clear mid-stride walkers (on a beach, on a tennis court, a woman with a dog);
  - 2 dark, low-contrast images;
  - 1 ambiguous label (a baseball player holding a bat).
- **6 standing images called walking:** people with umbrellas, a person with a suitcase, wide baseball stances, and one back view in front of a train.
- **Patterns:**
  - Props (umbrellas, luggage) push standing towards walking.
  - Dark images push walking towards standing.
  - Sport scenes appear among both kinds of error.
  - Some labels are genuinely ambiguous.
- **Umbrella count (small n).** 2 of the 6 standing errors have an umbrella caption, while only 5 of the 25 standing test images have one. Standing recall was 3/5 with an umbrella and 16/20 without, which is consistent with the umbrella shortcut but far too few images to confirm it.

## Limitations

- **A still frame cannot show motion.** Mid-stride and standing poses overlap, and a pause looks like standing.
- **Label ceiling.** Every method lands between about 0.65 and 0.78 accuracy in cross-validation and test, including human-annotated keypoints (CV accuracy 0.675). This suggests that single stills with these labels limit what is reachable, not only the model.
- **Weak labels.** Labels come from captions, checked by an AI-assisted first pass and a 30-image owner spot check (28/30 agreed). They were not fully hand-labelled.
- **Shortcuts.** Umbrellas and sport scenes (tennis, baseball) are linked to the labels in this data (see Data and Error analysis).
- **The detector has seen these images.** It was trained on COCO train2017, which contains 49 of the 50 test images, so the detector-box test row is optimistic compared with new video.
- **Video domain** (D9, [experiments/video_domain_check.md](experiments/video_domain_check.md)). On 1,122 frames from 60 HMDB51 walk clips, walking was recognised in only 0.218 of frames (crop) and 0.206 (full).
  - It worked best on distant, full-body people: 0.705 when the person box was under 40% of the frame height.
  - It worked worst on close-ups: 0.153 above 70%.
  - These clips contain only walkers, so this measures walking recall, not accuracy.
- **Small data.** 209 training and 50 test images, so every estimate has wide intervals.

## Video inference

`scripts/infer_video.py` processes each frame in turn:
1. Crop mode: detect people and keep the prominent person.
2. Crop exactly as in training.
3. Classify.
4. Smooth P(walking) with an exponential moving average (alpha = 2 / (N + 1), N = 5 by default). If no person is found, the frame shows "NO PERSON" and the smoothing restarts.
5. Draw the overlay: the box, WALKING/STANDING with the probability of the shown class in %, and FPS (rolling mean of the measured per-frame time, detector included).

The output is written with H.264 (`avc1`), falling back to `mp4v`.

**Measured speed on this Mac** (Apple M4; one 78-frame, 432x240 clip; per-frame time from decoded frame to prediction). Source: [experiments/video_fps.md](experiments/video_fps.md).

| Mode | Device | Mean FPS |
|---|---|---|
| crop (detector + classifier) | MPS | 15.7 |
| crop (detector + classifier) | CPU | 14.3 |
| full (classifier only) | MPS | 78.5 |
| full (classifier only) | CPU | 90.6 |

The detector alone ran at 11.4 FPS on MPS and 21.4 FPS on CPU on still images ([experiments/detector_comparison.md](experiments/detector_comparison.md)).

**Demo: two takes by the author (qualitative single-clip checks, not an evaluation).**
Both takes are reported regardless of outcome. No threshold or setting was changed between them: crop mode, smoothing 5, threshold 0.50, MPS. Sources: [experiments/demo_run.md](experiments/demo_run.md) (take 1) and [experiments/demo2_run.md](experiments/demo2_run.md) (take 2, which also records both box heights).

| | Take 1 | Take 2 |
|---|---|---|
| Clip | 57.35 s, 1088x720, 1,720 frames | 42.70 s, 1088x720, 1,280 frames |
| Author's description | filmed close to the camera, slow steps | about 4-5 m from the camera, brisk walking, loose kurti and pants |
| Median person box height / frame height | 0.887 (IQR 0.848-0.941) | 0.911 (IQR 0.867-0.976) |
| Frames labelled WALKING, crop mode | 0 of 1,720 | 0 of 1,280 |
| Frames labelled WALKING, full mode | 0 of 1,720 | 0 of 1,280 |
| Frames with no person detected | 0.1% | 18.1% |
| Per-second mean confidence (STANDING) | 0.82-0.99 | 0.88-0.98 |
| Mean FPS, crop mode (detector + classifier) | 16.9 | 17.5 |
| Mean FPS, full mode (classifier only) | 68.7 | 69.1 |

- **What the timelines showed.** Both results were bad for walking: every frame with a person was labelled STANDING, in every second of both takes, including the seconds where the author walks. In take 2 the no-person frames fall mainly in seconds 0-3 and 20-23 (none of the frames in seconds 0-2 and 21-22 had a detected person).
- **Box height.** The measured box in take 2 was not smaller than in take 1: in both takes the detected person spans most of the frame height. Both are larger than most HMDB51 frames in the video-domain check, where the box was under 40% of frame height in 70.5% of frames ([experiments/video_domain_check.md](experiments/video_domain_check.md)).
- **Interpretation.** The standing parts were right, but on these two clips the model did not recognise walking. This is consistent with the low walking rate on HMDB51 clips (see [Limitations](#limitations)). Two clips cannot show why; no cause was tested.
- **Files.** The clips and the annotated outputs are not committed.

### Optional motion extension (D10)

The image model sees one frame at a time, so it cannot see movement; on the author's two clips it labelled walking as standing. As an optional extension, `--motion` (crop mode only) adds a motion cue: the median speed of the person box over the last 0.5 s, in body-heights per second, plus the rate at which the box grows or shrinks. The shown label is then the fused decision: WALKING if the motion cue (speed >= 0.2) or the image model says so. The overlay shows the mode and the speed. The image model, its threshold and the test results are unchanged.

```bash
.venv/bin/python scripts/infer_video.py --video clip.mp4 --output out.mp4 --motion
```

- **Pre-registered before any clip was processed** ([D10](docs/DECISIONS.md)): the threshold 0.2 comes from physical reasoning (walking is about 0.7 body-heights/s, standing sway below 0.05) and is not tuned. The headline variant is the fused one, always shown beside image-only and motion-only.
- **Benchmark.** `scripts/eval_video_benchmark.py` scores the three variants on labelled clips (ground truth in `data/manifests/video_benchmark.csv`), on frames with a detected person, excluding 0.5 s around each label change, with block-bootstrap CIs over 1-second blocks. Results: see [Video benchmark](#video-benchmark).
- **Limitation.** A static camera is assumed: panning moves the box and reads as walking (`tests/test_motion.py` documents this with a synthetic pan). Walking on the spot reads as standing.

## Video benchmark

**What it is.** Four short clips recorded by the author after the two demo takes above failed: two with a fixed camera (`fixed_1`, `fixed_2`) and two with a moving camera (`moving_1`, `moving_2`; camera type taken from the file name). The author labelled walking and standing intervals by watching each clip, and the labels were committed before any model was run on these clips (`data/manifests/video_benchmark.csv`, with the original notes and the seconds-to-interval conversion in `data/manifests/video_benchmark_notes.md`). The protocol, the 0.2 threshold and the headline (fused, on the fixed-camera clips) were pre-registered in D10 and its addendum. The evaluation was run once and every result is reported, whatever it shows. Full tables: [experiments/video_benchmark.md](experiments/video_benchmark.md).

**What was evaluated.** Frames with a detected person, excluding 0.5 s either side of each label change. Not evaluated: 820 labelled frames with no person detected (429 fixed, 391 moving) and 384 frames near a label change (62 fixed, 322 moving).

| Group | Evaluated standing | Evaluated walking |
|---|---|---|
| Fixed camera (headline) | 3.0 s (89 frames, all in `fixed_1`) | 31.9 s |
| Moving camera | 8.0 s | 18.2 s |
| All clips | 10.9 s | 50.1 s |

Seconds = evaluated frames / clip frame rate.

**Results** (95% block-bootstrap CIs over 1-second blocks):

| Group | Variant | Frame accuracy | Balanced accuracy | Recall standing | Recall walking |
|---|---|---|---|---|---|
| Fixed (headline) | (c) fused | 0.827 [0.739, 0.899] | 0.739 [0.636, 0.903] | 0.640 [0.467, 1.000] | 0.837 [0.747, 0.908] |
| Fixed | (a) image-only | 0.333 [0.253, 0.414] | 0.479 [0.375, 0.639] | 0.640 [0.467, 1.000] | 0.317 [0.234, 0.400] |
| Fixed | (b) motion-only | 0.819 [0.734, 0.893] | 0.905 [0.859, 0.944] | 1.000 [1.000, 1.000] | 0.810 [0.716, 0.887] |
| Moving | (c) fused | 0.648 [0.536, 0.757] | 0.557 [0.454, 0.667] | 0.325 [0.138, 0.516] | 0.790 [0.692, 0.870] |
| Moving | (a) image-only | 0.606 [0.502, 0.711] | 0.685 [0.620, 0.749] | 0.889 [0.823, 0.947] | 0.482 [0.369, 0.597] |
| Moving | (b) motion-only | 0.541 [0.430, 0.649] | 0.493 [0.372, 0.622] | 0.373 [0.157, 0.599] | 0.614 [0.495, 0.716] |
| All | (c) fused | 0.745 [0.664, 0.815] | 0.597 [0.512, 0.691] | 0.375 [0.222, 0.547] | 0.819 [0.749, 0.876] |
| All | (a) image-only | 0.459 [0.388, 0.531] | 0.615 [0.562, 0.664] | 0.850 [0.764, 0.917] | 0.381 [0.313, 0.452] |
| All | (b) motion-only | 0.690 [0.610, 0.767] | 0.603 [0.501, 0.724] | 0.472 [0.280, 0.693] | 0.734 [0.657, 0.804] |

**What the results show.**
- **Fixed camera (headline).** Fused accuracy was 0.827 against 0.333 for image-only; paired difference +0.494 [0.391, 0.589]. The gain comes from walking: walking recall rose from 0.317 to 0.837.
- **Standing is barely tested there.** The fixed-camera set contains only 3.0 s of evaluated standing, all in one clip, so the standing recall (0.640 [0.467, 1.000]) and the balanced accuracies have wide intervals and say little.
- **Moving camera.** The fused variant labelled most standing frames as walking: standing recall 0.325 against 0.889 for image-only, and balanced accuracy 0.557 against 0.685 (paired difference -0.128 [-0.239, -0.011]). This is the static-camera limitation declared in D10; the data do not separate camera motion from other possible reasons.
- **All clips pooled.** Fused accuracy is higher (0.745 against 0.459) but balanced accuracy is not (0.597 against 0.615; difference -0.019 [-0.110, 0.091]). Walking makes up 50.1 of the 61.0 evaluated seconds, so accuracy mostly reflects walking.
- **One observation in `fixed_1`.** From about 8.4 s to the end (read from the figure), the clip is labelled walking, but the motion reading stays near zero and all three variants say standing. Whether the label or the prediction is off there cannot be told from the data, and the label was not changed after seeing the results.
- **Scope.** Four clips, one person, one setting, whole-second label boundaries: these numbers describe this setting only. The image model, its threshold and the test results are unchanged.

![Video benchmark timelines](docs/figures/video_benchmark_timeline.png)

Per clip: ground truth and the three variants over time, with the motion reading below (dashed line: the 0.2 threshold). Straight segments in the motion panels join readings across stretches with no motion reading (no person, or too few samples); they are not measurements.

## Efficiency

Measured by `scripts/measure_efficiency.py` on this Mac (Apple M4), on 100 frames of the author's take 1 clip (1088x720) after 10 warm-up frames, batch of 1. Full table, definitions and caveats: [experiments/efficiency.md](experiments/efficiency.md).

| Per-frame latency, mean / p95 (ms) | MPS | CPU |
|---|---|---|
| Detector alone | 44.1 / 56.4 | 50.4 / 52.3 |
| Classifier alone, crop mode | 12.7 / 13.3 | 11.2 / 12.1 |
| Classifier alone, full mode | 15.8 / 18.0 | 13.3 / 14.1 |
| Full crop pipeline (detector + classifier + smoothing) | 59.5 / 66.6 | 64.4 / 71.9 |

- **The detector dominates.** It takes about three quarters of the crop pipeline's time. The pipeline runs at about 15-17 FPS on either device (MPS 16.8, CPU 15.5). p95 is the time within which 95% of frames finished.
- **Parameters.** The classifier has 2,972,913 parameters, of which only the 961 in the linear head were trained in this project; the detector has 19,386,354 and was not retrained.
- **Files.** `models/final/har_crop.pt` is 11.53 MiB; `har_full_head.pt` is 0.01 MiB, but full mode also needs the 21.11 MiB torchvision backbone weights. The detector weights are 74.24 MiB.
- **Memory.** Peak process memory (RSS) was 1,275 MiB with MPS and 1,175 MiB on CPU, of which about 312-315 MiB is Python and the libraries alone.
- **Variation.** Numbers vary between runs: a previous run of the same script gave 64.7 ms instead of 59.5 ms for the MPS pipeline.

## Development process

This project was built with an AI coding assistant; the author made and reviewed the data, evaluation and design decisions.

## Licences and acknowledgements

- **MS COCO 2017.**
  - Annotations: CC BY 4.0 (COCO Consortium).
  - Images: each keeps its own Flickr licence, mostly Creative Commons 2.0 variants, several of them NonCommercial. They are used here for research and education only and are not redistributed.
  - Reference: T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014.
- **Model weights:**
  - MobileNetV3-Large (`IMAGENET1K_V2`) and `fasterrcnn_mobilenet_v3_large_320_fpn` (`COCO_V1`) come from torchvision, which is distributed under the BSD 3-Clause licence.
  - The ImageNet-1K pretraining data has its own terms, which are not recorded here.
  - SHA256 checksums are in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
- **HMDB51** (evaluated and rejected for training; used only as a local video-domain diagnostic, nothing committed). Please cite: H. Kuehne, H. Jhuang, E. Garrote, T. Serre and T. Poggio. HMDB: A large video database for human motion recognition. *ICCV*, 2011.
- **CAVIAR** (evaluated and rejected). Data from the EC Funded CAVIAR project/IST 2001 37540, found at URL: http://homepages.inf.ed.ac.uk/rbf/CAVIAR/ .
