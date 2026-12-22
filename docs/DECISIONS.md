# Decisions

Short log of project decisions: what was decided, why, and the evidence. Newest last.

## D1. HMDB51 `stand` is not the Standing class (2026-12-22)

- Decision: the HMDB51 `stand` folder is not used as Standing.
- Why: it is the "stand up" action (people rising, crouching, sitting), not static standing.
- Evidence: `outputs/figures/stand_check.png` (middle frame of 30 random clips, seed 42), reviewed by the owner: at most 2-3 of 30 frames show static standing. Details in `docs/DATA_SOURCES.md`.

## D2. Primary dataset is self-recorded clips; HMDB51 is not used for training (2026-12-22)

- Decision: train, validate and test on self-recorded clips only. No HMDB51 clip or frame is used for training.
- Why:
  - No usable Standing class in HMDB51 (D1).
  - Standing candidates from other classes (wave, clap, turn, talk, shake_hands, smoke; full body, one person) were reviewed by the owner on the sheets in `outputs/candidates/`: they are mostly stage performers, babies and crouching people.
  - Shortcut risk: candidate frames are sharper than walk frames (Laplacian variance mean 525.9 vs 406.2, median 380.8 vs 299.3; 136 candidate frames from 68 clips vs 200 walk frames from 100 clips, `scripts/make_review_sheets.py`). A model could learn "sharp = standing" instead of the pose.
- The HMDB51 clips already fetched stay local and git-ignored; nothing from them is committed.

## D3. Own-clip split protocol (2026-12-22)

- Clips whose location is in `test_locations` or whose person is in `test_persons` (`configs/data.yaml`) go to test.
- Remaining clips are split into train and val by whole clip (about 80/20, stratified by label, seed 42). No clip contributes frames to more than one split.
- Within each split, the larger class is evenly subsampled to the size of the smaller class.
- Near-duplicate frames across splits are checked with a perceptual hash.
- The test set is used once, at the very end.

## D4. CAVIAR is rejected (2026-12-22)

- Decision: CAVIAR (INRIA lobby set 1) is not used.
- Why, from `scripts/inspect_caviar_xml.py` on the 11 downloaded clips and the owner's review of `outputs/candidates/caviar_movement_sheet.png`:
  - People are tiny: median person box height 23 px (frames are 384x288); 5,917 of 15,243 boxes are under 20 px.
  - The camera is a top-down, wide-angle view, unlike upright eye-level images.
  - The `movement` labels are `walking` / `inactive` / `active`, not standing vs walking.

## D5. Primary data: MS COCO 2017 still images (2026-12-22)

- Decision: the primary data are MS COCO 2017 still images, selected by person keypoints plus caption agreement (`scripts/select_coco_candidates.py`), with human review of every label.
- Use: research/educational only. No COCO image is redistributed (not committed, not published). The license id of every image is recorded in `data/manifests/coco_candidates.csv` (git-ignored).
- Supersedes D2's "self-recorded clips are the primary dataset"; the own-clip pipeline is kept.

## D6. COCO labels: AI first pass, umbrella cap, image-level test hold-out (2026-12-22)

- First-pass labels come from a visual review of the review sheets by an AI assistant, recorded in `data/manifests/review_decisions.csv` (reviewer `ai-first-pass`). Reviewed: W001-W133 and S001-S168; S169-S300 unreviewed. Reject reasons: not a standing/walking person (animal, statue, painting, mirror, an action such as bending, climbing, batting or kite flying), legs only or cropped, silhouette or too dark, inappropriate setting. A human spot check (`outputs/candidates/spot_check.png`, 30 items, seed 7) is pending.
- W091 and W109 are from the same photo series and must be in the same split.
- Umbrella shortcut, measured with `scripts/report_coco_keepers.py`: 34 of 102 walking keepers (33.3%) have a caption mentioning "umbrella" vs 11 of 112 standing keepers (9.8%). New walking candidates therefore exclude any caption containing "umbrella", and the final selection caps umbrella images at about 15% of walking.
- Test set: an image-level hold-out of about 35 images per class from the pooled keepers (seed 42), because val2017 has too few candidates (19 standing, 5 walking).

### D6 addendum: review outcome (2026-12-22)

- Spot check by the owner: 28 of 30 first-pass labels agree; W119 and S116 are borderline. No existing decision changed.
- New first-pass decisions (reviewer `ai-first-pass`) in `data/manifests/review_decisions.csv`: W134-W181 keep 15, maybe 3 (W138 W147 W165; excluded from selection for now), reject 30; S169-S240 keep 39, reject 33. S241-S300 stay unreviewed and are excluded from selection.
- Keepers now: walking 117 (train2017 112, val2017 5), standing 151 (all train2017).
- Umbrella shortcut: 34 of 117 walking keepers (29.1%) vs 16 of 151 standing keepers (10.6%) have "umbrella" in a caption.
- Tennis-court shortcut: 5 walking keepers are known to be on tennis courts (W141 W144 W160 W167 W172); 13 walking keepers and 0 standing keepers have "tennis" in a caption (not all verified as courts).
- Options, pending owner choice (test = 25 per class, rest 80/20 train/val; counts with the 5 known tennis images, in brackets with all 13 caption matches):
  - A: umbrella share matched at about 15-18% in both classes, at most 3 tennis-court images: walking 98 [89], standing 106 (45 non-umbrella standing images dropped to raise its share).
  - B: umbrella at most 25% of walking, at most 3 tennis-court images: walking 108 [97], standing 151.
  - C: no caps: walking 117, standing 151.
- W091 and W109 (same photo series) are both walking keepers without umbrella or tennis captions, so no option drops either; they end up in the same split only if the hold-out treats them as one group.
- Owner decision (2026-12-22): split option B is used: umbrella images capped at 25% of walking, at most 3 tennis-court images, test set 25 images per class.

## D7. Protocol v2: model selection by 5-fold cross-validation on train+val (2026-12-22, owner-approved)

- Protocol v1 failed. In all 12 grid runs (mode full/crop x stage head/finetune x seeds 42-44) the val loss was lowest at epoch 1, so early stopping kept nearly untrained checkpoints. Mean val accuracy per mode and stage was 0.500-0.587, against 0.595 for always predicting standing (`experiments/summary.md`).
- Cause (owner's assessment): 1.23M trainable head parameters (the full classifier, Linear 960-1280 plus the new output layer) on 167 training images, and a 42-image val set too small for reliable selection.
- Change: model selection moves from the single val split to 5-fold cross-validation on the pooled train+val images (209), with `StratifiedGroupKFold` (seed 42) over the `group` column, so W091 and W109 stay in one fold (`data/manifests/cv_folds.csv`). First diagnostics: logistic regression on frozen MobileNetV3-Large features, on human-annotated keypoint geometry (diagnostic only; not available on video) and on reference baselines (`experiments/cv_diagnostics.md`).
- `experiments/results.csv` is kept unchanged as the v1 record.
- The test split was never read, instantiated or evaluated in v1 or in this change; training code keeps refusing it.

## D8. Final model, pre-registered before any test evaluation (2026-12-22, owner-approved)

Written and committed before the final heads were fitted and before any test image was read. Nothing below will be tuned after the test run.

- **Model.** Frozen MobileNetV3-Large backbone (torchvision `IMAGENET1K_V2`, avgpool output, 960-d) plus one linear layer 960 -> 1 giving the logit of "walking".
- **Fitting.** The linear layer is an L2 logistic regression (class_weight balanced, features standardised with StandardScaler) fitted on all 209 train+val images plus their horizontal flips (418 rows). C is chosen from {1e-4, 1e-3, 1e-2, 0.1, 1, 10} by LogisticRegressionCV: 5-fold StratifiedGroupKFold (seed 42) over the `group` column, scoring log loss. Each flip copy shares its image's group, so it is always in the same fold, and W091/W109 stay together. Known minor simplification: the scaler is fit on all 418 rows before C is chosen. The scaler is then folded into the linear layer (w' = w/sigma, b' = b - sum(w*mu/sigma)) so the saved model is plain PyTorch.
- **Decision rule.** Threshold 0.5 on P(walking) (logit > 0).
- **Modes.** Primary: "crop" (person box plus margin, padded to square). Secondary: "full" (whole image padded to square). Both are fitted and both are reported.
- **No end-to-end fine-tuning.** v1 overfit (D7), and there is no time to cross-validate fine-tuning properly.
- **Evidence for this choice** (out-of-fold, `experiments/cv_diagnostics.md`, 95% bootstrap CIs):

  | Method | Accuracy | Balanced acc. | ROC AUC |
  |---|---|---|---|
  | Frozen features, crop | 0.713 [0.651, 0.770] | 0.706 [0.643, 0.766] | 0.792 [0.731, 0.848] |
  | Frozen features, full | 0.689 [0.627, 0.751] | 0.687 [0.623, 0.749] | 0.738 [0.669, 0.806] |
  | Box width/height (1 feature) | 0.660 [0.593, 0.722] | 0.640 [0.573, 0.704] | 0.693 [0.617, 0.762] |
  | COCO keypoints (diagnostic) | 0.675 [0.612, 0.737] | 0.654 [0.587, 0.718] | 0.704 [0.628, 0.775] |
  | Always standing | 0.603 [0.536, 0.670] | 0.500 | 0.500 |

- **Test protocol (run once).** The 50 test images (25 standing, 25 walking) are evaluated once with the saved models:
  1. crop mode with the COCO annotation boxes;
  2. full mode;
  3. crop mode with boxes from a person detector (the detector and its box-selection rule are recorded in an addendum before the test run).

  Each is reported with accuracy, balanced accuracy, ROC AUC, per-class recall and the confusion matrix, all with 95% percentile bootstrap CIs (2000 resamples over images, seed 42). Results are also given separately for the umbrella-caption and no-umbrella subsets; these subsets are small (standing 5, walking 8 umbrella images), so their CIs will be wide. Whatever the result, no model, threshold or preprocessing change follows from it.

### D8 addendum: person detector, chosen by a pre-declared rule (2026-12-22, owner-approved)

Committed before any detector was downloaded, run or compared.

- **Candidates** (torchvision default COCO weights, `COCO_V1`):
  - `ssdlite320_mobilenet_v3_large`
  - `fasterrcnn_mobilenet_v3_large_320_fpn`
  - `fasterrcnn_mobilenet_v3_large_fpn`
- **Data:** the 209 train+val images only (`data/manifests/cv_folds.csv`). The test split is not read.
- **Person recall:** the share of images with at least one detection that is labelled "person", has score >= 0.5, and has IoU >= 0.5 with the annotated COCO box.
- **Speed:** frames per second of the detector alone. Batch of 1; the image is already decoded; torchvision's own resize and normalise steps are included. Measured over 50 of the 209 images after 5 warm-up runs, in this order: device auto (MPS on this Mac) and CPU. "Fastest" means the highest FPS on device auto, because the video script runs there by default.
- **Rule:** choose the fastest candidate whose person recall is >= 0.95. If none qualifies, choose the one with the highest recall.
- **Prominent-person policy** (training, test and video alike): among person detections with score >= 0.5, take the one with the highest score x box area. If there is none, the result is "no person".
- **Also reported, not used in the rule:**
  - mean IoU of the best match (images with no person detection at score >= 0.5 count as 0);
  - mean person detections per image;
  - weights file size and SHA256;
  - label flip rate: the share of images whose final crop-model label changes when the annotated box is replaced by the prominent-person box. This is a sensitivity measure on training images, not an accuracy estimate.
- **Caveat:** these detectors were trained on COCO train2017, which contains 206 of the 209 pool images and most of the test images. Their boxes on our images are therefore optimistic compared with unseen video, so the "crop with detector boxes" test number measures box sensitivity, not deployment performance.

## D9. HMDB51 "walk" clips as a video-domain diagnostic only (2026-12-22, owner-approved)

Committed before the diagnostic was run. No model, threshold or preprocessing change follows from it.

- **Scope.** HMDB51 `walk` clips (local, git-ignored, research use only; see `docs/DATA_SOURCES.md`) are used only as a video-domain diagnostic. They are never used for training, validation or test, and no frame is committed.
- **What it can measure.** The clips contain only walking, so they estimate how often walking is recognised on video (the walking rate, i.e. recall for walking). They cannot estimate accuracy, because there are no standing clips and so no false-walking rate.
- **Sample.**
  - 60 clips, drawn with `random.Random(42).sample` from the sorted list of `data/raw/hmdb51/walk/*.avi` (548 clips).
  - Every 5th frame (frame indices 0, 5, 10, ...).
  - Each sampled frame is classified on its own: no smoothing, threshold 0.5.
- **Models.** The final models from D8:
  - crop mode, with person boxes from the chosen detector (D8 addendum; prominent-person policy, score >= 0.5);
  - full mode.
- **Known limitation.** Some clips show several people, or a walker who is partly hidden or partly outside the frame. The prominent person is then not necessarily the walker, which lowers the walking rate for reasons unrelated to pose.
- **Resolution sensitivity (same step).** Measured on the 209 train+val images only: each image is shrunk so that the annotated person box is about 100 px tall, then classified again. This is a sensitivity measure, not an accuracy estimate.

## D10. Optional motion extension and a labelled video benchmark, pre-registered (2026-12-22)

Committed before any benchmark clip is processed and before the motion code exists. Nothing here changes the image model (D8), its threshold, or any reported test result; the test split is not used.

- **Status.** Optional extension. The image-only model stays the submitted model; the motion cue is reported beside it.
- **Benchmark clips.** Video files in `data/raw/benchmark/` (git-ignored, never committed). Recorded by the owner; any third-party clip needs owner approval of its licence first (CLAUDE.md).
- **Ground truth.** `data/manifests/video_benchmark.csv` (committed), columns `clip, start_s, end_s, label` with label `walking` or `standing`. A frame at time t = frame index / fps belongs to the interval with start_s <= t < end_s. Frames in no interval are unlabelled and excluded. Labels are set by watching the clip, and the manifest is committed before the evaluation is run on it; the evaluation script refuses to run if the manifest has uncommitted changes and records the commit it used.
- **Demo takes 1 and 2.** Their image-only output has been seen (all STANDING). If the owner includes them, they are labelled like the others and flagged in the per-clip table.
- **Evaluation unit.** Frames with a detected person (chosen detector and prominent-person policy, D8 addendum; score >= 0.5), excluding frames within 0.5 s either side of each change of label between consecutive intervals of a clip.
- **Metrics.** Pooled frame accuracy and balanced accuracy over all clips, and per-clip results (frames per class, accuracy). 95% CIs by block bootstrap: blocks are 1-second bins (clip, floor(t)); 2000 resamples of blocks with replacement, seed 42, percentile intervals; resamples with only one class are skipped for balanced accuracy and the count is reported. Paired difference (c) minus (a) on the same resamples is also reported.
- **Variants, all reported.**
  - (a) Image-only: the existing crop pipeline, smoothing 5, threshold 0.5 (D8), unchanged.
  - (b) Motion-only. For each pair of consecutive frames that both have a person box: velocity of the box centre divided by the mean box height, in body-heights per second (x and y separately, signed), and scale change rate ln(h_t / h_{t-1}) x fps, per second (signed). Over the last 0.5 s of such samples, take the median of each signed component (zero-mean detector jitter cancels in a signed median; steady motion does not). Speed = length of the (median x, median y) vector; scale rate = absolute value of the median scale change. WALKING if max(speed, scale rate) >= 0.2. The window is cleared when no person is found. If the window holds fewer than half of its 0.5 s of samples, motion is undefined and (b) says STANDING; the number of such frames is reported.
  - (c) Fused: WALKING if (b) says WALKING or (a)'s smoothed P(walking) is above 0.5 (the D8 rule).
- **Threshold 0.2, from physical reasoning, not tuned.** Normal walking is about 1.2-1.4 m/s for a person about 1.7 m tall, about 0.7 body-heights/s across the image; standing sway is below about 0.05 body-heights/s. Walking towards or away from the camera at 1.3 m/s from 2-6 m changes apparent size by about 0.2-0.65 per second. 0.2 lies between the two regimes. It must not be changed after seeing benchmark results.
- **Headline, declared in advance.** (c) fused, always shown with (a) and (b) beside it.
- **Limitations, stated in advance.** A static camera is assumed: camera panning or zooming moves the box and reads as walking. Walking on the spot or a treadmill reads as standing. If the prominent person switches between two people, the box jumps; the median reduces but does not remove this. With a handful of clips by one person, results describe this setting only.

### D10 addendum: camera type and headline (2026-12-22, owner decision, before any benchmark run)

- **Clips.** All four owner recordings in `data/raw/benchmark/` are included: `fixed_1.mp4`, `fixed_2.mp4`, `moving_1.mp4`, `moving_2.mp4` (the last renamed from `movng_2.mp4`; same file).
- **Camera type** is taken from the file name prefix: `fixed_` = static camera, `moving_` = moving camera.
- **Headline:** variant (c) fused on the fixed-camera clips, with (a) and (b) beside it. Moving-camera clips are reported separately, as the stated static-camera limitation of the motion cue. Results pooled over all four clips are also shown. Each group has its own block bootstrap (same procedure and seed).
- Nothing else in D10 changes: threshold 0.2, smoothing 5, evaluation unit and exclusions as declared.
