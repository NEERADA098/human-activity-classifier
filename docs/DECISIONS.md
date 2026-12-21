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

- First-pass labels come from a visual review of the review sheets by Claude (an AI), recorded in `data/manifests/review_decisions.csv` (reviewer `claude-first-pass`). Reviewed: W001-W133 and S001-S168; S169-S300 unreviewed. Reject reasons: not a standing/walking person (animal, statue, painting, mirror, an action such as bending, climbing, batting or kite flying), legs only or cropped, silhouette or too dark, inappropriate setting. A human spot check (`outputs/candidates/spot_check.png`, 30 items, seed 7) is pending.
- W091 and W109 are from the same photo series and must be in the same split.
- Umbrella shortcut, measured with `scripts/report_coco_keepers.py`: 34 of 102 walking keepers (33.3%) have a caption mentioning "umbrella" vs 11 of 112 standing keepers (9.8%). New walking candidates therefore exclude any caption containing "umbrella", and the final selection caps umbrella images at about 15% of walking.
- Test set: an image-level hold-out of about 35 images per class from the pooled keepers (seed 42), because val2017 has too few candidates (19 standing, 5 walking).

### D6 addendum: review outcome (2026-12-22)

- Spot check by the owner: 28 of 30 first-pass labels agree; W119 and S116 are borderline. No existing decision changed.
- New first-pass decisions (reviewer `claude-first-pass`) in `data/manifests/review_decisions.csv`: W134-W181 keep 15, maybe 3 (W138 W147 W165; excluded from selection for now), reject 30; S169-S240 keep 39, reject 33. S241-S300 stay unreviewed and are excluded from selection.
- Keepers now: walking 117 (train2017 112, val2017 5), standing 151 (all train2017).
- Umbrella shortcut: 34 of 117 walking keepers (29.1%) vs 16 of 151 standing keepers (10.6%) have "umbrella" in a caption.
- Tennis-court shortcut: 5 walking keepers are known to be on tennis courts (W141 W144 W160 W167 W172); 13 walking keepers and 0 standing keepers have "tennis" in a caption (not all verified as courts).
- Options, pending owner choice (test = 25 per class, rest 80/20 train/val; counts with the 5 known tennis images, in brackets with all 13 caption matches):
  - A: umbrella share matched at about 15-18% in both classes, at most 3 tennis-court images: walking 98 [89], standing 106 (45 non-umbrella standing images dropped to raise its share).
  - B: umbrella at most 25% of walking, at most 3 tennis-court images: walking 108 [97], standing 151.
  - C: no caps: walking 117, standing 151.
- W091 and W109 (same photo series) are both walking keepers without umbrella or tennis captions, so no option drops either; they end up in the same split only if the hold-out treats them as one group.

## D7. Protocol v2: model selection by 5-fold cross-validation on train+val (2026-12-22, owner-approved)

- Protocol v1 failed. In all 12 grid runs (mode full/crop x stage head/finetune x seeds 42-44) the val loss was lowest at epoch 1, so early stopping kept nearly untrained checkpoints. Mean val accuracy per mode and stage was 0.500-0.587, against 0.595 for always predicting standing (`experiments/summary.md`).
- Cause (owner's assessment): 1.23M trainable head parameters (the full classifier, Linear 960-1280 plus the new output layer) on 167 training images, and a 42-image val set too small for reliable selection.
- Change: model selection moves from the single val split to 5-fold cross-validation on the pooled train+val images (209), with `StratifiedGroupKFold` (seed 42) over the `group` column, so W091 and W109 stay in one fold (`data/manifests/cv_folds.csv`). First diagnostics: logistic regression on frozen MobileNetV3-Large features, on human-annotated keypoint geometry (diagnostic only; not available on video) and on reference baselines (`experiments/cv_diagnostics.md`).
- `experiments/results.csv` is kept unchanged as the v1 record.
- The test split was never read, instantiated or evaluated in v1 or in this change; training code keeps refusing it.
