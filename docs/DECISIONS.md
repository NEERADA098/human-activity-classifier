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
