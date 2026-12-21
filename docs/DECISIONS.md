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
