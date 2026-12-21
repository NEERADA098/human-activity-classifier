# Data sources

## Own recordings (primary dataset)

All training, validation and test data are clips recorded for this project (decision D2 in `docs/DECISIONS.md`).

- Location: `data/raw/own_clips/` (git-ignored), named `<label>_<person>_<location>_<nn>.<ext>`, label in `standing`, `walking`, `demo`. Person and location must not contain `_`.
- Manifest: `data/manifests/clips.csv` (`scripts/scaffold_clips_manifest.py`): file name, label, person, location, duration, fps, size, SHA256, role. `demo` clips have role `demo` and are never used for frames.
- Frames: `scripts/extract_frames.py` writes `data/processed/frames/<split>/<label>/` and `data/manifests/manifest.csv`, using `configs/data.yaml`.

## HMDB51 (screened, not used for training)

- Official page: https://serre.lab.brown.edu/hmdb51.html
- Accessed: 2026-12-22
- Status: selected clips fetched locally into `data/raw/hmdb51/` (git-ignored); listed with checksums in `data/manifests/raw_files.csv`. No HMDB51 clip or frame is committed to this repository.

### Usage decision (project owner, 2026-12-22)

- HMDB51 is treated as **research/educational use only**. This is the stricter of the two license statements found (both are quoted below).
- Clips and frames from HMDB51 are **never redistributed**: not committed to Git, not published, not shared.
- Only scripts, the file manifest (names and checksums) and docs are committed.

### License statements found (summary)

1. Official page: "License: CC BY 4.0" (quoted in full below).
2. Secondary source: "License: Research use only (Creative Commons Attribution 4.0 for annotations)" (quoted in full below).

### Official links unavailable

On **22 Dec 2026**, all three official download links on the official page returned **HTTP 404 (not found)**. The older official archive URL redirected to the lab homepage. Details are in the "Download links" table below.

### Source actually used: third-party mirror

The official files are unavailable, so we use a **third-party mirror** on Hugging Face. It was not uploaded by the dataset authors. Its license tag (`cc-by-4.0`) is **the uploader's claim**, not a statement from the Serre Lab.

- Repository: https://huggingface.co/datasets/MichiganNLP/hmdb
- Revision (commit hash, from the Hugging Face API): `16eb4625d3bf20255526e1327ee9e2ea32d66c82` (last modified 2024-03-20T18:35:27Z)
- File: `hmdb51_org.zip`, pinned to that revision:
  https://huggingface.co/datasets/MichiganNLP/hmdb/resolve/16eb4625d3bf20255526e1327ee9e2ea32d66c82/hmdb51_org.zip
- Size: 4,246,812,958 bytes. SHA256 of the whole zip, as reported by the Hugging Face API (Git LFS id): `2d652f386debd04ae8f83508faacb959c03c9cbf1176fc76848b73cda4d52e57`
- Contents, measured from the zip's central directory (2026-12-22): 13,634 entries, of which 13,532 are `.avi` files (deflate-compressed, not encrypted) and 102 are directory entries. **Every class is stored twice**: `<class>/<clip>.avi` and `<class>/<class>/<clip>.avi`. All 6,766 pairs are identical in class, filename, CRC32 and size, so the zip holds **6,766 unique clips**. The official page states **6,849** clips. This mirror's count differs by 83. The cause is not verified.
- We fetch only the outer copy (`<class>/<clip>.avi`). The class folders are named `stand` and `walk`. There is no `stand_up` folder, although the official page lists the class as "stand up".
- The whole zip is **not** downloaded. Only selected members are fetched with HTTP range requests (see `data/manifests/raw_files.csv` once it exists).

Dataset-card text of the mirror, quoted exactly (README.md at that revision). The license metadata line:

> license: cc-by-4.0

The card body:

> HMDB by H. Kuehne, H. Jhuang, E. Garrote, T. Poggio, T. Serre is licensed under a Creative Commons Attribution 4.0 International License.
> Based on a work at http://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/.
>
> This version contains HMDB51 files in ZIP format instead of RAR.

### License (quoted exactly from the official page)

Inside the "Downloads" card, directly under the download links:

> License: CC BY 4.0

The text "CC BY 4.0" links to https://creativecommons.org/licenses/by/4.0/

Page footer (website copyright notice):

> © 2025 Serre Lab. All rights reserved.

### Citation (quoted exactly from the official page)

> Please cite the following paper when using this dataset:
>
> H. Kuehne, H. Jhuang, E. Garrote, T. Serre and T. Poggio. HMDB: A large video database for human motion recognition. *ICCV*, 2011.

### Conflicting or additional license wording found elsewhere

These are secondary sources, recorded for transparency. The owner decides how to treat them.

1. "Awesome Human Activity Recognition" list,
   https://leooo-huang.github.io/awesome-human-activity-recognition/datasets/vision/hmdb51/ (accessed 2026-12-22):
   > License: Research use only (Creative Commons Attribution 4.0 for annotations)

   This wording does **not** appear on the official page. It conflicts with the official page, which states CC BY 4.0 with no research-only restriction.
2. Hugging Face mirror `MichiganNLP/hmdb`, README (accessed 2026-12-22):
   > HMDB by H. Kuehne, H. Jhuang, E. Garrote, T. Poggio, T. Serre is licensed under a Creative Commons Attribution 4.0 International License.
   > Based on a work at http://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/.
3. Hugging Face mirror `jili5044/hmdb51`: its metadata says `license: other`, with no license text.
4. The clips were cut from movies and web videos (the official page says "compiled from movies and web videos"). Third-party copyright in the source footage may apply regardless of the dataset license.

### Class names

The official page lists "stand up" and "walk" under "General body movements". There is no class named "stand" on the page. The "stand up" class is the action of getting up. It may not show a person standing still.

### Finding: HMDB51 `stand` is rejected as the Standing class (owner decision, 2026-12-22)

The `stand` folder is the "stand up" action: people rising, crouching or sitting. It is **not** used as the Standing class.

Evidence: visual check grids made by `scripts/make_check_grids.py` (middle frame of 30 random clips per class, seed 42), reviewed by the owner on 22 Dec 2026. The images contain HMDB51 frames, so they are kept locally and not committed.

- `outputs/figures/stand_check.png`: at most 2-3 of 30 middle frames show static standing.
- `outputs/figures/walk_check.png`: roughly half of 30 middle frames clearly show walking. The rest show a standing, turning or unclear person.

### Decision: HMDB51 is not used for training (owner decision, 2026-12-22)

Other classes where the person is upright with legs planted were screened as Standing candidates: wave, clap, turn, talk, shake_hands, smoke, filtered to full body (`f`) and one person (`np1`). That left 68 clips from 34 sources (turn 39, wave 18, clap 8, shake_hands 1, smoke 1, talk 1), fetched into `data/raw/hmdb51/` and listed in `data/manifests/raw_files.csv`.

Evidence, from review sheets made by `scripts/make_review_sheets.py` (frames at 33% and 66% of each clip, seed 42; git-ignored, in `outputs/candidates/`):

- Owner review: the candidate standing frames are mostly stage performers, babies and crouching people.
- Sharpness (Laplacian variance) differs between classes, a shortcut risk: candidates mean 525.9, median 380.8 (136 frames, 68 clips); walk mean 406.2, median 299.3 (200 frames from 100 random `f`+`np1` walk clips).

Result: the primary dataset is self-recorded clips (see "Own recordings" above and D2 in `docs/DECISIONS.md`).

### Download links (checked 2026-12-22)

| Source | URL | Stated size | Result |
|---|---|---|---|
| Official: "HMDB51 (official release, unstabilized)" | https://drive.google.com/uc?export=download&id=17anw5Oxp7lmp9cMwXPOyOpL5olDLmPpj | "about 2 GB" | HTTP 404 (not found) |
| Official: "HMDB51 (stabilized)" | https://drive.google.com/uc?export=download&id=1TyCwgNSzms7VU6-Mc64RTgwd8Zd9ynxy | not stated | HTTP 404 |
| Official: "Train/Test splits (3 lists)" | https://drive.google.com/uc?export=download&id=1NQxJWJSYWefyNS-LFYCenFih4gRDUPCX | not stated | HTTP 404 |
| Old official URL (used by torchvision) | https://serre-lab.clps.brown.edu/wp-content/uploads/2013/10/hmdb51_org.rar | not stated | redirects to the lab homepage; no file |
| Mirror: Hugging Face `MichiganNLP/hmdb` | https://huggingface.co/datasets/MichiganNLP/hmdb | `hmdb51_org.zip` 4246.8 MB (from the Hugging Face API) | not downloaded |
| Mirror: Hugging Face `jili5044/hmdb51` | https://huggingface.co/datasets/jili5044/hmdb51 | `hmdb51.zip` 2117.6 MB (from the Hugging Face API) | not downloaded |
