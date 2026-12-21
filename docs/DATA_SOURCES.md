# Data sources

## Model weights: MobileNetV3-Large (ImageNet), via torchvision

- Weights enum: `torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2` (this is `MobileNet_V3_Large_Weights.DEFAULT` in torchvision 0.29.2, torch 2.16.0).
- File: `mobilenet_v3_large-5c1a4163.pth`, downloaded by torchvision on 2026-12-22 from https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth into the torch hub cache (outside the repository; not committed).
- Size 22,132,113 bytes; SHA256 `5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997` (its first 8 hex digits match the `5c1a4163` in the file name).
- Weights metadata from torchvision: ImageNet-1K acc@1 75.274, acc@5 92.566; 5,483,032 parameters; recipe https://github.com/pytorch/vision/issues/3995#new-recipe-with-reg-tuning .
- Licence: torchvision is distributed under the **BSD 3-Clause License** (`LICENSE` in the installed `torchvision-0.29.2.dist-info`, "Copyright (c) Soumith Chintala 2016"; package metadata `License: BSD`). The package metadata contains no separate licence statement for the pretrained weights file; the weights were trained on ImageNet-1K, whose own terms of access are not recorded here.

## Model weights: person detector Faster R-CNN MobileNetV3-Large 320 FPN (COCO), via torchvision

- Chosen by the pre-declared rule in `docs/DECISIONS.md` (D8 addendum); comparison in `experiments/detector_comparison.md`. Used only to find the person box in crop mode.
- Weights enum: `torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1` (the default for this model in torchvision 0.29.2).
- File: `fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth`, downloaded by torchvision on 2026-12-22 from https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth into the torch hub cache (outside the repository; not committed).
- Size 77,844,807 bytes; SHA256 `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5` (its first 8 hex digits match the file name).
- Weights metadata from torchvision: COCO-val2017 box mAP 22.8; 19,386,354 parameters.
- Training data: COCO train2017. It contains 206 of our 209 train+val images and 49 of our 50 test images, so its boxes on our images are optimistic (D8 addendum caveat).
- Licence: torchvision, **BSD 3-Clause License** (as above). The package metadata has no separate licence statement for this weights file. COCO terms are recorded below.
- The other two candidates (`ssdlite320_mobilenet_v3_large`, `fasterrcnn_mobilenet_v3_large_fpn`) were downloaded to the same cache for the comparison only; their SHA256 values are in `experiments/detector_comparison.md`.

## MS COCO 2017 (primary data, decision D5)

- Official site: https://cocodataset.org/ . Download page content: https://cocodataset.org/dataset/download.htm ; terms page content: https://cocodataset.org/dataset/termsofuse.htm (both fetched 2026-12-22).
- The official download page does not link the JSON files individually. It links "2017 Train/Val annotations [241MB]": http://images.cocodataset.org/annotations/annotations_trainval2017.zip . That zip was downloaded whole (252,907,541 bytes, matching the server's Content-Length) on **2026-12-22, 03:36 IST**, and only the four needed JSON files were extracted. Stored in `data/raw/coco/annotations/` (git-ignored); the zip is kept.
- `info` in all four files: "COCO 2017 Dataset", version 1.0, contributor "COCO Consortium", date_created 2017/09/01.
- Candidate images are downloaded one by one from each image's `coco_url` (host images.cocodataset.org); see `data/manifests/coco_candidates.csv` (git-ignored) for ids, license ids, Flickr URLs and SHA256.

| File | Bytes | SHA256 |
|---|---|---|
| `annotations_trainval2017.zip` | 252,907,541 | `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268` |
| `captions_train2017.json` | 91,865,115 | `4b62086319480e0739ef390d04084515defb9c213ff13605a036061e33314317` |
| `captions_val2017.json` | 3,872,473 | `afe3b30e403dd7f228e2373023abbd60042a6e10ec6874d3652df034d289ebb9` |
| `person_keypoints_train2017.json` | 238,884,731 | `7fc1549d934547c470384d8a207c38707ca33fc016d00e33b795e408603af83e` |
| `person_keypoints_val2017.json` | 10,020,657 | `788e2dae83c86bd547be7fab269d6399df5671063d29a61360cdb2cc370d2b14` |

### Terms of use (quoted exactly from the official terms page)

Annotations & Website:

> The annotations in this dataset along with this website belong to the COCO Consortium and are licensed under a Creative Commons Attribution 4.0 License.

("Creative Commons Attribution 4.0 License" links to https://creativecommons.org/licenses/by/4.0/legalcode .)

Images:

> The COCO Consortium does not own the copyright of the images. Use of the images must abide by the Flickr Terms of Use. The users of the images accept full responsibility for the use of the dataset, including but not limited to the use of any copies of copyrighted images that they may create from the dataset.

("Flickr Terms of Use" links to https://www.flickr.com/creativecommons/ .)

Attribution: the terms page has no separate attribution or citation sentence. Attribution follows from CC BY 4.0 for the annotations, and from each image's own license (table below) for the images.

### Per-image license ids (from the `licenses` list, identical in all four annotation files)

| id | name | url |
|---|---|---|
| 1 | Attribution-NonCommercial-ShareAlike License | http://creativecommons.org/licenses/by-nc-sa/2.0/ |
| 2 | Attribution-NonCommercial License | http://creativecommons.org/licenses/by-nc/2.0/ |
| 3 | Attribution-NonCommercial-NoDerivs License | http://creativecommons.org/licenses/by-nc-nd/2.0/ |
| 4 | Attribution License | http://creativecommons.org/licenses/by/2.0/ |
| 5 | Attribution-ShareAlike License | http://creativecommons.org/licenses/by-sa/2.0/ |
| 6 | Attribution-NoDerivs License | http://creativecommons.org/licenses/by-nd/2.0/ |
| 7 | No known copyright restrictions | http://flickr.com/commons/usage/ |
| 8 | United States Government Work | http://www.usa.gov/copyright.shtml |

Ids 1-6 are Creative Commons 2.0 licenses; ids 1, 2 and 3 are NonCommercial. No license id is dropped yet (owner decision pending).

## Own recordings (pipeline kept; no longer the primary dataset, see D5)

Planned as the primary dataset in D2; superseded by MS COCO 2017 in D5. The pipeline below is kept.

- Location: `data/raw/own_clips/` (git-ignored), named `<label>_<person>_<location>_<nn>.<ext>`, label in `standing`, `walking`, `demo`. Person and location must not contain `_`.
- Manifest: `data/manifests/clips.csv` (`scripts/scaffold_clips_manifest.py`): file name, label, person, location, duration, fps, size, SHA256, role. `demo` clips have role `demo` and are never used for frames.
- Frames: `scripts/extract_frames.py` writes `data/processed/frames/<split>/<label>/` and `data/manifests/manifest.csv`, using `configs/data.yaml`.

## CAVIAR, INRIA lobby set 1 (downloaded for review; not used for training yet)

- Page: https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/ (accessed and downloaded 2026-12-22, about 03:20 IST)
- Downloaded: the MPEG video and ground-truth XML of 11 clips, using the links on that page (relative links such as `Walk1/Walk1.mpg`, `Walk1/wk1gt.xml`). No JPEG archives. All 11 requested clips had both links. Total 143,563,167 bytes; every file's size matched the server's Content-Length.
- Stored in `data/raw/caviar/<clip>/` (git-ignored). Videos: MPEG-2, 384x288, 25 fps; all 11 open with OpenCV.

### License (quoted exactly from the page)

> Usability is Creative Commons BY-SA:

The sentence is followed by a badge image (`by-sa.png`) with no link. **No license version is named** on the page (no "2.0", "3.0", "4.0" or link to a specific license text).

The same paragraph says:

> All data is publicly available and on this page they can be downloaded in MPEG2 format or split into JPEGs.

### Required acknowledgement (quoted exactly from the page)

> If you publish results using the data, please acknowledge the data as coming from the EC Funded CAVIAR project/IST 2001 37540, found at URL: http://homepages.inf.ed.ac.uk/rbf/CAVIAR/ .

### Files (SHA256)

| File | Bytes | SHA256 |
|---|---|---|
| `Browse1/Browse1.mpg` | 12,405,350 | `fafff382d83c7f091dc47396dee82159fb88c0d951b649b6f17afc2b0a914380` |
| `Browse1/br1gt.xml` | 1,593,009 | `4970dc26d3302f12d673c6df33d0dc92760016175f8bb4294fc219b0fe62f753` |
| `Browse2/Browse2.mpg` | 10,005,185 | `c1decc9a72a48133674227cf64ad79adbde5dbd9239c45f1e868056ada9a0851` |
| `Browse2/br2gt.xml` | 689,282 | `c5755b19aef64f35a08b79f6effb83c1bdcadf446f4a82344296cb201c7d9939` |
| `Browse3/Browse3.mpg` | 10,503,996 | `0ed6cf6287f4b1fc96174f62d0d42340f597538334e8fd08ddc9fbb0840391ba` |
| `Browse3/br3gt.xml` | 740,579 | `1a5b603dc2d5342a3451cf6d5bbb0a843f985dd75d0965b933d85c09086c9580` |
| `Browse4/Browse4.mpg` | 13,152,710 | `7ce2cd82e77ab7e2c572802dbcae57b8be20eff55c2f3de47770185246f37c12` |
| `Browse4/br4gt.xml` | 704,394 | `f5ea497e9a58faf96362a414085c902a907b1ebef9e81174a76b44f7c57da6ea` |
| `Browse_WhileWaiting1/Browse_WhileWaiting1.mpg` | 9,033,442 | `7193e2abde457ab12d3ebb56e22f330b0d138116f20194ba0fa7d1929812d1fc` |
| `Browse_WhileWaiting1/bww1gt.xml` | 950,155 | `63e0be4b155714de18ee2f8866ce4e4df6d72102c41002dc054a3c2cb4b1176d` |
| `Browse_WhileWaiting2/Browse_WhileWaiting2.mpg` | 21,395,638 | `975324fe121725a0cf74e47acf111ec6d403e46107d5d2742df126a1f3567bd8` |
| `Browse_WhileWaiting2/bww2gt.xml` | 910,623 | `13d80d8cba1f2ede1d3ab5f5803bde078d1ee03d1c2831f348d4b85d52082fd8` |
| `Meet_WalkTogether1/Meet_WalkTogether1.mpg` | 8,106,894 | `95969a486f39ffd7a9a0365db070aba89062ae78c021ef1afc7cabff5e9a6452` |
| `Meet_WalkTogether1/mwt1gt.xml` | 827,799 | `cb8cdb35b04c590503e25a5ef3b9fb96eedb90a9e3af3208caa3cbc35ae63092` |
| `Meet_WalkTogether2/Meet_WalkTogether2.mpg` | 9,462,698 | `e7ac8ccbc4f268b4da68f6a698f5077a3f74a8f69e9f245f7e3b46443f280a91` |
| `Meet_WalkTogether2/mwt2gt.xml` | 2,555,894 | `a1d6b0b1daaeb78d573a268ff344e8eb56d9707bfca0c47df489a5d9c7d1a57d` |
| `Walk1/Walk1.mpg` | 7,208,095 | `a5d6dc7d7def01c1bdaeea8ff620195c148b366e1a52589bf4e46f15b6daa0c2` |
| `Walk1/wk1gt.xml` | 1,490,491 | `dfcb8135fe46e7fbbcb7616d93f4f16aee040570185227ecd8c81aaa87de06cd` |
| `Walk2/Walk2.mpg` | 12,312,343 | `b0096abea4a99c67b78d46e37fc5abae7f510b81ff3712911c3295656d3aa8b8` |
| `Walk2/wk2gt.xml` | 2,791,801 | `56392c137a48482d25a4bbe144aa8297547367b03c5afc0bedc73c9d1bbe9326` |
| `Walk3/Walk3.mpg` | 15,889,216 | `ff308985f127652527f67675516ca362fd21531c4a24e3fe055fec3fcb78c407` |
| `Walk3/wk3gt.xml` | 833,573 | `1f7baa1101e0e084d37d4b02457b1a4951647bad423cb78ca74e38b1fff90f9b` |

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
