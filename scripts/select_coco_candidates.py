"""Select COCO 2017 STANDING / WALKING candidate images from person keypoints and captions. Downloads nothing.

Image rule: exactly one non-crowd person annotation; both ankle keypoints visible (v=2);
person box height >= 35% of image height and box area >= 8% of image area.
Caption rule (case-insensitive, captions split into words):
  positive words match whole words only (e.g. "stand", "stands", "standing");
  exclusion words match any word that starts with them ("sit" also excludes "sitting", "ski" excludes "skiing").
  STANDING: >= 2 captions with a standing word, no caption with a STANDING exclusion.
  WALKING:  >= 2 captions with a walking word, no caption with a WALKING exclusion.
Images that qualify for both classes are dropped and reported.
--min-positive, --extra-exclude, --classes and --splits change the rule for expansion runs.

Usage (from repo root):
    .venv/bin/python scripts/select_coco_candidates.py
    .venv/bin/python scripts/select_coco_candidates.py --classes walking --splits train2017 --min-positive 1 \
        --extra-exclude umbrella --out data/manifests/coco_walking_expansion.csv
Output (git-ignored): data/manifests/coco_all_candidates.csv (every candidate, input to fetch_coco_candidates.py)
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "raw" / "coco" / "annotations"
SPLITS = ("train2017", "val2017")

POSITIVE = {
    "standing": {"stand", "stands", "standing"},
    "walking": {"walk", "walks", "walking", "walked"},
}
EXCLUDE = {
    "standing": ["sit", "sits", "riding", "rides", "playing", "racket", "swinging", "throwing", "jumping", "ski",
                 "skate", "surf", "snowboard", "bike", "motorcycle", "horse", "running", "walking", "sleeping",
                 "laying", "lying", "kneeling", "dancing"],
    "walking": ["running", "riding", "sitting", "ski", "skate", "surf", "snowboard", "bike", "motorcycle", "horse",
                "jumping", "dancing", "standing"],
}
MIN_HEIGHT_FRAC = 0.35
MIN_AREA_FRAC = 0.08
COLUMNS = ["coco_id", "class", "source_split", "license_id", "file_name", "coco_url", "flickr_url", "width", "height",
           "bbox", "captions"]
log = logging.getLogger("select_coco")


def words(caption: str) -> list[str]:
    return re.findall(r"[a-z]+", caption.lower())


def has_excluded(caption_words: list[str], terms: list[str], prefix: bool) -> bool:
    if prefix:
        return any(w.startswith(t) for w in caption_words for t in terms)
    return any(w in terms for w in caption_words)


def classify(captions: list[str], prefix: bool = True, min_positive: int = 2,
             extra_exclude: list[str] | None = None) -> set[str]:
    tokenized = [words(c) for c in captions]
    out = set()
    for cls, pos in POSITIVE.items():
        n_pos = sum(any(w in pos for w in ws) for ws in tokenized)
        excluded = EXCLUDE[cls] + (extra_exclude or [])
        if n_pos >= min_positive and not any(has_excluded(ws, excluded, prefix) for ws in tokenized):
            out.add(cls)
    return out


def single_person_images(split: str) -> tuple[dict[int, dict], dict[int, dict], Counter[str]]:
    """Return (images by id, the one person annotation by image id, filter step counts)."""
    d = json.loads((ANN / f"person_keypoints_{split}.json").read_text())
    names = d["categories"][0]["keypoints"]
    la, ra = names.index("left_ankle"), names.index("right_ankle")
    images = {im["id"]: im for im in d["images"]}
    persons: dict[int, list[dict]] = defaultdict(list)
    for a in d["annotations"]:
        if not a["iscrowd"]:
            persons[a["image_id"]].append(a)
    steps: Counter[str] = Counter(images=len(images), with_person=len(persons))
    kept: dict[int, dict] = {}
    for img_id, anns in persons.items():
        if len(anns) != 1:
            continue
        steps["one_person"] += 1
        a, im = anns[0], images[img_id]
        kp = a["keypoints"]
        if not (kp[3 * la + 2] == 2 and kp[3 * ra + 2] == 2):
            continue
        steps["both_ankles_visible"] += 1
        _, _, w, h = a["bbox"]
        if h < MIN_HEIGHT_FRAC * im["height"] or w * h < MIN_AREA_FRAC * im["width"] * im["height"]:
            continue
        steps["box_size_ok"] += 1
        kept[img_id] = a
    return images, kept, steps


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "manifests" / "coco_all_candidates.csv")
    ap.add_argument("--classes", nargs="+", default=list(POSITIVE), choices=list(POSITIVE))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--min-positive", type=int, default=2, help="captions that must contain a positive word")
    ap.add_argument("--extra-exclude", nargs="*", default=[], help="extra exclusion words for every class")
    args = ap.parse_args(argv)
    log.info("rule: classes=%s splits=%s min_positive=%d extra_exclude=%s", args.classes, args.splits,
             args.min_positive, args.extra_exclude)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows: list[dict[str, object]] = []
    for split in args.splits:
        images, kept, steps = single_person_images(split)
        caps: dict[int, list[str]] = defaultdict(list)
        for c in json.loads((ANN / f"captions_{split}.json").read_text())["annotations"]:
            caps[c["image_id"]].append(c["caption"].strip())
        log.info("%s filter steps: %s", split, dict(steps))
        per_class: Counter[str] = Counter()
        literal: Counter[str] = Counter()
        both = 0
        for img_id, ann in sorted(kept.items()):
            classes = classify(caps[img_id], True, args.min_positive, args.extra_exclude)
            literal.update(classify(caps[img_id], False, args.min_positive, args.extra_exclude))
            if len(classes) > 1:
                both += 1
                continue
            for cls in classes & set(args.classes):
                per_class[cls] += 1
                im = images[img_id]
                rows.append({"coco_id": img_id, "class": cls, "source_split": split, "license_id": im["license"],
                             "file_name": im["file_name"], "coco_url": im["coco_url"], "flickr_url": im["flickr_url"],
                             "width": im["width"], "height": im["height"],
                             "bbox": " ".join(f"{v:.1f}" for v in ann["bbox"]),
                             "captions": " | ".join(caps[img_id])})
        log.info("%s candidates: %s; in both classes (dropped): %d; captions per image: %s", split,
                 dict(per_class), both, dict(Counter(len(caps[i]) for i in kept)))
        log.info("%s for comparison, whole-word exclusions instead of prefix: %s", split, dict(literal))

    log.info("\n== Candidates per class and source split")
    for cls in args.classes:
        log.info("%-9s %s", cls, {s: sum(r["class"] == cls and r["source_split"] == s for r in rows) for s in args.splits})
    log.info("\n== Candidates per class and license id (all splits)")
    for cls in args.classes:
        lic = Counter(int(r["license_id"]) for r in rows if r["class"] == cls)  # type: ignore[call-overload]
        log.info("%-9s %s", cls, dict(sorted(lic.items())))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s (%d rows)", args.out.resolve().relative_to(ROOT), len(rows))


if __name__ == "__main__":
    main()
