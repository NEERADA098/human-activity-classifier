"""Download candidate COCO images (from their coco_url) chosen by select_coco_candidates.py.

Per class: up to --val-per-class images from val2017 (future test), the rest from train2017, at most --per-class
in total, sampled with --seed. Sizes are checked with HEAD requests first; if the total exceeds --max-mb,
train2017 images are dropped (evenly across classes) until it fits. Each image is verified to decode with
OpenCV at the size listed in the annotations.

--append skips images already listed in --out and adds the new rows to it instead of overwriting.

Usage (from repo root):
    .venv/bin/python scripts/fetch_coco_candidates.py
    .venv/bin/python scripts/fetch_coco_candidates.py --candidates data/manifests/coco_walking_expansion.csv \
        --append --per-class 120 --val-per-class 0 --max-mb 30
Outputs (git-ignored): data/raw/coco/<class>/<file_name>, data/manifests/coco_candidates.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import random
import shutil
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "coco"
COLUMNS = ["coco_id", "class", "source_split", "license_id", "flickr_url", "sha256", "captions"]
USER_AGENT = "python-urllib (har-coco-candidates)"
log = logging.getLogger("fetch_coco")


def request(url: str, method: str = "GET", retries: int = 4) -> tuple[bytes, int]:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return (r.read() if method == "GET" else b""), int(r.headers.get("Content-Length", "0"))
        except Exception as exc:  # network errors: retry with backoff
            if attempt == retries:
                raise
            log.warning("%s %s failed (%s); retry %d", method, url, exc, attempt)
            time.sleep(2 * attempt)
    raise AssertionError("unreachable")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, default=ROOT / "data" / "manifests" / "coco_all_candidates.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "manifests" / "coco_candidates.csv")
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--val-per-class", type=int, default=40)
    ap.add_argument("--max-mb", type=float, default=120.0)
    ap.add_argument("--min-free-gib", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--append", action="store_true", help="skip ids already in --out and append new rows to it")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with args.candidates.open(newline="") as f:
        cands = list(csv.DictReader(f))
    existing: list[dict[str, str]] = []
    if args.append and args.out.exists():
        with args.out.open(newline="") as f:
            existing = list(csv.DictReader(f))
        have = {r["coco_id"] for r in existing}
        before = len(cands)
        cands = [c for c in cands if c["coco_id"] not in have]
        log.info("append: %d rows already in %s; %d of %d candidates are new", len(existing), args.out.name,
                 len(cands), before)
    rng = random.Random(args.seed)
    chosen_val: list[dict[str, str]] = []
    train_queue: dict[str, list[dict[str, str]]] = {}
    for cls in sorted({c["class"] for c in cands}):
        val = sorted((c for c in cands if c["class"] == cls and c["source_split"] == "val2017"),
                     key=lambda c: int(c["coco_id"]))
        train = sorted((c for c in cands if c["class"] == cls and c["source_split"] == "train2017"),
                       key=lambda c: int(c["coco_id"]))
        v = rng.sample(val, min(len(val), args.val_per_class))
        t = rng.sample(train, min(len(train), args.per_class - len(v)))
        chosen_val.extend(v)
        train_queue[cls] = t
        log.info("%s: val2017 %d of %d available (target %d), train2017 %d of %d available", cls, len(v), len(val),
                 args.val_per_class, len(t), len(train))

    chosen = chosen_val + [c for t in train_queue.values() for c in t]
    with ThreadPoolExecutor(args.workers) as pool:
        sizes = dict(zip((c["coco_id"] for c in chosen), pool.map(lambda c: request(c["coco_url"], "HEAD")[1], chosen)))
    total = sum(sizes.values())
    log.info("HEAD: %d images, %.1f MB", len(chosen), total / 1e6)
    while total > args.max_mb * 1e6:  # drop train images from the larger class first
        cls = max(train_queue, key=lambda k: sum(c["class"] == k for c in chosen))
        drop = train_queue[cls].pop()
        chosen.remove(drop)
        total -= sizes[drop["coco_id"]]
    log.info("after cap: %d images, %.1f MB", len(chosen), total / 1e6)
    if shutil.disk_usage(ROOT).free / 2**30 - total / 2**30 < args.min_free_gib:
        raise SystemExit("not enough free disk space; stopping")

    def work(c: dict[str, str]) -> dict[str, object]:
        data, _ = request(c["coco_url"])
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (int(c["height"]), int(c["width"])):
            raise RuntimeError(f"{c['coco_id']}: does not decode at {c['width']}x{c['height']}")
        out = RAW / c["class"] / c["file_name"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return {"coco_id": c["coco_id"], "class": c["class"], "source_split": c["source_split"],
                "license_id": c["license_id"], "flickr_url": c["flickr_url"],
                "sha256": hashlib.sha256(data).hexdigest(), "captions": c["captions"]}

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(work, chosen))
    rows.sort(key=lambda r: (str(r["class"]), str(r["source_split"]), int(str(r["coco_id"]))))
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(existing + rows)  # existing rows first, unchanged order
    log.info("downloaded %d images (%.1f MB), all decode at the annotated size", len(rows),
             sum((RAW / c["class"] / c["file_name"]).stat().st_size for c in chosen) / 1e6)
    log.info("per class and source split: %s", dict(Counter((str(r["class"]), str(r["source_split"])) for r in rows)))
    log.info("per class and license id: %s",
             {cls: dict(sorted(Counter(int(str(r["license_id"])) for r in rows if r["class"] == cls).items()))
              for cls in sorted(train_queue)})
    log.info("wrote %s (%d existing + %d new rows)", args.out.resolve().relative_to(ROOT), len(existing), len(rows))


if __name__ == "__main__":
    main()
