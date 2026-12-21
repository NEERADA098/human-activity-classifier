"""Analysis only: inspect CAVIAR ground-truth XML files without assuming their schema. Changes nothing.

Reports every element path with its attributes, one full example object and group, the distinct values
of every text field and attribute, per-clip counts, and box-height percentiles.

Usage (from repo root): .venv/bin/python scripts/inspect_caviar_xml.py
"""
from __future__ import annotations

import argparse
import logging
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("inspect_caviar")


def is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def summarize(values: Counter[str]) -> str:
    if values and all(is_number(v) for v in values):
        nums = [float(v) for v in values.elements()]
        return f"numeric: {len(values)} distinct, min {min(nums):g}, max {max(nums):g}"
    return str(dict(values.most_common()))


def walk(el: ET.Element, path: str, paths: Counter[str], attrs: dict[str, set[str]],
         texts: dict[str, Counter[str]], attr_values: dict[str, Counter[str]]) -> None:
    p = f"{path}/{el.tag}"
    paths[p] += 1
    attrs[p].update(el.attrib)
    for k, v in el.attrib.items():
        attr_values[f"{p}@{k}"][v] += 1
    text = (el.text or "").strip()
    if text and len(el) == 0:
        texts[p][text] += 1
    for child in el:
        walk(child, p, paths, attrs, texts, attr_values)


def decoded_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "data" / "raw" / "caviar")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    xmls = sorted(args.dir.glob("*/*.xml"))
    paths: Counter[str] = Counter()
    attrs: dict[str, set[str]] = defaultdict(set)
    texts: dict[str, Counter[str]] = defaultdict(Counter)
    attr_values: dict[str, Counter[str]] = defaultdict(Counter)
    roots = {x: ET.parse(x).getroot() for x in xmls}
    for root in roots.values():
        walk(root, "", paths, attrs, texts, attr_values)

    log.info("== Element paths in %d files (count, attributes)", len(xmls))
    for p, n in paths.items():
        log.info("%8d  %s  attrs=%s", n, p, sorted(attrs[p]))

    first = next((o for r in roots.values() for o in r.iter("object")), None)
    if first is not None:
        log.info("\n== One full object (first in file order)\n%s", ET.tostring(first, encoding="unicode").strip())
    group = next((g for r in roots.values() for g in r.iter("group")), None)
    if group is not None:
        log.info("\n== One full group (first in file order)\n%s", ET.tostring(group, encoding="unicode").strip())

    log.info("\n== Distinct text values per element (all files)")
    for p, vals in texts.items():
        log.info("%s: %s", p, summarize(vals))
    log.info("\n== Distinct attribute values (all files)")
    for p, vals in attr_values.items():
        log.info("%s: %s", p, summarize(vals))

    hyp_per_obj = Counter(len(o.findall("hypothesislist/hypothesis")) for r in roots.values() for o in r.iter("object"))
    log.info("\nhypotheses per object (count of objects): %s", dict(hyp_per_obj))

    log.info("\n== Per clip")
    heights: list[int] = []
    heights_by_movement: dict[str, list[int]] = defaultdict(list)
    for x, root in roots.items():
        frames = root.findall("frame")
        numbers = [int(f.get("number", "-1")) for f in frames]
        mpgs = list(x.parent.glob("*.mpg"))
        n_dec = decoded_frames(mpgs[0]) if mpgs else -1
        ids: set[str] = set()
        movement: Counter[str] = Counter()
        situation: Counter[str] = Counter()
        n_boxes = 0
        for f in frames:
            for o in f.iter("object"):
                ids.add(o.get("id", "?"))
                box = o.find("box")
                if box is not None:
                    n_boxes += 1
                    h = int(float(box.get("h", "0")))
                    heights.append(h)
                mv = o.findtext("hypothesislist/hypothesis/movement", default="<missing>").strip()
                st = o.findtext("hypothesislist/hypothesis/situation", default="<missing>").strip()
                movement[mv] += 1
                situation[st] += 1
                if box is not None:
                    heights_by_movement[mv].append(h)
        log.info("%s (%s): xml frames=%d (numbers %d..%d), decoded video frames=%d, objects (distinct ids)=%d, "
                 "boxes=%d", x.parent.name, x.name, len(frames), min(numbers), max(numbers), n_dec, len(ids), n_boxes)
        log.info("    movement:  %s", dict(movement.most_common()))
        log.info("    situation: %s", dict(situation.most_common()))

    q = (0, 5, 25, 50, 75, 95, 100)
    log.info("\n== Box height (pixels), all boxes: n=%d, percentiles %s: %s", len(heights), q,
             [int(v) for v in np.percentile(heights, q)])
    edges = [0, 20, 40, 60, 80, 100, 120, 160, 200, 300]
    hist, _ = np.histogram(heights, bins=edges)
    log.info("histogram: %s", ", ".join(f"{a}-{b - 1}: {n}" for a, b, n in zip(edges, edges[1:], hist)))
    for mv, hs in sorted(heights_by_movement.items()):
        log.info("  movement=%-12s n=%5d percentiles %s", mv, len(hs), [int(v) for v in np.percentile(hs, q)])


if __name__ == "__main__":
    main()
