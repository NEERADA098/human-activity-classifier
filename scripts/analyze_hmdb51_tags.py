"""Analysis only: tabulate HMDB51 filename tags for the downloaded classes. Reads the manifest; changes no clips.

Usage (from repo root): .venv/bin/python scripts/analyze_hmdb51_tags.py
"""
from __future__ import annotations

import collections
import csv
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.hmdb51_names import ClipName, parse_clip_name  # noqa: E402

MANIFEST = ROOT / "data" / "manifests" / "raw_files.csv"
log = logging.getLogger("analyze")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = list(csv.DictReader(MANIFEST.open()))
    parsed: dict[str, list[ClipName]] = collections.defaultdict(list)
    failures: list[str] = []
    for r in rows:
        try:
            parsed[r["class"]].append(parse_clip_name(r["filename"], r["class"]))
        except ValueError as exc:
            failures.append(str(exc))
    log.info("manifest rows: %d | parsed: %d | parse failures: %d", len(rows),
             sum(len(v) for v in parsed.values()), len(failures))
    for f in failures:
        log.info("  FAIL %s", f)

    log.info("\n== 1. Five real filenames per class (first 5 in sorted order)")
    for cls in sorted(parsed):
        for c in sorted(parsed[cls], key=lambda c: c.filename)[:5]:
            log.info("%s | source=%s action=%s body=%s camera=%s people=%s view=%s quality=%s index=%d",
                     c.filename, c.source, c.action, c.body, c.camera, c.people, c.view, c.quality, c.index)

    log.info("\n== 2. Tag counts per class")
    for cls in sorted(parsed):
        clips = parsed[cls]
        log.info("%s (%d clips, %d distinct source prefixes)", cls, len(clips), len({c.source for c in clips}))
        for field in ("body", "camera", "people", "view", "quality"):
            counts = collections.Counter(getattr(c, field) for c in clips)
            log.info("  %-8s %s", field, dict(sorted(counts.items())))
    sources = {cls: {c.source for c in v} for cls, v in parsed.items()}
    both = set.intersection(*sources.values()) if len(sources) > 1 else set()
    log.info("source prefixes in both classes: %d (union %d)", len(both), len(set.union(*sources.values())))
    clips_in_shared = {cls: sum(c.source in both for c in v) for cls, v in parsed.items()}
    log.info("clips whose source prefix is shared: %s", clips_in_shared)
    log.info("shared prefixes: %s", sorted(both))

    log.info("\n== 3. After filter: body == 'f' (full body) AND people == 'np1' (single)")
    for cls in sorted(parsed):
        kept = [c for c in parsed[cls] if c.body == "f" and c.people == "np1"]
        log.info("%s: %d clips, %d distinct sources", cls, len(kept), len({c.source for c in kept}))
        for cam in ("nm", "cm"):
            sub = [c for c in kept if c.camera == cam]
            log.info("  camera=%s: %d clips, %d distinct sources", cam, len(sub), len({c.source for c in sub}))
    kept_sources = {cls: {c.source for c in v if c.body == "f" and c.people == "np1"} for cls, v in parsed.items()}
    log.info("filtered: source prefixes in both classes: %d", len(set.intersection(*kept_sources.values())))


if __name__ == "__main__":
    main()
