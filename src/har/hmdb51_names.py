"""Parse HMDB51 clip filenames into their meta-label tags.

Filename pattern (observed): <source>_<action>_<body>_<camera>_<people>_<view>_<quality>_<index>.avi
The source prefix may itself contain underscores, so we parse from the right.

Tag meanings, from the old official HMDB page (archived by the Wayback Machine, 2025-08-23):
    visible body parts: head(h), upper body(u), full body (f), lower body(l)
    camera motion:      motion (cm), static (nm)
    camera viewpoint:   Front (fr), back (ba), left(le), right(ri)
    number of people:   Single (np1), two (np2), three (np3)
    video quality:      good (goo), medium (med), ok (bad)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

BODY = {"h", "u", "f", "l"}
CAMERA = {"cm", "nm"}
PEOPLE = {"np1", "np2", "np3"}  # documented values; files also contain np4, np5, np6, np10 (undocumented)
PEOPLE_PATTERN = re.compile(r"np\d+")
VIEW = {"fr", "ba", "le", "ri"}
QUALITY = {"goo", "med", "bad"}


@dataclass(frozen=True)
class ClipName:
    filename: str
    source: str
    action: str
    body: str
    camera: str
    people: str
    view: str
    quality: str
    index: int


def parse_clip_name(filename: str, action: str) -> ClipName:
    """Parse one filename. `action` is the class folder name (e.g. "stand"); raises ValueError if malformed."""
    stem = filename[:-4] if filename.lower().endswith(".avi") else filename
    marker = f"_{action}_"
    cut = stem.rfind(marker)
    if cut <= 0:
        raise ValueError(f"action '{action}' not found in {filename!r}")
    source = stem[:cut]
    tags = stem[cut + len(marker):].split("_")
    if len(tags) != 6:
        raise ValueError(f"expected 6 tags after action in {filename!r}, got {tags}")
    body, camera, people, view, quality, index = tags
    if not PEOPLE_PATTERN.fullmatch(people):
        raise ValueError(f"unknown people tag {people!r} in {filename!r}")
    for value, allowed, name in ((body, BODY, "body"), (camera, CAMERA, "camera"),
                                 (view, VIEW, "view"), (quality, QUALITY, "quality")):
        if value not in allowed:
            raise ValueError(f"unknown {name} tag {value!r} in {filename!r}")
    return ClipName(filename, source, action, body, camera, people, view, quality, int(index))
