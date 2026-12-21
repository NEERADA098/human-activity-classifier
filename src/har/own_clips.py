"""Own recorded clips: filename parsing, video probing and the clips manifest.

Filename pattern: <label>_<person>_<location>_<nn>.<ext>, e.g. walking_anna_kitchen_03.mov
label is standing, walking or demo. person and location are letters, digits or '-' (no '_').
"""
from __future__ import annotations

import csv
import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import cv2

LABELS = ("standing", "walking")
DEMO = "demo"
VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".avi"}
CLIPS_COLUMNS = ["clip_file", "label", "person", "location", "duration_s", "fps", "width", "height", "sha256", "role"]
NAME_PATTERN = re.compile(r"(standing|walking|demo)_([A-Za-z0-9-]+)_([A-Za-z0-9-]+)_(\d+)")

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class OwnClipName:
    filename: str
    label: str
    person: str
    location: str
    index: int


def parse_own_clip_name(filename: str) -> OwnClipName:
    """Parse '<label>_<person>_<location>_<nn>.<ext>'; raises ValueError if the name does not match."""
    path = Path(filename)
    if path.suffix.lower() not in VIDEO_EXTS:
        raise ValueError(f"{filename!r}: extension must be one of {sorted(VIDEO_EXTS)}")
    m = NAME_PATTERN.fullmatch(path.stem)
    if not m:
        raise ValueError(f"{filename!r}: expected <label>_<person>_<location>_<nn>, label in "
                         f"{LABELS + (DEMO,)}, person/location without '_'")
    label, person, location, index = m.groups()
    return OwnClipName(path.name, label, person, location, int(index))


def fourcc_to_str(value: float) -> str:
    code = int(value)
    return "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ")


def probe_clip(path: Path) -> dict[str, object]:
    """Open a clip and read one frame. Size is taken from the decoded frame (after any rotation OpenCV applies)."""
    cap = cv2.VideoCapture(str(path))
    try:
        opened = cap.isOpened()
        ok, frame = cap.read() if opened else (False, None)
        fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
        decodes = bool(ok and frame is not None)
        return {
            "opens": decodes,
            "codec": fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)) if opened else "unknown",
            "backend": cap.getBackendName() if opened else "none",
            "width": frame.shape[1] if decodes else 0,
            "height": frame.shape[0] if decodes else 0,
            "fps": round(fps, 3),
            "frame_count": frames,
            "duration_s": round(frames / fps, 3) if fps > 0 else 0.0,
        }
    finally:
        cap.release()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def scaffold_clips_manifest(clips_dir: Path, out_csv: Path) -> list[dict[str, object]]:
    """Scan clips_dir, parse names, probe each clip and write out_csv.

    Raises SystemExit (and writes nothing) if any file is misnamed, fails to decode, or duplicates another file.
    """
    files = sorted(p for p in clips_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    log.info("scanning %s: %d files", clips_dir, len(files))
    if not files:
        raise SystemExit(f"no clips in {clips_dir}; {out_csv} not written")
    rows: list[dict[str, object]] = []
    problems: list[str] = []
    seen_sha: dict[str, str] = {}
    for p in files:
        try:
            name = parse_own_clip_name(p.name)
        except ValueError as exc:
            problems.append(f"bad name: {exc}")
            continue
        info = probe_clip(p)
        log.info("%-40s codec=%-5s %4dx%-4d fps=%6.2f duration=%7.2fs backend=%s %s", p.name, info["codec"],
                 info["width"], info["height"], info["fps"], info["duration_s"], info["backend"],
                 "OK" if info["opens"] else "DOES NOT DECODE")
        if not info["opens"]:
            problems.append(f"does not decode with OpenCV: {p.name} (codec {info['codec']})")
            continue
        digest = sha256_file(p)
        if digest in seen_sha:
            problems.append(f"identical content: {p.name} and {seen_sha[digest]}")
            continue
        seen_sha[digest] = p.name
        rows.append({
            "clip_file": p.name, "label": name.label, "person": name.person, "location": name.location,
            "duration_s": info["duration_s"], "fps": info["fps"], "width": info["width"], "height": info["height"],
            "sha256": digest, "role": "demo" if name.label == DEMO else "dataset",
        })
    if problems:
        for msg in problems:
            log.error(msg)
        raise SystemExit(f"{len(problems)} problem(s); {out_csv} not written. Fix them and rerun.")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CLIPS_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s: %d clips", out_csv, len(rows))
    return rows


def read_clips_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))
