"""Fetch selected HMDB51 classes from the Hugging Face mirror without downloading the whole zip.

How it works: a zip file keeps a table of contents (the "central directory") at its end.
We read that with HTTP range requests, then fetch only the bytes of the clips we want,
decompress them, check CRC32 and size, and verify each clip opens with OpenCV.

Usage (from the repo root):
    .venv/bin/python scripts/fetch_hmdb51_subset.py --classes stand walk

Outputs:
    data/raw/hmdb51/<class>/<clip>.avi   (ignored by Git; never redistribute)
    data/manifests/raw_files.csv         (names, sizes, checksums, video properties)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import shutil
import struct
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2

REPO = "MichiganNLP/hmdb"
REVISION = "16eb4625d3bf20255526e1327ee9e2ea32d66c82"
FILENAME = "hmdb51_org.zip"
EXPECTED_SIZE = 4_246_812_958
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILENAME}"
USER_AGENT = "python-urllib (har-subset-fetch)"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "hmdb51"
MANIFEST = ROOT / "data" / "manifests" / "raw_files.csv"

log = logging.getLogger("fetch_hmdb51")


@dataclass
class Member:
    name: str
    method: int
    flags: int
    crc32: int
    compressed: int
    uncompressed: int
    header_offset: int


def get_range(url: str, start: int, end: int, retries: int = 4) -> tuple[bytes, int]:
    """Return bytes [start, end] (inclusive) and the total file size."""
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise RuntimeError(f"server ignored Range header (HTTP {r.status})")
                total = int(r.headers["Content-Range"].split("/")[1])
                data = r.read()
            if len(data) != end - start + 1:
                raise RuntimeError(f"short read: {len(data)} of {end - start + 1}")
            return data, total
        except Exception as exc:  # network errors: retry with backoff
            if attempt == retries:
                raise
            log.warning("range %d-%d failed (%s); retry %d", start, end, exc, attempt)
            time.sleep(2 * attempt)
    raise AssertionError("unreachable")


def read_central_directory(url: str) -> list[Member]:
    _, total = get_range(url, 0, 0)
    if total != EXPECTED_SIZE:
        raise SystemExit(f"zip size {total} != expected {EXPECTED_SIZE}; mirror changed, stopping")
    tail_len = 65536 + 22 + 20 + 56
    tail, _ = get_range(url, total - tail_len, total - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise SystemExit("end-of-central-directory record not found")
    _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[eocd:eocd + 22])
    if 0xFFFFFFFF in (cd_size, cd_off) or n_total == 0xFFFF:
        loc = tail.rfind(b"PK\x06\x07", 0, eocd)
        _, _, z64_off, _ = struct.unpack("<IIQI", tail[loc:loc + 20])
        rec, _ = get_range(url, z64_off, z64_off + 55)
        *_, n_total, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", rec[:56])
    cd, _ = get_range(url, cd_off, cd_off + cd_size - 1)

    members: list[Member] = []
    p = 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (_, _, _, flags, method, _, _, crc, csize, usize, nlen, xlen, clen, _, _, _, lho) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8" if flags & 0x800 else "cp437")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        q = 0
        while q + 4 <= len(extra):  # ZIP64 extended sizes/offsets
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:  # values appear only for fields set to 0xFFFFFFFF, in this order
                vals = extra[q + 4:q + 4 + hlen]
                k = 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k:k + 8])[0]
                    k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k:k + 8])[0]
                    k += 8
                if lho == 0xFFFFFFFF:
                    lho = struct.unpack("<Q", vals[k:k + 8])[0]
            q += 4 + hlen
        members.append(Member(name, method, flags, crc, csize, usize, lho))
        p += 46 + nlen + xlen + clen
    if len(members) != n_total:
        raise SystemExit(f"parsed {len(members)} entries, directory says {n_total}")
    return members


def fetch_member(url: str, m: Member) -> bytes:
    if m.flags & 0x1:
        raise RuntimeError(f"{m.name} is encrypted")
    # Local header is 30 bytes + name + extra; its extra field can differ from the central one.
    head, _ = get_range(url, m.header_offset, m.header_offset + 29)
    sig, *_rest = struct.unpack("<IHHHHHIIIHH", head)
    if sig != 0x04034B50:
        raise RuntimeError(f"bad local header for {m.name}")
    nlen, xlen = struct.unpack("<HH", head[26:30])
    start = m.header_offset + 30 + nlen + xlen
    comp, _ = get_range(url, start, start + m.compressed - 1)
    if m.method == 8:
        data = zlib.decompress(comp, -15)
    elif m.method == 0:
        data = comp
    else:
        raise RuntimeError(f"unsupported compression method {m.method} for {m.name}")
    if len(data) != m.uncompressed or (zlib.crc32(data) & 0xFFFFFFFF) != m.crc32:
        raise RuntimeError(f"size/CRC32 mismatch for {m.name}")
    return data


def probe_video(path: Path) -> dict[str, object]:
    cap = cv2.VideoCapture(str(path))
    try:
        opened = cap.isOpened()
        ok, frame = cap.read() if opened else (False, None)
        return {
            "opens_with_opencv": bool(opened and ok and frame is not None),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 3),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", nargs="+", default=["stand", "walk"])
    ap.add_argument("--max-bytes", type=int, default=500_000_000, help="refuse if the subset is larger")
    ap.add_argument("--min-free-gib", type=float, default=3.0, help="refuse if free space would drop below")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    members = read_central_directory(URL)
    log.info("central directory: %d entries", len(members))
    # The zip holds each class twice (<c>/x.avi and <c>/<c>/x.avi), byte-identical.
    # Take only the outer copy: exactly "<class>/<file>.avi".
    wanted = [m for m in members
              if m.name.count("/") == 1 and m.name.split("/")[0] in args.classes and m.name.endswith(".avi")]
    total = sum(m.compressed for m in wanted)
    log.info("selected %d clips, %d compressed bytes", len(wanted), total)
    if not wanted:
        raise SystemExit("no members selected")
    if total > args.max_bytes:
        raise SystemExit(f"subset is {total} bytes > cap {args.max_bytes}; stopping")
    free = shutil.disk_usage(ROOT).free
    if (free - 2 * total) / 2**30 < args.min_free_gib:
        raise SystemExit(f"free space {free / 2**30:.2f} GiB too low for {total} bytes; stopping")

    def work(m: Member) -> dict[str, object]:
        cls, fname = m.name.split("/")
        out = RAW_DIR / cls / fname
        out.parent.mkdir(parents=True, exist_ok=True)
        data = fetch_member(URL, m)
        tmp = out.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(out)
        row: dict[str, object] = {
            "class": cls,
            "filename": fname,
            "path": out.relative_to(ROOT).as_posix(),
            "zip_member": m.name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "crc32": f"{m.crc32:08x}",
        }
        row.update(probe_video(out))
        return row

    rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, m) for m in wanted]
        for i, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if i % 50 == 0 or i == len(futures):
                log.info("fetched %d/%d", i, len(futures))

    rows.sort(key=lambda r: (str(r["class"]), str(r["filename"])))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s (%d rows); source %s", MANIFEST.relative_to(ROOT), len(rows), URL)
    bad = [r["filename"] for r in rows if not r["opens_with_opencv"]]
    log.info("clips that failed to open with OpenCV: %d %s", len(bad), bad[:10])


if __name__ == "__main__":
    main()
