"""Shared test helpers: make src/ importable and write tiny synthetic videos."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def make_video(path: Path, seconds: float, fps: float = 10.0, size: tuple[int, int] = (160, 120),
               seed: int = 0) -> Path:
    """Write a synthetic MJPG video: a blocky random pattern (different per seed) that shifts every frame."""
    w, h = size
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened(), f"cannot write {path}"
    for i in range(round(seconds * fps)):
        writer.write(np.roll(base, i, axis=1))
    writer.release()
    return path


def load_script(name: str) -> ModuleType:
    """Import scripts/<name>.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses with postponed annotations look the module up here
    spec.loader.exec_module(module)
    return module
