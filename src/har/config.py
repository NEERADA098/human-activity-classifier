"""Load and validate configs/data.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DataConfig:
    test_locations: tuple[str, ...]
    test_persons: tuple[str, ...]
    frame_spacing_s: float
    max_frames_per_clip: int
    max_long_side: int
    val_fraction: float
    seed: int


def load_data_config(path: Path) -> DataConfig:
    raw = yaml.safe_load(path.read_text()) or {}
    expected = set(DataConfig.__dataclass_fields__)
    if set(raw) != expected:
        raise ValueError(f"{path}: keys must be exactly {sorted(expected)}; got {sorted(raw)}")
    cfg = DataConfig(
        test_locations=tuple(str(x) for x in raw["test_locations"] or []),
        test_persons=tuple(str(x) for x in raw["test_persons"] or []),
        frame_spacing_s=float(raw["frame_spacing_s"]),
        max_frames_per_clip=int(raw["max_frames_per_clip"]),
        max_long_side=int(raw["max_long_side"]),
        val_fraction=float(raw["val_fraction"]),
        seed=int(raw["seed"]),
    )
    if cfg.frame_spacing_s <= 0 or cfg.max_frames_per_clip < 1 or cfg.max_long_side < 32:
        raise ValueError(f"{path}: frame_spacing_s > 0, max_frames_per_clip >= 1, max_long_side >= 32 required")
    if not 0 < cfg.val_fraction < 1:
        raise ValueError(f"{path}: val_fraction must be between 0 and 1")
    return cfg
