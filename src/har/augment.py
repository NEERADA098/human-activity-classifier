"""TRAIN-only augmentation, applied to the 224x224 PIL image after resize and before ToTensor/Normalize.

Reproducible: every call draws a seed from the augmenter's own torch.Generator and runs the transforms under that
seed in a forked RNG, so the global torch RNG is untouched. Same start seed -> same sequence; repeated calls differ.
For DataLoader workers pass worker_init_fn=seed_worker so each worker gets its own stream from the loader's seed.
"""
from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from har.preprocess import MEAN_RGB


def build_transforms() -> v2.Compose:
    return v2.Compose([
        v2.RandomHorizontalFlip(0.5),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        v2.RandomAffine(degrees=10, scale=(0.9, 1.0), fill=MEAN_RGB),
        v2.RandomGrayscale(0.1),
        v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
    ])


class Augmenter:
    def __init__(self, seed: int = 42) -> None:
        self.transforms = build_transforms()
        self.generator = torch.Generator().manual_seed(seed)

    def reseed(self, seed: int) -> None:
        self.generator.manual_seed(seed)

    def __call__(self, img: Image.Image) -> Image.Image:
        call_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self.generator))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(call_seed)
            return self.transforms(img)

    def __getstate__(self) -> dict[str, object]:  # torch.Generator is not picklable: keep its state instead
        return {"transforms": self.transforms, "state": self.generator.get_state()}

    def __setstate__(self, d: dict[str, object]) -> None:
        self.transforms = d["transforms"]  # type: ignore[assignment]
        self.generator = torch.Generator()
        self.generator.set_state(d["state"])  # type: ignore[arg-type]


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: derive python, numpy and augmenter seeds from the worker's torch seed."""
    seed = torch.initial_seed() % 2**32  # set by the DataLoader from its generator + worker_id
    random.seed(seed)
    np.random.seed(seed)
    info = torch.utils.data.get_worker_info()
    augmenter = getattr(info.dataset, "augmenter", None) if info is not None else None
    if augmenter is not None:
        augmenter.reseed(seed)
