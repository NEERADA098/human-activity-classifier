from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from har.augment import Augmenter, seed_worker
from har.coco_dataset import CocoStillDataset
from har.preprocess import to_normalized_tensor


def noise(w: int, h: int, seed: int) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


@pytest.fixture()
def tiny(tmp_path: Path) -> Path:
    """Six synthetic images (3 train, 3 val) with a splits.csv and a box CSV."""
    lines, boxes = ["coco_id,class,split"], ["coco_id,bbox"]
    for k in range(6):
        cls, split = ("standing", "walking")[k % 2], ("train", "val")[k // 3]
        (tmp_path / cls).mkdir(exist_ok=True)
        noise(320, 240, k).save(tmp_path / cls / f"{k + 1:012d}.jpg", quality=95)
        lines.append(f"{k + 1},{cls},{split}")
        boxes.append(f"{k + 1},60.0 30.0 120.0 180.0")
    (tmp_path / "splits.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "boxes.csv").write_text("\n".join(boxes) + "\n")
    return tmp_path


def ds(root: Path, split: str, augment: bool, seed: int = 42) -> CocoStillDataset:
    return CocoStillDataset(root / "splits.csv", split, root, "crop", [root / "boxes.csv"], augment=augment, seed=seed)


def test_val_is_deterministic_even_with_augment_flag(tiny: Path) -> None:
    d = ds(tiny, "val", augment=True)
    assert d.augmenter is None
    assert torch.equal(d[0][0], d[0][0])


def test_train_with_augmentation_differs_between_loads(tiny: Path) -> None:
    d = ds(tiny, "train", augment=True)
    a, b = d[0][0], d[0][0]
    assert not torch.equal(a, b)
    plain = ds(tiny, "train", augment=False)
    assert torch.equal(plain[0][0], plain[0][0])


def test_same_seed_same_result(tiny: Path) -> None:
    d1, d2, d3 = ds(tiny, "train", True, 42), ds(tiny, "train", True, 42), ds(tiny, "train", True, 7)
    seq1 = [d1[i % 3][0] for i in range(6)]
    seq2 = [d2[i % 3][0] for i in range(6)]
    assert all(torch.equal(a, b) for a, b in zip(seq1, seq2))
    assert not torch.equal(seq1[0], d3[0][0])


def test_augmentation_keeps_shape_and_dtype() -> None:
    aug = Augmenter(0)
    img = noise(224, 224, 3)
    for _ in range(50):
        out = aug(img)
        assert out.size == (224, 224) and out.mode == "RGB"
        x = to_normalized_tensor(out)
        assert x.shape == (3, 224, 224) and x.dtype == torch.float32


def test_global_torch_rng_untouched() -> None:
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    Augmenter(0)(noise(224, 224, 4))
    assert torch.equal(torch.rand(3), expected)


def test_dataloader_workers_reproducible(tiny: Path) -> None:
    def batches() -> list[torch.Tensor]:
        loader = DataLoader(ds(tiny, "train", True), batch_size=3, shuffle=True, num_workers=2,
                            worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(0))
        return [x for _ in range(2) for x, _, _ in loader]
    a, b = batches(), batches()
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(a[0], a[1])   # second epoch differs from the first
