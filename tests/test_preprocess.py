from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from har.coco_dataset import CocoStillDataset
from har.preprocess import MEAN_RGB, crop_person, expand_box, pad_to_square, preprocess

ROOT = Path(__file__).resolve().parents[1]


def solid(w: int, h: int, color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (w, h), color)


@pytest.mark.parametrize("mode", ["crop", "full"])
def test_output_shape_and_dtype(mode: str) -> None:
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8))
    x = preprocess(img, (100, 50, 120, 300), mode)  # type: ignore[arg-type]
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32


def test_margin_growth() -> None:
    # box 100 wide, 200 tall: grows by 15 px left/right and 30 px top/bottom
    assert expand_box((200, 100, 100, 200), 0.15, 1000, 1000) == (185, 70, 315, 330)
    assert expand_box((200, 100, 100, 200), 0.0, 1000, 1000) == (200, 100, 300, 300)


def test_box_at_border_is_clamped() -> None:
    assert expand_box((0, 0, 50, 80), 0.15, 640, 480) == (0, 0, 58, 92)
    assert expand_box((600, 400, 40, 80), 0.15, 640, 480) == (594, 388, 640, 480)
    crop = crop_person(solid(640, 480, (255, 0, 0)), (600, 400, 40, 80))
    assert crop.size == (46, 92)
    with pytest.raises(ValueError):
        expand_box((700, 10, 20, 20), 0.15, 640, 480)


def test_padding_keeps_aspect_ratio() -> None:
    img = solid(100, 200, (255, 0, 0))   # 100 wide, 200 tall
    sq = np.asarray(pad_to_square(img))
    assert sq.shape == (200, 200, 3)
    red = (sq == (255, 0, 0)).all(axis=2)
    cols, rows = red.any(axis=0).sum(), red.any(axis=1).sum()
    assert (cols, rows) == (100, 200)                       # content not stretched
    assert (sq[:, :50] == MEAN_RGB).all() and (sq[:, 150:] == MEAN_RGB).all()
    x = preprocess(img, mode="full")                       # after resize: about 112 x 224 of red
    red_224 = (x[0] > 1.5) & (x[1] < -1.5)
    assert abs(int(red_224.any(dim=0).sum()) - 112) <= 2 and int(red_224.any(dim=1).sum()) == 224


def test_imagenet_mean_image_normalizes_to_about_zero() -> None:
    x = preprocess(solid(300, 200, MEAN_RGB), mode="full")
    assert x.abs().max() < 0.01


def test_both_modes_differ_on_synthetic_image() -> None:
    img = solid(400, 300, (0, 0, 255))
    img.paste(solid(60, 200, (255, 255, 0)), (170, 50))
    crop, full = preprocess(img, (170, 50, 60, 200), "crop"), preprocess(img, mode="full")
    assert crop.shape == full.shape == (3, 224, 224)
    assert not torch.allclose(crop, full)
    with pytest.raises(ValueError):
        preprocess(img, mode="crop")       # crop needs a box


def test_dataset_lengths_match_splits_csv() -> None:
    splits = ROOT / "data" / "manifests" / "splits.csv"
    if not splits.exists():
        pytest.skip("splits.csv not built")
    with splits.open() as f:
        counts = Counter(r["split"] for r in csv.DictReader(f))
    for split in ("train", "val", "test"):   # length only: no image is read
        assert len(CocoStillDataset(splits, split, ROOT / "data" / "raw" / "coco", mode="full")) == counts[split]


def test_dataset_item(tmp_path: Path) -> None:
    (tmp_path / "walking").mkdir()
    solid(320, 240, (10, 200, 30)).save(tmp_path / "walking" / f"{77:012d}.jpg")
    splits = tmp_path / "splits.csv"
    splits.write_text("coco_id,class,split\n77,walking,val\n")
    boxes = tmp_path / "boxes.csv"
    boxes.write_text("coco_id,bbox\n77,10.0 20.0 100.0 150.0\n")
    ds = CocoStillDataset(splits, "val", tmp_path, mode="crop", box_csvs=[boxes])
    x, label, coco_id = ds[0]
    assert len(ds) == 1 and x.shape == (3, 224, 224) and label == 1 and coco_id == "77"
    assert len(CocoStillDataset(splits, "train", tmp_path, mode="full")) == 0


# ---- mode "crop_square" ----

from har.preprocess import crop_person_square, prepare, square_box  # noqa: E402


def test_square_box_centred_on_box() -> None:
    # expanded box is 130 x 260 -> side 260, centred on (250, 200)
    assert square_box((200, 100, 100, 200), 0.15, 1000, 1000) == (120, 70, 380, 330)


def test_square_box_shifted_inside_at_border() -> None:
    # side 130 would start at x = -40: shifted to 0, still 130 x 130
    assert square_box((0, 100, 50, 100), 0.15, 640, 480) == (0, 85, 130, 215)
    left, top, right, bottom = square_box((600, 420, 40, 60), 0.15, 640, 480)
    assert right - left == bottom - top == 78 and right == 640 and bottom == 480


def test_square_box_shrinks_to_largest_fitting_square() -> None:
    # expanded height 611 > image height 480: largest square that fits is 480
    assert square_box((300, 0, 100, 470), 0.15, 640, 480) == (110, 0, 590, 480)
    left, top, right, bottom = square_box((10, 10, 300, 600), 0.15, 320, 640)   # portrait image
    assert (right - left, bottom - top) == (320, 320) and left == 0


def test_crop_square_never_pads() -> None:
    img = solid(640, 480, (255, 0, 0))
    for box in [(0, 0, 50, 80), (300, 0, 100, 470), (600, 400, 40, 80), (100, 100, 200, 100)]:
        crop = crop_person_square(img, box)
        assert crop.width == crop.height
        arr = np.asarray(prepare(img, box, "crop_square"))
        assert arr.shape == (224, 224, 3) and (arr == (255, 0, 0)).all()   # only real pixels, no grey


def test_crop_square_mode_output() -> None:
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 256, (300, 500, 3), dtype=np.uint8))
    x = preprocess(img, (200, 40, 60, 200), "crop_square")  # type: ignore[arg-type]
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    assert not torch.allclose(x, preprocess(img, (200, 40, 60, 200), "crop"))  # type: ignore[arg-type]
