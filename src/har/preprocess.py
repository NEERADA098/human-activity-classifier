"""Still-image preprocessing for MobileNetV3: optional person crop, pad to square, resize to 224, normalize.

Boxes are COCO [x, y, w, h] in pixels (top-left corner, width, height).
"""
from __future__ import annotations

import math
from typing import Literal, Sequence

import torch
from PIL import Image
from torchvision.transforms import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MEAN_RGB = tuple(round(255 * m) for m in IMAGENET_MEAN)  # (124, 116, 104): padding colour
SIZE = 224
Mode = Literal["crop", "crop_square", "full"]


def expand_box(box: Sequence[float], margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Grow [x, y, w, h] by margin * w (left and right) and margin * h (top and bottom); clamp to the image.

    Returns integer (left, top, right, bottom) with right/bottom exclusive.
    """
    x, y, w, h = box
    left, top = max(0.0, x - margin * w), max(0.0, y - margin * h)
    right, bottom = min(float(width), x + w + margin * w), min(float(height), y + h + margin * h)
    # round outwards so the crop never cuts into the box
    left_i, top_i, right_i, bottom_i = math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)
    if right_i <= left_i or bottom_i <= top_i:
        raise ValueError(f"box {box} lies outside the {width}x{height} image")
    return left_i, top_i, right_i, bottom_i


def crop_person(img: Image.Image, box: Sequence[float], margin: float = 0.15) -> Image.Image:
    return img.crop(expand_box(box, margin, img.width, img.height))


def square_box(box: Sequence[float], margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Square (left, top, right, bottom) around the margin-expanded box, centred on the box centre.

    Side = the longer side of the expanded box. If that is larger than the image allows, the side shrinks to the
    largest square that fits (min of image width and height). The square is then shifted, not cut, to lie inside
    the image, so the result is always a square region of real pixels.
    """
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = min(math.ceil(max(w, h) * (1 + 2 * margin)), width, height)
    left = min(max(0, round(cx - side / 2)), width - side)
    top = min(max(0, round(cy - side / 2)), height - side)
    return left, top, left + side, top + side


def crop_person_square(img: Image.Image, box: Sequence[float], margin: float = 0.15) -> Image.Image:
    return img.crop(square_box(box, margin, img.width, img.height))


def pad_to_square(img: Image.Image, fill: tuple[int, int, int] = MEAN_RGB) -> Image.Image:
    """Centre the image on a square canvas of the fill colour; nothing is stretched."""
    side = max(img.width, img.height)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas


def prepare(img: Image.Image, box: Sequence[float] | None = None, mode: Mode = "crop",
            margin: float = 0.15) -> Image.Image:
    """PIL image -> 224x224 RGB PIL image (before augmentation and normalization).

    mode "crop": crop_person (needs box), pad to square, resize.
    mode "crop_square": square crop around the box (no padding; the image is never too small for it), resize.
    mode "full": pad to square, resize.
    """
    img = img.convert("RGB")
    if mode in ("crop", "crop_square"):
        if box is None:
            raise ValueError(f"mode {mode!r} needs a box")
        img = crop_person(img, box, margin) if mode == "crop" else crop_person_square(img, box, margin)
    elif mode != "full":
        raise ValueError(f"unknown mode {mode!r}")
    return pad_to_square(img).resize((SIZE, SIZE), Image.BILINEAR)  # square in, square out: aspect kept


def to_normalized_tensor(img: Image.Image) -> torch.Tensor:
    """224x224 PIL image -> float32 tensor [3, 224, 224], ImageNet-normalized."""
    return F.normalize(F.to_tensor(img), IMAGENET_MEAN, IMAGENET_STD)


def preprocess(img: Image.Image, box: Sequence[float] | None = None, mode: Mode = "crop",
               margin: float = 0.15) -> torch.Tensor:
    """Deterministic pipeline: prepare() then to_normalized_tensor(). Used for val and test."""
    return to_normalized_tensor(prepare(img, box, mode, margin))


def denormalize(t: torch.Tensor) -> torch.Tensor:
    """Undo Normalize for viewing; returns values clamped to [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1)
