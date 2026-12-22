"""Draw docs/figures/architecture.png: inference path (video) and training path (COCO stills). Boxes only, no photos.

Usage (from repo root): .venv/bin/python scripts/make_architecture_figure.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "architecture.png"
W, H, GAP = 1.55, 0.95, 0.35
INFER = ["Video frame", "Person detector\nFaster R-CNN\nMobileNetV3 320 FPN\n(prominent person)",
         "Crop\n15% margin,\npad to square,\n224x224", "Frozen\nMobileNetV3-Large\n(ImageNet)",
         "960-d\nfeature", "Linear layer\n960 -> 1", "Sigmoid\nP(walking)", "Smoothing\n(EMA, 5 frames)",
         "Overlay\nlabel, %, box,\nFPS"]
TRAIN = ["COCO 2017 stills\n209 train+val\n(+ flips)", "Annotated\nperson boxes", "Same crop\n15% margin,\npad, 224",
         "Frozen\nMobileNetV3-Large", "960-d\nfeature", "L2 logistic\nregression\n(C by grouped\n5-fold CV)"]
COLOURS = {"infer": "#dbe8f6", "train": "#e6f2df", "shared": "#f3e3c3"}


def box(ax: plt.Axes, x: float, y: float, text: str, colour: str) -> None:
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.04", fc=colour, ec="#444444", lw=1.0))
    ax.text(x + W / 2, y + H / 2, text, ha="center", va="center", fontsize=7.6)


def arrow(ax: plt.Axes, a: tuple[float, float], b: tuple[float, float], style: str = "-|>", ls: str = "-") -> None:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, lw=1.1, color="#333333", linestyle=ls))


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 5.2))
    y_inf, y_tr = 2.6, 0.5
    xs = [i * (W + GAP) for i in range(len(INFER))]
    shared = {3, 4, 5}  # frozen backbone, feature, linear layer are the same objects in both paths
    for i, (x, t) in enumerate(zip(xs, INFER)):
        box(ax, x, y_inf, t, COLOURS["shared"] if i in shared else COLOURS["infer"])
        if i:
            arrow(ax, (xs[i - 1] + W, y_inf + H / 2), (x, y_inf + H / 2))
    for i, (x, t) in enumerate(zip(xs, TRAIN)):
        box(ax, x, y_tr, t, COLOURS["shared"] if i in (3, 4) else COLOURS["train"])
        if i:
            arrow(ax, (xs[i - 1] + W, y_tr + H / 2), (x, y_tr + H / 2))
    # the fitted regression (scaler folded in) becomes the inference linear layer
    arrow(ax, (xs[5] + W / 2, y_tr + H), (xs[5] + W / 2, y_inf), ls="--")
    ax.text(xs[5] + W / 2 + 0.08, (y_tr + H + y_inf) / 2, "weights folded in:\nw' = w / sigma\nb' = b - sum(w mu / sigma)",
            fontsize=7, va="center")
    ax.text(-0.05, y_inf + H + 0.25, "Inference (scripts/infer_video.py; full mode skips the detector and crop)",
            fontsize=10, weight="bold")
    ax.text(-0.05, y_tr + H + 0.25, "Training (scripts/extract_features.py, scripts/fit_final_model.py)",
            fontsize=10, weight="bold")
    ax.text(xs[-1] + W, 0.05, "orange: shared by both paths", fontsize=7.5, ha="right", color="#7a5a1a")
    ax.set_xlim(-0.2, xs[-1] + W + 0.2)
    ax.set_ylim(0, y_inf + H + 0.6)
    ax.axis("off")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130, bbox_inches="tight")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
