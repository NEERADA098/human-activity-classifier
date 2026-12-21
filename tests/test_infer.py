"""Final model files (D8) reload and reproduce the logits recorded at fit time for 5 train images."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import ROOT
from har.infer import load_model, predict_image
from har.preprocess import preprocess

FINAL = ROOT / "models" / "final"
CASES = [("crop", FINAL / "har_crop.pt"), ("full", FINAL / "har_full_head.pt")]


def image(ref: dict) -> Path:
    return ROOT / "data" / "raw" / "coco" / ref["class"] / f"{int(ref['coco_id']):012d}.jpg"


@pytest.mark.parametrize("mode,path", CASES)
def test_reload_reproduces_train_logits(mode: str, path: Path) -> None:
    model = load_model(path, mode)  # type: ignore[arg-type]
    refs = model.config["reference"]
    assert len(refs) == 5
    if not all(image(r).exists() for r in refs):
        pytest.skip("raw COCO images not present (data/ is not committed)")
    xs = []
    for r in refs:
        with Image.open(image(r)) as img:
            xs.append(preprocess(img, r["box"], mode, model.config["margin"]))  # type: ignore[arg-type]
    with torch.no_grad():
        got = model.logits(torch.stack(xs)).numpy()
        prob = model(torch.stack(xs)).numpy()
    np.testing.assert_allclose(got, [r["logit"] for r in refs], atol=1e-4)
    np.testing.assert_allclose(prob, 1 / (1 + np.exp(-got)), atol=1e-6)
    with Image.open(image(refs[0])) as img:
        assert predict_image(model, img, refs[0]["box"]) == pytest.approx(float(prob[0]), abs=1e-6)


def test_mode_mismatch_and_size() -> None:
    with pytest.raises(ValueError):
        load_model(FINAL / "har_crop.pt", "full")
    assert (FINAL / "har_crop.pt").stat().st_size < 25 * 2**20
    model = load_model(FINAL / "har_crop.pt", "crop")
    assert not any(p.requires_grad for p in model.parameters())
    assert model.config["threshold"] == 0.5 and model.config["n_train_images"] == 209
