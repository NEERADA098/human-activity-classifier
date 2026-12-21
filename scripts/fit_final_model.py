"""Fit the pre-registered final heads (docs/DECISIONS.md, D8) on all 209 train+val images plus flips; save to models/final.

Needs outputs/features/{crop,full}.npz (scripts/extract_features.py). The test split is never read.
Writes models/final/har_crop.pt (backbone + head) and models/final/har_full_head.pt (head only + config).

Usage (from repo root): .venv/bin/python scripts/fit_final_model.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.coco_dataset import LABELS, load_boxes  # noqa: E402
from har.cv import CS, load_pool  # noqa: E402
from har.infer import HarClassifier, load_model  # noqa: E402
from har.model import WEIGHTS  # noqa: E402
from har.preprocess import IMAGENET_MEAN, IMAGENET_STD, SIZE, preprocess  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
OUT = ROOT / "models" / "final"
MARGIN = 0.15
N_REF = 5
log = logging.getLogger("fit_final")


def fit_head(X: np.ndarray, X_flip: np.ndarray, y: np.ndarray, groups: np.ndarray,
             seed: int) -> tuple[torch.nn.Linear, float, np.ndarray]:
    """Return (torch Linear with scaler folded in, chosen C, sklearn decision_function on the unflipped X)."""
    X_tr, y_tr, g_tr = np.vstack([X, X_flip]), np.concatenate([y, y]), np.concatenate([groups, groups])
    scaler = StandardScaler().fit(X_tr)
    inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X_tr, y_tr, g_tr))
    clf = LogisticRegressionCV(alphas=[1 / c for c in CS], cv=inner, l1_ratios=(0.0,), class_weight="balanced",
                               scoring="neg_log_loss", max_iter=10000).fit(scaler.transform(X_tr), y_tr)
    w, b = clf.coef_[0], clf.intercept_[0]
    w_fold = w / scaler.scale_
    b_fold = b - np.sum(w * scaler.mean_ / scaler.scale_)
    head = torch.nn.Linear(X.shape[1], 1)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(w_fold).float().unsqueeze(0))
        head.bias.copy_(torch.tensor([b_fold], dtype=torch.float32))
    sk = clf.decision_function(scaler.transform(X))
    with torch.no_grad():
        tl = head(torch.from_numpy(X).float()).squeeze(1).numpy()
    diff = float(np.abs(tl - sk).max())
    log.info("  max |torch logit - sklearn decision_function| on %d features: %.2e", len(X), diff)
    assert diff < 1e-4, diff
    return head, float(1 / np.ravel(clf.alpha_)[0]), sk


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(args.seed)

    with (MANIFESTS / "cv_folds.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["coco_id"] for r in rows} != {r["coco_id"] for r in load_pool(MANIFESTS / "splits.csv")}:
        raise SystemExit("cv_folds.csv does not match the train+val pool")
    ids = [r["coco_id"] for r in rows]
    y = np.array([LABELS[r["class"]] for r in rows])
    groups = np.array([r["group"] for r in rows])
    boxes = load_boxes([MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"])
    ref_rows = [r for r in rows if r["source_split_v1"] == "train"][:N_REF]
    OUT.mkdir(parents=True, exist_ok=True)

    for mode in ("crop", "full"):
        d = np.load(ROOT / "outputs" / "features" / f"{mode}.npz")
        if d["coco_id"].tolist() != ids or not np.array_equal(d["label"], y):
            raise SystemExit(f"{mode}.npz rows do not match cv_folds.csv")
        log.info("mode %s: fitting on %d images + %d flips", mode, len(y), len(y))
        head, C, sk = fit_head(d["X"], d["X_flip"], y, groups, args.seed)
        train_acc = float(((sk > 0).astype(int) == y).mean())
        log.info("  chosen C = %g", C)
        log.info("  training-set accuracy on the 209 unflipped images = %.3f (training fit, not an estimate)",
                 train_acc)
        ref = [{"coco_id": r["coco_id"], "class": r["class"], "box": list(boxes[r["coco_id"]]),
                "logit": float(sk[ids.index(r["coco_id"])])} for r in ref_rows]
        config = {
            "mode": mode, "threshold": 0.5, "margin": MARGIN, "input_size": SIZE,
            "normalize_mean": list(IMAGENET_MEAN), "normalize_std": list(IMAGENET_STD),
            "labels": {"0": "standing", "1": "walking"}, "output": "P(walking) = sigmoid(logit)",
            "backbone_weights": WEIGHTS.name, "C": C, "n_train_images": len(y), "train_flip_copies": True,
            "train_accuracy_fit": train_acc, "decision": "docs/DECISIONS.md D8", "reference": ref,
        }
        if mode == "crop":
            model = HarClassifier(pretrained_backbone=True, config=config)
            model.head.load_state_dict(head.state_dict())
            path = OUT / "har_crop.pt"
            torch.save({"format": "har_full_state_dict", "config": config, "state_dict": model.state_dict()}, path)
        else:
            path = OUT / "har_full_head.pt"
            torch.save({"format": "har_head_only", "config": config, "head": head.state_dict()}, path)
        log.info("  saved %s (%.2f MB)", path.relative_to(ROOT), path.stat().st_size / 1e6)

        reloaded = load_model(path, mode)  # end-to-end check: image -> reloaded model -> logit
        xs = []
        for r in ref:
            with Image.open(ROOT / "data" / "raw" / "coco" / r["class"] / f"{int(r['coco_id']):012d}.jpg") as img:
                xs.append(preprocess(img, r["box"], mode, MARGIN))
        with torch.no_grad():
            got = reloaded.logits(torch.stack(xs)).numpy()
        want = np.array([r["logit"] for r in ref])
        log.info("  reload check on %d train images: logits %s, max diff vs sklearn %.2e", len(ref),
                 np.round(got, 4).tolist(), float(np.abs(got - want).max()))
        assert np.abs(got - want).max() < 1e-4


if __name__ == "__main__":
    main()
