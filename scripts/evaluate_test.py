"""ONE-SHOT test evaluation of the frozen models in models/final (docs/DECISIONS.md, D8 and its detector addendum).

Before any test image is read it creates experiments/test_eval.lock (timestamp, git commit). If the lock exists it
refuses to run; --force is accepted only together with --reason "...", which is appended to the lock.

Variants: crop with annotated boxes; crop with detector boxes (fasterrcnn_mobilenet_v3_large_320_fpn, prominent
person, score >= 0.5; no detection counts as a wrong prediction); full. Threshold 0.5, no tuning. Baselines:
always-standing; box width/height logistic regression fitted on the 209 train+val images.

Writes experiments/test_predictions.csv, experiments/test_results.md, docs/figures/confusion_matrices.png, and
afterwards outputs/candidates/test_errors_sheet.png (git-ignored; error analysis only).

Usage (from repo root): .venv/bin/python scripts/evaluate_test.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.coco_dataset import LABELS, load_boxes  # noqa: E402
from har.cv import CS, load_pool  # noqa: E402
from har.detect import CHOSEN, detect_persons, load_detector, prominent, rgb_to_tensor, xyxy_to_xywh  # noqa: E402
from har.evaluation import (LockExistsError, acquire_lock, bootstrap, paired_accuracy_difference,  # noqa: E402
                            resample_indices, wilson)
from har.infer import HarClassifier, load_model  # noqa: E402
from har.preprocess import preprocess  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
LOCK = ROOT / "experiments" / "test_eval.lock"
THRESH, CONF, N_BOOT, SEED = 0.5, 0.5, 2000, 42
log = logging.getLogger("evaluate_test")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


@torch.no_grad()
def prob(model: HarClassifier, img: Image.Image, box: tuple[float, float, float, float] | None) -> float:
    return float(model(preprocess(img, box, model.config["mode"], model.config["margin"]).unsqueeze(0))[0])


def box_baseline(boxes: dict[str, tuple[float, float, float, float]], test_ids: list[str]) -> np.ndarray:
    """Logistic regression on box width/height, fitted on the 209 train+val images (same recipe as D8's head)."""
    with (MANIFESTS / "cv_folds.csv").open(newline="") as f:
        pool = list(csv.DictReader(f))
    X = np.array([[boxes[r["coco_id"]][2] / boxes[r["coco_id"]][3]] for r in pool])
    y = np.array([LABELS[r["class"]] for r in pool])
    g = np.array([r["group"] for r in pool])
    scaler = StandardScaler().fit(X)
    inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
    clf = LogisticRegressionCV(alphas=[1 / c for c in CS], cv=inner, l1_ratios=(0.0,), class_weight="balanced",
                               scoring="neg_log_loss", max_iter=10000).fit(scaler.transform(X), y)
    log.info("box w/h baseline: fitted on %d train+val images, chosen C = %g", len(y), 1 / np.ravel(clf.alpha_)[0])
    Xt = np.array([[boxes[c][2] / boxes[c][3]] for c in test_ids])
    return clf.predict_proba(scaler.transform(Xt))[:, 1]


def fmt(t: tuple[float, float, float]) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def fmt_n(t: tuple[float, float, float]) -> str:
    return f"{t[0]:.0f} [{t[1]:.0f}, {t[2]:.0f}]"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="run even though the lock exists (needs --reason)")
    ap.add_argument("--reason", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    try:
        acquire_lock(LOCK, commit, dirty, args.force, args.reason)
    except (LockExistsError, ValueError) as e:
        raise SystemExit(str(e))
    log.info("lock written: %s (commit %s, working tree %s)", LOCK.relative_to(ROOT), commit,
             "dirty" if dirty else "clean")

    # ---- from here on the test split is read (once) ----
    torch.manual_seed(0)
    with (MANIFESTS / "splits.csv").open(newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["split"] == "test"), key=lambda r: int(r["coco_id"]))
    pool_ids = {r["coco_id"] for r in load_pool(MANIFESTS / "splits.csv")}
    assert not pool_ids & {r["coco_id"] for r in rows}, "test overlaps train+val"
    ids = [r["coco_id"] for r in rows]
    y = np.array([LABELS[r["class"]] for r in rows])
    umbrella = np.array([r["has_umbrella_caption"] == "1" for r in rows])
    log.info("test split: %d images (standing %d, walking %d); umbrella caption: %d", len(y), (y == 0).sum(),
             (y == 1).sum(), umbrella.sum())
    boxes = load_boxes([MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"])
    crop = load_model(ROOT / "models" / "final" / "har_crop.pt", "crop")
    full = load_model(ROOT / "models" / "final" / "har_full_head.pt", "full")
    detector = load_detector(CHOSEN, torch.device("cpu"))

    p_gt, p_det, p_full, det_boxes = [], [], [], []
    for r in rows:
        with Image.open(ROOT / "data" / "raw" / "coco" / r["class"] / f"{int(r['coco_id']):012d}.jpg") as img:
            img = img.convert("RGB")
        p_gt.append(prob(crop, img, boxes[r["coco_id"]]))
        p_full.append(prob(full, img, None))
        db = prominent(detect_persons(detector, rgb_to_tensor(np.asarray(img)), CONF))
        det_boxes.append(db)
        p_det.append(prob(crop, img, xyxy_to_xywh(db)) if db is not None else float("nan"))
    p_gt_a, p_det_a, p_full_a = np.array(p_gt), np.array(p_det), np.array(p_full)
    no_det = int(np.isnan(p_det_a).sum())
    log.info("detector: no person detected in %d/%d test images", no_det, len(y))

    # no detection = wrong prediction; for AUC its score is the worst case (1 - label)
    det_pred = np.where(np.isnan(p_det_a), 1 - y, (p_det_a > THRESH).astype(int))
    det_score = np.where(np.isnan(p_det_a), 1 - y, p_det_a)
    p_box = box_baseline(boxes, ids)
    variants = {
        "Crop, annotated boxes (primary)": (p_gt_a, (p_gt_a > THRESH).astype(int)),
        "Crop, detector boxes": (det_score, det_pred),
        "Full (secondary)": (p_full_a, (p_full_a > THRESH).astype(int)),
        "Baseline: always standing": (np.zeros(len(y)), np.zeros(len(y), dtype=int)),
        "Baseline: box width/height LR": (p_box, (p_box > THRESH).astype(int)),
    }
    idx = resample_indices(y, N_BOOT, SEED)
    res = {name: bootstrap(y, s, p, idx) for name, (s, p) in variants.items()}
    diff = paired_accuracy_difference(y, variants["Crop, annotated boxes (primary)"][1],
                                      variants["Full (secondary)"][1], idx)
    for name, r in res.items():
        log.info("%-34s acc %s | bal %s | auc %s | cm [[%d,%d],[%d,%d]]", name, fmt(r["acc"]), fmt(r["bal_acc"]),
                 fmt(r["auc"]), *(int(r[k][0]) for k in ("cm_st_st", "cm_st_wa", "cm_wa_st", "cm_wa_wa")))
    log.info("paired accuracy difference crop(annotated) - full: %s", fmt(diff))

    # ---- predictions CSV ----
    with (ROOT / "experiments" / "test_predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["coco_id", "label", "split", "p_walking_crop_annotated", "p_walking_crop_detector",
                    "p_walking_full"])
        for i, r in enumerate(rows):
            w.writerow([r["coco_id"], r["class"], r["split"], f"{p_gt_a[i]:.6f}",
                        "" if np.isnan(p_det_a[i]) else f"{p_det_a[i]:.6f}", f"{p_full_a[i]:.6f}"])

    # ---- results markdown ----
    L = ["# Test results (one-shot evaluation, D8)", "",
         f"Generated by `scripts/evaluate_test.py` at git commit `{commit}`; lock: `experiments/test_eval.lock`. "
         "Frozen models from `models/final`, threshold 0.5, no tuning before or after. "
         f"Test split: {len(y)} images (standing {(y == 0).sum()}, walking {(y == 1).sum()}). Brackets: 95% "
         f"percentile bootstrap CI over images ({len(idx)} of {N_BOOT} resamples with both classes, seed {SEED}; "
         "all rows use the same resamples).", "",
         f"- Crop with detector boxes: `{CHOSEN}`, prominent person (highest score x area, score >= {CONF}). "
         f"No person detected in **{no_det}** of {len(y)} images; such an image counts as a wrong prediction "
         "(and gets the worst-case score for ROC AUC).",
         "- Box width/height baseline: logistic regression (L2, class_weight balanced, C chosen by grouped 5-fold "
         "CV) fitted on the 209 train+val images, applied to the annotated test boxes.", "",
         "## Overall", "",
         "| Variant | Accuracy | Balanced accuracy | ROC AUC |", "|---|---|---|---|"]
    L += [f"| {n} | {fmt(r['acc'])} | {fmt(r['bal_acc'])} | {fmt(r['auc'])} |" for n, r in res.items()]
    L += ["", f"Paired bootstrap, accuracy of crop (annotated boxes) minus full on the same {len(y)} images: "
          f"**{fmt(diff)}**.", "",
          "## Per class", "",
          "| Variant | Precision standing | Recall standing | F1 standing | Precision walking | Recall walking | "
          "F1 walking |", "|---|---|---|---|---|---|---|"]
    L += [f"| {n} | " + " | ".join(fmt(r[f"{m}_{c}"]) for c in ("standing", "walking")
                                    for m in ("precision", "recall", "f1")) + " |" for n, r in res.items()]
    L += ["", "## Confusion matrices", "", "Rows: true class; columns: predicted. Counts with bootstrap CIs.", "",
          "| Variant | standing→standing | standing→walking | walking→standing | walking→walking |",
          "|---|---|---|---|---|"]
    L += [f"| {n} | " + " | ".join(fmt_n(r[k]) for k in ("cm_st_st", "cm_st_wa", "cm_wa_st", "cm_wa_wa")) + " |"
          for n, r in res.items()]
    L += ["", "## Umbrella / no-umbrella subsets (diagnostic, tiny n)", "",
          "Per-class recall with Wilson 95% intervals. Umbrella = at least one COCO caption mentions an umbrella.", "",
          "| Variant | Subset | Standing n | Recall standing | Walking n | Recall walking |", "|---|---|---|---|---|---|"]
    for name in list(variants)[:3]:
        pred = variants[name][1]
        for label, mask in (("umbrella", umbrella), ("no umbrella", ~umbrella)):
            cells = []
            for c in (0, 1):
                m = mask & (y == c)
                k, n = int((pred[m] == c).sum()), int(m.sum())
                cells += [str(n), f"{k}/{n} = " + fmt(wilson(k, n))]
            L.append(f"| {name} | {label} | " + " | ".join(cells) + " |")
    L += ["", "## Notes", "",
          "- **Umbrella note.** Umbrella captions were more common among walking images in the data (D6), so an "
          "umbrella may act as a shortcut cue; the subsets above are reported for that reason, but with 5-8 umbrella "
          "images per class they cannot confirm or rule out such an effect.",
          "- **Detector-training-overlap caveat.** The detector was trained on COCO train2017, which contains "
          f"{sum(r['source_split'] == 'train2017' for r in rows)} of these {len(y)} test images, so its boxes here "
          "are optimistic compared with unseen video; the detector-box row measures sensitivity to box source, not "
          "deployment performance.",
          "- Figure: `docs/figures/confusion_matrices.png`. Per-image probabilities: `experiments/test_predictions.csv`.",
          ""]
    (ROOT / "experiments" / "test_results.md").write_text("\n".join(L))

    # ---- confusion-matrix figure (no photos) ----
    fig_dir = ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = list(variants)[:3]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, name in zip(axes, names):
        r = res[name]
        cm = np.array([[r["cm_st_st"][0], r["cm_st_wa"][0]], [r["cm_wa_st"][0], r["cm_wa_wa"][0]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=25)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=16, color="white" if v > 12 else "black")
        ax.set_xticks([0, 1], ["standing", "walking"])
        ax.set_yticks([0, 1], ["standing", "walking"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{name}\nacc {r['acc'][0]:.2f}, bal. acc {r['bal_acc'][0]:.2f}", fontsize=10)
    fig.suptitle(f"Test set (n={len(y)}), threshold 0.5", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices.png", dpi=120)
    plt.close(fig)
    log.info("wrote experiments/test_predictions.csv, experiments/test_results.md, docs/figures/confusion_matrices.png")

    # ---- AFTER the results: error sheet for crop with annotated boxes (error analysis only, git-ignored) ----
    wrong = [i for i in range(len(y)) if int(p_gt_a[i] > THRESH) != y[i]]
    tiles = []
    for i in wrong:
        r = rows[i]
        img = cv2.imread(str(ROOT / "data" / "raw" / "coco" / r["class"] / f"{int(r['coco_id']):012d}.jpg"))
        x, yy, w, h = (int(round(v)) for v in boxes[r["coco_id"]])
        cv2.rectangle(img, (x, yy), (x + w, yy + h), (0, 165, 255), 3)
        s = 300 / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)))
        tile = np.zeros((330, 300, 3), np.uint8)
        tile[30:30 + img.shape[0], :img.shape[1]] = img
        cv2.putText(tile, f"{r['coco_id']} true {r['class']} P(walk) {p_gt_a[i]:.2f}", (4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if tiles:
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + 5]) for k in range(0, len(tiles), 5)])
        out = ROOT / "outputs" / "candidates" / "test_errors_sheet.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), sheet)
        log.info("wrote %s (%d misclassified, git-ignored)", out.relative_to(ROOT), len(wrong))


if __name__ == "__main__":
    main()
