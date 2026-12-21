"""Training on the train split with early stopping on the val split. The test split is refused everywhere here."""
from __future__ import annotations

import csv
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from har.augment import seed_worker
from har.coco_dataset import LABELS, CocoStillDataset
from har.model import ActivityNet, count_trainable
from har.preprocess import Mode

ALLOWED_SPLITS = ("train", "val")
log = logging.getLogger(__name__)


@dataclass
class RunConfig:
    mode: Mode
    stage: str
    seed: int
    init_from: str = ""            # checkpoint to start from (finetune starts from the head run)
    epochs: int = 30
    patience: int = 7
    batch_size: int = 32
    head_lr: float = 1e-3
    backbone_lr: float = 1e-4
    weight_decay: float = 1e-4
    threshold: float = 0.5
    train_split: str = "train"
    val_split: str = "val"

    def __post_init__(self) -> None:
        check_split(self.train_split)
        check_split(self.val_split)

    @property
    def run_id(self) -> str:
        return f"{self.mode}_{self.stage}_s{self.seed}"


@dataclass
class Paths:
    splits_csv: Path
    image_root: Path
    box_csvs: list[Path]
    checkpoints: Path
    curves: Path


@dataclass
class RunResult:
    config: RunConfig
    metrics: dict[str, object]
    curve: list[dict[str, float]] = field(default_factory=list)


def check_split(split: str) -> str:
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"split {split!r} is not allowed in training; only {ALLOWED_SPLITS} (test is held out)")
    return split


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def make_dataset(paths: Paths, split: str, mode: Mode, augment: bool, seed: int) -> CocoStillDataset:
    return CocoStillDataset(paths.splits_csv, check_split(split), paths.image_root, mode, paths.box_csvs,
                            augment=augment, seed=seed)


def pos_weight_from(ds: CocoStillDataset) -> float:
    n = {c: sum(r["class"] == c for r in ds.rows) for c in LABELS}
    return n["standing"] / n["walking"]


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, criterion: nn.Module,
            device: torch.device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    losses, probs, labels = [], [], []
    for x, y, _ in loader:
        x, y = x.to(device), y.float().to(device)
        logits = model(x)
        losses.append(criterion(logits, y).item() * len(y))
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.cpu().numpy())
    y_all = np.concatenate(labels)
    return sum(losses) / len(y_all), np.concatenate(probs), y_all.astype(int)


def classification_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, object]:
    pred = (probs > threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(labels, pred, labels=[0, 1], average=None, zero_division=0)
    cm = confusion_matrix(labels, pred, labels=[0, 1])
    return {
        "acc": float((pred == labels).mean()),
        "bal_acc": float(balanced_accuracy_score(labels, pred)),
        "precision_standing": float(p[0]), "recall_standing": float(r[0]), "f1_standing": float(f[0]),
        "precision_walking": float(p[1]), "recall_walking": float(r[1]), "f1_walking": float(f[1]),
        "cm_st_st": int(cm[0, 0]), "cm_st_wa": int(cm[0, 1]), "cm_wa_st": int(cm[1, 0]), "cm_wa_wa": int(cm[1, 1]),
        "roc_auc": float(roc_auc_score(labels, probs)) if len(set(labels)) == 2 else float("nan"),
    }


def run(cfg: RunConfig, paths: Paths, device: torch.device | None = None) -> RunResult:
    device = device or pick_device()
    seed_everything(cfg.seed)
    train_ds = make_dataset(paths, cfg.train_split, cfg.mode, augment=True, seed=cfg.seed)
    val_ds = make_dataset(paths, cfg.val_split, cfg.mode, augment=False, seed=cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0,
                              worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(cfg.seed))
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    model = ActivityNet(pretrained=True)
    if cfg.init_from:
        state = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
    model.set_stage(cfg.stage)  # type: ignore[arg-type]
    model.to(device)
    optimizer = model.optimizer(cfg.head_lr, cfg.backbone_lr, cfg.weight_decay)
    pos_weight = pos_weight_from(train_ds)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    log.info("%s: device %s, train %d, val %d, pos_weight %.4f, trainable params %d, init_from %s", cfg.run_id,
             device, len(train_ds), len(val_ds), pos_weight, count_trainable(model), cfg.init_from or "-")

    paths.checkpoints.mkdir(parents=True, exist_ok=True)
    ckpt = paths.checkpoints / f"{cfg.run_id}.pt"
    best: dict[str, object] = {}
    best_loss, since_best, curve = float("inf"), 0, []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss, tr_correct, n = 0.0, 0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.float().to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{cfg.run_id} epoch {epoch}: loss is {loss.item()}")
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(y)
            tr_correct += int(((torch.sigmoid(logits) > cfg.threshold).float() == y).sum())
            n += len(y)
        val_loss, probs, labels = predict(model, val_loader, criterion, device)
        m = classification_metrics(labels, probs, cfg.threshold)
        sec = time.perf_counter() - t0
        curve.append({"epoch": epoch, "train_loss": tr_loss / n, "train_acc": tr_correct / n, "val_loss": val_loss,
                      "val_acc": m["acc"], "val_bal_acc": m["bal_acc"], "val_auc": m["roc_auc"], "sec": sec})
        log.info("%s epoch %2d: train loss %.4f acc %.3f | val loss %.4f acc %.3f bal %.3f auc %.3f | %.1fs",
                 cfg.run_id, epoch, tr_loss / n, tr_correct / n, val_loss, m["acc"], m["bal_acc"], m["roc_auc"], sec)
        if val_loss < best_loss:
            best_loss, since_best = val_loss, 0
            best = {"best_epoch": epoch, "val_loss": val_loss, **m}
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "epoch": epoch, "val_loss": val_loss,
                        "pos_weight": pos_weight}, ckpt)
        else:
            since_best += 1
            if since_best >= cfg.patience:
                log.info("%s: early stop after epoch %d (best %d)", cfg.run_id, epoch, best["best_epoch"])
                break

    paths.curves.mkdir(parents=True, exist_ok=True)
    with (paths.curves / f"{cfg.run_id}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)
    metrics = {"run_id": cfg.run_id, "mode": cfg.mode, "stage": cfg.stage, "seed": cfg.seed,
               "init_from": Path(cfg.init_from).name if cfg.init_from else "", "epochs_run": len(curve),
               "sec_per_epoch": round(sum(c["sec"] for c in curve) / len(curve), 2), **best,
               "n_train": len(train_ds), "n_val": len(val_ds), "pos_weight": round(pos_weight, 4),
               "trainable_params": count_trainable(model), "device": str(device), "checkpoint": ckpt.name}
    return RunResult(cfg, metrics, curve)
