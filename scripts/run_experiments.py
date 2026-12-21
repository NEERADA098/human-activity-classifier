"""Run the experiment grid on train/val only: mode {full, crop} x stage {head, finetune} x seed {42, 43, 44}.

Finetune starts from the head checkpoint of the same mode and seed. Results are appended to experiments/results.csv
after every run; per-epoch curves go to experiments/curves/<run_id>.csv; checkpoints to outputs/checkpoints/ (ignored).
The test split is refused: --train-split / --val-split accept only "train" and "val".

Usage (from repo root): .venv/bin/python scripts/run_experiments.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.train import Paths, RunConfig, check_split, pick_device, run  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
log = logging.getLogger("run_experiments")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["full", "crop"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--results", type=Path, default=ROOT / "experiments" / "results.csv")
    args = ap.parse_args(argv)
    check_split(args.train_split)
    check_split(args.val_split)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    paths = Paths(splits_csv=MANIFESTS / "splits.csv", image_root=ROOT / "data" / "raw" / "coco",
                  box_csvs=[MANIFESTS / "coco_all_candidates.csv", MANIFESTS / "coco_walking_expansion.csv"],
                  checkpoints=ROOT / "outputs" / "checkpoints", curves=ROOT / "experiments" / "curves")
    device = pick_device()
    args.results.parent.mkdir(parents=True, exist_ok=True)
    writer, fh = None, args.results.open("w", newline="")
    try:
        for mode in args.modes:
            for seed in args.seeds:
                head = RunConfig(mode=mode, stage="head", seed=seed, epochs=args.epochs,
                                 train_split=args.train_split, val_split=args.val_split)
                for cfg in (head, RunConfig(mode=mode, stage="finetune", seed=seed, epochs=args.epochs,
                                            init_from=str(paths.checkpoints / f"{head.run_id}.pt"),
                                            train_split=args.train_split, val_split=args.val_split)):
                    res = run(cfg, paths, device)
                    if writer is None:
                        writer = csv.DictWriter(fh, fieldnames=list(res.metrics))
                        writer.writeheader()
                    writer.writerow(res.metrics)
                    fh.flush()
                    m = res.metrics
                    log.info("DONE %s: epochs %s best %s val loss %.4f acc %.3f bal %.3f auc %.3f", m["run_id"],
                             m["epochs_run"], m["best_epoch"], m["val_loss"], m["acc"], m["bal_acc"], m["roc_auc"])
    finally:
        fh.close()
    log.info("wrote %s", args.results.relative_to(ROOT))


if __name__ == "__main__":
    main()
