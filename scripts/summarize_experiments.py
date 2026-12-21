"""Summarize experiments/results.csv: mean and std over seeds per mode and stage, with reference baselines.

Best config = highest mean val balanced accuracy (ties: lower mean val loss). Writes experiments/summary.md and
outputs/figures/curves_best.png (git-ignored). Val only; no test numbers exist at this stage.

Usage (from repo root): .venv/bin/python scripts/summarize_experiments.py
"""
from __future__ import annotations

import argparse
import csv
import logging
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
METRICS = ["acc", "bal_acc", "roc_auc", "val_loss", "recall_standing", "recall_walking", "f1_standing", "f1_walking",
           "best_epoch", "epochs_run", "sec_per_epoch"]
# from scripts/report_box_baselines.py on the same val split (25 standing, 17 walking)
REFERENCES = [("always standing", 0.595, 0.500), ("box width/height logistic regression", 0.571, 0.518)]
log = logging.getLogger("summarize")


def mean_std(values: list[float]) -> str:
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.3f} ± {sd:.3f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=EXP / "results.csv")
    ap.add_argument("--out", type=Path, default=EXP / "summary.md")
    ap.add_argument("--figure", type=Path, default=ROOT / "outputs" / "figures" / "curves_best.png")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with args.results.open(newline="") as f:
        rows = list(csv.DictReader(f))
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[(r["mode"], r["stage"])].append(r)

    header = ["mode", "stage", "seeds"] + METRICS
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    score = {}
    for (mode, stage), rs in sorted(groups.items()):
        vals = {m: [float(r[m]) for r in rs] for m in METRICS}
        score[(mode, stage)] = (statistics.mean(vals["bal_acc"]), -statistics.mean(vals["val_loss"]))
        lines.append("| " + " | ".join([mode, stage, ",".join(r["seed"] for r in rs)] +
                                       [mean_std(vals[m]) for m in METRICS]) + " |")
    ref_lines = ["| reference | val acc | val balanced acc |", "|---|---|---|"]
    ref_lines += [f"| {name} | {acc:.3f} | {bal:.3f} |" for name, acc, bal in REFERENCES]
    best = max(score, key=lambda k: score[k])
    best_rows = groups[best]
    per_run = ["| run_id | best epoch / run | val loss | acc | bal acc | AUC | recall st / wa | confusion [[st→st, st→wa], [wa→st, wa→wa]] |",
               "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        per_run.append(f"| {r['run_id']} | {r['best_epoch']} / {r['epochs_run']} | {float(r['val_loss']):.4f} | "
                       f"{float(r['acc']):.3f} | {float(r['bal_acc']):.3f} | {float(r['roc_auc']):.3f} | "
                       f"{float(r['recall_standing']):.3f} / {float(r['recall_walking']):.3f} | "
                       f"[[{r['cm_st_st']}, {r['cm_st_wa']}], [{r['cm_wa_st']}, {r['cm_wa_wa']}]] |")

    obs = ["| run_id | val loss epoch 1 -> last | train loss epoch 1 -> last | max val AUC (epoch) | "
           "max val bal acc (epoch) |", "|---|---|---|---|---|"]
    for r in rows:
        with (EXP / "curves" / f"{r['run_id']}.csv").open(newline="") as f:
            c = list(csv.DictReader(f))
        auc = max(c, key=lambda x: float(x["val_auc"]))
        bal = max(c, key=lambda x: float(x["val_bal_acc"]))
        obs.append(f"| {r['run_id']} | {float(c[0]['val_loss']):.4f} -> {float(c[-1]['val_loss']):.4f} | "
                   f"{float(c[0]['train_loss']):.4f} -> {float(c[-1]['train_loss']):.4f} | "
                   f"{float(auc['val_auc']):.3f} ({auc['epoch']}) | {float(bal['val_bal_acc']):.3f} ({bal['epoch']}) |")
    n_first = sum(r["best_epoch"] == "1" for r in rows)

    md = [
        "# Experiment summary (train/val only; no test evaluation)",
        "",
        f"Source: `experiments/results.csv` ({len(rows)} runs), curves in `experiments/curves/`. "
        f"Val split: {best_rows[0]['n_val']} images (25 standing, 17 walking); train: {best_rows[0]['n_train']}. "
        "Metrics are at the best-val-loss epoch of each run, threshold 0.5. Mean ± sample std over seeds.",
        "",
        "## Mean over seeds per mode and stage",
        "",
        *lines,
        "",
        "## Reference baselines on the same val split",
        "",
        *ref_lines,
        "",
        f"## Best config: mode `{best[0]}`, stage `{best[1]}`",
        "",
        "Chosen by the highest mean val balanced accuracy (ties: lower mean val loss). "
        "Curves: `outputs/figures/curves_best.png` (not committed).",
        "",
        "## All runs",
        "",
        *per_run,
        "",
        "## Observation: val loss is lowest at epoch 1",
        "",
        f"In {n_first} of {len(rows)} runs the best val loss is at epoch 1, and early stopping (patience 7) ends the "
        "run at epoch 8. Val loss rises after epoch 1 while train loss falls, so the selected checkpoints are close to "
        "the starting point; finetune runs start from those epoch-1 head checkpoints. Val AUC and balanced accuracy "
        "at later epochs (below, from the per-epoch curves; not used for selection) are reported for diagnosis only.",
        "",
        *obs,
        "",
    ]
    args.out.write_text("\n".join(md))
    log.info("\n".join(md))

    fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in best_rows:
        with (EXP / "curves" / f"{r['run_id']}.csv").open(newline="") as f:
            c = list(csv.DictReader(f))
        ep = [int(x["epoch"]) for x in c]
        for ax, key in ((ax_l, "loss"), (ax_a, "acc")):
            line, = ax.plot(ep, [float(x[f"train_{key}"]) for x in c], "--", label=f"seed {r['seed']} train")
            ax.plot(ep, [float(x[f"val_{key}"]) for x in c], "-", color=line.get_color(), label=f"seed {r['seed']} val")
            ax.axvline(int(r["best_epoch"]), color=line.get_color(), alpha=0.3)
    ax_l.set(title="loss (weighted BCE)", xlabel="epoch")
    ax_a.set(title="accuracy (train: augmented batches)", xlabel="epoch")
    for ax in (ax_l, ax_a):
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle(f"Best config: mode {best[0]}, stage {best[1]} (vertical lines: best epoch)")
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=110)
    log.info("wrote %s and %s", args.out.relative_to(ROOT), args.figure.relative_to(ROOT))


if __name__ == "__main__":
    main()
