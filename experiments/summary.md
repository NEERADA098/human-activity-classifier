# Experiment summary (train/val only; no test evaluation)

Source: `experiments/results.csv` (12 runs), curves in `experiments/curves/`. Val split: 42 images (25 standing, 17 walking); train: 167. Metrics are at the best-val-loss epoch of each run, threshold 0.5. Mean ± sample std over seeds.

## Mean over seeds per mode and stage

| mode | stage | seeds | acc | bal_acc | roc_auc | val_loss | recall_standing | recall_walking | f1_standing | f1_walking | best_epoch | epochs_run | sec_per_epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| crop | finetune | 42,43,44 | 0.571 ± 0.041 | 0.577 ± 0.048 | 0.645 ± 0.024 | 0.870 ± 0.038 | 0.547 ± 0.023 | 0.608 ± 0.090 | 0.603 ± 0.030 | 0.533 ± 0.059 | 1.000 ± 0.000 | 8.000 ± 0.000 | 1.777 ± 0.021 |
| crop | head | 42,43,44 | 0.587 ± 0.036 | 0.609 ± 0.059 | 0.659 ± 0.031 | 0.787 ± 0.015 | 0.493 ± 0.061 | 0.725 ± 0.180 | 0.587 ± 0.008 | 0.581 ± 0.085 | 1.000 ± 0.000 | 8.000 ± 0.000 | 1.640 ± 0.017 |
| full | finetune | 42,43,44 | 0.540 ± 0.036 | 0.544 ± 0.061 | 0.587 ± 0.054 | 0.988 ± 0.131 | 0.520 ± 0.069 | 0.569 ± 0.189 | 0.573 ± 0.015 | 0.491 ± 0.111 | 1.000 ± 0.000 | 8.000 ± 0.000 | 1.900 ± 0.148 |
| full | head | 42,43,44 | 0.500 ± 0.063 | 0.514 ± 0.087 | 0.580 ± 0.044 | 0.848 ± 0.046 | 0.440 ± 0.040 | 0.588 ± 0.212 | 0.512 ± 0.012 | 0.478 ± 0.128 | 1.000 ± 0.000 | 8.000 ± 0.000 | 1.797 ± 0.168 |

## Reference baselines on the same val split

| reference | val acc | val balanced acc |
|---|---|---|
| always standing | 0.595 | 0.500 |
| box width/height logistic regression | 0.571 | 0.518 |

## Best config: mode `crop`, stage `head`

Chosen by the highest mean val balanced accuracy (ties: lower mean val loss). Curves: `outputs/figures/curves_best.png` (not committed).

## All runs

| run_id | best epoch / run | val loss | acc | bal acc | AUC | recall st / wa | confusion [[st→st, st→wa], [wa→st, wa→wa]] |
|---|---|---|---|---|---|---|---|
| full_head_s42 | 1 / 8 | 0.8998 | 0.429 | 0.416 | 0.532 | 0.480 / 0.353 | [[12, 13], [11, 6]] |
| full_finetune_s42 | 1 / 8 | 1.1239 | 0.500 | 0.476 | 0.527 | 0.600 / 0.353 | [[15, 10], [11, 6]] |
| full_head_s43 | 1 / 8 | 0.8352 | 0.548 | 0.582 | 0.591 | 0.400 / 0.765 | [[10, 15], [4, 13]] |
| full_finetune_s43 | 1 / 8 | 0.9765 | 0.571 | 0.593 | 0.602 | 0.480 / 0.706 | [[12, 13], [5, 12]] |
| full_head_s44 | 1 / 8 | 0.8096 | 0.524 | 0.544 | 0.619 | 0.440 / 0.647 | [[11, 14], [6, 11]] |
| full_finetune_s44 | 1 / 8 | 0.8631 | 0.548 | 0.564 | 0.633 | 0.480 / 0.647 | [[12, 13], [6, 11]] |
| crop_head_s42 | 1 / 8 | 0.8040 | 0.548 | 0.545 | 0.638 | 0.560 / 0.529 | [[14, 11], [8, 9]] |
| crop_finetune_s42 | 1 / 8 | 0.9143 | 0.548 | 0.545 | 0.631 | 0.560 / 0.529 | [[14, 11], [8, 9]] |
| crop_head_s43 | 1 / 8 | 0.7831 | 0.619 | 0.661 | 0.694 | 0.440 / 0.882 | [[11, 14], [2, 15]] |
| crop_finetune_s43 | 1 / 8 | 0.8511 | 0.619 | 0.633 | 0.673 | 0.560 / 0.706 | [[14, 11], [5, 12]] |
| crop_head_s44 | 1 / 8 | 0.7749 | 0.595 | 0.622 | 0.645 | 0.480 / 0.765 | [[12, 13], [4, 13]] |
| crop_finetune_s44 | 1 / 8 | 0.8450 | 0.548 | 0.554 | 0.631 | 0.520 / 0.588 | [[13, 12], [7, 10]] |

## Observation: val loss is lowest at epoch 1

In 12 of 12 runs the best val loss is at epoch 1, and early stopping (patience 7) ends the run at epoch 8. Val loss rises after epoch 1 while train loss falls, so the selected checkpoints are close to the starting point; finetune runs start from those epoch-1 head checkpoints. Val AUC and balanced accuracy at later epochs (below, from the per-epoch curves; not used for selection) are reported for diagnosis only.

| run_id | val loss epoch 1 -> last | train loss epoch 1 -> last | max val AUC (epoch) | max val bal acc (epoch) |
|---|---|---|---|---|
| full_head_s42 | 0.8998 -> 1.0943 | 0.7854 -> 0.1841 | 0.659 (7) | 0.653 (7) |
| full_finetune_s42 | 1.1239 -> 1.4066 | 0.6039 -> 0.0860 | 0.654 (8) | 0.635 (7) |
| full_head_s43 | 0.8352 -> 1.1846 | 0.7538 -> 0.1995 | 0.666 (8) | 0.582 (1) |
| full_finetune_s43 | 0.9765 -> 1.4068 | 0.5651 -> 0.1060 | 0.718 (6) | 0.653 (6) |
| full_head_s44 | 0.8096 -> 1.0715 | 0.7921 -> 0.2371 | 0.656 (7) | 0.594 (6) |
| full_finetune_s44 | 0.8631 -> 1.3056 | 0.6303 -> 0.1171 | 0.689 (5) | 0.662 (5) |
| crop_head_s42 | 0.8040 -> 1.1136 | 0.7991 -> 0.2175 | 0.727 (7) | 0.613 (2) |
| crop_finetune_s42 | 0.9143 -> 1.2442 | 0.6557 -> 0.0846 | 0.736 (8) | 0.625 (8) |
| crop_head_s43 | 0.7831 -> 1.0819 | 0.7551 -> 0.2529 | 0.751 (7) | 0.661 (1) |
| crop_finetune_s43 | 0.8511 -> 1.2506 | 0.5824 -> 0.1176 | 0.786 (7) | 0.654 (5) |
| crop_head_s44 | 0.7749 -> 1.0554 | 0.7969 -> 0.2369 | 0.753 (7) | 0.674 (8) |
| crop_finetune_s44 | 0.8450 -> 1.1932 | 0.6469 -> 0.1656 | 0.739 (8) | 0.671 (5) |
