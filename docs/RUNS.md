# Run registry

Add a row **before** you start a run, and update `status` when it finishes. This prevents duplicate runs and spreads
the GPU quota across accounts (PROJECT_PLAN §7). Maintained by everyone, set up in #10.

| experiment | run_name | seeds | owner | platform / account | status | checkpoint location | commit |
|------------|----------|-------|-------|--------------------|--------|---------------------|--------|
| smoke | small_cnn (#6; 1 epoch, 10 % data) | 0 | Berkay | Kaggle / berkay | done | not kept (smoke test) | e004b4e |
| smoke | resnet50, convnext_tiny, vit_small (#12; 2 epochs, 100 % data) | 0 | Berkay | Kaggle / berkay | done | not kept (smoke test) | e004b4e |
| prelim | resnet50_rotflip, resnet50_none (30 epochs max, 100 % data) + test rotation sweep, 24 angles (#23) | 0 | Eren | Colab (free T4) / eren | done | Eren's Drive: `CS464_galaxy/checkpoints/prelim/resnet50_{rotflip,none}/seed0/` | 6db5495 |
| prelim | convnext_tiny_rotflip, vit_small_rotflip, small_cnn_rotflip (default recipe, 100 % data) | 0 | Eren (for #42, on behalf of Berkay / Eftelya / Ege) | Colab (free T4) / eren | done | Eren's Drive: `CS464_galaxy/checkpoints/prelim/<run_name>/seed0/` | e985ba9 |
| baselines_classical | logreg_hog_color, xgboost_hog_color (default params, untuned, no morphology) | 0 | Eren (for #42, on behalf of Yunus) | Colab / eren | done | no checkpoint (refit from `data/features` cache) | e985ba9 |
| baselines_classical | logreg, svm_rbf, xgboost (50-trial Optuna, all features); XGBoost 3 seeds + feature ablation | 0 / 0,1,2 | Yunus | local Windows / CPU | done | no checkpoint (refit from `data/features` cache) | eedfc86 |
| baselines_classical | classical test rotation sweep; 24 angles for HOG-only XGBoost, 90° steps for morphology-based runs (#24) | 0 / 0,1,2 | Yunus | local Windows / CPU | done | no checkpoint (refit from `data/features` cache) | 1a44ee5 |
| e3_data_eff | xgboost and svm_rbf, 10/25/50/100 % nested train fractions (#24) | 0,1,2 / 0 | Yunus | local Windows / CPU | done | no checkpoint (refit from `data/features` cache) | 1a44ee5 |
| tuning | small_cnn, resnet50, vit_small, convnext_tiny: Optuna studies, 15 trials x 8 epochs on 50 % of the train split, val macro-F1 (#15) | 0 | Berkay | Kaggle / berkay | done | no checkpoints (trial runs are deleted); studies committed in `results/optuna/<model>.db` | 59d0eae |
| model_family | small_cnn, resnet50, convnext_tiny, vit_small: tuned configs from #15, 100 % data, `rotflip` (#19) | 0, 1, 2 | Berkay | Kaggle / berkay | done (12/12) | Kaggle dataset `berkay63/galaxy10-checkpoints` (ask Berkay for access, then add it as a notebook input): `model_family/<model>/seed<k>/best.pt` only (12 files, no `last.pt`). Attach it as input and set `GALAXY_CKPT_DIR=/kaggle/input/galaxy10-checkpoints` | cec6a24 |
| smoke | ResNet-50 weighted CE and escnn D4 width 32 (#18, #13; 1 epoch, 10% training data) | 0 | Eftelya | Ubuntu WSL / RTX 4060 Laptop | done | Separate WSL checkouts under `checkpoints/smoke/` | 85522ef / cebd709 |
| e4_imbalance | resnet50_wce, resnet50_focal, resnet50_oversample (#18) | 0, 1, 2 | Eftelya | Kaggle / eftelyaa, T4 | done (9/9, evaluation and report recovered) | [Training notebook](https://www.kaggle.com/code/eftelyaa/cs464-e4-imbalance) v2, `checkpoints/e4_imbalance/`; [evaluation archive](https://www.kaggle.com/code/eftelyaa/cs464-e4-recovery) v3 | 7c4eea0 |
| e2_transfer | resnet50_linear, vit_small_linear (20 ep), resnet50_scratch, vit_small_scratch (60 ep); full fine-tuning arm = `model_family` (#21) | 0, 1, 2 | Berkay | Kaggle / berkay | done (12/12) | Kaggle notebook Output `checkpoints/e2_transfer/<run_name>/seed<k>/` (not needed by other experiments) | be43348 |
| escnn_group_selection | escnn_d4 and escnn_c8, width 32, 15 epochs (#13) | 0 | Eftelya | Kaggle / eftelyaa, T4 | done (D4 selected on validation) | [Group selection notebook](https://www.kaggle.com/code/eftelyaa/cs464-escnn-group-selection) v1 | 5a968b7 |
| tuning | escnn_d4, 12 Optuna trials, 15 epochs, 50% of training split (#13) | 0 | Eftelya | Kaggle / eftelyaa, T4 | done (4 complete, 8 pruned) | [Tuning notebook](https://www.kaggle.com/code/eftelyaa/cs464-escnn-d4-tuning) v1 | 5a968b7 |
| model_family / e1_orientation | escnn_d4 with rotflip and escnn_d4_none (#13) | 0, 1, 2 | Eftelya | Kaggle / eftelyaa, T4 | done (6/6) | [Tuning notebook](https://www.kaggle.com/code/eftelyaa/cs464-escnn-d4-tuning) v1 for rotflip seed 0; [final notebook](https://www.kaggle.com/code/eftelyaa/cs464-escnn-d4-final) v1 for the other five | 5a968b7 |
| debug | small_cnn (runner dry run, #10, example row) | 0 | Ege | Kaggle / egeural | planned | Kaggle output of `kaggle-runner` v1 → `checkpoints/debug/small_cnn/seed0/` | – |
| e3_data_eff | small_cnn and resnet50 on 10/25/50 % of the training set, tuned configs, `rotflip` (#20) | 0, 1, 2 | Ege | Kaggle / egeural | not run (E3 skipped before the 22 Dec results freeze) | `notebooks/kaggle_e3.ipynb` (`PART = "cnn"`), Output `checkpoints/e3_data_eff/` | – |
| e3_data_eff | escnn_d4 on 10/25/50 % of the training set (#20) | 0 | Ege | Kaggle / egeural | not run (E3 skipped before the 22 Dec results freeze) | `notebooks/kaggle_e3.ipynb` (`PART = "escnn"`), Output `checkpoints/e3_data_eff/` | – |
| e1_orientation | evaluation only: TTA-8 + 24-angle sweep of the 12 model_family checkpoints, TTA-8 sweep (0–75°) of resnet50 (#17, #23; session A of `docs/E1_RUNBOOK.md`) | 0, 1, 2 | Eren | Kaggle / eren (notebook version 3) | results merged (#58) | no new checkpoints. Copy of the 12 model_family `best.pt` files, shared with the team: Kaggle dataset `erenkerimoglu/galaxy10-checkpoints-e1` (see *Shared checkpoints* below) | 3835b17 |
| e1_orientation | resnet50_none, convnext_tiny_none: tuned configs from #15, 100 % data, `none` policy, + TTA-8 and sweeps (#17; session B) | 0, 1, 2 | Eren | Kaggle / eren | results merged (#59) | `best.pt`: Kaggle dataset `erenkerimoglu/galaxy10-checkpoints-e1-runs`, shared with the team (see *Shared checkpoints* below). `last.pt`: Eren's notebook E1 session B, Output | 61eb1ee |
| e1_orientation | vit_small_none, resnet50_d4 + TTA-8 and sweeps (#17; session C, optional) | 0, 1, 2 | Eren | Kaggle / eren | results merged (#62) | `best.pt`: Kaggle dataset `erenkerimoglu/galaxy10-checkpoints-e1-runs`, shared with the team (see *Shared checkpoints* below). `last.pt`: Eren's notebook E1 session C, Output | 18a296d |

Status values: `planned` · `running` · `done` · `failed (reason)` · `results merged (#PR)`.

* **seeds:** `0,1,2` for a full batch. Use one row per batch, not one per seed.
* **checkpoint location:** where `best.pt` / `last.pt` can be found later. Kaggle: *notebook name + version* (the
  `checkpoints/` folder of its Output). Colab: `Drive/<DRIVE_DIR>/checkpoints/...` and whose Drive it is. Shared runs
  (#13, #19): the team checkpoint dataset.
* **commit:** the short hash the runner prints (`running commit ...`). It is also stored in every `eval_*.json`.

## E4 training logs

The nine E4 run directories contain training logs and summaries recovered
from the [original Kaggle training notebook's stdout](https://www.kaggle.com/code/eftelyaa/cs464-e4-imbalance).
Epoch indices are zero-based, following the trainer's CSV format. Metrics,
learning rates and durations retain the precision printed in stdout. Summary
times are converted from rounded minutes to seconds. Peak GPU memory was
unavailable. The original test accuracy and macro-F1 printed for each run
match the committed E4 evaluations at stdout precision.

## Shared checkpoints (evaluation-only experiments: E5 #22, E6 #25, ...)

Two private Kaggle datasets hold `best.pt` files. Both are shared **by username** with every team member (viewer), so
they appear under *Add Input → Datasets → Shared with you*. Link sharing does not work for this: a dataset shared
only by link cannot be attached as a notebook input.

| dataset | contents (`<experiment>/<run>/seed<k>/best.pt`, seeds 0/1/2) |
|---|---|
| `erenkerimoglu/galaxy10-checkpoints-e1` | `model_family/{small_cnn,resnet50,convnext_tiny,vit_small}`: 12 files, same as `berkay63/galaxy10-checkpoints` |
| `erenkerimoglu/galaxy10-checkpoints-e1-runs` | `e1_orientation/{resnet50_none,convnext_tiny_none,vit_small_none,resnet50_d4}`: 12 files |

The scripts read checkpoints from one root, `$GALAXY_CKPT_DIR/<experiment>/<run>/seed<k>/best.pt`. Attach the datasets
you need, then run this cell in the runner notebook **after** the setup cell and before the evaluation commands.
It links every attached `best.pt` into one folder and points `GALAXY_CKPT_DIR` there. The folder is in `/tmp`, so the
checkpoints are not copied into the notebook's Output.

```python
import glob, os
from pathlib import Path

CKPT = Path("/tmp/galaxy_ckpt")
for p in glob.glob("/kaggle/input/**/seed*/best.pt", recursive=True):
    dst = CKPT.joinpath(*Path(p).parts[-4:])           # <experiment>/<run>/seed<k>/best.pt
    if not dst.exists():                              # the same run in two datasets: keep the first
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(p, dst)
os.environ["GALAXY_CKPT_DIR"] = str(CKPT)             # inherited by every command started after this cell
for run in sorted({q.parent.parent for q in CKPT.glob("*/*/seed*/best.pt")}):
    print(f"{run.relative_to(CKPT)}: {len(list(run.glob('seed*/best.pt')))} seeds")
```

Then evaluate as usual, e.g. `python scripts/evaluate.py --run-dir results/runs/e1_orientation/resnet50_none/seed0 --eval test`.

## Input pipeline throughput (#9, Kaggle Tesla T4, 4 CPUs, batch 64)
| setting | loader only | loader + GPU preprocess | preprocess only |
|---------|------------:|------------------------:|----------------:|
| rotflip → 224, memmap, 4 workers | 5154 | 4953 | 11393 img/s |
| rotflip → 224, in RAM, 2 workers | 4581 | 4557 | 11367 img/s |
| rotflip → 224, in RAM, 4 workers | 5496 | **5218** | 11339 img/s |
| none → 224, in RAM, 4 workers | 5569 | 5021 | 17659 img/s |
| rotflip → 128, in RAM, 4 workers | 5473 | 5218 | 13511 img/s |

About 5000 img/s ≫ the 1500 target and far above what any of our models trains at, so **the input pipeline is never the
bottleneck**. Defaults are fine: `num_workers: 4`; `in_memory: true` gains about 5 % on Kaggle.

## Smoke-test / cost measurements
| model | input | batch | time / epoch (T4, AMP) | peak memory | val acc / macro-F1 | measured by |
|-------|-------|-------|------------------------|-------------|--------------------|-------------|
| small_cnn | 128 | 64 | 11 s (on 10 % of the data) | 1.29 GB | 0.265 / 0.151 (1 epoch, 10 % data) | Berkay, #6 |
| resnet50 | 224 | 64 | 55 s | 3.31 GB | 0.851 / 0.833 (2 epochs) | Berkay, #12 |
| convnext_tiny | 224 | 64 | 75 s (63 s after the first epoch) | 4.58 GB | 0.844 / 0.817 (2 epochs) | Berkay, #12 |
| vit_small | 224 | 64 | 43 s | 2.62 GB | 0.839 / 0.816 (2 epochs) | Berkay, #12 |

Single Kaggle T4, `rotflip`, `data.in_memory=true`, commit e004b4e, seed 0. Time per epoch is the mean over the 2
epochs (full-data models: 192 steps/epoch); the first ConvNeXt epoch includes cuDNN autotuning. Peak memory is
`peak_mem_gb` of `train_summary.json` at batch 64. All three pretrained backbones are far above the 60 % val-accuracy
bar after 2 epochs. The largest batch size that fits a T4 was not measured: at batch 64 the peak is at most 4.6 GB of
the 15 GB, so 128 should fit for all three.

## escnn model benchmark

Ubuntu WSL, Python 3.12, PyTorch 2.11.0+cu128, NVIDIA GeForce RTX 4060 Laptop
GPU. Synthetic batch of 32 at each model's configured resolution. Timings
include the forward pass, cross-entropy and backward pass in FP32. Medians
use 20 measured iterations after five warm-up iterations.

| Model | Input | Parameters | Forward/backward (ms) |
|---|---:|---:|---:|
| SmallCNN | 128 px | 1,175,786 | 48.080 |
| escnn D4, width 32 | 129 px | 1,388,491 | 389.410 |
| escnn C8, width 32 | 129 px | 1,388,491 | 390.283 |

Reproduce with `python scripts/benchmark_equivariance.py`. These timings
exclude data loading and optimizer updates.

For the #13 smoke run, width-32 D4 trained on 1,238 images (10% of the training
split), with AMP and a batch size of 32. The first training epoch, including
validation, took 56.9 seconds and peaked at 3.586 GB of allocated GPU memory.
