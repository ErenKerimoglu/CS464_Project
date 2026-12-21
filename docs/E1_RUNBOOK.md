# E1 runbook: orientation experiments on Kaggle (#17, #23)

**Ready-made notebooks:** `notebooks/kaggle_e1_session_a.ipynb` and `notebooks/kaggle_e1_session_b.ipynb` are the
Kaggle runner with everything below prefilled: import one, do the setup in its first cell, and commit it. Session A
also finds the checkpoint dataset wherever Kaggle mounts it. The `RUN_CMDS` below are for the plain
`notebooks/kaggle_runner.ipynb` (cell 4). Add or update the rows in `docs/RUNS.md` before each session starts.

**Import by link** (the repo is public, so no download and no GitHub token are needed): kaggle.com → **Create → New
Notebook** → **File → Import Notebook** → **GitHub** → paste the notebook's GitHub URL, e.g.
`https://github.com/ErenKerimoglu/CS464_Project/blob/main/notebooks/kaggle_e1_session_a.ipynb`. Then set **GPU T4 x1**, **Internet On**, and add the inputs.

| session | what | GPU time (T4, estimated) | needs |
|---|---|---:|---|
| A | TTA-8 + rotation sweeps of the 12 model-family checkpoints (no training) | ~1.5 h | Berkay's `galaxy10-checkpoints` dataset as a 2nd input |
| B | train `resnet50_none` + `convnext_tiny_none` (3 seeds each), then their TTA-8 + sweeps | ~3.5 h | nothing extra |
| C *(optional)* | `vit_small_none` and `resnet50_d4` (3 seeds each) + evaluations | ~2.5 h | nothing extra |

Sessions A and B are independent: run them in parallel on two accounts if possible.

Training times come from the model-family runs (ResNet-50 23 min, ConvNeXt-T 30 min, ViT-S 20 min per seed, all on a
T4). Without augmentation the models overfit sooner, so early stopping should end the runs earlier. Evaluations run in
fp32 with deterministic kernels, so re-running them gives byte-identical JSON. A TTA-8 test evaluation takes about 1
min per run, and a 24-angle sweep about 3 min.

**TTA sweeps use `--angles 0:90:15` only.** TTA-8 averages over the 8 dihedral views, so its predictions repeat
exactly every 90° (`tests/test_tta_rotation.py` checks this). `scripts/aggregate_results.py` repeats the six angles to
the full circle. This cuts the TTA sweep cost by 4×.

## Session A: evaluations of the existing model-family checkpoints

Add Berkay's checkpoint dataset as a second input. The link is in `docs/RUNS.md`, row `model_family`. Open it while
logged in to Kaggle, then go to **Input → + Add Input**. Its files then live under
`/kaggle/input/galaxy10-checkpoints/model_family/<model>/seed<k>/best.pt`. If Kaggle mounts it elsewhere, fix `CK`
below; the first command lists the folder, so a wrong path fails right away.

```python
CK = "GALAXY_CKPT_DIR=/kaggle/input/galaxy10-checkpoints"
RUN_CMDS = [
    "ls /kaggle/input/galaxy10-checkpoints/model_family/*/",
    # TTA-8 on the plain test set, all 12 runs (#17)
    f'for r in results/runs/model_family/*/seed*; do {CK} python scripts/evaluate.py --run-dir "$r" --eval test --tta8 --set data.in_memory=true || exit 1; done',
    # rotation sweep, 24 angles, all 12 runs (#23)
    f'{CK} python scripts/run_rotation_sweep.py --runs "results/runs/model_family/*/seed*" --name sweep_model_family --set data.in_memory=true',
    # TTA-8 sweep for the reference model (90°-periodic: 6 angles are enough)
    f'{CK} python scripts/run_rotation_sweep.py --runs "results/runs/model_family/resnet50/seed*" --tta8 --angles 0:90:15 --name sweep_model_family_tta --set data.in_memory=true',
    "python scripts/aggregate_results.py",
]
```

## Session B: no-augmentation runs (core E1a)

```python
RUN_CMDS = [
    *[f"python scripts/train.py --config configs/experiments/e1_orientation/{m}_none.yaml --seed {s} --set data.in_memory=true"
      for m in ("resnet50", "convnext_tiny") for s in (0, 1, 2)],
    'for r in results/runs/e1_orientation/*/seed*; do python scripts/evaluate.py --run-dir "$r" --eval test --tta8 --set data.in_memory=true || exit 1; done',
    'python scripts/run_rotation_sweep.py --runs "results/runs/e1_orientation/*/seed*" --name sweep_e1_none --set data.in_memory=true',
    'python scripts/run_rotation_sweep.py --runs "results/runs/e1_orientation/resnet50_none/seed*" --tta8 --angles 0:90:15 --name sweep_e1_none_tta --set data.in_memory=true',
    "python scripts/aggregate_results.py",
]
```

If the session dies, start a new version with `RESUME_FROM` set to the previous version's output. Add `--resume` to
the training commands: an interrupted seed continues from `last.pt`, and a finished seed is only re-evaluated, not
retrained. Without `--resume`, `train.py` refuses to start when `last.pt` exists. The sweep script skips result files
that already exist; `evaluate.py` simply recomputes them.

## Session C (optional): exact D4 augmentation, ViT-S without augmentation

Use `notebooks/kaggle_e1_session_c.ipynb` (input: `galaxy10-decals-processed-v1` only). It trains `resnet50_d4` first
(the test of the interpolation explanation), then `vit_small_none`, 3 seeds each, followed by TTA-8 and the 24-angle
sweep for both. About 2.5-3 h.

## escnn D4 follow-up (#13)

Use the [private Kaggle evaluation notebook](https://www.kaggle.com/code/eftelyaa/cs464-escnn-e1-evaluation).
Its inputs are the shared processed DECaLS dataset and the two D4 checkpoint notebooks listed in
`RUNS.md`. It verifies the dataset against the repository split and evaluates the six existing
checkpoints (three seeds each for `rotflip` and `none`) with TTA-8 and at 24 angles from 0° to 345°.

Download `escnn_e1_results.zip` and extract it at the repository root. Verify that all six runs have
`test_tta8` and all 24 angle evaluations. Compare `test_rot000` with the original `test` for each seed
and report the TTA-8 delta. Then run `python scripts/aggregate_results.py` to regenerate the summary
and headline figure, and `python scripts/aggregate_results.py --check` to validate the artifacts.

## After each session

1. Download `results_export.zip` from the version's **Output**. Unzip it over the repo root on a branch, and run
   `python scripts/aggregate_results.py`. Then commit `results/runs`, `results/tables` and `results/figures`. The
   notebook prints these steps.
2. Upload the new checkpoints (`/kaggle/working/checkpoints/e1_orientation/...`, `best.pt` only) to the team
   checkpoint dataset, or keep the notebook version. Write the location in `docs/RUNS.md`.
3. Significance for the report (ResNet-50):

   ```bash
   python scripts/aggregate_results.py --compare model_family/resnet50 e1_orientation/resnet50_none            # augmentation
   python scripts/aggregate_results.py --compare model_family/resnet50 model_family/resnet50 --eval test_tta8 --eval-b test   # TTA on rot/flip
   python scripts/aggregate_results.py --compare e1_orientation/resnet50_none e1_orientation/resnet50_none --eval test_tta8 --eval-b test
   ```

Outputs: `results/tables/e1_table.md` (E1a), `results/tables/e1_rotation.md` (E1b summary) and
`results/figures/e1/accuracy_vs_angle.{pdf,png}` (headline figure). The figure gets the escnn (#13) and classical
(#24) curves as soon as their sweeps are committed.
