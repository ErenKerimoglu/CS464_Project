# E4 class imbalance

The three variants inherit the tuned ResNet-50 recipe, full training split, and
rotation/flip augmentation. The existing `model_family/resnet50` runs provide
the plain cross-entropy baseline. Weighted cross-entropy uses inverse class
frequency. Focal loss uses gamma 2 and inverse-frequency alpha. Oversampling
keeps ordinary cross-entropy and balances class sampling in expectation.

With the processed Galaxy10 DECaLS dataset attached, put this command list in
the Kaggle or Colab runner:

```python
RUN_CMDS = [
    f"python scripts/train.py --config configs/experiments/e4_imbalance/{method}.yaml "
    f"--seed {seed} --set data.in_memory=true"
    for method in ("resnet50_wce", "resnet50_focal", "resnet50_oversample")
    for seed in (0, 1, 2)
]
```

Once all nine runs are available alongside the three baseline runs, generate
the E4 table and heatmap from the repository root:

```sh
python scripts/report_imbalance.py
```

`results/tables/e4_imbalance_summary.csv` contains test means and sample standard
deviations across seeds, recall for the three rarest classes in the frozen
training split, and paired 95% bootstrap intervals for macro-F1 differences
against cross-entropy. The intervals resample test galaxies and keep the three
seed pairs fixed. The heatmap shows all ten test recalls averaged across seeds.
