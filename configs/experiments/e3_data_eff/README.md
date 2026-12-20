# E3 data efficiency (#20)

ResNet-50, SmallCNN and the equivariant CNN (D4) trained on 10, 25 and 50 % of the training set. The subsets are
nested and stratified (`frac_rank` in `split_v1`). Validation and test stay full. The 100 % points are the
`model_family` runs, and the classical curves (XGBoost, SVM) come from #24.

**Epoch rule.** An epoch on 10 % of the data has ten times fewer optimizer steps. With the normal epoch limit, the small
subsets would be trained for far fewer steps, and the curve would mix "less data" with "less training". So
`max_epochs`, `early_stopping_patience` and `warmup_epochs` are all multiplied by `min(1 / fraction, 4)`:

| fraction | factor | ResNet-50 epochs | SmallCNN / escnn epochs | patience | warm-up | max. steps vs 100 % |
|---:|---:|---:|---:|---:|---:|---:|
| 10 % | 4 (capped) | 120 | 240 | 32 | 4 | about 40 % |
| 25 % | 4 | 120 | 240 | 32 | 4 | about 100 % |
| 50 % | 2 | 60 | 120 | 16 | 2 | about 100 % |

The cap keeps the 10 % runs affordable, because every epoch also evaluates the full validation set. If a 10 % run has its
best epoch close to the limit, it may be undertrained: check `best_epoch` in `train_summary.json`.

All other hyperparameters are the tuned full-data values and were not re-tuned per fraction.
