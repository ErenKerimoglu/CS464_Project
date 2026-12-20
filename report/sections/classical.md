<!-- Draft (#24, owner: Yunus). Results are generated from `results/runs/` and summarized in
     `results/tables/classical_orientation.csv` and `classical_data_efficiency.csv`. -->

# Classical models: orientation and data efficiency

## Method

The classical baselines are Logistic Regression, RBF SVM, and XGBoost using HOG, color, and morphology features. This
study evaluates the tuned configurations from #14. For the rotation sweep, each model is refit with its existing
tuned parameters because the baseline runs retain predictions and metrics rather than serialized estimators. The
0° predictions are checked against the saved clean-test predictions before recording the sweep.

The 256 × 256 test images are rotated and center-cropped to 180 × 180, matching the deep-model geometry. HOG-only
XGBoost is evaluated at 0°, 15°, …, 345°; models using morphology (the full-feature Logistic Regression, RBF SVM,
and XGBoost, plus morphology-only XGBoost) are evaluated at 0°, 90°, 180°, and 270° because morphology extraction
is especially expensive on the available CPU. The feature-group variants help identify which groups drive
orientation sensitivity.

For data efficiency, tuned XGBoost and SVM models use the same nested training subsets at 10%, 25%, 50%, and 100%.
XGBoost is repeated across seeds 0–2; SVM uses seed 0.

## Feature-group baseline (#14)

XGBoost's three-seed test macro-F1 is highest with all feature groups. Among the individual groups, morphology
outperforms color and HOG:

| features | validation macro-F1 | test macro-F1 |
|---|---:|---:|
| HOG | 0.464 ± 0.005 | 0.478 ± 0.001 |
| color | 0.513 ± 0.004 | 0.491 ± 0.006 |
| morphology | 0.522 ± 0.004 | 0.521 ± 0.002 |
| all | 0.683 ± 0.005 | 0.652 ± 0.007 |

Values are mean ± standard deviation over three seeds from `results/tables/baselines_classical_feature_ablation.csv`.
For the HOG-containing rows, PCA retained 490 components and explained 95.0% of the variance.

## Data efficiency

Test macro-F1 rises with training fraction for both models. XGBoost reaches the full-data SVM score with 25% of the
training set, and is ahead of SVM at every matched fraction:

| training fraction | XGBoost test macro-F1 | RBF SVM test macro-F1 |
|---:|---:|---:|
| 10% | 0.558 ± 0.005 | 0.453 |
| 25% | 0.615 ± 0.003 | 0.505 |
| 50% | 0.633 ± 0.003 | 0.532 |
| 100% | 0.652 ± 0.007 | 0.587 |

XGBoost values are mean ± standard deviation over three seeds; SVM has one seed. Values come from
`results/tables/classical_data_efficiency.csv`.

## Orientation robustness (#24)

Accuracy is averaged across seeds at each angle, then across the sampled angles for each model. The full-feature
models and morphology-only XGBoost use four right-angle checks; HOG-only XGBoost uses the full 15° sweep.

| model | sampled angles | 0° accuracy | mean accuracy | minimum accuracy |
|---|---|---:|---:|---:|
| Logistic Regression, all features | 0°, 90°, 180°, 270° | 0.615 | 0.621 | 0.613 |
| RBF SVM, all features | 0°, 90°, 180°, 270° | 0.653 | 0.653 | 0.646 |
| XGBoost, all features | 0°, 90°, 180°, 270° | 0.701 | 0.702 | 0.700 |
| XGBoost, HOG only | 0°, 15°, …, 345° | 0.566 | 0.554 | 0.540 |
| XGBoost, morphology only | 0°, 90°, 180°, 270° | 0.575 | 0.570 | 0.567 |

All-feature XGBoost was stable over the four tested right angles. HOG-only XGBoost had lower accuracy and showed
more variation over the denser sweep, with its lowest mean accuracy at 75°. The morphology results are sampled only
at right angles and should not be interpreted as a full rotation sweep. The underlying per-angle metrics are in
`results/tables/classical_orientation.csv`; the accuracy plot is in `results/figures/classical/orientation_accuracy_vs_angle.png`.

## Reproduction

```powershell
python scripts/run_classical_orientation.py --n-jobs 2
python scripts/run_classical_data_efficiency.py
python scripts/aggregate_classical_experiments.py
```

The optional rotation-augmented-training comparison was not run.
