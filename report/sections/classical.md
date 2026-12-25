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
and XGBoost, plus morphology-only XGBoost) are evaluated at 45° increments because morphology extraction is
especially expensive on the available CPU. The feature-group variants help identify which groups drive orientation
sensitivity.

For data efficiency, tuned XGBoost and SVM models use the same nested training subsets at 10%, 25%, 50%, and 100%.
XGBoost is repeated across seeds 0–2; SVM uses seed 0.

## Features

All features are computed on the central 180-pixel crop, the same region the deep models see.

* **HOG** (histograms of oriented gradients, 1,764 values) describes local shape. The three bands are averaged, the image
  is resized to 128 × 128 pixels, and the edge directions in each 16-pixel cell are counted in 9 bins, with contrast
  normalisation over blocks of 2 × 2 cells. Spiral arms, bars and thin discs leave different edge patterns. HOG
  changes when the image is rotated.
* **Colour** (106 values) consists of a 32-bin histogram of each band inside a circle of radius 40 pixels, and the mean,
  standard deviation and three percentiles of g−r and r−z. Smooth galaxies tend to be redder than star-forming spirals.
* **Morphology** (12 statistics from statmorph and a failure flag) is measured on the r band after subtracting the
  background and segmenting the central galaxy. It includes concentration, asymmetry, smoothness, Gini and M20, which
  astronomers designed to separate smooth, spiral and disturbed galaxies. These statistics hardly depend on orientation.

HOG is standardised and reduced by PCA to 490 components, which keep 95 % of its variance. Missing morphology values are
replaced by the training median, and all features are standardised. Every step is fitted on the training set only.

## How the models work

**Logistic Regression** computes one weighted sum of the features per class and turns the ten sums into probabilities with
the softmax function. Its class boundaries are linear, so it is a simple reference: whatever the other models gain over it
comes from non-linear combinations of the same features.

**RBF SVM** looks for the boundary with the largest margin between two classes. The radial basis function (RBF) kernel
measures how close two galaxies are in feature space, which allows curved boundaries. Ten classes are handled by
combining the binary classifiers of all class pairs. It suits medium-sized data sets with standardised features, like ours.

**XGBoost** (Chen & Guestrin 2016) adds up many small decision trees, each trained to correct the errors of the trees before it. A
tree splits on one feature at a time, so the model can combine very different features, for example "high asymmetry and
blue colour", and can ignore uninformative ones. This suits our mix of HOG, colour and morphology features.

## What the hyperparameters do

Each model was tuned with 50 Optuna trials on validation macro-F1.

| model | hyperparameter | what it does | tuned value |
|---|---|---|---|
| Logistic Regression | C | Inverse strength of the L2 penalty on the weights. A small value gives a simpler model. | 0.013 |
| RBF SVM | C | Penalty for training errors. A large value fits the training set more closely. | 7.9 |
| RBF SVM | γ | Width of the kernel. A large value makes each training galaxy matter only very close to itself. | 0.00030 |
| XGBoost | learning rate, number of trees | Weight of each new tree, and the maximum number of trees. A small rate needs more trees but usually generalises better. | 0.023, at most 674 |
| XGBoost | tree depth, minimum child weight | Limit how complex a single tree can become. | 5, 5.9 |
| XGBoost | row and feature sampling | Share of galaxies and features that each tree sees, which makes the trees more different. | 0.79, 0.75 |
| XGBoost | λ | L2 penalty on the leaf values. | 0.0014 |

XGBoost also stops adding trees when the validation loss has not improved for 50 rounds. Logistic Regression and the SVM
could also weight the classes by inverse frequency, but the search preferred equal weights for both. The strong penalty chosen for
Logistic Regression suggests that it would otherwise overfit the roughly 600 inputs.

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
models and morphology-only XGBoost use eight 45°-increment checks; HOG-only XGBoost uses the full 15° sweep.

| model | sampled angles | 0° accuracy | mean accuracy | minimum accuracy |
|---|---|---:|---:|---:|
| Logistic Regression, all features | 0°, 45°, …, 315° | 0.615 | 0.615 | 0.605 |
| RBF SVM, all features | 0°, 45°, …, 315° | 0.653 | 0.646 | 0.636 |
| XGBoost, all features | 0°, 45°, …, 315° | 0.700 | 0.696 | 0.688 |
| XGBoost, HOG only | 0°, 15°, …, 345° | 0.566 | 0.554 | 0.540 |
| XGBoost, morphology only | 0°, 45°, …, 315° | 0.575 | 0.569 | 0.562 |

All-feature XGBoost was stable over the eight sampled angles. HOG-only XGBoost had lower accuracy and showed
variation over the denser sweep, with its lowest mean accuracy at 75°. The morphology-based results use the 45°
fallback sampling interval rather than the full 15° grid. The underlying per-angle metrics are in
`results/tables/classical_orientation.csv`; the accuracy plot is in `results/figures/classical/orientation_accuracy_vs_angle.png`.

## Reproduction

```powershell
python scripts/run_classical_orientation.py --n-jobs 2
python scripts/run_classical_data_efficiency.py
python scripts/aggregate_classical_experiments.py
```

The optional rotation-augmented-training comparison was not run.
