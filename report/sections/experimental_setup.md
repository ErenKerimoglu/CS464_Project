<!-- Draft (#27, owner: Ege). Sources: configs/ and the config stored in every results/runs/**/eval_*.json (recipe),
     results/optuna/ (tuning), train_log.csv and train_summary.json (compute),
     `python scripts/aggregate_results.py --compare <run_a> <run_b>` (significance; add `/seed<k>` to both runs for the
     per-seed tests). Dataset, deduplication and image geometry are described in the dataset section (Eren). -->

# Experimental setup

All experiments share one protocol, so that two runs differ only in the factor under study. Every model uses the same
frozen split (12,332 training, 2,643 validation and 2,643 test galaxies), the same 180-pixel central crop and the same
evaluation code. Each result file stores its full configuration.

The goal of each experiment is:

| experiment | question | what is compared |
|---|---|---|
| Model families | How much does the choice of model matter? | three classical models and five deep models, all tuned |
| E1: orientation (main experiment) | How much does each way of handling rotation help, and how stable are the models when the test images are rotated? | training augmentation, test-time augmentation and the equivariant CNN |
| Classical models | Which features carry the signal, and how much training data is needed? | HOG, colour, morphology and all features; 10 %, 25 %, 50 % and 100 % of the training set |
| E2: transfer learning | Does ImageNet pretraining help on galaxy images? | training from scratch, a linear probe and full fine-tuning, for ResNet-50 and ViT-S/16 |
| E4: class imbalance | Do the usual remedies help the rare classes? | plain cross-entropy, weighted cross-entropy, weighted focal loss and oversampling, for ResNet-50 |
| E6: error analysis | Which classes are confused, and why? | confusion matrices of four models; the 20 most confident errors of ResNet-50 |

## Training recipe

All deep models are trained with AdamW and cross-entropy loss. The learning rate rises linearly during the first epoch
and then follows a cosine decay to zero, updated at every step. Weight decay is applied to weight matrices and
convolution kernels, but not to biases or normalisation parameters. We clip gradients to norm 1.0 and train in mixed
precision. Inputs are standardised with the per-band mean and standard deviation of the training set.

| model | initial weights | input (px) | batch | max. epochs | learning rate | weight decay | label smoothing | other |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ResNet-50 | ImageNet | 224 | 64 | 30 | 1.0 × 10⁻⁴ | 0.05 | 0.1 | – |
| ConvNeXt-T | ImageNet | 224 | 64 | 30 | 2.0 × 10⁻⁴ | 0.0075 | 0.1 | drop path 0.077 |
| ViT-S/16 | ImageNet | 224 | 64 | 30 | 2.0 × 10⁻⁴ | 0.0075 | 0.1 | drop path 0.077 |
| SmallCNN | random | 128 | 64 | 60 | 6.5 × 10⁻⁴ | 0.027 | 0 | dropout 0.3 |
| Equivariant CNN (D4) | random | 129 | 32 | 60 | 1.0 × 10⁻³ | 0.05 | 0.1 | width 32 |

The default augmentation, `rotflip`, rotates each training image by a random angle between 0° and 360° and flips it
horizontally and vertically, each with probability 0.5. It runs on the GPU and is never applied to validation or test
images.

After each epoch we compute macro-F1 on the validation set. Training stops after eight epochs without improvement, and
the checkpoint with the best validation macro-F1 is kept.

The experiments change this recipe as follows:

* **E1 (orientation)** changes only the augmentation policy: `none`, or the eight exact rotations and flips (`d4`).
* **E2 (transfer learning)** uses each model's default recipe for the new arms, with a learning rate of 10⁻³: 20
  epochs for linear probes and 60 from scratch (five warm-up epochs for the ViT). The fine-tuned arm is the tuned
  model above.
* **E4 (class imbalance)** changes only the loss or the sampler of ResNet-50. The focal-loss arm has no label
  smoothing.

## Hyperparameter tuning

All tuning maximises validation macro-F1 with Optuna's TPE sampler.

| models | trials per model | schedule per trial | searched |
|---|---:|---|---|
| ResNet-50, ConvNeXt-T, ViT-S/16, SmallCNN | 15 | 8 epochs, 50 % of the training set | learning rate, weight decay, label smoothing; drop path (ConvNeXt-T, ViT-S/16) |
| Equivariant CNN (D4) | 12 | 15 epochs, 50 % of the training set | learning rate, weight decay, width |
| Logistic Regression, RBF SVM, XGBoost | 50 | full fit, full training set | regularisation and class weights; kernel width (SVM); tree parameters (XGBoost) |

For the deep models, the first trial is always the default recipe, and a median pruner stops weak trials early. Only
three or four trials per deep model ran to completion, so this was a light search. The default recipe won for ResNet-50
and for the equivariant CNN. ConvNeXt-T and ViT-S/16 ended up with identical values. This is not a copying error:
both studies used the same sampler seed and search space, so they tried the same candidates in the same order, and the
same candidate won in both. Before tuning, we chose the D4 symmetry group over C8 on validation macro-F1, with one
seed each.

The classical models use HOG, colour and morphology features. HOG is standardised and reduced by PCA to 95 % of its
variance. All feature transformations are fitted on the training set only. XGBoost also uses the validation set for
early stopping (50 rounds).

## Seeds and model selection

Every final deep configuration is trained with seeds 0, 1 and 2. The seed controls weight initialisation (for parts not
loaded from ImageNet), data order and augmentation. The split and the hyperparameters stay fixed. XGBoost also has three
seeds. Logistic Regression and the SVM are run once.

We report the mean and the sample standard deviation over seeds. With three seeds, this is only a rough estimate of the
variation between runs.

The test set was not used for tuning, early stopping, checkpoint selection or model selection. The reference model for
single-backbone experiments is ResNet-50, which has the highest validation macro-F1. Its lead over ConvNeXt-T is
negligible (both 0.873), so this choice does not mean that ResNet-50 is the better model.

## Metrics

The main metric is **macro-F1**, the unweighted mean of the ten per-class F1 scores. The classes are imbalanced: the
smallest has 233 training images and the largest has 1,845. Macro-F1 gives each class the same weight, whereas accuracy
favours the common ones. We also report accuracy, balanced accuracy (mean per-class recall), per-class recall and
confusion matrices.

Two evaluations target orientation. **TTA-8** averages the predicted probabilities over the eight exact rotations and
flips of the input. The **rotation sweep** measures accuracy with the test images rotated by 0°, 15°, …, 345°. For the
classical models that use morphology features, the sweep covers only eight angles (0°, 45°, …, 315°), because extracting
these features is slow.

## Statistical significance

All models are evaluated on the same test galaxies, so we compare them with two paired tests:

* **Paired bootstrap.** We resample the test galaxies 2,000 times, using the same resample for both models and all
  seeds, and average macro-F1 over the seeds. This gives a 95 % confidence interval for the difference in macro-F1.
* **McNemar's test.** This tests whether one model is correct more often than the other on the galaxies where only one
  of them is right. The predictions of the three seeds are pooled. We use the continuity-corrected χ² version, or the
  exact binomial version when there are fewer than 25 such galaxies.

Three limits apply when reading these results:

1. **The pooled p-values are too optimistic.** Pooling counts each galaxy once per seed, although the three predictions
   are not independent.
2. **Variation between training runs is not covered.** The bootstrap resamples galaxies, not runs, so a single unusual
   run can drive a significant result.
3. **There is no correction for multiple comparisons.** Borderline p-values should be read as suggestive.

We therefore repeated the main comparisons for each seed separately (Δ is the difference in test macro-F1):

| comparison | Δ, mean | Δ, seeds 0 / 1 / 2 | McNemar p, pooled | McNemar p, seeds 0 / 1 / 2 |
|---|---:|---:|---:|---:|
| rot/flip vs no augmentation, ViT-S/16 | +0.077 | +0.084 / +0.071 / +0.076 | 4 × 10⁻⁴¹ | < 10⁻¹⁰ for each |
| rot/flip vs no augmentation, ConvNeXt-T | +0.033 | +0.027 / +0.048 / +0.023 | 9 × 10⁻¹⁵ | 10⁻⁵ / 2 × 10⁻¹⁰ / 0.02 |
| rot/flip vs no augmentation, ResNet-50 | +0.029 | +0.027 / +0.020 / +0.039 | 4 × 10⁻⁷ | 0.007 / 0.23 / 2 × 10⁻⁶ |
| TTA-8 vs single view, ConvNeXt-T | +0.009 | +0.012 / +0.008 / +0.008 | 2 × 10⁻⁶ | 0.002 / 0.01 / 0.02 |
| TTA-8 vs single view, ResNet-50 | +0.011 | +0.008 / +0.018 / +0.008 | 4 × 10⁻⁶ | 0.01 / 2 × 10⁻⁴ / 0.13 |
| ImageNet vs random weights, ResNet-50 | +0.012 | +0.013 / +0.009 / +0.013 | 0.02 | 0.07 / 0.80 / 0.06 |
| equivariant CNN vs SmallCNN | +0.042 | +0.021 / +0.084 / +0.022 | 3 × 10⁻²⁴ | 0.01 / 10⁻²⁸ / 0.006 |
| ResNet-50 from scratch vs SmallCNN | +0.036 | +0.022 / +0.085 / +0.002 | 2 × 10⁻¹⁴ | 0.13 / 2 × 10⁻²⁵ / 0.60 |

The gains from augmentation and from TTA-8 have the same sign for every seed in these rows, so they do not depend on one
run. The comparisons with SmallCNN need more care. SmallCNN's seed 1 stopped at epoch 19 of 60 and scored far below the
other two seeds, which inflates both averages. The equivariant CNN still beats SmallCNN on the other two seeds, by about
0.02. The advantage of ResNet-50 from scratch is not significant on either of them.

## Compute and reproducibility

The final deep models were trained on single NVIDIA T4 GPUs (Kaggle). The classical models were trained on a CPU. The
table gives the training time of the final runs, including validation after each epoch.

| experiment | training runs | GPU hours |
|---|---:|---:|
| Model families (5 models × 3 seeds) | 15 | 6.3 |
| E1 orientation (5 configurations × 3 seeds) | 15 | 7.2 |
| E2 transfer learning (4 configurations × 3 seeds) | 12 | 3.9 |
| E4 class imbalance (3 configurations × 3 seeds) | 9 | 3.8 |
| **Total** | **51** | **21.1** |

The E4 times were recovered from the printed training output and are rounded to whole seconds per epoch. The deep
tuning studies took a further 2.4 hours.

The split, configurations, tuning studies and per-galaxy test predictions are in the repository. All result tables are
regenerated from these files by one command, `python scripts/aggregate_results.py`, and an automated check fails if a
committed table is out of date. Training is seeded, but GPU operations are not fully deterministic, so a repeated run
may differ slightly.
