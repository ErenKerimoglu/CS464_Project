<!-- Draft (#19, owner: Berkay). Every number comes from results/tables/{main_table,model_family}.md and
     results/optuna/*.json; regenerate them with `python scripts/aggregate_results.py`. Items marked TODO wait for
     other issues. -->

# Deep model families

## Setup

We compare four deep models on the frozen `split_v1` (12,332 train / 2,643 val / 2,643 test images, 10 classes), all
with the same input geometry (rotate in 256 px, centre-crop 180 px, resize) and the `rotflip` augmentation policy:

| model | pretraining | input | params | notes |
|---|---|---|---:|---|
| SmallCNN | none (scratch) | 128 px | 1.2 M | 4 conv blocks, our reference for "no pretraining" |
| ResNet-50 | ImageNet | 224 px | 23.5 M | convolutional, local inductive bias |
| ConvNeXt-T | ImageNet | 224 px | 27.8 M | modernised CNN (large kernels, LayerNorm), stochastic depth |
| ViT-S/16 | ImageNet | 224 px | 21.7 M | global self-attention, almost no spatial prior |

The pretrained backbones are fully fine-tuned with our per-band input statistics (not ImageNet mean/std). All models
share one recipe: AdamW with 1 warm-up epoch and cosine decay, mixed precision, gradient clipping at 1.0, batch size
64, early stopping on validation macro-F1 with patience 8, at most 30 epochs (60 for SmallCNN). The checkpoint with the
best **validation** macro-F1 is evaluated once on the test set. The test set was never used for any choice.

**Tuning (#15).** Each model got its own Optuna study (TPE sampler, median pruner) maximising validation macro-F1 over
learning rate, weight decay, label smoothing and, for ConvNeXt-T and ViT-S, stochastic-depth rate. Trial 0 of every
study is the default recipe, so a tuned configuration can never be worse than the default on the tuning objective.
The budget was 15 trials of 8 epochs on 50 % of the training split, seed 0. Because the pruner stopped most trials
early, only three or four configurations per model ran to completion.

| model | default val macro-F1 | tuned val macro-F1 | completed / pruned trials |
|---|---:|---:|---:|
| SmallCNN | 0.671 | 0.691 | 3 / 12 |
| ResNet-50 | 0.851 | 0.851 (the default won) | 4 / 11 |
| ViT-S/16 | 0.850 | 0.855 | 4 / 11 |
| ConvNeXt-T | 0.849 | 0.870 | 3 / 12 |

The final runs train each tuned configuration for the full schedule on 100 % of the training data with seeds 0, 1 and 2.

## Results

Table 1 (`results/tables/main_table.md`) reports mean ± standard deviation over the three seeds. Models are ranked
by validation macro-F1, the selection metric.

| model | val macro-F1 | test accuracy | **test macro-F1** | test balanced acc. | params | train time (min) |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 0.873 ± 0.002 | 0.869 ± 0.004 | **0.857 ± 0.005** | 0.860 ± 0.004 | 23.5 M | 23 |
| ConvNeXt-T | 0.873 ± 0.003 | 0.873 ± 0.003 | **0.861 ± 0.003** | 0.857 ± 0.002 | 27.8 M | 26 |
| ViT-S/16 | 0.864 ± 0.005 | 0.872 ± 0.004 | **0.861 ± 0.007** | 0.859 ± 0.009 | 21.7 M | 19 |
| SmallCNN | 0.836 ± 0.045 | 0.832 ± 0.042 | **0.809 ± 0.044** | 0.806 ± 0.043 | 1.2 M | 10 |

<!-- TODO (#14, #13): add the classical (HOG + colour + morphology, XGBoost) and escnn rows from
     results/tables/main_table.md once those runs are merged, and refer to them in the discussion. -->

Figure 1 (`results/figures/model_family/curves.png`) shows validation macro-F1 per epoch.

**The three pretrained models are statistically indistinguishable.** On the test set, paired bootstrap over the 2,643
test galaxies (2,000 resamples; each resample is applied to both models and to all three seeds, and the metric is
averaged over seeds) and McNemar tests give:

| comparison | Δ test macro-F1 | 95 % CI | McNemar p |
|---|---:|---|---:|
| ConvNeXt-T vs ViT-S/16 | 0.000 | −0.009 to +0.009 | 0.97 |
| ConvNeXt-T vs ResNet-50 | +0.003 | −0.005 to +0.012 | 0.30 |
| ViT-S/16 vs ResNet-50 | +0.004 | −0.006 to +0.014 | 0.35 |

All intervals contain zero. ResNet-50 is the model selected by our pre-registered rule (highest validation
macro-F1; it ties ConvNeXt-T at 0.873), and it is also the cheapest of the three to train, but we do **not** claim it is
better than ConvNeXt-T or ViT-S/16; on the test set it is nominally the lowest of the three. Downstream experiments
that need a single backbone (E5, E6) use ResNet-50 for this reason alone. <!-- TODO: confirm with Eren/Ege whether
E5/E6 use one model or all three. -->

**Pretraining matters much more than architecture.** The scratch-trained SmallCNN is about five points of test
macro-F1 behind the pretrained models while having 20 times fewer parameters, and it needs 60 epochs instead of about 30
to approach their level (Figure 1). It is also far less stable: its standard deviation over seeds is 6 to 15 times larger
(0.044 vs 0.003 to 0.007). One of its three runs (seed 1) was stopped by early stopping at epoch 19 on a noisy
plateau and ended lower than the other two. We report this run as it is.

**Per-class behaviour.** All four models find the easy classes (merging, round smooth, in-between smooth, edge-on, barred
spiral: recall 0.87 to 0.96) and struggle with *disturbed* galaxies (recall 0.45 to 0.57) and the two unbarred spiral
classes (0.65 to 0.83). The largest gap between SmallCNN and the pretrained models is on *cigar-shaped* smooth (0.68 vs
0.85 to 0.89) and *loose* unbarred spirals (0.65 vs 0.75 to 0.79), classes that depend on subtle texture and
edge information that pretrained filters already encode. Disturbed is the second-rarest class (1,051 images in the
deduplicated set; cigar-shaped is the rarest with 333), so class imbalance is a likely contributor to its low recall in every
architecture (E4 tests this).

## Discussion: CNN versus ViT inductive bias

Convolutions bake in locality and translation equivariance, whereas a ViT has to learn such structure from data. With
about 12 k training images one might expect the CNNs to win. We do not see that: ViT-S/16 matches ConvNeXt-T and
ResNet-50, with a small deficit in validation macro-F1 (0.864 vs 0.873) that disappears on the test set. Two caveats
limit what we can conclude. (i) The ViT is ImageNet-pretrained, so most of the spatial prior it lacks architecturally
is supplied by pretraining; a ViT trained from scratch would very likely fall far behind. (ii) Our tuning budget was
small (3 to 4 completed trials per model), and three seeds give a standard deviation of 0.003 to 0.007, which is of the
same order as all differences between the three pretrained models. We therefore read the result as "pretraining, not
architecture, determines performance here", not as evidence about CNN versus transformer bias in general. Whether the
orientation prior (rotation and flip augmentation) interacts with the architecture is the subject of E1.

## Limitations of this comparison

* Hyperparameters were tuned on 50 % of the data and 8 epochs, with one seed; short schedules favour larger learning
  rates, so the tuned values may not be optimal for the full 30-epoch runs. The tuned and default recipes differ by at
  most 0.02 validation macro-F1 on the tuning objective.
* ViT-S/16 and ConvNeXt-T ended up with identical tuned values because the two studies share a sampler seed and the same
  random trial won in both; this is a coincidence of the search, not evidence of a common optimum.
* Three seeds give only a rough estimate of run-to-run variance. The paired tests resample test galaxies only (the three
  seeds are averaged), so they do not capture seed-to-seed variance of the training itself.
* Training time was measured on a Kaggle T4 (shared machine), so the minutes in Table 1 are indicative, not benchmarks.

## Reproduction

```
python scripts/train.py --config configs/experiments/model_family/<model>.yaml --seed <0|1|2> --set data.in_memory=true
python scripts/aggregate_results.py
python scripts/plot_model_family_curves.py
python scripts/aggregate_results.py --compare model_family/convnext_tiny model_family/vit_small
```

Checkpoints (`best.pt`, 12 files): Kaggle dataset `berkay63/galaxy10-checkpoints` (see `docs/RUNS.md`). Runs were trained
at code commit `cec6a24`.
