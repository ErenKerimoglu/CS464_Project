<!-- Draft (#19, owner: Berkay). Every number comes from results/tables/{main_table,model_family}.md and
     results/optuna/*.json; regenerate them with `python scripts/aggregate_results.py`. -->

# Deep model families

## Setup

We compare five deep models, and the classical baselines, on the frozen `split_v1` (12,332 train / 2,643 val / 2,643 test images, 10 classes), all
with the same input geometry (rotate in 256 px, centre-crop 180 px, resize) and the `rotflip` augmentation policy:

| model | pretraining | input | params | notes |
|---|---|---|---:|---|
| SmallCNN | none (scratch) | 128 px | 1.2 M | 4 conv blocks, our reference for "no pretraining" |
| ResNet-50 | ImageNet-1k | 224 px | 23.5 M | convolutional, local inductive bias |
| ConvNeXt-T | ImageNet-1k | 224 px | 27.8 M | modernised CNN (large kernels, LayerNorm), stochastic depth |
| ViT-S/16 | ImageNet-21k, then 1k | 224 px | 21.7 M | global self-attention, almost no spatial prior |
| Equivariant CNN (D4) | none (scratch) | 129 px | 1.4 M | steerable CNN, built-in rotation and flip symmetry (see the equivariance section) |

The pretrained backbones are fully fine-tuned with our per-band input statistics (not ImageNet mean/std). The first four
models share one recipe: AdamW with 1 warm-up epoch and cosine decay, mixed precision, gradient clipping at 1.0, batch size
64, early stopping on validation macro-F1 with patience 8, at most 30 epochs (60 for SmallCNN). The checkpoint with the
best **validation** macro-F1 is evaluated once on the test set. The test set was never used for any choice. The equivariant
CNN has its own recipe and tuning (equivariance section), and the classical baselines (HOG, colour and morphology
features with logistic regression, RBF SVM and XGBoost) are described in the classical section.

**Tuning (#15).** Each of the first four models got its own Optuna study (TPE sampler, median pruner) maximising validation macro-F1 over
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

## How the models work

**SmallCNN** is our own baseline. It has four blocks, each made of two 3×3 convolutions (with batch normalisation and
ReLU) followed by 2×2 max-pooling; the number of channels grows from 32 to 64, 128 and 256. A convolution applies the
same small filter at every position, so early layers respond to edges and blobs and later layers, which see a larger
part of the image, respond to shapes such as bars or arms. Global average pooling then turns each of the 256 feature
maps into one number, and a linear layer with dropout 0.3 predicts the class. With 1.2 M parameters it is small enough
to train from scratch on about 12 k images.

**ResNet-50** (He et al. 2016) is a 50-layer CNN built from *residual blocks*. Each block computes a correction F(x)
with 1×1, 3×3 and 1×1 convolutions and outputs x + F(x). The skip connection lets the signal and the gradient pass
straight through a block, which is what makes such a deep network trainable. The network halves the resolution in
stages and pools the last feature maps into a 2,048-dimensional vector. It suits our data because its local filters
match the structure of images, and its ImageNet features only need to be adapted to galaxies; it also trains
reasonably well without them (0.845, E2).

**ConvNeXt-T** (Liu et al. 2022) is a CNN redesigned with ideas from transformers. It first cuts the image into
non-overlapping 4×4 patches. Each residual block then applies a 7×7 *depthwise* convolution (one filter per channel,
which mixes information over space), layer normalisation, and two 1×1 layers with a GELU activation that expand the
channels four times and reduce them again (which mixes information between channels). The larger filters give each
layer a wider view, useful for extended structures such as spiral arms, while the network keeps the locality of a CNN.

**ViT-S/16** (Dosovitskiy et al. 2021) has no convolutional hierarchy. It cuts the 224×224 image into 196 patches of
16×16 pixels, maps each to a 384-dimensional vector, adds a position embedding and a class token, and passes the
sequence through 12 transformer blocks. In each block, *self-attention* lets every patch weigh information from every
other patch, so distant parts of a galaxy can interact from the first layer; a small two-layer network then processes
each patch on its own. The class token is used for the prediction. Because the model does not assume that nearby pixels
belong together, it has to learn this from data, and 12 k images are too few for that: it needs pretraining (E2). Our
ViT weights were pretrained on the larger ImageNet-21k set before fine-tuning on ImageNet-1k, unlike the two
pretrained CNNs.

The equivariant CNN is described in the equivariance section.

## What the hyperparameters do

| hyperparameter | what it does | value used |
|---|---|---|
| learning rate | Size of the AdamW updates. Too large destroys the pretrained features or makes training unstable; too small and the model does not adapt within the schedule. | ResNet-50 1e-4; ConvNeXt-T and ViT-S 2e-4; SmallCNN (from scratch) 6.5e-4 |
| weight decay | Shrinks the weights at every step, which limits overfitting. | ResNet-50 0.05; ConvNeXt-T and ViT-S 0.0075; SmallCNN 0.027 |
| label smoothing | Moves a little of the target probability to the other classes, so the model is not pushed to be fully certain. This is reasonable for labels taken from volunteer votes. | 0.1; the SmallCNN study chose 0 |
| drop path | Skips whole residual branches at random during training (stochastic depth), which regularises deep networks. | ConvNeXt-T and ViT-S 0.077; ResNet-50 none |

The learning rate had the clearest effect in the search. For ResNet-50, the four completed trials used rates between
7e-5 and 1.25e-4 and reached 0.843 to 0.851; trials with rates below 2e-5 or above 8e-4 were stopped early by the pruner
at 0.50 to 0.62. These stopped scores come from partial training, so they show a slow or unstable start rather than a
final result. The search was too small to separate the effects of weight decay and label smoothing.

## Results

Table 1 (`results/tables/main_table.md`) reports mean ± standard deviation over the seeds (three, except one for the
deterministic SVM and logistic regression). Models are ranked
by validation macro-F1, the selection metric.

| model | val macro-F1 | test accuracy | **test macro-F1** | test balanced acc. | params | train time (min) |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 0.873 ± 0.002 | 0.869 ± 0.004 | **0.857 ± 0.005** | 0.860 ± 0.004 | 23.5 M | 23 |
| ConvNeXt-T | 0.873 ± 0.003 | 0.873 ± 0.003 | **0.861 ± 0.003** | 0.857 ± 0.002 | 27.8 M | 26 |
| Equivariant CNN (D4) | 0.870 ± 0.003 | 0.870 ± 0.006 | **0.852 ± 0.011** | 0.849 ± 0.011 | 1.4 M | 48 |
| ViT-S/16 | 0.864 ± 0.005 | 0.872 ± 0.004 | **0.861 ± 0.007** | 0.859 ± 0.009 | 21.7 M | 19 |
| SmallCNN | 0.836 ± 0.045 | 0.832 ± 0.042 | **0.809 ± 0.044** | 0.806 ± 0.043 | 1.2 M | 10 |
| XGBoost | 0.683 ± 0.005 | 0.700 ± 0.001 | **0.652 ± 0.007** | 0.647 ± 0.006 | – | – |
| SVM (RBF) | 0.603 | 0.653 | **0.587** | 0.590 | – | – |
| Logistic regression | 0.599 | 0.615 | **0.556** | 0.559 | – | – |

Figure 1 (`results/figures/model_family/curves.png`) shows validation macro-F1 per epoch for the first four models.

**The three pretrained models are statistically indistinguishable.** On the test set, paired bootstrap over the 2,643
test galaxies (2,000 resamples; each resample is applied to both models and to all three seeds, and the metric is
averaged over seeds) and McNemar tests give:

| comparison | Δ test macro-F1 | 95 % CI | McNemar p |
|---|---:|---|---:|
| ConvNeXt-T vs ViT-S/16 | 0.000 | −0.009 to +0.009 | 0.97 |
| ConvNeXt-T vs ResNet-50 | +0.003 | −0.005 to +0.012 | 0.30 |
| ViT-S/16 vs ResNet-50 | +0.004 | −0.006 to +0.014 | 0.35 |

All intervals contain zero. ResNet-50 is the model selected by our pre-registered rule (highest validation
macro-F1; it ties its runner-up ConvNeXt-T at 0.873), and it is also the cheapest of the three to train, but we do
**not** claim it is better than ConvNeXt-T or ViT-S/16; on the test set it is nominally the lowest of the three. It is
the named model for follow-up experiments that need one backbone; the error analysis (E6) compares it with SmallCNN,
the D4 equivariant CNN and the best classical model.

**A 1.4 M equivariant CNN trained from scratch is close to the pretrained models.** D4 reaches 0.852 ± 0.011 test
macro-F1 with about 1/17 of the parameters of ResNet-50. Its differences to the three pretrained models (+0.005 to
+0.009 in their favour) all have 95 % intervals that contain zero. It is the slowest model to train (48 minutes).

**Learned features are far ahead of hand-crafted ones.** The best classical model, XGBoost, reaches 0.652, which is
0.205 below ResNet-50 (95 % CI 0.186 to 0.226) and below every deep model in Table 1.

**Pretraining is not what separates SmallCNN from ResNet-50.** SmallCNN is 0.048 below the pretrained ResNet-50 on
average. The E2 experiment splits this gap: ResNet-50 trained from scratch reaches 0.845, so pretraining accounts for
0.012 and the remaining 0.036 (95 % CI 0.026 to 0.047) comes with the change of architecture, model size and input
resolution (128 to 224 px), which this comparison does not separate. Even the 0.036 is inflated by one run: SmallCNN
seed 1 was stopped by early stopping at epoch 19 on a noisy plateau (0.759, against 0.827 and 0.842 for seeds 0 and 2).
We report all three seeds. For the ViT the picture is different: pretraining takes it from 0.478 to 0.861, although its
scratch runs were unstable (see E2).

**Per-class behaviour.** The deep models do well on merging, round smooth, in-between smooth, barred spiral and
edge-on galaxies (recall 0.87 to 0.96) and struggle with *disturbed* galaxies (0.45 to 0.57) and the two unbarred
spiral classes (0.65 to 0.83). SmallCNN is furthest behind on *cigar-shaped* smooth (0.68, against 0.84 to 0.89 for the
others) and *loose* unbarred spirals (0.65, against 0.75 to 0.79). Disturbed is the second-rarest class (1,051 images
in the deduplicated set; cigar-shaped is the rarest with 333), so class imbalance is a likely contributor to its low
recall (E4 tests this).

## Discussion: CNN versus ViT inductive bias

Convolutions bake in locality and translation equivariance, whereas a ViT has to learn such structure from data. With
about 12 k training images one might expect the CNNs to win. We do not see that: ViT-S/16 matches ConvNeXt-T and
ResNet-50, with a small deficit in validation macro-F1 (0.864 vs 0.873) that disappears on the test set. Two caveats
limit what we can conclude. (i) The ViT is ImageNet-pretrained, so most of the spatial prior it lacks architecturally
is supplied by pretraining (on ImageNet-21k, more data than the CNN weights saw); trained from scratch it falls far behind (0.478, E2), unlike ResNet-50 (0.845). (ii) Our tuning budget was
small (3 to 4 completed trials per model), and three seeds give a standard deviation of 0.003 to 0.007, which is of the
same order as all differences between the three pretrained models. We therefore read the result as "once pretrained, the choice
between these three architectures makes no detectable difference here", not as evidence about CNN versus transformer
bias in general. The scratch results (E2) and the small equivariant CNN suggest that a built-in spatial or symmetry
prior matters when pretrained weights are not used. Whether the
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
python scripts/aggregate_results.py --compare model_family/resnet50 baselines_classical/xgboost
python scripts/aggregate_results.py --compare e2_transfer/resnet50_scratch model_family/small_cnn
```

Checkpoints of the four models of #19 (`best.pt`, 12 files): Kaggle dataset `berkay63/galaxy10-checkpoints` (see `docs/RUNS.md`). Runs were trained
at code commit `cec6a24`.
