<!-- Draft (#17, #23, owner: Eren). Every number must come from results/tables/{e1_table,e1_rotation}.md and
     `scripts/aggregate_results.py --compare`; regenerate with `python scripts/aggregate_results.py`.
     Sessions A, B and C, the escnn runs (#65), their TTA-8/rotation sweeps (#79) and the classical sweeps (#24, #89)
     are in. -->

# E1: Does orientation matter?

## Question and design

Galaxy morphology does not depend on how a galaxy happens to be oriented on the sky. A classifier should therefore give
the same answer for every rotation and reflection of an image. E1 asks how close our models get to this invariance,
and which of three ways of building it in helps most:

1. **Data:** train with random rotations and flips (`rotflip`, our default for every model) or without them (`none`).
2. **Inference:** test-time augmentation (TTA-8): average the softmax over the 8 lossless dihedral views (four 90°
   rotations, each with and without a flip) of the same image.
3. **Architecture:** a rotation-equivariant CNN (escnn, D4/C8; #13).

Everything except the factor under study is held fixed. The `none` runs use the tuned model-family hyperparameters
(#15) and only switch the augmentation policy off, and TTA-8 is evaluated on the same checkpoints.

**E1a** compares the policies on the standard test set (`none`: ResNet-50, ConvNeXt-T and ViT-S; exact `d4`:
ResNet-50; `rotflip` and TTA-8: all four families; 3 seeds each).
**E1b** rotates every test image by 0°, 15°, …, 345°. The full 256 px image is rotated and then centre-cropped to 180
px, so no padded corner enters the input. For each angle we record the accuracy, then summarise each model by its
mean and worst-case accuracy over the angles and by its *orientation sensitivity* (the std over the 24 angles). At
multiples of 90° the rotation is exact; at other angles it needs interpolation.

## E1a: augmentation and TTA

**Test-time augmentation helps every model.** Averaging over the 8 dihedral views raises test macro-F1 for all four
rot/flip-trained families (`results/tables/e1_table.md`). It raises accuracy in all 12 individual runs and macro-F1 in
11 of them; the exception is ViT-S/16 seed 1 (−0.005).

| model | rot/flip | rot/flip + TTA-8 | Δ macro-F1 (95 % CI) | McNemar p |
|---|---:|---:|---:|---:|
| ResNet-50 | 0.857 ± 0.005 | 0.869 ± 0.002 | +0.011 (+0.006 to +0.017) | 4 × 10⁻⁶ |
| ConvNeXt-T | 0.861 ± 0.003 | 0.870 ± 0.004 | +0.009 (+0.005 to +0.014) | 2 × 10⁻⁶ |
| ViT-S/16 | 0.861 ± 0.007 | 0.866 ± 0.003 | +0.005 (−0.001 to +0.010) | 0.002 |
| SmallCNN | 0.809 ± 0.044 | 0.822 ± 0.035 | +0.013 (+0.007 to +0.019) | 0.001 |

Paired bootstrap over the 2,643 test galaxies (2,000 resamples, seeds averaged) and McNemar on correct/incorrect
(`aggregate_results.py --compare model_family/<m> model_family/<m> --eval test_tta8 --eval-b test`). The gain is
significant for the three CNNs. For ViT-S/16 it is half as large and the macro-F1 interval touches zero, although
McNemar still finds more galaxies fixed than broken (157 vs 106). TTA-8 costs nothing in training but 8× the inference
time. Its gain (about one point for the CNNs) is two to three times larger than any difference between the three
pretrained families (at most 0.004, none significant; see the model-family section).

**Rotation/flip augmentation is the largest orientation-related effect.** Switching it off, with all other
hyperparameters unchanged, costs about three points of test macro-F1 on the *unrotated* test set for the CNNs, and
almost eight points for the ViT:

| model | no aug. | no aug. + TTA-8 | rot/flip | rot/flip + TTA-8 | Δ augmentation (95 % CI), McNemar p |
|---|---:|---:|---:|---:|---|
| ResNet-50 | 0.829 ± 0.009 | 0.835 ± 0.005 | 0.857 ± 0.005 | 0.869 ± 0.002 | +0.029 (+0.017 to +0.040), 4 × 10⁻⁷ |
| ConvNeXt-T | 0.828 ± 0.011 | 0.845 ± 0.007 | 0.861 ± 0.003 | 0.870 ± 0.004 | +0.033 (+0.023 to +0.044), 9 × 10⁻¹⁵ |
| ViT-S/16 | 0.784 ± 0.011 | 0.821 ± 0.023 | 0.861 ± 0.007 | 0.866 ± 0.003 | +0.077 (+0.064 to +0.090), 4 × 10⁻⁴¹ |

(`aggregate_results.py --compare model_family/<m> e1_orientation/<m>_none`.) TTA-8 also helps the models trained
without augmentation: +0.018 for ConvNeXt-T (+0.010 to +0.026), and +0.006 for ResNet-50, where the interval touches
zero (−0.002 to +0.016). TTA-8 cannot replace augmentation, though: ResNet-50 trained without augmentation and
evaluated with TTA-8 stays 0.022 below the plain rot/flip model (−0.034 to −0.010). The two are complementary:
the best result of the study (0.869-0.870) combines both.

**The ViT depends on augmentation far more than the CNNs.** With rot/flip augmentation the three pretrained families
are tied (0.857-0.861). Without it, ViT-S/16 falls 4.5 points behind both CNNs (0.784 vs 0.828-0.829), and TTA-8 recovers
almost half of that loss (+0.037, +0.027 to +0.047). This is the inductive-bias difference the model-family comparison
could not show. Convolutions are built to share filters across positions, while self-attention has no such prior and
has to learn it from data. With about 12 k training images, ImageNet pretraining alone does not make up for it, and the
extra data diversity from augmentation does. Two of the three ViT runs overfit after 7-9 epochs.

**Exact D4 augmentation is as good as continuous rotations on the standard test set.** `resnet50_d4` trains only on
the 8 lossless dihedral views (no interpolation). Its test macro-F1 of 0.852 ± 0.006 does not differ from the
continuous rot/flip model (0.857; Δ +0.006, −0.003 to +0.015, McNemar p = 0.84), even with TTA-8 on both sides
(0.863 vs 0.869, p = 0.81). It clearly beats no augmentation (+0.023, +0.012 to +0.034, p = 2 × 10⁻⁸). So most of the
augmentation benefit comes from the 8 exact views alone; continuous angles add robustness only at intermediate angles
(next section).

**Caveat.** Without augmentation the models train very differently. ConvNeXt-T overfits quickly (best epochs 4-12),
and so do two of the three ViT-S runs (best epochs 7 and 9; the third peaks at 29). ResNet-50 instead reaches its best validation score at epochs 25-29 of
30 (the D4 run too), so it may have gained a little more with a longer schedule. We kept the tuned schedule fixed for a controlled comparison. For
ResNet-50, the augmentation effect may therefore be slightly overestimated.

## E1b: accuracy under test-time rotation

*Figure (`results/figures/e1/accuracy_vs_angle.pdf`): change in test accuracy under test-time rotation, one panel per
model family. The y-axis is the difference in points from the family's rot/flip model at 0°, so the gap to the
no-augmentation curve is the augmentation effect, and the shape of each curve is its orientation sensitivity. Classical
models, which have one variant each, are shown relative to their own 0°. Bands are ±1 std over seeds of each seed's
change from its own 0°. Sweeps with fewer than 24 angles (the 8-angle classical sweeps) are drawn as markers. Dotted lines mark 90° multiples, where
the rotation needs no interpolation.*

**Models trained with rotation augmentation are almost perfectly rotation-invariant**
(table: `results/tables/e1_rotation.md`):

| model (rot/flip) | acc at 0° | mean over 24 angles | worst angle | orientation sensitivity |
|---|---:|---:|---:|---:|
| ResNet-50 + TTA-8 | 0.880 | 0.884 | 0.880 (0°) | 0.26 pt |
| ConvNeXt-T | 0.873 | 0.878 | 0.872 (180°) | 0.25 pt |
| ViT-S/16 | 0.872 | 0.875 | 0.869 (180°) | 0.27 pt |
| Equivariant CNN (D4) | 0.870 | 0.872 | 0.870 (180°) | 0.16 pt |
| ResNet-50 | 0.869 | 0.873 | 0.866 (90°) | 0.28 pt |
| SmallCNN | 0.832 | 0.836 | 0.829 (270°) | 0.29 pt |

Across the full circle, the std of the accuracy over angles stays below 0.3 points for every family. That is about the
size of the seed-to-seed standard deviation, and far smaller than the gap between SmallCNN and the pretrained
models. No angle is
worse than 0° by more than 0.3 points. The CNN and the ViT behave the same way, so with augmentation the missing
convolutional prior does not show up as orientation sensitivity.

**Classical baselines are about as orientation-stable as the unaugmented deep models.** HOG-only XGBoost was swept
over the same 24 angles. Feature extraction for the morphology-based models is too slow on our CPU for the full grid,
so they were tested at 8 angles (0°, 45°, …, 315°); their mean and worst-case values come from this coarser grid.

| classical model | angles | acc at 0° | mean acc | worst acc (angle) | orientation sensitivity |
|---|---:|---:|---:|---:|---:|
| XGBoost, all features | 8 | 0.700 | 0.696 | 0.688 (315°) | 0.61 pt |
| SVM (RBF), all features | 8 | 0.653 | 0.647 | 0.636 (135°) | 0.74 pt |
| Logistic Regression, all features | 8 | 0.615 | 0.615 | 0.605 (45°) | 0.79 pt |
| XGBoost, morphology only | 8 | 0.575 | 0.569 | 0.562 (225°) | 0.40 pt |
| XGBoost, HOG only | 24 | 0.566 | 0.554 | 0.540 (75°) | 0.63 pt |

The SVM and Logistic Regression rows have one seed, the XGBoost rows three. All classical models lose between 1.0 and
2.6 points from 0° to their worst angle, and their sensitivity (0.40 to 0.79 points) lies in the range of the
unaugmented standard deep models (0.37 to 0.66 points) and above every rot/flip-augmented model (at most 0.29
points). HOG-only
XGBoost, whose gradient-orientation histograms change with rotation, has the largest drop (2.6 points, worst at 75°).
Morphology-only XGBoost, built from rotation-invariant statistics, is the most stable classical model, but it still
varies by 0.40 points: the rotated images are interpolated, and the segmentation is recomputed on each of them. Orientation is
therefore not what separates the classical models from the deep ones: even the best of them, full-feature XGBoost,
never exceeds 0.705 at any tested angle, more than 0.10 below the worst angle of the weakest deep model
(unaugmented ViT-S/16, 0.808).

**An interpolation effect, not an orientation effect.** The small variation that remains is systematic. Every
standard model is about 0.5 points *less* accurate at the four exact angles (0°, 90°, 180°, 270°) than at the 20 interpolated ones
(ResNet-50 0.869 vs 0.874; ConvNeXt-T 0.874 vs 0.879; ViT-S 0.871 vs 0.876; SmallCNN 0.832 vs 0.837). The `rotflip`
policy draws training angles from U[0°, 360°) and rotates bilinearly. Almost every training image is therefore
slightly smoothed by interpolation, whereas test images at multiples of 90° are not. The models are thus tuned to
interpolated images, and the unrotated test set is marginally out of distribution. This also explains why accuracy
averaged over angles is slightly *higher* than at 0°. Two further experiments confirm this explanation (below).

**Without augmentation the models do become orientation-dependent, but only mildly.**

| model (no aug.) | acc at 0° | exact 90°/180°/270° | 20 interpolated angles | worst angle | orientation sensitivity |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 0.851 | 0.841 | 0.836 | 0.828 (285°) | 0.52 pt |
| ConvNeXt-T | 0.844 | 0.833 | 0.832 | 0.823 (240°) | 0.66 pt |
| ViT-S/16 | 0.817 | 0.816 | 0.814 | 0.808 (300°) | 0.37 pt |
| ResNet-50 + TTA-8 | 0.861 | 0.861 | 0.858 | 0.856 (45°) | 0.16 pt |
| Equivariant CNN (D4) | 0.858 | 0.858 | 0.857 | 0.855 (30°) | 0.11 pt |

The three standard models are all best at 0°, the orientation they were trained on. The CNNs lose about one point at the exact 90°
rotations and 1.3-1.5 points at the interpolated angles. The ViT is uniformly low at every angle (0.81-0.82): its
deficit is not about orientation. Their orientation sensitivity is two to three times that of the
augmented models (0.52-0.66 vs 0.25-0.28 points), but the worst angle is still only about 2.2 points below 0°.
Galaxy images thus carry little orientation-specific information that the models could overfit to, which is plausible:
the sky has no preferred "up".

**The interpolation effect confirmed.** The angle pattern of these models is the mirror image of the augmented ones.
Trained only on un-interpolated images, they do *better* at exact 90° multiples than at interpolated angles (ResNet-50
0.841 vs 0.836). The augmented models, trained mostly on interpolated images, do *worse* there (0.868 vs 0.874).
The decisive check is `resnet50_d4`, trained on rotated images that are *never* interpolated:

| ResNet-50 trained with | acc at 0° | exact 90°/180°/270° | 20 interpolated angles | interpolated − exact | orientation sensitivity |
|---|---:|---:|---:|---:|---:|
| rot/flip (continuous, interpolated) | 0.869 | 0.868 | 0.874 | +0.57 pt | 0.28 pt |
| D4 (exact only) | 0.870 | 0.869 | 0.859 | −0.93 pt | 0.45 pt |
| none | 0.851 | 0.841 | 0.836 | −0.49 pt | 0.52 pt |

The D4 model is as accurate at the four exact angles as at 0° (0.869-0.870, as good as rot/flip), yet loses about one
point at the interpolated angles (worst: 0.852 at 30°). The sign of the interpolated-minus-exact gap follows the training
images: positive when training used interpolation, negative when it did not. Part of what a rotation sweep measures is
thus sensitivity to interpolation smoothing, not to orientation. This matters for any study that uses continuous-angle
rotation sweeps.

**Regularisation or invariance?** Augmentation's benefit can be split by evaluating at 0°, where no rotation is
involved. For ResNet-50 the gap is 1.8 points of accuracy at 0° and 3.6 points averaged over all angles; for ConvNeXt-T
it is 2.9 and 4.6 points. So about half (ResNet-50) to 60 % (ConvNeXt-T) of the benefit appears even on unrotated
images. That part is regularisation from more diverse training data. The rest is invariance to rotations the model
would otherwise not have seen. The preliminary single-seed run of the progress report had suggested mostly
regularisation; the final runs show both matter about equally for the CNNs. For ViT-S the split is very different:
the gap is 5.5 points at 0° and 6.1 points over all angles, so about 90 % of its benefit is regularisation. The ViT
needs augmentation mainly as extra training data, not to become rotation-invariant.

## Equivariant architecture (#13)

The D4-equivariant steerable CNN (1.4 M parameters, trained from scratch; see the
escnn section) is invariant to the eight dihedral views by construction. With rot/flip augmentation it reaches test
macro-F1 0.852 ± 0.011. That is +0.042 over SmallCNN, a non-equivariant CNN of similar size that is also trained from
scratch (95 % CI +0.033 to +0.053, McNemar p < 10⁻²³). Paired by seed, the gains are +0.021, +0.084 and +0.022, each
significant (McNemar p ≤ 0.013). The average is inflated by SmallCNN seed 1, which stopped early at epoch 19 (test
macro-F1 0.759, against 0.827 and 0.842 for the two seeds that trained all 60 epochs). About +0.02 is therefore the
robust estimate. It is also level with ResNet-50, which has about 17 times more
parameters: +0.006 against ResNet-50 from scratch (CI −0.003 to +0.016) and −0.005 against pretrained ResNet-50
(CI −0.015 to +0.004, p = 0.85). The built-in symmetry also makes the model less dependent on augmentation. Without
augmentation it still reaches 0.839 ± 0.008, and augmentation adds +0.012 (CI +0.004 to +0.021, p < 0.001), less than
half the gain for ResNet-50 (+0.029) and ConvNeXt-T (+0.033). Some gain is expected, because D4 covers only 90°
rotations and flips, so intermediate angles must still be learned from the data. Without augmentation the equivariant
model is ahead of ResNet-50 by +0.011, which is borderline (CI −0.000 to +0.023, p = 0.058).

**Rotation sweep of the equivariant model.** The TTA-8 evaluation confirms the construction. On every seed, averaging
over the eight dihedral views leaves test macro-F1 unchanged (+0.000), and the predicted class probabilities at 90°,
180° and 270° differ from those at 0° by at most 0.001, which is numerical rounding. The 24-angle sweep shows that the
model is also nearly invariant at the angles that D4 does not cover. With rot/flip augmentation, its orientation
sensitivity is 0.16 points, the lowest of all augmented models (0.25 to 0.29), and its worst angle is only 0.01 points
below 0°. Without augmentation it stays at 0.11 points, with the worst angle (0.855 at 30°) 0.26 points below 0°. The
standard CNNs trained without augmentation reach 0.52 to 0.66 points and lose more than 2 points at their worst angle
(ResNet-50: 0.851 to 0.828). The equivariant model therefore does not need augmentation to become rotation-invariant.
For this model, augmentation raises the level (+0.012 macro-F1, 1.2 points of accuracy at 0°) rather than the
invariance. It is also the model least affected by interpolation: the gap between interpolated and exact angles is
+0.32 points with augmentation and −0.07 points without, against +0.57 and −0.49 points for ResNet-50.

## Synthesis: what matters most?

Effects on test macro-F1 (unrotated test set, 3 seeds; significance from paired bootstrap + McNemar):

| factor | Δ test macro-F1 | significant? |
|---|---:|---|
| (d) architecture: SmallCNN → ResNet-50, both from scratch (E2) | +0.036 (per seed +0.022 / +0.085 / +0.002) | mean only: driven by SmallCNN seed 1, which stopped early; n.s. on seed 2 |
| (e) ImageNet pretraining, ResNet-50 (scratch → fine-tuned, E2) | +0.012 | yes, p = 0.019 |
| (e) ImageNet pretraining, ViT-S/16 (scratch → fine-tuned, E2) | about +0.38 | scratch arm unstable (E2 section) |
| (a) rotation/flip augmentation, ViT-S/16 | +0.077 | yes, p < 10⁻⁴⁰ |
| (a) rotation/flip augmentation, CNNs (ResNet-50 / ConvNeXt-T) | +0.029 / +0.033 | yes, p < 10⁻⁶ |
| (a′) exact D4 instead of continuous rot/flip (ResNet-50) | −0.006 | no (p = 0.84) |
| (b) TTA-8 on rot/flip models (CNNs) | +0.009 to +0.013 | yes, p < 0.001 |
| (b) TTA-8 on rot/flip ViT-S/16 | +0.005 | borderline |
| (d) architecture among pretrained models (ResNet-50 → ConvNeXt-T / ViT-S) | +0.004 | no |
| (c) equivariant architecture: SmallCNN → escnn D4 (similar size, both from scratch) | +0.042 (per seed +0.021 / +0.084 / +0.022) | yes, on every seed (p ≤ 0.013); robust size ≈ +0.02 |
| (c) escnn D4 (1.4 M, scratch) vs pretrained ResNet-50 (23.5 M) | −0.005 | no (p = 0.85) |
| (a) rotation/flip augmentation, escnn D4 | +0.012 | yes, p < 0.001 |
| (b) TTA-8 on escnn D4 | +0.000 | – (exact invariance by construction) |

**Answer to RQ1.** Orientation matters, but mostly as a *training* issue. Rotation/flip augmentation is worth about
three points of macro-F1 for CNNs and almost eight for the ViT, and TTA-8 adds about one more. For the CNNs, the two
together (+0.040 to +0.042) are about ten times the difference between the three pretrained architectures, larger
than the move from SmallCNN to ResNet-50 (+0.036 on average, but only +0.002 to +0.022 on the two SmallCNN seeds
that trained fully), and more than three times what ImageNet pretraining adds to
ResNet-50 (+0.012, E2). Only for the ViT does pretraining matter more (E2). The 8 lossless dihedral views already give the full benefit on unrotated images.
Once augmentation is used, every model family is nearly rotation-invariant (the std of the accuracy over 360° is below
0.3 points, and no angle is more than 0.3 points worse than 0°), and CNN and ViT perform the same. Without it, the ViT falls far behind. The architecture's inductive bias
therefore matters exactly when orientation is *not* handled in training. Building the symmetry into the architecture
is the most parameter-efficient route: a D4-equivariant CNN with 1.4 M parameters and no pretraining matches
pretrained ResNet-50, and it gains less than half as much from augmentation as the standard CNNs. It is also the most
rotation-invariant model even without augmentation (orientation sensitivity 0.11 points, against 0.52 to 0.66 for the
unaugmented standard CNNs), so it needs augmentation only for accuracy, not for invariance.

## Reproduction

See `docs/E1_RUNBOOK.md`. Configs: `configs/experiments/e1_orientation/`. Tables and figure:
`python scripts/aggregate_results.py`.
