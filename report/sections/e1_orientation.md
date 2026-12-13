<!-- Draft (#17, #23, owner: Eren). Every number must come from results/tables/{e1_table,e1_rotation}.md and
     `scripts/aggregate_results.py --compare`; regenerate with `python scripts/aggregate_results.py`.
     Sessions A and B are in. TODO markers wait for escnn (#13), the classical sweeps (#24) and optional session C. -->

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

**E1a** compares the policies on the standard test set (`none`: ResNet-50 and ConvNeXt-T; `rotflip` and TTA-8: all
four families; 3 seeds each).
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
hyperparameters unchanged, costs about three points of test macro-F1 on the *unrotated* test set:

| model | no aug. | no aug. + TTA-8 | rot/flip | rot/flip + TTA-8 | Δ augmentation (95 % CI), McNemar p |
|---|---:|---:|---:|---:|---|
| ResNet-50 | 0.829 ± 0.009 | 0.835 ± 0.005 | 0.857 ± 0.005 | 0.869 ± 0.002 | +0.029 (+0.017 to +0.040), 4 × 10⁻⁷ |
| ConvNeXt-T | 0.828 ± 0.011 | 0.845 ± 0.007 | 0.861 ± 0.003 | 0.870 ± 0.004 | +0.033 (+0.023 to +0.044), 9 × 10⁻¹⁵ |

(`aggregate_results.py --compare model_family/<m> e1_orientation/<m>_none`.) TTA-8 also helps the models trained
without augmentation: +0.018 for ConvNeXt-T (+0.010 to +0.026), and +0.006 for ResNet-50, where the interval touches
zero (−0.002 to +0.016). TTA-8 cannot replace augmentation, though: ResNet-50 trained without augmentation and
evaluated with TTA-8 stays 0.022 below the plain rot/flip model (−0.034 to −0.010). The two are complementary:
the best result of the study (0.869-0.870) combines both.

**Caveat.** Without augmentation the two models train very differently. ConvNeXt-T overfits quickly, and early
stopping picks epochs 4-12. ResNet-50 instead reaches its best validation score at epochs 25-29 of 30, so it may
have gained a little more with a longer schedule. We kept the tuned schedule fixed for a controlled comparison. For
ResNet-50, the augmentation effect may therefore be slightly overestimated.

## E1b: accuracy under test-time rotation

**Models trained with rotation augmentation are almost perfectly rotation-invariant**
(Figure: `results/figures/e1/accuracy_vs_angle.pdf`; table: `results/tables/e1_rotation.md`):

| model (rot/flip) | acc at 0° | mean over 24 angles | worst angle | orientation sensitivity |
|---|---:|---:|---:|---:|
| ResNet-50 + TTA-8 | 0.880 | 0.884 | 0.880 (0°) | 0.26 pt |
| ConvNeXt-T | 0.873 | 0.878 | 0.872 (180°) | 0.25 pt |
| ViT-S/16 | 0.872 | 0.875 | 0.869 (180°) | 0.27 pt |
| ResNet-50 | 0.869 | 0.873 | 0.866 (90°) | 0.28 pt |
| SmallCNN | 0.832 | 0.836 | 0.829 (270°) | 0.29 pt |

Across the full circle, the std of the accuracy over angles stays below 0.3 points for every family. That is about the
size of the seed-to-seed standard deviation, and far smaller than the 4-point gap between SmallCNN and the pretrained
models. No angle is
worse than 0° by more than 0.3 points. The CNN and the ViT behave the same way, so with augmentation the missing
convolutional prior does not show up as orientation sensitivity.

**An interpolation effect, not an orientation effect.** The small variation that remains is systematic. Every model
is about 0.5 points *less* accurate at the four exact angles (0°, 90°, 180°, 270°) than at the 20 interpolated ones
(ResNet-50 0.869 vs 0.874; ConvNeXt-T 0.874 vs 0.879; ViT-S 0.871 vs 0.876; SmallCNN 0.832 vs 0.837). The `rotflip`
policy draws training angles from U[0°, 360°) and rotates bilinearly. Almost every training image is therefore
slightly smoothed by interpolation, whereas test images at multiples of 90° are not. The models are thus tuned to
interpolated images, and the unrotated test set is marginally out of distribution. This also explains why accuracy
averaged over angles is slightly *higher* than at 0°. The optional `resnet50_d4` run (exact rot90/flip augmentation
only, no interpolation) tests this explanation: it should remove the dip at 90° multiples.

**Without augmentation the models do become orientation-dependent, but only mildly.**

| model (no aug.) | acc at 0° | exact 90°/180°/270° | 20 interpolated angles | worst angle | orientation sensitivity |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 0.851 | 0.841 | 0.836 | 0.828 (285°) | 0.52 pt |
| ConvNeXt-T | 0.844 | 0.833 | 0.832 | 0.823 (240°) | 0.66 pt |
| ResNet-50 + TTA-8 | 0.861 | 0.861 | 0.858 | 0.856 (45°) | 0.16 pt |

Both are best at 0°, the orientation they were trained on. They lose about one point at the exact 90° rotations and
1.3-1.5 points at the interpolated angles. Their orientation sensitivity is two to three times that of the
augmented models (0.52-0.66 vs 0.25-0.28 points), but the worst angle is still only about 2.2 points below 0°.
Galaxy images thus carry little orientation-specific information that the models could overfit to, which is plausible:
the sky has no preferred "up".

**The interpolation effect confirmed.** The angle pattern of these models is the mirror image of the augmented ones.
Trained only on un-interpolated images, they do *better* at exact 90° multiples than at interpolated angles (ResNet-50
0.841 vs 0.836). The augmented models, trained mostly on interpolated images, do *worse* there (0.868 vs 0.874).
Part of what a rotation sweep measures is thus sensitivity to interpolation smoothing, not to orientation. This
matters for any study that uses continuous-angle rotation sweeps.

**Regularisation or invariance?** Augmentation's benefit can be split by evaluating at 0°, where no rotation is
involved. For ResNet-50 the gap is 1.8 points of accuracy at 0° and 3.6 points averaged over all angles; for ConvNeXt-T
it is 2.9 and 4.6 points. So about half (ResNet-50) to 60 % (ConvNeXt-T) of the benefit appears even on unrotated
images. That part is regularisation from more diverse training data. The rest is invariance to rotations the model
would otherwise not have seen. The preliminary single-seed run of the progress report had suggested mostly
regularisation; the final runs show both matter about equally.

## Synthesis: what matters most?

Effects on test macro-F1 (unrotated test set, 3 seeds; significance from paired bootstrap + McNemar):

| factor | Δ test macro-F1 | significant? |
|---|---:|---|
| (d) pretraining: SmallCNN (scratch) → ResNet-50 (ImageNet) | +0.048 | yes (model-family section) |
| (a) rotation/flip augmentation (ResNet-50 / ConvNeXt-T) | +0.029 / +0.033 | yes, p < 10⁻⁶ |
| (b) TTA-8 on rot/flip models (CNNs) | +0.009 to +0.013 | yes, p < 0.001 |
| (b) TTA-8 on rot/flip ViT-S/16 | +0.005 | borderline |
| (d) architecture among pretrained models (ResNet-50 → ConvNeXt-T / ViT-S) | +0.004 | no |
| (c) rotation-equivariant architecture (escnn) | – | pending (#13) |

**Answer to RQ1.** Orientation matters, but mostly as a *training* issue. Rotation/flip augmentation is worth about
three points of macro-F1, and TTA-8 adds about one more. Together (+0.040 to +0.042) they are about ten times the
difference between the three pretrained architectures, and second only to pretraining itself. Once augmentation is used, every
model family is nearly rotation-invariant (accuracy varies by < 0.3 points over 360°). Choosing between CNN and ViT
therefore matters far less than how orientation is handled in training and inference.

<!-- TODO (#13): fill row (c) once the escnn runs exist. Optional session C (resnet50_d4) tests the interpolation
     explanation directly. -->

## Reproduction

See `docs/E1_RUNBOOK.md`. Configs: `configs/experiments/e1_orientation/`. Tables and figure:
`python scripts/aggregate_results.py`.
