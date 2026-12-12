<!-- Draft (#17, #23, owner: Eren). Every number must come from results/tables/{e1_table,e1_rotation}.md and
     `scripts/aggregate_results.py --compare`; regenerate with `python scripts/aggregate_results.py`.
     TODO markers wait for the runs in docs/E1_RUNBOOK.md (sessions A-C), escnn (#13) and the classical sweeps (#24). -->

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

**E1a** compares the policies on the standard test set (ResNet-50 and ConvNeXt-T, 3 seeds each).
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

<!-- TODO (session B): the `none` column, the augmentation effect and its --compare line. -->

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

<!-- TODO (session B): add the `none` curves; the question is whether they dip at the interpolated angles. -->

**Preliminary result for the `none` arm (progress report, ResNet-50, one seed, untuned).** Without augmentation, accuracy averaged over
the 24 angles fell from 0.876 to 0.836. The orientation sensitivity, however, stayed small in both cases (0.31 vs 0.48
points). The model without augmentation is almost uniformly worse at *every* angle, not much worse at the rotated
ones. This suggests that most of the gain from rotation/flip augmentation is regularisation (more distinct training
images), not learned invariance. The final 3-seed runs must confirm or reject this reading. The comparison that
separates the two explanations is the drop between 0° and the worst angle, set against the overall gap.

## Synthesis: what matters most?

<!-- TODO (#23): one table of Δ test macro-F1 for (a) rot/flip augmentation, (b) TTA-8, (c) equivariant
     architecture, next to (d) the gaps between model families from the main table (SmallCNN → ResNet-50 ≈ +0.05,
     ResNet-50 → ConvNeXt-T ≈ +0.003). Then answer RQ1 in two sentences. -->

## Reproduction

See `docs/E1_RUNBOOK.md`. Configs: `configs/experiments/e1_orientation/`. Tables and figure:
`python scripts/aggregate_results.py`.
