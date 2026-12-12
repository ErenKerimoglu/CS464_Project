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

<!-- TODO (session A + B): paste results/tables/e1_table.md (macro-F1 table + effects) and the two --compare lines. -->

## E1b: accuracy under test-time rotation

<!-- TODO (session A + B): Figure results/figures/e1/accuracy_vs_angle.pdf and results/tables/e1_rotation.md. -->

**Preliminary result (progress report, ResNet-50, one seed, untuned).** Without augmentation, accuracy averaged over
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
