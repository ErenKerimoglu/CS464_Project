# Rotation-equivariant CNN

The steerable CNN receives three bands as scalar fields. We resize the center
crop to an odd 129-pixel grid and apply a circular mask. Five steerable
convolution blocks use regular representations, batch normalization and ReLU,
with anti-aliased downsampling after the first four blocks. Pooling over the
group and spatial dimensions produces an invariant representation for the MLP
classifier.

D4 models quarter-turns and reflections. C8 models rotations by multiples of
45 degrees. Quarter-turns align with the pixel grid, so they can be checked
without interpolation. Both architectures are trained from scratch. The
default training recipe uses AdamW with an initial learning rate of 0.001, up
to 60 epochs and checkpoint selection by validation macro-F1.

For group selection, D4 and C8 used width 32, seed 0, the full frozen
training split, rotation/flip augmentation, and the same 15-epoch schedule.
The saved D4 checkpoint achieved validation macro-F1 of 0.8855 versus
0.8799 for C8. We selected D4 for tuning. [Group selection results](../../results/tables/escnn_group_selection.md)

Optuna searched learning rate, weight decay, and width on half of the
training split with a 15-epoch budget per trial. Four trials completed and
eight were pruned. The default configuration won with validation macro-F1
0.8659. The final recipe used learning rate 0.001, weight decay 0.05, width 32,
and batch size 32. [Tuning summary](../../results/optuna/escnn_d4.json)

On the full frozen split, across seeds 0, 1, and 2, D4 achieved test
macro-F1 of 0.852 ± 0.011 with rotation/flip augmentation and
0.839 ± 0.008 without augmentation (mean ± sample standard deviation).
Mean test accuracy was 87.0% and 85.8%, respectively. The paired bootstrap
estimated a macro-F1 gain of 1.24 percentage points (95% CI 0.4 to 2.1).
This comparison measures the effect of training augmentation within D4.
[Augmented run](../../results/tables/model_family.md) ·
[Unaugmented run](../../results/tables/e1_orientation.md)

Parameter counts and synthetic GPU timings are recorded in the
[run registry](../../docs/RUNS.md#escnn-model-benchmark).
