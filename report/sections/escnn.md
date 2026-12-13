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
to 60 epochs and checkpoint selection by validation macro-F1. The architecture
comparison and tuning will determine the group and training settings used in
the final experiments.

For group selection, D4 and C8 used width 32, seed 0, the full frozen
training split, rotation/flip augmentation, and the same 15-epoch schedule.
The saved D4 checkpoint achieved validation macro-F1 of 0.8855 versus
0.8799 for C8. We selected D4 for tuning. [Group selection results](../../results/tables/escnn_group_selection.md)

The default experiment configurations use 32 base regular fields per block
before the scheduled width increases. Parameter counts and synthetic GPU
timings are recorded in the [run registry](../../docs/RUNS.md#escnn-model-benchmark).
