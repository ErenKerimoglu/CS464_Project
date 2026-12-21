<!-- Draft (#27, owner: Eren). Numbers from results/tables/{main_table,e1_table,e1_rotation,e2_transfer_summary}.md. -->

# Abstract

A galaxy's morphology does not depend on its orientation on the sky, but a standard convolutional network is not
rotation-invariant. We ask how much building this symmetry into a classifier helps, compared with changing the model
family. On a deduplicated version of Galaxy10 DECaLS (17,618 images, ten classes, one frozen split), we compare
classical models on hand-crafted features, a small CNN, ImageNet-pretrained ResNet-50, ConvNeXt-Tiny and ViT-S/16,
and a D4-equivariant steerable CNN. Deep models are trained with three seeds and compared with paired significance
tests. Rotation and flip augmentation improves test macro-F1 by 0.029 to 0.033 for the CNNs and by 0.077 for the ViT,
and averaging over eight rotated and flipped views at test time adds about 0.01. In contrast, the three pretrained
architectures differ by at most 0.004, and ImageNet pretraining adds 0.012 to ResNet-50. With augmentation, every deep
model is nearly rotation-invariant. The equivariant CNN, with 1.4 million parameters and no pretraining, reaches
0.852 macro-F1, level with pretrained ResNet-50 (0.857), and it remains rotation-invariant even without augmentation.
Rotation sweeps also reveal an interpolation effect: models trained on interpolated rotations are slightly worse at
exact 90° angles. The best classical model reaches 0.652. Handling orientation matters more than the choice among
modern architectures.
