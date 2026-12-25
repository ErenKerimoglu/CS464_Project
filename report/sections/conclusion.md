<!-- Draft (#27, owner: Eren). Numbers from results/tables/{main_table,e1_table,e1_rotation,e2_transfer_summary,
     e4_imbalance_summary}.md and the experiment sections. The limitations are Berkay's section (limitations.md);
     this section only points to them. -->

# Conclusions

**Answer to the research question.** Orientation matters, but mainly as a question of how a model is trained, not of
which model is chosen. Rotation and flip augmentation improves test macro-F1 by 0.029 (ResNet-50), 0.033
(ConvNeXt-T) and 0.077 (ViT-S/16), and test-time averaging over the eight dihedral views adds about 0.01 more for the
CNNs. Both gains are larger than the differences between the three pretrained architectures (at most
0.004, not significant), and augmentation also adds more than ImageNet pretraining does for ResNet-50 (0.012). Once augmentation is
used, every deep model is nearly rotation-invariant: the standard deviation of its accuracy over a full turn stays
below 0.3 points. Building the symmetry into the architecture is the most parameter-efficient option. The
D4-equivariant CNN, with 1.4 million parameters and no pretraining, is level with pretrained ResNet-50 (0.852 vs
0.857, not significant) and is the most rotation-invariant model even without augmentation.

**What we learned about the methods.**

* *Augmentation and test-time augmentation* are cheap and helped every standard network we tested. About half of the augmentation gain for the
  CNNs appears on unrotated test images, so augmentation acts partly as a regulariser and partly as a source of
  invariance. For the ViT, almost all of the gain is regularisation.
* *Equivariant networks* deliver the invariance they promise. Test-time averaging changes nothing for them, because
  their predictions are already identical for the eight dihedral views. Augmentation still raised their accuracy by
  0.012, because the D4 group covers only 90° rotations and flips. The price is training time: the equivariant CNN was
  the slowest model to train (48 minutes per seed).
* *Pretraining* matters very differently across architectures. It adds 0.012 to ResNet-50, which reaches 0.845 even
  from scratch, but it is essential for the ViT, which falls to 0.478 without it. A linear probe on frozen ImageNet
  features reaches only 0.51 to 0.55, so the features have to be fine-tuned for galaxy images.
* *Hand-crafted features* are far behind. The best classical model, XGBoost on HOG, colour and morphology features,
  reaches 0.652, more than 0.2 below the pretrained networks.
* *Class-imbalance methods* (weighted loss, focal loss, oversampling) shift recall between classes but do not improve
  macro-F1. The hardest class, Disturbed, stays below 0.6 recall for every deep model. Most errors fall between
  visually similar classes, such as Disturbed and loose spirals, and tight and loose spirals.
* *Rotation sweeps need care.* Interpolating the image when rotating it changes the test distribution: models trained
  on interpolated rotations are about 0.5 points worse at exact 90° angles, and models trained without interpolation
  show the opposite pattern. Part of what a rotation sweep measures is therefore sensitivity to interpolation, not to
  orientation.
* *Data quality.* The 59 duplicate pairs in Galaxy10 DECaLS are identical images with two different labels. Removing
  them before splitting prevents leakage and label conflicts, but it means our numbers are not directly comparable
  with published results on the full dataset.

**Future directions.** The limitations of this study are discussed in Section 7.1. The most interesting open
question is data efficiency: an equivariant model does not have to learn the symmetry from data, so it should lose
less accuracy when trained on a fraction of the training set. Robustness to the noise, blur and lower resolution of
weaker telescopes, attention maps that show whether the models look at the galaxy or at nearby sources, equivariance
to finer rotation groups combined with pretraining, and transfer to the lower-resolution SDSS version of Galaxy10 are
further directions that our code already partly supports.

<!-- If E3 (#20) or E5 (#22) results are merged before the results freeze (22 Dec), replace the matching future
     direction with their result. -->
