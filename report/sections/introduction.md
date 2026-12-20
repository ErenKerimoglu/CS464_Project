<!-- Draft (#27, owner: Eren). Every number comes from results/tables/{main_table,e1_table,e1_rotation,
     e2_transfer_summary,e4_imbalance_summary}.md or `scripts/aggregate_results.py --compare`, as quoted in the
     experiment sections. TODO markers wait for E3 (#20) and E5 (#22). -->

# Introduction

**Motivation.** Galaxy morphology records how a galaxy formed and evolved. Modern imaging surveys such as the DESI
Legacy Imaging Surveys (Dey et al. 2019) observe far more galaxies than volunteers can label, so large catalogues like
Galaxy Zoo DECaLS (Walmsley et al. 2022) already combine volunteer votes with deep-learning predictions. Automatic
classifiers are therefore part of how morphology catalogues are built, and it matters which design choices actually
make them better.

**Orientation as a known symmetry.** A galaxy's morphology does not depend on how it happens to be oriented on the
sky: a barred spiral is a barred spiral at any rotation angle and in either mirror image. A standard convolutional
network is not invariant to rotations, so this symmetry has to be built in. There are three common ways to do it:
show the model rotated and flipped copies during training (data augmentation), average its predictions over rotated
copies at test time (test-time augmentation, TTA), or use an architecture that is equivariant to rotations by
construction. All three appear in the galaxy-morphology literature (Section 2), but they are rarely compared with
each other, or with the effects of other design choices such as the model family or pretraining, under one controlled
protocol.

**This study.** We train eight types of model on Galaxy10 DECaLS (Leung & Bovy), 17,736 galaxy images in ten
morphology classes. These are three classical models on hand-crafted features (logistic regression, an RBF support
vector machine and XGBoost), a small CNN trained from scratch, three ImageNet-pretrained networks (ResNet-50,
ConvNeXt-Tiny and ViT-S/16) and a D4-equivariant steerable CNN. All models use the same deduplicated, frozen split
and the same image geometry. Deep models are trained with three seeds, and comparisons use paired bootstrap
intervals and McNemar tests. Our main research question is:

* **RQ1.** How much does building in rotation invariance (augmentation, TTA, an equivariant architecture) improve
  accuracy and macro-F1, compared with changing the model family?

Five secondary questions use the same protocol: whether ImageNet pretraining helps on astronomical images (RQ2, E2),
how data-efficient each approach is (RQ3, E3), how rare and visually similar classes affect the models (RQ4, E4),
how robust the models are to the conditions of weaker telescopes (RQ5, E5), and which errors the models make (RQ6,
E6).

**Findings.** Test macro-F1 is used throughout, because the classes are imbalanced.

* **Augmentation is the largest effect we can control for the CNNs.** Rotation/flip augmentation adds +0.029
  (ResNet-50) and +0.033 (ConvNeXt-T), and the ViT needs it far more (+0.077). TTA over the eight dihedral views adds
  about +0.01 more. With augmentation, every deep model is nearly rotation-invariant: over a full turn, the standard
  deviation of its accuracy is below 0.3 points, and no angle is more than 0.3 points worse than 0°.
* **The model family matters less.** The three pretrained architectures are within 0.004 of each other (not
  significant). ImageNet pretraining adds only +0.012 for ResNet-50, though the ViT depends on it heavily (E2).
* **An equivariant architecture is the most parameter-efficient route.** A D4-equivariant CNN with 1.4 million
  parameters, trained from scratch, reaches 0.852 and is level with pretrained ResNet-50 (0.857, 23.5 million
  parameters; not significant). It also gains less than half as much from augmentation (+0.012) as the standard
  CNNs.
* **Rotation sweeps partly measure interpolation.** Models trained with continuously rotated (interpolated) images
  are about 0.5 points worse at exact multiples of 90°, where test images are not interpolated, and models trained
  without interpolation show the opposite pattern.
* **Learned features beat hand-crafted ones by a wide margin.** The best classical model (XGBoost, 0.652) is more than
  0.15 below every pretrained network. Class-imbalance methods (weighted loss, focal loss, oversampling) raise the
  recall of some rare classes but do not improve macro-F1 (E4).

<!-- TODO (#20, #22): add one finding each for data efficiency (E3) and robustness (E5) once their results are merged. -->

**Organization.** Section 2 reviews related work. Section 3 describes the dataset, the deduplication and the image
geometry, and Section 4 the experimental setup. Section 5 presents the models, Sections 6 to 11 the experiments, with
the orientation study (E1) first, and Section 12 discusses limitations before Section 13 concludes.

<!-- Section numbers follow the order in issue #27 and must be checked when the final document is assembled. -->
