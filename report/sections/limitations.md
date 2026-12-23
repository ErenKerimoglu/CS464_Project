<!-- Draft (#27, owner: Berkay). Section 7.1 of the course outline. Numbers come from results/tables/ and the
     experiment sections; the per-seed significance tests are in experimental_setup.md. -->

# Limitations and future work

## Limitations

**Data.** All results come from one dataset and one frozen split. The labels are volunteer classifications, and some
galaxies are ambiguous: in our review of ResNet-50's 20 most confident errors, 12 showed ambiguous morphology (E6). The
rare classes are small in the test set (50 cigar-shaped galaxies, so one galaxy is 2 points of recall), which makes
their per-class scores noisy. Because we removed the duplicate pairs with conflicting labels before splitting, our
numbers are not directly comparable with published results on the full dataset.

**Seeds and statistics.** Three seeds give only a rough estimate of the variation between training runs. The bootstrap
resamples test galaxies, not runs, the pooled McNemar p-values are too optimistic, and we did not correct for multiple
comparisons. A single unusual run can move an average: SmallCNN's seed 1 stopped early and inflates the gaps measured
against that model.

**Tuning.** The deep models had a light search (12 to 15 trials on half the training set, one seed, with only three or
four trials run to completion), while each classical model had 50 full trials. The new E2 arms were not tuned. In
particular, the ViT trained from scratch was unstable at its learning rate of 10⁻³ and we did not test a lower one, so
its score of 0.478 understates what the architecture can do.

**Fairness of the model comparison.** The models differ in more than their architecture. SmallCNN and ResNet-50 differ
in size, depth and input resolution as well as design. The ViT weights were pretrained on ImageNet-21k and the two CNN
weights on ImageNet-1k, so the tie between the three is not a clean test of CNNs against transformers. Every model sees
only the central 180-pixel crop, so faint outer structure or companion galaxies outside it may be lost.

**Orientation.** Only rotations by multiples of 90° are exact on the pixel grid. Other angles need interpolation, which
itself changes accuracy (E1), and the D4 CNN is exactly invariant only to its eight views. The classical morphology
sweep covers eight angles rather than 24.

## Future work

* **Data efficiency of the deep models.** We measured it for the classical models only. An equivariant CNN does not
  have to learn the symmetry from data, so it may lose less than ResNet-50 when the training set shrinks. The
  configurations for 10, 25 and 50 % of the data are in `configs/experiments/e3_data_eff/`.
* **Robustness to weaker telescopes.** Test the trained models under added noise, blur and lower resolution.
* **Transfer to SDSS.** Galaxy10 SDSS has lower-resolution images and partly different classes. We checked which five
  classes can be matched (`sdss.md`) but did not evaluate the models on them.
* **What the models look at.** Grad-CAM maps would show whether a prediction relies on the galaxy or on nearby
  sources. A run with a larger crop would test whether the removed outer structure matters.
* **Stronger symmetry and pretraining together.** Try finer rotation groups and a pretrained equivariant network.
* **Sounder comparisons.** More seeds, a longer search, ViT and CNN weights with the same pretraining data, and a
  scratch ViT with a lower learning rate and longer warm-up.
