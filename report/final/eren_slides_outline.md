# Slides outline: introduction, dataset, E1 orientation (Eren)

Seven slides, about 5 minutes. Every number comes from `results/tables/` (main_table, e1_table, e1_rotation) and
`report/sections/dataset.md`. Figures are taken from `results/figures/` as they are, not redrawn.
All placeholders are filled; the classical sweeps (#24, #89) came in before the results freeze.

---

## 1. Title

*Does Orientation Matter? Galaxy Morphology Classification on Galaxy10 DECaLS*
CS464, Group 10: Eren Kerimoğlu, Ege Ural, Yunus Dildar Çelik, Berkay Ataman, Eftelya Çoban.

## 2. Problem and question

- Task: classify a galaxy image into one of 10 morphology classes (Galaxy Zoo DECaLS labels).
- A galaxy's class does not depend on its orientation on the sky, but a standard CNN is not rotation-invariant.
- Three ways to build the symmetry in: augmentation during training, averaging over 8 rotated/flipped views at test
  time (TTA-8), or a rotation-equivariant architecture.
- **Main question (RQ1):** how much does building in rotation invariance help, compared with changing the model
  family (classical ML, CNNs, ViT)?
- Figure: 3-4 example galaxies, one per class (crop from `results/figures/eda/samples_grid_crop180.png`).

> Say: "The same galaxy rotated is still the same class, so orientation should not matter. We test whether it does,
> and whether handling it matters more than picking a better model."

## 3. Dataset

- Galaxy10 DECaLS: 17,736 colour images, 256 × 256 px, g/r/z bands, 10 classes.
- Imbalanced: the largest class has 2,645 images and the smallest 334 (Cigar-shaped).
- **Deduplication finding:** 59 pairs at the same sky position are pixel-identical images with two different labels.
  We drop both copies (118 images), leaving 17,618, so our numbers are not directly comparable with papers using all
  17,736.
- One frozen stratified split: 12,332 / 2,643 / 2,643 (train/val/test), the same for every model.
- Figure: class counts (`results/figures/eda/class_counts.png`).

## 4. A rotation-safe protocol

- Rotate the full 256 px image, then centre-crop 180 px (< 256/√2), then resize. No angle ever shows empty corners,
  so a rotation sweep measures orientation and not border artefacts.
- Every deep model: 3 seeds; checkpoint chosen on validation macro-F1; test set used once.
- Comparisons: paired bootstrap and McNemar on the same 2,643 test galaxies.
- Simple diagram: 256 px image → rotate θ → crop 180 px → resize (draw in the slide tool, three boxes).

## 5. Result 1: augmentation matters more than the model family

Table (test macro-F1, mean of 3 seeds, from `results/tables/e1_table.md`):

| model | no aug. | rot/flip aug. | + TTA-8 |
|---|---:|---:|---:|
| ResNet-50 | 0.829 | 0.857 | 0.869 |
| ConvNeXt-T | 0.828 | 0.861 | 0.870 |
| ViT-S/16 | 0.784 | 0.861 | 0.866 |
| Equivariant CNN (D4), 1.4M params | 0.839 | 0.852 | 0.852 (no change: exactly invariant) |

- Augmentation: +0.029 (ResNet-50), +0.033 (ConvNeXt-T), +0.077 (ViT). TTA-8 adds about +0.01 more for the CNNs.
- With augmentation, the three pretrained families are within 0.004 of each other (not significant).
- The equivariant CNN (1.4M parameters, from scratch) is level with pretrained ResNet-50 (23.5M; not significant).

> Say: "The biggest lever is not which network you pick, it is whether the model sees rotated galaxies."

## 6. Result 2: accuracy versus rotation angle (headline figure)

- Figure: `results/figures/e1/accuracy_vs_angle.png`, full width.
- With augmentation, every deep model is nearly rotation-invariant: the std of its accuracy over 24 angles is below
  0.3 points.
- Without augmentation, accuracy drops by up to 2.3 points at the worst angle (ResNet-50: 0.851 → 0.828).
- **Interpolation effect:** models trained on interpolated rotations are about 0.5 points worse at exact multiples
  of 90°. The ResNet-50 trained only on exact 90° rotations (D4 aug.) shows the opposite: it drops 1.75 points at
  off-grid angles (0.870 → 0.852 at 30°). Part of what a rotation sweep measures is interpolation, not orientation.
- The equivariant CNN is the most invariant model: 0.16 points with augmentation, and still 0.11 points without it
  (the standard CNNs without augmentation: 0.52-0.66). It needs augmentation for accuracy, not for invariance.
- Classical models (bottom-right panel; morphology-based models at 8 angles, HOG-only XGBoost at 24): orientation
  sensitivity 0.40-0.79 points, about the same as the unaugmented deep models. Their problem is accuracy, not
  orientation: the best, full-feature XGBoost, never exceeds 0.705 at any angle.

## 7. Take-aways for RQ1

1. Building in rotation invariance helps more than changing the model family: augmentation +0.03 to +0.08 macro-F1,
   family differences ≤ 0.004.
2. An equivariant architecture gets there with 17× fewer parameters and no pretraining.
3. Rotation sweeps need care: interpolation can look like orientation sensitivity.

> Hand over to the next speaker (models / E2).
