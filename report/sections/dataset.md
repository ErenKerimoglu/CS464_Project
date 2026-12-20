<!-- Draft (#27, owner: Eren). Numbers come from data/splits/{split_v1.csv,removed_v1.csv,dedup_report_v1.json,
     band_stats_v1.json} (written by scripts/prepare_data.py, #3) and results/figures/eda/ (notebooks/00_eda.ipynb, #2). -->

# Dataset and preprocessing

## Data

**Source.** Galaxy10 DECaLS is distributed by astroNN (Leung & Bovy 2019) as one HDF5 file (`Galaxy10_DECals.h5`,
Zenodo record 10845026). It contains 17,736 images of 256 × 256 pixels. For each image it also stores the class label,
sky coordinates (RA, Dec), redshift and pixel scale. The images come from the DESI Legacy Imaging Surveys (Dey et al.
2019). The labels come from volunteer votes in Galaxy Zoo DECaLS (Walmsley et al. 2022): a galaxy is assigned a class
when its vote fractions pass that class's threshold.

**Image properties.** The three channels are the *g*, *r* and *z* photometric bands, shown as an RGB composite. They
are not natural colours. At 0.262″ per pixel an image covers about 67″ × 67″ of sky. The target galaxy is at the centre,
and background stars and neighbouring galaxies are common around it (`results/figures/eda/samples_grid.png`). Galaxies
appear at every orientation, so orientation carries no information about the class. This is the premise of E1.

**Classes and imbalance.** There are ten morphology classes (Table 1). The largest class (Round Smooth, 2,645 images)
is 7.9 times larger than the smallest (Cigar Shaped Smooth, 334 images) (`results/figures/eda/class_counts.png`). This
is why we select models and report results by macro-F1, which weighs every class equally. Several pairs of classes are
visually close: Unbarred Tight vs Loose Spiral, Barred vs Unbarred Spiral, Round Smooth vs In-between Round Smooth,
Cigar Shaped Smooth vs Edge-on, and Disturbed vs Merging. The error analysis (E6) confirms that most mistakes fall in
these pairs.

*Table 1: Classes, original counts, and the frozen split `split_v1` after deduplication.*

| # | class | short | original | after dedup | train | val | test | share |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Disturbed | Dist | 1,081 | 1,051 | 735 | 158 | 158 | 6.0 % |
| 1 | Merging | Merg | 1,853 | 1,839 | 1,287 | 276 | 276 | 10.4 % |
| 2 | Round Smooth | RndSm | 2,645 | 2,635 | 1,845 | 395 | 395 | 15.0 % |
| 3 | In-between Round Smooth | InBtw | 2,027 | 2,021 | 1,415 | 303 | 303 | 11.5 % |
| 4 | Cigar Shaped Smooth | Cigar | 334 | 333 | 233 | 50 | 50 | 1.9 % |
| 5 | Barred Spiral | Barred | 2,043 | 2,038 | 1,426 | 306 | 306 | 11.6 % |
| 6 | Unbarred Tight Spiral | UnbTight | 1,829 | 1,820 | 1,274 | 273 | 273 | 10.3 % |
| 7 | Unbarred Loose Spiral | UnbLoose | 2,628 | 2,596 | 1,818 | 389 | 389 | 14.7 % |
| 8 | Edge-on without Bulge | EdgeNoB | 1,423 | 1,420 | 994 | 213 | 213 | 8.1 % |
| 9 | Edge-on with Bulge | EdgeB | 1,873 | 1,865 | 1,305 | 280 | 280 | 10.6 % |
| | **total** | | **17,736** | **17,618** | **12,332** | **2,643** | **2,643** | |

## Deduplication

We matched all galaxies by sky position, using a KD-tree on unit vectors (equivalent to astropy's
`search_around_sky`) with a radius of 1″, about 4 pixels. This found 59 pairs. In every pair the two images are
pixel-identical, but the labels differ. These are galaxies whose votes passed the thresholds of two classes, so the
catalogue lists them twice. The count is the same at 0.5″, 1″ and 2″, so these are exact positional duplicates. Looser
matches only appear at 5″ (76 groups). Keeping one copy of a pair would mean choosing one of its two labels at random,
so we removed all 118 images, which leaves 17,618 galaxies (`data/splits/removed_v1.csv`). The most common conflicts are
Disturbed ↔ Unbarred Loose Spiral (19 pairs) and Merging ↔ Unbarred Loose Spiral (8). These are also among the pairs
our models confuse most. Deduplication runs before splitting, so no galaxy can appear in two splits. As a consequence,
our results are on the deduplicated set and are not directly comparable with work that uses all 17,736 images.

## Split

We use a single stratified 70/15/15 split (`random_state=464`), made after deduplication: 12,332 training, 2,643
validation and 2,643 test galaxies. No split's class share deviates from the overall share by more than 0.01
percentage points. The split is stored as `data/splits/split_v1.csv`, committed to git and never regenerated: the
build script refuses to overwrite it and checks that a rebuild reproduces it exactly. Every result file records
`split_version: v1`. Hyperparameters and checkpoints are selected on the validation split only, and every model is
evaluated once on the same test split. For the data-efficiency experiment (E3), each training galaxy has a fixed
random rank, so the 10 %, 25 % and 50 % subsets are stratified and nested (10 % ⊂ 25 % ⊂ 50 %).

## Geometry protocol

**Rotation without artefacts.** Rotating a square image by an arbitrary angle leaves empty corners. We avoid them by
always rotating the full 256 × 256 image first and only then taking the central 180 × 180 crop. Because
180 < 256/√2 ≈ 181, the crop contains no padded pixels at any angle. The crop keeps almost every target galaxy whole;
in the sample grids only a few very large spirals and edge-on galaxies touch its edge
(`results/figures/eda/samples_grid_crop180.png`, `crop_worst_cases.png`). The crop is then resized to the input size
of each model: 224 px for the pretrained networks, 128 px for SmallCNN and 129 px for the equivariant CNN. The odd size
keeps 90° rotations exact on the pixel grid, and the equivariant network additionally applies a circular mask.

**One pipeline for training and testing.** The same `rotate_batch` function implements training augmentation,
test-time augmentation and the test-rotation sweep of E1. All models and policies receive the same crop, so the
augmentation policy is the only thing that changes between the runs of E1, and accuracy changes in the rotation sweep
reflect orientation rather than border effects. The classical models see the same 180 px crop (see the classical
section for their features).

**Normalization.** Each band is standardized with the mean and standard deviation of the training-set pixels inside
the 180 px crop, on the [0, 1] scale: mean (0.194, 0.190, 0.185) and standard deviation (0.156, 0.146, 0.137) for
(*g*, *r*, *z*) (`data/splits/band_stats_v1.json`). We use these statistics for the pretrained networks too, because
astronomical images, mostly dark sky with a small bright core, differ strongly from ImageNet photographs.

**Augmentation policies.** All augmentation runs batched on the GPU in a single preprocessing module:

* `none`: crop and resize only.
* `rotflip` (the default for every model): a uniformly random angle in [0°, 360°) with bilinear interpolation, plus
  independent horizontal and vertical flips.
* `d4`: a random exact multiple of 90° and a random flip, which needs no interpolation.

Continuous rotations interpolate pixels, and exact 90° rotations do not. E1 shows that models learn this difference:
a model trained with `rotflip` is slightly worse on un-interpolated test images, and models trained without
interpolation show the opposite pattern (see the E1 section).

**Throughput.** The data loader yields only uint8 tensors, and all floating-point work happens on the GPU. On a
Kaggle T4 the input pipeline delivers about 5,000 images per second, far more than any of our models trains at, so
data loading is never the bottleneck (`docs/RUNS.md`).

## Reproducibility

`scripts/prepare_data.py` downloads the HDF5 file, checks its size and checksum, deduplicates, writes the split and
band statistics, and stores all images as one memory-mappable uint8 array. That cache is shared with the team as a
private Kaggle dataset with SHA-256 checksums of every file (`docs/KAGGLE_DATASET.md`). Re-running the script on an
existing checkout does not overwrite the frozen split or band statistics; it only reports whether a rebuild reproduces
them exactly.

## References

* Dey, A., et al. (2019). Overview of the DESI Legacy Imaging Surveys. *The Astronomical Journal*, 157, 168.
* Leung, H. W., & Bovy, J. (2019). Deep learning of multi-element abundances from high-resolution spectroscopic data.
  *Monthly Notices of the Royal Astronomical Society*, 483, 3255–3277. (astroNN; Galaxy10 DECaLS distribution.)
* Walmsley, M., et al. (2022). Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep
  learning for 314,000 galaxies. *Monthly Notices of the Royal Astronomical Society*, 509, 3966–3988.
