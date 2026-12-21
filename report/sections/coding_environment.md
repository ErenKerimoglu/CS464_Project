<!-- Draft (#27, owner: Ege). Sources: pyproject.toml (dependencies), docs/RUNS.md (which machine ran what),
     .github/workflows/ci.yml (CI), notebooks/ (runners). The exact package versions on Kaggle were not recorded with
     the results, so this section gives the version ranges the project requires. -->

# Coding environment

## Software

The project is a Python package (`galaxy`, Python 3.10 or newer) with command-line scripts for every step: data
preparation, training, evaluation, tuning and result aggregation. Experiments are configured with YAML files, so a
run is fully described by its config file and a seed.

| purpose | libraries |
|---|---|
| deep learning | PyTorch (≥ 2.1) and torchvision; timm for the ImageNet-pretrained ResNet-50, ConvNeXt-T and ViT-S/16; escnn 1.0.11 for the rotation-equivariant CNN |
| classical models | scikit-learn (PCA, Logistic Regression, RBF SVM); XGBoost (≥ 2.0) |
| hand-crafted features | scikit-image (HOG); photutils and astropy (source segmentation); statmorph (morphology statistics) |
| hyperparameter tuning | Optuna (≥ 3.5), with studies stored in SQLite files |
| data, statistics and figures | NumPy, pandas, SciPy (KD-tree for deduplication, McNemar's test), h5py (dataset file), Matplotlib |
| code quality | pytest, ruff |

escnn's dependencies install only on Python 3.12 or older, while Kaggle provides Python 3.13, so the equivariant
models were trained in a separate Python 3.12 environment.

## Hardware

| work | hardware |
|---|---|
| final deep-model runs and tuning (model families, E1, E2, E4, equivariant CNN) | Kaggle notebooks, one NVIDIA Tesla T4 GPU (16 GB) |
| preliminary runs for the progress report | Google Colab, one T4 GPU |
| final classical models (feature extraction, tuning, training) | a local Windows computer, CPU only |
| equivariant CNN smoke test and speed benchmark | a laptop with an NVIDIA RTX 4060 GPU (Ubuntu under WSL) |

The preprocessed images (17,736 × 256 × 256 × 3, unsigned 8-bit) were uploaded once as a private Kaggle dataset,
so every notebook could attach the same input. Rotation augmentation runs on the GPU, so data loading never limited
training speed.

## Repository and workflow

All code, configurations and results are in one GitHub repository
(https://github.com/ErenKerimoglu/CS464_Project). Work was planned as GitHub issues, and changes were merged through pull
requests, most of them reviewed by another member. Each pull request runs continuous integration (GitHub Actions): ruff, more
than 230 tests on synthetic data, and a check that every result file follows the shared format.

Training ran in Kaggle and Colab notebooks that clone the repository at a given commit, install the package and run
the scripts. Each run saves its metrics, configuration and per-galaxy predictions in a small folder, which is committed
to the repository. Model checkpoints are not committed. Those needed for later evaluations were shared
as private Kaggle datasets. One command
(`python scripts/aggregate_results.py`) regenerates every result table and figure in this report from the committed
files.
