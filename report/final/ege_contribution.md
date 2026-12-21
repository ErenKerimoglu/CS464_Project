# Ege Ural

- Implemented the training framework used by all deep models: AdamW with warm-up and cosine decay, mixed precision, early stopping on validation macro-F1, and checkpoints that allow interrupted runs to resume.
- Implemented the evaluation pipeline: classification metrics, prediction files and the validated result format shared by all experiments.
- Built the Kaggle and Colab notebooks for running experiments on cloud GPUs.
- Implemented the results analysis: the aggregation script that generates the result tables and the main comparison figure, the paired bootstrap and McNemar tests, the shared plotting style, and the automated check that committed tables are up to date.
- Wrote the experimental setup section, including the seed-by-seed check of the main comparisons, and the coding environment section.
- Prepared the progress presentation, made the final slides on the experimental setup and the coding environment, and assembled the final slide deck with Berkay.
