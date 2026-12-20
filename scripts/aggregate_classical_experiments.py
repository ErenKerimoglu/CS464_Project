"""Aggregate the focused classical orientation and data-efficiency results."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from galaxy.analysis import plotting  # noqa: E402
from galaxy.constants import FIGURES_DIR, RUNS_DIR, TABLES_DIR  # noqa: E402
from galaxy.evaluation.results import load_evals  # noqa: E402


def _plot_orientation(evals: pd.DataFrame, output: Path) -> None:
    frame = evals[evals["rotation_deg"].notna()].copy()
    frame["angle"] = frame["rotation_deg"].astype(float) % 360
    table = (
        frame.groupby(["run_name", "angle"])
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
        .fillna({"accuracy_std": 0.0, "macro_f1_std": 0.0})
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "classical_orientation.csv", index=False)
    if table.empty:
        raise ValueError("No classical rotation results found")

    plotting.set_style()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for run_name, group in table.groupby("run_name"):
        group = group.sort_values("angle")
        x = group["angle"].to_numpy()
        mean = group["accuracy_mean"].to_numpy()
        std = group["accuracy_std"].to_numpy()
        line_styles = {"xgboost": "-", "xgboost_hog": "--", "xgboost_morph": ":"}
        plotting.line_with_band(
            ax,
            x,
            mean,
            std,
            color=plotting.model_color(run_name),
            label=plotting.model_label(run_name),
            linestyle=line_styles.get(run_name, "-"),
        )
    ax.set(xlim=(0, 360), xticks=range(0, 361, 45), xlabel="Test rotation (degrees)",
           ylabel="Accuracy", title="Classical model accuracy under test-time rotation")
    ax.legend(fontsize=8, ncol=2)
    plotting.save_fig(fig, output)


def _plot_learning_curves(evals: pd.DataFrame, output: Path) -> None:
    frame = evals[evals["experiment"].eq("e3_data_eff")].copy()
    frame = frame[frame["run_name"].str.contains(r"_f\d{3}$", regex=True)].copy()
    if frame.empty:
        raise ValueError("No classical data-efficiency results found")
    frame["fraction"] = frame["run_name"].str.extract(r"_f(\d{3})$", expand=False).astype(float) / 100
    frame["model"] = frame["run_name"].str.replace(r"_f\d{3}$", "", regex=True)
    frame = frame[frame["model"].isin(("xgboost", "svm_rbf"))]
    if frame.empty:
        raise ValueError("No XGBoost or SVM data-efficiency results found")
    table = (
        frame.groupby(["model", "fraction", "eval_name"])
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
        .fillna({"macro_f1_std": 0.0, "accuracy_std": 0.0})
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "classical_data_efficiency.csv", index=False)

    test = table[table["eval_name"].eq("test")]
    plotting.set_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for model, group in test.groupby("model"):
        group = group.sort_values("fraction")
        x = group["fraction"].to_numpy()
        mean = group["macro_f1_mean"].to_numpy()
        std = group["macro_f1_std"].to_numpy()
        plotting.line_with_band(
            ax,
            x,
            mean,
            std,
            color=plotting.model_color(model),
            label=plotting.model_label(model),
        )
    ax.set_xscale("log")
    ax.set_xticks((0.1, 0.25, 0.5, 1.0), labels=("10%", "25%", "50%", "100%"))
    ax.set(xlabel="Fraction of training set", ylabel="Test macro-F1",
           title="Classical model data-efficiency curves")
    ax.legend()
    plotting.save_fig(fig, output)


def main() -> int:
    evals = load_evals(root=RUNS_DIR)
    if evals.empty:
        raise SystemExit(f"No result files under {RUNS_DIR}")
    classical = evals[evals["experiment"].eq("baselines_classical")].copy()
    _plot_orientation(classical, FIGURES_DIR / "classical" / "orientation_accuracy_vs_angle")
    _plot_learning_curves(evals, FIGURES_DIR / "classical" / "learning_curves")
    print("Wrote results/tables/classical_orientation.csv")
    print("Wrote results/tables/classical_data_efficiency.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
