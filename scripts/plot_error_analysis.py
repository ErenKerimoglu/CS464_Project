"""Plot row-normalized test confusion matrices from the committed E6 runs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from galaxy.analysis.plotting import model_label, save_fig, set_style
from galaxy.constants import CLASS_SHORT, FIGURES_DIR, RUNS_DIR, SPLIT_VERSION
from galaxy.evaluation.metrics import row_normalize
from galaxy.evaluation.results import load_evals

DEFAULT_RUNS = (
    "model_family/resnet50", "model_family/small_cnn",
    "model_family/escnn_d4", "baselines_classical/xgboost",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, metavar="EXPERIMENT/RUN")
    parser.add_argument("--root", type=Path, default=RUNS_DIR)
    parser.add_argument("--figure", type=Path, default=FIGURES_DIR / "e6" / "test_confusion")
    parser.add_argument("--columns", type=int, help="Panels per row (default: all in one row)")
    args = parser.parse_args()

    panels = []
    for run in args.runs:
        if len(Path(run).parts) != 2:
            parser.error(f"Expected EXPERIMENT/RUN, received {run!r}")
        results = load_evals(f"{run}/seed*/eval_test.json", root=args.root)
        if results.empty:
            parser.error(f"No test results for {run} under {args.root}")
        if set(results["split_version"]) != {SPLIT_VERSION}:
            parser.error(f"Expected split {SPLIT_VERSION} for every seed of {run}")
        matrix = np.mean([row_normalize(cm) for cm in results["confusion_matrix"]], axis=0)
        panels.append((model_label(Path(run).name), len(results), matrix))

    set_style()
    columns = min(args.columns or len(panels), len(panels))
    rows = -(-len(panels) // columns)
    fig = Figure(figsize=(4.4 * columns + 0.5, 4.5 * rows), layout="constrained")
    axes = fig.subplots(rows, columns, squeeze=False).ravel()
    for ax in axes[len(panels):]:
        ax.set_axis_off()
    axes = axes[:len(panels)]
    for ax, (model, seeds, matrix) in zip(axes, panels, strict=True):
        heatmap = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        ax.grid(False)
        ax.set_title(f"{model} ({seeds} {'seed' if seeds == 1 else 'seeds'})")
        ax.set_xticks(range(len(CLASS_SHORT)), CLASS_SHORT, rotation=50, ha="right")
        ax.set_yticks(range(len(CLASS_SHORT)), CLASS_SHORT)
        for (true_class, predicted_class), rate in np.ndenumerate(matrix):
            if true_class == predicted_class or rate >= 0.08:
                ax.text(predicted_class, true_class, f"{rate:.0%}", ha="center", va="center",
                        fontsize=7, color="white" if rate > 0.6 else "black")
    fig.supylabel("True class")
    fig.supxlabel("Predicted class")
    fig.colorbar(heatmap, ax=axes.tolist(), label="Share within true class", format=PercentFormatter(1))
    for path in save_fig(fig, args.figure):
        print(path)


if __name__ == "__main__":
    main()
