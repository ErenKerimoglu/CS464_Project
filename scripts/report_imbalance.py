"""Generate the E4 results table, paired bootstrap intervals and recall heatmap."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from galaxy.analysis.plotting import model_color, save_fig, set_style
from galaxy.analysis.stats_tests import compare_runs
from galaxy.constants import CLASS_SHORT, FIGURES_DIR, RUNS_DIR, SPLIT_FILE, SPLIT_VERSION, TABLES_DIR
from galaxy.evaluation.results import flatten_eval, load_eval

BASELINE = "model_family/resnet50"
METHODS = {
    BASELINE: "Cross-entropy",
    "e4_imbalance/resnet50_wce": "Weighted cross-entropy",
    "e4_imbalance/resnet50_focal": "Weighted focal loss",
    "e4_imbalance/resnet50_oversample": "Oversampling",
}
SEEDS = (0, 1, 2)


def main() -> None:
    # The report writes files and can run in a Python environment separate from the notebook kernel.
    os.environ["MPLBACKEND"] = "Agg"
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUNS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    required = [
        args.root / run / f"seed{seed}" / filename
        for run in METHODS
        for seed in SEEDS
        for filename in ("eval_val.json", "eval_test.json", "preds_test.npz")
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.exit(1, "Missing E4 inputs:\n  " + "\n  ".join(missing) + "\n")

    split = pd.read_csv(SPLIT_FILE, usecols=["split", "label"])
    rarest = split.loc[split["split"] == "train", "label"].value_counts().nsmallest(3).index
    recall_columns = [f"recall_{name}" for name in CLASS_SHORT]
    columns = ["accuracy", "macro_f1", "balanced_accuracy", *(recall_columns[i] for i in rarest)]
    rows = []
    recalls = []
    for run, method in METHODS.items():
        records = [load_eval(args.root / run / f"seed{seed}" / "eval_test.json") for seed in SEEDS]
        for seed, record in zip(SEEDS, records, strict=True):
            if (record["experiment"], record["run_name"], record["seed"], record["eval_name"],
                record["split"], record["split_version"]) != (*run.split("/"), seed, "test", "test", SPLIT_VERSION):
                parser.error(f"Unexpected test result metadata in {run}/seed{seed}")
        data = pd.DataFrame(flatten_eval(record) for record in records)
        means = data[columns].mean()
        deviations = data[columns].std()
        row = {"method": method, "seeds": len(SEEDS)}
        for metric in columns:
            row[metric] = means[metric]
            row[f"{metric}_std"] = deviations[metric]
        if run != BASELINE:
            stats = compare_runs(run, BASELINE, root=args.root, verbose=False)
            if stats["seeds_a"] != list(SEEDS) or stats["seeds_b"] != list(SEEDS):
                parser.error(f"Expected paired seeds 0, 1 and 2 in {run} and {BASELINE}")
            row.update(delta_macro_f1=stats["delta"], ci_low=stats["ci_low"], ci_high=stats["ci_high"])
        rows.append(row)
        recalls.append(data[recall_columns].mean().to_numpy())

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        args.tables_dir / "e4_imbalance_summary.csv", index=False, float_format="%.6f", lineterminator="\n",
    )
    set_style()
    fig = Figure(figsize=(10, 3))
    ax = fig.subplots()
    values = np.asarray(recalls)
    palette = LinearSegmentedColormap.from_list("resnet50_recall", ["white", model_color("resnet50")])
    ax.grid(False)
    heatmap = ax.imshow(values, vmin=0, vmax=1, cmap=palette, aspect="auto")
    ax.set_xticks(range(len(CLASS_SHORT)), CLASS_SHORT, rotation=35, ha="right")
    ax.set_yticks(range(len(METHODS)), list(METHODS.values()))
    for (method_index, class_index), recall in np.ndenumerate(values):
        ax.text(class_index, method_index, f"{recall:.2f}", ha="center", va="center",
                color="white" if recall > 0.6 else "black")
    fig.colorbar(heatmap, ax=ax, label="Mean test recall")
    save_fig(fig, args.figures_dir / "e4" / "per_class_recall")


if __name__ == "__main__":
    main()
