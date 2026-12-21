"""E3 data efficiency: learning curves over the training-set fraction (#20, owner: Ege). Called by
:func:`galaxy.analysis.aggregate.write_all`.

Where the points come from: ``e3_data_eff/<model>_f<percent>`` (deep runs of #20, classical runs of #24). The 100 %
point of a deep model is its ``model_family`` run; the classical models have their own ``_f100`` runs.

Outputs, written only once a deep E3 run exists:

* ``results/tables/e3_learning_curves.{csv,md}``: test macro-F1 and accuracy per model and fraction, and how much of the
  full-data macro-F1 is kept at the smallest fraction.
* ``results/figures/e3/learning_curves.{pdf,png}``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import plotting

EXPERIMENT = "e3_data_eff"
FULL_DATA_EXPERIMENT = "model_family"
METRICS = (("macro_f1", "Test macro-F1"), ("accuracy", "Test accuracy"))
_RUN_PATTERN = r"^(?P<model>.+)_f(?P<percent>\d{3})$"
_COLUMNS = ["model", "fraction", "experiment", "run_name", "n_seeds", "macro_f1_mean", "macro_f1_std", "accuracy_mean",
            "accuracy_std"]


def learning_curves(agg: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, fraction) with the test metrics (mean ± std over seeds), in ``MODEL_ORDER``."""
    if agg.empty:
        return pd.DataFrame(columns=_COLUMNS)
    test = agg[agg["eval_name"] == "test"]
    e3 = test[test["experiment"] == EXPERIMENT]
    e3 = e3.assign(**e3["run_name"].str.extract(_RUN_PATTERN)).dropna(subset=["model", "percent"])
    if e3.empty:
        return pd.DataFrame(columns=_COLUMNS)
    e3 = e3.assign(fraction=e3["percent"].astype(int) / 100)
    need_full = set(e3["model"]) - set(e3.loc[e3["fraction"] == 1.0, "model"])
    full = test[(test["experiment"] == FULL_DATA_EXPERIMENT) & test["run_name"].isin(need_full)]
    table = pd.concat([e3[_COLUMNS], full.assign(model=full["run_name"], fraction=1.0)[_COLUMNS]], ignore_index=True)
    order = {m: i for i, m in enumerate(plotting.MODEL_ORDER)}
    return (table.assign(_order=table["model"].map(order)).sort_values(["_order", "fraction"], ignore_index=True)
            .drop(columns="_order"))


def retention(table: pd.DataFrame) -> pd.DataFrame:
    """Per model: macro-F1 at the smallest fraction and at 100 %, the points lost and the share kept. Models without
    a 100 % point or without a smaller fraction are left out."""
    rows = []
    for model, g in table.groupby("model", sort=False):
        g = g.set_index("fraction")["macro_f1_mean"]
        if 1.0 not in g.index or g.index.min() == 1.0:
            continue
        low = g.index.min()
        rows.append({"model": model, "fraction": low, "macro_f1_low": g[low], "macro_f1_full": g[1.0],
                     "lost": g[1.0] - g[low], "kept": g[low] / g[1.0]})
    return pd.DataFrame(rows, columns=["model", "fraction", "macro_f1_low", "macro_f1_full", "lost", "kept"])


def markdown(table: pd.DataFrame) -> str:
    from .aggregate import GENERATED, _md_table, fmt_pm

    fractions = sorted(table["fraction"].unique())
    parts = ["# E3: data efficiency", "", GENERATED, "",
             "Models trained on nested, stratified subsets of the training set. Validation and test stay full (test: "
             "split_v1, n = 2643). Values are mean ± std over seeds; a value without ± is a single seed. The 100 % "
             "points of the deep models are the model-family runs (#19, #13).", ""]
    for metric, title in METRICS:
        rows = []
        for model, g in table.groupby("model", sort=False):
            cell = {r.fraction: fmt_pm(getattr(r, f"{metric}_mean"), getattr(r, f"{metric}_std"))
                    for r in g.itertuples()}
            rows.append([plotting.MODEL_LABELS.get(model, model), *[cell.get(f, "–") for f in fractions]])
        parts += [f"## {title}", "", _md_table(["model", *[f"{100 * f:.0f} %" for f in fractions]], rows), ""]
    kept = retention(table)
    rows = [[plotting.MODEL_LABELS.get(r.model, r.model), f"{100 * r.fraction:.0f} %", f"{r.macro_f1_low:.3f}",
             f"{r.macro_f1_full:.3f}", f"{r.lost:.3f}", f"{100 * r.kept:.0f} %"] for r in kept.itertuples()]
    if rows:
        parts += ["## Smallest fraction versus full data (test macro-F1)", "",
                  _md_table(["model", "smallest fraction", "macro-F1 there", "macro-F1 at 100 %", "lost", "kept"],
                            rows), ""]
    return "\n".join(parts)


def plot_learning_curves(table: pd.DataFrame, path) -> list[Path]:
    """Test macro-F1 and accuracy vs. training-set fraction (log axis), one line per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotting.set_style()
    fig, axes = plt.subplots(1, len(METRICS), figsize=(7.6, 3.6), sharey=True, layout="constrained")
    fractions = sorted(table["fraction"].unique())
    for ax, (metric, title) in zip(axes, METRICS, strict=True):
        for model, g in table.groupby("model", sort=False):
            plotting.line_with_band(ax, g["fraction"], g[f"{metric}_mean"], g[f"{metric}_std"],
                                    color=plotting.model_color(model), label=plotting.MODEL_LABELS.get(model, model),
                                    linestyle="--" if model in plotting.CLASSICAL else "-")
        ax.set_xscale("log")
        ax.set_xticks(fractions, labels=[f"{100 * f:.0f}%" for f in fractions])
        ax.minorticks_off()
        ax.set_xlabel("share of the training set (log scale)")
        ax.set_title(title, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 5))
    return plotting.save_fig(fig, path)


def write_e3(agg: pd.DataFrame, tables_dir: Path, figures_dir: Path | None) -> list[Path]:
    """Write the E3 table (and figure); nothing before the first deep E3 run exists."""
    table = learning_curves(agg)
    deep = table[(table["experiment"] == EXPERIMENT) & ~table["model"].isin(plotting.CLASSICAL)]
    if deep.empty:
        return []
    written = [Path(tables_dir) / "e3_learning_curves.csv", Path(tables_dir) / "e3_learning_curves.md"]
    table.to_csv(written[0], index=False, float_format="%.6g")
    written[1].write_text(markdown(table), encoding="utf-8")
    if figures_dir is not None:
        written += plot_learning_curves(table, Path(figures_dir) / "e3" / "learning_curves")
    return written
