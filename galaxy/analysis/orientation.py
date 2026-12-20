"""E1 orientation synthesis: augmentation × TTA table, rotation-sweep summary and the headline figure.
Issues #17 (E1a) and #23 (E1b), owner: Eren. Called by :func:`galaxy.analysis.aggregate.write_all`.

Where the runs come from (plan §6): the ``rotflip`` arm is the tuned model-family run (``model_family/<model>``,
#19), the other arms are ``e1_orientation/<model>_<policy>``. TTA-8 is an evaluation (``eval_test_tta8``) of the
same checkpoints, so no extra training is needed for it.

Outputs, written only once E1 results exist (a ``e1_orientation`` run, a TTA-8 evaluation or a final rotation sweep):

* ``results/tables/e1_table.{csv,md}``: rows = model, columns = {no aug., no aug. + TTA-8, rot/flip, rot/flip +
  TTA-8, D4}, test macro-F1 and accuracy (mean ± std over seeds), plus the augmentation and TTA effects.
* ``results/tables/e1_rotation.{csv,md}``: per model/variant, number of tested angles, accuracy at 0°, mean and
  worst-case accuracy over those angles and the orientation sensitivity (std over angles, in points).
* ``results/figures/e1/accuracy_vs_angle.{pdf,png}``: the headline figure.

TTA-8 averages over the dihedral group D4, so its predictions repeat exactly every 90° (asserted in
``tests/test_tta_rotation.py``). TTA sweeps therefore only need the angles 0-75°; :func:`tile_tta_period` repeats
them to the full circle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from galaxy.evaluation.rotation import summarize_sweep, sweep_table

from . import plotting

# variant: (experiment, run-name template). The rotflip arm is the model-family run itself.
VARIANT_SOURCES: dict[str, tuple[str, str]] = {
    "none": ("e1_orientation", "{m}_none"),
    "rotflip": ("model_family", "{m}"),
    "d4": ("e1_orientation", "{m}_d4"),
}
VARIANT_LABELS = {"none": "no aug.", "rotflip": "rot/flip aug.", "d4": "D4 aug."}
VARIANT_ORDER = ("none", "rotflip", "d4")
E1_EXPERIMENTS = ("model_family", "e1_orientation", "baselines_classical")
REFERENCE_MODEL = "resnet50"           # the right-hand panel of the headline figure (plan §6)
TTA_TAG = "d4_8"


# ----------------------------------------------------------------------------- run → (model, variant)
def run_variant(experiment: str, run_name: str) -> tuple[str | None, str]:
    """``("model_family", "resnet50")`` → ``("resnet50", "rotflip")``; ``("e1_orientation", "resnet50_none")`` →
    ``("resnet50", "none")``. Classical runs keep their run name as the variant."""
    key = plotting.model_key(run_name)
    if experiment == "model_family":
        return key, "rotflip"
    suffix = run_name[len(key) + 1:] if key and run_name != key else ""
    return key, suffix or "rotflip"


def variant_label(experiment: str, run_name: str, tta: str | None = None) -> str:
    key, variant = run_variant(experiment, run_name)
    base = plotting.MODEL_LABELS.get(key, run_name) if key else run_name
    if key in plotting.CLASSICAL:
        label = plotting.model_label(run_name)
    else:
        label = f"{base} ({VARIANT_LABELS.get(variant, variant.replace('_', ' '))})"
    return label + (" + TTA-8" if tta not in (None, "none") else "")


# ----------------------------------------------------------------------------- E1a table
def e1_table(agg: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per (model, variant, tta) with test accuracy / macro-F1 mean ± std and ``n_seeds``."""
    cols = ["model", "variant", "tta", "experiment", "run_name", "n_seeds", "accuracy_mean", "accuracy_std",
            "macro_f1_mean", "macro_f1_std"]
    if agg.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    models = [m for m in plotting.MODEL_ORDER if m not in plotting.CLASSICAL]
    for m in models:
        for variant in VARIANT_ORDER:
            exp, template = VARIANT_SOURCES[variant]
            run = template.format(m=m)
            for tta, ev in ((False, "test"), (True, "test_tta8")):
                hit = agg[(agg["experiment"] == exp) & (agg["run_name"] == run) & (agg["eval_name"] == ev)]
                if hit.empty:
                    continue
                r = hit.iloc[0]
                rows.append({"model": m, "variant": variant, "tta": tta, "experiment": exp, "run_name": run,
                             "n_seeds": int(r["n_seeds"]), **{c: r[c] for c in cols[6:]}})
    return pd.DataFrame(rows, columns=cols)


def e1_effects(table: pd.DataFrame, metric: str = "macro_f1") -> pd.DataFrame:
    """Per model: Δ from augmentation (rot/flip − none, no TTA), Δ from TTA-8 on top of each training policy, and
    the gap between the worst and best E1 cell. Differences of seed means; significance comes from
    ``scripts/aggregate_results.py --compare`` (paired bootstrap + McNemar)."""
    rows = []
    for m, g in table.groupby("model", sort=False):
        cell = {(r.variant, r.tta): getattr(r, f"{metric}_mean") for r in g.itertuples()}
        rows.append({"model": m,
                     "aug_effect": cell.get(("rotflip", False), np.nan) - cell.get(("none", False), np.nan),
                     "tta_effect_none": cell.get(("none", True), np.nan) - cell.get(("none", False), np.nan),
                     "tta_effect_rotflip": cell.get(("rotflip", True), np.nan) - cell.get(("rotflip", False), np.nan),
                     "d4_vs_rotflip": cell.get(("d4", False), np.nan) - cell.get(("rotflip", False), np.nan)})
    return pd.DataFrame(rows)


def _signed(x) -> str:
    return "–" if pd.isna(x) else f"{x:+.3f}"


def e1_markdown(table: pd.DataFrame) -> str:
    from .aggregate import GENERATED, _md_table, fmt_pm

    cells = [(v, t) for v in VARIANT_ORDER for t in (False, True)
             if ((table["variant"] == v) & (table["tta"] == t)).any()]
    header = ["model"] + [VARIANT_LABELS[v] + (" + TTA-8" if t else "") for v, t in cells]
    parts = ["# E1a: augmentation and test-time augmentation", "", GENERATED, "",
             "Test set: split_v1, n = 2643. Values are mean ± std over seeds. *rot/flip aug.* is the tuned "
             "model-family run (#19); *no aug.* and *D4 aug.* are `e1_orientation` runs with the same tuned "
             "hyperparameters; *TTA-8* averages the softmax over the 8 dihedral views of the same checkpoint.", ""]
    for metric, title in (("macro_f1", "Test macro-F1"), ("accuracy", "Test accuracy")):
        rows = []
        for m, g in table.groupby("model", sort=False):
            by = {(r.variant, r.tta): r for r in g.itertuples()}
            row = [plotting.MODEL_LABELS[m]]
            for c in cells:
                r = by.get(c)
                row.append("–" if r is None else
                           fmt_pm(getattr(r, f"{metric}_mean"), getattr(r, f"{metric}_std"))
                           + ("" if r.n_seeds >= 3 else f" ({r.n_seeds} seed{'s' if r.n_seeds > 1 else ''})"))
            rows.append(row)
        parts += [f"## {title}", "", _md_table(header, rows), ""]
    eff = e1_effects(table)
    rows = [[plotting.MODEL_LABELS[r.model], _signed(r.aug_effect), _signed(r.tta_effect_none),
             _signed(r.tta_effect_rotflip), _signed(r.d4_vs_rotflip)] for r in eff.itertuples()]
    parts += ["## Effects on test macro-F1 (difference of seed means)", "",
              _md_table(["model", "augmentation (rot/flip − none)", "TTA-8 on no aug.", "TTA-8 on rot/flip",
                         "D4 − rot/flip"], rows), "",
              "Significance: `python scripts/aggregate_results.py --compare model_family/resnet50 "
              "e1_orientation/resnet50_none` (augmentation) and `--compare model_family/resnet50 model_family/resnet50 "
              "--eval test_tta8 --eval-b test` (TTA).", ""]
    return "\n".join(parts)


# ----------------------------------------------------------------------------- E1b rotation sweep
def tile_tta_period(table: pd.DataFrame) -> pd.DataFrame:
    """Repeat TTA-8 sweeps evaluated on [0°, 90°) to the full circle (exact: D4-averaged predictions are
    90°-periodic). Sweeps that already cover angles ≥ 90° are left as they are."""
    if table.empty:
        return table
    parts = [table]
    for _, g in table[table["tta"] != "none"].groupby(["experiment", "run_name", "tta"]):
        if g["angle"].max() < 90 and (g["angle"] == 0).any():
            parts += [g.assign(angle=g["angle"] + k * 90.0) for k in (1, 2, 3)]
    return pd.concat(parts, ignore_index=True).sort_values(["experiment", "run_name", "tta", "angle"],
                                                          ignore_index=True)


def e1_sweep(df: pd.DataFrame) -> pd.DataFrame:
    """Per-angle sweep table (mean ± std over seeds) of the final E1 experiments, TTA sweeps tiled to 360°."""
    if df.empty or "experiment" not in df:
        return pd.DataFrame()
    return tile_tta_period(sweep_table(df[df["experiment"].isin(E1_EXPERIMENTS)]))


def e1_rotation_summary(sweep: pd.DataFrame) -> pd.DataFrame:
    """:func:`summarize_sweep` plus the label, accuracy at 0° and the drop from 0° to the worst angle."""
    if sweep.empty:
        return pd.DataFrame()
    s = summarize_sweep(sweep)
    at0 = sweep[sweep["angle"] == 0].set_index(["experiment", "run_name", "tta"])["acc_mean"]
    s["acc_at_0"] = [at0.get((r.experiment, r.run_name, r.tta), np.nan) for r in s.itertuples()]
    s["drop_0_to_worst"] = s["acc_at_0"] - s["acc_worst"]
    s.insert(0, "label", [variant_label(r.experiment, r.run_name, r.tta) for r in s.itertuples()])
    return s


def e1_rotation_markdown(summary: pd.DataFrame) -> str:
    from .aggregate import GENERATED, _md_table

    rows = [[r.label, str(int(r.n_seeds)), str(int(r.n_angles)), f"{r.acc_at_0:.3f}", f"{r.acc_mean_over_angles:.3f}",
             f"{r.acc_worst:.3f} ({r.worst_angle:.0f}°)", f"{100 * r.drop_0_to_worst:.2f}",
             f"{100 * r.orientation_sensitivity:.2f}", f"{r.f1_mean_over_angles:.3f}"] for r in summary.itertuples()]
    return "\n".join([
        "# E1b: accuracy under test-time rotation", "", GENERATED, "",
        "Every test image is rotated (the full 256 px image, then center-cropped). The full sweep has 24 angles: 0°, "
        "15°, …, 345°. Rows with 4 angles were tested only at 0°, 90°, 180° and 270°, where the rotation is exact, so "
        "their mean, worst accuracy and sensitivity are not comparable with the 24-angle rows. Accuracy is the mean "
        "over seeds at each angle. *Orientation sensitivity* = std of the accuracy over the tested angles (percentage "
        "points); lower is more rotation-invariant. TTA-8 sweeps are evaluated at 0-75° and repeated every 90°, which "
        "is exact for D4-averaged predictions.", "",
        _md_table(["model (training policy)", "seeds", "angles", "acc at 0°", "mean acc over angles",
                   "worst acc (angle)", "drop 0° → worst (pt)", "orientation sensitivity (pt)",
                   "mean macro-F1 over angles"], rows), ""])


def plot_accuracy_vs_angle(sweep: pd.DataFrame, path) -> list[Path]:
    """Headline figure. Left: every model family (no TTA), solid = rot/flip training, dashed = no augmentation.
    Right (when TTA sweeps exist): the reference model with and without TTA-8. Dotted verticals mark 90°
    multiples, where rotations are exact (no interpolation)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotting.set_style()
    tta_ref = sweep[(sweep["tta"] != "none") & (sweep["run_name"].map(plotting.model_key) == REFERENCE_MODEL)]
    panels = [("Every model family", sweep[sweep["tta"] == "none"])]
    if not tta_ref.empty:
        ref = sweep[sweep["run_name"].map(plotting.model_key) == REFERENCE_MODEL]
        panels.append((f"{plotting.MODEL_LABELS[REFERENCE_MODEL]}: test-time augmentation", ref))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels) * 0.8, 3.6), sharey=True, squeeze=False)
    order = {m: i for i, m in enumerate(plotting.MODEL_ORDER)}
    for ax, (title, data) in zip(axes[0], panels, strict=True):
        groups = sorted(data.groupby(["experiment", "run_name", "tta"]),
                        key=lambda kv: (order.get(plotting.model_key(kv[0][1]), 99), kv[0][2], kv[0][1]))
        for (exp, run, tta), g in groups:
            g = g.sort_values("angle")
            ang = np.append(g["angle"].to_numpy(), 360.0)              # close the periodic curve
            mean = np.append(g["acc_mean"].to_numpy(), g["acc_mean"].iloc[0])
            std = np.append(g["acc_std"].to_numpy(), g["acc_std"].iloc[0]) if (g["n_seeds"] > 1).any() else None
            _, variant = run_variant(exp, run)
            ls = plotting.VARIANTS.get(variant, ("", "-", ""))[1]
            line = plotting.line_with_band(ax, ang, mean, std, color=plotting.model_color(run),
                                           label=variant_label(exp, run, tta), linestyle=ls,
                                           marker="D" if tta != "none" else "o")
            line.set_markersize(3.5)
            if tta != "none":                       # TTA: hollow markers, heavier line
                line.set_markerfacecolor(plotting.SURFACE)
                line.set_linewidth(2.2)
            elif ax is not axes[0][0]:              # TTA panel: the no-TTA curves are the faded reference
                line.set_alpha(0.45)
        for a in (90, 180, 270):
            ax.axvline(a, color=plotting.AXIS, ls=":", lw=0.8, zorder=1)
        ax.set(xlim=(0, 360), xticks=range(0, 361, 45), xlabel="test rotation angle (°)")
        ax.set_title(title, loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    axes[0][0].set_ylabel("test accuracy (mean ± std over seeds)")
    return plotting.save_fig(fig, path)


# ----------------------------------------------------------------------------- driver
def has_e1_results(agg: pd.DataFrame, sweep: pd.DataFrame) -> bool:
    if agg.empty:
        return False
    tta = (agg["eval_name"] == "test_tta8") & agg["experiment"].isin(E1_EXPERIMENTS)
    return bool((agg["experiment"] == "e1_orientation").any() or tta.any() or not sweep.empty)


def write_e1(agg: pd.DataFrame, df: pd.DataFrame, tables_dir: Path, figures_dir: Path | None) -> list[Path]:
    """Write the E1 tables (and the headline figure); nothing before the first E1 result exists."""
    sweep = e1_sweep(df)
    if not has_e1_results(agg, sweep):
        return []
    written: list[Path] = []
    table = e1_table(agg)
    if not table.empty:
        table.to_csv(tables_dir / "e1_table.csv", index=False, float_format="%.6g")
        (tables_dir / "e1_table.md").write_text(e1_markdown(table), encoding="utf-8")
        written += [tables_dir / "e1_table.csv", tables_dir / "e1_table.md"]
    if not sweep.empty:
        summary = e1_rotation_summary(sweep)
        summary.to_csv(tables_dir / "e1_rotation.csv", index=False, float_format="%.6g")
        (tables_dir / "e1_rotation.md").write_text(e1_rotation_markdown(summary), encoding="utf-8")
        written += [tables_dir / "e1_rotation.csv", tables_dir / "e1_rotation.md"]
        if figures_dir is not None:
            written += plot_accuracy_vs_angle(sweep, Path(figures_dir) / "e1" / "accuracy_vs_angle")
    return written
