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


def _angle_pattern_std(evals: pd.DataFrame) -> pd.DataFrame:
    """Per (experiment, run_name, tta, angle): std over seeds of each seed's accuracy change from its own 0°.
    This is the uncertainty of the angle *pattern*, without the seed-to-seed differences in overall level."""
    keys = ["experiment", "run_name", "tta", "angle"]
    if evals.empty or "rotation_deg" not in evals:
        return pd.DataFrame(columns=[*keys, "dacc_std"])
    d = evals[evals["rotation_deg"].notna() & (evals["split"] == "test")].copy()
    if "corruption" in d:
        d = d[d["corruption"].isna()]
    d["angle"] = d["rotation_deg"].astype(float) % 360
    d["tta"] = d["tta"].fillna("none") if "tta" in d else "none"
    at0 = d[d["angle"] == 0].set_index(["experiment", "run_name", "tta", "seed"])["accuracy"]
    idx = pd.MultiIndex.from_frame(d[["experiment", "run_name", "tta", "seed"]])
    d["dacc"] = d["accuracy"].to_numpy() - at0.reindex(idx).to_numpy()
    return d.groupby(keys)["dacc"].std().fillna(0.0).rename("dacc_std").reset_index()


def e1_sweep(df: pd.DataFrame) -> pd.DataFrame:
    """Per-angle sweep table (mean ± std over seeds) of the final E1 experiments, TTA sweeps tiled to 360°.
    ``dacc_std`` is the std over seeds of the change from each seed's own 0° (see :func:`_angle_pattern_std`)."""
    if df.empty or "experiment" not in df:
        return pd.DataFrame()
    e1 = df[df["experiment"].isin(E1_EXPERIMENTS)]
    table = sweep_table(e1)
    if table.empty:
        return table
    table = table.merge(_angle_pattern_std(e1), on=["experiment", "run_name", "tta", "angle"], how="left")
    return tile_tta_period(table.fillna({"dacc_std": 0.0}))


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

<<<<<<< HEAD
    rows = [[r.label, str(int(r.n_seeds)), f"{r.acc_at_0:.3f}", f"{r.acc_mean_over_angles:.3f}",
             str(int(r.n_angles)), f"{r.acc_worst:.3f} ({r.worst_angle:.0f}°)", f"{100 * r.drop_0_to_worst:.2f}",
=======
    rows = [[r.label, str(int(r.n_seeds)), str(int(r.n_angles)), f"{r.acc_at_0:.3f}", f"{r.acc_mean_over_angles:.3f}",
             f"{r.acc_worst:.3f} ({r.worst_angle:.0f}°)", f"{100 * r.drop_0_to_worst:.2f}",
>>>>>>> origin/main
             f"{100 * r.orientation_sensitivity:.2f}", f"{r.f1_mean_over_angles:.3f}"] for r in summary.itertuples()]
    headers = [
        "model (training policy)", "seeds", "acc at 0°", "mean acc over angles", "angles", "worst acc (angle)",
        "drop 0° → worst (pt)", "orientation sensitivity (pt)", "mean macro-F1 over angles",
    ]
    return "\n".join([
        "# E1b: accuracy under test-time rotation", "", GENERATED, "",
<<<<<<< HEAD
        "Each test image is rotated and center-cropped. Deep models and HOG-only XGBoost use 24 angles "
        "(0°, 15°, …, 345°); classical models that use morphology use 8 angles at 45° increments to control "
        "feature-extraction cost. Accuracy is the mean over seeds at each angle. *Orientation sensitivity* = std of "
        "accuracy over each run's sampled angles (percentage points); lower is more rotation-invariant. TTA-8 sweeps "
        "are evaluated at 0-75° and repeated every 90°, which is exact for D4-averaged predictions.", "",
        _md_table(headers, rows), ""])
=======
        "Every test image is rotated (the full 256 px image, then center-cropped). The full sweep has 24 angles: 0°, "
        "15°, …, 345°. Rows with 4 angles were tested only at 0°, 90°, 180° and 270°, where the rotation is exact, so "
        "their mean, worst accuracy and sensitivity are not comparable with the 24-angle rows. Accuracy is the mean "
        "over seeds at each angle. *Orientation sensitivity* = std of the accuracy over the tested angles (percentage "
        "points); lower is more rotation-invariant. TTA-8 sweeps are evaluated at 0-75° and repeated every 90°, which "
        "is exact for D4-averaged predictions.", "",
        _md_table(["model (training policy)", "seeds", "angles", "acc at 0°", "mean acc over angles",
                   "worst acc (angle)", "drop 0° → worst (pt)", "orientation sensitivity (pt)",
                   "mean macro-F1 over angles"], rows), ""])


FULL_SWEEP_MIN_ANGLES = 12   # fewer tested angles: drawn as markers only (no line between untested angles)
_FAMILY_PANELS = ("resnet50", "convnext_tiny", "vit_small")
_SCRATCH_PANEL = ("small_cnn", "escnn_d4", "escnn_c8")
_VARIANT_LINESTYLE = {"rotflip": "-", "none": "--", "d4": "-."}
_CLASSICAL_MARKERS = ("o", "s", "^", "v", "D", "P")


def _headline_panels(sweep: pd.DataFrame) -> list[tuple[str, pd.DataFrame, str]]:
    """``(title, curves, reference)`` per small multiple; ``reference`` is ``"family"`` (Δ vs the family's rot/flip
    model at 0°) or ``"own"`` (Δ vs the curve's own 0°)."""
    fam = sweep["family"]
    no_tta = sweep["tta"] == "none"
    panels = []
    for m in _FAMILY_PANELS:
        if (no_tta & (fam == m)).any():
            panels.append((plotting.MODEL_LABELS[m], sweep[no_tta & (fam == m)], "family"))
        if m == REFERENCE_MODEL and ((fam == m) & ~no_tta).any():
            tta = sweep[(fam == m) & sweep["variant"].isin(["rotflip", "none"])]
            panels.append((f"{plotting.MODEL_LABELS[m]}: test-time augmentation", tta, "family"))
    scratch = sweep[no_tta & fam.isin(_SCRATCH_PANEL)]
    if not scratch.empty:
        names = [plotting.MODEL_LABELS[m] for m in _SCRATCH_PANEL if (scratch["family"] == m).any()]
        panels.append((" and ".join(names), scratch, "family"))
    classical = sweep[no_tta & fam.isin(plotting.CLASSICAL)]
    if not classical.empty:
        panels.append(("Classical models (Δ vs. own 0°)", classical, "own"))
    return panels
>>>>>>> origin/main


def plot_accuracy_vs_angle(sweep: pd.DataFrame, path) -> list[Path]:
    """Headline figure: small multiples, one panel per model family (plus ResNet-50 with TTA-8 and the classical
    models), all on one y-axis: the change in test accuracy (points) relative to the family's rot/flip model at 0°
    (classical: relative to the model's own 0°). Within a panel the augmentation gap and the angle pattern stay
    visible, while the differences between families (main table) do not stretch the axis. Colour = model family,
    line style = training policy, hollow diamonds = TTA-8. Sweeps with fewer than ``FULL_SWEEP_MIN_ANGLES`` tested
    angles are drawn as markers only. Dotted verticals mark 90° multiples, where rotations are exact."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotting.set_style()
    sweep = sweep.assign(family=sweep["run_name"].map(plotting.model_key),
                         variant=[run_variant(e, r)[1] for e, r in zip(sweep["experiment"], sweep["run_name"],
                                                                        strict=True)])
    at0 = sweep[(sweep["angle"] == 0) & (sweep["tta"] == "none")]
    family_ref = at0[at0["variant"] == "rotflip"].groupby("family")["acc_mean"].first()
    panels = _headline_panels(sweep)
    ncols = min(3, len(panels))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 3.1 * nrows), sharex=True, sharey=True, squeeze=False,
                             layout="constrained")
    order = {m: i for i, m in enumerate(plotting.MODEL_ORDER)}
    for ax, (title, data, reference) in zip(axes.flat, panels, strict=False):
        groups = sorted(data.groupby(["experiment", "run_name", "tta"]),
                        key=lambda kv: (order.get(plotting.model_key(kv[0][1]), 99), kv[0][2] != "none", kv[0][1]))
        has_tta = (data["tta"] != "none").any()
        for i, ((exp, run, tta), g) in enumerate(groups):
            g = g.sort_values("angle")
            own0 = g.loc[g["angle"] == 0, "acc_mean"]
            if reference == "family" and g["family"].iloc[0] in family_ref.index:
                ref = family_ref[g["family"].iloc[0]]
            else:
                ref = own0.iloc[0] if not own0.empty else g["acc_mean"].iloc[0]
            ang = np.append(g["angle"].to_numpy(), 360.0)              # close the periodic curve
            delta = 100 * (np.append(g["acc_mean"].to_numpy(), g["acc_mean"].iloc[0]) - ref)
            band = g["dacc_std"] if "dacc_std" in g else g["acc_std"]
            std = 100 * np.append(band.to_numpy(), band.iloc[0]) if (g["n_seeds"] > 1).any() else None
            variant = g["variant"].iloc[0]
            sparse = g["angle"].nunique() < FULL_SWEEP_MIN_ANGLES
            if reference == "own":
                label = variant_label(exp, run, tta) + (f" ({g['angle'].nunique()} angles)" if sparse else "")
                marker, ls = _CLASSICAL_MARKERS[i % len(_CLASSICAL_MARKERS)], "-"
            else:
                label = variant_label(exp, run, tta)
                if title == plotting.MODEL_LABELS.get(g["family"].iloc[0]) or "test-time" in title:
                    label = label.split(" (", 1)[1].replace(")", "", 1) if " (" in label else label
                marker, ls = ("D" if tta != "none" else "o"), _VARIANT_LINESTYLE.get(variant, "-")
            acc0 = f"{own0.iloc[0]:.3f}" if not own0.empty else "–"
            line = plotting.line_with_band(ax, ang, delta, None if sparse else std, color=plotting.model_color(run),
                                           label=f"{label}: {acc0} at 0°", linestyle="none" if sparse else ls,
                                           marker=marker)
            line.set_markersize(4.5 if sparse else 2.8)
            line.set_linewidth(1.4)
            if tta != "none":                       # TTA: hollow markers, heavier line
                line.set_markerfacecolor(plotting.SURFACE)
                line.set_markersize(3.5)
                line.set_linewidth(1.9)
            elif has_tta:                           # TTA panel: the no-TTA curves are the faded reference
                line.set_alpha(0.4)
        ax.axhline(0, color=plotting.AXIS, lw=0.8, zorder=1)
        for a in (90, 180, 270):
            ax.axvline(a, color=plotting.AXIS, ls=":", lw=0.8, zorder=1)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.1), fontsize=6.4, handlelength=2.4, frameon=False,
                  borderaxespad=0.0)
        ax.tick_params(labelsize=7.5, labelbottom=True)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    axes[0][0].set(xlim=(0, 360), xticks=range(0, 361, 90))
    fig.supxlabel("test rotation angle (°); dotted lines: 90° multiples, where the rotation is exact", fontsize=8)
    fig.supylabel("Δ test accuracy (points) vs. the family's rot/flip model at 0°", fontsize=8)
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
