"""One plotting style for the whole report. Issue #16 (owner: Ege). Every figure must use this module.

    from galaxy.analysis.plotting import set_style, model_color, model_label, bar_with_err, save_fig
    set_style()
    fig, ax = plt.subplots()
    ...
    save_fig(fig, "results/figures/e1/accuracy_vs_angle")     # → .pdf + .png, 300 dpi

**Colors.** Each model family has one fixed hue (:data:`MODEL_COLORS`), in the order of a palette validated for
colour-vision deficiency (adjacent pairs CVD ΔE ≥ 9.1, normal-vision ΔE ≥ 19.6 on white). A family keeps its hue
in every figure; variants of one model (no augmentation, D4, TTA-8, linear probe, …) keep the hue and change the
line style / hatch (:func:`variant_style`). Never generate extra hues: a ninth series means small multiples.
Three hues (aqua, yellow, magenta) are below 3:1 contrast on white, so bars carry value labels and every figure
has a table in ``results/tables``.

**Classes.** Ten classes cannot get ten distinguishable hues. :data:`CLASS_COLORS` encodes the morphology family
by hue (spiral blue, smooth orange, edge-on aqua, disturbed/merging neutral grey; the four pass the all-pairs check)
and the class by shade, and :data:`CLASS_MARKERS` adds a marker per class, so a class is never identified by colour
alone.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from galaxy.constants import CLASS_SHORT

# ----------------------------------------------------------------------------- palette & ink
INK = "#0b0b0b"           # primary text
INK_2 = "#52514e"         # secondary text (values, annotations)
MUTED = "#898781"         # axis labels, ticks
GRID = "#e1e0d9"          # hairline grid
AXIS = "#c3c2b7"          # baseline / spines
SURFACE = "#ffffff"

# Fixed colour per model family. The order of the hues is the CVD-validated slot order: keep keys and hues stable.
MODEL_COLORS: dict[str, str] = {
    "resnet50": "#2a78d6",       # 1 blue   - reference model (E1, E3, E4, E5)
    "convnext_tiny": "#eb6834",  # 2 orange
    "vit_small": "#1baf7a",      # 3 aqua
    "small_cnn": "#eda100",      # 4 yellow
    "escnn_d4": "#e87ba4",       # 5 magenta (escnn_c8 shares it, dashed)
    "xgboost": "#008300",        # 6 green
    "svm_rbf": "#6250d6",        # 7 violet
    "logreg": "#e34948",         # 8 red
}
MODEL_COLORS["escnn_c8"] = MODEL_COLORS["escnn_d4"]
MODEL_ORDER = ("resnet50", "convnext_tiny", "vit_small", "small_cnn", "escnn_d4", "escnn_c8", "xgboost", "svm_rbf",
               "logreg")
MODEL_LABELS: dict[str, str] = {
    "resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-T", "vit_small": "ViT-S/16", "small_cnn": "SmallCNN",
    "escnn_d4": "Equivariant CNN (D4)", "escnn_c8": "Equivariant CNN (C8)", "xgboost": "XGBoost",
    "svm_rbf": "SVM (RBF)", "logreg": "LogReg",
}
CLASSICAL = frozenset({"logreg", "svm_rbf", "xgboost"})

# Run-name suffixes (``<model>_<suffix>``) → readable variant names and a line style / hatch.
VARIANTS: dict[str, tuple[str, str, str]] = {   # suffix: (label, linestyle, hatch)
    "rotflip": ("", "-", ""),
    "none": ("no aug.", "--", "//"),
    "d4": ("D4 aug.", "-.", ".."),
    "scratch": ("from scratch", ":", "xx"),
    "linear": ("linear probe", "-.", "\\\\"),
    "hog_color": ("HOG+color", "-", ""),
    "wce": ("weighted CE", "--", "//"),
    "focal": ("focal loss", "-.", ".."),
    "oversample": ("oversampling", ":", "xx"),
}

# Classes: hue = morphology family, shade = class (dark → light), plus a marker per class.
_FAMILY_SHADES = {
    "spiral": ("#184f95", "#2a78d6", "#6da7ec"),     # blue ramp 600 / 450 / 300
    "smooth": ("#b34a1f", "#eb6834", "#f4a582"),
    "edge_on": ("#11744f", "#1baf7a"),
    "irregular": ("#52514e", "#898781"),             # disturbed / merging: neutral
}
_CLASS_FAMILY = {"Dist": ("irregular", 0), "Merg": ("irregular", 1), "RndSm": ("smooth", 0),
                 "InBtw": ("smooth", 1), "Cigar": ("smooth", 2), "Barred": ("spiral", 0), "UnbTight": ("spiral", 1),
                 "UnbLoose": ("spiral", 2), "EdgeNoB": ("edge_on", 0), "EdgeB": ("edge_on", 1)}
CLASS_COLORS: dict[str, str] = {c: _FAMILY_SHADES[f][i] for c, (f, i) in _CLASS_FAMILY.items()}
CLASS_MARKERS: dict[str, str] = dict(zip(CLASS_SHORT, ("X", "P", "o", "s", "D", "^", "v", "<", ">", "*"),
                                         strict=True))


# ----------------------------------------------------------------------------- lookups
def model_key(name: str) -> str | None:
    """Model family of a model or run name: ``"resnet50_none"`` → ``"resnet50"``; ``None`` if unknown."""
    for key in sorted(MODEL_COLORS, key=len, reverse=True):     # longest first: escnn_c8 before escnn
        if name == key or name.startswith(key + "_"):
            return key
    return None


def model_color(name: str) -> str:
    """The fixed hue of the model family of ``name`` (model or run name); neutral grey if unknown."""
    key = model_key(name)
    return MODEL_COLORS[key] if key else INK_2


def variant_style(run_name: str) -> dict:
    """``{"label", "linestyle", "hatch"}`` of a run's variant (the part after the model name)."""
    key = model_key(run_name)
    suffix = run_name[len(key) + 1:] if key and run_name != key else ""
    label, ls, hatch = VARIANTS.get(suffix, (suffix.replace("_", " "), "-", ""))
    return {"label": label, "linestyle": ls, "hatch": hatch}


def model_label(name: str) -> str:
    """Readable label of a model or run name: ``"resnet50_none"`` → ``"ResNet-50 (no aug.)"``."""
    key = model_key(name)
    if key is None:
        return name
    variant = variant_style(name)["label"]
    base = MODEL_LABELS[key]
    return f"{base} ({variant})" if variant else base


def class_style(cls: str) -> dict:
    """``{"color", "marker"}`` for a short class name (``CLASS_SHORT``)."""
    return {"color": CLASS_COLORS[cls], "marker": CLASS_MARKERS[cls]}


# ----------------------------------------------------------------------------- style
def set_style() -> None:
    """Apply the report's matplotlib style (call once, before creating figures)."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.figsize": (6.4, 3.8), "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "figure.constrained_layout.use": True,
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 5,
        "axes.prop_cycle": mpl.cycler(color=[MODEL_COLORS[k] for k in MODEL_ORDER if k != "escnn_c8"]),
        "pdf.fonttype": 42, "ps.fonttype": 42,        # embed TrueType: editable text in the PDF
    })


def save_fig(fig, path) -> list[Path]:
    """Save as PDF + PNG (300 dpi). ``path`` may have any or no suffix; folders are created. Returns both paths."""
    import matplotlib.pyplot as plt

    path = Path(path)
    stem = path.with_suffix("") if path.suffix.lower() in (".pdf", ".png", ".svg") else path
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for suffix, meta in ((".pdf", {"CreationDate": None}), (".png", {})):   # no timestamp: reruns are identical
        fig.savefig(stem.with_suffix(suffix), dpi=300, metadata=meta)
        out.append(stem.with_suffix(suffix))
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- helpers
def bar_with_err(ax, labels: Sequence[str], means: Sequence[float], stds: Sequence[float] | None = None,
                 colors: Sequence[str] | None = None, hatches: Sequence[str] | None = None,
                 horizontal: bool = True, value_fmt: str = "{:.3f}", xlim: tuple[float, float] | None = None):
    """Bars with optional ±std error bars and a value label on every bar (the contrast relief rule).

    Bars are drawn in the given order (top to bottom when ``horizontal``); a 2 px white gap separates them.
    """
    n = len(labels)
    pos = np.arange(n)
    means = np.asarray(means, dtype=float)
    stds = None if stds is None else np.nan_to_num(np.asarray(stds, dtype=float))
    if stds is not None and not (stds > 0).any():
        stds = None                     # one seed: no error bars rather than zero-width ticks
    colors = list(colors) if colors is not None else [INK_2] * n
    hatches = list(hatches) if hatches is not None else [""] * n
    kw = {"color": colors, "edgecolor": SURFACE, "linewidth": 1.5, "zorder": 2}
    err_kw = {"ecolor": INK_2, "elinewidth": 1.0, "capsize": 2.5, "zorder": 3}
    if horizontal:
        bars = ax.barh(pos, means, height=0.7, xerr=stds, error_kw=err_kw, **kw)
        ax.set_yticks(pos, labels)
        ax.tick_params(axis="y", labelcolor=INK, length=0)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        if xlim:
            ax.set_xlim(*xlim)
    else:
        bars = ax.bar(pos, means, width=0.7, yerr=stds, error_kw=err_kw, **kw)
        ax.set_xticks(pos, labels)
        ax.tick_params(axis="x", labelcolor=INK, length=0)
        ax.grid(axis="x", visible=False)
        if xlim:
            ax.set_ylim(*xlim)
    for bar, h in zip(bars, hatches, strict=True):
        if h:
            bar.set_hatch(h)
            bar.set_edgecolor(SURFACE)
    for i, m in enumerate(means):
        off = 0.0 if stds is None else stds[i]
        if horizontal:
            ax.annotate(value_fmt.format(m), (m + off, pos[i]), xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=7.5, color=INK_2)
        else:
            ax.annotate(value_fmt.format(m), (pos[i], m + off), xytext=(0, 3), textcoords="offset points",
                        va="bottom", ha="center", fontsize=7.5, color=INK_2)
    return bars


def line_with_band(ax, x, mean, std=None, color: str = INK_2, label: str | None = None, linestyle: str = "-",
                   marker: str | None = "o", band_alpha: float = 0.15):
    """A line with markers and a ±std band (drawn only where std > 0, i.e. more than one seed)."""
    x, mean = np.asarray(x, dtype=float), np.asarray(mean, dtype=float)
    line, = ax.plot(x, mean, color=color, label=label, linestyle=linestyle, marker=marker, zorder=3)
    if std is not None:
        std = np.nan_to_num(np.asarray(std, dtype=float))
        if (std > 0).any():
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=band_alpha, linewidth=0, zorder=2)
    return line
