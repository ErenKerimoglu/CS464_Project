"""Training-curves figure of the model-family runs (#19): val macro-F1 vs. epoch, one line per model.

    python scripts/plot_model_family_curves.py
    python scripts/plot_model_family_curves.py --experiment model_family --out results/figures/model_family/curves

Reads ``results/runs/<experiment>/<model>/seed*/train_log.csv``. Each line is the mean over seeds; the band is
± 1 std where at least two seeds are still training (runs stop at different epochs because of early stopping).
Writes ``<out>.png`` and ``<out>.pdf`` and prints a per-model summary (epochs, best val macro-F1 mean ± std).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from galaxy.constants import FIGURES_DIR, RUNS_DIR

MODELS = ("small_cnn", "resnet50", "convnext_tiny", "vit_small")
LABELS = {"small_cnn": "SmallCNN", "resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-T", "vit_small": "ViT-S/16"}
# Fallback colours until the shared MODEL_COLORS of #16 exist (colour-blind safe, Okabe-Ito).
FALLBACK_COLORS = {"small_cnn": "#E69F00", "resnet50": "#0072B2", "convnext_tiny": "#009E73", "vit_small": "#CC79A7"}
METRIC = "val_macro_f1"


def load_curves(runs_root: Path, experiment: str, models=MODELS, metric: str = METRIC) -> dict[str, pd.DataFrame]:
    """``{model: DataFrame[epoch x seed]}`` of ``metric``; models without any ``train_log.csv`` are skipped."""
    out = {}
    for model in models:
        cols = {}
        for log in sorted((Path(runs_root) / experiment / model).glob("seed*/train_log.csv")):
            df = pd.read_csv(log)
            if metric in df and len(df):
                cols[log.parent.name] = df.set_index("epoch")[metric]
        if cols:
            out[model] = pd.DataFrame(cols).sort_index()
    return out


def mean_std(curve: pd.DataFrame) -> pd.DataFrame:
    """Per-epoch mean, std (0 when a single seed is left, NaN band is avoided) and the number of seeds."""
    return pd.DataFrame({"mean": curve.mean(axis=1), "std": curve.std(axis=1, ddof=0).fillna(0.0),
                         "n": curve.notna().sum(axis=1)})


def summarize(curves: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for model, curve in curves.items():
        best = curve.max(axis=0)
        rows.append({"model": model, "n_seeds": curve.shape[1], "max_epochs_run": int(curve.notna().sum(axis=0).max()),
                     "best_val_macro_f1_mean": best.mean(), "best_val_macro_f1_std": best.std(ddof=0)})
    return pd.DataFrame(rows)


def plot(curves: dict[str, pd.DataFrame], out_base: Path, metric: str = METRIC) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(FALLBACK_COLORS)
    try:  # shared report style from #16, once it exists
        from galaxy.analysis.plotting import MODEL_COLORS, set_style

        set_style()
        colors.update({k: v for k, v in MODEL_COLORS.items() if k in colors})
    except (NotImplementedError, ImportError):
        pass
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for model, curve in curves.items():
        s = mean_std(curve)
        x = s.index.to_numpy() + 1  # epochs 1-based on the axis
        ax.plot(x, s["mean"], label=f"{LABELS.get(model, model)} (n={curve.shape[1]})", color=colors.get(model),
                lw=1.8)
        band = (s["n"] >= 2).to_numpy()
        ax.fill_between(x, np.where(band, s["mean"] - s["std"], np.nan), np.where(band, s["mean"] + s["std"], np.nan),
                        color=colors.get(model), alpha=0.2, lw=0)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro-F1")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Model family: validation macro-F1 (mean ± std over seeds)")
    fig.tight_layout()
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        p = out_base.with_suffix(f".{ext}")
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", default="model_family")
    p.add_argument("--runs-root", type=Path, default=RUNS_DIR)
    p.add_argument("--out", type=Path, default=FIGURES_DIR / "model_family" / "curves")
    args = p.parse_args(argv)
    curves = load_curves(args.runs_root, args.experiment)
    if not curves:
        raise SystemExit(f"No train_log.csv found under {args.runs_root / args.experiment}/<model>/seed*/")
    print(summarize(curves).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for path in plot(curves, args.out):
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
