"""Significance tests for model comparisons. Issue #16 (owner: Ege). Protocol: PROJECT_PLAN §3.4.

Two complementary tests on the **same test galaxies** (every run uses the frozen ``split_v1`` test set):

* :func:`mcnemar`: are the two models wrong on different galaxies more often than chance? Uses the *pooled*
  predictions of all seeds (paired by seed). Exact binomial test when there are few discordant pairs, otherwise the
  continuity-corrected chi-square test.
* :func:`paired_bootstrap`: how large is the difference in a metric (default macro-F1, the selection metric), with
  a 95 % confidence interval? Test galaxies are resampled with replacement, **the same resample for both models and
  every seed**, and the metric is averaged over seeds.

:func:`compare_runs` loads two run folders and prints the one-line summary used in the report.

Inputs accept class indices ``(N,)`` or probabilities ``(N, C)``, and a leading seed axis ``(S, N[, C])``.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from galaxy.constants import NUM_CLASSES, RUNS_DIR
from galaxy.evaluation.metrics import to_class_predictions

METRICS = ("accuracy", "macro_f1", "balanced_accuracy")
EXACT_BELOW = 25          # use the exact binomial test when fewer discordant pairs than this
_SEED_DIR = re.compile(r"^seed(\d+)$")


# ----------------------------------------------------------------------------- input handling
def _as_seed_preds(pred, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Class predictions with a seed axis: ``(S, N)`` int64."""
    a = np.asarray(pred)
    if a.ndim == 1:                                   # (N,) labels
        return a.astype(np.int64)[None]
    if a.ndim == 2 and np.issubdtype(a.dtype, np.integer):
        return a.astype(np.int64)                     # (S, N) labels
    if a.ndim == 2:                                   # (N, C) probabilities
        return to_class_predictions(a, num_classes)[None]
    if a.ndim == 3:                                   # (S, N, C) probabilities
        return np.stack([to_class_predictions(p, num_classes) for p in a])
    raise ValueError(f"expected (N,), (S,N), (N,C) or (S,N,C) predictions, got shape {a.shape}")


def _as_seed_labels(y_true, n_seeds: int) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.int64)
    if y.ndim == 1:
        return np.broadcast_to(y, (n_seeds, len(y)))
    if y.shape[0] != n_seeds:
        raise ValueError(f"y_true has {y.shape[0]} seed rows, predictions have {n_seeds}")
    return y


def _paired(pred_a, pred_b, y_true, num_classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = _as_seed_preds(pred_a, num_classes), _as_seed_preds(pred_b, num_classes)
    if a.shape != b.shape:
        raise ValueError(f"A and B must have the same seeds and samples, got {a.shape} vs {b.shape}")
    y = _as_seed_labels(y_true, a.shape[0])
    if y.shape != a.shape:
        raise ValueError(f"y_true shape {y.shape} does not match predictions {a.shape}")
    return a, b, y


# ----------------------------------------------------------------------------- McNemar
def mcnemar(pred_a, pred_b, y_true, num_classes: int = NUM_CLASSES) -> dict:
    """McNemar's test (exact binomial when there are few discordant pairs) → {"b01", "b10", "p_value"}.

    ``b01`` = galaxies only A classifies correctly, ``b10`` = only B. With seeds, the pairs of all seeds are pooled.
    Also returns ``n_discordant``, ``statistic`` (chi-square, or ``None`` for the exact test) and ``method``.
    """
    from scipy import stats

    a, b, y = _paired(pred_a, pred_b, y_true, num_classes)
    a_ok, b_ok = a == y, b == y
    b01, b10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "n_discordant": 0, "statistic": None, "p_value": 1.0, "method": "exact"}
    if n < EXACT_BELOW:
        p = stats.binomtest(b01, n, 0.5, alternative="two-sided").pvalue
        return {"b01": b01, "b10": b10, "n_discordant": n, "statistic": None, "p_value": float(p),
                "method": "exact"}
    stat = (abs(b01 - b10) - 1) ** 2 / n
    return {"b01": b01, "b10": b10, "n_discordant": n, "statistic": float(stat),
            "p_value": float(stats.chi2.sf(stat, df=1)), "method": "chi2"}


# ----------------------------------------------------------------------------- bootstrap
def _metric(y: np.ndarray, p: np.ndarray, metric: str, num_classes: int) -> float:
    """``compute_metrics`` semantics (macro over classes present in y ∪ predictions), without the overhead."""
    cm = np.bincount(y * num_classes + p, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    if metric == "accuracy":
        return float(tp.sum() / len(y))
    support, predicted = cm.sum(1), cm.sum(0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    if metric == "balanced_accuracy":
        return float(recall[support > 0].mean())
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1[(support > 0) | (predicted > 0)].mean())


def _seed_mean(y: np.ndarray, p: np.ndarray, idx, metric: str, num_classes: int) -> float:
    return float(np.mean([_metric(ys[idx], ps[idx], metric, num_classes) for ys, ps in zip(y, p, strict=True)]))


def paired_bootstrap(probs_a, probs_b, y_true, metric: str = "macro_f1", n: int = 2000, seed: int = 0,
                     num_classes: int = NUM_CLASSES, alpha: float = 0.05) -> dict:
    """→ {"delta", "ci_low", "ci_high"} for metric(a) − metric(b), averaged over seeds (paired by index).

    Each bootstrap replicate resamples the test galaxies once and applies the same resample to both models and all
    seeds. The interval is the percentile interval at level ``1 - alpha``. Also returns ``metric_a``, ``metric_b``,
    ``n_boot`` and ``n_seeds``.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    a, b, y = _paired(probs_a, probs_b, y_true, num_classes)
    full = slice(None)
    m_a, m_b = _seed_mean(y, a, full, metric, num_classes), _seed_mean(y, b, full, metric, num_classes)
    rng = np.random.default_rng(seed)
    n_samples = a.shape[1]
    deltas = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        deltas[i] = _seed_mean(y, a, idx, metric, num_classes) - _seed_mean(y, b, idx, metric, num_classes)
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    return {"delta": m_a - m_b, "ci_low": float(lo), "ci_high": float(hi), "metric_a": m_a, "metric_b": m_b,
            "metric": metric, "n_boot": int(n), "n_seeds": int(a.shape[0])}


# ----------------------------------------------------------------------------- run folders
def resolve_run(run, root: Path = RUNS_DIR) -> dict[int, Path]:
    """``{seed: seed_dir}`` for a seed folder, a run folder (``.../<run_name>`` with ``seed*`` inside) or an
    ``"<experiment>/<run_name>"`` string relative to ``root``."""
    path = Path(run)
    if not path.exists():
        path = Path(root) / run
    if not path.is_dir():
        raise FileNotFoundError(f"run {run!r} not found (also looked in {root})")
    m = _SEED_DIR.match(path.name)
    if m:
        return {int(m.group(1)): path}
    seeds = {int(mm.group(1)): p for p in sorted(path.iterdir()) if p.is_dir() and (mm := _SEED_DIR.match(p.name))}
    if not seeds:
        raise FileNotFoundError(f"{path} has no seed<k> folders")
    return seeds


def load_paired_preds(run_a, run_b, eval_name: str = "test", root: Path = RUNS_DIR,
                      eval_name_b: str | None = None) -> dict:
    """Predictions of both runs on the same galaxies, aligned by ``orig_index`` and paired by seed.

    Seeds present in both runs are paired. A run with a single seed (e.g. a deterministic classical model) is
    paired with every seed of the other run, so no seed of the multi-seed run is dropped. Returns
    ``{"probs_a", "probs_b"}`` of shape ``(S, N, C)``, ``"y_true"`` ``(N,)``, ``"seeds_a"``, ``"seeds_b"``.
    ``eval_name_b`` (default: ``eval_name``) compares two evaluations, e.g. ``test_tta8`` vs ``test`` of one run.
    """
    from galaxy.evaluation.results import load_preds

    sa, sb = resolve_run(run_a, root), resolve_run(run_b, root)
    if len(sa) == 1 and len(sb) > 1:
        pairs = [(next(iter(sa)), s) for s in sorted(sb)]
    elif len(sb) == 1 and len(sa) > 1:
        pairs = [(s, next(iter(sb))) for s in sorted(sa)]
    else:
        pairs = [(s, s) for s in sorted(set(sa) & set(sb))] or (
            [(next(iter(sa)), next(iter(sb)))] if len(sa) == len(sb) == 1 else [])
    if not pairs:
        raise ValueError(f"no common seeds: {sorted(sa)} vs {sorted(sb)}")

    def aligned(seed_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = load_preds(seed_dir, name)
        order = np.argsort(p["orig_index"], kind="stable")
        return p["probs"][order], p["y_true"][order], p["orig_index"][order]

    probs_a, probs_b, ref = [], [], None
    for s_a, s_b in pairs:
        pa, ya, ia = aligned(sa[s_a], eval_name)
        pb, yb, ib = aligned(sb[s_b], eval_name_b or eval_name)
        if not (np.array_equal(ia, ib) and np.array_equal(ya, yb)):
            raise ValueError(f"{sa[s_a]} and {sb[s_b]} were not evaluated on the same galaxies")
        if ref is not None and not np.array_equal(ref, ia):
            raise ValueError("seeds of the same run were evaluated on different galaxies")
        ref = ia
        probs_a.append(pa)
        probs_b.append(pb)
    return {"probs_a": np.stack(probs_a), "probs_b": np.stack(probs_b), "y_true": ya,
            "seeds_a": [p[0] for p in pairs], "seeds_b": [p[1] for p in pairs]}


def _label(run) -> str:
    path = Path(run)
    if _SEED_DIR.match(path.name):
        return f"{path.parent.parent.name}/{path.parent.name}/{path.name}"
    return f"{path.parent.name}/{path.name}" if path.is_absolute() or len(path.parts) > 2 else str(run)


def compare_runs(run_a, run_b, eval_name: str = "test", metric: str = "macro_f1", n: int = 2000, seed: int = 0,
                 root: Path = RUNS_DIR, verbose: bool = True, eval_name_b: str | None = None) -> dict:
    """Paired bootstrap + McNemar for two runs; prints and returns a one-line summary (``"summary"`` key).
    ``eval_name_b`` sets B's evaluation (default: ``eval_name``), e.g. A = ``test_tta8``, B = ``test``."""
    d = load_paired_preds(run_a, run_b, eval_name, root, eval_name_b=eval_name_b)
    boot = paired_bootstrap(d["probs_a"], d["probs_b"], d["y_true"], metric=metric, n=n, seed=seed)
    mc = mcnemar(d["probs_a"], d["probs_b"], d["y_true"])
    k = boot["n_seeds"]
    evals = eval_name if eval_name_b in (None, eval_name) else f"{eval_name} vs {eval_name_b}"
    summary = (f"{_label(run_a)} vs {_label(run_b)} [{evals}, {k} seed{'s' if k > 1 else ''}]: "
               f"Δ {metric} = {boot['delta']:+.3f} (95% CI {boot['ci_low']:+.3f} to {boot['ci_high']:+.3f}); "
               f"McNemar p = {mc['p_value']:.2g} ({mc['b01']} galaxies only A gets right, {mc['b10']} only B)")
    if verbose:
        print(summary)
    return {**boot, "mcnemar": mc, "seeds_a": d["seeds_a"], "seeds_b": d["seeds_b"], "eval_name": eval_name,
            "summary": summary}
