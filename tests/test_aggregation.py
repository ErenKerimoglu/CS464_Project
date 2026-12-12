"""Aggregation, significance tests and plotting style (#16). Synthetic result files only."""
from __future__ import annotations

import importlib.util
import json
import re

import numpy as np
import pandas as pd
import pytest

import galaxy.evaluation.results as results_mod
from galaxy.analysis import aggregate, plotting, stats_tests
from galaxy.constants import NUM_CLASSES, REPO_ROOT
from galaxy.evaluation.metrics import compute_metrics
from galaxy.evaluation.results import load_evals, run_dir, save_eval, validate_eval_file, validate_results

N = 120


def _probs(rng, y, skill):
    """Probabilities whose argmax is right with probability ≈ ``skill``."""
    p = rng.dirichlet(np.ones(NUM_CLASSES), size=len(y))
    right = rng.random(len(y)) < skill
    p[right, y[right]] += 2.0
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def _write_run(root, experiment, run_name, seed, skill, model, rng, y, pretrained=True, commit="abc1234",
               monkeypatch=None, evals=("val", "test"), extra=None):
    if monkeypatch is not None:
        monkeypatch.setattr(results_mod, "_git_commit", lambda: commit)
    d = run_dir(experiment, run_name, seed, root=root)
    model_cfg = model if model in plotting.CLASSICAL else {"name": model, "pretrained": pretrained}
    for ev in evals:
        probs = _probs(rng, y, skill)
        save_eval(d, ev, compute_metrics(y, probs), probs, y, np.arange(len(y)), {"model": model_cfg, "seed": seed},
                  extra={"n_params": 1_000_000, "train_time_s": 600.0, **(extra or {})})
    return d


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """model_family: resnet50 (3 seeds) and vit_small (2 seeds, mixed commits); baselines: logreg (1 seed)."""
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(NUM_CLASSES), N // NUM_CLASSES)
    root = tmp_path / "runs"
    for s in range(3):
        _write_run(root, "model_family", "resnet50", s, 0.85, "resnet50", rng, y, monkeypatch=monkeypatch)
    for s, commit in ((0, "aaa1111"), (1, "bbb2222")):
        _write_run(root, "model_family", "vit_small", s, 0.6, "vit_small", rng, y, commit=commit,
                   monkeypatch=monkeypatch)
    _write_run(root, "baselines_classical", "logreg", 0, 0.4, "logreg", rng, y, monkeypatch=monkeypatch)
    _write_run(root, "baselines_classical", "logreg_hog_color", 0, 0.3, "logreg", rng, y, monkeypatch=monkeypatch)
    return root


# ----------------------------------------------------------------------------- McNemar
def test_mcnemar_exact_and_chi2():
    from scipy import stats

    y = np.zeros(100, dtype=int)
    a = np.zeros(100, dtype=int)
    b = np.zeros(100, dtype=int)
    a[:8] = 1          # A wrong on 8 galaxies that B gets right
    b[8:10] = 1        # B wrong on 2 that A gets right
    r = stats_tests.mcnemar(a, b, y)
    assert (r["b01"], r["b10"], r["method"]) == (2, 8, "exact")
    assert r["p_value"] == pytest.approx(stats.binomtest(2, 10, 0.5).pvalue)

    a, b = np.zeros(100, dtype=int), np.zeros(100, dtype=int)
    a[:40], b[40:50] = 1, 1                          # 10 vs 40 discordant: chi-square with continuity correction
    r = stats_tests.mcnemar(a, b, y)
    assert (r["b01"], r["b10"], r["method"]) == (10, 40, "chi2")
    assert r["statistic"] == pytest.approx((abs(10 - 40) - 1) ** 2 / 50)
    assert stats_tests.mcnemar(a, a, y) == {"b01": 0, "b10": 0, "n_discordant": 0, "statistic": None,
                                            "p_value": 1.0, "method": "exact"}


def test_mcnemar_pools_seeds_and_accepts_probabilities():
    rng = np.random.default_rng(1)
    y = rng.integers(0, NUM_CLASSES, 50)
    pa, pb = _probs(rng, y, 0.9)[None].repeat(3, 0), _probs(rng, y, 0.5)[None].repeat(3, 0)
    pooled = stats_tests.mcnemar(pa, pb, y)
    single = stats_tests.mcnemar(pa[0], pb[0], y)
    assert pooled["b01"] == 3 * single["b01"] and pooled["b10"] == 3 * single["b10"]
    with pytest.raises(ValueError):
        stats_tests.mcnemar(pa[:2], pb, y)


# ----------------------------------------------------------------------------- bootstrap
@pytest.mark.parametrize("metric", stats_tests.METRICS)
def test_fast_metric_matches_compute_metrics(metric):
    rng = np.random.default_rng(2)
    y, p = rng.integers(0, 7, 300), rng.integers(0, NUM_CLASSES, 300)    # classes missing from y
    assert stats_tests._metric(y, p, metric, NUM_CLASSES) == pytest.approx(compute_metrics(y, p)[metric])


def test_paired_bootstrap():
    rng = np.random.default_rng(3)
    y = rng.integers(0, NUM_CLASSES, 400)
    good, bad = _probs(rng, y, 0.9), _probs(rng, y, 0.5)
    r = stats_tests.paired_bootstrap(good, bad, y, n=300)
    expected = compute_metrics(y, good)["macro_f1"] - compute_metrics(y, bad)["macro_f1"]
    assert r["delta"] == pytest.approx(expected)
    assert 0 < r["ci_low"] <= r["delta"] <= r["ci_high"]
    same = stats_tests.paired_bootstrap(good, good, y, n=50)
    assert same["delta"] == same["ci_low"] == same["ci_high"] == 0
    assert stats_tests.paired_bootstrap(good, bad, y, n=50, seed=7) == stats_tests.paired_bootstrap(
        good, bad, y, n=50, seed=7)
    with pytest.raises(ValueError):
        stats_tests.paired_bootstrap(good, bad, y, metric="auc")


def test_bootstrap_averages_paired_seeds():
    rng = np.random.default_rng(4)
    y = rng.integers(0, NUM_CLASSES, 200)
    a = np.stack([_probs(rng, y, 0.9) for _ in range(3)])
    b = np.stack([_probs(rng, y, 0.6) for _ in range(3)])
    r = stats_tests.paired_bootstrap(a, b, y, n=100)
    mean = lambda p: np.mean([compute_metrics(y, s)["macro_f1"] for s in p])  # noqa: E731
    assert r["n_seeds"] == 3 and r["delta"] == pytest.approx(mean(a) - mean(b))


# ----------------------------------------------------------------------------- run folders
def test_compare_runs(runs, capsys):
    r = stats_tests.compare_runs("model_family/resnet50", "model_family/vit_small", n=200, root=runs)
    assert r["seeds_a"] == [0, 1] and r["n_seeds"] == 2               # common seeds only
    assert r["delta"] > 0 and r["mcnemar"]["b01"] > r["mcnemar"]["b10"]
    line = capsys.readouterr().out.strip()
    assert line.startswith("model_family/resnet50 vs model_family/vit_small [test, 2 seeds]: Δ macro_f1 = +")
    single = stats_tests.compare_runs("model_family/resnet50", "baselines_classical/logreg", n=50, root=runs,
                                      verbose=False)
    assert single["seeds_a"] == [0, 1, 2] and single["seeds_b"] == [0, 0, 0]   # deterministic model broadcast
    seed_dir = runs / "model_family" / "resnet50" / "seed1"
    assert stats_tests.resolve_run(seed_dir) == {1: seed_dir}
    with pytest.raises(FileNotFoundError):
        stats_tests.resolve_run("nope/missing", root=runs)


def test_compare_runs_rejects_different_galaxies(runs, tmp_path):
    other = run_dir("x", "resnet50", 0, root=runs)
    rng = np.random.default_rng(5)
    y = np.tile(np.arange(NUM_CLASSES), N // NUM_CLASSES)
    probs = _probs(rng, y, 0.8)
    save_eval(other, "test", compute_metrics(y, probs), probs, y, np.arange(len(y)) + 10_000, {"model": "x"})
    with pytest.raises(ValueError, match="same galaxies"):
        stats_tests.load_paired_preds("model_family/resnet50", "x/resnet50", root=runs)


# ----------------------------------------------------------------------------- aggregation
def test_aggregate_mean_std_and_seeds(runs):
    df = load_evals(root=runs)
    agg = aggregate.aggregate_evals(df)
    r = agg[(agg.run_name == "resnet50") & (agg.eval_name == "test")].iloc[0]
    vals = df[(df.run_name == "resnet50") & (df.eval_name == "test")]["macro_f1"]
    assert r.n_seeds == 3 and r.seeds == "0,1,2"
    assert r.macro_f1_mean == pytest.approx(vals.mean()) and r.macro_f1_std == pytest.approx(vals.std(ddof=1))
    assert np.isnan(agg[(agg.run_name == "logreg") & (agg.eval_name == "test")].iloc[0].macro_f1_std)
    assert r.family == "pretrained"
    assert agg[agg.run_name == "logreg"].iloc[0].family == "classical"


def test_group_warnings(runs):
    warns = aggregate.group_warnings(aggregate.aggregate_evals(load_evals(root=runs)))
    assert any(w.startswith("model_family/vit_small: 2 seed(s)") for w in warns)
    assert any("model_family/vit_small: seeds come from different commits" in w for w in warns)
    assert not any(w.startswith("model_family/resnet50") for w in warns)
    assert not any("logreg" in w for w in warns)                 # deterministic classical model: 1 run is fine


def test_fmt_pm():
    assert aggregate.fmt_pm(0.91234, 0.00412) == "0.912 ± 0.004"
    assert aggregate.fmt_pm(0.91234) == "0.912"
    assert aggregate.fmt_pm(np.nan) == "–"


def test_comparison_table_selects_on_val(runs):
    agg = aggregate.aggregate_evals(load_evals(root=runs))
    table = aggregate.comparison_table(agg, aggregate.COMPARISONS[0])
    assert list(table.run_name) == ["resnet50", "vit_small", "logreg"]          # logreg_hog_color not selected
    assert table.val_macro_f1_mean.is_monotonic_decreasing
    assert table.selected.tolist() == [True, False, False]
    md = aggregate.comparison_markdown(table, aggregate.COMPARISONS[0])
    assert "| ResNet-50 ★ | 3 |" in md and re.search(r"\*\*0\.\d{3} ± 0\.\d{3}\*\*", md)


def test_write_all_and_idempotence(runs, tmp_path):
    df = load_evals(root=runs)
    tables, figures = tmp_path / "tables", tmp_path / "figures"
    written, warns = aggregate.write_all(df, tables, figures)
    names = sorted(p.name for p in written)
    assert {"model_family.csv", "model_family.md", "baselines_classical.md", "main_table.csv", "main_table.md",
            "main_comparison.pdf", "main_comparison.png", "model_family_top_confused.csv"} <= set(names)
    assert "prelim_model_comparison.md" not in names                           # no prelim runs: skipped
    md = (tables / "model_family.md").read_text()
    assert aggregate.GENERATED in md and "seeds come from different commits" in md
    before = {p: p.read_bytes() for p in written}
    aggregate.write_all(df, tables, figures)
    assert all(p.read_bytes() == b for p, b in before.items()), "reruns must be byte-identical"


# ----------------------------------------------------------------------------- schema check
def test_validate_eval_files(runs):
    assert validate_results(runs) == []
    path = runs / "model_family" / "resnet50" / "seed0" / "eval_test.json"
    rec = json.loads(path.read_text())
    rec["metrics"]["per_class_recall"] = rec["metrics"]["per_class_recall"][:9]
    rec["split_version"] = "v0"
    rec["seed"] = 5
    path.write_text(json.dumps(rec))
    (path.parent / "preds_val.npz").unlink()
    errs = validate_results(runs)
    assert any("per_class_recall has 9 entries" in e for e in errs)
    assert any("split_version 'v0'" in e for e in errs)
    assert any("seed=5 but the folder says 0" in e for e in errs)
    assert any("preds_val.npz is missing" in e for e in errs)
    bad = path.with_name("eval_broken.json")
    bad.write_text("{not json")
    assert "unreadable" in validate_eval_file(bad)[0]


# ----------------------------------------------------------------------------- plotting
def test_model_palette_and_labels():
    hexcol = re.compile(r"^#[0-9a-f]{6}$")
    assert all(hexcol.match(c) for c in plotting.MODEL_COLORS.values())
    assert set(plotting.MODEL_ORDER) == set(plotting.MODEL_COLORS) == set(plotting.MODEL_LABELS)
    assert len(set(plotting.MODEL_COLORS.values())) == 8                       # escnn_c8 shares escnn_d4's hue
    assert plotting.model_color("resnet50_none") == plotting.MODEL_COLORS["resnet50"]
    assert plotting.model_key("escnn_c8_rotflip") == "escnn_c8"
    assert plotting.model_label("resnet50_none") == "ResNet-50 (no aug.)"
    assert plotting.model_label("vit_small_rotflip") == "ViT-S/16"
    assert plotting.model_label("xgboost_hog_color") == "XGBoost (HOG+color)"
    assert plotting.model_label("mystery") == "mystery" and plotting.model_color("mystery") == plotting.INK_2
    assert plotting.variant_style("resnet50_none")["linestyle"] == "--"


def test_class_colors_cover_all_classes():
    from galaxy.constants import CLASS_SHORT

    assert set(plotting.CLASS_COLORS) == set(plotting.CLASS_MARKERS) == set(CLASS_SHORT)
    assert len(set(plotting.CLASS_MARKERS.values())) == len(CLASS_SHORT)        # marker = secondary encoding
    assert plotting.class_style("Barred")["color"] == plotting.CLASS_COLORS["Barred"]


def test_style_helpers_and_save_fig(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotting.set_style()
    assert matplotlib.rcParams["savefig.dpi"] == 300 and not matplotlib.rcParams["axes.spines.top"]
    fig, (a1, a2) = plt.subplots(1, 2)
    plotting.bar_with_err(a1, ["a", "b"], [0.8, 0.6], [0.01, 0.02], colors=["#2a78d6", "#eb6834"])
    assert len(a1.texts) == 2                                                    # value label on every bar
    plotting.line_with_band(a2, [0, 15, 30], [0.8, 0.79, 0.81], [0.01, 0.0, 0.02], label="x")
    paths = plotting.save_fig(fig, tmp_path / "sub" / "fig.png")
    assert [p.suffix for p in paths] == [".pdf", ".png"] and all(p.exists() for p in paths)


# ----------------------------------------------------------------------------- CLI
def _script():
    spec = importlib.util.spec_from_file_location("aggregate_script", REPO_ROOT / "scripts" / "aggregate_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli(runs, tmp_path, capsys):
    script = _script()
    assert script.main(["--root", str(runs), "--check"]) == 0
    assert script.main(["--root", str(runs), "--tables-dir", str(tmp_path / "t"), "--no-figures"]) == 0
    out = capsys.readouterr().out
    assert "WARNING model_family/vit_small" in out and (tmp_path / "t" / "main_table.md").exists()
    assert not (tmp_path / "figures").exists()
    script.main(["--root", str(runs), "--compare", "model_family/resnet50", "model_family/vit_small",
                 "--n-boot", "50"])
    assert "Δ macro_f1" in capsys.readouterr().out
    (runs / "model_family" / "resnet50" / "seed0" / "preds_test.npz").unlink()
    assert script.main(["--root", str(runs), "--check"]) == 1


def test_committed_results_are_valid():
    """The real committed result files pass the schema check (same as the CI step)."""
    assert validate_results() == []


def test_committed_tables_are_up_to_date(tmp_path):
    """Tables committed under results/tables equal what the script generates now (never edited by hand)."""
    df = load_evals()
    if df.empty:
        pytest.skip("no committed results")
    written, _ = aggregate.write_all(df, tmp_path, None)
    stale = [p.name for p in written
             if (REPO_ROOT / "results" / "tables" / p.name).read_bytes() != p.read_bytes()]
    assert not stale, f"regenerate with `python scripts/aggregate_results.py` and commit: {stale}"
    assert isinstance(pd.read_csv(tmp_path / "prelim.csv"), pd.DataFrame)
