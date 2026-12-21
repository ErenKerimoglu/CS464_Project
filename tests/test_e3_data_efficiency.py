"""E3 data efficiency (#20): configs follow the epoch rule, learning curves join deep, classical and 100 % runs."""
from __future__ import annotations

import numpy as np
import pytest

import galaxy.evaluation.results as results_mod
from galaxy.analysis import aggregate, data_efficiency
from galaxy.constants import CONFIGS_DIR, NUM_CLASSES
from galaxy.evaluation.metrics import compute_metrics
from galaxy.evaluation.results import load_evals, run_dir, save_eval
from galaxy.utils.config import load_config

EXP = CONFIGS_DIR / "experiments"
MODELS = ("resnet50", "small_cnn", "escnn_d4")
FRACTIONS = (0.10, 0.25, 0.50)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("fraction", FRACTIONS)
def test_configs_change_only_the_fraction_and_the_epoch_counts(model, fraction):
    full = load_config(EXP / "model_family" / f"{model}.yaml")
    run = f"{model}_f{round(100 * fraction):03d}"
    cfg = load_config(EXP / "e3_data_eff" / f"{run}.yaml")
    assert (cfg["experiment"], cfg["run_name"]) == ("e3_data_eff", run)
    factor = min(1 / fraction, 4)
    for key in ("max_epochs", "early_stopping_patience", "warmup_epochs"):
        assert cfg["train"].pop(key) == factor * full["train"].pop(key), key
    assert cfg["data"].pop("fraction") == fraction and full["data"].pop("fraction") == 1.0
    assert cfg["data"].pop("batch_size") == (32 if model == "escnn_d4" else 64)     # as in the 100 % runs
    full["data"].pop("batch_size")
    for key in ("data", "preprocess", "model", "train", "loss", "sampler", "eval"):
        assert cfg[key] == full[key], key


def _save(root, exp, run, seed, skill, model):
    rng = np.random.default_rng(seed)
    y = np.tile(np.arange(NUM_CLASSES), 20)
    probs = np.full((len(y), NUM_CLASSES), 0.01, dtype=np.float32)
    pred = np.where(rng.random(len(y)) < skill, y, (y + 1) % NUM_CLASSES)
    probs[np.arange(len(y)), pred] = 1.0
    probs /= probs.sum(1, keepdims=True)
    for ev in ("val", "test"):
        save_eval(run_dir(exp, run, seed, root=root), ev, compute_metrics(y, probs), probs, y, np.arange(len(y)),
                  {"model": {"name": model}}, extra={})


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(results_mod, "_git_commit", lambda: "abc1234")
    root = tmp_path / "runs"
    for pct, skill in ((10, 0.4), (25, 0.5), (50, 0.55), (100, 0.6)):
        _save(root, "e3_data_eff", f"xgboost_f{pct:03d}", 0, skill, "xgboost")
    for seed in range(3):
        _save(root, "model_family", "resnet50", seed, 0.95, "resnet50")
        _save(root, "model_family", "vit_small", seed, 0.95, "vit_small")       # has no E3 runs: not in the curves
    return root


def test_nothing_is_written_before_the_first_deep_run(runs, tmp_path):
    assert data_efficiency.write_e3(aggregate.aggregate_evals(load_evals(root=runs)), tmp_path, None) == []


def test_learning_curves_reuse_the_full_data_runs(runs, tmp_path):
    for pct, skill in ((10, 0.7), (50, 0.9)):
        _save(runs, "e3_data_eff", f"resnet50_f{pct:03d}", 0, skill, "resnet50")
    df = load_evals(root=runs)
    table = data_efficiency.learning_curves(aggregate.aggregate_evals(df))
    assert list(dict.fromkeys(table["model"])) == ["resnet50", "xgboost"]
    res = table[table["model"] == "resnet50"].set_index("fraction")
    assert list(res.index) == [0.10, 0.50, 1.0] and list(res["n_seeds"]) == [1, 1, 3]
    assert res.loc[1.0, "experiment"] == "model_family"
    kept = data_efficiency.retention(table).set_index("model")
    assert kept.loc["resnet50", "kept"] == pytest.approx(
        res.loc[0.10, "macro_f1_mean"] / res.loc[1.0, "macro_f1_mean"])

    written, _ = aggregate.write_all(df, tmp_path / "t", tmp_path / "f")
    assert {"e3_learning_curves.csv", "e3_learning_curves.md", "learning_curves.pdf", "learning_curves.png"} <= {
        p.name for p in written}
    md = (tmp_path / "t" / "e3_learning_curves.md").read_text(encoding="utf-8")
    row = next(line for line in md.splitlines() if line.startswith("| ResNet-50"))
    assert row.split("|")[3].strip() == "–"                # no 25 % run yet
