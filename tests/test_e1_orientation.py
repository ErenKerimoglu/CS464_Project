"""E1 synthesis (#17, #23): augmentation × TTA table, rotation summary, headline figure. Synthetic result files."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import galaxy.evaluation.results as results_mod
from galaxy.analysis import aggregate, orientation, stats_tests
from galaxy.constants import NUM_CLASSES
from galaxy.evaluation.metrics import compute_metrics
from galaxy.evaluation.results import eval_name_for, load_evals, run_dir, save_eval, validate_results

N = 200


def _probs(rng, y, skill):
    p = rng.dirichlet(np.ones(NUM_CLASSES), size=len(y))
    right = rng.random(len(y)) < skill
    p[right, y[right]] += 2.0
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def _save(d, ev, rng, y, skill, model, extra=None):
    probs = _probs(rng, y, skill)
    save_eval(d, ev, compute_metrics(y, probs), probs, y, np.arange(len(y)),
              {"model": {"name": model, "pretrained": True}},
              extra={"n_params": 1_000_000, "train_time_s": 600.0, **(extra or {})})


@pytest.fixture
def e1_runs(tmp_path, monkeypatch):
    """ResNet-50: rotflip (model_family) and none (e1_orientation), 3 seeds each, with TTA-8 and sweeps (no-TTA
    sweep over 24 angles, TTA sweep over 0-75° only). ConvNeXt-T: rotflip only, no sweep."""
    monkeypatch.setattr(results_mod, "_git_commit", lambda: "abc1234")
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(NUM_CLASSES), N // NUM_CLASSES)
    root = tmp_path / "runs"
    for exp, run, skill in (("model_family", "resnet50", 0.85), ("e1_orientation", "resnet50_none", 0.75)):
        for s in range(3):
            d = run_dir(exp, run, s, root=root)
            for ev in ("val", "test"):
                _save(d, ev, rng, y, skill, "resnet50")
            _save(d, "test_tta8", rng, y, skill + 0.1, "resnet50", {"tta": "d4_8"})
            for a in range(0, 360, 15):
                dip = 0.0 if a % 90 == 0 else (0.02 if run == "resnet50" else 0.15)
                _save(d, eval_name_for("test", a), rng, y, skill - dip, "resnet50", {"rotation_deg": float(a)})
            for a in range(0, 90, 15):
                _save(d, eval_name_for("test", a, tta8=True), rng, y, skill, "resnet50",
                      {"rotation_deg": float(a), "tta": "d4_8"})
    for s in range(3):
        d = run_dir("model_family", "convnext_tiny", s, root=root)
        for ev in ("val", "test"):
            _save(d, ev, rng, y, 0.86, "convnext_tiny")
    return root


def test_run_variant_and_labels():
    assert orientation.run_variant("model_family", "resnet50") == ("resnet50", "rotflip")
    assert orientation.run_variant("e1_orientation", "convnext_tiny_none") == ("convnext_tiny", "none")
    assert orientation.run_variant("e1_orientation", "resnet50_d4") == ("resnet50", "d4")
    assert orientation.variant_label("model_family", "resnet50") == "ResNet-50 (rot/flip aug.)"
    assert orientation.variant_label("e1_orientation", "resnet50_none", "d4_8") == "ResNet-50 (no aug.) + TTA-8"


def test_e1_table_and_effects(e1_runs):
    agg = aggregate.aggregate_evals(load_evals(root=e1_runs))
    table = orientation.e1_table(agg)
    res = table[table["model"] == "resnet50"]
    assert set(zip(res.variant, res.tta, strict=True)) == {("none", False), ("none", True), ("rotflip", False),
                                                           ("rotflip", True)}
    assert (table["n_seeds"] == 3).all()
    eff = orientation.e1_effects(table).set_index("model")
    assert eff.loc["resnet50", "aug_effect"] > 0 and eff.loc["resnet50", "tta_effect_none"] > 0
    assert np.isnan(eff.loc["convnext_tiny", "aug_effect"])          # no none run yet
    md = orientation.e1_markdown(table)
    assert "| ResNet-50 |" in md and "no aug. + TTA-8" in md and "| ConvNeXt-T |" in md


def test_tta_sweep_is_tiled_to_full_circle(e1_runs):
    sweep = orientation.e1_sweep(load_evals(root=e1_runs))
    n_angles = sweep.groupby(["run_name", "tta"])["angle"].nunique()
    assert (n_angles == 24).all()
    tta = sweep[(sweep.run_name == "resnet50") & (sweep.tta == "d4_8")].set_index("angle")["acc_mean"]
    assert tta[0.0] == tta[90.0] == tta[270.0] and tta[15.0] == tta[195.0]
    summary = orientation.e1_rotation_summary(sweep).set_index("label")
    none, rotflip = summary.loc["ResNet-50 (no aug.)"], summary.loc["ResNet-50 (rot/flip aug.)"]
    assert none.orientation_sensitivity > rotflip.orientation_sensitivity
    assert none.drop_0_to_worst > 0 and none.worst_angle % 90 != 0
    markdown = orientation.e1_rotation_markdown(summary.reset_index())
    assert "over each run's sampled angles" in markdown
    assert "| 24 |" in markdown


def test_rotation_table_shows_the_number_of_tested_angles(e1_runs):
    """Classical models with morphology features are swept at the four exact angles only (#24)."""
    rng = np.random.default_rng(2)
    y = np.tile(np.arange(NUM_CLASSES), N // NUM_CLASSES)
    for a in (0, 90, 180, 270):
        _save(run_dir("baselines_classical", "xgboost", 0, root=e1_runs), eval_name_for("test", a), rng, y, 0.7,
              "xgboost", {"rotation_deg": float(a)})
    summary = orientation.e1_rotation_summary(orientation.e1_sweep(load_evals(root=e1_runs)))
    lines = orientation.e1_rotation_markdown(summary).splitlines()
    header = next(line for line in lines if line.startswith("| model"))
    col = [c.strip() for c in header.split("|")].index("angles")
    angles = {c[1].strip(): c[col].strip() for c in (line.split("|") for line in lines if line.startswith("| "))}
    assert angles["XGBoost"] == "4"
    assert angles["ResNet-50 (no aug.)"] == angles["ResNet-50 (no aug.) + TTA-8"] == "24"


def test_write_all_adds_e1_outputs_idempotently(e1_runs, tmp_path):
    df = load_evals(root=e1_runs)
    tables, figures = tmp_path / "tables", tmp_path / "figures"
    written, _ = aggregate.write_all(df, tables, figures)
    names = {p.name for p in written}
    assert {"e1_table.csv", "e1_table.md", "e1_rotation.csv", "e1_rotation.md", "accuracy_vs_angle.pdf",
            "accuracy_vs_angle.png"} <= names
    assert "orientation sensitivity" in (tables / "e1_rotation.md").read_text(encoding="utf-8")
    before = {p: p.read_bytes() for p in written}
    aggregate.write_all(df, tables, figures)
    assert all(p.read_bytes() == b for p, b in before.items()), "reruns must be byte-identical"


def test_no_e1_outputs_without_e1_results(tmp_path, monkeypatch):
    monkeypatch.setattr(results_mod, "_git_commit", lambda: "abc1234")
    rng = np.random.default_rng(1)
    y = np.tile(np.arange(NUM_CLASSES), N // NUM_CLASSES)
    for s in range(3):
        for ev in ("val", "test"):
            _save(run_dir("model_family", "resnet50", s, root=tmp_path / "runs"), ev, rng, y, 0.8, "resnet50")
    written, _ = aggregate.write_all(load_evals(root=tmp_path / "runs"), tmp_path / "t", None)
    assert not any(p.name.startswith("e1_") for p in written)
    assert orientation.write_e1(pd.DataFrame(), pd.DataFrame(), tmp_path / "t", None) == []


def test_compare_two_evals_of_one_run(e1_runs, capsys):
    assert validate_results(e1_runs) == []
    out = stats_tests.compare_runs("model_family/resnet50", "model_family/resnet50", eval_name="test_tta8",
                                   eval_name_b="test", n=50, root=e1_runs)
    assert out["n_seeds"] == 3 and out["delta"] != 0
    assert "[test_tta8 vs test, 3 seeds]" in capsys.readouterr().out


def test_angle_pattern_band_ignores_seed_level_offsets():
    """Seeds that differ only by a constant level give a zero band: the band measures the angle pattern."""
    import pandas as pd

    from galaxy.analysis.orientation import _angle_pattern_std

    rows = [{"experiment": "model_family", "run_name": "small_cnn", "tta": None, "split": "test", "seed": s,
             "rotation_deg": a, "accuracy": level + (0.01 if a == 90 else 0.0)}
            for s, level in ((0, 0.83), (1, 0.76)) for a in (0, 90, 180)]
    band = _angle_pattern_std(pd.DataFrame(rows)).set_index("angle")["dacc_std"]
    assert band.tolist() == pytest.approx([0.0, 0.0, 0.0])
