"""scripts/e2_transfer_report.py (#21): table assembly from aggregated results, tolerant of missing arms."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("e2_script", ROOT / "scripts" / "e2_transfer_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _agg(rows):
    return pd.DataFrame([{"eval_name": "test", "n_seeds": 3, "accuracy_mean": a, "accuracy_std": 0.01,
                          "macro_f1_mean": f, "macro_f1_std": 0.02, "train_time_s": 600.0, "n_params": 2.0e7,
                          "experiment": e, "run_name": r} for e, r, a, f in rows])


def test_build_table_picks_the_three_arms_and_skips_missing_ones():
    m = _script()
    agg = _agg([("e2_transfer", "resnet50_scratch", 0.8, 0.7), ("e2_transfer", "resnet50_linear", 0.5, 0.4),
                ("model_family", "resnet50", 0.9, 0.85), ("model_family", "convnext_tiny", 0.9, 0.9),
                ("e2_transfer", "vit_small_linear", 0.6, 0.5)])
    t = m.build_table(agg)
    assert list(zip(t["model"], t["mode"], strict=True)) == [("resnet50", "scratch"), ("resnet50", "linear"),
                                                            ("resnet50", "full"), ("vit_small", "linear")]
    assert t["train_min"].eq(10.0).all()
    md = m.to_markdown(t)
    assert "ResNet-50 | full fine-tuning" in md and "ConvNeXt" not in md


def test_plot_writes_png_and_pdf(tmp_path):
    m = _script()
    agg = _agg([("e2_transfer", "resnet50_scratch", 0.8, 0.7), ("model_family", "resnet50", 0.9, 0.85)])
    paths = m.plot(m.build_table(agg), tmp_path / "fig")
    assert {p.suffix for p in paths} == {".png", ".pdf"} and all(p.stat().st_size > 1000 for p in paths)
