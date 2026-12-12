"""scripts/plot_model_family_curves.py (#19): loading, aggregation over seeds of different length, and the figure."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[1]


def _script():
    path = REPO_ROOT / "scripts" / "plot_model_family_curves.py"
    spec = importlib.util.spec_from_file_location("curves_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_log(root: Path, model: str, seed: int, f1s: list[float]) -> None:
    d = root / "model_family" / model / f"seed{seed}"
    d.mkdir(parents=True)
    rows = ["epoch,train_loss,val_loss,val_acc,val_macro_f1,lr,time"]
    rows += [f"{i},1.0,1.0,0.5,{v},1e-4,1.0" for i, v in enumerate(f1s)]
    (d / "train_log.csv").write_text("\n".join(rows) + "\n")


@pytest.fixture()
def runs(tmp_path):
    _write_log(tmp_path, "resnet50", 0, [0.2, 0.4, 0.6])
    _write_log(tmp_path, "resnet50", 1, [0.4, 0.6])           # stopped early: 2 epochs only
    _write_log(tmp_path, "vit_small", 0, [0.1, 0.3, 0.5, 0.7])
    return tmp_path


def test_load_and_mean_std_handle_runs_of_different_length(runs):
    m = _script()
    curves = m.load_curves(runs, "model_family")
    assert set(curves) == {"resnet50", "vit_small"}          # models without logs are skipped
    assert curves["resnet50"].shape == (3, 2)
    s = m.mean_std(curves["resnet50"])
    assert s["n"].tolist() == [2, 2, 1]
    assert s["mean"].tolist() == pytest.approx([0.3, 0.5, 0.6])
    assert s["std"].tolist() == pytest.approx([0.1414213562, 0.1414213562, 0.0])  # no NaN where a single seed is left


def test_summary_uses_each_seeds_best_epoch(runs):
    m = _script()
    summ = m.summarize(m.load_curves(runs, "model_family")).set_index("model")
    assert summ.loc["resnet50", "n_seeds"] == 2
    assert summ.loc["resnet50", "max_epochs_run"] == 3
    assert summ.loc["resnet50", "best_val_macro_f1_mean"] == pytest.approx(0.6)  # best of seed0 0.6, seed1 0.6
    assert summ.loc["vit_small", "best_val_macro_f1_mean"] == pytest.approx(0.7)


def test_main_writes_png_and_pdf_and_fails_without_logs(runs, tmp_path, capsys):
    m = _script()
    out = tmp_path / "fig" / "curves"
    assert m.main(["--runs-root", str(runs), "--out", str(out)]) == 0
    assert out.with_suffix(".png").stat().st_size > 1000 and out.with_suffix(".pdf").exists()
    assert "resnet50" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        m.main(["--runs-root", str(tmp_path / "empty"), "--out", str(out)])
