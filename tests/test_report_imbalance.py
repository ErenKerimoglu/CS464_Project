"""Regression coverage for E4 export and paired comparisons."""
import json
import shutil
import subprocess
import sys

import pandas as pd

from galaxy.constants import REPO_ROOT, RUNS_DIR


def test_report_imbalance_exports_without_overwriting_aggregate(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    tables = tmp_path / "tables"
    figures = tmp_path / "figures"
    tables.mkdir()
    aggregate = tables / "e4_imbalance.csv"
    aggregate.write_text("aggregate\n", encoding="utf-8")

    baseline = "model_family/resnet50"
    variants = ("resnet50_wce", "resnet50_focal", "resnet50_oversample")
    for run in (baseline, *(f"e4_imbalance/{name}" for name in variants)):
        experiment, name = run.split("/")
        for seed in (0, 1, 2):
            source = RUNS_DIR / baseline / f"seed{seed}"
            target = root / run / f"seed{seed}"
            target.mkdir(parents=True)
            for split in ("val", "test"):
                filename = f"eval_{split}.json"
                record = json.loads((source / filename).read_text(encoding="utf-8"))
                record.update(experiment=experiment, run_name=name)
                (target / filename).write_text(json.dumps(record), encoding="utf-8")
            shutil.copyfile(source / "preds_test.npz", target / "preds_test.npz")

    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    subprocess.run([
        sys.executable, str(REPO_ROOT / "scripts/report_imbalance.py"),
        "--root", str(root), "--tables-dir", str(tables), "--figures-dir", str(figures),
    ], check=True)

    table = pd.read_csv(tables / "e4_imbalance_summary.csv")
    assert aggregate.read_text(encoding="utf-8") == "aggregate\n"
    assert len(table) == 4
    assert (table.loc[1:, ["delta_macro_f1", "ci_low", "ci_high"]] == 0).all().all()
    assert (figures / "e4" / "per_class_recall.png").is_file()
    assert (figures / "e4" / "per_class_recall.pdf").is_file()
