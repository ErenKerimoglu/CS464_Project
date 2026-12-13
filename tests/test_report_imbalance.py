"""Regression coverage for E4 export and paired comparisons."""
import json
import shutil
import sys

import pandas as pd

from galaxy.constants import RUNS_DIR
from scripts import report_imbalance


def test_report_imbalance_exports_without_overwriting_aggregate(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    tables = tmp_path / "tables"
    figures = tmp_path / "figures"
    tables.mkdir()
    aggregate = tables / "e4_imbalance.csv"
    aggregate.write_text("aggregate\n", encoding="utf-8")

    for run in report_imbalance.METHODS:
        experiment, name = run.split("/")
        for seed in report_imbalance.SEEDS:
            source = RUNS_DIR / report_imbalance.BASELINE / f"seed{seed}"
            target = root / run / f"seed{seed}"
            target.mkdir(parents=True)
            for split in ("val", "test"):
                filename = f"eval_{split}.json"
                record = json.loads((source / filename).read_text(encoding="utf-8"))
                record.update(experiment=experiment, run_name=name)
                (target / filename).write_text(json.dumps(record), encoding="utf-8")
            shutil.copyfile(source / "preds_test.npz", target / "preds_test.npz")

    monkeypatch.setattr(sys, "argv", [
        "report_imbalance", "--root", str(root), "--tables-dir", str(tables), "--figures-dir", str(figures),
    ])
    report_imbalance.main()

    table = pd.read_csv(tables / "e4_imbalance_summary.csv")
    assert aggregate.read_text(encoding="utf-8") == "aggregate\n"
    assert len(table) == 4
    assert (table.loc[1:, ["delta_macro_f1", "ci_low", "ci_high"]] == 0).all().all()
    assert (figures / "e4" / "per_class_recall.png").is_file()
    assert (figures / "e4" / "per_class_recall.pdf").is_file()
