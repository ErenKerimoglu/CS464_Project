"""Run tuned classical models on the nested E3 training fractions."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from galaxy.constants import DATA_FRACTIONS  # noqa: E402


def main() -> int:
    trainer = Path(__file__).with_name("train_classical.py")
    for model in ("xgboost", "svm_rbf"):
        for fraction in DATA_FRACTIONS:
            command = [
                sys.executable,
                str(trainer),
                "--model",
                model,
                "--experiment",
                "e3_data_eff",
                "--fraction",
                str(fraction),
            ]
            print("Running:", " ".join(command), flush=True)
            subprocess.run(command, check=True, cwd=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
