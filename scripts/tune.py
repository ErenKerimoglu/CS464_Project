"""Optuna hyperparameter search for a deep model (issue #15): val macro-F1, MedianPruner, resumable sqlite storage.

    python scripts/tune.py --config configs/models/resnet50.yaml --n-trials 15 --epochs 8 --study-name resnet50
    python scripts/tune.py --config configs/models/convnext_tiny.yaml --n-trials 15 --epochs 8 --fraction 0.5 \\
        --study-name convnext_tiny --set data.in_memory=true

Trial 0 is the config's default recipe. Re-running the same command resumes the study (``--n-trials`` is the total
number of finished trials wanted). Writes:

    results/optuna/<study>.db                 the study (commit it, it is small)
    results/optuna/<study>.json, _trials.csv  best vs default value, parameters, one row per trial
    results/figures/tuning/<study>_{history,importance}.png
    configs/experiments/model_family/<model>.yaml   base config + best parameters (the tuned config for #19)

Only the validation split is used. The test set is never loaded.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from galaxy.constants import CONFIGS_DIR
from galaxy.training import tuning
from galaxy.utils.config import load_config


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="model config, e.g. configs/models/resnet50.yaml")
    p.add_argument("--n-trials", type=int, default=15, help="total finished trials wanted (resumes a study)")
    p.add_argument("--epochs", type=int, default=8, help="short tuning schedule (train.max_epochs)")
    p.add_argument("--fraction", type=float, default=None, help="train-set fraction for tuning (data.fraction)")
    p.add_argument("--study-name", default=None, help="default: the model name")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="config overrides, e.g. data.in_memory=true")
    p.add_argument("--timeout", type=float, default=None, help="stop starting new trials after this many seconds")
    p.add_argument("--device", default="auto")
    p.add_argument("--storage-dir", type=Path, default=tuning.OPTUNA_DIR)
    p.add_argument("--out-config", type=Path, default=None,
                   help="tuned config path (default configs/experiments/model_family/<model>.yaml)")
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args(argv)


def main(argv=None, datasets: dict | None = None, preprocess=None) -> dict:
    args = parse_args(argv)
    overrides = [f"train.max_epochs={args.epochs}", *args.set]
    if args.fraction is not None:
        overrides.append(f"data.fraction={args.fraction}")
    cfg = load_config(args.config, overrides)
    model_name = cfg["model"]["name"]
    study_name = args.study_name or model_name
    fraction = float(cfg.get("data", {}).get("fraction", 1.0))

    study = tuning.tune(cfg, study_name, args.n_trials, seed=args.seed, device=args.device,
                        storage_dir=args.storage_dir, datasets=datasets, timeout=args.timeout, preprocess=preprocess)
    summary = tuning.write_summary(study, args.storage_dir, args.epochs, fraction, args.seed, model_name)

    best = study.best_trial
    out_config = args.out_config or tuning.MODEL_FAMILY_DIR / f"{model_name}.yaml"
    tuning.write_tuned_config(args.config, model_name, best.params, out_config, study_name, best.value,
                              summary["default_value"], args.epochs, fraction)
    figures = [] if args.no_figures else tuning.save_figures(study)

    default = summary["default_value"]
    print(f"\nStudy {study_name}: {summary['n_complete']} complete, {summary['n_pruned']} pruned trials")
    print(f"  best val macro-F1 {best.value:.4f} (trial {best.number})  vs  default recipe "
          f"{'n/a' if default is None else f'{default:.4f}'}")
    print("  best params:", {k: round(v, 6) if isinstance(v, float) else v for k, v in best.params.items()})
    print(f"  tuned config -> {out_config}")
    for f in figures:
        print(f"  figure -> {f}")
    try:
        rel = lambda p: Path(p).resolve().relative_to(CONFIGS_DIR.parent.resolve()).as_posix()  # noqa: E731
        print("\nCommit these (branch results/tuning-<model>):\n  git add "
              f"{rel(args.storage_dir)}/{study_name}* {rel(out_config)} results/figures/tuning/{study_name}_*")
    except ValueError:
        pass
    return summary


if __name__ == "__main__":
    main()
