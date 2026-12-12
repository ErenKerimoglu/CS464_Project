"""Aggregate results/runs/**/eval_*.json into mean ± std tables under results/tables/ (issue #16).

    python scripts/aggregate_results.py                       # regenerate every table + comparison figure
    python scripts/aggregate_results.py --check               # validate every result file (CI); writes nothing
    python scripts/aggregate_results.py --compare prelim/resnet50_rotflip prelim/resnet50_none
                                                               # paired bootstrap + McNemar, one line for the report
    python scripts/aggregate_results.py --compare <run> <run> --eval test_tta8 --eval-b test
                                                               # same checkpoints, with vs without TTA-8 (#17)

Tables are generated, never edited by hand: re-run this script after adding results and commit what changes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from galaxy.constants import FIGURES_DIR, RUNS_DIR, TABLES_DIR


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=RUNS_DIR, help="results/runs folder to read")
    p.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    p.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    p.add_argument("--no-figures", action="store_true", help="tables only")
    p.add_argument("--check", action="store_true", help="validate the result files and exit (non-zero on errors)")
    p.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"),
                   help="significance of A vs B: '<experiment>/<run_name>' or a run/seed folder")
    p.add_argument("--eval", default="test", help="eval name for --compare (default: test)")
    p.add_argument("--eval-b", default=None,
                   help="eval name of RUN_B for --compare (default: --eval); e.g. --eval test_tta8 --eval-b test")
    p.add_argument("--metric", default="macro_f1", choices=("macro_f1", "accuracy", "balanced_accuracy"))
    p.add_argument("--n-boot", type=int, default=2000)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.check:
        from galaxy.evaluation.results import validate_results

        n_files = len(list(args.root.glob("**/eval_*.json")))
        errors = validate_results(args.root)
        for e in errors:
            print("ERROR", e)
        print(f"checked {n_files} result file(s): {len(errors)} problem(s)")
        return 1 if errors else 0

    if args.compare:
        from galaxy.analysis.stats_tests import compare_runs

        compare_runs(*args.compare, eval_name=args.eval, metric=args.metric, n=args.n_boot, root=args.root,
                     eval_name_b=args.eval_b)
        return 0

    from galaxy.analysis.aggregate import write_all
    from galaxy.evaluation.results import load_evals

    df = load_evals(root=args.root)
    if df.empty:
        sys.exit(f"no result files under {args.root}")
    written, warnings = write_all(df, args.tables_dir, None if args.no_figures else args.figures_dir)
    for w in warnings:
        print("WARNING", w)
    print(f"{len(df)} result files → {len(written)} files written:")
    for path in written:
        print("  ", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
