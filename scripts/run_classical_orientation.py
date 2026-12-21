"""Extract rotated classical features and evaluate the tuned models on the test split."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from extract_features import _cache_name  # noqa: E402
from train_classical import (  # noqa: E402
    _fit_estimator,
    _load_best_params,
    _make_estimator,
)

from galaxy.constants import FEATURES_DIR, SEEDS  # noqa: E402
from galaxy.evaluation.metrics import compute_metrics  # noqa: E402
from galaxy.evaluation.results import load_preds, run_dir, save_eval  # noqa: E402
from galaxy.evaluation.rotation import parse_angles  # noqa: E402
from galaxy.features.pipeline import (  # noqa: E402
    FEATURE_SET_NAMES,
    build_preprocessor,
    feature_columns_by_group,
    load_feature_matrix,
)

VARIANTS = (
    ("logreg", FEATURE_SET_NAMES, (0,)),
    ("svm_rbf", FEATURE_SET_NAMES, (0,)),
    ("xgboost", FEATURE_SET_NAMES, SEEDS),
    ("xgboost", ("hog",), SEEDS),
    ("xgboost", ("morph",), SEEDS),
)
MORPHOLOGY_ROTATION_STEP = 45


def _cache_suffix(angle: float) -> str:
    """Rotated test caches include the split in their names; angle zero uses the clean caches."""
    angle = float(angle) % 360
    return "" if angle == 0 else f"test_rot{int(angle):03d}"


def _extract_features(angles: list[float], n_jobs: int) -> None:
    extractor = Path(__file__).with_name("extract_features.py")
    for angle in angles:
        if angle == 0:
            continue
        common = [
            sys.executable,
            str(extractor),
            "--split",
            "test",
            "--rotate",
            str(angle),
            "--n-jobs",
            str(n_jobs),
        ]
        image_features = [
            feature
            for feature in ("hog", "color")
            if not (FEATURES_DIR / f"{_cache_name(feature, angle, 'none', 0, 'test')}_v1.parquet").is_file()
        ]
        if image_features:
            subprocess.run([*common, "--features", *image_features], check=True)
        morph_cache = FEATURES_DIR / f"{_cache_name('morph', angle, 'none', 0, 'test')}_v1.parquet"
        if angle % MORPHOLOGY_ROTATION_STEP == 0 and not morph_cache.is_file():
            subprocess.run([*common, "--features", "morph"], check=True)


def _morphology_angles(angles: list[float]) -> list[float]:
    return [angle for angle in angles if angle % MORPHOLOGY_ROTATION_STEP == 0]


def _variant_angles(feature_sets: tuple[str, ...], angles: list[float]) -> list[float]:
    return _morphology_angles(angles) if "morph" in feature_sets else angles


def _prepare_model(model_name: str, feature_sets: tuple[str, ...], seed: int, params: dict):
    X_train, y_train, _ = load_feature_matrix("train", feature_sets=feature_sets)
    X_val, y_val, _ = load_feature_matrix("val", feature_sets=feature_sets)
    preprocessor = build_preprocessor(feature_columns_by_group(X_train.columns))
    X_train = preprocessor.fit_transform(X_train)
    X_val = preprocessor.transform(X_val)
    estimator = _make_estimator(model_name, params, seed, probabilities=True)
    _fit_estimator(estimator, model_name, X_train, y_train, X_val, y_val)

    pca_summary = {"pca_components": None, "pca_explained_variance": None}
    if "hog" in feature_sets:
        pca = preprocessor.named_transformers_["hog"].named_steps["pca"]
        pca_summary = {
            "pca_components": int(pca.n_components_),
            "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        }
    return estimator, preprocessor, pca_summary


def _verify_clean_result(run_directory: Path, probabilities: np.ndarray, y_true: np.ndarray,
                         orig_index: np.ndarray) -> None:
    clean = load_preds(run_directory, "test")
    if not np.array_equal(clean["y_true"], y_true) or not np.array_equal(clean["orig_index"], orig_index):
        raise ValueError(f"Clean result labels/indices do not align with the rotation sweep: {run_directory}")
    if not np.allclose(clean["probs"], probabilities, atol=5e-3, rtol=5e-3):
        raise ValueError(f"0-degree predictions do not match the clean test result: {run_directory}")


def _evaluate_variant(model_name: str, feature_sets: tuple[str, ...], seeds: tuple[int, ...],
                      angles: list[float]) -> None:
    params = _load_best_params(model_name, FEATURE_SET_NAMES)
    if params is None:
        raise FileNotFoundError(f"No tuned parameters found for {model_name} with {FEATURE_SET_NAMES}")
    run_name = model_name if feature_sets == FEATURE_SET_NAMES else f"{model_name}_{'_'.join(feature_sets)}"

    for seed in seeds:
        estimator, preprocessor, pca_summary = _prepare_model(model_name, feature_sets, seed, params)
        config = {
            "model": model_name,
            "features": list(feature_sets),
            "fraction": 1.0,
            "seed": seed,
            "params": params,
            "preprocessing": {"hog_pca_variance": 0.95, **pca_summary},
        }
        run_directory = run_dir("baselines_classical", run_name, seed)
        for angle in angles:
            suffix = _cache_suffix(angle)
            X_test, y_test, orig_index = load_feature_matrix(
                "test", feature_sets=feature_sets, suffix=suffix,
            )
            X_test = preprocessor.transform(X_test)
            probabilities = estimator.predict_proba(X_test)
            if angle == 0:
                _verify_clean_result(run_directory, probabilities, y_test, orig_index)
            eval_name = f"test_rot{int(angle):03d}"
            metrics = compute_metrics(y_test, probabilities)
            save_eval(
                run_directory,
                eval_name,
                metrics,
                probabilities,
                y_test,
                orig_index,
                config,
                extra={"rotation_deg": angle, "features": list(feature_sets), **pca_summary},
            )
            print(
                f"{run_name} seed {seed} angle {angle:g}: "
                f"accuracy={metrics['accuracy']:.4f}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--angles",
        default=None,
        help="Rotation angles, e.g. 0:360:15; defaults to the protocol's 24 angles",
    )
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel feature-extraction workers")
    parser.add_argument("--skip-extraction", action="store_true", help="Use already-cached rotated features")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    angles = parse_angles(args.angles)
    if not angles or any(angle < 0 or angle >= 360 or not float(angle).is_integer() for angle in angles):
        raise ValueError("angles must be non-empty integer degrees in [0, 360)")
    if len(set(angles)) != len(angles):
        raise ValueError("angles must not contain duplicates")
    morph_angles = _morphology_angles(angles)
    if 0 not in morph_angles:
        raise ValueError("the rotation sweep must include 0 degrees for the clean-result check")
    if not args.skip_extraction:
        _extract_features(angles, args.n_jobs)

    for model_name, feature_sets, seeds in VARIANTS:
        variant_angles = _variant_angles(feature_sets, angles)
        _evaluate_variant(model_name, feature_sets, seeds, variant_angles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
