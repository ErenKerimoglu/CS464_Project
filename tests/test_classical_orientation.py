from __future__ import annotations

from pathlib import Path
from runpy import run_path

import numpy as np

_root = Path(__file__).resolve().parents[1]
_orientation = run_path(str(_root / "scripts" / "run_classical_orientation.py"))
_extract = run_path(str(_root / "scripts" / "extract_features.py"))


def test_rotation_cache_suffix_uses_clean_cache_at_zero():
    assert _orientation["_cache_suffix"](0) == ""
    assert _orientation["_cache_suffix"](45) == "test_rot045"


def test_morphology_sweep_uses_45_degree_steps():
    angles = list(range(0, 360, 15))
    assert _orientation["_morphology_angles"](angles) == list(range(0, 360, 45))
    assert _orientation["_variant_angles"](("morph",), angles) == list(range(0, 360, 45))
    assert _orientation["_variant_angles"](("hog",), angles) == angles


def test_orientation_variants_use_estimator_family_names():
    variants = _orientation["VARIANTS"]
    assert {model for model, _, _ in variants} == {"logreg", "svm_rbf", "xgboost"}
    assert ("xgboost", ("hog",), (0, 1, 2)) in variants
    assert ("xgboost", ("morph",), (0, 1, 2)) in variants


def test_extraction_reuses_existing_feature_caches(tmp_path, monkeypatch):
    namespace = _orientation["_extract_features"].__globals__
    features_dir = tmp_path
    monkeypatch.setitem(namespace, "FEATURES_DIR", features_dir)
    calls = []
    monkeypatch.setattr(namespace["subprocess"], "run", lambda command, check: calls.append(command))
    cache_name = _extract["_cache_name"]("hog", 15, "none", 0, "test")
    (features_dir / f"{cache_name}_v1.parquet").touch()

    _orientation["_extract_features"]([15], 2)

    assert len(calls) == 1
    assert calls[0][-2:] == ["--features", "color"]


def test_morphology_rotation_uses_full_image_then_center_crop(synthetic_images):
    image = synthetic_images[0]
    transform = _extract["_transform_image"]
    rotate_np = _extract["rotate_np"]

    rotated = transform(image, "morph", 45)

    assert rotated.shape == (180, 180, 3)
    assert np.array_equal(rotated, rotate_np(image, 45))
