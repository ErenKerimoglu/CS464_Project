"""Tests for feature-cache timeout handling."""
from __future__ import annotations

import time

import numpy as np

from galaxy.features import cache


def test_extract_all_loads_images_in_bounded_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "FEATURES_DIR", tmp_path)
    loaded = []

    def load_chunk(indices):
        loaded.append(len(indices))
        return np.zeros((len(indices), 2, 2), dtype=np.uint8)

    monkeypatch.setattr(cache, "load_raw_images", load_chunk)
    monkeypatch.setattr(cache.pd.DataFrame, "to_parquet", lambda *_args, **_kwargs: None)

    result = cache.extract_all(
        "chunk_probe",
        lambda image: {"value": float(image.sum())},
        indices=np.arange(129),
        n_jobs=1,
    )

    assert loaded == [128, 1]
    assert result["orig_index"].tolist() == list(range(129))


def test_extract_all_timeout_uses_failure_row(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "FEATURES_DIR", tmp_path)
    written = []

    def record_parquet_write(_frame, path, index=False):
        written.append((path, index))

    monkeypatch.setattr(cache.pd.DataFrame, "to_parquet", record_parquet_write)
    monkeypatch.setattr(
        cache,
        "load_raw_images",
        lambda indices: np.zeros((len(indices), 2, 2), dtype=np.uint8),
    )

    def slow_feature(_image):
        time.sleep(4)
        return {"value": 1.0, "morph_failed": 0.0}

    result = cache.extract_all(
        "timeout_probe",
        slow_feature,
        indices=np.array([42]),
        n_jobs=2,
        timeout_seconds=2,
        timeout_result={"value": np.nan, "morph_failed": 1.0},
    )
    assert result.loc[0, "orig_index"] == 42
    assert result.loc[0, "morph_failed"] == 1
    assert np.isnan(result.loc[0, "value"])
    assert written == [(tmp_path / "timeout_probe_v1.parquet", False)]
