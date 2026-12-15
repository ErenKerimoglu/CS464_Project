"""Audit the public Galaxy10 SDSS release and identify comparable label rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from galaxy.constants import RAW_DIR
from galaxy.data.download import download_file, verify_file

SDSS_URL = "https://zenodo.org/records/10844811/files/Galaxy10.h5"
SDSS_MD5 = "3c427aa4d6d985820c7ff1a1608441d8"
SDSS_SIZE = 210_234_548
# SDSS ID to DECaLS ID. Rounded edge-on bulges are a subset of DECaLS class 9.
SDSS_TO_DECALS = {1: 2, 2: 3, 3: 4, 4: 9, 6: 8}


def verify_sdss(path: Path) -> None:
    if not verify_file(path, size=SDSS_SIZE, md5=SDSS_MD5):
        raise ValueError(f"Unexpected SDSS file size or checksum: {path}")


def download_sdss(path: Path = RAW_DIR / "Galaxy10_SDSS.h5") -> Path:
    if not path.exists():
        download_file(SDSS_URL, path, expected_size=SDSS_SIZE)
    verify_sdss(path)
    return path


def audit_sdss(path: Path) -> dict:
    """Inspect label counts and HDF5 fields without loading image pixels."""
    with h5py.File(path, "r") as data:
        labels = np.asarray(data["ans"])
        shape = tuple(data["images"].shape)
        if shape != (len(labels), 69, 69, 3):
            raise ValueError(f"Unexpected SDSS image shape: {shape}")
        if labels.ndim != 1 or labels.dtype.kind not in "ui" or np.any((labels < 0) | (labels > 9)):
            raise ValueError("SDSS labels must be a vector of integer class IDs in [0, 9]")
        counts = np.bincount(labels.astype(np.int64, copy=False), minlength=10)
        return {
            "hdf5_fields": sorted(data.keys()),
            "image_shape": shape,
            "counts_by_sdss_class": counts.tolist(),
            "mapped_rows_before_overlap_filter": int(counts[list(SDSS_TO_DECALS)].sum()),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, default=RAW_DIR / "Galaxy10_SDSS.h5")
    args = parser.parse_args()
    print(json.dumps(audit_sdss(download_sdss(args.h5)), indent=2))


if __name__ == "__main__":
    main()
