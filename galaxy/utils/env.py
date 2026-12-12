"""Where am I running, and where do data and checkpoints live? Issue #10 (owner: Ege).

The runner notebooks call :func:`setup_env` once, **before** launching ``scripts/*.py`` as subprocesses. It sets the
``GALAXY_*`` environment variables that :mod:`galaxy.constants` reads at import time, so every script started from
the notebook uses the right folders. Variables that are already set are never overwritten (env vars override).

=========  ===========================================  ============================================================
platform   images (``GALAXY_PROCESSED_DIR``)             checkpoints (``GALAXY_CKPT_DIR``)
=========  ===========================================  ============================================================
kaggle     attached dataset ``/kaggle/input/**/processed``  ``/kaggle/working/checkpoints`` (saved with the output)
colab      Drive copy → copied to local ``/content/data``   ``<drive_dir>/checkpoints`` (survives the session)
local      ``data/processed`` (``prepare_data.py``)          ``checkpoints/`` in the repo
=========  ===========================================  ============================================================

``<drive_dir>`` defaults to ``/content/drive/MyDrive/CS464_galaxy`` (override: ``GALAXY_DRIVE_DIR``).
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path
from typing import Literal

Platform = Literal["kaggle", "colab", "local"]

KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_INPUT = Path("/kaggle/input")
COLAB_CONTENT = Path("/content")
DEFAULT_DRIVE_DIR = COLAB_CONTENT / "drive" / "MyDrive" / "CS464_galaxy"
IMAGES_FILE = "images_256.npy"
ENV_KEYS = ("GALAXY_DATA_DIR", "GALAXY_PROCESSED_DIR", "GALAXY_CKPT_DIR")


def detect_platform() -> Platform:
    """``kaggle`` / ``colab`` / ``local`` (``GALAXY_PLATFORM`` forces a value)."""
    forced = os.environ.get("GALAXY_PLATFORM")
    if forced:
        if forced not in ("kaggle", "colab", "local"):
            raise ValueError(f"GALAXY_PLATFORM must be kaggle, colab or local, got {forced!r}")
        return forced  # type: ignore[return-value]
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or KAGGLE_WORKING.is_dir():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or importlib.util.find_spec("google.colab") is not None:
        return "colab"
    return "local"


def find_kaggle_processed(input_dir: Path | None = None) -> Path | None:
    """``processed/`` folder of an attached dataset that contains ``images_256.npy`` (any nesting depth ≤ 4)."""
    input_dir = Path(input_dir or KAGGLE_INPUT)
    if not input_dir.is_dir():
        return None
    for pattern in ("*/processed", "*/*/processed", "*/*/*/processed", "*/*/*/*/processed"):
        hits = sorted(p for p in input_dir.glob(pattern) if (p / IMAGES_FILE).exists())
        if hits:
            return hits[0]
    return None


def _copy_if_missing(src_dir: Path, dst_dir: Path, verbose: bool) -> None:
    """Copy ``images_256.npy`` + ``meta.csv`` from Drive to local disk (memmap reads over Drive are very slow)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in (IMAGES_FILE, "meta.csv"):
        src, dst = src_dir / name, dst_dir / name
        if src.exists() and (not dst.exists() or dst.stat().st_size != src.stat().st_size):
            if verbose:
                print(f"copying {src} → {dst} ({src.stat().st_size / 1e9:.1f} GB) ...", flush=True)
            tmp = dst.with_name(dst.name + ".part")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)


def platform_paths(platform: Platform, drive_dir: Path | None = None, copy_data_to_local: bool = True,
                   verbose: bool = True) -> dict[str, str]:
    """The ``GALAXY_*`` values for ``platform`` (empty for ``local``: the defaults in ``galaxy.constants`` apply)."""
    if platform == "kaggle":
        paths = {"GALAXY_DATA_DIR": str(KAGGLE_WORKING / "data"),
                 "GALAXY_CKPT_DIR": str(KAGGLE_WORKING / "checkpoints")}
        processed = find_kaggle_processed()
        if processed is not None:
            paths["GALAXY_PROCESSED_DIR"] = str(processed)
        return paths
    if platform == "colab":
        drive = Path(drive_dir or os.environ.get("GALAXY_DRIVE_DIR") or DEFAULT_DRIVE_DIR)
        local_data = COLAB_CONTENT / "data"
        paths = {"GALAXY_DATA_DIR": str(local_data), "GALAXY_CKPT_DIR": str(drive / "checkpoints")}
        local_processed, drive_processed = local_data / "processed", drive / "processed"
        if (local_processed / IMAGES_FILE).exists() and not (drive_processed / IMAGES_FILE).exists():
            paths["GALAXY_PROCESSED_DIR"] = str(local_processed)        # e.g. downloaded with the Kaggle API
        elif (drive_processed / IMAGES_FILE).exists():
            if copy_data_to_local:
                _copy_if_missing(drive_processed, local_processed, verbose)
                paths["GALAXY_PROCESSED_DIR"] = str(local_processed)
            else:
                paths["GALAXY_PROCESSED_DIR"] = str(drive_processed)
        return paths
    return {}


def setup_env(platform: Platform | None = None, drive_dir: str | Path | None = None,
              copy_data_to_local: bool = True, verbose: bool = True) -> dict[str, str]:
    """Detect the platform and export ``GALAXY_DATA_DIR`` / ``GALAXY_PROCESSED_DIR`` / ``GALAXY_CKPT_DIR``.

    Already-set variables win. Returns ``{"platform", "data_dir", "processed_dir", "ckpt_dir"}`` as they will be seen
    by scripts started **after** this call (subprocesses). Modules already imported in the calling process keep the
    values they read at import time.
    """
    platform = platform or detect_platform()
    for key, value in platform_paths(platform, Path(drive_dir) if drive_dir else None, copy_data_to_local,
                                     verbose).items():
        os.environ.setdefault(key, value)
    repo_root = Path(__file__).resolve().parents[2]
    data_dir = Path(os.environ.get("GALAXY_DATA_DIR", repo_root / "data"))
    resolved = {
        "platform": platform,
        "data_dir": str(data_dir),
        "processed_dir": os.environ.get("GALAXY_PROCESSED_DIR", str(data_dir / "processed")),
        "ckpt_dir": os.environ.get("GALAXY_CKPT_DIR", str(repo_root / "checkpoints")),
    }
    if verbose:
        print(describe_env(resolved))
    return resolved


def describe_env(resolved: dict[str, str]) -> str:
    """Human-readable summary: platform, GPU, paths, and whether the image cache was found."""
    lines = [f"platform       {resolved['platform']}"]
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)"
        lines.append(f"torch          {torch.__version__} · GPU: {gpu}")
    except ImportError:
        lines.append("torch          not installed")
    images = Path(resolved["processed_dir"]) / IMAGES_FILE
    found = f"found ({images.stat().st_size / 1e9:.1f} GB)" if images.exists() else "MISSING"
    lines += [f"data_dir       {resolved['data_dir']}",
              f"processed_dir  {resolved['processed_dir']}  [{IMAGES_FILE}: {found}]",
              f"ckpt_dir       {resolved['ckpt_dir']}"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- runner helpers (notebooks)
def run_commands(cmds: list[str] | str, cwd: str | Path) -> None:
    """Run shell commands one after another from ``cwd``, streaming their output into the notebook.

    Stops at the first failing command (``subprocess.CalledProcessError``). Child processes inherit the ``GALAXY_*``
    variables exported by :func:`setup_env`.
    """
    import subprocess
    import sys

    for cmd in [cmds] if isinstance(cmds, str) else cmds:
        print(f"\n$ {cmd}", flush=True)
        proc = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        if proc.wait() != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)


# Folders whose new or changed files a runner session should hand back (results + tuned configs).
EXPORT_PATHS = ("results/runs", "results/tables", "results/figures", "results/optuna", "configs/experiments")
_EXPORT_SKIP = (".gitkeep", "README.md")


def _git_new_or_modified(repo_dir: Path, paths=EXPORT_PATHS) -> list[Path] | None:
    """Untracked or modified files under ``paths`` (repo-relative, sorted), per ``git status``; ``None`` if
    ``repo_dir`` is not a git checkout. Ignored files (checkpoints, ``*.pt``) are never listed."""
    import subprocess

    try:
        out = subprocess.run(["git", "-C", str(repo_dir), "status", "--porcelain=v1", "-z", "--untracked-files=all",
                              "--", *paths], capture_output=True, check=True).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        return None
    files, entries = set(), out.split("\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        if "R" in status or "C" in status:  # rename/copy: the next entry is the old path
            i += 1
        if "D" in status:                   # deleted: nothing to export
            continue
        files.add(Path(path))
    return sorted(files)


def _mtime_new_files(repo_dir: Path, newer_than: float, paths=EXPORT_PATHS) -> list[Path]:
    """Fallback without git: files under ``paths`` modified after ``newer_than``."""
    files = []
    for sub in paths:
        folder = repo_dir / sub
        files += [f.relative_to(repo_dir) for f in folder.rglob("*")
                  if f.is_file() and f.stat().st_mtime >= newer_than] if folder.is_dir() else []
    return sorted(files)


def export_results(repo_dir: str | Path, dest: str | Path, newer_than: float | None = None,
                   zip_it: bool = True) -> list[Path]:
    """Copy the result files **this session produced** to ``<dest>/<same relative path>`` and zip ``dest``.

    "Produced" means untracked or modified according to ``git status`` under :data:`EXPORT_PATHS`: run folders,
    tables, figures, Optuna studies and tuned configs. Files that only came with the clone are never exported, so
    unzipping the archive into a local clone cannot overwrite newer committed work with an old copy. ``newer_than``
    (a ``time.time()``) is only used when ``repo_dir`` is not a git checkout.

    Returns the exported files, relative to ``repo_dir``.
    """
    repo_dir, dest = Path(repo_dir), Path(dest)
    files = _git_new_or_modified(repo_dir)
    if files is None:
        if newer_than is None:
            raise ValueError(f"{repo_dir} is not a git checkout; pass newer_than to select files by time")
        files = _mtime_new_files(repo_dir, newer_than)
    files = [f for f in files if f.name not in _EXPORT_SKIP and (repo_dir / f).is_file()]
    for rel in files:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_dir / rel, dest / rel)
    if zip_it and files:
        shutil.make_archive(str(dest), "zip", root_dir=dest)
    return files


def _git_add_targets(files: list[Path]) -> tuple[list[str], list[str]]:
    """``(git add targets, experiment names)``: one target per experiment / output folder."""
    targets, experiments = [], []
    for f in files:
        parts = f.parts
        if parts[:2] == ("results", "runs") and len(parts) > 3:
            target = "/".join(parts[:3])
            experiments.append(parts[2])
        elif parts[:2] == ("results", "figures") and len(parts) > 3:
            target = "/".join(parts[:3])
        else:
            target = "/".join(parts[:2])
        targets.append(target)
    return sorted(dict.fromkeys(targets)), sorted(dict.fromkeys(experiments))


def results_instructions(files: list[Path], archive: str | Path, commit: str) -> str:
    """The git steps for committing the files :func:`export_results` returned (CONTRIBUTING → Results workflow)."""
    if not files:
        return "No new result files were written in this session."
    files = [Path(f) for f in files]
    run_dirs = sorted({Path(*f.parts[2:5]) for f in files if f.parts[:2] == ("results", "runs") and len(f.parts) > 5})
    targets, experiments = _git_add_targets(files)
    tuning = any(f.parts[:2] in (("results", "optuna"), ("configs", "experiments")) for f in files)
    if len(experiments) == 1:
        branch = f"results/{experiments[0]}"
    elif not experiments and tuning:
        branch = "results/tuning-<model>"
    else:
        branch = "results/<experiment>"
    lines = [f"Exported {len(files)} file(s) (code commit {commit}):"]
    lines += [f"  run folder   results/runs/{p.as_posix()}" for p in run_dirs]
    lines += [f"  other        {t}" for t in targets if not t.startswith("results/runs/")]
    lines += [
        "",
        f"1. Download {archive} (Kaggle: Output tab of the saved version · Colab: it is on your Drive).",
        "2. In your local clone:",
        "     git checkout main && git pull",
        f"     git checkout -b {branch}",
        f"     unzip -o {Path(archive).name} -d .      # only files this session produced",
        "     git add " + " ".join(targets),
    ]
    if run_dirs:    # new runs change the generated tables; CI fails if they were not regenerated (#16)
        lines += [
            "     python scripts/aggregate_results.py      # regenerate results/tables (CI checks they are current)",
            "     git add results/tables results/figures",
        ]
    lines += [
        '     git commit -m "Add <experiment> results (#<issue>)"',
        f"     git push -u origin {branch}",
        "3. Open a PR, and update the run's row in docs/RUNS.md (status, checkpoint location, commit).",
    ]
    return "\n".join(lines)
