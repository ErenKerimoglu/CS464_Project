"""Platform detection and path setup for the cloud runners (#10). Uses fake /kaggle and /content trees."""
from __future__ import annotations

import os

import numpy as np
import pytest

from galaxy.utils import env


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (*env.ENV_KEYS, "GALAXY_PLATFORM", "GALAXY_DRIVE_DIR", "KAGGLE_KERNEL_RUN_TYPE", "COLAB_RELEASE_TAG"):
        monkeypatch.delenv(key, raising=False)
    yield


def _fake_cache(folder):
    folder.mkdir(parents=True)
    np.save(folder / "images_256.npy", np.zeros((2, 4, 4, 3), np.uint8))
    (folder / "meta.csv").write_text("orig_index\n0\n1\n")


def test_detect_platform(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "KAGGLE_WORKING", tmp_path / "nope")
    monkeypatch.setattr(env.importlib.util, "find_spec", lambda name: None)
    assert env.detect_platform() == "local"
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab_20261120")
    assert env.detect_platform() == "colab"
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert env.detect_platform() == "kaggle"
    monkeypatch.setenv("GALAXY_PLATFORM", "local")
    assert env.detect_platform() == "local"
    monkeypatch.setenv("GALAXY_PLATFORM", "aws")
    with pytest.raises(ValueError):
        env.detect_platform()


def test_find_kaggle_processed(tmp_path):
    assert env.find_kaggle_processed(tmp_path / "missing") is None
    (tmp_path / "other" / "processed").mkdir(parents=True)        # no images file: ignored
    assert env.find_kaggle_processed(tmp_path) is None
    target = tmp_path / "datasets" / "someone" / "galaxy10-decals-processed-v1" / "processed"
    _fake_cache(target)
    assert env.find_kaggle_processed(tmp_path) == target


def test_setup_env_kaggle(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "KAGGLE_WORKING", tmp_path / "working")
    monkeypatch.setattr(env, "KAGGLE_INPUT", tmp_path / "input")
    _fake_cache(tmp_path / "input" / "galaxy10-decals-processed-v1" / "processed")
    out = env.setup_env("kaggle", verbose=False)
    assert out["platform"] == "kaggle"
    assert os.environ["GALAXY_CKPT_DIR"] == str(tmp_path / "working" / "checkpoints") == out["ckpt_dir"]
    assert os.environ["GALAXY_PROCESSED_DIR"] == str(tmp_path / "input" / "galaxy10-decals-processed-v1" /
                                                     "processed")
    assert os.environ["GALAXY_DATA_DIR"] == str(tmp_path / "working" / "data")


def test_existing_env_vars_win(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "KAGGLE_WORKING", tmp_path / "working")
    monkeypatch.setattr(env, "KAGGLE_INPUT", tmp_path / "input")
    monkeypatch.setenv("GALAXY_CKPT_DIR", "/my/ckpts")
    out = env.setup_env("kaggle", verbose=False)
    assert out["ckpt_dir"] == os.environ["GALAXY_CKPT_DIR"] == "/my/ckpts"


def test_setup_env_colab_copies_drive_cache_to_local_disk(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "COLAB_CONTENT", tmp_path / "content")
    drive = tmp_path / "content" / "drive" / "MyDrive" / "galaxy"
    _fake_cache(drive / "processed")
    out = env.setup_env("colab", drive_dir=drive, verbose=False)
    local = tmp_path / "content" / "data" / "processed"
    assert out["processed_dir"] == str(local) and (local / "images_256.npy").exists() and (local / "meta.csv").exists()
    assert out["ckpt_dir"] == str(drive / "checkpoints")
    assert not list(local.glob("*.part"))


def test_setup_env_colab_without_copy_reads_drive(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "COLAB_CONTENT", tmp_path / "content")
    drive = tmp_path / "drive"
    _fake_cache(drive / "processed")
    monkeypatch.setenv("GALAXY_DRIVE_DIR", str(drive))
    out = env.setup_env("colab", copy_data_to_local=False, verbose=False)
    assert out["processed_dir"] == str(drive / "processed")


def test_setup_env_local_sets_nothing(monkeypatch):
    out = env.setup_env("local", verbose=False)
    assert not any(k in os.environ for k in env.ENV_KEYS)
    assert out["ckpt_dir"].endswith("checkpoints")


def test_describe_env_reports_missing_cache(tmp_path):
    text = env.describe_env({"platform": "local", "data_dir": str(tmp_path), "processed_dir": str(tmp_path),
                             "ckpt_dir": str(tmp_path)})
    assert "MISSING" in text and "platform       local" in text


def test_run_commands_streams_and_stops_on_failure(tmp_path, capsys, monkeypatch):
    import subprocess

    monkeypatch.setenv("GALAXY_TEST_VAR", "inherited")
    env.run_commands(["echo hello", "echo $GALAXY_TEST_VAR"], cwd=tmp_path)
    out = capsys.readouterr().out
    assert "hello" in out and "inherited" in out
    with pytest.raises(subprocess.CalledProcessError):
        env.run_commands(["exit 3", "echo never"], cwd=tmp_path)
    assert "never" not in capsys.readouterr().out


def _git(repo, *args):
    import subprocess

    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                   check=True, capture_output=True)


def _write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def committed_repo(tmp_path):
    """A git repo whose history already holds results, a tuning study and a tuned config (like a fresh clone)."""
    repo = tmp_path / "repo"
    _write(repo / ".gitignore", "*.pt\ncheckpoints/\n")
    _write(repo / "results/runs/prelim/resnet50/seed0/eval_test.json", "{}")
    _write(repo / "results/optuna/resnet50.db", "study-v1")
    _write(repo / "configs/experiments/model_family/resnet50.yaml", "lr: 1e-4")
    _write(repo / "results/runs/.gitkeep", "")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_export_ignores_files_that_came_with_the_clone(committed_repo, tmp_path):
    """Regression (#48 review): the notebooks take SESSION_START before cloning, so mtimes cannot tell new from old."""
    import time

    files = env.export_results(committed_repo, tmp_path / "export", newer_than=time.time() - 3600)
    assert files == []
    assert not (tmp_path / "export.zip").exists()
    assert env.results_instructions(files, "x.zip", "abc").startswith("No new result files")


def test_export_copies_only_what_the_session_produced(committed_repo, tmp_path):
    import zipfile

    repo = committed_repo
    for name in ("eval_test.json", "preds_test.npz", "train_log.csv"):
        _write(repo / "results/runs/e3_data_eff/small_cnn_f010/seed1" / name)
    _write(repo / "results/runs/e3_data_eff/small_cnn_f010/seed1/best.pt")        # ignored: never exported
    _write(repo / "results/tables/rotation_sweep_summary.csv")                     # new table
    _write(repo / "results/optuna/resnet50.db", "study-v2")                        # resumed study (modified)
    (repo / "configs/experiments/model_family/resnet50.yaml").unlink()             # deleted: nothing to export

    dest = tmp_path / "export"
    files = [f.as_posix() for f in env.export_results(repo, dest)]
    assert files == ["results/optuna/resnet50.db",
                     "results/runs/e3_data_eff/small_cnn_f010/seed1/eval_test.json",
                     "results/runs/e3_data_eff/small_cnn_f010/seed1/preds_test.npz",
                     "results/runs/e3_data_eff/small_cnn_f010/seed1/train_log.csv",
                     "results/tables/rotation_sweep_summary.csv"]
    assert (dest / "results/optuna/resnet50.db").read_text() == "study-v2"
    assert not (dest / "results/runs/prelim").exists()                            # committed, untouched
    with zipfile.ZipFile(tmp_path / "export.zip") as z:
        assert "results/runs/e3_data_eff/small_cnn_f010/seed1/best.pt" not in z.namelist()

    text = env.results_instructions(files, tmp_path / "export.zip", "abc1234")
    assert "git checkout -b results/e3_data_eff" in text
    assert "git add results/optuna results/runs/e3_data_eff results/tables" in text
    assert "run folder   results/runs/e3_data_eff/small_cnn_f010/seed1" in text
    # new runs → regenerate the tables before committing, as CONTRIBUTING says (#16)
    lines = text.splitlines()
    regen = next(i for i, ln in enumerate(lines) if "python scripts/aggregate_results.py" in ln)
    assert "git add results/optuna" in lines[regen - 1]
    assert lines[regen + 1].strip() == "git add results/tables results/figures"
    assert "git commit" in lines[regen + 2]


def test_instructions_for_a_tuning_only_session(committed_repo, tmp_path):
    """Regression (#48 review): a tune.py-only session used to print 'No new result files were written'."""
    repo = committed_repo
    _write(repo / "results/optuna/vit_small.db")
    _write(repo / "results/optuna/vit_small.json")
    _write(repo / "results/figures/tuning/vit_small_history.png")
    _write(repo / "configs/experiments/model_family/vit_small.yaml")
    files = env.export_results(repo, tmp_path / "export")
    text = env.results_instructions(files, tmp_path / "export.zip", "abc1234")
    assert len(files) == 4 and "No new result files" not in text
    assert "git checkout -b results/tuning-<model>" in text
    assert "git add configs/experiments results/figures/tuning results/optuna" in text
    assert "aggregate_results.py" not in text          # no runs → the tables are unchanged


def test_export_falls_back_to_mtime_outside_git(tmp_path):
    import time

    repo = tmp_path / "plain"
    old = _write(repo / "results/runs/a/b/seed0/eval_test.json")
    os.utime(old, (0, 0))
    _write(repo / "results/runs/a/c/seed0/eval_test.json")
    files = env.export_results(repo, tmp_path / "export", newer_than=time.time() - 60)
    assert [f.as_posix() for f in files] == ["results/runs/a/c/seed0/eval_test.json"]
    with pytest.raises(ValueError, match="not a git checkout"):
        env.export_results(repo, tmp_path / "export2")
