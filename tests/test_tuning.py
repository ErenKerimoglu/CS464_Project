"""Optuna tuning harness (#15). Tiny SmallCNN on synthetic data, CPU only."""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest
import yaml

optuna = pytest.importorskip("optuna")

from galaxy.constants import REPO_ROOT  # noqa: E402
from galaxy.data.dataset import GalaxyDataset  # noqa: E402
from galaxy.data.transforms import GalaxyPreprocess  # noqa: E402
from galaxy.evaluation.predict import model_from_config  # noqa: E402
from galaxy.training import tuning  # noqa: E402
from galaxy.utils.config import load_config  # noqa: E402

BAND_STATS = {"mean": [0.2, 0.2, 0.2], "std": [0.15, 0.15, 0.15], "crop": 180}


@pytest.fixture
def datasets(synthetic_meta, synthetic_images):
    df = synthetic_meta.copy()
    pos = df.groupby("label").cumcount()
    df["split"] = np.select([pos < 4, pos == 4], ["train", "val"], "test")
    df["frac_rank"] = np.where(df.split == "train", pos / 4, np.nan)
    return {s: GalaxyDataset(s, images=synthetic_images, split_df=df) for s in ("train", "val")}


@pytest.fixture
def cfg_file(tmp_path):
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump({
        "defaults": ["models/small_cnn.yaml"],
        "model": {"input_size": 32}, "preprocess": {"out_size": 32, "policy": "none"},
        "data": {"num_workers": 0, "batch_size": 8},
        "train": {"lr": 1e-3, "weight_decay": 0.05, "early_stopping_patience": None},
    }))
    return path


def _script():
    spec = importlib.util.spec_from_file_location("tune_script", REPO_ROOT / "scripts" / "tune.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(cfg_file, tmp_path, datasets, n_trials, extra=()):
    argv = ["--config", str(cfg_file), "--n-trials", str(n_trials), "--epochs", "2", "--study-name", "tiny",
            "--device", "cpu", "--storage-dir", str(tmp_path / "optuna"),
            "--out-config", str(tmp_path / "tuned.yaml"), "--no-figures", *extra]
    pre = GalaxyPreprocess.from_config(load_config(cfg_file), band_stats=BAND_STATS)
    return _script().main(argv, datasets=datasets, preprocess=pre)


# ----------------------------------------------------------------------------- search space
def test_default_space_pretrained_vs_scratch_and_drop_path():
    scratch = tuning.default_space({"model": {"name": "small_cnn", "pretrained": False}})
    assert (scratch["train.lr"]["low"], scratch["train.lr"]["high"]) == (1e-4, 3e-3)
    assert "model.drop_path" not in scratch
    pre = tuning.default_space({"model": {"name": "resnet50", "pretrained": True}})
    assert (pre["train.lr"]["low"], pre["train.lr"]["high"]) == (1e-5, 1e-3)
    assert pre["loss.label_smoothing"]["choices"] == [0.0, 0.1]
    assert "model.drop_path" not in pre
    for name in ("convnext_tiny", "vit_small"):
        assert tuning.default_space({"model": {"name": name, "pretrained": True}})["model.drop_path"]["high"] == 0.2


def test_space_from_config_block_and_validation():
    cfg = {"model": {"name": "resnet50"}, "tune": {"space": {"train.lr": {"type": "float", "low": 1e-5, "high": 1e-4}}}}
    assert list(tuning.space_from_config(cfg)) == ["train.lr"]
    with pytest.raises(ValueError, match="low must be smaller"):
        tuning.space_from_config({"tune": {"space": {"x": {"type": "float", "low": 1, "high": 1}}}})
    with pytest.raises(ValueError, match="type must be"):
        tuning.space_from_config({"tune": {"space": {"x": {"type": "bogus"}}}})
    with pytest.raises(ValueError, match="choices"):
        tuning.space_from_config({"tune": {"space": {"x": {"type": "categorical"}}}})


def test_default_params_reads_config_and_respects_range():
    cfg = {"model": {"name": "convnext_tiny", "pretrained": True, "drop_path": 0.1},
           "train": {"lr": 1e-4, "weight_decay": 0.05}, "loss": {"label_smoothing": 0.1}}
    p = tuning.default_params(cfg, tuning.default_space(cfg))
    assert p == {"train.lr": 1e-4, "train.weight_decay": 0.05, "loss.label_smoothing": 0.1, "model.drop_path": 0.1}
    cfg["train"]["lr"] = 5.0     # outside the range → left to the sampler
    assert "train.lr" not in tuning.default_params(cfg, tuning.default_space(cfg))


def test_apply_params_sets_dotted_keys_without_mutating():
    cfg = {"train": {"lr": 1.0}}
    out = tuning.apply_params(cfg, {"train.lr": 0.5, "loss.label_smoothing": 0.1})
    assert out["train"]["lr"] == 0.5 and out["loss"]["label_smoothing"] == 0.1 and cfg == {"train": {"lr": 1.0}}


# ----------------------------------------------------------------------------- pruning
class _Trial:
    def __init__(self, prune):
        self.prune, self.reports = prune, []

    def report(self, value, step):
        self.reports.append((step, value))

    def should_prune(self):
        return self.prune


def test_pruning_trainer_reports_every_epoch_and_stops(datasets, tmp_path):
    from galaxy.data.dataset import build_dataloaders

    cfg = load_config(REPO_ROOT / "configs" / "models" / "small_cnn.yaml",
                      ["model.input_size=32", "preprocess.out_size=32", "preprocess.policy=none",
                       "data.num_workers=0", "data.batch_size=8", "train.max_epochs=3", "train.amp=false"])
    cfg["seed"] = 0
    loaders = build_dataloaders(cfg, splits=("train", "val"), datasets=datasets)
    pre = GalaxyPreprocess.from_config(cfg, band_stats=BAND_STATS)

    trial = _Trial(prune=False)
    tuning.PruningTrainer(cfg, model_from_config(cfg), loaders, pre, tmp_path / "a", tmp_path / "ca",
                          device="cpu", trial=trial).fit()
    assert [s for s, _ in trial.reports] == [1, 2, 3]

    pruned = _Trial(prune=True)
    with pytest.raises(optuna.TrialPruned):
        tuning.PruningTrainer(cfg, model_from_config(cfg), loaders, pre, tmp_path / "b", tmp_path / "cb",
                              device="cpu", trial=pruned).fit()
    assert [s for s, _ in pruned.reports] == [1]


# ----------------------------------------------------------------------------- end to end
def test_tune_end_to_end_resume_and_tuned_config(datasets, cfg_file, tmp_path):
    summary = _run(cfg_file, tmp_path, datasets, n_trials=3)
    assert (tmp_path / "optuna" / "tiny.db").exists()
    assert summary["n_complete"] + summary["n_pruned"] == 3
    # trial 0 is the default recipe, so the best trial can never be worse than the default
    assert summary["default_params"]["train.lr"] == pytest.approx(1e-3)
    assert summary["best_beats_or_equals_default"] is True
    assert summary["best_value"] >= summary["default_value"]
    saved = json.loads((tmp_path / "optuna" / "tiny.json").read_text())
    assert saved["metric"] == "val_macro_f1" and saved["epochs"] == 2
    assert (tmp_path / "optuna" / "tiny_trials.csv").exists()

    # the tuned config is loadable, builds the model, and inherits the base config
    tuned = load_config(tmp_path / "tuned.yaml")
    assert tuned["experiment"] == "model_family" and tuned["run_name"] == "small_cnn"
    assert tuned["train"]["lr"] == pytest.approx(summary["best_params"]["train.lr"], rel=1e-3)
    assert tuned["train"]["max_epochs"] == 60          # full-length schedule comes from the base config
    model_from_config(tuned)

    # same command again: nothing new is run; asking for more trials adds only the difference
    again = _run(cfg_file, tmp_path, datasets, n_trials=3)
    assert again["n_trials"] == 3
    more = _run(cfg_file, tmp_path, datasets, n_trials=4)
    assert more["n_trials"] == 4


def test_orphaned_running_trial_is_failed_on_resume(tmp_path):
    study = tuning.create_study("orphans", tmp_path, seed=0)
    study.ask()                                              # a trial that "crashed" while running
    resumed = tuning.create_study("orphans", tmp_path, seed=0)
    assert [t.state.name for t in resumed.trials] == ["FAIL"]
    assert tuning.n_finished(resumed) == 1


def test_tune_rejects_non_f1_monitor(datasets):
    cfg = {"train": {"monitor": "val_acc"}, "model": {"name": "small_cnn"}}
    with pytest.raises(ValueError, match="val_macro_f1"):
        tuning.tune(cfg, "x", 1, datasets=datasets)
