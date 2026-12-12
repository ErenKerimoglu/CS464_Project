"""Optuna hyperparameter search for the deep models. Issue #15 (owner: Berkay). Recipe: PROJECT_PLAN §3.2, §7.

One *trial* is a short training run (default 8 epochs, optionally on a fraction of the train split) with sampled
hyperparameters, scored by the **best validation macro-F1**. The test set is never loaded. Trials report their val
macro-F1 after every epoch, so a ``MedianPruner`` can stop unpromising ones early.

Search space: the ``tune.space`` block of the model config (keys are dotted config paths), or the defaults of
:func:`default_space`::

    tune:
      space:
        train.lr:             {type: float, low: 1.0e-5, high: 1.0e-3, log: true}
        train.weight_decay:   {type: float, low: 1.0e-3, high: 0.1, log: true}
        loss.label_smoothing: {type: categorical, choices: [0.0, 0.1]}
        model.drop_path:      {type: float, low: 0.0, high: 0.2}

Trial 0 of every study is the model config's **default values**, so the best trial is never worse than the default
recipe on the same short schedule (acceptance criterion of #15). Studies live in a sqlite file and resume across
Kaggle/Colab sessions.
"""
from __future__ import annotations

import copy
import gc
import json
import tempfile
from pathlib import Path
from typing import Any

import optuna
import torch
import yaml

from galaxy.constants import CONFIGS_DIR, FIGURES_DIR, RESULTS_DIR
from galaxy.data.dataset import GalaxyDataset, build_dataloaders
from galaxy.data.transforms import GalaxyPreprocess
from galaxy.evaluation.predict import model_from_config
from galaxy.training.samplers import build_sampler
from galaxy.training.trainer import Trainer
from galaxy.utils.config import set_by_dotted_key
from galaxy.utils.seed import seed_everything

OPTUNA_DIR = RESULTS_DIR / "optuna"
TUNING_FIGURES_DIR = FIGURES_DIR / "tuning"
MODEL_FAMILY_DIR = CONFIGS_DIR / "experiments" / "model_family"
OBJECTIVE = "val_macro_f1"
DEPTH_REGULARIZED = ("convnext_tiny", "vit_small")   # models with a drop-path rate to tune


# ----------------------------------------------------------------------------- search space
def default_space(cfg: dict) -> dict[str, dict]:
    """Plan §3.2 / issue #15 defaults: ``lr`` (pretrained 1e-5..1e-3, scratch 1e-4..3e-3), ``weight_decay``,
    ``label_smoothing`` ∈ {0, 0.1}, plus ``drop_path`` 0..0.2 for ConvNeXt and ViT."""
    m = cfg.get("model", {})
    pretrained = bool(m.get("pretrained", False))
    space = {
        "train.lr": {"type": "float", "low": 1e-5 if pretrained else 1e-4, "high": 1e-3 if pretrained else 3e-3,
                     "log": True},
        "train.weight_decay": {"type": "float", "low": 1e-3, "high": 0.1, "log": True},
        "loss.label_smoothing": {"type": "categorical", "choices": [0.0, 0.1]},
    }
    if m.get("name") in DEPTH_REGULARIZED:
        space["model.drop_path"] = {"type": "float", "low": 0.0, "high": 0.2}
    return space


def space_from_config(cfg: dict) -> dict[str, dict]:
    """The config's ``tune.space`` block if present (validated), else :func:`default_space`."""
    space = (cfg.get("tune") or {}).get("space") or default_space(cfg)
    for key, spec in space.items():
        kind = spec.get("type")
        if kind in ("float", "int"):
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"tune.space[{key!r}]: {kind} needs 'low' and 'high'")
            if float(spec["low"]) >= float(spec["high"]):
                raise ValueError(f"tune.space[{key!r}]: low must be smaller than high")
        elif kind == "categorical":
            if not spec.get("choices"):
                raise ValueError(f"tune.space[{key!r}]: categorical needs a non-empty 'choices' list")
        else:
            raise ValueError(f"tune.space[{key!r}]: type must be float, int or categorical, got {kind!r}")
    return space


def suggest(trial: optuna.Trial, space: dict[str, dict]) -> dict[str, Any]:
    """Sample one value per dotted config key."""
    params: dict[str, Any] = {}
    for key, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            params[key] = trial.suggest_float(key, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log")))
        elif kind == "int":
            params[key] = trial.suggest_int(key, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log")))
        else:
            params[key] = trial.suggest_categorical(key, list(spec["choices"]))
    return params


def get_by_dotted_key(cfg: dict, key: str, default=None):
    node: Any = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def default_params(cfg: dict, space: dict[str, dict]) -> dict[str, Any]:
    """The config's current values for the searched keys (only those inside the search range)."""
    out = {}
    for key, spec in space.items():
        value = get_by_dotted_key(cfg, key)
        if value is None:
            continue
        if spec["type"] == "categorical":
            if value in spec["choices"]:
                out[key] = value
        elif float(spec["low"]) <= float(value) <= float(spec["high"]):
            out[key] = int(value) if spec["type"] == "int" else float(value)
    return out


def apply_params(cfg: dict, params: dict[str, Any]) -> dict:
    cfg = copy.deepcopy(cfg)
    for key, value in params.items():
        set_by_dotted_key(cfg, key, value)
    return cfg


# ----------------------------------------------------------------------------- one trial
class PruningTrainer(Trainer):
    """``Trainer`` that reports the val metric to an Optuna trial after every epoch and stops when pruned."""

    def __init__(self, *args, trial: optuna.Trial | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.trial = trial

    def validate(self) -> dict:
        val = super().validate()
        if self.trial is not None:
            step = self.epoch + 2     # 1-based number of the epoch being validated (``self.epoch`` lags by one)
            self.trial.report(val[self.monitor], step)
            if self.trial.should_prune():
                raise optuna.TrialPruned(f"pruned after epoch {step} ({self.monitor}={val[self.monitor]:.4f})")
        return val


def run_trial(trial: optuna.Trial, base_cfg: dict, space: dict, datasets: dict, preprocess, device,
              seed: int) -> float:
    """Train one configuration; returns the best val macro-F1. Checkpoints/logs go to a temp dir that is deleted."""
    params = suggest(trial, space)
    cfg = apply_params(base_cfg, params)
    cfg["seed"] = seed
    trainer = None
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            seed_everything(seed)
            sampler = build_sampler(cfg, datasets["train"].labels)
            loaders = build_dataloaders(cfg, sampler=sampler, splits=("train", "val"), datasets=datasets)
            model = model_from_config(cfg, load_pretrained=True)
            trainer = PruningTrainer(cfg, model, loaders, preprocess, tmp / "run", tmp / "ckpt", device=device,
                                     trial=trial)
            try:
                trainer.fit()
            except FloatingPointError as e:       # diverged (e.g. LR too high): not worth more compute
                raise optuna.TrialPruned(f"diverged: {e}") from e
            trial.set_user_attr("best_epoch", trainer.best_epoch + 1)
            trial.set_user_attr("epochs_trained", trainer.epoch + 1)
            trial.set_user_attr("train_time_s", round(trainer.train_time_s, 1))
            return float(trainer.best_value)
    finally:
        trainer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- study
def storage_url(study_name: str, storage_dir: Path) -> str:
    storage_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(storage_dir / (study_name + '.db')).resolve().as_posix()}"


def create_study(study_name: str, storage_dir: Path, seed: int, n_startup_trials: int = 3,
                 n_warmup_steps: int = 2) -> optuna.Study:
    """Maximize val macro-F1. Reloads an existing study of the same name; orphaned RUNNING trials (a killed
    session) are marked failed so they do not count as work in progress."""
    study = optuna.create_study(
        study_name=study_name, storage=storage_url(study_name, storage_dir), direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=n_startup_trials, n_warmup_steps=n_warmup_steps),
        load_if_exists=True)
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(t.number, state=optuna.trial.TrialState.FAIL)
    return study


def n_finished(study: optuna.Study) -> int:
    done = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED, optuna.trial.TrialState.FAIL)
    return len(study.get_trials(deepcopy=False, states=done))


def make_datasets(cfg: dict) -> dict:
    """Train (honouring ``data.fraction``) and val datasets, loaded once and shared by all trials."""
    d = cfg.get("data", {})
    return {"train": GalaxyDataset("train", fraction=d.get("fraction", 1.0), in_memory=d.get("in_memory", False)),
            "val": GalaxyDataset("val", in_memory=d.get("in_memory", False))}


def tune(cfg: dict, study_name: str, n_trials: int, seed: int = 0, device: str | None = "auto",
         storage_dir: Path = OPTUNA_DIR, datasets: dict | None = None, timeout: float | None = None,
         preprocess=None) -> optuna.Study:
    """Run (or resume) a study until it has ``n_trials`` finished trials. ``cfg`` is the base config with the
    short-schedule overrides (``train.max_epochs``, ``data.fraction``) already applied."""
    if cfg.get("train", {}).get("monitor", OBJECTIVE) != OBJECTIVE:
        raise ValueError(f"tuning maximizes {OBJECTIVE}; train.monitor is {cfg['train']['monitor']!r}")
    space = space_from_config(cfg)
    study = create_study(study_name, storage_dir, seed)
    if not study.trials:                      # trial 0 = the default recipe
        defaults = default_params(cfg, space)
        study.enqueue_trial(defaults, user_attrs={"is_default": True}, skip_if_exists=True)
    remaining = n_trials - n_finished(study)
    if remaining <= 0:
        print(f"Study {study_name!r} already has {n_finished(study)} finished trials (target {n_trials}).")
        return study

    datasets = datasets or make_datasets(cfg)
    preprocess = preprocess or GalaxyPreprocess.from_config(cfg)

    def objective(trial: optuna.Trial) -> float:
        return run_trial(trial, cfg, space, datasets, preprocess, device, seed)

    study.optimize(objective, n_trials=remaining, timeout=timeout, gc_after_trial=True)
    return study


# ----------------------------------------------------------------------------- outputs
def default_trial(study: optuna.Study) -> optuna.trial.FrozenTrial | None:
    for t in study.trials:
        if t.user_attrs.get("is_default"):
            return t
    return None


def _nest(params: dict[str, Any]) -> dict:
    out: dict = {}
    for key, value in params.items():
        set_by_dotted_key(out, key, value)
    return out


def _tidy(value):
    return float(f"{value:.4g}") if isinstance(value, float) else value


def write_tuned_config(base_config_path: Path, model_name: str, params: dict[str, Any], out_path: Path,
                       study_name: str, best: float, default: float | None, epochs: int, fraction: float) -> Path:
    """``configs/experiments/model_family/<model>.yaml``: the base model config plus the tuned overrides."""
    base_config_path = Path(base_config_path).resolve()
    try:
        ref = base_config_path.relative_to(CONFIGS_DIR.resolve()).as_posix()
    except ValueError:
        ref = base_config_path.as_posix()
    body = {"defaults": [ref], "experiment": "model_family", "run_name": model_name,
            **_nest({k: _tidy(v) for k, v in params.items()})}
    default_txt = "n/a" if default is None else f"{default:.4f}"
    header = (f"# Tuned by scripts/tune.py (study '{study_name}', #15). Best val macro-F1 {best:.4f} vs default "
              f"{default_txt}\n# on the short tuning schedule ({epochs} epochs, train fraction {fraction}). "
              "Full-length runs use the base config's epochs.\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return out_path


def write_summary(study: optuna.Study, out_dir: Path, epochs: int, fraction: float, seed: int,
                  model_name: str) -> dict:
    """``<out_dir>/<study>.json`` and ``<study>_trials.csv`` (one row per trial) for the report."""
    best, default = study.best_trial, default_trial(study)
    states = [t.state.name for t in study.trials]
    summary = {
        "study": study.study_name, "model": model_name, "metric": OBJECTIVE, "seed": seed, "epochs": epochs,
        "train_fraction": fraction, "n_trials": len(states),
        "n_complete": states.count("COMPLETE"), "n_pruned": states.count("PRUNED"),
        "best_value": best.value, "best_params": best.params, "best_trial": best.number,
        "default_value": None if default is None or default.value is None else default.value,
        "default_params": None if default is None else default.params,
        "best_beats_or_equals_default": None if default is None or default.value is None
        else bool(best.value >= default.value),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{study.study_name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    study.trials_dataframe().to_csv(out_dir / f"{study.study_name}_trials.csv", index=False)
    return summary


def save_figures(study: optuna.Study, out_dir: Path = TUNING_FIGURES_DIR) -> list[Path]:
    """Optimization history and parameter importance (``optuna.visualization.matplotlib``) as PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from optuna.visualization import matplotlib as ovm

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix, plot in (("history", ovm.plot_optimization_history), ("importance", ovm.plot_param_importances)):
        try:
            ax = plot(study)
        except (ValueError, RuntimeError) as e:    # e.g. too few completed trials for importances
            print(f"  skipped {suffix} figure: {e}")
            continue
        fig = ax.figure if hasattr(ax, "figure") else ax[0].figure
        fig.suptitle(study.study_name)
        fig.tight_layout()
        path = out_dir / f"{study.study_name}_{suffix}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths
