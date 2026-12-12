"""E1a orientation configs (#17): only the augmentation policy differs from the tuned model_family run."""
from __future__ import annotations

from pathlib import Path

import pytest

from galaxy.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1] / "configs" / "experiments"
ARMS = (("resnet50", "none"), ("convnext_tiny", "none"), ("vit_small", "none"), ("resnet50", "d4"))


def _without(cfg: dict, *keys: str) -> dict:
    out = {k: v for k, v in cfg.items() if k not in (*keys, "_meta")}
    out["preprocess"] = {k: v for k, v in cfg["preprocess"].items() if k != "policy"}
    return out


@pytest.mark.parametrize(("model", "policy"), ARMS)
def test_e1_arm_differs_from_model_family_only_in_policy(model, policy):
    family = load_config(ROOT / "model_family" / f"{model}.yaml")
    arm = load_config(ROOT / "e1_orientation" / f"{model}_{policy}.yaml")
    assert family["preprocess"]["policy"] == "rotflip"
    assert arm["preprocess"]["policy"] == policy
    assert arm["experiment"] == "e1_orientation" and arm["run_name"] == f"{model}_{policy}"
    assert _without(arm, "experiment", "run_name") == _without(family, "experiment", "run_name")
