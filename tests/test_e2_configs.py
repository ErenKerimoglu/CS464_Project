"""E2 transfer-learning configs (#21): same protocol as full fine-tuning, only pretraining / freezing differ."""
from __future__ import annotations

from pathlib import Path

import pytest

from galaxy.utils.config import load_config

pytest.importorskip("timm")

ROOT = Path(__file__).resolve().parents[1] / "configs" / "experiments"
MODELS = ("resnet50", "vit_small")


@pytest.mark.parametrize("model", MODELS)
def test_e2_arms_share_protocol_with_full_finetuning(model):
    full = load_config(ROOT / "model_family" / f"{model}.yaml")
    for arm in ("linear", "scratch"):
        cfg = load_config(ROOT / "e2_transfer" / f"{model}_{arm}.yaml")
        assert cfg["experiment"] == "e2_transfer" and cfg["run_name"] == f"{model}_{arm}"
        for key in ("data", "preprocess", "eval", "sampler"):
            assert cfg[key] == full[key], f"{model}_{arm}: {key} differs from the full fine-tuning config"
        assert cfg["model"]["name"] == model
        assert cfg["train"]["monitor"] == full["train"]["monitor"] == "val_macro_f1"


@pytest.mark.parametrize("model", MODELS)
def test_linear_probe_and_scratch_flags(model):
    lin = load_config(ROOT / "e2_transfer" / f"{model}_linear.yaml")
    assert lin["model"]["pretrained"] and lin["model"]["freeze_backbone"] and lin["model"]["drop_path"] == 0.0
    assert lin["train"]["max_epochs"] == 20 and lin["train"]["head_lr"] == 1e-3
    scr = load_config(ROOT / "e2_transfer" / f"{model}_scratch.yaml")
    assert not scr["model"]["pretrained"] and not scr["model"]["freeze_backbone"]
    assert scr["train"]["max_epochs"] == 60 and scr["train"]["lr"] == 1e-3
    assert scr["train"]["warmup_epochs"] == (5 if model == "vit_small" else 1)


@pytest.mark.parametrize("model", MODELS)
def test_linear_probe_trains_only_the_head(model):
    from galaxy.models import build_model
    from galaxy.training.trainer import freeze_backbone

    net = build_model(model, num_classes=10, pretrained=False)
    head = freeze_backbone(net)
    trainable = [p for p in net.parameters() if p.requires_grad]
    assert {id(p) for p in trainable} == {id(p) for p in head}
    assert 0 < sum(p.numel() for p in trainable) < 0.01 * sum(p.numel() for p in net.parameters())
