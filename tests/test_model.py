"""Model and training sanity tests on CPU with small synthetic images (pretrained weights from the torch cache)."""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from har.model import ActivityNet, count_trainable
from har.train import RunConfig, check_split


@pytest.fixture(scope="module")
def batch() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return torch.randn(16, 3, 64, 64, generator=g), (torch.arange(16) % 2).float()


def bn_buffers(model: ActivityNet) -> dict[str, torch.Tensor]:
    return {n: b.detach().clone() for n, b in model.net.features.named_buffers() if "running" in n}


def test_initial_loss_is_about_ln2(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
    torch.manual_seed(0)
    model = ActivityNet().eval()
    with torch.no_grad():
        loss = nn.BCEWithLogitsLoss()(model(batch[0]), batch[1]).item()
    assert abs(loss - math.log(2)) < 0.02, loss


def test_head_stage_trains_only_the_head_and_freezes_batchnorm(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
    torch.manual_seed(0)
    model = ActivityNet()
    assert count_trainable(model) == sum(p.numel() for p in model.net.classifier.parameters())
    assert all(not p.requires_grad for p in model.net.features.parameters())
    model.train()
    assert all(not m.training for m in model.net.features.modules() if isinstance(m, nn.BatchNorm2d))
    before = bn_buffers(model)
    weights_before = [p.detach().clone() for p in model.net.features.parameters()]
    opt = model.optimizer()
    for _ in range(5):
        opt.zero_grad()
        nn.BCEWithLogitsLoss()(model(batch[0]), batch[1]).backward()
        opt.step()
    after = bn_buffers(model)
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    assert all(torch.equal(a, p) for a, p in zip(weights_before, model.net.features.parameters()))


def test_finetune_stage_unfreezes_last_three_blocks() -> None:
    model = ActivityNet()
    model.set_stage("finetune")
    model.train()
    tail = {id(m) for m in model.net.features[-3:].modules()}
    for m in model.net.features.modules():
        if isinstance(m, nn.BatchNorm2d):
            assert m.training == (id(m) in tail)
    expected = sum(p.numel() for p in model.net.classifier.parameters()) + \
        sum(p.numel() for p in model.net.features[-3:].parameters())
    assert count_trainable(model) == expected
    groups = model.optimizer().param_groups
    assert [g["lr"] for g in groups] == [1e-3, 1e-4] and all(g["weight_decay"] == 1e-4 for g in groups)


def test_overfit_16_images(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
    torch.manual_seed(0)
    model = ActivityNet()
    model.train()
    opt = model.optimizer()
    for _ in range(100):
        opt.zero_grad()
        loss = nn.BCEWithLogitsLoss()(model(batch[0]), batch[1])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        final = nn.BCEWithLogitsLoss()(model(batch[0]), batch[1]).item()
    assert final < 0.05, final


def test_training_refuses_test_split() -> None:
    with pytest.raises(ValueError):
        check_split("test")
    with pytest.raises(ValueError):
        RunConfig(mode="crop", stage="head", seed=42, val_split="test")
    with pytest.raises(ValueError):
        RunConfig(mode="crop", stage="head", seed=42, train_split="test")
    from conftest import load_script
    with pytest.raises(ValueError):
        load_script("run_experiments").main(["--val-split", "test"])
