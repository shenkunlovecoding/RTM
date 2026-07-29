from __future__ import annotations

import os

import torch

from research.rtm1_lite.train import (
    _cache_eval_batches,
    _learning_rate_scale,
    _prune_training_checkpoints,
    _reset_training_rng,
    _save_training_checkpoint,
)
from research.rtm1_lite.config import RTM1Config


def test_training_checkpoint_serializes_once_and_links_latest(tmp_path) -> None:
    step_path = _save_training_checkpoint(
        tmp_path,
        {"step": 7, "model": {"weight": torch.ones(2)}},
        7,
    )
    latest = tmp_path / "latest.pt"
    assert latest.exists()
    assert torch.load(latest, weights_only=False)["step"] == 7
    assert os.stat(step_path).st_ino == os.stat(latest).st_ino


def test_eval_batches_are_cached_once() -> None:
    source = [
        (torch.tensor([index]), torch.tensor([index + 1]))
        for index in range(5)
    ]
    cached = _cache_eval_batches(source, count=3, pin_memory=False)
    assert len(cached) == 3
    assert [int(inputs[0]) for inputs, _ in cached] == [0, 1, 2]


def test_cosine_learning_rate_schedule() -> None:
    config = RTM1Config(
        max_steps=100,
        lr_warmup_steps=10,
        lr_schedule="cosine",
        min_lr_ratio=0.1,
    )
    assert _learning_rate_scale(0, config) == 0.1
    assert _learning_rate_scale(9, config) == 1.0
    assert _learning_rate_scale(100, config) == 0.1


def test_training_rng_can_be_decoupled_from_initialization() -> None:
    torch.manual_seed(17)
    _ = torch.randn(3)
    _reset_training_rng(20260728)
    first = torch.rand(8)

    torch.manual_seed(17)
    _ = torch.randn(3000)
    _reset_training_rng(20260728)
    second = torch.rand(8)

    torch.testing.assert_close(first, second)


def test_checkpoint_pruning_keeps_newest_steps(tmp_path) -> None:
    for step in (1, 2, 3, 4):
        _save_training_checkpoint(
            tmp_path,
            {"step": step, "model": {"weight": torch.tensor([step])}},
            step,
        )
    _prune_training_checkpoints(tmp_path, keep=2)
    assert [path.name for path in sorted(tmp_path.glob("step_*.pt"))] == [
        "step_00000003.pt",
        "step_00000004.pt",
    ]
    assert torch.load(tmp_path / "latest.pt", weights_only=False)["step"] == 4
