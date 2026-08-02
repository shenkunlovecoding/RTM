from __future__ import annotations

import os
import logging

import pytest
import torch

from research.rtm1.train import (
    _ProfilerSession,
    _TrainingMetrics,
    _cache_eval_batches,
    _interface_recovery_scales,
    _learning_rate_scale,
    _load_model_checkpoint_weights,
    _merge_checkpoints,
    _prune_training_checkpoints,
    _reset_training_rng,
    _save_training_checkpoint,
    _take_accumulation_group,
    _wsm_merge_weights,
)
from research.rtm1.config import RTM1Config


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


def test_wsm_history_is_model_only_while_latest_is_resumable(tmp_path) -> None:
    state = {
        "step": 7,
        "epoch": 1,
        "model": {"weight": torch.ones(2)},
        "optimizer": {"state": {"momentum": torch.zeros(2)}},
    }
    step_path = _save_training_checkpoint(
        tmp_path,
        state,
        7,
        model_only_history=True,
    )
    history = torch.load(step_path, weights_only=False)
    latest = torch.load(tmp_path / "latest.pt", weights_only=False)
    assert "optimizer" not in history
    assert "optimizer" in latest
    assert os.stat(step_path).st_ino != os.stat(tmp_path / "latest.pt").st_ino

    for step in range(8, 20):
        _save_training_checkpoint(tmp_path, {**state, "step": step}, step, model_only_history=True)
    _prune_training_checkpoints(tmp_path, keep=12)
    assert len(list(tmp_path.glob("step_*.pt"))) == 12
    assert torch.load(tmp_path / "latest.pt", weights_only=False)["step"] == 19


def test_wsm_merge_and_model_only_load(tmp_path) -> None:
    first = tmp_path / "step_00000001.pt"
    second = tmp_path / "step_00000002.pt"
    output = tmp_path / "wsm.pt"
    torch.save(
        {"step": 1, "model": {"weight": torch.tensor([[1.0]])}},
        first,
    )
    torch.save(
        {"step": 2, "model": {"weight": torch.tensor([[3.0]])}},
        second,
    )

    _merge_checkpoints([first, second], output, "mean")
    state = torch.load(output, weights_only=False)

    assert state["step"] == 2
    assert state["merge_method"] == "mean"
    assert "optimizer" not in state
    assert state["model"]["weight"].item() == 2.0

    model = torch.nn.Linear(1, 1, bias=False)
    loaded_step = _load_model_checkpoint_weights(model, output)
    assert loaded_step == 2
    assert model.weight.item() == 2.0


def test_eval_batches_are_cached_once() -> None:
    source = [
        (torch.tensor([index]), torch.tensor([index + 1]))
        for index in range(5)
    ]
    cached = _cache_eval_batches(source, count=3, pin_memory=False)
    assert len(cached) == 3
    assert [int(inputs[0]) for inputs, _ in cached] == [0, 1, 2]


def test_accumulation_group_consumes_distinct_batches_and_keeps_short_tail() -> None:
    iterator = iter(
        (torch.tensor([index]), torch.tensor([index + 1]))
        for index in range(5)
    )

    first, first_exhausted, first_wait = _take_accumulation_group(iterator, 3)
    second, second_exhausted, second_wait = _take_accumulation_group(iterator, 3)

    assert [int(inputs[0]) for inputs, _ in first] == [0, 1, 2]
    assert [int(inputs[0]) for inputs, _ in second] == [3, 4]
    assert not first_exhausted
    assert second_exhausted
    assert first_wait >= 0.0
    assert second_wait >= 0.0


def test_training_metrics_emit_window_aggregates_on_cpu() -> None:
    metrics = _TrainingMetrics(torch.device("cpu"))
    metrics.begin_window()
    metrics.record_data_wait(0.001)
    started = metrics.start_region("fwd_bwd")
    metrics.stop_region("fwd_bwd", started)
    metrics.record_step(
        tokens=16,
        microbatches=2,
        grad_norm=torch.tensor(1.25),
        loss=torch.tensor(3.5),
        active_sequence_steps=12,
        sequence_count=4,
    )

    payload = metrics.flush()

    assert payload["metric_window_steps"] == 1
    assert payload["metric_window_tokens"] == 16
    assert payload["microbatches"] == 2
    assert payload["data_wait_ms"] == pytest.approx(1.0)
    assert payload["tokens_per_s"] > 0.0
    assert payload["grad_norm"] == pytest.approx(1.25)
    assert payload["loss_window_mean"] == pytest.approx(3.5)
    assert payload["parcae_full_batch_equivalent_steps"] == pytest.approx(3.0)


def test_profiler_session_is_inert_when_disabled(tmp_path) -> None:
    config = RTM1Config(
        profiler_enabled=False,
        profiler_output_dir=str(tmp_path / "profiles"),
    )
    session = _ProfilerSession(
        config,
        tmp_path,
        torch.device("cpu"),
        logging.getLogger("test_profiler_disabled"),
    )

    session.maybe_start(0)
    session.step(1)
    session.close()

    assert not session.active
    assert not (tmp_path / "profiles").exists()


def test_profiler_session_writes_trace_and_summary_on_cpu(tmp_path) -> None:
    config = RTM1Config(
        profiler_enabled=True,
        profiler_start_step=0,
        profiler_wait=0,
        profiler_warmup=1,
        profiler_active=1,
        profiler_repeat=1,
        profiler_output_dir="profiles",
        profiler_summary_row_limit=10,
    )
    session = _ProfilerSession(
        config,
        tmp_path,
        torch.device("cpu"),
        logging.getLogger("test_profiler_enabled"),
    )

    for step in range(2):
        session.maybe_start(step)
        with torch.profiler.record_function("rtm/profiler_test"):
            torch.ones(4).square()
        session.step(step + 1)
    session.close()

    output_dir = tmp_path / "profiles"
    traces = [path for path in output_dir.glob("*.json") if not path.name.endswith(".meta.json")]
    assert len(traces) == 1
    assert len(list(output_dir.glob("*.meta.json"))) == 1
    summaries = list(output_dir.glob("*.txt"))
    assert len(summaries) == 1
    assert "rtm/profiler_test" in summaries[0].read_text(encoding="utf-8")


def test_profiler_close_resets_state_when_export_fails(tmp_path) -> None:
    class FailingProfiler:
        def __exit__(self, exc_type, exc_value, traceback) -> None:
            raise RuntimeError("trace export failed")

    config = RTM1Config(profiler_enabled=True)
    session = _ProfilerSession(
        config,
        tmp_path,
        torch.device("cpu"),
        logging.getLogger("test_profiler_close_failure"),
    )
    session.profiler = FailingProfiler()
    session.active = True
    session.finished = False

    with pytest.raises(RuntimeError, match="trace export failed"):
        session.close()

    assert session.profiler is None
    assert not session.active
    assert session.finished


def test_grad_accum_must_be_positive() -> None:
    with pytest.raises(ValueError, match="grad_accum"):
        RTM1Config(grad_accum=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"profiler_start_step": -1},
        {"profiler_wait": -1},
        {"profiler_warmup": -1},
        {"profiler_active": 0},
        {"profiler_repeat": 0},
        {"profiler_summary_row_limit": 0},
    ],
)
def test_profiler_config_rejects_invalid_schedule(kwargs) -> None:
    with pytest.raises(ValueError, match="profiler"):
        RTM1Config(**kwargs)


def test_rtm1_2_m_wsd_uses_mainline_peak_learning_rate() -> None:
    config = RTM1Config.from_json(
        "research/rtm1/configs/rtm1_2_m_wsd_exp.json"
    )
    assert config.adamw_lr == pytest.approx(5e-5)
    assert config.muon_lr == pytest.approx(5e-5)
    assert config.cold_muon_lr == pytest.approx(5e-5)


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


def test_interface_recovery_scales() -> None:
    config = RTM1Config(
        interface_recovery_enabled=True,
        interface_recovery_stage1_steps=2000,
        interface_recovery_stage2_steps=2000,
    )
    assert _interface_recovery_scales(0, config) == (0.1, 0.3, "interface")
    backbone_scale, vocab_scale, stage = _interface_recovery_scales(1000, config)
    assert backbone_scale == pytest.approx(0.2)
    assert vocab_scale == pytest.approx(0.65)
    assert stage == "interface"
    assert _interface_recovery_scales(2000, config) == (0.3, 1.0, "joint")
    backbone_scale, vocab_scale, stage = _interface_recovery_scales(3000, config)
    assert backbone_scale == pytest.approx(0.65)
    assert vocab_scale == 1.0
    assert stage == "joint"
    assert _interface_recovery_scales(4000, config) == (1.0, 1.0, "normal")


def test_wsd_learning_rate_schedule() -> None:
    config = RTM1Config(
        max_steps=100,
        lr_warmup_steps=0,
        lr_schedule="wsd",
        wsd_decay_start_step=80,
        wsd_decay_steps=20,
        wsd_decay_type="1sqrt",
        wsd_final_lr_ratio=0.0,
    )
    assert _learning_rate_scale(0, config) == 1.0
    assert _learning_rate_scale(79, config) == 1.0
    assert _learning_rate_scale(80, config) == 1.0
    assert _learning_rate_scale(90, config) == pytest.approx(1.0 - (10 / 19) ** 0.5)
    assert _learning_rate_scale(99, config) == 0.0


def test_wsm_theorem_weights_are_convex() -> None:
    weights = _wsm_merge_weights(5, "1sqrt")
    assert sum(weights) == pytest.approx(1.0)
    assert all(weight >= 0.0 for weight in weights)
    assert _wsm_merge_weights(4, "mean") == [0.25] * 4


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
