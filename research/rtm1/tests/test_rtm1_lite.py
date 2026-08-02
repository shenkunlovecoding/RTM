from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from research.rtm1.config import RTM1Config
from research.rtm1.losses import CausalLMLoss
from research.rtm1.model import ParcaeDepthPlan, ParcaeLoop, RTM1Lite
from research.rtm1.optim import FP32MasterAdamW, build_optimizer
from research.rwkv7_reference.rwkv7_core import RWKV7TimeMix


def test_official_initialization_uses_global_depth_and_uniform_ffn() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
    )
    model = RTM1Lite(config)
    blocks = [
        *model.prelude.blocks,
        *model.loop_body.body[0].blocks,
        *model.coda.blocks,
    ]
    assert [block.layer_id for block in blocks] == list(range(7))
    assert all(block.ffn.dim_ffn == config.base_ffn for block in blocks)
    assert model.loop_body.body[1].ffn_in.out_features == config.base_ffn
    assert hasattr(blocks[0], "ln0")
    assert all(not hasattr(block, "ln0") for block in blocks[1:])
    for layer_id, block in enumerate(blocks):
        expected_ln_x = ((layer_id + 1) / 7) ** 0.7
        torch.testing.assert_close(
            block.att.ln_x.weight,
            torch.full_like(block.att.ln_x.weight, expected_ln_x),
        )
        torch.testing.assert_close(
            torch.linalg.matrix_norm(block.att.key.weight, ord=2),
            torch.tensor(0.1),
        )
        torch.testing.assert_close(
            torch.linalg.matrix_norm(block.att.receptance.weight, ord=2),
            torch.tensor(1.0),
        )
        assert torch.count_nonzero(block.att.output.weight) == 0
        assert torch.count_nonzero(block.ffn.value.weight) == 0
    assert float(model.emb.weight.detach().abs().max()) <= 1e-4
    expected_head_gain = 0.5 * (config.vocab_size / config.n_embd) ** 0.5
    torch.testing.assert_close(
        torch.linalg.matrix_norm(model.lm_head.weight, ord=2),
        torch.tensor(expected_head_gain),
    )


def test_rtm1_lite_forward_cpu() -> None:
    config = RTM1Config(vocab_size=97, n_embd=64, head_size=64, base_ffn=128, ctx_len=16, backend="torch", loop_max=2)
    model = RTM1Lite(config)
    tokens = torch.randint(0, config.vocab_size, (2, config.ctx_len))
    logits = model(tokens, loop_steps=1)
    assert logits.shape == (2, config.ctx_len, config.vocab_size)
    assert torch.isfinite(logits).all()
    assert model.lm_head.weight is not model.emb.weight
    assert model.lm_head.weight.data_ptr() != model.emb.weight.data_ptr()


def test_rtm1_1_sl_frpa_forward_and_incremental_cpu() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
        loop_max=1,
        attention_impl="sl_frpa",
        sl_frpa_num_route_heads=1,
        sl_frpa_num_payload_heads=1,
        sl_frpa_route_dim=16,
        sl_frpa_payload_dim=16,
    )
    model = RTM1Lite(config).eval()
    tokens = torch.randint(0, config.vocab_size, (1, 4))
    logits = model(tokens, loop_steps=1)
    state = model.init_incremental_state(1)
    incremental, _ = model.forward_incremental(tokens[:, 0], state, loop_steps=1)
    assert logits.shape == (1, 4, config.vocab_size)
    assert incremental.shape == (1, config.vocab_size)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(incremental).all()


def test_rtm1_1_sl_frpa_kv_cache_grows_and_resets() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=8,
        backend="torch",
        loop_max=1,
        attention_impl="sl_frpa",
        sl_frpa_num_route_heads=1,
        sl_frpa_num_payload_heads=1,
        sl_frpa_route_dim=16,
        sl_frpa_payload_dim=16,
    )
    model = RTM1Lite(config).eval()
    state = model.init_incremental_state(1)
    cache = state["loop"][0]["attention"]
    assert cache.position == 0
    assert cache.capacity == config.ctx_len
    assert cache.route.shape[2] == config.ctx_len
    original_cache = cache

    for expected_position in (1, 2, 3):
        _, state = model.forward_incremental(
            torch.randint(0, config.vocab_size, (1,)),
            state,
            loop_steps=1,
        )
        cache = state["loop"][0]["attention"]
        assert cache.position == expected_position
        assert cache.capacity == config.ctx_len

    reset_state = model.init_incremental_state(1)
    reset_cache = reset_state["loop"][0]["attention"]
    assert reset_cache.position == 0
    assert reset_cache.capacity == config.ctx_len
    assert original_cache.position == 3


def test_rtm1_1_batched_prefill_matches_incremental_and_continues_decode() -> None:
    torch.manual_seed(7)
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=8,
        backend="torch",
        loop_max=4,
        attention_impl="sl_frpa",
        sl_frpa_num_route_heads=1,
        sl_frpa_num_payload_heads=1,
        sl_frpa_route_dim=16,
        sl_frpa_payload_dim=16,
    )
    model = RTM1Lite(config).eval()
    prompt = torch.randint(0, config.vocab_size, (2, 4))
    next_token = torch.randint(0, config.vocab_size, (2,))

    incremental_state = model.init_incremental_state(prompt.shape[0])
    incremental_logits = []
    for position in range(prompt.shape[1]):
        logits, incremental_state = model.forward_incremental(
            prompt[:, position],
            incremental_state,
            loop_steps=config.loop_max,
        )
        incremental_logits.append(logits)
    incremental_logits = torch.stack(incremental_logits, dim=1)

    prefill_state = model.init_incremental_state(prompt.shape[0])
    prefill_last_logits, prefill_state = model.prefill_incremental(
        prompt,
        prefill_state,
        loop_steps=config.loop_max,
    )
    assert prefill_last_logits.shape == (prompt.shape[0], config.vocab_size)
    torch.testing.assert_close(
        prefill_last_logits,
        incremental_logits[:, -1],
        atol=1e-4,
        rtol=1e-4,
    )

    full_logits_state = model.init_incremental_state(prompt.shape[0])
    prefill_logits, _ = model.prefill_incremental(
        prompt,
        full_logits_state,
        loop_steps=config.loop_max,
        return_all_logits=True,
    )
    assert prefill_logits.shape == (
        prompt.shape[0],
        prompt.shape[1],
        config.vocab_size,
    )
    torch.testing.assert_close(
        prefill_logits,
        incremental_logits,
        atol=1e-4,
        rtol=1e-4,
    )
    assert prefill_state["position"] == prompt.shape[1]
    assert prefill_state["loop_steps"] == config.loop_max
    caches = [item["attention"] for item in prefill_state["loop"]]
    assert all(cache.position == prompt.shape[1] for cache in caches)
    assert len({cache.route.data_ptr() for cache in caches}) == config.loop_max

    incremental_next, _ = model.forward_incremental(
        next_token,
        incremental_state,
        loop_steps=config.loop_max,
    )
    prefill_next, prefill_state = model.forward_incremental(
        next_token,
        prefill_state,
        loop_steps=config.loop_max,
    )
    torch.testing.assert_close(
        prefill_next,
        incremental_next,
        atol=1e-4,
        rtol=1e-4,
    )
    assert prefill_state["position"] == prompt.shape[1] + 1


def test_rtm1_1_batched_prefill_rejects_invalid_state_transitions() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=4,
        backend="torch",
        loop_max=2,
        attention_impl="sl_frpa",
        sl_frpa_num_route_heads=1,
        sl_frpa_num_payload_heads=1,
        sl_frpa_route_dim=16,
        sl_frpa_payload_dim=16,
    )
    model = RTM1Lite(config).eval()

    state = model.init_incremental_state(1)
    with pytest.raises(ValueError, match="exceeds cache capacity"):
        model.prefill_incremental(
            torch.randint(0, config.vocab_size, (1, config.ctx_len + 1)),
            state,
            loop_steps=2,
        )

    state = model.init_incremental_state(1)
    model.prefill_incremental(
        torch.randint(0, config.vocab_size, (1, 2)),
        state,
        loop_steps=1,
    )
    with pytest.raises(ValueError, match="loop_steps cannot change"):
        model.forward_incremental(
            torch.randint(0, config.vocab_size, (1,)),
            state,
            loop_steps=2,
        )


def test_rtm1_1_chunked_prefill_matches_one_shot_and_external_append() -> None:
    torch.manual_seed(19)
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=12,
        backend="torch",
        loop_max=4,
        attention_impl="sl_frpa",
        sl_frpa_num_route_heads=1,
        sl_frpa_num_payload_heads=1,
        sl_frpa_route_dim=16,
        sl_frpa_payload_dim=16,
    )
    model = RTM1Lite(config).eval()
    prompt = torch.randint(0, config.vocab_size, (2, 7))

    reference, reference_state = model.prefill_incremental(
        prompt, model.init_incremental_state(2),
        loop_steps=4, return_all_logits=True,
    )
    for chunk_size in (1, 2, 3, prompt.shape[1]):
        actual, state = model.prefill_incremental(
            prompt, model.init_incremental_state(2),
            loop_steps=4, return_all_logits=True,
            chunk_size=chunk_size,
        )
        torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)
        assert state["position"] == prompt.shape[1]
        assert all(
            item["attention"].position == prompt.shape[1]
            for item in state["loop"]
        )

    state = model.init_incremental_state(2)
    first, state = model.prefill_incremental(
        prompt[:, :3], state, loop_steps=4, return_all_logits=True,
    )
    second, state = model.prefill_incremental(
        prompt[:, 3:], state, loop_steps=4, return_all_logits=True,
    )
    torch.testing.assert_close(
        torch.cat((first, second), dim=1),
        reference,
        atol=1e-4,
        rtol=1e-4,
    )
    for loop_index in range(4):
        torch.testing.assert_close(
            state["loop"][loop_index]["attention"].route[:, :, :7],
            reference_state["loop"][loop_index]["attention"].route[:, :, :7],
        )

    with pytest.raises(ValueError, match="chunk_size must be positive"):
        model.prefill_incremental(
            prompt, model.init_incremental_state(2), chunk_size=0,
        )

    bad_state = model.init_incremental_state(2)
    bad_state["loop"][0]["attention"].position = 1
    with pytest.raises(ValueError, match="position mismatch"):
        model.prefill_incremental(prompt[:, :1], bad_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_rtm1_1_cuda_sequence_prefill_matches_torch_state_path() -> None:
    torch.manual_seed(31)
    cuda_config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=65,
        backend="cuda",
        cuda_chunk_len=64,
        cuda_clampw_replay_backward=True,
        loop_max=2,
        attention_impl="sl_frpa",
        sl_frpa_num_route_heads=1,
        sl_frpa_num_payload_heads=1,
        sl_frpa_route_dim=16,
        sl_frpa_payload_dim=16,
    )
    reference = RTM1Lite(replace(cuda_config, backend="torch")).eval().to(
        device="cuda",
        dtype=torch.bfloat16,
    )
    model = RTM1Lite(cuda_config).eval().to(
        device="cuda",
        dtype=torch.bfloat16,
    )
    model.load_state_dict(reference.state_dict())
    prompt = torch.randint(0, cuda_config.vocab_size, (1, 5), device="cuda")
    next_token = torch.randint(0, cuda_config.vocab_size, (1,), device="cuda")

    reference_state = reference.init_incremental_state(
        1,
        device=torch.device("cuda"),
    )
    cuda_state = model.init_incremental_state(
        1,
        device=torch.device("cuda"),
    )
    reference_logits, reference_state = reference.prefill_incremental(
        prompt,
        reference_state,
        loop_steps=2,
        return_all_logits=True,
    )
    cuda_logits, cuda_state = model.prefill_incremental(
        prompt,
        cuda_state,
        loop_steps=2,
        return_all_logits=True,
    )
    torch.testing.assert_close(
        cuda_logits,
        reference_logits,
        rtol=2e-2,
        atol=5e-2,
    )
    torch.testing.assert_close(
        cuda_state["prelude"]["kv"],
        reference_state["prelude"]["kv"],
        rtol=5e-2,
        atol=4e-2,
    )
    for cuda_loop, reference_loop in zip(
        cuda_state["loop"],
        reference_state["loop"],
        strict=True,
    ):
        torch.testing.assert_close(
            cuda_loop["rwkv"]["kv"],
            reference_loop["rwkv"]["kv"],
            rtol=5e-2,
            atol=4e-2,
        )
        assert cuda_loop["attention"].position == prompt.shape[1]
    torch.testing.assert_close(
        cuda_state["coda"]["kv"],
        reference_state["coda"]["kv"],
        rtol=5e-2,
        atol=4e-2,
    )

    reference_next, _ = reference.forward_incremental(
        next_token,
        reference_state,
        loop_steps=2,
    )
    cuda_next, _ = model.forward_incremental(
        next_token,
        cuda_state,
        loop_steps=2,
    )
    torch.testing.assert_close(
        cuda_next,
        reference_next,
        rtol=2e-2,
        atol=5e-2,
    )

    boundary_prompt = torch.randint(
        0, cuda_config.vocab_size, (1, 65), device="cuda",
    )
    one_shot, _ = model.prefill_incremental(
        boundary_prompt,
        model.init_incremental_state(1, device=torch.device("cuda")),
        loop_steps=2,
        return_all_logits=True,
    )
    chunked, chunked_state = model.prefill_incremental(
        boundary_prompt,
        model.init_incremental_state(1, device=torch.device("cuda")),
        loop_steps=2,
        return_all_logits=True,
        chunk_size=64,
    )
    torch.testing.assert_close(chunked, one_shot, rtol=2e-2, atol=5e-2)
    assert chunked_state["position"] == 65


def test_v_first_is_shared_across_all_stacks_and_loop_iterations() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=8,
        backend="torch",
        loop_max=2,
    )
    model = RTM1Lite(config)
    seen: list[tuple[int, int]] = []
    handles = []
    for module in model.modules():
        if isinstance(module, RWKV7TimeMix):
            handles.append(
                module.register_forward_pre_hook(
                    lambda current, args: seen.append(
                        (current.layer_id, args[1].data_ptr())
                    )
                )
            )
    tokens = torch.randint(0, config.vocab_size, (2, config.ctx_len))
    model(tokens, loop_steps=2)
    for handle in handles:
        handle.remove()
    later_v_first = [pointer for layer_id, pointer in seen if layer_id > 0]
    assert later_v_first
    assert len(set(later_v_first)) == 1


def test_native_timemix_uses_zero_output_initialization() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
        value_residual_mode="native",
    )
    model = RTM1Lite(config)
    time_mixers = [
        module for module in model.modules() if isinstance(module, RWKV7TimeMix)
    ]
    assert len(time_mixers) == 7
    assert all(torch.count_nonzero(module.output.weight) == 0 for module in time_mixers)
    assert all(torch.count_nonzero(module.value.weight) > 0 for module in time_mixers)
    assert not hasattr(time_mixers[0], "v0")
    assert all(hasattr(module, "v0") for module in time_mixers[1:])


def test_fp32_master_adamw_accumulates_sub_bf16_ulp_updates() -> None:
    parameter = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
    optimizer = FP32MasterAdamW(
        [{"params": [parameter], "lr": 5e-4, "weight_decay": 0.0}],
        betas=(0.0, 0.0),
        eps=1e-8,
    )
    for _ in range(16):
        optimizer.zero_grad()
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    assert float(parameter.detach()) < 1.0
    assert optimizer.master_parameters[0].dtype == torch.float32
    state = optimizer.state[optimizer.master_parameters[0]]
    assert state["exp_avg"].dtype == torch.float32
    assert state["exp_avg_sq"].dtype == torch.float32

    saved = optimizer.state_dict()
    restored_parameter = torch.nn.Parameter(parameter.detach().clone())
    restored = FP32MasterAdamW(
        [{"params": [restored_parameter], "lr": 5e-4, "weight_decay": 0.0}],
        betas=(0.0, 0.0),
        eps=1e-8,
    )
    restored.load_state_dict(saved)
    assert torch.equal(restored.master_parameters[0], optimizer.master_parameters[0])
    restored_state = restored.state[restored.master_parameters[0]]
    assert restored_state["exp_avg"].dtype == torch.float32
    assert restored_state["exp_avg_sq"].dtype == torch.float32


def test_last_logits_matches_full_forward() -> None:
    config = RTM1Config(vocab_size=97, n_embd=64, head_size=64, base_ffn=128, ctx_len=16, backend="torch", loop_max=2)
    model = RTM1Lite(config).eval()
    tokens = torch.randint(0, config.vocab_size, (2, config.ctx_len))
    full = model(tokens, loop_steps=2)
    last = model.forward_last_logits(tokens, loop_steps=2)
    assert torch.allclose(full[:, -1], last, atol=1e-5, rtol=1e-5)


def test_incremental_forward_matches_full_forward() -> None:
    config = RTM1Config(vocab_size=97, n_embd=64, head_size=64, base_ffn=128, ctx_len=16, backend="torch", loop_max=2)
    model = RTM1Lite(config).eval()
    tokens = torch.randint(0, config.vocab_size, (1, 6))
    state = model.init_incremental_state(1)
    incremental = []
    for index in range(tokens.size(1)):
        logits, state = model.forward_incremental(tokens[:, index], state, loop_steps=2)
        incremental.append(logits)
    incremental = torch.stack(incremental, dim=1)
    full = model(tokens, loop_steps=2)
    assert torch.allclose(full, incremental, atol=1e-4, rtol=1e-4)


def test_training_loop_depth_is_random_with_curriculum_cap() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
        loop_start=1,
        loop_max=4,
        loop_warmup_steps=100,
    )
    model = RTM1Lite(config)
    torch.manual_seed(7)
    early = {model.loop_steps(0) for _ in range(20)}
    assert early == {1}
    torch.manual_seed(7)
    mid = {model.loop_steps(75) for _ in range(100)}
    assert mid.issubset({1, 2, 3})
    assert len(mid) > 1
    assert model.loop_steps(100, training=False) == config.loop_max


def test_parcae_uses_diagonal_injection_and_per_sequence_depths() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
        parcae_mean_recurrence=4,
        parcae_mean_backprop_depth=2,
        parcae_curriculum_steps=0,
    )
    model = RTM1Lite(config)
    injection = model.loop_body.injection
    assert torch.allclose(injection.B, torch.eye(config.n_embd))
    decay = torch.exp(-torch.nn.functional.softplus(injection.dt_bias) * torch.exp(injection.A_log))
    assert torch.allclose(decay, torch.full_like(decay, config.parcae_decay_target))

    torch.manual_seed(12)
    plan = model.sample_loop_plan(global_step=100, batch_size=32)
    assert plan.total_steps.shape == (32,)
    assert int(plan.total_steps.min()) >= 1
    assert int(plan.with_grad_steps.max()) <= config.parcae_mean_backprop_depth
    assert torch.equal(
        plan.with_grad_steps,
        plan.total_steps.clamp_max(config.parcae_mean_backprop_depth),
    )


def test_muonsphere_uses_independent_lr_and_splits_qkv() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
        optimizer="muonsphere",
        muon_lr=2e-4,
        adamw_lr=3e-4,
    )
    model = RTM1Lite(config)
    optim = build_optimizer(model, config)
    assert optim.matrix_optimizer is not None
    assert optim.matrix_optimizer.defaults["lr"] == config.muon_lr
    qkv_specs = [spec for spec in optim.matrix_optimizer.specs if ".qkv" in spec.name]
    assert {spec.path for spec in qkv_specs} == {(0, 0), (1, 0), (2, 0)}
    adam_lrs = {group["lr"] for group in optim.adamw_optimizer.param_groups}
    assert config.adamw_lr in adam_lrs


def test_initial_radius_muonsphere_does_not_reproject_nonzero_weights() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
        optimizer="muonsphere",
        muon_initial_radius_steps=16,
    )
    model = RTM1Lite(config)
    before = model.prelude.blocks[0].att.key.weight.detach().clone()
    optim = build_optimizer(model, config)
    after = model.prelude.blocks[0].att.key.weight.detach()
    assert torch.equal(after, before)
    key_spec = next(
        spec
        for spec in optim.matrix_optimizer.specs
        if spec.name == "prelude.blocks.0.att.key.weight"
    )
    # Cached power iteration is deliberately approximate; preserving the
    # measured initial scale within 0.5% is sufficient and avoids an SVD.
    assert abs(key_spec.radius - 0.1) < 5e-4


def test_active_subbatch_matches_full_batch_masking() -> None:
    common = dict(
        vocab_size=128,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=8,
        backend="torch",
        parcae_state_init="zero",
        attention_output_gate=False,
    )
    active = RTM1Lite(RTM1Config(**common, parcae_active_subbatch=True))
    full = RTM1Lite(RTM1Config(**common, parcae_active_subbatch=False))
    full.load_state_dict(active.state_dict())
    tokens = torch.randint(0, 128, (4, 8))
    plan = ParcaeDepthPlan(
        no_grad_steps=torch.tensor([0, 1, 3, 2]),
        with_grad_steps=torch.tensor([1, 2, 2, 1]),
    )

    active_out = active(tokens, loop_steps=plan)
    full_out = full(tokens, loop_steps=plan)
    torch.testing.assert_close(active_out, full_out, rtol=2e-5, atol=2e-5)

    active_out.float().square().mean().backward()
    full_out.float().square().mean().backward()
    for (active_name, active_param), (full_name, full_param) in zip(
        active.named_parameters(),
        full.named_parameters(),
    ):
        assert active_name == full_name
        if active_param.grad is None or full_param.grad is None:
            assert active_param.grad is None and full_param.grad is None
            continue
        torch.testing.assert_close(
            active_param.grad,
            full_param.grad,
            rtol=2e-4,
            atol=2e-5,
            msg=lambda message: f"{active_name}: {message}",
        )


def test_parcae_sorts_depths_to_contiguous_active_prefix_and_restores_rows() -> None:
    torch.manual_seed(123)
    loop = ParcaeLoop(
        torch.nn.Identity(),
        dim=4,
        decay_target=0.5,
        state_init="zero",
        state_init_std=None,
        active_subbatch=True,
    )
    tokens = torch.arange(32, dtype=torch.float32).view(4, 2, 4)
    v_first = torch.randn_like(tokens)
    plan = ParcaeDepthPlan(
        no_grad_steps=torch.tensor([0, 1, 3, 2]),
        with_grad_steps=torch.tensor([1, 2, 2, 1]),
    )
    seen: list[tuple[int, torch.Tensor]] = []

    def fake_step(
        self: ParcaeLoop,
        state: torch.Tensor,
        decay: torch.Tensor,
        injected: torch.Tensor,
        current_v_first: torch.Tensor | list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | list[torch.Tensor]]:
        seen.append((state.shape[0], injected[:, 0, 0].detach().clone()))
        return self.injection.apply_prepared(state, decay, injected), current_v_first

    loop._step_prepared = fake_step.__get__(loop, ParcaeLoop)
    output, returned_v_first = loop(
        tokens,
        plan,
        v_first,
        collect_diagnostics=True,
    )

    # total depths [1, 3, 5, 3] become original-row order [2, 1, 3, 0].
    assert [batch for batch, _ in seen] == [3, 2, 1, 4, 2]
    with torch.no_grad():
        prepared = loop.injection.prepare(loop.pre_norm(tokens))[1]
    torch.testing.assert_close(
        seen[0][1], prepared.index_select(0, torch.tensor([2, 1, 3]))[:, 0, 0]
    )

    with torch.no_grad():
        decay, prepared = loop.injection.prepare(loop.pre_norm(tokens))
        expected = torch.zeros_like(tokens)
        for row, steps in enumerate(plan.total_steps.tolist()):
            for _ in range(steps):
                expected[row] = expected[row] * decay.view(1, 1, -1) + prepared[row]
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(returned_v_first, v_first)
    assert loop.last_dynamics["round"] == [0, 1, 2, 3, 4]
    assert loop.last_dynamics["active_sequences"] == [4, 3, 3, 1, 1]


def test_parcae_sort_preserves_attention_residual_v_first_list() -> None:
    common = dict(
        vocab_size=64,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=8,
        backend="torch",
        parcae_state_init="zero",
        attention_output_gate=False,
        value_residual_mode="attnres",
    )
    active = RTM1Lite(RTM1Config(**common, parcae_active_subbatch=True))
    full = RTM1Lite(RTM1Config(**common, parcae_active_subbatch=False))
    full.load_state_dict(active.state_dict())
    tokens = torch.randint(0, 64, (4, 8))
    plan = ParcaeDepthPlan(
        no_grad_steps=torch.tensor([0, 1, 3, 2]),
        with_grad_steps=torch.tensor([1, 2, 2, 1]),
    )

    active_out = active(tokens, loop_steps=plan)
    full_out = full(tokens, loop_steps=plan)
    torch.testing.assert_close(active_out, full_out, rtol=2e-5, atol=2e-5)
    active_out.float().square().mean().backward()
    full_out.float().square().mean().backward()
    for active_param, full_param in zip(active.parameters(), full.parameters(), strict=True):
        if active_param.grad is None or full_param.grad is None:
            assert active_param.grad is None and full_param.grad is None
            continue
        torch.testing.assert_close(active_param.grad, full_param.grad, rtol=2e-4, atol=2e-5)


def test_diagnostics_are_only_collected_on_request() -> None:
    config = RTM1Config(
        vocab_size=128,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=8,
        backend="torch",
    )
    model = RTM1Lite(config)
    tokens = torch.randint(0, 128, (2, 8))
    model(tokens, loop_steps=1)
    assert not hasattr(model, "last_residual_rms")
    assert not hasattr(model.loop_body, "last_dynamics")
    model(tokens, loop_steps=1, collect_diagnostics=True)
    assert set(model.last_residual_rms) == {
        "embedding",
        "prelude",
        "loop_or_coda",
    }
    dynamics = model.loop_body.last_dynamics
    assert dynamics["round"] == [0]
    assert dynamics["active_sequences"] == [2]
    assert dynamics["sampled_microbatch_sequences"] == 2
    assert set(dynamics["decay_quantiles"]) == {"p05", "p50", "p95"}
    for key in (
        "state_rms",
        "update_ratio",
        "adjacent_cosine",
        "injection_rms",
        "retained_rms",
        "injection_retained_ratio",
    ):
        assert len(dynamics[key]) == 1
        assert isinstance(dynamics[key][0], float)

    model(tokens, loop_steps=2, collect_diagnostics=True)
    assert model.loop_body.last_dynamics["round"] == [0, 1]


def test_torch_loss_backend_matches_explicit_logits() -> None:
    hidden = torch.randn(2, 3, 16, requires_grad=True)
    weight = torch.randn(32, 16, requires_grad=True)
    targets = torch.randint(0, 32, (2, 3))
    expected = torch.nn.functional.cross_entropy(
        torch.nn.functional.linear(hidden, weight).float().reshape(-1, 32),
        targets.reshape(-1),
    )
    actual = CausalLMLoss("torch")(hidden, weight, targets)
    torch.testing.assert_close(actual, expected)
