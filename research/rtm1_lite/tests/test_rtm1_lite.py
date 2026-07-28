from __future__ import annotations

import torch

from research.rtm1_lite.config import RTM1Config
from research.rtm1_lite.losses import CausalLMLoss
from research.rtm1_lite.model import ParcaeDepthPlan, RTM1Lite, cosine_widths
from research.rtm1_lite.optim import FP32MasterAdamW, build_optimizer
from research.rwkv7_reference.rwkv7_core import RWKV7TimeMix


def test_taper_is_monotone_and_aligned() -> None:
    widths = cosine_widths(8, 768, 1.5, 0.5)
    assert widths == sorted(widths, reverse=True)
    assert all(width % 32 == 0 for width in widths)


def test_uniform_ffn_ablation_matches_tapered_parameter_count() -> None:
    common = dict(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
    )
    tapered = RTM1Lite(RTM1Config(**common, ffn_width_style="tapered"))
    uniform = RTM1Lite(RTM1Config(**common, ffn_width_style="uniform"))
    assert sum(tapered.widths) == sum(uniform.widths)
    assert tapered.parameter_report() == uniform.parameter_report()


def test_official_global_rwkv_initialization_uses_global_depth() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
        rwkv_init_style="official_global",
        ffn_width_style="uniform",
    )
    model = RTM1Lite(config)
    blocks = [
        *model.prelude.blocks,
        *model.loop_body.body[0].blocks,
        *model.coda.blocks,
    ]
    assert [block.layer_id for block in blocks] == [0, 1, 0, 1, 2, 0, 1]
    assert [block.att.init_layer_id for block in blocks] == list(range(7))
    assert all(block.att.init_n_layer == 7 for block in blocks)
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


def test_current_rwkv_initialization_keeps_segment_local_depth() -> None:
    config = RTM1Config(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
        rwkv_init_style="current",
    )
    model = RTM1Lite(config)
    blocks = [
        *model.prelude.blocks,
        *model.loop_body.body[0].blocks,
        *model.coda.blocks,
    ]
    assert [block.layer_id for block in blocks] == [0, 1, 0, 1, 2, 0, 1]
    assert [block.att.config.n_layer for block in blocks] == [2, 2, 3, 3, 3, 2, 2]
    assert [block.att.init_layer_id for block in blocks] == [0, 1, 0, 1, 2, 0, 1]


def test_official_global_post_init_preserves_rng_sequence() -> None:
    common = dict(
        vocab_size=97,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
    )
    torch.manual_seed(123)
    RTM1Lite(RTM1Config(**common, rwkv_init_style="current"))
    current_next = torch.rand(8)
    torch.manual_seed(123)
    RTM1Lite(RTM1Config(**common, rwkv_init_style="official_global"))
    official_next = torch.rand(8)
    assert torch.equal(current_next, official_next)


def test_rtm1_lite_forward_cpu() -> None:
    config = RTM1Config(vocab_size=97, n_embd=64, head_size=64, base_ffn=128, ctx_len=16, backend="torch", loop_max=2)
    model = RTM1Lite(config)
    tokens = torch.randint(0, config.vocab_size, (2, config.ctx_len))
    logits = model(tokens, loop_steps=1)
    assert logits.shape == (2, config.ctx_len, config.vocab_size)
    assert torch.isfinite(logits).all()
    assert model.lm_head.weight is model.emb.weight


def test_untied_embedding_is_available() -> None:
    config = RTM1Config(vocab_size=97, n_embd=64, head_size=64, base_ffn=128, ctx_len=16, backend="torch", tie_embeddings=False)
    model = RTM1Lite(config)
    assert model.lm_head.weight is not model.emb.weight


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
        rwkv_init_style="official_global",
        muon_radius_mode="initial",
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
    model(tokens, loop_steps=1, collect_diagnostics=True)
    assert set(model.last_residual_rms) == {
        "embedding",
        "prelude",
        "loop_or_coda",
    }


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
