from __future__ import annotations

import torch

from research.rtm1_lite.config import RTM1Config
from research.rtm1_lite.model import RTM1Lite, cosine_widths
from research.rtm1_lite.optim import build_optimizer


def test_taper_is_monotone_and_aligned() -> None:
    widths = cosine_widths(8, 768, 1.5, 0.5)
    assert widths == sorted(widths, reverse=True)
    assert all(width % 32 == 0 for width in widths)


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
