from __future__ import annotations

import torch

from research.rwkv7_reference.optimizers import MuonSphere, SSO, StagedMuonSphere
from research.rwkv7_reference.rwkv7_core import RWKV7, RWKV7Config, make_sso_optimizer


def test_sso_alias_is_muonsphere() -> None:
    assert SSO is MuonSphere


def test_muonsphere_step_and_state_dict_round_trip() -> None:
    torch.manual_seed(1)
    layer = torch.nn.Linear(16, 8, bias=False)
    optimizer = MuonSphere(
        layer.named_parameters(),
        lr=1e-2,
        use_compile=False,
        split_qkv=False,
        split_gate_up=False,
        power_steps=1,
        msign_method="simple",
        exclude_names=(),
        adamw_fallback=False,
    )
    layer(torch.randn(4, 16)).square().mean().backward()
    before = layer.weight.detach().clone()
    optimizer.step()

    assert not torch.equal(layer.weight.detach(), before)
    assert torch.isfinite(layer.weight).all()
    assert optimizer.get_stats()["num_retractions"] == 1

    restored = MuonSphere(
        layer.named_parameters(),
        lr=1e-2,
        use_compile=False,
        split_qkv=False,
        split_gate_up=False,
        power_steps=1,
        msign_method="simple",
        exclude_names=(),
        adamw_fallback=False,
    )
    restored.load_state_dict(optimizer.state_dict())
    assert restored.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()


def test_rwkv_sso_grouping_excludes_non_linear_matrices() -> None:
    model = RWKV7(
        RWKV7Config(
            vocab_size=80,
            n_layer=1,
            n_embd=32,
            ctx_len=16,
            head_size=16,
            dim_ffn=64,
        )
    )
    sso, adam = make_sso_optimizer(model, power_steps=1, use_compile=False)
    sphere_param_ids = {id(spec.param) for spec in sso.specs}
    adam_param_ids = {
        id(param)
        for group in adam.param_groups
        for param in group["params"]
    }
    named = dict(model.named_parameters())

    assert id(named["emb.weight"]) not in sphere_param_ids
    assert id(named["head.weight"]) not in sphere_param_ids
    assert id(named["blocks.0.att.r_k"]) not in sphere_param_ids
    assert id(named["blocks.0.att.r_k"]) in adam_param_ids
    assert sphere_param_ids.isdisjoint(adam_param_ids)
    assert sphere_param_ids | adam_param_ids == {id(param) for param in model.parameters()}


def test_zero_init_matrix_transitions_from_muon_to_sphere() -> None:
    layer = torch.nn.Linear(8, 8, bias=False)
    torch.nn.init.zeros_(layer.weight)
    optimizer = StagedMuonSphere(
        layer.named_parameters(),
        lr=1e-2,
        cold_lr=1e-2,
        sphere_threshold=1e-6,
        transition_steps=2,
        use_compile=False,
        split_qkv=False,
        split_gate_up=False,
        correction_power_steps=2,
        msign_method="simple",
        exclude_names=(),
        adamw_fallback=False,
    )
    spec = optimizer.specs[0]
    assert optimizer._phase(spec) == 0

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        inputs = torch.randn(4, 8)
        targets = torch.randn(4, 8)
        (layer(inputs) - targets).square().mean().backward()
        optimizer.step()

    assert optimizer._phase(spec) == 2
    assert torch.isfinite(layer.weight).all()
    assert bool(layer.weight.detach().abs().max() > 0)
    stats = optimizer.get_stats()
    assert stats["num_cold_muon_updates"] >= 1
    assert stats["num_sphere_transitions"] == 1

    restored_layer = torch.nn.Linear(8, 8, bias=False)
    restored_layer.load_state_dict(layer.state_dict())
    restored = StagedMuonSphere(
        restored_layer.named_parameters(),
        lr=1e-2,
        cold_lr=1e-2,
        sphere_threshold=1e-6,
        transition_steps=2,
        use_compile=False,
        split_qkv=False,
        split_gate_up=False,
        correction_power_steps=2,
        msign_method="simple",
        exclude_names=(),
        adamw_fallback=False,
    )
    restored.load_state_dict(optimizer.state_dict())
    assert restored._phase(restored.specs[0]) == 2


def test_bf16_muonsphere_keeps_fp32_master_and_momentum() -> None:
    layer = torch.nn.Linear(32, 32, bias=False).to(dtype=torch.bfloat16)
    optimizer = MuonSphere(
        layer.named_parameters(),
        lr=5e-4,
        use_compile=False,
        split_qkv=False,
        split_gate_up=False,
        power_steps=1,
        msign_method="simple",
        exclude_names=(),
        adamw_fallback=False,
        use_fp32_master=True,
    )
    optimizer.initialize_spectral_()
    layer(torch.randn(2, 32, dtype=torch.bfloat16)).float().square().mean().backward()
    optimizer.step()
    state = optimizer.state[layer.weight]
    assert state["fp32_master_weight"].dtype == torch.float32
    momentum = next(
        value for key, value in state.items() if key.endswith(":momentum")
    )
    assert momentum.dtype == torch.float32

    saved = optimizer.state_dict()
    restored_layer = torch.nn.Linear(32, 32, bias=False).to(dtype=torch.bfloat16)
    restored_layer.load_state_dict(layer.state_dict())
    restored = MuonSphere(
        restored_layer.named_parameters(),
        lr=5e-4,
        use_compile=False,
        split_qkv=False,
        split_gate_up=False,
        power_steps=1,
        msign_method="simple",
        exclude_names=(),
        adamw_fallback=False,
        use_fp32_master=True,
    )
    restored.load_state_dict(saved)
    restored_state = restored.state[restored_layer.weight]
    assert torch.equal(
        restored_state["fp32_master_weight"],
        state["fp32_master_weight"],
    )
    restored_momentum = next(
        value for key, value in restored_state.items() if key.endswith(":momentum")
    )
    assert restored_momentum.dtype == torch.float32
