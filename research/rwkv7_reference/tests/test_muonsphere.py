from __future__ import annotations

import pytest
import torch

from research.rwkv7_reference.optimizers import MuonSphere, SSO, StagedMuonSphere
from research.rwkv7_reference.optimizers.muonsphere_kernels import (
    muonsphere_group_step_with_sigma,
)
from research.rwkv7_reference.optimizers.muonsphere_cuda import (
    cuda_ext_muonsphere_group_step_with_sigma,
    cuda_ext_sphere_retract_update,
)
from research.rwkv7_reference.optimizers.muonsphere_triton import (
    triton_muonsphere_group_step_with_sigma,
)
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
    for suffix in (":u", ":v", ":sigma"):
        spectral_value = next(
            value for key, value in restored_state.items() if key.endswith(suffix)
        )
        assert spectral_value.dtype == torch.float32


def test_cuda_ext_rejects_low_precision_without_fp32_master() -> None:
    pytest.importorskip("triton")
    layer = torch.nn.Linear(4, 4, bias=False).to(dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires FP32 parameters"):
        MuonSphere(
            layer.named_parameters(),
            kernel_backend="cuda_ext",
            use_fp32_master=False,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(("dout", "din"), [(32, 48), (48, 32)])
def test_triton_muonsphere_group_matches_torch(dout: int, din: int) -> None:
    torch.manual_seed(7)
    shape = (3, dout, din)
    weight = torch.randn(shape, device="cuda", dtype=torch.float32)
    grad = torch.randn_like(weight)
    momentum = torch.randn_like(weight)
    u = torch.nn.functional.normalize(
        torch.randn(3, dout, device="cuda"),
        dim=-1,
    )
    v = torch.nn.functional.normalize(
        torch.randn(3, din, device="cuda"),
        dim=-1,
    )
    radii = torch.rand(3, device="cuda") + 0.5
    learning_rate = torch.tensor([5e-4, 4e-4, 3e-4], device="cuda")
    beta = torch.tensor(0.95, device="cuda")
    kwargs = {
        "power_steps": 2,
        "msign_method": "simple",
        "msign_steps": 1,
        "eps": 1e-7,
        "nesterov": True,
    }

    expected = muonsphere_group_step_with_sigma(
        weight,
        grad,
        momentum,
        u,
        v,
        radii,
        learning_rate,
        beta,
        **kwargs,
    )
    actual = triton_muonsphere_group_step_with_sigma(
        weight,
        grad,
        momentum,
        u,
        v,
        radii,
        learning_rate,
        beta,
        **kwargs,
    )

    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            actual_tensor,
            expected_tensor,
            rtol=1e-6,
            atol=3e-7,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("scalar_lr", [False, True])
@pytest.mark.parametrize("noncontiguous_phi", [False, True])
def test_cuda_ext_sphere_retract_matches_formula(
    scalar_lr: bool,
    noncontiguous_phi: bool,
) -> None:
    torch.manual_seed(11)
    batch, dout, din = 3, 7, 11
    weight = torch.randn(batch, dout, din, device="cuda", dtype=torch.float32)
    if noncontiguous_phi:
        phi = torch.randn(batch, din, dout, device="cuda").transpose(1, 2)
        assert not phi.is_contiguous()
    else:
        phi = torch.randn_like(weight)
    radii = torch.rand(batch, device="cuda") + 0.5
    sigma = torch.tensor([1e-9, 0.7, 1.1], device="cuda")
    learning_rate = (
        torch.tensor(5e-4, device="cuda")
        if scalar_lr
        else torch.tensor([5e-4, 4e-4, 3e-4], device="cuda")
    )
    eps = 1e-7

    actual = cuda_ext_sphere_retract_update(
        weight,
        phi,
        radii,
        sigma,
        learning_rate,
        eps=eps,
    )
    lr = learning_rate.reshape(-1, 1, 1) if not scalar_lr else learning_rate
    expected = (
        weight * (radii / sigma.clamp_min(eps)).reshape(-1, 1, 1)
        - lr * radii.reshape(-1, 1, 1) * phi
    )

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=3e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_ext_sphere_retract_propagates_nan_sigma() -> None:
    weight = torch.ones(1, 3, 5, device="cuda", dtype=torch.float32)
    phi = torch.ones_like(weight)
    radii = torch.ones(1, device="cuda")
    sigma = torch.full((1,), float("nan"), device="cuda")
    learning_rate = torch.tensor(5e-4, device="cuda")

    actual = cuda_ext_sphere_retract_update(
        weight,
        phi,
        radii,
        sigma,
        learning_rate,
        eps=1e-7,
    )

    assert torch.isnan(actual).all()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices are required")
def test_cuda_ext_sphere_retract_uses_tensor_device() -> None:
    device = torch.device("cuda:1")
    weight = torch.randn(1, 3, 5, device=device, dtype=torch.float32)
    phi = torch.randn_like(weight)
    radii = torch.ones(1, device=device)
    sigma = torch.ones(1, device=device)
    learning_rate = torch.tensor(5e-4, device=device)

    with torch.cuda.device(0):
        actual = cuda_ext_sphere_retract_update(
            weight,
            phi,
            radii,
            sigma,
            learning_rate,
            eps=1e-7,
        )

    expected = weight - learning_rate * phi
    assert actual.device == device
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(("dout", "din"), [(32, 48), (48, 32)])
@pytest.mark.parametrize("msign_method", ["simple", "polar_express"])
def test_cuda_ext_muonsphere_group_matches_torch(
    dout: int,
    din: int,
    msign_method: str,
) -> None:
    torch.manual_seed(13)
    shape = (3, dout, din)
    weight = torch.randn(shape, device="cuda", dtype=torch.float32)
    grad = torch.randn_like(weight)
    momentum = torch.randn_like(weight)
    u = torch.nn.functional.normalize(torch.randn(3, dout, device="cuda"), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(3, din, device="cuda"), dim=-1)
    radii = torch.rand(3, device="cuda") + 0.5
    learning_rate = torch.tensor([5e-4, 4e-4, 3e-4], device="cuda")
    beta = torch.tensor(0.95, device="cuda")
    kwargs = {
        "power_steps": 2,
        "msign_method": msign_method,
        "msign_steps": 1,
        "eps": 1e-7,
        "nesterov": True,
    }

    expected = muonsphere_group_step_with_sigma(
        weight,
        grad,
        momentum,
        u,
        v,
        radii,
        learning_rate,
        beta,
        **kwargs,
    )
    actual = cuda_ext_muonsphere_group_step_with_sigma(
        weight,
        grad,
        momentum,
        u,
        v,
        radii,
        learning_rate,
        beta,
        **kwargs,
    )

    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            actual_tensor,
            expected_tensor,
            rtol=1e-6,
            atol=3e-7,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_ext_staged_optimizer_covers_cold_and_sphere_paths() -> None:
    torch.manual_seed(17)
    cold = torch.nn.Parameter(torch.zeros(8, 8, device="cuda", dtype=torch.bfloat16))
    sphere = torch.nn.Parameter(torch.randn(8, 8, device="cuda", dtype=torch.bfloat16))
    optimizer = StagedMuonSphere(
        [("cold.weight", cold), ("sphere.weight", sphere)],
        lr=5e-4,
        cold_lr=5e-4,
        sphere_threshold=1e-6,
        transition_steps=2,
        use_compile=False,
        kernel_backend="cuda_ext",
        split_qkv=False,
        split_gate_up=False,
        correction_power_steps=2,
        msign_method="polar_express",
        exclude_names=(),
        adamw_fallback=False,
        use_fp32_master=True,
        project_initial_weights=False,
    )
    cold.grad = torch.ones_like(cold)
    sphere.grad = torch.ones_like(sphere)

    optimizer.step()
    stats = optimizer.get_stats()

    assert stats["num_cold_muon_updates"] == 1
    assert stats["num_retractions"] == 1
    assert torch.isfinite(cold).all()
    assert torch.isfinite(sphere).all()
    state = optimizer.state_dict()
    restored = StagedMuonSphere(
        [("cold.weight", cold), ("sphere.weight", sphere)],
        lr=5e-4,
        cold_lr=5e-4,
        sphere_threshold=1e-6,
        transition_steps=2,
        use_compile=False,
        kernel_backend="cuda_ext",
        split_qkv=False,
        split_gate_up=False,
        correction_power_steps=2,
        msign_method="polar_express",
        exclude_names=(),
        adamw_fallback=False,
        use_fp32_master=True,
        project_initial_weights=False,
    )
    restored.load_state_dict(state)
    assert restored.state_dict()["state"].keys() == state["state"].keys()


def test_muonsphere_restores_global_matmul_precision() -> None:
    previous = torch.get_float32_matmul_precision()
    layer = torch.nn.Linear(8, 8, bias=False)
    optimizer = MuonSphere(
        layer.named_parameters(),
        use_compile=False,
        split_qkv=False,
        split_gate_up=False,
        power_steps=1,
        msign_method="simple",
        exclude_names=(),
        adamw_fallback=False,
        matmul_precision="high",
    )
    layer(torch.randn(2, 8)).square().mean().backward()
    optimizer.step()
    assert torch.get_float32_matmul_precision() == previous


def test_runtime_kernel_options_survive_old_checkpoint_load() -> None:
    source_layer = torch.nn.Linear(8, 8, bias=False)
    source = MuonSphere(
        source_layer.named_parameters(),
        use_compile=False,
        split_qkv=False,
        split_gate_up=False,
        power_steps=1,
        msign_method="simple",
        exclude_names=(),
        adamw_fallback=False,
    )
    state = source.state_dict()
    for group in state["param_groups"]:
        group.pop("kernel_backend")
        group.pop("matmul_precision")

    restored_layer = torch.nn.Linear(8, 8, bias=False)
    restored = MuonSphere(
        restored_layer.named_parameters(),
        use_compile=False,
        split_qkv=False,
        split_gate_up=False,
        power_steps=1,
        msign_method="simple",
        exclude_names=(),
        adamw_fallback=False,
        kernel_backend="torch",
        matmul_precision="high",
    )
    restored.load_state_dict(state)
    assert restored.param_groups[0]["kernel_backend"] == "torch"
    assert restored.param_groups[0]["matmul_precision"] == "high"
