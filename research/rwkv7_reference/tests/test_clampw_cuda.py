from __future__ import annotations

import pytest
import torch


def _reference_clampw(inputs: list[torch.Tensor]) -> torch.Tensor:
    r, w, k, v, a, b = inputs
    batch, timesteps, heads, head_size = r.shape
    state = torch.zeros(
        batch,
        heads,
        head_size,
        head_size,
        device=r.device,
        dtype=torch.float32,
    )
    outputs = []
    for timestep in range(timesteps):
        rt, wt, kt, vt, at, bt = [
            tensor[:, timestep].float() for tensor in (r, w, k, v, a, b)
        ]
        decay = torch.exp(-0.6065306597 * torch.sigmoid(wt))
        state_a = torch.einsum("bhij,bhj->bhi", state, at)
        state = (
            state * decay.unsqueeze(-2)
            + state_a.unsqueeze(-1) * bt.unsqueeze(-2)
            + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        )
        outputs.append(torch.einsum("bhij,bhj->bhi", state, rt))
    return torch.stack(outputs, dim=1).to(torch.bfloat16)


def _reference_clampw_state(
    inputs: list[torch.Tensor],
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r, w, k, v, a, b = inputs
    state = initial_state.float()
    outputs = []
    for timestep in range(r.shape[1]):
        rt, wt, kt, vt, at, bt = [
            tensor[:, timestep].float() for tensor in (r, w, k, v, a, b)
        ]
        decay = torch.exp(-0.6065306597 * torch.sigmoid(wt))
        state_a = torch.einsum("bhij,bhj->bhi", state, at)
        state = (
            state * decay.unsqueeze(-2)
            + state_a.unsqueeze(-1) * bt.unsqueeze(-2)
            + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        )
        outputs.append(torch.einsum("bhij,bhj->bhi", state, rt))
    return torch.stack(outputs, dim=1).to(torch.bfloat16), state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_clampw_high_and_forward_only_match_baseline() -> None:
    from research.rwkv7_reference import rwkv7_cuda

    batch, timesteps, heads, head_size = 1, 80, 1, 64
    rwkv7_cuda.load_rwkv7_cuda(
        head_size=head_size,
        chunk_len=64,
        clampw_variant="baseline",
        clampw_replay_backward=True,
    )
    torch.manual_seed(17)
    inputs = [
        torch.randn(
            batch,
            timesteps,
            heads,
            head_size,
            device="cuda",
            dtype=torch.bfloat16,
        )
        * 1e-3
        for _ in range(6)
    ]
    r, w, k, v, a, b = inputs
    baseline_y = torch.empty_like(v)
    high_y = torch.empty_like(v)
    checkpoint_count = (timesteps + 64 - 1) // 64
    baseline_s = torch.empty(
        batch,
        heads,
        checkpoint_count,
        head_size,
        head_size,
        device="cuda",
    )
    high_s = torch.empty_like(baseline_s)
    baseline_sa = torch.empty(batch, timesteps, heads, head_size, device="cuda")
    high_sa = torch.empty_like(baseline_sa)
    torch.ops.rwkv7_clampw.forward(r, w, k, v, a, b, baseline_y, baseline_s, baseline_sa)
    torch.ops.rwkv7_clampw.forward_high(r, w, k, v, a, b, high_y, high_s, high_sa)
    torch.testing.assert_close(high_y, baseline_y, rtol=1e-2, atol=1e-6)
    torch.testing.assert_close(high_s, baseline_s, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(high_sa, baseline_sa, rtol=1e-6, atol=1e-7)

    dy = torch.randn_like(v) * 1e-3
    baseline_grads = [torch.empty_like(x) for x in inputs]
    high_grads = [torch.empty_like(x) for x in inputs]
    torch.ops.rwkv7_clampw.backward(
        r, w, k, v, a, b, dy, baseline_s, baseline_sa, *baseline_grads
    )
    torch.ops.rwkv7_clampw.backward_high(
        r, w, k, v, a, b, dy, high_s, high_sa, *high_grads
    )
    for high_grad, baseline_grad in zip(high_grads, baseline_grads, strict=True):
        torch.testing.assert_close(high_grad, baseline_grad, rtol=1e-5, atol=1e-7)

    reference_inputs = [x.detach().clone().requires_grad_() for x in inputs]
    reference_y = _reference_clampw(reference_inputs)
    reference_grads = torch.autograd.grad(reference_y, reference_inputs, dy)
    torch.testing.assert_close(baseline_y, reference_y, rtol=1e-2, atol=1e-6)

    replay_inputs = [
        x.detach()
        .clone()
        .view(batch, timesteps, heads * head_size)
        .requires_grad_()
        for x in inputs
    ]
    replay_y = rwkv7_cuda.clampw(*replay_inputs, head_size=head_size)
    replay_grads = torch.autograd.grad(
        replay_y,
        replay_inputs,
        dy.view_as(replay_y),
    )
    torch.testing.assert_close(
        replay_y.view_as(reference_y),
        reference_y,
        rtol=1e-2,
        atol=1e-6,
    )
    for replay_grad, reference_grad in zip(
        replay_grads,
        reference_grads,
        strict=True,
    ):
        torch.testing.assert_close(
            replay_grad.view_as(reference_grad),
            reference_grad,
            rtol=2e-2,
            atol=1e-6,
        )

    baseline_nograd = torch.empty_like(v)
    high_nograd = torch.empty_like(v)
    torch.ops.rwkv7_clampw.forward_nograd(r, w, k, v, a, b, baseline_nograd)
    torch.ops.rwkv7_clampw.forward_nograd_high(r, w, k, v, a, b, high_nograd)
    torch.testing.assert_close(baseline_nograd, baseline_y, rtol=1e-2, atol=1e-6)
    torch.testing.assert_close(high_nograd, baseline_y, rtol=1e-2, atol=1e-6)

    flat_inputs = [x.view(batch, timesteps, heads * head_size) for x in inputs]
    with torch.no_grad():
        wrapper_nograd = rwkv7_cuda.clampw(*flat_inputs, head_size=head_size)
    torch.testing.assert_close(
        wrapper_nograd.view_as(baseline_y),
        baseline_y,
        rtol=1e-2,
        atol=1e-6,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_clampw_state_matches_reference_and_high_variant() -> None:
    from research.rwkv7_reference import rwkv7_cuda

    batch, timesteps, heads, head_size = 2, 17, 2, 64
    rwkv7_cuda.load_rwkv7_cuda(
        head_size=head_size,
        chunk_len=64,
        clampw_variant="baseline",
        clampw_replay_backward=True,
    )
    torch.manual_seed(29)
    inputs = [
        (
            torch.randn(
                batch,
                timesteps,
                heads,
                head_size,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        ).contiguous()
        for _ in range(6)
    ]
    initial_state = (
        torch.randn(
            batch,
            heads,
            head_size,
            head_size,
            device="cuda",
            dtype=torch.float32,
        )
        * 0.01
    ).contiguous()
    expected_y, expected_state = _reference_clampw_state(inputs, initial_state)
    baseline_y = torch.empty_like(inputs[0])
    baseline_state = torch.empty_like(initial_state)
    high_y = torch.empty_like(inputs[0])
    high_state = torch.empty_like(initial_state)

    torch.ops.rwkv7_clampw.forward_nograd_state(
        *inputs,
        initial_state,
        baseline_y,
        baseline_state,
    )
    torch.ops.rwkv7_clampw.forward_nograd_state_high(
        *inputs,
        initial_state,
        high_y,
        high_state,
    )
    torch.testing.assert_close(
        baseline_y,
        expected_y,
        rtol=1e-2,
        atol=5e-5,
    )
    torch.testing.assert_close(
        baseline_state,
        expected_state,
        rtol=1e-3,
        atol=5e-5,
    )
    torch.testing.assert_close(high_y, baseline_y, rtol=1e-2, atol=5e-5)
    torch.testing.assert_close(
        high_state,
        baseline_state,
        rtol=1e-5,
        atol=1e-6,
    )
