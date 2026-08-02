from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only without Triton installed.
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _momentum_nesterov_kernel(
        grad,
        momentum,
        next_momentum,
        update_base,
        beta,
        element_count,
        NESTEROV: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < element_count
        grad_value = tl.load(grad + offsets, mask=mask).to(tl.float32)
        momentum_value = tl.load(momentum + offsets, mask=mask).to(tl.float32)
        beta_value = tl.load(beta).to(tl.float32)
        one_minus_beta = 1.0 - beta_value
        next_value = beta_value * momentum_value + one_minus_beta * grad_value
        if NESTEROV:
            update_value = beta_value * next_value + one_minus_beta * grad_value
        else:
            update_value = next_value
        tl.store(next_momentum + offsets, next_value, mask=mask)
        tl.store(update_base + offsets, update_value, mask=mask)


    @triton.jit
    def _sphere_retract_update_kernel(
        weight,
        phi,
        radii,
        sigma,
        learning_rate,
        output,
        element_count,
        matrix_size: tl.constexpr,
        DIN: tl.constexpr,
        PHI_STRIDE_BATCH: tl.constexpr,
        PHI_STRIDE_ROW: tl.constexpr,
        PHI_STRIDE_COL: tl.constexpr,
        LR_SCALAR: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < element_count
        matrix_index = offsets // matrix_size
        safe_matrix_index = tl.where(mask, matrix_index, 0)
        matrix_offset = offsets - matrix_index * matrix_size
        row_index = matrix_offset // DIN
        column_index = matrix_offset - row_index * DIN
        phi_offsets = (
            safe_matrix_index * PHI_STRIDE_BATCH
            + row_index * PHI_STRIDE_ROW
            + column_index * PHI_STRIDE_COL
        )
        radius = tl.load(radii + safe_matrix_index, mask=mask, other=0.0).to(tl.float32)
        sigma_value = tl.maximum(
            tl.load(sigma + safe_matrix_index, mask=mask, other=1.0).to(tl.float32),
            EPS,
        )
        if LR_SCALAR:
            lr_value = tl.load(learning_rate).to(tl.float32)
        else:
            lr_value = tl.load(
                learning_rate + safe_matrix_index,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        weight_value = tl.load(weight + offsets, mask=mask).to(tl.float32)
        phi_value = tl.load(phi + phi_offsets, mask=mask).to(tl.float32)
        next_weight = weight_value * (radius / sigma_value)
        next_weight -= lr_value * radius * phi_value
        tl.store(output + offsets, next_weight, mask=mask)


    @triton.jit
    def _ordinary_muon_update_kernel(
        weight,
        phi,
        learning_rate,
        output,
        element_count,
        matrix_size: tl.constexpr,
        DIN: tl.constexpr,
        PHI_STRIDE_BATCH: tl.constexpr,
        PHI_STRIDE_ROW: tl.constexpr,
        PHI_STRIDE_COL: tl.constexpr,
        LR_SCALAR: tl.constexpr,
        WEIGHT_DECAY: tl.constexpr,
        ADJUSTED_RATIO: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < element_count
        matrix_index = offsets // matrix_size
        matrix_offset = offsets - matrix_index * matrix_size
        row_index = matrix_offset // DIN
        column_index = matrix_offset - row_index * DIN
        phi_offsets = (
            matrix_index * PHI_STRIDE_BATCH
            + row_index * PHI_STRIDE_ROW
            + column_index * PHI_STRIDE_COL
        )
        if LR_SCALAR:
            lr_value = tl.load(learning_rate).to(tl.float32)
        else:
            lr_value = tl.load(learning_rate + matrix_index).to(tl.float32)
        weight_value = tl.load(weight + offsets, mask=mask).to(tl.float32)
        phi_value = tl.load(phi + phi_offsets, mask=mask).to(tl.float32)
        next_weight = weight_value * (1.0 - lr_value * WEIGHT_DECAY)
        next_weight -= lr_value * ADJUSTED_RATIO * phi_value
        tl.store(output + offsets, next_weight, mask=mask)


def is_triton_available() -> bool:
    return triton is not None


def _validate_cuda_batch(*tensors: torch.Tensor) -> None:
    if triton is None:
        raise RuntimeError("MuonSphere Triton backend requires the triton package")
    if not tensors:
        raise ValueError("at least one tensor is required")
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError("MuonSphere Triton backend requires CUDA tensors")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("MuonSphere Triton backend requires contiguous tensors")


def _momentum_update(
    grad: torch.Tensor,
    momentum: torch.Tensor,
    beta: torch.Tensor,
    *,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_cuda_batch(grad, momentum, beta)
    next_momentum = torch.empty_like(momentum, dtype=torch.float32)
    update_base = torch.empty_like(momentum, dtype=torch.float32)
    element_count = momentum.numel()
    grid = (triton.cdiv(element_count, 256),)
    _momentum_nesterov_kernel[grid](
        grad,
        momentum,
        next_momentum,
        update_base,
        beta,
        element_count=element_count,
        NESTEROV=nesterov,
        BLOCK_SIZE=256,
    )
    return next_momentum, update_base


def _sphere_retract_update(
    weight: torch.Tensor,
    phi: torch.Tensor,
    radii: torch.Tensor,
    sigma: torch.Tensor,
    learning_rate: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    _validate_cuda_batch(weight, radii, sigma, learning_rate)
    if not phi.is_cuda:
        raise ValueError("MuonSphere Triton backend requires CUDA tensors")
    output = torch.empty_like(weight, dtype=torch.float32)
    element_count = weight.numel()
    matrix_size = weight.shape[-2] * weight.shape[-1]
    grid = (triton.cdiv(element_count, 256),)
    _sphere_retract_update_kernel[grid](
        weight,
        phi,
        radii,
        sigma,
        learning_rate,
        output,
        element_count=element_count,
        matrix_size=matrix_size,
        DIN=weight.shape[-1],
        PHI_STRIDE_BATCH=phi.stride(0),
        PHI_STRIDE_ROW=phi.stride(1),
        PHI_STRIDE_COL=phi.stride(2),
        LR_SCALAR=learning_rate.numel() == 1,
        EPS=eps,
        BLOCK_SIZE=256,
    )
    return output


def _ordinary_update(
    weight: torch.Tensor,
    phi: torch.Tensor,
    learning_rate: torch.Tensor,
    *,
    weight_decay: float,
) -> torch.Tensor:
    _validate_cuda_batch(weight, learning_rate)
    if not phi.is_cuda:
        raise ValueError("MuonSphere Triton backend requires CUDA tensors")
    output = torch.empty_like(weight, dtype=torch.float32)
    element_count = weight.numel()
    matrix_size = weight.shape[-2] * weight.shape[-1]
    adjusted_ratio = 0.2 * float(max(weight.shape[-2], weight.shape[-1])) ** 0.5
    grid = (triton.cdiv(element_count, 256),)
    _ordinary_muon_update_kernel[grid](
        weight,
        phi,
        learning_rate,
        output,
        element_count=element_count,
        matrix_size=matrix_size,
        DIN=weight.shape[-1],
        PHI_STRIDE_BATCH=phi.stride(0),
        PHI_STRIDE_ROW=phi.stride(1),
        PHI_STRIDE_COL=phi.stride(2),
        LR_SCALAR=learning_rate.numel() == 1,
        WEIGHT_DECAY=weight_decay,
        ADJUSTED_RATIO=adjusted_ratio,
        BLOCK_SIZE=256,
    )
    return output


def triton_muonsphere_group_step_with_sigma(
    weight: torch.Tensor,
    grad: torch.Tensor,
    momentum: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    radii: torch.Tensor,
    learning_rate: torch.Tensor,
    beta: torch.Tensor,
    *,
    power_steps: int,
    msign_method: str,
    msign_steps: int | None,
    eps: float,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MuonSphere update with fused CUDA pointwise phases and cuBLAS GEMMs."""
    from .muonsphere_kernels import cached_power_iteration, matrix_sign

    next_momentum, update_base = _momentum_update(
        grad,
        momentum,
        beta,
        nesterov=nesterov,
    )
    sigma, next_u, next_v = cached_power_iteration(
        weight.float(),
        u.float(),
        v.float(),
        steps=power_steps,
        eps=eps,
    )
    grad_norm = torch.linalg.vector_norm(
        update_base,
        ord=2,
        dim=(-2, -1),
        keepdim=True,
    ).clamp_min(eps)
    phi = matrix_sign(
        update_base / grad_norm,
        method=msign_method,
        steps=msign_steps,
        eps=eps,
    ).float()
    next_weight = _sphere_retract_update(
        weight,
        phi,
        radii,
        sigma,
        learning_rate,
        eps=eps,
    )
    return next_weight, next_momentum, next_u, next_v, sigma


def triton_ordinary_muon_group_step(
    weight: torch.Tensor,
    grad: torch.Tensor,
    momentum: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    learning_rate: torch.Tensor,
    beta: torch.Tensor,
    *,
    weight_decay: float,
    msign_method: str,
    msign_steps: int | None,
    power_steps: int,
    eps: float,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cold-Muon update with fused CUDA pointwise phases and cuBLAS GEMMs."""
    from .muonsphere_kernels import cached_power_iteration, matrix_sign

    next_momentum, update_base = _momentum_update(
        grad,
        momentum,
        beta,
        nesterov=nesterov,
    )
    grad_norm = torch.linalg.vector_norm(
        update_base,
        ord=2,
        dim=(-2, -1),
        keepdim=True,
    ).clamp_min(eps)
    phi = matrix_sign(
        update_base / grad_norm,
        method=msign_method,
        steps=msign_steps,
        eps=eps,
    ).float()
    next_weight = _ordinary_update(
        weight,
        phi,
        learning_rate,
        weight_decay=weight_decay,
    )
    sigma, next_u, next_v = cached_power_iteration(
        next_weight,
        u.float(),
        v.float(),
        steps=power_steps,
        eps=eps,
    )
    return next_weight, next_momentum, next_u, next_v, sigma
