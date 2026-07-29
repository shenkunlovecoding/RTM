from __future__ import annotations

from functools import lru_cache
from typing import Final

import torch
import torch.nn.functional as F


MATRIX_SIGN_COEFFICIENTS: Final[dict[str, list[tuple[float, float, float]]]] = {
    "simple": [(3.4445, -4.7750, 2.0315)],
    "quintic": [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ],
    "polar_express": [
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
        (1.8726, -1.2307, 0.3585),
        (1.8564, -1.2132, 0.3568),
        (1.8750, -1.2500, 0.3750),
    ],
    "polar_express_karpathy": [
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ],
}


def _normalize_last(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=eps)


def matrix_sign(
    x: torch.Tensor,
    *,
    method: str = "polar_express",
    steps: int | None = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Batched Newton-Schulz / Polar Express approximation of msign(x).

    Input is computed in FP32 for stability. For rectangular matrices, the
    iteration runs on the smaller Gram side and transposes back if needed.
    """
    if method not in MATRIX_SIGN_COEFFICIENTS:
        known = ", ".join(sorted(MATRIX_SIGN_COEFFICIENTS))
        raise ValueError(f"unknown matrix sign method {method!r}; expected one of {known}")

    original_dtype = x.dtype
    y = x.float()
    transposed = y.shape[-2] > y.shape[-1]
    if transposed:
        y = y.transpose(-2, -1)

    norm = torch.linalg.vector_norm(y, ord=2, dim=(-2, -1), keepdim=True).clamp_min(eps)
    y = y / norm

    coeffs = MATRIX_SIGN_COEFFICIENTS[method]
    if steps is not None:
        if steps < 1 or steps > len(coeffs):
            raise ValueError(f"steps must be in [1, {len(coeffs)}] for {method!r}")
        coeffs = coeffs[:steps]

    for a, b, c in coeffs:
        yy_t = y @ y.transpose(-2, -1)
        # baddbmm maps both polynomial stages to cuBLAS GEMM epilogues.  This
        # preserves the same Newton-Schulz polynomial while avoiding four
        # standalone pointwise CUDA launches per iteration.
        polynomial = torch.baddbmm(
            yy_t,
            yy_t,
            yy_t,
            beta=b,
            alpha=c,
        )
        y = torch.baddbmm(
            y,
            polynomial,
            y,
            beta=a,
            alpha=1.0,
        )

    if transposed:
        y = y.transpose(-2, -1)
    return y.to(original_dtype)


def cached_power_iteration(
    w: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    steps: int = 2,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate top singular triplet with BF16 matvecs and cached u/v."""
    w_bf16 = w.to(torch.bfloat16)
    u_work = u.to(torch.bfloat16)
    v_work = v.to(torch.bfloat16)
    for _ in range(steps):
        v_work = _normalize_last((w_bf16.transpose(-2, -1) @ u_work.unsqueeze(-1)).squeeze(-1), eps)
        u_work = _normalize_last((w_bf16 @ v_work.unsqueeze(-1)).squeeze(-1), eps)

    u_fp32 = u_work.float()
    v_fp32 = v_work.float()
    sigma = (
        u_fp32.unsqueeze(-2)
        @ w.float()
        @ v_fp32.unsqueeze(-1)
    ).squeeze(-1).squeeze(-1).abs().clamp_min(eps)
    return sigma, u_fp32, v_fp32


def muonsphere_group_step(
    w: torch.Tensor,
    grad: torch.Tensor,
    momentum: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    radii: torch.Tensor,
    lr: torch.Tensor,
    beta: torch.Tensor,
    *,
    power_steps: int,
    msign_method: str,
    msign_steps: int | None = None,
    eps: float,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure tensor update for one same-shape atomic matrix batch."""
    next_w, next_m, next_u, next_v, _next_sigma = muonsphere_group_step_with_sigma(
        w,
        grad,
        momentum,
        u,
        v,
        radii,
        lr,
        beta,
        power_steps=power_steps,
        msign_method=msign_method,
        msign_steps=msign_steps,
        eps=eps,
        nesterov=nesterov,
    )
    return next_w, next_m, next_u, next_v


def _momentum_update(
    grad: torch.Tensor,
    momentum: torch.Tensor,
    beta: torch.Tensor,
    *,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad_fp32 = grad.float()
    momentum_fp32 = momentum.float()
    momentum_fp32 = beta * momentum_fp32 + (1.0 - beta) * grad_fp32
    if nesterov:
        update_base = beta * momentum_fp32 + (1.0 - beta) * grad_fp32
    else:
        update_base = momentum_fp32
    return momentum_fp32, update_base


def _muon_update_from_sigma(
    w: torch.Tensor,
    update_base: torch.Tensor,
    radii: torch.Tensor,
    sigma: torch.Tensor,
    lr: torch.Tensor,
    *,
    msign_method: str,
    msign_steps: int | None,
    eps: float,
) -> torch.Tensor:
    w_fp32 = w.float()
    radii_view = radii.float().view(-1, 1, 1)
    w_fp32 = w_fp32 * (radii_view / sigma.float().view(-1, 1, 1).clamp_min(eps))

    grad_norm = torch.linalg.vector_norm(update_base, ord=2, dim=(-2, -1), keepdim=True).clamp_min(eps)
    m_hat = update_base / grad_norm
    phi = matrix_sign(m_hat, method=msign_method, steps=msign_steps, eps=eps).float()
    lr_view = lr.float()
    if lr_view.ndim > 0:
        lr_view = lr_view.view(-1, 1, 1)
    # Spectral-Sphere paper convention: lr is the shared base LR and R is the
    # spectral-muP scaler. Weight decay is intentionally absent for sphere
    # parameters; retraction controls the spectral radius instead.
    w_fp32 = w_fp32 - lr_view * radii_view * phi
    return w_fp32.to(w.dtype)


def ordinary_muon_group_step(
    w: torch.Tensor,
    grad: torch.Tensor,
    momentum: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    lr: torch.Tensor,
    beta: torch.Tensor,
    *,
    weight_decay: float,
    msign_method: str,
    msign_steps: int | None,
    power_steps: int,
    eps: float,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched ordinary Muon update with AdamW-RMS LR adjustment."""
    momentum_fp32, update_base = _momentum_update(grad, momentum, beta, nesterov=nesterov)
    grad_norm = torch.linalg.vector_norm(update_base, ord=2, dim=(-2, -1), keepdim=True).clamp_min(eps)
    phi = matrix_sign(update_base / grad_norm, method=msign_method, steps=msign_steps, eps=eps).float()
    adjusted_ratio = 0.2 * float(max(w.shape[-2], w.shape[-1])) ** 0.5
    lr_view = lr.float().view(-1, 1, 1)
    next_w = w.float() * (1.0 - lr_view * weight_decay)
    next_w = next_w - lr_view * adjusted_ratio * phi
    sigma, next_u, next_v = cached_power_iteration(
        next_w,
        u.float(),
        v.float(),
        steps=power_steps,
        eps=eps,
    )
    return next_w.to(w.dtype), momentum_fp32.to(momentum.dtype), next_u, next_v, sigma


def muonsphere_group_step_with_sigma(
    w: torch.Tensor,
    grad: torch.Tensor,
    momentum: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    radii: torch.Tensor,
    lr: torch.Tensor,
    beta: torch.Tensor,
    *,
    power_steps: int,
    msign_method: str,
    msign_steps: int | None = None,
    eps: float,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MuonSphere update with fresh spectral norm estimation."""
    momentum_fp32, update_base = _momentum_update(grad, momentum, beta, nesterov=nesterov)
    sigma, next_u, next_v = cached_power_iteration(
        w.float(),
        u.float(),
        v.float(),
        steps=power_steps,
        eps=eps,
    )
    next_w = _muon_update_from_sigma(
        w,
        update_base,
        radii,
        sigma,
        lr,
        msign_method=msign_method,
        msign_steps=msign_steps,
        eps=eps,
    )
    return next_w, momentum_fp32.to(momentum.dtype), next_u, next_v, sigma


def lazy_muonsphere_group_step(
    w: torch.Tensor,
    grad: torch.Tensor,
    momentum: torch.Tensor,
    sigma: torch.Tensor,
    radii: torch.Tensor,
    lr: torch.Tensor,
    beta: torch.Tensor,
    *,
    msign_method: str,
    msign_steps: int | None = None,
    eps: float,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MuonSphere update using cached spectral norm and no power iteration."""
    momentum_fp32, update_base = _momentum_update(grad, momentum, beta, nesterov=nesterov)
    next_w = _muon_update_from_sigma(
        w,
        update_base,
        radii,
        sigma,
        lr,
        msign_method=msign_method,
        msign_steps=msign_steps,
        eps=eps,
    )
    return next_w, momentum_fp32.to(momentum.dtype)


def compiled_muonsphere_group_step(
    *,
    power_steps: int,
    msign_method: str,
    msign_steps: int | None,
    eps: float,
    nesterov: bool,
):
    def fn(
        w: torch.Tensor,
        grad: torch.Tensor,
        momentum: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        radii: torch.Tensor,
        lr: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return muonsphere_group_step(
            w,
            grad,
            momentum,
            u,
            v,
            radii,
            lr,
            beta,
            power_steps=power_steps,
            msign_method=msign_method,
            msign_steps=msign_steps,
            eps=eps,
            nesterov=nesterov,
        )

    return torch.compile(fn, fullgraph=True, mode="max-autotune")


@lru_cache(maxsize=None)
def compiled_muonsphere_group_step_with_sigma(
    *,
    power_steps: int,
    msign_method: str,
    msign_steps: int | None,
    eps: float,
    nesterov: bool,
):
    def fn(
        w: torch.Tensor,
        grad: torch.Tensor,
        momentum: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        radii: torch.Tensor,
        lr: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return muonsphere_group_step_with_sigma(
            w,
            grad,
            momentum,
            u,
            v,
            radii,
            lr,
            beta,
            power_steps=power_steps,
            msign_method=msign_method,
            msign_steps=msign_steps,
            eps=eps,
            nesterov=nesterov,
        )

    return torch.compile(fn, fullgraph=True, mode="max-autotune")


@lru_cache(maxsize=None)
def compiled_lazy_muonsphere_group_step(
    *,
    msign_method: str,
    msign_steps: int | None,
    eps: float,
    nesterov: bool,
):
    def fn(
        w: torch.Tensor,
        grad: torch.Tensor,
        momentum: torch.Tensor,
        sigma: torch.Tensor,
        radii: torch.Tensor,
        lr: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return lazy_muonsphere_group_step(
            w,
            grad,
            momentum,
            sigma,
            radii,
            lr,
            beta,
            msign_method=msign_method,
            msign_steps=msign_steps,
            eps=eps,
            nesterov=nesterov,
        )

    return torch.compile(fn, fullgraph=True, mode="max-autotune")
