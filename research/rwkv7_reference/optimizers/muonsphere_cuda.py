from __future__ import annotations

import torch

from research.rwkv7_reference.rwkv7_cuda import _load_cuda_extension, _src

from .muonsphere_kernels import cached_power_iteration, matrix_sign
from .muonsphere_triton import _momentum_update, is_triton_available

_EXTENSION_NAME = "rwkv7_muonsphere_retract"
_loaded = False


def load_muonsphere_cuda_ext(*, verbose: bool = False) -> None:
    global _loaded
    if _loaded:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("MuonSphere CUDA extension requires CUDA")
    _load_cuda_extension(
        _EXTENSION_NAME,
        sources=_src(
            "rwkv7_muonsphere_retract.cpp",
            "rwkv7_muonsphere_retract.cu",
        ),
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-Xptxas=-O3",
            "--extra-device-vectorization",
        ],
        with_cuda=True,
        verbose=verbose,
        is_python_module=False,
    )
    _loaded = True


def cuda_ext_sphere_retract_update(
    weight: torch.Tensor,
    phi: torch.Tensor,
    radii: torch.Tensor,
    sigma: torch.Tensor,
    learning_rate: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    load_muonsphere_cuda_ext()
    return torch.ops.rwkv7_muonsphere_retract.sphere_retract(
        weight,
        phi,
        radii,
        sigma,
        learning_rate,
        eps,
    )


def cuda_ext_muonsphere_group_step_with_sigma(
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
    if not is_triton_available():
        raise RuntimeError("kernel_backend='cuda_ext' requires the triton package")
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
    next_weight = cuda_ext_sphere_retract_update(
        weight,
        phi,
        radii,
        sigma,
        learning_rate,
        eps=eps,
    )
    return next_weight, next_momentum, next_u, next_v, sigma
