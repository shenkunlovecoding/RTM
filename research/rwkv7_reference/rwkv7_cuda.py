from __future__ import annotations

from pathlib import Path
import os
import time

import torch
from torch.utils.cpp_extension import load


_CUDA_DIR = Path(__file__).resolve().parent / "cuda"
_LOADED = False
_LOADED_CHUNK_LEN: int | None = None
_CLAMPW_VARIANT = "baseline"
_CLAMPW_REPLAY_BACKWARD = False


def _src(*names: str) -> list[str]:
    return [str(_CUDA_DIR / name) for name in names]


def _clear_stale_extension_lock(name: str, stale_seconds: float = 60.0) -> None:
    """Recover an interrupted torch extension build without masking active builds."""
    lock = Path(torch.utils.cpp_extension.get_default_build_root()) / name / "lock"
    if not lock.exists():
        return
    try:
        age = time.time() - lock.stat().st_mtime
        if age < stale_seconds:
            return
        active = False
        proc_root = Path("/proc")
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                command = (entry / "cmdline").read_bytes().decode(errors="ignore")
            except OSError:
                continue
            if any(tool in command for tool in ("nvcc", "ninja", "cc1plus", "c++")):
                active = True
                break
        if not active:
            backup = Path("/tmp") / f"{name}.stale-lock.{os.getpid()}"
            lock.replace(backup)
    except FileNotFoundError:
        return


def _load_cuda_extension(name: str, **kwargs) -> None:
    """Load one extension after a just-in-time stale-lock check."""

    _clear_stale_extension_lock(name)
    load(name=name, **kwargs)


def load_rwkv7_cuda(
    head_size: int = 64,
    chunk_len: int = 16,
    verbose: bool = False,
    clampw_variant: str = "baseline",
    clampw_replay_backward: bool = False,
) -> None:
    """Compile official RWKV-v7 train_temp fused kernels once."""

    global _CLAMPW_REPLAY_BACKWARD, _CLAMPW_VARIANT, _LOADED, _LOADED_CHUNK_LEN
    if not torch.cuda.is_available():
        raise RuntimeError("RWKV7 CUDA backend requested, but torch.cuda.is_available() is false")
    if head_size != 64:
        raise ValueError("official train_temp fused bf16 path currently assumes head_size == 64")
    if chunk_len < 1:
        raise ValueError("cuda_chunk_len must be positive")
    if clampw_variant not in {"baseline", "high"}:
        raise ValueError("cuda_clampw_variant must be 'baseline' or 'high'")
    if clampw_replay_backward and chunk_len != 64:
        raise ValueError("cuda_clampw_replay_backward currently requires cuda_chunk_len=64")
    if clampw_replay_backward and clampw_variant != "baseline":
        raise ValueError("cuda_clampw_replay_backward currently requires cuda_clampw_variant='baseline'")
    if _LOADED:
        if (
            _LOADED_CHUNK_LEN != chunk_len
            or _CLAMPW_VARIANT != clampw_variant
            or _CLAMPW_REPLAY_BACKWARD != clampw_replay_backward
        ):
            raise RuntimeError(
                "RWKV7 CUDA is already loaded with "
                f"chunk_len={_LOADED_CHUNK_LEN}, clampw_variant={_CLAMPW_VARIANT}, "
                f"clampw_replay_backward={_CLAMPW_REPLAY_BACKWARD}"
            )
        return

    flags = [
        "-res-usage",
        f"-D_N_={head_size}",
        f"-D_CHUNK_LEN_={chunk_len}",
        "--use_fast_math",
        "-O3",
        "-Xptxas -O3",
        "--extra-device-vectorization",
    ]
    common_cuda = ["-res-usage", "--use_fast_math", "-O3", "-Xptxas -O3", "--extra-device-vectorization"]

    _load_cuda_extension(
        name="rwkv7_clampw",
        sources=_src("rwkv7_clampw.cu", "rwkv7_clampw.cpp"),
        is_python_module=False,
        verbose=verbose,
        extra_cuda_cflags=flags,
    )
    _load_cuda_extension(
        name="rwkv7_cmix_bf16_v5",
        sources=_src("rwkv7_cmix_bf16_v5.cpp", "rwkv7_cmix_bf16_v5.cu"),
        extra_cflags=["-O3"],
        extra_cuda_cflags=common_cuda,
        is_python_module=False,
        verbose=verbose,
    )
    _load_cuda_extension(
        name="rwkv7_tmix_mix6_bf16_v5",
        sources=_src("rwkv7_tmix_mix6_bf16_v5.cpp", "rwkv7_tmix_mix6_bf16_v5.cu"),
        extra_cflags=["-O3"],
        extra_cuda_cflags=common_cuda,
        is_python_module=False,
        verbose=verbose,
    )
    _load_cuda_extension(
        name="rwkv7_tmix_kk_pre_bf16_v5",
        sources=_src("rwkv7_tmix_kk_pre_bf16_v5.cpp", "rwkv7_tmix_kk_pre_bf16_v5.cu"),
        extra_cflags=["-O3"],
        extra_cuda_cflags=common_cuda,
        is_python_module=False,
        verbose=verbose,
    )
    _load_cuda_extension(
        name="rwkv7_tmix_lnx_rkvres_xg_bf16_v1",
        sources=_src("rwkv7_tmix_lnx_rkvres_xg_bf16_v1.cpp", "rwkv7_tmix_lnx_rkvres_xg_bf16_v1.cu"),
        extra_cflags=["-O3"],
        extra_cuda_cflags=common_cuda,
        is_python_module=False,
        verbose=verbose,
    )
    _load_cuda_extension(
        name="rwkv7_tmix_a_gate_bf16",
        sources=_src("rwkv7_tmix_a_gate_bf16.cpp", "rwkv7_tmix_a_gate_bf16.cu"),
        extra_cflags=["-O3"],
        extra_cuda_cflags=common_cuda,
        is_python_module=False,
        verbose=verbose,
    )
    _load_cuda_extension(
        name="rwkv7_tmix_vres_gate_bf16_v1",
        sources=_src("rwkv7_tmix_vres_gate_bf16_v1.cpp", "rwkv7_tmix_vres_gate_bf16_v1.cu"),
        extra_cflags=["-O3"],
        extra_cuda_cflags=common_cuda,
        is_python_module=False,
        verbose=verbose,
    )
    _register_autograd()
    _LOADED_CHUNK_LEN = chunk_len
    _CLAMPW_VARIANT = clampw_variant
    _CLAMPW_REPLAY_BACKWARD = clampw_replay_backward
    _LOADED = True


def _chunk_len() -> int:
    if _LOADED_CHUNK_LEN is None:
        raise RuntimeError("load_rwkv7_cuda must run before clampw")
    return _LOADED_CHUNK_LEN


class RWKV7ClampW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, w, k, v, a, b):
        batch, timesteps, heads, head_size = r.shape
        chunk_len = _chunk_len()
        assert all(i.dtype == torch.bfloat16 for i in [r, w, k, v, a, b])
        assert all(i.is_contiguous() for i in [r, w, k, v, a, b])
        y = torch.empty_like(v)
        checkpoint_count = (timesteps + chunk_len - 1) // chunk_len
        s = torch.empty(batch, heads, checkpoint_count, head_size, head_size, dtype=torch.float32, device=w.device)
        ctx.replay_backward = _CLAMPW_REPLAY_BACKWARD
        if _CLAMPW_REPLAY_BACKWARD:
            torch.ops.rwkv7_clampw.forward_replay(r, w, k, v, a, b, y, s)
            ctx.save_for_backward(r, w, k, v, a, b, s)
            return y
        sa = torch.empty(batch, timesteps, heads, head_size, dtype=torch.float32, device=w.device)
        op = (
            torch.ops.rwkv7_clampw.forward_high
            if _CLAMPW_VARIANT == "high"
            else torch.ops.rwkv7_clampw.forward
        )
        op(r, w, k, v, a, b, y, s, sa)
        ctx.save_for_backward(r, w, k, v, a, b, s, sa)
        return y

    @staticmethod
    def backward(ctx, dy):
        assert dy.dtype == torch.bfloat16
        if ctx.replay_backward:
            r, w, k, v, a, b, s = ctx.saved_tensors
            batch, _, heads, head_size = r.shape
            chunk_len = _chunk_len()
            micro_checkpoints = (chunk_len + 15) // 16
            anchors = torch.empty(
                batch,
                heads,
                micro_checkpoints,
                head_size,
                head_size,
                dtype=torch.float32,
                device=r.device,
            )
            sa_work = torch.empty(
                batch,
                heads,
                chunk_len,
                head_size,
                dtype=torch.float32,
                device=r.device,
            )
            dr, dw, dk, dv, da, db = [
                torch.empty_like(x) for x in [r, w, k, v, a, b]
            ]
            torch.ops.rwkv7_clampw.backward_replay(
                r,
                w,
                k,
                v,
                a,
                b,
                dy.contiguous(),
                s,
                anchors,
                sa_work,
                dr,
                dw,
                dk,
                dv,
                da,
                db,
            )
            return dr, dw, dk, dv, da, db
        r, w, k, v, a, b, s, sa = ctx.saved_tensors
        dr, dw, dk, dv, da, db = [torch.empty_like(x) for x in [r, w, k, v, a, b]]
        op = (
            torch.ops.rwkv7_clampw.backward_high
            if _CLAMPW_VARIANT == "high"
            else torch.ops.rwkv7_clampw.backward
        )
        op(r, w, k, v, a, b, dy.contiguous(), s, sa, dr, dw, dk, dv, da, db)
        return dr, dw, dk, dv, da, db


def clampw(r, w, k, v, a, b, head_size: int = 64):
    batch, timesteps, channels = r.shape
    tensors = [i.contiguous().view(batch, timesteps, channels // head_size, head_size) for i in [r, w, k, v, a, b]]
    if not torch.is_grad_enabled():
        y = torch.empty_like(tensors[3])
        op = (
            torch.ops.rwkv7_clampw.forward_nograd_high
            if _CLAMPW_VARIANT == "high"
            else torch.ops.rwkv7_clampw.forward_nograd
        )
        op(*tensors, y)
        return y.view(batch, timesteps, channels)
    return RWKV7ClampW.apply(*tensors).view(batch, timesteps, channels)


def clampw_state(r, w, k, v, a, b, initial_state, head_size: int = 64):
    """Inference-only sequence recurrence with an explicit FP32 state."""

    if torch.is_grad_enabled():
        raise RuntimeError("clampw_state is inference-only; use torch.no_grad()")
    batch, timesteps, channels = r.shape
    heads = channels // head_size
    expected_state = (batch, heads, head_size, head_size)
    if initial_state.shape != expected_state:
        raise ValueError(
            f"initial_state must have shape {expected_state}, "
            f"got {tuple(initial_state.shape)}"
        )
    if initial_state.dtype != torch.float32:
        raise TypeError(
            f"initial_state must be float32, got {initial_state.dtype}"
        )
    if not initial_state.is_cuda:
        raise ValueError("initial_state must be a CUDA tensor")

    tensors = [
        value.contiguous().view(batch, timesteps, heads, head_size)
        for value in (r, w, k, v, a, b)
    ]
    y = torch.empty_like(tensors[3])
    final_state = torch.empty_like(initial_state)
    op = (
        torch.ops.rwkv7_clampw.forward_nograd_state_high
        if _CLAMPW_VARIANT == "high"
        else torch.ops.rwkv7_clampw.forward_nograd_state
    )
    op(*tensors, initial_state.contiguous(), y, final_state)
    return y.view(batch, timesteps, channels), final_state


class CmixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, x_k, key_weight, value_weight):
        out, mixed, act = torch.ops.rwkv7_cmix_bf16_v5.forward(
            x.contiguous(),
            x_k.contiguous(),
            key_weight.contiguous(),
            value_weight.contiguous(),
        )
        ctx.save_for_backward(x, x_k, key_weight, value_weight, mixed, act)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, x_k, key_weight, value_weight, mixed, act = ctx.saved_tensors
        grad_x, grad_x_k, grad_key_weight, grad_value_weight = torch.ops.rwkv7_cmix_bf16_v5.backward(
            grad_out.contiguous(),
            x,
            x_k,
            key_weight,
            value_weight,
            mixed,
            act,
        )
        return grad_x, grad_x_k, grad_key_weight, grad_value_weight


def cmix(x, x_k, key_weight, value_weight):
    return CmixFn.apply(x, x_k, key_weight, value_weight)


def mix6(x, x_r, x_w, x_k, x_v, x_a, x_g):
    return tuple(
        torch.ops.rwkv7_tmix_mix6_bf16_v5.forward(
            x.contiguous(),
            x_r.contiguous(),
            x_w.contiguous(),
            x_k.contiguous(),
            x_v.contiguous(),
            x_a.contiguous(),
            x_g.contiguous(),
        )
    )


def kk_pre(k, k_k, a, k_a):
    outs = torch.ops.rwkv7_tmix_kk_pre_bf16_v5.forward(
        k.contiguous(),
        k_k.contiguous(),
        a.contiguous(),
        k_a.contiguous(),
        64,
    )
    return outs[0], outs[1], outs[2]


def lnx_rkvres_xg(x, r, k, v, r_k, weight, bias, g):
    return torch.ops.rwkv7_tmix_lnx_rkvres_xg_bf16_v1.forward(
        x.contiguous(),
        r.contiguous(),
        k.contiguous(),
        v.contiguous(),
        r_k.contiguous(),
        weight.contiguous(),
        bias.contiguous(),
        g.contiguous(),
    )[0]


def a_gate(a0, a12):
    return torch.ops.rwkv7_tmix_a_gate_bf16.forward(a0.contiguous(), a12.contiguous())


def vres_gate(v, v_first, v0, v12):
    return torch.ops.rwkv7_tmix_vres_gate_bf16_v1.forward(
        v.contiguous(),
        v_first.contiguous(),
        v0.contiguous(),
        v12.contiguous(),
    )


def _register_autograd() -> None:
    def save_all(ctx, inputs, output):
        del output
        ctx.save_for_backward(*inputs)

    def mix6_backward(ctx, grads):
        return tuple(torch.ops.rwkv7_tmix_mix6_bf16_v5.backward(*[g.contiguous() for g in grads], *ctx.saved_tensors))

    def kk_pre_setup(ctx, inputs, output):
        k, k_k, a, k_a, _head_size = inputs
        ctx.save_for_backward(k, k_k, a, k_a, output[3])

    def kk_pre_backward(ctx, grads):
        k, k_k, a, k_a, inv_d = ctx.saved_tensors
        return tuple(
            torch.ops.rwkv7_tmix_kk_pre_bf16_v5.backward(
                grads[0].contiguous(),
                grads[1].contiguous(),
                grads[2].contiguous(),
                k,
                k_k,
                a,
                k_a,
                inv_d,
                64,
            )
        ) + (None,)

    def lnx_setup(ctx, inputs, output):
        x, r, k, v, r_k, weight, bias, g = inputs
        ctx.save_for_backward(x, r, k, v, r_k, weight, bias, g, output[1], output[2])

    def lnx_backward(ctx, grads):
        x, r, k, v, r_k, weight, bias, g, mean, rstd = ctx.saved_tensors
        return tuple(
            torch.ops.rwkv7_tmix_lnx_rkvres_xg_bf16_v1.backward(
                grads[0].contiguous(),
                x,
                r,
                k,
                v,
                r_k,
                weight,
                bias,
                g,
                mean,
                rstd,
            )
        )

    def a_setup(ctx, inputs, output):
        del output
        ctx.save_for_backward(*inputs)

    def a_backward(ctx, grad_out):
        a0, a12 = ctx.saved_tensors
        return tuple(torch.ops.rwkv7_tmix_a_gate_bf16.backward(grad_out.contiguous(), a0, a12))

    def vres_setup(ctx, inputs, output):
        del output
        ctx.save_for_backward(*inputs)

    def vres_backward(ctx, grad_out):
        v, v_first, v0, v12 = ctx.saved_tensors
        grad_v, grad_v_first, grad_pre = torch.ops.rwkv7_tmix_vres_gate_bf16_v1.backward(
            grad_out.contiguous(),
            v,
            v_first,
            v0,
            v12,
        )
        return grad_v, grad_v_first, grad_pre.sum(dim=(0, 1), keepdim=True).to(v0.dtype), grad_pre.to(v12.dtype)

    registrations = [
        ("rwkv7_tmix_mix6_bf16_v5::forward", mix6_backward, save_all),
        ("rwkv7_tmix_kk_pre_bf16_v5::forward", kk_pre_backward, kk_pre_setup),
        ("rwkv7_tmix_lnx_rkvres_xg_bf16_v1::forward", lnx_backward, lnx_setup),
        ("rwkv7_tmix_a_gate_bf16::forward", a_backward, a_setup),
        ("rwkv7_tmix_vres_gate_bf16_v1::forward", vres_backward, vres_setup),
    ]
    for name, backward, setup_context in registrations:
        try:
            torch.library.register_autograd(name, backward, setup_context=setup_context)
        except RuntimeError as exc:
            if "already has an autograd kernel" not in str(exc):
                raise
