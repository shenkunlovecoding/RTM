########################################################################################################
# Minimal RWKV-7 x070 core extracted from BlinkDL/RWKV-LM RWKV-v7/train_temp.
#
# This file intentionally keeps the official train_temp math, parameter names, and initialization style,
# while replacing fused CUDA kernels / Lightning / DeepSpeed with a pure PyTorch reference path.
########################################################################################################

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .rwkv7_engram import EngramConfig, RWKV7Engram
except ImportError:
    from rwkv7_engram import EngramConfig, RWKV7Engram


@dataclass
class RWKV7Config:
    vocab_size: int
    n_layer: int = 6
    n_embd: int = 512
    ctx_len: int = 1024
    head_size: int = 64
    dim_att: int | None = None
    dim_ffn: int | None = None
    lora_rank_style: str = "official"
    backend: str = "torch"
    cuda_chunk_len: int = 16
    cuda_clampw_variant: str = "baseline"
    cuda_clampw_replay_backward: bool = False
    norm_type: str = "layernorm"
    value_residual_mode: str = "native"
    engram: EngramConfig | None = None

    def __post_init__(self) -> None:
        if self.dim_att is None:
            self.dim_att = self.n_embd
        if self.dim_ffn is None:
            self.dim_ffn = int((self.n_embd * 3.5) // 32 * 32)
        assert self.dim_att is not None
        assert self.dim_ffn is not None
        if self.backend not in {"torch", "cuda"}:
            raise ValueError(f"unknown backend: {self.backend}")
        if self.cuda_clampw_variant not in {"baseline", "high"}:
            raise ValueError("cuda_clampw_variant must be 'baseline' or 'high'")
        if self.cuda_clampw_replay_backward and self.cuda_chunk_len != 64:
            raise ValueError("cuda_clampw_replay_backward currently requires cuda_chunk_len=64")
        if self.cuda_clampw_replay_backward and self.cuda_clampw_variant != "baseline":
            raise ValueError("cuda_clampw_replay_backward currently requires cuda_clampw_variant='baseline'")
        if self.norm_type not in {"layernorm", "rmsnorm"}:
            raise ValueError(f"unknown norm_type: {self.norm_type}")
        if self.value_residual_mode not in {"native", "attnres"}:
            raise ValueError(f"unknown value_residual_mode: {self.value_residual_mode}")
        assert self.n_embd % 32 == 0
        assert self.dim_att % self.head_size == 0
        assert self.dim_att == self.n_embd, "train_temp x070 assumes dim_att == n_embd"
        if self.engram is not None:
            self.engram.validate(n_layer=self.n_layer)


def _ortho_init(x: torch.Tensor, scale: float) -> torch.Tensor:
    with torch.no_grad():
        shape = x.shape
        if len(shape) == 2:
            gain = math.sqrt(shape[0] / shape[1]) if shape[0] > shape[1] else 1.0
            nn.init.orthogonal_(x, gain=gain * scale)
        elif len(shape) == 3:
            gain = math.sqrt(shape[1] / shape[2]) if shape[1] > shape[2] else 1.0
            for i in range(shape[0]):
                nn.init.orthogonal_(x[i], gain=gain * scale)
        else:
            raise ValueError(f"unsupported shape for orthogonal init: {shape}")
    return x


def _official_rank(c: int, multiplier: float) -> int:
    return max(32, int(round((multiplier * (c**0.5)) / 32) * 32))


def _lora_ranks(c: int, style: str) -> tuple[int, int, int, int]:
    if style == "official":
        return _official_rank(c, 2.5), _official_rank(c, 2.5), _official_rank(c, 1.7), _official_rank(c, 5.0)
    if style == "simplified":
        return 8, 8, 8, 8
    raise ValueError(f"unknown lora_rank_style: {style}")


# PyTorch provides the maintained implementation.  Keep this name as a small
# compatibility alias for the RTM prototype and older local callers.
RMSNorm = nn.RMSNorm


def rwkv7_recurrence(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    head_size: int,
    return_state: bool = False,
    return_all_states: bool = False,
    initial_state: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for the RWKV-7 recurrent attention kernel.

    Inputs are [B, T, C]. This follows the official demo slow path:
    state = state * exp(-exp(w)) + state @ a @ b + v @ k
    out = state @ r

    ``return_all_states`` returns the recurrent state at every timestep
    [B, T, H, N, N] in a single pass (the final state is the last slice).
    This is bit-identical to running the recurrence on each prefix separately,
    because the update is strictly causal.
    """

    orig_dtype = r.dtype
    bsz, timesteps, channels = r.shape
    n_head = channels // head_size
    r = r.view(bsz, timesteps, n_head, head_size).float()
    w = torch.exp(-torch.exp(w.view(bsz, timesteps, n_head, head_size).float()))
    k = k.view(bsz, timesteps, n_head, head_size).float()
    v = v.view(bsz, timesteps, n_head, head_size).float()
    a = a.view(bsz, timesteps, n_head, head_size).float()
    b = b.view(bsz, timesteps, n_head, head_size).float()

    out = torch.empty((bsz, timesteps, n_head, head_size), device=r.device, dtype=torch.float32)
    expected_state = (bsz, n_head, head_size, head_size)
    if initial_state is None:
        state = torch.zeros(expected_state, device=r.device, dtype=torch.float32)
    else:
        if initial_state.shape != expected_state:
            raise ValueError(
                f"initial_state must have shape {expected_state}, "
                f"got {tuple(initial_state.shape)}"
            )
        state = initial_state.to(device=r.device, dtype=torch.float32)
    all_states: list[torch.Tensor] | None = [] if return_all_states else None

    for t in range(timesteps):
        kk = k[:, t].view(bsz, n_head, 1, head_size)
        rr = r[:, t].view(bsz, n_head, head_size, 1)
        vv = v[:, t].view(bsz, n_head, head_size, 1)
        aa = a[:, t].view(bsz, n_head, head_size, 1)
        bb = b[:, t].view(bsz, n_head, 1, head_size)
        state = state * w[:, t, :, None, :] + state @ aa @ bb + vv @ kk
        if all_states is not None:
            all_states.append(state)
        out[:, t] = (state @ rr).view(bsz, n_head, head_size)

    out = out.view(bsz, timesteps, channels).to(dtype=orig_dtype)
    if return_all_states:
        # [B, T, H, N, N]; final state == all_states[:, -1]
        return out, torch.stack(all_states, dim=1)
    if return_state:
        return out, state
    return out


class RWKV7TimeMix(nn.Module):
    def __init__(self, config: RWKV7Config, layer_id: int):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.capture_state = False
        self.capture_all_states = False
        self.last_state: torch.Tensor | None = None
        self.all_states: torch.Tensor | None = None
        self.head_size = config.head_size
        self.n_head = config.dim_att // self.head_size
        h = self.n_head
        n = self.head_size
        c = config.n_embd

        with torch.no_grad():
            ratio_0_to_1 = (
                layer_id / (config.n_layer - 1)
                if config.n_layer > 1
                else 0.0
            )
            ratio_1_to_almost0 = 1.0 - (
                layer_id / config.n_layer
            )
            ddd = torch.arange(c, dtype=torch.float32).view(1, 1, c) / c

            self.x_r = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
            self.x_w = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_a = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_g = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))

            linear = torch.arange(c, dtype=torch.float32) / (c - 1) - 0.5
            zigzag = ((torch.arange(c, dtype=torch.float32) % n) - ((n - 1) / 2)) / ((n - 1) / 2)
            zigzag = zigzag * torch.abs(zigzag)
            www = -6 + 6 * (torch.arange(c, dtype=torch.float32) / (c - 1)) ** (1 + ratio_0_to_1**0.3)

            d_decay, d_aaa, d_mv, d_gate = _lora_ranks(c, config.lora_rank_style)
            self.w1 = nn.Parameter(torch.zeros(c, d_decay))
            self.w2 = nn.Parameter(_ortho_init(torch.zeros(d_decay, c), 0.1))
            self.w0 = nn.Parameter(www.reshape(1, 1, c) + 0.5 + zigzag * 2.5)

            self.a1 = nn.Parameter(torch.zeros(c, d_aaa))
            self.a2 = nn.Parameter(_ortho_init(torch.zeros(d_aaa, c), 0.1))
            self.a0 = nn.Parameter(torch.zeros(1, 1, c) - 0.19 + zigzag * 0.3 + linear * 0.4)

            if config.value_residual_mode == "native" and layer_id > 0:
                self.v1 = nn.Parameter(torch.zeros(c, d_mv))
                self.v2 = nn.Parameter(_ortho_init(torch.zeros(d_mv, c), 0.1))
                self.v0 = nn.Parameter(
                    torch.zeros(1, 1, c) + 0.73 - linear * 0.4
                )

            self.g1 = nn.Parameter(torch.zeros(c, d_gate))
            self.g2 = nn.Parameter(_ortho_init(torch.zeros(d_gate, c), 0.1))

            self.k_k = nn.Parameter(torch.zeros(1, 1, c) + 0.71 - linear * 0.1)
            self.k_a = nn.Parameter(torch.zeros(1, 1, c) + 1.02)
            self.r_k = nn.Parameter(torch.zeros(h, n) - 0.04)

            self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
            self.receptance = nn.Linear(c, c, bias=False)
            self.key = nn.Linear(c, c, bias=False)
            self.value = nn.Linear(c, c, bias=False)
        self.output = nn.Linear(c, c, bias=False)
        self.ln_x = nn.GroupNorm(h, c, eps=64e-5)
        if config.value_residual_mode == "attnres" and layer_id > 0:
            self.vres_query = nn.Parameter(torch.zeros(c))
            self.vres_norm = RMSNorm(c)

        with torch.no_grad():
            self.receptance.weight.data.uniform_(-0.5 / (c**0.5), 0.5 / (c**0.5))
            self.key.weight.data.uniform_(-0.05 / (c**0.5), 0.05 / (c**0.5))
            self.value.weight.data.uniform_(-0.5 / (c**0.5), 0.5 / (c**0.5))
            self.output.weight.data.zero_()

    def forward(self, x: torch.Tensor, v_first: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, timesteps, channels = x.size()
        h = self.n_head
        use_cuda = self.config.backend == "cuda"
        if use_cuda:
            _check_cuda_inputs(x, self.config)
            cuda = _cuda_backend()
            cuda.load_rwkv7_cuda(
                head_size=self.head_size,
                chunk_len=self.config.cuda_chunk_len,
                clampw_variant=self.config.cuda_clampw_variant,
                clampw_replay_backward=self.config.cuda_clampw_replay_backward,
            )
            xr, xw, xk, xv, xa, xg = cuda.mix6(
                x,
                self.x_r.view(-1),
                self.x_w.view(-1),
                self.x_k.view(-1),
                self.x_v.view(-1),
                self.x_a.view(-1),
                self.x_g.view(-1),
            )
        else:
            xx = self.time_shift(x) - x
            xr = x + xx * self.x_r
            xw = x + xx * self.x_w
            xk = x + xx * self.x_k
            xv = x + xx * self.x_v
            xa = x + xx * self.x_a
            xg = x + xx * self.x_g

        r = self.receptance(xr)
        w = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        if not use_cuda:
            w = -F.softplus(-w) - 0.5
        k = self.key(xk)
        v = self.value(xv)
        if self.config.value_residual_mode == "attnres":
            if self.layer_id == 0:
                v_first = [v]
            else:
                values = torch.stack([*v_first, v], dim=0)
                keys = self.vres_norm(values)
                logits = torch.einsum("d,sbtd->sbt", self.vres_query.to(dtype=keys.dtype), keys)
                v = torch.einsum("sbt,sbtd->btd", logits.softmax(dim=0), values)
                v_first = [*v_first, v]
        else:
            if self.layer_id == 0:
                v_first = v
            else:
                v12 = (xv @ self.v1) @ self.v2
                if use_cuda:
                    v = cuda.vres_gate(v, v_first, self.v0, v12)
                else:
                    v = v + (v_first - v) * torch.sigmoid(self.v0 + v12)
        if use_cuda:
            a = cuda.a_gate(self.a0, (xa @ self.a1) @ self.a2)
        else:
            a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        if use_cuda:
            k, neg_kk, kka = cuda.kk_pre(k, self.k_k.view(-1), a, self.k_a.view(-1))
            x = cuda.clampw(r, w, k, v, neg_kk, kka, self.head_size)
            x = cuda.lnx_rkvres_xg(x, r, k, v, self.r_k, self.ln_x.weight, self.ln_x.bias, g)
            return self.output(x), v_first

        kk = k * self.k_k
        kk = F.normalize(kk.view(bsz, timesteps, h, -1), dim=-1, p=2.0).view(bsz, timesteps, channels)
        k = k * (1 + (a - 1) * self.k_a)
        if self.capture_all_states:
            x, all_states = rwkv7_recurrence(r, w, k, v, -kk, kk * a, self.head_size, return_all_states=True)
            self.all_states = all_states.detach()
            self.last_state = None
        elif self.capture_state:
            x, state = rwkv7_recurrence(r, w, k, v, -kk, kk * a, self.head_size, return_state=True)
            self.last_state = state.detach()
            self.all_states = None
        else:
            x = rwkv7_recurrence(r, w, k, v, -kk, kk * a, self.head_size)
            self.last_state = None
            self.all_states = None
        x = self.ln_x(x.view(bsz * timesteps, channels)).view(bsz, timesteps, channels)
        x = x + ((r.view(bsz, timesteps, h, -1) * k.view(bsz, timesteps, h, -1) * self.r_k).sum(dim=-1, keepdim=True) * v.view(bsz, timesteps, h, -1)).view(bsz, timesteps, channels)
        return self.output(x * g), v_first

    def forward_sequence_state(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor,
        kv_state: torch.Tensor,
        prev_x: torch.Tensor,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance a complete sequence from explicit recurrent state."""

        if self.config.value_residual_mode != "native":
            raise RuntimeError(
                "stateful sequence inference currently requires native value residual"
            )
        bsz, timesteps, channels = x.shape
        if timesteps < 1:
            raise ValueError("stateful sequence inference requires at least one token")
        h = self.n_head
        shifted = torch.cat((prev_x.unsqueeze(1), x[:, :-1]), dim=1)
        xx = shifted - x
        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            v12 = (xv @ self.v1) @ self.v2
            v = v + (v_first - v) * torch.sigmoid(self.v0 + v12)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = F.normalize(
            (k * self.k_k).view(bsz, timesteps, h, self.head_size),
            dim=-1,
            p=2.0,
        ).view(bsz, timesteps, channels)
        k = k * (1 + (a - 1) * self.k_a)
        if self.config.backend == "cuda":
            _check_cuda_inputs(x, self.config)
            cuda = _cuda_backend()
            cuda.load_rwkv7_cuda(
                head_size=self.head_size,
                chunk_len=self.config.cuda_chunk_len,
                clampw_variant=self.config.cuda_clampw_variant,
                clampw_replay_backward=self.config.cuda_clampw_replay_backward,
            )
            out, next_kv = cuda.clampw_state(
                r,
                w,
                k,
                v,
                -kk,
                kk * a,
                kv_state.contiguous(),
                self.head_size,
            )
        else:
            decay_logits = -F.softplus(-w) - 0.5
            out, next_kv = rwkv7_recurrence(
                r,
                decay_logits,
                k,
                v,
                -kk,
                kk * a,
                self.head_size,
                return_state=True,
                initial_state=kv_state,
            )

        out = self.ln_x(out.view(bsz * timesteps, channels)).view(
            bsz, timesteps, channels
        )
        out = out + (
            (
                r.view(bsz, timesteps, h, -1)
                * k.view(bsz, timesteps, h, -1)
                * self.r_k
            ).sum(dim=-1, keepdim=True)
            * v.view(bsz, timesteps, h, -1)
        ).view(bsz, timesteps, channels)
        next_prev_x = x[:, -1]
        if detach_state:
            next_kv = next_kv.detach()
            next_prev_x = next_prev_x.detach()
        return self.output(out * g), v_first, next_kv, next_prev_x

    def forward_step(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor,
        kv_state: torch.Tensor,
        prev_x: torch.Tensor,
        kv_override: torch.Tensor | None = None,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, channels = x.size()
        h = self.n_head
        xx = prev_x - x
        xr = x + xx * self.x_r.view(1, channels)
        xw = x + xx * self.x_w.view(1, channels)
        xk = x + xx * self.x_k.view(1, channels)
        xv = x + xx * self.x_v.view(1, channels)
        xa = x + xx * self.x_a.view(1, channels)
        xg = x + xx * self.x_g.view(1, channels)

        r = self.receptance(xr)
        w = self.w0.view(1, channels) + torch.tanh(xw @ self.w1) @ self.w2
        w = torch.exp(-torch.exp((-F.softplus(-w) - 0.5).view(bsz, h, self.head_size).float()))
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            v12 = (xv @ self.v1) @ self.v2
            v = v + (v_first - v) * torch.sigmoid(self.v0.view(1, channels) + v12)
        a = torch.sigmoid(self.a0.view(1, channels) + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = F.normalize((k * self.k_k.view(1, channels)).view(bsz, h, self.head_size), dim=-1, p=2.0).view(bsz, channels)
        k = k * (1 + (a - 1) * self.k_a.view(1, channels))
        kk_h = k.view(bsz, h, 1, self.head_size)
        rr = r.view(bsz, h, self.head_size, 1)
        vv = v.view(bsz, h, self.head_size, 1)
        aa = (-kk).view(bsz, h, self.head_size, 1)
        bb = (kk * a).view(bsz, h, 1, self.head_size)
        next_kv = (
            kv_state.float() * w[:, :, None, :]
            + kv_state.float() @ aa.float() @ bb.float()
            + vv.float() @ kk_h.float()
        )
        read_kv = next_kv if kv_override is None else kv_override.float()
        out = (read_kv @ rr.float()).view(bsz, channels).to(dtype=x.dtype)
        out = self.ln_x(out)
        out = out + ((r.view(bsz, h, -1) * k.view(bsz, h, -1) * self.r_k).sum(dim=-1, keepdim=True) * v.view(bsz, h, -1)).view(bsz, channels)
        stored_kv = next_kv if kv_override is None else kv_override.float()
        if detach_state:
            stored_kv = stored_kv.detach()
        next_prev_x = x.detach() if detach_state else x
        return self.output(out * g), v_first, stored_kv, next_prev_x

    def forward_with_kv_at_last(self, x: torch.Tensor, v_first: torch.Tensor, kv_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Torch reference forward with externally supplied final-token KV state.

        This keeps the normal prefix hidden/time-shift path, but replaces the final
        token's recurrent attention matrix before readout. It is intended for
        diagnostics, not for CUDA training.
        """

        if self.config.backend != "torch":
            raise RuntimeError("forward_with_kv_at_last is only implemented for torch backend")
        bsz, timesteps, channels = x.size()
        h = self.n_head
        xx = self.time_shift(x) - x
        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        w = -F.softplus(-w) - 0.5
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            v12 = (xv @ self.v1) @ self.v2
            v = v + (v_first - v) * torch.sigmoid(self.v0 + v12)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = k * self.k_k
        kk = F.normalize(kk.view(bsz, timesteps, h, -1), dim=-1, p=2.0).view(bsz, timesteps, channels)
        k = k * (1 + (a - 1) * self.k_a)
        x = rwkv7_recurrence(r, w, k, v, -kk, kk * a, self.head_size)

        rr = r[:, -1].view(bsz, h, self.head_size, 1).float()
        injected = (kv_state.float() @ rr).view(bsz, channels).to(dtype=x.dtype)
        x = x.clone()
        x[:, -1] = injected
        x = self.ln_x(x.view(bsz * timesteps, channels)).view(bsz, timesteps, channels)
        x = x + ((r.view(bsz, timesteps, h, -1) * k.view(bsz, timesteps, h, -1) * self.r_k).sum(dim=-1, keepdim=True) * v.view(bsz, timesteps, h, -1)).view(bsz, timesteps, channels)
        return self.output(x * g), v_first


class RWKV7ChannelMix(nn.Module):
    def __init__(self, config: RWKV7Config, layer_id: int):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.dim_ffn = config.dim_ffn
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (
                layer_id / config.n_layer
            )
            ddd = torch.arange(config.n_embd, dtype=torch.float32).view(1, 1, config.n_embd) / config.n_embd
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0**4))

        self.key = nn.Linear(config.n_embd, self.dim_ffn, bias=False)
        self.value = nn.Linear(self.dim_ffn, config.n_embd, bias=False)
        self.key.weight.data.uniform_(-0.5 / (config.n_embd**0.5), 0.5 / (config.n_embd**0.5))
        self.value.weight.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.backend == "cuda":
            _check_cuda_inputs(x, self.config)
            cuda = _cuda_backend()
            cuda.load_rwkv7_cuda(
                head_size=self.config.head_size,
                chunk_len=self.config.cuda_chunk_len,
                clampw_variant=self.config.cuda_clampw_variant,
                clampw_replay_backward=self.config.cuda_clampw_replay_backward,
            )
            return cuda.cmix(x, self.x_k.view(-1), self.key.weight, self.value.weight)
        xx = self.time_shift(x) - x
        k = x + xx * self.x_k
        return self.value(torch.relu(self.key(k)) ** 2)

    def forward_sequence_state(
        self,
        x: torch.Tensor,
        prev_x: torch.Tensor,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[1] < 1:
            raise ValueError("stateful sequence inference requires at least one token")
        shifted = torch.cat((prev_x.unsqueeze(1), x[:, :-1]), dim=1)
        k = x + (shifted - x) * self.x_k
        next_prev_x = x[:, -1]
        if detach_state:
            next_prev_x = next_prev_x.detach()
        return self.value(torch.relu(self.key(k)) ** 2), next_prev_x

    def forward_step(
        self,
        x: torch.Tensor,
        prev_x: torch.Tensor,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xx = prev_x - x
        k = x + xx * self.x_k.view(1, x.size(-1))
        next_prev_x = x.detach() if detach_state else x
        return self.value(torch.relu(self.key(k)) ** 2), next_prev_x


class RWKV7Block(nn.Module):
    def __init__(self, config: RWKV7Config, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        norm = RMSNorm if config.norm_type == "rmsnorm" else nn.LayerNorm
        self.ln1 = norm(config.n_embd)
        self.ln2 = norm(config.n_embd)
        if layer_id == 0:
            self.ln0 = norm(config.n_embd)
        self.att = RWKV7TimeMix(config, layer_id)
        self.ffn = RWKV7ChannelMix(config, layer_id)

    def forward(self, x: torch.Tensor, v_first: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.layer_id == 0:
            x = self.ln0(x)
        x_att, v_first = self.att(self.ln1(x), v_first)
        x = x + x_att
        x = x + self.ffn(self.ln2(x))
        return x, v_first

    def forward_with_kv_at_last(self, x: torch.Tensor, v_first: torch.Tensor, kv_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.layer_id == 0:
            x = self.ln0(x)
        x_att, v_first = self.att.forward_with_kv_at_last(self.ln1(x), v_first, kv_state)
        x = x + x_att
        x = x + self.ffn(self.ln2(x))
        return x, v_first

    def forward_sequence_state(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor,
        kv_state: torch.Tensor,
        att_prev_x: torch.Tensor,
        ffn_prev_x: torch.Tensor,
        detach_state: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if self.layer_id == 0:
            x = self.ln0(x)
        x_att_in = self.ln1(x)
        x_att, v_first, next_kv, next_att_prev = (
            self.att.forward_sequence_state(
                x_att_in,
                v_first,
                kv_state,
                att_prev_x,
                detach_state,
            )
        )
        x = x + x_att
        x_ffn_in = self.ln2(x)
        x_ffn, next_ffn_prev = self.ffn.forward_sequence_state(
            x_ffn_in,
            ffn_prev_x,
            detach_state,
        )
        x = x + x_ffn
        return x, v_first, next_kv, next_att_prev, next_ffn_prev

    def forward_step(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor,
        kv_state: torch.Tensor,
        att_prev_x: torch.Tensor,
        ffn_prev_x: torch.Tensor,
        kv_override: torch.Tensor | None = None,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.layer_id == 0:
            x = self.ln0(x)
        x_att_in = self.ln1(x)
        x_att, v_first, next_kv, next_att_prev = self.att.forward_step(
            x_att_in,
            v_first,
            kv_state,
            att_prev_x,
            kv_override,
            detach_state,
        )
        x = x + x_att
        x_ffn_in = self.ln2(x)
        x_ffn, next_ffn_prev = self.ffn.forward_step(
            x_ffn_in,
            ffn_prev_x,
            detach_state,
        )
        x = x + x_ffn
        return x, v_first, next_kv, next_att_prev, next_ffn_prev


class RWKV7(nn.Module):
    def __init__(self, config: RWKV7Config):
        super().__init__()
        self.config = config
        self.emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([RWKV7Block(config, i) for i in range(config.n_layer)])
        self.engrams = nn.ModuleDict()
        if config.engram is not None:
            self.engrams.update(
                {
                    str(layer): RWKV7Engram(config.engram, config.n_embd)
                    for layer in config.engram.layers
                }
            )
        self.ln_out = RMSNorm(config.n_embd) if config.norm_type == "rmsnorm" else nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward_features(self, idx: torch.Tensor) -> torch.Tensor:
        _, timesteps = idx.size()
        assert timesteps <= self.config.ctx_len, "Cannot forward, model ctx_len is exhausted."
        x = self.emb(idx)
        v_first = torch.empty_like(x)
        for layer_id, block in enumerate(self.blocks):
            if str(layer_id) in self.engrams:
                x = x + self.engrams[str(layer_id)](idx, x)
            x, v_first = block(x, v_first)
        return self.ln_out(x)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(idx))

    @torch.no_grad()
    def forward_with_kv_state(self, idx: torch.Tensor, kv_state: torch.Tensor) -> torch.Tensor:
        """Return logits while injecting final-token KV state in each layer.

        `kv_state` must be [B, L, H, N, N]. Only the final token readout is
        replaced; prefix hidden/time-shift paths are recomputed from `idx`.
        """

        if self.config.backend != "torch":
            raise RuntimeError("forward_with_kv_state requires config.backend='torch'")
        _, timesteps = idx.size()
        assert timesteps <= self.config.ctx_len, "Cannot forward, model ctx_len is exhausted."
        if kv_state.ndim != 5:
            raise ValueError(f"kv_state must be [B,L,H,N,N], got {tuple(kv_state.shape)}")
        x = self.emb(idx)
        v_first = torch.empty_like(x)
        for layer_id, block in enumerate(self.blocks):
            if str(layer_id) in self.engrams:
                x = x + self.engrams[str(layer_id)](idx, x)
            x, v_first = block.forward_with_kv_at_last(x, v_first, kv_state[:, layer_id])
        return self.head(self.ln_out(x))

    def init_recurrent_state(self, batch_size: int, device: torch.device | None = None) -> dict[str, torch.Tensor]:
        device = device if device is not None else self.emb.weight.device
        n_head = self.config.dim_att // self.config.head_size
        state = {
            "kv": torch.zeros(batch_size, self.config.n_layer, n_head, self.config.head_size, self.config.head_size, device=device),
            "att_x": torch.zeros(
                batch_size,
                self.config.n_layer,
                self.config.n_embd,
                device=device,
                dtype=self.emb.weight.dtype,
            ),
            "ffn_x": torch.zeros(
                batch_size,
                self.config.n_layer,
                self.config.n_embd,
                device=device,
                dtype=self.emb.weight.dtype,
            ),
        }
        if self.config.engram is not None:
            state["engram_tokens"] = torch.full(
                (batch_size, max(self.config.engram.ngram_orders) - 1),
                -1,
                dtype=torch.long,
                device=device,
            )
        return state

    def forward_token_recurrent(
        self,
        token_ids: torch.Tensor,
        state: dict[str, torch.Tensor],
        kv_override: torch.Tensor | None = None,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.set_grad_enabled(not detach_state):
            return self._forward_token_recurrent_impl(
                token_ids,
                state,
                kv_override,
                detach_state,
            )

    def _forward_token_recurrent_impl(
        self,
        token_ids: torch.Tensor,
        state: dict[str, torch.Tensor],
        kv_override: torch.Tensor | None,
        detach_state: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.config.backend != "torch":
            raise RuntimeError("forward_token_recurrent requires config.backend='torch'")
        x = self.emb(token_ids)
        v_first = torch.empty_like(x)
        next_kv = []
        next_att_x = []
        next_ffn_x = []
        for layer_id, block in enumerate(self.blocks):
            if str(layer_id) in self.engrams:
                if "engram_tokens" not in state:
                    raise ValueError("recurrent state is missing engram_tokens")
                x = x + self.engrams[str(layer_id)].forward_step(
                    token_ids,
                    state["engram_tokens"],
                    x,
                )
            override = None if kv_override is None else kv_override[:, layer_id]
            x, v_first, kv, att_x, ffn_x = block.forward_step(
                x,
                v_first,
                state["kv"][:, layer_id],
                state["att_x"][:, layer_id],
                state["ffn_x"][:, layer_id],
                override,
                detach_state,
            )
            next_kv.append(kv)
            next_att_x.append(att_x)
            next_ffn_x.append(ffn_x)
        logits = self.head(self.ln_out(x))
        next_state = {
            "kv": torch.stack(next_kv, dim=1),
            "att_x": torch.stack(next_att_x, dim=1),
            "ffn_x": torch.stack(next_ffn_x, dim=1),
        }
        if self.config.engram is not None:
            history = torch.cat((state["engram_tokens"], token_ids[:, None]), dim=1)
            history_size = max(self.config.engram.ngram_orders) - 1
            next_state["engram_tokens"] = (
                history[:, -history_size:]
                if history_size
                else history[:, :0]
            )
        return logits, next_state

    @torch.no_grad()
    def collect_final_states(self, idx: torch.Tensor) -> torch.Tensor:
        if self.config.backend != "torch":
            raise RuntimeError("collect_final_states requires config.backend='torch' because fused CUDA kernels do not expose recurrent state")

        old_flags = [block.att.capture_state for block in self.blocks]
        for block in self.blocks:
            block.att.capture_state = True
            block.att.last_state = None
        try:
            self(idx)
            states = []
            for block in self.blocks:
                if block.att.last_state is None:
                    raise RuntimeError(f"missing captured state for layer {block.layer_id}")
                states.append(block.att.last_state.reshape(idx.size(0), -1).float())
            return torch.cat(states, dim=1)
        finally:
            for block, flag in zip(self.blocks, old_flags, strict=True):
                block.att.capture_state = flag

    def optimizer_groups(self, weight_decay: float = 0.1) -> list[dict]:
        """Official train_temp grouping: att.w0 uses 2x lr; only large .weight tensors decay."""

        lr_decay: set[str] = set()
        lr_1x: set[str] = set()
        lr_2x: set[str] = set()
        for name, param in self.named_parameters():
            if "att.w0" in name:
                lr_2x.add(name)
            elif name.startswith("engrams.") and ".tables." in name:
                lr_1x.add(name)
            elif len(param.squeeze().shape) >= 2 and weight_decay > 0 and ".weight" in name:
                lr_decay.add(name)
            else:
                lr_1x.add(name)

        param_dict = dict(self.named_parameters())
        groups = [
            {"params": [param_dict[n] for n in sorted(lr_1x)], "weight_decay": 0.0, "my_lr_scale": 1.0, "names": sorted(lr_1x)},
            {"params": [param_dict[n] for n in sorted(lr_2x)], "weight_decay": 0.0, "my_lr_scale": 2.0, "names": sorted(lr_2x)},
        ]
        if weight_decay > 0:
            groups.append({"params": [param_dict[n] for n in sorted(lr_decay)], "weight_decay": weight_decay, "my_lr_scale": 1.0, "names": sorted(lr_decay)})
        return groups

    def generate_init_weight(self, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        """Return official-style initial weights compatible with train_temp naming."""

        state = self.state_dict()
        out: dict[str, torch.Tensor] = {}
        for name, param in state.items():
            shape = param.shape
            if (
                "ln_" in name
                or ".ln" in name
                or "time_" in name
                or "_mask" in name
                or "pos_emb" in name
                or ".mask." in name
                or name.endswith("_w")
                or name.endswith("_w1")
                or name.endswith("_w2")
                or name.endswith("_bias")
                or ".weight" not in name
            ):
                if "ln_x.weight" in name:
                    layer_scale = (1 + int(name.split(".")[1])) / self.config.n_layer
                    tensor = (param * 0.0) + (layer_scale**0.7)
                else:
                    tensor = param.clone()
            elif name.startswith("engrams.") and ".tables." in name:
                tensor = param.clone()
            elif name == "emb.weight":
                tensor = param.clone()
                scale = -1e-4
                nn.init.uniform_(tensor, a=scale, b=-scale)
            elif name == "head.weight":
                tensor = param.clone()
                scale = 0.5 * math.sqrt(self.config.vocab_size / self.config.n_embd) if self.config.vocab_size > self.config.n_embd else 0.5
                nn.init.orthogonal_(tensor, gain=scale)
            else:
                assert name.endswith(".weight")
                scale = 1.0
                for key in [".att.output.", ".ffn.value.", ".ffn.receptance.", ".ffnPre.value.", ".ffnPre.receptance.", "head_q.", ".oo.", ".rr."]:
                    if key in name:
                        scale = 0.0
                for key in [".att.key.", ".att.gate."]:
                    if key in name:
                        scale = 0.1
                tensor = torch.empty(shape)
                if scale == 0:
                    nn.init.zeros_(tensor)
                elif scale < 0:
                    nn.init.uniform_(tensor, a=scale, b=-scale)
                else:
                    nn.init.orthogonal_(tensor, gain=scale)

            if dtype is not None:
                tensor = tensor.to(dtype=dtype)
            out[name] = tensor.cpu()
        return out


def make_optimizer(model: RWKV7, lr: float = 6e-4, weight_decay: float = 0.1, betas: tuple[float, float] = (0.9, 0.99), eps: float = 1e-18) -> torch.optim.AdamW:
    groups = model.optimizer_groups(weight_decay=weight_decay)
    for group in groups:
        group.pop("names", None)
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)


def make_muon_optimizer(
    model: RWKV7,
    muon_lr: float = 6e-4,
    adam_lr: float = 6e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.99),
    eps: float = 1e-18,
    adjust_lr_fn: str | None = "match_rms_adamw",
) -> tuple[torch.optim.Muon, torch.optim.AdamW]:
    """Hybrid Muon setup that can train RWKV-7 with native torch.optim.Muon.

    Muon only supports 2D tensors. We apply it to hidden 2D matrix parameters and keep token
    embeddings, the LM head, and all non-2D parameters on AdamW.
    """

    muon_params = []
    adam_decay = []
    adam_no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_engram_table = name.startswith("engrams.") and ".tables." in name
        if param.ndim == 2 and name not in {"emb.weight", "head.weight"} and not is_engram_table:
            muon_params.append(param)
        elif param.ndim >= 2 and weight_decay > 0 and ".weight" in name and not is_engram_table:
            adam_decay.append(param)
        else:
            adam_no_decay.append(param)

    if not muon_params:
        raise ValueError("no 2D hidden parameters found for Muon")

    muon = torch.optim.Muon(muon_params, lr=muon_lr, weight_decay=weight_decay, adjust_lr_fn=adjust_lr_fn)
    adam_groups = [{"params": adam_no_decay, "weight_decay": 0.0}]
    if adam_decay:
        adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
    adam = torch.optim.AdamW(adam_groups, lr=adam_lr, betas=betas, eps=eps)
    return muon, adam


def make_sso_optimizer(
    model: RWKV7,
    sso_lr: float = 6e-4,
    adam_lr: float = 6e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.99),
    eps: float = 1e-18,
    momentum: float = 0.95,
    radius_scale: float = 2.0,
    power_steps: int = 2,
    use_compile: bool = False,
) -> tuple[torch.optim.Optimizer, torch.optim.AdamW]:
    """Hybrid RTM SSO setup: MuonSphere for linear maps, AdamW otherwise.

    In this project ``SSO`` means the local low-overhead MuonSphere variant.
    The paper's full tangent-constrained optimizer is referred to explicitly as
    ExactSSO. Token embeddings, the LM head, non-2D tensors, Engram tables, and
    ``att.r_k`` stay on AdamW. ``att.r_k`` is a per-head/channel coefficient,
    not a linear map with meaningful spectral-sphere geometry.

    Move the model to its final device and dtype before constructing this
    optimizer because MuonSphere allocates shape/device-specific state.
    """
    try:
        from .optimizers import MuonSphere
    except ImportError:
        from optimizers import MuonSphere

    sphere_named_params = []
    adam_decay = []
    adam_no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_engram_table = name.startswith("engrams.") and ".tables." in name
        is_linear_map = (
            param.ndim == 2
            and name not in {"emb.weight", "head.weight"}
            and not name.endswith("att.r_k")
            and not is_engram_table
        )
        if is_linear_map:
            sphere_named_params.append((name, param))
        elif param.ndim >= 2 and weight_decay > 0 and ".weight" in name and not is_engram_table:
            adam_decay.append(param)
        else:
            adam_no_decay.append(param)

    if not sphere_named_params:
        raise ValueError("no hidden 2D linear-map parameters found for RTM SSO")

    sso = MuonSphere(
        sphere_named_params,
        lr=sso_lr,
        momentum=momentum,
        radius_scale=radius_scale,
        power_steps=power_steps,
        use_compile=use_compile,
        adamw_fallback=False,
        split_qkv=False,
        split_gate_up=False,
        exclude_names=(),
    )
    adam_groups = [{"params": adam_no_decay, "weight_decay": 0.0}]
    if adam_decay:
        adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
    adam = torch.optim.AdamW(adam_groups, lr=adam_lr, betas=betas, eps=eps)
    return sso, adam


def count_parameters(parameters: Iterable[torch.nn.Parameter]) -> int:
    return sum(p.numel() for p in parameters)


def _cuda_backend():
    try:
        from . import rwkv7_cuda
    except ImportError:
        import rwkv7_cuda

    return rwkv7_cuda


def _check_cuda_inputs(x: torch.Tensor, config: RWKV7Config) -> None:
    if not x.is_cuda:
        raise RuntimeError("RWKV7Config.backend='cuda' requires CUDA tensors")
    if x.dtype != torch.bfloat16:
        raise RuntimeError("official train_temp fused CUDA kernels require bfloat16 tensors")
    if config.head_size != 64:
        raise RuntimeError("official train_temp fused CUDA kernels require head_size=64 in this minimal backend")
