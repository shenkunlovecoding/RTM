from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from frpa import SLFRPA, SLFRPAConfig

from research.rwkv7_reference.rwkv7_core import RMSNorm, RWKV7Block, RWKV7Config

from .config import RTM1Config


class AttnResInterface(nn.Module):
    """Depth-wise softmax attention over macro-stage residuals.

    This is the Medium experiment branch of Attention Residuals.  Each
    target stage has a zero-initialized pseudo-query; values are the previous
    stage outputs plus the current candidate, and keys are RMS-normalized.
    """

    def __init__(self, dim: int, num_targets: int = 3) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.queries = nn.Parameter(torch.zeros(num_targets, dim))
        self.last_entropy: list[float] = []
        self.last_scale: list[float] = []

    def forward(
        self,
        x: torch.Tensor,
        history: list[torch.Tensor],
        target: int = 0,
        rms_align: bool = False,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        values = torch.stack([*history, x], dim=0)
        keys = self.norm(values)
        query = self.queries[target].to(dtype=keys.dtype)
        logits = torch.einsum("d,sbtd->sbt", query, keys)
        weights = logits.softmax(dim=0)
        if collect_diagnostics:
            safe_weights = weights.float().clamp_min(1e-8)
            entropy = -(safe_weights * safe_weights.log()).sum(dim=0).mean()
            if len(self.last_entropy) <= target:
                self.last_entropy.extend([0.0] * (target + 1 - len(self.last_entropy)))
            self.last_entropy[target] = float(entropy)
        aggregate = torch.einsum("sbt,sbtd->btd", weights, values)
        if rms_align:
            candidate_rms = x.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
            aggregate_rms = aggregate.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
            scale = (candidate_rms / aggregate_rms.clamp_min(1e-6)).to(dtype=aggregate.dtype)
            aggregate = aggregate * scale
            if collect_diagnostics:
                if len(self.last_scale) <= target:
                    self.last_scale.extend([0.0] * (target + 1 - len(self.last_scale)))
                self.last_scale[target] = float(scale.float().mean())
        return aggregate


class OEInterface(nn.Module):
    """Reserved input-representation hook; disabled in RTM-1-lite by default."""

    def forward(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        del token_ids
        return x


class CausalAttentionLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, rope_fraction: float = 0.25, output_gate: bool = True) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm_ffn = RMSNorm(dim)
        self.ffn_in = nn.Linear(dim, ffn_dim, bias=False)
        self.ffn_out = nn.Linear(ffn_dim, dim, bias=False)
        self.heads = heads
        self.head_dim = dim // heads
        self.output_gate = output_gate
        self.rope_dim = int(self.head_dim * rope_fraction) // 2 * 2
        if self.rope_dim < 0 or self.rope_dim > self.head_dim:
            raise ValueError("attention rope fraction must produce a valid even rotary dimension")
        self.gate = nn.Linear(dim, dim, bias=False) if output_gate else None

    def init_step_state(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        return {
            "k": torch.empty(batch_size, self.heads, 0, self.head_dim, device=device, dtype=dtype),
            "v": torch.empty(batch_size, self.heads, 0, self.head_dim, device=device, dtype=dtype),
        }

    def _apply_rope(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        if self.rope_dim == 0:
            return x
        positions = torch.arange(offset, offset + x.size(-2), device=x.device, dtype=torch.float32)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.rope_dim, 2, device=x.device, dtype=torch.float32) / self.rope_dim))
        angles = positions[:, None] * inv_freq[None, :]
        cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
        sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]
        rotated = x[..., :self.rope_dim]
        even, odd = rotated[..., 0::2], rotated[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
        return torch.cat((rotated, x[..., self.rope_dim:]), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        q, k, v = self.qkv(self.norm_attn(x)).view(batch, length, 3, self.heads, self.head_dim).unbind(2)
        q, k, v = (part.transpose(1, 2) for part in (q, k, v))
        q, k = self._apply_rope(q), self._apply_rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, length, dim)
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(self.norm_attn(x)))
        y = self.proj(y)
        x = x + y
        hidden = F.silu(self.ffn_in(self.norm_ffn(x)))
        return x + self.ffn_out(hidden)

    def forward_step(self, x: torch.Tensor, cache: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Incremental causal attention for one token; cache stores K/V history."""
        qkv = self.qkv(self.norm_attn(x)).view(x.size(0), 1, 3, self.heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q = self._apply_rope(q, cache["k"].size(2))
        k = self._apply_rope(k, cache["k"].size(2))
        keys = torch.cat((cache["k"], k), dim=2)
        values = torch.cat((cache["v"], v), dim=2)
        y = F.scaled_dot_product_attention(q, keys, values, is_causal=False)
        y = y.transpose(1, 2).reshape(x.size(0), 1, -1)
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(self.norm_attn(x)))
        y = self.proj(y)
        x = x + y
        hidden = F.silu(self.ffn_in(self.norm_ffn(x)))
        return x + self.ffn_out(hidden), {"k": keys, "v": values}


class SLFRPAAttentionLayer(nn.Module):
    """RTM-1.1 attention block using the packaged SL-FRPA implementation.

    SL-FRPA owns Q/K/V factorization and the output projection.  RTM keeps
    the surrounding attention residual, optional output gate, and FFN
    semantics unchanged.
    """

    def __init__(self, config: RTM1Config) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(config.n_embd)
        self.attention = SLFRPA(
            SLFRPAConfig(
                d_model=config.n_embd,
                num_heads=config.n_embd // config.head_size,
                num_route_heads=config.sl_frpa_num_route_heads,
                num_payload_heads=config.sl_frpa_num_payload_heads,
                route_dim=config.sl_frpa_route_dim,
                payload_dim=config.sl_frpa_payload_dim,
                shared_dim=config.sl_frpa_shared_dim,
                payload_bases_per_query=config.sl_frpa_payload_bases_per_query,
                position_encoding=config.sl_frpa_position_encoding,
                rope_dim=config.sl_frpa_rope_dim,
                num_rope_heads=config.sl_frpa_num_rope_heads,
                max_seq_len=config.ctx_len,
                latent_norm=config.sl_frpa_latent_norm,
                shared_active_init=config.sl_frpa_shared_active_init,
                calibrate_route_scale=config.sl_frpa_calibrate_route_scale,
            )
        )
        self.output_gate = config.attention_output_gate
        self.gate = nn.Linear(config.n_embd, config.n_embd, bias=False) if self.output_gate else None
        self.norm_ffn = RMSNorm(config.n_embd)
        self.ffn_in = nn.Linear(config.n_embd, config.base_ffn, bias=False)
        self.ffn_out = nn.Linear(config.base_ffn, config.n_embd, bias=False)

    def _finish(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(self.norm_attn(x)))
        x = x + y
        hidden = F.silu(self.ffn_in(self.norm_ffn(x)))
        return x + self.ffn_out(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.attention(self.norm_attn(x))
        return self._finish(x, y)

    def prefill(self, x: torch.Tensor, cache):
        y, cache = self.attention.prefill(self.norm_attn(x), cache)
        return self._finish(x, y), cache

    def init_step_state(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        return self.attention.allocate_cache(
            batch_size,
            max_seq_len=self.attention.config.max_seq_len,
            dtype=dtype,
            device=device,
        )

    def forward_step(self, x: torch.Tensor, cache):
        y, cache = self.attention.decode(self.norm_attn(x), cache)
        return self._finish(x, y), cache


class RWKVStack(nn.Module):
    def __init__(
        self,
        config: RTM1Config,
        block_count: int,
        *,
        layer_offset: int = 0,
        total_layers: int = 7,
    ) -> None:
        super().__init__()
        rwkv_config = RWKV7Config(
            vocab_size=config.vocab_size,
            n_layer=total_layers,
            n_embd=config.n_embd,
            ctx_len=config.ctx_len,
            head_size=config.head_size,
            dim_ffn=config.base_ffn,
            lora_rank_style=config.lora_rank_style,
            backend=config.backend,
            cuda_chunk_len=config.cuda_chunk_len,
            cuda_clampw_variant=config.cuda_clampw_variant,
            cuda_clampw_replay_backward=config.cuda_clampw_replay_backward,
            norm_type="rmsnorm",
            value_residual_mode=config.value_residual_mode,
        )
        self.blocks = nn.ModuleList(
            [
                RWKV7Block(rwkv_config, layer_offset + local_layer_id)
                for local_layer_id in range(block_count)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor | list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | list[torch.Tensor]]:
        for block in self.blocks:
            x, v_first = block(x, v_first)
        return x, v_first

    def forward_sequence_state(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor,
        state: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        next_kv, next_att_x, next_ffn_x = [], [], []
        for layer_id, block in enumerate(self.blocks):
            x, v_first, kv, att_x, ffn_x = block.forward_sequence_state(
                x,
                v_first,
                state["kv"][:, layer_id],
                state["att_x"][:, layer_id],
                state["ffn_x"][:, layer_id],
                detach_state=True,
            )
            next_kv.append(kv)
            next_att_x.append(att_x)
            next_ffn_x.append(ffn_x)
        result = {
            "kv": torch.stack(next_kv, dim=1),
            "att_x": torch.stack(next_att_x, dim=1),
            "ffn_x": torch.stack(next_ffn_x, dim=1),
        }
        return x, v_first, result

    def init_step_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        block = self.blocks[0]
        h, n = block.att.n_head, block.att.head_size
        layers = len(self.blocks)
        return {
            "kv": torch.zeros(batch_size, layers, h, n, n, device=device, dtype=torch.float32),
            "att_x": torch.zeros(batch_size, layers, block.att.config.n_embd, device=device, dtype=dtype),
            "ffn_x": torch.zeros(batch_size, layers, block.att.config.n_embd, device=device, dtype=dtype),
        }

    def forward_step(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor | list[torch.Tensor],
        state: dict[str, torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | list[torch.Tensor],
        dict[str, torch.Tensor],
    ]:
        sequence = x.ndim == 3
        if sequence:
            x = x[:, 0]
        next_kv, next_att_x, next_ffn_x = [], [], []
        for layer_id, block in enumerate(self.blocks):
            x, v_first, kv, att_x, ffn_x = block.forward_step(
                x,
                v_first,
                state["kv"][:, layer_id],
                state["att_x"][:, layer_id],
                state["ffn_x"][:, layer_id],
                detach_state=True,
            )
            next_kv.append(kv)
            next_att_x.append(att_x)
            next_ffn_x.append(ffn_x)
        result = {
            "kv": torch.stack(next_kv, dim=1),
            "att_x": torch.stack(next_att_x, dim=1),
            "ffn_x": torch.stack(next_ffn_x, dim=1),
        }
        return (x.unsqueeze(1) if sequence else x), v_first, result


class RWKVAttentionBody(nn.Sequential):
    """Loop body that threads the model-global RWKV value residual."""

    def forward(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor | list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | list[torch.Tensor]]:
        x, v_first = self[0](x, v_first)
        return self[1](x), v_first


@dataclass(frozen=True)
class ParcaeDepthPlan:
    """Per-sequence forward-only and differentiable recurrence counts."""

    no_grad_steps: torch.Tensor
    with_grad_steps: torch.Tensor

    @property
    def total_steps(self) -> torch.Tensor:
        return self.no_grad_steps + self.with_grad_steps


class ParcaeDiagonalInjection(nn.Module):
    """Official Parcae diagonal state transition and Euler input injection."""

    def __init__(
        self,
        dim: int,
        decay_target: float,
        decay_floor: float | None = None,
        decay_ceiling: float | None = None,
    ) -> None:
        super().__init__()
        if not 0.0 < decay_target < 1.0:
            raise ValueError("parcae_decay_target must be in (0, 1)")
        self.A_log = nn.Parameter(torch.zeros(dim))
        target_dt = -math.log(decay_target)
        inverse_softplus = target_dt + math.log(-math.expm1(-target_dt))
        self.dt_bias = nn.Parameter(torch.full((dim,), inverse_softplus))
        self.B = nn.Parameter(torch.eye(dim))
        self.injection_mode = "legacy_euler"
        self.decay_floor = decay_floor
        self.decay_ceiling = decay_ceiling

    def forward(self, state: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
        decay, injected = self.prepare(injection)
        return self.apply_prepared(state, decay, injected)

    def prepare(self, injection: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute loop-invariant transition terms exactly once per forward."""
        dt = F.softplus(self.dt_bias)
        decay = torch.exp(-dt * torch.exp(self.A_log)).to(dtype=injection.dtype)
        if self.decay_floor is not None:
            decay = decay.clamp(min=self.decay_floor, max=self.decay_ceiling)
        injected = F.linear(injection, self.B.to(dtype=injection.dtype))
        if self.injection_mode == "legacy_euler":
            input_scale = dt
        elif self.injection_mode == "normalized_leaky":
            input_scale = -torch.expm1(-dt * torch.exp(self.A_log))
        else:
            raise ValueError(f"unsupported Parcae injection mode: {self.injection_mode!r}")
        injected = injected * input_scale.to(dtype=injection.dtype).view(1, 1, -1)
        return decay, injected

    @staticmethod
    def apply_prepared(
        state: torch.Tensor,
        decay: torch.Tensor,
        injected: torch.Tensor,
    ) -> torch.Tensor:
        return state * decay.view(1, 1, -1) + injected


class _ParcaeDynamicsAccumulator:
    """GPU-side scalar reductions for one explicitly requested loop snapshot."""

    _SUM_KEYS = (
        "state_square",
        "next_square",
        "delta_square",
        "state_next_dot",
        "retained_square",
        "injection_square",
    )

    def __init__(self, rounds: int, tokens: int, dim: int, device: torch.device) -> None:
        self.tokens = tokens
        self.dim = dim
        self.active_sequences = torch.zeros(rounds, device=device, dtype=torch.float32)
        self.sums = {
            key: torch.zeros(rounds, device=device, dtype=torch.float32)
            for key in self._SUM_KEYS
        }

    @torch.no_grad()
    def record(
        self,
        previous: torch.Tensor,
        current: torch.Tensor,
        injected: torch.Tensor,
        decay: torch.Tensor,
        active_indices: torch.Tensor,
        round_indices: torch.Tensor,
    ) -> None:
        previous = previous.detach().index_select(0, active_indices).float()
        current = current.detach().index_select(0, active_indices).float()
        injected = injected.detach().index_select(0, active_indices).float()
        decay = decay.detach().float().view(1, 1, -1)
        delta = current - previous
        retained = previous * decay
        values = {
            "state_square": previous.square().sum(dim=(1, 2)),
            "next_square": current.square().sum(dim=(1, 2)),
            "delta_square": delta.square().sum(dim=(1, 2)),
            "state_next_dot": (previous * current).sum(dim=(1, 2)),
            "retained_square": retained.square().sum(dim=(1, 2)),
            "injection_square": injected.square().sum(dim=(1, 2)),
        }
        ones = torch.ones_like(round_indices, dtype=torch.float32)
        self.active_sequences.scatter_add_(0, round_indices, ones)
        for key, per_sequence in values.items():
            self.sums[key].scatter_add_(0, round_indices, per_sequence)

    @torch.no_grad()
    def finish(self, decay: torch.Tensor) -> dict[str, object]:
        populated = self.active_sequences > 0
        active = self.active_sequences[populated]
        element_count = active * float(self.tokens * self.dim)
        state_square = self.sums["state_square"][populated]
        next_square = self.sums["next_square"][populated]
        delta_square = self.sums["delta_square"][populated]
        retained_square = self.sums["retained_square"][populated]
        injection_square = self.sums["injection_square"][populated]
        dot = self.sums["state_next_dot"][populated]
        eps = torch.finfo(torch.float32).tiny
        state_rms = (state_square / element_count).sqrt()
        retained_rms = (retained_square / element_count).sqrt()
        injection_rms = (injection_square / element_count).sqrt()
        update_ratio = (delta_square / state_square.clamp_min(eps)).sqrt()
        adjacent_cosine = dot / (state_square * next_square).sqrt().clamp_min(eps)
        injection_retained_ratio = injection_rms / retained_rms.clamp_min(eps)
        decay_quantiles = torch.quantile(
            decay.detach().float(),
            torch.tensor([0.05, 0.5, 0.95], device=decay.device),
        )

        def numbers(value: torch.Tensor) -> list[float]:
            return [float(item) for item in value.cpu()]

        return {
            "round": list(range(int(active.numel()))),
            "active_sequences": [int(item) for item in active.cpu()],
            "state_rms": numbers(state_rms),
            "update_ratio": numbers(update_ratio),
            "adjacent_cosine": numbers(adjacent_cosine),
            "injection_rms": numbers(injection_rms),
            "retained_rms": numbers(retained_rms),
            "injection_retained_ratio": numbers(injection_retained_ratio),
            "decay_quantiles": {
                "p05": float(decay_quantiles[0]),
                "p50": float(decay_quantiles[1]),
                "p95": float(decay_quantiles[2]),
            },
        }


class ParcaeLoop(nn.Module):
    """Paper-faithful Parcae recurrence with per-sequence stochastic depth."""

    def __init__(
        self,
        body: nn.Module,
        dim: int,
        decay_target: float,
        state_init: str,
        state_init_std: float | None,
        active_subbatch: bool = True,
        decay_floor: float | None = None,
        decay_ceiling: float | None = None,
    ) -> None:
        super().__init__()
        self.body = body
        self.pre_norm = RMSNorm(dim)
        self.injection = ParcaeDiagonalInjection(
            dim, decay_target, decay_floor, decay_ceiling
        )
        self.output_projection = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.output_projection.weight)
        self.state_init = state_init
        self.state_init_std = state_init_std
        self.active_subbatch = active_subbatch
        self.dim = dim
        # Evaluation must not draw a new latent state for every autoregressive
        # token.  Keep one deterministic like-init state per loop instance.
        if state_init == "like-init":
            state = torch.empty(1, 1, dim)
            std = state_init_std if state_init_std is not None else dim**-0.5
            nn.init.trunc_normal_(state, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)
            self.register_buffer("inference_state", state, persistent=False)
        else:
            self.register_buffer("inference_state", torch.zeros(1, 1, dim), persistent=False)

    def _initialize_state(self, injection: torch.Tensor) -> torch.Tensor:
        if self.state_init == "zero":
            return torch.zeros_like(injection)
        if self.state_init != "like-init":
            raise ValueError(f"unsupported Parcae state initialization: {self.state_init}")
        std = self.state_init_std if self.state_init_std is not None else self.dim**-0.5
        state = torch.empty_like(injection)
        return nn.init.trunc_normal_(state, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)

    def _step_prepared(
        self,
        state: torch.Tensor,
        decay: torch.Tensor,
        injected: torch.Tensor,
        v_first: torch.Tensor | list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | list[torch.Tensor]]:
        transition = self.injection.apply_prepared(state, decay, injected)
        return self.body(transition, v_first)

    def _run_active_step(
        self,
        state: torch.Tensor,
        decay: torch.Tensor,
        injected: torch.Tensor,
        active: torch.Tensor,
        v_first: torch.Tensor | list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | list[torch.Tensor]]:
        """Run one recurrence only for active batch rows."""
        if bool(active.all()):
            return self._step_prepared(state, decay, injected, v_first)
        indices = active.nonzero(as_tuple=False).flatten().to(device=state.device)
        next_active, next_v_first = self._step_prepared(
            state.index_select(0, indices),
            decay,
            injected.index_select(0, indices),
            self._index_rows(v_first, indices),
        )
        if isinstance(v_first, torch.Tensor):
            # Native value residuals are established by the first global
            # layer and remain shared across Parcae iterations.
            return state.index_copy(0, indices, next_active), v_first
        merged_v_first = [
            previous.index_copy(0, indices, updated)
            for previous, updated in zip(v_first, next_v_first, strict=True)
        ]
        return state.index_copy(0, indices, next_active), merged_v_first

    @staticmethod
    def _index_rows(
        value: torch.Tensor | list[torch.Tensor],
        indices: torch.Tensor,
    ) -> torch.Tensor | list[torch.Tensor]:
        if isinstance(value, torch.Tensor):
            return value.index_select(0, indices)
        return [item.index_select(0, indices) for item in value]

    @staticmethod
    def _restore_rows(
        value: torch.Tensor | list[torch.Tensor],
        inverse_order: torch.Tensor,
    ) -> torch.Tensor | list[torch.Tensor]:
        if isinstance(value, torch.Tensor):
            return value.index_select(0, inverse_order)
        return [item.index_select(0, inverse_order) for item in value]

    def forward(
        self,
        x: torch.Tensor,
        steps: int | ParcaeDepthPlan,
        v_first: torch.Tensor | list[torch.Tensor],
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | list[torch.Tensor]]:
        injection = self.pre_norm(x)
        if not self.training:
            state = self.inference_state.to(dtype=injection.dtype, device=injection.device).expand_as(injection)
        else:
            state = self._initialize_state(injection)
        decay, injected = self.injection.prepare(injection)
        if isinstance(steps, int):
            accumulator = (
                _ParcaeDynamicsAccumulator(steps, x.shape[1], x.shape[2], x.device)
                if collect_diagnostics
                else None
            )
            active_indices = torch.arange(x.shape[0], device=x.device)
            for _ in range(steps):
                previous = state
                state, v_first = self._step_prepared(
                    state, decay, injected, v_first
                )
                if accumulator is not None:
                    round_indices = torch.full(
                        (x.shape[0],),
                        _,
                        device=x.device,
                        dtype=torch.long,
                    )
                    accumulator.record(
                        previous,
                        state,
                        injected,
                        decay,
                        active_indices,
                        round_indices,
                    )
            self.last_active_sequence_steps = steps * x.shape[0]
            self.last_full_batch_equivalent_steps = float(steps)
            if accumulator is not None:
                self.last_dynamics = accumulator.finish(decay)
                self.last_dynamics["sampled_microbatch_sequences"] = x.shape[0]
            return self.output_projection(state), v_first

        no_grad_steps = steps.no_grad_steps.detach().cpu()
        with_grad_steps = steps.with_grad_steps.detach().cpu()
        total_steps = no_grad_steps + with_grad_steps
        # sample_loop_plan defines with_grad_steps=min(total_steps, depth),
        # so descending total depth makes both phase masks contiguous prefixes.
        sort_order = torch.argsort(total_steps, descending=True, stable=True)
        inverse_order = torch.empty_like(sort_order)
        inverse_order.scatter_(0, sort_order, torch.arange(sort_order.numel()))
        if sort_order.numel() > 1:
            sort_device = sort_order.to(device=injection.device)
            state = state.index_select(0, sort_device)
            injected = injected.index_select(0, sort_device)
            v_first = self._index_rows(v_first, sort_device)
            no_grad_steps = no_grad_steps.index_select(0, sort_order)
            with_grad_steps = with_grad_steps.index_select(0, sort_order)
        accumulator = (
            _ParcaeDynamicsAccumulator(
                int(total_steps.max()),
                x.shape[1],
                x.shape[2],
                x.device,
            )
            if collect_diagnostics
            else None
        )
        completed_rounds = torch.zeros(
            x.shape[0], device=x.device, dtype=torch.long
        )

        def record_dynamics(
            previous: torch.Tensor,
            current: torch.Tensor,
            active: torch.Tensor,
        ) -> None:
            if accumulator is None:
                return
            active_indices = active.nonzero(as_tuple=False).flatten().to(x.device)
            round_indices = completed_rounds.index_select(0, active_indices)
            accumulator.record(
                previous,
                current,
                injected,
                decay,
                active_indices,
                round_indices,
            )
            completed_rounds.index_add_(
                0,
                active_indices,
                torch.ones_like(active_indices),
            )

        self.last_active_sequence_steps = int((no_grad_steps + with_grad_steps).sum())
        self.last_full_batch_equivalent_steps = (
            self.last_active_sequence_steps / max(1, x.shape[0])
        )
        with torch.no_grad():
            for step in range(int(no_grad_steps.max())):
                active = step < no_grad_steps
                if bool(active.any()):
                    previous = state
                    if self.active_subbatch and isinstance(v_first, torch.Tensor):
                        state, v_first = self._run_active_step(
                            state, decay, injected, active, v_first
                        )
                    else:
                        next_state, v_first = self._step_prepared(
                            state, decay, injected, v_first
                        )
                        mask = active.to(device=x.device).view(-1, 1, 1)
                        state = torch.where(mask, next_state, state)
                    record_dynamics(previous, state, active)
        for step in range(int(with_grad_steps.max())):
            active = step < with_grad_steps
            if bool(active.any()):
                previous = state
                if self.active_subbatch and isinstance(v_first, torch.Tensor):
                    state, v_first = self._run_active_step(
                        state, decay, injected, active, v_first
                    )
                else:
                    next_state, v_first = self._step_prepared(
                        state, decay, injected, v_first
                    )
                    mask = active.to(device=x.device).view(-1, 1, 1)
                    state = torch.where(mask, next_state, state)
                record_dynamics(previous, state, active)
        if accumulator is not None:
            self.last_dynamics = accumulator.finish(decay)
            self.last_dynamics["sampled_microbatch_sequences"] = x.shape[0]
        inverse_device = inverse_order.to(device=state.device)
        return (
            self.output_projection(state).index_select(0, inverse_device),
            self._restore_rows(v_first, inverse_device),
        )


class RTM1Lite(nn.Module):
    """Prelude(2 RWKV) -> looped Block(3 RWKV + 1 attention) -> Coda(2 RWKV)."""

    def __init__(self, config: RTM1Config) -> None:
        super().__init__()
        if config.n_embd % config.head_size:
            raise ValueError("n_embd must be divisible by head_size")
        if config.backend == "cuda" and config.head_size != 64:
            raise ValueError("the bundled RWKV-7 CUDA kernel requires head_size=64")
        self.config = config
        self.emb = nn.Embedding(config.vocab_size, config.n_embd)
        nn.init.uniform_(self.emb.weight, a=-1e-4, b=1e-4)
        self.prelude = RWKVStack(config, 2, layer_offset=0)
        body_rwkv = RWKVStack(
            config,
            3,
            layer_offset=2,
        )
        if config.attention_impl == "causal":
            attention = CausalAttentionLayer(
                config.n_embd,
                config.n_embd // config.head_size,
                config.base_ffn,
                rope_fraction=config.attention_rope_fraction,
                output_gate=config.attention_output_gate,
            )
        elif config.attention_impl == "sl_frpa":
            attention = SLFRPAAttentionLayer(config)
        else:
            raise ValueError(f"unknown attention_impl: {config.attention_impl!r}")
        self.loop_body = ParcaeLoop(
            RWKVAttentionBody(body_rwkv, attention),
            config.n_embd,
            config.parcae_decay_target,
            config.parcae_state_init,
            config.parcae_state_init_std,
            config.parcae_active_subbatch,
            config.parcae_decay_floor,
            config.parcae_decay_ceiling,
        )
        self.loop_body.injection.injection_mode = getattr(
            config, "parcae_injection_mode", "legacy_euler"
        )
        self.coda = RWKVStack(config, 2, layer_offset=5)
        self.attnres = AttnResInterface(config.n_embd, num_targets=3)
        self.oe = OEInterface()
        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        head_gain = (
            0.5 * math.sqrt(config.vocab_size / config.n_embd)
            if config.vocab_size > config.n_embd
            else 0.5
        )
        nn.init.orthogonal_(self.lm_head.weight, gain=head_gain)
        self._apply_official_rwkv_init()

    @torch.no_grad()
    def _apply_official_rwkv_init(self) -> None:
        """Apply train_temp matrix and depth-scaled ln_x initialization."""
        blocks = [
            module for module in self.modules()
            if isinstance(module, RWKV7Block)
        ]
        if len(blocks) != 7:
            raise RuntimeError(
                f"official initialization expects 7 RWKV blocks, got {len(blocks)}"
            )
        for block in blocks:
            layer_id = block.layer_id
            nn.init.orthogonal_(block.att.receptance.weight, gain=1.0)
            nn.init.orthogonal_(block.att.key.weight, gain=0.1)
            nn.init.orthogonal_(block.att.value.weight, gain=1.0)
            nn.init.zeros_(block.att.output.weight)
            block.att.ln_x.weight.fill_(
                ((layer_id + 1) / 7) ** 0.7
            )
            block.att.ln_x.bias.zero_()
            nn.init.orthogonal_(block.ffn.key.weight, gain=1.0)
            nn.init.zeros_(block.ffn.value.weight)

    def loop_steps(self, global_step: int, training: bool = True) -> int:
        if not training:
            return self.config.loop_max
        if (
            self.config.loop_sampling_start_step >= 0
            and global_step >= self.config.loop_sampling_start_step
        ):
            depths = torch.tensor(self.config.loop_sampling_depths, dtype=torch.long)
            probs = torch.tensor(self.config.loop_sampling_probs, dtype=torch.float32)
            if depths.numel() != probs.numel() or depths.numel() == 0:
                raise ValueError("loop_sampling_depths and loop_sampling_probs must have equal non-zero length")
            if (probs < 0).any() or probs.sum() <= 0:
                raise ValueError("loop_sampling_probs must be non-negative and have positive sum")
            selected = torch.multinomial(probs / probs.sum(), 1).item()
            return int(depths[selected].item())
        warmup = max(1, self.config.loop_warmup_steps)
        progress = min(1.0, global_step / warmup)
        curriculum_max = max(
            self.config.loop_start,
            min(self.config.loop_max, 1 + int(progress * (self.config.loop_max - 1))),
        )
        # Sample a depth uniformly from the depths currently enabled by the
        # curriculum.  The CPU RNG is checkpointed by train.py, so resuming
        # training remains reproducible.
        return int(torch.randint(self.config.loop_start, curriculum_max + 1, ()).item())

    def sample_loop_plan(self, global_step: int, batch_size: int) -> ParcaeDepthPlan:
        """Sample the paper's Poisson-truncated-full depths per sequence."""
        mean_recurrence = self.config.parcae_mean_recurrence
        backprop_depth = self.config.parcae_mean_backprop_depth
        if mean_recurrence < 1 or backprop_depth < 1:
            raise ValueError("Parcae mean recurrence and backprop depth must be positive")
        if backprop_depth > mean_recurrence:
            raise ValueError("parcae_mean_backprop_depth cannot exceed parcae_mean_recurrence")

        mixed_depths = self.config.parcae_backprop_depths
        mixed_probs = self.config.parcae_backprop_depth_probs
        if mixed_depths is not None:
            depth_values = torch.tensor(mixed_depths, dtype=torch.long)
            depth_probs = torch.tensor(mixed_probs, dtype=torch.float32)
            depth_probs = depth_probs / depth_probs.sum()
            backprop_depth = float((depth_values.float() * depth_probs).sum())
        forward_only_mean = mean_recurrence - backprop_depth
        curriculum_steps = self.config.parcae_curriculum_steps
        if curriculum_steps > 0 and global_step < curriculum_steps:
            fraction = global_step / curriculum_steps
            if self.config.parcae_curriculum_schedule == "1-sqrt":
                fraction = 1.0 - math.sqrt(max(0.0, 1.0 - fraction))
            elif self.config.parcae_curriculum_schedule != "linear":
                raise ValueError("parcae_curriculum_schedule must be 'linear' or '1-sqrt'")
            forward_only_mean = math.ceil(fraction * forward_only_mean)

        if self.config.parcae_sampling_scheme != "poisson-truncated-full":
            raise ValueError("only poisson-truncated-full Parcae sampling is supported")
        shape = (batch_size,) if self.config.parcae_per_sequence else (1,)
        if mixed_depths is None:
            selected_depth = None
        else:
            selected = torch.multinomial(
                depth_probs,
                batch_size if self.config.parcae_per_sequence else 1,
                replacement=True,
            )
            selected_depth = depth_values.index_select(0, selected)
        total = torch.poisson(torch.full(shape, float(forward_only_mean + backprop_depth))).long().clamp_min_(1)
        if selected_depth is not None:
            # A selected differentiable depth is a contract, not merely an
            # upper bound.  Avoid Poisson totals < 4 silently truncating the
            # 15% depth-4 branch to depth 1--3.
            total = torch.maximum(total, selected_depth)
        if mixed_depths is None:
            differentiable = total.clamp_max(int(backprop_depth))
        else:
            differentiable = torch.minimum(total, selected_depth)
        no_grad = total - differentiable
        if not self.config.parcae_per_sequence:
            no_grad = no_grad.expand(batch_size)
            differentiable = differentiable.expand(batch_size)
        return ParcaeDepthPlan(no_grad, differentiable)

    def _forward_hidden(
        self,
        token_ids: torch.Tensor,
        *,
        global_step: int = 0,
        loop_steps: int | ParcaeDepthPlan | None = None,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        def rms(value: torch.Tensor) -> float:
            return float(value.detach().float().square().mean().sqrt())

        if collect_diagnostics:
            self.last_residual_rms = {}
            self.attnres.last_entropy = []
            self.attnres.last_scale = []
        x = self.oe(self.emb(token_ids), token_ids) if self.config.oe_enabled else self.emb(token_ids)
        if collect_diagnostics:
            self.last_residual_rms["embedding"] = rms(x)
        if self.config.attnres_enabled:
            history = [x]
            v_first: torch.Tensor | list[torch.Tensor] = (
                [] if self.config.value_residual_mode == "attnres"
                else torch.empty_like(x)
            )
            candidate, v_first = self.prelude(x, v_first)
            if collect_diagnostics:
                self.last_residual_rms["prelude_candidate"] = rms(candidate)
            x = self.attnres(
                candidate,
                history,
                target=0,
                rms_align=self.config.attnres_rms_align,
                collect_diagnostics=collect_diagnostics,
            )
        else:
            v_first = (
                [] if self.config.value_residual_mode == "attnres"
                else torch.empty_like(x)
            )
            x, v_first = self.prelude(x, v_first)
        if collect_diagnostics:
            self.last_residual_rms["prelude"] = rms(x)
        if loop_steps is None:
            loop_steps = (
                self.sample_loop_plan(global_step, token_ids.shape[0])
                if self.training
                else self.config.loop_max
            )
        if self.config.attnres_enabled:
            history.append(x)
            candidate, v_first = self.loop_body(
                x,
                loop_steps,
                v_first,
                collect_diagnostics=collect_diagnostics,
            )
            if collect_diagnostics:
                self.last_residual_rms["loop_candidate"] = rms(candidate)
            x = self.attnres(
                candidate,
                history,
                target=1,
                rms_align=self.config.attnres_rms_align,
                collect_diagnostics=collect_diagnostics,
            )
            history.append(x)
            candidate, v_first = self.coda(x, v_first)
            if collect_diagnostics:
                self.last_residual_rms["coda_candidate"] = rms(candidate)
            x = self.attnres(
                candidate,
                history,
                target=2,
                rms_align=self.config.attnres_rms_align,
                collect_diagnostics=collect_diagnostics,
            )
        else:
            x, v_first = self.loop_body(
                x,
                loop_steps,
                v_first,
                collect_diagnostics=collect_diagnostics,
            )
            x, v_first = self.coda(x, v_first)
        if collect_diagnostics:
            self.last_residual_rms["loop_or_coda"] = rms(x)
        x = self.norm(x)
        return x

    def forward_last_logits(
        self,
        token_ids: torch.Tensor,
        *,
        loop_steps: int | ParcaeDepthPlan | None = None,
        valid_position: int | None = None,
    ) -> torch.Tensor:
        """Return logits only for one position, avoiding a full [B,T,V] head."""
        hidden = self._forward_hidden(token_ids, loop_steps=loop_steps)
        position = hidden.size(1) - 1 if valid_position is None else valid_position
        selected = hidden[:, position]
        return self.lm_head(selected)

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        *,
        global_step: int = 0,
        loop_steps: int | ParcaeDepthPlan | None = None,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        """Return normalized hidden states without materializing vocabulary logits."""
        return self._forward_hidden(
            token_ids,
            global_step=global_step,
            loop_steps=loop_steps,
            collect_diagnostics=collect_diagnostics,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        global_step: int = 0,
        loop_steps: int | ParcaeDepthPlan | None = None,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        x = self.forward_hidden(
            token_ids,
            global_step=global_step,
            loop_steps=loop_steps,
            collect_diagnostics=collect_diagnostics,
        )
        return self.lm_head(x)

    def init_incremental_state(self, batch_size: int, *, device: torch.device | None = None) -> dict:
        """Create state shared by batched prefill and single-token decode."""
        device = device or self.emb.weight.device
        dtype = self.emb.weight.dtype
        loop_states = []
        for _ in range(self.config.loop_max):
            loop_states.append({
                "rwkv": self.loop_body.body[0].init_step_state(batch_size, device, dtype),
                "attention": self.loop_body.body[1].init_step_state(batch_size, device, dtype),
            })
        return {
            "prelude": self.prelude.init_step_state(batch_size, device, dtype),
            "loop": loop_states,
            "coda": self.coda.init_step_state(batch_size, device, dtype),
            "position": 0,
            "loop_steps": None,
        }

    def _resolve_incremental_steps(
        self,
        state: dict,
        loop_steps: int | None,
    ) -> int:
        steps = self.config.loop_max if loop_steps is None else loop_steps
        if not 1 <= steps <= len(state["loop"]):
            raise ValueError(
                f"loop_steps must be in [1, {len(state['loop'])}], got {steps}"
            )
        previous_steps = state.get("loop_steps")
        if previous_steps is not None and previous_steps != steps:
            raise ValueError(
                "loop_steps cannot change after incremental state has advanced: "
                f"state uses {previous_steps}, requested {steps}"
            )
        state["loop_steps"] = steps
        return steps

    @torch.no_grad()
    def prefill_incremental(
        self,
        token_ids: torch.Tensor,
        state: dict,
        *,
        loop_steps: int | None = None,
        return_all_logits: bool = False,
        chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Append a batched prompt, optionally in bounded prefill chunks."""
        if self.config.attention_impl != "sl_frpa":
            raise RuntimeError(
                "batched incremental prefill requires attention_impl='sl_frpa'"
            )
        if self.config.value_residual_mode != "native":
            raise RuntimeError(
                "batched incremental prefill currently requires "
                "value_residual_mode='native'"
            )
        if token_ids.ndim != 2:
            raise ValueError(
                f"prefill token_ids must be [batch, time], got {tuple(token_ids.shape)}"
            )
        if token_ids.shape[1] < 1:
            raise ValueError("prefill requires at least one token")
        steps = self._resolve_incremental_steps(state, loop_steps)
        if chunk_size is not None and chunk_size < 1:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        chunk_size = token_ids.shape[1] if chunk_size is None else chunk_size
        outputs = []
        for begin in range(0, token_ids.shape[1], chunk_size):
            outputs.append(self._prefill_incremental_chunk(
                token_ids[:, begin:begin + chunk_size],
                state,
                steps=steps,
                return_all_logits=return_all_logits,
            ))
        if return_all_logits:
            return torch.cat(outputs, dim=1), state
        return outputs[-1], state

    def _prefill_incremental_chunk(
        self,
        token_ids: torch.Tensor,
        state: dict,
        *,
        steps: int,
        return_all_logits: bool,
    ) -> torch.Tensor:
        start = state.get("position", 0)
        end = start + token_ids.shape[1]
        for index in range(steps):
            cache = state["loop"][index]["attention"]
            if cache.position != start:
                raise ValueError(
                    f"loop {index} attention cache position mismatch: "
                    f"position={cache.position}, expected={start}"
                )
            if end > cache.capacity:
                raise ValueError(
                    f"prefill end position {end} exceeds cache capacity "
                    f"{cache.capacity}"
                )

        x = self.emb(token_ids)
        v_first = torch.empty_like(x)
        x, v_first, state["prelude"] = self.prelude.forward_sequence_state(
            x, v_first, state["prelude"]
        )

        injection = self.loop_body.pre_norm(x)
        latent = self.loop_body.inference_state.to(
            dtype=x.dtype, device=x.device
        ).expand_as(injection)
        for index in range(steps):
            loop_state = state["loop"][index]
            latent = self.loop_body.injection(latent, injection)
            latent, v_first, loop_state["rwkv"] = (
                self.loop_body.body[0].forward_sequence_state(
                    latent,
                    v_first,
                    loop_state["rwkv"],
                )
            )
            latent, loop_state["attention"] = self.loop_body.body[1].prefill(
                latent, loop_state["attention"]
            )

        x = self.loop_body.output_projection(latent)
        x, v_first, state["coda"] = self.coda.forward_sequence_state(
            x, v_first, state["coda"]
        )
        x = self.norm(x)
        state["position"] = end
        logits_input = x if return_all_logits else x[:, -1]
        return self.lm_head(logits_input)

    @torch.no_grad()
    def forward_incremental(
        self,
        token_ids: torch.Tensor,
        state: dict,
        *,
        loop_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Decode one token using RWKV recurrent state and Attention K/V caches."""
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids must be [batch], got {tuple(token_ids.shape)}")
        steps = self._resolve_incremental_steps(state, loop_steps)
        x = self.emb(token_ids).unsqueeze(1)
        v_first: torch.Tensor | list[torch.Tensor] = (
            [] if self.config.value_residual_mode == "attnres"
            else torch.empty_like(x[:, 0])
        )
        x, v_first, state["prelude"] = self.prelude.forward_step(
            x, v_first, state["prelude"]
        )
        injection = self.loop_body.pre_norm(x)
        latent = self.loop_body.inference_state.to(dtype=x.dtype, device=x.device).expand_as(injection)
        for index in range(steps):
            loop_state = state["loop"][index]
            latent = self.loop_body.injection(latent, injection)
            latent, v_first, loop_state["rwkv"] = self.loop_body.body[0].forward_step(
                latent, v_first, loop_state["rwkv"]
            )
            latent, loop_state["attention"] = self.loop_body.body[1].forward_step(latent, loop_state["attention"])
        x, v_first, state["coda"] = self.coda.forward_step(
            self.loop_body.output_projection(latent), v_first, state["coda"]
        )
        x = self.norm(x)
        state["position"] = state.get("position", 0) + 1
        return self.lm_head(x[:, 0]), state

    def parameter_report(self) -> dict[str, int]:
        return {"total": sum(p.numel() for p in self.parameters()), "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)}
