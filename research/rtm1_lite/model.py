from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.rwkv7_reference.rwkv7_core import RMSNorm, RWKV7Block, RWKV7Config

from .config import RTM1Config


def cosine_widths(count: int, base: int, front: float, back: float) -> list[int]:
    """Create monotone, 32-aligned FFN widths with a cosine taper."""
    values = []
    for index in range(count):
        x = (index + 0.5) / count
        scale = back + (front - back) * 0.5 * (1.0 + math.cos(math.pi * x))
        values.append(max(32, int(round(base * scale / 32)) * 32))
    return values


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


class RWKVStack(nn.Module):
    def __init__(
        self,
        config: RTM1Config,
        widths: list[int],
        *,
        global_widths: list[int] | None = None,
        layer_offset: int = 0,
    ) -> None:
        super().__init__()
        rwkv_config = RWKV7Config(
            vocab_size=config.vocab_size,
            n_layer=len(widths),
            n_embd=config.n_embd,
            ctx_len=config.ctx_len,
            head_size=config.head_size,
            dim_ffn=config.base_ffn,
            dim_ffn_by_layer=tuple(widths),
            lora_rank_style=config.lora_rank_style,
            backend=config.backend,
            cuda_chunk_len=config.cuda_chunk_len,
            norm_type="rmsnorm",
            value_residual_mode=config.value_residual_mode,
        )
        self.blocks = nn.ModuleList(
            [
                RWKV7Block(
                    rwkv_config,
                    local_layer_id,
                    init_layer_id=(
                        layer_offset + local_layer_id
                        if global_widths is not None
                        else None
                    ),
                    init_n_layer=(
                        len(global_widths)
                        if global_widths is not None
                        else None
                    ),
                )
                for local_layer_id in range(len(widths))
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_first = [] if self.blocks[0].att.config.value_residual_mode == "attnres" else torch.empty_like(x)
        for block in self.blocks:
            x, v_first = block(x, v_first)
        return x

    def init_step_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        if self.blocks[0].att.config.backend != "torch":
            raise RuntimeError("incremental RTM inference currently requires backend='torch'")
        block = self.blocks[0]
        h, n = block.att.n_head, block.att.head_size
        layers = len(self.blocks)
        return {
            "kv": torch.zeros(batch_size, layers, h, n, n, device=device, dtype=torch.float32),
            "att_x": torch.zeros(batch_size, layers, block.att.config.n_embd, device=device, dtype=dtype),
            "ffn_x": torch.zeros(batch_size, layers, block.att.config.n_embd, device=device, dtype=dtype),
        }

    def forward_step(self, x: torch.Tensor, state: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        sequence = x.ndim == 3
        if sequence:
            x = x[:, 0]
        v_first = torch.empty_like(x)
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
        return (x.unsqueeze(1) if sequence else x), result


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

    def __init__(self, dim: int, decay_target: float) -> None:
        super().__init__()
        if not 0.0 < decay_target < 1.0:
            raise ValueError("parcae_decay_target must be in (0, 1)")
        self.A_log = nn.Parameter(torch.zeros(dim))
        target_dt = -math.log(decay_target)
        inverse_softplus = target_dt + math.log(-math.expm1(-target_dt))
        self.dt_bias = nn.Parameter(torch.full((dim,), inverse_softplus))
        self.B = nn.Parameter(torch.eye(dim))

    def forward(self, state: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
        decay, injected = self.prepare(injection)
        return self.apply_prepared(state, decay, injected)

    def prepare(self, injection: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute loop-invariant transition terms exactly once per forward."""
        dt = F.softplus(self.dt_bias)
        decay = torch.exp(-dt * torch.exp(self.A_log)).to(dtype=injection.dtype)
        injected = F.linear(injection, self.B.to(dtype=injection.dtype))
        injected = injected * dt.to(dtype=injection.dtype).view(1, 1, -1)
        return decay, injected

    @staticmethod
    def apply_prepared(
        state: torch.Tensor,
        decay: torch.Tensor,
        injected: torch.Tensor,
    ) -> torch.Tensor:
        return state * decay.view(1, 1, -1) + injected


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
    ) -> None:
        super().__init__()
        self.body = body
        self.pre_norm = RMSNorm(dim)
        self.injection = ParcaeDiagonalInjection(dim, decay_target)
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
    ) -> torch.Tensor:
        transition = self.injection.apply_prepared(state, decay, injected)
        return self.body(transition)

    def _run_active_step(
        self,
        state: torch.Tensor,
        decay: torch.Tensor,
        injected: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Run one recurrence only for active batch rows."""
        if bool(active.all()):
            return self._step_prepared(state, decay, injected)
        indices = active.nonzero(as_tuple=False).flatten().to(device=state.device)
        next_active = self._step_prepared(
            state.index_select(0, indices),
            decay,
            injected.index_select(0, indices),
        )
        return state.index_copy(0, indices, next_active)

    def forward(self, x: torch.Tensor, steps: int | ParcaeDepthPlan) -> torch.Tensor:
        injection = self.pre_norm(x)
        if not self.training:
            state = self.inference_state.to(dtype=injection.dtype, device=injection.device).expand_as(injection)
        else:
            state = self._initialize_state(injection)
        decay, injected = self.injection.prepare(injection)
        if isinstance(steps, int):
            for _ in range(steps):
                state = self._step_prepared(state, decay, injected)
            self.last_active_sequence_steps = steps * x.shape[0]
            self.last_full_batch_equivalent_steps = float(steps)
            return self.output_projection(state)

        no_grad_steps = steps.no_grad_steps.detach().cpu()
        with_grad_steps = steps.with_grad_steps.detach().cpu()
        self.last_active_sequence_steps = int((no_grad_steps + with_grad_steps).sum())
        self.last_full_batch_equivalent_steps = (
            self.last_active_sequence_steps / max(1, x.shape[0])
        )
        with torch.no_grad():
            for step in range(int(no_grad_steps.max())):
                active = step < no_grad_steps
                if bool(active.any()):
                    if self.active_subbatch:
                        state = self._run_active_step(state, decay, injected, active)
                    else:
                        next_state = self._step_prepared(state, decay, injected)
                        mask = active.to(device=x.device).view(-1, 1, 1)
                        state = torch.where(mask, next_state, state)
        for step in range(int(with_grad_steps.max())):
            active = step < with_grad_steps
            if bool(active.any()):
                if self.active_subbatch:
                    state = self._run_active_step(state, decay, injected, active)
                else:
                    next_state = self._step_prepared(state, decay, injected)
                    mask = active.to(device=x.device).view(-1, 1, 1)
                    state = torch.where(mask, next_state, state)
        return self.output_projection(state)


class RTM1Lite(nn.Module):
    """Prelude(2 RWKV) -> looped Block(3 RWKV + 1 attention) -> Coda(2 RWKV)."""

    def __init__(self, config: RTM1Config) -> None:
        super().__init__()
        if config.n_embd % config.head_size:
            raise ValueError("n_embd must be divisible by head_size")
        if config.backend == "cuda" and config.head_size != 64:
            raise ValueError("the bundled RWKV-7 CUDA kernel requires head_size=64")
        self.config = config
        if config.ffn_width_style == "tapered":
            widths = cosine_widths(
                8, config.base_ffn, config.taper_front, config.taper_back
            )
        elif config.ffn_width_style == "uniform":
            widths = [config.base_ffn] * 8
        else:
            raise ValueError(
                f"unknown ffn_width_style: {config.ffn_width_style}"
            )
        if config.rwkv_init_style not in {"current", "official_global"}:
            raise ValueError(
                f"unknown rwkv_init_style: {config.rwkv_init_style}"
            )
        self.widths = tuple(widths)
        self.emb = nn.Embedding(config.vocab_size, config.n_embd)
        # Tied embeddings must use a variance-preserving scale.  The default
        # nn.Embedding init has std ~= 1, which makes the input token's
        # residual contribution produce a spurious self-logit of O(sqrt(d)).
        # Use the standard 1/sqrt(d) scale so embedding rows have O(1) norm.
        # An identity-like residual followed by RMSNorm can still create an
        # O(sqrt(d)) tied self-logit; config.logit_rescale independently
        # controls the T5-style output-side 1/sqrt(d) protection.
        nn.init.normal_(self.emb.weight, mean=0.0, std=config.n_embd ** -0.5)
        global_rwkv_widths = (
            [*widths[:5], *widths[6:]]
            if config.rwkv_init_style == "official_global"
            else None
        )
        self.prelude = RWKVStack(
            config,
            widths[:2],
            global_widths=global_rwkv_widths,
            layer_offset=0,
        )
        body_rwkv = RWKVStack(
            config,
            widths[2:5],
            global_widths=global_rwkv_widths,
            layer_offset=2,
        )
        attention = CausalAttentionLayer(
            config.n_embd,
            config.n_embd // config.head_size,
            widths[5],
            rope_fraction=config.attention_rope_fraction,
            output_gate=config.attention_output_gate,
        )
        self.loop_body = ParcaeLoop(
            nn.Sequential(body_rwkv, attention),
            config.n_embd,
            config.parcae_decay_target,
            config.parcae_state_init,
            config.parcae_state_init_std,
            config.parcae_active_subbatch,
        )
        self.coda = RWKVStack(
            config,
            widths[6:],
            global_widths=global_rwkv_widths,
            layer_offset=5,
        )
        self.attnres = AttnResInterface(config.n_embd, num_targets=3)
        self.oe = OEInterface()
        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.emb.weight
        if config.rwkv_init_style == "official_global":
            # The official train_temp prepare stage consumes RNG while
            # overwriting RWKV weights. Preserve the post-construction RNG so
            # matched runs draw identical Parcae states and loop-depth plans.
            cpu_rng = torch.get_rng_state()
            try:
                self._apply_official_global_rwkv_init()
            finally:
                torch.set_rng_state(cpu_rng)

    @torch.no_grad()
    def _apply_official_global_rwkv_init(self) -> None:
        """Apply train_temp's matrix and depth-scaled ln_x initialization.

        Embedding/head, RMSNorm versus LayerNorm, the RTM attention layer, and
        Parcae remain unchanged so this is a matched RWKV-initialization
        ablation rather than a conversion to the full official architecture.
        """
        blocks = [
            module for module in self.modules()
            if isinstance(module, RWKV7Block)
        ]
        if len(blocks) != 7:
            raise RuntimeError(
                f"official_global initialization expects 7 RWKV blocks, got {len(blocks)}"
            )
        for block in blocks:
            layer_id = block.att.init_layer_id
            n_layer = block.att.init_n_layer
            nn.init.orthogonal_(block.att.receptance.weight, gain=1.0)
            nn.init.orthogonal_(block.att.key.weight, gain=0.1)
            nn.init.orthogonal_(block.att.value.weight, gain=1.0)
            nn.init.zeros_(block.att.output.weight)
            block.att.ln_x.weight.fill_(
                ((layer_id + 1) / n_layer) ** 0.7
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
        total = torch.poisson(torch.full(shape, float(forward_only_mean + backprop_depth))).long().clamp_min_(1)
        differentiable = total.clamp_max(backprop_depth)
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
            candidate = self.prelude(x)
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
            x = self.prelude(x)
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
            candidate = self.loop_body(x, loop_steps)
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
            candidate = self.coda(x)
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
            x = self.loop_body(x, loop_steps)
            x = self.coda(x)
        if collect_diagnostics:
            self.last_residual_rms["loop_or_coda"] = rms(x)
        x = self.norm(x)
        if self.config.logit_rescale:
            x = x * (self.config.n_embd ** -0.5)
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
        """Create a stateful single-token decoder state.

        This path is intentionally Torch-backend only until the fused CUDA
        kernels expose external recurrent state tensors.
        """
        if self.config.backend != "torch":
            raise RuntimeError("stateful incremental inference requires config.backend='torch'")
        device = device or self.emb.weight.device
        dtype = self.emb.weight.dtype
        loop_states = []
        for _ in range(self.config.loop_max):
            loop_states.append({
                "rwkv": self.loop_body.body[0].init_step_state(batch_size, device, dtype),
                "attention": {
                    "k": torch.empty(batch_size, self.config.n_embd // self.config.head_size, 0, self.config.head_size, device=device, dtype=dtype),
                    "v": torch.empty(batch_size, self.config.n_embd // self.config.head_size, 0, self.config.head_size, device=device, dtype=dtype),
                },
            })
        return {
            "prelude": self.prelude.init_step_state(batch_size, device, dtype),
            "loop": loop_states,
            "coda": self.coda.init_step_state(batch_size, device, dtype),
        }

    @torch.no_grad()
    def forward_incremental(
        self,
        token_ids: torch.Tensor,
        state: dict,
        *,
        loop_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Decode one token using RWKV recurrent state and Attention K/V caches."""
        if self.config.backend != "torch":
            raise RuntimeError("stateful incremental inference requires config.backend='torch'")
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids must be [batch], got {tuple(token_ids.shape)}")
        steps = self.config.loop_max if loop_steps is None else loop_steps
        if not 1 <= steps <= len(state["loop"]):
            raise ValueError(f"loop_steps must be in [1, {len(state['loop'])}], got {steps}")
        x = self.emb(token_ids).unsqueeze(1)
        x, state["prelude"] = self.prelude.forward_step(x, state["prelude"])
        injection = self.loop_body.pre_norm(x)
        latent = self.loop_body.inference_state.to(dtype=x.dtype, device=x.device).expand_as(injection)
        for index in range(steps):
            loop_state = state["loop"][index]
            latent = self.loop_body.injection(latent, injection)
            latent, loop_state["rwkv"] = self.loop_body.body[0].forward_step(latent, loop_state["rwkv"])
            latent, loop_state["attention"] = self.loop_body.body[1].forward_step(latent, loop_state["attention"])
        x, state["coda"] = self.coda.forward_step(self.loop_body.output_projection(latent), state["coda"])
        x = self.norm(x)
        if self.config.logit_rescale:
            x = x * (self.config.n_embd ** -0.5)
        return self.lm_head(x[:, 0]), state

    def parameter_report(self) -> dict[str, int]:
        return {"total": sum(p.numel() for p in self.parameters()), "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)}
