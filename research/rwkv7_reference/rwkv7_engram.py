from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


ENGRAM_VARIANTS = {"real", "randomized", "uniform", "mlp"}


@dataclass
class EngramConfig:
    """Configuration for the small, single-stream Engram experiment."""

    layers: tuple[int, ...] = (1,)
    variant: str = "real"
    memory_dim: int = 128
    table_size: int = 4093
    ngram_orders: tuple[int, ...] = (2, 3)
    hash_heads: int = 2
    seed: int = 42
    zero_init_output: bool = False
    record_stats: bool = True

    def validate(self, *, n_layer: int) -> None:
        if self.variant not in ENGRAM_VARIANTS:
            raise ValueError(f"unknown Engram variant: {self.variant}")
        if not self.layers or any(layer < 0 or layer >= n_layer for layer in self.layers):
            raise ValueError(f"Engram layers must be in [0, {n_layer}), got {self.layers}")
        if self.memory_dim <= 0 or self.table_size <= 1 or self.hash_heads <= 0:
            raise ValueError("Engram dimensions, table size, and hash heads must be positive")
        if not self.ngram_orders or min(self.ngram_orders) < 1:
            raise ValueError("ngram_orders must contain positive integers")


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)


class RWKV7Engram(nn.Module):
    """Deterministic n-gram lookup plus a hidden-conditioned read gate.

    The Lite version intentionally omits mHC multi-stream routing and the short
    causal convolution. It retains the payload/read-path separation required by
    the Real, Randomized, Uniform, and MLP controls in Experiment.md.
    """

    def __init__(self, config: EngramConfig, n_embd: int):
        super().__init__()
        self.config = config
        self.n_embd = n_embd
        self.max_ngram = max(config.ngram_orders)
        lookup_count = len(config.ngram_orders) * config.hash_heads

        if config.variant == "mlp":
            self.mlp_payload = nn.Linear(n_embd, config.memory_dim, bias=False)
            self.tables = nn.ModuleList()
        else:
            self.mlp_payload = None
            table_size = 1 if config.variant == "uniform" else config.table_size
            self.tables = nn.ModuleList(
                nn.Embedding(table_size, config.memory_dim) for _ in range(lookup_count)
            )

        self.key_proj = nn.Linear(config.memory_dim, n_embd, bias=False)
        self.value_proj = nn.Linear(config.memory_dim, n_embd, bias=False)
        self.last_stats: dict[str, float] = {}
        self.enabled = True
        self.capture_aux = False
        self.last_aux_hidden: torch.Tensor | None = None
        self.last_aux_output: torch.Tensor | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.config.seed)
        if self.mlp_payload is not None:
            nn.init.normal_(
                self.mlp_payload.weight,
                std=1.0 / math.sqrt(self.n_embd),
                generator=generator,
            )
        for table in self.tables:
            nn.init.normal_(table.weight, std=1.0, generator=generator)
            if self.config.variant in {"randomized", "uniform"}:
                table.weight.requires_grad_(False)
        nn.init.normal_(
            self.key_proj.weight,
            std=1.0 / math.sqrt(self.config.memory_dim),
            generator=generator,
        )
        if self.config.zero_init_output:
            nn.init.zeros_(self.value_proj.weight)
        else:
            nn.init.normal_(
                self.value_proj.weight,
                std=0.02 / math.sqrt(self.config.memory_dim),
                generator=generator,
            )

    def _hash(self, token_ids: torch.Tensor, order: int, head: int) -> torch.Tensor:
        modulus = self.config.table_size
        value = torch.full_like(token_ids, 1_000_003 + 97 * order + head)
        padded = F.pad(token_ids, (order - 1, 0), value=-1)
        for offset in range(order):
            part = padded[..., offset : offset + token_ids.size(-1)]
            value = torch.remainder(
                value * (1_000_033 + 2 * head) + part + 2,
                modulus,
            )
        return value

    def hash_ids(self, token_ids: torch.Tensor) -> list[torch.Tensor]:
        if token_ids.ndim != 2:
            raise ValueError(f"token_ids must be [B,T], got {tuple(token_ids.shape)}")
        return [
            self._hash(token_ids, order, head)
            for order in self.config.ngram_orders
            for head in range(self.config.hash_heads)
        ]

    def _payload(self, token_ids: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if self.mlp_payload is not None:
            return self.mlp_payload(hidden)
        if self.config.variant == "uniform":
            return self.tables[0].weight[0].to(hidden.dtype).expand(*hidden.shape[:-1], -1)
        vectors = [
            table(index).to(hidden.dtype)
            for table, index in zip(self.tables, self.hash_ids(token_ids), strict=True)
        ]
        return torch.stack(vectors, dim=0).mean(dim=0)

    def forward(self, token_ids: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return torch.zeros_like(hidden)
        payload = self._payload(token_ids, hidden)
        key = self.key_proj(payload)
        value = self.value_proj(payload)
        gate_logits = (
            (_rms_norm(hidden) * _rms_norm(key)).sum(dim=-1, keepdim=True)
            / math.sqrt(self.n_embd)
        )
        gate = torch.sigmoid(gate_logits)
        output = gate * value
        if self.capture_aux:
            self.last_aux_hidden = hidden
            self.last_aux_output = output
        if self.config.record_stats:
            self.last_stats = {
                "gate_mean": float(gate.detach().float().mean()),
                "gate_std": float(gate.detach().float().std(unbiased=False)),
                "payload_rms": float(payload.detach().float().pow(2).mean().sqrt()),
                "output_rms": float(output.detach().float().pow(2).mean().sqrt()),
            }
        return output

    def forward_step(
        self,
        token_ids: torch.Tensor,
        token_history: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        if token_ids.ndim != 1 or hidden.ndim != 2:
            raise ValueError("forward_step expects token_ids [B] and hidden [B,C]")
        suffix = torch.cat((token_history, token_ids[:, None]), dim=1)
        return self(suffix, hidden[:, None, :])[:, -1]
