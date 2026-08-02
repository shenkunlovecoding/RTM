from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class CausalLMLoss:
    """Exact causal LM loss with an optional fused linear-cross-entropy path."""

    backend: str = "auto"
    fused_min_tokens: int = 20000

    def __post_init__(self) -> None:
        if self.backend not in {"auto", "torch", "liger", "cce", "cce_compile"}:
            raise ValueError(
                "loss_backend must be 'auto', 'torch', 'liger', 'cce', or 'cce_compile'"
            )
        if self.fused_min_tokens < 1:
            raise ValueError("fused_loss_min_tokens must be positive")
        self._liger = None
        self._cce = None
        self.resolved_backend = self.backend
        if self.backend in {"auto", "cce", "cce_compile"}:
            try:
                from cut_cross_entropy import linear_cross_entropy
            except ImportError:
                if self.backend in {"cce", "cce_compile"}:
                    raise RuntimeError(
                        "loss_backend='cce' requires the optional cut-cross-entropy package"
                    ) from None
            else:
                self._cce = linear_cross_entropy
        if self.backend in {"auto", "liger"}:
            try:
                from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
            except ImportError:
                if self.backend == "liger":
                    raise RuntimeError(
                        "loss_backend='liger' requires the optional liger-kernel package"
                    ) from None
            else:
                self._liger = LigerFusedLinearCrossEntropyLoss(
                    reduction="mean",
                    accum_dtype=torch.float32,
                )

    def __call__(
        self,
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_targets = targets.reshape(-1)
        selected = self.resolve_backend(hidden.is_cuda, flat_hidden.shape[0])
        self.resolved_backend = selected
        if selected in {"cce", "cce_compile"} and self._cce is not None and hidden.is_cuda:
            return self._cce(
                flat_hidden,
                lm_head_weight,
                flat_targets,
                reduction="mean",
                filter_eps=None,
                filter_e_grad=False,
                filter_c_grad=False,
                accum_e_fp32=True,
                accum_c_fp32=True,
                impl="torch_compile" if selected == "cce_compile" else "cce",
            )
        if selected == "liger" and self._liger is not None and hidden.is_cuda:
            return self._liger(lm_head_weight, flat_hidden, flat_targets)
        logits = F.linear(hidden, lm_head_weight)
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            flat_targets,
        )

    def resolve_backend(self, is_cuda: bool, token_count: int) -> str:
        selected = self.backend
        if selected == "auto":
            if is_cuda and token_count >= self.fused_min_tokens:
                selected = "liger" if self._liger is not None else "cce"
            elif is_cuda and self._cce is not None:
                selected = "cce_compile"
            elif is_cuda and self._liger is not None:
                selected = "liger"
            else:
                selected = "torch"
        return selected
