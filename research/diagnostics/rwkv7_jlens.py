from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

try:
    from ..rwkv7_reference.rwkv7_core import RWKV7
except ImportError:
    from rwkv7_core import RWKV7


@dataclass
class RWKV7JacobianLens:
    """A fitted residual-stream Jacobian lens.

    Each matrix has shape ``[target_channel, source_channel]`` and maps a
    post-block residual into the selected target-layer residual coordinates.
    """

    jacobians: dict[int, torch.Tensor]
    n_prompts: int
    n_tokens: int
    n_embd: int
    target_layer_id: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def transform(self, layer_id: int, residual: torch.Tensor) -> torch.Tensor:
        jacobian = self.jacobians[layer_id].to(device=residual.device, dtype=residual.dtype)
        return torch.einsum("oi,...i->...o", jacobian, residual)

    def logits(self, model: RWKV7, layer_id: int, residual: torch.Tensor) -> torch.Tensor:
        mapped = self.transform(layer_id, residual)
        return model.head(model.ln_out(mapped))

    def save(self, path: str | Path) -> None:
        payload = {
            "format": "rwkv7_residual_jacobian_lens_v2",
            "jacobians": {layer: value.detach().cpu() for layer, value in self.jacobians.items()},
            "n_prompts": self.n_prompts,
            "n_tokens": self.n_tokens,
            "n_embd": self.n_embd,
            "target_layer_id": self.target_layer_id,
            "metadata": self.metadata,
        }
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path: str | Path, *, map_location: str | torch.device = "cpu") -> RWKV7JacobianLens:
        payload: dict[str, Any] = torch.load(Path(path), map_location=map_location, weights_only=True)
        if payload.get("format") not in {
            "rwkv7_residual_jacobian_lens_v1",
            "rwkv7_residual_jacobian_lens_v2",
        }:
            raise ValueError("not an RWKV-7 residual Jacobian lens artifact")
        return cls(
            jacobians={int(layer): value for layer, value in payload["jacobians"].items()},
            n_prompts=int(payload["n_prompts"]),
            n_tokens=int(payload["n_tokens"]),
            n_embd=int(payload["n_embd"]),
            target_layer_id=(
                None
                if payload.get("target_layer_id") is None
                else int(payload["target_layer_id"])
            ),
            metadata=dict(payload.get("metadata", {})),
        )


class RWKV7JacobianProbe:
    """Fit Anthropic-style average Jacobians to RWKV post-block residuals.

    The estimator averages uniformly over prompts and over valid causal
    source/target pairs ``(t, t')`` where ``t' >= t``. Causality means one VJP
    over all target positions contains exactly those non-zero dependencies, so
    the estimator does not need a quadratic loop over token positions.
    """

    def __init__(
        self,
        model: RWKV7,
        *,
        layer_ids: Iterable[int] | None = None,
        target_layer_id: int | None = None,
        dim_batch: int = 32,
        accumulation_device: str | torch.device = "cpu",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if model.config.backend != "torch":
            raise ValueError("RWKV7JacobianProbe currently requires config.backend='torch'")
        if dim_batch <= 0:
            raise ValueError("dim_batch must be positive")

        self.model = model
        self.target_layer_id = (
            model.config.n_layer - 1
            if target_layer_id is None
            else target_layer_id
        )
        if not 0 <= self.target_layer_id < model.config.n_layer:
            raise ValueError(f"invalid target_layer_id {self.target_layer_id}")
        self.layer_ids = tuple(range(model.config.n_layer) if layer_ids is None else layer_ids)
        if not self.layer_ids:
            raise ValueError("at least one layer must be selected")
        if len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError("layer_ids must be unique")
        for layer_id in self.layer_ids:
            if not 0 <= layer_id < model.config.n_layer:
                raise ValueError(f"invalid layer_id {layer_id}")
            if layer_id > self.target_layer_id:
                raise ValueError(
                    f"source layer {layer_id} is after target layer {self.target_layer_id}"
                )

        self.dim_batch = dim_batch
        self.accumulation_device = torch.device(accumulation_device)
        self.metadata = {} if metadata is None else dict(metadata)

    def fit(
        self,
        token_batches: Iterable[torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
        *,
        max_batches: int | None = None,
    ) -> RWKV7JacobianLens:
        """Fit a lens from token batches.

        A batch may be either ``tokens`` with shape ``[B,T]`` or
        ``(tokens, attention_mask)``. The boolean mask has shape ``[B,T]`` and
        must describe a contiguous valid prefix for every prompt.
        """

        d_model = self.model.config.n_embd
        sums = {
            layer_id: torch.zeros(
                d_model,
                d_model,
                dtype=torch.float64,
                device=self.accumulation_device,
            )
            for layer_id in self.layer_ids
        }
        n_prompts = 0
        n_tokens = 0
        was_training = self.model.training
        self.model.eval()
        try:
            for batch_index, batch in enumerate(token_batches):
                if max_batches is not None and batch_index >= max_batches:
                    break
                tokens, attention_mask = self._unpack_batch(batch)
                batch_sums, batch_prompts, batch_tokens = self._fit_batch(tokens, attention_mask)
                for layer_id, value in batch_sums.items():
                    sums[layer_id].add_(value.to(self.accumulation_device, dtype=torch.float64))
                n_prompts += batch_prompts
                n_tokens += batch_tokens
        finally:
            self.model.train(was_training)

        if n_prompts == 0:
            raise ValueError("token_batches contained no valid prompts")
        return RWKV7JacobianLens(
            jacobians={
                layer_id: (value / n_prompts).to(torch.float32)
                for layer_id, value in sums.items()
            },
            n_prompts=n_prompts,
            n_tokens=n_tokens,
            n_embd=d_model,
            target_layer_id=self.target_layer_id,
            metadata=self.metadata,
        )

    def _unpack_batch(
        self,
        batch: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch, tuple):
            tokens, attention_mask = batch
        else:
            tokens = batch
            attention_mask = torch.ones_like(tokens, dtype=torch.bool)
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, time]")
        if attention_mask.shape != tokens.shape:
            raise ValueError("attention_mask must have the same shape as tokens")
        attention_mask = attention_mask.to(device=tokens.device, dtype=torch.bool)
        lengths = attention_mask.sum(dim=1)
        expected = torch.arange(tokens.size(1), device=tokens.device)[None, :] < lengths[:, None]
        if not torch.equal(attention_mask, expected):
            raise ValueError("attention_mask must describe a contiguous valid prefix")
        return tokens, attention_mask

    def _fit_batch(
        self,
        tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[dict[int, torch.Tensor], int, int]:
        residuals: dict[int, torch.Tensor] = {}
        target_residuals: list[torch.Tensor] = []
        handles = []
        for layer_id in self.layer_ids:
            def capture(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: Any, *, layer: int = layer_id) -> None:
                residuals[layer] = output[0]

            handles.append(self.model.blocks[layer_id].register_forward_hook(capture))
        handles.append(
            self.model.blocks[self.target_layer_id].register_forward_hook(
                lambda _module, _inputs, output: target_residuals.append(output[0])
            )
        )

        try:
            self.model(tokens)
        finally:
            for handle in handles:
                handle.remove()

        target_residual = target_residuals[0]

        lengths = attention_mask.sum(dim=1)
        valid_prompts = lengths > 0
        if not bool(valid_prompts.any()):
            return {
                layer_id: torch.zeros(
                    self.model.config.n_embd,
                    self.model.config.n_embd,
                    dtype=torch.float32,
                    device=tokens.device,
                )
                for layer_id in self.layer_ids
            }, 0, 0

        pair_counts = lengths * (lengths + 1) // 2
        prompt_weights = torch.zeros(
            tokens.size(0),
            device=target_residual.device,
            dtype=target_residual.dtype,
        )
        prompt_weights[valid_prompts] = pair_counts[valid_prompts].to(target_residual.dtype).reciprocal()
        target_weights = attention_mask.to(target_residual.dtype) * prompt_weights[:, None]
        source_mask = attention_mask.to(target_residual.dtype)

        d_model = target_residual.size(-1)
        batch_sums = {
            layer_id: torch.zeros(
                d_model,
                d_model,
                dtype=torch.float32,
                device=target_residual.device,
            )
            for layer_id in self.layer_ids
        }
        chunks = list(range(0, d_model, self.dim_batch))
        inputs = tuple(residuals[layer_id] for layer_id in self.layer_ids)
        for chunk_index, start in enumerate(chunks):
            stop = min(start + self.dim_batch, d_model)
            channels = torch.arange(start, stop, device=target_residual.device)
            cotangents = torch.zeros(
                stop - start,
                *target_residual.shape,
                device=target_residual.device,
                dtype=target_residual.dtype,
            )
            cotangents[
                torch.arange(stop - start, device=target_residual.device),
                :,
                :,
                channels,
            ] = target_weights
            gradients = torch.autograd.grad(
                outputs=target_residual,
                inputs=inputs,
                grad_outputs=cotangents,
                retain_graph=chunk_index + 1 < len(chunks),
                is_grads_batched=True,
                allow_unused=False,
            )
            for layer_id, gradient in zip(self.layer_ids, gradients, strict=True):
                # [output_channel, batch, source_time, input_channel]
                rows = (gradient * source_mask[None, :, :, None]).sum(dim=(1, 2))
                batch_sums[layer_id][start:stop].copy_(rows.float())

        return batch_sums, int(valid_prompts.sum()), int(lengths[valid_prompts].sum())
