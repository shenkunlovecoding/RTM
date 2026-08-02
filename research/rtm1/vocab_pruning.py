"""Vocabulary selection and checkpoint row-remapping helpers."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from .slow_tokenizer import RWKV_TOKENIZER


def select_keep_ids(
    tokenizer: RWKV_TOKENIZER,
    target_vocab_size: int,
    *,
    preserve_ids: set[int] | None = None,
    frequency: Mapping[int, int] | None = None,
) -> list[int]:
    """Select a compact vocabulary while retaining byte-level reversibility.

    This first version uses deterministic original-ID order for optional
    tokens.  Frequency-ranked selection can be added later without changing
    the tokenizer or checkpoint remapping contract.
    """
    preserve = set(preserve_ids or {0})
    preserve.update(tokenizer.single_byte_ids())
    if target_vocab_size < len(preserve):
        raise ValueError(
            f"target vocab {target_vocab_size} is smaller than the "
            f"{len(preserve)} mandatory IDs"
        )
    optional = [old_id for old_id in tokenizer.original_ids if old_id not in preserve]
    if frequency is not None:
        optional.sort(key=lambda old_id: (-frequency.get(old_id, 0), old_id))
    keep = sorted(preserve | set(optional[: target_vocab_size - len(preserve)]))
    return keep


def prune_model_state_dict(
    state_dict: dict[str, torch.Tensor],
    old_ids: list[int] | tuple[int, ...],
) -> dict[str, torch.Tensor]:
    """Select matching rows from RTM's untied embedding and LM head."""
    index = torch.tensor(old_ids, dtype=torch.long)
    result = dict(state_dict)
    for name in ("emb.weight", "lm_head.weight"):
        if name not in state_dict:
            raise KeyError(f"checkpoint is missing {name}")
        result[name] = state_dict[name].index_select(0, index.to(state_dict[name].device))
    return result
