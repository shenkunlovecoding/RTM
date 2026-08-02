from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from pyrwkv_tokenizer import RWKVTokenizer


def make_tokenizer(
    tokenizer_name: str,
    tokenizer_vocab_path: str | Path | None = None,
) -> RWKVTokenizer:
    if tokenizer_vocab_path is None or str(tokenizer_vocab_path) == "":
        return RWKVTokenizer(name=tokenizer_name)
    return RWKVTokenizer(
        name=tokenizer_name,
        vocab_filepath=str(tokenizer_vocab_path),
    )


def validate_tokenizer_vocab_size(
    tokenizer: RWKVTokenizer,
    model_vocab_size: int,
    tokenizer_vocab_path: str | Path | None = None,
) -> int:
    tokenizer_size = int(tokenizer.vocab_size())
    has_custom_vocab = tokenizer_vocab_path is not None and str(tokenizer_vocab_path) != ""
    legacy_world_vocab = tokenizer_size == 65_530 and model_vocab_size == 65_536
    if tokenizer_size != model_vocab_size and not legacy_world_vocab:
        source = str(tokenizer_vocab_path) if has_custom_vocab else "built-in vocabulary"
        raise ValueError(
            "tokenizer/model vocab mismatch: "
            f"tokenizer={tokenizer_size} model={model_vocab_size} source={source}"
        )
    return tokenizer_size


@lru_cache(maxsize=8)
def _vocab_token_bytes(vocab_path: str) -> dict[int, bytes]:
    pieces: dict[int, bytes] = {}
    for line in Path(vocab_path).read_text(encoding="utf-8").splitlines():
        index_text, remainder = line.split(" ", 1)
        token_text, length_text = remainder.rsplit(" ", 1)
        token = ast.literal_eval(token_text)
        piece = token if isinstance(token, bytes) else token.encode("utf-8")
        expected_length = int(length_text)
        if len(piece) != expected_length:
            raise ValueError(
                f"invalid vocabulary byte length at token {index_text}: "
                f"expected={expected_length} actual={len(piece)}"
            )
        pieces[int(index_text)] = piece
    return pieces


def safe_decode_tokens(tokenizer: RWKVTokenizer, token_ids: list[int]) -> str:
    try:
        return tokenizer.decode(token_ids)
    except BaseException:
        pieces = _vocab_token_bytes(str(tokenizer.vocab_filepath))
        replacement = "�".encode("utf-8")
        raw = b"".join(pieces.get(token_id, replacement) for token_id in token_ids)
        return raw.decode("utf-8", errors="replace")


def checkpoint_model_state(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"]
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a model state dictionary")
    return payload


def validate_checkpoint_vocab_size(
    state: dict[str, torch.Tensor],
    model_vocab_size: int,
) -> None:
    for name in ("emb.weight", "lm_head.weight"):
        if name not in state:
            raise ValueError(f"checkpoint is missing required parameter: {name}")
        rows = int(state[name].shape[0])
        if rows != model_vocab_size:
            raise ValueError(
                "checkpoint/config vocab mismatch: "
                f"parameter={name} checkpoint={rows} config={model_vocab_size}"
            )
