from __future__ import annotations

import pytest
import torch

from research.rtm1 import tokenization


class _Tokenizer:
    def __init__(self, size: int) -> None:
        self._size = size

    def vocab_size(self) -> int:
        return self._size


def test_make_tokenizer_passes_custom_vocab_path(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    class FakeTokenizer:
        def __init__(self, **kwargs) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(tokenization, "RWKVTokenizer", FakeTokenizer)
    tokenization.make_tokenizer("WorldTokenizer", "/tmp/custom_vocab.txt")
    tokenization.make_tokenizer("WorldTokenizer")

    assert calls == [
        {
            "name": "WorldTokenizer",
            "vocab_filepath": "/tmp/custom_vocab.txt",
        },
        {"name": "WorldTokenizer"},
    ]


def test_validate_tokenizer_vocab_size_supports_only_exact_or_legacy() -> None:
    assert tokenization.validate_tokenizer_vocab_size(
        _Tokenizer(32_768),
        32_768,
        "/tmp/custom_vocab.txt",
    ) == 32_768
    assert tokenization.validate_tokenizer_vocab_size(
        _Tokenizer(65_530),
        65_536,
    ) == 65_530
    assert tokenization.validate_tokenizer_vocab_size(
        _Tokenizer(65_530),
        65_536,
        "/tmp/custom_vocab.txt",
    ) == 65_530
    with pytest.raises(ValueError, match="tokenizer/model vocab mismatch"):
        tokenization.validate_tokenizer_vocab_size(_Tokenizer(100), 128)


def test_validate_checkpoint_vocab_size_checks_embedding_and_head() -> None:
    state = {
        "emb.weight": torch.empty(32, 8),
        "lm_head.weight": torch.empty(32, 8),
    }
    tokenization.validate_checkpoint_vocab_size(state, 32)

    with pytest.raises(ValueError, match="parameter=lm_head.weight"):
        tokenization.validate_checkpoint_vocab_size(
            {**state, "lm_head.weight": torch.empty(31, 8)},
            32,
        )
    with pytest.raises(ValueError, match="missing required parameter"):
        tokenization.validate_checkpoint_vocab_size(
            {"emb.weight": torch.empty(32, 8)},
            32,
        )


def test_safe_decode_tokens_reconstructs_raw_byte_tokens(tmp_path) -> None:
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text(
        "0 'A' 1\n"
        "1 b'\\xe4' 1\n"
        "2 b'\\xbd' 1\n"
        "3 b'\\xa0' 1\n",
        encoding="utf-8",
    )

    class PanickingTokenizer:
        vocab_filepath = str(vocab_path)

        @staticmethod
        def decode(_token_ids):
            raise BaseException("invalid utf-8")

    tokenizer = PanickingTokenizer()
    assert tokenization.safe_decode_tokens(tokenizer, [0, 1, 2, 3]) == "A你"
    assert tokenization.safe_decode_tokens(tokenizer, [1]) == "�"
