"""Pure-Python RWKV byte tokenizer used for vocabulary-pruning experiments.

This intentionally mirrors the matching logic of the RWKV vocabulary tokenizer
without importing ``pyrwkv_tokenizer``.  A pruned instance keeps a compact ID
space while retaining the original IDs in ``new_to_old``.
"""

from __future__ import annotations

import ast
from pathlib import Path


class RWKV_TOKENIZER:
    table: list[list[list[bytes]]]
    good: list[set[int]]
    wlen: list[int]

    def __init__(
        self,
        file_name: str | Path,
        *,
        keep_ids: set[int] | None = None,
        compact_ids: bool = False,
        preserve_special_ids: tuple[int, ...] = (0,),
        validate_full_vocab: bool = True,
    ) -> None:
        self.file_name = str(file_name)
        raw_id2token: dict[int, bytes] = {0: b""}
        token_order: list[int] = []
        for line in Path(file_name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            first = line.index(" ")
            idx = int(line[:first])
            rest = line[first:]
            last = rest.rindex(" ")
            token = ast.literal_eval(rest[:last].strip())
            token = token.encode("utf-8") if isinstance(token, str) else token
            if not isinstance(token, bytes):
                raise TypeError(f"vocabulary entry {idx} is not bytes")
            if len(token) != int(rest[last:].strip()):
                raise ValueError(f"vocabulary entry {idx} has an invalid byte length")
            raw_id2token[idx] = token
            token_order.append(idx)

        if validate_full_vocab:
            if len(raw_id2token) != 65530 or set(raw_id2token) != {0, *range(1, 65530)}:
                raise ValueError(
                    "expected RWKV vocab IDs 1..65529 plus reserved ID 0; "
                    f"got {len(raw_id2token)} entries"
                )
        elif set(raw_id2token) != set(range(max(raw_id2token) + 1)):
            raise ValueError("compact vocabulary IDs must be contiguous from zero")
        self._validate_full_vocab = validate_full_vocab
        self._raw_id2token = raw_id2token
        self.original_ids = tuple(sorted(raw_id2token))

        if keep_ids is None:
            selected_old_ids = list(self.original_ids)
        else:
            selected_old_ids = sorted(set(keep_ids) | set(preserve_special_ids))
            missing = set(selected_old_ids) - set(raw_id2token)
            if missing:
                raise ValueError(f"unknown vocabulary IDs: {sorted(missing)[:8]}")
            if not set(preserve_special_ids).issubset(selected_old_ids):
                raise ValueError("preserve_special_ids must be retained")

        self.compact_ids = compact_ids
        self.new_to_old = tuple(selected_old_ids)
        self.old_to_new = {
            old_id: new_id for new_id, old_id in enumerate(selected_old_ids)
        }
        if compact_ids:
            self.idx2token = {
                new_id: raw_id2token[old_id]
                for new_id, old_id in enumerate(selected_old_ids)
            }
        else:
            self.idx2token = {old_id: raw_id2token[old_id] for old_id in selected_old_ids}
            self.new_to_old = tuple(self.original_ids)
            self.old_to_new = {old_id: old_id for old_id in self.original_ids}

        self.token2idx: dict[bytes, int] = {}
        for token_id, token in self.idx2token.items():
            if token and token in self.token2idx:
                raise ValueError(f"duplicate token bytes at IDs {self.token2idx[token]} and {token_id}")
            if token:
                self.token2idx[token] = token_id

        # Keep the original token ordering after filtering.  The RWKV vocab is
        # ordered so that reverse traversal prefers longer matches.
        selected = set(selected_old_ids)
        ordered_tokens = [raw_id2token[i] for i in token_order if i in selected]
        self.table = [[[] for _ in range(256)] for _ in range(256)]
        self.good = [set() for _ in range(256)]
        self.wlen = [0 for _ in range(256)]
        for token in reversed(ordered_tokens):
            if len(token) < 2:
                continue
            s0, s1 = token[0], token[1]
            self.table[s0][s1].append(token)
            self.wlen[s0] = max(self.wlen[s0], len(token))
            self.good[s0].add(s1)

    @property
    def vocab_size(self) -> int:
        return len(self.idx2token)

    def single_byte_ids(self) -> set[int]:
        """Return IDs for all one-byte fallback tokens."""
        return {
            old_id
            for old_id, token in self._raw_id2token.items()
            if len(token) == 1
        }

    def prune(self, keep_ids: set[int]) -> "RWKV_TOKENIZER":
        return type(self)(
            self.file_name,
            keep_ids=keep_ids,
            compact_ids=True,
            preserve_special_ids=(0,),
            validate_full_vocab=self._validate_full_vocab,
        )

    def encodeBytes(self, src: bytes) -> list[int]:
        tokens: list[int] = []
        i = 0
        while i < len(src):
            token = src[i : i + 1]
            if i < len(src) - 1:
                s0, s1 = src[i], src[i + 1]
                if s1 in self.good[s0]:
                    candidate = src[i : i + self.wlen[s0]]
                    for match in self.table[s0][s1]:
                        if candidate.startswith(match):
                            token = match
                            break
            try:
                tokens.append(self.token2idx[token])
            except KeyError as exc:
                raise ValueError(
                    f"vocabulary cannot encode byte 0x{token[0]:02x}; "
                    "retain all one-byte fallback tokens"
                ) from exc
            i += len(token)
        return tokens

    def decodeBytes(self, tokens: list[int] | tuple[int, ...]) -> bytes:
        try:
            return b"".join(self.idx2token[i] for i in tokens)
        except KeyError as exc:
            raise ValueError(f"unknown compact token ID: {exc.args[0]}") from exc

    def encode(self, src: str) -> list[int]:
        return self.encodeBytes(src.encode("utf-8"))

    def decode(self, tokens: list[int] | tuple[int, ...]) -> str:
        return self.decodeBytes(tokens).decode("utf-8")
