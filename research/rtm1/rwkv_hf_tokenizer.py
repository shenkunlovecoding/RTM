"""
HuggingFace ``PreTrainedTokenizer`` wrapper for the RWKV World Tokenizer.

Powered by ``pyrwkv_tokenizer.RWKVTokenizer`` (fast C backend) but exposing
a standard HF interface modelled after `BBuf/RWKV-World-HF-Tokenizer
<https://github.com/BBuf/RWKV-World-HF-Tokenizer>`_.

Usage::

    from research.rtm1.rwkv_hf_tokenizer import RWKVWorldTokenizer

    # From default vocab
    tokenizer = RWKVWorldTokenizer()
    encoded = tokenizer("Hello world", return_tensors="pt")
    decoded = tokenizer.decode(encoded["input_ids"][0])

    # Save / load
    tokenizer.save_pretrained("./my_tokenizer")
    tokenizer = RWKVWorldTokenizer.from_pretrained("./my_tokenizer")
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from pyrwkv_tokenizer import RWKVTokenizer
from transformers import PreTrainedTokenizer
from transformers.tokenization_utils import AddedToken

if TYPE_CHECKING:
    pass

# ── vocab file loading ──────────────────────────────────────────────────────

def _find_default_vocab_path() -> str:
    """Locate the default RWKV vocab file shipped with ``pyrwkv_tokenizer``."""
    import pyrwkv_tokenizer
    return str(Path(pyrwkv_tokenizer.__file__).parent / "rwkv_vocab_v20230424.txt")


def _load_raw_txt_vocab(vocab_path: str) -> dict[int, bytes]:
    """Parse the original RWKV ``rwkv_vocab_v20230424.txt`` format.

    Format per line: ``<id> <token_repr> <length>``
    Returns ``{token_id: bytes_token}``.
    """
    id_to_token: dict[int, bytes] = {}
    with open(vocab_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n\r")
            if not line.strip():
                continue
            space1 = line.index(" ")
            idx = int(line[:space1])
            rest = line[space1:].strip()
            space2 = rest.rindex(" ")
            token_repr = rest[:space2]
            tok: str | bytes = ast.literal_eval(token_repr)
            if isinstance(tok, str):
                tok = tok.encode("utf-8")
            id_to_token[idx] = tok
    return id_to_token


def _load_repr_vocab(vocab_path: str) -> dict[int, bytes]:
    """Parse the BBuf-style ``vocab.txt`` where each line is ``repr(bytes)``.

    Line *index* equals the token id.  Returns ``{token_id: bytes_token}``.
    """
    id_to_token: dict[int, bytes] = {}
    with open(vocab_path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            tok = ast.literal_eval(line)
            if isinstance(tok, str):
                tok = tok.encode("utf-8")
            id_to_token[idx] = tok
    return id_to_token


def _load_vocab_file(vocab_path: str) -> dict[int, bytes]:
    """Auto-detect vocab format and load ``{token_id: bytes_token}``."""
    with open(vocab_path, encoding="utf-8") as f:
        head = f.read(200)
    s = head.lstrip()
    if s.startswith("{"):
        # JSON: {repr(bytes): id}  or  {str: id}
        raw: dict[str, int] = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        result: dict[int, bytes] = {}
        for ts, tid in raw.items():
            if ts.startswith("b'") or ts.startswith('b"'):
                result[int(tid)] = ast.literal_eval(ts)
            else:
                result[int(tid)] = ts.encode("utf-8")
        return result
    if s.startswith("b'") or s.startswith('b"'):
        # BBuf-style repr format (vocab.txt)
        return _load_repr_vocab(vocab_path)
    # Original RWKV format: "<id> <repr> <len>"
    return _load_raw_txt_vocab(vocab_path)


# ── tokenizer class ─────────────────────────────────────────────────────────

class RWKVWorldTokenizer(PreTrainedTokenizer):
    """
    HuggingFace ``PreTrainedTokenizer`` wrapping ``pyrwkv_tokenizer.RWKVTokenizer``.

    The RWKV World Tokenizer operates on raw UTF-8 bytes with a vocabulary of
    ~65 k multi-byte tokens.  This wrapper exposes the standard HF encode/decode
    interface while keeping the fast C-backed tokenizer under the hood.

    Vocab files are stored in the BBuf-compatible ``vocab.txt`` format
    (one ``repr(bytes)`` per line, line index = token id).
    """

    # ── HuggingFace metadata ────────────────────────────────────────────────
    vocab_files_names = {"vocab_file": "vocab.json"}
    model_input_names = ["input_ids", "attention_mask"]

    _auto_class = "AutoTokenizer"
    auto_map = {
        "AutoTokenizer": [
            "research.rtm1.rwkv_hf_tokenizer.RWKVWorldTokenizer",
            None,
        ],
    }

    _NATIVE_VOCAB_SIZE = 65530  # pyrwkv_tokenizer vocab: indices 0..65529

    def __init__(
        self,
        vocab_file: str | os.PathLike | None = None,
        bos_token: str = "<s>",
        eos_token: str | None = None,
        unk_token: str | None = None,
        pad_token: str = "<pad>",
        add_bos_token: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        vocab_file:
            Path to a ``vocab.txt`` (BBuf format), ``vocab.json``, or the
            original RWKV vocab text file.  When ``None`` the default
            ``pyrwkv_tokenizer`` vocabulary is used.
        bos_token:
            Beginning-of-sequence token (default ``"<s>"``, matching RWKV
            convention).
        add_bos_token:
            When ``True`` (default), ``encode`` / ``__call__`` with
            ``add_special_tokens=True`` prepends a ``bos_token``.
        """
        # 1.  Load vocab:  id → bytes  ─────────────────────────────────────
        self._rwkv = RWKVTokenizer()
        if vocab_file is not None:
            vocab_path = str(vocab_file)
        else:
            vocab_path = _find_default_vocab_path()
        self._id_to_bytes: dict[int, bytes] = _load_vocab_file(vocab_path)
        self._bytes_to_id: dict[bytes, int] = {v: k for k, v in self._id_to_bytes.items()}

        # 2.  Special tokens  ──────────────────────────────────────────────
        # Default: bos / eos / unk all use "<s>" (RWKV convention from BBuf).
        # Normalise to plain strings in case from_pretrained passed AddedToken.
        def _to_str(v: str | AddedToken | None) -> str | None:
            return str(v) if v is not None else None
        bos_token = _to_str(bos_token)
        eos_token = _to_str(eos_token)
        unk_token = _to_str(unk_token)
        pad_token = _to_str(pad_token) if pad_token is not None else "<pad>"
        if eos_token is None:
            eos_token = bos_token
        if unk_token is None:
            unk_token = bos_token

        self.add_bos_token = add_bos_token

        # 3.  Build HF encoder / decoder (bytes keys, like BBuf)  ─────────
        self.encoder: dict[bytes, int] = dict(self._bytes_to_id)
        self.decoder: dict[int, bytes] = dict(self._id_to_bytes)

        # ID 0 is slot reserved for special tokens in RWKV vocab.
        # We place <s> (bos/eos/unk) at ID 0, and <pad> beyond the native
        # range so it never collides with a real token.
        _NEXT = self._NATIVE_VOCAB_SIZE  # 65530
        _specials: list[tuple[str, int]] = [
            (bos_token, 0),
            (pad_token, _NEXT),
        ]
        for tok_str, tid in _specials:
            tok_bytes = tok_str.encode("utf-8")
            self.encoder[tok_bytes] = tid
            self.decoder[tid] = tok_bytes

        # 4.  Delegate to PreTrainedTokenizer  ────────────────────────────
        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            **kwargs,
        )

    # ── Properties ──────────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size (native + special tokens)."""
        return len(self.encoder)

    def get_vocab(self) -> dict[str, int]:
        """Return token-string → id dictionary."""
        vocab = {
            self._bytes_to_display_str(self.decoder[i]): i
            for i in range(self.vocab_size)
            if i in self.decoder
        }
        vocab.update(self.added_tokens_encoder)
        return vocab

    @staticmethod
    def _bytes_to_display_str(b: bytes) -> str:
        """Render a bytes-token for display (decode if valid UTF-8)."""
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            return str(b)

    # ── Tokenization core ───────────────────────────────────────────────────

    def _tokenize(self, text: str, **kwargs: Any) -> list[str]:
        """Split *text* into token strings (HF contract).

        Uses the fast C backend from ``pyrwkv_tokenizer``.
        """
        ids = self._rwkv.encode(text)
        result: list[str] = []
        for i in ids:
            btok = self.decoder.get(i)
            if btok is None:
                result.append(self.unk_token)
            else:
                result.append(self._bytes_to_display_str(btok))
        return result

    def _convert_token_to_id(self, token: str) -> int | None:
        """Convert a display string back to a token id.

        Handles three representations (compatible with BBuf):
        * plain Unicode string  (``"hello"``)
        * Python bytes literal   (``"b'\\\\x80'"``)
        * hex-encoded fallback   (``"<0x80>"``)
        """
        if token.startswith("<0x") and token.endswith(">"):
            token_bytes = bytes.fromhex(token[3:-1])
        elif token.startswith("b'") or token.startswith('b"'):
            token_bytes = ast.literal_eval(token)
        else:
            token_bytes = token.encode("utf-8", errors="replace")
        return self.encoder.get(token_bytes)

    def _convert_id_to_token(self, index: int) -> str | None:
        btok = self.decoder.get(index)
        if btok is None:
            return self.unk_token
        return self._bytes_to_display_str(btok)

    # ── Decoding ────────────────────────────────────────────────────────────

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        """Join *tokens* into a decoded UTF-8 string.

        Overrides the default ``" ".join(tokens)`` which is incorrect for this
        byte-level tokenizer.
        """
        out = b""
        for t in tokens:
            tid = self._convert_token_to_id(t)
            if tid is not None and tid in self._id_to_bytes:
                out += self._id_to_bytes[tid]
            elif t.startswith("b'") or t.startswith('b"'):
                out += ast.literal_eval(t)
            else:
                out += t.encode("utf-8", errors="replace")
        try:
            return out.decode("utf-8")
        except UnicodeDecodeError:
            return out.decode("utf-8", errors="replace")

    def _decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        **kwargs: Any,
    ) -> str:
        """Fast decode via the native C tokenizer.

        IDs inside the native vocab (1..65529) are decoded by the C backend.
        Special / out-of-range IDs are either skipped or rendered as text.
        """
        parts: list[bytes | str] = []
        native_buf: list[int] = []
        for tid in token_ids:
            if 1 <= tid < self._NATIVE_VOCAB_SIZE:
                native_buf.append(tid)
            else:
                if native_buf:
                    parts.append(self._rwkv.decode(native_buf).encode("utf-8"))
                    native_buf.clear()
                if skip_special_tokens:
                    continue
                btok = self.decoder.get(tid)
                if btok is not None:
                    parts.append(btok)
        if native_buf:
            parts.append(self._rwkv.decode(native_buf).encode("utf-8"))
        # Concatenate bytes parts, decode at the end.
        out = b"".join(
            p if isinstance(p, bytes) else p.encode("utf-8") for p in parts
        )
        try:
            return out.decode("utf-8")
        except UnicodeDecodeError:
            return out.decode("utf-8", errors="replace")

    # ── Special-token helpers ───────────────────────────────────────────────

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        """Prepend ``bos_token`` when ``add_bos_token`` is enabled."""
        bos = (
            [self.bos_token_id]
            if self.add_bos_token and self.bos_token_id is not None
            else []
        )
        if token_ids_1 is None:
            return bos + token_ids_0
        return bos + token_ids_0 + bos + token_ids_1

    def get_special_tokens_mask(
        self,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
        already_has_special_tokens: bool = False,
    ) -> list[int]:
        if already_has_special_tokens:
            return super().get_special_tokens_mask(
                token_ids_0=token_ids_0,
                token_ids_1=token_ids_1,
                already_has_special_tokens=True,
            )
        if not self.add_bos_token:
            return super().get_special_tokens_mask(
                token_ids_0=token_ids_0,
                token_ids_1=token_ids_1,
                already_has_special_tokens=False,
            )
        if token_ids_1 is None:
            return [1] + [0] * len(token_ids_0)
        return [1] + [0] * len(token_ids_0) + [1] + [0] * len(token_ids_1)

    # ── Persistence ─────────────────────────────────────────────────────────

    def save_vocabulary(
        self,
        save_directory: str | os.PathLike,
        filename_prefix: str | None = None,
    ) -> tuple[str]:
        """Write ``vocab.json`` to *save_directory*.

        One ``repr(bytes)`` per line, line *index* equals token id.
        Only native RWKV tokens are exported (special tokens are omitted).
        """
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = (filename_prefix + "-") if filename_prefix else ""
        vocab_path = out_dir / f"{prefix}vocab.json"

        export: dict[str, int] = {
            repr(self._id_to_bytes[tid]): tid
            for tid in sorted(self._id_to_bytes)
        }
        vocab_path.write_text(
            json.dumps(export, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return (str(vocab_path),)
