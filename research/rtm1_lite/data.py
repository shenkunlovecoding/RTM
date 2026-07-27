from __future__ import annotations

from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from torch.utils.data import IterableDataset

from pyrwkv_tokenizer import RWKVTokenizer


class TextChunks(Dataset):
    """Deterministic token chunks from a UTF-8 text file."""

    def __init__(self, path: str | Path, tokenizer_name: str, context_length: int) -> None:
        tokenizer = RWKVTokenizer(name=tokenizer_name)
        text = Path(path).read_text(encoding="utf-8")
        tokens = tokenizer.encode(text)
        if len(tokens) < context_length + 1:
            raise ValueError("training text must contain at least context_length + 1 tokens")
        usable = (len(tokens) - 1) // context_length * context_length
        self.tokens = torch.tensor(tokens[: usable + 1], dtype=torch.long)
        self.context_length = context_length

    def __len__(self) -> int:
        return (self.tokens.numel() - 1) // self.context_length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = index * self.context_length
        chunk = self.tokens[start : start + self.context_length + 1]
        return chunk[:-1], chunk[1:]


class HFDatasetChunks(IterableDataset):
    """Stream a Hugging Face text dataset and emit tokenizer-aligned chunks."""

    def __init__(self, name: str, split: str, tokenizer_name: str, context_length: int, data_files: dict[str, str] | None = None) -> None:
        super().__init__()
        self.name = name
        self.split = split
        self.tokenizer_name = tokenizer_name
        self.context_length = context_length
        self.data_files = data_files

    def __iter__(self):
        from pyrwkv_tokenizer import RWKVTokenizer

        tokenizer = RWKVTokenizer(name=self.tokenizer_name)
        if self.data_files is None:
            stream = load_dataset(self.name, split=self.split, streaming=True)
        else:
            stream = load_dataset("parquet", data_files=self.data_files, split=self.split, streaming=True)
        buffer: list[int] = []
        for row in stream:
            buffer.extend(tokenizer.encode(row["text"]))
            while len(buffer) >= self.context_length + 1:
                chunk = buffer[: self.context_length + 1]
                del buffer[: self.context_length]
                yield torch.tensor(chunk[:-1], dtype=torch.long), torch.tensor(chunk[1:], dtype=torch.long)
