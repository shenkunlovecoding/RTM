from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator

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


class LocalParquetChunks(IterableDataset):
    """Deterministically interleave local Parquet corpora into token chunks.

    The tail of the last shard in every corpus is reserved for validation.
    Documents are separated with one EOD token instead of being concatenated
    directly.  Each corpus owns its token buffer, so no training sequence
    crosses from one corpus into another.
    """

    def __init__(
        self,
        corpus_paths: tuple[str, ...] | list[str],
        tokenizer_name: str,
        context_length: int,
        *,
        split: str,
        validation_rows: int = 2048,
        eod_token: int = 0,
        seed: int = 20260728,
        corpus_token_counts: tuple[int, ...] | list[int] = (),
    ) -> None:
        super().__init__()
        if split not in {"train", "validation"}:
            raise ValueError("local Parquet split must be 'train' or 'validation'")
        if context_length < 1:
            raise ValueError("context_length must be positive")
        if validation_rows < 1:
            raise ValueError("validation_rows must be positive")
        self.groups = tuple(self._resolve_group(Path(path)) for path in corpus_paths)
        if not self.groups:
            raise ValueError("corpus_paths must contain at least one local corpus")
        if corpus_token_counts and len(corpus_token_counts) != len(self.groups):
            raise ValueError("corpus_token_counts must match corpus_paths")
        self.weights = (
            tuple(float(count) for count in corpus_token_counts)
            if corpus_token_counts
            else tuple(float(sum(path.stat().st_size for path in group)) for group in self.groups)
        )
        if any(weight <= 0 for weight in self.weights):
            raise ValueError("corpus token counts must be positive")
        self.tokenizer_name = tokenizer_name
        self.context_length = context_length
        self.split = split
        self.validation_rows = validation_rows
        self.eod_token = eod_token
        self.seed = seed

    @staticmethod
    def _resolve_group(path: Path) -> tuple[Path, ...]:
        files = tuple(sorted(path.glob("*.parquet"))) if path.is_dir() else (path,)
        if not files or any(not file.is_file() for file in files):
            raise FileNotFoundError(f"no Parquet shards found at {path}")
        return files

    def _texts(self, files: tuple[Path, ...]) -> Iterator[str]:
        import pyarrow.parquet as pq

        for file_index, path in enumerate(files):
            parquet = pq.ParquetFile(path)
            is_last = file_index == len(files) - 1
            cutoff = parquet.metadata.num_rows - self.validation_rows if is_last else None
            if is_last and cutoff is not None and cutoff < 0:
                raise ValueError(
                    f"{path} has fewer than corpus_validation_rows={self.validation_rows}"
                )
            if self.split == "validation":
                if not is_last:
                    continue
                row_offset = 0
                for row_group in range(parquet.num_row_groups):
                    row_count = parquet.metadata.row_group(row_group).num_rows
                    batch_end = row_offset + row_count
                    if batch_end > cutoff:
                        texts = parquet.read_row_group(
                            row_group, columns=["text"]
                        ).column(0).to_pylist()
                        start = max(0, cutoff - row_offset)
                        for text in texts[start:]:
                            if not isinstance(text, str):
                                raise TypeError(
                                    f"{path} contains a non-string text value"
                                )
                            yield text
                    row_offset = batch_end
                continue
            row_offset = 0
            for batch in parquet.iter_batches(batch_size=256, columns=["text"]):
                texts = batch.column(0).to_pylist()
                batch_end = row_offset + len(texts)
                if is_last:
                    keep = max(0, min(len(texts), cutoff - row_offset))
                    texts = texts[:keep]
                for text in texts:
                    if not isinstance(text, str):
                        raise TypeError(f"{path} contains a non-string text value")
                    yield text
                row_offset = batch_end

    def _chunks(self, files: tuple[Path, ...]) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        tokenizer = RWKVTokenizer(name=self.tokenizer_name)
        buffer: list[int] = []
        for text in self._texts(files):
            buffer.extend(tokenizer.encode(text))
            buffer.append(self.eod_token)
            while len(buffer) >= self.context_length + 1:
                chunk = buffer[: self.context_length + 1]
                del buffer[: self.context_length]
                values = torch.tensor(chunk, dtype=torch.long)
                yield values[:-1], values[1:]

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        iterators = [iter(self._chunks(group)) for group in self.groups]
        weights = list(self.weights)
        active = list(range(len(iterators)))
        rng = random.Random(self.seed + (0 if self.split == "train" else 1))
        while active:
            selected = rng.choices(active, weights=[weights[index] for index in active], k=1)[0]
            try:
                yield next(iterators[selected])
            except StopIteration:
                active.remove(selected)
