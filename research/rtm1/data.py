from __future__ import annotations

import hashlib
import heapq
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from torch.utils.data import IterableDataset

from pyrwkv_tokenizer import RWKVTokenizer


def _make_tokenizer(
    tokenizer_name: str,
    tokenizer_vocab_path: str | Path | None = None,
) -> RWKVTokenizer:
    if tokenizer_vocab_path is None:
        return RWKVTokenizer(name=tokenizer_name)
    return RWKVTokenizer(
        name=tokenizer_name,
        vocab_filepath=str(tokenizer_vocab_path),
    )


@dataclass(frozen=True)
class LocalParquetValidationPlan:
    """Selected validation row locators for each corpus."""

    rows_by_group: tuple[frozenset[tuple[int, int]], ...]


def _row_score(
    seed: int,
    group_index: int,
    file_name: str,
    row_index: int,
) -> int:
    value = f"{seed}:{group_index}:{file_name}:{row_index}".encode()
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest())


def build_local_parquet_validation_plan(
    groups: tuple[tuple[Path, ...], ...],
    validation_rows: int,
    seed: int,
) -> LocalParquetValidationPlan:
    """Select deterministic source-stratified random rows from every corpus."""
    import pyarrow.parquet as pq

    selected_groups = []
    for group_index, files in enumerate(groups):
        has_source = all("source" in pq.ParquetFile(path).schema.names for path in files)
        counts: dict[str, int] = {}
        candidates: dict[str, list[tuple[int, int, int]]] = {}
        for file_index, path in enumerate(files):
            parquet = pq.ParquetFile(path)
            row_offset = 0
            columns = ["source"] if has_source else None
            for batch in parquet.iter_batches(batch_size=4096, columns=columns):
                row_count = len(batch)
                sources = (
                    batch.column(0).to_pylist()
                    if has_source
                    else ["__all__"] * row_count
                )
                for local_index, source in enumerate(sources):
                    if not isinstance(source, str):
                        raise TypeError(f"{path} contains a non-string source value")
                    row_index = row_offset + local_index
                    score = _row_score(seed, group_index, path.name, row_index)
                    counts[source] = counts.get(source, 0) + 1
                    heap = candidates.setdefault(source, [])
                    item = (-score, file_index, row_index)
                    if len(heap) < validation_rows:
                        heapq.heappush(heap, item)
                    elif item > heap[0]:
                        heapq.heapreplace(heap, item)
                row_offset += row_count
        total = sum(counts.values())
        target = min(validation_rows, total)
        exact = {
            source: target * count / total
            for source, count in counts.items()
        }
        quotas = {source: int(value) for source, value in exact.items()}
        remainder = target - sum(quotas.values())
        for source in sorted(
            counts,
            key=lambda value: (exact[value] - quotas[value], value),
            reverse=True,
        )[:remainder]:
            quotas[source] += 1
        selected: set[tuple[int, int]] = set()
        for source, quota in quotas.items():
            ranked = sorted(
                candidates[source],
                key=lambda item: (-item[0], item[1], item[2]),
            )
            selected.update(
                (file_index, row_index)
                for _, file_index, row_index in ranked[:quota]
            )
        selected_groups.append(frozenset(selected))
    return LocalParquetValidationPlan(tuple(selected_groups))


class TextChunks(Dataset):
    """Deterministic token chunks from a UTF-8 text file."""

    def __init__(
        self,
        path: str | Path,
        tokenizer_name: str,
        context_length: int,
        tokenizer_vocab_path: str | Path | None = None,
    ) -> None:
        tokenizer = _make_tokenizer(tokenizer_name, tokenizer_vocab_path)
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
    """Stream a Hugging Face or local text dataset into tokenizer-aligned chunks."""

    def __init__(
        self,
        name: str,
        split: str,
        tokenizer_name: str,
        context_length: int,
        data_files: dict[str, str] | None = None,
        tokenizer_vocab_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.split = split
        self.tokenizer_name = tokenizer_name
        self.tokenizer_vocab_path = tokenizer_vocab_path
        self.context_length = context_length
        self.data_files = data_files

    def __iter__(self):
        tokenizer = _make_tokenizer(
            self.tokenizer_name,
            self.tokenizer_vocab_path,
        )
        if self.data_files is None:
            stream = load_dataset(self.name, split=self.split, streaming=True)
        else:
            suffixes = {
                Path(path).suffix.lower()
                for path in self.data_files.values()
            }
            if suffixes <= {".json", ".jsonl"}:
                builder = "json"
            elif suffixes == {".parquet"}:
                builder = "parquet"
            else:
                raise ValueError(
                    "local dataset_files must use only JSON/JSONL files or only Parquet files"
                )
            stream = load_dataset(
                builder,
                data_files=self.data_files,
                split=self.split,
                streaming=True,
            )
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
        tokenizer_vocab_path: str | Path | None = None,
        split: str,
        validation_rows: int = 2048,
        eod_token: int = 0,
        seed: int = 20260728,
        corpus_token_counts: tuple[int, ...] | list[int] = (),
        stream_order: str = "legacy_sequential",
        validation_strategy: str = "legacy_tail",
        validation_plan: LocalParquetValidationPlan | None = None,
    ) -> None:
        super().__init__()
        if split not in {"train", "validation"}:
            raise ValueError("local Parquet split must be 'train' or 'validation'")
        if context_length < 1:
            raise ValueError("context_length must be positive")
        if validation_rows < 1:
            raise ValueError("validation_rows must be positive")
        if stream_order not in {"legacy_sequential", "shard_interleave"}:
            raise ValueError(f"unknown corpus stream order: {stream_order!r}")
        if validation_strategy not in {"legacy_tail", "stratified_random"}:
            raise ValueError(
                f"unknown corpus validation strategy: {validation_strategy!r}"
            )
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
        self.tokenizer_vocab_path = tokenizer_vocab_path
        self.context_length = context_length
        self.split = split
        self.validation_rows = validation_rows
        self.eod_token = eod_token
        self.seed = seed
        self.stream_order = stream_order
        self.validation_strategy = validation_strategy
        if validation_strategy == "stratified_random":
            self.validation_plan = validation_plan or build_local_parquet_validation_plan(
                self.groups, validation_rows, seed
            )
            if len(self.validation_plan.rows_by_group) != len(self.groups):
                raise ValueError("validation plan does not match corpus groups")
        else:
            if validation_plan is not None:
                raise ValueError(
                    "validation_plan requires stratified_random validation"
                )
            self.validation_plan = None

    @staticmethod
    def _resolve_group(path: Path) -> tuple[Path, ...]:
        files = tuple(sorted(path.glob("*.parquet"))) if path.is_dir() else (path,)
        if not files or any(not file.is_file() for file in files):
            raise FileNotFoundError(f"no Parquet shards found at {path}")
        return files

    def _texts(self, files: tuple[Path, ...]) -> Iterator[str]:
        import pyarrow.parquet as pq

        group_index = next(
            (
                index
                for index, group in enumerate(self.groups)
                if all(path in group for path in files)
            ),
            None,
        )
        if group_index is None:
            raise ValueError("files do not belong to this dataset")
        group = self.groups[group_index]
        for path in files:
            file_index = group.index(path)
            parquet = pq.ParquetFile(path)
            is_last = file_index == len(group) - 1
            cutoff = parquet.metadata.num_rows - self.validation_rows if is_last else None
            selected_rows = (
                self.validation_plan.rows_by_group[group_index]
                if self.validation_plan is not None
                else None
            )
            if selected_rows is not None:
                row_offset = 0
                for batch in parquet.iter_batches(batch_size=256, columns=["text"]):
                    texts = batch.column(0).to_pylist()
                    for local_index, text in enumerate(texts):
                        locator = (file_index, row_offset + local_index)
                        include = (
                            locator in selected_rows
                            if self.split == "validation"
                            else locator not in selected_rows
                        )
                        if include:
                            if not isinstance(text, str):
                                raise TypeError(
                                    f"{path} contains a non-string text value"
                                )
                            yield text
                    row_offset += len(texts)
                continue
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

    def _chunks_from_texts(
        self, texts: Iterator[str]
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        tokenizer = _make_tokenizer(
            self.tokenizer_name,
            self.tokenizer_vocab_path,
        )
        buffer: list[int] = []
        for text in texts:
            buffer.extend(tokenizer.encode(text))
            buffer.append(self.eod_token)
            while len(buffer) >= self.context_length + 1:
                chunk = buffer[: self.context_length + 1]
                del buffer[: self.context_length]
                values = torch.tensor(chunk, dtype=torch.long)
                yield values[:-1], values[1:]

    def _chunks(self, files: tuple[Path, ...]) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        yield from self._chunks_from_texts(self._texts(files))

    def _interleaved_texts(self, group_index: int) -> Iterator[str]:
        """Smoothly interleave shard document streams with bounded prefix skew."""
        files = self.groups[group_index]
        iterators = [iter(self._texts((path,))) for path in files]
        weights = [max(1, path.stat().st_size) for path in files]
        current = [0] * len(files)
        active = list(range(len(files)))
        tie_order = list(active)
        random.Random(self.seed + 1009 * (group_index + 1)).shuffle(tie_order)
        tie_rank = {value: rank for rank, value in enumerate(tie_order)}
        while active:
            total = sum(weights[index] for index in active)
            for index in active:
                current[index] += weights[index]
            selected = max(
                active,
                key=lambda index: (current[index], -tie_rank[index]),
            )
            try:
                text = next(iterators[selected])
            except StopIteration:
                active.remove(selected)
                continue
            current[selected] -= total
            yield text

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if self.stream_order == "legacy_sequential":
            iterators = [iter(self._chunks(group)) for group in self.groups]
        else:
            iterators = [
                iter(self._chunks_from_texts(self._interleaved_texts(index)))
                for index in range(len(self.groups))
            ]
        weights = list(self.weights)
        active = list(range(len(iterators)))
        rng = random.Random(self.seed + (0 if self.split == "train" else 1))
        while active:
            selected = rng.choices(active, weights=[weights[index] for index in active], k=1)[0]
            try:
                yield next(iterators[selected])
            except StopIteration:
                active.remove(selected)
