from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from research.rtm1_lite.data import LocalParquetChunks


def _write_corpus(path, texts: list[str]) -> None:
    path.mkdir()
    pq.write_table(pa.table({"text": texts}), path / "train-00000.parquet")


def test_local_parquet_reserves_validation_tail_per_corpus(tmp_path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_corpus(first, ["first train a", "first train b", "first validation"])
    _write_corpus(second, ["second train a", "second train b", "second validation"])
    common = {
        "corpus_paths": (str(first), str(second)),
        "tokenizer_name": "WorldTokenizer",
        "context_length": 4,
        "validation_rows": 1,
        "corpus_token_counts": (2, 1),
    }
    train = LocalParquetChunks(split="train", **common)
    validation = LocalParquetChunks(split="validation", **common)

    train_texts = [list(train._texts(group)) for group in train.groups]
    validation_texts = [list(validation._texts(group)) for group in validation.groups]

    assert train_texts == [
        ["first train a", "first train b"],
        ["second train a", "second train b"],
    ]
    assert validation_texts == [["first validation"], ["second validation"]]


def test_local_parquet_chunk_stream_is_deterministic(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    _write_corpus(
        corpus,
        ["alpha beta gamma delta epsilon zeta eta theta", "validation row"],
    )
    dataset = LocalParquetChunks(
        (str(corpus),),
        "WorldTokenizer",
        4,
        split="train",
        validation_rows=1,
    )
    first = list(dataset)
    second = list(dataset)
    assert len(first) > 0
    assert len(first) == len(second)
    for (inputs_a, targets_a), (inputs_b, targets_b) in zip(first, second):
        assert inputs_a.equal(inputs_b)
        assert targets_a.equal(targets_b)
