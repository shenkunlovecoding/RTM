from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from research.rtm1_lite.data import LocalParquetChunks


def _write_corpus(
    path,
    texts: list[str],
    *,
    sources: list[str] | None = None,
    shard: int = 0,
) -> None:
    path.mkdir(exist_ok=True)
    values = {"text": texts}
    if sources is not None:
        values["source"] = sources
    pq.write_table(
        pa.table(values),
        path / f"train-{shard:05d}.parquet",
    )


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


def test_stratified_random_validation_is_deterministic_and_mixed(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    texts = [f"fine-{index}" for index in range(8)] + [
        "cosmo-0",
        "cosmo-1",
    ]
    sources = ["fineweb"] * 8 + ["cosmopedia"] * 2
    _write_corpus(corpus, texts, sources=sources)
    common = {
        "corpus_paths": (str(corpus),),
        "tokenizer_name": "WorldTokenizer",
        "context_length": 4,
        "validation_rows": 5,
        "validation_strategy": "stratified_random",
        "seed": 7,
    }
    train = LocalParquetChunks(split="train", **common)
    validation = LocalParquetChunks(
        split="validation",
        validation_plan=train.validation_plan,
        **common,
    )
    train_texts = list(train._texts(train.groups[0]))
    validation_texts = list(validation._texts(validation.groups[0]))

    assert len(validation_texts) == 5
    assert sum(text.startswith("fine-") for text in validation_texts) == 4
    assert sum(text.startswith("cosmo-") for text in validation_texts) == 1
    assert set(train_texts).isdisjoint(validation_texts)
    assert set(train_texts) | set(validation_texts) == set(texts)

    repeated = LocalParquetChunks(split="train", **common)
    assert repeated.validation_plan == train.validation_plan


def test_shard_interleave_reaches_late_shards_in_prefix(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    for shard in range(4):
        _write_corpus(
            corpus,
            [f"shard-{shard}-row-{row}" for row in range(8)],
            shard=shard,
        )
    dataset = LocalParquetChunks(
        (str(corpus),),
        "WorldTokenizer",
        4,
        split="train",
        validation_rows=1,
        stream_order="shard_interleave",
    )

    prefix = [
        text
        for _, text in zip(
            range(12),
            dataset._interleaved_texts(0),
        )
    ]

    assert {text.split("-")[1] for text in prefix} == {"0", "1", "2", "3"}
    repeated = [
        text
        for _, text in zip(
            range(12),
            dataset._interleaved_texts(0),
        )
    ]
    assert repeated == prefix
