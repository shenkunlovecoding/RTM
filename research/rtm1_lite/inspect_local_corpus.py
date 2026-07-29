from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
from pyrwkv_tokenizer import RWKVTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Decode and tokenize every row in local RTM Parquet corpora"
    )
    parser.add_argument("corpus", nargs="+", type=Path)
    parser.add_argument("--tokenizer", default="WorldTokenizer")
    parser.add_argument("--validation-rows", type=int, default=2048)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    tokenizer = RWKVTokenizer(name=args.tokenizer)
    result = {"corpora": [], "validation_rows_per_corpus": args.validation_rows}
    total_train_tokens = 0
    started = time.perf_counter()
    for root in args.corpus:
        files = tuple(sorted(root.glob("*.parquet")))
        if not files:
            raise FileNotFoundError(f"no Parquet shards found under {root}")
        rows = 0
        raw_tokens = 0
        validation_tokens = 0
        for file_index, path in enumerate(files):
            parquet = pq.ParquetFile(path)
            file_rows = parquet.metadata.num_rows
            validation_start = (
                file_rows - args.validation_rows
                if file_index == len(files) - 1
                else file_rows
            )
            if validation_start < 0:
                raise ValueError(f"{path} is smaller than the validation reserve")
            file_row = 0
            for batch in parquet.iter_batches(batch_size=256, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    if not isinstance(text, str):
                        raise TypeError(f"{path} contains a non-string text value")
                    count = len(tokenizer.encode(text))
                    raw_tokens += count
                    if file_row >= validation_start:
                        validation_tokens += count + 1
                    file_row += 1
                    rows += 1
        tokens_with_eod = raw_tokens + rows
        train_tokens = tokens_with_eod - validation_tokens
        total_train_tokens += train_tokens
        result["corpora"].append(
            {
                "path": str(root),
                "shards": len(files),
                "rows": rows,
                "raw_tokens": raw_tokens,
                "tokens_with_eod": tokens_with_eod,
                "validation_tokens_with_eod": validation_tokens,
                "train_tokens_with_eod": train_tokens,
            }
        )
    tokens_per_step = args.context_length * args.batch_size
    result["total_train_tokens_with_eod"] = total_train_tokens
    result["one_epoch_steps"] = total_train_tokens // tokens_per_step
    result["tokens_per_step"] = tokens_per_step
    result["scan_seconds"] = time.perf_counter() - started
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
