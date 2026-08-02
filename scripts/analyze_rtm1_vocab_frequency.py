"""Estimate RTM vocabulary frequency and pruning coverage on local Parquet data.

This uses the pure-Python tokenizer deliberately.  Sampling is deterministic:
the same number of rows is selected from every Parquet shard, so the result is
not dominated by the largest corpus or a single shard.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.rtm1.slow_tokenizer import RWKV_TOKENIZER


def _sample_indices(row_count: int, count: int, seed: int) -> set[int]:
    count = min(row_count, count)
    rng = random.Random(seed)
    return set(rng.sample(range(row_count), count))


def _scan_root(
    root: Path,
    tokenizer: RWKV_TOKENIZER,
    *,
    rows_per_shard: int,
    seed: int,
) -> tuple[Counter[int], int, int, int]:
    counts: Counter[int] = Counter()
    sampled_rows = 0
    sampled_text_tokens = 0
    total_rows = 0
    for shard_index, path in enumerate(sorted(root.glob("*.parquet"))):
        parquet = pq.ParquetFile(path)
        row_count = parquet.metadata.num_rows
        total_rows += row_count
        selected = _sample_indices(row_count, rows_per_shard, seed + shard_index)
        row_offset = 0
        for batch in parquet.iter_batches(batch_size=4096, columns=["text"]):
            texts = batch.column(0).to_pylist()
            for local_index, text in enumerate(texts):
                if row_offset + local_index not in selected:
                    continue
                if not isinstance(text, str):
                    raise TypeError(f"{path} contains a non-string text value")
                ids = tokenizer.encode(text)
                counts.update(ids)
                counts[0] += 1  # LocalParquetChunks appends one EOD per row.
                sampled_rows += 1
                sampled_text_tokens += len(ids)
            row_offset += len(texts)
    return counts, sampled_rows, sampled_text_tokens, total_rows


def _coverage_table(
    counts: Counter[int],
    tokenizer: RWKV_TOKENIZER,
    targets: list[int],
) -> list[dict[str, object]]:
    mandatory = {0} | tokenizer.single_byte_ids()
    ranked = sorted(
        (token_id for token_id in tokenizer.original_ids if token_id not in mandatory),
        key=lambda token_id: (-counts[token_id], token_id),
    )
    total = sum(counts.values())
    unique_seen = sum(value > 0 for value in counts.values())
    result = []
    for target in targets:
        target = min(target, len(tokenizer.original_ids))
        optional_count = max(0, target - len(mandatory))
        keep = mandatory | set(ranked[:optional_count])
        covered = sum(counts[token_id] for token_id in keep)
        result.append(
            {
                "target_vocab": target,
                "mandatory_tokens": len(mandatory),
                "observed_unique_tokens": unique_seen,
                "covered_token_occurrences": covered,
                "total_token_occurrences": total,
                "coverage": covered / total if total else 0.0,
                "uncovered_occurrence_rate": 1.0 - covered / total if total else 0.0,
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "corpus",
        nargs="*",
        type=Path,
        default=[Path("data/smollm_corpus_2b"), Path("data/stack_edu_python_100m")],
    )
    parser.add_argument("--vocab", type=Path, default=Path("vocab/rwkv_vocab_v20230424.txt"))
    parser.add_argument("--rows-per-shard", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260801)
    parser.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=[1024, 2048, 4096, 8192, 12288, 16384, 32768, 65530],
    )
    args = parser.parse_args()
    if args.rows_per_shard < 1:
        raise ValueError("--rows-per-shard must be positive")

    started = time.perf_counter()
    tokenizer = RWKV_TOKENIZER(args.vocab)
    combined: Counter[int] = Counter()
    corpus_results = []
    for corpus_index, root in enumerate(args.corpus):
        counts, sampled_rows, sampled_text_tokens, total_rows = _scan_root(
            root,
            tokenizer,
            rows_per_shard=args.rows_per_shard,
            seed=args.seed + corpus_index * 100_003,
        )
        combined.update(counts)
        corpus_results.append(
            {
                "corpus": str(root),
                "total_rows": total_rows,
                "sampled_rows": sampled_rows,
                "sampled_text_tokens": sampled_text_tokens,
                "sampled_tokens_with_eod": sum(counts.values()),
                "coverage": _coverage_table(counts, tokenizer, args.targets),
            }
        )

    result = {
        "vocab_file": str(args.vocab),
        "raw_vocab_size": len(tokenizer.original_ids),
        "mandatory_tokens": 1 + len(tokenizer.single_byte_ids()),
        "rows_per_shard": args.rows_per_shard,
        "seed": args.seed,
        "corpora": corpus_results,
        "combined": {
            "sampled_rows": sum(item["sampled_rows"] for item in corpus_results),
            "sampled_tokens_with_eod": sum(combined.values()),
            "observed_unique_tokens": sum(value > 0 for value in combined.values()),
            "coverage": _coverage_table(combined, tokenizer, args.targets),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

