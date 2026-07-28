#!/usr/bin/env python
"""Download a selective Stack-Edu/Python sample through Software Heritage S3."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.config import Config
from botocore import UNSIGNED
from datasets import load_dataset
from pyrwkv_tokenizer import RWKVTokenizer


DATASET = "HuggingFaceTB/stack-edu"
SUBSET = "Python"


def write_shard(output_dir: Path, shard_id: int, texts: list[str], tokens: list[int]) -> Path:
    path = output_dir / f"train-{shard_id:05d}.parquet"
    table = pa.table({"text": texts, "token_count": tokens})
    pq.write_table(table, path, compression="zstd", row_group_size=2048)
    return path


def download_blob(client, blob_id: str) -> tuple[str, bytes | None]:
    try:
        response = client.get_object(Bucket="softwareheritage", Key=f"content/{blob_id}")
        body = response["Body"].read()
        return blob_id, gzip.decompress(body)
    except Exception:
        return blob_id, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/stack_edu_python_100m")
    parser.add_argument("--target-tokens", type=int, default=100_000_000)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--shard-bytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = RWKVTokenizer(name="WorldTokenizer")
    rng = random.Random(args.seed)
    s3 = boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(signature_version=UNSIGNED, max_pool_connections=args.workers),
    )

    tokens_total = 0
    rows_total = 0
    scanned = 0
    downloaded = 0
    failed = 0
    shard_id = 0
    buffered_bytes = 0
    texts: list[str] = []
    token_counts: list[int] = []
    started = time.monotonic()

    def flush() -> None:
        nonlocal shard_id, buffered_bytes, texts, token_counts
        if not texts:
            return
        path = write_shard(output_dir, shard_id, texts, token_counts)
        print(f"[write] shard={path.name} rows={len(texts):,} bytes={path.stat().st_size:,} tokens={sum(token_counts):,}", flush=True)
        shard_id += 1
        texts, token_counts, buffered_bytes = [], [], 0

    stream = load_dataset(DATASET, SUBSET, split="train", streaming=True)
    print(f"[start] dataset={DATASET}/{SUBSET} target={args.target_tokens:,} workers={args.workers}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        iterator = iter(stream)
        while tokens_total < args.target_tokens:
            candidates = []
            while len(candidates) < args.batch_size:
                row = next(iterator)
                scanned += 1
                # Deterministic thinning gives broader repository coverage.
                if rng.random() < 0.5:
                    candidates.append(row["blob_id"])
                if scanned % 1000 == 0:
                    print(f"[scan] scanned={scanned:,} candidates={downloaded + len(candidates):,} success={downloaded:,} failed={failed:,} tokens={tokens_total:,} elapsed={time.monotonic()-started:.0f}s", flush=True)

            futures = [pool.submit(download_blob, s3, blob_id) for blob_id in candidates]
            for future in as_completed(futures):
                _, payload = future.result()
                if payload is None:
                    failed += 1
                    continue
                downloaded += 1
                text = payload.decode("utf-8", errors="ignore")
                token_count = len(tokenizer.encode(text))
                if token_count == 0:
                    continue
                texts.append(text)
                token_counts.append(token_count)
                tokens_total += token_count
                rows_total += 1
                buffered_bytes += len(payload)
                if downloaded % 100 == 0:
                    print(f"[progress] scanned={scanned:,} downloaded={downloaded:,} failed={failed:,} rows={rows_total:,} tokens={tokens_total:,}/{args.target_tokens:,} elapsed={time.monotonic()-started:.0f}s", flush=True)
                if buffered_bytes >= args.shard_bytes:
                    flush()
                if tokens_total >= args.target_tokens:
                    break
            if tokens_total >= args.target_tokens:
                break

    flush()
    manifest = {
        "status": "complete",
        "dataset": DATASET,
        "subset": SUBSET,
        "target_tokens": args.target_tokens,
        "tokens": tokens_total,
        "rows": rows_total,
        "metadata_rows_scanned": scanned,
        "files_downloaded": downloaded,
        "files_failed": failed,
        "tokenizer": "WorldTokenizer",
        "seed": args.seed,
        "workers": args.workers,
        "shards": sorted(p.name for p in output_dir.glob("train-*.parquet")),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
