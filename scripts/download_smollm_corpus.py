#!/usr/bin/env python
"""Download a tokenizer-aligned SmolLM corpus mixture for RTM-1-XL.

The output is a set of local Parquet shards with a ``text`` column, so it can
be consumed by ``HFDatasetChunks(..., data_source='local_parquet')``.
Python-Edu stores SWH blob metadata on Hugging Face; its source is fetched
from the SWH content API with retries.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from datasets import load_dataset
from pyrwkv_tokenizer import RWKVTokenizer


DATASET = "HuggingFaceTB/smollm-corpus"
DEFAULT_MIX = {"fineweb-edu-dedup": 0.80, "cosmopedia-v2": 0.15, "python-edu": 0.05}


def fetch_python(blob_id: str, session: requests.Session) -> str | None:
    url = f"https://archive.softwareheritage.org/api/1/content/sha1:{blob_id}/raw/"
    for attempt in range(5):
        try:
            response = session.get(url, timeout=(15, 90))
            if response.status_code == 200:
                return response.content.decode("utf-8", errors="replace")
            if response.status_code in {404, 410}:
                return None
        except requests.RequestException:
            pass
        time.sleep(min(2**attempt, 20))
    return None


def write_shard(output_dir: Path, index: int, texts: list[str], sources: list[str]) -> Path:
    path = output_dir / f"train-{index:05d}.parquet"
    table = pa.table({"text": texts, "source": sources})
    pq.write_table(table, path, compression="zstd", row_group_size=2048)
    return path


def open_stream(subset: str):
    """Open a streaming split with retries for transient HF/proxy failures."""
    for attempt in range(1, 9):
        try:
            print(f"[{subset}] opening Hugging Face stream attempt={attempt}/8", flush=True)
            return load_dataset(DATASET, subset, split="train", streaming=True)
        except Exception as exc:
            print(f"[{subset}] stream open failed attempt={attempt}/8 error={type(exc).__name__}: {exc}", flush=True)
            if attempt == 8:
                raise
            time.sleep(min(5 * attempt, 30))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/smollm_corpus_2b")
    parser.add_argument("--target-tokens", type=int, default=2_000_000_000)
    parser.add_argument("--shard-bytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--start-subset", choices=["fineweb-edu-dedup", "cosmopedia-v2", "python-edu"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = RWKVTokenizer(name="WorldTokenizer")
    rng = random.Random(args.seed)
    session = requests.Session()
    session.headers.update({"User-Agent": "RTM-smollm-corpus-downloader/1.0"})

    targets = {name: int(args.target_tokens * ratio) for name, ratio in DEFAULT_MIX.items()}
    targets["fineweb-edu-dedup"] += args.target_tokens - sum(targets.values())
    counts = {name: 0 for name in targets}
    rows = {name: 0 for name in targets}
    shard_index = 0
    if args.start_subset:
        existing_manifest = output_dir / "manifest.json"
        if not existing_manifest.exists():
            raise FileNotFoundError(f"cannot resume without {existing_manifest}")
        previous = json.loads(existing_manifest.read_text(encoding="utf-8"))
        counts.update(previous.get("tokens", previous.get("tokens_by_subset", {})))
        rows.update(previous.get("rows", previous.get("rows_by_subset", {})))
        existing_shards = sorted(output_dir.glob("train-*.parquet"))
        if existing_shards:
            shard_index = max(int(p.stem.rsplit("-", 1)[1]) for p in existing_shards) + 1
    failures = 0
    texts: list[str] = []
    sources: list[str] = []
    buffered_bytes = 0
    manifest_path = output_dir / "manifest.json"

    def flush() -> None:
        nonlocal shard_index, texts, sources, buffered_bytes
        if not texts:
            return
        write_shard(output_dir, shard_index, texts, sources)
        shard_index += 1
        texts, sources, buffered_bytes = [], [], 0
        manifest_path.write_text(json.dumps({"status": "running", "tokens": counts, "rows": rows}, indent=2), encoding="utf-8")

    for subset, target in targets.items():
        if args.start_subset and list(targets).index(subset) < list(targets).index(args.start_subset):
            continue
        if args.start_subset and subset != args.start_subset:
            # A resumed run only appends the requested subset. This avoids
            # touching already downloaded shards.
            continue
        if args.start_subset == subset:
            counts[subset] = 0
            rows[subset] = 0
        print(f"[{subset}] target={target:,} tokens", flush=True)
        stream = open_stream(subset)
        seen_rows = 0
        started_at = time.monotonic()
        for row in stream:
            seen_rows += 1
            if subset == "python-edu" and seen_rows % 100 == 0:
                print(f"[{subset}] scan seen={seen_rows:,} selected={rows[subset]:,} tokens={counts[subset]:,} failures={failures} next_blob={row.get('blob_id', '')}", flush=True)
            if counts[subset] >= target:
                break
            if subset == "python-edu":
                # Stable random thinning avoids taking only the first repos.
                if rng.random() > 0.5:
                    continue
                text = fetch_python(row["blob_id"], session)
                if not text:
                    failures += 1
                    if seen_rows % 1000 == 0:
                        print(f"[{subset}] heartbeat seen={seen_rows:,} selected={rows[subset]:,} tokens={counts[subset]:,} failures={failures} elapsed={time.monotonic()-started_at:.0f}s", flush=True)
                    continue
            else:
                text = row.get("text", "")
                if not text:
                    continue
            token_count = len(tokenizer.encode(text))
            if token_count == 0:
                continue
            texts.append(text)
            sources.append(subset)
            counts[subset] += token_count
            rows[subset] += 1
            buffered_bytes += len(text.encode("utf-8"))
            if buffered_bytes >= args.shard_bytes:
                flush()
            if rows[subset] % (100 if subset == "python-edu" else 10000) == 0:
                print(f"[{subset}] progress seen={seen_rows:,} selected={rows[subset]:,} tokens={counts[subset]:,}/{target:,} failures={failures} elapsed={time.monotonic()-started_at:.0f}s", flush=True)
        print(f"[{subset}] done: {counts[subset]:,} tokens, rows={rows[subset]:,}", flush=True)

    flush()
    manifest = {
        "status": "complete",
        "dataset": DATASET,
        "subsets": list(targets),
        "mix_target": DEFAULT_MIX,
        "target_tokens": args.target_tokens,
        "tokenizer": "WorldTokenizer",
        "seed": args.seed,
        "tokens_by_subset": counts,
        "rows_by_subset": rows,
        "failed_python_files": failures,
        "shards": sorted(p.name for p in output_dir.glob("train-*.parquet")),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
