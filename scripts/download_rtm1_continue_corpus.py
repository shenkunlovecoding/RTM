#!/usr/bin/env python
"""Download the additional 3B-token RTM-1 continuation corpus.

The downloader writes tokenizer-aligned Parquet shards.  It is deliberately
source-oriented: each source has an independent target and progress cursor,
so a network failure can be resumed without rebuilding completed shards.

No thinking marker is inserted by this script.  Reasoning records are tagged
in metadata only; the proposed future marker format is documented in
``docs/rtm1-continue-corpus-3b.md``.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import disable_progress_bars, load_dataset
from pyrwkv_tokenizer import RWKVTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "data/rtm1_continue_3b"
DEFAULT_FINEWEB_INPUT = REPO_ROOT / "data/smollm_corpus_2b"

TOTAL_TOKENS = 3_000_000_000
TARGETS = {
    "finemath-4plus": 1_050_000_000,
    "openmathreasoning-cot": 450_000_000,
    "science": 600_000_000,
    "openthoughts3": 450_000_000,
    "fineweb-edu": 450_000_000,
}

SCHEMA = pa.schema(
    [
        pa.field("text", pa.string(), nullable=False),
        pa.field("token_count", pa.int64(), nullable=False),
        pa.field("byte_count", pa.int64(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_dataset", pa.string(), nullable=False),
        pa.field("source_split", pa.string(), nullable=False),
        pa.field("domain", pa.string(), nullable=False),
        pa.field("is_reasoning", pa.bool_(), nullable=False),
        pa.field("reasoning_kind", pa.string(), nullable=False),
        pa.field("thinking_flag_id", pa.int16(), nullable=True),
        pa.field("thinking_flag_applied", pa.bool_(), nullable=False),
        pa.field("record_id", pa.string(), nullable=False),
    ]
)


def _open_stream(dataset: str, config: str | None, split: str, retries: int = 8):
    """Open one HF stream with retry; streams are closed by the caller."""
    for attempt in range(1, retries + 1):
        try:
            print(
                f"[hf] open {dataset}/{config or '-'}:{split} "
                f"attempt={attempt}/{retries}",
                flush=True,
            )
            if config is None:
                return load_dataset(dataset, split=split, streaming=True)
            return load_dataset(dataset, config, split=split, streaming=True)
        except Exception as exc:
            print(f"[hf] open failed: {type(exc).__name__}: {exc}", flush=True)
            if attempt == retries:
                raise
            time.sleep(min(5 * attempt, 30))


def _close_stream(stream: Any) -> None:
    del stream
    gc.collect()


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _stable_id(source: str, row_index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}\0{row_index}\0{text}".encode("utf-8")).hexdigest()
    return f"{source}:{digest[:24]}"


def _make_record(
    text: str,
    *,
    source: str,
    source_dataset: str,
    source_split: str,
    domain: str,
    is_reasoning: bool,
    reasoning_kind: str,
    row_index: int,
    tokenizer: RWKVTokenizer,
    max_chars: int,
) -> dict[str, Any] | None:
    text = text.strip()
    if not text or len(text) > max_chars:
        return None
    token_count = len(tokenizer.encode(text))
    if token_count == 0:
        return None
    return {
        "text": text,
        "token_count": token_count,
        "byte_count": len(text.encode("utf-8")),
        "source": source,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "domain": domain,
        "is_reasoning": is_reasoning,
        "reasoning_kind": reasoning_kind,
        # Reserved for a later tokenizer/data-format migration.  It is
        # intentionally null in this run and no marker is appended to text.
        "thinking_flag_id": None,
        "thinking_flag_applied": False,
        "record_id": _stable_id(source, row_index, text),
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class ShardWriter:
    def __init__(self, output_dir: Path, manifest: dict[str, Any], shard_bytes: int) -> None:
        self.output_dir = output_dir
        self.manifest = manifest
        self.shard_bytes = shard_bytes
        self.rows: list[dict[str, Any]] = []
        self.buffer_bytes = 0
        self.next_shard = max(
            [int(item["index"]) for item in manifest.get("shards", [])] + [-1]
        ) + 1

    def add(self, record: dict[str, Any]) -> None:
        self.rows.append(record)
        self.buffer_bytes += int(record["byte_count"])

    def should_flush(self) -> bool:
        return bool(self.rows) and self.buffer_bytes >= self.shard_bytes

    def flush(
        self,
        *,
        source: str,
        seen_rows: int,
        source_tokens: int,
    ) -> None:
        if not self.rows:
            return
        index = self.next_shard
        self.next_shard += 1
        path = self.output_dir / f"train-{index:05d}.parquet"
        temporary = path.with_suffix(".parquet.tmp")
        table = pa.Table.from_pylist(self.rows, schema=SCHEMA)
        pq.write_table(table, temporary, compression="zstd", row_group_size=2048)
        temporary.replace(path)
        shard_info = {
            "index": index,
            "path": path.name,
            "source": source,
            "rows": len(self.rows),
            "tokens": sum(int(row["token_count"]) for row in self.rows),
            "bytes": path.stat().st_size,
        }
        self.manifest.setdefault("shards", []).append(shard_info)
        progress = self.manifest["progress"][source]
        progress["seen_rows"] = seen_rows
        progress["rows"] += len(self.rows)
        progress["tokens"] = source_tokens
        progress["bytes"] += path.stat().st_size
        self.manifest["total_tokens"] = sum(
            int(item["tokens"]) for item in self.manifest["progress"].values()
        )
        self.manifest["total_rows"] = sum(
            int(item["rows"]) for item in self.manifest["progress"].values()
        )
        _write_json(self.output_dir / "manifest.json", self.manifest)
        print(
            f"[{source}] shard={index:05d} rows={len(self.rows)} "
            f"source_tokens={source_tokens:,} total_tokens={self.manifest['total_tokens']:,}",
            flush=True,
        )
        self.rows.clear()
        self.buffer_bytes = 0


def _manifest(output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    path = output_dir / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("recipe") != "rtm1_continue_3b_v1":
            raise RuntimeError(f"unexpected manifest recipe in {path}")
        return manifest
    manifest = {
        "recipe": "rtm1_continue_3b_v1",
        "status": "in_progress",
        "tokenizer": args.tokenizer,
        "targets": TARGETS,
        "total_target_tokens": TOTAL_TOKENS,
        "total_tokens": 0,
        "total_rows": 0,
        "source_options": {
            "science_arxiv_ratio": args.science_arxiv_ratio,
            "arxiv_dataset": args.arxiv_dataset,
            "arxiv_configs": args.arxiv_configs,
            "arxiv_years": args.arxiv_years,
            "wikipedia_config": args.wikipedia_config,
            "fineweb_input_dir": str(args.fineweb_input_dir) if args.fineweb_input_dir else None,
        },
        "thinking_flag_scheme": {
            "status": "reserved_not_applied",
            "future_tokens": ["<|think|>", "<|endthink|>", "<|answer|>"],
            "current_thinking_flag_id": None,
            "current_thinking_flag_applied": False,
        },
        "progress": {
            source: {"seen_rows": 0, "rows": 0, "tokens": 0, "bytes": 0}
            for source in TARGETS
        },
        "shards": [],
    }
    _write_json(path, manifest)
    return manifest


def _iter_local_fineweb(input_dir: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    index = 0
    for path in sorted(input_dir.glob("*.parquet")):
        parquet = pq.ParquetFile(path)
        columns = ["text"]
        if "source" in parquet.schema.names:
            columns.append("source")
        for batch in parquet.iter_batches(columns=columns, batch_size=1024):
            data = batch.to_pydict()
            for row in zip(*[data[column] for column in columns]):
                item = dict(zip(columns, row))
                if item.get("source") not in {None, "fineweb-edu-dedup", "fineweb-edu"}:
                    continue
                yield index, item
                index += 1


def _iter_finemath(args: argparse.Namespace) -> Iterator[tuple[int, dict[str, Any]]]:
    stream = _open_stream("HuggingFaceTB/finemath", "finemath-4plus", "train")
    try:
        for index, row in enumerate(stream):
            if row.get("language") not in {None, "en"}:
                continue
            if row.get("int_score") is not None and int(row["int_score"]) < 4:
                continue
            yield index, row
    finally:
        _close_stream(stream)


def _iter_openmath(args: argparse.Namespace) -> Iterator[tuple[int, dict[str, Any]]]:
    stream = _open_stream("nvidia/OpenMathReasoning", None, "cot")
    try:
        for index, row in enumerate(stream):
            if _as_text(row.get("problem")) and _as_text(row.get("generated_solution")):
                yield index, row
    finally:
        _close_stream(stream)


def _iter_openthoughts(args: argparse.Namespace) -> Iterator[tuple[int, dict[str, Any]]]:
    stream = _open_stream("open-thoughts/OpenThoughts3-1.2M", None, "train")
    try:
        for index, row in enumerate(stream):
            if row.get("conversations"):
                yield index, row
    finally:
        _close_stream(stream)


def _iter_wikipedia(args: argparse.Namespace) -> Iterator[tuple[int, dict[str, Any]]]:
    stream = _open_stream("wikimedia/wikipedia", args.wikipedia_config, "train")
    try:
        for index, row in enumerate(stream):
            if _as_text(row.get("text")):
                yield index, row
    finally:
        _close_stream(stream)


def _science_text(row: dict[str, Any], config: str = "") -> str:
    title = _as_text(row.get("title"))
    abstract = _as_text(row.get("abstract"))
    authors = _as_text(row.get("authors"))
    fields = _as_text(row.get("fieldsOfStudy"))
    categories = _as_text(row.get("categories"))
    latex = _as_text(row.get("latex"))
    parts = [
        part
        for part in (
            f"Title: {title}" if title else "",
            f"Categories: {categories}" if categories else (f"Fields: {fields}" if fields else ""),
            f"Authors: {authors}" if authors else "",
            f"Abstract:\n{abstract}" if abstract else "",
            f"Paper:\n{latex}" if latex else "",
        )
        if part
    ]
    return "\n\n".join(parts)


def _science_category_allowed(row: dict[str, Any], config: str) -> bool:
    category_text = " ".join(
        _as_text(row.get(key)) for key in ("categories", "fieldsOfStudy", "domain")
    ).lower()
    if config in {"Physics", "Chemistry", "Materials_Science"}:
        return True
    needles = (
        "physics", "astro-ph", "astronomy", "hep-", "cond-mat", "gr-qc",
        "quant-ph", "nucl-", "math-ph", "chem", "materials",
    )
    return any(needle in category_text for needle in needles)


def _iter_arxiv(args: argparse.Namespace) -> Iterator[tuple[int, dict[str, Any]]]:
    index = 0
    if args.arxiv_dataset == "scholarweave/arxiv-latex":
        stream = _open_stream(args.arxiv_dataset, None, args.arxiv_split)
        try:
            for row in stream:
                if not _science_category_allowed(row, ""):
                    continue
                row = dict(row)
                row["_arxiv_config"] = "arxiv-latex"
                row["_arxiv_year"] = "all"
                yield index, row
                index += 1
        finally:
            _close_stream(stream)
        return
    configs = [item.strip() for item in args.arxiv_configs.split(",") if item.strip()]
    years = [item.strip() for item in args.arxiv_years.split(",") if item.strip()]
    for config in configs:
        for year in years:
            stream = _open_stream(args.arxiv_dataset, config, year)
            try:
                for row in stream:
                    if not _science_category_allowed(row, config):
                        continue
                    row = dict(row)
                    row["_arxiv_config"] = config
                    row["_arxiv_year"] = year
                    yield index, row
                    index += 1
            finally:
                _close_stream(stream)


def _iter_science(args: argparse.Namespace) -> Iterator[tuple[int, str, dict[str, Any]]]:
    """Yield ArXiv first, then Wikipedia, with a configurable science split."""
    arxiv_target = max(1, int(TARGETS["science"] * args.science_arxiv_ratio))
    arxiv_tokens = 0
    tokenizer = RWKVTokenizer(name=args.tokenizer)
    for index, row in _iter_arxiv(args):
        text = _science_text(row, row.get("_arxiv_config", "Physics"))
        tokens = len(tokenizer.encode(text)) if text else 0
        if text and tokens:
            yield index, "arxiv", row
            arxiv_tokens += tokens
            if arxiv_tokens >= arxiv_target:
                break
    # If the selected ArXiv source is exhausted, Wikipedia fills the gap.
    for index, row in _iter_wikipedia(args):
        yield index, "wikipedia", row


def _to_record(
    source: str,
    index: int,
    row: dict[str, Any],
    tokenizer: RWKVTokenizer,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if source == "finemath-4plus":
        text = _as_text(row.get("text"))
        return _make_record(text, source=source, source_dataset="HuggingFaceTB/finemath", source_split="finemath-4plus/train", domain="math", is_reasoning=False, reasoning_kind="none", row_index=index, tokenizer=tokenizer, max_chars=args.max_chars)
    if source == "openmathreasoning-cot":
        problem = _as_text(row.get("problem"))
        solution = _as_text(row.get("generated_solution"))
        text = f"Problem:\n{problem}\n\nSolution:\n{solution}"
        return _make_record(text, source=source, source_dataset="nvidia/OpenMathReasoning", source_split="cot", domain="math", is_reasoning=True, reasoning_kind="cot", row_index=index, tokenizer=tokenizer, max_chars=args.max_chars)
    if source == "openthoughts3":
        turns = []
        for turn in row.get("conversations", []):
            if not isinstance(turn, dict):
                continue
            role = _as_text(turn.get("from")).lower()
            role = "User" if role in {"human", "user"} else "Assistant"
            value = _as_text(turn.get("value"))
            if value:
                turns.append(f"{role}:\n{value}")
        text = "\n\n".join(turns)
        domain = _as_text(row.get("domain")) or "mixed"
        return _make_record(text, source=source, source_dataset="open-thoughts/OpenThoughts3-1.2M", source_split="train", domain=domain, is_reasoning=True, reasoning_kind="open_thoughts", row_index=index, tokenizer=tokenizer, max_chars=args.max_chars)
    if source == "fineweb-edu":
        return _make_record(_as_text(row.get("text")), source=source, source_dataset="HuggingFaceTB/smollm-corpus", source_split="fineweb-edu-dedup/train", domain="general", is_reasoning=False, reasoning_kind="none", row_index=index, tokenizer=tokenizer, max_chars=args.max_chars)
    if source == "science":
        kind = row.get("_science_kind", "wikipedia")
        if kind == "arxiv":
            text = _science_text(row, row.get("_arxiv_config", "Physics"))
            dataset = args.arxiv_dataset
            split = f"{row.get('_arxiv_config', 'Physics')}/{row.get('_arxiv_year', 'unknown')}"
            domain = "science"
        else:
            text = _as_text(row.get("text"))
            dataset = "wikimedia/wikipedia"
            split = args.wikipedia_config
            domain = "general_science"
        return _make_record(text, source=source, source_dataset=dataset, source_split=split, domain=domain, is_reasoning=False, reasoning_kind="none", row_index=index, tokenizer=tokenizer, max_chars=args.max_chars)
    raise ValueError(f"unknown source {source}")


def _source_rows(source: str, args: argparse.Namespace) -> Iterable[tuple[int, dict[str, Any]]]:
    if source == "finemath-4plus":
        return _iter_finemath(args)
    if source == "openmathreasoning-cot":
        return _iter_openmath(args)
    if source == "openthoughts3":
        return _iter_openthoughts(args)
    if source == "fineweb-edu":
        if args.fineweb_input_dir and args.fineweb_input_dir.exists():
            return _iter_local_fineweb(args.fineweb_input_dir)
        return _open_stream("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train")
    if source == "science":
        def rows() -> Iterator[tuple[int, dict[str, Any]]]:
            for index, kind, row in _iter_science(args):
                row = dict(row)
                row["_science_kind"] = kind
                yield index, row
        return rows()
    raise ValueError(source)


def _consume(source: str, args: argparse.Namespace, manifest: dict[str, Any], tokenizer: RWKVTokenizer, writer: ShardWriter) -> None:
    target = TARGETS[source]
    progress = manifest["progress"][source]
    if int(progress["tokens"]) >= target:
        print(f"[{source}] already complete: {progress['tokens']:,} tokens", flush=True)
        return
    committed_seen = int(progress["seen_rows"])
    seen = 0
    source_tokens = int(progress["tokens"])
    source_rows = _source_rows(source, args)
    try:
        for index, row in source_rows:
            if seen < committed_seen:
                # The cursor includes rejected rows as well as selected rows.
                # The first row is seen=0, so skip until the committed cursor.
                seen += 1
                continue
            seen += 1
            record = _to_record(source, index, row, tokenizer, args)
            if record is None:
                continue
            source_tokens += int(record["token_count"])
            writer.add(record)
            if writer.should_flush():
                writer.flush(source=source, seen_rows=seen, source_tokens=source_tokens)
            if source_tokens >= target or (args.limit_tokens and source_tokens >= args.limit_tokens):
                break
        writer.flush(source=source, seen_rows=seen, source_tokens=source_tokens)
    finally:
        if hasattr(source_rows, "close"):
            source_rows.close()  # type: ignore[attr-defined]
        gc.collect()
    if source_tokens < target:
        print(f"[{source}] exhausted at {source_tokens:,}/{target:,} tokens", flush=True)
    else:
        print(f"[{source}] complete at {source_tokens:,}/{target:,} tokens", flush=True)


def main() -> None:
    disable_progress_bars()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", choices=["all", *TARGETS], default="all")
    parser.add_argument("--tokenizer", default="WorldTokenizer")
    parser.add_argument("--shard-bytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument("--max-chars", type=int, default=200_000)
    parser.add_argument("--limit-tokens", type=int, default=0, help="smoke-test cap per selected source")
    parser.add_argument("--fineweb-input-dir", type=Path, default=DEFAULT_FINEWEB_INPUT)
    parser.add_argument("--no-reuse-fineweb", action="store_true")
    parser.add_argument("--science-arxiv-ratio", type=float, default=0.35)
    parser.add_argument("--arxiv-dataset", default="scholarweave/arxiv-latex")
    parser.add_argument("--arxiv-split", default="train")
    parser.add_argument("--arxiv-configs", default="Physics,Chemistry,Materials_Science")
    parser.add_argument("--arxiv-years", default="2020,2021,2022,2023,2024,2025,2026")
    parser.add_argument("--wikipedia-config", default="20231101.en")
    args = parser.parse_args()
    if not 0.0 <= args.science_arxiv_ratio <= 1.0:
        parser.error("--science-arxiv-ratio must be between 0 and 1")
    if args.no_reuse_fineweb:
        args.fineweb_input_dir = None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = RWKVTokenizer(name=args.tokenizer)
    manifest = _manifest(args.output_dir, args)
    writer = ShardWriter(args.output_dir, manifest, args.shard_bytes)
    sources = list(TARGETS) if args.source == "all" else [args.source]
    for source in sources:
        _consume(source, args, manifest, tokenizer, writer)
    manifest["status"] = "complete" if all(int(manifest["progress"][s]["tokens"]) >= TARGETS[s] for s in TARGETS) else "in_progress"
    _write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "total_tokens": manifest["total_tokens"], "total_rows": manifest["total_rows"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
    # ``datasets`` streaming may leave a background parquet/HTTP worker alive.
    # In this environment that worker can trigger PyGILState_Release during
    # CPython finalization after all output and manifest files are committed.
    # Exit only after main has returned successfully, so the CLI has a clean
    # exit code and does not report a false failure at shutdown.
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
