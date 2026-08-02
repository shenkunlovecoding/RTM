"""Create a frequency-ranked compact RTM-1.1-XL inference checkpoint."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.rtm1.config import load_config
from research.rtm1.slow_tokenizer import RWKV_TOKENIZER
from research.rtm1.vocab_pruning import prune_model_state_dict, select_keep_ids


def _sample_texts(root: Path, rows_per_shard: int, seed: int):
    for shard_index, path in enumerate(sorted(root.glob("*.parquet"))):
        parquet = pq.ParquetFile(path)
        selected = set(
            random.Random(seed + shard_index).sample(
                range(parquet.metadata.num_rows),
                min(rows_per_shard, parquet.metadata.num_rows),
            )
        )
        row_offset = 0
        for batch in parquet.iter_batches(batch_size=4096, columns=["text"]):
            texts = batch.column(0).to_pylist()
            for local_index, text in enumerate(texts):
                if row_offset + local_index in selected:
                    if not isinstance(text, str):
                        raise TypeError(f"{path} contains a non-string text value")
                    yield text
            row_offset += len(texts)


def _frequency_sample(roots: list[Path], tokenizer: RWKV_TOKENIZER, rows_per_shard: int, seed: int):
    counts: Counter[int] = Counter()
    sampled_rows = 0
    sampled_text_tokens = 0
    for root_index, root in enumerate(roots):
        for text in _sample_texts(root, rows_per_shard, seed + root_index * 100_003):
            ids = tokenizer.encode(text)
            counts.update(ids)
            counts[0] += 1
            sampled_rows += 1
            sampled_text_tokens += len(ids)
    return counts, sampled_rows, sampled_text_tokens


def _component(name: str) -> str:
    if name.startswith("emb."):
        return "embedding"
    if name.startswith("lm_head."):
        return "lm_head"
    if name.startswith("prelude."):
        return "prelude"
    if name.startswith("loop_body."):
        return "parcae_body"
    if name.startswith("coda."):
        return "coda"
    if name.startswith("attnres."):
        return "attnres"
    if name.startswith("oe."):
        return "oe"
    return "other"


def _parameter_report(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> dict:
    components: dict[str, dict[str, int]] = {}
    for name, value in before.items():
        component = _component(name)
        item = components.setdefault(component, {"before": 0, "after": 0})
        item["before"] += value.numel()
        item["after"] += after[name].numel()
    for item in components.values():
        item["saved"] = item["before"] - item["after"]
        item["after_fraction"] = item["after"] / item["before"] if item["before"] else 1.0
    before_total = sum(item["before"] for item in components.values())
    after_total = sum(item["after"] for item in components.values())
    return {
        "before_total_state_tensor_elements": before_total,
        "after_total_state_tensor_elements": after_total,
        "saved_state_tensor_elements": before_total - after_total,
        "components": components,
    }


def _write_vocab(path: Path, tokenizer: RWKV_TOKENIZER, keep_ids: list[int]) -> None:
    compact = tokenizer.prune(set(keep_ids))
    with path.open("w", encoding="utf-8") as handle:
        for new_id in range(compact.vocab_size):
            token = compact.idx2token[new_id]
            handle.write(f"{new_id} {token!r} {len(token)}\n")


def _write_pyrwkv_vocab(path: Path, tokenizer: RWKV_TOKENIZER, keep_ids: list[int]) -> None:
    """Write the original RWKV format expected by the Rust extension.

    ID 0 is an implicit reserved slot in pyrwkv.  Valid UTF-8 tokens must use
    string repr while arbitrary bytes use bytes repr, matching the upstream
    ``rwkv_vocab_v20230424.txt`` convention.
    """
    compact = tokenizer.prune(set(keep_ids))
    with path.open("w", encoding="utf-8") as handle:
        for new_id in range(1, compact.vocab_size):
            token = compact.idx2token[new_id]
            try:
                literal = repr(token.decode("utf-8"))
            except UnicodeDecodeError:
                literal = repr(token)
            handle.write(f"{new_id} {literal} {len(token)}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("research/rtm1/configs/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere.json"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7/latest.pt"),
    )
    parser.add_argument("--vocab", type=Path, default=Path("vocab/rwkv_vocab_v20230424.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k"))
    parser.add_argument("--target-vocab-size", type=int, default=32768)
    parser.add_argument("--rows-per-shard", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260801)
    args = parser.parse_args()
    if args.target_vocab_size != 32768:
        raise ValueError("this named output is reserved for --target-vocab-size=32768")

    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    before = source["model"]
    tokenizer = RWKV_TOKENIZER(args.vocab)
    roots = [Path("data/smollm_corpus_2b"), Path("data/stack_edu_python_100m")]
    counts, sampled_rows, sampled_text_tokens = _frequency_sample(
        roots, tokenizer, args.rows_per_shard, args.seed
    )
    keep_ids = select_keep_ids(
        tokenizer,
        args.target_vocab_size,
        frequency=counts,
    )
    after = prune_model_state_dict(before, keep_ids)
    if after["emb.weight"].shape[0] != args.target_vocab_size:
        raise AssertionError("embedding row count does not match target vocabulary")
    if after["lm_head.weight"].shape[0] != args.target_vocab_size:
        raise AssertionError("LM head row count does not match target vocabulary")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_config = load_config(args.config)
    compact_config = replace(
        source_config,
        vocab_size=args.target_vocab_size,
        checkpoint_dir=str(args.output_dir),
        auto_resume=False,
        wsm_enabled=False,
    )
    config_dict = asdict(compact_config)
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config_dict, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    _write_vocab(args.output_dir / "vocab.txt", tokenizer, keep_ids)
    _write_pyrwkv_vocab(args.output_dir / "pyrwkv_vocab.txt", tokenizer, keep_ids)
    old_to_new = [-1] * 65536
    for new_id, old_id in enumerate(keep_ids):
        old_to_new[old_id] = new_id
    manifest = {
        "checkpoint_kind": "inference_model_only",
        "source_checkpoint": str(args.checkpoint),
        "source_step": source.get("step"),
        "target_vocab_size": args.target_vocab_size,
        "raw_vocab_size": len(tokenizer.original_ids),
        "mandatory_byte_tokens": len(tokenizer.single_byte_ids()),
        "preserved_special_ids": [0],
        "frequency_sample": {
            "corpora": [str(root) for root in roots],
            "rows_per_shard": args.rows_per_shard,
            "seed": args.seed,
            "sampled_rows": sampled_rows,
            "sampled_text_tokens": sampled_text_tokens,
            "sampled_tokens_with_eod": sum(counts.values()),
        },
        "new_id_to_old_id": keep_ids,
        "old_id_to_new_id": old_to_new,
    }
    with (args.output_dir / "pruning_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    report = _parameter_report(before, after)
    report.update(
        {
            "source_vocab_size": before["emb.weight"].shape[0],
            "target_vocab_size": args.target_vocab_size,
            "source_checkpoint_step": source.get("step"),
        }
    )
    with (args.output_dir / "parameter_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    checkpoint = {
        "model": after,
        "step": source.get("step"),
        "epoch": source.get("epoch"),
        "vocab_pruning": manifest,
        "config": config_dict,
    }
    torch.save(checkpoint, args.output_dir / "latest.pt")
    print(json.dumps({"output_dir": str(args.output_dir), "parameter_report": report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
