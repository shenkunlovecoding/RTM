"""Verify RTM-1.1-XL vocabulary pruning with the slow Python tokenizer.

The script is intentionally read-only: it loads a checkpoint, creates an
in-memory compact vocabulary/model, runs one CUDA forward and reports the
result.  It does not write a pruned checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.rtm1.config import load_config
from research.rtm1.model import RTM1Lite
from research.rtm1.slow_tokenizer import RWKV_TOKENIZER
from research.rtm1.vocab_pruning import prune_model_state_dict, select_keep_ids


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
    parser.add_argument("--target-vocab-size", type=int, default=8192)
    parser.add_argument(
        "--text",
        default="The quick brown fox jumps over the lazy dog. 你好，RTM-1.1-XL!",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("this checkpoint verification requires CUDA")

    full_tokenizer = RWKV_TOKENIZER(args.vocab)
    keep_ids = select_keep_ids(full_tokenizer, args.target_vocab_size)
    pruned_tokenizer = full_tokenizer.prune(set(keep_ids))
    full_ids = full_tokenizer.encode(args.text)
    compact_ids = pruned_tokenizer.encode(args.text)
    if pruned_tokenizer.decode(compact_ids) != args.text:
        raise AssertionError("pruned tokenizer failed UTF-8 round-trip")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_state = checkpoint["model"]
    old_vocab_size = model_state["emb.weight"].shape[0]
    if old_vocab_size != len(full_tokenizer.idx2token) + 6:
        raise AssertionError(
            f"checkpoint vocab {old_vocab_size} does not match RWKV model layout "
            f"({len(full_tokenizer.idx2token)} raw IDs + 6 reserved slots)"
        )

    pruned_state = prune_model_state_dict(model_state, keep_ids)
    config = replace(load_config(args.config), vocab_size=len(keep_ids))
    model = RTM1Lite(config).to(device="cuda", dtype=torch.bfloat16)
    model.load_state_dict(pruned_state, strict=True)
    model.eval()

    input_ids = torch.tensor([compact_ids], device="cuda", dtype=torch.long)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        logits = model(input_ids)
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, config.vocab_size),
            input_ids[:, 1:].reshape(-1),
        )
    result = {
        "checkpoint": str(args.checkpoint),
        "original_vocab_size": old_vocab_size,
        "pruned_vocab_size": config.vocab_size,
        "mandatory_byte_ids": len(full_tokenizer.single_byte_ids()),
        "text_tokens_full": len(full_ids),
        "text_tokens_pruned": len(compact_ids),
        "logits_shape": list(logits.shape),
        "loss": float(loss),
        "finite_logits": bool(torch.isfinite(logits).all()),
        "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
