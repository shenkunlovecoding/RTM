from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from research.rtm1_lite.config import RTM1Config
from research.rtm1_lite.model import RTM1Lite
from research.rwkv7_reference.rwkv7_core import RWKV7TimeMix


@dataclass(frozen=True)
class Variant:
    name: str
    timemix_init: str
    rank_style: str


def byte_tokens(path: Path, *, from_tail: bool, target_bytes: int) -> torch.Tensor:
    parquet = pq.ParquetFile(path)
    groups = range(parquet.num_row_groups - 1, -1, -1) if from_tail else range(parquet.num_row_groups)
    parts: list[bytes] = []
    size = 0
    for group in groups:
        texts = parquet.read_row_group(group, columns=["text"]).column(0).to_pylist()
        if from_tail:
            texts.reverse()
        for text in texts:
            encoded = text.encode("utf-8", errors="replace")
            parts.append(encoded + b"\x00")
            size += len(encoded) + 1
            if size >= target_bytes:
                stream = b"".join(parts)
                return torch.tensor(list(stream[:target_bytes]), dtype=torch.long)
    raise RuntimeError(f"{path} did not provide {target_bytes} bytes")


def make_batches(tokens: torch.Tensor, count: int, batch: int, context: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, tokens.numel() - context - 1, (count, batch), generator=generator)
    offsets = torch.arange(context + 1)
    return [
        (
            tokens[row[:, None] + offsets][:, :-1],
            tokens[row[:, None] + offsets][:, 1:],
        )
        for row in starts
    ]


def restore_native_timemix_init(model: RTM1Lite) -> None:
    """Apply the initialization that was accidentally skipped by an indentation regression."""
    with torch.no_grad():
        for module in model.modules():
            if not isinstance(module, RWKV7TimeMix):
                continue
            channels = module.config.n_embd
            module.receptance.weight.uniform_(-0.5 / math.sqrt(channels), 0.5 / math.sqrt(channels))
            module.key.weight.uniform_(-0.05 / math.sqrt(channels), 0.05 / math.sqrt(channels))
            module.value.weight.uniform_(-0.5 / math.sqrt(channels), 0.5 / math.sqrt(channels))
            module.output.weight.zero_()


def logits_for(model: RTM1Lite, inputs: torch.Tensor) -> torch.Tensor:
    hidden = model.forward_hidden(inputs, loop_steps=2)
    return F.linear(hidden, model.lm_head.weight)


def evaluate(model: RTM1Lite, batches) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    logit_stds: list[float] = []
    target_probs: list[float] = []
    with torch.inference_mode():
        for inputs, targets in batches:
            logits = logits_for(model, inputs)
            losses.append(float(F.cross_entropy(logits.flatten(0, 1), targets.flatten())))
            logit_stds.append(float(logits.std()))
            target_probs.append(float(logits.softmax(-1).gather(-1, targets.unsqueeze(-1)).mean()))
    model.train()
    return {
        "loss": sum(losses) / len(losses),
        "logit_std": sum(logit_stds) / len(logit_stds),
        "target_probability": sum(target_probs) / len(target_probs),
    }


def branch_rms(model: RTM1Lite, inputs: torch.Tensor) -> dict[str, float]:
    records: dict[str, list[float]] = {"timemix": [], "channelmix": []}
    handles = []

    def hook(kind: str):
        def record(_module, _args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            records[kind].append(float(tensor.detach().float().square().mean().sqrt()))

        return record

    for module in model.modules():
        if isinstance(module, RWKV7TimeMix):
            handles.append(module.register_forward_hook(hook("timemix")))
        elif module.__class__.__name__ == "RWKV7ChannelMix":
            handles.append(module.register_forward_hook(hook("channelmix")))
    model.eval()
    with torch.inference_mode():
        model.forward_hidden(inputs, loop_steps=2)
    for handle in handles:
        handle.remove()
    model.train()
    return {
        f"{kind}_rms_mean": sum(values) / max(1, len(values))
        for kind, values in records.items()
    } | {
        f"{kind}_rms_max": max(values, default=0.0)
        for kind, values in records.items()
    }


def run_variant(variant: Variant, train_batches, valid_batches) -> dict:
    torch.manual_seed(1234)
    config = RTM1Config(
        vocab_size=257,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=32,
        backend="torch",
        lora_rank_style=variant.rank_style,
        value_residual_mode="native",
        attention_output_gate=True,
        attention_rope_fraction=0.0,
        loop_max=2,
        parcae_mean_recurrence=2,
        parcae_mean_backprop_depth=2,
        parcae_curriculum_steps=0,
        parcae_state_init="like-init",
        tie_embeddings=True,
        logit_rescale=True,
    )
    model = RTM1Lite(config)
    if variant.timemix_init == "fixed":
        restore_native_timemix_init(model)
    elif variant.timemix_init != "buggy":
        raise ValueError(variant.timemix_init)

    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=3e-3,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    checkpoints = {
        0: evaluate(model, valid_batches),
    }
    checkpoints[0].update(branch_rms(model, valid_batches[0][0]))
    started = time.perf_counter()
    for step, (inputs, targets) in enumerate(train_batches, 1):
        optimizer.zero_grad(set_to_none=True)
        logits = logits_for(model, inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step in {25, 100, 300}:
            checkpoints[step] = evaluate(model, valid_batches)
            checkpoints[step].update(branch_rms(model, valid_batches[0][0]))
    return {
        "name": variant.name,
        "timemix_init": variant.timemix_init,
        "rank_style": variant.rank_style,
        "parameters": sum(parameter.numel() for parameter in parameters),
        "checkpoints": checkpoints,
        "seconds": time.perf_counter() - started,
    }


def main() -> None:
    torch.set_num_threads(16)
    train_tokens = byte_tokens(
        Path("data/smollm_corpus_2b/train-00000.parquet"),
        from_tail=False,
        target_bytes=1_000_000,
    )
    valid_tokens = byte_tokens(
        Path("data/smollm_corpus_2b/train-00015.parquet"),
        from_tail=True,
        target_bytes=200_000,
    )
    train_batches = make_batches(train_tokens, 300, 8, 32, 20260728)
    valid_batches = make_batches(valid_tokens, 16, 8, 32, 20260729)
    variants = [
        Variant("buggy_init_rank8", "buggy", "simplified"),
        Variant("fixed_init_rank8", "fixed", "simplified"),
        Variant("buggy_init_official_rank", "buggy", "official"),
        Variant("fixed_init_official_rank", "fixed", "official"),
    ]
    result = {
        "metric": "validation byte-level cross entropy after 300 matched CPU AdamW steps",
        "model": {"dim": 64, "vocab": 257, "context": 32, "batch": 8, "loop_steps": 2},
        "variants": [
            run_variant(variant, train_batches, valid_batches)
            for variant in variants
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
