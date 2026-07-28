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


@dataclass(frozen=True)
class Variant:
    name: str
    embedding_std: float
    scale_mode: str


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
    batches = []
    offsets = torch.arange(context + 1)
    for row in starts:
        values = tokens[row[:, None] + offsets]
        batches.append((values[:, :-1], values[:, 1:]))
    return batches


def logits_for(
    model: RTM1Lite,
    inputs: torch.Tensor,
    log_scale: torch.nn.Parameter | None,
) -> torch.Tensor:
    hidden = model.forward_hidden(inputs, loop_steps=2)
    if log_scale is not None:
        hidden = hidden * log_scale.exp()
    return F.linear(hidden, model.lm_head.weight)


def evaluate(model, batches, log_scale):
    model.eval()
    losses = []
    self_probs = []
    target_probs = []
    logit_stds = []
    with torch.inference_mode():
        for inputs, targets in batches:
            logits = logits_for(model, inputs, log_scale)
            losses.append(float(F.cross_entropy(logits.flatten(0, 1), targets.flatten())))
            probs = logits.softmax(-1)
            self_probs.append(float(probs.gather(-1, inputs.unsqueeze(-1)).mean()))
            target_probs.append(float(probs.gather(-1, targets.unsqueeze(-1)).mean()))
            logit_stds.append(float(logits.std()))
    model.train()
    return {
        "loss": sum(losses) / len(losses),
        "self_probability": sum(self_probs) / len(self_probs),
        "target_probability": sum(target_probs) / len(target_probs),
        "logit_std": sum(logit_stds) / len(logit_stds),
    }


def run_variant(variant, train_batches, valid_batches):
    torch.manual_seed(1234)
    dim = 64
    config = RTM1Config(
        vocab_size=257,
        n_embd=dim,
        head_size=64,
        base_ffn=128,
        ctx_len=32,
        backend="torch",
        attention_output_gate=True,
        attention_rope_fraction=0.0,
        loop_max=2,
        parcae_mean_recurrence=2,
        parcae_mean_backprop_depth=2,
        parcae_curriculum_steps=0,
        parcae_state_init="like-init",
        tie_embeddings=True,
        logit_rescale=variant.scale_mode == "fixed_inv_sqrt",
    )
    model = RTM1Lite(config)
    with torch.no_grad():
        model.emb.weight.normal_(0.0, variant.embedding_std)
    log_scale = None
    parameters = list(model.parameters())
    if variant.scale_mode == "learnable_inv_sqrt":
        log_scale = torch.nn.Parameter(torch.tensor(math.log(dim**-0.5)))
        parameters.append(log_scale)
    optimizer = torch.optim.AdamW(parameters, lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
    checkpoints = {0: evaluate(model, valid_batches, log_scale)}
    started = time.perf_counter()
    for step, (inputs, targets) in enumerate(train_batches, 1):
        optimizer.zero_grad()
        logits = logits_for(model, inputs, log_scale)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step in {25, 100, 300}:
            checkpoints[step] = evaluate(model, valid_batches, log_scale)
    return {
        "name": variant.name,
        "embedding_std_initial": variant.embedding_std,
        "scale_mode": variant.scale_mode,
        "final_scale": (
            float(log_scale.detach().exp())
            if log_scale is not None
            else (dim**-0.5 if config.logit_rescale else 1.0)
        ),
        "embedding_rms_final": float(model.emb.weight.detach().square().mean().sqrt()),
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
    inv_sqrt = 64**-0.5
    variants = [
        Variant("legacy_std1_no_scale", 1.0, "none"),
        Variant("legacy_std1_fixed_scale", 1.0, "fixed_inv_sqrt"),
        Variant("corrected_std_no_scale", inv_sqrt, "none"),
        Variant("corrected_std_fixed_scale", inv_sqrt, "fixed_inv_sqrt"),
        Variant("corrected_std_learnable_scale", inv_sqrt, "learnable_inv_sqrt"),
    ]
    result = {
        "metric": "validation byte-level cross entropy after 300 matched CPU steps",
        "model": {"dim": 64, "vocab": 257, "context": 32, "batch": 8},
        "variants": [
            run_variant(variant, train_batches, valid_batches)
            for variant in variants
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
