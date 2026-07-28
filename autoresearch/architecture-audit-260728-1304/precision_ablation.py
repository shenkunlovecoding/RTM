from __future__ import annotations

import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from research.rtm1_lite.config import RTM1Config
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import FP32MasterAdamW, build_optimizer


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
                return torch.tensor(list(b"".join(parts)[:target_bytes]), dtype=torch.long)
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


def logits_for(model: RTM1Lite, inputs: torch.Tensor) -> torch.Tensor:
    hidden = model.forward_hidden(inputs, loop_steps=2)
    return F.linear(hidden, model.lm_head.weight).float()


def evaluate(model: RTM1Lite, batches) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for inputs, targets in batches:
            logits = logits_for(model, inputs)
            losses.append(float(F.cross_entropy(logits.flatten(0, 1), targets.flatten())))
    model.train()
    return sum(losses) / len(losses)


def run_variant(
    use_fp32_master: bool,
    train_batches,
    valid_batches,
    *,
    rank_style: str = "simplified",
    rope_fraction: float = 0.0,
    variant_name: str | None = None,
) -> dict:
    torch.manual_seed(1234)
    config = RTM1Config(
        vocab_size=257,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="torch",
        lora_rank_style=rank_style,
        value_residual_mode="native",
        attention_output_gate=True,
        attention_rope_fraction=rope_fraction,
        loop_max=2,
        parcae_mean_recurrence=2,
        parcae_mean_backprop_depth=2,
        parcae_curriculum_steps=0,
        parcae_state_init="like-init",
        tie_embeddings=True,
        logit_rescale=True,
        optimizer="muonsphere",
        optimizer_fp32_master=use_fp32_master,
        adamw_lr=5e-4,
        muon_lr=5e-4,
        cold_muon_lr=5e-4,
        weight_decay=0.1,
        muon_use_compile=False,
        muon_msign_method="polar_express",
        muon_correction_power_steps=2,
    )
    model = RTM1Lite(config).to(dtype=torch.bfloat16)
    optimizer = build_optimizer(model, config)
    checkpoints = {0: evaluate(model, valid_batches)}
    started = time.perf_counter()
    for step, (inputs, targets) in enumerate(train_batches, 1):
        optimizer.zero_grad()
        logits = logits_for(model, inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in {100, 300, 600}:
            checkpoints[step] = evaluate(model, valid_batches)
    adam = optimizer.adamw_optimizer
    adam_state_dtypes = sorted(
        {
            str(value.dtype)
            for state in adam.state.values()
            for key, value in state.items()
            if key in {"exp_avg", "exp_avg_sq"}
        }
    )
    matrix_state_dtypes = sorted(
        {
            str(value.dtype)
            for state in optimizer.matrix_optimizer.state.values()
            for key, value in state.items()
            if key == "fp32_master_weight" or key.endswith(":momentum")
        }
    )
    return {
        "name": variant_name or ("fp32_master" if use_fp32_master else "direct_bf16"),
        "rank_style": rank_style,
        "rope_fraction": rope_fraction,
        "checkpoints": checkpoints,
        "adam_class": type(adam).__name__,
        "adam_state_dtypes": adam_state_dtypes,
        "matrix_state_dtypes": matrix_state_dtypes,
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
    train_batches = make_batches(train_tokens, 600, 4, 16, 20260728)
    valid_batches = make_batches(valid_tokens, 12, 4, 16, 20260729)
    print(
        json.dumps(
            {
                "metric": "validation byte-level CE under matched direct-BF16 versus FP32-master MuonSphere",
                "variants": [
                    run_variant(False, train_batches, valid_batches),
                    run_variant(True, train_batches, valid_batches),
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
