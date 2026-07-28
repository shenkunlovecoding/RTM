from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from research.rtm1_lite.config import RTM1Config
from research.rtm1_lite.model import RTM1Lite


OUTPUT_PATH = Path(__file__).with_name("cpu_scale_schedule.json")
TSV_PATH = Path(__file__).with_name("cpu_scale_schedule-results.tsv")
SEEDS = (1234, 2345, 3456)
CHECKPOINTS = (0, 25, 100, 300)


@dataclass(frozen=True)
class Variant:
    name: str
    embedding_std: float
    mode: str
    anneal_steps: int = 0
    scale_lr_multiplier: float = 1.0


def byte_tokens(path: Path, *, from_tail: bool, target_bytes: int) -> torch.Tensor:
    parquet = pq.ParquetFile(path)
    groups = (
        range(parquet.num_row_groups - 1, -1, -1)
        if from_tail
        else range(parquet.num_row_groups)
    )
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
                return torch.tensor(
                    list(b"".join(parts)[:target_bytes]), dtype=torch.long
                )
    raise RuntimeError(f"{path} did not provide {target_bytes} bytes")


def make_batches(tokens: torch.Tensor, count: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, tokens.numel() - 33, (count, 8), generator=generator)
    offsets = torch.arange(33)
    return [
        (
            tokens[row[:, None] + offsets][:, :-1],
            tokens[row[:, None] + offsets][:, 1:],
        )
        for row in starts
    ]


def scheduled_scale(variant: Variant, step: int, dim: int) -> float:
    initial = dim**-0.5
    if variant.mode == "fixed":
        return initial
    if variant.mode == "none":
        return 1.0
    if variant.mode == "anneal":
        progress = min(1.0, step / variant.anneal_steps)
        return math.exp((1.0 - progress) * math.log(initial))
    raise ValueError(f"scheduled scale requested for {variant.mode}")


def evaluate(model, batches, variant, step, log_scale):
    model.eval()
    scale = (
        float(log_scale.detach().exp())
        if log_scale is not None
        else scheduled_scale(variant, step, model.config.n_embd)
    )
    losses = []
    self_probs = []
    logit_stds = []
    with torch.inference_mode():
        for inputs, targets in batches:
            hidden = model.forward_hidden(inputs, loop_steps=2)
            logits = F.linear(hidden * scale, model.lm_head.weight)
            losses.append(
                float(F.cross_entropy(logits.flatten(0, 1), targets.flatten()))
            )
            probs = logits.softmax(-1)
            self_probs.append(
                float(probs.gather(-1, inputs.unsqueeze(-1)).mean())
            )
            logit_stds.append(float(logits.std()))
    model.train()
    return {
        "loss": statistics.mean(losses),
        "self_probability": statistics.mean(self_probs),
        "logit_std": statistics.mean(logit_stds),
        "scale": scale,
        "embedding_rms": float(model.emb.weight.detach().square().mean().sqrt()),
    }


def run_variant(variant, seed, train_batches, valid_batches):
    torch.manual_seed(seed)
    dim = 64
    config = RTM1Config(
        vocab_size=257,
        n_embd=dim,
        head_size=64,
        base_ffn=128,
        ctx_len=32,
        backend="torch",
        attention_output_gate=True,
        loop_max=2,
        parcae_mean_recurrence=2,
        parcae_mean_backprop_depth=2,
        parcae_curriculum_steps=0,
        tie_embeddings=True,
        logit_rescale=False,
    )
    model = RTM1Lite(config)
    with torch.no_grad():
        model.emb.weight.normal_(0.0, variant.embedding_std)
    log_scale = None
    model_group = {"params": list(model.parameters()), "lr": 3e-3}
    groups = [model_group]
    if variant.mode == "learnable":
        log_scale = torch.nn.Parameter(torch.tensor(math.log(dim**-0.5)))
        groups.append(
            {
                "params": [log_scale],
                "lr": 3e-3 * variant.scale_lr_multiplier,
                "weight_decay": 0.0,
            }
        )
    optimizer = torch.optim.AdamW(
        groups, lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01
    )
    checkpoints = {0: evaluate(model, valid_batches, variant, 0, log_scale)}
    started = time.perf_counter()
    for step, (inputs, targets) in enumerate(train_batches, 1):
        optimizer.zero_grad()
        hidden = model.forward_hidden(inputs, loop_steps=2)
        scale = (
            log_scale.exp()
            if log_scale is not None
            else scheduled_scale(variant, step, dim)
        )
        logits = F.linear(hidden * scale, model.lm_head.weight)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [*model.parameters(), *([] if log_scale is None else [log_scale])],
            1.0,
        )
        optimizer.step()
        if step in CHECKPOINTS:
            checkpoints[step] = evaluate(
                model, valid_batches, variant, step, log_scale
            )
    return {
        "variant": variant.name,
        "seed": seed,
        "checkpoints": checkpoints,
        "seconds": time.perf_counter() - started,
    }


def summarize(runs, variants):
    rows = []
    for variant in variants:
        selected = [run for run in runs if run["variant"] == variant.name]
        row = {"variant": variant.name}
        for step in CHECKPOINTS:
            values = [run["checkpoints"][step]["loss"] for run in selected]
            row[f"step{step}_mean"] = statistics.mean(values)
            row[f"step{step}_std"] = statistics.stdev(values)
        row["final_scale_mean"] = statistics.mean(
            run["checkpoints"][300]["scale"] for run in selected
        )
        row["final_embedding_rms_mean"] = statistics.mean(
            run["checkpoints"][300]["embedding_rms"] for run in selected
        )
        rows.append(row)
    return sorted(rows, key=lambda row: row["step300_mean"])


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
    train_batches = make_batches(train_tokens, 300, 20260728)
    valid_batches = make_batches(valid_tokens, 16, 20260729)
    inv_sqrt = 64**-0.5
    variants = (
        Variant("fixed_inv_sqrt", inv_sqrt, "fixed"),
        Variant("no_scale", inv_sqrt, "none"),
        Variant("anneal_log_25", inv_sqrt, "anneal", anneal_steps=25),
        Variant("anneal_log_100", inv_sqrt, "anneal", anneal_steps=100),
        Variant("anneal_log_300", inv_sqrt, "anneal", anneal_steps=300),
        Variant("t5_std1_fixed_inv_sqrt", 1.0, "fixed"),
    )
    runs = []
    for variant in variants:
        for seed in SEEDS:
            run = run_variant(
                variant,
                seed,
                train_batches,
                valid_batches[:8],
            )
            runs.append(run)
            OUTPUT_PATH.write_text(
                json.dumps(
                    {
                        "status": "partial",
                        "completed_runs": len(runs),
                        "expected_runs": len(variants) * len(SEEDS),
                        "runs": runs,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(
                json.dumps(
                    {
                        "variant": variant.name,
                        "seed": seed,
                        "step300_loss": run["checkpoints"][300]["loss"],
                        "completed_runs": len(runs),
                    }
                ),
                flush=True,
            )
    summary = summarize(runs, variants)
    result = {
        "metric": "three-seed validation byte CE after 300 matched CPU steps",
        "seeds": SEEDS,
        "model": {"dim": 64, "vocab": 257, "context": 32, "batch": 8},
        "summary": summary,
        "runs": runs,
    }
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    header = (
        "variant\tstep0_mean\tstep25_mean\tstep100_mean\tstep300_mean"
        "\tstep300_std\tfinal_scale\tfinal_embedding_rms\n"
    )
    rows = [
        "\t".join(
            [
                row["variant"],
                f"{row['step0_mean']:.6f}",
                f"{row['step25_mean']:.6f}",
                f"{row['step100_mean']:.6f}",
                f"{row['step300_mean']:.6f}",
                f"{row['step300_std']:.6f}",
                f"{row['final_scale_mean']:.6f}",
                f"{row['final_embedding_rms_mean']:.6f}",
            ]
        )
        for row in summary
    ]
    TSV_PATH.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
