from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
from research.rtm1_lite.config import RTM1Config
from research.rtm1_lite.losses import CausalLMLoss
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import build_optimizer


def synchronize() -> None:
    torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", choices=("adamw", "muonsphere"), default="adamw")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--n-embd", type=int, default=512)
    parser.add_argument("--base-ffn", type=int, default=1536)
    parser.add_argument("--ctx-len", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--loss-backend",
        choices=("auto", "torch", "liger", "cce", "cce_compile"),
        default="torch",
    )
    parser.add_argument("--full-batch-loop", action="store_true")
    parser.add_argument("--disable-muon-compile", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config = RTM1Config(
        n_embd=args.n_embd,
        base_ffn=args.base_ffn,
        ctx_len=args.ctx_len,
        backend="cuda",
        attention_rope_fraction=0.0,
        attention_output_gate=False,
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        adamw_lr=5e-4,
        muon_lr=5e-4,
        cold_muon_lr=5e-4,
        parcae_mean_recurrence=4,
        parcae_mean_backprop_depth=2,
        parcae_curriculum_steps=0,
        parcae_per_sequence=True,
        parcae_active_subbatch=not args.full_batch_loop,
        attnres_enabled=False,
        progress_bar=False,
        loss_backend=args.loss_backend,
        muon_use_compile=not args.disable_muon_compile,
    )
    model = RTM1Lite(config).to(device="cuda", dtype=torch.bfloat16)
    optimizer = build_optimizer(model, config)
    loss_fn = CausalLMLoss(config.loss_backend)
    inputs = torch.randint(
        config.vocab_size,
        (config.batch_size, config.ctx_len),
        device="cuda",
    )
    targets = torch.randint(
        config.vocab_size,
        (config.batch_size, config.ctx_len),
        device="cuda",
    )

    timings: list[float] = []
    mean_depths: list[float] = []
    executed_depths: list[int] = []
    losses: list[float] = []
    torch.cuda.reset_peak_memory_stats()
    total_steps = args.warmup + args.steps
    wall_start = time.perf_counter()
    for step in range(total_steps):
        optimizer.zero_grad()
        plan = model.sample_loop_plan(step, config.batch_size)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = model.forward_hidden(inputs, loop_steps=plan)
            loss = loss_fn(hidden, model.lm_head.weight, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        end.record()
        synchronize()
        if step >= args.warmup:
            timings.append(start.elapsed_time(end) / 1000.0)
            mean_depths.append(float(plan.total_steps.float().mean()))
            executed_depths.append(
                int(plan.no_grad_steps.max()) + int(plan.with_grad_steps.max())
            )
            losses.append(float(loss.detach()))
    wall_seconds = time.perf_counter() - wall_start
    median_seconds = statistics.median(timings)
    result = {
        "optimizer": args.optimizer,
        "loss_backend": loss_fn.resolved_backend,
        "active_subbatch": config.parcae_active_subbatch,
        "muon_use_compile": config.muon_use_compile,
        "batch_size": config.batch_size,
        "ctx_len": config.ctx_len,
        "n_embd": config.n_embd,
        "steps": args.steps,
        "median_step_seconds": median_seconds,
        "mean_step_seconds": statistics.mean(timings),
        "tokens_per_second": config.batch_size * config.ctx_len / median_seconds,
        "mean_sampled_depth": statistics.mean(mean_depths),
        "mean_executed_full_batch_depth": statistics.mean(executed_depths),
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "final_loss": losses[-1],
        "wall_seconds_including_warmup": wall_seconds,
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
