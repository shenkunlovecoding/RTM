from __future__ import annotations

import json
import statistics
import time

import torch
from torch.utils.data import DataLoader

from research.rtm1_lite.config import load_config
from research.rtm1_lite.data import LocalParquetChunks
from research.rtm1_lite.losses import CausalLMLoss
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import build_optimizer


def main() -> None:
    config = load_config(
        "research/rtm1_lite/configs/rtm1_xl_corpus_1epoch_muonsphere.json"
    )
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    dataset = LocalParquetChunks(
        config.corpus_paths,
        config.tokenizer,
        config.ctx_len,
        split="train",
        validation_rows=config.corpus_validation_rows,
        eod_token=config.corpus_eod_token,
        seed=config.corpus_seed,
        corpus_token_counts=config.corpus_token_counts,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        drop_last=True,
        pin_memory=True,
    )
    iterator = iter(loader)
    model = RTM1Lite(config).to(device="cuda", dtype=torch.bfloat16)
    optimizer = build_optimizer(model, config)
    loss_fn = CausalLMLoss(config.loss_backend, config.fused_loss_min_tokens)
    warmup = 6
    measured_steps = 20
    gpu_times: list[float] = []
    wall_times: list[float] = []
    data_times: list[float] = []
    losses: list[float] = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(warmup + measured_steps):
        wall_start = time.perf_counter()
        data_start = wall_start
        inputs, targets = next(iterator)
        data_end = time.perf_counter()
        inputs = inputs.to("cuda", non_blocking=True)
        targets = targets.to("cuda", non_blocking=True)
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
        torch.cuda.synchronize()
        if step >= warmup:
            gpu_times.append(start.elapsed_time(end) / 1000)
            wall_times.append(time.perf_counter() - wall_start)
            data_times.append(data_end - data_start)
            losses.append(float(loss.detach()))
    tokens_per_step = config.batch_size * config.ctx_len
    print(
        json.dumps(
            {
                "batch_size": config.batch_size,
                "ctx_len": config.ctx_len,
                "loss_backend": loss_fn.resolved_backend,
                "optimizer": config.optimizer,
                "steps": measured_steps,
                "median_gpu_step_seconds": statistics.median(gpu_times),
                "median_end_to_end_step_seconds": statistics.median(wall_times),
                "median_data_seconds": statistics.median(data_times),
                "end_to_end_tokens_per_second": tokens_per_step
                / statistics.median(wall_times),
                "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
                "initial_measured_loss": losses[0],
                "final_measured_loss": losses[-1],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
