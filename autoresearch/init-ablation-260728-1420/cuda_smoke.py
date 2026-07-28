from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from research.rtm1_lite.config import load_config
from research.rtm1_lite.losses import CausalLMLoss
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import build_optimizer


@torch.no_grad()
def spectral_norm(weight: torch.Tensor, steps: int = 48) -> float:
    matrix = weight.detach().float()
    vector = torch.ones(matrix.shape[1], device=matrix.device)
    vector = torch.nn.functional.normalize(vector, dim=0)
    for _ in range(steps):
        left = torch.nn.functional.normalize(matrix @ vector, dim=0)
        vector = torch.nn.functional.normalize(matrix.T @ left, dim=0)
    return float(torch.abs(left @ (matrix @ vector)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)

    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.cuda.reset_peak_memory_stats()
    model = RTM1Lite(config).to(device="cuda", dtype=torch.bfloat16)
    key = model.prelude.blocks[0].att.key.weight
    key_before = spectral_norm(key)

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all()
    optimizer = build_optimizer(model, config)
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state_all(cuda_rng)
    key_after = spectral_norm(key)

    inputs = torch.randint(
        0,
        config.vocab_size,
        (config.batch_size, config.ctx_len),
        device="cuda",
    )
    targets = torch.randint(
        0,
        config.vocab_size,
        (config.batch_size, config.ctx_len),
        device="cuda",
    )
    loss_fn = CausalLMLoss(config.loss_backend, config.fused_loss_min_tokens)
    plan = model.sample_loop_plan(300, config.batch_size)
    started = time.perf_counter()
    optimizer.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.forward_hidden(inputs, loop_steps=plan)
        loss = loss_fn(hidden, model.lm_head.weight, targets)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    torch.cuda.synchronize()

    print(
        json.dumps(
            {
                "config": str(args.config),
                "loss": float(loss.detach()),
                "loop_steps": plan.total_steps.tolist(),
                "key_sigma_before_optimizer": key_before,
                "key_sigma_after_optimizer_build": key_after,
                "elapsed_seconds": time.perf_counter() - started,
                "peak_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
