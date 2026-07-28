from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from research.rtm1_lite.config import load_config
from research.rtm1_lite.data import LocalParquetChunks
from research.rtm1_lite.losses import CausalLMLoss
from research.rtm1_lite.model import ParcaeDepthPlan, RTM1Lite
from research.rtm1_lite.optim import build_optimizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    torch.manual_seed(config.seed)
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")
    model = RTM1Lite(config).to(device=device, dtype=torch.bfloat16)
    optimizer = build_optimizer(model, config)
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
    iterator = iter(dataset)
    examples = [next(iterator) for _ in range(config.batch_size)]
    inputs = torch.stack([example[0] for example in examples]).to(device)
    targets = torch.stack([example[1] for example in examples]).to(device)
    loss_fn = CausalLMLoss(config.loss_backend, config.fused_loss_min_tokens)
    optimizer.zero_grad()
    torch.cuda.synchronize()
    started = time.perf_counter()
    plan = ParcaeDepthPlan(
        no_grad_steps=torch.full((config.batch_size,), 2, dtype=torch.long),
        with_grad_steps=torch.full((config.batch_size,), 2, dtype=torch.long),
    )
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
                "loss": float(loss.detach()),
                "seconds": time.perf_counter() - started,
                "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
                "free_cuda_memory_bytes": torch.cuda.mem_get_info()[0],
                "loss_backend": loss_fn.resolved_backend,
            }
        )
    )


if __name__ == "__main__":
    main()
