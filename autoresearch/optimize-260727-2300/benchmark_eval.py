from __future__ import annotations

import json
import time

import torch

from research.rtm1_lite.config import RTM1Config
from research.rtm1_lite.losses import CausalLMLoss
from research.rtm1_lite.model import RTM1Lite


def measure(
    model: RTM1Lite,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    backend: str,
    batches: int,
) -> dict[str, float | int | str]:
    loss_fn = CausalLMLoss(backend)
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.forward_hidden(inputs, loop_steps=4)
        loss_fn(hidden, model.lm_head.weight, targets)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(batches):
            hidden = model.forward_hidden(inputs, loop_steps=4)
            loss_fn(hidden, model.lm_head.weight, targets)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "backend": loss_fn.resolved_backend,
        "batches": batches,
        "seconds": elapsed,
        "seconds_per_batch": elapsed / batches,
    }


def main() -> None:
    config = RTM1Config(
        n_embd=512,
        base_ffn=1536,
        ctx_len=256,
        backend="cuda",
        attention_output_gate=False,
        batch_size=24,
    )
    model = RTM1Lite(config).to(device="cuda", dtype=torch.bfloat16)
    inputs = torch.randint(0, config.vocab_size, (24, 256), device="cuda")
    targets = torch.randint(0, config.vocab_size, (24, 256), device="cuda")
    results = [
        measure(model, inputs, targets, "torch", 50),
        measure(model, inputs, targets, "auto", 10),
    ]
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
