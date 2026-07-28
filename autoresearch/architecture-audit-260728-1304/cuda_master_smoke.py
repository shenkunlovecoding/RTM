from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from research.rtm1_lite.config import RTM1Config
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import FP32MasterAdamW, build_optimizer


def main() -> None:
    torch.manual_seed(1234)
    torch.cuda.reset_peak_memory_stats()
    config = RTM1Config(
        vocab_size=257,
        n_embd=64,
        head_size=64,
        base_ffn=128,
        ctx_len=16,
        backend="cuda",
        cuda_chunk_len=16,
        loop_max=2,
        parcae_mean_recurrence=2,
        parcae_mean_backprop_depth=2,
        parcae_curriculum_steps=0,
        optimizer="muonsphere",
        optimizer_fp32_master=True,
        adamw_lr=5e-4,
        muon_lr=5e-4,
        cold_muon_lr=5e-4,
        muon_use_compile=False,
    )
    model = RTM1Lite(config).to(device="cuda", dtype=torch.bfloat16)
    optimizer = build_optimizer(model, config)
    losses = []
    for _ in range(3):
        inputs = torch.randint(0, config.vocab_size, (2, config.ctx_len), device="cuda")
        targets = torch.randint(0, config.vocab_size, (2, config.ctx_len), device="cuda")
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.forward_hidden(inputs, loop_steps=2)
            logits = F.linear(hidden, model.lm_head.weight)
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    adam = optimizer.adamw_optimizer
    assert isinstance(adam, FP32MasterAdamW)
    adam_dtypes = {
        str(value.dtype)
        for state in adam.state.values()
        for key, value in state.items()
        if key in {"exp_avg", "exp_avg_sq"}
    }
    matrix_dtypes = {
        str(value.dtype)
        for state in optimizer.matrix_optimizer.state.values()
        for key, value in state.items()
        if key == "fp32_master_weight" or key.endswith(":momentum")
    }
    assert adam_dtypes == {"torch.float32"}
    assert matrix_dtypes == {"torch.float32"}
    print(
        json.dumps(
            {
                "losses": losses,
                "adam_state_dtypes": sorted(adam_dtypes),
                "matrix_state_dtypes": sorted(matrix_dtypes),
                "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
            }
        )
    )


if __name__ == "__main__":
    main()
