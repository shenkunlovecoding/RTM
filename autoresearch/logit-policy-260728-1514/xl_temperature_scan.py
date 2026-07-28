from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from research.rtm1_lite.config import load_config
from research.rtm1_lite.data import LocalParquetChunks
from research.rtm1_lite.losses import CausalLMLoss
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import build_optimizer


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "research/rtm1_lite/configs/rtm1_xl_corpus_1epoch_muonsphere_fp32_master.json"
CHECKPOINT_PATH = ROOT / "out/rtm1_xl_corpus_1epoch_muonsphere_fp32_master/step_00005000.pt"
OUTPUT_PATH = Path(__file__).with_name("xl_temperature_scan.json")
MULTIPLIERS = (
    0.25,
    0.5,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
    1.05,
    1.1,
    1.15,
    1.2,
    1.25,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
    12.0,
    16.0,
    24.0,
    math.sqrt(768.0),
)


def validation_batches(config, count: int = 10):
    dataset = LocalParquetChunks(
        corpus_paths=config.corpus_paths,
        tokenizer_name=config.tokenizer,
        context_length=config.ctx_len,
        split="validation",
        validation_rows=config.corpus_validation_rows,
        eod_token=config.corpus_eod_token,
        seed=config.corpus_seed,
        corpus_token_counts=config.corpus_token_counts,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=True,
        pin_memory=True,
    )
    batches = []
    for inputs, targets in loader:
        batches.append((inputs.pin_memory(), targets.pin_memory()))
        if len(batches) == count:
            return batches
    raise RuntimeError("validation dataset produced too few batches")


def scan(model, config, batches, label: str) -> dict:
    model.eval()
    loss_fn = CausalLMLoss("cce_compile", config.fused_loss_min_tokens)
    totals = {multiplier: 0.0 for multiplier in MULTIPLIERS}
    sample_hidden = None
    sample_inputs = None
    sample_targets = None
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode():
        torch.manual_seed(config.seed + 1_000_003)
        torch.cuda.manual_seed_all(config.seed + 1_000_003)
        for batch_index, (inputs, targets) in enumerate(batches):
            inputs = inputs.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # The configured forward already includes the base 1/sqrt(d).
                hidden = model.forward_hidden(inputs, loop_steps=config.loop_max)
                for multiplier in MULTIPLIERS:
                    totals[multiplier] += float(
                        loss_fn(hidden * multiplier, model.lm_head.weight, targets)
                    )
            if batch_index == 0:
                sample_hidden = hidden[0, :64].float()
                sample_inputs = inputs[0, :64]
                sample_targets = targets[0, :64]

    assert sample_hidden is not None
    diagnostics = {}
    with torch.inference_mode():
        base_logits = F.linear(sample_hidden, model.lm_head.weight.float())
        for multiplier in MULTIPLIERS:
            logits = base_logits * multiplier
            probs = logits.softmax(-1)
            diagnostics[str(multiplier)] = {
                "sample_logit_std": float(logits.std()),
                "sample_self_probability": float(
                    probs.gather(-1, sample_inputs[:, None]).mean()
                ),
                "sample_target_probability": float(
                    probs.gather(-1, sample_targets[:, None]).mean()
                ),
                "sample_max_probability": float(probs.max(-1).values.mean()),
            }
    losses = {
        str(multiplier): totals[multiplier] / len(batches)
        for multiplier in MULTIPLIERS
    }
    best = min(MULTIPLIERS, key=lambda multiplier: losses[str(multiplier)])
    return {
        "label": label,
        "base_absolute_scale": config.n_embd**-0.5,
        "losses": losses,
        "best_multiplier": best,
        "best_absolute_scale": best * config.n_embd**-0.5,
        "diagnostics": diagnostics,
    }


def main() -> None:
    config = load_config(CONFIG_PATH)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    model = RTM1Lite(config).to(device="cuda", dtype=torch.bfloat16)
    # Match the formal recipe's optimizer-construction projection at step 0.
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all()
    optimizer = build_optimizer(model, config)
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state_all(cuda_rng)
    del optimizer
    batches = validation_batches(config)

    result = {
        "config": str(CONFIG_PATH.relative_to(ROOT)),
        "checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT)),
        "eval_batches": len(batches),
        "multipliers": MULTIPLIERS,
        "stages": [scan(model, config, batches, "formal_initialization")],
    }

    state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(state["model"])
    del state
    result["stages"].append(scan(model, config, batches, "step_5000"))
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
