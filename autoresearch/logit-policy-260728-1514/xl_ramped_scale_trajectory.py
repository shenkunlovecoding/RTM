from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from research.rtm1_lite.config import load_config
from research.rtm1_lite.data import LocalParquetChunks
from research.rtm1_lite.losses import CausalLMLoss
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import build_optimizer
from research.rtm1_lite.train import _learning_rate_scale, _set_learning_rate


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "research/rtm1_lite/configs/rtm1_xl_corpus_1epoch_muonsphere_fp32_master.json"
RUN_MODE = os.environ.get("RTM_LOGIT_RUN_MODE", "ramped_output")
INPUT_MULTIPLIER = float(os.environ.get("RTM_INPUT_MULTIPLIER", "1.0"))
OUTPUT_PATH = Path(__file__).with_name(f"xl_{RUN_MODE}_trajectory.json")
CHECKPOINTS = (0, 25, 50, 100, 200, 300)
MULTIPLIERS = (
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
    12.0,
    16.0,
    24.0,
    27.712812921102035,
    32.0,
)


def training_multiplier(step: int) -> float:
    """Protect tied initialization, then remove most early under-scaling."""
    if RUN_MODE == "fixed_output":
        return 1.0
    if RUN_MODE != "ramped_output":
        raise ValueError(f"unknown RTM_LOGIT_RUN_MODE: {RUN_MODE}")
    if step < 25:
        return 1.0 + step / 25.0
    if step < 50:
        return 2.0 + 6.0 * (step - 25) / 25.0
    return 8.0


def make_dataset(config, split: str):
    return LocalParquetChunks(
        corpus_paths=config.corpus_paths,
        tokenizer_name=config.tokenizer,
        context_length=config.ctx_len,
        split=split,
        validation_rows=config.corpus_validation_rows,
        eod_token=config.corpus_eod_token,
        seed=config.corpus_seed,
        corpus_token_counts=config.corpus_token_counts,
    )


def cache_batches(loader, count: int):
    batches = []
    for inputs, targets in loader:
        batches.append((inputs.pin_memory(), targets.pin_memory()))
        if len(batches) == count:
            return batches
    raise RuntimeError(f"loader produced fewer than {count} batches")


def temperature_scan(model, config, eval_batches, loss_fn, step: int) -> dict:
    model.eval()
    base_scale = config.n_embd**-0.5
    totals = {multiplier: 0.0 for multiplier in MULTIPLIERS}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode():
        torch.manual_seed(config.seed + 1_000_003)
        torch.cuda.manual_seed_all(config.seed + 1_000_003)
        for inputs, targets in eval_batches:
            inputs = inputs.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw_hidden = model.forward_hidden(inputs, loop_steps=config.loop_max)
                for multiplier in MULTIPLIERS:
                    totals[multiplier] += float(
                        loss_fn(
                            raw_hidden * (base_scale * multiplier),
                            model.lm_head.weight,
                            targets,
                        )
                    )
    model.train()
    losses = {
        str(multiplier): totals[multiplier] / len(eval_batches)
        for multiplier in MULTIPLIERS
    }
    best = min(MULTIPLIERS, key=lambda multiplier: losses[str(multiplier)])
    return {
        "step": step,
        "training_multiplier": training_multiplier(step),
        "losses": losses,
        "best_multiplier": best,
        "best_absolute_scale": base_scale * best,
        "embedding_rms": float(model.emb.weight.detach().float().square().mean().sqrt()),
    }


def main() -> None:
    config = load_config(CONFIG_PATH)
    config.logit_rescale = False
    config.auto_resume = False
    config.save_final_checkpoint = False
    config.wsm_enabled = False
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    train_loader = DataLoader(
        make_dataset(config, "train"),
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=True,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        make_dataset(config, "validation"),
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=True,
        pin_memory=True,
    )
    train_batches = cache_batches(train_loader, 300)
    eval_batches = cache_batches(eval_loader, 10)

    model = RTM1Lite(config).to(device="cuda", dtype=torch.bfloat16)
    if INPUT_MULTIPLIER != 1.0:
        # Scale only the lookup activation. The tied LM head continues to use
        # the unscaled shared weight matrix.
        model.emb.register_forward_hook(
            lambda _module, _inputs, output: output * INPUT_MULTIPLIER
        )
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all()
    optimizer = build_optimizer(model, config)
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state_all(cuda_rng)
    torch.manual_seed(424242)
    torch.cuda.manual_seed_all(424242)
    loss_fn = CausalLMLoss("cce_compile", config.fused_loss_min_tokens)
    base_scale = config.n_embd**-0.5
    result = {
        "config": str(CONFIG_PATH.relative_to(ROOT)),
        "base_scale": base_scale,
        "run_mode": RUN_MODE,
        "input_multiplier": INPUT_MULTIPLIER,
        "multipliers": MULTIPLIERS,
        "schedule": (
            "fixed output multiplier 1"
            if RUN_MODE == "fixed_output"
            else "1->2 over steps 0:25; 2->8 over steps 25:50; hold 8"
        ),
        "trajectory": [],
    }

    def record(step: int) -> None:
        scan = temperature_scan(model, config, eval_batches, loss_fn, step)
        result["trajectory"].append(scan)
        OUTPUT_PATH.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(scan), flush=True)

    record(0)
    model.train()
    for step, (inputs, targets) in enumerate(train_batches):
        inputs = inputs.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        optimizer.zero_grad()
        loop_plan = model.sample_loop_plan(step, inputs.shape[0])
        lr_scale = _learning_rate_scale(step, config)
        _set_learning_rate(optimizer, config, lr_scale)
        multiplier = training_multiplier(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw_hidden = model.forward_hidden(inputs, loop_steps=loop_plan)
            loss = loss_fn(
                raw_hidden * (base_scale * multiplier),
                model.lm_head.weight,
                targets,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        completed = step + 1
        if completed % 25 == 0:
            print(
                json.dumps(
                    {
                        "train_step": completed,
                        "train_loss": float(loss.detach()),
                        "training_multiplier": multiplier,
                        "loop_mean": float(loop_plan.total_steps.float().mean()),
                        "lr_scale": lr_scale,
                    }
                ),
                flush=True,
            )
        if completed in CHECKPOINTS:
            record(completed)


if __name__ == "__main__":
    main()
