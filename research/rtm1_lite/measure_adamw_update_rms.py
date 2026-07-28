from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset

from pyrwkv_tokenizer import RWKVTokenizer

from research.rwkv7_reference.optimizers.matrix_groups import iter_atomic_matrix_specs, view_atomic_matrix
from research.rwkv7_reference.optimizers.muonsphere_kernels import matrix_sign

from .config import load_config
from .losses import CausalLMLoss
from .model import RTM1Lite
from .optim import build_optimizer, is_muon_matrix, optimizer_module


class TinyStoriesChunks(IterableDataset):
    """Stream TinyStories and emit fixed-length RWKV-tokenizer chunks."""

    def __init__(self, name: str, split: str, tokenizer_name: str, context_length: int) -> None:
        super().__init__()
        self.name = name
        self.split = split
        self.tokenizer_name = tokenizer_name
        self.context_length = context_length

    def __iter__(self):
        tokenizer = RWKVTokenizer(name=self.tokenizer_name)
        stream = load_dataset(self.name, split=self.split, streaming=True)
        buffer: list[int] = []
        for row in stream:
            buffer.extend(tokenizer.encode(row["text"]))
            while len(buffer) >= self.context_length + 1:
                chunk = buffer[: self.context_length + 1]
                del buffer[: self.context_length]
                yield torch.tensor(chunk[:-1], dtype=torch.long), torch.tensor(chunk[1:], dtype=torch.long)


def _parameter_lrs(optimizer: torch.optim.Optimizer) -> dict[int, float]:
    master_to_model = {
        id(master): model
        for model, master in zip(
            getattr(optimizer, "model_parameters", ()),
            getattr(optimizer, "master_parameters", ()),
            strict=True,
        )
    }
    return {
        id(master_to_model.get(id(parameter), parameter)): float(group["lr"])
        for group in optimizer.param_groups
        for parameter in group["params"]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure AdamW matrix update RMS on TinyStories")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if config.backend == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config requests CUDA, but CUDA is unavailable")
    device = torch.device("cuda" if config.backend == "cuda" else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # The measurement must use AdamW for every parameter, including matrices.
    adam_config = type(config)(**{**config.__dict__, "optimizer": "adamw"})
    model = RTM1Lite(adam_config).to(device=device, dtype=dtype)
    optimizer = build_optimizer(model, adam_config).adamw_optimizer
    loss_fn = CausalLMLoss(config.loss_backend, config.fused_loss_min_tokens)
    dataset = TinyStoriesChunks(config.dataset_name, config.dataset_split, config.tokenizer, config.ctx_len)
    loader = DataLoader(dataset, batch_size=config.batch_size, drop_last=True)
    iterator = iter(loader)
    parameter_lrs = _parameter_lrs(optimizer)
    matrix_params = [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad and is_muon_matrix(name, param)
    ]
    specs = iter_atomic_matrix_specs(
        matrix_params,
        radius_scale=config.muon_radius_scale,
        split_qkv=True,
        qkv_num_heads=config.n_embd // config.head_size,
        split_gate_up=False,
        exclude_names=(),
    )
    momentum = {spec.name: torch.zeros_like(view_atomic_matrix(spec), dtype=torch.float32) for spec in specs}
    adam_sq: dict[str, float] = defaultdict(float)
    adam_count: dict[str, int] = defaultdict(int)
    sphere_sq: dict[str, float] = defaultdict(float)
    sphere_count: dict[str, int] = defaultdict(int)
    cold_sq: dict[str, float] = defaultdict(float)
    cold_count: dict[str, int] = defaultdict(int)
    per_parameter_sq: dict[str, float] = defaultdict(float)
    per_parameter_count: dict[str, int] = defaultdict(int)

    model.train()
    for step in range(config.measurement_steps):
        inputs, targets = next(iterator)
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loop_plan = model.sample_loop_plan(step, inputs.shape[0])
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            hidden = model.forward_hidden(inputs, global_step=step, loop_steps=loop_plan)
            loss = loss_fn(hidden, model.lm_head.weight, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = {id(param): param.detach().float().clone() for _, param in matrix_params}

        for spec in specs:
            if spec.param.grad is None:
                continue
            grad = view_atomic_matrix(spec, spec.param.grad).float()
            momentum[spec.name].mul_(0.95).add_(grad, alpha=0.05)
            update_base = momentum[spec.name].mul(0.95).add(grad, alpha=0.05)
            update_base = update_base / torch.linalg.vector_norm(update_base).clamp_min(1e-7)
            phi = matrix_sign(
                update_base,
                method=config.muon_msign_method,
                eps=1e-7,
            ).float()
            module = optimizer_module(spec.name)
            sphere_unit = spec.radius * phi
            cold_unit = 0.2 * max(spec.shape) ** 0.5 * phi
            sphere_sq[module] += float(sphere_unit.square().sum())
            sphere_count[module] += sphere_unit.numel()
            cold_sq[module] += float(cold_unit.square().sum())
            cold_count[module] += cold_unit.numel()

        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        for name, param in matrix_params:
            delta = param.detach().float() - before[id(param)]
            module = optimizer_module(name)
            adam_sq[module] += float(delta.square().sum())
            adam_count[module] += delta.numel()
            lr = parameter_lrs[id(param)]
            per_parameter_sq[name] += float((delta / lr).square().sum())
            per_parameter_count[name] += delta.numel()
        if (step + 1) % config.log_every == 0 or step == 0:
            running = {
                module: (adam_sq[module] / adam_count[module]) ** 0.5
                for module in adam_sq
                if adam_count[module]
            }
            print(json.dumps({"step": step + 1, "loss": float(loss.detach()), "adamw_update_rms": running}))

    modules = sorted(set(adam_sq) & set(sphere_sq) & set(cold_sq))
    adam_rms = {module: (adam_sq[module] / adam_count[module]) ** 0.5 for module in modules}
    sphere_unit_rms = {module: (sphere_sq[module] / sphere_count[module]) ** 0.5 for module in modules}
    cold_unit_rms = {module: (cold_sq[module] / cold_count[module]) ** 0.5 for module in modules}
    sphere_lrs = {module: adam_rms[module] / sphere_unit_rms[module] for module in modules}
    cold_lrs = {module: adam_rms[module] / cold_unit_rms[module] for module in modules}
    per_parameter = {
        name: (per_parameter_sq[name] / per_parameter_count[name]) ** 0.5
        for name in per_parameter_sq
    }
    result = {
        "dataset": f"{config.dataset_name}:{config.dataset_split}",
        "steps": config.measurement_steps,
        "adamw_lr": config.adamw_lr,
        "model_signature": {
            "n_embd": config.n_embd,
            "base_ffn": config.base_ffn,
            "taper_front": config.taper_front,
            "taper_back": config.taper_back,
            "parcae_mean_recurrence": config.parcae_mean_recurrence,
            "parcae_mean_backprop_depth": config.parcae_mean_backprop_depth,
            "muon_radius_scale": config.muon_radius_scale,
        },
        "method": "module-wise actual AdamW delta RMS matched to measured Muon directions",
        "adamw_update_rms_by_module": adam_rms,
        "muonsphere_unit_lr_update_rms_by_module": sphere_unit_rms,
        "cold_muon_unit_lr_update_rms_by_module": cold_unit_rms,
        "recommended_muonsphere_lr_by_module": sphere_lrs,
        "recommended_cold_muon_lr_by_module": cold_lrs,
        "parameter_update_rms_over_lr": per_parameter,
    }
    output = Path(config.measurement_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps({k: result[k] for k in result if k != "parameter_update_rms_over_lr"}, ensure_ascii=False),
        flush=True,
    )
    # The installed datasets/pyarrow streaming stack aborts during interpreter
    # teardown after a successful stream. All artifacts are already flushed.
    os._exit(0)


if __name__ == "__main__":
    main()
