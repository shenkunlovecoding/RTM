from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from research.rtm1_lite.config import load_config
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import build_optimizer


def category(name: str) -> str:
    if name == "emb.weight":
        return "embedding"
    if name.startswith("loop_body.injection.") or name.startswith("loop_body.output_projection."):
        return "parcae_controls"
    if "norm" in name or any(part in name for part in (".ln0.", ".ln1.", ".ln2.", ".ln_x.")):
        return "normalization"
    if ".att." in name:
        return "rwkv_time_controls"
    return "other_adam"


def candidate_after_adamw(
    parameter: torch.Tensor,
    state: dict,
    *,
    lr: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    step = int(state["step"])
    bias_correction1 = 1.0 - beta1**step
    bias_correction2 = 1.0 - beta2**step
    moment = state["exp_avg"].float() / bias_correction1
    variance = state["exp_avg_sq"].float() / bias_correction2
    current = parameter.float()
    candidate = current * (1.0 - lr * weight_decay)
    candidate = candidate - lr * moment / (variance.sqrt() + eps)
    return candidate, candidate - current


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    torch.manual_seed(config.seed)
    model = RTM1Lite(config).to(device="cpu", dtype=torch.bfloat16)
    optimizer = build_optimizer(model, config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    names_by_id = {id(parameter): name for name, parameter in model.named_parameters()}
    records: dict[str, dict] = {}
    aggregates: dict[str, dict[str, list[torch.Tensor]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for group in optimizer.adamw_optimizer.param_groups:
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        current_lr = float(group["lr"])
        peak_lr = config.adamw_lr * float(group.get("lr_scale", 1.0))
        weight_decay = float(group["weight_decay"])
        for parameter in group["params"]:
            state = optimizer.adamw_optimizer.state[parameter]
            if "exp_avg" not in state:
                continue
            name = names_by_id[id(parameter)]
            item = {
                "category": category(name),
                "numel": parameter.numel(),
                "parameter_rms": float(parameter.float().square().mean().sqrt()),
                "current_lr": current_lr,
                "peak_lr": peak_lr,
                "weight_decay": weight_decay,
                "state_dtype": str(state["exp_avg"].dtype),
            }
            for label, lr in (("current", current_lr), ("peak", peak_lr)):
                candidate, update = candidate_after_adamw(
                    parameter,
                    state,
                    lr=lr,
                    weight_decay=weight_decay,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                )
                rounded = candidate.to(torch.bfloat16)
                changed = rounded != parameter
                item[f"{label}_update_rms"] = float(update.square().mean().sqrt())
                item[f"{label}_noop_fraction"] = float((~changed).float().mean())
                item[f"{label}_effective_update_rms"] = float(
                    (rounded.float() - parameter.float()).square().mean().sqrt()
                )
                group_values = aggregates[item["category"]]
                group_values[f"{label}_changed"].append(changed.reshape(-1))
                group_values[f"{label}_update"].append(update.reshape(-1))
                group_values[f"{label}_effective"].append(
                    (rounded.float() - parameter.float()).reshape(-1)
                )
            records[name] = item

    aggregate_result = {}
    for group, values in aggregates.items():
        aggregate_result[group] = {}
        for label in ("current", "peak"):
            changed = torch.cat(values[f"{label}_changed"])
            update = torch.cat(values[f"{label}_update"])
            effective = torch.cat(values[f"{label}_effective"])
            aggregate_result[group][f"{label}_noop_fraction"] = float((~changed).float().mean())
            aggregate_result[group][f"{label}_update_rms"] = float(update.square().mean().sqrt())
            aggregate_result[group][f"{label}_effective_update_rms"] = float(
                effective.square().mean().sqrt()
            )
        aggregate_result[group]["numel"] = sum(
            records[name]["numel"]
            for name in records
            if records[name]["category"] == group
        )

    print(
        json.dumps(
            {
                "checkpoint_step": checkpoint["step"],
                "aggregates": aggregate_result,
                "per_parameter": records,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
