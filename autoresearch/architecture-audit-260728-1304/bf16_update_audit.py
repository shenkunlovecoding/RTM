from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from research.rtm1_lite.config import load_config
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import build_optimizer, is_muon_matrix


def category(name: str) -> str:
    if name == "emb.weight":
        return "embedding"
    if name.startswith("loop_body.injection.") or name.startswith("loop_body.output_projection."):
        return "parcae_controls"
    if "norm" in name or any(part in name for part in (".ln0.", ".ln1.", ".ln2.", ".ln_x.")):
        return "normalization"
    if ".att." in name:
        return "rwkv_time_controls"
    if name.startswith("attnres."):
        return "attnres"
    return "other_adam"


def tensor_metrics(initial: torch.Tensor, current: torch.Tensor) -> dict[str, float | int]:
    initial_fp32 = initial.float()
    current_fp32 = current.float()
    delta = current_fp32 - initial_fp32
    return {
        "numel": initial.numel(),
        "exact_equal_fraction": float((initial == current).float().mean()),
        "initial_rms": float(initial_fp32.square().mean().sqrt()),
        "current_rms": float(current_fp32.square().mean().sqrt()),
        "delta_rms": float(delta.square().mean().sqrt()),
        "delta_abs_mean": float(delta.abs().mean()),
        "changed_fraction": float((delta != 0).float().mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--include-matrix", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    torch.manual_seed(config.seed)
    initial_model = RTM1Lite(config).to(device="cpu", dtype=torch.bfloat16)
    if args.include_matrix:
        # Training constructs the optimizer after casting the model to BF16;
        # reproduce MuonSphere's initial spectral projection before comparing.
        build_optimizer(initial_model, config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    current_state = checkpoint["model"]

    per_parameter: dict[str, dict] = {}
    aggregate_values: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)
    for name, parameter in initial_model.named_parameters():
        matrix_parameter = is_muon_matrix(name, parameter)
        if matrix_parameter and not args.include_matrix:
            continue
        initial = parameter.detach().cpu()
        current = current_state[name].detach().cpu()
        metrics = tensor_metrics(initial, current)
        metrics["category"] = f"matrix_{name.split('.', 1)[0]}" if matrix_parameter else category(name)
        metrics["shape"] = list(initial.shape)
        per_parameter[name] = metrics
        aggregate_values[metrics["category"]].append((initial.reshape(-1), current.reshape(-1)))

    aggregates = {}
    for group, tensors in aggregate_values.items():
        initial = torch.cat([pair[0] for pair in tensors])
        current = torch.cat([pair[1] for pair in tensors])
        aggregates[group] = tensor_metrics(initial, current)
        aggregates[group]["parameters"] = len(tensors)

    adam_state = checkpoint["optimizer"]["adamw"]["state"]
    state_dtypes: dict[str, int] = defaultdict(int)
    for state in adam_state.values():
        if "exp_avg" in state:
            key = f"{state['exp_avg'].dtype}/{state['exp_avg_sq'].dtype}"
            state_dtypes[key] += 1

    result = {
        "checkpoint_step": checkpoint["step"],
        "parameter_dtype": str(next(iter(current_state.values())).dtype),
        "adam_state_dtypes": dict(state_dtypes),
        "aggregates": aggregates,
        "per_parameter": per_parameter,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
