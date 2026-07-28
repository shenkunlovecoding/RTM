from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from research.rtm1_lite.config import load_config
from research.rtm1_lite.model import RTM1Lite
from research.rtm1_lite.optim import FP32MasterAdamW, build_optimizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    config = replace(load_config(args.config), backend="torch")
    torch.manual_seed(config.seed)
    model = RTM1Lite(config).to(dtype=torch.bfloat16)
    optimizer = build_optimizer(model, config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    adam = optimizer.adamw_optimizer
    assert isinstance(adam, FP32MasterAdamW)
    adam_state_dtypes = {
        str(value.dtype)
        for state in adam.state.values()
        for key, value in state.items()
        if key in {"exp_avg", "exp_avg_sq"}
    }
    matrix_master_dtypes = {
        str(state["fp32_master_weight"].dtype)
        for state in optimizer.matrix_optimizer.state.values()
        if "fp32_master_weight" in state
    }
    matrix_momentum_dtypes = {
        str(value.dtype)
        for state in optimizer.matrix_optimizer.state.values()
        for key, value in state.items()
        if key.endswith(":momentum")
    }
    saved_adam_masters = checkpoint["optimizer"]["adamw"]["fp32_master_parameters"]
    assert len(saved_adam_masters) == len(adam.master_parameters)
    first_master_exact = torch.equal(
        saved_adam_masters[0].float(),
        adam.master_parameters[0].detach(),
    )
    last_master_exact = torch.equal(
        saved_adam_masters[-1].float(),
        adam.master_parameters[-1].detach(),
    )
    assert first_master_exact and last_master_exact
    assert adam_state_dtypes == {"torch.float32"}
    assert matrix_master_dtypes == {"torch.float32"}
    assert matrix_momentum_dtypes == {"torch.float32"}
    print(
        json.dumps(
            {
                "step": checkpoint["step"],
                "model_dtype": str(next(model.parameters()).dtype),
                "adam_master_parameters": len(adam.master_parameters),
                "adam_state_dtypes": sorted(adam_state_dtypes),
                "matrix_master_parameters": sum(
                    "fp32_master_weight" in state
                    for state in optimizer.matrix_optimizer.state.values()
                ),
                "matrix_master_dtypes": sorted(matrix_master_dtypes),
                "matrix_momentum_dtypes": sorted(matrix_momentum_dtypes),
                "first_master_exact": first_master_exact,
                "last_master_exact": last_master_exact,
            }
        )
    )


if __name__ == "__main__":
    main()
