from __future__ import annotations

import json

import torch

from research.rwkv7_reference.optimizers import StagedMuonSphere


def make_optimizer(
    parameters: list[tuple[str, torch.nn.Parameter]],
    use_compile: bool,
) -> StagedMuonSphere:
    optimizer = StagedMuonSphere(
        parameters,
        lr=5e-4,
        cold_lr=5e-4,
        sphere_threshold=1e-8,
        transition_steps=1,
        radius_scale=2.0,
        power_steps=1,
        correction_power_steps=2,
        msign_method="polar_express",
        use_compile=use_compile,
        adamw_fallback=False,
        split_qkv=False,
        split_gate_up=False,
        exclude_names=(),
    )
    optimizer.initialize_spectral_()
    return optimizer


def main() -> None:
    torch.manual_seed(91)
    seeds = [
        torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 0.02,
        torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 0.02,
    ]
    gradients = [torch.randn_like(seed) for seed in seeds]
    eager_parameters = [
        (f"layers.{index}.weight", torch.nn.Parameter(seed.clone()))
        for index, seed in enumerate(seeds)
    ]
    compiled_parameters = [
        (f"layers.{index}.weight", torch.nn.Parameter(seed.clone()))
        for index, seed in enumerate(seeds)
    ]
    torch.manual_seed(777)
    eager = make_optimizer(eager_parameters, False)
    torch.manual_seed(777)
    compiled = make_optimizer(compiled_parameters, True)
    for (_, eager_parameter), (_, compiled_parameter), gradient in zip(
        eager_parameters,
        compiled_parameters,
        gradients,
    ):
        eager_parameter.grad = gradient.clone()
        compiled_parameter.grad = gradient.clone()
    eager.step()
    compiled.step()
    torch.cuda.synchronize()
    differences = [
        (compiled_parameter.detach() - eager_parameter.detach()).float()
        for (_, eager_parameter), (_, compiled_parameter) in zip(
            eager_parameters,
            compiled_parameters,
        )
    ]
    print(
        json.dumps(
            {
                "max_abs_parameter_difference": max(
                    float(difference.abs().max()) for difference in differences
                ),
                "relative_parameter_difference": float(
                    torch.linalg.vector_norm(torch.cat([item.flatten() for item in differences]))
                    / torch.linalg.vector_norm(
                        torch.cat(
                            [
                                parameter.detach().float().flatten()
                                for _, parameter in eager_parameters
                            ]
                        )
                    ).clamp_min(1e-12)
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
