from __future__ import annotations

import json

import torch

from research.rtm1_lite.losses import CausalLMLoss


def run(
    backend: str,
    hidden_seed: torch.Tensor,
    weight_seed: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden = hidden_seed.detach().clone().requires_grad_(True)
    weight = weight_seed.detach().clone().requires_grad_(True)
    loss = CausalLMLoss(backend)(hidden, weight, targets)
    loss.backward()
    return (
        loss.detach().float(),
        hidden.grad.detach().float(),
        weight.grad.detach().float(),
    )


def metrics(
    reference: tuple[torch.Tensor, ...],
    candidate: tuple[torch.Tensor, ...],
) -> dict[str, float]:
    names = ("loss", "hidden_grad", "weight_grad")
    result: dict[str, float] = {}
    for name, expected, actual in zip(names, reference, candidate):
        difference = actual - expected
        result[f"{name}_max_abs"] = float(difference.abs().max())
        result[f"{name}_relative_l2"] = float(
            torch.linalg.vector_norm(difference)
            / torch.linalg.vector_norm(expected).clamp_min(1e-12)
        )
        if expected.numel() > 1:
            result[f"{name}_cosine"] = float(
                torch.nn.functional.cosine_similarity(
                    expected.flatten(),
                    actual.flatten(),
                    dim=0,
                )
            )
    return result


def main() -> None:
    torch.manual_seed(123)
    hidden = torch.randn(4, 128, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(4096, 128, device="cuda", dtype=torch.bfloat16) * 0.02
    targets = torch.randint(0, 4096, (4, 128), device="cuda")
    reference = run("torch", hidden, weight, targets)
    output = {
        backend: metrics(reference, run(backend, hidden, weight, targets))
        for backend in ("liger", "cce", "cce_compile")
    }
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
