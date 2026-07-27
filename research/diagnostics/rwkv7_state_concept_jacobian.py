from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

try:
    from ..rwkv7_reference.rwkv7_core import RWKV7
    from .rwkv7_factual_jlens import FACTS
    from .rwkv7_jspace_experiment import load_model
    from ..rwkv7_reference.rwkv7_rnn_infer import RWKVTokenizer
except ImportError:
    from rwkv7_core import RWKV7
    from rwkv7_factual_jlens import FACTS
    from rwkv7_jspace_experiment import load_model
    from rwkv7_rnn_infer import RWKVTokenizer


DISTRACTORS = {
    "Paris": "London",
    "Berlin": "Paris",
    "Rome": "Milan",
    "Tokyo": "Osaka",
    "Beijing": "Shanghai",
    "Moscow": "Paris",
    "Ottawa": "Toronto",
    "Madrid": "Barcelona",
    "Athens": "Rome",
    "Shakespeare": "Milton",
    "Jupiter": "Saturn",
    "Mercury": "Venus",
    "Au": "Ag",
    "O": "N",
    "Indian": "Atlantic",
    "Portuguese": "Spanish",
    "yen": "dollar",
    "lion": "tiger",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Directional recurrent-state Jacobian experiment")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--max-facts", type=int, default=8)
    parser.add_argument("--checkpoints", nargs="+", choices=["question_end", "before_answer"], default=["before_answer"])
    parser.add_argument("--relative-epsilon", type=float, default=1e-3)
    parser.add_argument("--target-margin-delta", type=float, default=1e-2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def clone_state(
    state: dict[str, torch.Tensor],
    *,
    requires_grad: bool = False,
) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone().requires_grad_(requires_grad)
        for name, value in state.items()
    }


def prefill(
    model: RWKV7,
    token_ids: list[int],
) -> dict[str, torch.Tensor]:
    state = model.init_recurrent_state(1)
    for token_id in token_ids:
        _, state = model.forward_token_recurrent(
            torch.tensor([token_id], device=model.emb.weight.device),
            state,
        )
    return state


def suffix_margin(
    model: RWKV7,
    state: dict[str, torch.Tensor],
    suffix_ids: list[int],
    correct_id: int,
    distractor_id: int,
    *,
    differentiable: bool,
) -> torch.Tensor:
    current = state
    logits = None
    for token_id in suffix_ids:
        logits, current = model.forward_token_recurrent(
            torch.tensor([token_id], device=model.emb.weight.device),
            current,
            detach_state=not differentiable,
        )
    if logits is None:
        raise ValueError("suffix must contain at least one token")
    return logits[0, correct_id] - logits[0, distractor_id]


def perturb(
    state: dict[str, torch.Tensor],
    part: str,
    direction: torch.Tensor,
    epsilon: float,
) -> dict[str, torch.Tensor]:
    result = clone_state(state)
    result[part].add_(direction, alpha=epsilon)
    return result


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    # FP32 is intentional: small state perturbations should not disappear into
    # BF16 quantization, and recurrent prev-x states are initialized in FP32.
    model = load_model(args.model_path, device, torch.float32)
    tokenizer = RWKVTokenizer()
    rows: list[dict] = []
    layer_rows: list[dict] = []

    for fact_index, (question, answer) in enumerate(FACTS[: args.max_facts]):
        distractor = DISTRACTORS[answer]
        correct_ids = tokenizer.encode(" " + answer)
        distractor_ids = tokenizer.encode(" " + distractor)
        if len(correct_ids) != 1 or len(distractor_ids) != 1:
            raise ValueError(f"answers must be one token: {answer!r}, {distractor!r}")
        correct_id, distractor_id = correct_ids[0], distractor_ids[0]
        question_text = "Question: " + question
        deliberation_text = question_text + "\nThink silently about the answer"
        prompt = deliberation_text + ", then state it.\nAnswer:"
        full_ids = tokenizer.encode(prompt)
        question_length = len(tokenizer.encode(question_text))

        checkpoint_specs = {
            "question_end": (full_ids[:question_length], full_ids[question_length:]),
            "before_answer": (full_ids[:-1], full_ids[-1:]),
        }
        for checkpoint in args.checkpoints:
            prefix_ids, suffix_ids = checkpoint_specs[checkpoint]
            base_state = prefill(model, prefix_ids)
            leaf_state = clone_state(base_state, requires_grad=True)
            margin = suffix_margin(
                model,
                leaf_state,
                suffix_ids,
                correct_id,
                distractor_id,
                differentiable=True,
            )
            gradients = torch.autograd.grad(
                margin,
                tuple(leaf_state.values()),
                allow_unused=False,
            )
            gradient_by_part = dict(zip(leaf_state, gradients, strict=True))

            for part, gradient in gradient_by_part.items():
                gradient = gradient.detach()
                grad_norm = float(gradient.norm())
                state_norm = float(base_state[part].norm())
                if grad_norm == 0.0 or state_norm == 0.0:
                    epsilon = 0.0
                    measured_slope = 0.0
                    random_slope = 0.0
                    linear_ratio = 0.0
                else:
                    direction = gradient / grad_norm
                    epsilon = min(
                        args.relative_epsilon * state_norm,
                        args.target_margin_delta / grad_norm,
                    )
                    plus_margin = suffix_margin(
                        model,
                        perturb(base_state, part, direction, epsilon),
                        suffix_ids,
                        correct_id,
                        distractor_id,
                        differentiable=False,
                    )
                    minus_margin = suffix_margin(
                        model,
                        perturb(base_state, part, direction, -epsilon),
                        suffix_ids,
                        correct_id,
                        distractor_id,
                        differentiable=False,
                    )
                    measured_slope = float((plus_margin - minus_margin) / (2 * epsilon))
                    linear_ratio = measured_slope / grad_norm

                    generator = torch.Generator(device=device)
                    generator.manual_seed(args.seed + 1000 * fact_index + sum(map(ord, part)))
                    random_direction = torch.randn(
                        gradient.shape,
                        generator=generator,
                        device=device,
                        dtype=gradient.dtype,
                    )
                    random_direction /= random_direction.norm().clamp_min(1e-12)
                    random_plus = suffix_margin(
                        model,
                        perturb(base_state, part, random_direction, epsilon),
                        suffix_ids,
                        correct_id,
                        distractor_id,
                        differentiable=False,
                    )
                    random_minus = suffix_margin(
                        model,
                        perturb(base_state, part, random_direction, -epsilon),
                        suffix_ids,
                        correct_id,
                        distractor_id,
                        differentiable=False,
                    )
                    random_slope = float((random_plus - random_minus) / (2 * epsilon))

                rows.append(
                    {
                        "question": question,
                        "answer": answer,
                        "distractor": distractor,
                        "checkpoint": checkpoint,
                        "part": part,
                        "base_margin": float(margin.detach()),
                        "gradient_norm": grad_norm,
                        "state_norm": state_norm,
                        "relative_sensitivity": grad_norm * state_norm,
                        "epsilon": epsilon,
                        "relative_epsilon": epsilon / state_norm,
                        "measured_slope": measured_slope,
                        "linear_ratio": linear_ratio,
                        "random_abs_slope": abs(random_slope),
                        "concept_to_random": abs(measured_slope) / max(abs(random_slope), 1e-12),
                    }
                )

                if part == "kv":
                    layer_norms = gradient.square().sum(dim=(0, 2, 3, 4)).sqrt()
                else:
                    layer_norms = gradient.square().sum(dim=(0, 2)).sqrt()
                for layer, layer_norm in enumerate(layer_norms):
                    layer_rows.append(
                        {
                            "question": question,
                            "answer": answer,
                            "checkpoint": checkpoint,
                            "part": part,
                            "layer": layer,
                            "gradient_norm": float(layer_norm),
                        }
                    )
            print(f"completed {checkpoint}: {question}", flush=True)

    with (args.out_dir / "state_concept_results.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with (args.out_dir / "state_layer_norms.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(layer_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(layer_rows)

    summaries = {}
    for checkpoint in args.checkpoints:
        summaries[checkpoint] = {}
        for part in ("kv", "att_x", "ffn_x"):
            selected = [row for row in rows if row["checkpoint"] == checkpoint and row["part"] == part]
            summaries[checkpoint][part] = {
                "n": len(selected),
                "median_relative_sensitivity": float(
                    torch.tensor([row["relative_sensitivity"] for row in selected]).median()
                ),
                "median_linear_ratio": float(
                    torch.tensor([row["linear_ratio"] for row in selected]).median()
                ),
                "median_concept_to_random": float(
                    torch.tensor([row["concept_to_random"] for row in selected]).median()
                ),
                "positive_margin_fraction": sum(row["base_margin"] > 0 for row in selected) / len(selected),
            }
    metadata = {
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "summaries": summaries,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)
    print(f"saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
