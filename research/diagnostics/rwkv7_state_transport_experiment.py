from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

try:
    from .rwkv7_factual_jlens import FACTS
    from .rwkv7_jspace_experiment import load_model
    from ..rwkv7_reference.rwkv7_rnn_infer import RWKVTokenizer
    from .rwkv7_state_concept_jacobian import (
        DISTRACTORS,
        clone_state,
        perturb,
        prefill,
        suffix_margin,
    )
except ImportError:
    from rwkv7_factual_jlens import FACTS
    from rwkv7_jspace_experiment import load_model
    from rwkv7_rnn_infer import RWKVTokenizer
    from rwkv7_state_concept_jacobian import (
        DISTRACTORS,
        clone_state,
        perturb,
        prefill,
        suffix_margin,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transport State writes into the answer-readout coordinate")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--max-facts", type=int, default=9)
    parser.add_argument("--relative-epsilon", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def run_state_suffix(model, state: dict[str, torch.Tensor], token_ids: list[int]):
    current = state
    for token_id in token_ids:
        _, current = model.forward_token_recurrent(
            torch.tensor([token_id], device=model.emb.weight.device),
            current,
        )
    return current


def concept_gradient(
    model,
    state: dict[str, torch.Tensor],
    cue_ids: list[int],
    correct_id: int,
    distractor_id: int,
):
    leaf = clone_state(state, requires_grad=True)
    margin = suffix_margin(
        model,
        leaf,
        cue_ids,
        correct_id,
        distractor_id,
        differentiable=True,
    )
    gradients = torch.autograd.grad(margin, tuple(leaf.values()))
    return float(margin.detach()), dict(zip(leaf, gradients, strict=True))


def transported_direction(
    model,
    source_state: dict[str, torch.Tensor],
    middle_ids: list[int],
    source_part: str,
    direction: torch.Tensor,
    epsilon: float,
):
    plus = run_state_suffix(
        model,
        perturb(source_state, source_part, direction, epsilon),
        middle_ids,
    )
    minus = run_state_suffix(
        model,
        perturb(source_state, source_part, direction, -epsilon),
        middle_ids,
    )
    derivative = {
        part: (plus[part] - minus[part]) / (2 * epsilon)
        for part in plus
    }
    return plus, minus, derivative


def transport_metrics(
    gradients: dict[str, torch.Tensor],
    transported: dict[str, torch.Tensor],
) -> tuple[float, float]:
    dot = sum(float((gradients[part] * transported[part]).sum()) for part in gradients)
    gradient_energy = sum(float(value.square().sum()) for value in gradients.values())
    transported_energy = sum(float(value.square().sum()) for value in transported.values())
    cosine = dot / max((gradient_energy * transported_energy) ** 0.5, 1e-20)
    return dot, cosine


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = load_model(args.model_path, device, torch.float32)
    tokenizer = RWKVTokenizer()
    rows = []
    destination_rows = []

    for fact_index, (question, answer) in enumerate(FACTS[: args.max_facts]):
        distractor = DISTRACTORS[answer]
        correct_id = tokenizer.encode(" " + answer)[0]
        distractor_id = tokenizer.encode(" " + distractor)[0]
        anchor_text = "Question:"
        question_text = anchor_text + " " + question
        prompt = (
            question_text
            + "\nThink silently about the answer, then state it.\nAnswer:"
        )
        anchor_ids = tokenizer.encode(anchor_text)
        question_ids = tokenizer.encode(question_text)
        full_ids = tokenizer.encode(prompt)
        if full_ids[: len(question_ids)] != question_ids:
            raise RuntimeError("tokenization prefix mismatch")

        anchor_state = prefill(model, anchor_ids)
        pre_last_state = prefill(model, question_ids[:-1])
        question_state = prefill(model, question_ids)
        before_answer_state = prefill(model, full_ids[:-1])
        middle_ids = full_ids[len(question_ids) : -1]
        cue_ids = full_ids[-1:]
        base_margin, gradients = concept_gradient(
            model,
            before_answer_state,
            cue_ids,
            correct_id,
            distractor_id,
        )
        writes = {
            "whole_question": {
                part: question_state[part] - anchor_state[part]
                for part in question_state
            },
            "question_final_token": {
                part: question_state[part] - pre_last_state[part]
                for part in question_state
            },
        }

        for write_name, write in writes.items():
            for source_part, source_write in write.items():
                source_norm = float(source_write.norm())
                state_norm = float(question_state[source_part].norm())
                if source_norm == 0.0 or state_norm == 0.0:
                    continue
                natural_direction = source_write / source_norm
                epsilon = args.relative_epsilon * state_norm

                generator = torch.Generator(device=device)
                generator.manual_seed(
                    args.seed
                    + 10000 * fact_index
                    + sum(map(ord, write_name + source_part))
                )
                random_direction = torch.randn(
                    source_write.shape,
                    generator=generator,
                    device=device,
                    dtype=source_write.dtype,
                )
                random_direction /= random_direction.norm().clamp_min(1e-12)

                direction_results = {}
                for direction_name, direction in (
                    ("natural", natural_direction),
                    ("random", random_direction),
                ):
                    plus, minus, transported = transported_direction(
                        model,
                        question_state,
                        middle_ids,
                        source_part,
                        direction,
                        epsilon,
                    )
                    predicted_slope, transported_cosine = transport_metrics(
                        gradients,
                        transported,
                    )
                    plus_margin = suffix_margin(
                        model,
                        plus,
                        cue_ids,
                        correct_id,
                        distractor_id,
                        differentiable=False,
                    )
                    minus_margin = suffix_margin(
                        model,
                        minus,
                        cue_ids,
                        correct_id,
                        distractor_id,
                        differentiable=False,
                    )
                    measured_slope = float((plus_margin - minus_margin) / (2 * epsilon))
                    raw_same_coordinate_slope = float(
                        (gradients[source_part] * direction).sum()
                    )
                    direction_results[direction_name] = {
                        "predicted_slope": predicted_slope,
                        "measured_slope": measured_slope,
                        "transported_cosine": transported_cosine,
                        "raw_same_coordinate_slope": raw_same_coordinate_slope,
                    }
                    transported_energy = sum(
                        float(value.square().sum()) for value in transported.values()
                    )
                    for destination_part, value in transported.items():
                        destination_rows.append(
                            {
                                "question": question,
                                "answer": answer,
                                "write": write_name,
                                "source_part": source_part,
                                "direction": direction_name,
                                "destination_part": destination_part,
                                "transport_energy_fraction": float(value.square().sum())
                                / max(transported_energy, 1e-20),
                                "readout_contribution": float(
                                    (gradients[destination_part] * value).sum()
                                ),
                            }
                        )

                natural = direction_results["natural"]
                random = direction_results["random"]
                rows.append(
                    {
                        "question": question,
                        "answer": answer,
                        "distractor": distractor,
                        "write": write_name,
                        "source_part": source_part,
                        "base_margin": base_margin,
                        "write_norm": source_norm,
                        "epsilon": epsilon,
                        "transport_predicted_slope": natural["predicted_slope"],
                        "transport_measured_slope": natural["measured_slope"],
                        "chain_ratio": natural["measured_slope"]
                        / max(abs(natural["predicted_slope"]), 1e-20)
                        * (1 if natural["predicted_slope"] >= 0 else -1),
                        "transported_cosine": natural["transported_cosine"],
                        "raw_same_coordinate_slope": natural["raw_same_coordinate_slope"],
                        "random_abs_slope": abs(random["measured_slope"]),
                        "natural_to_random": abs(natural["measured_slope"])
                        / max(abs(random["measured_slope"]), 1e-20),
                    }
                )
        print(f"completed {fact_index + 1}/{args.max_facts}: {question}", flush=True)

    with (args.out_dir / "transport_results.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with (args.out_dir / "transport_destinations.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(destination_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(destination_rows)

    summary = {}
    for write_name in ("whole_question", "question_final_token"):
        summary[write_name] = {}
        for source_part in ("kv", "att_x", "ffn_x"):
            selected = [
                row
                for row in rows
                if row["write"] == write_name and row["source_part"] == source_part
            ]
            summary[write_name][source_part] = {
                "n": len(selected),
                "median_chain_ratio": float(
                    torch.tensor([row["chain_ratio"] for row in selected]).median()
                ),
                "positive_effect_fraction": sum(
                    row["transport_measured_slope"] > 0 for row in selected
                )
                / len(selected),
                "median_abs_transported_slope": float(
                    torch.tensor(
                        [abs(row["transport_measured_slope"]) for row in selected]
                    ).median()
                ),
                "median_natural_to_random": float(
                    torch.tensor([row["natural_to_random"] for row in selected]).median()
                ),
                "median_transported_cosine": float(
                    torch.tensor([row["transported_cosine"] for row in selected]).median()
                ),
                "median_raw_abs_slope": float(
                    torch.tensor(
                        [abs(row["raw_same_coordinate_slope"]) for row in selected]
                    ).median()
                ),
            }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
