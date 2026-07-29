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
    from .rwkv7_state_reachable_jacobian import collect_deltas, fit_implicit_pca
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
    from rwkv7_state_reachable_jacobian import collect_deltas, fit_implicit_pca


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test an augmented balanced RWKV State space")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--max-deltas", type=int, default=128)
    parser.add_argument("--reachable-rank", type=int, default=32)
    parser.add_argument("--relative-epsilon", type=float, default=1e-3)
    parser.add_argument("--target-margin-delta", type=float, default=1e-2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def explicit_pca_basis(
    centered: torch.Tensor,
    eigenvalues: torch.Tensor,
    eigenvectors: torch.Tensor,
    rank: int,
) -> torch.Tensor:
    rank = min(rank, int((eigenvalues > 1e-8).sum()))
    basis = eigenvectors[:, :rank].T @ centered
    return basis / eigenvalues[:rank, None].sqrt().clamp_min(1e-12)


def add_orthogonal_rows(
    base: torch.Tensor,
    vectors: list[torch.Tensor],
    *,
    tolerance: float = 1e-7,
) -> torch.Tensor:
    rows = [row.clone() for row in base]
    for vector in vectors:
        candidate = vector.clone()
        for _ in range(2):
            if rows:
                matrix = torch.stack(rows)
                candidate -= (matrix @ candidate) @ matrix
        norm = candidate.norm()
        if float(norm) > tolerance:
            rows.append(candidate / norm)
    if not rows:
        return torch.empty(0, vectors[0].numel())
    return torch.stack(rows)


def projection(basis: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return (basis @ vector) @ basis


def projection_fraction(basis: torch.Tensor, vector: torch.Tensor) -> float:
    coordinates = basis @ vector
    return float(coordinates.square().sum() / vector.square().sum().clamp_min(1e-12))


def balanced_overlap(
    basis: torch.Tensor,
    deltas: torch.Tensor,
    gradients: list[torch.Tensor],
) -> float:
    delta_coordinates = deltas @ basis.T
    gradient_coordinates = torch.stack(gradients) @ basis.T
    wc = delta_coordinates.T @ delta_coordinates / delta_coordinates.size(0)
    wo = gradient_coordinates.T @ gradient_coordinates / gradient_coordinates.size(0)
    denominator = torch.trace(wc) * torch.trace(wo)
    return float(torch.trace(wc @ wo) / denominator.clamp_min(1e-20))


def fact_gradient(model, tokenizer, question: str, answer: str):
    distractor = DISTRACTORS[answer]
    correct_id = tokenizer.encode(" " + answer)[0]
    distractor_id = tokenizer.encode(" " + distractor)[0]
    prompt = (
        "Question: "
        + question
        + "\nThink silently about the answer, then state it.\nAnswer:"
    )
    full_ids = tokenizer.encode(prompt)
    question_length = len(tokenizer.encode("Question: " + question))
    question_state = prefill(model, full_ids[:question_length])
    base_state = prefill(model, full_ids[:-1])
    leaf_state = clone_state(base_state, requires_grad=True)
    margin = suffix_margin(
        model,
        leaf_state,
        full_ids[-1:],
        correct_id,
        distractor_id,
        differentiable=True,
    )
    gradients = torch.autograd.grad(margin, tuple(leaf_state.values()))
    return {
        "question": question,
        "answer": answer,
        "distractor": distractor,
        "correct_id": correct_id,
        "distractor_id": distractor_id,
        "suffix_ids": full_ids[-1:],
        "base_state": clone_state(base_state),
        "factual_write": {
            part: (base_state[part] - question_state[part]).detach().reshape(-1).float().cpu()
            for part in base_state
        },
        "margin": float(margin.detach()),
        "gradients": {
            part: gradient.detach().reshape(-1).float().cpu()
            for part, gradient in zip(leaf_state, gradients, strict=True)
        },
    }


def contrast_gradients_from_fact(
    model,
    fact: dict,
    positive_id: int,
    negative_id: int,
) -> dict[str, torch.Tensor]:
    leaf_state = clone_state(fact["base_state"], requires_grad=True)
    margin = suffix_margin(
        model,
        leaf_state,
        fact["suffix_ids"],
        positive_id,
        negative_id,
        differentiable=True,
    )
    gradients = torch.autograd.grad(margin, tuple(leaf_state.values()))
    return {
        part: gradient.detach().reshape(-1).float().cpu()
        for part, gradient in zip(leaf_state, gradients, strict=True)
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = load_model(args.model_path, device, torch.float32)
    tokenizer = RWKVTokenizer()

    print("collecting reachable updates", flush=True)
    delta_samples = collect_deltas(model, tokenizer, args.max_deltas)
    print("collecting factual Concept-VJPs", flush=True)
    facts = [
        fact_gradient(model, tokenizer, question, answer)
        for question, answer in FACTS
    ]
    train_facts = facts[::2]
    test_facts = facts[1::2]
    random_test_gradients = []
    generator = torch.Generator().manual_seed(args.seed + 991)
    for fact in test_facts:
        positive_id, negative_id = torch.randint(
            model.config.vocab_size,
            (2,),
            generator=generator,
        ).tolist()
        random_test_gradients.append(
            contrast_gradients_from_fact(
                model,
                fact,
                positive_id,
                negative_id,
            )
        )

    part_bases = {}
    basis_summary = {}
    for part, samples in delta_samples.items():
        centered, eigenvalues, eigenvectors = fit_implicit_pca(samples)
        reachable = explicit_pca_basis(
            centered,
            eigenvalues,
            eigenvectors,
            args.reachable_rank,
        )
        train_gradients = [fact["gradients"][part] for fact in train_facts]
        concept = add_orthogonal_rows(
            torch.empty(0, samples.size(1)),
            train_gradients,
        )
        augmented = add_orthogonal_rows(reachable, train_gradients)
        part_bases[part] = {
            "reachable": reachable,
            "concept": concept,
            "augmented": augmented,
        }
        total_delta_energy = centered.square().sum().clamp_min(1e-20)
        basis_summary[part] = {}
        for name, basis in part_bases[part].items():
            captured_delta = (centered @ basis.T).square().sum()
            basis_summary[part][name] = {
                "dimension": basis.size(0),
                "write_energy": float(captured_delta / total_delta_energy),
                "train_read_energy": float(
                    torch.stack(
                        [
                            torch.tensor(projection_fraction(basis, gradient))
                            for gradient in train_gradients
                        ]
                    ).median()
                ),
                "balanced_overlap": balanced_overlap(
                    basis,
                    centered,
                    train_gradients,
                ),
            }
        print(part, basis_summary[part], flush=True)

    rows = []
    for fact_index, fact in enumerate(test_facts):
        for part, gradient in fact["gradients"].items():
            state_tensor = fact["base_state"][part]
            state_norm = float(state_tensor.norm())
            for basis_name, basis in part_bases[part].items():
                projected = projection(basis, gradient)
                projected_norm = float(projected.norm())
                fraction = projection_fraction(basis, gradient)
                if projected_norm == 0.0:
                    epsilon = 0.0
                    measured_slope = 0.0
                    predicted_slope = 0.0
                    linear_ratio = 0.0
                else:
                    direction = projected / projected_norm
                    predicted_slope = float(gradient @ direction)
                    epsilon = min(
                        args.relative_epsilon * state_norm,
                        args.target_margin_delta / max(abs(predicted_slope), 1e-12),
                    )
                    shaped_direction = direction.reshape_as(state_tensor).to(device)
                    plus = suffix_margin(
                        model,
                        perturb(
                            fact["base_state"],
                            part,
                            shaped_direction,
                            epsilon,
                        ),
                        fact["suffix_ids"],
                        fact["correct_id"],
                        fact["distractor_id"],
                        differentiable=False,
                    )
                    minus = suffix_margin(
                        model,
                        perturb(
                            fact["base_state"],
                            part,
                            shaped_direction,
                            -epsilon,
                        ),
                        fact["suffix_ids"],
                        fact["correct_id"],
                        fact["distractor_id"],
                        differentiable=False,
                    )
                    measured_slope = float((plus - minus) / (2 * epsilon))
                    linear_ratio = measured_slope / predicted_slope
                rows.append(
                    {
                        "question": fact["question"],
                        "answer": fact["answer"],
                        "part": part,
                        "basis": basis_name,
                        "basis_dimension": basis.size(0),
                        "base_margin": fact["margin"],
                        "gradient_projection": fraction,
                        "predicted_slope": predicted_slope,
                        "measured_slope": measured_slope,
                        "linear_ratio": linear_ratio,
                        "epsilon": epsilon,
                    }
                )
        print(f"tested held-out fact {fact_index + 1}/{len(test_facts)}", flush=True)

    with (args.out_dir / "heldout_interventions.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    heldout_summary = {}
    for part in ("kv", "att_x", "ffn_x"):
        heldout_summary[part] = {}
        for basis_name in ("reachable", "concept", "augmented"):
            selected = [
                row
                for row in rows
                if row["part"] == part and row["basis"] == basis_name
            ]
            heldout_summary[part][basis_name] = {
                "median_gradient_projection": float(
                    torch.tensor([row["gradient_projection"] for row in selected]).median()
                ),
                "median_abs_predicted_slope": float(
                    torch.tensor([abs(row["predicted_slope"]) for row in selected]).median()
                ),
                "median_linear_ratio": float(
                    torch.tensor([row["linear_ratio"] for row in selected]).median()
                ),
                "median_random_token_projection": float(
                    torch.tensor(
                        [
                            projection_fraction(
                                part_bases[part][basis_name],
                                gradients[part],
                            )
                            for gradients in random_test_gradients
                        ]
                    ).median()
                ),
                "median_factual_write_projection": float(
                    torch.tensor(
                        [
                            projection_fraction(
                                part_bases[part][basis_name],
                                fact["factual_write"][part],
                            )
                            for fact in test_facts
                        ]
                    ).median()
                ),
            }

    summary = {
        "split": {
            "train_answers": [fact["answer"] for fact in train_facts],
            "test_answers": [fact["answer"] for fact in test_facts],
        },
        "basis": basis_summary,
        "heldout": heldout_summary,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(heldout_summary, indent=2), flush=True)
    print(f"saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
