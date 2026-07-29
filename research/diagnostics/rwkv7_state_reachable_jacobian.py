from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

try:
    from .pretrained_text_state_geometry import TEXT_SETS
    from .rwkv7_factual_jlens import FACTS
    from .rwkv7_jspace_experiment import load_model
    from ..rwkv7_reference.rwkv7_rnn_infer import RWKVTokenizer
    from .rwkv7_state_concept_jacobian import (
        DISTRACTORS,
        clone_state,
        prefill,
        suffix_margin,
    )
except ImportError:
    from pretrained_text_state_geometry import TEXT_SETS
    from rwkv7_factual_jlens import FACTS
    from rwkv7_jspace_experiment import load_model
    from rwkv7_rnn_infer import RWKVTokenizer
    from rwkv7_state_concept_jacobian import DISTRACTORS, clone_state, prefill, suffix_margin


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project State Concept-VJPs onto reachable update subspaces")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--max-deltas", type=int, default=64)
    parser.add_argument("--max-facts", type=int, default=8)
    parser.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def collect_deltas(model, tokenizer, max_deltas: int) -> dict[str, torch.Tensor]:
    prompts = [text for values in TEXT_SETS.values() for text in values]
    samples = {"kv": [], "att_x": [], "ffn_x": []}
    per_prompt = max(1, math.ceil(max_deltas / len(prompts)))
    for prompt in prompts:
        state = model.init_recurrent_state(1)
        prompt_deltas = {"kv": [], "att_x": [], "ffn_x": []}
        for token_id in tokenizer.encode(prompt):
            _, next_state = model.forward_token_recurrent(
                torch.tensor([token_id], device=model.emb.weight.device),
                state,
            )
            for part in samples:
                delta = (next_state[part] - state[part]).reshape(-1).float().cpu()
                prompt_deltas[part].append(delta)
            state = next_state
        available = len(prompt_deltas["kv"])
        if available:
            indices = torch.linspace(
                0,
                available - 1,
                min(per_prompt, available),
            ).round().long()
            for part in samples:
                samples[part].extend(prompt_deltas[part][index] for index in indices)
        if len(samples["kv"]) >= max_deltas:
            break
    for part in samples:
        samples[part] = samples[part][:max_deltas]
    return {part: torch.stack(values) for part, values in samples.items()}


def fit_implicit_pca(samples: torch.Tensor):
    centered = samples - samples.mean(dim=0, keepdim=True)
    gram = centered @ centered.T
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    order = eigenvalues.argsort(descending=True)
    return centered, eigenvalues[order].clamp_min(0), eigenvectors[:, order]


def projection_fraction(
    vector: torch.Tensor,
    centered_samples: torch.Tensor,
    eigenvalues: torch.Tensor,
    eigenvectors: torch.Tensor,
    rank: int,
) -> float:
    rank = min(rank, int((eigenvalues > 1e-8).sum()))
    if rank == 0:
        return 0.0
    coefficients = centered_samples @ vector
    coordinates = eigenvectors[:, :rank].T @ coefficients
    coordinates = coordinates / eigenvalues[:rank].sqrt().clamp_min(1e-12)
    return float(coordinates.square().sum() / vector.square().sum().clamp_min(1e-12))


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = load_model(args.model_path, device, torch.float32)
    tokenizer = RWKVTokenizer()

    print("collecting natural state updates", flush=True)
    delta_samples = collect_deltas(model, tokenizer, args.max_deltas)
    pca = {}
    spectra = {}
    for part, samples in delta_samples.items():
        centered, eigenvalues, eigenvectors = fit_implicit_pca(samples)
        pca[part] = (centered, eigenvalues, eigenvectors)
        total = eigenvalues.sum().clamp_min(1e-12)
        spectra[part] = {
            str(rank): float(eigenvalues[:rank].sum() / total)
            for rank in args.ranks
        }
        print(part, spectra[part], flush=True)

    rows = []
    for question, answer in FACTS[: args.max_facts]:
        distractor = DISTRACTORS[answer]
        correct_id = tokenizer.encode(" " + answer)[0]
        distractor_id = tokenizer.encode(" " + distractor)[0]
        prompt = (
            "Question: "
            + question
            + "\nThink silently about the answer, then state it.\nAnswer:"
        )
        full_ids = tokenizer.encode(prompt)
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
        for part, gradient in zip(leaf_state, gradients, strict=True):
            vector = gradient.detach().reshape(-1).float().cpu()
            centered, eigenvalues, eigenvectors = pca[part]
            generator = torch.Generator().manual_seed(
                args.seed + sum(map(ord, answer + part))
            )
            random_vector = torch.randn(vector.shape, generator=generator)
            random_vector *= vector.norm() / random_vector.norm().clamp_min(1e-12)
            for rank in args.ranks:
                concept_fraction = projection_fraction(
                    vector,
                    centered,
                    eigenvalues,
                    eigenvectors,
                    rank,
                )
                random_fraction = projection_fraction(
                    random_vector,
                    centered,
                    eigenvalues,
                    eigenvectors,
                    rank,
                )
                rows.append(
                    {
                        "question": question,
                        "answer": answer,
                        "part": part,
                        "rank": rank,
                        "concept_projection": concept_fraction,
                        "random_projection": random_fraction,
                        "enrichment": concept_fraction / max(random_fraction, 1e-20),
                    }
                )
        print(f"projected {question}", flush=True)

    with (args.out_dir / "reachable_projection.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    summary = {"reachable_energy": spectra, "concept_projection": {}}
    for part in ("kv", "att_x", "ffn_x"):
        summary["concept_projection"][part] = {}
        for rank in args.ranks:
            selected = [row for row in rows if row["part"] == part and row["rank"] == rank]
            summary["concept_projection"][part][str(rank)] = {
                "median_fraction": float(
                    torch.tensor([row["concept_projection"] for row in selected]).median()
                ),
                "median_random_fraction": float(
                    torch.tensor([row["random_projection"] for row in selected]).median()
                ),
                "median_enrichment": float(
                    torch.tensor([row["enrichment"] for row in selected]).median()
                ),
            }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
