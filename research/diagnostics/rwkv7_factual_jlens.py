from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

try:
    from .rwkv7_jlens import RWKV7JacobianLens
    from .rwkv7_jspace_experiment import load_model
    from ..rwkv7_reference.rwkv7_rnn_infer import RWKVTokenizer
except ImportError:
    from rwkv7_jlens import RWKV7JacobianLens
    from rwkv7_jspace_experiment import load_model
    from rwkv7_rnn_infer import RWKVTokenizer


FACTS = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Italy?", "Rome"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of China?", "Beijing"),
    ("What is the capital of Russia?", "Moscow"),
    ("What is the capital of Canada?", "Ottawa"),
    ("What is the capital of Spain?", "Madrid"),
    ("What is the capital of Greece?", "Athens"),
    ("Who wrote Hamlet?", "Shakespeare"),
    ("What is the largest planet in the Solar System?", "Jupiter"),
    ("What planet is closest to the Sun?", "Mercury"),
    ("What is the chemical symbol for gold?", "Au"),
    ("What is the chemical symbol for oxygen?", "O"),
    ("Which ocean lies between Africa and Australia?", "Indian"),
    ("What language is primarily spoken in Brazil?", "Portuguese"),
    ("What is the currency of Japan?", "yen"),
    ("What animal is traditionally called the king of the jungle?", "lion"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test whether an RWKV J-lens forecasts factual answers")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--lens-path", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 3, 6, 9, 11])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def token_rank(logits: torch.Tensor, token_id: int) -> int:
    target = logits[token_id]
    return int((logits > target).sum()) + 1


def summarize(rows: list[dict], *, source: str, method: str, layer: int) -> dict:
    ranks = [
        int(row["rank"])
        for row in rows
        if row["source"] == source and row["method"] == method and int(row["layer"]) == layer
    ]
    reciprocal_rank = sum(1.0 / rank for rank in ranks) / len(ranks)
    return {
        "source": source,
        "method": method,
        "layer": layer,
        "n": len(ranks),
        "mrr": reciprocal_rank,
        "median_rank": float(torch.tensor(ranks, dtype=torch.float32).median()),
        "top1": sum(rank <= 1 for rank in ranks) / len(ranks),
        "top10": sum(rank <= 10 for rank in ranks) / len(ranks),
        "top100": sum(rank <= 100 for rank in ranks) / len(ranks),
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_model(args.model_path, device, torch.bfloat16)
    lens = RWKV7JacobianLens.load(args.lens_path)
    tokenizer = RWKVTokenizer()
    rows: list[dict] = []

    with torch.no_grad():
        for question, answer in FACTS:
            answer_ids = tokenizer.encode(" " + answer)
            if len(answer_ids) != 1:
                raise ValueError(f"answer must be one token: {answer!r} -> {answer_ids}")
            target_id = answer_ids[0]
            question_text = "Question: " + question
            deliberation_text = question_text + "\nThink silently about the answer"
            prompt = deliberation_text + ", then state it.\nAnswer:"
            question_tokens = tokenizer.encode(question_text)
            deliberation_tokens = tokenizer.encode(deliberation_text)
            tokens = torch.tensor(tokenizer.encode(prompt), device=device, dtype=torch.long)[None]
            query_position = len(question_tokens) - 1
            deliberation_position = len(deliberation_tokens) - 1
            cue_position = tokens.size(1) - 1

            captured: dict[int, torch.Tensor] = {}
            handles = []
            for layer in args.layers:
                def capture(_module, _inputs, output, *, layer_id: int = layer):
                    captured[layer_id] = output[0].detach()

                handles.append(model.blocks[layer].register_forward_hook(capture))
            try:
                final_logits = model(tokens)[0]
            finally:
                for handle in handles:
                    handle.remove()

            final_rank = token_rank(final_logits[cue_position].float(), target_id)
            rows.append(
                {
                    "question": question,
                    "answer": answer,
                    "target_id": target_id,
                    "source": "answer_cue",
                    "method": "final_model",
                    "layer": args.layers[-1],
                    "rank": final_rank,
                }
            )
            for source, position in (
                ("question_end", query_position),
                ("deliberation", deliberation_position),
                ("answer_cue", cue_position),
            ):
                for layer in args.layers:
                    residual = captured[layer][0, position]
                    j_logits = lens.logits(model, layer, residual).float()
                    logit_logits = model.head(model.ln_out(residual)).float()
                    for method, logits in (("j_lens", j_logits), ("logit_lens", logit_logits)):
                        rows.append(
                            {
                                "question": question,
                                "answer": answer,
                                "target_id": target_id,
                                "source": source,
                                "method": method,
                                "layer": layer,
                                "rank": token_rank(logits, target_id),
                            }
                        )

    with (args.out_dir / "ranks.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    summaries = []
    for source in ("question_end", "deliberation", "answer_cue"):
        for method in ("j_lens", "logit_lens"):
            for layer in args.layers:
                summaries.append(summarize(rows, source=source, method=method, layer=layer))
    final_ranks = [int(row["rank"]) for row in rows if row["method"] == "final_model"]
    final_summary = {
        "n": len(final_ranks),
        "mrr": sum(1.0 / rank for rank in final_ranks) / len(final_ranks),
        "median_rank": float(torch.tensor(final_ranks, dtype=torch.float32).median()),
        "top1": sum(rank <= 1 for rank in final_ranks) / len(final_ranks),
        "top10": sum(rank <= 10 for rank in final_ranks) / len(final_ranks),
        "top100": sum(rank <= 100 for rank in final_ranks) / len(final_ranks),
    }
    payload = {"summaries": summaries, "final_model_at_answer_cue": final_summary}
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for summary in summaries:
        if summary["source"] in {"question_end", "deliberation"}:
            print(summary)
    print("final_model_at_answer_cue", final_summary)
    print(f"saved to {args.out_dir}")


if __name__ == "__main__":
    main()
