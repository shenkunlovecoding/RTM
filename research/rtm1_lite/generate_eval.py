from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pyrwkv_tokenizer import RWKVTokenizer

from .config import load_config
from .model import RTM1Lite


PROMPTS = [
    "Once upon a time there was a little girl named Lily.",
    "Once upon a time, a little boy went to the park.",
    "One day, the little girl found a small box.",
    "The dog wanted to play with the cat, but",
]


def _load_model(config, checkpoint: Path, device: torch.device, dtype: torch.dtype) -> RTM1Lite:
    model = RTM1Lite(config).to(device=device, dtype=dtype)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def _generate(model, tokenizer, prompt: str, *, device, loop_steps: int, max_new_tokens: int, temperature: float, top_k: int, seed: int) -> str:
    tokens = tokenizer.encode(prompt)
    ids = torch.tensor([tokens], dtype=torch.long, device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            context = ids[:, -model.config.ctx_len :]
            chunk_len = model.config.cuda_chunk_len
            padding = (-context.size(1)) % chunk_len
            if padding:
                context = torch.nn.functional.pad(context, (0, padding))
            logits = model.forward_last_logits(
                context,
                loop_steps=loop_steps,
                valid_position=context.size(1) - padding - 1,
            ).float()
            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    values, indices = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                    probabilities = torch.softmax(values, dim=-1)
                    selected = torch.multinomial(probabilities, 1, generator=generator)
                    next_token = indices.gather(-1, selected)
                else:
                    probabilities = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probabilities, 1, generator=generator)
            ids = torch.cat((ids, next_token), dim=1)
    token_ids = ids[0].tolist()
    try:
        return tokenizer.decode(token_ids)
    except BaseException:
        # Sampling can occasionally create a byte sequence that the Rust
        # tokenizer refuses to decode as UTF-8.  Reconstructing from the
        # vocabulary keeps the diagnostic run alive and makes the bad span
        # visible as replacement characters instead of aborting the process.
        inverse_vocab = {value: key for key, value in tokenizer.get_vocab().items()}
        pieces = [inverse_vocab.get(token_id, "�") for token_id in token_ids]
    return "".join(pieces).encode("utf-8", errors="replace").decode("utf-8", errors="replace")


def _generate_incremental(model, tokenizer, prompt: str, *, device, loop_steps: int, max_new_tokens: int, temperature: float, top_k: int, seed: int) -> str:
    """Stateful generation for the verified torch-backend incremental path."""
    if model.config.backend != "torch":
        raise RuntimeError("--incremental requires a config with backend='torch'")
    token_ids = tokenizer.encode(prompt)
    ids = torch.tensor(token_ids, dtype=torch.long, device=device).view(1, -1)
    state = model.init_incremental_state(1, device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    with torch.inference_mode():
        logits = None
        for token in token_ids:
            logits, state = model.forward_incremental(torch.tensor([token], device=device), state, loop_steps=loop_steps)
        for _ in range(max_new_tokens):
            logits = logits.float()
            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                values, indices = torch.topk(logits, min(top_k, logits.size(-1))) if top_k > 0 else (logits, None)
                probabilities = torch.softmax(values, dim=-1)
                selected = torch.multinomial(probabilities, 1, generator=generator)
                next_token = selected if indices is None else indices.gather(-1, selected)
            ids = torch.cat((ids, next_token), dim=1)
            logits, state = model.forward_incremental(next_token[:, 0], state, loop_steps=loop_steps)
    try:
        return tokenizer.decode(ids[0].tolist())
    except BaseException:
        inverse_vocab = {value: key for key, value in tokenizer.get_vocab().items()}
        pieces = [inverse_vocab.get(token_id, "�") for token_id in ids[0].tolist()]
        return "".join(pieces).encode("utf-8", errors="replace").decode("utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RTM-1-lite checkpoint generations")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--latest", type=Path, required=True)
    parser.add_argument("--wsm", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="additional checkpoint in NAME=PATH form; all checkpoints stay in one process",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--loop-steps", type=str, default=None, help="comma-separated recurrence depths")
    parser.add_argument("--prompt", action="append", dest="custom_prompts", help="prompt; may be repeated")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--incremental", action="store_true", help="use verified torch-backend RWKV/KV state cache")
    args = parser.parse_args()

    config = load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("generation evaluation requires CUDA for the configured RWKV kernels")
    device = torch.device("cuda")
    dtype = torch.bfloat16
    tokenizer = RWKVTokenizer(name=config.tokenizer)
    loop_steps = [int(value) for value in args.loop_steps.split(",")] if args.loop_steps else [config.loop_max]
    prompts = args.custom_prompts or PROMPTS
    checkpoints = [("wsm", args.wsm)]
    for item in args.checkpoint or []:
        if "=" not in item:
            raise ValueError("--checkpoint must use NAME=PATH")
        name, path = item.split("=", 1)
        checkpoints.append((name, Path(path)))
    results = {}
    for name, checkpoint in checkpoints:
        model = _load_model(config, checkpoint, device, dtype)
        checkpoint_results = {}
        for steps in loop_steps:
            outputs = []
            for index, prompt in enumerate(prompts):
                outputs.append({
                    "prompt": prompt,
                    "text": (_generate_incremental if args.incremental else _generate)(model, tokenizer, prompt, device=device, loop_steps=steps, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k, seed=1000 + index),
                })
            checkpoint_results[f"loop_{steps}"] = {"checkpoint": str(checkpoint), "loop_steps": steps, "outputs": outputs}
        results[name] = checkpoint_results
        del model
    torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "checkpoint": str(args.wsm), "loop_steps": loop_steps}, ensure_ascii=False))


if __name__ == "__main__":
    main()
