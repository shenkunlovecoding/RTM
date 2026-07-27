from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    from .pretrained_text_state_geometry import TEXT_SETS
    from ..rwkv7_reference.rwkv7_core import RWKV7, RWKV7Config
    from .rwkv7_jlens import RWKV7JacobianLens, RWKV7JacobianProbe
    from ..rwkv7_reference.rwkv7_rnn_infer import RWKVTokenizer, infer_model_info
except ImportError:
    from pretrained_text_state_geometry import TEXT_SETS
    from rwkv7_core import RWKV7, RWKV7Config
    from rwkv7_jlens import RWKV7JacobianLens, RWKV7JacobianProbe
    from rwkv7_rnn_infer import RWKVTokenizer, infer_model_info


@dataclass
class ReconstructionResult:
    layer: int
    k: int
    j_energy: float
    logit_energy: float
    signed_energy: float
    control_median: float
    control_min: float
    control_max: float
    delta_energy: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pilot test for an RWKV residual Jacobian space")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--lens-path", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 3, 6, 9, 11])
    parser.add_argument("--fit-prompts", type=int, default=4)
    parser.add_argument("--eval-prompts", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--max-eval-vectors", type=int, default=48)
    parser.add_argument("--dim-batch", type=int, default=8)
    parser.add_argument("--cone-k", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--control-seeds", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path)
    return parser.parse_args()


def load_model(path: Path, device: torch.device, dtype: torch.dtype) -> RWKV7:
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    info = infer_model_info(weights)
    dim_ffn = int(weights["blocks.0.ffn.key.weight"].shape[0])
    model = RWKV7(
        RWKV7Config(
            vocab_size=info.vocab_size,
            n_layer=info.n_layer,
            n_embd=info.n_embd,
            ctx_len=8192,
            head_size=info.head_size,
            dim_ffn=dim_ffn,
            backend="torch",
        )
    )
    model.load_state_dict(weights, strict=True)
    return model.to(device=device, dtype=dtype).eval()


def choose_prompts(seed: int, fit_count: int, eval_count: int) -> tuple[list[str], list[str]]:
    prompts = [text for domain in TEXT_SETS.values() for text in domain]
    random.Random(seed).shuffle(prompts)
    needed = fit_count + eval_count
    if needed > len(prompts):
        raise ValueError(f"requested {needed} prompts, but only {len(prompts)} are available")
    return prompts[:fit_count], prompts[fit_count:needed]


def encode_prompts(tokenizer: RWKVTokenizer, prompts: list[str], max_tokens: int, device: torch.device):
    batches = []
    for prompt in prompts:
        token_ids = tokenizer.encode(prompt)[:max_tokens]
        if not token_ids:
            continue
        batches.append(torch.tensor(token_ids, dtype=torch.long, device=device)[None, :])
    return batches


@torch.no_grad()
def collect_residuals(
    model: RWKV7,
    token_batches: list[torch.Tensor],
    layers: list[int],
    max_vectors: int,
) -> dict[int, torch.Tensor]:
    collected = {layer: [] for layer in layers}
    handles = []
    for layer in layers:
        def capture(_module, _inputs, output, *, layer_id: int = layer):
            collected[layer_id].append(output[0].detach().float().cpu())

        handles.append(model.blocks[layer].register_forward_hook(capture))
    try:
        for tokens in token_batches:
            model(tokens)
    finally:
        for handle in handles:
            handle.remove()

    result = {}
    for layer, values in collected.items():
        flat = torch.cat([value.reshape(-1, value.size(-1)) for value in values], dim=0)
        if flat.size(0) > max_vectors:
            indices = torch.linspace(0, flat.size(0) - 1, max_vectors).round().long()
            flat = flat[indices]
        result[layer] = flat
    return result


def sparse_reconstruct(
    dictionary: torch.Tensor,
    samples: torch.Tensor,
    k: int,
    *,
    nonnegative: bool,
) -> torch.Tensor:
    """Batched matching pursuit with a refitted small least-squares support."""

    sample_count, d_model = samples.shape
    selected = torch.empty(sample_count, 0, dtype=torch.long, device=samples.device)
    residual = samples
    reconstruction = torch.zeros_like(samples)
    used = torch.zeros(
        sample_count,
        dictionary.size(0),
        dtype=torch.bool,
        device=samples.device,
    )
    for _ in range(min(k, d_model)):
        correlations = residual @ dictionary.T
        scores = correlations if nonnegative else correlations.abs()
        scores.masked_fill_(used, -torch.inf)
        next_atom = scores.argmax(dim=1)
        used.scatter_(1, next_atom[:, None], True)
        selected = torch.cat((selected, next_atom[:, None]), dim=1)
        atoms = dictionary[selected]
        design = atoms.transpose(1, 2)
        gram = design.transpose(1, 2) @ design
        eye = torch.eye(gram.size(-1), device=gram.device, dtype=gram.dtype)[None]
        rhs = design.transpose(1, 2) @ samples[:, :, None]
        coefficients = torch.linalg.solve(gram + 1e-4 * eye, rhs)
        if nonnegative:
            coefficients = coefficients.clamp_min_(0)
        reconstruction = (design @ coefficients).squeeze(-1)
        residual = samples - reconstruction
    return reconstruction


def energy_explained(samples: torch.Tensor, reconstruction: torch.Tensor) -> float:
    denominator = samples.square().sum().clamp_min(1e-12)
    return float(1.0 - (samples - reconstruction).square().sum() / denominator)


def rotated_samples(samples: torch.Tensor, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=samples.device)
    generator.manual_seed(seed)
    permutation = torch.randperm(samples.size(-1), generator=generator, device=samples.device)
    signs = torch.randint(
        0,
        2,
        (samples.size(-1),),
        generator=generator,
        device=samples.device,
        dtype=torch.int64,
    ).mul_(2).sub_(1)
    return samples[:, permutation] * signs.to(samples.dtype)


def positive_control(dictionary: torch.Tensor, samples: torch.Tensor, k: int, seed: int) -> float:
    generator = torch.Generator(device=samples.device)
    generator.manual_seed(seed)
    support = torch.randint(
        dictionary.size(0),
        (samples.size(0), k),
        generator=generator,
        device=samples.device,
    )
    coefficients = torch.rand(
        samples.size(0),
        k,
        generator=generator,
        device=samples.device,
        dtype=samples.dtype,
    )
    synthetic = (dictionary[support].transpose(1, 2) @ coefficients[:, :, None]).squeeze(-1)
    reconstruction = sparse_reconstruct(dictionary, synthetic, k, nonnegative=True)
    return energy_explained(synthetic, reconstruction)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    if args.out_dir is None:
        stamp = datetime.now().strftime("%y%m%d-%H%M")
        args.out_dir = Path("..") / "autoresearch" / f"jspace-{stamp}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model_path, device, dtype)
    tokenizer = RWKVTokenizer()
    fit_texts, eval_texts = choose_prompts(args.seed, args.fit_prompts, args.eval_prompts)
    fit_batches = encode_prompts(tokenizer, fit_texts, args.max_tokens, device)
    eval_batches = encode_prompts(tokenizer, eval_texts, args.max_tokens, device)

    if args.lens_path is None:
        print("fitting Jacobian lens", flush=True)
        lens = RWKV7JacobianProbe(
            model,
            layer_ids=args.layers,
            dim_batch=args.dim_batch,
        ).fit(fit_batches)
    else:
        print(f"loading Jacobian lens from {args.lens_path}", flush=True)
        lens = RWKV7JacobianLens.load(args.lens_path)
        missing_layers = set(args.layers) - set(lens.jacobians)
        if missing_layers:
            raise ValueError(f"lens artifact is missing requested layers: {sorted(missing_layers)}")
    lens.save(args.out_dir / "lens.pt")
    print("collecting held-out residuals", flush=True)
    activations = collect_residuals(model, eval_batches, args.layers, args.max_eval_vectors)

    results: list[ReconstructionResult] = []
    positive_controls: dict[int, float] = {}
    logit_dictionary = F.normalize(model.head.weight.detach().to(dtype=torch.float32), dim=1)
    for layer in args.layers:
        jacobian = lens.jacobians[layer].to(device=device, dtype=torch.float32)
        head = model.head.weight.detach().to(dtype=torch.float32)
        dictionary = F.normalize(head @ jacobian, dim=1)
        del head, jacobian
        samples = activations[layer].to(device=device, dtype=torch.float32)
        samples = F.normalize(samples, dim=1)
        for k in args.cone_k:
            j_reconstruction = sparse_reconstruct(dictionary, samples, k, nonnegative=True)
            logit_reconstruction = sparse_reconstruct(
                logit_dictionary,
                samples,
                k,
                nonnegative=True,
            )
            signed_reconstruction = sparse_reconstruct(dictionary, samples, k, nonnegative=False)
            j_energy = energy_explained(samples, j_reconstruction)
            logit_energy = energy_explained(samples, logit_reconstruction)
            signed_energy = energy_explained(samples, signed_reconstruction)
            controls = []
            for control_seed in range(args.control_seeds):
                control_samples = rotated_samples(samples, args.seed + 1000 * layer + control_seed)
                control_reconstruction = sparse_reconstruct(
                    dictionary,
                    control_samples,
                    k,
                    nonnegative=True,
                )
                controls.append(energy_explained(control_samples, control_reconstruction))
            controls_tensor = torch.tensor(controls)
            control_median = float(controls_tensor.quantile(0.5))
            result = ReconstructionResult(
                layer=layer,
                k=k,
                j_energy=j_energy,
                logit_energy=logit_energy,
                signed_energy=signed_energy,
                control_median=control_median,
                control_min=min(controls),
                control_max=max(controls),
                delta_energy=j_energy - control_median,
            )
            results.append(result)
            print(asdict(result), flush=True)
            if k == max(args.cone_k):
                positive_controls[layer] = positive_control(
                    dictionary,
                    samples,
                    k,
                    args.seed + layer,
                )
        del dictionary, samples
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with (args.out_dir / "results.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(results[0])), delimiter="\t")
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)
    metadata = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "fit_prompts": fit_texts,
        "eval_prompts": eval_texts,
        "positive_control_energy": positive_controls,
        "n_fitted_prompts": lens.n_prompts,
        "n_fitted_tokens": lens.n_tokens,
        "estimator": "uniform prompt then uniform causal source-target pairs",
        "reconstruction": "greedy support selection with refitted least squares and nonnegative clamp",
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"saved results to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
