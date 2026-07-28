from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from research.rtm1_lite.config import load_config
from research.rtm1_lite.data import LocalParquetChunks
from research.rtm1_lite.model import CausalAttentionLayer, RTM1Lite
from research.rwkv7_reference.rwkv7_core import RWKV7ChannelMix, RWKV7TimeMix


def rms(value: torch.Tensor) -> float:
    return float(value.detach().float().square().mean().sqrt())


def final_loss(model: RTM1Lite, inputs: torch.Tensor, targets: torch.Tensor, loop_steps: int) -> float:
    logits = model.forward_last_logits(inputs, loop_steps=loop_steps)
    return float(F.cross_entropy(logits.float(), targets[:, -1]))


def context_probe(model: RTM1Lite, inputs: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    variants = {"normal": inputs}
    zeros = inputs.clone()
    zeros[:, :-1] = 0
    variants["zero_prefix"] = zeros
    cross_row = inputs.clone()
    cross_row[:, :-1] = inputs.roll(1, 0)[:, :-1]
    variants["other_row_prefix"] = cross_row
    shuffled = inputs.clone()
    generator = torch.Generator().manual_seed(20260728)
    for row in range(inputs.shape[0]):
        order = torch.randperm(inputs.shape[1] - 1, generator=generator)
        shuffled[row, :-1] = inputs[row, :-1][order]
    variants["shuffled_prefix"] = shuffled
    with torch.inference_mode():
        return {
            name: final_loss(model, values, targets, 4)
            for name, values in variants.items()
        }


def branch_probe(model: RTM1Lite, inputs: torch.Tensor) -> dict:
    module_names = {id(module): name for name, module in model.named_modules()}
    records: list[dict] = []
    handles = []

    def hook(module, args, output):
        name = module_names[id(module)]
        input_tensor = args[0]
        if isinstance(module, RWKV7TimeMix):
            branch = output[0]
            kind = "timemix"
        elif isinstance(module, RWKV7ChannelMix):
            branch = output
            kind = "channelmix"
        else:
            branch = output - input_tensor
            kind = "attention_total_residual"
        input_rms = rms(input_tensor)
        branch_value = rms(branch)
        records.append(
            {
                "name": name,
                "kind": kind,
                "input_rms": input_rms,
                "branch_rms": branch_value,
                "ratio": branch_value / max(input_rms, 1e-12),
            }
        )

    for module in model.modules():
        if isinstance(module, (RWKV7TimeMix, RWKV7ChannelMix, CausalAttentionLayer)):
            handles.append(module.register_forward_hook(hook))
    with torch.inference_mode():
        model.forward_hidden(inputs, loop_steps=4)
    for handle in handles:
        handle.remove()

    aggregate: dict[str, list[float]] = defaultdict(list)
    for record in records:
        aggregate[record["kind"]].append(record["ratio"])
    return {
        "aggregate_ratio": {
            kind: {
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "calls": len(values),
            }
            for kind, values in aggregate.items()
        },
        "calls": records,
    }


def loop_probe(model: RTM1Lite, inputs: torch.Tensor, targets: torch.Tensor) -> dict:
    body = model.loop_body
    with torch.inference_mode():
        embedded = model.emb(inputs)
        prelude = model.prelude(embedded)
        injection = body.pre_norm(prelude)
        decay, injected = body.injection.prepare(injection)
        state = body.inference_state.to(dtype=injection.dtype).expand_as(injection)
        result = {}
        previous = state
        for step in range(1, 9):
            state = body._step_prepared(state, decay, injected)
            projected = body.output_projection(state)
            hidden = model.coda(projected)
            hidden = model.norm(hidden)
            if model.config.logit_rescale:
                hidden = hidden * model.config.n_embd**-0.5
            logits = F.linear(hidden[:, -1], model.lm_head.weight)
            delta = state - previous
            result[step] = {
                "loss": float(F.cross_entropy(logits.float(), targets[:, -1])),
                "state_rms": rms(state),
                "delta_rms": rms(delta),
                "delta_to_state": rms(delta) / max(rms(state), 1e-12),
                "cosine_to_previous": float(
                    F.cosine_similarity(
                        state.float().flatten(1),
                        previous.float().flatten(1),
                    ).mean()
                ),
            }
            previous = state
    return result


def parcae_probe(model: RTM1Lite) -> dict:
    injection = model.loop_body.injection
    with torch.inference_mode():
        dt = F.softplus(injection.dt_bias.float())
        decay = torch.exp(-dt * torch.exp(injection.A_log.float()))
        identity = torch.eye(injection.B.shape[0], dtype=torch.float32)
        output_identity = torch.eye(
            model.loop_body.output_projection.weight.shape[0],
            dtype=torch.float32,
        )
        return {
            "decay_mean": float(decay.mean()),
            "decay_min": float(decay.min()),
            "decay_max": float(decay.max()),
            "dt_bias_rms": rms(injection.dt_bias),
            "A_log_rms": rms(injection.A_log),
            "B_delta_identity_rms": rms(injection.B.float() - identity),
            "output_projection_delta_identity_rms": rms(
                model.loop_body.output_projection.weight.float() - output_identity
            ),
        }


def gradient_probe(model: RTM1Lite, inputs: torch.Tensor, targets: torch.Tensor) -> dict:
    model.zero_grad(set_to_none=True)
    logits = model.forward_last_logits(inputs, loop_steps=2)
    loss = F.cross_entropy(logits.float(), targets[:, -1])
    loss.backward()
    groups: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if name == "emb.weight":
            group = "embedding"
        elif name.startswith("prelude."):
            group = "prelude"
        elif name.startswith("loop_body.body."):
            group = "loop_body"
        elif name.startswith("loop_body."):
            group = "parcae_controls"
        elif name.startswith("coda."):
            group = "coda"
        else:
            group = "output_or_interface"
        groups[group].append((parameter.detach().float().reshape(-1), parameter.grad.detach().float().reshape(-1)))
    result = {"loss": float(loss.detach())}
    for group, pairs in groups.items():
        weights = torch.cat([pair[0] for pair in pairs])
        grads = torch.cat([pair[1] for pair in pairs])
        result[group] = {
            "parameter_rms": rms(weights),
            "gradient_rms": rms(grads),
            "gradient_norm": float(torch.linalg.vector_norm(grads)),
            "numel": grads.numel(),
        }
    model.zero_grad(set_to_none=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(16)

    source_config = load_config(args.config)
    config = replace(source_config, backend="torch", ctx_len=64)
    model = RTM1Lite(config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    step = checkpoint["step"]
    del checkpoint
    model.eval()

    dataset = LocalParquetChunks(
        config.corpus_paths,
        config.tokenizer,
        64,
        split="validation",
        validation_rows=config.corpus_validation_rows,
        eod_token=config.corpus_eod_token,
        seed=config.corpus_seed,
        corpus_token_counts=config.corpus_token_counts,
    )
    examples = list(islice(dataset, 16))
    inputs = torch.stack([example[0] for example in examples])
    targets = torch.stack([example[1] for example in examples])

    with torch.inference_mode():
        loop_losses = {
            steps: final_loss(model, inputs, targets, steps)
            for steps in (1, 2, 3, 4, 6, 8)
        }
        contexts = context_probe(model, inputs, targets)
        branches = branch_probe(model, inputs[:2])
        loops = loop_probe(model, inputs[:2], targets[:2])
        parcae = parcae_probe(model)
    gradients = gradient_probe(model, inputs[:1, :32], targets[:1, :32])
    print(
        json.dumps(
            {
                "checkpoint_step": step,
                "loop_final_token_losses": loop_losses,
                "context_final_token_losses": contexts,
                "branch_probe": branches,
                "loop_probe": loops,
                "parcae_probe": parcae,
                "gradient_probe": gradients,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
