#!/usr/bin/env python3
"""Surgically convert a 65K RTM checkpoint into a resumable 32K checkpoint.

The surgery contract is:

* backbone weights are copied exactly;
* ``emb.weight`` and ``lm_head.weight`` use the supplied new-id -> old-id map;
* AdamW/MuonSphere state for backbone parameters is transferred by parameter
  name, not by accidental integer optimizer IDs;
* embedding/head optimizer state is reset, including FP32 Adam masters;
* optional new vocabulary rows are initialized from explicitly supplied source
  component rows and start with reset optimizer state.

The source RTM-1.1-XL checkpoint contains a real hybrid MuonSphere/AdamW state,
so this script preserves it instead of producing an inference-only checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

# Support direct execution from the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.rtm1.config import load_config
from research.rtm1.model import RTM1Lite
from research.rtm1.optim import FP32MasterAdamW, build_optimizer


VOCAB_PARAMETER_NAMES = {"emb.weight", "lm_head.weight"}


def _clone(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone(item) for item in value)
    return copy.deepcopy(value)


def _optimizer_id_to_name(optimizer: torch.optim.Optimizer, model: torch.nn.Module) -> dict[int, str]:
    """Map serialized optimizer IDs to model parameter names."""
    names = dict(model.named_parameters())
    state = optimizer.state_dict()
    result: dict[int, str] = {}
    if isinstance(optimizer, FP32MasterAdamW):
        model_parameter_to_name = {id(parameter): name for name, parameter in model.named_parameters()}
        master_to_name = {
            id(master): model_parameter_to_name[id(model_parameter)]
            for model_parameter, master in zip(optimizer.model_parameters, optimizer.master_parameters, strict=True)
        }
        for state_group, live_group in zip(state["param_groups"], optimizer.param_groups, strict=True):
            for serialized_id, master in zip(state_group["params"], live_group["params"], strict=True):
                try:
                    result[int(serialized_id)] = master_to_name[id(master)]
                except KeyError as exc:
                    raise RuntimeError("AdamW master parameter is not aligned with model parameters") from exc
        return result

    for state_group, live_group in zip(state["param_groups"], optimizer.param_groups, strict=True):
        for serialized_id, parameter in zip(state_group["params"], live_group["params"], strict=True):
            try:
                result[int(serialized_id)] = next(name for name, value in names.items() if value is parameter)
            except StopIteration as exc:
                raise RuntimeError("optimizer parameter is not present in model.named_parameters()") from exc
    return result


def _name_to_optimizer_state(optimizer_state: dict[str, Any], id_to_name: dict[int, str]) -> dict[str, dict[str, Any]]:
    return {
        id_to_name[int(parameter_id)]: value
        for parameter_id, value in optimizer_state.get("state", {}).items()
        if int(parameter_id) in id_to_name
    }


def _remap_vocab_rows(
    source_state: dict[str, torch.Tensor],
    mapping: list[int | None],
    new_token_components: dict[int, list[int]],
) -> dict[str, torch.Tensor]:
    source_vocab = int(source_state["emb.weight"].shape[0])
    if source_state["lm_head.weight"].shape[0] != source_vocab:
        raise ValueError("embedding and LM head source vocabularies differ")
    valid_old_ids = [old_id for old_id in mapping if old_id is not None]
    if len(valid_old_ids) != len(set(valid_old_ids)):
        raise ValueError("vocabulary mapping contains duplicate old IDs")
    if any(old_id < 0 or old_id >= source_vocab for old_id in valid_old_ids):
        raise ValueError("vocabulary mapping contains an out-of-range old ID")

    result = dict(source_state)
    for parameter_name in VOCAB_PARAMETER_NAMES:
        source = source_state[parameter_name]
        rows: list[torch.Tensor] = []
        for new_id, old_id in enumerate(mapping):
            if old_id is not None:
                rows.append(source[old_id].detach().clone())
                continue
            component_ids = new_token_components.get(new_id)
            if not component_ids:
                raise ValueError(f"new token {new_id} has no source component IDs")
            if any(component < 0 or component >= source_vocab for component in component_ids):
                raise ValueError(f"new token {new_id} has an out-of-range component ID")
            rows.append(source[torch.tensor(component_ids, dtype=torch.long)].mean(dim=0))
        result[parameter_name] = torch.stack(rows, dim=0)
    return result


def _transfer_optimizer_partition(
    source_optimizer: dict[str, Any],
    target_optimizer: dict[str, Any],
    source_id_to_name: dict[int, str],
    target_id_to_name: dict[int, str],
    *,
    source_master_by_name: dict[str, torch.Tensor] | None = None,
    target_master_by_name: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    source_states = _name_to_optimizer_state(source_optimizer, source_id_to_name)
    transferred = 0
    reset = 0
    transferred_names: list[str] = []
    reset_names: list[str] = []
    output = _clone(target_optimizer)
    output["state"] = {}
    for target_id, name in target_id_to_name.items():
        if name in VOCAB_PARAMETER_NAMES:
            reset += 1
            reset_names.append(name)
            continue
        if name not in source_states:
            reset += 1
            reset_names.append(name)
            continue
        output["state"][int(target_id)] = _clone(source_states[name])
        transferred += 1
        transferred_names.append(name)

    # Keep the source scheduler/optimizer hyperparameters and step counters,
    # while replacing the parameter ID lists with the target optimizer's IDs.
    if len(source_optimizer.get("param_groups", [])) != len(output.get("param_groups", [])):
        raise ValueError("source and target optimizer group counts differ")
    for source_group, target_group in zip(source_optimizer["param_groups"], output["param_groups"], strict=True):
        target_params = target_group["params"]
        target_group.clear()
        target_group.update(_clone(source_group))
        target_group["params"] = target_params

    if source_master_by_name is not None and target_master_by_name is not None:
        masters = []
        for name, target_master in target_master_by_name.items():
            if name in VOCAB_PARAMETER_NAMES or name not in source_master_by_name:
                masters.append(target_master.detach().clone())
            else:
                masters.append(source_master_by_name[name].detach().clone())
        output["fp32_master_parameters"] = masters

    return output, {
        "transferred": transferred,
        "reset": reset,
        "transferred_names": transferred_names,
        "reset_names": reset_names,
    }


def _adam_master_by_name(optimizer: FP32MasterAdamW, model: torch.nn.Module) -> dict[str, torch.Tensor]:
    model_parameter_to_name = {id(parameter): name for name, parameter in model.named_parameters()}
    return {
        model_parameter_to_name[id(model_parameter)]: master.detach().clone()
        for model_parameter, master in zip(optimizer.model_parameters, optimizer.master_parameters, strict=True)
    }


def _build_model(config_path: Path | Any, state: dict[str, torch.Tensor] | None = None) -> RTM1Lite:
    config = config_path if not isinstance(config_path, (str, Path)) else load_config(config_path)
    model = RTM1Lite(config).to(dtype=torch.bfloat16, device="cpu")
    if state is not None:
        missing, unexpected = model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"model state mismatch: missing={missing}, unexpected={unexpected}")
    return model


def _load_mapping(path: Path) -> list[int | None]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "new_id_to_old_id" not in manifest:
        raise ValueError(f"mapping has no new_id_to_old_id: {path}")
    mapping: list[int | None] = []
    for item in manifest["new_id_to_old_id"]:
        if item is None:
            mapping.append(None)
        else:
            mapping.append(int(item))
    return mapping


def _load_components(path: Path | None) -> dict[int, list[int]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {int(key): [int(value) for value in values] for key, values in payload.items()}


def surgery(
    *,
    source_checkpoint: Path,
    source_config_path: Path,
    target_config_path: Path,
    mapping_path: Path,
    output_dir: Path,
    new_token_components_path: Path | None,
) -> None:
    source_checkpoint_payload = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(source_checkpoint_payload, dict) or "model" not in source_checkpoint_payload:
        raise ValueError("source checkpoint must contain a model state")
    source_model_state = source_checkpoint_payload["model"]
    source_config = load_config(source_config_path)
    target_config = load_config(target_config_path)
    mapping = _load_mapping(mapping_path)
    components = _load_components(new_token_components_path)
    if len(mapping) != target_config.vocab_size:
        raise ValueError(f"mapping length {len(mapping)} != target vocab {target_config.vocab_size}")
    if int(source_model_state["emb.weight"].shape[0]) != source_config.vocab_size:
        raise ValueError("source checkpoint/model config vocab mismatch")

    target_model_state = _remap_vocab_rows(source_model_state, mapping, components)
    source_model = _build_model(source_config, source_model_state)
    target_model = _build_model(target_config, target_model_state)

    # The model architecture is unchanged apart from vocabulary rows.  This
    # assertion is the guard that prevents accidental partial backbone copy.
    backbone_names = [name for name in source_model_state if name not in VOCAB_PARAMETER_NAMES]
    for name in backbone_names:
        if not torch.equal(source_model_state[name], target_model_state[name]):
            raise AssertionError(f"backbone weight changed during surgery: {name}")

    source_optimizer_wrapper = build_optimizer(source_model, source_config)
    target_optimizer_wrapper = build_optimizer(target_model, target_config)
    source_optimizer_state = source_checkpoint_payload.get("optimizer")
    if source_optimizer_state is None:
        raise ValueError("source checkpoint has no optimizer state to inherit")

    target_optimizer_state: dict[str, Any] = {}
    transfer_report: dict[str, Any] = {"partitions": {}}
    for partition in ("matrix", "adamw"):
        source_optimizer = getattr(source_optimizer_wrapper, f"{partition}_optimizer")
        target_optimizer = getattr(target_optimizer_wrapper, f"{partition}_optimizer")
        if source_optimizer is None or target_optimizer is None:
            if source_optimizer is not None or target_optimizer is not None:
                raise ValueError(f"optimizer partition mismatch: {partition}")
            target_optimizer_state[partition] = None
            continue
        source_id_to_name = _optimizer_id_to_name(source_optimizer, source_model)
        target_id_to_name = _optimizer_id_to_name(target_optimizer, target_model)
        source_dict = source_optimizer_state.get(partition)
        if source_dict is None:
            raise ValueError(f"source optimizer missing partition: {partition}")
        target_dict = target_optimizer.state_dict()
        kwargs: dict[str, Any] = {}
        if partition == "adamw" and isinstance(source_optimizer, FP32MasterAdamW) and isinstance(target_optimizer, FP32MasterAdamW):
            kwargs = {
                "source_master_by_name": _adam_master_by_name(source_optimizer, source_model),
                "target_master_by_name": _adam_master_by_name(target_optimizer, target_model),
            }
        transferred, counts = _transfer_optimizer_partition(
            source_dict,
            target_dict,
            source_id_to_name,
            target_id_to_name,
            **kwargs,
        )
        target_optimizer_state[partition] = transferred
        transfer_report["partitions"][partition] = counts

    target_checkpoint = {
        "step": source_checkpoint_payload.get("step", 0),
        "epoch": source_checkpoint_payload.get("epoch", 0),
        "batches_in_epoch": (
            source_checkpoint_payload.get("batches_in_epoch", 0)
            if source_checkpoint_payload.get("batch_size", target_config.batch_size) == target_config.batch_size
            else 0
        ),
        "batch_size": target_config.batch_size,
        "model": target_model_state,
        "optimizer": target_optimizer_state,
        "python_rng": source_checkpoint_payload.get("python_rng"),
        "torch_rng": source_checkpoint_payload.get("torch_rng"),
        "loader_rng": source_checkpoint_payload.get("loader_rng"),
        "cuda_rng": source_checkpoint_payload.get("cuda_rng"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "latest.pt"
    torch.save(target_checkpoint, checkpoint_path)

    target_config_payload = json.loads(target_config_path.read_text(encoding="utf-8"))
    target_config_payload["checkpoint_dir"] = str(output_dir)
    target_config_payload["auto_resume"] = True
    source_batch_size = source_checkpoint_payload.get("batch_size", target_config.batch_size)
    batch_size_changed = source_batch_size != target_config.batch_size
    if batch_size_changed:
        # The trainer cannot resume an epoch-bounded run with a changed
        # batch-size.  Continue by global step from a clean data epoch.
        target_config_payload["max_epochs"] = 0
    (output_dir / "config.json").write_text(json.dumps(target_config_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "checkpoint_kind": "resumable_vocab_surgery",
        "source_checkpoint": str(source_checkpoint),
        "source_config": str(source_config_path),
        "target_config": str(target_config_path),
        "output_checkpoint": str(checkpoint_path),
        "source_step": source_checkpoint_payload.get("step", 0),
        "source_batch_size": source_batch_size,
        "target_batch_size": target_config.batch_size,
        "batch_size_changed": batch_size_changed,
        "data_resume_policy": "clean_epoch_boundary" if batch_size_changed else "exact_within_epoch_offset",
        "source_vocab_size": source_config.vocab_size,
        "target_vocab_size": target_config.vocab_size,
        "mapping_path": str(mapping_path),
        "mapping_sha256": hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
        "new_token_ids": [index for index, old_id in enumerate(mapping) if old_id is None],
        "new_token_components_path": str(new_token_components_path) if new_token_components_path else None,
        "parameter_policy": {
            "backbone_weights": "direct_copy",
            "embedding_weights": "mapped_rows",
            "lm_head_weights": "mapped_rows",
            "new_token_weights": "mean_of_explicit_components",
            "backbone_optimizer_state": "name_matched_copy",
            "embedding_optimizer_state": "reset",
            "lm_head_optimizer_state": "reset",
            "new_token_optimizer_state": "reset",
        },
        "transfer_report": transfer_report,
        "model_parameter_elements": sum(value.numel() for value in target_model_state.values()),
    }
    (output_dir / "surgery_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--new-token-components", type=Path, default=None)
    args = parser.parse_args()
    surgery(
        source_checkpoint=args.source_checkpoint,
        source_config_path=args.source_config,
        target_config_path=args.target_config,
        mapping_path=args.mapping,
        output_dir=args.output_dir,
        new_token_components_path=args.new_token_components,
    )


if __name__ == "__main__":
    main()
