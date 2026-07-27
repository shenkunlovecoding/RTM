from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from research.rwkv7_reference.optimizers import StagedMuonSphere


@dataclass
class DualOptimizer:
    """Owns the MuonSphere and AdamW partitions and steps both exactly once."""

    matrix_optimizer: torch.optim.Optimizer | None
    adamw_optimizer: torch.optim.AdamW

    def zero_grad(self) -> None:
        if self.matrix_optimizer is not None:
            self.matrix_optimizer.zero_grad(set_to_none=True)
        self.adamw_optimizer.zero_grad(set_to_none=True)

    def step(self) -> None:
        if self.matrix_optimizer is not None:
            self.matrix_optimizer.step()
        self.adamw_optimizer.step()

    def state_dict(self) -> dict:
        return {
            "matrix": None if self.matrix_optimizer is None else self.matrix_optimizer.state_dict(),
            "adamw": self.adamw_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        if self.matrix_optimizer is not None and state["matrix"] is not None:
            self.matrix_optimizer.load_state_dict(state["matrix"])
        self.adamw_optimizer.load_state_dict(state["adamw"])


def _adam_groups(named_params: list[tuple[str, torch.nn.Parameter]], lr: float, weight_decay: float) -> list[dict]:
    no_decay: list[torch.nn.Parameter] = []
    decay: list[torch.nn.Parameter] = []
    double_lr: list[torch.nn.Parameter] = []
    for name, param in named_params:
        if not param.requires_grad:
            continue
        if "att.w0" in name:
            double_lr.append(param)
        elif (
            param.ndim >= 2
            and name.endswith(".weight")
            and not name.startswith("loop_body.output_projection.")
            and weight_decay > 0
        ):
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [{"params": no_decay, "lr": lr, "weight_decay": 0.0, "lr_scale": 1.0}]
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay, "lr_scale": 1.0})
    if double_lr:
        groups.append({"params": double_lr, "lr": 2.0 * lr, "weight_decay": 0.0, "lr_scale": 2.0})
    return groups


def is_muon_matrix(name: str, param: torch.nn.Parameter) -> bool:
    """Use one shared partition rule for training and RMS calibration."""
    return (
        param.ndim == 2
        and name not in {"emb.weight", "lm_head.weight"}
        and not name.endswith("att.r_k")
        and not name.startswith("engrams.")
        # Parcae A/B/C are control-system parameters and stay on AdamW.
        and not name.startswith("loop_body.injection.")
        and not name.startswith("loop_body.output_projection.")
    )


def optimizer_module(name: str) -> str:
    if name.startswith("prelude."):
        return "prelude"
    if name.startswith("loop_body.body."):
        return "loop_body"
    if name.startswith("coda."):
        return "coda"
    return "default"


def _calibrated_lrs(config) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    sphere_lrs = config.muon_module_lrs
    cold_lrs = config.cold_muon_module_lrs
    if config.optimizer_calibration_path is None:
        return sphere_lrs, cold_lrs
    path = Path(config.optimizer_calibration_path)
    if not path.exists():
        raise FileNotFoundError(f"optimizer calibration does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_signature = {
        "n_embd": config.n_embd,
        "base_ffn": config.base_ffn,
        "taper_front": config.taper_front,
        "taper_back": config.taper_back,
        "parcae_mean_recurrence": config.parcae_mean_recurrence,
        "parcae_mean_backprop_depth": config.parcae_mean_backprop_depth,
        "muon_radius_scale": config.muon_radius_scale,
    }
    if payload.get("model_signature") != expected_signature:
        raise ValueError(
            f"optimizer calibration model signature mismatch: expected {expected_signature}, "
            f"got {payload.get('model_signature')}"
        )
    sphere_lrs = sphere_lrs or payload.get("recommended_muonsphere_lr_by_module")
    cold_lrs = cold_lrs or payload.get("recommended_cold_muon_lr_by_module")
    if not sphere_lrs or not cold_lrs:
        raise ValueError(f"optimizer calibration is missing module-wise LR maps: {path}")
    return sphere_lrs, cold_lrs


def build_optimizer(model: torch.nn.Module, config) -> DualOptimizer:
    named = list(model.named_parameters())
    matrix_named: list[tuple[str, torch.nn.Parameter]] = []
    adam_named: list[tuple[str, torch.nn.Parameter]] = []
    for name, param in named:
        if not param.requires_grad:
            continue
        is_matrix = is_muon_matrix(name, param)
        (matrix_named if config.optimizer.lower() in {"muon", "muonsphere", "sso"} and is_matrix else adam_named).append((name, param))

    adamw = torch.optim.AdamW(
        _adam_groups(adam_named, config.adamw_lr, config.weight_decay),
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    if config.optimizer.lower() == "adamw":
        # All parameters, including matrices, are explicitly handed to AdamW.
        adamw = torch.optim.AdamW(_adam_groups(named, config.adamw_lr, config.weight_decay), betas=(0.9, 0.95), eps=1e-8)
        return DualOptimizer(None, adamw)
    if config.optimizer.lower() not in {"muon", "muonsphere", "sso"}:
        raise ValueError(f"unknown optimizer: {config.optimizer}")
    sphere_lrs, cold_lrs = _calibrated_lrs(config)
    qkv_num_heads = getattr(config, "n_embd", 0) // getattr(config, "head_size", 1)
    sphere = StagedMuonSphere(
        matrix_named,
        lr=config.muon_lr,
        lr_by_module=sphere_lrs,
        cold_lr=config.cold_muon_lr,
        cold_lr_by_module=cold_lrs,
        cold_weight_decay=0.0,
        sphere_threshold=config.cold_muon_sphere_threshold,
        transition_steps=config.cold_muon_transition_steps,
        momentum=0.95,
        radius_scale=config.muon_radius_scale,
        power_steps=1,
        correction_power_steps=getattr(config, "muon_correction_power_steps", 2),
        msign_method=getattr(config, "muon_msign_method", "polar_express"),
        use_compile=False,
        adamw_fallback=False,
        split_qkv=True,
        qkv_num_heads=qkv_num_heads,
        split_gate_up=False,
        exclude_names=(),
    )
    sphere.initialize_spectral_()
    return DualOptimizer(sphere, adamw)
