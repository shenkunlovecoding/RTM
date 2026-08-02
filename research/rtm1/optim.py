from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from research.rwkv7_reference.optimizers import StagedMuonSphere
from research.rwkv7_reference.optimizers.matrix_groups import (
    iter_atomic_matrix_specs,
    view_atomic_matrix,
)
from research.rwkv7_reference.optimizers.muonsphere_kernels import (
    cached_power_iteration,
)


class FP32MasterAdamW:
    """Run AdamW on persistent FP32 masters while the model keeps BF16 weights."""

    def __init__(
        self,
        parameter_groups: list[dict],
        *,
        betas: tuple[float, float],
        eps: float,
        profile_ranges: bool = False,
    ) -> None:
        self.profile_ranges = profile_ranges
        self.model_parameters: list[torch.nn.Parameter] = []
        self.master_parameters: list[torch.nn.Parameter] = []
        master_groups: list[dict] = []
        for group in parameter_groups:
            model_group = list(group["params"])
            master_group = [
                torch.nn.Parameter(parameter.detach().float().clone(), requires_grad=True)
                for parameter in model_group
            ]
            self.model_parameters.extend(model_group)
            self.master_parameters.extend(master_group)
            master_groups.append({**group, "params": master_group})
        self.optimizer = torch.optim.AdamW(master_groups, betas=betas, eps=eps)

    @property
    def param_groups(self) -> list[dict]:
        return self.optimizer.param_groups

    @property
    def state(self) -> dict:
        return self.optimizer.state

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.model_parameters:
            parameter.grad = None if set_to_none else torch.zeros_like(parameter)
        self.optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        if self.profile_ranges:
            with torch.profiler.record_function("optim/adamw_grad_to_master"):
                for model_parameter, master_parameter in zip(
                    self.model_parameters,
                    self.master_parameters,
                    strict=True,
                ):
                    master_parameter.grad = (
                        None
                        if model_parameter.grad is None
                        else model_parameter.grad.detach().float()
                    )
            with torch.profiler.record_function("optim/adamw_kernel"):
                self.optimizer.step()
            with torch.profiler.record_function("optim/adamw_master_to_model"):
                for model_parameter, master_parameter in zip(
                    self.model_parameters,
                    self.master_parameters,
                    strict=True,
                ):
                    model_parameter.copy_(master_parameter.to(dtype=model_parameter.dtype))
            return
        for model_parameter, master_parameter in zip(
            self.model_parameters,
            self.master_parameters,
            strict=True,
        ):
            master_parameter.grad = (
                None
                if model_parameter.grad is None
                else model_parameter.grad.detach().float()
            )
        self.optimizer.step()
        for model_parameter, master_parameter in zip(
            self.model_parameters,
            self.master_parameters,
            strict=True,
        ):
            model_parameter.copy_(master_parameter.to(dtype=model_parameter.dtype))

    def state_dict(self) -> dict:
        state = self.optimizer.state_dict()
        state["fp32_master_parameters"] = [
            parameter.detach() for parameter in self.master_parameters
        ]
        return state

    def load_state_dict(self, state: dict) -> None:
        state = dict(state)
        saved_masters = state.pop("fp32_master_parameters", None)
        self.optimizer.load_state_dict(state)
        if saved_masters is None:
            # Legacy checkpoints only contain rounded model weights.  Start
            # masters from those values, while retaining the loaded moments.
            sources = self.model_parameters
        else:
            if len(saved_masters) != len(self.master_parameters):
                raise ValueError("FP32 AdamW master-parameter count mismatch")
            sources = saved_masters
        with torch.no_grad():
            for master, source in zip(
                self.master_parameters,
                sources,
                strict=True,
            ):
                master.copy_(source.to(device=master.device, dtype=torch.float32))
        # Old direct-BF16 AdamW checkpoints carry BF16 moments.  PyTorch
        # normally casts optimizer state to the parameter dtype on load, but
        # make the invariant explicit for checkpoint compatibility.
        for optimizer_state in self.optimizer.state.values():
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in optimizer_state:
                    optimizer_state[key] = optimizer_state[key].float()


@dataclass
class DualOptimizer:
    """Owns the MuonSphere and AdamW partitions and steps both exactly once."""

    matrix_optimizer: torch.optim.Optimizer | None
    adamw_optimizer: torch.optim.AdamW | FP32MasterAdamW
    profile_ranges: bool = False

    def set_profile_ranges(self, enabled: bool) -> None:
        self.profile_ranges = enabled
        if self.matrix_optimizer is not None:
            setattr(self.matrix_optimizer, "profile_ranges", enabled)
        if isinstance(self.adamw_optimizer, FP32MasterAdamW):
            self.adamw_optimizer.profile_ranges = enabled

    def zero_grad(self) -> None:
        if self.matrix_optimizer is not None:
            self.matrix_optimizer.zero_grad(set_to_none=True)
        self.adamw_optimizer.zero_grad(set_to_none=True)

    def step(self) -> None:
        if self.profile_ranges:
            if self.matrix_optimizer is not None:
                with torch.profiler.record_function("optim/matrix_step"):
                    self.matrix_optimizer.step()
            with torch.profiler.record_function("optim/adamw_step"):
                self.adamw_optimizer.step()
            return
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


def _lr_role(names: list[str]) -> str:
    """Classify an AdamW group for post-vocabulary-surgery LR recovery."""
    vocab_names = {"emb.weight", "lm_head.weight"}
    has_vocab = any(name in vocab_names for name in names)
    has_backbone = any(name not in vocab_names for name in names)
    if has_vocab and has_backbone:
        return "mixed"
    return "vocab" if has_vocab else "backbone"


def _adam_groups(
    named_params: list[tuple[str, torch.nn.Parameter]],
    lr: float,
    weight_decay: float,
    attnres_lr: float | None = None,
    attnres_weight_decay: float | None = None,
) -> list[dict]:
    no_decay: list[tuple[str, torch.nn.Parameter]] = []
    decay: list[tuple[str, torch.nn.Parameter]] = []
    double_lr: list[tuple[str, torch.nn.Parameter]] = []
    attnres: list[tuple[str, torch.nn.Parameter]] = []
    for name, param in named_params:
        if not param.requires_grad:
            continue
        if name.startswith("attnres."):
            attnres.append((name, param))
        elif "att.w0" in name:
            double_lr.append((name, param))
        elif (
            param.ndim >= 2
            and name.endswith(".weight")
            and not name.startswith("loop_body.output_projection.")
            and weight_decay > 0
        ):
            decay.append((name, param))
        else:
            no_decay.append((name, param))

    def make_group(
        items: list[tuple[str, torch.nn.Parameter]],
        *,
        group_lr: float,
        group_weight_decay: float,
        lr_scale: float,
    ) -> dict:
        return {
            "params": [param for _name, param in items],
            "lr": group_lr,
            "weight_decay": group_weight_decay,
            "lr_scale": lr_scale,
            "lr_role": _lr_role([name for name, _param in items]),
        }

    groups = [make_group(no_decay, group_lr=lr, group_weight_decay=0.0, lr_scale=1.0)]
    if decay:
        groups.append(make_group(decay, group_lr=lr, group_weight_decay=weight_decay, lr_scale=1.0))
    if double_lr:
        groups.append(make_group(double_lr, group_lr=2.0 * lr, group_weight_decay=0.0, lr_scale=2.0))
    if attnres:
        effective_lr = lr if attnres_lr is None else attnres_lr
        groups.append(make_group(
            attnres,
            group_lr=effective_lr,
            group_weight_decay=0.0 if attnres_weight_decay is None else attnres_weight_decay,
            lr_scale=effective_lr / lr,
        ))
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


@torch.no_grad()
def _initial_spectral_radii(
    named_params: list[tuple[str, torch.nn.Parameter]],
    *,
    radius_scale: float,
    qkv_num_heads: int,
    steps: int,
) -> dict[str, float]:
    """Measure non-zero atomic matrices without changing their weights."""
    if steps < 1:
        raise ValueError("muon_initial_radius_steps must be positive")
    specs = iter_atomic_matrix_specs(
        named_params,
        radius_scale=radius_scale,
        split_qkv=True,
        qkv_num_heads=qkv_num_heads,
        split_gate_up=False,
        exclude_names=(),
    )
    radii: dict[str, float] = {}
    for spec in specs:
        weight = view_atomic_matrix(spec).detach().float()
        if not bool(weight.abs().max() > 0):
            continue
        u = torch.nn.functional.normalize(
            torch.randn(spec.shape[0], device=weight.device, dtype=torch.float32),
            dim=0,
        )
        v = torch.nn.functional.normalize(
            torch.randn(spec.shape[1], device=weight.device, dtype=torch.float32),
            dim=0,
        )
        sigma, _u, _v = cached_power_iteration(
            weight.unsqueeze(0),
            u.unsqueeze(0),
            v.unsqueeze(0),
            steps=steps,
            eps=1e-7,
        )
        radii[spec.name] = float(sigma.squeeze(0))
    return radii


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

    use_fp32_master = getattr(config, "optimizer_fp32_master", True)

    def adamw_for(named_params: list[tuple[str, torch.nn.Parameter]]):
        groups = _adam_groups(
            named_params,
            config.adamw_lr,
            config.weight_decay,
            config.attnres_lr,
            config.attnres_weight_decay,
        )
        needs_master = use_fp32_master and any(
            parameter.dtype != torch.float32
            for _name, parameter in named_params
        )
        if needs_master:
            return FP32MasterAdamW(
                groups,
                betas=(config.adamw_beta1, config.adamw_beta2),
                eps=config.adamw_eps,
            )
        return torch.optim.AdamW(
            groups,
            betas=(config.adamw_beta1, config.adamw_beta2),
            eps=config.adamw_eps,
        )

    adamw = adamw_for(adam_named)
    if config.optimizer.lower() == "adamw":
        # All parameters, including matrices, are explicitly handed to AdamW.
        adamw = adamw_for(named)
        return DualOptimizer(None, adamw)
    if config.optimizer.lower() not in {"muon", "muonsphere", "sso"}:
        raise ValueError(f"unknown optimizer: {config.optimizer}")
    sphere_lrs, cold_lrs = _calibrated_lrs(config)
    qkv_num_heads = getattr(config, "n_embd", 0) // getattr(config, "head_size", 1)
    radius_by_name = _initial_spectral_radii(
        matrix_named,
        radius_scale=config.muon_radius_scale,
        qkv_num_heads=qkv_num_heads,
        steps=getattr(config, "muon_initial_radius_steps", 32),
    )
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
        radius_by_name=radius_by_name,
        project_initial_weights=False,
        power_steps=1,
        correction_power_steps=getattr(config, "muon_correction_power_steps", 2),
        msign_method=getattr(config, "muon_msign_method", "polar_express"),
        use_compile=config.muon_use_compile,
        kernel_backend=getattr(config, "muon_kernel_backend", "torch"),
        matmul_precision=getattr(config, "muon_matmul_precision", "highest"),
        adamw_fallback=False,
        split_qkv=True,
        qkv_num_heads=qkv_num_heads,
        split_gate_up=False,
        exclude_names=(),
        use_fp32_master=use_fp32_master,
    )
    sphere.initialize_spectral_()
    return DualOptimizer(sphere, adamw)
