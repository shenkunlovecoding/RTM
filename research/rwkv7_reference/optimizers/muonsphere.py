from __future__ import annotations

# User-owned implementation migrated from
# /home/shenziqian666/work/sso-optimizer on 2026-07-25.

import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch.optim import Optimizer

from .muonsphere_kernels import (
    cached_power_iteration,
    compiled_lazy_muonsphere_group_step,
    compiled_muonsphere_group_step,
    compiled_muonsphere_group_step_with_sigma,
    lazy_muonsphere_group_step,
    muonsphere_group_step,
    muonsphere_group_step_with_sigma,
    ordinary_muon_group_step,
)
from .muonsphere_cuda import cuda_ext_muonsphere_group_step_with_sigma
from .muonsphere_triton import (
    is_triton_available,
    triton_muonsphere_group_step_with_sigma,
    triton_ordinary_muon_group_step,
)
from .matrix_groups import AtomicMatrixSpec, iter_atomic_matrix_specs, view_atomic_matrix

ROOT_SOLVER_CONTINUOUS_FEATURES = [
    "a",
    "b_norm",
    "c_norm",
    "residual_norm",
    "h0",
    "abs_h0",
    "shape_dout",
    "shape_din",
    "numel",
    "layer_id",
    "global_step",
    "seen_tokens",
    "radius_scale_c",
    "lr",
    "etaR",
    "radius_R",
    "radial_error_before",
    "power_iter_residual",
    "M_spectral_norm_approx",
    "M_stable_rank_approx",
    "u_alignment_cache",
    "v_alignment_cache",
]

ROOT_SOLVER_CATEGORICAL_FEATURES = ["module_type", "shape_key"]


class SpectralOptimizerBase(Optimizer):
    """Shared base for single-process spectral optimizers.

    The base owns parameter grouping, state buffers, spectral initialization,
    statistics, and the AdamW fallback. Its step implementation is the legacy
    lazy MuonSphere update used by LazyMuonSphere.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[tuple[str, torch.nn.Parameter]],
        *,
        lr: float = 1e-2,
        momentum: float = 0.95,
        radius_scale: float = 2.0,
        radius_by_name: dict[str, float] | None = None,
        power_steps: int = 2,
        correction_power_steps: int = 4,
        spectral_update_interval: int = 4,
        lazy_retraction: bool = False,
        msign_method: str = "polar_express",
        msign_steps: int | None = None,
        nesterov: bool = True,
        use_compile: bool = True,
        adamw_fallback: bool = True,
        fallback_betas: tuple[float, float] = (0.9, 0.95),
        fallback_eps: float = 1e-8,
        fallback_weight_decay: float = 0.1,
        split_qkv: bool = True,
        qkv_num_heads: int | None = None,
        qkv_num_kv_heads: int | None = None,
        split_gate_up: bool = True,
        include_names: tuple[str, ...] = (),
        exclude_names: tuple[str, ...] = ("embed", "emb", "lm_head", "norm", "bias"),
        use_fp32_master: bool = True,
        kernel_backend: str = "torch",
        matmul_precision: str = "highest",
        eps: float = 1e-7,
    ) -> None:
        if spectral_update_interval < 1:
            raise ValueError("spectral_update_interval must be >= 1")
        if kernel_backend not in {"torch", "triton", "cuda_ext"}:
            raise ValueError("kernel_backend must be 'torch', 'triton', or 'cuda_ext'")
        if kernel_backend in {"triton", "cuda_ext"} and not is_triton_available():
            raise RuntimeError(f"kernel_backend='{kernel_backend}' requires the triton package")
        if matmul_precision not in {"highest", "high", "medium"}:
            raise ValueError(
                "matmul_precision must be 'highest', 'high', or 'medium'"
            )
        named_params = self._coerce_named_parameters(params)
        if (
            kernel_backend == "cuda_ext"
            and not use_fp32_master
            and any(param.dtype != torch.float32 for _, param in named_params)
        ):
            raise ValueError(
                "kernel_backend='cuda_ext' requires FP32 parameters or use_fp32_master=True"
            )
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "radius_scale": radius_scale,
            "power_steps": power_steps,
            "correction_power_steps": correction_power_steps,
            "spectral_update_interval": spectral_update_interval,
            "lazy_retraction": lazy_retraction,
            "spectral_step": 0,
            "msign_method": msign_method,
            "msign_steps": msign_steps,
            "nesterov": nesterov,
            "use_compile": use_compile,
            "adamw_fallback": adamw_fallback,
            "fallback_betas": fallback_betas,
            "fallback_eps": fallback_eps,
            "fallback_weight_decay": fallback_weight_decay,
            "use_fp32_master": use_fp32_master,
            "kernel_backend": kernel_backend,
            "matmul_precision": matmul_precision,
            "eps": eps,
        }
        super().__init__([p for _, p in named_params], defaults)
        self.specs = iter_atomic_matrix_specs(
            named_params,
            radius_scale=radius_scale,
            radius_by_name=radius_by_name,
            split_qkv=split_qkv,
            qkv_num_heads=qkv_num_heads,
            qkv_num_kv_heads=qkv_num_kv_heads,
            split_gate_up=split_gate_up,
            include_names=include_names,
            exclude_names=exclude_names,
        )
        self._specs_by_shape: dict[tuple[torch.device, torch.dtype, tuple[int, int]], list[AtomicMatrixSpec]] = defaultdict(list)
        self._sphere_param_ids = {id(spec.param) for spec in self.specs}
        for spec in self.specs:
            self._specs_by_shape[(spec.param.device, spec.param.dtype, spec.shape)].append(spec)
        self._batch_buffers = self._make_batch_buffers()
        self.reset_stats()

    def _make_batch_buffers(self) -> dict[tuple[torch.device, torch.dtype, tuple[int, int]], dict[str, torch.Tensor]]:
        buffers: dict[tuple[torch.device, torch.dtype, tuple[int, int]], dict[str, torch.Tensor]] = {}
        for key, specs in self._specs_by_shape.items():
            device, dtype, shape = key
            optimizer_dtype = (
                torch.float32
                if self.defaults["use_fp32_master"] and dtype != torch.float32
                else dtype
            )
            count = len(specs)
            dout, din = shape
            buffers[key] = {
                "weights": torch.empty((count, dout, din), device=device, dtype=optimizer_dtype),
                "grads": torch.empty((count, dout, din), device=device, dtype=optimizer_dtype),
                "momenta": torch.empty((count, dout, din), device=device, dtype=optimizer_dtype),
                "u": torch.empty((count, dout), device=device, dtype=torch.float32),
                "v": torch.empty((count, din), device=device, dtype=torch.float32),
                "sigma": torch.empty((count,), device=device, dtype=torch.float32),
                "radii": torch.empty((count,), device=device, dtype=torch.float32),
                "tangent_error": torch.empty((count,), device=device, dtype=torch.float32),
            }
        return buffers

    def reset_stats(self) -> None:
        self._stats_counts = {
            "num_spectral_params": len(self.specs),
            "num_retractions": 0,
            "num_power_iters": 0,
            "num_msign_calls": 0,
            "num_adaptive_corrections": 0,
        }
        self._stats_tensors: dict[torch.device, dict[str, torch.Tensor]] = {}
        self._h_pred_tensors: dict[torch.device, list[torch.Tensor]] = defaultdict(list)

    def _device_stats(self, device: torch.device) -> dict[str, torch.Tensor]:
        if device not in self._stats_tensors:
            self._stats_tensors[device] = {
                "radial_error_sum": torch.zeros((), device=device, dtype=torch.float32),
                "radial_error_max": torch.zeros((), device=device, dtype=torch.float32),
                "sigma_ratio_sum": torch.zeros((), device=device, dtype=torch.float32),
                "sigma_ratio_max": torch.zeros((), device=device, dtype=torch.float32),
                "sigma_ratio_count": torch.zeros((), device=device, dtype=torch.float32),
            }
        return self._stats_tensors[device]

    @torch.no_grad()
    def _record_sigma_stats(self, sigma: torch.Tensor, radii: torch.Tensor) -> None:
        if sigma.numel() == 0:
            return
        ratios = sigma.float() / radii.float().clamp_min(self.defaults["eps"])
        radial_error = (ratios - 1.0).abs()
        stats = self._device_stats(sigma.device)
        stats["radial_error_sum"].add_(radial_error.sum())
        stats["radial_error_max"].copy_(torch.maximum(stats["radial_error_max"], radial_error.max()))
        stats["sigma_ratio_sum"].add_(ratios.sum())
        stats["sigma_ratio_max"].copy_(torch.maximum(stats["sigma_ratio_max"], ratios.max()))
        stats["sigma_ratio_count"].add_(float(ratios.numel()))

    @torch.no_grad()
    def _record_h_pred_stats(self, h_pred: torch.Tensor) -> None:
        if h_pred.numel() == 0:
            return
        self._h_pred_tensors[h_pred.device].append(h_pred.float().abs().detach().clone())

    def get_stats(self, *, reset: bool = False) -> dict[str, float | int]:
        radial_error_sum = 0.0
        radial_error_max = 0.0
        sigma_ratio_sum = 0.0
        sigma_ratio_max = 0.0
        sigma_ratio_count = 0.0
        for stats in self._stats_tensors.values():
            radial_error_sum += float(stats["radial_error_sum"].detach().cpu())
            radial_error_max = max(radial_error_max, float(stats["radial_error_max"].detach().cpu()))
            sigma_ratio_sum += float(stats["sigma_ratio_sum"].detach().cpu())
            sigma_ratio_max = max(sigma_ratio_max, float(stats["sigma_ratio_max"].detach().cpu()))
            sigma_ratio_count += float(stats["sigma_ratio_count"].detach().cpu())

        result: dict[str, float | int] = dict(self._stats_counts)
        if sigma_ratio_count > 0:
            result["avg_radial_error"] = radial_error_sum / sigma_ratio_count
            result["max_radial_error"] = radial_error_max
            result["avg_sigma_over_radius"] = sigma_ratio_sum / sigma_ratio_count
            result["max_sigma_over_radius"] = sigma_ratio_max
        else:
            result["avg_radial_error"] = 0.0
            result["max_radial_error"] = 0.0
            result["avg_sigma_over_radius"] = 0.0
            result["max_sigma_over_radius"] = 0.0
        if any(values for values in self._h_pred_tensors.values()):
            chunks = [torch.cat(values) for values in self._h_pred_tensors.values() if values]
            h_pred = torch.cat([chunk.detach().cpu() for chunk in chunks])
            result["h_pred_p95"] = float(torch.quantile(h_pred, 0.95))
            result["h_pred_max"] = float(h_pred.max())
        if reset:
            self.reset_stats()
        return result

    def _parameter_master(self, parameter: torch.nn.Parameter) -> torch.Tensor:
        if not self.defaults["use_fp32_master"] or parameter.dtype == torch.float32:
            return parameter
        state = self.state[parameter]
        if "fp32_master_weight" not in state:
            state["fp32_master_weight"] = parameter.detach().float().clone()
        return state["fp32_master_weight"]

    def _weight_view(self, spec: AtomicMatrixSpec) -> torch.Tensor:
        return view_atomic_matrix(spec, self._parameter_master(spec.param))

    @torch.no_grad()
    def _store_weight(self, spec: AtomicMatrixSpec, value: torch.Tensor) -> None:
        master_view = self._weight_view(spec)
        master_view.copy_(value.to(dtype=master_view.dtype))
        view_atomic_matrix(spec).copy_(master_view.to(dtype=spec.param.dtype))

    @torch.no_grad()
    def _store_spectral_state(
        self,
        spec: AtomicMatrixSpec,
        momentum: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        sigma: torch.Tensor,
    ) -> None:
        """Update persistent spectral state without allocating clones each step."""
        state = self.state[spec.param]
        state[f"{spec.name}:momentum"].copy_(momentum)
        state[f"{spec.name}:u"].copy_(u)
        state[f"{spec.name}:v"].copy_(v)
        state[f"{spec.name}:sigma"].copy_(sigma)

    def load_state_dict(self, state_dict: dict) -> None:
        # torch.optim.Optimizer normally casts floating state tensors to the
        # model-parameter dtype. Preserve optimizer-math tensors explicitly
        # when the forward weights are BF16.
        runtime_options = [
            {
                "kernel_backend": group["kernel_backend"],
                "matmul_precision": group["matmul_precision"],
            }
            for group in self.param_groups
        ]
        retained_state: list[tuple[torch.nn.Parameter, dict[str, torch.Tensor]]] = []
        for saved_group, current_group in zip(
            state_dict["param_groups"],
            self.param_groups,
            strict=True,
        ):
            for saved_id, parameter in zip(
                saved_group["params"],
                current_group["params"],
                strict=True,
            ):
                saved = state_dict["state"].get(saved_id, {})
                retained = {
                    key: value.detach().clone()
                    for key, value in saved.items()
                    if isinstance(value, torch.Tensor)
                    and (
                        key == "fp32_master_weight"
                        or key.endswith(
                            (
                                ":momentum",
                                ":u",
                                ":v",
                                ":sigma",
                                ":transition_radius",
                            )
                        )
                    )
                }
                retained_state.append((parameter, retained))
        super().load_state_dict(state_dict)
        for group, options in zip(
            self.param_groups,
            runtime_options,
            strict=True,
        ):
            # Kernel selection is a property of the current runtime, not of
            # the mathematical checkpoint.  This also keeps old checkpoints
            # that predate these fields loadable.
            group.update(options)
        for parameter, retained in retained_state:
            current = self.state[parameter]
            for key, value in retained.items():
                target_dtype = torch.float32
                if key.endswith(":momentum") and not self.defaults[
                    "use_fp32_master"
                ]:
                    target_dtype = parameter.dtype
                current[key] = value.to(device=parameter.device, dtype=target_dtype)

    @staticmethod
    def _coerce_named_parameters(
        params: Iterable[torch.nn.Parameter] | Iterable[tuple[str, torch.nn.Parameter]],
    ) -> list[tuple[str, torch.nn.Parameter]]:
        result: list[tuple[str, torch.nn.Parameter]] = []
        for idx, item in enumerate(params):
            if isinstance(item, tuple):
                name, param = item
                result.append((name, param))
            else:
                result.append((f"param_{idx}", item))
        return result

    @torch.no_grad()
    def initialize_spectral_(self) -> None:
        """Project all atomic matrices to their target spectral radius."""
        for spec in self.specs:
            w = self._weight_view(spec)
            u, v = self._initial_uv(spec)
            from .muonsphere_kernels import cached_power_iteration

            sigma, u, v = cached_power_iteration(w.float().unsqueeze(0), u.unsqueeze(0), v.unsqueeze(0), steps=8, eps=self.defaults["eps"])
            w.mul_(torch.as_tensor(spec.radius, device=w.device, dtype=torch.float32) / sigma.squeeze(0).to(w.device))
            view_atomic_matrix(spec).copy_(w.to(dtype=spec.param.dtype))
            state = self.state[spec.param]
            state[f"{spec.name}:u"] = u.squeeze(0).to(device=w.device)
            state[f"{spec.name}:v"] = v.squeeze(0).to(device=w.device)
            state[f"{spec.name}:sigma"] = sigma.squeeze(0).to(device=w.device)

    def _fill_common_batch(
        self,
        key: tuple[torch.device, torch.dtype, tuple[int, int]],
        specs: list[AtomicMatrixSpec],
        *,
        include_tangent_error: bool,
    ) -> tuple[dict[str, torch.Tensor], int]:
        buffers = self._batch_buffers[key]
        active_count = 0
        device = key[0]
        for spec in specs:
            if spec.param.grad is None:
                continue
            state = self.state[spec.param]
            w_view = self._weight_view(spec)
            momentum_key = f"{spec.name}:momentum"
            if momentum_key not in state:
                state[momentum_key] = torch.zeros_like(w_view)
            sigma = self._get_or_create_sigma(spec)
            u, v = self._get_or_create_uv(spec)

            buffers["weights"][active_count].copy_(w_view.detach())
            buffers["grads"][active_count].copy_(view_atomic_matrix(spec, spec.param.grad).detach())
            buffers["momenta"][active_count].copy_(state[momentum_key])
            buffers["u"][active_count].copy_(u)
            buffers["v"][active_count].copy_(v)
            buffers["sigma"][active_count].copy_(sigma)
            buffers["radii"][active_count].fill_(spec.radius)
            if include_tangent_error:
                error_key = f"{spec.name}:tangent_error"
                if error_key not in state:
                    state[error_key] = torch.zeros((), device=device, dtype=torch.float32)
                buffers["tangent_error"][active_count].copy_(state[error_key])
            active_count += 1
        return buffers, active_count

    def _active_specs(self, specs: list[AtomicMatrixSpec]) -> list[AtomicMatrixSpec]:
        return [spec for spec in specs if spec.param.grad is not None]

    @torch.no_grad()
    def step(self, closure=None):
        """Run one optimizer step under an optimizer-local GEMM precision mode."""
        target_precision = self.param_groups[0]["matmul_precision"]
        previous_precision = torch.get_float32_matmul_precision()
        if target_precision != previous_precision:
            torch.set_float32_matmul_precision(target_precision)
        try:
            return self._step_impl(closure)
        finally:
            if target_precision != previous_precision:
                torch.set_float32_matmul_precision(previous_precision)

    @torch.no_grad()
    def _step_impl(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        if not self.specs:
            if group["adamw_fallback"]:
                self._step_adamw_fallback(group)
            return loss

        run_spectral_update = group["spectral_step"] % group["spectral_update_interval"] == 0
        group["spectral_step"] += 1
        lr_tensor_cache: dict[torch.device, torch.Tensor] = {}
        beta_tensor_cache: dict[torch.device, torch.Tensor] = {}

        for (device, _dtype, shape), specs in self._specs_by_shape.items():
            active = [spec for spec in specs if spec.param.grad is not None]
            if not active:
                continue

            buffers, active_count = self._fill_common_batch((device, _dtype, shape), specs, include_tangent_error=False)
            weights = buffers["weights"][:active_count]
            grads = buffers["grads"][:active_count]
            momentum_batch = buffers["momenta"][:active_count]
            u_batch = buffers["u"][:active_count]
            v_batch = buffers["v"][:active_count]
            sigma_batch = buffers["sigma"][:active_count]
            radii_tensor = buffers["radii"][:active_count]

            if device not in lr_tensor_cache:
                lr_tensor_cache[device] = torch.tensor(group["lr"], device=device, dtype=torch.float32)
                beta_tensor_cache[device] = torch.tensor(group["momentum"], device=device, dtype=torch.float32)

            if run_spectral_update:
                self._stats_counts["num_retractions"] += active_count
                self._stats_counts["num_power_iters"] += active_count * group["correction_power_steps"]
                self._stats_counts["num_msign_calls"] += active_count
                if group["kernel_backend"] == "cuda_ext":
                    step_fn = cuda_ext_muonsphere_group_step_with_sigma
                elif group["kernel_backend"] == "triton":
                    step_fn = triton_muonsphere_group_step_with_sigma
                else:
                    step_fn = muonsphere_group_step_with_sigma
                kwargs = {
                    "power_steps": group["correction_power_steps"],
                    "msign_method": group["msign_method"],
                    "msign_steps": group["msign_steps"],
                    "eps": group["eps"],
                    "nesterov": group["nesterov"],
                }
                if group["use_compile"] and group["kernel_backend"] == "torch":
                    step_fn = compiled_muonsphere_group_step_with_sigma(**kwargs)
                    kwargs = {}
                next_weights, next_momenta, next_u, next_v, next_sigma = step_fn(
                    weights,
                    grads,
                    momentum_batch,
                    u_batch,
                    v_batch,
                    radii_tensor,
                    lr_tensor_cache[device],
                    beta_tensor_cache[device],
                    **kwargs,
                )
            else:
                if group["lazy_retraction"]:
                    self._stats_counts["num_retractions"] += active_count
                self._stats_counts["num_msign_calls"] += active_count
                step_fn = lazy_muonsphere_group_step
                kwargs = {
                    "msign_method": group["msign_method"],
                    "msign_steps": group["msign_steps"],
                    "eps": group["eps"],
                    "nesterov": group["nesterov"],
                }
                if group["use_compile"]:
                    step_fn = compiled_lazy_muonsphere_group_step(**kwargs)
                    kwargs = {}
                next_weights, next_momenta = step_fn(
                    weights,
                    grads,
                    momentum_batch,
                    sigma_batch if group["lazy_retraction"] else radii_tensor,
                    radii_tensor,
                    lr_tensor_cache[device],
                    beta_tensor_cache[device],
                    **kwargs,
                )
                next_u = u_batch
                next_v = v_batch
                next_sigma = sigma_batch

            for idx, spec in enumerate(active):
                self._store_weight(spec, next_weights[idx])
                state = self.state[spec.param]
                state[f"{spec.name}:momentum"].copy_(next_momenta[idx])
                state[f"{spec.name}:u"] = next_u[idx].detach().clone()
                state[f"{spec.name}:v"] = next_v[idx].detach().clone()
                state[f"{spec.name}:sigma"] = next_sigma[idx].detach().clone()
            if run_spectral_update:
                self._record_sigma_stats(next_sigma, radii_tensor)

        if group["adamw_fallback"]:
            self._step_adamw_fallback(group)

        return loss

    @torch.no_grad()
    def _step_adamw_fallback(self, group: dict) -> None:
        lr = group["lr"]
        beta1, beta2 = group["fallback_betas"]
        eps = group["fallback_eps"]
        weight_decay = group["fallback_weight_decay"]
        for param in group["params"]:
            if id(param) in self._sphere_param_ids or param.grad is None:
                continue
            grad = param.grad
            if grad.is_sparse:
                raise RuntimeError("MuonSphere AdamW fallback does not support sparse gradients")
            state = self.state[param]
            if "fallback_step" not in state:
                state["fallback_step"] = torch.zeros((), device=param.device, dtype=torch.float32)
                state["fallback_exp_avg"] = torch.zeros_like(param)
                state["fallback_exp_avg_sq"] = torch.zeros_like(param)

            exp_avg = state["fallback_exp_avg"]
            exp_avg_sq = state["fallback_exp_avg_sq"]
            state["fallback_step"].add_(1)

            if weight_decay != 0:
                param.mul_(1.0 - lr * weight_decay)

            exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            beta1_tensor = torch.tensor(beta1, device=param.device, dtype=torch.float32)
            beta2_tensor = torch.tensor(beta2, device=param.device, dtype=torch.float32)
            bias_correction1 = 1.0 - torch.pow(beta1_tensor, state["fallback_step"])
            bias_correction2 = 1.0 - torch.pow(beta2_tensor, state["fallback_step"])
            step_size = torch.tensor(lr, device=param.device, dtype=torch.float32) / bias_correction1
            denom = exp_avg_sq.sqrt() / bias_correction2.sqrt() + eps
            param.add_(exp_avg / denom * -step_size.to(dtype=param.dtype))

    def _initial_uv(self, spec: AtomicMatrixSpec) -> tuple[torch.Tensor, torch.Tensor]:
        dout, din = spec.shape
        device = spec.param.device
        u = torch.randn(dout, device=device, dtype=torch.float32)
        v = torch.randn(din, device=device, dtype=torch.float32)
        return torch.nn.functional.normalize(u, dim=0), torch.nn.functional.normalize(v, dim=0)

    def _get_or_create_uv(self, spec: AtomicMatrixSpec) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.state[spec.param]
        u_key = f"{spec.name}:u"
        v_key = f"{spec.name}:v"
        if u_key not in state or v_key not in state:
            state[u_key], state[v_key] = self._initial_uv(spec)
        return state[u_key], state[v_key]

    def _get_or_create_sigma(self, spec: AtomicMatrixSpec) -> torch.Tensor:
        state = self.state[spec.param]
        sigma_key = f"{spec.name}:sigma"
        if sigma_key not in state:
            state[sigma_key] = torch.as_tensor(spec.radius, device=spec.param.device, dtype=torch.float32)
        return state[sigma_key]


class LazyMuonSphere(SpectralOptimizerBase):
    """MuonSphere with periodic spectral retraction.

    This is the previous MuonSphere behavior: expensive power-iteration
    retraction runs every ``spectral_update_interval`` steps, while intermediate
    steps use the cached radius/sigma path.
    """


class MuonSphere(LazyMuonSphere):
    """MuonSphere with spectral retraction on every optimizer step."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[tuple[str, torch.nn.Parameter]],
        *,
        power_steps: int = 2,
        correction_power_steps: int | None = None,
        spectral_update_interval: int = 1,
        lazy_retraction: bool = False,
        **kwargs,
    ) -> None:
        if spectral_update_interval != 1:
            raise ValueError("MuonSphere performs spectral retraction every step; use LazyMuonSphere for periodic updates")
        if lazy_retraction:
            raise ValueError("MuonSphere does not support lazy_retraction=True; use LazyMuonSphere for lazy retraction")
        super().__init__(
            params,
            power_steps=power_steps,
            correction_power_steps=power_steps if correction_power_steps is None else correction_power_steps,
            spectral_update_interval=1,
            lazy_retraction=False,
            **kwargs,
        )


class StagedMuonSphere(MuonSphere):
    """Warm zero-init matrices with Muon, then retract them onto the sphere."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[tuple[str, torch.nn.Parameter]],
        *,
        lr_by_module: dict[str, float] | None = None,
        cold_lr: float = 1e-4,
        cold_lr_by_module: dict[str, float] | None = None,
        cold_weight_decay: float = 0.1,
        sphere_threshold: float = 0.05,
        transition_steps: int = 256,
        project_initial_weights: bool = True,
        **kwargs,
    ) -> None:
        if not 0.0 < sphere_threshold <= 1.0:
            raise ValueError("sphere_threshold must be in (0, 1]")
        if transition_steps < 1:
            raise ValueError("transition_steps must be positive")
        base_lr = float(kwargs.get("lr", 1e-2))
        self._lr_scales = self._relative_scales(lr_by_module, base_lr)
        self._cold_lr_scales = self._relative_scales(cold_lr_by_module, base_lr)
        self._cold_default_scale = cold_lr / base_lr
        self._cold_weight_decay = cold_weight_decay
        self._sphere_threshold = sphere_threshold
        self._transition_steps = transition_steps
        self._project_initial_weights = project_initial_weights
        super().__init__(params, **kwargs)
        self._phase_cache: dict[str, int] = {}
        self._transition_step_cache: dict[str, int] = {}
        self._transition_radius_cache: dict[str, float] = {}
        for spec in self.specs:
            phase = 0 if bool(view_atomic_matrix(spec).detach().abs().max() == 0) else 2
            self._phase_cache[spec.name] = phase
            self.state[spec.param][f"{spec.name}:sphere_phase"] = torch.tensor(
                phase, device=spec.param.device, dtype=torch.int64
            )

    @staticmethod
    def _relative_scales(values: dict[str, float] | None, base_lr: float) -> dict[str, float]:
        if not values:
            return {}
        return {name: float(value) / base_lr for name, value in values.items()}

    @staticmethod
    def _lookup_scale(name: str, values: dict[str, float], default: float) -> float:
        matches = [
            (prefix, scale)
            for prefix, scale in values.items()
            if prefix == "default" or name.startswith(prefix)
        ]
        if not matches:
            return default
        return max(matches, key=lambda item: len(item[0]) if item[0] != "default" else -1)[1]

    def reset_stats(self) -> None:
        super().reset_stats()
        self._stats_counts["num_cold_muon_updates"] = 0
        self._stats_counts["num_sphere_transitions"] = 0
        self._stats_counts["num_transition_updates"] = 0

    @torch.no_grad()
    def initialize_spectral_(self) -> None:
        """Project only non-zero matrices before the first training batch."""
        for spec in self.specs:
            if self._phase(spec) == 0:
                continue
            weight = self._weight_view(spec)
            u, v = self._initial_uv(spec)
            sigma, u, v = cached_power_iteration(
                weight.float().unsqueeze(0),
                u.unsqueeze(0),
                v.unsqueeze(0),
                steps=8,
                eps=self.defaults["eps"],
            )
            if self._project_initial_weights:
                weight.mul_(
                    torch.as_tensor(spec.radius, device=weight.device, dtype=torch.float32)
                    / sigma.squeeze(0).to(weight.device)
                )
                view_atomic_matrix(spec).copy_(weight.to(dtype=spec.param.dtype))
            state = self.state[spec.param]
            state[f"{spec.name}:u"] = u.squeeze(0).to(device=weight.device)
            state[f"{spec.name}:v"] = v.squeeze(0).to(device=weight.device)
            state[f"{spec.name}:sigma"] = (
                torch.as_tensor(
                    spec.radius, device=weight.device, dtype=torch.float32
                )
                if self._project_initial_weights
                else sigma.squeeze(0).to(device=weight.device, dtype=torch.float32)
            )

    def _phase(self, spec: AtomicMatrixSpec) -> int:
        if spec.name in self._phase_cache:
            return self._phase_cache[spec.name]
        state = self.state[spec.param]
        key = f"{spec.name}:sphere_phase"
        if key not in state:
            initial_phase = 0 if bool(view_atomic_matrix(spec).detach().abs().max() == 0) else 2
            state[key] = torch.tensor(initial_phase, device=spec.param.device, dtype=torch.int64)
        self._phase_cache[spec.name] = int(state[key])
        return self._phase_cache[spec.name]

    def _set_phase(self, spec: AtomicMatrixSpec, phase: int) -> None:
        self._phase_cache[spec.name] = phase
        self.state[spec.param][f"{spec.name}:sphere_phase"].fill_(phase)

    def _effective_radius(self, spec: AtomicMatrixSpec) -> float:
        if self._phase(spec) != 1:
            return spec.radius
        start = self._transition_radius_cache[spec.name]
        step = self._transition_step_cache[spec.name] + 1
        fraction = min(1.0, step / self._transition_steps)
        return start + fraction * (spec.radius - start)

    def _advance_transition(self, spec: AtomicMatrixSpec) -> None:
        if self._phase(spec) != 1:
            return
        state = self.state[spec.param]
        step = self._transition_step_cache[spec.name] + 1
        self._transition_step_cache[spec.name] = step
        state[f"{spec.name}:transition_step"].fill_(step)
        self._stats_counts["num_transition_updates"] += 1
        if step >= self._transition_steps:
            self._set_phase(spec, 2)

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        self._phase_cache.clear()
        self._transition_step_cache.clear()
        self._transition_radius_cache.clear()
        for spec in self.specs:
            state = self.state[spec.param]
            phase = int(state.get(f"{spec.name}:sphere_phase", torch.tensor(2)))
            self._phase_cache[spec.name] = phase
            if phase == 1:
                self._transition_step_cache[spec.name] = int(state[f"{spec.name}:transition_step"])
                self._transition_radius_cache[spec.name] = float(state[f"{spec.name}:transition_radius"])

    def get_stats(self, *, reset: bool = False) -> dict[str, float | int]:
        result = super().get_stats(reset=False)
        phases = [self._phase(spec) for spec in self.specs]
        result["cold_specs"] = sum(phase == 0 for phase in phases)
        result["transition_specs"] = sum(phase == 1 for phase in phases)
        result["sphere_specs"] = sum(phase == 2 for phase in phases)
        if reset:
            self.reset_stats()
        return result

    @torch.no_grad()
    def _step_impl(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        group["spectral_step"] += 1
        beta = torch.tensor(group["momentum"], dtype=torch.float32)
        pending_cold_specs: list[AtomicMatrixSpec] = []
        pending_cold_sigmas: list[torch.Tensor] = []
        for key, specs in self._specs_by_shape.items():
            active = [spec for spec in specs if spec.param.grad is not None]
            if not active:
                continue
            cold_specs = [spec for spec in active if self._phase(spec) == 0]
            sphere_specs = [spec for spec in active if self._phase(spec) != 0]

            if cold_specs:
                buffers, count = self._fill_common_batch(key, cold_specs, include_tangent_error=False)
                weights = buffers["weights"][:count]
                lrs = torch.tensor(
                    [
                        float(group["lr"])
                        * self._lookup_scale(spec.name, self._cold_lr_scales, self._cold_default_scale)
                        for spec in cold_specs
                    ],
                    device=weights.device,
                    dtype=torch.float32,
                )
                ordinary_step_fn = (
                    triton_ordinary_muon_group_step
                    if group["kernel_backend"] in {"triton", "cuda_ext"}
                    else ordinary_muon_group_step
                )
                if getattr(self, "profile_ranges", False):
                    with torch.profiler.record_function("muon/cold_update"):
                        next_w, next_m, next_u, next_v, next_sigma = ordinary_step_fn(
                            weights,
                            buffers["grads"][:count],
                            buffers["momenta"][:count],
                            buffers["u"][:count],
                            buffers["v"][:count],
                            lrs,
                            beta.to(weights.device),
                            # The MuonSphere paper recipe is decay-free for matrix
                            # parameters; AdamW fallback parameters keep their own WD.
                            weight_decay=0.0,
                            msign_method=group["msign_method"],
                            msign_steps=group["msign_steps"],
                            power_steps=group["correction_power_steps"],
                            eps=group["eps"],
                            nesterov=group["nesterov"],
                        )
                else:
                    next_w, next_m, next_u, next_v, next_sigma = ordinary_step_fn(
                        weights,
                        buffers["grads"][:count],
                        buffers["momenta"][:count],
                        buffers["u"][:count],
                        buffers["v"][:count],
                        lrs,
                        beta.to(weights.device),
                        weight_decay=0.0,
                        msign_method=group["msign_method"],
                        msign_steps=group["msign_steps"],
                        power_steps=group["correction_power_steps"],
                        eps=group["eps"],
                        nesterov=group["nesterov"],
                    )
                self._stats_counts["num_cold_muon_updates"] += count
                self._stats_counts["num_msign_calls"] += count
                self._stats_counts["num_power_iters"] += count * group["correction_power_steps"]
                if getattr(self, "profile_ranges", False):
                    with torch.profiler.record_function("muon/cold_store_master"):
                        for index, spec in enumerate(cold_specs):
                            self._store_weight(spec, next_w[index])
                            self._store_spectral_state(
                                spec,
                                next_m[index],
                                next_u[index],
                                next_v[index],
                                next_sigma[index],
                            )
                else:
                    for index, spec in enumerate(cold_specs):
                        self._store_weight(spec, next_w[index])
                        self._store_spectral_state(
                            spec,
                            next_m[index],
                            next_u[index],
                            next_v[index],
                            next_sigma[index],
                        )
                pending_cold_specs.extend(cold_specs)
                pending_cold_sigmas.append(next_sigma.detach())

            if sphere_specs:
                buffers, count = self._fill_common_batch(key, sphere_specs, include_tangent_error=False)
                weights = buffers["weights"][:count]
                radii = torch.tensor(
                    [self._effective_radius(spec) for spec in sphere_specs],
                    device=weights.device,
                    dtype=torch.float32,
                )
                lrs = torch.tensor(
                    [
                        float(group["lr"]) * self._lookup_scale(spec.name, self._lr_scales, 1.0)
                        for spec in sphere_specs
                    ],
                    device=weights.device,
                    dtype=torch.float32,
                )
                if group["kernel_backend"] == "cuda_ext":
                    sphere_step_fn = cuda_ext_muonsphere_group_step_with_sigma
                elif group["kernel_backend"] == "triton":
                    sphere_step_fn = triton_muonsphere_group_step_with_sigma
                else:
                    sphere_step_fn = muonsphere_group_step_with_sigma
                if getattr(self, "profile_ranges", False):
                    with torch.profiler.record_function("muon/sphere_update_retract"):
                        next_w, next_m, next_u, next_v, next_sigma = sphere_step_fn(
                            weights,
                            buffers["grads"][:count],
                            buffers["momenta"][:count],
                            buffers["u"][:count],
                            buffers["v"][:count],
                            radii,
                            lrs,
                            beta.to(weights.device),
                            power_steps=group["correction_power_steps"],
                            msign_method=group["msign_method"],
                            msign_steps=group["msign_steps"],
                            eps=group["eps"],
                            nesterov=group["nesterov"],
                        )
                else:
                    next_w, next_m, next_u, next_v, next_sigma = sphere_step_fn(
                        weights,
                        buffers["grads"][:count],
                        buffers["momenta"][:count],
                        buffers["u"][:count],
                        buffers["v"][:count],
                        radii,
                        lrs,
                        beta.to(weights.device),
                        power_steps=group["correction_power_steps"],
                        msign_method=group["msign_method"],
                        msign_steps=group["msign_steps"],
                        eps=group["eps"],
                        nesterov=group["nesterov"],
                    )
                self._stats_counts["num_retractions"] += count
                self._stats_counts["num_power_iters"] += count * group["correction_power_steps"]
                self._stats_counts["num_msign_calls"] += count
                self._record_sigma_stats(next_sigma, radii)
                if getattr(self, "profile_ranges", False):
                    with torch.profiler.record_function("muon/sphere_store_master"):
                        for index, spec in enumerate(sphere_specs):
                            self._store_weight(spec, next_w[index])
                            self._store_spectral_state(
                                spec,
                                next_m[index],
                                next_u[index],
                                next_v[index],
                                next_sigma[index],
                            )
                            self._advance_transition(spec)
                else:
                    for index, spec in enumerate(sphere_specs):
                        self._store_weight(spec, next_w[index])
                        self._store_spectral_state(
                            spec,
                            next_m[index],
                            next_u[index],
                            next_v[index],
                            next_sigma[index],
                        )
                        self._advance_transition(spec)
        if pending_cold_specs:
            # Cold matrices belong to disjoint shape groups, so their phase
            # decisions have no same-step dependencies.  Transfer all sigma
            # scalars together to avoid one host synchronization per shape.
            if getattr(self, "profile_ranges", False):
                with torch.profiler.record_function("muon/cold_phase_host_sync"):
                    sigma_values = torch.cat(pending_cold_sigmas).cpu().tolist()
            else:
                sigma_values = torch.cat(pending_cold_sigmas).cpu().tolist()
            for spec, sigma_value in zip(
                pending_cold_specs,
                sigma_values,
                strict=True,
            ):
                if sigma_value < self._sphere_threshold * spec.radius:
                    continue
                self._set_phase(spec, 1)
                self._transition_radius_cache[spec.name] = sigma_value
                self._transition_step_cache[spec.name] = 0
                state = self.state[spec.param]
                state[f"{spec.name}:transition_radius"] = state[
                    f"{spec.name}:sigma"
                ].detach().clone()
                state[f"{spec.name}:transition_step"] = torch.zeros(
                    (), device=spec.param.device, dtype=torch.int64
                )
                self._stats_counts["num_sphere_transitions"] += 1
        return loss
