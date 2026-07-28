from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt
from typing import Iterable

import torch


@dataclass(frozen=True)
class AtomicMatrixSpec:
    name: str
    param: torch.nn.Parameter
    path: tuple[int, ...]
    shape: tuple[int, int]
    radius: float


def _is_qkv_name(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in ("qkv", "query_key_value", "wqkv", "c_attn"))


def _is_gate_up_name(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in ("gate_up", "gateup", "w1_w3", "up_gate"))


def _radius(dout: int, din: int, radius_scale: float) -> float:
    return radius_scale * sqrt(dout / din)


def iter_atomic_matrix_specs(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    *,
    radius_scale: float = 2.0,
    radius_by_name: dict[str, float] | None = None,
    split_qkv: bool = True,
    qkv_num_heads: int | None = None,
    qkv_num_kv_heads: int | None = None,
    split_gate_up: bool = True,
    include_names: tuple[str, ...] = (),
    exclude_names: tuple[str, ...] = (),
) -> list[AtomicMatrixSpec]:
    specs: list[AtomicMatrixSpec] = []
    for name, param in named_parameters:
        if not param.requires_grad or param.ndim != 2:
            continue
        if exclude_names and any(token in name for token in exclude_names):
            continue
        if include_names and not any(token in name for token in include_names):
            continue

        rows, cols = param.shape
        if split_qkv and qkv_num_heads and _is_qkv_name(name):
            if qkv_num_kv_heads is None and rows % (3 * qkv_num_heads) == 0:
                head_dim = rows // (3 * qkv_num_heads)
                for proj in range(3):
                    for head in range(qkv_num_heads):
                        specs.append(
                            AtomicMatrixSpec(
                                name=f"{name}.qkv{proj}.h{head}",
                                param=param,
                                path=(proj, head),
                                shape=(head_dim, cols),
                                radius=_radius(head_dim, cols, radius_scale),
                            )
                        )
                continue

            if qkv_num_kv_heads is not None:
                denom = qkv_num_heads + 2 * qkv_num_kv_heads
                if rows % denom == 0:
                    head_dim = rows // denom
                    offset = 0
                    for head in range(qkv_num_heads):
                        specs.append(
                            AtomicMatrixSpec(
                                name=f"{name}.q.h{head}",
                                param=param,
                                path=(offset + head,),
                                shape=(head_dim, cols),
                                radius=_radius(head_dim, cols, radius_scale),
                            )
                        )
                    offset += qkv_num_heads
                    for proj_name in ("k", "v"):
                        for head in range(qkv_num_kv_heads):
                            specs.append(
                                AtomicMatrixSpec(
                                    name=f"{name}.{proj_name}.h{head}",
                                    param=param,
                                    path=(offset + head,),
                                    shape=(head_dim, cols),
                                    radius=_radius(head_dim, cols, radius_scale),
                                )
                            )
                        offset += qkv_num_kv_heads
                    continue

        if split_gate_up and _is_gate_up_name(name) and rows % 2 == 0:
            half = rows // 2
            for part in range(2):
                specs.append(
                    AtomicMatrixSpec(
                        name=f"{name}.part{part}",
                        param=param,
                        path=(part,),
                        shape=(half, cols),
                        radius=_radius(half, cols, radius_scale),
                    )
                )
            continue

        specs.append(
            AtomicMatrixSpec(
                name=name,
                param=param,
                path=(),
                shape=(rows, cols),
                radius=_radius(rows, cols, radius_scale),
            )
        )
    if radius_by_name:
        specs = [
            replace(spec, radius=radius_by_name.get(spec.name, spec.radius))
            for spec in specs
        ]
    return specs


def view_atomic_matrix(spec: AtomicMatrixSpec, tensor: torch.Tensor | None = None) -> torch.Tensor:
    base = spec.param if tensor is None else tensor
    if len(spec.path) == 0:
        return base
    if len(spec.path) == 1:
        idx = spec.path[0]
        rows = spec.shape[0]
        return base.narrow(0, idx * rows, rows)
    proj, head = spec.path
    rows = spec.shape[0]
    if base.shape[0] == 3 * rows * (base.shape[0] // (3 * rows)):
        start = (proj * (base.shape[0] // (3 * rows)) + head) * rows
    else:
        start = head * rows
    return base.narrow(0, start, rows)
