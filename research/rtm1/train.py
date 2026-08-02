from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import load_config
from .data import HFDatasetChunks, LocalParquetChunks, TextChunks
from .losses import CausalLMLoss
from .model import RTM1Lite
from .optim import build_optimizer
from .tokenization import make_tokenizer, validate_tokenizer_vocab_size


def _checkpoint_state(
    model,
    optimizer,
    step: int,
    epoch: int,
    batches_in_epoch: int,
    loader_generator: torch.Generator,
    batch_size: int,
    grad_accum: int,
) -> dict:
    state = {
        "step": step,
        "epoch": epoch,
        "batches_in_epoch": batches_in_epoch,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "loader_rng": loader_generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    return state


def _save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _update_latest(source: Path, latest: Path) -> None:
    """Atomically point latest at an immutable step checkpoint."""
    temporary = latest.with_suffix(".link.tmp")
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
    except OSError:
        shutil.copyfile(source, temporary)
    temporary.replace(latest)


def _save_training_checkpoint(
    checkpoint_dir: Path,
    state: dict,
    step: int,
    *,
    model_only_history: bool = False,
) -> Path:
    step_path = checkpoint_dir / f"step_{step:08d}.pt"
    if model_only_history:
        _save_checkpoint(step_path, {"step": step, "model": state["model"]})
        # WSM history is deliberately lightweight, while latest.pt remains
        # the resumable training state with optimizer/RNG/data position.
        _save_checkpoint(checkpoint_dir / "latest.pt", state)
    else:
        _save_checkpoint(step_path, state)
        _update_latest(step_path, checkpoint_dir / "latest.pt")
    return step_path


def _prune_training_checkpoints(checkpoint_dir: Path, keep: int) -> None:
    if keep <= 0:
        return
    paths = sorted(checkpoint_dir.glob("step_*.pt"))
    for path in paths[:-keep]:
        path.unlink()


def _learning_rate_scale(step: int, config) -> float:
    if config.lr_warmup_steps > 0 and step < config.lr_warmup_steps:
        return (step + 1) / config.lr_warmup_steps
    if config.lr_schedule == "constant":
        return 1.0
    if config.lr_schedule == "wsd":
        decay_start = getattr(config, "wsd_decay_start_step", None)
        decay_steps = int(getattr(config, "wsd_decay_steps", 0))
        if decay_start is None:
            decay_steps = decay_steps or max(1, config.max_steps // 5)
            decay_start = config.max_steps - decay_steps
        decay_start = int(decay_start)
        decay_steps = decay_steps or max(1, config.max_steps - decay_start)
        if step < decay_start:
            return 1.0
        # The first decay step still uses the peak LR; the last optimizer
        # update (max_steps - 1) reaches the configured floor exactly.
        progress = min(1.0, max(0.0, (step - decay_start) / max(1, decay_steps - 1)))
        decay_type = getattr(config, "wsd_decay_type", "1sqrt").lower()
        if decay_type == "linear":
            shape = 1.0 - progress
        elif decay_type == "cosine":
            shape = 0.5 * (1.0 + math.cos(math.pi * progress))
        elif decay_type in {"1sqrt", "inverse_sqrt", "inverse-sqrt"}:
            shape = 1.0 - math.sqrt(progress)
        else:
            raise ValueError("wsd_decay_type must be 'linear', 'cosine', or '1sqrt'")
        final_ratio = float(getattr(config, "wsd_final_lr_ratio", 0.0))
        return final_ratio + (1.0 - final_ratio) * shape
    if config.lr_schedule != "cosine":
        raise ValueError("lr_schedule must be 'constant', 'cosine', or 'wsd'")
    decay_steps = max(1, config.max_steps - config.lr_warmup_steps)
    progress = min(1.0, max(0.0, (step - config.lr_warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_lr_ratio + (1.0 - config.min_lr_ratio) * cosine


def _interface_recovery_scales(step: int, config) -> tuple[float, float, str]:
    """Return (backbone scale, vocabulary scale, stage) for surgery recovery."""
    if not getattr(config, "interface_recovery_enabled", False):
        return 1.0, 1.0, "disabled"

    stage1_steps = max(0, int(getattr(config, "interface_recovery_stage1_steps", 0)))
    stage2_steps = max(0, int(getattr(config, "interface_recovery_stage2_steps", 0)))
    backbone_start = float(getattr(config, "interface_recovery_backbone_start_scale", 0.1))
    backbone_stage1_end = float(getattr(config, "interface_recovery_backbone_stage1_end_scale", 0.3))
    backbone_stage2_end = float(getattr(config, "interface_recovery_backbone_stage2_end_scale", 1.0))
    vocab_start = float(getattr(config, "interface_recovery_vocab_start_scale", 0.3))
    vocab_stage1_end = float(getattr(config, "interface_recovery_vocab_stage1_end_scale", 1.0))

    def lerp(start: float, end: float, position: int, duration: int) -> float:
        if duration <= 0:
            return end
        fraction = min(1.0, max(0.0, position / duration))
        return start + (end - start) * fraction

    if step < stage1_steps:
        return (
            lerp(backbone_start, backbone_stage1_end, step, stage1_steps),
            lerp(vocab_start, vocab_stage1_end, step, stage1_steps),
            "interface",
        )
    if step < stage1_steps + stage2_steps:
        return (
            lerp(backbone_stage1_end, backbone_stage2_end, step - stage1_steps, stage2_steps),
            vocab_stage1_end,
            "joint",
        )
    return backbone_stage2_end, vocab_stage1_end, "normal"


def _set_learning_rate(
    optimizer,
    config,
    scale: float,
    backbone_scale: float = 1.0,
    vocab_scale: float = 1.0,
) -> None:
    """Apply global and post-surgery role multipliers to optimizer groups."""
    if optimizer.matrix_optimizer is not None:
        for group in optimizer.matrix_optimizer.param_groups:
            group["lr"] = config.muon_lr * backbone_scale * scale
    for group in optimizer.adamw_optimizer.param_groups:
        role_scale = vocab_scale if group.get("lr_role") == "vocab" else backbone_scale
        group["lr"] = config.adamw_lr * group.get("lr_scale", 1.0) * role_scale * scale


def _restore_optimizer_lr_roles(optimizer, model) -> None:
    """Reattach role metadata after loading old checkpoints without that key."""
    vocab_names = {"emb.weight", "lm_head.weight"}
    model_name_by_id = {id(parameter): name for name, parameter in model.named_parameters()}
    adamw = optimizer.adamw_optimizer
    if hasattr(adamw, "master_parameters"):
        master_name_by_id = {
            id(master): model_name_by_id[id(model_parameter)]
            for model_parameter, master in zip(adamw.model_parameters, adamw.master_parameters, strict=True)
        }
    else:
        master_name_by_id = model_name_by_id
    for group in adamw.param_groups:
        names = [master_name_by_id[id(parameter)] for parameter in group["params"] if id(parameter) in master_name_by_id]
        has_vocab = any(name in vocab_names for name in names)
        has_backbone = any(name not in vocab_names for name in names)
        group["lr_role"] = "mixed" if has_vocab and has_backbone else ("vocab" if has_vocab else "backbone")


def _reset_training_rng(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _wsm_merge_weights(count: int, method: str) -> list[float]:
    if count < 1:
        raise ValueError("WSM requires at least one checkpoint")
    if method == "mean":
        return [1.0 / count] * count
    if method == "1sqrt":
        # Theorem 3.1 in WSM maps a monotonically decreasing synthetic
        # gradient-decay sequence w_i to checkpoint weights c_j.  Use the
        # 1-sqrt cooldown w(x)=1-sqrt(x), with x spanning the merge window.
        if count == 1:
            return [1.0]
        intervals = count - 1
        if intervals == 1:
            return [0.0, 1.0]
        decay = [1.0 - math.sqrt(index / (intervals - 1)) for index in range(intervals)]
        weights = [1.0 - decay[0]]
        weights.extend(decay[index] - decay[index + 1] for index in range(intervals - 1))
        weights.append(decay[-1])
        total = sum(weights)
        return [max(0.0, value / total) for value in weights]
    raise ValueError(f"unknown WSM merge method: {method}")


def _merge_checkpoints(paths: list[Path], output: Path, method: str) -> None:
    """Merge model weights only; optimizer/RNG state remains tied to latest.pt."""
    weights = _wsm_merge_weights(len(paths), method)
    merged: dict[str, torch.Tensor] = {}
    for path, weight in zip(paths, weights):
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
        for name, tensor in state.items():
            if not torch.is_floating_point(tensor):
                merged[name] = tensor.clone()
                continue
            contribution = tensor.float() * weight
            merged[name] = contribution if name not in merged else merged[name] + contribution
    latest_state = torch.load(paths[-1], map_location="cpu", weights_only=False)
    for name, tensor in merged.items():
        reference = latest_state["model"][name]
        merged[name] = tensor.to(dtype=reference.dtype)
    _save_checkpoint(output, {"step": latest_state["step"], "model": merged, "merge_method": method, "source_checkpoints": [str(path) for path in paths]})


def _load_model_checkpoint_weights(model, path: Path) -> int:
    """Strictly load model-only weights without touching optimizer state."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    return int(state["step"])


def _cache_eval_batches(loader, count: int, pin_memory: bool) -> list[tuple[torch.Tensor, torch.Tensor]]:
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for inputs, targets in loader:
        if pin_memory:
            inputs, targets = inputs.pin_memory(), targets.pin_memory()
        batches.append((inputs, targets))
        if len(batches) >= count:
            break
    if not batches:
        raise RuntimeError("validation split produced no batches")
    return batches


def _take_accumulation_group(iterator, grad_accum: int) -> tuple[list, bool, float]:
    """Consume distinct physical batches for one optimizer update."""
    batches = []
    data_wait_seconds = 0.0
    exhausted = False
    for _ in range(grad_accum):
        started = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            data_wait_seconds += time.perf_counter() - started
            exhausted = True
            break
        data_wait_seconds += time.perf_counter() - started
        batches.append(batch)
    return batches, exhausted, data_wait_seconds


class _TrainingMetrics:
    """Aggregate low-overhead timing over one structured-log window."""

    _REGIONS = ("h2d", "fwd_bwd", "optimizer")

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._reset()

    def _reset(self) -> None:
        self.wall_started: float | None = None
        self.steps = 0
        self.tokens = 0
        self.microbatches = 0
        self.data_wait_seconds = 0.0
        self.cpu_region_seconds = {name: 0.0 for name in self._REGIONS}
        self.cuda_events = {name: [] for name in self._REGIONS}
        self.grad_norms: list[torch.Tensor] = []
        self.losses: list[torch.Tensor] = []
        self.active_sequence_steps = 0
        self.sequence_count = 0

    def begin_window(self) -> None:
        if self.wall_started is not None:
            return
        self.wall_started = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def start_region(self, name: str):
        if self.device.type == "cuda":
            started = torch.cuda.Event(enable_timing=True)
            started.record()
            return started
        return time.perf_counter()

    def stop_region(self, name: str, started) -> None:
        if self.device.type == "cuda":
            finished = torch.cuda.Event(enable_timing=True)
            finished.record()
            self.cuda_events[name].append((started, finished))
        else:
            self.cpu_region_seconds[name] += time.perf_counter() - started

    def record_data_wait(self, seconds: float) -> None:
        self.data_wait_seconds += seconds

    def record_step(
        self,
        *,
        tokens: int,
        microbatches: int,
        grad_norm: torch.Tensor,
        loss: torch.Tensor,
        active_sequence_steps: int,
        sequence_count: int,
    ) -> None:
        self.steps += 1
        self.tokens += tokens
        self.microbatches += microbatches
        self.grad_norms.append(grad_norm.detach())
        self.losses.append(loss.detach())
        self.active_sequence_steps += active_sequence_steps
        self.sequence_count += sequence_count

    def flush(self) -> dict[str, float | int]:
        if self.steps == 0 or self.wall_started is None:
            return {}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall_seconds = time.perf_counter() - self.wall_started
        region_ms = {}
        for name in self._REGIONS:
            if self.device.type == "cuda":
                region_ms[name] = sum(
                    started.elapsed_time(finished)
                    for started, finished in self.cuda_events[name]
                )
            else:
                region_ms[name] = self.cpu_region_seconds[name] * 1000.0
        payload: dict[str, float | int] = {
            "metric_window_steps": self.steps,
            "metric_window_tokens": self.tokens,
            "microbatches": self.microbatches,
            "data_wait_ms": self.data_wait_seconds * 1000.0,
            "h2d_ms": region_ms["h2d"],
            "fwd_bwd_ms": region_ms["fwd_bwd"],
            "optimizer_ms": region_ms["optimizer"],
            "window_wall_ms": wall_seconds * 1000.0,
            "step_ms": wall_seconds * 1000.0 / self.steps,
            "tokens_per_s": self.tokens / wall_seconds if wall_seconds > 0.0 else 0.0,
            "grad_norm": sum(float(value) for value in self.grad_norms) / len(self.grad_norms),
            "loss_window_mean": sum(float(value) for value in self.losses) / len(self.losses),
            "parcae_active_sequence_steps": self.active_sequence_steps,
            "parcae_full_batch_equivalent_steps": (
                self.active_sequence_steps / self.sequence_count
                if self.sequence_count > 0
                else 0.0
            ),
        }
        if self.device.type == "cuda":
            payload["peak_allocated_mib"] = torch.cuda.max_memory_allocated(self.device) / (1024**2)
            payload["peak_reserved_mib"] = torch.cuda.max_memory_reserved(self.device) / (1024**2)
        self._reset()
        return payload


class _ProfilerSession:
    """Delay a finite torch.profiler schedule until a logical training step."""

    def __init__(self, config, checkpoint_dir: Path, device: torch.device, logger) -> None:
        self.config = config
        self.device = device
        self.logger = logger
        output_dir = Path(config.profiler_output_dir)
        self.output_dir = output_dir if output_dir.is_absolute() else checkpoint_dir / output_dir
        self.profiler = None
        self.active = False
        self.finished = not config.profiler_enabled
        self.start_step: int | None = None
        self.last_completed_step: int | None = None
        self.profiled_steps = 0
        self.trace_index = 0

    def maybe_start(self, logical_step: int) -> None:
        if self.finished or self.profiler is not None:
            return
        if logical_step < self.config.profiler_start_step:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self.start_step = logical_step
        profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=self.config.profiler_wait,
                warmup=self.config.profiler_warmup,
                active=self.config.profiler_active,
                repeat=self.config.profiler_repeat,
            ),
            on_trace_ready=self._trace_ready,
            record_shapes=self.config.profiler_record_shapes,
            profile_memory=self.config.profiler_profile_memory,
            with_stack=self.config.profiler_with_stack,
            acc_events=self.config.profiler_repeat == 1,
        )
        profiler.__enter__()
        self.profiler = profiler
        self.active = True
        self.logger.info(
            "profiler_started=%s",
            json.dumps(
                {
                    "start_step": logical_step,
                    "output_dir": str(self.output_dir),
                    "wait": self.config.profiler_wait,
                    "warmup": self.config.profiler_warmup,
                    "active": self.config.profiler_active,
                    "repeat": self.config.profiler_repeat,
                },
                ensure_ascii=False,
            ),
        )

    def _trace_ready(self, profiler) -> None:
        suffix = f"trace_{self.trace_index:02d}_step_{self.last_completed_step or 0:08d}"
        trace_path = self.output_dir / f"{suffix}.json"
        summary_path = self.output_dir / f"{suffix}.txt"
        metadata_path = self.output_dir / f"{suffix}.meta.json"
        profiler.export_chrome_trace(str(trace_path))
        summary_path.write_text(
            profiler.key_averages().table(
                sort_by=(
                    "self_cuda_time_total"
                    if self.device.type == "cuda"
                    else "self_cpu_time_total"
                ),
                row_limit=self.config.profiler_summary_row_limit,
            ),
            encoding="utf-8",
        )
        metadata = {
            "trace_index": self.trace_index,
            "start_step": self.start_step,
            "last_completed_step": self.last_completed_step,
            "device": str(self.device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "trace": str(trace_path),
            "summary": str(summary_path),
            "record_shapes": self.config.profiler_record_shapes,
            "profile_memory": self.config.profiler_profile_memory,
            "with_stack": self.config.profiler_with_stack,
            "summary_scope": "current_cycle",
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.logger.info("profiler_trace=%s", json.dumps(metadata, ensure_ascii=False))
        self.trace_index += 1

    def step(self, completed_step: int) -> None:
        if self.profiler is None:
            return
        self.last_completed_step = completed_step
        self.profiler.step()
        self.profiled_steps += 1
        scheduled_steps = (
            self.config.profiler_wait
            + self.config.profiler_warmup
            + self.config.profiler_active
        ) * self.config.profiler_repeat
        if self.profiled_steps >= scheduled_steps:
            self.close()

    def close(self) -> None:
        if self.profiler is None:
            return
        profiler = self.profiler
        self.profiler = None
        self.active = False
        self.finished = True
        profiler.__exit__(None, None, None)


def _evaluate(
    model,
    batch_source,
    config,
    device,
    dtype,
    loss_fn: CausalLMLoss,
    eval_steps: int,
) -> tuple[float, float, int]:
    """Evaluate with the maximum recurrence depth and return loss/perplexity."""
    model.eval()
    total_loss = 0.0
    evaluated = 0
    iterator = iter(batch_source)
    fork_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    # Parcae uses a random like-init recurrent state. Forking RNG makes
    # validation repeatable and prevents eval cadence from changing training.
    with torch.random.fork_rng(devices=fork_devices), torch.inference_mode():
        torch.manual_seed(config.seed + 1_000_003)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed + 1_000_003)
        for inputs, targets in iterator:
            inputs = inputs.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                hidden = model.forward_hidden(inputs, loop_steps=config.loop_max)
                loss = loss_fn(hidden, model.lm_head.weight, targets)
            total_loss += float(loss)
            evaluated += 1
            if evaluated >= eval_steps:
                break
    model.train()
    if evaluated == 0:
        raise RuntimeError("validation split produced no batches")
    mean_loss = total_loss / evaluated
    return mean_loss, float(torch.exp(torch.tensor(mean_loss))), evaluated


def _load_checkpoint(
    path: Path,
    model,
    optimizer,
    device,
    loader_generator,
) -> tuple[int, int, int, int | None, int | None]:
    # Keep RNG tensors on CPU.  Loading with map_location=device can move the
    # CPU RNG state to CUDA, which torch.set_rng_state() rejects.
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    _restore_optimizer_lr_roles(optimizer, model)
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    loader_generator.set_state(state["loader_rng"])
    if torch.cuda.is_available() and "cuda_rng" in state:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return (
        state["step"],
        state["epoch"],
        state["batches_in_epoch"],
        state.get("batch_size"),
        state.get("grad_accum"),
    )


def _load_initial_checkpoint(path: Path, model, optimizer, config) -> int:
    """Load compatible weights/optimizer state for a fresh continuation run."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    transfer_mode = getattr(config, "init_transfer_mode", "strict")
    if transfer_mode in {"safe", "recommended"}:
        source = state["model"]
        safe_prefixes = (
            "emb.", "prelude.", "coda.", "norm.", "lm_head.",
        )
        recommended_prefixes = safe_prefixes + (
            "loop_body.body.", "loop_body.pre_norm.",
        )
        prefixes = recommended_prefixes if transfer_mode == "recommended" else safe_prefixes
        selected = {
            name: value for name, value in source.items()
            if name.startswith(prefixes) and name in model.state_dict()
            and model.state_dict()[name].shape == value.shape
        }
        missing = sorted(set(name for name in model.state_dict() if name.startswith(prefixes)) - set(selected))
        model.load_state_dict(selected, strict=False)
        if missing:
            raise RuntimeError(f"partial init transfer missing compatible weights: {missing[:5]}")
        return 0
    if transfer_mode != "strict":
        raise ValueError("init_transfer_mode must be 'strict', 'safe', or 'recommended'")
    model.load_state_dict(state["model"], strict=True)
    if "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
        _restore_optimizer_lr_roles(optimizer, model)
        # Loading a state dict also restores its old param-group LRs.  A
        # named experiments such as ``wsd-exp`` must use the new config's LR
        # while retaining momentum/spectral state.
        if optimizer.matrix_optimizer is not None:
            for group in optimizer.matrix_optimizer.param_groups:
                group["lr"] = config.muon_lr
        for group in optimizer.adamw_optimizer.param_groups:
            group["lr"] = config.adamw_lr
    return int(state.get("step", 0))


def _configure_logger(checkpoint_dir: Path, log_file: str) -> logging.Logger:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = Path(log_file)
    if not path.is_absolute():
        path = checkpoint_dir / path
    logger = logging.getLogger("rtm1_lite.train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RTM-1-lite from a JSON config")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    tokenizer = make_tokenizer(
        config.tokenizer,
        config.tokenizer_vocab_path,
    )
    validate_tokenizer_vocab_size(
        tokenizer,
        config.vocab_size,
        config.tokenizer_vocab_path,
    )
    del tokenizer
    if config.eval_every > 0 and (
        config.eval_steps < 1 or config.periodic_eval_steps < 1
    ):
        raise ValueError(
            "eval_steps and periodic_eval_steps must be positive when evaluation is enabled"
        )
    if config.wsm_enabled and not config.save_final_checkpoint:
        raise ValueError("WSM requires save_final_checkpoint=true")
    random.seed(config.seed)
    torch.manual_seed(config.seed)

    if config.backend == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config requests CUDA RWKV kernels, but CUDA is unavailable")
    device = torch.device("cuda" if config.backend == "cuda" else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    checkpoint_dir = Path(config.checkpoint_dir)
    logger = _configure_logger(checkpoint_dir, config.log_file)
    logger.info("config=%s", json.dumps(config.__dict__, ensure_ascii=False, sort_keys=True))
    model = RTM1Lite(config).to(device=device, dtype=dtype)
    if config.data_source == "local_parquet_corpus":
        common = {
            "corpus_paths": config.corpus_paths,
            "tokenizer_name": config.tokenizer,
            "tokenizer_vocab_path": config.tokenizer_vocab_path,
            "context_length": config.ctx_len,
            "validation_rows": config.corpus_validation_rows,
            "eod_token": config.corpus_eod_token,
            "seed": config.corpus_seed,
            "corpus_token_counts": config.corpus_token_counts,
            "stream_order": config.corpus_stream_order,
            "validation_strategy": config.corpus_validation_strategy,
        }
        dataset = LocalParquetChunks(split="train", **common)
        eval_dataset = LocalParquetChunks(
            split="validation",
            validation_plan=dataset.validation_plan,
            **common,
        )
    elif config.data_source in {"huggingface", "local_parquet", "local_json"}:
        data_files = (
            config.dataset_files
            if config.data_source in {"local_parquet", "local_json"}
            else None
        )
        dataset = HFDatasetChunks(
            config.dataset_name,
            config.dataset_split,
            config.tokenizer,
            config.ctx_len,
            data_files,
            config.tokenizer_vocab_path,
        )
        eval_dataset = HFDatasetChunks(
            config.dataset_name,
            config.eval_split,
            config.tokenizer,
            config.ctx_len,
            data_files,
            config.tokenizer_vocab_path,
        )
    else:
        dataset = TextChunks(
            config.data_path,
            config.tokenizer,
            config.ctx_len,
            config.tokenizer_vocab_path,
        )
        eval_dataset = TextChunks(
            config.data_path,
            config.tokenizer,
            config.ctx_len,
            config.tokenizer_vocab_path,
        )
    # IterableDataset owns its stream order and cannot be passed shuffle=True.
    loader_generator = torch.Generator()
    loader_generator.manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=config.data_source not in {
            "huggingface",
            "local_parquet",
            "local_json",
            "local_parquet_corpus",
        },
        drop_last=True,
        generator=loader_generator,
        pin_memory=device.type == "cuda",
    )
    eval_loader = DataLoader(eval_dataset, batch_size=config.batch_size, shuffle=False, drop_last=True)
    max_eval_steps = max(config.eval_steps, config.periodic_eval_steps)
    eval_batches = (
        _cache_eval_batches(
            eval_loader,
            max_eval_steps,
            pin_memory=device.type == "cuda",
        )
        if config.cache_eval_batches
        else eval_loader
    )
    # Optimizer construction performs spectral power iteration for
    # MuonSphere. Do not let those implementation-only random vectors alter
    # the matched Parcae state and loop-depth sequence used during training.
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    try:
        optimizer = build_optimizer(model, config)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    loss_fn = CausalLMLoss(config.loss_backend, config.fused_loss_min_tokens)
    selected_loss_backend = loss_fn.resolve_backend(
        device.type == "cuda",
        config.batch_size * config.ctx_len,
    )
    model_info = {
        "parameters": model.parameter_report(),
        "ffn_width": config.base_ffn,
        "loss_backend": selected_loss_backend,
        "eval_batches_cached": len(eval_batches) if isinstance(eval_batches, list) else 0,
    }
    print(json.dumps(model_info, ensure_ascii=False))
    logger.info("model=%s", json.dumps(model_info, ensure_ascii=False))

    # Model shapes can change initialization's RNG consumption. Decouple that
    # implementation detail from Parcae/state sampling. Resume restores its
    # saved RNG state below and correctly overrides this fresh-run seed.
    _reset_training_rng(config.training_seed)

    latest = checkpoint_dir / "latest.pt"
    step = 0
    epoch = 0
    batches_in_epoch = 0
    saved_batch_size = None
    saved_grad_accum = None
    if config.auto_resume and latest.exists():
        step, epoch, batches_in_epoch, saved_batch_size, saved_grad_accum = _load_checkpoint(
            latest, model, optimizer, device, loader_generator
        )
        if saved_batch_size != config.batch_size:
            if config.max_epochs > 0:
                raise RuntimeError(
                    "cannot change batch_size when resuming an epoch-bounded run"
                )
            # The saved within-epoch offset is measured in batches, so it is
            # invalid after changing batch_size.  Keep the model/optimizer
            # state but restart the data stream at a clean epoch boundary.
            epoch += 1
            batches_in_epoch = 0
        if saved_grad_accum is not None and saved_grad_accum != config.grad_accum:
            logger.warning(
                "grad_accum changed across resume: checkpoint=%d config=%d; "
                "data position is preserved but the effective batch changes",
                saved_grad_accum,
                config.grad_accum,
            )
    elif config.init_checkpoint:
        source_checkpoint = Path(config.init_checkpoint)
        if not source_checkpoint.exists():
            raise FileNotFoundError(f"init_checkpoint does not exist: {source_checkpoint}")
        source_step = _load_initial_checkpoint(source_checkpoint, model, optimizer, config)
        logger.info("initial_checkpoint=%s source_step=%d new_step=0", source_checkpoint, source_step)
        resume_info = {
            "resume": str(latest),
            "step": step,
            "epoch": epoch,
            "batches_in_epoch": batches_in_epoch,
            "saved_batch_size": saved_batch_size,
            "batch_size": config.batch_size,
        }
        print(json.dumps(resume_info))
        logger.info("%s", json.dumps(resume_info))

    model.train()
    last_eval_step = -1
    last_eval_was_full = False
    last_saved_step = -1
    training_metrics = _TrainingMetrics(device)
    profiler_session = _ProfilerSession(config, checkpoint_dir, device, logger)
    progress = tqdm(total=config.max_steps, initial=step, desc="RTM-1-lite", dynamic_ncols=True, disable=not config.progress_bar)
    try:
        stop_training = False
        while step < config.max_steps and (
            config.max_epochs <= 0 or epoch < config.max_epochs
        ):
            iterator = iter(loader)
            for _ in range(batches_in_epoch):
                try:
                    next(iterator)
                except StopIteration:
                    # A changed batch size can make the saved within-epoch
                    # offset larger than the new DataLoader epoch.  Treat
                    # this as an epoch boundary instead of aborting resume.
                    epoch += 1
                    batches_in_epoch = 0
                    iterator = iter(loader)
                    break
            while step < config.max_steps:
                profiler_session.maybe_start(step)
                if optimizer.profile_ranges != profiler_session.active:
                    optimizer.set_profile_ranges(profiler_session.active)
                timing_enabled = config.log_every > 0 or step == 0
                if timing_enabled:
                    training_metrics.begin_window()
                if profiler_session.active:
                    with torch.profiler.record_function("train/data_wait"):
                        accumulation_group, epoch_exhausted, data_wait_seconds = _take_accumulation_group(
                            iterator, config.grad_accum
                        )
                else:
                    accumulation_group, epoch_exhausted, data_wait_seconds = _take_accumulation_group(
                        iterator, config.grad_accum
                    )
                if timing_enabled:
                    training_metrics.record_data_wait(data_wait_seconds)
                if not accumulation_group:
                    epoch += 1
                    batches_in_epoch = 0
                    break
                batches_in_epoch += len(accumulation_group)
                optimizer.zero_grad()
                loss_total_tensor = torch.zeros((), device=device)
                should_log = step == 0 or (
                    config.log_every > 0 and (step + 1) % config.log_every == 0
                )
                lr_scale = _learning_rate_scale(step, config)
                backbone_lr_scale, vocab_lr_scale, recovery_stage = _interface_recovery_scales(step, config)
                _set_learning_rate(
                    optimizer,
                    config,
                    lr_scale,
                    backbone_scale=backbone_lr_scale,
                    vocab_scale=vocab_lr_scale,
                )
                sampled_depth_groups = []
                token_count = 0
                active_sequence_steps = 0
                sequence_count = 0
                actual_accum = len(accumulation_group)
                for micro_step, (inputs, targets) in enumerate(accumulation_group):
                    if timing_enabled:
                        region_started = training_metrics.start_region("h2d")
                    if profiler_session.active:
                        with torch.profiler.record_function("train/h2d"):
                            inputs = inputs.to(device, non_blocking=device.type == "cuda")
                            targets = targets.to(device, non_blocking=device.type == "cuda")
                    else:
                        inputs = inputs.to(device, non_blocking=device.type == "cuda")
                        targets = targets.to(device, non_blocking=device.type == "cuda")
                    if timing_enabled:
                        training_metrics.stop_region("h2d", region_started)
                    loop_plan = model.sample_loop_plan(step, inputs.shape[0])
                    sampled_depth_groups.append(loop_plan.total_steps)
                    if timing_enabled:
                        region_started = training_metrics.start_region("fwd_bwd")
                    profile_region = None
                    if profiler_session.active:
                        profile_region = torch.profiler.record_function("train/forward_backward")
                        profile_region.__enter__()
                    try:
                        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                            hidden = model.forward_hidden(
                                inputs,
                                loop_steps=loop_plan,
                                collect_diagnostics=should_log and micro_step == actual_accum - 1,
                            )
                            loss = loss_fn(hidden, model.lm_head.weight, targets)
                            scaled_loss = loss / actual_accum
                        scaled_loss.backward()
                    finally:
                        if profile_region is not None:
                            profile_region.__exit__(None, None, None)
                    if timing_enabled:
                        training_metrics.stop_region("fwd_bwd", region_started)
                    loss_total_tensor += loss.detach() / actual_accum
                    token_count += targets.numel()
                    sequence_count += inputs.shape[0]
                    active_sequence_steps += int(
                        getattr(model.loop_body, "last_active_sequence_steps", 0)
                    )
                if timing_enabled:
                    region_started = training_metrics.start_region("optimizer")
                if profiler_session.active:
                    with torch.profiler.record_function("optim/clip_grad_norm"):
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    with torch.profiler.record_function("optim/dual_step"):
                        optimizer.step()
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                if timing_enabled:
                    training_metrics.stop_region("optimizer", region_started)
                step += 1
                progress.update(1)
                sampled_depths = torch.cat(sampled_depth_groups)
                mean_loop_steps = float(sampled_depths.float().mean())
                if timing_enabled:
                    training_metrics.record_step(
                        tokens=token_count,
                        microbatches=actual_accum,
                        grad_norm=grad_norm,
                        loss=loss_total_tensor,
                        active_sequence_steps=active_sequence_steps,
                        sequence_count=sequence_count,
                    )
                if should_log:
                    timing_metrics = training_metrics.flush()
                    loss_total = float(loss_total_tensor)
                    progress.set_postfix(loss=f"{loss_total:.4f}", loop=f"{mean_loop_steps:.2f}")
                    metrics = {
                        "step": step,
                        "loss": loss_total,
                        "loop_steps_mean": mean_loop_steps,
                        "loop_steps_min": int(sampled_depths.min()),
                        "loop_steps_max": int(sampled_depths.max()),
                        "epoch": epoch,
                        "lr_global_scale": lr_scale,
                        "lr_backbone_scale": backbone_lr_scale,
                        "lr_vocab_scale": vocab_lr_scale,
                        "lr_recovery_stage": recovery_stage,
                    }
                    metrics.update(timing_metrics)
                    parcae_dynamics = getattr(
                        model.loop_body, "last_dynamics", None
                    )
                    if parcae_dynamics is not None:
                        metrics["parcae_dynamics"] = parcae_dynamics
                    attnres_params = [
                        param
                        for name, param in model.named_parameters()
                        if name.startswith("attnres.")
                    ]
                    if config.attnres_enabled and attnres_params:
                        weight_rms = torch.cat([param.detach().float().reshape(-1) for param in attnres_params]).square().mean().sqrt()
                        grad_values = [param.grad.detach().float().reshape(-1) for param in attnres_params if param.grad is not None]
                        metrics["attnres_weight_rms"] = float(weight_rms)
                        metrics["attnres_grad_rms"] = float(torch.cat(grad_values).square().mean().sqrt()) if grad_values else 0.0
                        metrics["attnres_query_rms"] = float(model.attnres.queries.detach().float().square().mean().sqrt())
                        metrics["attnres_entropy"] = list(model.attnres.last_entropy)
                        metrics["attnres_rms_scale"] = list(model.attnres.last_scale)
                        metrics["attnres_lr"] = config.attnres_lr if config.attnres_lr is not None else config.adamw_lr
                        metrics["attnres_weight_decay"] = config.attnres_weight_decay if config.attnres_weight_decay is not None else 0.0
                        metrics["attnres_decay_rms_est"] = metrics["attnres_lr"] * metrics["attnres_weight_decay"] * metrics["attnres_weight_rms"]
                        metrics["residual_rms"] = getattr(model, "last_residual_rms", {})
                    if optimizer.matrix_optimizer is not None and hasattr(optimizer.matrix_optimizer, "get_stats"):
                        metrics["matrix_optimizer"] = optimizer.matrix_optimizer.get_stats(reset=True)
                    logger.info("metrics=%s", json.dumps(metrics, ensure_ascii=False))
                profiler_session.step(step)
                if optimizer.profile_ranges != profiler_session.active:
                    optimizer.set_profile_ranges(profiler_session.active)
                if config.eval_every > 0 and step % config.eval_every == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    eval_started = time.perf_counter()
                    full_eval = step >= config.max_steps
                    current_eval_steps = (
                        config.eval_steps if full_eval else config.periodic_eval_steps
                    )
                    eval_loss, eval_ppl, evaluated_batches = _evaluate(
                        model,
                        eval_batches,
                        config,
                        device,
                        dtype,
                        loss_fn,
                        current_eval_steps,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    eval_duration_ms = (time.perf_counter() - eval_started) * 1000.0
                    last_eval_step = step
                    last_eval_was_full = full_eval
                    eval_metrics = {
                        "step": step,
                        "eval_loss": eval_loss,
                        "eval_ppl": eval_ppl,
                        "eval_loop_steps": config.loop_max,
                        "eval_batches": evaluated_batches,
                        "duration_ms": eval_duration_ms,
                    }
                    logger.info("eval=%s", json.dumps(eval_metrics, ensure_ascii=False))
                    progress.set_postfix(
                        eval=f"{eval_loss:.4f}",
                        loop=f"{mean_loop_steps:.2f}",
                    )
                if config.save_every > 0 and step % config.save_every == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    checkpoint_started = time.perf_counter()
                    state = _checkpoint_state(
                        model,
                        optimizer,
                        step,
                        epoch,
                        batches_in_epoch,
                        loader_generator,
                        config.batch_size,
                        config.grad_accum,
                    )
                    _save_training_checkpoint(
                        checkpoint_dir,
                        state,
                        step,
                        model_only_history=config.wsm_enabled,
                    )
                    if config.wsm_enabled:
                        _prune_training_checkpoints(
                            checkpoint_dir,
                            max(config.keep_last_checkpoints, config.wsm_merge_checkpoints),
                        )
                    elif not config.wsm_enabled:
                        _prune_training_checkpoints(checkpoint_dir, config.keep_last_checkpoints)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    checkpoint_duration_ms = (time.perf_counter() - checkpoint_started) * 1000.0
                    last_saved_step = step
                    logger.info(
                        "checkpoint=%s",
                        json.dumps(
                            {
                                "step": step,
                                "path": str(latest),
                                "duration_ms": checkpoint_duration_ms,
                            },
                            ensure_ascii=False,
                        ),
                    )
                if step >= config.max_steps:
                    stop_training = True
                    break
                if epoch_exhausted:
                    epoch += 1
                    batches_in_epoch = 0
                    break
            if stop_training:
                break
            if config.max_epochs > 0 and epoch >= config.max_epochs:
                break
            if not epoch_exhausted:
                epoch += 1
                batches_in_epoch = 0
    except KeyboardInterrupt:
        logger.warning("interrupted at step=%d", step)
        raise
    finally:
        try:
            profiler_session.close()
        finally:
            optimizer.set_profile_ranges(False)
            progress.close()

    final_timing_metrics = training_metrics.flush()
    if final_timing_metrics:
        final_timing_metrics.update(
            {
                "step": step,
                "epoch": epoch,
                "final_window": True,
            }
        )
        logger.info(
            "metrics=%s",
            json.dumps(final_timing_metrics, ensure_ascii=False),
        )

    if config.eval_every > 0 and (last_eval_step != step or not last_eval_was_full):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        eval_started = time.perf_counter()
        eval_loss, eval_ppl, evaluated_batches = _evaluate(
            model,
            eval_batches,
            config,
            device,
            dtype,
            loss_fn,
            config.eval_steps,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        eval_duration_ms = (time.perf_counter() - eval_started) * 1000.0
        logger.info(
            "eval=%s",
            json.dumps(
                {
                    "step": step,
                    "eval_loss": eval_loss,
                    "eval_ppl": eval_ppl,
                    "eval_loop_steps": config.loop_max,
                    "eval_batches": evaluated_batches,
                    "duration_ms": eval_duration_ms,
                    "final": True,
                },
                ensure_ascii=False,
            ),
        )
    final_step_checkpoint = checkpoint_dir / f"step_{step:08d}.pt"
    if config.save_final_checkpoint:
        if last_saved_step != step:
            state = _checkpoint_state(
                model,
                optimizer,
                step,
                epoch,
                batches_in_epoch,
                loader_generator,
                config.batch_size,
                config.grad_accum,
            )
            final_step_checkpoint = _save_training_checkpoint(
                checkpoint_dir,
                state,
                step,
                model_only_history=config.wsm_enabled,
            )
            if config.wsm_enabled:
                _prune_training_checkpoints(
                    checkpoint_dir,
                    max(config.keep_last_checkpoints, config.wsm_merge_checkpoints),
                )
            elif not config.wsm_enabled:
                _prune_training_checkpoints(checkpoint_dir, config.keep_last_checkpoints)
        else:
            if not config.wsm_enabled:
                _update_latest(final_step_checkpoint, latest)
        logger.info("finished step=%d checkpoint=%s", step, latest)
    else:
        logger.info("finished step=%d checkpoint=disabled", step)
    if config.wsm_enabled:
        all_candidates = sorted(
            path for path in checkpoint_dir.glob("step_*.pt")
            if int(path.stem.split("_")[-1]) <= step
        )
        if config.wsm_merge_start_step:
            candidates = [
                path for path in all_candidates
                if int(path.stem.split("_")[-1]) >= config.wsm_merge_start_step
            ]
        else:
            merge_count = max(1, int(getattr(config, "wsm_merge_checkpoints", 12)))
            candidates = all_candidates[-merge_count:]
        if not candidates:
            candidates = [final_step_checkpoint]
        merged_path = checkpoint_dir / config.wsm_merge_output
        merge_started = time.perf_counter()
        _merge_checkpoints(candidates, merged_path, config.wsm_merge_method)
        merge_duration_ms = (time.perf_counter() - merge_started) * 1000.0
        logger.info(
            "wsm_merged=%s",
            json.dumps(
                {
                    "path": str(merged_path),
                    "checkpoints": len(candidates),
                    "method": config.wsm_merge_method,
                    "duration_ms": merge_duration_ms,
                },
                ensure_ascii=False,
            ),
        )
        if config.eval_every > 0:
            merged_step = _load_model_checkpoint_weights(model, merged_path)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            eval_started = time.perf_counter()
            wsm_loss, wsm_ppl, wsm_batches = _evaluate(
                model,
                eval_batches,
                config,
                device,
                dtype,
                loss_fn,
                config.eval_steps,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            eval_duration_ms = (time.perf_counter() - eval_started) * 1000.0
            logger.info(
                "wsm_eval=%s",
                json.dumps(
                    {
                        "step": merged_step,
                        "checkpoint": str(merged_path),
                        "eval_loss": wsm_loss,
                        "eval_ppl": wsm_ppl,
                        "eval_loop_steps": config.loop_max,
                        "eval_batches": wsm_batches,
                        "duration_ms": eval_duration_ms,
                    },
                    ensure_ascii=False,
                ),
            )


if __name__ == "__main__":
    main()
