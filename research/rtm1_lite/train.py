from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import load_config
from .data import HFDatasetChunks, LocalParquetChunks, TextChunks
from .losses import CausalLMLoss
from .model import RTM1Lite
from .optim import build_optimizer


def _checkpoint_state(model, optimizer, step: int, epoch: int, batches_in_epoch: int, loader_generator: torch.Generator, batch_size: int) -> dict:
    state = {
        "step": step,
        "epoch": epoch,
        "batches_in_epoch": batches_in_epoch,
        "batch_size": batch_size,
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
) -> Path:
    step_path = checkpoint_dir / f"step_{step:08d}.pt"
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
    if config.lr_schedule != "cosine":
        raise ValueError("lr_schedule must be 'constant' or 'cosine'")
    decay_steps = max(1, config.max_steps - config.lr_warmup_steps)
    progress = min(1.0, max(0.0, (step - config.lr_warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_lr_ratio + (1.0 - config.min_lr_ratio) * cosine


def _set_learning_rate(optimizer, config, scale: float) -> None:
    """Apply one shared warmup multiplier while preserving Muon/AdamW LR ratios."""
    if optimizer.matrix_optimizer is not None:
        for group in optimizer.matrix_optimizer.param_groups:
            group["lr"] = config.muon_lr * scale
    for group in optimizer.adamw_optimizer.param_groups:
        group["lr"] = config.adamw_lr * group.get("lr_scale", 1.0) * scale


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
        raw = [1.0 / (index + 1) ** 0.5 for index in range(count)]
        total = sum(raw)
        return [value / total for value in raw]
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


def _load_checkpoint(path: Path, model, optimizer, device, loader_generator) -> tuple[int, int, int, int | None]:
    # Keep RNG tensors on CPU.  Loading with map_location=device can move the
    # CPU RNG state to CUDA, which torch.set_rng_state() rejects.
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    loader_generator.set_state(state["loader_rng"])
    if torch.cuda.is_available() and "cuda_rng" in state:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"], state["epoch"], state["batches_in_epoch"], state.get("batch_size")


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
    elif config.data_source in {"huggingface", "local_parquet"}:
        data_files = config.dataset_files if config.data_source == "local_parquet" else None
        dataset = HFDatasetChunks(config.dataset_name, config.dataset_split, config.tokenizer, config.ctx_len, data_files)
        eval_dataset = HFDatasetChunks(config.dataset_name, config.eval_split, config.tokenizer, config.ctx_len, data_files)
    else:
        dataset = TextChunks(config.data_path, config.tokenizer, config.ctx_len)
        eval_dataset = TextChunks(config.data_path, config.tokenizer, config.ctx_len)
    # IterableDataset owns its stream order and cannot be passed shuffle=True.
    loader_generator = torch.Generator()
    loader_generator.manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=config.data_source not in {
            "huggingface",
            "local_parquet",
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
    if config.auto_resume and latest.exists():
        step, epoch, batches_in_epoch, saved_batch_size = _load_checkpoint(latest, model, optimizer, device, loader_generator)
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
    progress = tqdm(total=config.max_steps, initial=step, desc="RTM-1-lite", dynamic_ncols=True, disable=not config.progress_bar)
    try:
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
            for inputs, targets in iterator:
                inputs = inputs.to(device, non_blocking=device.type == "cuda")
                targets = targets.to(device, non_blocking=device.type == "cuda")
                optimizer.zero_grad()
                loss_total_tensor = torch.zeros((), device=device)
                loop_plan = model.sample_loop_plan(step, inputs.shape[0])
                should_log = step == 0 or (
                    config.log_every > 0 and (step + 1) % config.log_every == 0
                )
                lr_scale = _learning_rate_scale(step, config)
                _set_learning_rate(optimizer, config, lr_scale)
                for micro_step in range(config.grad_accum):
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                        hidden = model.forward_hidden(
                            inputs,
                            loop_steps=loop_plan,
                            collect_diagnostics=should_log and micro_step == config.grad_accum - 1,
                        )
                        loss = loss_fn(hidden, model.lm_head.weight, targets)
                        loss = loss / config.grad_accum
                    loss.backward()
                    loss_total_tensor += loss.detach()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                step += 1
                batches_in_epoch += 1
                progress.update(1)
                sampled_depths = loop_plan.total_steps
                mean_loop_steps = float(sampled_depths.float().mean())
                if should_log:
                    loss_total = float(loss_total_tensor)
                    progress.set_postfix(loss=f"{loss_total:.4f}", loop=f"{mean_loop_steps:.2f}")
                    metrics = {
                        "step": step,
                        "loss": loss_total,
                        "loop_steps_mean": mean_loop_steps,
                        "loop_steps_min": int(sampled_depths.min()),
                        "loop_steps_max": int(sampled_depths.max()),
                        "epoch": epoch,
                    }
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
                if config.eval_every > 0 and step % config.eval_every == 0:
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
                    last_eval_step = step
                    last_eval_was_full = full_eval
                    eval_metrics = {
                        "step": step,
                        "eval_loss": eval_loss,
                        "eval_ppl": eval_ppl,
                        "eval_loop_steps": config.loop_max,
                        "eval_batches": evaluated_batches,
                    }
                    logger.info("eval=%s", json.dumps(eval_metrics, ensure_ascii=False))
                    progress.set_postfix(
                        eval=f"{eval_loss:.4f}",
                        loop=f"{mean_loop_steps:.2f}",
                    )
                if config.save_every > 0 and step % config.save_every == 0:
                    state = _checkpoint_state(model, optimizer, step, epoch, batches_in_epoch, loader_generator, config.batch_size)
                    _save_training_checkpoint(checkpoint_dir, state, step)
                    if not config.wsm_enabled:
                        _prune_training_checkpoints(
                            checkpoint_dir, config.keep_last_checkpoints
                        )
                    last_saved_step = step
                    logger.info("checkpoint=%s", latest)
                if step >= config.max_steps:
                    break
            else:
                epoch += 1
                batches_in_epoch = 0
                if config.max_epochs > 0 and epoch >= config.max_epochs:
                    break
                continue
            break
    except KeyboardInterrupt:
        logger.warning("interrupted at step=%d", step)
        raise
    finally:
        progress.close()

    if config.eval_every > 0 and (last_eval_step != step or not last_eval_was_full):
        eval_loss, eval_ppl, evaluated_batches = _evaluate(
            model,
            eval_batches,
            config,
            device,
            dtype,
            loss_fn,
            config.eval_steps,
        )
        logger.info(
            "eval=%s",
            json.dumps(
                {
                    "step": step,
                    "eval_loss": eval_loss,
                    "eval_ppl": eval_ppl,
                    "eval_loop_steps": config.loop_max,
                    "eval_batches": evaluated_batches,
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
            )
            final_step_checkpoint = _save_training_checkpoint(checkpoint_dir, state, step)
            if not config.wsm_enabled:
                _prune_training_checkpoints(
                    checkpoint_dir, config.keep_last_checkpoints
                )
        else:
            _update_latest(final_step_checkpoint, latest)
        logger.info("finished step=%d checkpoint=%s", step, latest)
    else:
        logger.info("finished step=%d checkpoint=disabled", step)
    if config.wsm_enabled:
        merge_start = config.wsm_merge_start_step or max(0, step - config.save_every * 4)
        candidates = sorted(
            path for path in checkpoint_dir.glob("step_*.pt")
            if merge_start <= int(path.stem.split("_")[-1]) <= step
        )
        if not candidates:
            candidates = [final_step_checkpoint]
        merged_path = checkpoint_dir / config.wsm_merge_output
        _merge_checkpoints(candidates, merged_path, config.wsm_merge_method)
        logger.info("wsm_merged=%s checkpoints=%d method=%s", merged_path, len(candidates), config.wsm_merge_method)
        if config.eval_every > 0:
            merged_step = _load_model_checkpoint_weights(model, merged_path)
            wsm_loss, wsm_ppl, wsm_batches = _evaluate(
                model,
                eval_batches,
                config,
                device,
                dtype,
                loss_fn,
                config.eval_steps,
            )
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
                    },
                    ensure_ascii=False,
                ),
            )


if __name__ == "__main__":
    main()
