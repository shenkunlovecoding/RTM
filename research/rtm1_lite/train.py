from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import load_config
from .data import HFDatasetChunks, TextChunks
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


def _set_learning_rate(optimizer, config, scale: float) -> None:
    """Apply one shared warmup multiplier while preserving Muon/AdamW LR ratios."""
    if optimizer.matrix_optimizer is not None:
        for group in optimizer.matrix_optimizer.param_groups:
            group["lr"] = config.muon_lr * scale
    for group in optimizer.adamw_optimizer.param_groups:
        group["lr"] = config.adamw_lr * group.get("lr_scale", 1.0) * scale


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


def _evaluate(model, loader, config, device, dtype) -> tuple[float, float]:
    """Evaluate with the maximum recurrence depth and return loss/perplexity."""
    model.eval()
    total_loss = 0.0
    batches = 0
    iterator = iter(loader)
    fork_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    # Parcae uses a random like-init recurrent state. Forking RNG makes
    # validation repeatable and prevents eval cadence from changing training.
    with torch.random.fork_rng(devices=fork_devices), torch.inference_mode():
        torch.manual_seed(config.seed + 1_000_003)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed + 1_000_003)
        for inputs, targets in iterator:
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                logits = model(inputs, loop_steps=config.loop_max)
                loss = F.cross_entropy(logits.float().reshape(-1, config.vocab_size), targets.reshape(-1))
            total_loss += float(loss)
            batches += 1
            if batches >= config.eval_steps:
                break
    model.train()
    if batches == 0:
        raise RuntimeError("validation split produced no batches")
    mean_loss = total_loss / batches
    return mean_loss, float(torch.exp(torch.tensor(mean_loss)))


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
    if config.data_source in {"huggingface", "local_parquet"}:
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
        shuffle=config.data_source not in {"huggingface", "local_parquet"},
        drop_last=True,
        generator=loader_generator,
    )
    eval_loader = DataLoader(eval_dataset, batch_size=config.batch_size, shuffle=False, drop_last=True)
    optimizer = build_optimizer(model, config)
    model_info = {"parameters": model.parameter_report(), "taper_widths": model.widths}
    print(json.dumps(model_info, ensure_ascii=False))
    logger.info("model=%s", json.dumps(model_info, ensure_ascii=False))

    latest = checkpoint_dir / "latest.pt"
    step = 0
    epoch = 0
    batches_in_epoch = 0
    if config.auto_resume and latest.exists():
        step, epoch, batches_in_epoch, saved_batch_size = _load_checkpoint(latest, model, optimizer, device, loader_generator)
        if saved_batch_size != config.batch_size:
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
    progress = tqdm(total=config.max_steps, initial=step, desc="RTM-1-lite", dynamic_ncols=True, disable=not config.progress_bar)
    try:
        while step < config.max_steps:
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
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                loss_total = 0.0
                loop_plan = model.sample_loop_plan(step, inputs.shape[0])
                if config.lr_warmup_steps > 0:
                    lr_scale = min(1.0, (step + 1) / config.lr_warmup_steps)
                else:
                    lr_scale = 1.0
                _set_learning_rate(optimizer, config, lr_scale)
                for _ in range(config.grad_accum):
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                        logits = model(inputs, loop_steps=loop_plan)
                        loss = F.cross_entropy(logits.float().reshape(-1, config.vocab_size), targets.reshape(-1))
                        loss = loss / config.grad_accum
                    loss.backward()
                    loss_total += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                step += 1
                batches_in_epoch += 1
                progress.update(1)
                sampled_depths = loop_plan.total_steps
                mean_loop_steps = float(sampled_depths.float().mean())
                progress.set_postfix(loss=f"{loss_total:.4f}", loop=f"{mean_loop_steps:.2f}")
                if step % config.log_every == 0 or step == 1:
                    metrics = {
                        "step": step,
                        "loss": loss_total,
                        "loop_steps_mean": mean_loop_steps,
                        "loop_steps_min": int(sampled_depths.min()),
                        "loop_steps_max": int(sampled_depths.max()),
                        "epoch": epoch,
                    }
                    if optimizer.matrix_optimizer is not None and hasattr(optimizer.matrix_optimizer, "get_stats"):
                        metrics["matrix_optimizer"] = optimizer.matrix_optimizer.get_stats(reset=True)
                    logger.info("metrics=%s", json.dumps(metrics, ensure_ascii=False))
                if config.eval_every > 0 and step % config.eval_every == 0:
                    eval_loss, eval_ppl = _evaluate(model, eval_loader, config, device, dtype)
                    eval_metrics = {"step": step, "eval_loss": eval_loss, "eval_ppl": eval_ppl, "eval_loop_steps": config.loop_max}
                    logger.info("eval=%s", json.dumps(eval_metrics, ensure_ascii=False))
                    progress.set_postfix(
                        loss=f"{loss_total:.4f}",
                        eval=f"{eval_loss:.4f}",
                        loop=f"{mean_loop_steps:.2f}",
                    )
                if config.save_every > 0 and step % config.save_every == 0:
                    state = _checkpoint_state(model, optimizer, step, epoch, batches_in_epoch, loader_generator, config.batch_size)
                    _save_checkpoint(checkpoint_dir / f"step_{step:08d}.pt", state)
                    _save_checkpoint(latest, state)
                    logger.info("checkpoint=%s", latest)
                if step >= config.max_steps:
                    break
            else:
                epoch += 1
                batches_in_epoch = 0
                continue
            break
    except KeyboardInterrupt:
        logger.warning("interrupted at step=%d", step)
        raise
    finally:
        progress.close()

    state = _checkpoint_state(model, optimizer, step, epoch, batches_in_epoch, loader_generator, config.batch_size)
    final_step_checkpoint = checkpoint_dir / f"step_{step:08d}.pt"
    _save_checkpoint(final_step_checkpoint, state)
    _save_checkpoint(latest, state)
    logger.info("finished step=%d checkpoint=%s", step, latest)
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


if __name__ == "__main__":
    main()
