from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

try:
    from .pretrained_text_state_geometry import TEXT_SETS
    from ..rwkv7_reference.rwkv7_rnn_infer import RWKV7RNN
except ImportError:
    from pretrained_text_state_geometry import TEXT_SETS
    from rwkv7_rnn_infer import RWKV7RNN


def normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(eps)


class WarmStartedPowerIteration:
    def __init__(self, layers: int, heads: int, head_size: int, device: torch.device, steps: int):
        self.u = normalize(torch.randn(layers, heads, head_size, device=device, dtype=torch.float32))
        self.steps = steps

    @torch.no_grad()
    def estimate(self, mats: torch.Tensor) -> torch.Tensor:
        # mats: [L, H, N, N]
        u = self.u
        for _ in range(self.steps):
            v = normalize(torch.einsum("lhij,lhi->lhj", mats, u))
            u = normalize(torch.einsum("lhij,lhj->lhi", mats, v))
        self.u = u
        sigma = torch.einsum("lhi,lhij,lhj->lh", u, mats, v).abs()
        return sigma


def kv_stack(state: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([state[i * 3 + 1].float() for i in range(len(state) // 3)], dim=0)


def clone_state(state: list[torch.Tensor]) -> list[torch.Tensor]:
    return [x.clone() for x in state]


def set_kv_stack(state: list[torch.Tensor], kv: torch.Tensor) -> list[torch.Tensor]:
    out = clone_state(state)
    for i in range(len(out) // 3):
        out[i * 3 + 1] = kv[i].to(dtype=out[i * 3 + 1].dtype)
    return out


def pos_bucket(pos: int, total: int) -> str:
    frac = pos / max(total - 1, 1)
    if pos == 0:
        return "start"
    if frac < 0.33:
        return "early"
    if frac < 0.66:
        return "middle"
    return "late"


@torch.no_grad()
def collect_teacher_spectra(model: RWKV7RNN, args: argparse.Namespace, pi_steps: int):
    pi = WarmStartedPowerIteration(model.info.n_layer, model.info.n_head, model.info.head_size, model.device, pi_steps)
    rows = []
    all_sigmas = []
    for task, prompts in TEXT_SETS.items():
        chosen = prompts[: args.samples_per_label]
        for prompt_id, text in enumerate(chosen):
            tokens = model.encode(text)[: args.max_tokens]
            state = model.zero_state()
            for pos, token in enumerate(tokens):
                _, state = model.forward_token(int(token), state)
                sigma = pi.estimate(kv_stack(state))
                all_sigmas.append(sigma.flatten().cpu().numpy())
                bucket = pos_bucket(pos, len(tokens))
                for layer in range(model.info.n_layer):
                    for head in range(model.info.n_head):
                        rows.append(
                            {
                                "task": task,
                                "prompt_id": prompt_id,
                                "pos": pos,
                                "pos_bucket": bucket,
                                "layer": layer,
                                "head": head,
                                "sigma": float(sigma[layer, head].cpu()),
                            }
                        )
        print(f"teacher spectra {task}: {len(chosen)} prompts")
    sigmas = np.concatenate(all_sigmas)
    return rows, sigmas


def thresholds(values: np.ndarray) -> dict[str, float]:
    return {
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "mean+3std": float(values.mean() + 3 * values.std()),
    }


def layer_thresholds(rows: list[dict], layers: int) -> dict[str, np.ndarray]:
    by_layer: list[list[float]] = [[] for _ in range(layers)]
    for row in rows:
        by_layer[int(row["layer"])].append(float(row["sigma"]))
    names = ("p95", "p99", "mean+3std")
    out = {name: np.zeros(layers, dtype=np.float32) for name in names}
    for layer, values in enumerate(by_layer):
        layer_stats = thresholds(np.asarray(values, dtype=np.float64))
        for name in names:
            out[name][layer] = layer_stats[name]
    return out


def layer_head_thresholds(rows: list[dict], layers: int, heads: int) -> dict[str, np.ndarray]:
    by_head: list[list[list[float]]] = [[[] for _ in range(heads)] for _ in range(layers)]
    for row in rows:
        by_head[int(row["layer"])][int(row["head"])].append(float(row["sigma"]))
    names = ("p95", "p99", "mean+3std")
    out = {name: np.zeros((layers, heads), dtype=np.float32) for name in names}
    for layer in range(layers):
        for head in range(heads):
            head_stats = thresholds(np.asarray(by_head[layer][head], dtype=np.float64))
            for name in names:
                out[name][layer, head] = head_stats[name]
    return out


def threshold_rows(rhos: dict[str, np.ndarray], pi_steps: int) -> list[dict]:
    rows = []
    for name, values in sorted(rhos.items()):
        if values.ndim == 1:
            for layer, rho in enumerate(values):
                rows.append({"pi_steps": pi_steps, "guard": name, "layer": layer, "head": "all", "rho": float(rho)})
        else:
            for layer in range(values.shape[0]):
                for head in range(values.shape[1]):
                    rows.append({"pi_steps": pi_steps, "guard": name, "layer": layer, "head": head, "rho": float(values[layer, head])})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_teacher(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    by_layer: dict[int, list[float]] = defaultdict(list)
    by_head: dict[tuple[int, int], list[float]] = defaultdict(list)
    by_task: dict[str, list[float]] = defaultdict(list)
    by_bucket: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        sigma = float(row["sigma"])
        by_layer[int(row["layer"])].append(sigma)
        by_head[(int(row["layer"]), int(row["head"]))].append(sigma)
        by_task[str(row["task"])].append(sigma)
        by_bucket[str(row["pos_bucket"])].append(sigma)

    layer_rows = [{"layer": k, **stats(v)} for k, v in sorted(by_layer.items())]
    head_rows = [{"layer": k[0], "head": k[1], **stats(v)} for k, v in sorted(by_head.items())]
    task_rows = [{"group": k, "kind": "task", **stats(v)} for k, v in sorted(by_task.items())]
    task_rows += [{"group": k, "kind": "pos_bucket", **stats(v)} for k, v in sorted(by_bucket.items())]
    return layer_rows, head_rows, task_rows


def stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def plot_teacher(out_dir: Path, rows: list[dict], sigmas: np.ndarray, model: RWKV7RNN) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
    ax.hist(sigmas, bins=80, color="#2563eb", alpha=0.78)
    ax.set_title("Teacher KV-state spectral norm distribution")
    ax.set_xlabel("estimated max singular value")
    ax.set_ylabel("count")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "teacher_sigma_hist.png")
    plt.close(fig)

    heat = np.zeros((model.info.n_layer, model.info.n_head), dtype=np.float64)
    counts = np.zeros_like(heat)
    for row in rows:
        layer = int(row["layer"])
        head = int(row["head"])
        heat[layer, head] += float(row["sigma"])
        counts[layer, head] += 1
    heat /= np.maximum(counts, 1)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    im = ax.imshow(heat, aspect="auto", cmap="viridis")
    ax.set_title("Mean teacher spectral norm by layer/head")
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    fig.colorbar(im, ax=ax, label="sigma")
    fig.tight_layout()
    fig.savefig(out_dir / "teacher_sigma_layer_head.png")
    plt.close(fig)


def clip_kv_state(
    kv: torch.Tensor,
    rho: float | np.ndarray | torch.Tensor,
    pi: WarmStartedPowerIteration,
    clip_gamma: float | str,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    sigma = pi.estimate(kv)
    rho_t = torch.as_tensor(rho, device=kv.device, dtype=kv.dtype)
    if rho_t.ndim == 1:
        rho_t = rho_t[:, None]
    ratio = sigma / rho_t.clamp_min(1e-12)
    base_scale = torch.clamp(rho_t / sigma.clamp_min(1e-12), max=1.0)
    if clip_gamma == "aware":
        gamma_t = torch.where(
            ratio < 1.10,
            torch.full_like(ratio, 0.25),
            torch.where(
                ratio < 1.50,
                torch.full_like(ratio, 0.50),
                torch.where(ratio < 2.00, torch.full_like(ratio, 0.75), torch.ones_like(ratio)),
            ),
        )
    else:
        gamma_t = torch.full_like(ratio, float(clip_gamma))
    scale = base_scale.pow(gamma_t)
    clipped = kv * scale[:, :, None, None]
    clipped_fraction = float((scale < 0.999).float().mean().cpu())
    active_gamma_mean = float(gamma_t[scale < 0.999].mean().cpu()) if clipped_fraction > 0.0 else 0.0
    return clipped, sigma, clipped_fraction, active_gamma_mean


def add_kv_perturbation(state: list[torch.Tensor], noise_scale: float, gain: float) -> list[torch.Tensor]:
    out = clone_state(state)
    for i in range(len(out) // 3):
        kv = out[i * 3 + 1].float()
        rms = torch.sqrt(torch.mean(kv * kv)).clamp_min(1e-6)
        out[i * 3 + 1] = ((kv + torch.randn_like(kv) * rms * noise_scale) * gain).to(dtype=out[i * 3 + 1].dtype)
    return out


@torch.no_grad()
def greedy_teacher_rollout(model: RWKV7RNN, prompt: str, steps: int):
    logits, state, _ = model.prefill(prompt)
    tokens = []
    states = []
    logits_list = []
    for _ in range(steps):
        token = int(torch.argmax(logits.float()).item())
        tokens.append(token)
        logits, state = model.forward_token(token, state)
        states.append(kv_stack(state).cpu())
        logits_list.append(logits.float().cpu())
    return tokens, states, logits_list


@torch.no_grad()
def run_student(
    model: RWKV7RNN,
    prompt: str,
    tokens: list[int],
    clean_states: list[torch.Tensor],
    clean_logits: list[torch.Tensor],
    guard_name: str,
    rho: float | np.ndarray | torch.Tensor | None,
    noise_scale: float,
    perturb_gain: float,
    pi_steps: int,
    clip_gamma: float | str = 1.0,
    clip_gamma_name: str = "1.0",
) -> list[dict]:
    _, init_state, _ = model.prefill(prompt)
    state = add_kv_perturbation(init_state, noise_scale, perturb_gain)
    pi = WarmStartedPowerIteration(model.info.n_layer, model.info.n_head, model.info.head_size, model.device, pi_steps)
    rows = []
    for step, token in enumerate(tokens):
        logits, state = model.forward_token(token, state)
        clipped_fraction = 0.0
        max_sigma = float("nan")
        active_gamma_mean = 0.0
        if rho is not None:
            clipped, sigma, clipped_fraction, active_gamma_mean = clip_kv_state(kv_stack(state), rho, pi, clip_gamma)
            max_sigma = float(sigma.max().cpu())
            state = set_kv_stack(state, clipped)
        kv = kv_stack(state).cpu()
        clean_kv = clean_states[step]
        drift = float(torch.linalg.vector_norm(kv - clean_kv) / torch.linalg.vector_norm(clean_kv).clamp_min(1e-12))
        p = F.softmax(clean_logits[step], dim=-1)
        q = F.softmax(logits.float().cpu(), dim=-1)
        kl = float(F.kl_div(q.clamp_min(1e-12).log(), p, reduction="sum"))
        rows.append(
            {
                "guard": guard_name,
                "step": step,
                "token_id": token,
                "token_text": model.decode([token]),
                "drift_rel": drift,
                "readout_kl_teacher_to_student": kl,
                "clipped_fraction": clipped_fraction,
                "max_sigma_est": max_sigma,
                "clip_gamma": clip_gamma_name,
                "active_gamma_mean": active_gamma_mean,
            }
        )
    return rows


@torch.no_grad()
def run_clean_guard_harm(
    model: RWKV7RNN,
    prompt: str,
    tokens: list[int],
    clean_states: list[torch.Tensor],
    clean_logits: list[torch.Tensor],
    guard_name: str,
    rho: float | np.ndarray | torch.Tensor | None,
    pi_steps: int,
    clip_gamma: float | str = 1.0,
    clip_gamma_name: str = "1.0",
) -> list[dict]:
    _, state, _ = model.prefill(prompt)
    pi = WarmStartedPowerIteration(model.info.n_layer, model.info.n_head, model.info.head_size, model.device, pi_steps)
    rows = []
    for step, token in enumerate(tokens):
        logits, state = model.forward_token(token, state)
        clipped_fraction = 0.0
        max_sigma = float("nan")
        active_gamma_mean = 0.0
        if rho is not None:
            clipped, sigma, clipped_fraction, active_gamma_mean = clip_kv_state(kv_stack(state), rho, pi, clip_gamma)
            max_sigma = float(sigma.max().cpu())
            state = set_kv_stack(state, clipped)
        kv = kv_stack(state).cpu()
        clean_kv = clean_states[step]
        drift = float(torch.linalg.vector_norm(kv - clean_kv) / torch.linalg.vector_norm(clean_kv).clamp_min(1e-12))
        p = F.softmax(clean_logits[step], dim=-1)
        q = F.softmax(logits.float().cpu(), dim=-1)
        kl = float(F.kl_div(q.clamp_min(1e-12).log(), p, reduction="sum"))
        rows.append(
            {
                "guard": guard_name,
                "step": step,
                "token_id": token,
                "token_text": model.decode([token]),
                "drift_rel": drift,
                "readout_kl_teacher_to_student": kl,
                "clipped_fraction": clipped_fraction,
                "max_sigma_est": max_sigma,
                "clip_gamma": clip_gamma_name,
                "active_gamma_mean": active_gamma_mean,
            }
        )
    return rows


def summarize_rollout(rows: list[dict]) -> list[dict]:
    by_guard: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_guard[str(row["guard"])].append(row)
    out = []
    for guard, group in sorted(by_guard.items()):
        drift = np.asarray([float(r["drift_rel"]) for r in group])
        kl = np.asarray([float(r["readout_kl_teacher_to_student"]) for r in group])
        clipped = np.asarray([float(r["clipped_fraction"]) for r in group])
        active_gamma = np.asarray([float(r["active_gamma_mean"]) for r in group])
        out.append(
            {
                "guard": guard,
                "n": len(group),
                "drift_mean": float(drift.mean()),
                "drift_final": float(drift[-1]),
                "drift_p95": float(np.percentile(drift, 95)),
                "kl_mean": float(kl.mean()),
                "kl_p95": float(np.percentile(kl, 95)),
                "clipped_fraction_mean": float(clipped.mean()),
                "active_gamma_mean": float(active_gamma.mean()),
            }
        )
    return out


def plot_rollout(out_dir: Path, rows: list[dict]) -> None:
    by_guard: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_guard[str(row["guard"])].append(row)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), dpi=160, sharex=True)
    for guard, group in sorted(by_guard.items()):
        steps = [int(r["step"]) for r in group]
        axes[0].plot(steps, [float(r["drift_rel"]) for r in group], marker="o", label=guard)
        axes[1].plot(steps, [float(r["readout_kl_teacher_to_student"]) for r in group], marker="o", label=guard)
    axes[0].set_ylabel("relative state drift")
    axes[1].set_ylabel("teacher-forced readout KL")
    axes[1].set_xlabel("rollout step")
    for ax in axes:
        ax.grid(True, alpha=0.2)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "guard_rollout_tradeoff.png")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("out/spectral_guard"))
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--samples-per-label", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--pi-steps", type=int, default=2)
    parser.add_argument(
        "--pi-steps-list",
        default="",
        help="comma-separated power-iteration steps to sweep, for example 1,2,4,6; defaults to --pi-steps",
    )
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--noise-scale", type=float, default=0.06)
    parser.add_argument("--perturb-gain", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--rho-granularity", choices=["layer", "layer_head"], default="layer")
    parser.add_argument("--clip-gammas", default="1.0", help="comma-separated fixed clip strengths, for example 1.0,0.75,0.5,0.25")
    parser.add_argument("--violation-aware", action="store_true", help="also run a violation-aware gamma schedule")
    return parser.parse_args()


def parse_pi_steps(args: argparse.Namespace) -> list[int]:
    if not args.pi_steps_list.strip():
        return [args.pi_steps]
    return [int(x.strip()) for x in args.pi_steps_list.split(",") if x.strip()]


def parse_clip_modes(args: argparse.Namespace) -> list[tuple[str, float | str]]:
    modes: list[tuple[str, float | str]] = []
    for raw in args.clip_gammas.split(","):
        raw = raw.strip()
        if raw:
            gamma = float(raw)
            modes.append((f"g{gamma:g}", gamma))
    if args.violation_aware:
        modes.append(("aware", "aware"))
    return modes


def run_once(args: argparse.Namespace, model: RWKV7RNN, pi_steps: int, out_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== PowerIteration steps={pi_steps} ===")
    teacher_rows, sigmas = collect_teacher_spectra(model, args, pi_steps)
    write_csv(out_dir / "teacher_sigma_tokens.csv", teacher_rows)
    layer_rows, head_rows, group_rows = summarize_teacher(teacher_rows)
    write_csv(out_dir / "teacher_sigma_by_layer.csv", layer_rows)
    write_csv(out_dir / "teacher_sigma_by_head.csv", head_rows)
    write_csv(out_dir / "teacher_sigma_by_group.csv", group_rows)
    plot_teacher(out_dir, teacher_rows, sigmas, model)

    if args.rho_granularity == "layer_head":
        rhos = layer_head_thresholds(teacher_rows, model.info.n_layer, model.info.n_head)
    else:
        rhos = layer_thresholds(teacher_rows, model.info.n_layer)
    rho_rows = threshold_rows(rhos, pi_steps)
    write_csv(out_dir / "rho_thresholds_by_layer.csv", rho_rows)
    print(
        f"per-{args.rho_granularity} rho thresholds:",
        {name: (float(values.min()), float(values.max())) for name, values in sorted(rhos.items())},
    )
    prompt = TEXT_SETS["story"][0]
    tokens, clean_states, clean_logits = greedy_teacher_rollout(model, prompt, args.rollout_steps)
    clip_modes = parse_clip_modes(args)
    keep_plain_names = len(clip_modes) == 1 and clip_modes[0][0] == "g1"
    rollout_rows = run_student(
        model,
        prompt,
        tokens,
        clean_states,
        clean_logits,
        "none",
        None,
        args.noise_scale,
        args.perturb_gain,
        pi_steps,
        clip_gamma_name="none",
    )
    for name, rho in rhos.items():
        for gamma_name, gamma in clip_modes:
            guard_name = name if keep_plain_names else f"{name}_{gamma_name}"
            rollout_rows.extend(
                run_student(
                    model,
                    prompt,
                    tokens,
                    clean_states,
                    clean_logits,
                    guard_name,
                    rho,
                    args.noise_scale,
                    args.perturb_gain,
                    pi_steps,
                    gamma,
                    gamma_name,
                )
            )
    clean_rows = run_clean_guard_harm(model, prompt, tokens, clean_states, clean_logits, "none", None, pi_steps, clip_gamma_name="none")
    for name, rho in rhos.items():
        for gamma_name, gamma in clip_modes:
            guard_name = name if keep_plain_names else f"{name}_{gamma_name}"
            clean_rows.extend(run_clean_guard_harm(model, prompt, tokens, clean_states, clean_logits, guard_name, rho, pi_steps, gamma, gamma_name))
    summary = summarize_rollout(rollout_rows)
    clean_summary = summarize_rollout(clean_rows)
    for row in rollout_rows + clean_rows + summary + clean_summary:
        row["pi_steps"] = pi_steps
    write_csv(out_dir / "guard_rollout_metrics.csv", rollout_rows)
    write_csv(out_dir / "guard_clean_teacher_forced_metrics.csv", clean_rows)
    write_csv(out_dir / "guard_summary.csv", summary)
    write_csv(out_dir / "guard_clean_teacher_forced_summary.csv", clean_summary)
    plot_rollout(out_dir, rollout_rows)

    print("\nGuard summary:")
    for row in summary:
        print(
            f"{row['guard']:9s} drift_mean={row['drift_mean']:.4f} drift_final={row['drift_final']:.4f} "
            f"kl_mean={row['kl_mean']:.4f} clipped={row['clipped_fraction_mean']:.3f}"
        )
    print("\nClean teacher-forced guard harm:")
    for row in clean_summary:
        print(
            f"{row['guard']:9s} drift_mean={row['drift_mean']:.4f} "
            f"kl_mean={row['kl_mean']:.4f} clipped={row['clipped_fraction_mean']:.3f}"
        )
    print(f"\nwrote {out_dir}")
    return summary, clean_summary, rho_rows


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    model = RWKV7RNN(args.model_path, device=args.device, dtype=dtype, compile_steps=args.compile)
    print(f"loaded {args.model_path} layers={model.info.n_layer} heads={model.info.n_head}")

    pi_steps_list = parse_pi_steps(args)
    all_summary = []
    all_clean_summary = []
    all_rho_rows = []
    for pi_steps in pi_steps_list:
        run_dir = args.out_dir if len(pi_steps_list) == 1 else args.out_dir / f"pi_steps_{pi_steps}"
        summary, clean_summary, rho_rows = run_once(args, model, pi_steps, run_dir)
        all_summary.extend(summary)
        all_clean_summary.extend(clean_summary)
        all_rho_rows.extend(rho_rows)

    if len(pi_steps_list) > 1:
        write_csv(args.out_dir / "guard_summary_all_pi.csv", all_summary)
        write_csv(args.out_dir / "guard_clean_teacher_forced_summary_all_pi.csv", all_clean_summary)
        write_csv(args.out_dir / "rho_thresholds_by_layer_all_pi.csv", all_rho_rows)
        print(f"\nwrote sweep summaries to {args.out_dir}")


if __name__ == "__main__":
    main()
