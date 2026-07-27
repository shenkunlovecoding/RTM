from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    import umap
except ImportError:
    umap = None

try:
    from ..rwkv7_reference.rwkv7_rnn_infer import RWKV7RNN
except ImportError:
    from rwkv7_rnn_infer import RWKV7RNN


TEXT_SETS = {
    "code": [
        "Write a Python function that computes the longest common subsequence using dynamic programming.",
        "Explain how to implement a lock-free ring buffer in C++ with atomic indices.",
        "Refactor this JavaScript React component to avoid unnecessary renders and stale closures.",
        "Design a CUDA kernel for tiled matrix multiplication and discuss shared memory bank conflicts.",
        "Given a SQL schema for orders and users, write a query to compute monthly retention cohorts.",
        "Implement a parser combinator for arithmetic expressions with precedence and associativity.",
        "Show a Rust enum-based state machine for a TCP connection handshake.",
        "Debug a PyTorch training loop where gradients become NaN after mixed precision scaling.",
        "Create a minimal HTTP server in Go that streams JSON lines to connected clients.",
        "Describe how a compiler lowers closures into environment structs and function pointers.",
        "Optimize a Python data pipeline that spends most time in small pandas groupby operations.",
        "Write tests for an LRU cache and cover eviction, update, and repeated reads.",
    ],
    "math": [
        "Prove that every finite subgroup of the multiplicative group of a field is cyclic.",
        "Let A be a symmetric positive definite matrix. Explain why conjugate gradients converges.",
        "Compute the eigenvalues of a two by two rotation matrix and interpret them geometrically.",
        "Derive the gradient of softmax cross entropy with respect to the logits.",
        "Show that the Fourier transform converts convolution into pointwise multiplication.",
        "Find the expected number of samples needed to observe every coupon in the coupon collector problem.",
        "Use Bayes theorem to update the posterior probability after observing a positive diagnostic test.",
        "Explain why the determinant measures signed volume scaling under a linear map.",
        "Solve the recurrence T(n)=2T(n/2)+n log n using the Master theorem.",
        "Derive the normal equations for least squares linear regression.",
        "Explain the difference between pointwise convergence and uniform convergence.",
        "Use Lagrange multipliers to maximize entropy subject to a fixed mean.",
    ],
    "news": [
        "The central bank announced that interest rates would remain unchanged after the latest policy meeting.",
        "Researchers reported a new battery chemistry that improves cycle life in cold environments.",
        "A major shipping route reopened after several days of disruption caused by severe weather.",
        "The city council approved funding for expanded public transit service and safer pedestrian crossings.",
        "A cybersecurity agency warned companies to patch a widely exploited vulnerability in edge devices.",
        "Global grain prices fell after forecasts showed better than expected rainfall across key regions.",
        "The space agency delayed the launch window while engineers reviewed telemetry from a fuel valve.",
        "A hospital network introduced an AI-assisted triage system after a six month pilot program.",
        "Manufacturers reported higher output as supply chains stabilized and new orders increased.",
        "A court ruled that the environmental review must be repeated before construction can continue.",
        "An international summit focused on water security, infrastructure finance, and climate adaptation.",
        "The software company released quarterly earnings that exceeded analyst revenue expectations.",
    ],
    "story": [
        "The old lighthouse keeper found a brass key hidden beneath a loose stone in the cellar.",
        "Mira packed three oranges, a compass, and a letter she had promised not to open.",
        "When the rain stopped, every window in the village reflected a different moon.",
        "The apprentice baker discovered that the oven whispered names just before sunrise.",
        "Jonah followed the map through the orchard until the trees began to rearrange themselves.",
        "A silver train arrived at midnight, though the abandoned station had no tracks left.",
        "The queen's messenger carried a blank scroll that grew heavier with every mile.",
        "Nia learned to hear the river's memories by placing smooth stones under her tongue.",
        "The clockmaker repaired timepieces for ghosts who always paid with forgotten songs.",
        "At the edge of the desert, a blue door stood upright without walls or hinges.",
        "The captain kept a jar of wind on his desk for emergencies.",
        "Each winter, the mountain returned one item that climbers had lost years before.",
    ],
    "dialogue": [
        "User: I need help planning a two week trip to Japan. Assistant: Let's start with your dates and priorities.",
        "Customer: The package says delivered but it is not here. Support: I can check the carrier scan history.",
        "Student: Why does backpropagation need the chain rule? Tutor: Because each layer composes functions.",
        "Engineer: The latency spike appears after deployment. Reviewer: Compare allocation profiles before and after.",
        "Doctor: How long has the pain been present? Patient: It started yesterday evening after dinner.",
        "Manager: Can we ship the smaller milestone first? Lead: Yes, if we freeze the schema this week.",
        "Interviewer: Explain a time you handled ambiguity. Candidate: I gathered constraints and built a prototype.",
        "User: Summarize this article in three bullets. Assistant: Send the text and I will condense it.",
        "Designer: The button feels too prominent. Developer: I can reduce contrast and preserve accessibility.",
        "Parent: Did you finish your homework? Child: Almost, I still need to check the last problem.",
        "Pilot: Requesting descent clearance. Controller: Descend and maintain flight level two four zero.",
        "Chef: Taste the broth before adding salt. Apprentice: It needs acidity more than salt.",
    ],
    "chinese": [
        "请用简洁的语言解释为什么梯度裁剪可以缓解训练过程中的不稳定。",
        "这座城市在雨季会出现短暂的内涝，因此新的排水系统必须留有冗余。",
        "如果把注意力机制看成信息路由，那么状态空间模型更像持续更新的记忆。",
        "研究团队发现，较小的模型在合成任务上也会形成清晰的内部表征。",
        "用户希望系统先给出可运行的代码，再解释关键设计取舍。",
        "古镇的青石路在清晨泛着微光，店铺还没有开门，河面十分安静。",
        "我们需要比较不同优化器在相同批量和学习率下的收敛速度。",
        "这个实验的目标不是追求最高精度，而是观察隐藏状态的几何结构。",
        "如果样本标签在降维图上自然分开，说明模型状态携带了任务信息。",
        "请把这些论文转换为 Markdown，并保持公式、标题和引用尽量完整。",
        "训练日志显示损失下降很快，但泛化性能仍需要单独验证。",
        "在长文本推理中，缓存状态可以避免重复计算已经处理过的前缀。",
    ],
}

COLORS = {
    "code": "#2563eb",
    "math": "#dc2626",
    "news": "#16a34a",
    "story": "#9333ea",
    "dialogue": "#f59e0b",
    "chinese": "#0f766e",
}


def reduce_embeddings(x: np.ndarray, seed: int, pca_pre_dims: int, tsne_perplexity: float, tsne_iter: int):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    x_scaled = StandardScaler().fit_transform(x)
    pca_dims = min(pca_pre_dims, x_scaled.shape[0] - 1, x_scaled.shape[1])
    pca_model = PCA(n_components=pca_dims, random_state=seed, svd_solver="randomized")
    x_pca = pca_model.fit_transform(x_scaled)
    print(f"PCA pre dims {pca_dims}, explained variance {pca_model.explained_variance_ratio_.sum():.3f}")

    out = {"pca": x_pca[:, :2]}
    perplexity = min(tsne_perplexity, max(5, (x.shape[0] - 1) // 3))
    out["tsne"] = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=tsne_iter,
        random_state=seed,
    ).fit_transform(x_pca)

    if umap is not None:
        out["umap"] = umap.UMAP(
            n_components=2,
            n_neighbors=min(15, x.shape[0] - 1),
            min_dist=0.08,
            random_state=seed,
        ).fit_transform(x_pca)
    return out


def plot(path: Path, emb: np.ndarray, labels: np.ndarray, label_names: list[str], title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=160)
    for i, name in enumerate(label_names):
        idx = labels == i
        ax.scatter(emb[idx, 0], emb[idx, 1], s=28, alpha=0.78, linewidths=0, c=COLORS[name], label=name)
    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.grid(True, alpha=0.18)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_csv(path: Path, emb: np.ndarray, labels: np.ndarray, texts: list[str], label_names: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "label_id", "label", "text"])
        for row, label, text in zip(emb, labels, texts, strict=True):
            writer.writerow([float(row[0]), float(row[1]), int(label), label_names[int(label)], text])


def collect(model: RWKV7RNN, args: argparse.Namespace):
    label_names = list(TEXT_SETS)
    texts = []
    labels = []
    states = []
    with torch.no_grad():
        for label_id, label in enumerate(label_names):
            prompts = TEXT_SETS[label]
            if args.samples_per_label > len(prompts):
                prompts = prompts + random.choices(prompts, k=args.samples_per_label - len(prompts))
            prompts = prompts[: args.samples_per_label]
            for text in prompts:
                _, state, tokens = model.prefill(text, max_tokens=args.max_tokens)
                vec = model.state_vector(state, part=args.state_part).cpu().numpy().astype(np.float32)
                states.append(vec)
                labels.append(label_id)
                texts.append(text)
            print(f"collected {len(prompts)} prompts for {label}")
    x = np.stack(states)
    y = np.asarray(labels, dtype=np.int64)
    return x, y, texts, label_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("out/pretrained_text_state_geometry"))
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--state-part", choices=["all", "kv", "x"], default="all")
    parser.add_argument("--samples-per-label", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--pca-pre-dims", type=int, default=32)
    parser.add_argument("--tsne-perplexity", type=float, default=12)
    parser.add_argument("--tsne-iter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    model = RWKV7RNN(args.model_path, device=args.device, dtype=dtype, compile_steps=args.compile)
    print(
        f"loaded {args.model_path} layers={model.info.n_layer} emb={model.info.n_embd} "
        f"heads={model.info.n_head} head_size={model.info.head_size} dtype={args.dtype}"
    )

    x, labels, texts, label_names = collect(model, args)
    print(f"state matrix {x.shape}, part={args.state_part}")
    np.savez_compressed(args.out_dir / "text_states_flat.npz", states=x, labels=labels, label_names=np.asarray(label_names), texts=np.asarray(texts))

    embeddings = reduce_embeddings(x, args.seed, args.pca_pre_dims, args.tsne_perplexity, args.tsne_iter)
    for name, emb in embeddings.items():
        np.save(args.out_dir / f"{name}.npy", emb)
        write_csv(args.out_dir / f"{name}.csv", emb, labels, texts, label_names)
        plot(args.out_dir / f"{name}.png", emb, labels, label_names, f"Pretrained RWKV7 text states {name.upper()}")
        print(f"wrote {args.out_dir / f'{name}.png'}")


if __name__ == "__main__":
    main()
