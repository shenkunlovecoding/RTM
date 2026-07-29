from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

try:
    from .rwkv7_core import RWKV7, RWKV7Config, make_muon_optimizer, make_optimizer, make_sso_optimizer
    from .rwkv7_engram import ENGRAM_VARIANTS, EngramConfig
except ImportError:
    from rwkv7_core import RWKV7, RWKV7Config, make_muon_optimizer, make_optimizer, make_sso_optimizer
    from rwkv7_engram import ENGRAM_VARIANTS, EngramConfig


os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/rwkv7_torch_extensions")

PAD = 0
COPY = 1
COUNT = 2
MQAR = 3
NGRAM = 79
SEP = 4
PAIR = 5
QUERY = 6
EOS = 7
DATA0 = 8
VALUE0 = 32
COUNT0 = 48
VOCAB_SIZE = 80


@dataclass
class Batch:
    x: torch.Tensor
    y: torch.Tensor
    mask: torch.Tensor


def _finish(rows: list[list[int]], masks: list[list[bool]], ctx_len: int, device: torch.device) -> Batch:
    seq_len = ctx_len + 1
    for row, mask in zip(rows, masks):
        if len(row) > seq_len:
            raise ValueError(f"sequence length {len(row)} exceeds {seq_len}")
        pad = seq_len - len(row)
        row.extend([PAD] * pad)
        mask.extend([False] * pad)
    seq = torch.tensor(rows, device=device, dtype=torch.long)
    mask_t = torch.tensor(masks, device=device, dtype=torch.bool)
    return Batch(seq[:, :-1], seq[:, 1:], mask_t[:, 1:])


def make_copy_batch(batch_size: int, ctx_len: int, device: torch.device, payload_len: int = 8, alphabet: int = 16) -> Batch:
    rows: list[list[int]] = []
    masks: list[list[bool]] = []
    for _ in range(batch_size):
        payload = [DATA0 + random.randrange(alphabet) for _ in range(payload_len)]
        row = [COPY] + payload + [SEP] + payload + [EOS]
        mask = [False] * (1 + payload_len + 1) + [True] * payload_len + [False]
        rows.append(row)
        masks.append(mask)
    return _finish(rows, masks, ctx_len, device)


def make_count_batch(batch_size: int, ctx_len: int, device: torch.device, bits_len: int = 16) -> Batch:
    rows: list[list[int]] = []
    masks: list[list[bool]] = []
    for _ in range(batch_size):
        bits = [random.randrange(2) for _ in range(bits_len)]
        count = sum(bits)
        bit_tokens = [DATA0 + b for b in bits]
        row = [COUNT] + bit_tokens + [SEP, COUNT0 + count, EOS]
        mask = [False] * (1 + bits_len + 1) + [True, False]
        rows.append(row)
        masks.append(mask)
    return _finish(rows, masks, ctx_len, device)


def make_mqar_batch(batch_size: int, ctx_len: int, device: torch.device, n_pairs: int = 4, n_query: int = 4) -> Batch:
    rows: list[list[int]] = []
    masks: list[list[bool]] = []
    key_space = 16
    val_space = 16
    for _ in range(batch_size):
        keys = random.sample(range(key_space), n_pairs)
        values = [random.randrange(val_space) for _ in range(n_pairs)]
        table = dict(zip(keys, values, strict=True))

        row = [MQAR]
        mask = [False]
        for key, value in zip(keys, values, strict=True):
            row += [PAIR, DATA0 + key, VALUE0 + value]
            mask += [False, False, False]
        row += [SEP]
        mask += [False]
        for key in random.choices(keys, k=n_query):
            row += [QUERY, DATA0 + key, VALUE0 + table[key]]
            mask += [False, False, True]
        row += [EOS]
        mask += [False]
        rows.append(row)
        masks.append(mask)
    return _finish(rows, masks, ctx_len, device)


def make_ngram_batch(batch_size: int, ctx_len: int, device: torch.device) -> Batch:
    """Local pair-to-token task that gives learned n-gram content a clean signal."""

    rows: list[list[int]] = []
    masks: list[list[bool]] = []
    triples = max(1, min(8, (ctx_len - 2) // 3))
    for _ in range(batch_size):
        row = [NGRAM]
        mask = [False]
        for _ in range(triples):
            left = random.randrange(16)
            right = random.randrange(16)
            target = (7 * left + 13 * right) % 16
            row += [DATA0 + left, DATA0 + right, VALUE0 + target]
            mask += [False, False, True]
        row += [EOS]
        mask += [False]
        rows.append(row)
        masks.append(mask)
    return _finish(rows, masks, ctx_len, device)


TASKS = {
    "copy": make_copy_batch,
    "count": make_count_batch,
    "mqar": make_mqar_batch,
    "ngram": make_ngram_batch,
}


def make_batch(task: str, batch_size: int, ctx_len: int, device: torch.device) -> Batch:
    return TASKS[task](batch_size, ctx_len, device)


def masked_loss_and_acc(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, float]:
    flat_logits = logits.float().reshape(-1, logits.size(-1))
    flat_y = y.reshape(-1)
    flat_mask = mask.reshape(-1)
    losses = F.cross_entropy(flat_logits, flat_y, reduction="none")
    loss = losses[flat_mask].mean()
    pred = flat_logits.argmax(dim=-1)
    acc = (pred[flat_mask] == flat_y[flat_mask]).float().mean().item()
    return loss, acc


@torch.no_grad()
def evaluate(model: RWKV7, task: str, batch_size: int, ctx_len: int, device: torch.device, repeats: int) -> tuple[float, float]:
    model.eval()
    losses = []
    accs = []
    for _ in range(repeats):
        batch = make_batch(task, batch_size, ctx_len, device)
        loss, acc = masked_loss_and_acc(model(batch.x), batch.y, batch.mask)
        losses.append(float(loss))
        accs.append(acc)
    model.train()
    return sum(losses) / len(losses), sum(accs) / len(accs)


def build_model(args: argparse.Namespace, device: torch.device) -> RWKV7:
    engram = None
    if args.engram_variant != "dense":
        layers = tuple(int(value) for value in args.engram_layers.split(","))
        engram = EngramConfig(
            layers=layers,
            variant=args.engram_variant,
            memory_dim=args.engram_dim,
            table_size=args.engram_table_size,
            ngram_orders=tuple(int(value) for value in args.engram_orders.split(",")),
            hash_heads=args.engram_hash_heads,
            seed=args.seed,
        )
    config = RWKV7Config(
        vocab_size=VOCAB_SIZE,
        n_layer=args.layers,
        n_embd=args.embd,
        ctx_len=args.ctx_len,
        head_size=args.head_size,
        dim_ffn=args.ffn,
        lora_rank_style="simplified",
        backend=args.backend,
        engram=engram,
    )
    model = RWKV7(config).to(device)
    if args.backend == "cuda":
        model = model.bfloat16()
    return model


def make_opts(model: RWKV7, args: argparse.Namespace):
    if args.optimizer == "sso":
        sso_lr = args.lr if args.sso_lr is None else args.sso_lr
        return make_sso_optimizer(
            model,
            sso_lr=sso_lr,
            adam_lr=args.lr,
            weight_decay=args.weight_decay,
            momentum=args.sso_momentum,
            radius_scale=args.sso_radius_scale,
            power_steps=args.sso_power_steps,
            use_compile=args.sso_use_compile,
        )
    if args.optimizer == "muon":
        muon_lr = args.lr if args.muon_lr is None else args.muon_lr
        return make_muon_optimizer(
            model,
            muon_lr=muon_lr,
            adam_lr=args.lr,
            weight_decay=args.weight_decay,
            adjust_lr_fn=args.muon_adjust_lr_fn,
        )
    return (make_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, eps=1e-8),)


def train_one(task: str, args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = build_model(args, device)
    opts = make_opts(model, args)

    t0 = time.time()
    print(f"\n== {task} ==")
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"variant={args.engram_variant} parameters={total} trainable={trainable}")
    for step in range(1, args.steps + 1):
        batch = make_batch(task, args.batch_size, args.ctx_len, device)
        logits = model(batch.x)
        loss, acc = masked_loss_and_acc(logits, batch.y, batch.mask)

        for opt in opts:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for opt in opts:
            opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            eval_loss, eval_acc = evaluate(model, task, args.eval_batch_size, args.ctx_len, device, args.eval_repeats)
            elapsed = time.time() - t0
            print(
                f"step {step:4d} train_loss {float(loss.detach()):.4f} train_acc {acc:.3f} "
                f"eval_loss {eval_loss:.4f} eval_acc {eval_acc:.3f} elapsed {elapsed:.1f}s"
            )
            for layer, engram in model.engrams.items():
                stats = " ".join(f"{key}={value:.4f}" for key, value in engram.last_stats.items())
                print(f"  engram_layer={layer} {stats}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["all", *TASKS.keys()], default="all")
    parser.add_argument("--backend", choices=["torch", "cuda"], default="cuda")
    parser.add_argument(
        "--optimizer",
        choices=["adamw", "muon", "sso"],
        default="adamw",
        help="Within RTM, sso selects the local MuonSphere optimizer.",
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--eval-repeats", type=int, default=4)
    parser.add_argument("--ctx-len", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--embd", type=int, default=64)
    parser.add_argument("--head-size", type=int, default=64)
    parser.add_argument("--ffn", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--muon-adjust-lr-fn", choices=["original", "match_rms_adamw"], default="match_rms_adamw")
    parser.add_argument("--sso-lr", type=float)
    parser.add_argument("--sso-momentum", type=float, default=0.95)
    parser.add_argument("--sso-radius-scale", type=float, default=2.0)
    parser.add_argument("--sso-power-steps", type=int, default=2)
    parser.add_argument("--sso-use-compile", action="store_true")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--engram-variant", choices=["dense", *sorted(ENGRAM_VARIANTS)], default="dense")
    parser.add_argument("--engram-layers", default="1")
    parser.add_argument("--engram-dim", type=int, default=64)
    parser.add_argument("--engram-table-size", type=int, default=257)
    parser.add_argument("--engram-orders", default="2,3")
    parser.add_argument("--engram-hash-heads", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.backend == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA backend requested but CUDA is not available")
    if args.backend == "cuda" and args.ctx_len % 16 != 0:
        raise SystemExit("CUDA backend requires --ctx-len divisible by 16")
    device = torch.device("cuda" if args.backend == "cuda" else "cpu")
    tasks = list(TASKS) if args.task == "all" else [args.task]
    print(
        f"device={device} backend={args.backend} optimizer={args.optimizer} "
        f"L={args.layers} D={args.embd} ctx={args.ctx_len} steps={args.steps} "
        f"engram={args.engram_variant}"
    )
    for task in tasks:
        train_one(task, args, device)


if __name__ == "__main__":
    main()
