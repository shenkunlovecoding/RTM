from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

try:
    from pyrwkv_tokenizer import RWKVTokenizer
except ImportError:
    RWKVTokenizer = None


torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
torch._C._jit_set_autocast_mode(False)


@dataclass
class RWKV7RNNInfo:
    n_layer: int
    n_embd: int
    vocab_size: int
    n_head: int
    head_size: int


def infer_model_info(weights: dict[str, torch.Tensor]) -> RWKV7RNNInfo:
    n_layer = max(int(k.split(".")[1]) for k in weights if k.startswith("blocks.")) + 1
    vocab_size, n_embd = weights["emb.weight"].shape
    n_head, head_size = weights["blocks.0.att.r_k"].shape
    return RWKV7RNNInfo(n_layer=n_layer, n_embd=n_embd, vocab_size=vocab_size, n_head=n_head, head_size=head_size)


def time_mixing_step(
    layer_id: int,
    h: int,
    n: int,
    x,
    x_prev,
    v_first,
    state,
    x_r,
    x_w,
    x_k,
    x_v,
    x_a,
    x_g,
    w0,
    w1,
    w2,
    a0,
    a1,
    a2,
    v0,
    v1,
    v2,
    g1,
    g2,
    k_k,
    k_a,
    r_k,
    kw,
    vw,
    rw,
    ow,
    ln_w,
    ln_b,
):
    xx = x_prev - x
    xr = x + xx * x_r
    xw = x + xx * x_w
    xk = x + xx * x_k
    xv = x + xx * x_v
    xa = x + xx * x_a
    xg = x + xx * x_g

    r = rw @ xr
    w = torch.tanh(xw @ w1) @ w2
    k = kw @ xk
    v = vw @ xv
    a = torch.sigmoid(a0 + (xa @ a1) @ a2)
    g = torch.sigmoid(xg @ g1) @ g2

    kk = k * k_k
    kk = F.normalize(kk.view(h, n), dim=-1, p=2.0).view(-1)
    k = k * (1 + (a - 1) * k_a)

    if layer_id == 0:
        v_first = v
    else:
        v = v + (v_first - v) * torch.sigmoid(v0 + (xv @ v1) @ v2)

    w = w0 + w.float()
    w = torch.exp(-0.606531 * torch.sigmoid(w))

    vk = v.view(h, n, 1) @ k.view(h, 1, n)
    ab = (-kk).view(h, n, 1) @ (kk * a).view(h, 1, n)
    state = state * w.view(h, 1, n) + state @ ab.float() + vk.float()
    out = state.to(dtype=x.dtype) @ r.view(h, n, 1)

    out = F.group_norm(out.view(1, h * n), num_groups=h, weight=ln_w, bias=ln_b, eps=64e-5).view(h * n)
    out = out + ((r * k * r_k).view(h, n).sum(dim=-1, keepdim=True) * v.view(h, n)).view(h * n)
    return ow @ (out * g), x, state, v_first


def channel_mixing_step(x, x_prev, x_k, kw, vw):
    xx = x_prev - x
    k = x + xx * x_k
    k = torch.relu(kw @ k) ** 2
    return vw @ k, x


def _maybe_compile(fn, enabled: bool):
    if not enabled:
        return fn
    try:
        return torch.compile(fn, mode="max-autotune", fullgraph=True, dynamic=False)
    except Exception:
        return fn


class RWKV7RNN:
    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        compile_steps: bool = True,
    ):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.dtype = dtype
        self.z = torch.load(self.model_path, map_location=self.device, weights_only=True, mmap=True)
        self.info = infer_model_info(self.z)
        self.time_mixing = _maybe_compile(time_mixing_step, compile_steps)
        self.channel_mixing = _maybe_compile(channel_mixing_step, compile_steps)
        self._prepare_weights()
        if RWKVTokenizer is None:
            raise RuntimeError("pyrwkv_tokenizer is required for text inference")
        self.tokenizer = RWKVTokenizer()

    def _prepare_weights(self) -> None:
        z = self.z
        for key in list(z.keys()):
            if key.endswith("att.w0"):
                z[key] = z[key].float()
            else:
                z[key] = z[key].to(device=self.device, dtype=self.dtype)
            z[key] = z[key].squeeze()
            if key.endswith("att.r_k"):
                z[key] = z[key].flatten()

        z["emb.weight"] = F.layer_norm(
            z["emb.weight"],
            (self.info.n_embd,),
            weight=z["blocks.0.ln0.weight"],
            bias=z["blocks.0.ln0.bias"],
        )
        z["blocks.0.att.v0"] = z["blocks.0.att.a0"]
        z["blocks.0.att.v1"] = z["blocks.0.att.a1"]
        z["blocks.0.att.v2"] = z["blocks.0.att.a2"]

    def zero_state(self) -> list[torch.Tensor]:
        state: list[torch.Tensor] = []
        for _ in range(self.info.n_layer):
            state.append(torch.zeros(self.info.n_embd, dtype=self.dtype, device=self.device))
            state.append(torch.zeros((self.info.n_head, self.info.head_size, self.info.head_size), dtype=torch.float32, device=self.device))
            state.append(torch.zeros(self.info.n_embd, dtype=self.dtype, device=self.device))
        return state

    @torch.no_grad()
    def forward_token(self, token: int, state: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        z = self.z
        x = z["emb.weight"][token]
        v_first = torch.empty_like(x)

        for i in range(self.info.n_layer):
            bbb = f"blocks.{i}."
            att = f"blocks.{i}.att."
            ffn = f"blocks.{i}.ffn."

            xx = F.layer_norm(x, (self.info.n_embd,), weight=z[bbb + "ln1.weight"], bias=z[bbb + "ln1.bias"])
            xx, state[i * 3 + 0], state[i * 3 + 1], v_first = self.time_mixing(
                i,
                self.info.n_head,
                self.info.head_size,
                xx,
                state[i * 3 + 0],
                v_first,
                state[i * 3 + 1],
                z[att + "x_r"],
                z[att + "x_w"],
                z[att + "x_k"],
                z[att + "x_v"],
                z[att + "x_a"],
                z[att + "x_g"],
                z[att + "w0"],
                z[att + "w1"],
                z[att + "w2"],
                z[att + "a0"],
                z[att + "a1"],
                z[att + "a2"],
                z[att + "v0"],
                z[att + "v1"],
                z[att + "v2"],
                z[att + "g1"],
                z[att + "g2"],
                z[att + "k_k"],
                z[att + "k_a"],
                z[att + "r_k"],
                z[att + "key.weight"],
                z[att + "value.weight"],
                z[att + "receptance.weight"],
                z[att + "output.weight"],
                z[att + "ln_x.weight"],
                z[att + "ln_x.bias"],
            )
            x = x + xx

            xx = F.layer_norm(x, (self.info.n_embd,), weight=z[bbb + "ln2.weight"], bias=z[bbb + "ln2.bias"])
            xx, state[i * 3 + 2] = self.channel_mixing(xx, state[i * 3 + 2], z[ffn + "x_k"], z[ffn + "key.weight"], z[ffn + "value.weight"])
            x = x + xx

        x = F.layer_norm(x, (self.info.n_embd,), weight=z["ln_out.weight"], bias=z["ln_out.bias"])
        logits = z["head.weight"] @ x
        return logits, state

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, tokens: Iterable[int]) -> str:
        return self.tokenizer.decode(list(tokens))

    @torch.no_grad()
    def prefill(self, text: str, max_tokens: int | None = None) -> tuple[torch.Tensor, list[torch.Tensor], list[int]]:
        tokens = self.encode(text)
        if max_tokens is not None:
            tokens = tokens[:max_tokens]
        if not tokens:
            tokens = [0]
        state = self.zero_state()
        logits = torch.empty(self.info.vocab_size, dtype=self.dtype, device=self.device)
        for token in tokens:
            logits, state = self.forward_token(int(token), state)
        return logits, state, tokens

    @torch.no_grad()
    def state_vector(self, state: list[torch.Tensor], part: str = "all") -> torch.Tensor:
        chunks = []
        for i in range(self.info.n_layer):
            if part in {"all", "x"}:
                chunks.append(state[i * 3 + 0].float().flatten())
                chunks.append(state[i * 3 + 2].float().flatten())
            if part in {"all", "kv"}:
                chunks.append(state[i * 3 + 1].float().flatten())
        if not chunks:
            raise ValueError(f"unknown state part: {part}")
        return torch.cat(chunks)

    @torch.no_grad()
    def kv_state_stack(self, state: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack([state[i * 3 + 1].float() for i in range(self.info.n_layer)], dim=0)

    @torch.no_grad()
    def copy_state(self, state: list[torch.Tensor]) -> list[torch.Tensor]:
        return [x.clone() for x in state]
