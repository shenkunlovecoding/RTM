from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from .rwkv7_core import RWKV7, RWKV7Config, make_muon_optimizer
except ImportError:
    from rwkv7_core import RWKV7, RWKV7Config, make_muon_optimizer


def main() -> None:
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = RWKV7Config(
        vocab_size=128,
        n_layer=2,
        n_embd=64,
        ctx_len=32,
        head_size=16,
        dim_ffn=256,
    )
    model = RWKV7(config).to(device)
    muon, adam = make_muon_optimizer(model, muon_lr=2e-4, adam_lr=1e-3, weight_decay=0.1)

    for step in range(3):
        x = torch.randint(0, config.vocab_size, (2, 17), device=device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, config.vocab_size), x[:, 1:].reshape(-1))
        muon.zero_grad(set_to_none=True)
        adam.zero_grad(set_to_none=True)
        loss.backward()
        muon.step()
        adam.step()
        print(step, float(loss.detach()))

    print("muon groups", len(muon.param_groups[0]["params"]))
    print("adam groups", [len(g["params"]) for g in adam.param_groups])


if __name__ == "__main__":
    main()
