from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from .rwkv7_core import RWKV7, RWKV7Config, make_sso_optimizer
except ImportError:
    from rwkv7_core import RWKV7, RWKV7Config, make_sso_optimizer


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
    sso, adam = make_sso_optimizer(
        model,
        sso_lr=2e-4,
        adam_lr=1e-3,
        weight_decay=0.1,
        power_steps=1,
        use_compile=False,
    )

    x = torch.randint(0, config.vocab_size, (2, 16), device=device)
    y = torch.randint(0, config.vocab_size, (2, 16), device=device)
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), y.reshape(-1))
    loss.backward()
    sso.step()
    adam.step()

    assert torch.isfinite(loss)
    assert all(torch.isfinite(param).all() for param in model.parameters())
    stats = sso.get_stats()
    print("sso_smoke loss", float(loss.detach()))
    print("sso_smoke sphere_matrices", len(sso.specs))
    print("sso_smoke retractions", stats["num_retractions"])


if __name__ == "__main__":
    main()
