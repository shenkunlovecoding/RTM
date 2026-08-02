from pathlib import Path

import torch

from research.rtm1.slow_tokenizer import RWKV_TOKENIZER
from research.rtm1.vocab_pruning import prune_model_state_dict, select_keep_ids


VOCAB = Path(__file__).parents[3] / "vocab" / "rwkv_vocab_v20230424.txt"


def test_slow_tokenizer_pruned_roundtrip() -> None:
    tokenizer = RWKV_TOKENIZER(VOCAB)
    keep_ids = select_keep_ids(tokenizer, 1024)
    pruned = tokenizer.prune(set(keep_ids))
    text = "The quick brown fox. 你好，RTM-1.1-XL!"
    encoded = pruned.encode(text)
    assert pruned.decode(encoded) == text
    assert len(keep_ids) == 1024
    assert len(tokenizer.single_byte_ids()) == 256
    assert 0 in keep_ids


def test_prune_model_state_selects_embedding_and_head_rows() -> None:
    state = {
        "emb.weight": torch.arange(20, dtype=torch.float32).reshape(10, 2),
        "lm_head.weight": torch.arange(30, dtype=torch.float32).reshape(10, 3),
        "other": torch.ones(1),
    }
    result = prune_model_state_dict(state, [0, 4, 9])
    assert result["emb.weight"].shape == (3, 2)
    assert result["lm_head.weight"].shape == (3, 3)
    assert torch.equal(result["emb.weight"], state["emb.weight"][[0, 4, 9]])
    assert torch.equal(result["other"], state["other"])

