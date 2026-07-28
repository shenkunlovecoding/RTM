from __future__ import annotations

import json
import runpy
from pathlib import Path

import torch


def main() -> None:
    helpers = runpy.run_path(
        "autoresearch/architecture-audit-260728-1304/precision_ablation.py"
    )
    torch.set_num_threads(16)
    train_tokens = helpers["byte_tokens"](
        Path("data/smollm_corpus_2b/train-00000.parquet"),
        from_tail=False,
        target_bytes=1_000_000,
    )
    valid_tokens = helpers["byte_tokens"](
        Path("data/smollm_corpus_2b/train-00015.parquet"),
        from_tail=True,
        target_bytes=200_000,
    )
    train_batches = helpers["make_batches"](
        train_tokens,
        600,
        4,
        16,
        20260728,
    )
    valid_batches = helpers["make_batches"](
        valid_tokens,
        12,
        4,
        16,
        20260729,
    )
    run_variant = helpers["run_variant"]
    variants = [
        run_variant(
            True,
            train_batches,
            valid_batches,
            rank_style="simplified",
            rope_fraction=0.0,
            variant_name="rank8_rope0",
        ),
        run_variant(
            True,
            train_batches,
            valid_batches,
            rank_style="official",
            rope_fraction=0.0,
            variant_name="official_rank_rope0",
        ),
        run_variant(
            True,
            train_batches,
            valid_batches,
            rank_style="simplified",
            rope_fraction=0.25,
            variant_name="rank8_rope25",
        ),
        run_variant(
            True,
            train_batches,
            valid_batches,
            rank_style="official",
            rope_fraction=0.25,
            variant_name="official_rank_rope25",
        ),
    ]
    print(
        json.dumps(
            {
                "metric": "validation byte-level CE for P1 architecture controls",
                "variants": variants,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
