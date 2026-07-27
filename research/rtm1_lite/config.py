from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RTM1Config:
    vocab_size: int = 65536
    n_embd: int = 256
    head_size: int = 64
    base_ffn: int = 768
    ctx_len: int = 512
    backend: str = "cuda"
    cuda_chunk_len: int = 16
    lora_rank_style: str = "simplified"
    taper_front: float = 1.5
    taper_back: float = 0.5
    loop_max: int = 8
    loop_start: int = 1
    loop_warmup_steps: int = 1000
    loop_sampling_start_step: int = -1
    loop_sampling_depths: tuple[int, ...] = (3, 4)
    loop_sampling_probs: tuple[float, ...] = (0.3, 0.7)
    # Paper-faithful Parcae diagonal injection and stochastic-depth recipe.
    parcae_mean_recurrence: int = 4
    parcae_mean_backprop_depth: int = 2
    parcae_sampling_scheme: str = "poisson-truncated-full"
    parcae_per_sequence: bool = True
    parcae_state_init: str = "like-init"
    parcae_state_init_std: float | None = None
    parcae_decay_target: float = 0.4472135954999579
    parcae_curriculum_steps: int = 5000
    parcae_curriculum_schedule: str = "linear"
    attnres_enabled: bool = False
    oe_enabled: bool = False
    tie_embeddings: bool = True
    logit_rescale: bool = True
    optimizer: str = "adamw"
    # Base values used when no module-wise calibration file is supplied.
    adamw_lr: float = 1e-4
    muon_lr: float = 5e-4
    weight_decay: float = 0.1
    batch_size: int = 2
    grad_accum: int = 1
    max_steps: int = 1000
    lr_warmup_steps: int = 1000
    log_every: int = 10
    eval_every: int = 1000
    eval_steps: int = 50
    eval_split: str = "validation"
    data_path: str = "data/train.txt"
    data_source: str = "local"
    tokenizer: str = "WorldTokenizer"
    seed: int = 42
    dataset_name: str = "noanabeshima/TinyStoriesV2"
    dataset_config: str | None = None
    dataset_files: dict[str, str] | None = None
    dataset_split: str = "train"
    measurement_steps: int = 50
    target_muon_update_rms: float = 0.3
    muon_msign_method: str = "polar_express"
    muon_correction_power_steps: int = 2
    muon_radius_scale: float = 2.0
    muon_module_lrs: dict[str, float] | None = None
    cold_muon_lr: float = 3e-4
    cold_muon_module_lrs: dict[str, float] | None = None
    cold_muon_sphere_threshold: float = 0.05
    cold_muon_transition_steps: int = 256
    optimizer_calibration_path: str | None = None
    measurement_output: str = "out/rtm1_lite_adamw_update_rms.json"
    checkpoint_dir: str = "out/rtm1_lite_checkpoints"
    save_every: int = 1000
    auto_resume: bool = True
    wsm_enabled: bool = True
    wsm_merge_start_step: int = 0
    wsm_merge_method: str = "mean"
    wsm_merge_output: str = "wsm_merged.pt"
    log_file: str = "train.log"
    progress_bar: bool = True

    @classmethod
    def from_json(cls, path: str | Path) -> "RTM1Config":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(**raw)


def load_config(path: str | Path) -> RTM1Config:
    return RTM1Config.from_json(path)
