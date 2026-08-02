from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RTM1Config:
    vocab_size: int = 65536
    n_embd: int = 256
    head_size: int = 64
    attention_rope_fraction: float = 0.0
    attention_output_gate: bool = True
    # RTM-1.1 attention replacement.  The default keeps RTM-1 checkpoints
    # and configs on the original causal-attention path.
    attention_impl: str = "causal"
    sl_frpa_num_route_heads: int = 1
    sl_frpa_num_payload_heads: int = 1
    sl_frpa_route_dim: int = 8
    sl_frpa_payload_dim: int = 8
    sl_frpa_shared_dim: int = 208
    sl_frpa_payload_bases_per_query: int = 1
    sl_frpa_latent_norm: bool = True
    sl_frpa_shared_active_init: bool = True
    sl_frpa_calibrate_route_scale: bool = True
    sl_frpa_position_encoding: str = "none"
    sl_frpa_rope_dim: int = 0
    sl_frpa_num_rope_heads: int = 1
    base_ffn: int = 768
    ctx_len: int = 512
    backend: str = "cuda"
    cuda_chunk_len: int = 16
    cuda_clampw_variant: str = "baseline"
    cuda_clampw_replay_backward: bool = False
    lora_rank_style: str = "simplified"
    value_residual_mode: str = "native"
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
    parcae_active_subbatch: bool = True
    attnres_enabled: bool = False
    attnres_granularity: str = "macro"
    attnres_rms_align: bool = False
    oe_enabled: bool = False
    optimizer: str = "muonsphere"
    # CUDA kernels consume BF16 weights, but optimizer math and persistent
    # master weights must stay FP32 to prevent sub-ULP updates from vanishing.
    optimizer_fp32_master: bool = True
    # Base values used when no module-wise calibration file is supplied.
    adamw_lr: float = 5e-4
    adamw_beta1: float = 0.9
    adamw_beta2: float = 0.95
    adamw_eps: float = 1e-8
    attnres_lr: float | None = None
    attnres_weight_decay: float | None = None
    muon_lr: float = 5e-4
    muon_initial_radius_steps: int = 32
    weight_decay: float = 0.1
    batch_size: int = 2
    grad_accum: int = 1
    max_steps: int = 1000
    lr_warmup_steps: int = 1000
    lr_schedule: str = "constant"
    min_lr_ratio: float = 0.1
    log_every: int = 10
    eval_every: int = 1000
    eval_steps: int = 50
    periodic_eval_steps: int = 10
    cache_eval_batches: bool = True
    eval_split: str = "validation"
    data_path: str = "data/train.txt"
    data_source: str = "local"
    tokenizer: str = "WorldTokenizer"
    seed: int = 42
    # Optional independent seed for stochastic training decisions after
    # model/optimizer construction. Architecture ablations can then share an
    # identical Parcae loop-depth stream even when initialization consumes a
    # different number of random values.
    training_seed: int | None = None
    dataset_name: str = "noanabeshima/TinyStoriesV2"
    dataset_config: str | None = None
    dataset_files: dict[str, str] | None = None
    dataset_split: str = "train"
    corpus_paths: tuple[str, ...] = ()
    corpus_token_counts: tuple[int, ...] = ()
    corpus_validation_rows: int = 2048
    corpus_eod_token: int = 0
    corpus_seed: int = 20260728
    # Legacy defaults preserve exact replay for existing checkpoints. New
    # training recipes should opt into shard_interleave + stratified_random.
    corpus_stream_order: str = "legacy_sequential"
    corpus_validation_strategy: str = "legacy_tail"
    max_epochs: int = 0
    measurement_steps: int = 50
    target_muon_update_rms: float = 0.3
    muon_msign_method: str = "polar_express"
    muon_correction_power_steps: int = 2
    muon_use_compile: bool = False
    muon_kernel_backend: str = "torch"
    muon_matmul_precision: str = "highest"
    muon_radius_scale: float = 2.0
    muon_module_lrs: dict[str, float] | None = None
    cold_muon_lr: float = 5e-4
    cold_muon_module_lrs: dict[str, float] | None = None
    cold_muon_sphere_threshold: float = 0.05
    cold_muon_transition_steps: int = 256
    optimizer_calibration_path: str | None = None
    measurement_output: str = "out/rtm1_lite_adamw_update_rms.json"
    checkpoint_dir: str = "out/rtm1_lite_checkpoints"
    save_every: int = 1000
    keep_last_checkpoints: int = 0
    auto_resume: bool = True
    save_final_checkpoint: bool = True
    wsm_enabled: bool = True
    wsm_merge_start_step: int = 0
    wsm_merge_method: str = "mean"
    wsm_merge_output: str = "wsm_merged.pt"
    log_file: str = "train.log"
    progress_bar: bool = True
    loss_backend: str = "auto"
    fused_loss_min_tokens: int = 20000

    @classmethod
    def from_json(cls, path: str | Path) -> "RTM1Config":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(**raw)


def load_config(path: str | Path) -> RTM1Config:
    return RTM1Config.from_json(path)
