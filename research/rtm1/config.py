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
    # Optional per-sequence mixture of differentiable depths.  When set, the
    # mean backprop depth used for Poisson total-depth sampling is the
    # probability-weighted mean of these entries.
    parcae_backprop_depths: tuple[int, ...] | None = None
    parcae_backprop_depth_probs: tuple[float, ...] | None = None
    parcae_sampling_scheme: str = "poisson-truncated-full"
    parcae_per_sequence: bool = True
    parcae_state_init: str = "like-init"
    parcae_state_init_std: float | None = None
    parcae_decay_target: float = 0.4472135954999579
    # Optional hard safety interval for the learned discrete Parcae decay.
    # ``None`` preserves the paper-faithful unconstrained parameterization.
    parcae_decay_floor: float | None = None
    parcae_decay_ceiling: float | None = None
    # ``legacy_euler`` preserves the original dt-scaled input injection;
    # ``normalized_leaky`` uses (1 - decay) as the input gain.
    parcae_injection_mode: str = "legacy_euler"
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
    # WSD control schedule.  A zero warmup is intentional for the RTM-1.2
    # surgery configs: interface recovery supplies the initial ramp, while
    # these fields control the later stable/cooldown phases.
    wsd_decay_start_step: int | None = None
    wsd_decay_steps: int = 0
    wsd_decay_type: str = "1sqrt"
    wsd_final_lr_ratio: float = 0.0
    # Post-surgery interface recovery.  The scale is applied on top of the
    # configured base LR (eta_s) and independently of the global schedule.
    # Stage 1 reconnects the vocabulary interface before the backbone is
    # allowed to move at its normal rate; stage 2 then jointly restores it.
    interface_recovery_enabled: bool = False
    interface_recovery_stage1_steps: int = 2000
    interface_recovery_stage2_steps: int = 2000
    interface_recovery_backbone_start_scale: float = 0.1
    interface_recovery_backbone_stage1_end_scale: float = 0.3
    interface_recovery_backbone_stage2_end_scale: float = 1.0
    interface_recovery_vocab_start_scale: float = 0.3
    interface_recovery_vocab_stage1_end_scale: float = 1.0
    log_every: int = 10
    eval_every: int = 1000
    eval_steps: int = 50
    periodic_eval_steps: int = 10
    cache_eval_batches: bool = True
    eval_split: str = "validation"
    data_path: str = "data/train.txt"
    data_source: str = "local"
    tokenizer: str = "WorldTokenizer"
    # Optional custom RWKV vocabulary file for pruned checkpoints.
    tokenizer_vocab_path: str | None = None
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
    # Load a source checkpoint into a fresh output directory before training.
    # Unlike auto_resume, this starts the new data stream and LR schedule at
    # step zero while retaining compatible model/optimizer state.
    init_checkpoint: str | None = None
    # Partial model transfer for recovery experiments.  The target model and
    # optimizer are freshly initialized; only named non-Parcae weights are
    # copied from init_checkpoint.
    init_transfer_mode: str = "strict"
    save_every: int = 1000
    keep_last_checkpoints: int = 0
    auto_resume: bool = True
    save_final_checkpoint: bool = True
    wsm_enabled: bool = True
    wsm_merge_start_step: int = 0
    wsm_merge_checkpoints: int = 12
    wsm_merge_method: str = "mean"
    wsm_merge_output: str = "wsm_merged.pt"
    log_file: str = "train.log"
    progress_bar: bool = True
    profiler_enabled: bool = False
    profiler_start_step: int = 0
    profiler_wait: int = 0
    profiler_warmup: int = 1
    profiler_active: int = 3
    profiler_repeat: int = 1
    profiler_record_shapes: bool = False
    profiler_profile_memory: bool = False
    profiler_with_stack: bool = False
    profiler_output_dir: str = "profiles"
    profiler_summary_row_limit: int = 50
    loss_backend: str = "auto"
    fused_loss_min_tokens: int = 20000

    def __post_init__(self) -> None:
        if (self.parcae_decay_floor is None) != (self.parcae_decay_ceiling is None):
            raise ValueError("parcae_decay_floor and parcae_decay_ceiling must be set together")
        if self.parcae_decay_floor is not None and not (
            0.0 < self.parcae_decay_floor <= self.parcae_decay_target <= self.parcae_decay_ceiling < 1.0
        ):
            raise ValueError("Parcae decay bounds must contain parcae_decay_target inside (0, 1)")
        if self.grad_accum < 1:
            raise ValueError("grad_accum must be at least 1")
        if (self.parcae_backprop_depths is None) != (self.parcae_backprop_depth_probs is None):
            raise ValueError("parcae_backprop_depths and parcae_backprop_depth_probs must be set together")
        if self.parcae_backprop_depths is not None:
            if not self.parcae_backprop_depths or len(self.parcae_backprop_depths) != len(self.parcae_backprop_depth_probs):
                raise ValueError("mixed Parcae backprop depths and probabilities must have equal non-zero length")
            if any(depth < 1 for depth in self.parcae_backprop_depths):
                raise ValueError("mixed Parcae backprop depths must be positive")
            if any(prob < 0 for prob in self.parcae_backprop_depth_probs) or sum(self.parcae_backprop_depth_probs) <= 0:
                raise ValueError("mixed Parcae backprop probabilities must be non-negative with positive sum")
            if max(self.parcae_backprop_depths) > self.parcae_mean_recurrence:
                raise ValueError("mixed Parcae backprop depth cannot exceed mean recurrence")
        if self.profiler_start_step < 0 or self.profiler_wait < 0 or self.profiler_warmup < 0:
            raise ValueError("profiler start, wait, and warmup steps must be non-negative")
        if self.profiler_active < 1 or self.profiler_repeat < 1:
            raise ValueError("profiler active steps and repeat must be positive")
        if self.profiler_summary_row_limit < 1:
            raise ValueError("profiler_summary_row_limit must be positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "RTM1Config":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(**raw)


def load_config(path: str | Path) -> RTM1Config:
    return RTM1Config.from_json(path)
