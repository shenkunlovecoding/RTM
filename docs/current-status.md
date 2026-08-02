# RTM 当前项目状态

本文档以当前 checkout 的代码和配置为准，避免把早期愿景、论文整理和历史探针误当成运行主线。

## 实际实现

当前实现集中在 `research/rtm1/`：

- `model.py`：RTM-1/RTM-1.1 统一模型，Prelude、共享 Parcae body、Coda、RWKV-7 和 attention 组合。
- `train.py`：配置驱动训练、自动恢复、周期评估、checkpoint 和日志。
- `generate_eval.py`：完整前向、增量 decode 与 chunked/stateful prefill 评估。
- `data.py`：文本与本地 Parquet 数据读取、切分和 batch 处理。
- `optim.py`：AdamW、MuonSphere、FP32 master 参数及优化器状态管理。
- `losses.py`：PyTorch、compiled CCE、Liger 等 loss backend 的选择与回退。
- `configs/`：从 smoke、TinyStories、WikiText 到 RTM1XL 本地语料的配置集合。
- `tests/`：模型、数据和训练辅助逻辑的单元测试。

`research/rwkv7_reference/` 是独立的 RWKV-7 参考与诊断层，包含 CUDA kernel、MuonSphere smoke、合成任务和 state geometry 工具；它不是旧项目遗留目录。

## 当前训练配方

当前默认 checkpoint 是 RTM-1.1-XL 的 SL-FRPA 版本，配置为 `research/rtm1/configs/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere.json`，参数量 `149,222,072`，使用统一 `base_ffn=2304`、`ctx_len=2048`、`batch_size=7` 和 `cce_compile`。checkpoint 通过 `out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7` 链接到外部训练目录。

RTM-1-XL causal 基线与 RTM-1.1-XL SL-FRPA 变体使用独立配置；两者 checkpoint 不可混用。

## 验证口径

- CPU smoke 只能验证结构和数值接口，不能代表训练性能。
- 涉及 CUDA kernel、loss、模型结构或训练器的修改，需在真实 Parquet batch 上完成至少一次前向、反向和优化器更新，并记录 loss、参数量和峰值显存。
- 旧 tied-head/rescale 或不同架构 checkpoint 不应自动恢复。
- `docs/history-experiment.md` 和论文报告属于历史/外部证据；它们不能覆盖当前代码行为。

## 文档分层

- 当前入口：本文件、根目录 `README.md`、`research/rtm1/README.md`。
- 当前工程记录：RTM1.1 推理文档、RTM1XL 训练文档和优化报告。
- 历史或背景：`history-experiment.md`、`pure-reasoning-engine.md`、论文技术报告和论文转换稿。
