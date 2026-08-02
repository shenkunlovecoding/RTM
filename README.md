# RTM Research

RTM 是一个面向长上下文与循环推理的 RWKV-7 研究仓库。当前可运行主线不是早期的“候选架构集合”，而是 `research/rtm1/`：一个共享实现 RTM-1、RTM-1.1 和 RTM1XL 的 PyTorch 训练与推理原型。

## 当前主线

模型结构为：Embedding → Prelude（2 个 RWKV-7 block）→ Parcae 共享循环体（3 个 RWKV-7 block，可带 causal attention）→ Coda（2 个 RWKV-7 block）→ RMSNorm → untied LM head。

- 全局七层编号固定为 `0…6`，`v_first` 从第 0 层建立并贯穿完整前向与增量推理。
- RWKV-7 TimeMix/ChannelMix 使用 CUDA kernel；attention 使用 PyTorch causal/SDPA 或独立的 SL-FRPA 路径。
- 默认优化器是 `MuonSphere`，Embedding、LM head、norm/bias、`att.r_k` 和 Parcae 控制参数由 AdamW 处理；正式训练保留 FP32 master 参数。
- 训练支持按样本的 `poisson-truncated-full` 循环深度、active subbatch、checkpoint 自动恢复、周期评估和精确 linear cross-entropy backend。
- RTM1XL 已有本地 Parquet 语料单轮训练配方；架构或优化器变更后不要自动恢复旧 checkpoint。

项目当前状态与入口见 [`docs/current-status.md`](docs/current-status.md)，完整实现说明见 [`research/rtm1/README.md`](research/rtm1/README.md)。

## 快速验证

以下命令用于 CPU/结构 smoke；真实训练前应确认 CUDA、BF16、数据路径和显存：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python -m research.rtm1.tests.test_rtm1_lite
/home/shenziqian666/miniconda3/envs/RTM/bin/python -m research.rwkv7_reference.rwkv7_sso_smoke
/home/shenziqian666/miniconda3/envs/RTM/bin/python -m research.rwkv7_reference.rwkv7_full_minimal
```

运行测试套件：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python -m pytest research/rtm1/tests research/rwkv7_reference/tests
```

训练入口只接收配置文件：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python -m research.rtm1.train \
  --config research/rtm1/configs/rtm1_lite_tinystories_muonsphere.json
```

RTM-1.1-XL（SL-FRPA）本地语料配方：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python -m research.rtm1.train \
  --config research/rtm1/configs/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere.json
```

具体数据准备、CUDA kernel、SL-FRPA 安装和 checkpoint 规则以 [`research/rtm1/README.md`](research/rtm1/README.md) 为准。

## 目录

- `research/rtm1/`：当前正式模型、训练器、配置、数据层、loss、优化器与测试。
- `research/rwkv7_reference/`：RWKV-7 参考实现、CUDA kernel、MuonSphere 和合成任务 smoke。
- `research/diagnostics/`：state geometry、J-space、reachable Jacobian、transport 和 spectral guard 诊断。
- `docs/current-status.md`：当前代码、配置和验证状态。
- `docs/rtm1-1-fast-stateful-prefill.md`、`docs/rtm1-1-inference-capacity-table.md`：RTM1.1 增量推理与容量记录。
- `docs/rtm1-xl-2b-training.md`：RTM1XL 本地语料训练方案与实测记录。
- `docs/history-experiment.md`：2026-07-24 之前的历史探针，不代表当前训练主线。
- `docs/small-wide-long-context-technology-report.md`、`docs/papers_summary.md`：论文与研究背景，不是当前实现清单。

## 边界

仓库当前已实现并维护 RTM-1/1.1-lite 与 RTM1XL 训练、推理和诊断路径。Parcae、SL-FRPA、MuonSphere、xHC、ExactSSO 等术语不能混为同一组件：其中 xHC 和 ExactSSO 目前主要是论文/研究对照，不能写成已接入默认模型。实验结论必须区分代码实测、论文作者报告和尚未验证的推断。
