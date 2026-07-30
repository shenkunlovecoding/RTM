# RTM：小、宽、长上下文模型研究

本仓库整理候选架构、论文证据和本地训练基线，为后续
RWKV + Loop Transformer、Parcae/SSO 稳定化与 residual 拓扑实验提供基线。
当前仍处于研究和最小实现阶段，不把任何候选组合视为已验证方案。

项目术语：未加限定的 **SSO** 默认指本地 `MuonSphere`；论文中的完整
Spectral Sphere Optimizer 统一称为 **ExactSSO**。

## 从哪里开始

- [技术地图与证据报告](small-wide-long-context-technology-report.md)：34 篇论文的
  主报告和当前研究问题。
- [愿景文档](pure-reasoning-engine.md)：早期设计假说；以主报告的证据边界为准。
- [本地历史实验](docs/history-experiment.md)：2026-07-24 的 RWKV-7 探针、负结果
  和可复现入口。
- [第一个训练基线](research/trm_baseline/README.md)：约 5.03M 参数的
  Sudoku TRM-MLP-t，采用论文 v1 的 AdamW/deep-supervision 配方。
- [旧论文摘要](papers_summary.md)：较早的 30 篇摘要，仅作快速索引；xHC 与 ExactSSO
  请以主报告为准。
- [xHC 导入原文](xHC.md)：外部文章快照，不代表仓库已完成本地复现。

原始论文在 `papers/`，转换后的 Markdown 和图片在 `papers_md/`。新增论文的转换稿
包括 AsymKV、Credal Transformer 和 OmniKV。

## 可运行研究代码

- `research/rwkv7_reference/`：可读的 PyTorch RWKV-7 x070 参考实现和合成任务。
- `research/diagnostics/`：matrix-free Concept-VJP、reachable basis、suffix
  transport、J-space 与 state spectral guard。
- `research/evidence/2026-07-24/`：从旧实验中保留的紧凑指标和评估摘要。
- `research/trm_baseline/`：TRM 参数量和训练方式对照；后续 operator 实验的起点。

最小 CPU smoke：

```bash
python -m research.rwkv7_reference.rwkv7_full_minimal
python -m research.rwkv7_reference.rwkv7_simplified_minimal
```

合成 copy/count/MQAR 训练：

```bash
python -m research.rwkv7_reference.train_synthetic_tasks --task all
python -m research.rwkv7_reference.rwkv7_sso_smoke
python -m research.rwkv7_reference.train_synthetic_tasks --task copy --optimizer sso
python -m research.trm_baseline.smoke
```

本机 RTX 5080 的 TRM Sudoku 推荐启动参数为
`--global-batch-size 768 --micro-batch-size 192`；短测外推完整训练约 25–27 小时，
详见基线 README。

需要预训练 checkpoint 的诊断脚本均通过 `python -m research.diagnostics.<module>`
运行，并显式传入 `--model-path` 和 `--out-dir`。旧 0.1B checkpoint 未保留在仓库；
其文件名和 SHA-256 记录在
[`research/evidence/2026-07-24/README.md`](research/evidence/2026-07-24/README.md)。

## 当前实验边界

- 当前已接入 SSO/MuonSphere；Parcae、Loop Transformer、AttnRes、xHC、IHC 和
  ExactSSO 尚未实现。
- 历史 spectral guard 约束循环激活状态，不是 SSO/MuonSphere 或 ExactSSO。
- 历史 `J=I` 是 logit-lens 字典基线，不是 `H_res=I` 的 IHC。
- 历史探针最多覆盖短 prompt 和少量 facts，不能当作长上下文效果证据。
