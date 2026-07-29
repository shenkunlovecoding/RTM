# RTM 项目协作规范

本文件适用于整个仓库。修改子目录代码前，仍需检查该目录是否存在更具体的
`AGENTS.md`；更深层规则优先。

## 代码导航

- 优先使用 `cx`，按 `overview → symbols → definition/references` 逐步定位；
  只有 `cx` 信息不足时才读取整段文件。
- 搜索文本和文件优先使用 `rg`、`rg --files`。
- 重构公共符号前先执行 `cx references --name NAME --unique`，确认影响范围。
- 不覆盖无关的工作树修改，不提交 Windows `Zone.Identifier` 元数据文件。

## 文档与沟通

- 新增或修改项目文档时使用简体中文。
- 报告实验时明确区分：已经实测、根据日志推断、尚未验证。
- 给出后续操作时使用“建议的下一步”，不要使用“如果你要的话”。

## RTM-1 架构不变量

RTM-1-lite、RTM-1-M 和 RTM1XL 共用
`research/rtm1_lite/` 下的统一实现。以下是当前奥卡姆版本的固定设计，不应重新
引入配置开关：

- 七个 RWKV Block 的全局层号固定为 `0…6`：
  Prelude 为 `0,1`，共享 Body 为 `2,3,4`，Coda 为 `5,6`。
- 只有全局第 0 层创建 `ln0`。TimeMix、ChannelMix 和 `ln_x` 均使用同一全局
  深度坐标，不能在 Prelude、Body、Coda 内重新从 0 编号。
- `v_first` 由全局第 0 层建立，贯穿 Prelude、每次 Parcae 循环和 Coda；完整
  前向与增量推理必须保持相同语义。不得在 `RWKVStack` 或循环迭代内重新初始化。
- 七个 RWKV FFN 与注意力 FFN 均使用 `base_ffn`。不要恢复 Tapered FFN、
  `dim_ffn_by_layer`、`ffn_width_style` 或 taper 参数。
- LM head 永久 untied。不要恢复 `tie_embeddings` 或 `logit_rescale`。
- Attention Residuals、OE 和其他实验接口默认关闭；除非实验明确要求，不把多个
  架构干预合并成同一对照。

## RTM-1 初始化

初始化必须对齐 RWKV-7 `train_temp/generate_init_weight()` 中与 RTM 对应的部分：

- Embedding：`U(-1e-4, 1e-4)`。
- Untied LM head：官方 vocab/dimension gain 的正交初始化。
- `att.receptance`、`att.value`、`ffn.key`：gain 1 的正交初始化。
- `att.key`：gain 0.1 的正交初始化。
- `att.output`、`ffn.value`：零初始化。
- `ln_x.weight = ((layer_id + 1) / 7) ** 0.7`，bias 为零。
- 原生 value residual 的 `v0/v1/v2` 只存在于全局第 1 层及以后。

不要重新加入“current/official_global”初始化模式。需要研究其他初始化时，应建立
独立实验分支和匹配对照，而不是改变正式默认路径。

## 优化器术语与分组

- 本仓库中未加限定的 **SSO** 指
  `research/rwkv7_reference/optimizers/` 下用户自有的 `MuonSphere`。
- 完整切空间约束算法必须称为 **ExactSSO** 或
  **paper Spectral Sphere Optimizer**。
- 不得声称 MuonSphere 强制切空间更新约束；它是较低开销的 `lambda=0` 变体，
  每步执行权重回缩。
- 必须在模型移动到最终 device 和 dtype 后构造 MuonSphere。
- MuonSphere 固定保持每个非零二维矩阵的初始谱尺度，不恢复 shape-radius 模式。
  零初始化矩阵使用 staged shape target，否则零半径会使矩阵永久冻结。
- Embedding、LM head、非二维参数、Engram 表和 RWKV `att.r_k` 保留在 AdamW；
  实验明确改变分组时除外。
- 正式 RTM-1 MuonSphere 配方中，AdamW、MuonSphere 和 cold-Muon 峰值学习率
  均为 `5e-4`，并保留 FP32 master 参数与优化器状态。

## RTM1XL 本地语料基线

当前正式配置为
`research/rtm1_lite/configs/rtm1_xl_corpus_1epoch_muonsphere.json`：

- `ctx_len=2048`，`batch_size=7`，`loss_backend=cce_compile`。
- `max_steps=134317`，约覆盖一次 1.925B-token 训练流。
- 输出目录为 `out/rtm1_xl_corpus_1epoch_muonsphere_occam/`。
- 旧 tied-head/rescale checkpoint 与当前 150,049,536 参数模型不兼容，不得
  自动恢复；架构变更后必须使用新的 checkpoint 目录。
- RTX 5080 上 `batch_size=8` 虽可运行，但峰值约 15,925 MiB，安全余量不足，
  不用于长时间训练。

## 验证

仓库的 Python 环境为：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python
```

Pytest capture 在本环境偶尔于清理阶段触发 `FileNotFoundError`。把TMP相关环境变量指到linux本地即可解决。
优化器修改还必须运行：

```bash
PYTHONDONTWRITEBYTECODE=1 \
  /home/shenziqian666/miniconda3/envs/RTM/bin/python \
  -m research.rwkv7_reference.rwkv7_sso_smoke
```

涉及 CUDA kernel、loss backend、模型结构或训练器的修改，除 CPU 单测外，还需在
真实 Parquet batch 上至少完成一次前向、反向和优化器更新，并报告 loss、参数量
与峰值显存。

## 环境与诊断

- 本仓库运行在 WSL2 Ubuntu 环境；涉及训练或性能结论时，优先确认 CUDA/RTX 5080
  权限和可见性。未检测到 GPU 时先报告并排查权限，不要未经说明退回 CPU 长跑；仅
  允许极轻量的 CPU 检查作为例外。
- 遇到环境问题且存在临时绕过方案时，可以临时绕过，但必须在最终报告中明确说明
  环境问题和绕过方式；下次同类操作前先检查主目录的 `SOLVED_PROBLEMS.md`。确认
  修复环境问题后，将修复记录写入该文件。
- 遇到难以定位的 bug，采用“假设 → 在多个假设点布置探针 → 验证假设”的流程，
  先增加可观测性再修改行为。性能调优必须使用 Profiler 或等价实测来确认热点，
  不凭直觉改动。

## 实验与版本追踪

- 重大变更和可复现实验必须留下可追溯记录：包括代码提交、配置、数据/环境、实际
  测量结果，以及“根据日志推断”与“尚未验证”事项。优先记录在对应的
  `autoresearch/*/summary.md` 或 `docs/` 文档中。
- 提交前清理 Windows `Zone.Identifier` 元数据文件；不要把这类文件加入提交。涉及
  重大变更时同步检查 `.gitignore` 是否覆盖新生成的实验产物。
