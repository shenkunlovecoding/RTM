# 本地历史实验：可复用结论与边界

> 快照日期：2026-07-24  
> 状态：历史证据，不代表当前 RWKV + Loop + Parcae/SSO + residual 路线已验证。

旧 `history_experiment/` 约 15 GB，其中绝大部分是 checkpoint、训练数据、逐轮输出、
图片、缓存和本地依赖。本页只保留会影响后续实验设计的结论；可复现代码和紧凑
指标已迁入 `research/`。

## 1. 可复用资产

| 资产 | 活跃位置 | 用途 |
|---|---|---|
| RWKV-7 x070 Torch 参考实现 | `research/rwkv7_reference/` | 正确性基线、合成训练、recurrent state API |
| Concept-VJP / reachable basis | `research/diagnostics/` | 从可读方向而非完整 Jacobian 分析状态 |
| suffix transport | `research/diagnostics/rwkv7_state_transport_experiment.py` | 比较不同循环/时刻的 write 与 read |
| state spectral guard | `research/diagnostics/spectral_guard_experiment.py` | 观测循环状态的 layer/head 谱壳与违规率 |
| 紧凑结果 | `research/evidence/2026-07-24/` | 锁定历史结论和数值口径 |

CUDA kernel 复制件没有迁入：旧目录未记录精确 upstream commit 和许可证来源。
如需 fused backend，应从 BlinkDL/RWKV-LM 的明确 revision 重新引入并记录 provenance。

## 2. 状态 write/read 必须经过动力学 transport

旧实验没有物化完整 state Jacobian，而是：

1. 在问题的多个位置缓存 recurrent state；
2. 构造 complete-question 与 final-token 两类自然 write；
3. 通过后续 suffix 用 centered two-branch rollout 传输扰动；
4. 与 answer-vs-distractor Concept-VJP 配对；
5. 用有限差分测得的端到端 margin 导数验证 chain rule。

所有 state part 和 write 定义上的 measured/predicted 中位比值为
`0.985–1.004`，说明 matrix-free transport 的 chain rule 误差约为 1.5% 或更低。
主要观察是：

- complete-question 信息主要写入 KV，18 个事实中 16 个 answer effect 为正；
- final-token 主要经 `ffn_x` 写入，18 个事实中 17 个为正；
- 后续 recurrence 会把一部分 `ffn_x` effect 路由到 KV；
- final-token `ffn_x` 若只做 raw same-coordinate 比较，仅 8/18 为正，因此静态
  PCA/cosine 会漏掉动态路由。

后续 Loop Transformer/RWKV 实验应逐 loop 使用同一套 transport-correct protocol，
并保留有限差分、matched-norm random direction 和 chain-rule 检查。

## 3. 可读方向不等于状态低秩

自然 update PCA 与输出可读方向接近正交。小型 Concept-VJP 基底能泛化到 held-out
facts，但也会捕获大量随机 token 对比。因此它更像一般输出可观测瓶颈，不能据此
宣称：

- 有效 recurrent state 是低秩的；
- 某方向专门存储事实；
- 模型已经形成全局工作空间。

这也是 residual/state width 实验的解释门禁：报告 reachable/readable overlap，
但不要用单一 VJP norm 或 PCA explained variance 代替任务因果证据。

## 4. 谱状态实验能说明什么

历史结果支持 RWKV state 存在 layer/head-specific spectral shell，深层 head 有更长
的高谱尾部。合适的 state guard 应按 layer/head 校准，并只在实际违规时充当
safety projection。没有谱违规的 Gaussian corruption 上，guard 曾让 MSE 恶化约
5.4 倍；闭环中 raw state drift 也比单一 readout KL 更诚实。

这些结果只决定后续应观测什么：

- 每 loop、每 layer/head 的 state singular value、norm 和 violation rate；
- raw state L2 drift、answer margin、task accuracy；
- 有 guard 与无 guard 的表达能力和稳定性。

它们不验证 SSO/MuonSphere、ExactSSO 或 Parcae。约束对象不同：

| 方法 | 约束对象 |
|---|---|
| 历史 spectral guard | recurrent activation/state |
| SSO / MuonSphere | 二维 weight 的每步谱球回缩；不做 tangent root solve |
| ExactSSO | 二维 weight 及 update 的完整谱球几何 |
| Parcae | 整体循环状态转移 |

当前首轮至少做 `none / Parcae / SSO / both` 四格消融；ExactSSO 若后续实现，
另列为独立优化器条件。不能因为都使用“谱”语言而直接相加或互证。

## 5. Residual 对比从零开始

历史 `J=I` 只是 logit-lens dictionary baseline，不是用户提出的
IHC（`H_res=I`）。旧实验也没有 AttnRes、xHC、IHC 的 matched comparison。
这三种 residual 方案需要新实现，并分别建立：

- 等参数；
- 等训练 FLOPs；
- 等推理 FLOPs；

三套基线。

## 6. Engram 支线只保留实验纪律

Engram Lite 是 RWKV-7 单 residual stream、小 hash table、合成任务/小规模
continued-pretrain 的历史支线，省略了多 residual stream、tokenizer compression、
分布式大表和 CPU prefetch，不能外推到完整 Engram。

其可迁移价值主要是消融纪律：

- Real / Random / Uniform / MLP / Dense matched controls；
- branch-off 与 row-shuffle 干预；
- 区分“模型形成了对 memory path 的依赖”和“优于 Dense”；
- function-preserving 初始化以及稀疏表独立学习率。

当前路线不含 conditional static memory，因此只保留 final 紧凑结果，不保留各轮
checkpoint 和训练流水账。

## 7. 证据边界

历史 J-space 只使用少量、最长约 48 token 的 prompts；state tests 只有 18 个
facts；部分 denoiser 来自 synthetic 6-layer/8-head teacher。它们都是 mechanistic
probe，不是长上下文证据。长上下文主实验仍需报告：

- 训练长度内与长度外的精确 recall；
- prefill 与 decode 的独立吞吐、延迟和显存；
- 每循环收益、饱和、退化与 adaptive exit；
- 参数量、训练 FLOPs、推理 FLOPs 三种匹配基线。
