# RTM1XL 架构学习速度审计

## 结论

本次慢学的 P0 根因不是模型容量，也不是 `logit_rescale`，而是训练器把模型参数以及 AdamW/MuonSphere 的持久状态直接保存在 BF16 中，却没有 FP32 主权重。

在 step 97,500 checkpoint 上重建同 seed 初始化后发现：

- 128/128 个 AdamW 状态均为 BF16；
- RWKV 时间控制参数 70.21% 的元素与初始化逐 bit 相同；
- 所有 RMSNorm/GroupNorm scale、全部 `k_a`、`k_k`、`v0` 和 Parcae `dt_bias` 完全未改变；
- 各层 `w0` 有约 94%–96% 的元素完全未改变；
- 即使反事实地恢复峰值 LR，单步 AdamW 更新仍有 99.50% 的 embedding、95.91% 的 RWKV 时间控制和 95.48% 的 norm 元素被舍入为零。

这使模型的循环体 TimeMix 残差只剩输入 RMS 的约 3.5%–4.9%，而 ChannelMix 达到约 60%–134%。模型仍能利用上下文，但训练退化为 FFN 与词频主导，解释了接近 unigram 的验证损失。

## 因果验证

保持相同 BF16 前向、模型、数据、LR=5e-4 和 MuonSphere，只切换优化器持久精度：

| 路径 | step 100 | step 300 | step 600 |
|---|---:|---:|---:|
| 直接 BF16 | 4.8985 | 4.2651 | 3.8342 |
| FP32 master | 4.8139 | 3.8193 | 3.1253 |

step 600 时 CE 改善 0.7089，对应 PPL 相差约 2.03 倍；严格同时修正主权重和
optimizer state 后，运行时间由 68.4 秒增加到 72.2 秒，约 5.4%。

全尺寸 RTM1XL 从零复验同样成立：step 500 的同批训练 CE 从 10.5533 降到
10.0328，step 1,000 从 9.2601 降到 8.0157，后者对应约 3.47 倍 PPL 差异。
首个固定验证点 step 2,500 从旧路径的 CE 8.0592 / PPL 3162.7 改善到
CE 6.6142 / PPL 745.6，PPL 相差约 4.24 倍。

## 其他架构发现

1. `value_residual_mode` 改动引入了缩进回归，使 native TimeMix 漏掉专用初始化，尤其漏掉 `output.weight.zero_()`。该错误已修复。单独修复在 300 步小对照中只将 CE 从 2.4105 改善到 2.4030，因此是确定 bug，但不是主因。
2. XL 把 RWKV-7 动态低秩统一压为 rank 8；d=768 的官方值约为
   64/64/32/128。早期 AdamW 对照曾显示小幅收益，但在修复后的
   FP32-master MuonSphere 对照中，step 600 的官方 rank 反而为 3.1381，
   差于 rank 8 的 3.1253，因此不纳入正式训练。
3. checkpoint 中循环在第 4 次时状态增量降到 7.09%，第 8 次仅 0.40%；额外循环几乎不改善 loss。先修复优化器精度，再判断是否仍需改循环体。
4. 保留最后输入 token、只破坏前缀时，末 token CE 从 5.7353 恶化到 5.90–6.19，排除了“完全没用上下文”或标签错位。
5. `logit_rescale=1/sqrt(d)` 的原始论证只针对 tied embedding 初始化自 logit。当前 checkpoint 后验温度只需约 1.2 倍，不能解释整个慢学。
6. Attention RoPE 25% 在 step 600 仅把 3.1253 改为 3.1239，幅度不足以
   支持改变当前正式配方。

## 已实施

- AdamW 在 BF16 前向权重之外保留 FP32 主权重和 FP32 一、二阶矩；
- MuonSphere 保留 FP32 主矩阵和 FP32 momentum，每步只把结果量化回 BF16 前向权重；
- 新旧 checkpoint 兼容；旧 BF16 状态加载时自动提升为 FP32；
- 修复 native TimeMix 初始化缩进；
- 新增防回归测试和 CUDA/full-XL smoke；
- 从零启动 `rtm1xl-fp32-master-1epoch.service`，坏基线封存在 step 102,500。
- step 2,500 的 1.204 GB checkpoint 已独立在 CPU 恢复；BF16 前向参数、
  132 个 Adam master 分区和 100 个矩阵 master 分区均正确还原，FP32 状态未降精度。

## 验证

- 单元测试：18 passed；
- MuonSphere smoke：通过；
- CUDA FP32-master smoke：通过；
- 完整 XL、ctx=2048、bsz=8、四循环中的 2+2 截断反传：峰值显存 13.93 GB，`cce_compile` 正常。
