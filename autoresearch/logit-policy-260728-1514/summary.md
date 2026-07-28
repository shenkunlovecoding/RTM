# RTM1XL tied embedding：std 与 logit rescale 结论

## 最终结论

对当前 **tied、identity-like residual、最终 RMSNorm** 的 RTM1XL：

1. 保持 embedding 权重初始化 `std = 1/sqrt(d)`。
2. 保持输出侧固定 `1/sqrt(d)`；不要在现有 step-5000 checkpoint 上关闭、
   放大或退火它。
3. 不采用 1→8 倍输出日程。它主要改变 CE 的观测温度，没有显著加快表征学习。
4. 不默认启用输入 lookup `* sqrt(d)`。该技巧在当前 RTM/MuonSphere 配方下与
   基线实质等价，没有可测提速。
5. 不把当前组合称为“T5 初始化”。T5 的完整配对是共享 embedding 默认
   `std ~= 1`，输出再乘 `1/sqrt(d)`；RTM 的小 std 与小输出尺度是针对
   identity-like tied self-logit 的额外保护。

## 为什么两个尺度不能分开讨论

设 embedding 单元素标准差为 `sigma`，输出乘数为 `s`，最终 RMSNorm 后的
hidden 单元素量级为 1。初始化时：

- 非同 token 的随机 logit 标准差约为 `sqrt(d) * s * sigma`；
- identity-like residual 保留下来的当前 token self-logit 约为
  `d * s * sigma`。

在 `d=768` 时，RTM 当前 `sigma=s=1/sqrt(d)`：

- 随机 logit 标准差约 `1/sqrt(d)=0.0361`，确实偏小；
- self-logit 约为 1，仍然安全。

直接取消输出 rescale 后：

- 随机 logit 标准差恢复到约 1；
- self-logit 同时升到约 `sqrt(d)=27.71`，模型初始化时几乎只复制当前 token。

真实 10-batch GPU 扫描与该推导一致：正式初始化直接取消 rescale 时，
loss 为 `19.1494`，样本 current-token 概率为 `0.99943`；当前尺度的 loss
接近均匀分布基准 `ln(65536)`。

## T5 来源的准确含义

Mesh TensorFlow 的 T5 路径在共享 embedding/head 时，确实先把 hidden 乘
`d^-0.5` 再与共享权重相乘。但同一版本的 `embedding_weights` 默认使用没有
指定 std 的 `tf.random_normal_initializer()`，即标准差约为 1。

因此 T5 是：

```text
embedding std ~= 1
output scale = 1/sqrt(d)
```

而不是：

```text
embedding std = 1/sqrt(d)
output scale = 1/sqrt(d)
```

Press–Wolf 与 Inan 等 tied embedding 原始工作支持“是否共享”，并没有规定
RTM 当前这组初始化/输出尺度。GPT-2 则是 tied `std=0.02` 且不做输出 rescale，
说明不存在脱离架构与初始化即可通用的单一倍率。

## 完整 RTM1XL GPU 实验

统一条件：

- 正式 RTM1XL 配置，`d=768`、ctx 2048、batch 8；
- 真实本地 2B-token 语料的相同前 300 个 batch；
- MuonSphere、LR `5e-4`、2000-step warmup、裁剪和随机种子完全匹配；
- 相同 10 个 validation batch；
- 每个 checkpoint 冻结权重后扫描相同输出温度。

### 冻结正式 checkpoint

| 状态 | 最优 multiplier | 验证 loss |
|---|---:|---:|
| 正式初始化 | 0.25（曲线近似均匀） | 11.09033 |
| step 5000 | **1.00** | **5.70557** |
| step 5000，0.95 倍 | 0.95 | 5.71813 |
| step 5000，1.05 倍 | 1.05 | 5.71757 |

step-5000 在 1 倍处形成清晰局部最优，说明已经训练出的模型与固定 rescale
共同适配。中途更改尺度会立即恶化 loss。

### 300-step 匹配轨迹

| 策略 | 冻结后 1 倍 loss | 冻结后 8 倍 loss | 扫描网格最优温度 | 最优 loss |
|---|---:|---:|---:|---:|
| 固定 1 倍基线（首轮网格只到 8） | 10.71215 | 8.63834 | 8 倍，命中上界 | 8.63834 |
| 输出 1→8 倍日程 | 10.72272 | 8.57948 | 12 倍 | 8.32189 |
| 输入 lookup `*sqrt(d)`、输出固定 1 倍 | 10.71212 | 8.63821 | 12 倍 | 8.33455 |

输入缩放轨迹与原基线实质重合，同时补齐了 12/16/24/32 倍的宽温度网格；
因此把它作为基线宽网格复验。输出日程在相同 12 倍后验温度下只改善
`0.01266`，约 `0.15%`。这比训练日志从约 10.68 变成 8.24 所表现出的差距
小两个数量级，证明主要是温度改变，而非模型学得显著更快。

输入 `*sqrt(d)` 在 step 300 的 1 倍 loss 与基线只差约 `2.6e-5`。Spike No
More 的大 shortcut 结论适用于其分析的 Pre-LN 配方；该论文没有处理 tied
output 的 self-logit。当前 RTM 的近零残差输出初始化、归一化和 AdamW/MuonSphere
组合使这项输入尺度变化基本落入尺度对称性。

## 对“训练过慢”的解释

前 300 步仍处于 2000-step LR warmup，step 300 的 LR 只有峰值的 15%，即
`7.5e-5`。同时固定小输出尺度会使早期 CE 看起来下降较慢。两者叠加可以解释
日志观感；step-5000 的固定尺度验证 loss 已到 `5.70557`，不支持“rescale
正在明显阻止模型学习”的判断。

## 建议的下一步

下一项有信息增益的对照是 **tied 当前方案 vs untied head**：

- tied：保留当前 `std=1/sqrt(d)` 与输出 `1/sqrt(d)`；
- untied：输入 embedding 与 LM head 独立初始化，输出不使用 tied self-logit
  保护；
- 固定初始化风格、MuonSphere/AdamW 分组、数据、LR、warmup 和训练 token 数。

这能直接检验 tied 约束本身是否限制 XL，而继续微调等价的 std/rescale
参数化已没有足够信息增益。
