# RTM-1-lite 训练性能优化报告

> 日期：2026-07-27  
> 设备：NVIDIA GeForce RTX 5080 16 GB  
> 软件：PyTorch 2.11.0 + CUDA 12.8  
> 范围：训练 P0/P1 热点；不改变模型拓扑、损失目标或 Parcae 逐序列深度分布。

## 1. 已完成的优化

### 1.1 Parcae active subbatch

旧实现按 batch 最大深度执行完整 loop body，再用 `torch.where` 丢弃不活跃样本。
在 batch 24、Poisson 平均深度约 4 的基准中，样本平均深度为 4.07，但旧路径平均
执行 8.13 次整批 loop。

新实现只对当前活跃行执行 loop body，并保留原逐序列采样及 truncated-BPTT
语义。CPU 对照验证了 active-subset 与整批 masking 的输出和梯度一致。

### 1.2 移除普通 step 的 CUDA 同步

- residual RMS 只在日志步计算；
- AttnRes entropy 和 RMS scale 只在日志步转换为 Python 标量；
- Parcae 循环上界留在 CPU，不再调用 GPU `.max().item()`；
- loss 不再每 step 转换为 Python float；
- tqdm postfix 只在日志或验证时更新。

Parcae 的 `dt`、`decay` 和 `B @ injection` 同时移到 loop 外，每次 forward 只计算
一次。

### 1.3 分层精确 linear cross-entropy

`loss_backend=auto` 保持完整 softmax 目标：

- token 数小于 `fused_loss_min_tokens=20000`：Apple CCE `torch_compile`；
- 更大 token batch：Liger fused linear cross-entropy；
- 缺少可选依赖或 CPU：PyTorch `linear + FP32 cross_entropy` 回退。

独立 BF16 kernel 等价验证使用 hidden 128、词表 4,096、512 个 token：

| 后端 | loss 最大绝对误差 | hidden grad 相对 L2 | weight grad 相对 L2 |
|---|---:|---:|---:|
| CCE compile | `9.54e-7` | `0` | `5.77e-7` |
| CCE exact | `0` | `1.74e-4` | `4.05e-5` |
| Liger | `0` | `2.82e-3` | `4.05e-5` |

误差来自 BF16 kernel 的归约次序；损失目标没有改成 sampled/adaptive softmax。

### 1.4 验证与 checkpoint

- 周期验证使用 `periodic_eval_steps`，默认 10；
- 训练终点使用完整 `eval_steps`，默认 50；
- 验证 batch 首次读取后固定缓存，避免反复 streaming/tokenization；
- step checkpoint 只调用一次 `torch.save`；
- `latest.pt` 通过同文件系统原子硬链接更新，失败时回退为文件复制；
- 终点恰好命中 `save_every` 时不再重复序列化同一状态。

代表性验证计算从 PyTorch 50 batch 的 `1.416 s` 降为自动后端 10 batch 的
`0.222 s`，周期验证计算开销下降约 84%；终点仍保留完整验证。

### 1.5 MuonSphere compiled 路径

`muon_use_compile` 已接入 `StagedMuonSphere`，eager 与 compiled 单步参数更新逐位
一致。RTX 5080 的 60-step 最终配对中：

| 路径 | 中位 step | 平均 step |
|---|---:|---:|
| eager | 136.45 ms | 149.94 ms |
| compiled | 138.92 ms | 174.87 ms |

因此默认使用 eager。compiled 路径保留为显式选项，不能在没有目标 shape 实测时
笼统视为更快。

## 2. 端到端结果

### 2.1 ClampW forward-only 与高线程实验核

`rwkv7_clampw` 现在提供三条路径：

- `forward` / `backward`：原始 64-thread 训练 Kernel；
- `forward_nograd`：不分配 FP32 `s`/`sa` checkpoint 的 forward-only Kernel；
- `forward_high` / `backward_high`：N=64、128-thread 实验 Kernel。

Python wrapper 在 `torch.no_grad()` 下自动选择 `forward_nograd`。`cuda_chunk_len` 已从
Python 端的硬编码 16 改为使用编译时配置。checkpoint 数量使用
`ceil(T / cuda_chunk_len)`；forward 在整块边界和序列末尾保存终态，backward 从尾块
终态开始逆推，因此 chunk 48 可直接处理 T=2048 的 42 个完整块和 1 个 32-token
尾块。非整除形状已与纯 PyTorch FP32 状态递推的 autograd 梯度对照。

在 `B=7,T=2048,H=12,N=64` 的单次 forward 中，no-grad 路径峰值分配约 154 MiB，
训练 forward 约 386 MiB，约减少 232 MiB；这部分显存不再被 Parcae forward-only
轮次占用。

RTX 5080、`B=7,T=2048,H=12,N=64` 的 raw kernel 中位时间：

| 路径 | forward | backward | forward-only |
|---|---:|---:|---:|
| baseline 64-thread | 1.63 ms | 2.62 ms | 1.42 ms |
| high 128-thread | 2.05 ms | 3.20 ms | 2.49 ms |

forward-only 核显式使用 `__launch_bounds__(64, 2)` 后，编译器使用 144 个寄存器且
无 spill；相比未加 launch bounds 时的 101 个寄存器和 1.96 ms，延迟降低约 28%。
它同时比会写 checkpoint 的 baseline forward 快约 13%。

high 核已改用 2-lane warp shuffle，去掉线程对之间的共享内存归约和额外 block
同步。编译资源从最初的 forward 113、backward 214 个寄存器变为 108、227 个；
无 spill。另行实测的 256-thread / 4-lane 版本把 backward 降到 149 个寄存器，
但时间为 forward 2.12 ms、backward 3.33 ms，仍比 128-thread 版本慢，故未保留。

因此正式配置保留 `baseline`；high 版本作为可复现的高线程实验基础，不在没有新的
shape-specific benchmark 前切换默认值。

### 2.2 Chunk 32/48/64 matched 对照

RTX 5080、真实 Parquet、`B=7,T=2048`、相同初始化、相同数据顺序和相同 Parcae
深度随机序列的 100-step 对照如下。吞吐取第 20–99 步中位数：

| chunk | checkpoint 数 | token/s | 峰值分配 | step 100 loss | step 100 梯度范数 |
|---:|---:|---:|---:|---:|---:|
| **32** | **64** | **40,275** | 12,576 MiB | **6.525** | **3.39** |
| 48 | 43 | 39,994 | 12,300 MiB | 6.920 | 270,336 |
| 64 | 32 | 40,083 | 12,156 MiB | NaN | NaN |
| **64 + replay16** | **32** | **39,186** | **11,715 MiB** | **6.525** | **3.39** |

chunk 48 前 40–50 步 loss 与 chunk 32 接近，但梯度范数随后从 13.8 增长到
74.5、648、6,848、175,104 和 270,336。chunk 64 在第 30 个记录点前已出现 NaN。
独立的非零注意力输出权重审计也显示，相对 chunk 16，敏感 attention 梯度的相对
L2 漂移在 chunk 32 为约 3.6%，chunk 48 为约 372 倍，chunk 64 为无穷。

普通 backward 通过除以衰减因子逐步恢复前一状态；checkpoint 间隔越长，
FP32 checkpoint 舍入误差和减法消去误差被连续放大。尾块支持本身数值正确，但不能
消除这种逆递推条件数。因此普通路径的可用上限是 chunk 32，chunk 48/64 只保留为
诊断配置，不应进入正式长跑。

replay16 路径保留 chunk64 的32个持久状态 checkpoint，但 forward 不保存 `sa`。
backward 从前一个大块 checkpoint 重放64步状态递推，把每16步的 FP32 state 和
chunk-local `sa` 写入仅在当前 backward 调用期间存在的 workspace，再在每个微块内
执行最多16步逆推。T=2048 原始 ClampW 梯度与 chunk16 逐元素一致；注入相同非零
attention output 权重后的模型敏感梯度相对 L2 误差约0.12%，优于普通 chunk32
的约3.6%。

100-step matched 训练中，replay16 的 loss 与 chunk32 几乎逐点重合，吞吐低约2.7%，
但峰值分配再减少约861 MiB。相对 chunk32，约一半来自持久 `s` checkpoint 减半，
另一半来自不再把完整 `sa` 保存在 autograd graph。正式 XL 配置因此启用
`cuda_chunk_len=64` 与 `cuda_clampw_replay_backward=true`；关闭开关时仍走原始
保存 `s+sa` 的 backward，语义和性能保持不变。

固定模型与 batch：

- width 512；
- FFN base 1536；
- batch 24；
- context 256；
- AdamW；
- 平均采样循环深度约 4.07。

| 指标 | 优化前 | 优化后 auto | 变化 |
|---|---:|---:|---:|
| 中位 step | 91.07 ms | 67.50 ms | **1.35× 更快** |
| token/s | 67,466 | 91,028 | **+34.9%** |
| 峰值显存 | 8.00 GiB | 3.57 GiB | **-55.4%** |

释放显存后可增大 batch。batch 96、Liger 路径达到约 109,654 token/s、峰值
10.22 GiB，但改变 global batch 会影响优化动力学，不能直接替换原训练配方而不做
学习率与 token-budget 对照。

## 3. 验证

- RTM-1-lite、RWKV CUDA 与 MuonSphere：33 项 pytest 通过；
- chunk 32/48/64 的真实 Parquet 100-step matched 训练完成；
- chunk 48、T=80 的非整除端到端模型前反向通过且梯度有限；
- 周期验证、终点完整验证、验证缓存通过；
- checkpoint `step_*.pt` 与 `latest.pt` inode 相同，确认只存一份数据；
- active-subbatch 输出与梯度对照通过；
- fused loss 数值与梯度对照通过；
- compiled/eager MuonSphere 参数更新逐位一致。

原始 benchmark、smoke 日志和等价性 JSON 位于
`autoresearch/optimize-260727-2300/`。
