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

- RTM-1-lite、训练 helper 与 MuonSphere：17 项 pytest 通过；
- CUDA 5-step 端到端训练通过；
- 周期验证、终点完整验证、验证缓存通过；
- checkpoint `step_*.pt` 与 `latest.pt` inode 相同，确认只存一份数据；
- active-subbatch 输出与梯度对照通过；
- fused loss 数值与梯度对照通过；
- compiled/eager MuonSphere 参数更新逐位一致。

原始 benchmark、smoke 日志和等价性 JSON 位于
`autoresearch/optimize-260727-2300/`。
