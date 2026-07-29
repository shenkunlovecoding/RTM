# RTM1.1-XL 高效有状态 Prefill

日期：2026-07-29

持续维护的容量与速度总表见
[`rtm1-1-inference-capacity-table.md`](rtm1-1-inference-capacity-table.md)。

## 目标与实现

本次改造解决两个推理瓶颈：

1. `prefill_incremental()` 默认只计算最后一个 token 的 logits，返回
   `[B, vocab]`；测试或诊断需要整段 logits 时显式传入
   `return_all_logits=True`。
2. RWKV prefill 不再由 Python 对每个 token 调用一次 `forward_step`。每个
   RWKV 层先批量计算 `[B, T, C]` 投影，再由单次 CUDA kernel 在设备内顺序推进
   RWKV-7 recurrence，并返回最终 FP32 recurrent state。

Prelude、四份 Parcae loop state 和 Coda 仍保持独立状态；`v_first` 继续按全局
层号从第 0 层建立并贯穿全部七层和所有 loop。SL-FRPA 的四份 cache 语义不变。

设计参考 BlinkDL/Albatross commit
`ee3308f6922e59f2166c7fac3c5a192340a2b48e` 的“批量投影、kernel 内扫描时间维”
边界，但没有复制其源码、7B 专用 MegaKernel、模型加载器或 CUDA Graph runtime。
实现完全复用并扩展本仓库已有 `rwkv7_clampw`。

本目录不是 Git worktree，因此本次记录没有可用 commit SHA。修改范围为：

- `research/rwkv7_reference/cuda/rwkv7_clampw.{cu,cpp}`
- `research/rwkv7_reference/rwkv7_cuda.py`
- `research/rwkv7_reference/rwkv7_core.py`
- `research/rtm1_lite/model.py`
- `research/rtm1_lite/generate_eval.py`
- 两个对应测试文件

## 已实测

环境：

- WSL2 Ubuntu
- NVIDIA GeForce RTX 5080，16,303 MiB
- BF16 模型与输入，FP32 RWKV recurrent state
- RTM1.1-XL：149,222,072 参数
- `LoopMax=4`，SL-FRPA `R1x8 + P1x8 + S208`
- `batch=1`

完整 XL prefill：

| 长度 | 时间 | 吞吐 | 峰值显存 |
|---:|---:|---:|---:|
| 32 | 0.263 s | 121 tok/s | 559 MiB |
| 128 | 0.272 s | 471 tok/s | 561 MiB |
| 512 | 0.265 s | 1,932 tok/s | 568 MiB |
| 2,048 | 0.324 s | 6,320 tok/s | 595 MiB |
| 8,192 | 0.624 s | 13,130 tok/s | 760 MiB |
| 32,768 | 5.708 s | 5,740 tok/s | 1,748 MiB |
| 65,536 | 21.457 s | 3,054 tok/s | 3,196 MiB |
| 131,072 | 83.182 s | 1,576 tok/s | 6,093 MiB |

旧 Python 逐 token RWKV prefill 在 2,048 token 为 32.090 秒；新路径为
0.324 秒，约 99 倍加速。128K prompt 已从“仅全 logits 就需要 16 GiB、必然
OOM”变为 6.09 GiB 峰值并成功完成。

数值与功能验证：

- CUDA state kernel 对 PyTorch reference：
  - 输出最大绝对误差 `3.05e-5`
  - 最终 FP32 state 最大绝对误差 `3.67e-5`
- 完整小模型经过 Prelude、两个 loop 和 Coda：
  - prompt logits 最大绝对误差 `0.0391`
  - prefill 后下一 token logits 最大绝对误差 `0.0361`
  - 误差来自多层 BF16/fast-math 累积；state 布局和续接均通过独立强校验。
- 组合测试：`23 passed`
- `python -m research.rwkv7_reference.rwkv7_sso_smoke`：
  loss `4.817790985107422`，26 个 sphere matrix/retraction。

真实 Parquet 单步训练：

- 数据：本地 `wikitext-103-raw-v1` Parquet
- batch：`[1, 64]`
- CUDA backend，LoopMax=4
- AdamW FP32 master
- loss：`11.254061698913574`
- 前向、反向、优化器更新均完成
- 峰值显存：`3,442.52 MiB`

## 根据日志推断

- 8K 以内主要受固定 kernel launch 和批量投影影响；32K 以后 SL-FRPA 的
  二次 attention 项逐渐成为主导。
- 默认最后 logits 消除了 `128 KiB/token` 的 vocabulary 输出驻留；当前
  长 prompt 的显存主要来自隐藏张量、SL-FRPA workspace 和 cache。

## 尚未验证

- 1M 以上完整 prefill 的实际时间；分块完整 prefill 已实测到 512K，
  8M 已验证 cache 分配和首个 4K chunk。
- batch 大于 1 的完整 XL 性能曲线。
- CUDA Graph bucket 对固定长度 prompt 的额外收益。
- 专用 B1T1 decode fusion。将 sequence scan kernel直接用于 T=1 曾实测导致
  2K decode 从原路径约 75 tok/s 降至 51.7 tok/s，因此该尝试已撤销；decode
  继续使用原有 PyTorch state 更新。

## 2026-07-30：前缀感知分块 prefill

`RTM1Lite.prefill_incremental(..., chunk_size=N)` 已支持在一次调用内分块，也支持
在同一 incremental state 上多次追加。每个 chunk 都续接 RWKV recurrent state，
SL-FRPA 则让当前 query chunk 查询 `[0, position + chunk_len)` 的完整紧凑 bank；
其矩形因果条件为 `key_position <= position + query_local_position`。
FRPA 包中的普通 FRPA（含 multi-basis）也使用同一矩形因果 compact-bank kernel，
不再只关注当前 chunk。

生成入口新增 `--prefill-chunk-size`，与训练 CUDA kernel 的 `cuda_chunk_len` 分离。
分块把临时 attention workspace 约束到 chunk 尺寸，但 KV/latent cache 仍随总上下文
线性增长，SL-FRPA 的总 attention 计算量仍为 `O(L²)`。

实测与验证：

- RTX 5080 BF16，独立 SL-FRPA 137 token，按 `64 + 1 + 72` 追加：
  与整段 prefill 最大绝对误差 `0`，最终 cache position 为 `137`。
- RTM CPU，LoopMax=4、batch=2：chunk size `1/2/3/整段` 及两次外部追加均与
  一次性 prefill 对齐。
- CUDA 回归覆盖 `64 -> 65` 的 chunk 边界；完整测试 `22 passed`。
- SL-FRPA XL smoke 配置、真实本地 Parquet、`[1, 256]`：
  loss `11.180659294128418`，参数量 `149,222,072`，峰值显存 `3,443.9 MiB`；
  前向、反向和 MuonSphere 更新均完成。

## 2026-07-30：FRPA decode kernel

普通 FRPA、multi-basis FRPA 和 SL-FRPA decode 均已接入 compact-bank fused
kernel。短序列/窄 latent 使用低启动开销 C++ CUDA kernel；长 prefix、宽 shared
latent 或 multi-basis 自动使用 tiled Triton decode kernel，不再物化 query-head
KV 后调用 SDPA。公开 API 强制单 token、append-only position 和 cache capacity
检查。

RTX 5080、BF16、batch=1 的 kernel-only 稳态结果：

| 形状 | 2K | 8K | 32K | 128K |
|---|---:|---:|---:|---:|
| RTM `R8/P8/S208` | 145.4 µs | 526.9 µs | 2009.5 µs | 7971.4 µs |
| SL multi-basis | 92.7 µs | 139.3 µs | 528.1 µs | 2055.6 µs |

普通 FRPA multi-basis 在 8K 实测 `99.6 µs`，SDPA reference 为 `809.5 µs`，
约 `8.13x`。CUDA 数值回归覆盖普通 FRPA、普通 multi-basis、RTM shared=208 和
SL multi-basis，四项全部通过。

## 2026-07-30：SL-FRPA fused training backward

训练 backward 不再把 compact route/payload/shared/RoPE banks 展开成每个 query
head 的完整 K/V。相同 bank-map 的 query heads 会分组调用底层 fused GQA Flash
backward；K/V 保持物理 bank head 数。Flash 不支持的非 8 对齐或 256–512 latent
宽度使用 Triton `dQ` 与 FP32 atomic compact `dBanks` fallback。

RTX 5080、BF16、精确 RTM primitive
`B7/Hq12/T2048/R1x8/P1x8/S208`：

- 新 compact fused backward：median `15.10 ms`
- 旧 query-head K/V 物化 backward：median `27.37 ms`
- primitive 加速约 `1.81x`
- 增量峰值：`689 MiB` 对 `757 MiB`

真实本地 Parquet、SL-FRPA XL、`B7×2048`、MuonSphere、CCE、curriculum 完成后的
正式 Parcae 调度（样本总深度 `3–10`，反传深度均为 `2`）：

- loss：`11.219412803649902`
- 参数量：`149,222,072`
- 完整 step：`2.617 s`
- 峰值显存：`11,740.7 MiB`

梯度回归覆盖 BF16/FP16、shared、RoPE、multi-basis、重复映射、RTM S208、
非对齐宽度和大于 256 的 Triton fallback。
