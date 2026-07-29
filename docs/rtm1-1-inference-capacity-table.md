# RTM1.1-XL 推理容量与速度表

最后更新：2026-07-30  
基准代码：RTM `c106789` + 当前 worktree；FRPA `a5e0650` + 当前 worktree

本文件是 RTM1.1-XL 推理容量、prefill 和 decode 数据的长期更新入口。修改推理
kernel、SL-FRPA、模型宽度、LoopMax、dtype 或显卡后，应重新测量并更新本文件，
不要只改 README 中的摘要。

## 基准条件

- GPU：NVIDIA GeForce RTX 5080，16,303 MiB
- batch：1
- dtype：BF16
- RWKV recurrent state：FP32
- 参数量：149,222,072
- `n_embd=768`
- `head_size=64`，12 heads
- `LoopMax=4`
- SL-FRPA：`R1x8 + P1x8 + S208`
- 位置编码：NoPE
- prefill：stateful RWKV CUDA sequence scan + prefix-aware SL-FRPA 分块 prefill
- prefill chunk：4,096 tokens
- decode：PyTorch RWKV single-token state update + C++/Triton SL-FRPA decode
- prefill 默认只返回最后一位 `[B, vocab]` logits

## 当前总表

“最低常驻”只包括 BF16 权重、RWKV state 和 KV Cache，不包括 CUDA context、
allocator、临时隐藏张量和 SL-FRPA workspace。

| 上下文 | KV Cache | 最低常驻 | Prefill 时间 | Prefill 峰值显存 | Decode | 当前结论 |
|---:|---:|---:|---:|---:|---:|---|
| 2K | 3.5 MiB | 291 MiB | **0.037 s** | **398 MiB** | **63.4 tok/s** | 完整 prefill/decode 本轮实测 |
| 8K | 14 MiB | 302 MiB | **0.187 s** | **494 MiB** | **69.2 tok/s** | 完整 prefill/decode 本轮实测 |
| 32K | 56 MiB | 344 MiB | **1.378 s** | **537 MiB** | **44.4 tok/s** | 完整 prefill/decode 本轮实测 |
| 64K | 112 MiB | 400 MiB | **4.109 s** | **594 MiB** | **30.8 tok/s** | 完整 prefill/decode 本轮实测 |
| 128K | 224 MiB | 512 MiB | **14.256 s** | **710 MiB** | **16.6 tok/s** | 完整 prefill/decode 本轮实测 |
| 256K | 448 MiB | 736 MiB | **60.616 s** | **938 MiB** | **9.06 tok/s** | 完整 prefill/decode 本轮实测 |
| 512K | 896 MiB | 1.16 GiB | **248.161 s** | **1.36 GiB** | **5.55 tok/s** | 完整 prefill/decode 本轮实测 |
| 1M | 1.75 GiB | 2.03 GiB | 约 16.5 分钟 | 约 2.24 GiB | 约 3.1 tok/s | 按 512K 二次/线性外推 |
| 2M | 3.50 GiB | 3.78 GiB | 约 1.1 小时 | 约 3.99 GiB | 约 1.7 tok/s | 外推 |
| 4M | 7.00 GiB | 7.28 GiB | 约 4.4 小时 | 约 7.49 GiB | 约 0.86 tok/s | 外推 |
| 8M | 14.00 GiB | 14.28 GiB | 约 17.6 小时 | **14.62 GiB** | 约 0.44 tok/s | 8M cache+首个 4K chunk 实测；全程时间外推 |

1M 以上完整 prefill 时间按 256K→512K 的近似二次区间外推；decode 按长上下文
线性项外推。8M 只验证了完整容量 cache 分配和首个 4K chunk，并未运行约 17.6
小时的完整 prefill。

## 三种不同的“上下文上限”

### 1. KV Cache 数学上限

每个 loop、每 token：

```text
(route 1×8 + payload 1×8 + shared 208) × BF16 2 bytes
= 448 bytes
```

四个独立 loop：

```text
448 × 4 = 1792 bytes/token = 1.75 KiB/token
```

固定部分：

```text
BF16 权重       284.62 MiB
RWKV state        3.05 MiB
固定合计        287.67 MiB
```

按本机约 15,930 MiB 空闲显存：

```text
(15930 MiB - 287.67 MiB) / 1.75 KiB ≈ 9.15M tokens
```

这是没有 CUDA context、临时张量和碎片的数学上限。

### 2. Cache-only 工程上限

只考虑模型加载后持续 decode，不要求一次性输入同长度 prompt：

- 较稳妥：约 7M
- 极限档：约 8M
- 9M：余量不足，不应作为可用配置

### 3. 当前分块 prompt prefill 上限

4K 分块后，临时隐藏张量和 attention workspace 不再随完整 prompt 长度增长；
显存重新由线性 KV Cache 主导：

- 128K：710 MiB，完整实测
- 256K：938 MiB，完整实测
- 512K：1.36 GiB，完整实测
- 8M：14,971.2 MiB PyTorch 峰值，首个 4K chunk 实测成功

8M 实测时驱动显存已显示 `0 MiB` 空闲，没有工程余量。因此当前应使用：

```text
完整 prompt 正式跑完：已验证到 512K
分块 prefill/cache 工程上限：约 7M
8M：极限容量验证成功，但不建议作为可用配置
数学上限：约 9.15M
```

分块解决显存增长，但没有改变 SL-FRPA 总计算的 `O(L²)`；512K 已需约 4.14
分钟，实际可用上限通常先由等待时间而不是显存决定。

## Prefill 实测明细

| 长度 | 时间 | 吞吐 | 峰值显存 | logits shape |
|---:|---:|---:|---:|---:|
| 2,048 | 0.037 s | 55,378 tok/s | 398 MiB | `[1, 65536]` |
| 8,192 | 0.187 s | 43,903 tok/s | 494 MiB | `[1, 65536]` |
| 32,768 | 1.378 s | 23,787 tok/s | 537 MiB | `[1, 65536]` |
| 65,536 | 4.109 s | 15,949 tok/s | 594 MiB | `[1, 65536]` |
| 131,072 | 14.256 s | 9,194 tok/s | 710 MiB | `[1, 65536]` |
| 262,144 | 60.616 s | 4,325 tok/s | 938 MiB | `[1, 65536]` |
| 524,288 | 248.161 s | 2,113 tok/s | 1,397 MiB | `[1, 65536]` |

以上均使用 4K chunk，并在同长度完整 warmup 后测量第二轮。旧 Python 逐 token
RWKV prefill 在 2K 为 32.090 秒；当前为 0.037 秒，约 867 倍加速。

## Decode 实测锚点

| 上下文 | 延迟 | 速度 | 记录来源 |
|---:|---:|---:|---|
| 2K | 15.774 ms/token | 63.40 tok/s | 本轮三组中位数 |
| 8K | 14.459 ms/token | 69.16 tok/s | 本轮三组中位数 |
| 32K | 22.510 ms/token | 44.42 tok/s | 本轮三组中位数 |
| 64K | 32.434 ms/token | 30.83 tok/s | 本轮三组中位数 |
| 128K | 60.296 ms/token | 16.58 tok/s | 本轮三组中位数 |
| 256K | 110.325 ms/token | 9.06 tok/s | 本轮三组中位数 |
| 512K | 180.094 ms/token | 5.55 tok/s | 本轮三组中位数 |

decode 使用完整容量且显式清零的 compact cache，先 warmup 3 token，再连续测量
三组各 24 token并取中位数。短上下文仍会受 GPU 时钟影响，2K/8K 应视为约 10%
波动范围，而不是硬件常数。

## 更新纪律

更新本表时必须：

1. 记录代码 commit、GPU、参数量、dtype、batch 和 LoopMax。
2. 分块 prefill 固定记录 chunk size；计时前完成一次同长度完整 warmup。
3. 计时前后调用 `torch.cuda.synchronize()`。
4. 显存使用 `torch.cuda.reset_peak_memory_stats()` 和
   `torch.cuda.max_memory_allocated()`。
5. decode 至少 warmup 3 token，再测三组各 24 token并记录中位数。
6. 明确标注“本轮实测”“先前实测”“外推”，不得混写。
7. 长度超过 cache capacity 时不得通过未初始化 cache 伪造性能数据。
8. 涉及 kernel 或状态语义修改时，重新运行：

```bash
python -m pytest -q \
  research/rtm1_lite/tests/test_rtm1_lite.py \
  research/rwkv7_reference/tests/test_clampw_cuda.py

python -m research.rwkv7_reference.rwkv7_sso_smoke
```

并在真实 Parquet batch 上完成一次前向、反向和优化器更新。
