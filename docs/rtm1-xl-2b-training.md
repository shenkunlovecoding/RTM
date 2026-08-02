# RTM1XL 约 2B Token 单轮训练方案

> 实测日期：2026-07-28  
> GPU：NVIDIA GeForce RTX 5080 16 GB  
> 软件：PyTorch 2.11.0、CUDA 12.8  
> 状态：历史 causal RTM-1-XL 训练记录，不是当前默认 checkpoint；当前默认为 RTM-1.1-XL（SL-FRPA），见 `research/rtm1/configs/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere.json`。
> 模型：RTM1XL，150,049,536 个可训练参数（untied LM head）
> 优化器：MuonSphere；embedding、LM head、非二维参数、`att.r_k` 和 Parcae
> 控制矩阵仍由 AdamW 更新。

## 1. 数据完整性

训练数据只包含以下两个目录：

- `data/smollm_corpus_2b`；
- `data/stack_edu_python_100m`。

`data/smollm_corpus_2b.aborted_restart_20260727_221538` 与正式语料前两个分片
重复，训练器明确不读取该目录。

全量检查逐行解码了 17 个 Parquet 分片的全部 1,997,313 行，并重新执行
WorldTokenizer，而不是只读取 manifest：

| 语料 | 分片 | 行数 | 原始 token | 加 EOD 后 token |
|---|---:|---:|---:|---:|
| SmolLM corpus | 16 | 1,872,614 | 1,826,615,023 | 1,828,487,637 |
| Stack-Edu Python | 1 | 124,699 | 100,006,697 | 100,131,396 |
| 合计 | 17 | 1,997,313 | 1,926,621,720 | 1,928,619,033 |

SmolLM manifest 的状态仍写着 `running`，但当前没有下载进程，16 个分片均已通过
完整数据页解码。这个状态字段不能替代完整性检查。

每个语料最后 2,048 行作为验证集，共移除 3,037,151 个含 EOD token。实际训练
token 为 1,925,581,882。

## 2. 实测配方选择

旧 tied-head 版本曾在相同 16,384 token/step 下扫描上下文：

| context | micro-batch | 中位 step | token/s | 峰值显存 |
|---:|---:|---:|---:|---:|
| 256 | 64 | 0.670 s | 24,468 | 12.41 GiB |
| 512 | 32 | 0.789 s | 20,761 | 12.49 GiB |
| 1024 | 16 | 0.609 s | 26,912 | 12.53 GiB |
| **2048** | **8** | **0.444 s** | **36,920** | **12.53 GiB** |

更长上下文没有继续获益：`ctx=3072, bsz=5` 约 33,814 token/s，
`ctx=4096, bsz=3` 约 26,663 token/s。`ctx=2048, bsz=9` 的峰值达到
14.16 GiB 且长尾抖动明显，因此不用于正式训练。

在 `ctx=2048, bsz=8` 上比较 loss backend：

| backend | 中位 step | token/s | 峰值显存 |
|---|---:|---:|---:|
| **CCE torch_compile** | **0.444 s** | **36,920** | 12.53 GiB |
| CCE | 0.486 s | 33,711 | 10.74 GiB |
| Liger | 0.488 s | 33,560 | 10.75 GiB |

奥卡姆改造后的模型增加了独立 LM head，以上显存与吞吐不能直接沿用。使用真实
Parquet batch、初始谱尺度 MuonSphere、BF16 和 CCE compile 重新短测：

| context | micro-batch | 稳态中位 step | token/s | 峰值显存 |
|---:|---:|---:|---:|---:|
| 2048 | 8 | 0.665 s | 24,637 | 15,925 MiB |
| **2048** | **7** | **0.417 s** | **34,379** | **14,109 MiB** |

`bsz=8` 虽能完成更新，但在 16,303 MiB GPU 上仅剩约 378 MiB 余量，不用于长跑。
正式配方改为 `ctx_len=2048`、`batch_size=7`、`loss_backend=cce_compile`。
8-step 短跑中 loss 从 11.2241 降到 11.1076，最终单 batch 验证 loss 为
11.1334；初始值接近 `ln(65536)=11.0904`，数值正常。CCE 路径保持精确
full-softmax 目标。

后续 ClampW 尾块和 checkpoint 间隔 matched 对照表明，在平均循环深度约 4.16
的 100-step 真实训练中，普通 chunk 32 达到约 40,275 token/s、峰值分配约
12,576 MiB；普通 chunk 48 后期梯度爆炸，chunk 64 出现 NaN。新增的
chunk64 + replay16 路径达到约 39,186 token/s、11,715 MiB，loss 与 chunk32
几乎逐点重合且梯度全程有限。正式配置采用 replay16，以约2.7%的吞吐代价换取
约861 MiB 显存和更接近 chunk16 的梯度。完整数据见
[`rtm1-lite-training-optimization.md`](rtm1-lite-training-optimization.md)。

## 3. 单轮预算与训练器行为

每步处理 `7 × 2048 = 14,336` token。134,317 步处理
1,925,568,512 token，只留下 13,370 个不足完整 batch 的 token，因此是
99.9993% 的一轮数据。

按短跑稳态中位数粗估，纯训练约 15.6 小时；计入验证和 checkpoint，暂按约
16 小时预算。训练器还包含：

- 两个语料按 token 占比确定性交织，避免 Python 数据集中出现在 epoch 尾部；
- 文档间追加 token `0` 作为 EOD；
- 每个语料独立 buffer，序列不会跨语料拼接；
- MuonSphere、cold-Muon 和 AdamW 的峰值学习率均为 `5e-4`；
- BF16 仅用于前向权重；AdamW 和 MuonSphere 都保留 FP32 主权重及 FP32
  优化器状态；
- warmup 2,000 步，之后 cosine decay 到 `5e-5`；
- 每 2,500 步保存并验证，周期验证 10 batch，最终验证 50 batch；
- 只保留最近 3 个恢复 checkpoint；
- `latest.pt` 自动恢复模型、MuonSphere、AdamW、随机数和数据位置；
- `max_epochs=1` 与 `max_steps=134317` 双重限制，防止进入第二轮；
- WSM 关闭，避免对训练早期 checkpoint 做不合适的权重平均。

## 4. 启动命令

```bash
cd /home/shenziqian666/RTM
source /home/shenziqian666/miniconda3/etc/profile.d/conda.sh
conda activate /home/shenziqian666/miniconda3/envs/RTM

python -m research.rtm1.train \
  --config research/rtm1/configs/rtm1_xl_corpus_1epoch_muonsphere.json
```

进程中断后重新执行同一命令即可从 `latest.pt` 恢复。正式输出目录是
`out/rtm1_xl_corpus_1epoch_muonsphere_occam/`。该目录与旧 tied/rescale
实验隔离，防止 `auto_resume` 误载不兼容的优化器状态。

当前正式训练由用户级 systemd 单元 `rtm1xl-fp32-master-1epoch.service` 托管。
查看状态与日志：

```bash
systemctl --user status rtm1xl-fp32-master-1epoch.service
tail -f out/rtm1_xl_corpus_1epoch_muonsphere_occam/train.log
```

停止训练使用：

```bash
systemctl --user stop rtm1xl-fp32-master-1epoch.service
```

## 5. 验证记录

- 全量 1,997,313 行、1,926,621,720 原始 token 解码通过；
- 真实训练与验证 batch 加载通过；
- RTM1XL + MuonSphere + CCE compile 三步 CUDA 端到端 smoke 通过；
- 初始训练 loss 有限，MuonSphere 统计正常；
- 周期验证、最终验证、checkpoint 硬链接和 checkpoint 裁剪通过；
- 原始扫描、基准和 smoke 日志位于 `autoresearch/train-260728-0009/`。

## 6. 2026-07-28 数值精度纠正

旧训练在 step 102,500 封存。它把 BF16 模型参数、AdamW moments 和
MuonSphere momentum 直接作为持久优化状态，导致大量小更新被舍入为零。step
97,500 checkpoint 中，70.21% 的 RWKV 时间控制元素仍与初始化逐 bit 相同；
在峰值 LR 下反事实计算，99.50% 的 embedding 与 95.91% 的 RWKV 时间控制
单步更新仍不会改变 BF16 参数。

匹配的 600 步 byte 级对照中，直接 BF16 更新的验证 CE 为 3.8342，FP32
master 为 3.1253。当前训练因此必须从零开始，不能从旧 checkpoint 续跑。
全尺寸从零复验在 step 1,000 已把同批训练 CE 从旧路径的 9.2601 降到
8.0157；step 2,500 固定验证集从 CE 8.0592 / PPL 3162.7 改善到
CE 6.6142 / PPL 745.6。新格式 checkpoint 已完成独立 CPU 恢复验证。
完整证据、脚本与结果见
`autoresearch/architecture-audit-260728-1304/`。
