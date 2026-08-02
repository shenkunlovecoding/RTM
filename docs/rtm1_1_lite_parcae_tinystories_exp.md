# RTM-1.1-Lite Parcae TinyStories 从零实验

配置：`research/rtm1/configs/rtm1_1_lite_parcae_tinystories_exp.json`。

这是一个用于验证 Parcae 跨轮动力学的从零训练配方，不用于替代正式 RTM-1.2-M 主线。模型使用 32K 词表、`n_embd=256`、七个统一 RWKV Block、`ctx_len=256` 和 batch 64；其目的在 RTX 5080 上快速收集足够多的每序列循环样本。

与历史 Lite 配方的关键差异：从零训练、关闭 WSM、使用 AdamW 以减少优化器变量、采用 `normalized_leaky` 注入，并以 `parcae_decay_target=0.8` 初始化慢循环。该值仍严格满足 Parcae 的离散稳定条件，但避免初始阶段快速遗忘旧状态。

运行：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python -m research.rtm1.train \
  --config research/rtm1/configs/rtm1_1_lite_parcae_tinystories_exp.json
```

训练日志每 25 step 会写入 `parcae_dynamics`。在 step 100、500、1500、5000 应对同一固定 TinyStories batch 运行 `T=1…8` 诊断；若第 4 轮 `update_ratio` 长期低于 0.02 或相邻 cosine 高于 0.9995，则该分支仍进入过快固定点，不应继续扩大训练。

当前配方没有对 learned decay 施加下限，故它首先检验“从零训练 + 慢初始化”是否已经避免塌缩；若失败，再在独立分支加入有界 decay 参数化，不能在本实验中同时引入多个干预。

## 2026-08-02 pilot（已实测）

使用 `research/rtm1/configs/rtm1_1_lite_exp.json` 完成从零训练 1,500 step。环境为 RTX 5080 16 GiB、BF16、`cce_compile`，数据为 `noanabeshima/TinyStoriesV2`；真实 batch 为 64 × 256 = 16,384 tokens。模型参数量为 22,360,320。

| 指标 | 结果 |
|---|---:|
| step 1,500 训练 loss | 2.0849 |
| step 1,500 验证 loss / PPL | 2.0523 / 7.7859 |
| learned decay p05 / p50 / p95 | 0.7773 / 0.7852 / 0.7891 |
| 第 4 / 8 轮 update ratio | 0.1906 / 0.0476 |
| T=4 → T=8 logits KL（均值 / P95，nats） | 0.00714 / 0.02120 |
| T=4 → T=8 hidden 相对变化 | 10.55% |

与已测 surgical checkpoint（decay p50 约 0.177、第 8 轮 update ratio 约 0.0068）相比，本分支没有学成快速遗忘的单步映射；慢初始化把有效变化明显延后到更深轮次。另一方面，第 8 轮相邻状态 cosine 已接近 1，且 T=4 → T=8 的 logits KL 仍小，因此不能据此声称已获得强的长程跨轮计算。下一轮应保持相同随机种子和数据流，比较无下限的本配方与有界 decay 分支，并在 step 5k、10k 复测 T=1…8 的 loss 与 KL 曲线。

## decay 初始化配对对照（step 1,000，已实测）

对照配置为 `research/rtm1/configs/rtm1_1_lite_decay447_exp.json`。它与 pilot 的模型、32K 词表、batch、数据、优化器、随机种子和训练长度完全相同，唯一差异是 `parcae_decay_target=1/sqrt(5)≈0.447`。在同一训练 step 的结构化 dynamics 中：

| 指标 | 慢初始化 0.8 | 原初始化 0.447 |
|---|---:|---:|
| 训练 loss | 2.2661 | 2.2536 |
| learned decay p50 | 0.7891 | 0.4473 |
| 第 4 轮 update ratio | 0.1983 | 0.0581 |
| 第 8 轮 update ratio | 0.0502 | 0.0057 |
| 第 8 轮相邻 state cosine | 0.99986 | 0.99998 |
| 第 8 轮 state RMS | 1.2571 | 0.7935 |

原初始化在 step 1k 已出现第 4 轮后快速固定点；慢初始化的第 8 轮更新量约为其 8.8 倍，而训练 loss 没有退化。这一结果支持“初始 decay 过低本身会诱导过早收缩”，而不需要等待其 learn 到更小 decay。

该对照在 step 1,075 后受到 Hugging Face streaming 的 SSL EOF/timeout 中断；step 1,000 checkpoint 和上述配对日志已成功写出。该网络问题不影响 step 1,000 结论，但后续长跑应先把 TinyStories 固化到本地文件或增加数据流重试。

## 3k 本地 TinyStoriesV2 三组对照（已实测）

三组均从零开始训练 3,000 step，使用本机 TinyStoriesV2 的 train/validation JSONL、相同的模型（22,360,320 参数）、随机种子、优化器、`ctx_len=256`、AdamW 和 RTX 5080 BF16。为提高吞吐，batch 调整为 128（32,768 tokens/step，训练峰值约 8.2 GiB）。配置分别为 `rtm1_1_lite_exp.json`（慢初始化 0.8）、`rtm1_1_lite_decay447_exp.json`（原初始化 0.447）与 `rtm1_1_lite_decay080_bounded_exp.json`（0.8，learned decay 限制为 [0.7, 0.95]）。诊断使用同一固定 validation batch，T=4 与 T=8 为显式固定循环次数。

| 指标 | 慢 0.8 | 原 0.447 | 有界 0.8 |
|---|---:|---:|---:|
| 验证 loss / PPL | 1.6991 / 5.4689 | 1.6944 / 5.4434 | 1.6977 / 5.4616 |
| learned decay p05 / p50 / p95 | .7461 / .7578 / .7695 | .4023 / .4199 / .4355 | .7461 / .7578 / .7695 |
| 第 4 / 8 轮 update ratio | .1677 / .0387 | .0501 / .0060 | .1666 / .0383 |
| 第 8 轮 adjacent cosine | .999858 | .999983 | .999857 |
| T=4 → T=8 KL 均值 / P95（nats） | .00991 / .04004 | .00150 / .00491 | .00979 / .03380 |
| T=4 → T=8 hidden 相对变化均值 / P95 | 10.18% / 12.96% | 3.56% / 5.57% | 10.17% / 13.43% |

结论：0.447 在几乎相同的验证困惑度下已明显进入快速固定点；0.8 将第 8 轮相对更新提升约 6.5 倍，且保留约 6.6 倍的跨轮 logits 差异。边界组与未加边界的 0.8 在本窗口内近乎重合，因为未加边界组的 learned decay p05 仍高于 0.7；因此边界实现正确但尚未提供额外效果证据，需在更长训练或故意下推 decay 的压力实验中检验。

实现验证：加入 `parcae_decay_floor/ceiling` 后，使用 `data/smollm_corpus_2b/train-00000.parquet` 完成了一次真实 Parquet batch 的 CUDA 前向、反向与 AdamW 更新（loss 10.4415，峰值 559 MiB，batch 2）。

## 固定推理循环数对 PPL 的影响（已实测）

对上述 slow 0.8 与原 0.447 的 3k checkpoint，在完全相同的 20 个本地 validation batch（655,360 token）上测量；每个循环数均复位相同的 Parcae 随机状态。数值为 PPL：

| 固定循环 T | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| 慢 0.8 | 5.6409 | 5.4549 | 5.4202 | **5.4182** | 5.4411 | 5.4684 |
| 原 0.447 | 5.5991 | 5.4561 | 5.4352 | **5.4347** | 5.4404 | 5.4431 |

从 T=1 到 T=4，慢 0.8 的 PPL 降低 0.2227（3.95%），原 0.447 降低 0.1644（2.94%）。二者均在 T=3--4 处饱和；慢 0.8 在 T>4 反而有约 0.05 PPL 的退化，原 0.447 几乎不变。这与动力学诊断一致：慢初始化保留了更多跨轮变化，但训练时的循环深度分布尚未把第 5--8 轮充分训练成有用的计算，而非单纯的收敛失败。

## OpenThoughts 三组 3k 对照（已实测）

数据改为 `data/rtm1_continue_3b/train-00015` 至 `train-00018.parquet`（仅 `openthoughts3`，约 450M tokenizer tokens），batch 128、ctx 256、其余配置相同。三组分别为原始 decay 0.447/反传 2、慢 decay 0.8/反传 2、慢 decay 0.8/反传 4。

| 指标 | 原/反传2 | 慢/反传2 | 慢/反传4 |
|---|---:|---:|---:|
| step 3000 验证 loss / PPL（T=8） | 3.0886 / 21.9459 | 3.1017 / 22.2351 | 3.0881 / 21.9355 |
| learned decay p50 | .4219 | .7559 | .7656 |
| 第 4 / 8 轮 update ratio | .0513 / .0053 | .1827 / .0413 | .1854 / .0432 |
| 第 8 轮 adjacent cosine | .999987 | .999885 | .999882 |

在同一固定 20 个 OpenThoughts validation batch 上改变推理循环数得到：

| T | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| 原/反传2 PPL | 22.3938 | 21.9496 | **21.9064** | 21.9125 | 21.9352 | 21.9458 |
| 慢/反传2 PPL | 22.6437 | 22.1175 | **22.0217** | 22.0307 | 22.1325 | 22.2458 |
| 慢/反传4 PPL | 22.4358 | 21.8294 | **21.7164** | 21.7210 | 21.8203 | 21.9362 |

结论：反传深度4 是本轮最有效的改变；慢/反传4 在 T=3 的 PPL 为 21.7164，比原/反传2 的最佳 21.9064 低约 0.87%，并且第 8 轮仍保留较大更新。慢/反传2 的动力学改善明显，但 PPL 不如原/反传2；只把 decay 提高而不增加反传深度，尚不足以把额外循环变成有效任务计算。三组的最优推理深度均为 T=3，T>4 开始出现饱和或退化。

## 已塌缩 surgical XL 的无训练外科诊断（已实测）

对象为 `out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k_surgical/latest.pt`。使用配套 32K tokenizer、OpenThoughts validation 的单个 `batch=1, ctx=2048` 样本，仅在内存中改写 `dt_bias`，没有保存模型或运行优化器。原始 learned decay 为 p05/p50/p95 = `.148/.177/.245`。

| decay 条件 | T=1 | T=2 | T=3 | T=4 | T=6 | T=8 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 decay | 16.14 | 14.00 | 13.63 | 13.54 | **13.45** | 13.44 |
| 外科改为 0.7 | 2522.7 | 5126.4 | 4950.3 | 3974.2 | 2465.4 | 5327.8 |
| 外科改为 0.8 | 2193.2 | 2989.2 | 5688.9 | 8082.4 | 19544.4 | 28086.2 |

原始条件的 T=8 第 4/8 轮 update ratio 为 `.102/.053`、adjacent cosine 为 `.9986`；改为 0.7 后 update ratio 增至 `.540/.201`，但 PPL 崩溃；改为 0.8 后为 `.415/.140`，PPL 更差。结论是该 checkpoint 的循环 body、状态坐标和输出头已经共同适应低 decay，单独提高 decay 不能无训练恢复，反而破坏状态分布。下一步若继续尝试，只应采用重置 optimizer 的短程 recovery：先直接改写 decay，再冻结主干、训练 injection/output projection，随后解冻 loop body；不能把外科改写后的 checkpoint 当作可直接推理或继续原 optimizer 的模型。

## Safe / Recommended 权重迁移 1k 对照（已实测）

新增 `init_transfer_mode`：`safe` 迁移 `emb/prelude/coda/norm/lm_head`；`recommended` 额外迁移 `loop_body.body` 和 `loop_body.pre_norm`，两者均重置 Parcae injection、`output_projection` 和 optimizer。目标为 decay 0.8、反传深度4、OpenThoughts-only、batch 2、ctx 2048。

| 分支 | step 1000 train loss | validation loss / PPL | 结果 |
|---|---:|---:|---|
| Safe | 10.3716 | 10.3894 / 32,513.7 | 无 NaN；decay p50=.8008，第4轮 update=.2186，但 1k 步不足以从随机 loop body 恢复语言建模 |
| Recommended | NaN | NaN / NaN | 约 step 25 起 NaN；迁移 body 在新 state 坐标下不稳定 |

这不是 Safe 已失败的结论，而是说明 Safe 需要更长 recovery 或更高的 loop-body 学习率；Recommended 则需要先做状态 RMS 对齐、极低 LR/梯度裁剪或逐层解冻，不能直接作为默认初始化方案。
