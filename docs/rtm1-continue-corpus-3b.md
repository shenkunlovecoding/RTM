# RTM-1 追加 3B token 语料方案

脚本为 `scripts/download_rtm1_continue_corpus.py`。它在现有语料之外创建独立目录
`data/rtm1_continue_3b/`，不会改写 `data/smollm_corpus_2b/`。所有 `token_count`
都用 RTM 当前的 `WorldTokenizer` 重新计算，因此不是数据卡中声明的 tokenizer 计数。

## 配额

| 来源 | 比例 | 目标 token | 默认处理 |
| --- | ---: | ---: | --- |
| FineMath-4plus | 35% | 1,050,000,000 | 仅英文、非空、高质量记录 |
| OpenMathReasoning `cot` | 15% | 450,000,000 | `problem + generated_solution`，保留原有 `<think>` 文本 |
| 物理/化学/天文学 ArXiv + Wikipedia | 20% | 600,000,000 | 默认 ArXiv 35% + Wikipedia 65% |
| OpenThoughts3-1.2M | 15% | 450,000,000 | 对话转为 User/Assistant 文本 |
| FineWeb-Edu | 15% | 450,000,000 | 默认复用现有 `smollm_corpus_2b` 的 FineWeb 行 |

配额允许最后一条记录造成少量 overshoot；manifest 会记录实际 token 数。科学源默认使用
`scholarweave/arxiv-latex` 的 `train` split，按 arXiv `categories` 筛选物理、化学、天文及
相关材料/高能/量子类别，正文列为 `latex`。该源的页面标明约 309 万篇、包含 `latex`、
`abstract` 和 `categories` 字段；单篇过大的记录默认跳过（`--max-chars 200000`），避免
单篇论文占满一个训练样本。需要使用摘要源时可切换到
`yufan/arxiv-metadata-2020-2026`，并传入其 config/year 参数。

## 统一 Parquet 格式

每个 shard 使用 zstd 压缩，核心训练列仍是 `text`；其余列用于审计、重采样和未来的
thinking 处理：

`text`, `token_count`, `byte_count`, `source`, `source_dataset`, `source_split`,
`domain`, `is_reasoning`, `reasoning_kind`, `thinking_flag_id`,
`thinking_flag_applied`, `record_id`。

当前两个推理子集的 `thinking_flag_id` 始终为 `null`，`thinking_flag_applied` 始终为
`false`；脚本不会添加新 token，也不会改写源数据已有的 `<think>...</think>`。

## 运行方式

先做小样本验证：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/download_rtm1_continue_corpus.py \
  --output-dir data/rtm1_continue_3b_smoke \
  --limit-tokens 10000 \
  --shard-bytes 2000000
```

完整任务按来源串行执行，manifest 每个 shard 原子写入，重新执行同一命令会按
`progress.<source>.seen_rows` 跳过已提交记录：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/download_rtm1_continue_corpus.py \
  --output-dir data/rtm1_continue_3b
```

也可以先单独下载一个来源，例如：

```bash
... scripts/download_rtm1_continue_corpus.py --source openmathreasoning-cot
```

不想复用旧 FineWeb 时使用 `--no-reuse-fineweb`；脚本会从 Hugging Face 流式读取
`HuggingFaceTB/smollm-corpus/fineweb-edu-dedup`。

## thinking flag 的后续方案（本次不实施）

两个推理源最终采用同一个 canonical 文本边界，而不是保留两个不同格式：

```text
<|problem|>问题或用户消息
<|think|>可监督的推理过程<|endthink|>
<|answer|>最终答案
```

建议后续新增四个 tokenizer token：`<|problem|>`、`<|think|>`、`<|endthink|>`、
`<|answer|>`；资源紧张时至少实现后三个，若要控制 problem 的 loss，再实现 problem token。
本轮只保留 metadata 标记，原因是当前 32K/65K 词表还没有这些 token，提前写入字符串
会让两个词表分支的 token 行为不一致。

后续实施时应：

1. 先对 OpenMathReasoning 的 `<think>...</think>` 和 OpenThoughts 的 assistant 内容
   做边界解析，异常记录进入审计文件，不静默拼接。
2. 选择最终词表分支后再分配连续 token ID，并同步更新 tokenizer、模型 embedding 和
   untied LM head；新增行按子词均值/小方差初始化，优化器状态重置。
3. 用 `reasoning_kind` 分层抽样，避免 CoT 与 OpenThoughts 的推理长度分布互相覆盖；
   训练时可用 `thinking_flag_id` 对推理区间做 loss 权重或统计，而不是把 flag 当作
   内容知识本身。

因此本次输出可以直接用于普通 causal-LM continue train，同时为下一轮 thinking 训练
保留可回溯的来源边界。
