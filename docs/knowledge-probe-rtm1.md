# RTM-1.1-XL 知识探针

## 目的

知识探针用于区分四类现象：参数记忆不足、无法利用上下文、答案生成/格式问题，以及 32K 词表带来的表达成本变化。它不使用 LOFO；探针只采用闭卷/开卷对照、候选答案排名和 Teacher-forcing NLL。

探针文件为 `data/knowledge_probe_v1.jsonl`，包含 72 条稳定公共事实，覆盖 8 个领域，每个领域 9 条。每条事实有 3 种问法、1 个正确答案、3 个干扰答案和一段显式证据。

扩展版位于 `data/knowledge_probes/v2/`：`astronomy.jsonl`、`biology.jsonl`、`chemistry.jsonl`、`computing.jsonl`、`geography.jsonl`、`history.jsonl`、`math.jsonl` 和 `physics.jsonl` 各 100 条，另有 `all.jsonl` 合并文件和 `manifest.json`。每个领域保留 9 条稳定事实，并加入 91 条 `cais/mmlu` test split 题目。MMLU 题目的显式证据是“答案揭示”控制，只用于检验模型能否利用给定答案，不应视作未见知识或外部检索评测。

## 评测指标

- 闭卷：只给问题，测试参数化知识的直接回忆。
- 开卷：给出包含事实的上下文，测试模型是否能利用显式知识。
- 候选答案 Top-1：按候选答案的平均 token NLL 排名。
- greedy token accuracy：正确答案的每个 token 是否都被逐步贪心选中。
- NLL/byte：将答案 NLL 按 UTF-8 字节数归一化，用于跨词表比较。
- context gain：闭卷 NLL/byte 减去开卷 NLL/byte。数值越大，说明显式上下文帮助越大。

开卷成功而闭卷失败，是“参数记忆不足或闭卷检索失败”的候选信号；两者都失败则不能直接归因于知识缺失，还需检查表示、推理、格式和 tokenizer。

## 运行

```bash
PYTHONDONTWRITEBYTECODE=1 \
  /home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/knowledge_probe_rtm1.py build \
  --output data/knowledge_probe_v1.jsonl

PYTHONDONTWRITEBYTECODE=1 \
  /home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/knowledge_probe_rtm1.py evaluate \
  --config research/rtm1/configs/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere.json \
  --checkpoint out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7/latest.pt \
  --probe data/knowledge_probe_v1.jsonl \
  --output out/knowledge_probe/65k \
  --batch-size 8

PYTHONDONTWRITEBYTECODE=1 \
  /home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/knowledge_probe_rtm1.py evaluate \
  --config out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k/config.json \
  --checkpoint out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k/latest.pt \
  --vocab out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k/pyrwkv_vocab.txt \
  --probe data/knowledge_probe_v1.jsonl \
  --output out/knowledge_probe/32k \
  --batch-size 8

PYTHONDONTWRITEBYTECODE=1 \
  /home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/knowledge_probe_rtm1.py compare \
  --left out/knowledge_probe/65k \
  --right out/knowledge_probe/32k \
  --output out/knowledge_probe/comparison \
  --left-name 65k --right-name 32k
```

每个评测目录包含 `results.jsonl`、`summary.json` 和 `report.md`；对比目录包含 `comparison.json` 和 `comparison.md`。

构建扩展版探针：

```bash
PYTHONDONTWRITEBYTECODE=1 \
  /home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/build_knowledge_probe_files.py \
  --output-dir data/knowledge_probes/v2 \
  --seed 20260801 --total-per-domain 100
```

评测某个领域或全部领域时，`--probe` 可以接收单个 JSONL 文件或包含 `all.jsonl` 的目录：

```bash
--probe data/knowledge_probes/v2/math.jsonl
--probe data/knowledge_probes/v2
```

## 当前实测结果

环境为 RTX 5080、CUDA、BF16、`loop_steps=4`。两次评测使用同一份 72 条探针；65K 使用内置 `WorldTokenizer`，模型为 65536 行词表但 tokenizer 暴露 65530 个可用条目；32K 使用 `pyrwkv_vocab.txt`，词表为 32768。

| 指标 | 65K | 32K | 32K - 65K |
|---|---:|---:|---:|
| 闭卷候选 Top-1 | 0.5417 | 0.5324 | -0.0093 |
| 开卷候选 Top-1 | 0.7870 | 0.7824 | -0.0046 |
| 闭卷 NLL/byte | 1.4324 | 1.4967 | +0.0642 |
| 开卷 NLL/byte | 0.8501 | 0.8440 | -0.0061 |
| 上下文 NLL/byte 改善 | 0.5824 | 0.6527 | +0.0703 |

整体上 32K 的候选答案准确率基本保持；闭卷 NLL/byte 略升，主要集中于数学和少数稀有短答案。例如 `ln` 在 65K 中是单 token，在 32K 中拆成两个 token；`Canberra` 也从 2 个 token 变为 3 个 token。因此这些项目的损失回退不能直接解释为知识丢失。

## v2 全量评测结果

v2 已在 RTX 5080、BF16、`loop_steps=4` 下用 65K 和 32K 各完整评测 800 条探针。结果文件位于 `out/knowledge_probe_v2/`。

| 指标 | 65K | 32K | 32K - 65K |
|---|---:|---:|---:|
| 闭卷候选 Top-1 | 0.3208 | 0.3183 | -0.0025 |
| 开卷候选 Top-1 | 0.8921 | 0.8971 | +0.0050 |
| 闭卷 NLL/byte | 1.4824 | 1.5444 | +0.0620 |
| 开卷 NLL/byte | 0.5507 | 0.5416 | -0.0091 |
| 上下文 NLL/byte 改善 | 0.9317 | 1.0028 | +0.0711 |

全量结果中物理闭卷最低（65K 23.0%、32K 21.3%），其次是数学（28.0%、26.7%）和化学（31.0%、29.7%）。三者开卷 Top-1 均显著升高，说明主要问题是参数化知识召回，而不是无法理解显式上下文。32K 的闭卷 Top-1 仅下降 0.25 个百分点，但 NLL/byte 增加 0.0620，说明裁词表主要增加了表达成本，没有造成整体知识崩塌。

## 限制

这些是稳定公共事实，不能保证未出现在训练语料中，当前版本应视为能力/表达回归探针，而不是严格的未见知识测试集。要确认“模型确实缺少知识”，下一版应加入训练语料外的时间切分或私有 held-out 事实，并结合多种问法和开卷控制。
