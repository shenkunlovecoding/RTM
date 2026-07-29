# 纯推理引擎：极小、极宽、极稠密的未来模型

> 感谢评论区多位专家勘误。本文已根据新增证据修正“宽 vs 深”的结论及 Ouro 架构描述。

## 勘误与核心修正

### 一、“宽 vs 深”结论的修正

原文中“超过 \(D_{\text{crit}} \propto W^{0.44}\) 后，增加层数反而增加损失”的结论，仅在论文考察的标准 Transformer 和实验范围内成立，不能推广为所有现代架构的普遍规律。

Qwen3.5-27B（64 层，hidden size 5120）性能显著优于 Qwen3.5-35B-A3B（40 层，hidden size 2048），说明不能仅凭物理深度或宽深比判断模型能力。[^corr-qwen-27b][^corr-qwen-35b] 此外，DeepSeek-V4 引入 mHC（Manifold-Constrained Hyper-Connections），Kimi K3 引入 AttnRes（Attention Residuals），表明新型残差与连接机制正在缓解深层网络的梯度和信息传递问题。[^corr-mhc][^corr-attnres]

因此，“GLM 的 78 层很可能远超其临界深度”这一判断已经过时，“宽且浅是更优的基础架构”也过于绝对。更合理的方向是：在保证足够宽度的前提下，以 Gated DeltaNet、mHC、AttnRes 等技术改善序列建模和深层优化，在深度与宽度之间取得平衡。

#### 经验证据仍然支持宽度的重要性

| 模型 | 层数 | hidden size | 宽深比 | 相对表现 |
|---|---:|---:|---:|---|
| Qwen3.5-27B | 64 | 5120 | 80 | 更强 |
| Qwen3.5-35B-A3B | 40 | 2048 | 51.2 | 较弱 |

这一对照与“足够宽度很重要”相容，但由于两者参数规模、稠密/MoE 结构和训练条件并不相同，不能把性能差异单独归因于宽深比。

#### 宽度与深度的不同作用

| 维度 | 宽的主要作用 | 深的主要作用 |
|---|---|---|
| 表示空间 | 提高单层容量，并可能增强不同信息维度的解耦 | 通过逐层组合形成更高阶变换 |
| 优化 | 缩短梯度传播路径，但超宽也会带来算力与优化代价 | 标准残差结构过深时可能出现梯度和信息衰减，新型连接技术可缓解 |
| 知识与能力 | 每层具有更大的并行表示容量 | 依靠多步串行变换提升组合计算能力 |
| 推理效率 | 层内并行度较高，但矩阵乘法成本随宽度快速增长 | 串行延迟随层数增加，但单层可以更窄 |

#### 修正后的论点

> 在标准 Transformer 及既有实验范围内，宽度可能具有更高的 scaling efficiency，并有助于提升表示容量和解耦程度。但通过 mHC、AttnRes、Gated DeltaNet 等新技术，深层架构也可以有效训练和工作。更有希望的方向，是在保证足够宽度的基础上，结合线性复杂度序列建模与深度残差改进技术，实现深度、宽度、训练稳定性和推理效率的平衡。

### 二、Ouro 架构描述的修正

原文将 Ouro 描述为“Prelude：2 层 Transformer；Recurrent Block：4 层 Transformer × K 次循环；Coda：2 层 Transformer”，这是错误的。Ouro 没有这种 Prelude/Recurrent Block/Coda 划分。

Ouro 1.4B 模型使用 24 层、2.6B 模型使用 48 层，并执行 4 个 recurrent steps；其共享与循环方式应以论文和具体配置为准，不能概括成“4 层极浅块循环 4 次”。[^corr-ouro-paper][^corr-ouro-html]

---

## 引言：一个愿景

Sam Altman 在 2025 年 AI Ascent 访谈中描述了他心目中的“柏拉图理想”：[^sam-ascent]

> “一个非常小的推理模型，拥有万亿个 token 的上下文窗口。模型永远不会重新训练，权重永远不会定制。但那个东西可以在你的整个上下文中推理，并高效地做到这一点。”

他进一步强调：“不应把大模型当作数据库，而应把它当作推理引擎”。[^sam-engine]

这个愿景可以拆解为四个架构特征：

- **极小**：参数量远小于当前前沿模型（十亿级而非万亿级）
- **极宽**：每层具有较大的隐藏维度
- **极稠密**：不使用 MoE 路由，全部参数参与每次推理
- **线性序列建模**：以线性复杂度机制处理超长上下文

下文将分别讨论这些方向的理论依据、实验佐证、组合进展，以及仍待验证的关键问题。需要强调的是：这些证据来自不同任务、模型规模和训练设置，它们能支持研究假设，但尚不足以共同证明一种确定的“未来最优架构”。

---

## 第一章：重新理解“宽”与“深”

### 1.1 临界深度：标准 Transformer 中的条件性现象

Fahim 与 Karim 在 2026 年的论文《The Depth Delusion》中，训练了 30 个不同深度（2–80 层）和宽度（256–6144）的 Transformer 模型。[^depth-delusion] 论文报告的宽度 scaling exponent 为 0.34、深度 scaling exponent 为 0.12；在其计算预算和实验设定下，宽度随预算增长的最优速度约为深度的 2.8 倍。

论文还观察到“临界深度”现象：超过 \(D_{\text{crit}} \propto W^{0.44}\) 后，继续增加层数可能增加损失。在约 7B 的实验中，64 层模型（6.38B 参数）不如 32 层模型（6.86B 参数），损失高出 0.119 nats。

论文将其机制解释为“梯度饥饿”：梯度信号随层数衰减，当物理深度超过梯度持久长度 \(\tau(W)\) 时，早期层难以得到足够训练。

但这是一项针对特定标准 Transformer、训练配方和规模区间的经验规律，不应直接外推到采用 mHC、AttnRes 等新型连接结构的模型。Qwen3.5 的模型对照也说明，现实性能不能由层数或宽深比单变量解释。[^corr-qwen-27b][^corr-qwen-35b]

### 1.2 宽度可能提升表示解耦

Conklin 在 2025 年博士论文《Information Structure in Mappings》中，直接测量了模型表示空间中信息的解耦程度。[^information-structure] 其结果表明：

> 增加 hidden size（宽度）显著提升了 n-gram 信息的解耦程度，而增加层数几乎没有效果。

这提示宽度可能帮助模型在表示空间中分离不同的信息维度，对于需要局部修改、避免干扰其他属性的任务尤其有价值。但该结论同样受实验任务和指标定义约束，不能自动等价为通用推理能力更强。

### 1.3 深层冗余不等于深度无用

Gromov 等人在 ICLR 2025 论文《The Unreasonable Ineffectiveness of the Deeper Layers》中表明，Llama 2、Qwen 等模型的部分深层可以被剪除，并在少量微调后恢复相当一部分性能。[^deeper-layers]

这说明部分已训练网络存在层级冗余，但不能推出“深层参数普遍无效”。冗余可能来自训练目标、优化路径、残差结构或部署任务，也可能正是模型鲁棒性和可微调性的来源之一。

### 1.4 从二元对立转向联合设计

LongCat 2.0 和 GLM 系列展示了不同的宽深配置。[^longcat][^glm] 仅根据宽深比估算某个模型是否“超过临界深度”并不可靠，因为现代模型还受到注意力形式、残差拓扑、归一化、训练数据、参数激活方式和优化配方的共同影响。

因此，本章的稳健结论不是“宽优于深”，而是：

1. 在标准 Transformer 的若干实验中，宽度表现出较高的 scaling efficiency。
2. 宽度与深度提供不同类型的计算能力，不能相互完全替代。
3. mHC、AttnRes 等技术正在改变深层网络的有效优化边界。
4. 架构搜索应联合考虑深度、宽度、连接结构、序列机制和硬件效率。

---

## 第二章：循环替代部分物理深度——用时间换空间

### 2.1 核心结果：循环计算可以模拟更深的变换

Saunshi 等人在 ICLR 2025 论文《Reasoning with Latent Thoughts》中研究了 Looped Transformer。[^latent-thoughts] 论文的理论与实验结果表明，一个 \(k\) 层 Transformer 循环执行 \(L\) 次，可以在某些任务上接近 \(kL\) 层非循环模型，并显著优于仅执行一次的 \(k\) 层模型。

循环模型通过共享参数反复更新隐状态，可以隐式生成“潜在思维”（latent thoughts）。这为“较少参数 + 较多测试时计算”提供了理论基础，但“接近”并非对所有任务、规模和训练方式都成立。

### 2.2 Ouro：大块模型的循环执行

字节跳动 Seed 团队提出的 Ouro 探索了 Looped Language Model 的规模化。[^ouro] 与早期版本的本文描述不同，Ouro 并非由 2 层 Prelude、4 层 recurrent block 和 2 层 Coda 组成。

论文所述 1.4B 模型使用 24 层，2.6B 模型使用 48 层，并采用 4 个 recurrent steps。[^corr-ouro-html] 因此，Ouro 的关键证据是“较大层块的循环与参数共享能够提高测试时计算和参数利用率”，而不是“4 层极浅块循环 4 次”。

### 2.3 TRM：仅 2 层、7M 参数的递归推理

Samsung SAIL 的 TRM（Tiny Recursive Model）把递归推理推向了小模型极限。[^trm] 论文报告，一个约 7M 参数、2 层的网络在 ARC-AGI-1 等特定谜题任务上取得了有竞争力的结果。

这说明，在结构明确、可验证且适合迭代修正的问题上，递归计算能够以很少参数获得很强的任务性能。但把 ARC-AGI 分数直接解释为通用语言推理能力，或与通用大模型做不加条件的参数效率比较，都需要谨慎。

### 2.4 循环精炼的计算利用率

《Universal Reasoning Model》比较了增加物理层数与循环精炼等策略。[^urm] 文中报告，在其特定任务和约 32 倍 FLOPs 设置下：

| 策略 | pass@1 |
|---|---:|
| 堆层策略（vanilla 32 层） | 23.75 |
| 循环精炼 | **40.0** |

这一结果表明，测试时迭代可能比简单堆叠更多层更有效。但其优势依赖训练方式、停止策略、任务是否允许迭代纠错，以及循环状态能否保持稳定。

---

## 第三章：线性序列建模与超长上下文

### 3.1 Mamba / Mamba-2：线性复杂度序列建模

State Space Model（SSM）中的 Mamba 系列实现了相对于序列长度近似 \(O(n)\) 的序列建模。[^mamba] 相比标准全局注意力的 \(O(n^2)\)，这显著改善了长序列的计算扩展性。

但“线性复杂度”不等于“万亿 token 上下文已经可行”。超长上下文仍受状态容量、信息压缩、训练数据长度、显存与存储带宽、长期召回准确率、位置外推和端到端延迟制约。线性序列机制解决的是必要条件之一，而不是完整方案。

Mamba、线性注意力等模型也可以从统一视角理解为结构化的序列状态更新。[^mlla] Mamba-3 等后续工作继续改进状态空间模型的表达能力和工程实现。[^mamba3]

### 3.2 Mamba-2 与循环推理的混合

2026 年论文《Tiny Recursive Reasoning with Mamba-2 Attention Hybrid》组合了小型递归网络与 Mamba-2/注意力混合机制。[^trm-mamba]

| 模型 | 参数量 | ARC-AGI pass@2 |
|---|---:|---:|
| TRM（纯 Transformer 循环） | 6.86M | 43.88% |
| TRM + Mamba-2 Hybrid | 6.83M | **45.88%** |

论文还报告了更高采样次数下的增益。这构成“线性序列机制与循环推理可以兼容”的初步证据，但单个小规模谜题实验尚不能证明两者在通用语言模型上必然产生协同增益。

### 3.3 Gated DeltaNet：线性注意力的新方向

Gated DeltaNet 将门控机制与 delta rule 更新结合，是线性注意力路线的重要代表。[^gated-deltanet] 这类机制可能在状态保持、选择性更新和长序列效率之间取得更好平衡，也为“深 + 宽 + 线性序列建模”的联合架构提供了比纯 Mamba 更广的设计空间。

---

## 第四章：为什么考虑稠密模型，而不是 MoE

### 4.1 “推理引擎”假设下的稠密模型

MoE 的核心优势，是在较低的单 token 激活成本下扩展总参数容量。但如果模型主要被定位为“操作上下文的推理引擎”，而不是承载全部世界知识的数据库，那么稠密架构具有一些潜在优势：

- 所有参数在每次前向传播中参与计算；
- 避免路由和专家负载不均衡；
- 系统拓扑更简单；
- 在小参数规模下可能更易训练和部署。

不过，“知识在上下文中”不能完全消除参数化知识的价值。模型仍需在权重中编码语言、算法、归纳偏置和如何读取上下文的能力；而且百万乃至万亿 token 的上下文读取本身也有巨大成本。因此，稠密优于 MoE 是本文提出的设计假设，不是已经被证明的普遍结论。

### 4.2 稠密、浅层与模型编辑

HiEdit 和 CLaRE-ty 研究了持续模型编辑、知识冲突与涟漪效应。[^hiedit][^clarety] 这些工作提示，知识在网络中的分布方式和层间传播会影响编辑的局部性。

但从这些结果直接推出“浅层稠密模型更容易精确手术”仍然证据不足。模型编辑性还与训练目标、参数化方式、编辑算法和知识表示位置相关，需要在目标架构上进行专门实验。

---

## 第五章：证据整合——独立验证与组合进展

### 5.1 各模块的证据状态

| 模块或假设 | 代表工作 | 当前证据状态 |
|---|---|---|
| 标准 Transformer 中宽度的 scaling efficiency | Depth Delusion | 多架构实验支持，但外推范围有限 |
| 宽度与表示解耦 | Conklin Thesis | 有直接度量结果，任务范围有限 |
| 循环计算可替代部分物理深度 | Saunshi et al. | 理论与实验支持，非普遍等价 |
| 极小模型 + 递归 | TRM | 特定谜题任务上验证 |
| 线性复杂度序列建模 | Mamba 系列、Gated DeltaNet | 已有大规模研究与实现 |
| 大块语言模型 + 循环 | Ouro | 已验证规模化方向，但并非极浅块 |
| 循环 + 线性序列机制 | TRM + Mamba-2 | 小规模任务上有初步增益 |
| 极宽 + 极浅 + 循环 + 线性机制 + 稠密 | — | 尚缺乏公开的完整验证 |

### 5.2 三类机制的互补关系

```text
宽（Wide）
│
├─ 扩大单步表示与并行计算空间
├─ 可能提高信息维度间的解耦
│
▼
循环（Looped / Recurrent）
│
├─ 共享参数并增加测试时计算
├─ 在时间维度上迭代精炼状态
│
▼
线性序列建模（Linear Sequence Modeling）
│
├─ 将序列长度复杂度由二次降至近似线性
└─ 以有限状态压缩历史信息
```

三者关注的是不同资源维度：

- **宽**提供“思考空间”：提升单步表示容量；
- **循环**提供“思考时间”：通过重复计算迭代修正；
- **线性序列机制**提供“可扩展记忆路径”：降低处理长序列的渐近成本。

它们在功能上有互补性，但也存在竞争：

- 增加宽度会迅速提高参数量和单步 FLOPs；
- 增加循环次数会线性提高延迟；
- 线性状态压缩可能牺牲精确检索能力；
- 稠密激活会让全部参数成本落在每个 token 上。

所以真正的研究问题不是简单地把三者相加，而是寻找给定硬件、数据和任务下的 Pareto 最优组合。

### 5.3 当前研究空白

目前仍缺少一个公开且经过充分验证的语言模型，同时具备：

- 很大的 hidden size（例如 8192 或更高）；
- 很少的物理层数（例如少于 10 层）；
- 多步循环执行；
- 以线性注意力或状态空间机制替代大部分标准全局注意力；
- 纯稠密、无 MoE；
- 在通用语言建模和推理基准上与等算力强基线公平比较。

早期设想可以抽象为：

```text
┌────────────────────────────────────────────┐
│  Input projection / embedding              │
│                                            │
│  Wide recurrent core                       │
│  - hidden size: 8192–16384                 │
│  - a small number of physical layers       │
│  - K recurrent refinement steps            │
│  - linear attention / SSM + sparse recall  │
│  - improved residual topology              │
│                                            │
│  Output projection                         │
│                                            │
│  Dense parameters; adaptive test-time compute│
└────────────────────────────────────────────┘
```

这里不再沿用错误的 Ouro Prelude/Coda 描述。参数量也不能仅凭 hidden size 和层数粗略宣称为 2–4B，因为词表嵌入、FFN 膨胀率、门控分支、状态维度、参数共享方式都会显著改变总量。

---

## 第六章：当前挑战与开放问题

### 6.1 循环训练的稳定性

循环共享权重意味着同一变换反复作用于状态，除了普通深层网络的梯度问题，还会引入动力系统稳定性问题：状态可能收敛、振荡、爆炸，或退化为恒等映射。

ReZero、DeepNorm、残差缩放、mHC、AttnRes 等技术分别从残差初始化、归一化和连接拓扑上改善深层优化。[^rezero][^deepnet][^corr-mhc][^corr-attnres] 但它们在共享权重循环模型中的最优组合仍需系统验证。

### 6.2 训练策略与循环次数泛化

循环模型的关键训练问题包括：

- 训练时循环次数是否固定；
- 推理时能否使用超过训练次数的循环；
- 是否需要 step embedding 或循环条件化；
- 如何防止不同循环步学成重复计算；
- 如何学习自适应停止；
- 中间状态是否施加监督。

LoopUS 探索了将预训练 LLM 改造成循环潜在精炼模型的路径。[^loopus] 但“极宽 + 循环 + 线性序列机制”的从头训练配方仍未建立。量化感知训练可能有利于最终部署，却不是循环架构本身的必要条件。

### 6.3 精确召回与状态压缩

线性注意力和 SSM 通常把历史压缩进固定或受限状态。它们擅长流式处理，却可能弱于标准注意力的逐 token 内容寻址。

因此，面向超长上下文的现实架构可能不是“完全取消 softmax attention”，而是混合：

- 线性状态用于连续摘要；
- 局部注意力处理近邻细节；
- 稀疏或检索注意力访问远程原文；
- 外部索引承担精确存储；
- 循环核心负责多步查询与整合。

### 6.4 硬件效率

理论上的 \(O(n)\) 并不自动等价于实际吞吐更高。线性注意力和 SSM 需要高质量 fused kernel、良好的并行扫描、合适的状态布局，以及对带宽和缓存的精细优化。

另一方面，“极宽”会形成巨大的矩阵乘法和激活张量，“循环”会增加串行步骤。目标架构必须以 wall-clock latency、吞吐、显存、能耗和通信量衡量，而不能只比较渐近复杂度。

### 6.5 “万亿 token”仍是系统级问题

即使单 token 计算是线性的，顺序扫描一万亿 token 的时间也可能不可接受。真正的万亿 token 上下文需要：

- 分层记忆与压缩；
- 并行预处理和索引；
- 按需检索而非每次全量扫描；
- 可持久化的外部状态；
- 对信息遗忘和更新的明确机制。

因此，未来的“纯推理引擎”更可能是一个小型核心模型与层次化记忆系统的组合，而不是单一网络直接吞入一万亿 token。

---

## 第七章：结论

Sam Altman 描述的“小型推理模型 + 超长上下文”愿景，连接了几条真实而活跃的研究路线：

1. 标准 Transformer 的部分 scaling 实验表明，宽度具有独特价值，但“宽优于深”不是普遍定律；
2. Looped Transformer 和递归模型表明，可以用参数共享与测试时计算替代部分物理深度；
3. Mamba、Gated DeltaNet 等线性序列机制降低了长序列建模的渐近成本；
4. mHC、AttnRes 等连接技术正在扩展深层模型的可训练边界；
5. 稠密小模型可能适合作为推理核心，但不能因此忽视参数化知识和外部记忆系统。

宽、循环和线性序列机制的两两组合已经出现部分证据，但“极大宽度 + 极小物理深度 + 循环执行 + 线性序列建模 + 纯稠密”的完整方案尚未得到公开、严格和同算力的验证。

因此，它更适合作为一个**值得实验检验的架构假说**，而不是已被证明的未来答案。最关键的下一步，是构建控制变量清晰的模型族，在相同参数量、训练 FLOPs、推理 FLOPs、数据和硬件条件下，系统比较：

- 宽度与物理深度；
- 共享循环与非共享堆层；
- softmax、线性注意力、SSM 与混合记忆；
- 固定循环与自适应测试时计算；
- 稠密与稀疏激活。

只有这些实验才能回答：一个真正“小而强”的纯推理引擎，究竟应该有多宽、多深、循环多少次，以及如何管理它的长期记忆。

---

## 参考资料

[^corr-qwen-27b]: Qwen3.5-27B config：64 layers，hidden size 5120。[Hugging Face](https://huggingface.co/Qwen/Qwen3.5-27B/raw/main/config.json)

[^corr-qwen-35b]: Qwen3.5-35B-A3B config：40 layers，hidden size 2048。[Hugging Face](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/main/config.json)

[^corr-mhc]: DeepSeek-V4，mHC（Manifold-Constrained Hyper-Connections）。[arXiv:2606.19348](https://arxiv.org/abs/2606.19348)

[^corr-attnres]: Kimi K3，AttnRes（Attention Residuals）。[Kimi Blog](https://www.kimi.com/it-it/blog/kimi-k3)

[^corr-ouro-paper]: “Scaling Latent Reasoning via Looped Language Models” (Ouro)。[arXiv:2510.25741](https://arxiv.org/abs/2510.25741)

[^corr-ouro-html]: Ouro HTML 论文及模型配置：24/48 layers，4 recurrent steps。[arXiv HTML](https://arxiv.org/html/2510.25741v5)

[^sam-ascent]: Sam Altman，AI Ascent 2025 访谈。[北京智源社区](https://hub.baai.ac.cn/view/45644)

[^sam-engine]: Sam Altman，“不应把大模型当作数据库，而应把它当作推理引擎”。[人人都是产品经理](https://www.woshipm.com/share/6226917.html)

[^depth-delusion]: Fahim & Karim, “The Depth Delusion: Why Transformers Should Be Wider, Not Deeper”, 2026。[arXiv:2601.20994](https://arxiv.org/abs/2601.20994)

[^information-structure]: Conklin, “Information Structure in Mappings”, PhD Thesis, 2025。[arXiv:2505.23960](https://arxiv.org/abs/2505.23960)

[^deeper-layers]: Gromov et al., “The Unreasonable Ineffectiveness of the Deeper Layers”, ICLR 2025。[arXiv:2403.17887](https://arxiv.org/abs/2403.17887)

[^glm]: GLM-5.2 官方配置。[Hugging Face](https://huggingface.co/zai-org/GLM-5.2)

[^longcat]: LongCat-2.0 官方配置。[Hugging Face](https://huggingface.co/meituan-longcat/LongCat-2.0)

[^latent-thoughts]: Saunshi et al., “Reasoning with Latent Thoughts: On the Power of Looped Transformers”, ICLR 2025。[arXiv:2502.17416](https://arxiv.org/abs/2502.17416)

[^ouro]: 字节跳动 Seed 团队，“Scaling Latent Reasoning via Looped Language Models” (Ouro), 2025。[arXiv:2510.25741](https://arxiv.org/abs/2510.25741)

[^trm]: Samsung SAIL Montreal, “Less is More: Recursive Reasoning with Tiny Networks” (TRM), 2025。[arXiv:2510.04871](https://arxiv.org/abs/2510.04871)

[^urm]: “Universal Reasoning Model”, 2025。[arXiv:2512.14693](https://arxiv.org/abs/2512.14693)

[^mamba]: Gu & Dao, “Mamba: Linear-time Sequence Modeling with Selective State Spaces”, 2023。[arXiv:2312.00752](https://arxiv.org/abs/2312.00752)

[^mlla]: Mamba 与线性注意力统一框架 MLLA。[GitHub](https://github.com/LeapLabTHU/MLLA)

[^mamba3]: “Mamba-3”, ICLR 2026 Oral。[arXiv:2603.15569](https://arxiv.org/abs/2603.15569)

[^gated-deltanet]: “Gated Delta Networks: Improving Mamba2 with Delta Rule”, ICLR 2025。[arXiv:2412.06464](https://arxiv.org/abs/2412.06464)

[^trm-mamba]: “Tiny Recursive Reasoning with Mamba-2 Attention Hybrid”, ICLR 2026 Workshop。[arXiv:2602.12078](https://arxiv.org/abs/2602.12078)

[^hiedit]: Wang et al., “HiEdit: Lifelong Model Editing”, 2026。[arXiv:2604.11214](https://arxiv.org/abs/2604.11214)

[^clarety]: Baser et al., “CLaRE-ty Amid Chaos”, 2026。[arXiv:2603.19297](https://arxiv.org/abs/2603.19297)

[^rezero]: Bachlechner et al., “ReZero is All You Need”, UAI 2021。[arXiv:2003.04887](https://arxiv.org/abs/2003.04887)

[^deepnet]: Wang et al., “DeepNet: Scaling Transformers to 1,000 Layers”, 2022。[arXiv:2203.00555](https://arxiv.org/abs/2203.00555)

[^loopus]: Park et al., “LoopUS: Recasting Pretrained LLMs into Looped Latent Refinement Models”, 2026。[arXiv:2605.11011](https://arxiv.org/abs/2605.11011)
