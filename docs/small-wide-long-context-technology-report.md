# 小、宽、长上下文模型：论文技术地图与证据报告

> 版本：2026-07-25  
> 范围：34 篇转换稿，以及愿景文档
> `pure-reasoning-engine.md`。
> 原则：本报告整理候选技术、证据和边界，不预设最终采用 Transformer、
> RWKV、Mamba、循环块、外部记忆或任何特定组合。

## 0. 报告口径

本报告将“论文提出了什么”“论文报告了什么结果”和“这些结果能否外推到目标
模型”分开处理。

- 论文中的实验数字均视为作者报告，不等同于独立复现。
- 不把特定谜题、QA 或固定规模上的结果直接外推到通用语言模型。
- 不把参数量、训练 FLOPs、推理 FLOPs、显存和实际延迟混为同一效率指标。
- 不把循环深度、token 上下文长度、静态知识容量和运行时记忆容量混为同一
  “上下文”概念。
- 愿景文档中的 “wide recurrent core + linear attention / SSM + sparse
  recall” 是一个候选组合，不是本报告的默认答案。

当前论文集没有完整验证一个同时满足以下条件的模型：

- 极少参数；
- 很大的单步表示宽度；
- 很少物理层；
- 多步参数共享循环；
- 稠密激活；
- 线性或次二次序列复杂度；
- 超长上下文的可靠精确召回；
- 通用语言建模和推理能力；
- 相对强基线的端到端硬件效率。

## 1. 首要结论

### 1.1 目标至少包含四种不同容量

| 容量 | 含义 | 典型控制变量 |
|---|---|---|
| 参数知识容量 | 权重能存储多少静态模式和知识 | 参数量、FFN、embedding、条件化记忆 |
| 单步表示容量 | 每一步能并行表示多少特征和候选状态 | hidden width、head、residual streams |
| 计算深度 | 对当前状态可以进行多少次连续变换 | 物理层、循环次数、adaptive exit |
| 运行时记忆容量 | 能保存和访问多少历史输入 | KV、固定状态、稀疏检索、外部记忆 |

“小而宽”主要改变前两项，“循环”主要改变第三项，“长上下文机制”主要改变
第四项。任何单一机制都不会自动解决另外三项。

### 1.2 论文提供的是多个正交技术轴

1. hidden width 与物理 depth；
2. residual-state width 与跨层信息流；
3. 参数共享和循环有效深度；
4. token 轴上的状态压缩或保留型记忆；
5. latent reasoning 与动态测试时计算；
6. 初始化、残差和优化器稳定性；
7. tokenization、条件查表和静态知识容量；
8. kernel、访存、通信和服务调度。

“极小 + 极宽 + 长上下文”不是沿一个 scaling axis 移动，而是在这些轴之间寻找
Pareto 前沿。

## 2. 容量几何：宽度、深度与表示

### 2.1 标准 Transformer 中的宽深权衡

**The Depth Delusion** 在其标准 Transformer、训练配方和约 7B 以下实验中报告：

- 存在随宽度变化的临界深度；
- 超过临界深度后继续加层可能增加损失；
- 宽度的经验 scaling efficiency 高于深度；
- 可能机制是深网早层的梯度饥饿。

这为“宽度应作为独立变量”提供证据，但不能外推为“浅宽在任何残差拓扑、
循环结构和训练方法下都更优”。

**Information Structure in Mappings** 提供层熵、子空间熵等表示探针，用于判断
宽度是否增加信息解耦，而不是只比较 loss。它同时指出，公开模型常让深度、
hidden size 和 head dimension 一起变化，容易产生混杂。

**The Unreasonable Ineffectiveness of the Deeper Layers** 发现，已训练模型的部分
深层可在 QA 上删除而保持性能；但 next-token loss、数学推理和其他任务更敏感。
这说明深层存在任务相关冗余，不证明从头训练时可以直接删除这些深度。

### 2.2 这一技术族解决与不解决什么

解决：

- 有限参数如何分配给宽度和深度；
- 表示是否解耦；
- 是否存在无效物理深度。

不直接解决：

- 长上下文存储；
- 循环稳定性；
- 静态知识容量不足；
- 实际硬件吞吐。

## 3. 残差状态几何：不等同于 hidden width

### 3.1 mHC

Manifold-Constrained Hyper-Connections 将单条 residual stream 扩展为多条流，
再通过受约束的 mixing matrix 交换信息。Sinkhorn 投影使 residual mapping
接近双随机矩阵，目标是维持稳定的信息和梯度传播。

它增加的是“跨层持久状态宽度”，而不是普通 channel width。代价是更多状态、
映射生成、激活流量和融合 kernel 复杂度。

### 3.2 xHC：新增论文

[xHC: Expanded Hyper-Connections](papers_md/2607.14530v1.md) 将 residual
stream 数量从常见的 \(N=4\) 扩展至 \(N=16\)，针对 mHC 的两个瓶颈：

1. 所有流只接收同一个 layer output 的不同标量缩放，新增流逐渐冗余；
2. 生成 \(N\times N\) residual mixing 的输入相关投影成本约为
   \(O(N^3C)\)。

#### Temporal Feature Augmentation

xHC 从原始 layer output 构造四个写回分量：

- 原始输出；
- kernel size 为 4 的 causal depthwise convolution；
- kernel size 为 8 的 causal depthwise convolution；
- kernel size 为 12 的 causal depthwise convolution。

随后用 modified Gram–Schmidt 对四个分量去相关，让不同 residual streams 可以
写入不同的局部时间特征，而不是重复同一方向。

这里的卷积只提供 4/8/12 token 的局部信息，不能视为全局长上下文机制。

#### 稀疏写、稠密读

- \(N=16\) 条流中只更新 \(k=4\) 条 active streams；
- 其中 2 条固定激活，另外 2 条由 sigmoid Top-K router 选择；
- 每层仍 dense read 所有 \(N\) 条流，避免稀疏读写切断跨层信息；
- residual mixing 的主要生成成本从 \(O(N^3C)\) 变为 \(O(k^3C)\)。

“稀疏写 + 稠密读 + 固定持久流”是一个整体设计，不能只移植 Top-K 写入。

#### 作者报告的结果

- 18B MoE：平均下游分数从 mHC 的 44.8 提升到 48.8；
- 28B MoE：平均分从 50.5 提升到 53.6；
- 28B 训练 FLOPs 相对 vanilla 增加约 3%；
- 最大 scaling-law 点相对 mHC/vanilla 的 loss 约低 1.1%/2.4%；
- 匹配同等 loss 时，vanilla/mHC 分别需要约 1.50×/1.19× 计算；
- xHC-Flash 通过共享路由和 full-state 操作降低 residual-state I/O。

#### 证据边界

- 主要实验是 DeepSeekMoE-style 的 10B/18B/28B 模型，不是小型 dense 模型；
- context 配置为 8K，推理性能只报告 2K prefill；
- 不改变全局 attention 或 KV-cache 的上下文渐近复杂度；
- 多流状态仍增加内存带宽，实际收益依赖 Triton/fused kernel；
- 它扩展的是跨层 residual memory，不是 token 历史长度。

### 3.3 AttnRes 与 MoDA

**Attention Residuals** 用对历史层输出的 depth attention 代替固定 residual sum，
使当前层选择性读取浅层信息；Block AttnRes 用分块控制内存。

**Mixture-of-Depths Attention** 让每个 head 同时读取 sequence KV 和先前层的
depth KV，并融合到一次 softmax。它改善深度方向的信息稀释，但需要保存和访问
额外 depth state。

这两者处理的是“层历史”，不是“token 历史”。

## 4. 参数共享与循环有效深度

### 4.1 基础循环机制

**Universal Transformer**

- 对全序列反复执行同一个 self-attention 变换；
- 可以用 ACT 为不同 token 分配不同计算步数；
- 参数共享但每轮仍需全注意力。

**Looped Transformers Are Better at Learning Learning Algorithms**

- 共享 Transformer block 并反复执行；
- 每轮重新注入原始输入，避免遗忘问题；
- 训练循环上限和 truncated-loss window 决定训练稳定性和循环外推；
- 在合成 in-context learning 中表现出迭代算法归纳偏置。

**Reasoning with Latent Thoughts**

- 共享 \(k\) 层 block，循环 \(L\) 次形成 latent thoughts；
- 提供“有效深度不一定需要等量独立参数”的证据；
- 同 FLOPs 下，PPL 和记忆能力可能弱于非共享模型。

### 4.2 规模化循环语言模型

**Scaling up Test-Time Compute with Latent Reasoning**

- Prelude–recurrent core–Coda；
- 训练时从长尾分布采样循环次数；
- 仅对最后若干循环反传；
- 推理时增加循环次数，或根据输出 KL 收敛停止。

论文把 recurrent depth 扩到十亿参数和 0.5T 以上训练 token，但额外循环仍增加
串行延迟，truncated BPTT 也引入有偏梯度。

**Ouro / LoopLM**

- 在预训练阶段内建权重共享循环；
- 通过熵正则避免 adaptive exit 全部坍缩到最浅或最深循环；
- 报告较小循环模型在若干基准接近更大标准模型。

论文的机制分析更支持“循环增强知识操作”，而不是“循环增加知识存储”。

**Hyperloop**

- middle block 循环；
- 在 loop 层级加入多 residual streams；
- 用残差状态自由度补偿严格参数共享。

这提高参数效率，但也叠加了循环串行性和多流激活成本。

### 4.3 将已有模型改造成循环模型

**Relaxed Recursive Transformer**

- 绑定已有层权重；
- 为每个循环步加入独立低秩 LoRA；
- 使用截断 SVD/stepwise 初始化，使循环模型连续逼近原模型；
- 支持 depth-continuous batching 和 early exit。

**Retrofitted Recurrence**

- 从预训练模型抽取 prelude/recurrent/coda；
- 先 healing，再逐步提升平均循环数；
- 证明“从已有模型改造”可能比从零随机训练更省训练 FLOPs。

**LoopUS**

- 依据 hidden-state dynamics 划分 encoder/reasoning/decoder；
- 在 reasoning block 循环；
- 使用选择门限制 hidden-state drift。

这些是迁移和工程路径，不是最终架构必然需要的组成部分。

### 4.4 TRM：第一个参数与训练基线

[**Less is More: Recursive Reasoning with Tiny Networks**](papers/2510.04871v1.pdf)
将两个 latent state
\(y,z\) 交给同一个两层小网络反复更新。Sudoku 最优设置使用 MLP-t：

- hidden size 512，约 5.03M 稠密参数；
- \(T=3,n=6\)，每个 supervision step 的有效深度为 42；
- 前两个 outer cycles 不保留梯度，最后一个完整 cycle 反传；
- 最多 16 个 deep-supervision steps，训练 halt、测试固定跑满；
- stablemax、AdamW、batch 768、2K warmup、EMA 0.999；
- 1K 基础训练题、423K 测试题，论文报告 exact-grid accuracy 87.4%。

该结果适合作为首个实现正确性基线，但不是语言模型或长上下文证据。论文 v1 写
60K epochs、1×L40S 通常少于 36 小时；归档仓库 README 改为 50K epochs 和约
18–20 小时，optimizer 源码也已从论文 AdamW 漂移到 AdamATan2。因此本项目首版
明确采用 `paper_v1_adamw` 口径，不宣称与当前源码逐位相同。

ARC 的 44.6% 是经过约 1,000 个测试增强视图、逆变换和投票后的 two-tries 指标；
训练成本约 4×H100 三天。它不能与单次原始输入 forward accuracy 直接比较。

### 4.5 循环机制不自动解决的事情

- 不自动增加静态知识参数容量；
- 不自动提供长 token 历史；
- 不保证推理时使用超过训练循环数仍然有效；
- 不保证更多循环不会 overthink；
- 不保证共享非线性映射长期稳定；
- 不保证减少参数后实际延迟更低。

## 5. 长上下文与记忆机制

### 5.1 固定状态压缩

**RWKV-7 Goose**

- 使用矩阵快权重状态；
- 以广义 delta rule、输入相关衰减和替换更新状态；
- 每 token 推理时间和状态大小保持常数。

其基本交换是：无限历史被压入有限状态。它适合流式处理，但精确召回能力受
状态维度、训练长度和更新规则限制。

**Mamba-2 / GDN / KDA**

- 通过状态空间或线性 attention 递推状态；
- 可用并行 scan 训练、常量状态 decode；
- 状态更新可以和循环推理 block 组合。

Tiny Recursive Reasoning 的 Mamba-2 hybrid 只在小型双向谜题任务上提供直接
组合证据；纯因果 Mamba 在这类任务上存在方向性限制。

### 5.2 LT2：线性时间循环 Transformer

LT2 将 looped Transformer 中的全注意力替换或混合为：

- GDN/KDA 等线性 mixer；
- window/sparse attention；
- linear + sparse/full attention hybrid。

循环可以使低秩状态获得多次更新，也能随循环数扩展窗口注意力的有效感受野。
它面向的是长上下文 decode cliff，但不同 mixer 在精确召回、状态容量和稳定性
上的交换不同。

### 5.3 保留型工作记忆

**The Recurrent Transformer** 让每层沿 token 轴使用该层此前 token 输出生成
persistent KV，从而增加 temporal depth；IO-aware tiling 降低训练和 prefill
访存。它仍保存随上下文增长的 KV，因此不属于常量内存机制。

局部、稀疏或检索 attention 同样保留较强的内容寻址能力，但需要决定保存什么、
何时压缩以及如何更新索引。

### 5.4 条件化静态记忆

**Engram / Conditional Memory**

- 对局部 n-gram 做 deterministic hash lookup；
- 用 context-aware gate 融合静态 embedding 与动态 backbone；
- 大表可以放在 host memory 并进行预取。

它把事实和局部模式从计算 backbone 卸载，但不是对运行时历史的任意可寻址
episodic memory，也存在哈希碰撞和多义性问题。

### 5.5 KV cache 的结构化压缩
长上下文推理的另一条路线不是把历史压进固定状态，而是减少或重用 KV cache：

- **AsymKV** 观察到相邻 key 的局部相似性与 value 的异质性并不对称，因此将 key
  合并和 value 压缩分开处理；这是 KV cache 压缩的结构假设，不等同于 RWKV 的
  常量状态。
- **OmniKV** 利用同一次生成迭代中跨层重要 token 的相似性，避免直接按当前层的
  attention 分数丢弃 token，并面向 offloading 优化显存占用。

两篇论文都报告了作者实验中的长上下文收益，但其 kernel、offload 和硬件路径尚未
在本仓库的 RTM 推理实现中复现。它们适合作为“显式历史缓存”的对照轴，而不是直接
替代 recurrent state。

### 5.6 不确定性建模的旁支
Credal Transformer 用分布集合而非单个 attention 分布表示不确定性，试图把集合大小
作为可微的 epistemic uncertainty 信号。它与长上下文容量不是同一问题：前者关注
“模型是否知道自己不确定”，后者关注“历史能否被保存和召回”。目前仅将其作为架构
候选，不把论文报告的 hallucination 改善视为已验证结论。

### 5.7 输入表示与 token 数量

**Over-Tokenized Transformer** 使用更大的层级 n-gram 输入词表，减少有效序列
步数，并将局部短语编码到稀疏 embedding。

它是独立的输入容量轴，但大稀疏词表与“所有参数稠密参与”的愿景存在直接张力。

## 6. Latent reasoning 与动态测试时计算

**COCONUT**

- 将最后隐状态直接作为下一次输入 embedding；
- 通过 curriculum 从显式 CoT 逐渐转入连续 latent thought；
- 可能在隐空间同时保留多个候选推理路径。

**Loop, Think, & Generalize**

- recurrent-depth block 在一次模型调用中执行隐式组合推理；
- 在合成任务上展示比训练更深的组合外推；
- 同时观察到 overthinking：多余循环可能破坏已经正确的状态。

**ACT、KL exit、entropy-regularized exit、early exit**

这些方法决定不同样本获得多少测试时 FLOPs。它们解决“何时停止计算”，但不
解决历史记忆、静态知识存储或循环训练稳定性。

## 7. 训练可达性与稳定性

### 7.1 ReZero

\[
x_{l+1}=x_l+\alpha_lF_l(x_l), \qquad \alpha_l=0
\]

模型从恒等映射开始，残差支路逐渐打开。它改善初始信号传播，但初始时
\(F_l\) 的参数梯度会被零门抑制，也没有直接验证共享循环的长期动力学。

### 7.2 DeepNorm

DeepNorm 根据物理深度联合调整 residual scaling 与权重初始化，控制 Post-LN
深网的大更新和激活累积。它面向静态极深 Transformer，公式不能直接套用到同一
block 反复作用的循环动力系统。

### 7.3 Parcae

Parcae 将 looped residual stream 表示为：

\[
h_{t+1}=Ah_t+Be+R(h_t,e)
\]

并通过以下机制稳定循环：

- 对 \(A\) 使用具有负特征值的连续参数化和离散化；
- 约束离散状态转移的谱半径；
- 归一化输入注入 \(Be\)；
- 按序列而不是整 batch 采样循环深度；
- 将循环视为参数和数据之外的独立 scaling axis。

它直接约束整个循环状态转移，是结构级稳定技术。

## 8. 谱球面优化器专章

术语约定：论文把完整算法称为 SSO；为与本项目已接入的本地实现区分，本报告称
它为 **ExactSSO**。本项目后续不加限定的 **SSO** 默认指
**MuonSphere（即 \(\lambda=0\) 的低开销变体）**。

### 8.1 ExactSSO 不是普通 spectral normalization

[Controlled LLM Training on Spectral Sphere](papers_md/Controlled%20LLM%20Training%20on%20Spectral%20Sphere-with-annotations.md)
提出 Spectral Sphere Optimizer（论文称 SSO，本报告称 ExactSSO）。对每个隐藏层二维权重矩阵 \(W\)，它同时
要求：

\[
\|W\|_2=R,\qquad \|\Phi\|_2=1,\qquad
\Delta W=-\eta R\Phi
\]

其中 spectral-\(\mu\)P 半径为：

\[
R=c\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}
\]

目标是让权重和更新同时满足 width-aware 的谱尺度，使 RMS-to-RMS gain 与
宽度变化保持 \(O(1)\)。普通 spectral normalization 只重新缩放权重，Muon
只控制更新方向；二者都不是 ExactSSO 的完整几何约束。

### 8.2 一步 ExactSSO 更新

1. **初始化投影**

   \[
   W_0\leftarrow R\frac{W_0}{\|W_0\|_2}
   \]

2. **动量与数值归一化**

   \[
   \widetilde M_t=\beta M_t+(1-\beta)G_t,\qquad
   M_t=\widetilde M_t/\|\widetilde M_t\|_F
   \]

3. **计算谱球法向**

   用 power iteration 得到最大奇异值和向量
   \((\sigma_t,u_t,v_t)\)，构造：

   \[
   \Theta_t=u_tv_t^\top
   \]

4. **将权重 retract 回谱球**

   \[
   W_t\leftarrow W_tR/\sigma_t
   \]

   实现将 post-update retraction 移到下一次 update 前，以复用同一组奇异向量。

5. **求切空间最陡下降方向**

   \[
   \max_{\|\Phi\|_2=1,\langle\Theta,\Phi\rangle=0}
   \langle M,\Phi\rangle
   \]

   对给定拉格朗日乘子 \(\lambda\)：

   \[
   \Phi^*(\lambda)=\operatorname{msign}(M+\lambda\Theta)
   \]

   这里 `msign` 是矩阵极分解的 matrix sign，不是逐元素 sign。

6. **求根**

   \[
   h(\lambda)=
   \langle\Theta,\operatorname{msign}(M+\lambda\Theta)\rangle=0
   \]

   从 \(\lambda=0\) 开始向反方向倍增 bracket，再用 bisection 求根。

7. **更新**

   \[
   W_{t+1}=W_t-\eta R\Phi_t
   \]

ExactSSO 的新增部分是显式消除更新在主奇异方向上的一阶径向分量，同时用 retraction
修正长期二阶漂移。

### 8.3 与其他优化器的差异

| 方法 | 更新方向 | 权重约束 | 主要区别 |
|---|---|---|---|
| AdamW | 坐标/RMS 自适应 | weight decay 软约束 | 不保证 spectral-\(\mu\)P |
| Muon | \(\operatorname{msign}(G)\) | 无硬谱约束 | 只对齐 update |
| SSO / MuonSphere | Muon update | 每步谱球投影 | \(\lambda=0\)，不做 tangent root solve |
| ExactSSO | tangent-constrained msign | 动态 hard retraction | 同时约束 weight 与 update |

ExactSSO 也不替代 RMSNorm、QK-Norm 等激活层算子。论文实验仍保留 pre-RMSNorm 和
QK-Norm。

### 8.4 作者报告的实验

- 70M–1.8B width sweep：报告更稳定的学习率迁移和更低最优 loss；
- Dense 1.7B / 100B token：达到 AdamW 最终 val loss 所需 step 少约 19%；
- Dense 下游均分：ExactSSO 56.35，MuonSphere 56.19，Muon 55.26，AdamW 54.75；
- LAMBADA PPL 最好的是 MuonSphere，不是 ExactSSO；
- MoE 8B-A1B：报告最低 val loss 和最好的 MaxVio 路由平衡；
- 200-layer DeepNet stress test：报告更低 loss 和更少 loss spike。

这些实验支持“训练稳定性和 width/LR transfer”，不证明 ExactSSO 会自动提高任何
模型、任务和规模上的最终能力。

### 8.5 系统成本

主要瓶颈是每个矩阵、每一步都要进行 \(\lambda\) root search：

- 每次 \(h(\lambda)\) 计算都调用一次 matrix sign；
- bracketing 通常少于 2 步；
- bisection 平均 5–7 步；
- CPU 控制流导致 device-host 同步；
- spectral operation 要求完整矩阵，不能随意打散到 ZeRO flat buffer。

论文采用 atomic-module sharding、ping-pong load balancing、adaptive kernel、
多 CUDA stream、缓存 top singular vectors，以及 BF16 power iteration /
FP32 matrix sign。

B200、4M tokens/step 的作者报告：

- AdamW：6734.15 ms；
- Muon：6878.83 ms；
- MuonSphere：6949.85 ms；
- ExactSSO：7666.32 ms。

即使优化后，ExactSSO 每 step 仍比 Muon 慢约 11.45%，比 AdamW 慢约 13.8%。所以
“减少训练 step”必须与“增加单 step 成本”同时评估。

### 8.6 ExactSSO 解决与不解决什么

直接解决：

- 二维权重和更新的谱尺度控制；
- width-aware 的训练尺度；
- 部分深网和 MoE 训练稳定性；
- 权重沿谱球的切空间更新。

不直接解决：

- looped model 整体 transition 的谱半径；
- residual \(I+F\) 的长期收缩性；
- RoPE、attention softmax、KV cache；
- 长上下文精确召回；
- residual stream outlier；
- 静态知识容量或推理能力。

### 8.7 与 ReZero、DeepNorm、Parcae、mHC 的关系

| 方法 | 约束层次 | 与 ExactSSO 的关系 |
|---|---|---|
| ReZero | residual branch 初始门控 | 可能互补，但 \(\alpha=0\) 会改变早期梯度与有效分支尺度 |
| DeepNorm | 深度相关 residual/初始化缩放 | 可能互补，但 ExactSSO 的 \(R,c,\eta\) 需随新分支尺度重新推导 |
| Parcae | 整体循环状态转移 | ExactSSO 不能替代 Parcae 的结构性收缩约束 |
| mHC/xHC | residual-stream mixing 几何 | 约束对象不同，理论互补，但尚无联用实验 |

论文只把 mHC 式 fully manifold-constrained architecture 作为未来方向，不能写成
已经验证的组合。

### 8.8 理论限定

- \(\Theta=uv^\top\) 的光滑切空间依赖最大奇异值唯一；
- 对重复或近重复最大奇异值，论文未给出完整稳健 tie/subgradient 处理；
- 论文证明 \(h(\lambda)\) 单调且 root 存在于有限区间，但“严格唯一”表述偏强；
- hard retraction 只固定最大奇异值，不会归一化全部奇异值；
- hidden 2D weights 的实验设置取消 weight decay，但 1D 参数仍使用 weight decay。
- 正文把 hard retraction 描述为令 hidden 2D weight decay 冗余，附录却称投影
  “通常”仍可与 AdamW weight decay 同用；本报告以实际实验设置为准，不把二者
  的关系上升为普适结论。

## 9. 技术族“解决什么 / 不解决什么”

| 技术族 | 主要解决 | 不自动解决 |
|---|---|---|
| hidden width / depth scaling | 单步容量和物理深度分配 | 长上下文、循环稳定 |
| mHC/xHC/AttnRes/MoDA | 跨层状态容量和深层信息流 | token 历史、静态知识 |
| weight-sharing loop | 小参数下的有效计算深度 | 精确召回、低延迟 |
| fixed-state RWKV/SSM | 线性流式处理和常量 decode 状态 | 无损历史访问 |
| KV/sparse/retrieval memory | 运行时内容寻址 | 常量内存、静态知识压缩 |
| Engram/lookup | 静态模式和事实查找 | 任意运行时历史 |
| latent reasoning | 不生成文本的额外推理计算 | 事实记忆、稳定训练 |
| ReZero/DeepNorm | 深网初始化与残差稳定 | 循环整体收缩 |
| Parcae | 循环状态稳定和 loop scaling | 权重谱球、长上下文 |
| SSO / MuonSphere | 权重的每步谱球回缩 | 更新切空间、整体循环动力学和记忆 |
| ExactSSO | 权重与更新的谱几何 | 整体循环动力学和记忆 |
| kernel/system co-design | 将理论复杂度转成实际吞吐 | 模型能力本身 |

## 10. 关键冲突和未验证交互

### 10.1 参数效率与计算效率

共享循环减少 materialized parameters，却增加串行循环；低参数量不必然意味着
低 FLOPs、低延迟或低能耗。

### 10.2 状态压缩与精确召回

固定状态可以无限流式运行，但不能无损保存无限历史。保留 KV 或外部索引提高
精确访问能力，却引入增长型存储和检索系统。

### 10.3 更宽与更小

极宽 hidden、词表 embedding、FFN expansion、多 residual streams 和状态矩阵
都会快速增加参数或激活。必须明确“宽”增加在哪里。

### 10.4 更多循环与 overthinking

增加循环可能带来收益饱和、不可约 loss floor，甚至破坏已正确状态。停止准则
是模型设计的一部分，不是部署后的附加优化。

### 10.5 多种谱约束不能直接相加

SSO/MuonSphere 约束单个权重矩阵的每步回缩，ExactSSO 还约束更新切空间，
Parcae 约束循环状态转移，mHC/xHC 约束 residual mixing。
它们都使用“谱”或“流形”语言，但约束对象和稳定性结论不同。

### 10.6 本地 RWKV 状态证据的适用边界

2026-07-24 的本地 RWKV-7 探针提供了两条实验方法证据：第一，跨时刻或跨循环
比较 write/read 时必须用 matrix-free JVP/VJP 将扰动沿 suffix transport，并用
有限差分检查 chain rule；第二，RWKV state 的谱壳具有 layer/head 差异，guard
应只在 state 实际违规时作为安全投影。

这不构成长上下文、Parcae、SSO/MuonSphere 或 ExactSSO 的本地复现。历史
spectral guard 约束激活 state，不是权重优化器；历史 `J=I` 也只是 logit-lens 字典基线，
不是 `H_res=I` 的 IHC。完整结果与限制见
[`docs/history-experiment.md`](docs/history-experiment.md)。

### 10.7 渐近复杂度与真实硬件

\(O(n)\) 不等于实际快。极宽矩阵、循环串行性、状态/KV 带宽、kernel fusion、
prefill、decode 和跨设备通信必须分别测量。

## 11. 不预设路线的研究问题

在决定任何组合前，可以把问题写成以下可证伪假设：

1. 在等参数、等训练 FLOPs和等推理 FLOPs下，增加 hidden width、residual
   streams 或循环次数，哪一种最有效？
2. 循环收益来自算法性迭代，还是仅来自额外 FLOPs？
3. 小模型能力瓶颈是静态知识容量、单步表示容量，还是计算深度？
4. 固定状态模型在多大 state size 下开始接近保留 KV 的精确召回？
5. sparse recall 或外部检索需要访问多少原始 token，才能补足状态压缩？
6. ExactSSO 的 step reduction 能否抵消其每 step 约 11%–14% 的额外成本？
   本地 SSO/MuonSphere 相对原生 Muon 的回缩成本和 step reduction 应独立记账。
7. xHC 的 \(N=16,k=4\) 在小型 dense、宽浅或循环模型中是否仍然有效？
8. SSO/MuonSphere、Parcae 和 xHC/mHC 的不同约束能否联合稳定，而不压低表达能力？
   ExactSSO 应在完成独立实现后作为额外条件比较，不与 SSO 合并记账。
9. adaptive exit 能否可靠识别“继续思考有益”与“开始 overthink”？
10. 所谓长上下文提升来自真实远程信息利用，还是局部模式、压缩摘要或 benchmark
    捷径？

建议所有实验至少同时报告：

- 参数量、active parameters；
- 训练 token、训练 FLOPs、wall-clock；
- prefill/decode latency、吞吐、峰值显存；
- 静态知识、语言建模、推理、精确 recall；
- 训练长度内和长度外表现；
- 每循环状态范数、谱半径、梯度衰减；
- 每 layer/head 的 state singular value、谱违规率和 raw state drift；
- transport-correct write/read derivative、matched-norm random control 和
  chain-rule 误差；
- 不同循环次数下的收益、饱和和退化；
- 同参数、同训练 FLOPs、同推理 FLOPs 三组独立基线。

## 附录 A：33 篇论文覆盖表

| 论文 | 主技术 | 在本报告中的位置 |
|---|---|---|
| Universal Transformer | 共享循环、ACT | 循环有效深度 |
| ReZero is All You Need | 零初始化 residual gate | 训练稳定 |
| DeepNet | DeepNorm、极深训练 | 训练稳定 |
| Scaling Test-Time Compute with Latent Reasoning | 随机循环深度、TBPTT | 循环与 test-time compute |
| Deeper Layers Ineffectiveness | 层剪枝、深层冗余 | 宽深诊断 |
| Recursive Transformers | layer tying、LoRA、depth batching | 循环化迁移 |
| COCONUT | continuous latent thought | latent reasoning |
| Over-Tokenized Transformer | 大 n-gram 输入词表 | 输入表示 |
| Reasoning with Latent Thoughts | looped latent computation | 循环推理 |
| RWKV-7 Goose | generalized delta-rule state | 长上下文固定状态 |
| Information Structure in Mappings | 表示熵与解耦探针 | 宽深诊断 |
| Ouro / LoopLM | 原生循环预训练、adaptive exit | 循环与 test-time compute |
| Retrofitted Recurrence | 预训练模型循环化 curriculum | 循环化迁移 |
| Universal Reasoning Model | 递归推理、截断反传 | latent reasoning |
| mHC | 流形约束多 residual streams | 残差状态几何 |
| Engram / Conditional Memory | n-gram hash lookup | 静态条件记忆 |
| The Depth Delusion | 临界深度、梯度饥饿 | 宽深诊断 |
| Mamba-2 Attention TRM Hybrid | SSM 与递归推理混合 | 长上下文/小任务证据 |
| Attention Residuals | depth attention | 残差状态几何 |
| MoDA | sequence/depth KV joint attention | 残差状态几何 |
| CLARE-ty | 编辑 ripple 与表示纠缠 | 生命周期边界 |
| Loop, Think, & Generalize | recurrent-depth 泛化 | 循环推理 |
| HiEdit | lifelong hierarchical model editing | 生命周期边界 |
| Parcae | 循环动力系统谱约束 | 循环稳定 |
| Recurrent Transformer | token 递归 KV、IO tiling | 保留型长记忆 |
| Hyperloop Transformer | loop + hyper-connections | 循环/残差几何 |
| LoopUS | 预训练模型 latent refinement | 循环化迁移 |
| LT2 | linear-time looped mixer | 长上下文/系统 |
| xHC | 大 \(N\) residual expansion | 残差状态几何 |
| Looped Transformers Learn Algorithms | input injection、迭代归纳偏置 | 循环基础 |
| Controlled Training on Spectral Sphere | ExactSSO、spectral-\(\mu\)P | 优化器专章 |
| Less is More: Recursive Reasoning with Tiny Networks | TRM、MLP-t、deep supervision | 首个训练基线 |
| Lngram | latent n-gram conditional memory | 静态条件记忆 |

## 附录 B：弱相关但重要的边界论文

**HiEdit** 和 **CLARE-ty** 研究模型持续编辑和编辑 ripple。它们不是目标架构的
直接组成部分，但揭示“模型权重永远不定制”假设的代价：如果知识发生变化，
系统需要在外部记忆、上下文更新或权重编辑之间做出明确选择。

## 附录 C：主要来源

- [愿景与原始技术论证](pure-reasoning-engine.md)
- [旧版逐论文摘要](papers_summary.md)
- [xHC](papers_md/2607.14530v1.md)
- [Spectral Sphere Optimization](papers_md/Controlled%20LLM%20Training%20on%20Spectral%20Sphere-with-annotations.md)
- [Parcae](papers_md/2604.12946v1.md)
- [mHC](papers_md/2512.24880v2.md)
- [LT2](papers_md/2605.20670v2.md)
- [RWKV-7](papers_md/2503.14456v2.md)
- [Engram](papers_md/2601.07372v2.md)
- [Recurrent Transformer](papers_md/2604.21215v1.md)
