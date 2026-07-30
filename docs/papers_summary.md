# Papers Summary: Deep Learning Architecture & Reasoning

> 38 papers on Transformer architectures, recurrent depth, latent reasoning, training dynamics, and model efficiency.
> Full text for each paper: `papers_md/<filename>.md`

---

## Table of Contents

1. [Recurrent & Looped Architectures](#1-recurrent--looped-architectures) (14 papers)
2. [Depth Scaling & Training Stability](#2-depth-scaling--training-stability) (8 papers)
3. [Latent Reasoning & Test-Time Compute](#3-latent-reasoning--test-time-compute) (5 papers)
4. [Architecture Innovations](#4-architecture-innovations) (8 papers)
5. [Memory, Sparsity & Tokenization](#5-memory-sparsity--tokenization) (4 papers)
6. [Model Editing & Interpretability](#6-model-editing--interpretability) (3 papers)
7. [Scaling Laws & Information Theory](#7-scaling-laws--information-theory) (3 papers)

---

## 1. Recurrent & Looped Architectures

### Universal Transformers
- **File:** `1807.03819v3.md` · ICLR 2019
- **Authors:** Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser (UvA / DeepMind / Google Brain)
- **Key Contribution:** The foundational work. Proposes Universal Transformer — parallel-in-time self-attentive recurrent sequence model combining Transformer parallelizability with RNN recurrent inductive bias. Adds dynamic per-position halting (ACT). Proves Turing-completeness.
- **Results:** SotA on LAMBADA; +0.9 BLEU on WMT14 En-De. Outperforms Transformers on length-generalization tasks.

### Relaxed Recursive Transformers
- **File:** `2410.20672v3.md`
- **Authors:** Sangmin Bae, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Seungyeon Kim, Tal Schuster (KAIST / Google DeepMind)
- **Key Contribution:** Converts pretrained Transformers into Recursive Transformers (one block looped) with layer-wise LoRA for "relaxed" tying. Proposes Continuous Depth-wise Batching for inference.
- **Results:** Recursive Gemma 1B > TinyLlama 1.1B and Pythia 1B; recovers most of Gemma 2B performance. 2-3× inference throughput potential.

### Looped Transformers are Better at Learning Learning Algorithms
- **File:** `7006_Looped_Transformers_are_B.md`
- **Authors:** Liu Yang, Kangwook Lee, Robert D. Nowak, Dimitris Papailiopoulos (UW–Madison)
- **Key Contribution:** Trains looped transformers from scratch to emulate iterative learning algorithms (gradient descent) for in-context learning: linear regression, sparse linear functions, decision trees, 2-layer NNs.
- **Results:** Uses <10% parameter count of 12-layer transformer while matching performance. Input injection + training loop iterations critical for stable fixed-point solutions.

### Reasoning with Latent Thoughts: On the Power of Looped Transformers
- **File:** `2502.17416v1.md` · ICLR 2025
- **Authors:** Nikunj Saunshi, Nishanth Dikkala, Zhiyuan Li, Sanjiv Kumar, Sashank J. Reddi (Google Research / TTI Chicago)
- **Key Contribution:** Shows reasoning problems need depth, not necessarily parameters. A k-layer transformer looped L times ≈ kL-layer non-looped model on reasoning. Proves looped models generate latent thoughts, can simulate CoT.
- **Results:** Looped models exhibit inductive bias toward reasoning despite worse perplexity. Accuracy scales logarithmically with effective depth. Looping-inspired regularization improves reasoning.

### Scaling Latent Reasoning via Looped Language Models (Ouro)
- **File:** `2510.25741v5.md`
- **Authors:** Rui-Jie Zhu et al. (ByteDance Seed / UC Santa Cruz / Princeton / Mila / CMU)
- **Key Contribution:** Ouro — pre-trained Looped Language Models (LoopLM) with reasoning built into pre-training: iterative latent-space computation + entropy-regularized depth allocation. 7.7T tokens.
- **Results:** Ouro 1.4B/2.6B match 4B–12B SotA LLMs. Gains from superior knowledge manipulation, not capacity. Reasoning traces more aligned with outputs than CoT.

### Teaching Pretrained LMs to Think Deeper with Retrofitted Recurrence
- **File:** `2511.07384v1.md`
- **Authors:** Sean McLeish, Ang Li, John Kirchenbauer et al. (UMD / NYU / LLNL / UNC / Columbia)
- **Key Contribution:** Converts existing pretrained non-recurrent LMs into depth-recurrent models via curriculum of recurrences. Takes early layers as "prelude," middle as "recurrent block," late as "coda."
- **Results:** Converting TinyLlama, OLMo, Llama yields better math performance (GSM8K, MATH) at given compute vs. continued training of original.

### Universal Reasoning Model (URM)
- **File:** `2512.14693v3.md`
- **Authors:** Zitian Gao, Lynx Chen et al. (UbiquantAI)
- **Key Contribution:** Systematically analyzes UT variants on ARC-AGI. Gains from recurrent inductive bias + nonlinear components, not elaborate designs. Adds short convolution + truncated backprop.
- **Results:** SotA 53.8% pass@1 on ARC-AGI 1, 16.0% on ARC-AGI 2, 77.6% on Sudoku (single small models, no test-time scaling).

### Loop, Think, & Generalize
- **File:** `2604.07822v1.md`
- **Authors:** Harsh Kohli et al. (Ohio State University)
- **Key Contribution:** Studies implicit (single-forward-pass) reasoning in recurrent-depth transformers. Identifies three-stage grokking process for compositional generalization.
- **Results:** Achieves systematic generalization + depth extrapolation (train 5-hop → eval 10-hop). Inference-time recurrence unlocks deeper reasoning. Overthinking identified as key limitation.

### Parcae: Scaling Laws For Stable Looped Language Models
- **File:** `2604.12946v1.md`
- **Authors:** Hayden Prairie, Zachary Novack, Taylor Berg-Kirkpatrick, Daniel Y. Fu (UCSD / Together AI)
- **Key Contribution:** Analyzes looped transformer instability via nonlinear LTI dynamical systems. Proposes Parcae with spectral-norm-constrained discretization. Derives power-law scaling for looping.
- **Results:** 6.3% perplexity reduction on validation. At 1.3B, achieves 87.5% relative quality of a Transformer twice its size. Looping is orthogonal compute axis.

### The Recurrent Transformer
- **File:** `2604.21215v1.md`
- **Authors:** Costin-Andrei Oncescu et al. (Harvard)
- **Key Contribution:** Each layer computes KV pairs from its own outputs (layerwise recurrent memory) vs. previous layer. IO-aware tiling reduces HBM traffic from Θ(N²) to Θ(N log N).
- **Results:** Better cross-entropy than deeper Transformer baselines at fixed width. 30% KV-cache reduction on 300M C4 pretraining.

### Hyperloop Transformers
- **File:** `2604.21254v3.md`
- **Authors:** Abbas Zeitoun, Lucas Torroba-Hennigen, Yoon Kim (MIT)
- **Key Contribution:** Combines looped Transformers with hyper-connections (matrix-valued residual streams) at loop level only, using middle-cycle looping. ~50% fewer parameters than depth-matched baselines.
- **Results:** Outperforms vanilla, looped, and mHC Transformers at 240M/1B/2B scales. Performance persists through INT4 GPTQ quantization.

### LoopUS: Recasting Pretrained LLMs into Looped Latent Refinement Models
- **File:** `2605.11011v1.md`
- **Authors:** Yongjae Lee et al. (Pusan Nat'l Univ. / Changwon Nat'l Univ.)
- **Key Contribution:** Post-training framework converting standard pretrained LLM into looped architecture. Decomposes into encoder/reasoning/decoder blocks guided by hidden-state dynamics. Mamba-inspired selective gate, random deep supervision, confidence head for early exit.
- **Results:** +3.0% zero-shot accuracy. WikiText/LAMBATA perplexity reduced by 17.4%/21.3%.

### LT2: Linear-Time Looped Transformers
- **File:** `2605.20670v2.md`
- **Authors:** Chunyuan Deng et al. (Rice / Apple / UCSC / CMU)
- **Key Contribution:** Replaces quadratic attention in looped transformers with subquadratic token mixers. Looping synergizes: iterative memory refinement (linear attn) + receptive-field expansion (sparse attn).
- **Results:** Hybrid LT2 (Full+GDN) surpasses standard looped transformers by +2.1 zero-shot points, ~5× faster decode. Converted 1.4B matches industry 4B models.

### Less is More: Recursive Reasoning with Tiny Networks
- **File:** `2510.04871v1.md`
- **Authors:** Alexia Jolicoeur-Martineau
- **Key Contribution:** Proposes HRM, two tiny networks recursing at different frequencies to separate slow planning from fast computation.
- **Results:** Reports strong Sudoku, Maze, and ARC-AGI results with a 27M-parameter model trained on roughly 1,000 examples.

---

## 2. Depth Scaling & Training Stability

### Wide Residual Networks
- **File:** `1605.07146v4.md`
- **Authors:** Sergey Zagoruyko, Nikos Komodakis
- **Key Contribution:** Shows that widening residual blocks while reducing depth can outperform extremely deep thin ResNets, with dropout placed inside residual blocks.
- **Results:** Wide 16–40-layer networks match or exceed 1,000-layer thin networks with much faster training and strong CIFAR, SVHN, COCO, and ImageNet results.

### Tapered Language Models
- **File:** `2606.23670v1.md`
- **Authors:** Reza Bayat, Ali Behrouz, Aaron Courville
- **Key Contribution:** Smoothly allocates more MLP capacity to early layers and less to later layers under fixed parameter and FLOP budgets.
- **Results:** Cosine tapering improves perplexity and downstream commonsense accuracy across 440M–1.3B models and four token-mixing families.

### ReZero is All You Need
- **File:** `2003.04887v2.md`
- **Authors:** Thomas Bachlechner et al. (UCSD)
- **Key Contribution:** Simplest architecture change: gate each residual connection with a single zero-initialized parameter (α=0). Satisfies dynamical isometry at initialization.
- **Results:** 120-layer Transformers, thousands of FC layers on CIFAR-10. 56% faster convergence on enwiki8 for 12-layer Transformers.

### DeepNet: Scaling Transformers to 1,000 Layers
- **File:** `2203.00555v1.md`
- **Authors:** Hongyu Wang et al. (Microsoft Research)
- **Key Contribution:** DEEPNORM — new normalization with theoretically derived initialization. Combines Post-LN performance with Pre-LN stability.
- **Results:** 1,000-layer Transformers (2,500 sublayers). 200-layer 3.2B > 48-layer 12B SotA by 5 BLEU on 7,482 translation directions.

### The Unreasonable Ineffectiveness of the Deeper Layers
- **File:** `2403.17887v2.md` · ICLR 2025
- **Authors:** Andrey Gromov, Kushal Tirumala, Hassan Shapourian, Paolo Glorioso, Daniel A. Roberts (Meta FAIR / MIT / Sequoia Capital)
- **Key Contribution:** Layer pruning via similarity-informed block removal. Up to half of Llama-2-70B layers removed with minimal QA degradation after QLoRA healing.
- **Results:** Shallow layers store knowledge; deeper layers matter for reasoning (GSM8k, HellaSwag harmed by any pruning). Smooth next-token prediction degradation.

### The Depth Delusion: Why Transformers Should Be Wider, Not Deeper
- **File:** `2601.20994v1.md`
- **Authors:** Md Muhtasim Munif Fahim, Md Rezaul Karim (University of Rajshahi)
- **Key Contribution:** Architecture-conditioned scaling laws: depth scales D* ∝ C^0.12, width W* ∝ C^0.34 (width grows 2.8× faster). Discovers "critical depth" D_crit ∝ W^0.44 beyond which adding layers increases loss.
- **Results:** R² = 0.922 across 30 architectures (17M–7B). At 7B, 64-layer model underperforms 32-layer by 0.12 nats.

### mHC: Manifold-Constrained Hyper-Connections
- **File:** `2512.24880v2.md`
- **Authors:** Zhenda Xie et al. (DeepSeek-AI)
- **Key Contribution:** Projects HC residual connection space onto Birkhoff polytope via Sinkhorn-Knopp to restore identity mapping. Infrastructure optimizations (kernel fusion, DualPipe overlap).
- **Results:** Improved stability and scalability at scale with only 6.7% overhead at n=4 expansion.

### Controlled LLM Training on Spectral Sphere
- **File:** `Controlled LLM Training on Spectral Sphere-with-annotations.md`
- **Authors:** Tian Xie et al. (Microsoft Research Asia / Renmin / Wuhan)
- **Key Contribution:** Spectral Sphere Optimizer（论文称 SSO；本项目记为 ExactSSO）enforces strict module-wise spectral constraints on weights and updates. µP-aligned. Lagrange-multiplier search + retraction.
- **Results:** Consistently outperforms AdamW and Muon on Dense 1.7B, MoE 8B-A1B, 200-layer DeepNet. Suppressed outliers, bounded activations, better MoE router load balancing.

---

## 3. Latent Reasoning & Test-Time Compute

### Scaling up Test-Time Compute with Latent Reasoning
- **File:** `22809_Scaling_up_Test_Time_Com.md`
- **Authors:** Jonas Geiping, Sean McLeish et al.
- **Key Contribution:** 3.5B latent depth-recurrent LM (800B tokens). Iterates recurrent block at test-time — no specialized training data, small context windows. Zero-shot adaptive compute, KV-cache sharing, speculative decoding.
- **Results:** Significant improvements on math/coding with more recurrence.

### COCONUT: Chain of Continuous Thought
- **File:** `2412.06769v3.md`
- **Authors:** Shibo Hao, Sainbayar Sukhbaatar, DiJia Su, Xian Li, Zhiting Hu, Jason Weston, Yuandong Tian (Meta FAIR / UCSD)
- **Key Contribution:** Feeds last hidden state back as next input embedding — reasoning in latent space instead of language tokens. Emergent breadth-first search: encodes multiple alternative next steps simultaneously.
- **Results:** Outperforms CoT on logical reasoning (ProsQA) requiring planning/search, with fewer tokens.

### Reasoning with Latent Thoughts (Looped Transformers)
- *Covered in Section 1 — see above.*

### Ouro (LoopLM)
- *Covered in Section 1 — see above.*

---

## 4. Architecture Innovations

### Over-Tokenized Transformer
- **File:** `2501.16975v1.md`
- **Authors:** Hongzhi Huang et al. (ByteDance Seed)
- **Key Contribution:** Decouples input/output vocabularies. Scales input vocab with multi-gram tokens. Log-linear relationship between input vocab size and training loss.
- **Results:** 400M OE-12.8M matches 1B baseline. Minimal training overhead (<5%) via efficient engineering.

### RWKV-7 "Goose"
- **File:** `2503.14456v2.md`
- **Authors:** RWKV Team / EleutherAI
- **Key Contribution:** Linear-complexity RNN with generalized delta rule (vector-valued gating, in-context learning rates, relaxed value replacement). Proves recognition of all regular languages (beyond TC⁰).
- **Results:** 2.9B achieves new 3B SotA on multilingual. Fully Apache 2.0 open source. 3.1T-token multilingual corpus.

### Tiny Recursive Reasoning with Mamba-2 Attention Hybrid
- **File:** `2602.12078v2.md`
- **Authors:** Wenlong Wang, Fergal Reid (Intercom)
- **Key Contribution:** Replaces Transformer blocks in TRM with Mamba-2 hybrid operators at parameter parity (~6.8M). Validates SSM operators for recursive reasoning.
- **Results:** +2.0% pass@2 on ARC-AGI-1 (45.88% vs 43.88%). +4.75% at pass@100. Maintains pass@1 parity.

### Attention Residuals
- **File:** `2603.15031v1.md`
- **Authors:** Kimi Team (MoonshotAI)
- **Key Contribution:** AttnRes — replaces fixed residual accumulation with learned softmax attention over depth. Standard residuals = depth-wise linear attention; AttnRes = depth-wise softmax attention.
- **Results:** 48B-total / 3B-activated Kimi Linear on 1.4T tokens. All downstream tasks improved with <2% inference overhead.

### Mixture-of-Depths Attention (MoDA)
- **File:** `2603.15619v1.md`
- **Authors:** Lianghui Zhu et al. (HUST / ByteDance Seed)
- **Key Contribution:** Attention heads attend to both sequence KV and depth KV from preceding layers via unified softmax. Hardware-efficient: 97.3% of FlashAttention-2 at 64K length.
- **Results:** +0.2 avg perplexity, +2.11% downstream at 1.5B with only 3.7% FLOPs overhead.

### The Recurrent Transformer
- *Covered in Section 1 — see above.*

### Hyperloop Transformers
- *Covered in Section 1 — see above.*

### LT2: Linear-Time Looped Transformers
- *Covered in Section 1 — see above.*

### Value Residual Learning
- **File:** `2410.17897v5.md`
- **Authors:** Zhanchao Zhou et al.
- **Key Contribution:** ResFormer adds value residual connections so deeper layers retain early token-level value information; SVFormer shares the first layer's value embedding to reduce KV cache.
- **Results:** ResFormer reaches equivalent validation loss with 16.11% fewer parameters and 20.3% less training data; SVFormer nearly halves KV-cache size with a small quality cost.

---

## 5. Memory, Sparsity & Tokenization

### Conditional Memory via Scalable Lookup (Engram)
- **File:** `2601.07372v2.md`
- **Authors:** Xin Cheng et al. (Peking University / DeepSeek-AI)
- **Key Contribution:** Engram — conditional memory module modernizing N-gram embeddings for O(1) lookup, complementary sparsity axis to MoE. U-shaped scaling law for MoE vs. memory allocation.
- **Results:** 27B Engram > iso-parameter/iso-FLOPs MoE. MMLU +3.4, BBH +5.0, code/math improvements. Relieves early layers from static reconstruction.

### Lngram: N-gram Conditional Memory in Latent Space
- **File:** `2605.24869v1.md`
- **Authors:** Yunao Zheng, Guoyang Xia, Xiaojie Wang, Lei Ren
- **Key Contribution:** Learns discrete symbols from hidden states for N-gram lookup, removing dependence on tokenizer IDs while separating static retrieval from contextual reasoning.
- **Results:** Reports gains over token-based conditional memory under comparable settings with end-to-end differentiable training.

### Over-Tokenized Transformer
- *Covered in Section 4 — see above.*
### AsymKV: Homogeneous Keys, Heterogeneous Values
- **File:** `2506.05410v1.md`
- **Key Contribution:** Training-free KV-cache compression that merges locally homogeneous keys while preserving heterogeneous values through a lossless value representation.
- **Evidence boundary:** The reported LongBench and memory results are author experiments; transfer to RTM-style recurrent state is not established.
### OmniKV: Dynamic Context Selection
- **File:** `ICLR-2025-omnikv-dynamic-context-selection-for-efficient-long-context-llms-Paper-Conference.md`
- **Key Contribution:** Training-free, token-dropping-free KV-cache management that exploits cross-layer similarity of important tokens and supports offloading.
- **Evidence boundary:** The reported speedup and context-length extension depend on the paper's inference stack and hardware setup.
### Credal Transformer
- **File:** `2510.12137v1.md`
- **Key Contribution:** Replaces point-valued attention with a credal set to represent epistemic uncertainty and target hallucination mitigation.
- **Evidence boundary:** This is an architectural proposal; its uncertainty and hallucination claims require independent reproduction.

---

## 6. Model Editing & Interpretability

### CLARE: Quantifying Representational Entanglement
- **File:** `2603.19297v2.md`
- **Authors:** Manit Baser et al. (NUS / A*STAR I²R)
- **Key Contribution:** CLARE uses forward activations from a single intermediate layer to quantify representational entanglement between facts, predicting ripple effects of model edits.
- **Results:** 62.2% improvement in Spearman correlation over GradSim. 2.74× faster, 2.85× lower GPU memory. Curated 11,427 facts across 3 datasets.

### HiEdit: Lifelong Model Editing with Hierarchical RL
- **File:** `2604.11214v1.md`
- **Authors:** Yangfan Wang et al. (HIT / Midea)
- **Key Contribution:** Hierarchical RL framework decoupling layer selection (where) from parameter updating (how). Intrinsic reward for sparse layer selection.
- **Results:** +8.48% avg improvement over RLEdit. Perturbs only half the layers per edit. Reduces catastrophic forgetting across 20,000 sequential edits.

---

## 7. Scaling Laws & Information Theory

### Information Structure in Mappings (PhD Thesis)
- **File:** `2505.23960v1.md`
- **Authors:** Henry Conklin (University of Cambridge)
- **Key Contribution:** Information-theoretic quantification of mapping structures. Analyzes multi-agent RL, seq2seq, meta-learning, and LLMs (1M–12B params). Novel vector-space entropy estimation.
- **Results:** Systematic framework for understanding how representation structure emerges, drives generalization, and is conditioned by design decisions.

### The Depth Delusion
- *Covered in Section 2 — see above.*

### Parcae: Scaling Laws for Looped LMs
- *Covered in Section 1 — see above.*

---

## Cross-Cutting Trends

| Trend | Papers | Key Insight |
|-------|--------|-------------|
| **Looped/Recurrent Architectures** | 13 papers | The dominant theme — from UT (2019) to LT2 (2025), trading parameters for recurrent depth |
| **Latent > Token-Based Reasoning** | COCONUT, Ouro, Latent Thoughts, LoopUS | Continuous latent space is more efficient and general than chain-of-thought |
| **Training Stability** | ReZero, DeepNet, mHC, Parcae, Spectral Sphere | Fundamental challenge of deep networks still being actively solved |
| **Width > Depth** | Depth Delusion, Deeper Layers | Surprising finding that width may be more important than depth beyond a critical point |
| **Open Source** | RWKV-7, Ouro, URM, LT2 | Strong open-source momentum in architecture research |
| **ARC-AGI as Benchmark** | URM, Mamba-2 Hybrid, Loop Think Generalize | ARC-AGI emerging as key benchmark for reasoning architectures |
| **Width and Capacity Allocation** | Wide ResNets, Depth Delusion, Tapered LMs | Matched-budget gains often come from reallocating capacity toward wider or earlier computation |
| **Residual Information Preservation** | Value Residual Learning, Attention Residuals | Explicit depth-wise reuse can preserve early information and reduce inference memory |
| **Latent Conditional Memory** | Engram, Lngram | Lookup-style memory is expanding from token identity to learned latent symbols |

---

*Full text for each paper: `papers_md/<paper_id>.md`*
*Conversion scripts: `scripts/pdf_to_md.py`*
