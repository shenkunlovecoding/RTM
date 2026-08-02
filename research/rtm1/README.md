# RTM-1-lite

这是一个极小、可读的文本建模原型：

```text
Embedding
  -> Prelude: 2 x RWKV-7
  -> Parcae loop: shared (3 x RWKV-7 + 1 x causal attention), K 次
  -> Coda: 2 x RWKV-7
  -> RMSNorm -> LM head
```

当前默认设计：

- RWKV-7 的 TimeMix/ChannelMix 使用仓库内 fused CUDA kernel；标准 attention 使用 PyTorch SDPA。
- 七个 RWKV Block 与注意力层的 FFN 都固定使用 `base_ffn`，不再保留
  Tapered FFN 分支；循环 Block 的参数共享，因此循环次数不会额外复制参数。
- Prelude、Body、Coda 的 RWKV Block 原生使用全局层号 `0…6`。只有第 0 层
  创建 `ln0`，TimeMix/ChannelMix 控制参数和 `ln_x` 都使用同一个七层深度坐标。
- 初始化直接对齐 RWKV-7 `train_temp/generate_init_weight()`：Embedding 为
  `U(-1e-4, 1e-4)`，LM head 为官方 gain 的正交初始化，TimeMix 主矩阵正交
  初始化（`att.key` gain 为 0.1），`att.output` 与 `ffn.value` 保持零初始化，
  `ln_x.weight=((layer_id+1)/7)^0.7`。
- LM head 永久 untied，不再保留 tied embedding 与 logit rescale 分支。
- `v_first` 由全局第 0 层建立，并贯穿 Prelude、所有 Parcae 循环和 Coda；
  完整前向与增量推理共用这一语义。
- Parcae 对齐原论文和官方实现：先计算
  `h = exp(-softplus(dt_bias) * exp(A_log)) * h + softplus(dt_bias) * B * e`，
  再执行共享 Block。`B` 使用恒等初始化，Prelude 输出先经过 RMSNorm，循环状态使用
  `like-init` 初始化，Coda 前保留恒等初始化的输出投影 `C`。
- 训练采用论文的 `poisson-truncated-full` 逐样本深度采样。每条序列独立采样总循环数；
  超过 `parcae_mean_backprop_depth` 的前置循环不记录梯度，最后若干循环正常反传。
- `attnres_enabled` 和 `oe_enabled` 是保留接口，默认关闭；Engram 不接入。
- 默认优化器为 `muonsphere`/`sso`，显式 AdamW 配置只用于对照实验。Attention 的 `qkv` 按 head 拆成
  Q/K/V 原子矩阵；embedding、LM head、norm/bias、`att.r_k` 和 Parcae 的 A/B/C
  控制参数由 AdamW 接管。
- 普通二维矩阵直接使用 MuonSphere。零初始化二维矩阵先使用普通 Muon；
  谱范数达到 `cold_muon_sphere_threshold * R` 后，在
  `cold_muon_transition_steps` 步内把回缩半径从当前谱范数平滑移动到目标谱半径，
  避免从接近零突然放大到完整半径。
- MuonSphere 固定用幂迭代测量并保持每个非零矩阵的初始化谱尺度，不再保留
  shape-radius 模式开关；零初始化矩阵没有非零初始谱半径，仍使用 staged shape
  target，以免半径为零导致矩阵永久冻结。
- CUDA 前向权重保持 BF16，但默认 `optimizer_fp32_master=true`：AdamW 保留 FP32
  主权重和 FP32 一、二阶矩，MuonSphere 保留 FP32 主矩阵和 FP32 momentum，
  每步只把更新后的权重量化回 BF16 前向副本。禁止把它关闭用于正式训练；直接
  BF16 持久更新会让低于一个 BF16 ULP 的更新永久消失。
- `measure_adamw_update_rms.py` 在同一批梯度上分别测量 AdamW 的真实参数变化、
  MuonSphere 的 `R * msign(G)` 和普通 Muon 的 AdamW-RMS 调整更新。结果按
  `prelude`、`loop_body`、`coda` 分组给出独立学习率，训练通过
  `optimizer_calibration_path` 读取。
- 训练会按 `save_every` 自动保存 `step_XXXXXXXX.pt` 和原子更新的 `latest.pt`；`auto_resume=true` 时重新运行同一命令会自动恢复模型、两个优化器、随机数和 epoch 内数据进度。
- 训练终端显示 tqdm 进度条，日志写入 checkpoint 目录下的 `train.log`；可通过 `progress_bar=false` 关闭进度条。
- Parcae 的逐序列随机深度只对当前仍活跃的 batch 行执行 loop body，不再让浅样本陪同
  最深样本做完整计算；`parcae_active_subbatch=false` 可恢复整批 masking 对照。
- residual RMS、AttnRes entropy/scale 和 loss Python 标量只在日志步采集，普通 step
  不再触发这些 CUDA 同步。
- `loss_backend=auto` 使用精确 linear cross-entropy：本机小 batch 自动选择
  CCE `torch_compile`，大 token batch 选择 Liger；依赖缺失或 CPU 路径自动回退
  PyTorch。可选依赖见 `requirements-optional.txt`。
- 周期验证默认只跑 `periodic_eval_steps=10` 个缓存 batch，训练终点仍跑
  `eval_steps=50` 个 batch。step checkpoint 只序列化一次，`latest.pt` 使用原子
  硬链接更新。
- MuonSphere 的 compiled step 可由 `muon_use_compile=true` 打开；RTX 5080
  当前基准中 eager 的长跑均值更稳定，因此默认保持关闭。

## 运行

训练入口只接收一个配置文件路径，不把模型超参数散落在命令行：

```bash
cd /home/shenziqian666/RTM

# MuonSphere 配方先执行一次分模块 update-RMS 标定。
/home/shenziqian666/miniconda3/envs/RTM/bin/python \
  -m research.rtm1.measure_adamw_update_rms \
  --config research/rtm1/configs/rtm1_lite_tinystories_muonsphere.json

# 然后训练；配置会读取上一步生成的标定 JSON。
/home/shenziqian666/miniconda3/envs/RTM/bin/python \
  -m research.rtm1.train \
  --config research/rtm1/configs/rtm1_lite_tinystories_muonsphere.json
```

配置中的 `data_path` 指向 UTF-8 文本文件；仓库附有仅用于 smoke 的
`data/tiny.txt`。tokenizer 使用 `pyrwkv_tokenizer.RWKVTokenizer`。
CUDA kernel 要求 CUDA、bf16、`head_size=64`。ClampW checkpoint 使用
`ceil(sequence_length / cuda_chunk_len)`，最后不足一个 chunk 的尾块会在序列末尾
额外保存终态，不再要求序列长度整除 `cuda_chunk_len`。
`cuda_clampw_variant=baseline` 使用已验证的 64-thread kernel；`high` 是 128-thread
N=64 实验核，已完成数值对照但当前真实形状较慢，保留用于后续调优。
`cuda_clampw_replay_backward=true` 当前仅支持 baseline + chunk64：训练 forward
不保存完整 `sa`，backward 重放大 chunk 并每16步建立临时 FP32 anchor。关闭时
完全保留原有 `s+sa` checkpoint 与逆递推路径。

CPU 结构验证可以把配置中的 `backend` 改为 `torch`；这只是功能测试路径，不是目标训练路径。

## RTM-1.1-XL：SL-FRPA 注意力

RTM-1.1 保留 RTM-1 的默认 `attention_impl="causal"`，新增
`attention_impl="sl_frpa"` 的独立配置路径。SL-FRPA 包负责注意力的
route/payload latent 投影、因果前向和增量 decode；RTM 继续保留原有的注意力
残差、可选 output gate 和 FFN。当前 XL smoke 配置为
`configs/rtm1_xl_sl_frpa_smoke.json`，不会复用旧注意力 checkpoint。

## 词表裁剪验证

`slow_tokenizer.py` 提供不依赖 `pyrwkv_tokenizer` 的纯 Python RWKV 字节 tokenizer。
`verify_rtm1_vocab_prune.py` 默认保留 EOD 和全部单字节 fallback token，将当前
RTM-1.1-XL checkpoint 在内存中裁剪到 8,192 词并完成一次 CUDA 前向；它不会写出
新的 checkpoint：

```bash
PYTHONDONTWRITEBYTECODE=1 \
  /home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/verify_rtm1_vocab_prune.py
```

当前 optional token 仍按原始 ID 顺序选择，尚未使用语料频率排序；这一步只验证
tokenizer、Embedding、untied LM head 和 loss 的结构可行性。

裁剪输出中的 `pyrwkv_vocab.txt` 遵循 Rust tokenizer 的原生格式，可直接通过
`RWKVTokenizer(vocab_filepath=...)` 加载；`vocab.txt` 是包含显式 ID 0 的慢速
Python 实验格式。

用纯 Python tokenizer 统计本地语料的确定性分层样本频率：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/analyze_rtm1_vocab_frequency.py --rows-per-shard 128
```

该统计会报告保留 EOD、256 个单字节 fallback 后，各候选词表大小的 token 覆盖率。

先在 RTM 环境安装本地包：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python -m pip install -e \
  /home/shenziqian666/work/WildWest/FRPA
```

SL-FRPA 的 RTM-1.1 默认形状为 `R1×8 + P1×8 + S208`，关闭 RoPE、不分配
RoPE cache；同时启用 active shared initialization 和 route-score calibration。

安装精确 fused loss 可选依赖：

```bash
/home/shenziqian666/miniconda3/envs/RTM/bin/python -m pip install \
  -r research/rtm1/requirements-optional.txt
```

本轮优化的完整 CUDA 数据、数值误差和适用边界见
[`docs/rtm1-lite-training-optimization.md`](../../docs/rtm1-lite-training-optimization.md)。

## RTM1XL 本地 2B 语料训练

仓库当前默认使用 RTM-1.1-XL 的 SL-FRPA 配置：

```bash
cd /home/shenziqian666/RTM

# 可重复的全量解码和 token 重计数。
/home/shenziqian666/miniconda3/envs/RTM/bin/python \
  -m research.rtm1.inspect_local_corpus \
  data/smollm_corpus_2b data/stack_edu_python_100m \
  --validation-rows 2048 --context-length 2048 --batch-size 8

# 训练或从 latest.pt 自动恢复。
/home/shenziqian666/miniconda3/envs/RTM/bin/python \
  -m research.rtm1.train \
  --config research/rtm1/configs/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere.json
```

`local_parquet_corpus` 数据源会按实际 token 占比交织多个语料，每个文档追加 EOD，
并从每个语料最后一个分片保留 2,048 行作为独立验证集。配置中的
`max_epochs=1` 防止数据流意外进入第二轮；`keep_last_checkpoints=3` 限制恢复
checkpoint 的磁盘占用。当前实测配方和数据审计见
[`docs/rtm1-xl-2b-training.md`](../../docs/rtm1-xl-2b-training.md)。
旧初始化、initial-radius MuonSphere 与 tapered/uniform FFN 的历史
600-step 对照仅作为删减决策记录，见
[`autoresearch/init-ablation-260728-1420/summary.md`](../../autoresearch/init-ablation-260728-1420/summary.md)。

本次改造改变了参数形状语义与优化器状态：旧 checkpoint 即使权重键可部分对应，
也不应自动续训。应使用新的 checkpoint 目录从头训练。
