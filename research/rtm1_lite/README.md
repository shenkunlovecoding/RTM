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
- FFN 使用前宽后窄的 cosine Tapered FFN；循环 Block 的参数共享，因此循环次数不会额外复制参数。
- 默认 tied embedding：输入 embedding 与 LM head 共享同一个权重；输出 logits 使用 `n_embd^-0.5` rescale trick。两者都可在配置中关闭。
- Parcae 对齐原论文和官方实现：先计算
  `h = exp(-softplus(dt_bias) * exp(A_log)) * h + softplus(dt_bias) * B * e`，
  再执行共享 Block。`B` 使用恒等初始化，Prelude 输出先经过 RMSNorm，循环状态使用
  `like-init` 初始化，Coda 前保留恒等初始化的输出投影 `C`。
- 训练采用论文的 `poisson-truncated-full` 逐样本深度采样。每条序列独立采样总循环数；
  超过 `parcae_mean_backprop_depth` 的前置循环不记录梯度，最后若干循环正常反传。
- `attnres_enabled` 和 `oe_enabled` 是保留接口，默认关闭；Engram 不接入。
- 优化器可选 `adamw` 或 `muonsphere`/`sso`。Attention 的 `qkv` 按 head 拆成
  Q/K/V 原子矩阵；embedding、LM head、norm/bias、`att.r_k` 和 Parcae 的 A/B/C
  控制参数由 AdamW 接管。
- 普通二维矩阵直接使用 MuonSphere。零初始化二维矩阵先使用普通 Muon；
  谱范数达到 `cold_muon_sphere_threshold * R` 后，在
  `cold_muon_transition_steps` 步内把回缩半径从当前谱范数平滑移动到目标谱半径，
  避免从接近零突然放大到完整半径。
- `measure_adamw_update_rms.py` 在同一批梯度上分别测量 AdamW 的真实参数变化、
  MuonSphere 的 `R * msign(G)` 和普通 Muon 的 AdamW-RMS 调整更新。结果按
  `prelude`、`loop_body`、`coda` 分组给出独立学习率，训练通过
  `optimizer_calibration_path` 读取。
- 训练会按 `save_every` 自动保存 `step_XXXXXXXX.pt` 和原子更新的 `latest.pt`；`auto_resume=true` 时重新运行同一命令会自动恢复模型、两个优化器、随机数和 epoch 内数据进度。
- 训练终端显示 tqdm 进度条，日志写入 checkpoint 目录下的 `train.log`；可通过 `progress_bar=false` 关闭进度条。

## 运行

训练入口只接收一个配置文件路径，不把模型超参数散落在命令行：

```bash
cd /home/shenziqian666/RTM

# MuonSphere 配方先执行一次分模块 update-RMS 标定。
/home/shenziqian666/miniconda3/envs/RTM/bin/python \
  -m research.rtm1_lite.measure_adamw_update_rms \
  --config research/rtm1_lite/configs/rtm1_lite_tinystories_muonsphere.json

# 然后训练；配置会读取上一步生成的标定 JSON。
/home/shenziqian666/miniconda3/envs/RTM/bin/python \
  -m research.rtm1_lite.train \
  --config research/rtm1_lite/configs/rtm1_lite_tinystories_muonsphere.json
```

配置中的 `data_path` 指向 UTF-8 文本文件；仓库附有仅用于 smoke 的
`data/tiny.txt`。tokenizer 使用 `pyrwkv_tokenizer.RWKVTokenizer`。
CUDA kernel 要求 CUDA、bf16、`head_size=64`，并要求序列长度能被 `cuda_chunk_len` 整除。

CPU 结构验证可以把配置中的 `backend` 改为 `torch`；这只是功能测试路径，不是目标训练路径。
