# RTM-1.1-XL 32K WSM 混合反传训练配置

配置：`research/rtm1/configs/rtm1_xl_sl_frpa_corpus_05epoch_interleaved_32k_wsm_mixed_bwd.json`。

- 模型：`n_embd=768`、`base_ffn=2304`、32K 词表、`ctx_len=2048`。
- 语料：`smollm_corpus_2b` + `stack_edu_python_100m`，总计 1,928,619,033 个 RTM tokenizer token；`corpus_stream_order=shard_interleave`、`stratified_random` 验证，从 step 0 即按语料权重交错读取，不是先跑完整个语料再切换。
- batch：14，`max_steps=33,632`，对应约 0.5 epoch（约 0.964B token）。
- 优化：MuonSphere/AdamW 正式混合分组，峰值学习率 `5e-5`，cosine schedule，WSM 开启并合并稳定阶段最近 12 个 checkpoint。
- Parcae：平均 recurrence 4；每个 sequence 以 85% 概率选择反传深度 2、15% 概率选择反传深度 4。混合采样会将 Poisson 总轮数至少补到所选深度，确保实际反传深度确实为 2/4，而不是被随机总轮数截断。

已完成配置解析、模型构造和混合深度采样验证：1,000 个 batch-size-128 采样窗口中深度4比例约 15.16%。batch14、ctx2048 的纯前向预检成功，显存峰值约 2.0 GiB；完整反向/优化器压力测试未在本机执行，训练配置留给目标训练环境运行。
