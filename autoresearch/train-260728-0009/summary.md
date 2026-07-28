# RTM1XL 本地语料训练实测

- 全量解码：17 个 Parquet、1,997,313 行、1,926,621,720 原始 token。
- 保留验证后训练 token：1,925,581,882。
- 最终配方：RTM1XL、MuonSphere eager、BF16、ctx 2048、batch 8、
  CCE torch_compile。
- 真实数据端到端：0.4435 s/step、36,943 token/s、12.68 GiB。
- 一轮：117,528 steps，覆盖 99.9998% 训练 token，预计约 15 小时。
- 17 项 RTM1-lite pytest 与三步真实数据 CUDA smoke 通过。
