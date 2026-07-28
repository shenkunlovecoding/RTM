# RTM1XL 初始化、优化器与 tapered FFN 匹配短对照

## 范围

使用正式 2B-token 本地语料、RTM1XL、D768、ctx=2048、batch=8 和相同 seed，
先运行三组 600-step 对照：

- A：官方全局 RWKV 初始化 + AdamW；
- B：官方全局 RWKV 初始化 + 保持非零矩阵初始谱尺度的 MuonSphere；
- C：当前分段 RWKV 初始化 + shape-radius MuonSphere。

三组共同保持 tied embedding、固定 `1/sqrt(d)` logit rescale、rank 8、
tapered FFN、Parcae 配方、数据顺序、LR=5e-4、50-step warmup、梯度裁剪和
固定验证批次不变。AdamW 所有者共同使用 beta=(0.9, 0.99)、eps=1e-18；
weight decay 统一为 0.001。

前三组完成后，选择固定验证 loss 较低的 C 底座做 FFN 对照。初次 D 发现
FFN 初始化形状会改变训练期 RNG 流，因此作废；随后加入独立
`training_seed=424242`，成对重跑 C2/D2。D2 只把 FFN 宽度从 cosine taper
改为八处均匀 2304。两种宽度总和均为 18,432，因此 FFN 参数量严格相同，
且 C2/D2 的全部 25-step loop mean/min/max 轨迹一致。

## 指标

主指标：step 600、eval loop=4、50 个固定 validation batch 的 token CE。

辅指标：

- step 100/200/300/400/500 的 10-batch validation CE；
- step 600 PPL；
- 各阶段训练 loss；
- 峰值显存、每步耗时；
- MuonSphere 初始/目标谱半径与径向误差。

## 验证

1. CPU 单元测试覆盖全局层号、官方矩阵与 ln_x 初始化、RNG 保持、初始谱
   半径不重投影、taper 参数量匹配。
2. 运行仓库要求的 MuonSphere pytest 与 RWKV7 SSO smoke。
3. CUDA 3-step full-XL smoke 分别覆盖 AdamW 和 initial-radius MuonSphere。
4. 配置差分除实验目标字段和输出目录外必须为空。
