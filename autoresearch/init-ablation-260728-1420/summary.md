# RTM1XL 初始化、MuonSphere 与 tapered FFN 短对照结果

## 结论

在 2B-token 本地语料、RTM1XL、D768、ctx=2048、batch=8、LR=5e-4 和
600 个训练 step 下：

1. **A → B 有明确收益**：官方全局 RWKV 初始化下，保持初始化谱尺度的
   MuonSphere 将 50-batch 终评 loss 从 7.867244 降到 7.630262，下降
   0.236982（3.01%）。
2. **三组复合配置中 C 最好**：当前初始化 + shape-radius MuonSphere 的
   终评 loss 为 7.567334，比 B 再低 0.062928（0.82%），比 A 低
   0.299910（3.81%）。因此这次短跑不支持“必须切到官方全局初始化”。
3. **tapered FFN 没有测得收益**：严格 RNG 匹配的 C2/D2 中，uniform
   终评 loss 7.565833，tapered 为 7.567497；uniform 仅好 0.001664
   （0.022%）。差异接近噪声，不能宣称任一侧显著更好，但至少没有证据
   支持 tapered 在早期训练中优于等参数 uniform。
4. **固定 logit rescale 有 T5 工程来源，但不是 RWKV-7 官方初始化的一部分**。
   Mesh TensorFlow/T5 的共享 embedding/softmax 分支确实在输出点积前乘
   `model_dim**-0.5`。本轮为避免增加变量，所有组都保持 rescale 开启；
   因而本轮不回答它长期是否应开启。

## 匹配条件

- 相同数据顺序、固定验证批次、seed=42；
- tied embedding 与固定 `1/sqrt(d)` logit rescale；
- rank 8、Parcae 配方、tapered FFN（A/B/C）；
- 50-step warmup 后恒定 LR=5e-4；
- AdamW 所有参数组 beta=(0.9, 0.99)、eps=1e-18、WD=0.001；
- step 100–500 使用 10 个验证 batch，step 600 使用 50 个；
- A/B/C 的 loop 轨迹相同；
- C2/D2 另设相同 `training_seed=424242`，逐个日志点核对 loop
  mean/min/max 完全一致；
- 全部模型参数量均为 99,732,480；tapered/uniform 的 FFN 宽度总和均为
  18,432。

## 验证 loss

| 组别 | 初始化 | 优化器/谱半径 | FFN | step 100 | step 300 | step 600 | PPL |
|---|---|---|---|---:|---:|---:|---:|
| A | official_global | AdamW | tapered | 9.882318 | 8.325923 | 7.867244 | 2610.36 |
| B | official_global | MuonSphere/initial | tapered | 9.857655 | 8.257793 | 7.630262 | 2059.59 |
| C | current | MuonSphere/shape | tapered | 9.864447 | 8.268074 | **7.567334** | **1933.98** |
| C2 | current | MuonSphere/shape | tapered | 9.864727 | 8.270945 | 7.567497 | 1934.29 |
| D2 | current | MuonSphere/shape | uniform | 9.870696 | 8.269200 | **7.565833** | **1931.08** |

A/B/C 是初始化/优化器三组比较；C2/D2 是独立的 FFN 配对比较，不应跨组
把 C2/D2 的千分位差异解释成初始化效果。

## 谱尺度与运行成本

- full-XL CUDA smoke 中，官方初始化的首个 key 矩阵谱范数约 0.10002。
  B 在优化器构造后仍为 0.10002，证明 initial-radius 模式没有首步重投影。
- C 的对应矩阵从约 0.05738 被 shape-radius 构造投影到约 2.05788。
- 600-step 总用时：A 202.6 秒、B 274.5 秒、C 276.9 秒。该批次中 AdamW
  比 MuonSphere 快约 26%，但终评 loss 明显更差。
- 单步 smoke 峰值 allocated VRAM：A 12.21 GiB、B/C 12.69 GiB、
  uniform D2 13.00 GiB。它们是脚本内 `max_memory_allocated`，不是
  `nvidia-smi` 的进程保留显存。

## 可归因边界

- A/B 只改变优化器和谱半径策略，可以归因于 AdamW 与
  initial-radius MuonSphere 的组合差异。
- B/C 同时改变了 RWKV 初始化和 MuonSphere 半径策略，因此只能比较两套
  完整配方，不能单独断言 current 初始化优于 official_global。
- tapered/uniform 结论来自参数量和训练期随机流都匹配的 C2/D2。

## 已作废迭代

- A-v1 在 step 75 停止：错误地把全局初始化层号用于执行层号，改变了
  `ln0` 与 `v_first` 语义。
- D-v1 在 step 50 停止：FFN 初始化形状改变训练期 RNG 流。
- 两次结果均未进入结果表；细节见 `discarded.md`。

## 回归验证

- RTM1-lite 与 MuonSphere 相关测试：30 passed；
- 仓库要求的 RWKV7 SSO smoke：loss 4.846467、sphere matrices 28、
  retractions 26；
- A/B/C full-XL CUDA smoke 均通过；
- C2/D2 配置差异仅为 FFN 宽度模式和输出目录；
- C2/D2 全部记录点的 loop mean/min/max 轨迹一致。

## 当前训练状态

正式 `rtm1xl-fp32-master-1epoch.service` 保持停止，状态为 inactive/dead。
最后安全 checkpoint 是
`out/rtm1_xl_corpus_1epoch_muonsphere_fp32_master/step_00005000.pt`。
短对照均未保存 checkpoint，也没有后台训练服务仍在运行。
