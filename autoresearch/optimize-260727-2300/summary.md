# P0/P1 优化结果

- AdamW 固定 batch 24：`91.07 ms -> 67.50 ms`，`67,466 -> 91,028 token/s`。
- 峰值显存：`8.00 GiB -> 3.57 GiB`。
- batch 96 + Liger：`109,654 token/s`，10.22 GiB。
- 周期验证代表计算：`1.416 s / 50 batch -> 0.222 s / 10 batch`。
- active-subbatch 保持输出/梯度；fused loss 保持完整 softmax。
- MuonSphere compile 数值逐位一致，但长跑平均速度更差，故默认 eager。
- 17 项 pytest 与 5-step CUDA 端到端 smoke 通过。
