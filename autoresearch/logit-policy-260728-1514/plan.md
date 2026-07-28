# Tied embedding：初始化标准差与 logit scale 策略

## 问题

RTM1XL 当前同时使用：

- tied embedding `std=1/sqrt(d)`；
- 输出侧固定 `1/sqrt(d)`。

该组合能消除初始化 self-copy logit，但也把随机类 logit 的标准差从 O(1)
压到 O(1/sqrt(d))。需要判断固定缩放是否只适合作为初始化保护，以及保护期
后应如何变化。

## 实验

1. 冻结同一个 RTM1XL，分别在真实初始化状态和正式 step-5000 checkpoint
   上扫描输出 scale multiplier。主指标是相同 10 个 validation batch 的 CE。
2. 用正式训练配方从零运行 300-step 固定-scale 轨迹，并在
   step 0/25/50/100/200/300 冻结权重扫描温度，测量模型实际偏好的倍率如何
   随训练变化。
3. 在完整 RTM1XL 上运行匹配的 300-step 输出倍率日程：
   - 基线固定 1 倍；
   - step 0:25 从 1 倍升至 2 倍；
   - step 25:50 从 2 倍升至 8 倍，之后保持 8 倍。
4. 单独消融 Spike No More 的输入侧 `embedding lookup * sqrt(d)`，输出端仍固定
   1 倍。所有 XL 轨迹使用相同初始化、真实语料批次、MuonSphere、学习率、
   warmup、梯度裁剪、循环深度随机数和验证批次。
5. CPU 小模型只作为方向筛选；完整组合因耗时超限未纳入最终结论。

## 判据

- step-5000 温度扫描若最优 multiplier 明显大于 1，才否定永久固定
  `1/sqrt(d)`；
- 输出日程必须在相同后验温度下改善验证 CE，不能把温度导致的 CE 数值变化
  当成表征学习提速；
- 单 seed 的百分之一量级差异不作为正式默认变更依据。
