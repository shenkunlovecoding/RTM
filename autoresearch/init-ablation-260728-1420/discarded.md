# 已作废迭代

## A-v1：全局初始化层号误作执行层号

- 目录：`a_official_adamw/`
- 停止位置：step 75
- 作废原因：直接把全局 0…6 赋给 `RWKV7Block.layer_id`，使 body/coda
  不再创建段首 `ln0`，参数量少 1,536，并改变了 `v_first` 执行语义。
- 修正：新增独立的 `init_layer_id/init_n_layer`。执行层号继续使用
  `[0,1] / [0,1,2] / [0,1]`，只有初始化深度坐标使用全局 0…6。
- A-v1 不进入任何结果表。

## D-v1：FFN 宽度改变了训练期随机流

- 目录：`d_current_shape_muonsphere_uniform_ffn/`
- 停止位置：step 50
- 作废原因：uniform/tapered 的不同初始化形状消耗了不同的 RNG 序列，
  导致第 1 步 Parcae 平均循环深度分别为 2.00 和 1.75；这会把随机深度
  差异混入 FFN 宽度消融。
- 修正：加入独立 `training_seed`，在模型和优化器构造后重置 Python、
  CPU Torch 与 CUDA RNG。以相同 training seed 成对重跑 C2/D2。
- D-v1 不进入任何结果表。
