# 已作废或失败的迭代

## XL 扫描 v1

- 主 CE 扫描完成后，64-position 辅助诊断在 inference tensor 离开
  inference context 时触发 PyTorch 限制。
- 未修改模型或 checkpoint；把辅助诊断移入 inference context 后重跑成功。

## CPU 全组合 v1

- 8 组 × 3 seed × 300 step 在前台 300 秒上限内未完成，被超时终止。
- 脚本只在全部完成后写结果，因此没有可用半成品，也不进入结论。
- 缩减为 6 个最有判别力的策略，并改为每个 run 后持久化和打印进度。

## CPU 缩减服务

- 完成一个 8-batch 验证的固定尺度 run 后停止；它与旧的 16-batch CPU
  结果不具备严格可比性。
- 完整 RTM1XL 的 GPU 匹配轨迹已经覆盖核心问题，因此不再用小模型结果决定
  正式默认值。

## GPU 输出日程

- 1→8 倍日程让训练日志 CE 大幅下降，但相同后验温度下，step 300 仅比固定
  策略改善 `0.01266`。
- 该差异不足以支付动态输出尺度带来的策略复杂度，作废为正式默认候选。

## GPU 服务环境错误

- 首次使用 MoneyGPT 环境启动时缺少项目依赖，第二次缺少 `datasets`，都在模型
  构造前失败，没有占用训练数据或产生 checkpoint。
- 改用 `/home/shenziqian666/miniconda3/envs/RTM/bin/python` 后运行成功。
