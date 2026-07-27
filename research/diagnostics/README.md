# Recurrent-state diagnostics

本目录保留 2026-07-24 历史实验中可复用的 matrix-free 状态诊断。它们依赖
`research.rwkv7_reference`，需要预训练 checkpoint 的脚本必须显式提供
`--model-path`。

推荐从仓库根目录以模块方式运行，例如：

```bash
python -m research.diagnostics.rwkv7_state_transport_experiment \
  --model-path /path/to/model.pth \
  --out-dir /tmp/rtm-state-transport
```

这些脚本是 RWKV-7 专用的历史实现。把协议用于 RWKV + Loop 或 residual-state
比较时，应先抽象统一 state adapter，而不是复制完整 Jacobian 或假设不同循环的
state 位于同一静态坐标。

