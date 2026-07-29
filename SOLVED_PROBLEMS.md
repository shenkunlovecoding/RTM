# 已解决的环境问题

## 2026-07-29：RWKV CUDA 扩展 stale lock 导致加载长期等待

### 现象

`load_rwkv7_cuda()` 在扩展已经编译完成后仍停在 `anon_pipe_read` 或 lock
轮询，GPU 利用率为 0。`torch_extensions` 目录中可见上一次中断留下的
`lock` 文件。

### 原因

旧 loader 在开始任何编译前一次性检查全部扩展锁。某个锁在检查时尚未超过
60 秒阈值；当前序扩展编译完成、真正轮到该扩展时，锁虽已 stale，但不会再次
检查。

### 修复

`research/rwkv7_reference/rwkv7_cuda.py` 现在通过
`_load_cuda_extension()` 在每个扩展实际调用 `load()` 前重新执行 stale-lock
检查。确认没有活跃 `nvcc`、`ninja`、`cc1plus` 或 `c++` 后，历史 lock 会被
移动到 `/tmp`，不会直接删除。

### 验证

- 中断遗留的 `rwkv7_tmix_vres_gate_bf16_v1/lock` 已恢复处理。
- 后续 CUDA kernel 测试、完整 RTM CUDA 测试和真实 Parquet 单步训练均完成。

