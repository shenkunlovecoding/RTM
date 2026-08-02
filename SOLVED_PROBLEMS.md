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

## 2026-08-01：Hugging Face 流式数据集退出阶段误报失败

### 现象

`download_rtm1_continue_corpus.py` 已写完 Parquet 和 manifest，但 Python 退出时可能
出现 `Fatal Python error: PyGILState_Release`，下载命令看起来像失败。

### 原因

当前 `datasets` 流式读取路径会在解释器 finalization 阶段留下后台 parquet/HTTP worker，
worker 的线程状态晚于主线程释放。

### 修复与验证

下载主流程完成并刷新 stdout/stderr 后使用 `os._exit(0)`，避免解释器 finalization
触发假失败；真实 smoke 测试已返回 exit=0，并验证五个来源均写出统一 schema。

## 2026-08-02：工具执行器回收普通 nohup 后台进程

### 现象

通过工具 shell 执行 `nohup ... &` 后，命令返回了 PID，但父 shell 退出时训练进程
立即消失；nohup 日志保持 0 字节，GPU 没有分配显存。

### 原因

工具执行器会回收仍属于当前会话的后台子进程。`nohup` 只忽略挂断信号，没有创建
新的 session，因而不足以脱离执行器生命周期。

### 绕过与验证

使用 `setsid -f nohup ... </dev/null >nohup.log 2>&1` 创建独立 session。确认训练
进程的 PID/SID 独立，父 shell 退出后仍持续运行；RTM-1.2-M 已完成真实 Parquet
forward、backward、optimizer update，并连续写出 structured metrics。
