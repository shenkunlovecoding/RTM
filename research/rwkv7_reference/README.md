# RWKV-7 reference baseline

这是从历史实验回收的可读 PyTorch RWKV-7 x070 基线。核心公式和参数名源自
[BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM) 的
`RWKV-v7/train_temp`；旧实验没有保存精确 upstream commit，因此当前只将它作为
本地正确性参考，不宣称可替代带明确 revision 的上游实现。

本目录保留：

- `rwkv7_core.py`：Torch recurrence、full/recurrent forward、初始化与 optimizer
  grouping；
- `rwkv7_full_minimal.py`、`rwkv7_simplified_minimal.py`：CPU smoke；
- `train_synthetic_tasks.py`：copy/count/MQAR 小型训练；
- `rwkv7_muon_smoke.py`：Muon/AdamW 分组 smoke；
- `rwkv7_sso_smoke.py`：本地 SSO/MuonSphere + AdamW 分组 smoke；
- `rwkv7_rnn_infer.py`：checkpoint shape 推断、tokenizer 和逐 token 推理；
- `rwkv7_engram.py`：仅因参考 core 保留可选的历史 compatibility hook，不代表
  当前路线采用 Engram。

从仓库根目录运行：

```bash
python -m research.rwkv7_reference.rwkv7_full_minimal
python -m research.rwkv7_reference.rwkv7_simplified_minimal
python -m research.rwkv7_reference.train_synthetic_tasks --task all
python -m research.rwkv7_reference.rwkv7_sso_smoke
python -m research.rwkv7_reference.train_synthetic_tasks --task copy --optimizer sso
```

`cuda/` 与 `rwkv7_cuda.py` 现在包含 RTM-1-lite 使用的 fused CUDA kernel 适配层；它们来自
本机 RWKV-7 minimal 工作副本，后续应记录对应 upstream revision。

`optimizers/` 来自用户自有的 `/home/shenziqian666/work/sso-optimizer` 实现，
于 2026-07-25 抽取。RTM 中 `SSO` 是 `MuonSphere` 的别名；论文完整切空间算法
称为 `ExactSSO`。源目录未声明对外软件许可证，因此这里不额外推定许可条款。

模型必须先移动到最终 device/dtype，再构造 SSO。当前接入不主动调用
`initialize_spectral_()`，以免改写 RWKV 官方初始化；第一次 `step()` 会执行谱半径
估计和回缩。`weight_decay` 仅作用于配套 AdamW 参数，不作用于 MuonSphere 矩阵。
