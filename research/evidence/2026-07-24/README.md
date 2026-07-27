# Compact historical evidence

这里保留从 `history_experiment/` 回收的 final 小型指标，不含 checkpoint、训练
数据、图片或逐轮流水账。

旧参考 checkpoint 已清理，身份记录如下：

- filename: `rwkv7-g1d-0.1b-20260129-ctx8192.pth`
- size: `382223725` bytes
- SHA-256: `e10d7b1930c2644c5c6b194444774d6d82ec8212a78763493149de09aac7d83f`

该 checkpoint 未进入 Git；复跑前需要从可信来源重新取得，并先核对哈希。历史
脚本还可能需要 `pyrwkv_tokenizer`、PyTorch 和 matplotlib。

四份 `*-evaluation.md` 是人工边界审查，JSON/TSV 是 compact machine-readable
结果。Engram 文件仅保留 final matched-control 与 intervention 结果。

