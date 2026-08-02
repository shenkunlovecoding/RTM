# RTM-1.1-XL 65K→32K Checkpoint Surgery

## 规则

- Backbone 权重：按参数名直接继承；
- `emb.weight`：使用 `new_id_to_old_id` 映射选择 65K 行；
- `lm_head.weight`：使用同一映射选择 65K 行；
- Backbone 的 MuonSphere/AdamW 状态：按参数名继承，不依赖 optimizer 整数 ID；
- Embedding、LM Head 的 AdamW moments 和 FP32 master：重置；
- 新 token：需要通过 `--new-token-components` 显式给出旧 token 组成，权重按组成行均值初始化，optimizer state 重置。

## 运行

```bash
PYTHONDONTWRITEBYTECODE=1 \
  /home/shenziqian666/miniconda3/envs/RTM/bin/python \
  scripts/surgery_rtm1_checkpoint.py \
  --source-checkpoint out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7/latest.pt \
  --source-config research/rtm1/configs/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere.json \
  --target-config out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k/config.json \
  --mapping out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k/pruning_manifest.json \
  --output-dir out/rtm1_xl_sl_frpa_corpus_05epoch_muonsphere_b7_vocab32k_surgical
```

输出目录包含 `latest.pt`、可继续训练的 `config.json` 和 `surgery_manifest.json`。

本次源 checkpoint 记录的 batch size 为 14，而 32K 目标配置为 7。为避免训练器在 epoch-bounded resume 时拒绝加载，surgery 将目标 checkpoint 的 batch size 改为 7、`batches_in_epoch` 清零，并将输出配置的 `max_epochs` 设为 0；global step 和 optimizer step 保留，数据流从干净 epoch 边界继续。

## 当前实测

源 checkpoint step 为 100908，目标词表为 32768；当前映射没有新增 token。

- MuonSphere：105/105 个状态按参数名继承；
- AdamW：133 个状态继承；`emb.weight`、`lm_head.weight` 和源状态中不存在的 `attnres.norm.weight` 不继承；
- Backbone 权重逐张量完全相等；Embedding/LM Head 与旧映射逐行相等；
- 目标模型和完整 optimizer state 可重新构造并加载；
- CUDA BF16 数学 100 条探针 smoke test 通过。

该 checkpoint 是可恢复训练 checkpoint，不是之前的 inference-only 32K checkpoint。
