# Tied embedding rescale 来源核对

用户提供的文章将 tied embedding 的初始 self-logit 近似为
`exp(d * sigma)`，并提出在输出点积前乘 `1/sqrt(d)`，使该项变为
`exp(sigma * sqrt(d))`。

文章引用的直接工程来源是 Mesh TensorFlow/T5 使用的
`Unitransformer._call_internal`。固定 commit
`fa19d69eafc9a482aff0b59ddd96b025c0cb207d` 中：

```python
if self.shared_embedding_and_softmax_weights:
  logits = mtf.einsum(
      [x * (self.model_dim.size ** -0.5), embedding_weights],
      reduced_dims=[self.model_dim])
```

原始链接：

<https://github.com/tensorflow/mesh/blob/fa19d69eafc9a482aff0b59ddd96b025c0cb207d/mesh_tensorflow/transformer/transformer.py#L559-L562>

因此，固定 `1/sqrt(d)` rescale 确有 T5 工程来源，不是 RTM 自行发明。
但它不证明在 embedding 本身已经初始化为 `std=1/sqrt(d)` 时应永久固定：
本项目已有 CPU 对照显示这一组合会形成双重缩放，适合保护初始化 loss，
但 300-step 学习慢于 corrected-init/no-scale。为避免污染本次初始化/优化器
对照，A/B/C 与 tapered FFN 消融均保持当前固定 rescale 不变。

