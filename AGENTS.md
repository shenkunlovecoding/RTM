# RTM project conventions

## Optimizer terminology

- In this repository, unqualified **SSO** means the user-owned
  `MuonSphere` implementation under
  `research/rwkv7_reference/optimizers/`.
- Use **ExactSSO** or **paper Spectral Sphere Optimizer** for the full
  tangent-constrained algorithm from *Controlled LLM Training on Spectral
  Sphere*.
- Do not claim that MuonSphere enforces tangent-space update constraints. It is
  the lower-overhead `lambda=0` variant with per-step weight retraction.
- Construct SSO only after moving the model to its final device and dtype.
- Keep embeddings, LM head, non-2D parameters, Engram tables, and RWKV
  `att.r_k` on AdamW unless an experiment explicitly changes the grouping.

## Validation

For optimizer changes, run:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider \
  research/rwkv7_reference/tests/test_muonsphere.py
PYTHONDONTWRITEBYTECODE=1 \
  python -m research.rwkv7_reference.rwkv7_sso_smoke
```

## First training baseline

- The first comparable baseline is
  `research/trm_baseline/`: Sudoku-Extreme TRM-MLP-t, not an RWKV hybrid.
- Its default `paper_v1` recipe uses AdamW, not SSO, so optimizer and operator
  changes remain separate ablations.
- Report both the 5,028,866 dense core parameters and the additional 512
  trainable puzzle-embedding scalars.
- Do not compare raw ARC single-view accuracy with TRM's augmentation-voted
  two-tries result.
