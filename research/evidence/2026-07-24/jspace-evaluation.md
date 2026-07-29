# RWKV-7 Jacobian Space pilot

## Setup

- Model: local RWKV-7 0.1B checkpoint, 12 layers, residual width 768.
- Jacobian fit: 8 held-in natural-language prompts, at most 48 tokens.
- Evaluation: 8 disjoint prompts, 64 held-out residual vectors.
- Layers: 0, 3, 6, 9, 11.
- Primary sparsity: nonnegative `k=8`.
- Negative control: 10 signed-permutation orthogonal rotations, preserving
  vector norms and dictionary Gram geometry.
- Replication: independent prompt split with seed 123.

## Primary result

The table reports excess residual energy explained by the nonnegative J-lens
dictionary over the median rotated control.

| Layer | Split 42 | Split 123 |
|---:|---:|---:|
| 0 | 0.08% | 0.35% |
| 3 | 3.09% | 2.51% |
| 6 | 5.71% | 6.51% |
| 9 | 7.71% | 7.27% |
| 11 | 3.16% | 2.96% |

The signal is negligible at layer 0, rises through the middle and late-middle
layers, peaks at layer 9, and falls at the final layer. The same qualitative
profile reproduces on an independent prompt split.

The sparse-recovery positive control explains 98.1% to 99.9% of synthetic
cone-vector energy, so failure of the pursuit optimizer is not responsible for
the observed layer profile.

## Important baselines and limitations

- The `J=I` logit-lens dictionary explains more residual energy than the
  Jacobian-corrected dictionary at layers 0 through 9. At layer 11 the two are
  exactly equal, as expected when the target and source are the final residual.
- Signed sparse reconstruction explains substantially more than nonnegative
  reconstruction. Nevertheless, the nonnegative J dictionary still exceeds
  its matched orthogonal controls in layers 3, 6, 9, and 11.
- Eight fit and eight evaluation prompts are enough for a pilot and an
  independent replication, but not for formal bootstrap confidence intervals
  or multiple-comparison-corrected claims.
- This experiment tests geometric alignment only. It does not yet establish
  reportability, causal concept swapping, selective task impairment, or a
  global-workspace function.

## Decision

**Preliminary positive geometric evidence, not strong functional evidence.**

The local RWKV checkpoint contains a reproducible, middle-to-late-layer band
whose activations align with sparse nonnegative combinations of token-indexed
Jacobian vectors beyond structure-preserving rotated controls. It is reasonable
to call this an RWKV Jacobian-space candidate.

It is not yet justified to claim an Anthropic-style global workspace. The next
decisive experiment is matched-norm ablation of the recovered J component versus
random and logit-lens components on controlled report/reasoning tasks.
