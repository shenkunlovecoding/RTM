# RWKV-7 directional State Jacobian experiments

## Scope

This experiment deliberately avoids constructing a full State Jacobian. It
tests:

1. answer-vs-distractor Concept-VJPs for the three recurrent state parts;
2. centered finite-difference validation of those local derivatives;
3. layer-wise observability;
4. overlap between Concept-VJPs and PCA bases of natural state updates.

The model is the local 0.1B RWKV-7 checkpoint. Concept-VJPs use 18 factual
questions. Reachable-basis tests use 128 state updates sampled evenly across six
natural-text domains and eight held-out capital questions.

## Exact directional derivative validation

Median finite-difference slope divided by VJP-predicted slope:

| Checkpoint | KV | att_x | ffn_x |
|---|---:|---:|---:|
| Question end | 0.99993 | 0.99820 | 0.99988 |
| Before Answer trigger | 0.99990 | 0.99969 | 1.00000 |

The adaptive epsilon targets a 0.01-logit linearized margin change. A shared
relative epsilon was rejected because KV entered a nonlinear regime much
earlier than the two previous-activation states.

The correct-answer margin was positive for 15 of 18 facts at both checkpoints.
Median relative sensitivity increased from question end to the Answer trigger:

| State part | Question end | Before Answer |
|---|---:|---:|
| KV | 16,834 | 36,784 |
| att_x | 272 | 312 |
| ffn_x | 105 | 175 |

These numbers are parameterization-dependent and should not be compared as an
absolute information measure across state parts. They establish local
observability, not that the concept is naturally active.

## Layer localization

KV answer-margin sensitivity is dominated by layer 0, with secondary peaks
around layers 9 and 11. `att_x` is concentrated in layers 0-2. `ffn_x` is also
low-layer-heavy, broadening slightly before the Answer trigger.

This state-observability profile is different from the residual J-space
geometry, which peaked around layer 9.

## Reachable update subspace

Fraction of natural update variance explained:

| Rank | KV | att_x | ffn_x |
|---:|---:|---:|---:|
| 8 | 95.2% | 94.3% | 74.9% |
| 16 | 96.5% | 95.7% | 81.2% |
| 32 | 97.9% | 97.5% | 88.9% |
| 64 | 99.2% | 99.5% | 97.4% |

Despite this concentration, rank-64 captures only the following median fraction
of factual Concept-VJP energy:

| State part | Concept-VJP projection | Random projection | Enrichment |
|---|---:|---:|---:|
| KV | 0.000011% | 0.0111% | 0.0012x |
| att_x | 0.0117% | 0.689% | 0.0168x |
| ffn_x | 0.0718% | 0.655% | 0.101x |

The result replicated and strengthened after replacing the initial
domain-concentrated sample with balanced sampling across all text domains.

## Decision

- The recurrent state has exact, causally validated local directions that
  control factual answer margins.
- These readable directions become more sensitive near the explicit answer
  trigger.
- High-variance natural state-update PCA is not a suitable standalone basis for
  factual State Jacobians. It almost entirely misses the answer readout
  directions, especially in KV state.
- A useful reachable basis must augment natural PCA directions with explicit
  probe or Concept-VJP directions, as proposed in the experiment design.

This is evidence about state observability and write/read mismatch. It is not
evidence that the full State Jacobian is low rank, nor that raw Concept-VJP norm
measures stored information.
