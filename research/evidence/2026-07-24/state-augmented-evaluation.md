# Augmented and balanced RWKV State-space experiment

## Question

Does a small basis formed from natural reachable state updates plus explicit
Concept-VJP directions produce a reusable State Jacobian space that is both
naturally writable and causally readable?

## Design

- Reachable basis: rank-32 PCA of 128 state updates sampled across six text
  domains.
- Concept basis: nine orthogonalized factual answer-vs-distractor VJPs.
- Augmented basis: reachable PCA plus the orthogonal complement of the nine
  Concept-VJPs.
- Held-out set: nine different factual answers.
- Negative control: random vocabulary-token contrast VJPs at the same held-out
  states.
- Causal check: centered finite differences along projected held-out gradients.

## Held-out read-space generalization

Median fraction of held-out factual Concept-VJP energy captured:

| State part | Reachable rank-32 | Concept rank-9 | Augmented |
|---|---:|---:|---:|
| KV | 0.000005% | 87.0% | 87.0% |
| att_x | 0.0078% | 96.6% | 96.6% |
| ffn_x | 0.0217% | 81.6% | 81.6% |

All projected causal slopes agree with centered finite differences to roughly
0.05% or better. The nine training concepts therefore define a strongly
reusable low-dimensional state-observability space.

Random vocabulary-token contrasts are also captured substantially:

| State part | Factual VJP | Random-token VJP |
|---|---:|---:|
| KV | 87.0% | 63.3% |
| att_x | 96.6% | 78.8% |
| ffn_x | 81.6% | 58.4% |

The space is primarily a general output-observability bottleneck, with an
additional but not isolated factual component.

## Write/read mismatch

Median fraction of held-out factual state-update energy captured:

| State part | Reachable rank-32 | Concept rank-9 | Augmented |
|---|---:|---:|---:|
| KV | 5.22% | 0.000011% | 5.22% |
| att_x | 4.74% | 0.0157% | 4.76% |
| ffn_x | 10.2% | 0.0164% | 10.2% |

On the broad natural-text update corpus, the concept basis captures even less
write energy: approximately `8.7e-8`, `6.1e-4`, and `6.4e-5` for KV, att_x,
and ffn_x respectively.

The augmented basis succeeds only by taking the near-direct sum of a writable
subspace and a readable subspace. Its normalized balanced overlap is near zero,
not higher than either constituent in a meaningful absolute sense.

## Decision

**Keep the directional State-Jacobian and augmented-basis implementation.**

It efficiently identifies a stable, causally validated, low-dimensional
observability space shared across unseen factual answers and many arbitrary
token contrasts.

**Reject the current linear balanced-J-space hypothesis.**

Under raw state-update PCA and local answer-margin VJPs, the naturally written
directions and output-readable directions are almost orthogonal. Simply
concatenating them does not produce directions that are simultaneously writable
and readable.

Possible explanations to test next:

1. factual information is written in low-variance update directions that 128
   generic samples do not estimate;
2. information is encoded through state-dependent gating or rotations, so
   comparing raw updates and a later local cotangent is not transport-correct;
3. the relevant object is a trajectory observability/controllability operator,
   not a same-coordinate covariance overlap.
