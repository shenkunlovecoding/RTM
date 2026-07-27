# Transport-correct RWKV State Jacobian experiment

## Design

For each of 18 factual questions:

1. cache state at `Question:`, immediately before the final question token,
   after the complete question, and immediately before the `Answer:` trigger;
2. define two natural writes in the question-end coordinate:
   - complete-question displacement relative to the `Question:` anchor;
   - final-question-token state update;
3. perturb each source state part along its normalized natural write;
4. transport the perturbation through the intervening suffix with a centered
   two-branch rollout;
5. pair the transported state vector with the answer-vs-distractor Concept-VJP
   at the `Answer:` coordinate;
6. compare against the directly measured end-to-end answer-margin derivative
   and a matched-norm random source direction.

No full State Jacobian is materialized.

## Numerical validation

Median measured end-to-end derivative divided by the transported-Jacobian
prediction is between 0.985 and 1.004 for all state parts and write definitions.
The matrix-free transport and Concept-VJP therefore satisfy the chain rule to
roughly 1.5% or better.

## Complete-question write

| Source state | Positive answer effect | One-sided sign p | Median abs slope | Natural/random |
|---|---:|---:|---:|---:|
| KV | 16/18 | 0.00066 | 0.0305 | 0.24x |
| att_x | 5/18 | n.s. | 0.0030 | 0.16x |
| ffn_x | 15/18 | 0.0038 | 0.0026 | 1.33x |

KV has a small but strongly sign-consistent answer-aligned write. Its magnitude
is lower than a generic random direction because the observable KV gradient is
high-dimensional and random unit directions can have larger absolute local
gain. The sign consistency, rather than raw magnitude, is the useful evidence.

## Final-question-token write

| Source state | Positive answer effect | One-sided sign p | Median abs slope | Natural/random |
|---|---:|---:|---:|---:|
| KV | 6/18 | n.s. | 0.0032 | 0.019x |
| att_x | 7/18 | n.s. | 0.0037 | 0.10x |
| ffn_x | 17/18 | 0.000072 | 0.0016 | 0.60x |

The final question token is written consistently through `ffn_x`, even though
its effect is low amplitude.

## Dynamic routing

Median destination contributions for complete-question natural writes show:

- KV source writes affect the answer primarily through destination KV
  (`+0.0346`), with small negative att_x/ffn_x contributions.
- ffn_x source writes also reach the answer primarily after being transported
  into destination KV (`+0.00292`).
- att_x writes have weak, mixed effects.

For the final-token ffn_x write, raw same-coordinate signs are positive in only
8/18 facts, while transport-correct effects are positive in 17/18. Transport is
therefore essential for this path: the dynamics rotate or route the ffn_x write
into the later KV-readable coordinate.

## Decision

Transport does not turn natural writes into high-cosine Concept-VJP vectors;
median transported cosines remain around `1e-5` to `1e-4`. The earlier
high-dimensional write/read near-orthogonality is real in energy terms.

However, transport reveals statistically stable low-amplitude causal channels:

- complete-question information is written primarily into KV;
- the final question token is written through ffn_x;
- subsequent recurrence routes part of the ffn_x effect into KV, where the
  answer readout is strongest.

The resulting object is better described as a sparse dynamic write-to-read
channel than a single static balanced vector space.
