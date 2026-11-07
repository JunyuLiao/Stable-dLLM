# LLaDA value-router data flow and optimization constraints

This is source analysis and a prospective schedule record. Native timing and
quality qualification remain separate gates; no dense-speed claim follows
from this analysis.

LLaDA2.2-mini supplies32 live queries,16 query heads,4 KV heads and D128.
Q128/KV64 decisions share one admission across the valid rows in a query
head. The last/current tile seeds CTI once, then the eligible prefix is
visited oldest first. C-gate multiplies each row risk before the head maximum;
its observations come from the previous completed native call and first/reset
calls keep weight4. Four-call map reuse and native canvas/edit invalidation
are inherited invariants, not new selector policies.

For tile j, LM is its exact QK log mass, mu is its normalized Gaussian32
attention output, and nu is the full-context RMS value-vector norm. With
previous all-seen mass a and projected state s:

- b = logaddexp(a, LM_j); eta = exp(LM_j - b).
- risk = max_rows[eta * norm(mu_j - s) / nu * Cgate_weight].
- Mandatory/first-support/invalid protection or risk >= threshold admits j.
- s changes to (1-eta)*s + eta*mu_j only on admission; a always changes to b.

The output consumer is ordinary full-D128 attention normalized over kept
keys. It has a different denominator from this selector surrogate. Reusing s
as the model output would change the method. A fused refresh therefore keeps
an independent kept-only output normalizer and accumulator.

The original runtime projects all values and recomputes their RMS at every
refresh, materializes128-row padded LM/mu statistics, scans them, builds FA4
lists and redoes QK in the FA4 consumer. It also reads mask counts to the host
on held calls. The new selected runtime caches only causally committed
projected values, refreshes all active values, materializes only32 live rows,
retains the computed softmax probabilities for conditional PV, and defers
physical-count readbacks. Reuse uses compact sorted indices built once at
refresh, split KV by public geometry, and performs no selector/projection or
list rebuild. Request/canvas/edit invalidation remains explicit.

Two FP32 identities reduce work without switching the mass representation:
logaddexp's larger exponential is exactly1, and monotone log commutes with
maximum. We retain the original add/log order rather than use log1p. The
scaled-sum alternative was rejected after a near-threshold128K mask changed.
The TF32x3 projection cache was also left unpromoted after its elementwise
projection gate failed; the selected cache uses reference FP32 CUBLAS.

A new candidate separates the two recurrences. All-seen mass and eta do not
depend on admission. A producer stream can compute their original FP32
recurrence across independent row groups while the consumer scans only the
admission-dependent state. This uses the online method's preserve-mass
property directly: no tile's QK, projected product or mass update is repeated,
and no future summary informs an earlier admission. Its CPU properties and
offline compilation pass; CUDA correctness/performance are pending.

```mermaid
flowchart LR
  V[V and committed prefix] --> Z[Reference FP32 Gaussian32 cache]
  QK[Current Q and K] --> P[QK and tile softmax once]
  P --> M[Exact all-seen mass and eta]
  P --> PV32[P times projected V]
  Z --> PV32
  M --> A[Ordered admission and projected state]
  PV32 --> A
  C[Prior-call C-gate weights] --> A
  A --> B[Keep bitmap and compact indices]
  B --> O[Conditional full-D128 PV and kept-only normalizer]
  P --> O
  B --> H[Held calls: sparse attention only]
```

Precision matters for the performance target. P times projected V uses FP32
inputs and three TF32 products, whereas the full-D128 consumer uses BF16
inputs. A rank32 sketch therefore is not simply one-quarter the hardware
work of full PV. At the primitive-shape level, TF32 k8 versus BF16 k16 and
three products yield about1.5 times the matrix-instruction work of one BF16
full PV. This is logical matrix work, not an executed-instruction measurement
or a wall-time lower bound; memory traffic, occupancy and tensor layouts
also matter. The static PTX receipt records actual instruction types, without
conflating static counts with runtime counts.

At128K, a padded128-row FP32 mean array is512MiB; its32-row counterpart is
128MiB. A256-tile double buffer of probabilities and means occupies96MiB.
This trades fewer launches and producer/consumer overlap against L2 pressure.
The original dense Flash SDPA decode kernel is stronger than the older FA4
all-kept path on this geometry; both must be reported. Sparsity alone cannot
establish refresh or end-to-end speedup.

A possible next certificate would bound each projected mean using causal
prefix maxima of cached projected values, then omit PZ only for a provable
rejection. This is not implemented or validated. It needs outward rounding,
first-support and nonfinite protection, plus exact-mask tests; an empirical
skip heuristic would change the method and is outside this optimization.
