# LLaDA V2-CTI / native C-gate kernel optimization

Authorized 2026-11-07: optimize online refresh and reuse, preserve arithmetic
correctness and native model behavior; profile/refine on the single H100.
Historical panels and the stopped model scopes are immutable. New work lives
under results/llada_value_kernel_20261107/. Unrelated dirty files are preserved.

The reference is numerical snapshot224f8f11, model revisione4f77d25, V2-CTI
and native C-gate with previously frozen per-benchmark thresholds. D128,
16 query/4 KV heads, native32-token canvas, KV64 decisions shared across valid
rows of Q128. Seed current/last tile once, scan prefix oldest-to-newest,
preserve all-seen mass even on skips, update projected surrogate only on keeps.
Weight row risk before worst-row aggregation for C-gate; preserve its native
prior-call observations, first/reset weight4, reset/invalidation and reuse4.

Selector surrogate and output attention have different denominators. The
output is ordinary full-dimensional attention over retained tiles, not the
preserve-mass surrogate. A fused online output tracks its own kept-only
normalizer. Compute QK once per refresh tile, P times Gaussian32 on all tiles,
and full PV only when retained. No future-tile statistics may inform a current
decision; pipeline look-ahead may prefetch data, not change the recurrence.
Reuse never performs selection/projection/QK discovery or rebuilds the map.

First map/proﬁle the reference stages and native tensor strides. Develop
separately named candidates: live-row streaming fusion, direct compact lists,
preallocated workspaces, conditional PV, software/asynchronous pipelining,
prefix projection reuse only when exact committed-value identity is proved.
Do not use lower-precision approximations silently or tune threshold/accuracy.
Retain unsuccessful candidates and timings. Dispatch by public geometry only.

Gates: focused CPU recurrence/order/weight/support tests; independent CUDA mask
and FP32 masked-attention checks including padding, threshold0/infinity,
all-kept/high-sparsity, invalid inputs and boundary lengths; exact reference
masks on synthetic and real native states (report near-boundary differences
instead of hiding them). State/normalizer tolerance rtol5e-4,atol5e-5;
full consumer relative L2<=0.004 versus FP32, report max/tail absolute errors.
Native qualification compares output hashes/counts and official correctness;
any trajectory change is disclosed, not called bitwise equivalent. No EOS,
sampler, acceptance, editing, stopping, caps, seed or head/layer changes.

Operator lengths128/256/512/1K/4K/8K/32K/128K,32 live queries plus partial
rows, historical~50% and high-sparsity thresholds. Compare complete refresh
(projection/RMS,discovery,selection,conditionalPV,lists/launches), held attention,
plain dense SDPA with explicit backend and all-kept FA4. Identical QKV first;
then a frozen bounded native panel spanning HumanEval/AIME/RULER/LongBench.
Clean timed passes use warmed/compiled kernels, synchronized CUDA events and
request wall time, no audit .item() calls, no new CUDA graph captures. Report
refresh/held/module/request levels, N/C/T, physical/discovery work and GPU
ownership; never infer speed from sparsity. Freeze source/input/runtime per
native attempt before generation. One GPU worker; record health every900s.

Primary endpoint: online refresh faster than dense, plus native end-to-end
latency. This is an optimization target, not a guaranteed outcome. If exact
method overhead prevents dense parity for some geometries, report the measured
negative with its limiting operation and best qualified implementation.

Native pilot: six predetermined cells, seed42: canonical first HumanEval item
and longest HumanEval prompt; first AIME item (original32768 cap); first
balanced RULER item at128K; median prompt-token item from each official
LongBench Short/Medium cohort. Existing prompt cohorts/scorers are unchanged.
One full untimed warmup and two timed repeats per cell/arm, fresh worker per
arm. Arms: explicit native Flash SDPA, all-kept FA4, reference V2-CTI, optimized
V2-CTI, reference native C-gated V2-CTI, optimized C-gated V2-CTI. Reference
mask-count readbacks are deferred too, so audit synchronization is excluded
from both reference and optimized clean timings. No new Triton compilation or
CUDA graph capture is permitted during those timed requests; actual counters
must remain zero. Score the bounded pilot but do not call it full-benchmark
accuracy. First collect private common native Q/K/V states at layer0/10/19,
calls1/2 of the first canvas, then compare exact masks and output arithmetic
on those states before allowing the timing arm. A failed gate remains intact
and any revised source gets a new attempt; private captures may be reused only
with an explicit unchanged-source/input/model binding.

Revision after attempt001: retain the original FP32 log-mass recurrence. The
scaled-sum alternative failed one near-threshold native128K decision and remains
an unqualified prototype. Eliminate only the redundant exp(0)=1 in logaddexp,
and commute monotone log with row maximum. Do not replace log(1+x) with log1p
or square the threshold. Use two warps for the exact live-row scan, bounded256
tile double buffers, and reuse the already-computed softmax exponentials for
conditional full PV. Refresh builds compact sorted retained-tile lists once;
held calls use those lists directly with split KV and a fused direct output
for the tiny single-split case. These scheduling choices are selected by
operator latency, not accuracy. Prefix cache gates also compare successive
native activations against freshly recomputed projections and norms.

Revision after attempt002: its projection elementwise gate stopped on2 of
16.7million elements (maximum offending difference2.19e-5); the TF32x3
projection is retained as an experimental implementation. Production cache
updates now use the reference FP32 CUBLAS projection with TF32 disabled, and
separate norm updates, keeping the original projection tolerance. No threshold
or output/mask gate is relaxed. Wait for unrelated GPU jobs to exit rather
than overlap or preempt protected work. Qualification runs after the device
becomes idle, followed by the native-state gates and the six timing arms.
All-kept controls must exactly replay captured output hashes and N/C/work.
