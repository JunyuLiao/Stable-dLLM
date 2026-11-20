# LLaDA2.2-mini RULER4K130 accuracy versus sparsity

Run each of the six methods at requested pooled denoising sparsity targets
90%, 93%, 95%, 95.5%, 96% and 97%. Score all 130 archived prompts (10 each
from 13 tasks) with the official equal-task RULER macro and seed 42.
Keep all 20 denoising layers eligible, dense prefill and commit, KV64,
the mandatory current tile, per-layer/head supports, four-call reuse,
and canvas and structural-edit resets. Hold the pinned native sampler,
FA4 sparse consumer, model and private H100 MPS runtime fixed.

Mass ranking retains ceil((1 − nominal) × eligible) tiles per head
including current support. Search the nominal setting by counts to
approach each requested physical rate. Four adaptive arms use BLASST-CTI,
Gaussian32 V2-CTI, full-value cumulative D128 and C-gated Gaussian32
V2-CTI. Temporal T ports the historical query weight to the same
Gaussian32 V2-CTI receiver. Before the head's worst-row reduction, multiply
row risk by clamp(1 + 3e, 1, 4), where e is the EMA (gamma 0.5) of native
top-1 flips from completed prior calls. Weight is one on the first two
calls after each reset. Continue to observe intervening held calls. The
native top-1 sample is read before final-round suppression, in the same
position coordinates used for the C-gate arm. Sampler writes are unchanged.
Credit Gaussian32 and the T/C-gate query protection to Junyu, and
the inherited cross-step reuse to Yuhan.

Use only physical work on the 26 disjoint prompts to select thresholds.
Warm-start from hash-checked prior calibration trials of the same
method. Stop within 0.20 percentage points on calibration or after six
new candidates, and select closest with first tie. At requested 95.5%
reuse the exact mass point already verified at 95.495805%. For any
other cell, reuse a verified 130-prompt panel only if the count-selected
parameter exactly matches. Scored outcomes do not choose parameters or
allocate cells. Report target drift and integer-quota plateaus. The
previously examined benchmark cohort makes this a comparative sweep.

Qualify the native T observer and same-state supports on disjoint
development prompts. Bind source, calibration, shard and scoring
receipts. Generate benchmark accuracy only. Export PNG and PDF, with
x positions using observed physical skipped rate and marks joined in
target order, plus CSV and aggregate verification. The all-kept FA4
score is a horizontal reference. Keep any incomplete attempt intact.
