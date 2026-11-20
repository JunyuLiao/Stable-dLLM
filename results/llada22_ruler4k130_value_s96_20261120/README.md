# LLaDA2.2-mini value-aware RULER4K130 near 96% sparse

Reuse the exact previous 130 RULER4K prompts, seed 42, native sampler,
all 20 denoising layers, KV64, ordinary masked FA4, four-call reuse and
canvas/edit resets. Keep dense prefill and commit. Fresh references on one
H100 with private MPS are native Flash SDPA, all-kept sparse FA4, exact
mass at nominal 96.5%, and BLASST-CTI with the previously frozen threshold
8.591741. Recheck their outputs, trajectories and work against the completed
reference panels. The primary work target is the observed mass rate
95.495805%, paired with 95.587498% for the prior BLASST run.

Test ordinary Gaussian32 V2-CTI, full-value cumulative D128, Gaussian32
V2-CTI with native C-gate, and Gaussian32 V2-CTI with confidence-only row
weighting. Both query variants weight the current V2 risk using only
prior-call native information. C-gate uses beta 3, tau 2.5, gamma 0.65,
native acceptance and argmax stability. Confidence-only uses
1 + 3 sqrt(1 - previous top-1 probability). First/reset weight is 4.
The same weight multiplies each query's risk before the head's max
reduction; the shared support consumer is unchanged. The native
sampler hooks are observational. Credit Gaussian32 and query weights
to Junyu and inherited cross-step reuse to Yuhan.

Calibrate each adaptive arm independently by pooled physical counts on
26 separate prompts. Search at most eight candidates per arm and aim
for 0.35 percentage points of the target. Select closest with first
tie, bind before scoring, and disclose final work drift. Consider
final matching within 1.0 percentage point. Benchmark 130 audit and 130
warmed event-free replays per arm, two task-balanced shards. Compare
official accuracy, paired within-task intervals, mean/p90 clean
latency, native output length, calls, canvases, and discovery, packing
and consumer work. Report the exploratory reuse of the same cohort.
