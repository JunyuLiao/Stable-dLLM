# LLaDA value-method refinement and native evaluation

Authorized2026-11-08. Previously examined exploratory cohorts. Matched-state
error is diagnostic, never a substitute for official end-to-end accuracy.
Preserve all historical/failed attempts and stopped DiffusionGemma scope.

## Scope and controls

LLaDA2.2-mini revision e4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5,
native numerical snapshot224f8f11173bd16e5cf10054a963c74233758cf2.
HumanEval164seed42cap1024; AIME26 all30questions×42/43/44cap32768.
Use byte-identical current_tile_multimodel_20261103 prepared inputs, native
block32/steps32,M2T.5,T2T0,max_post_steps16,temperature0,EOS/structural edits/
loop escape and safety cap1000calls/canvas. No hidden forwards or EOS changes.

One worker on the H100, UUID lock/exclusive-process/private MPS throughout
coding, calibration, generation, scoring and reporting.900shealth checks.
All arms use identical MPS environment. Pinned full-D128 FA4 sparse consumer,
all20denoising layers,Q128/KV64, dense prefill/commit, no cross-canvas carry.
Native dense explicitly pins SDPA FLASH_ATTENTION. The recent optimized
consumer is not used because its rounding changed native trajectories.
Reuse compact masks on held calls; no projected-value cache arithmetic change.

Fresh full panels for nine arms, each on both tasks (2286requests):

| Arm | Definition |
|---|---|
| dense_flash | Native dense SDPA Flash; dense prefill/commit unchanged |
| allkept_fa4 | Existing all-kept full-D128 FA4 |
| v2_cti | Existing Gaussian32 preserve-mass CTI, constant threshold, reuse4 |
| blasst_cti | Existing aggressive preceding-seen-max CTI, lambda=kappa/L,reuse4 |
| cgate_v2_cti | Existing native causal C-gate, first/reset4, constants3/2.5/.65,reuse4 |
| v2_cti_length | Only threshold changes: tau(L)=theta*256/L; same preserve-mass selector |
| v2_cti_retained | Only recurrence changes: skipped mass is excluded from running denominator; current retained-output state agrees with masked consumer in projected space |
| blasst_cti_value | Score exp(tile_max-seen_max)*(1+min(d,2)),d=norm(mu-o_kept)/nu; beta_v1, retained-support value state; lambda=kappa/L; current mandatory and all-seen-max updates |
| cgate_v2_cti_early2 | Existing C-gate plus an extra selection at the first history-bearing call after each canvas/edit reset; regular calls1,5,9... still refresh; no added model forward |

These deliberately isolate changes. The retained-state arm is a new variant,
not original preserve-mass V2. The hybrid beta/cap and length exponent1 are
prespecified, not accuracy-tuned. The C-gate revision exposes causal history
before most short canvases finish; maximum protection on first calls remains.
Its extra QK discovery is separately counted. No sampler action is changed.
Yuhan's inherited reuse and Junyu's value-direction method remain attributed.

## Calibration and allocation

Every sparse model/task/variant cell calibrates independently from physical
counts; no threshold transfer. Initial values are search starting points only.
Six existing prompt-length strata, seed42, full native caps, at most8candidate
thresholds, target48–52% pooled physical sparsity; select closest count-only
point and retain misses. Calibration never runs the full90AIME panel and
never uses gold/correctness/parseability/output length. No final-score-directed
retuning; no full-panel retries for sparsity drift. Only one full run per cell.

Report achieved calibration and full sparsity, per-request distributions,
prompt-token terciles fixed from prepared inputs, current KV-length bins
[0,256,512,1024,2048,4096,8192,16384,infinity), layer/head allocation,
first/history-refresh/held phases, and scan-position thirds. These expose
work allocation without conditioning headline scores on post-treatment work.
Retain runtime QK discovery/projection work, N/C/T, EOS/caps and GPU seconds.
Count reductions and diagnostic captures are instrumented, not clean timings.

## Qualification and matched-state diagnostic

Freeze committed spec/source/input/model/scorer identities and bind before
generation. Focused CPU tests cover retained-state recurrence, hybrid beta0
recovery, ties/padding/invalid/missing support, length direction and early2
lifecycle. Independent CPU/CUDA masks and FP32 masked-attention output checks
(relativeL2<.004), native observer AST/RNG tests, historical all-kept replay
and fresh cold/warm repeated controls gate benchmark execution.

Capture three prompt-length-stratified questions per task (seed42) on an
all-kept trajectory; original caps. Capture layers0/9/19, canvas1 and4,
calls1–4, at most144layer-states. Keep tensors private and bounded to6GiB.
Use a smaller sparse-trajectory cross-check if diagnostic results depend on
reference path; do not claim universal mask superiority from dense-only states.

Compare exact same Q/K/V for both real threshold selectors, retained-state,
hybrid and C-gate with true prior native history. Record actual counts/mass,
full-D128 errors normalized by value RMS/dense output, row tails, sketch versus
full-value error, mask overlap and token-age distribution. Compare held ages
with current refresh on identical states. Supplement with explicitly named
fixed-budget ranking controls using per-head counts from BLASST: these are
diagnostic controls, not relabeled versions of the online policies. Exact
cardinality is not assumed achievable by a nonmonotone online threshold sweep.

Diagnostic results cannot choose parameters using final benchmark correctness.
All four prespecified refinements receive full HumanEval and AIME panels if
semantic/numerical gates pass, including negative outcomes. A failed gate
requires a new immutable attempt/source binding before execution. Any further
method iteration receives a new written amendment and development justification.

## Reporting and completion

Use existing official HumanEval functional scorer and AIME numeric scorer.
Report parse/syntax/substantive-function counts, correct/total, paired problem
bootstrap intervals with AIME seeds clustered, N,C,T,N/request,C/request,N/C,
EOS/output/safety caps, eligible/kept/skipped and actual sparsity, thresholds,
calibration, allocation slices, discovery QK and instrumented GPU seconds.
Do not infer speedup from sparsity, or noninferiority from nonsignificance.
Audit source/scorer/shards/private hashes/privacy/fairness and historical
integrity. Keep inputs/token IDs/gold/raw generation out of Git. Final release
only after audit/report completion; verify released receipt and restored mode.
