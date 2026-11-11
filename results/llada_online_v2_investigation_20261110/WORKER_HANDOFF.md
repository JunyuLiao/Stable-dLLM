# Worker handoff: online V2-CTI and query-sensitivity investigation

Prepared 2026-11-10 in `/home/exouser/ljy/dlm`, branch `multi-models`.
Verified HEAD at preparation: `ccf1027d`.

**Priority:** explain and improve online V2-CTI, including length adaptation,
and query-sensitivity protection on LLaDA2.2-mini. The user also authorizes
testing the proposed full-information method as an **independent direction
using full-dimensional D128 values throughout its selector**. Do not replace
the online investigation with the full-information experiment.

This document is the worker's execution brief and eventual hand-back. The
preparing agent has done source review and offline aggregation only. No new
worker, calibration, model forward, GPU reservation, or method implementation
was started for this handoff. The external worker takes over execution; the
main agent will independently review its completed work and analyze results.

## 1. Task boundaries and state

- Primary model: LLaDA2.2-mini. Tasks: AIME26 and HumanEval. Do not restart
  TraDo, UltraLLaDA, DiffusionGemma, RULER, or LongBench in this task.
- Preserve every historical result, failed attempt, protocol, source snapshot,
  raw record and cancellation marker. Existing AIME hybrid/early2 arms were
  cancelled; new experiments require their own identities and directories.
- Keep online CTI's current-first initialization and scan of eligible prefix
  tiles from oldest to newest. Preserve mandatory/current and first-valid-row
  support. A variant that uses future tile statistics for selection is a
  full-information method and must be named separately.
- Accuracy, actual sparse work and native denoising behavior are the endpoints.
  No EOS masking, minimum output length, changed sampling, question-specific
  rules, forced native stopping, or answer-dependent thresholds.
- No GPU-hour restriction. Use a bounded sequence of informative experiments,
  not a large Cartesian sweep. Negative findings are valid completion results.
- The previous reservation was released on 2026-11-10 at 02:42 UTC. This is
  historical status, **not a current claim that the H100 is idle**.
- The checkout contains unrelated untracked historical artifacts and prior
  documentation changes. Inspect and preserve them; never bulk-stage with
  `git add -A`, reset the checkout, or clean result trees.

Read `AGENTS.md`, the newest `HANDOFF.md` entries, this file, and the evidence
below before work. Recheck branch/log/status, completion markers, process
identities, current reservation and H100 health. Respect a live reservation.

Use new immutable leaves, for example
`results/llada_online_v2_investigation_20261110/attempt001/` for the online
study and `results/llada_full128_omission_20261110/attempt001/` for the
independent method. If execution starts on another date, use its actual date
and record the chosen paths in section 13. Keep this handoff outside frozen
attempts; append progress and final review information here.

## 2. Authoritative evidence and source map

All paths below are relative to the repository root.

| Purpose | Location |
|---|---|
| Completed generation campaign | `results/llada_value_refinement_20261108/attempt002/` |
| Canonical independently reviewed results | `results/llada_value_refinement_20261108/final_review_20261110/attempt002/` |
| Final readable report | The review's `publication001/README.md` |
| Per-request official scores and work | The review's `scored_records.jsonl` |
| Complete metrics, intervals and allocation | The review's `results.csv`, `summary.json`, `paired.json`, `allocation.json`, `prompt_terciles.json`, `calibration.json` |
| Audit and integrity identities | The review's `audit.json`, `review_complete.json`, `historical_allkept_audit.json`, `final_complete.json` |
| Earlier causal limitations and saved-state replay | `results/llada_aime_failure_analysis_20261110/attempt001/README.md` and its JSON artifacts |
| Additional failure/success comparisons | `results/llada_value_causal_proposal_20261110/attempt001/evidence.json` and `analyze.py` |
| Prior proposed full-information direction | That proposal directory's `README.md`; this handoff supersedes its projected-value implementation suggestion |
| Original completed study specification | `docs/LLADA_VALUE_REFINEMENT_20261108.md` |
| Online CTI order and reference | `experiments/numerical_qk_reuse/v2_current_tile_init.py` |
| Current/native gate and observation insertion | `experiments/numerical_qk_reuse/multi_model_followup_runtime.py` |
| CTI gate and BLASST references | `experiments/numerical_qk_reuse/multi_model_followup_selectors.py` |
| Existing refinements and adapter | `experiments/numerical_qk_reuse/llada_refinement_selectors.py`, `llada_refinement_runtime.py` |
| Prior execution/qualification patterns | `scripts/llada_refinement_campaign.py`, `scripts/llada_refinement_qualify.py` |
| Independent audit/scoring patterns | `scripts/llada_refinement_final_review.py`, `scripts/v27_humaneval.py`, `scripts/v31_official.py`, `scripts/multi_model_score.py` |
| GPU ownership procedure | `docs/GPU_RESERVATION.md`, `scripts/gpu_reservation.py` |

The completed campaign's `protocol.json` pins the actual imported numerical
sources, model files, inputs, scorer and runtime. Some imports use the private
execution snapshot, not the similarly named live checkout file. Resolve and
hash the imported file; do not infer provenance from a module name. The
optional `llada_value_cgate.py` fusion helper is a separate optimization:
check actual installation before attributing it to a benchmark run.

The old campaign queue is hard-coded for nine historical arms. **Do not launch
that queue or run a mutating preparation/review function against an old root.**
Its verification also expects a live old reservation. Reuse patterns in a new
coordinator, with a new source binding and manifests.

## 3. Verified observations to explain

### Completed native results

| Method | AIME correct / 90 | AIME sparsity | AIME N/request | AIME N/C | AIME tokens/request | HumanEval correct / 164 | HumanEval sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense Flash | 34 | 0% | 1781.88 | 8.735 | 6499.5 | 134 | 0% |
| All-kept FA4 | 29 | 0% | 1717.70 | 7.444 | 7356.3 | 138 | 0% |
| Original V2-CTI | 26 | 56.95% | 1200.13 | 7.132 | 5357.4 | 124 | 54.46% |
| BLASST-CTI | 33 | 51.02% | 1389.59 | 9.010 | 4906.4 | 128 | 50.10% |
| Native C-gated V2-CTI | 22 | 44.93% | 1426.18 | 8.654 | 5246.8 | 137 | 49.20% |
| Length-adapted V2-CTI | 25 | 50.12% | 1769.06 | 8.980 | 6275.3 | 135 | 49.71% |
| Retained-support V2-CTI | 28 | 52.44% | 1718.46 | 8.825 | 6201.8 | 128 | 51.29% |

Full-dimensional consumer does not mean full-dimensional selector: historical
V2 decisions use Gaussian32. Historical sparsity misses remain misses; do not
retune completed cells. Dense Flash and all-kept are distinct numerical paths.

### Failure and success structure

| AIME question | Prompt tokens | Dense Flash | All-kept | BLASST | Original V2 | Length V2 | C-gated V2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 02 | 106 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 0/3 |
| 04 | 72 | 0/3 | 1/3 | 3/3 | 0/3 | 0/3 | 0/3 |
| 16 | 77 | 3/3 | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 |
| 06 | 83 | 3/3 | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 |
| 08 | 90 | 3/3 | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 |

- Treat 16 as a particularly clear loss of correct dense/original-V2 behavior.
  On02/04, preserving a wrong dense trajectory cannot by itself reproduce
  BLASST's success. Diagnose beneficial sparse deviations separately.
- Length-V2 versus BLASST pooled sparsities on 02/04/16 are50.27/53.09%,
  47.51/53.03%,39.11/39.69%. Short-group52.24/52.60% hides request variation.
- Short/middle/long prompt groups score length-V2 12/4/9 versus BLASST 21/4/8
  out of 30 each. Against original V2, length adaptation has 6 wins/6 losses,
  1/5,5/2 respectively. “Only short prompts fail” is not a causal conclusion.
- Original AIME V2 threshold is 0.0036916366405843858; length theta is
  0.0622238164997712 in `tau=theta*256/L`. The crossover is 4314.97 valid keys.
  HumanEval crossover is 249.13 keys. These independently calibrated policies
  substantially redistribute early/late work.
- C-gate losses to original V2 occur on 12/16/19/24; gains on 03/06/08. Of its
  15 AIME losses to BLASST, only 4 are all-kept successes. Of its 15 HumanEval wins
  over BLASST,12 are all-kept successes. This does not establish causality.
- Uniform first/reset weight 4 accounts for 81.36% of HumanEval selection
  events versus 45.87% on AIME. Query-specific signal and initial protection
  are confounded. Mean row weight alone does not reveal the max-voting row.
- In C-gate's 15 BLASST-only AIME failures, mean request sparsity is 28.24%
  versus 49.43% for BLASST. All 15 have numeric answers extracted and native EOS;
  this is not the earlier short-code/EOS failure.
- Earlier IoU 0.9983 measured per-head-count-retuned plain V2 on tiny early
  all-kept states, 128–320 keys. It did not measure deployed length-V2 masks.
  Actual-threshold early replay gives IoU 0.940 and lower mean length-V2
  attention error than BLASST. About 97% of native AIME eligible work occurs
  at >=1024 keys, outside those captures.
- BLASST's shorter mean output is chiefly shorter wrong solutions. Length-V2
  and BLASST shared successes average 3304/3303 tokens. Shared failures explain
  96.6% of the net token difference; N/C is almost identical. Do not infer
  faster canvas convergence or edit EOS to force length agreement.

### Source-level gate concern requiring new measurement

The pinned LLaDA `_joint_decode_block` performs M2T, T2T rewrites, loop escape,
DELETE/SPLIT processing, and native stability/post-step stopping. It is **not
a monotone unmasking-only sampler**. With editing threshold 0, generated tokens
can be rewritten when greedy top1 changes. Even temperature 0 can consume RNG:
loop escape randomly selects a changed position before constrained resampling.

The current gate captures `x0,p0` at `neg_inf = torch.full_like(p0, ...)`, before
final-round token suppression and loop escape. It observes at
`seen_block_results.add(tuple(blk.tolist()))`, before structural edits, using
`accepted=(~mask_index)|mt2_index`. Consequently, that boolean means a position
is already nonmasked or selected for M2T; it is not a complete account of
whether a token was actually stable or rewritten. Captured greedy top1 can
differ from the executed token after later native operations.

This is a **proven observation-semantic distinction, not a proven bug or
accuracy cause**. Native top1 confidence is intentionally a prediction signal.
Determine whether discrepancies are frequent, affect selected masks and
cause failure before changing the gate. Correct the imprecise “monotone”
description in new reporting; preserve old published files.

## 4. Frozen runtime and benchmark invariants

| Setting | Required identity |
|---|---|
| Model revision | `e4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5` |
| Numerical snapshot | `224f8f11173bd16e5cf10054a963c74233758cf2` |
| Existing base root | `results/multi_model_value_20261030/attempt001` |
| Prepared inputs | `results/current_tile_multimodel_20261103/attempt001/private/data/llada22/` |
| Interpreter | `/home/exouser/dyh/v31_env_20261005/bin/python` |
| AIME | All 30 questions, seeds 42/43/44, output cap 32768 |
| HumanEval | All 164 questions, seed 42, output cap 1024 |
| Sampler | Native block 32, steps 32, M2T threshold 0.5, T2T threshold 0, max post steps 16, temperature 0, native EOS/loop/edit rules and 1000-call safety cap |
| Routing scope | All 20 denoising layers; Q128/KV64; actual canvas queries <=32; dense prefill/commit |
| Consumer | Unchanged pinned full-D128 FA4; dense control explicitly SDPA Flash |
| Reuse | Four-call mask reuse, no cross-canvas carry, invalidate after native structural changes |
| Original C-gate | beta 3, tau 2.5, gamma_q 0.65; prior-completed-call state; first/reset weight 4 |

Read all remaining flags and identities from the frozen protocol, not this
summary. Keep the existing consumer rounding; the newer optimized consumer
changed native trajectories. Pin model/tokenizer/scorer inputs and runtime
libraries, CUDA/MPS, GPU UUID, source hashes, cache/autotune state and warmup.
Preserve inherited Yuhan reuse and Junyu value-direction provenance.

## 5. Execution stages and causal hypotheses

### Stage A: qualify reproducibility and new observation

1. Verify old source/input/model/scorer/result fingerprints. Write a new
   historical inventory covering completed review and analysis artifacts too.
2. Reserve the GPU under the established UUID/exclusive/private-MPS mechanism
   after a fresh idle/owner check. One computational worker, 900-second health
   logging, retain the lock during coding, CPU work and compilation gaps.
3. Freeze a committed new spec, source identities and manifests before any
   new generation. Write per-attempt bindings; never relax a frozen gate to
   get a run through. Kernel fixes/relaunches get a new attempt.
4. Replay matched dense/all-kept and selected sparse controls, including
   seed 42 on 02/04/16 and one HumanEval success/failure. Require unchanged
   output hashes, N/C/T and tile counts under identical instrumentation.
   Historical reuse requires all material identities plus replay, not just
   an equal score. If runtime identity changes, create fresh controls.
5. Prove observation hooks leave native AST/state/RNG behavior unchanged.
   A checkpoint resumed without intervention must exactly reproduce its
   uninterrupted continuation, including loop escape and structural edits.
   If checkpoint serialization cannot preserve behavior, use deterministic
   replay from request start and branch in memory at the specified boundary.

### Stage B: focused failures and successful controls

Freeze this outcome-informed **development** cohort:

- AIME 11 questions: 01, 02, 03, 04, 06, 08, 12, 13, 16, 19, 24. Native accuracy uses all
  three seeds (33 requests per complete arm). Seed 42 is the initial trace;
  trace 43/44 when outputs or mechanisms differ, not as independent questions.
- HumanEval 6 questions: 0, 27, 64, 68, 99, 110, seed 42. The middle three successful
  examples span prompt lengths; 99/110 are failures of both refinements versus
  BLASST; 0 is a shared success. Confirm these joins from canonical records.

Controls are dense Flash, all-kept FA4, BLASST-CTI, original V2-CTI,
length-V2-CTI and native C-gated V2-CTI. Use immutable historical records for
ordinary accuracy where qualified; fresh traces and causal branches require
new run records. Add retained-support reference only for recurrence tests.

**Instrumentation and sampling:** start at the first canvas and collect compact
per-call sampler events. Locate first proposal/acceptance/executed-token
divergence; an output-prefix mismatch is only a locator, not proof of cause.
Capture identical-input Q/K/V and native state around these calls, plus first
1K/4K/8K context crossings if reached. Cover refresh and held ages 0/1/2/3.
Capture all 20 layers for selected forwards, processing states serially to bound
memory and disk. Record which scheduled states were never reached. Include
both failed and successful sparse trajectories, not just dense/all-kept paths.

| Hypothesis | Measurement | Causal test / evidence needed |
|---|---|---|
| Budget allocation, not value ranking, causes losses | Actual masks/counts per request, layer/head, call phase, KV length, prompt vs generated prefix, and mandatory/optional tiles | Compare same-state masks at exact physical counts; native continuations with allocation controlled; retain separate natural-policy comparison |
| Gaussian32 loses relevant directions | Same QK/nu/order/recurrence, Gaussian32 vs full-D128 tile means and risks; wrong skips, residual direction, output-projection and logit effects | Replace only selector value dimension at matched work; causal improvement must survive native continuation |
| Moving surrogate or skipped-mass denominator misvalues a tile | Log each tile's mass, eta, running state, skip decision, final actual retained output, exact full-D error and cumulative omitted residual | Isolate preserve versus retained recurrence on common inputs; evaluate length+retained only if implicated |
| Global RMS normalization misallocates across heads/layers | Ratio of shared value-mean energy to total energy; raw and centered scale; head allocation and critical rows | Translation-invariance test and controlled normalization-only variant; no inference from covariance alone |
| Held support becomes harmful | Current-state error using held mask versus a newly selected mask with controlled counts; stratify age and native events | Refresh only at the implicated boundary, then continue natively; uniform R1 is a diagnostic reference, not a default fix |
| Gate query identity is uninformative/harmful | True weights vs per-call mean vs fixed permutation; max-voting row; retained mass/error and native decision flips for those rows | Match counts and phase allocation, then perform same-state native continuations and small-panel accuracy |
| Gate observation history mislabels stability | Greedy prediction vs executed writes; M2T threshold/floor, T2T, loop resampling, final suppression, structural position mapping | Reset history on verified executed instability in a separately named variant; intervention must repair a consequential decision |

Store private per-row event traces with: pre-call role (masked/editable/protected
prompt), greedy top1 and its native probability, top1/top2 margin, M2T threshold
crossing and forced-floor membership, T2T flags, actual writes, loop replacements,
final suppression, edit mapping, post-call mask state and EOS/stopping events.
Published traces contain only numeric summaries, hashes and sanitized IDs.
Do not equate the legacy counter named `renoised` with actual renoising events.

Measure full-D128 error both before and after attention output projection,
retained softmax mass, mean/p95/max and critical-row values. Record signed
omission residuals and cancellation, not just mean norms. Attribute deviations
to actual tokens/decisions privately; do not publish raw reasoning text.

### Stage C: fairness and controlled interventions

Keep three different comparisons explicit:

1. **Deployed policy:** historical calibrated thresholds on common states.
   This measures what actually ran; different counts are reported.
2. **Matched physical budget:** exact counts per query-head/Q128 unit, mandatory
   support and layer/call. Threshold search uses only counts. Online decisions
   may be nonmonotonic and some counts unattainable. Report attainable coverage
   and failures; an explicit fixed-budget diagnostic control is not online V2.
3. **Native policy:** independent calibrated methods generate their own states;
   compare official accuracy and actual work. Equal final sparsity does not
   make trajectories or total kept work identical.

Use predetermined count-match targets from BLASST and also reverse references
on a balanced subset. Exclude trivial all-kept/mandatory-only matches from the
headline nontrivial IoU statistic, while still reporting their counts. Report
mask difference weighted by mass/error and critical rows, not only IoU.

For query tests, replace w_q with its mean over valid live query rows, or use
a fixed cyclic permutation of the same weights (no new RNG). Preserve all 4
on first/reset calls. Scalar/permuted controls do not automatically have equal
tile counts because the max vote and sequential state change; measure/match
them. Compare native C-gate against ungated V2 as well as BLASST.

Branch at a frozen native state, changing only one selected layer/call/mask or
gate component; later native calls resume the stated policy. Include sham and
reverse interventions. Freeze the rule for selecting intervention sites before
scoring continuations; do not search arbitrary sites until a gold answer wins.
Use first divergence plus predeclared length crossings, and show all attempts.
A restored logit without a restored answer is partial mechanistic evidence.

## 6. Main direction: minimal online refinements

These are conditional hypotheses, not an instruction to run every combination.
Choose the smallest supported change and record the decision before accuracy
evaluation. Keep original controls. Advance at most two online/gate candidates
to full panels initially; any additional iteration requires a new written
amendment with evidence and a new immutable attempt.

### O1. Full-D128 online V2 to isolate projection

Run the existing CTI scan with actual 128-dimensional tile means and running
state. Preserve eta, all-seen mass, threshold law, full-value RMS normalization,
current-first order and shared row-max decision. No random projection, rank
truncation or rescaled Gaussian proxy. Compare constant and inverse-length
laws on common states; native promotion depends on meaningful critical-state
differences. Independently count-calibrate any native full-D arm.

This remains an online selector. Its extra full-dimensional discovery/PV/state
cost is real and separately recorded. Do not change the FA4 consumer or use
more precise model activations to make the full-D arm a different base model.
If projection is exonerated, retain Gaussian32 for online follow-ups.

### O2. Combine retained-support state with length adaptation if implicated

The two components were tested separately, not jointly. A minimal joint arm
is `v2_cti_length_retained_r4`: current-first scan, tau=theta*256/L; skipped
tiles do not update retained mass or retained normalized output. Retained
tiles use the retained denominator. Keep original preserve-mass and historical
retained-only arms distinct. Use the same chosen value dimension across the
recurrence comparison.

This aligns the running reference with the current masked consumer. It does
not guarantee the final full-attention error: future tiles can change the
importance of an earlier skip. Example: equal-mass values 0 (current), 0 (skipped),
3 (later kept) give local skip error 0 but final dense 1 versus masked 1.5 under
either recurrence. Do not claim the denominator fix solves the entire problem.

### O3. Centered value normalization, only if scale allocation is implicated

The current risk divides by nu=sqrt(mean_k ||v_k||^2). Adding the same vector
c to every value adds c to both dense and masked outputs, so their difference
is unchanged; mu_j-o_running is also translation invariant after CTI. The raw
RMS denominator changes. This is a source/algebraic allocation vulnerability,
not an established explanation of AIME outcomes.

A minimal test replaces only nu with
`nu_centered = sqrt(mean_k ||v_k - mean(v)||^2)` per KV head, using full-D128
values for that scale. Retain the online scan and one threshold scalar. Use
stable FP32 moments/Welford reduction; test constant-valued and near-constant
cases. A zero scale with zero residual is harmless; inconsistent/nonfinite
statistics must trigger safe retention rather than spuriously large skips.
Do not form a cancellation-prone second-moment difference without validation.

The original method already uses whole-context, query-independent value RMS;
centered scale changes metadata, not use of future query-conditioned tile
means. Cache/invalidations must match committed/current KV and edits. This
candidate is justified only if measured head/layer scale differences explain
harmful decisions and a matched-work intervention supports it.

### Q1. Execution-consistent stability history if observation mismatch matters

Keep the native C-gate arm unchanged as reference. First measure how often
pre-operation top1 history disagrees with actual execution, and whether those
rows control a harmful mask decision. Then test a minimal separately named
history variant: retain the existing top1-flip reset and also reset the stable
run counter for verified T2T rewrites or loop-escape replacements that the
prior history would otherwise call stable. Keep the native probability signal,
EMA constants, first/reset 4 and structural-reset behavior initially unchanged.

Do not merely change all accepted flags or treat a normal first M2T fill as an
arbitrary re-noising event. Freeze event semantics and update ordering. After
a structural edit, clear position history unless exact mapping is proven;
the primary protocol uses reset. All observations belong to the completed
previous call, never the current call's as-yet-uncomputed logits.

This addresses a concrete potential history mismatch without changing sampler
actions or adding forwards. If discrepancies are rare or causally irrelevant,
do not promote it. If the old mapping was intentional, describe the new arm
as a variant rather than retroactively declaring historical results invalid.

### Q2. Separate uniform protection from genuine query sensitivity

Run the scalar-history control described above end to end on the development
panel with its own count calibration. This can reveal whether HumanEval's
gain chiefly comes from initial/global protection. A scalar control is an
ablation, not evidence that query-specific protection works.

Require true row identity to beat scalar/permuted controls on consequential
native decisions at comparable work before adding a more elaborate gate.
If sensitivity ranking is the problem, the next simple candidate may use
prior native decision margins instead of interpreting confidence as correctness.
This is a contingent design, not a preapproved formula search: first identify
which native boundary is actually being crossed and freeze the exact mapping
and bounds in an amendment. Top1 margin, M2T probability threshold, forced
top-k floor, T2T and edit decisions are different boundaries. Preserve maximum
first-call protection. No coefficients fitted to final benchmark answers.

### R1. Reuse-only diagnostic if stale support is implicated

Use a fresh selection on the same state to isolate stale masks from selector
quality. A small every-call-refresh native control is allowed if needed, with
all discovery work reported. Earlier extra-call2 HumanEval performance fell
137->130 and discovery rose 73.4%; more refresh is not a presumed improvement.
Only propose a simple native-event invalidation rule after causal evidence;
keep four-call reuse as the primary baseline and label changed lifetimes.

Do not add new inverse-length exponents, prompt thresholds, EOS protections,
or benchmark-specific heuristic blends merely to recover02/04/16. Distinguish
count-only allocation adaptation from accuracy-directed fitting.

## 7. Separate direction: full-information cumulative error, full D128

This direction is explicitly authorized and must receive its own named arm,
calibration, records and result discussion. Use **all 128 value dimensions for
tile means, global reference, distances and accumulated residuals**; native
BF16 inputs are evaluated with FP32 statistics. No Gaussian32 in selection.
It is not a streaming V2 arm, even though current tiles remain mandatory.

For each valid row let p_j be full-softmax tile mass, mu_j the full-D value
mean, o=sum_j p_j mu_j, and S the skipped tiles. In exact arithmetic:

    o_kept - o = -sum_(j in S) p_j (mu_j-o) / (1-m_S),
    m_S = sum_(j in S) p_j,
    ||o_kept-o|| <= B(S) = sum_(j in S) p_j ||mu_j-o|| / (1-m_S).

Initial named candidate: `value_full128_cumulative_bound_r4`.

1. Compute full-support masses and full-D128 means/reference with stable
   reductions. Retain current support; never remove the last support of a row.
2. Rank optional tiles once by increasing max-valid-row
   `p_j * ||mu_j-o|| / nu`, deterministic tile-ID ties.
3. Starting with an empty skipped set, consider each candidate and skip it
   only when every valid row's updated `B(S)/nu` is strictly below epsilon.
   Keep equality, invalid statistics and unsupported cases. Continue scanning
   other candidates after a rejection; bound monotonicity is per growing S.
4. Use the existing full-D128 FA4 consumer on the retained mask, reuse4 and
   no carry. Compute signed residual/error independently as an audit; do not
   replace the conservative criterion with cancellation fitting mid-run.
5. Count-calibrate epsilon independently for each benchmark, then run the
   focused and full native panels under the same conditions as the online arm.

The ordering is a heuristic, not a globally optimal subset solver. V3a ranks
singleton errors; this candidate controls the combined skipped set. The bound
is now full-dimensional at refresh, subject to FP32 numerical tolerance; it
does not guarantee native logits, final answers, or held-call error. Measure
the tightness/slack, retained mass, full-D errors and possible overconservatism.

Full-D value statistics add real PV/reduction/memory work. Existing V2 QK
statistics can inform implementation but do not imply full-D PV is free.
Report all discovery passes and dimensions. If a second QK pass is used,
count it. Optimize only after correctness, preserving the original consumer.
Keep online investigation progress independent of this kernel's development.

## 8. Calibration, panels and promotion

- Reuse the existing **six count-only development IDs per benchmark**, read
  from the completed protocol's selection manifest, seed 42. Do not substitute
  failure cases for threshold calibration. Run complete native requests at
  existing caps, at most 8 candidate thresholds per cell initially. Never run
  the 90-request panel for each calibration candidate.
- Choose threshold by closest actual physical sparsity to 50%, aiming 48-52%.
  No gold, correctness, parseability, output length or causal success in that
  choice. Preserve all trial counts and parameters. Nonmonotonic searches
  must retain actual measured points and not assume a bracket is valid.
- Calibrate each changed dimension/recurrence/gate/model-task cell independently.
  Old thresholds are reproduction values or starting guesses, not transferable
  calibrated settings. Separate diagnostic exact-count thresholds from deployed
  thresholds. For historically reproduced arms retain their original values.
- Compare allocation in fixed pre-generation prompt terciles, current KV bins
  (<256,256-511,512-1023,1024-2047,2048-4095,4096-8191,8192-16383,>=16384),
  layer/head, first/history/held, and actual prompt/generated tile positions.
  Post-generation length/work strata are descriptive, not causal covariates.
- If pooled or finer work matching is unattainable, report it. Do not claim
  matched-sparsity superiority and do not use later accuracy to retune. Retain
  final sparsity misses. A dense result is not evidence for a 50%sparse gain.
- First complete the focused 33-request AIME / 6-request HumanEval panel for a promoted refinement;
  report all outcomes, including successful controls that regress. Freeze the
  next full-panel choice and rationale before running full accuracy.
- Complete one full AIME 90 / HumanEval 164 run for each chosen primary online
  refinement (initially at most two) and the independent full-information arm,
  once semantic/numerical gates pass. A negative focused result does not make
  the separate full-information direction disappear; document scope/status.
- Reuse matched dense/all-kept/BLASST/original V2/length/C-gate controls only
  after identity and replay gates. Rerun fresh controls if any material runtime
  difference remains; preserve both families. Do not silently mix old auto-SDPA
  dense or the different-rounding optimized consumer with the current panel.
- All cohorts have been examined. Selected failures are development evidence;
  full panels remain exploratory, not fresh held-out confirmation. AIME has
  30 question clusters, not 90 independent questions. Report unadjusted paired
  question bootstrap intervals and all selected comparisons, not only wins.

## 9. Required qualification and operational safeguards

Before native candidate generation:

- Relevant CPU tests with `PYTHONPATH=src:.`; independent CPU/CUDA masks for
  ties, padding, invalid/nonfinite rows, current support, no valid current
  support, GQA mapping, partially filled tiles and small/long contexts.
- Full-D128 must use genuinely 128-wide means/state. Existing kernels contain
  rank-32-specific shapes; do not merely pass a wider tensor to them. Check
  FP32 reference statistics, mask parity and overflow/support behavior.
- FP32 masked-attention reference versus pinned FA4, using the prior 0.004
  relative-L2 gate plus finite/zero-output absolute checks and meaningful
  row-tail reporting. Do not loosen an old tolerance silently.
- Full-information identity/bound checks on random and adversarial full-D
  inputs, including the zero-local-error counterexample, mass near1, cancellation,
  invalid/padded queries and tied scores. Record floating-point bound slack.
- C-gate exact history ordering, first/reset 4, prior-only observation, T2T/loop
  semantics, structural edit invalidation, and no sampler/RNG changes.
- Native all-kept replay, sparse no-op observation replay and checkpoint sham
  continuation. Cold/warm numerical stability and exact source receipts.

Preserve original files and use new opt-in modules/adapters. Keep private model
inputs, token IDs, raw generations, tensors and native snapshots under ignored
`private/` leaves. Publish only sanitized metrics, source fingerprints and
receipts. Verify privacy with Git's actual ignore/tracked state before staging.

The reservation must persist through iterative work. Use the tested tool and
follow `docs/GPU_RESERVATION.md`; monitor `nvidia-smi` every 900 seconds with an
automatic durable log. Check device temperature/memory/utilization, worker
liveness/progress, compute clients and driver/Xid errors. Do not release just
because utilization is 0%. Do not touch unknown or peer workers. Do not use
historical PIDs from documents as process targets.

No simultaneous diagnostic and benchmark model workers. CPU scoring may run
without a second GPU client. Account for diagnostic forwards, calibration,
qualification, loading/compilation and primary benchmark generation separately.
If execution is interrupted, retain the incomplete attempt and use a new
resume/attempt binding with explicit completed-shard reuse.

## 10. Required outputs and final interpretation

Each frozen attempt should contain protocol/source/model/input/scorer bindings,
public cell/shard manifest, qualification/replay receipts, calibration trials
and selection, sanitized generation records, private originals, official scores,
summaries, source/scorer/privacy/fairness/integrity audits, and completion marker.

Report for every evaluated arm and benchmark:

- Official accuracy, full-credit count and request count; paired gains/losses,
  per-question/per-seed outcomes and problem-cluster 95% intervals.
- Total denoising calls N, canvases C, output tokens T; N/request, C/request,
  T/request, pooled N/C; EOS, output-cap and safety-cap rates.
- Eligible/kept/skipped physical tiles and sparsity (pooled and mean per-request);
  calibration versus final work; threshold/law/value dimension; all allocation
  slices above; mandatory and optional work separately.
- Discovery QK pairs and full/sketched PV work/dimensions, refresh/held counts,
  projection/reduction work, extra forwards, instrumented GPU seconds and
  resource accounting. Instrumented wall time is not clean GPU busy time.
- HumanEval code extraction, syntax, entry point, substantive-function,
  docstring-only and stub diagnostics. Do not use these to choose thresholds.
- Gate first/history proportions, true executed edit/loop events, weights and
  max-voting rows, history/proposal discrepancies and their mask/decision effects.
- A causal case table: original failure or success, candidate mechanism,
  same-state count comparison, attention/logit/native decision effect, sham
  result, native continuation score, reverse/control result, conclusion/limits.

Explicitly answer: why02/04/16 differ; whether prompt length caused anything;
which C-gate losses are true preservation failures; whether the query identity
helps beyond scalar protection; whether projection/recurrence/reuse explains
the failure; and whether observed local repair improves full native accuracy.
If a cause remains unresolved, say exactly which experiment failed to distinguish
it. Separate source-proven facts, associations, causal interventions and native
benchmark outcomes. Never infer speedup from sparsity or noninferiority from
nonsignificance. Do not promise that improved dense fidelity must beat BLASST.

Before hand-back independently recompute score/work joins and hashes, verify
every shard and scope marker, audit prior-file integrity and privacy, and
write the reviewable report. Preserve all negative attempts. Update root
`HANDOFF.md`, append decisions, and add results-ledger entries only for complete
protocol-identified panels. Do not edit historical summaries to reflect new arms.

## 11. Ownership and final reservation disposition

The worker owns monitoring through execution, scoring and its final audit/report.
If it finishes and no further compute is scheduled, release via the tested tool
only after those steps, verify restored prior compute mode and no owned compute
clients, and record the receipt. The main agent's later review can be CPU-only.
If handing over an unfinished experiment, keep the reservation and health
monitor live, transfer ownership/status explicitly, and do not claim completion.

Do not commit/push raw private artifacts. A frozen execution spec must be
committed before generation, with only explicit intended paths staged. No
remote push is requested by this handoff. Preserve existing documentation edits.

## 12. Worker hand-back checklist

- [ ] Read current instructions/state and verified all baseline identities.
- [ ] Recorded live GPU/process/reservation preflight and ownership.
- [ ] Frozen diagnostic/spec/source and complete qualified observation/replay gates.
- [ ] Diagnosed online value projection, recurrence, normalization, allocation and reuse.
- [ ] Diagnosed C-gate actual event history and query identity versus scalar/permuted controls.
- [ ] Completed native continuations and focused accuracy on failures and successes.
- [ ] Recorded candidate choices before full panels; preserved negative outcomes.
- [ ] Completed chosen online/gate AIME 90 and HumanEval 164 panels, or documented exact blockers.
- [ ] Completed independent full-information D128 AIME 90 and HumanEval 164 panels, or documented exact blockers.
- [ ] Official scoring, shard/count joins, source/scorer/fairness/privacy/history audits complete.
- [ ] Updated the status/log below and linked final reviewable artifacts.
- [ ] Reservation released with receipt, or explicitly handed over live with monitoring.

## 13. Mutable worker status and append-only hand-back log

Update this section as work progresses. Do not rewrite sections1-12 after the
execution spec is frozen; put material changes in dated amendments and new
protocol/attempt bindings. Keep a copy/hash of the initial handoff in the first
attempt. This mutable document itself is not a substitute for frozen protocols.

```text
Last updated UTC: 2026-11-10 (handoff preparation)
Worker identity: unassigned
Status: ready for external worker; no execution started
Working branch / source commit: multi-models / ccf1027d (verify before work)
Online study root: not created beyond this handoff directory
Independent full-D study root: not created
Frozen spec / binding: pending
Reservation path / UUID / owner / health log: none acquired by preparing agent
Current process and verified start time: none launched by preparing agent
Completed stages / qualified gates: source review and historical offline evidence only
Current uncertainty / next action: reproduce controls and establish causal observation
Chosen online refinements and rationale: pending diagnostic evidence
Full-information value dimension: D128 required
Completed / failed / cancelled / pending cells: no new generation
Final report / tables / scored records: pending
Audit / completion / resource release receipts: pending
Main-agent review requested: after worker completion
```

Append dated entries below containing commands/source bindings, substantive
findings, deviations, exact artifact paths and remaining work. At completion
provide a concise summary of what the main agent must verify, including any
unresolved causal claim, unmatched work comparison or runtime discrepancy.

### 2026-11-10 06:50 UTC — Worker stage A prepared

Worker `/root` has read sections1–12 and preserved the initial brief in
`attempt001/initial_worker_handoff.md`. Verified branch multi-models at
ccf1027d; preserved unrelated dirty HANDOFF/DECISIONS. H100 fresh preflight
idle0MiB/37C/DEFAULT, no peer process. New persistent reservation
`results/llada_online_v2_investigation_20261110/reservation/attempt001/`
is held; owned private MPS/keeper, automatic900shealth. Stage-A implementation
source85351284, spec `docs/LLADA_ONLINE_INVESTIGATION_20261110.md`;18focused
CPUtests pass. New genuine128-wide online and cumulative-bound kernels plus
read-only native event observers await CUDA and historical replay qualification.
No candidate choice, calibration or benchmark accuracy generated yet.
Model/input/history bindings in attempt001/protocol.json; no remote push.

### 2026-11-10 09:00 UTC — Replays pass; focused traces active

StageA passes40D128 CPU/CUDA mask/FP32consumer cases and30exact historical
native output/N/C/T/tile replays across all six controls on AIME02/04/16 and
HE0/99. Hooks preserve native AST; loop/T2T operations remain native. Source
85351284/bindingb13a3459; serialtrace coordinatorf29fc925. All36HEseed42
traces complete; AIME dense/allkept/BLASST complete33seed42traces, plainV2
active. No full candidate panel yet. All20layers sampled at firstcanvas
calls1–4 and first1K/4K/8K crossings, including sparse trajectories. QKV are
processed serially, not persisted; private per-row event traces retained.
Preliminary diagnostics show small full128-versusGaussian32 error changes
and raw/centered scale ratio~1.04–1.06; this is not causal exoneration.

Independent full128 direction selected prospectively in33da175d; separate
root `results/llada_full128_omission_20261110/attempt001/` bound before any
calibration/generation. It remains a global cumulative-bound selector with
fullD128 means/reference/residuals and originalFA4consumer. Online candidate
choices await finished traces/continuations. Continuation rule frozen in
a39d53e0: firstproposaldivergence,layer9,sham/reverse/natural/count-only matched
interventions. Hourly interactive checks plus durable900sreservation health.
No remote pushes, native sampler edits, or stopped-model expansion.

### 2026-11-10 11:05 UTC — Focused traces and first continuations complete

All102focusedseed42trace requests reproduce historical output hashes,N/C/T
andtiles exactly; covers dense/allkept/BLASST/plain/length/Cgate on11AIME+6HE.
`attempt001/trace_synthesis/attempt001/` has numeric diagnostics and first
proposal/executed divergence locators. Observer legacy-positive stable-run
rewrite events305AIME/1HE, versus325920/5536live-rowcalls; do not equate all
greedy/executed mismatches with incorrect accepted token history. Most are
still-masked predictions. Same-state true/scalar/permuted gate errors/masks
are close; no causal proof of useful query identity. Gaussian32/full128 errors
also close; raw/centered scale changes modest. No online promotion yet.

55firstdivergence layer9continuations complete,15shams exact. EveryAIME
intervention at that layer changes0tiles, so causality remains unidentified.
Preserve null results in continuations/attempt001. A separately frozen dynamic
firstdifferent-mask-layer rule (fefe67fe) is prepared ascontinuations/attempt002,
no answer-directed site search. Count-only per-head matches and reverse arms
retained. Not launched concurrently with other GPUwork.

Independent full128 focused calibration/generation active in its separate
root; no Gaussian projection,originalFA4. Reservationheld,900shealth.
Completed/full evaluation and finalcause/report remain pending.

### 2026-11-10 16:12 UTC — Native causal and focused evaluation findings

Dynamic continuations/attempt002 complete55requests,15exact shams. At first
differing mask layer, HE110 lengthV2->BLASST substitution repairs0->1with8
tilechanges; count-search version repairs too with3changes but only13/16heads
exact-count matched (25vs24total kept), so do not claim perfect matched-budget
causality. AIME02/04/16single-layer interventions did not repair answers.
Query scalar/permuted branches at firstdivergence produce0tilechanges; these
sites are insufficient to prove queryidentity useful/harmful. No claim of
rootcause or noninferiority. Natural continuation work differs and is recorded.

Independent full128focused:16/33AIME at48.73%SP,3/6HE at52.69%SP; prior
brief outcome-informed cohorts, not heldout. Fullchoice frozend14beb14with
unchanged countthresholds. Jointlength+retained andscalarhistory gate selected
prospectively93b83346/boundacf84599; source/evaluator9ffa757b. Online fullD
andcentered-scale not promoted (small sampled effect, no causal repair);
execution-reset Q1 not promoted because positive-stable rewrite events alone
do not establish consequential harm. Currentjoint focusedAIME32/33,scalar
next. At most2onlinecandidates, no new formula tuning.

Math audit/attempt001failedFP32near-unit-mass identity tolerance3e-5by3.86e-5
onconstantvalues; preserved. IndependentFP64normalized identity/bound40cases
passesattempt002. This changes audit reference only, not native thresholds,
selector,statistics,FA4consumer or.004consumer gate. No exact-arithmetic claim
about extremeFP32near-totalomission. Reservationheld; oneGPUworker and900s
automatichealth, hourly interactive checks. Fullpanels/report/audits pending.

### 2026-11-10 20:17 UTC — Focused results and full evaluation decisions

Focused117candidate requests complete: jointlength-retained6/6HE,10/33AIME
at50.42/48.11%SP; scalarhistory5/6HE,12/33AIME at51.33/44.91%SP; independent
D1283/6HE,16/33AIME at52.69/48.73%SP. Countcalibrations use only original
sixIDs,max8points; finaldrift retained. None is heldout confirmation. Full
choices frozend14beb14(D128),4b22dfc4(joint),9fb5d1d6(scalar)before fullaccuracy.
No formulas or thresholds changed after scores. IndependentfullHEcomplete,
fullAIME21/90active. Online fullHE/AIMEbotharms wait serially behindD128.

Dynamic55continuations complete: HE110singlelayerrepair discussed above,
noAIME02/04/16repair. CountmatchedHErepair only13/16headexact,25vs24tiles;
this limitation must remain. Scalar/permutation probes0tilechanges at tested
firstdivergence sites. Need later-sensitive sites for causal queryidentity,
not an assertion of equivalence. Source-proven mismatch is distinct from
accuracy cause. All earlierfailed/nullattempts preserved.

D128memory reached~75GBat20:16UTC,42C,33%GPU, noallocationfailure yet. Do not
changefrozenkernelmidpanel. Reservation900shealth persists; nootherGPUclients.
Nativeevent/rawprivate traces ignored, sanitizedsummary only. Full online
evaluation, audits,report, docsandfinalhandoff stillpending.

### 2026-11-11 05:25 UTC — Full D128/joint online panels complete

Independentfull128 official fullHE135/164at48.86%,AIME32/90at49.52%;
N/request28.95/1496.63,N/C3.426/8.362,T/request239.96/5700.88. AIME1cap.
ComparedBLASST AIME-1.11ppCI[-16.67,+14.44],HE+4.27pp[-1.22,+9.76];
not general superiority/noninferiority. FullD128 restoresAIME16all3seeds,
but02/04remain0/3each;06/08remain3/3. This is not a causal explanation.

Jointlength+retainedfullHE131/164at48.95%,AIME28/90at49.38%,official
analysis/attempt001initscandidate root. AIME16remains0/3,02zero,04one;
06/08all3successes. Thus combiningdenominator/lengthdoesnotrepaircritical
loss16orBLASSTbeneficialdepartures02/04. Native trajectories and work differ.
ScalarhistoryfullHEgenerationcomplete,AIME23/90active; report/audits/release
await itscompletion. No method/threshold change during full panels.

Need final source/shard/private/scorer/history audit, complete aggregate
report with pairedintervals, gate/query limitations, all negative results,
and resource release. The task remains active; reservationheld900shealth.


### 2026-11-11 09:45 UTC — Selected panels audited; close diagnostic coverage before hand-back

All three chosen candidates complete full HE164/AIME90 plus focused6/33:
fullD128135/32, jointlength-retained131/28, scalarhistory135/21 (HE/AIME).
All six new full cells48–52%SP. Independent audit03e97752 rescored879requests,
96shards,1492historical hashes, nativecount/allocation/source/private joins,
zero score differences. Audit attempt001 covers102traces,110continuations,
30exactshams; health105checks, maxgap900.421s, no driver-failure strings.
Report/table creation under publication/attempt001; no final completion yet.

Final coverage review found planned4K native intervention and actual weighted
risk-voting rows were missing (old critical_row_error usedmaxweight, not
maxrisk). Added bounded new protocols, **without changing full panels or
thresholds**: continuations/attempt003(6d7419e3),24branches: four reachable4K
policy sites×sham/natural/countsearch plus four firstnonuniform-historyrefresh
sites×sham/scalar/permuted. Six of ten planned AIME4K sites are unreached by
native outputs, explicitly recorded; no extension of native stopping.
Matched_probe/attempt002(6bfda0a1),five replayrequests on06/16andHE99/110gate
plus02length, exactcount conditional operatorerror/mass versusBLASST,
held/freshsamecount and actual weighted-risk voting recurrence parity.
Attempt001 superseded before model generation when exactprompt/generated
position accounting was added; frozen original protocol restored/preserved.
CPU report supplement failed tuple/list concatenation before outputs;
failure retained, corrected supplement_attempt002 complete. No numerical
selector/source change, no new candidate promotion. One GPUworker; queue
waits serially. Reservationheld, automatic900shealth; hourlymanual checks.
Main-agent finalreview, closingdiagnostic audit and resource release pending.


### 2026-11-11 10:26 UTC — Completed evidence hand-back; closing report ready

All selected native panels complete, officialscore and independent audits pass.
Reviewable report: publication/attempt001/README.md;20method/task rows in
results.csv/summary.json; paired_all, fixedpromptterciles, mandatory/optional
work in supplement_attempt002. Fullscoredrecords in the three candidate
analysis/attempt001 roots; no rawtext/prompts/gold/tokens in public artifacts.
Online jointHE131/164,AIME28/90; scalargateHE135,AIME21; separateD128HE135,
AIME32, all sixfullSP48–52%. Exact thresholds/calibration/focused misses,
N/C/T/EOS/caps, physicalwork/discovery/instrumentedseconds allreported.

Additional continuationattempt00324branchescomplete,8exactshams. At4K,
length02remainswrong,06correct;reverseBLASST02/04staycorrect, despite many
changedtiles. Sixplanned4Ksitesnotreached,notforced. LatergateHE110permutation
repairs0->1with2tilechanges,58->56kept,14/16headsexact,relL2.04533;scalar
stayswrong. HE99stayswrong,AIME16wrong,06correct. These are order/query
sensitivityexamples, not a deployedfixor exactmatched-budgetproof.

Matched_probe/attempt002fivehistoricalreplaysexact. Actualweightedriskvoters
(parityall57states)change395/6480decisions,141/5088AIME,254/1392HE.
CountmatchednontrivialheadmeanlengtherrorAIME.013988vsBLASST.014160(105heads),
HE.031291vs.031459(216); retainedHE.032431vs.032253(225). Smallselected
subsetsandunattainablecountsexcluded;noaccuracyinference. Held/freshmatched
HEerrornotuniformlyworsewhenheld;noattainableAIMEnontrivialmatchesinprobe.
Exactprompt/generated/currentpositionclassificationonlyfiveprobe requests;
fullpanelsretainrelativeKVthirds. This gap is disclosed, not called complete
per-tokenpositioncoverage.

Closingaudit641029e0:134continuationsindependentlyrescored,38shamsexact,
5extrareplays,632publicJSONprivacychecked,1492historicalhashesunchanged;
originalbriefsections1–12unchanged. Native sampler remains T2T/loop/edits,
notmonotone. Execution-historyreset, centerednorm, onlineD128 andeverycall
refreshnativearmsnotpromoted; exactAIME02/04/16causeunresolved. Earlier
layer9nulls,13/16headHErepair,FP32neartotalmassmathfailure andCPUreport
failurepreserved. FP64mathreferencepassdoesnotrelaxFA4.004consumer gate.

Supervisor should verify independentaudit/closingaudit, source/candidate/full
choicesandtheattentionconsumerpath; do notinfer generalmethodsuperiority,
projectionexoneration, queryidentityequivalence, orspeedup. Main-agentreview
is CPU-only; no more compute scheduled. Reservation release follows the
finalreport/docs/privacygate and will be appended with live verification.


### 2026-11-11 10:28 UTC — Final disposition and supervisor return

All execution/scoring/reporting work is stopped. Released via testedtoolafter
finishedreport/audits persection11; liveverifiedDEFAULTmode,0MiB,noGPUclients,
ownedMPS/keepergone. Receipt publication/attempt001/resource_release.json;
reservation/attempt001/released.json. No commit/push ofprivateinputs/rawtext;
no remotepush. Main-agent scientific review remains pending; GPUreviewnotneeded.

Hand-back checklist (section12originalremainsunchanged): identities/preflight,
freeze/replay/masks/consumer,threechosenfull+focusedpanels,officialscores,
source/shard/privacy/historychecks andresource release complete. Diagnoses are
bounded rather than claimedrootcauses: projection/normalization/commonstate
associationmeasured; laternativeinterventionsandactualriskvotersadded;
fullpanel exactprompt/generatedsplit andnativeR1causalarmnotdone. These are
explicitcoverage/interpretationlimits,notmissinggenerationpanels orhidden
approval. No further experiments authorizedbythiscompletionreceipt.

Supervisor review priority:
1. Read publication/attempt001/README.md andmatched_errors/continuation_results
   inclHE110unequal-countrepair andAIMEunrepairedcases.
2. Check final_audit/attempt001,closing_audit/attempt001 andcandidateprotocol/
   fullchoice/calibrationbindings; allhistoricalresults preserved.
3. Treat joint/scalarnegativefindingsandseparateD128cost/accuracyhonestly;
   no claim of proven02/04cause,queryidentityequivalence,speedupornoninferiority.
