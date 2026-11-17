# DiffusionGemma LongBench v2: full 503-item evaluation and kernel optimization

Assignment prepared 2026-11-17. This is a prospective worker contract, not a
completed experiment or a frozen generation protocol. User authorization:
evaluate all 503 LongBench v2 problems with the existing fresh Gemma methods,
use K8192 (128 optional prefix KV64 tiles) plus mandatory current support for
fixed-budget mass ranking, repair long-context
integration, and optimize measured end-to-end performance before full evaluation.
No GPU-hour ceiling. Preserve all historical campaigns, including failures and
stopped scopes. The worker owns implementation, qualification, optimization,
calibration, full generation, timing, scoring, audits and hand-back.

Worker entry point:
`results/diffusiongemma_longbench503_k8192_20261117/WORKER_HANDOFF.md`.
Copy-paste dispatch message: `MESSAGE_TO_WORKER.md` in the same directory.

User clarification, 2026-11-17: complete the full503 mass-ranking reference
first, obtain its actual sparsity and results, then calibrate and evaluate
threshold-based methods to that achieved sparsity (e.g.85% only if measured).
The previous total128-including-mandatory assignment is superseded; archived
preparation files are under `preparation_history/revision001/`. No LongBench
generation occurred under that earlier assignment.

## 1. Read, verify and isolate

Read AGENTS.md, the current HANDOFF.md, docs/GPU_RESERVATION.md, then:

- `results/diffusiongemma_longbench_readiness_20261117/attempt001/README.md`;
- `results/diffusiongemma_supervisor_review_20261117/attempt001/README.md`;
- completed `results/diffusiongemma_fresh_methods_20261113/attempt004/`
  protocol, final marker, worker handoff, report and publication manifest;
- `results/diffusiongemma_fresh_methods_20261113/WORKER_HANDOFF.md` for equations;
- the separate live prefix/dense-refresh campaign's handoff and release state.

Preparation HEAD is `2f5a3292` on `multi-models`; completed reference commit is
`d752f667`. Verify live HEAD/status rather than assuming either remains current.
Record hashes of protected sources/results, current dirty files and run markers.
Create new sources, e.g. `experiments/diffusiongemma_longbench_20261117/`, and
new scripts/tests. Never modify a source bound to a completed or running panel.
Use new zero-padded attempt directories under the assigned result root.

The user now requests existing methods: reuse the audited fresh November 13
implementation and independently written mathematical oracles. Preserve its
independence from older project sparse implementations. Native vLLM/model,
upstream FA4/CUDA/Triton, benchmark/scorer and reservation infrastructure are
allowed. Do not import October sparse modules indirectly through old runners.
Inspect neutral benchmark/scorer helpers for side effects. Credit Yuhan's
inherited reuse/mass lineage and Junyu's value/query-protection families.

## 2. Resource ownership and active work

At preparation, another authorized task is active:
`results/diffusiongemma_prefix_dense_refresh_20261117/` (AIME/HumanEval).
Its reservation is `reservation/attempt001`; it intentionally remains held
through its own final review. A live host-side check confirmed its owner and
compute worker, EXCLUSIVE_PROCESS/MPS, approximately 58.7 GB allocated and
76% GPU utilization. This is a point-in-time observation, not a PID kill list.

Begin CPU preparation in isolated files now. Do not interrupt that task, share
its computational slot, attach to its private MPS service, or release its lease.
Before any CUDA work, verify its release/authorized handover and actual device
health/process state. A completion marker alone does not authorize releasing
another owner's reservation. If the other task remains held for review, report
the resource dependency and continue independent CPU work.

Then acquire a new UUID lock/exclusive-process/private-MPS reservation using
the tested `scripts/gpu_reservation.py` and pinned interpreter. Hold it through
coding/compilation/idle gaps, all arms, final validation and worker reporting.
One computational worker at a time; log nvidia-smi health every 900 seconds,
including process identities, utilization, memory, temperature, Xid/ECC state
and progress. Poll long GPU jobs on that cadence, not in a busy loop. Bind MPS
owner/runtime to the attempt; after a crash/reacquisition, use a new attempt
and exact within-path replay before resuming missing shards. Release only the
owned reservation after worker completion/audits/reporting, or explicit user
stop; preserve supervisor CPU review as a separate later step. Record restored
prior compute mode, owned-process exit and a fresh GPU status receipt.

## 3. Primary benchmark protocol

| Property | Primary contract |
|---|---|
| Model | google/diffusiongemma-26B-A4B-it, revision f7f5b7f5fa82ffc52addd066915886d497f5517b |
| Data | All 503 official LongBench v2 IDs: 180 Short, 215 Medium, 108 Long |
| Dataset pin | THUDM/LongBench-v2 revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 |
| Dataset SHA256 | 15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2 |
| Official code pin | reference/LongBench at 2e00731f8d0bff23dc4325161044d0ed8af94c1e |
| Prompt | Official zero-shot template; Gemma chat wrapper with explicit enable_thinking=True; no additional CoT extraction forward |
| Seed | Panel seed 42, frozen SHA-derived per-question RNG law from the fresh campaign, suite longbench_v2 |
| Output | 8192 generated tokens, including thinking; unchanged native stopping/EOS |
| Context | 131072 total runtime tokens for every arm; tokenizer/template/output/canvas headroom included |
| Native decode | BF16, batch 1, canvas256, max48 calls/canvas, unchanged proposal/acceptance/re-noising/self-conditioning/temperature/stopping |
| Sparse scope | GLOBAL layers 5/11/17/23/29 only; D512, 16 Q heads/2 KV heads; Q128/KV64 per-head decisions |
| Dense scope | All 25 LOCAL layers, prompt prefill and committed-canvas encoding |
| Reuse | Refresh calls 1/5/9/...; current mask consumed on refresh; hold three calls; reset per canvas/request; no sticky retention/carry |
| Runtime | Pinned torch2.13.0/vLLM0.30.0/Triton3.7.1/transformers5.12.1; graph-preserving backend=eager/custom_ops=all; native FA4 with persistent-int32 mask fix |

The cohort change from the readiness recommendation is explicitly **503, not
395**. The default 131072-token experimental limit and thinking/8192 policy
continue that recommendation; they are stated design choices, not model limits.
Pinned text metadata allows 262144 positions, but this task does not silently
expand the runtime to 256K or reduce it below 128K for difficult arms. If a
common 128K configuration proves infeasible after memory repairs, preserve
evidence and obtain a protocol decision before reducing context or dropping a
method. Do not silently substitute the earlier LLaDA/TraDo 128-output-token run.

Middle-truncate overlength user content by retaining its tokenized beginning
and end, then rebuild the intact chat wrapper. Reserve 8192 output tokens plus
512 tokens (two full canvases) for native canvas/lookahead headroom initially;
verify the bound from actual scheduler behavior before freezing. Record both
the experiment's declared total limit and actual prompt ceiling. Verify final
encoded inputs at generation. Keep every ID, including truncated examples;
record original/retained lengths, input hashes and truncation flags privately
or sanitized as appropriate. Short/Medium/Long are official word-length labels,
not token-cap guarantees. Report their results separately, and also actual
token-length and truncated/untruncated slices. Full503 with truncation is not
untruncated 2M-word evaluation.

Use canonical tokenizer decoding of immutable output IDs, preserving channel
markers. Extract Gemma's final response, then apply the pinned official answer
extractor and aggregation. Never search the thought channel for a provisional
answer. Unparsed/no-final/capped responses remain in the denominator; a capped
response with a valid final answer is judged by the official rule. A system
failure gets a preserved failed attempt and controlled rerun, never an invented
wrong answer or dropped item. No gold/correctness enters optimization/calibration.

## 4. Arms and exact method identity

Evaluate nine primary arms x 503 requests = **4527 scored primary requests**:

| Arm identifier | Definition |
|---|---|
| dense_full_native_fix51994 | Corrected native FULL, headline latency/accuracy control |
| dense_piecewise_native | Native PIECEWISE substrate control |
| allkept_global_sparse_consumer | Every legal tile through the final optimized common D512 sparse consumer |
| mass_prefix_k8192_r4 | V31 mass ranking,128 optional prefix KV64 tiles plus mandatory current/boundary support |
| v2_cti_r4 | Gaussian32 online value risk and preserve-mass selector recurrence |
| blasst_cti_r4 | Ordered running-maximum BLASST with current initialization and context law |
| v2_cti_length_r4 | V2 risk with threshold theta*256/L |
| v2_cti_cgate_r4 | Native causal C-gate on V2 row risk before Q128 max |
| cumulative_d512_r4 | Full-dimensional full-information cumulative-bound selector |

For V31, let E be the eligible tile set, M its mandatory subset and P=E\M
the eligible optional prefix tiles. Retain `|M| + min(128, |P|)` tiles total:
every mandatory tile plus the top128 optional prefix tiles, or all optional
tiles when fewer exist. Optional tiles end at or before current_start; mixed
current/prefix boundary tiles belong to M and do not consume prefix quota.
Rank full-softmax attention mass by max over valid rows, with stable ascending
tile-index ties. K counts optional prefix tokens:8192/64=128, not8192 tiles.
All current/boundary support is additional. Keep zero-support/nonfinite fallback
behavior explicit and count any resulting quota exception separately.

The separate running AIME/HumanEval prefix study uses the same additional-
mandatory budget convention but also uses dense refresh. Do not inherit that
refresh change: this campaign consumes the selected sparse support on refresh
and held calls as frozen in section3.

For four/five mandatory tiles, illustrative consumer sparsity is about
74.0–74.2% at L32768,87.0–87.1% at L65536,93.5–93.6% at L131072. These are
geometry examples, not calibration targets. Obtain actual full503 V31 counts
first; its pooled achieved sparsity is the target for all adaptive methods.

Keep the original fresh equations, projection matrices/seeds and normalization:
V2 compares `alpha*norm(mu_projected-running_state)/nu`, retains threshold ties,
initializes all current tiles before scanning oldest-to-newest prefix tiles,
and advances mass even for skipped tiles. BLASST uses
`tile_max-seen_max >= log_kappa-log(L)`, updating seen_max for valid skipped
tiles too. No prior row support means retaining its first valid prefix tile.
C-gate uses prior completed native acceptance/re-noising/top1/confidence,
beta3/tau2.5/gamma0.65, first/reset weight4 and canvas resets.

All methods return ordinary full-D512 attention on retained support on BOTH
refresh and reuse. V2 preserve-mass is selector state, not a refresh-only output
correction. Cumulative D512 computes the full reference o and each full-D512
tile mean mu, orders by max-row `p_j*norm(mu_j-o)/nu`, and greedily discards
only while all valid rows satisfy the cumulative omitted-cost / retained-mass
bound; preserve stable ordering, mandatory support, finite checks and ties.
Do not replace full D512 by a projection to save memory.

## 5. Required fixes and performance engineering before full evaluation

First profile representative native states using the completed campaign's
sanitized findings and newly captured long-context states. Prior results are
not a speedup baseline: five sparse layers, full-KV gathers on every call,
extra discovery QK/PV, giant D512 intermediates, unnecessary value reductions
for mass/BLASST, and Python/allocation/audit overhead explain substantial costs.
On one old AIME timing item FULL was9.413s versus V2 13.950s and BLASST11.184s;
those were limited-request measurements, not full-panel clean latency.

Required C-gate correction:

- Native partial canvases are padded to256 sampler rows; the old observer
  stores all256, while weights(n) asserts n real rows. CPU reproduction passes
  n256 and fails n128/255. In the new adapter, bind real row coordinates/length
  before observing, exclude padded rows from gate history and audit counters,
  and reset/invalidate history on coordinate changes. Preserve exact native
  sampler outputs, entropy computation and first/reset weight4. Test non-full
  canvases even when the benchmark's prompt headroom avoids them. No EOS fix.

Required D512 memory correction:

- Full tile means occupy16GiB at128K, with similarly sized temporaries. Replace
  materialization by exact full-dimensional chunked/streamed reductions: obtain
  stable global normalization/full output, compute bounded-size tile means and
  costs, retain only scalar per-row masses/costs and ordering state, then run
  the original greedy bound. Use an explicit multi-pass design if necessary;
  count all discovery QK/PV passes. Preserve numerical contract/ties; no dense
  [Q,K] or [H,Q,J,512] persistent allocation. Bound peak workspace and reuse it.

Prioritize these kernel changes in the new namespace:

1. **True sparse held calls.** Consume retained lists directly from native
   paged KV, or pack only selected support. Do not gather/copy every prefix
   tile and call that skipped memory traffic. Skipped tiles must avoid consumer
   QK/PV; count tile/key reads and any duplication across GQA query heads. Cache
   lists/layout work and refresh only when the map/geometry changes. Current
   canvas K/V evolves every call; never use stale current values. If direct
   paged consumption cannot be qualified, retain and clearly account for the
   gather fallback while continuing performance work; no concealed savings.
2. **Reduce refresh cost.** Stream/fuse QK tile summaries, Gaussian32 PV, V2
   ordered recurrence and list emission where mathematically possible. Remove
   V projection/RMS work from mass/BLASST if unused. Avoid full stable sorting
   when an exact stable top128 selection is sufficient. Keep a separate exact
   retained-support output accumulator if fusing selection and consumption;
   the approximate selector running state cannot become the model output.
3. **Exploit cache invariance safely.** Within a canvas, committed prefix KV
   is fixed. Cache prefix projections and normalization sums by layer/KV head,
   refreshing the current/boundary portion every call/refresh as required.
   Extend/invalidate derived caches on commit, request, page recycling and
   native geometry changes. This may cache exact derived data across a commit;
   it must not carry a sparse mask across canvases or reuse stale values.
4. **Reduce host/launch traffic.** Preallocate/reuse workspaces and masks,
   avoid .item()/CPU mask transfers and host synchronization in inference,
   use qualified CUDA graphs where feasible, and remove audit-only reductions
   from clean timing. Record graph captures/JIT rather than assuming warmup.
5. **Hide latency where dependencies permit.** Benchmark asynchronous loads,
   pipeline stages, double buffering and safe producer/consumer overlap.
   Honor current-query/current-KV dependencies and CUDA stream events. Never
   speculate a mask using future native calls or overlap competing model
   workers. Profile the complete adapter, not only the fastest inner kernel.
6. **Keep the dense comparison strong.** Native FULL remains the headline.
   Use native FA4 unchanged elsewhere. A custom D512 consumer must be named
   honestly, including the prior failed upstream sparse-list partial-mask
   attempt. A repaired upstream path is allowed only after unchanged gates;
   use the chosen common consumer in all sparse/all-kept arms and refreeze its
   numerical identity. Do not weaken dense with unnecessary observers/copies.

Use common-state timings for refresh F, held H and native dense D, including
discovery, data movement, selection, compaction and consumption. For a full
four-call group compare `(F+3H)/4` with D; also weight by actual incomplete
groups and native calls/canvas. Show attention-module and full-request timing
separately. Longer contexts increase GLOBAL decode headroom but also increase
dense prefill; measure its share and the resulting Amdahl limit.

Engineering objective: real positive end-to-end improvement against corrected
FULL while reporting task quality honestly. Do not stop after a cosmetic
consumer microbenchmark win. Complete a documented profile/fix/reprofile pass
over the concrete bottlenecks above before the full accuracy panel. Select
implementations using correctness, memory and clean performance on prespecified
development states/requests only. A slow method is not dropped or replaced by
a changed algorithm to force a win. If improvements saturate or hardware
limits prevent a speedup, record the remaining cost and finish the authorized
benchmark with the best qualified implementation; do not promise a speedup
or declare one from sparsity, shorter answers, altered caps or altered stopping.

Do not silently switch to dense refresh, longer reuse, shared masks, different
precision/projection rank, dynamic query dropping or modified samplers. These
are algorithmic variants, not transparent kernel optimization. Preserve all
failed qualification/optimization attempts with their source identities.

## 6. Qualification gates and source freeze

Freeze the assignment/spec and commit only this task's sanitized sources/docs
before generation. No bulk staging, reset, peer-file edits or remote push.
Bind a development protocol before qualification/model diagnostics, then freeze
the final optimized sources/runtime/inputs, budget and calibration-selection
procedure before the Stage A reference panels. Freeze the reference-work target
after Stage A and each chosen scalar threshold before its Stage B panel. Any
source/runtime change after Stage A needs a new identity and matched reference
qualification; do not mix old-reference work with a changed numerical substrate.

Required checks:

- Focused CPU tests from equations: all selectors,128 optional-prefix quota
  plus additional mandatory support, short prefix, mixed-boundary tiles,
  stable ties, eligibility, invalid values, zero scale, projection
  RNG isolation, CTI and four-call/request/canvas lifecycle, partial C-gate
  real rows, native observer invariance, prompt budget and scorer extraction.
- Independent CPU/CUDA masks at representative32K/64K/128K lengths, plus tiny,
  partial-Q, non-KV64-aligned, no-current-support, tie and invalid-row cases.
  Use bounded-memory independent oracles; avoid reusing production logic.
- FP32/FP64 masked full-D512 attention against the exact selected support,
  all-kept/native tolerance (previous relative-L2 gate .004 is an outer limit,
  not permission to loosen after failures), rowwise/tail errors, paged-cache
  recycling, boundary mappings, and finite outputs. Preserve tight selector
  intermediate/mask checks. Explain any floating-point ordering amendment.
- Prove held-call skips with executed list/kernel counters and profiler traces,
  not zeros in a dense attention matrix. Verify selected/consumed map parity,
  all mandatory support, LOCAL zero skips and absence of hidden model forwards.
- Reproduce historical short-case FULL/PIECEWISE/all-kept outputs/counts with
  the original frozen path first. Then require deterministic cross-process
  replays within every new path at long contexts. Native/all-kept bit identity
  is not required (they differed historically); same-path repeatability is.
  If optimized floating arithmetic changes all-kept trajectories, publish this
  as a distinct consumer/runtime identity with fresh controls, quantify it,
  and never describe it as exact historical replay. Gate correctness before
  any final accuracy is examined.
- Capture/JIT warmup, peak-memory/stress tests at128K with actual model+cache+
  sampler, repeated canvas transitions and full output cap. Verify all nine
  arms fit the same frozen context/cache configuration. No per-method context
  reduction, opaque allocator-retry loops or silent lower precision.

Freeze source/model/tokenizer/template/package/scorer/GPU/MPS identities, source
and import manifests, private input hashes, native settings, warmup shapes,
arm definitions, consumer equations and per-path qualification receipts.

## 7. Reference first, then count-only calibration and adaptive panels

Required execution order after prelaunch fixes/optimization/qualification:

1. **Stage A:** complete all503 requests for native FULL, native PIECEWISE,
   all-kept and `mass_prefix_k8192_r4` (2012 primary requests). Complete their
   official scoring, work/coverage audits and clean timing. Obtain the baseline
   and mass-ranking results before any adaptive threshold search/full panel.
2. Bind an immutable `reference_work.json` to the503 mass records and their
   completion receipt. Let `S_ref = 1 - sum(global_kept)/sum(global_eligible)`
   over all503 primary requests, including mandatory support, refresh/held
   calls and any dense fallbacks. This consumer-work target is distinct from
   discovery work, optional-only sparsity and per-request mean sparsity.
3. **Stage B:** independently calibrate then run each of the five adaptive
   arms on all503 requests (2515 primary requests) at the measured S_ref.
   Use the fixed order V2, BLASST, length-V2, C-gate, cumulative D512. Complete
   each panel's audits and clean timing and retain its final drift.

Method qualification/profiling before Stage A may use synthetic/captured
states and prespecified unscored smoke requests. That is not permission for
early adaptive benchmark panels or threshold calibration. The calibration
program reads only the immutable reference counts, never reference accuracy,
which examples were correct, or raw answers. Generating/scoring Stage A first
does not authorize tuning methods from its accuracy. Freeze method definitions,
development IDs and parameter-search rules before Stage A.

Do not reuse the old approximately50% thresholds. Select six development
questions before any new generation: two per official length category at the
one-third/two-thirds ordered positions, sorted by original Gemma prompt token
length then ID. These are previously examined/transductive benchmark prompts;
disclose their IDs in sanitized manifests. Use seed42, the exact final prompt,
truncation and native output cap. Gold stays out of generation/calibration.

Extract these six questions' V31 reference counts from the completed Stage A
records; do not replace S_ref with a development-only mass estimate. For each
adaptive candidate use fixed category weights (180/2,215/2,108/2) when pooling
its small-sample counts, so the balanced sample approximates cohort composition.
Compare that estimate to the actual full503 S_ref. Report both weighted and
unweighted calibration counts and their sample uncertainty/representativeness.
Also save the reference's per-question and length-stratum sparsity for finer
fairness checks; matching the global target alone is not identical allocation.

For each of V2, BLASST, length-V2, C-gate and cumulative independently, run
at most10 scalar parameter candidates on the same six prompts. Use a frozen
two-sided logarithmic exploration/refinement rule, supporting nonmonotonic
native trajectories; never assume bisection is guaranteed. Record every trial
and count. Aim within2 percentage points of the measured full503 S_ref;
select the measured point closest to it, with deterministic candidate-order
ties. Use native log_kappa for BLASST; other parameters are positive, with
their own scales. Do not transfer thresholds between methods. A single scalar
per method remains the primary setting; length-V2 retains its named context law.

No gold, correctness, parseability, output length, latency, or benchmark score
may choose the threshold. Native tile counts necessarily depend on trajectories;
use only the frozen work objective. Do not run503 items per candidate. Freeze
each threshold before its adaptive primary generation. Report per-request and length-stratum
allocation, calibration misses and full-panel drift. Retain final misses
without accuracy-directed retuning or automatic repeat of the full panel.
Similar pooled sparsity does not imply matched per-request/state work.

## 8. Full evaluation, clean latency and measured work

Generate all503 items for every primary arm under the final source/runtime,
respecting the Stage A -> frozen reference-work -> Stage B order above.
Use immutable resumable shards with exact expected IDs and per-question seeds;
keep raw generations/token IDs/private tensors private. Do not reuse historical
AIME/HumanEval timings or other models' LongBench controls as current results.
Score each stage/arm only after its settings are frozen. Stage A results are
available before adaptive calibration, but only counts determine thresholds;
no accuracy-directed retries or method revisions based on Stage A outcomes.

This campaign must deliver **clean full-cohort end-to-end timings**, improving
on the earlier one-request timing samples. Default plan:

1. Within the required stages, complete per-request audit generation with N/C/T,
   physical tile/support/phase counters and source-bound output hashes.
2. Replay all503 requests once per completed arm in a separate warmed clean timing pass
   with audit/profiler stores disabled. Every timed replay must match its
   audit output hash, finish reason and N/C/T; verify mask/work parity through
   untimed post-request checks or an exact dedicated replay. Never include
   .cpu(), raw writing, tracing, scoring, JIT or capture in the timed span.
3. On a prespecified stratified latency subset (18 questions: six/category,
   token-length quantiles), collect at least three warmed timed repeats per
   arm to assess timing variability. Fix IDs before quality scoring. Rotate
   arm/shard order by a recorded schedule to limit thermal/order confounding;
   retain model/cache/warmup identity and one worker at a time.

The clean pass adds4527 replays, not4527 independent accuracy observations;
do not count them again in the accuracy denominator. If a rigorously qualified
single-pass low-overhead design replaces the separate replay, it must provide
equivalent complete work evidence, post-timing accounting and parity validation
and be frozen prospectively. Do not relabel instrumented generation time as
clean latency to save a pass.

Synchronize the GPU immediately outside each clean request timer. W includes
full prefill, native denoising, commit, routing, movement and model execution;
pretokenization/model loading/warmup/scoring are excluded and accounted
separately. Do not enable cross-request prefix reuse to reduce dense prefill.
Collect an instrumented/profile pass for S (denoising), prefill, commit,
attention modules and selector/consumer components; profiler time is separate
from clean W. Record actual capture/JIT counters and peak memory. CUDA request
spans include scheduling gaps; they are not GPU busy time.

Publish both `sum(W_dense)/sum(W_method)` over the503 matched requests and
paired per-question latency ratios/95% bootstrap intervals, plus medians/p95
and Short/Medium/Long/token-length/truncation strata. Ratios above1 mean
speedup. Distinguish matched-state operator speedups from full native request
speedups, which also reflect N/C/T changes. Pair accuracy differences by question
(503 clusters, one seed); no claim of seed robustness or noninferiority from
nonsignificance. Show accuracy and latency together, including failures/caps.

Required accounting per method/request and aggregates:

- official correct/N and accuracy; parsed/no-final/EOS/output-cap rates;
- total denoising calls N, started C, committed C, returned T (thinking
  included), N/request, C/request, T/request, pooled N/C,48-call-cap canvases;
- eligible/mandatory/optional/kept/skipped tiles and token pairs, per layer,
  query head/block, refresh/held, first/later canvases and context-length bin;
- logical Q128/KV64 opportunities versus actual consumer CTA geometry and
  executed QK/PV work, including dense fallbacks and boundary padding;
- selector discovery QK/PV passes and pairs, projections/reductions, data
  reads/gathers/packing, cached-list work, duplicates and peak workspace;
- dense LOCAL/prefill/commit work separately; combined denominator explicitly
  mapped/physical as appropriate; selected budget is not total-model savings;
- thresholds and effective ranges, calibration trials/target/miss/full drift;
- clean W, separate S/component timing where measured, resource worker elapsed
  time, GPU event spans and reservation duration without double counting.

## 9. Completion and hand-back

Before final reporting, independently rescore every primary answer from saved
IDs; verify source/model/scorer/prompt/seed/cap/runtime/arm identity, coverage,
shard joins, privacy, quotas, mandatory/reuse/LOCAL counts, timing parity and
historical-file hashes. Compare all503 rows, not just aggregate accuracy.
Keep failed/superseded attempts and explain any prospective source/runtime
amendments. No private inputs, gold, token IDs, raw completions or host secrets
in Git. Commit only sanitized task files; no remote push requested.

Deliver README.md, comprehensive CSV/Markdown tables, calibration/optimization
reports, machine-readable receipts and final_complete.json bound to hashes.
The kernel report must show old versus optimized common-state refresh/held
cost, memory, actual skipped work and clean full503 latency against FULL.
Explain remaining bottlenecks and quality tradeoffs plainly, even if the target
speedup is missed. Do not conceal slow or inaccurate methods.

Update the task WORKER_HANDOFF.md and worker_handoff.json with done/running/
remaining status, exact source/deploy/protocol/attempt paths, all preserved
failures, achieved counts and final resource release evidence. Update shared
HANDOFF/DECISIONS carefully without overwriting the other live task's entry;
ledger entries only after complete source-bound results. Notify the main agent
that supervisor scientific review remains separate from worker self-audits.

Stop/review only for unresolved correctness/reproducibility, unavailable
resource ownership, materially infeasible frozen context, or user stop. Routine
kernel engineering, new attempts and count-only calibration are authorized;
do not pause to request approval for each reversible fix. A speedup miss is a
result to analyze, not permission to alter the scientific comparison.
