# Worker handoff: fresh DiffusionGemma sparse-attention comparison

Prepared 2026-11-13 in `/home/exouser/ljy/dlm`, branch `multi-models`,
verified HEAD `7e254312`. Status: ready for worker pickup; no worker, model
generation, kernel implementation or GPU reservation launched by the preparing
agent. This is the assignment document, not an executed experiment.

## 1. User instruction and resolved choices

Return to DiffusionGemma and independently implement/evaluate:
**V31, V2-CTI, BLASST-CTI, length-adapted V2-CTI, C-gated V2-CTI, and a
full-dimensional cumulative-bound selector**, on AIME26 and HumanEval near
50% sparsity. Optimize and qualify kernels before final end-to-end evaluation.

The user explicitly resolved both implementation choices on 2026-11-13:

1. Write fresh sparse selectors and their custom kernels from mathematical
   definitions, **without reading or copying earlier sparse code**. The worker
   may inspect/reuse validated pinned native model/runtime infrastructure,
   upstream FlashAttention primitives, prompts, scorers and GPU-reservation
   infrastructure.
2. All six methods use **uniform four-call reuse, no sticky retention and no
   cross-canvas carry**. The old Gemma progress/sticky/carry lifecycle is not
   part of this experiment.

Use the established Gemma task settings unless native validation exposes a
material inconsistency: AIME 30 x seeds 42/43/44; HumanEval 164 x seed 42;
thinking enabled and 8192 new-token cap on both. Preserve the native sampler.
The approximately 50% target refers to **eligible GLOBAL denoising consumer
tiles, including mandatory current support**, not all-model attention or only
optional prefix tiles. Report all relevant denominators.

This instruction reopens DiffusionGemma **only for this new campaign**. The
2026-11-04 stop marker and all failed/partial/historical campaigns remain
immutable. Do not restart their coordinators or remove their guards. No
TraDo/LLaDA/UltraLLaDA/RULER/LongBench expansion is authorized here.

## 2. Independence boundary and provenance

Start from this mathematical brief, model metadata, official/native model and
sampler sources, pinned runtime APIs, and independent CPU references. Do not
open/import/copy previous project sparse selector/kernel implementations,
including older Gemma, V2/V31/BLASST/C-gate and the recent LLaDA cumulative
selector. Do not use Git history to recover them. Prior implementation-derived
tests are not an independent oracle. Write the new tests from the equations.

Permitted material:

- `AGENTS.md`, this handoff, setup/protocol metadata, model configuration,
  completion/scope markers and sanitized evidence identities.
- Native model/sampler/runtime, compiler, upstream FA4/CUDA/Triton APIs and
  source; official scorers, prepared benchmark inputs, model loading and GPU
  reservation infrastructure after checking their imports and side effects.
- Frozen dense receipts/output hashes for repeatability qualification.

If a reusable infrastructure module imports old sparse code, isolate the
necessary neutral interface or use native upstream APIs instead. Build fresh
adapter/routing code around that interface. Do not load historical sparse
modules implicitly through a convenience coordinator. Kernel optimization
uses new profiling evidence and upstream primitives, not old project kernels.

Record an allowlist/source-import manifest and a declaration of implementation
independence. This is fresh implementation, not a formal personnel clean-room
claim: prior method definitions and study history are known. Mathematical
lineage remains attributed: inherited Yuhan reuse/mass baseline and Junyu
value-direction routing/query protection, with new Gemma ports named separately.

Use a new namespace such as `experiments/diffusiongemma_fresh_20261113/` and
new scripts/tests. Existing dirty documentation and unrelated untracked results
must remain untouched. Do not bulk-stage/reset/clean. No remote push requested.

## 3. Architecture verified from the actual checkpoint metadata

Checkpoint: `google/diffusiongemma-26B-A4B-it`, revision
`f7f5b7f5fa82ffc52addd066915886d497f5517b`.

Cached metadata root (read-only):
`/home/exouser/.cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/f7f5b7f5fa82ffc52addd066915886d497f5517b/`.

`config.json` SHA256:
`13b11d2fe87302cc2332c64eb9eb4ac305d9b8a123ffe9c5cb5b1920fc70c506`.

| Property | Verified configuration / execution requirement |
|---|---|
| Model dtype | BF16 |
| Layers | 30; GLOBAL zero-based 5/11/17/23/29; other 25 LOCAL |
| GLOBAL attention | 16 query heads, 2 KV heads, head dimension 512 |
| LOCAL attention | 16 query heads, 8 KV heads, head dimension 256; window 1024 |
| Canvas | 256 tokens; usually two Q128 decision groups |
| Text context configuration | 262144 maximum positions; freeze actual runtime limit separately |
| Sparse scope |Only GLOBAL denoising; LOCAL, prefill and commit remain native dense |
| Tile geometry |Q128/KV64; per query head and physical Q block |
| Full-dimensional selector/consumer |**D512 on GLOBAL layers**, not the earlier LLaDA D128 |

A 256-token current canvas overlaps four KV64 tiles if aligned and potentially
five if unaligned. Determine mandatory support from **actual native coordinates
and valid-key masks**, not from “last tile” or a fixed count. Include the tile
containing the prefix/current boundary. Both Q groups may see the full valid
canvas under native bidirectional denoising; preserve actual mask semantics.

Inspect native source and live tensors to establish Q/K normalization, scaling,
RoPE, effective masks, cache layout and any K/V parameter tying or sharing.
Config alone does not prove that the post-transform attention K and V tensors
are numerically identical. Do not replace V by K or share their transformed
statistics without a native-source/tensor proof. The value selector must use
the same actual V tensor as the native attention output.

GQA maps eight GLOBAL query heads to each KV head. KV loads/projections may be
shared, but masks remain per query head/Q128 group. Do not silently collapse
selection to a KV-head mask. Account for repeated per-query-head physical work.

`generation_config.json` directly verifies max denoising steps 48, entropy
bound 0.1, confidence threshold 0.005, stability threshold 1, t_max 0.8/t_min 0.4.
Its default max_new_tokens 256 is a library default, **not** the study cap 8192.
EOS IDs differ between config and generation config: preserve the effective
native generation/tokenizer setup rather than hard-coding one EOS ID.

## 4. Runtime, data and dense controls

Use pinned vLLM/native DiffusionGemma on one H100. The existing interpreter
`/home/exouser/dyh/v31_env_20261005/bin/python` is a candidate; verify its live
library/build identities. Do not install into or modify shared environments.
If unavailable, document a separately pinned environment and qualify it.

Retain the exact DiffusionGemma dynamic-mask correction corresponding to
upstream PR #51994. Verify its behavior directly in native graph execution:
prefill/commit and denoising must not replay a frozen causal/bidirectional flag.
Read `docs/V31_BASELINE_ROOT_CAUSE_20261003.md` for the bug/setup record, not
older sparse implementation. Check native runtime sources and warm/cold
replays. Apply any needed integration correction freshly and bind it.

Prepare three fresh controls, on the same input/seed/model/runtime family:

1. `dense_full_native_fix51994`: corrected native FULL path, headline dense.
2. `dense_piecewise_native`: native PIECEWISE path matching sparse substrate
   where applicable; retain FULL/PIECEWISE distinction in the report.
3. `allkept_global_sparse_consumer`: same new GLOBAL adapter and D512 sparse
   consumer with all legal tiles retained; native dense elsewhere.

Six sparse methods plus three controls give 9 arms x 254 requests = **2286 final
requests**. Do not omit a control because another has similar accuracy. If
the runtime cannot support a planned graph mode, resolve and document before
freezing; do not rename an eager/PIECEWISE path as FULL.

Historical checkpoint/control metadata is evidence for identity, not a source
for sparse code. All final arms are fresh and mutually matched; old sparse
results may appear separately as history, not pooled into this campaign.

Prepared Gemma pools exist at:
`results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma/aime26/`
and the adjacent `humaneval/` directory. Inspect their schemas/manifests and
upstream data/scorer provenance; keep raw inputs private. Verify all 30 AIME
problem identities and 164 HumanEval IDs, prompts, thinking wrapper, tokenizer,
gold/tests and seed derivation. Preserve Gemma's prompts; do not substitute
LLaDA/TraDo wrappers. Freeze actual token counts and input hashes.

Study caps: 8192 new tokens for each task, thinking ON. Freeze exact prompt+
output runtime limits without truncation;8192 output does not imply 8192 total
context. The old aborted HE protocol's max_len 9216 is metadata to validate,
not permission to truncate long prompts or silently change the output cap.

The previous 2026-11-03/04 Gemma CTI attempt failed during path setup before
model loading or benchmark generation; it is not evidence of V2 accuracy.
Preserve `USER_SCOPE_CHANGE_20261104.json` in that root and create new attempts.

## 5. Common execution and physical budget

Use batch 1 and native adaptive denoising throughout. Number actual denoising
calls within a canvas starting at 1. Select at calls 1/5/9/... and use that mask
on the same call. Hold only the mask for the next three calls; attention uses
current Q/K/V. Reset at canvas boundaries, request boundaries, or any native
coordinate/mask invalidation. No cross-canvas carry, sticky scores, progress
trigger, hidden dense bootstrap call or extra model forward.

Mask changes across four calls are routing choices only. Keep proposal,
acceptance, re-noising, self-conditioning, temperature, EOS and native stopping
untouched. Preserve first-call gate maximum protection. If native integration
requires any exception, resolve before generation and give it an explicit name.

All selectors return an ordinary retained-support attention mask. Use the
same D512 masked consumer on refresh and held calls. V2's preserve-mass state
is a **routing surrogate**, not a refresh-only corrected output. Do not return
the projected running state as attention or introduce omitted-value residual
correction into the consumer. Full-information dense-reference computation is
discovery work, not a hidden dense model output.

For each head/Q128 group define legal eligible tiles E and mandatory tiles M
from native masks. Padding does not vote. Row support cannot be deleted.
Count physical query-head/Q128/KV64 tile opportunities, including mandatory
and any documented dense fallback calls; keep a separate token-pair count
for boundary padding. Report GLOBAL, LOCAL and total-model denominators,
prefill/commit separately. Fifty percent GLOBAL tile sparsity is not 50%
overall attention/FLOPs or end-to-end speedup.

## 6. Mathematical specifications — write independent implementations

For a query row i, tile j has actual native scaled/masked scores s_ik,
log mass ell_ij=log(sum_(k in j) exp(s_ik)), and attention-weighted mean mu_ij.
For V2 variants mu is computed from fixed Gaussian32 projected values; for
the cumulative method use all 512 dimensions. Native scaling/softcapping, if
applicable to attention, must be established from native runtime, not assumed
to be1/sqrt(D). Final logit softcapping is not automatically attention softcapping.

Use valid-key full-value RMS nu=sqrt(mean_k ||v_k||^2), per KV head, broadcast
to its query heads, unless existing native semantics require a documented
equivalent. Padding is excluded. Freeze safe zero-scale handling. Gaussian
matrices have shape 512x32 per layer/KV head, entries N(0,1/32), fixed private
generator seed 1729+layer identity; freeze matrix hashes and bank construction.
Projection RNG never touches the sampler stream. Reuse unchanged committed
value projections only if cache identity/invalidation is proven; refresh all
changed current-canvas values on selection calls.

### A. V31 mass-ranking port

Compute full-support tile mass p_ij=exp(ell_ij-logsumexp_j ell_ij). Rank each
optional tile by max over valid query rows p_ij. Keep M plus the highest-ranked
optional tiles up to k_total, with deterministic tile-ID ties.

Set k_total=min(|E|, max(|M|, floor(|E|/2+0.5))), inclusive of mandatory tiles.
Record rounding and mandatory-floor infeasibility. This is the fresh V31
mass-ranking selector with uniform r4; it is not the historical progress/
sticky/carry V31 implementation. No value projection needed.

### B. V2-CTI (Gaussian32, preserve-mass)

First retain **all** mandatory current tiles and combine them exactly in
projected attention space into initial per-row mass Z and normalized state o.
Use stable log masses, not overflowing unnormalized exponentials. A canonical
ascending-ID reduction over mandatory tiles is acceptable; freeze its order.
Then scan nonmandatory eligible prefix tiles oldest to newest, once each.

For each valid row, eta=Z_j/(Z+Z_j), rho=eta*||mu_j-o||/nu. Retain a physical
tile if any valid row lacks prior support or max_valid_row rho >= tau. Keep
ties. For a retained tile, update o=(1-eta)*o+eta*mu_j. For a skipped tile,
leave normalized o unchanged. Advance Z to Z+Z_j on **every** valid tile,
including skips. No mandatory tile is scanned twice. Invalid numerics force
safe retention of the affected physical unit; unsupported current rows retain
their first valid prefix support. This ordered recurrence is not top-k.

### C. BLASST-CTI (aggressive, inverse length)

Retain current tiles and initialize each row's seen maximum m from every
valid current tile. For optional prefix tiles oldest to newest compute tile
maximum a_j and skip only when the row has prior support and

    a_j - m < log(lambda(L)),       lambda(L)=exp(log_kappa)/L.

A physical tile may be skipped only if all valid rows satisfy the skip rule;
ties and missing row support retain it. Update m=max(m,a_j) for every valid
tile, even when skipped. L is current valid visible key count including
canvas, excluding cache padding. Allow lambda above 1; do not clip it. No
Gaussian/value computation. This CTI order-dependent variant is distinct
from original prefix-first BLASST.

### D. Length-adapted V2-CTI

Exactly B, with tau(L)=theta*256/L using the same L definition as C.
Only the threshold law changes; do not silently switch to retained-state
recurrence or add a confidence gate. The256 factor is a reference scale,
not a change in the native canvas. Calibrate theta independently.

### E. Native C-gated V2-CTI

Exactly B with a causal row weight applied **before** the Q128 maximum:
rho_weighted_i=w_i*rho_i. Use a constant calibrated tau; length adaptation
is a separate arm and must not be silently combined here.

First/reset call: w_i=4. After each native completed call, observe its actual
accepted/re-noised decisions, greedy top1 identity and the native processed
distribution's p_top1, then update for the next call:

    q <- .65*q + .35*renoised       (initial q=1)
    r <- 0 if top1 flips, else (r+1)*accepted   (initial r=0)
    u <- sqrt(1-p_top1)
    w <- 1 + 3*[1 - (1-exp(-r/2.5))*(1-q)*(1-u)]

Use real Gemma entropy-bound acceptance/re-noising; never use LLaDA's
previously-unmasked-or-M2T substitute. Confirm exact probability-processing
stage, masks and native RNG from upstream runtime. Weight uses only the prior
completed call, not current logits. Reset history on every canvas/request/
coordinate invalidation. Record accepted, re-noised, top1 flips, first/reset
counts, weight distribution and actual max-risk voting row. Do not confuse
max(weight) with the row maximizing weighted risk. Primary beta 3/tau 2.5/
gamma_q .65 remain fixed; independent count calibration controls routing tau.

### F. Full-dimensional cumulative omission-bound selector

Separate full-information method; use **D512** values throughout discovery,
reference, distances and error accumulator. No Gaussian sketch or lower-rank
substitution. From full-support tile p_j, mu_j and o_full=sum_j p_j*mu_j:

    o_kept-o_full = -sum_(j in S) p_j*(mu_j-o_full)/(1-P_S)
    ||o_kept-o_full|| <= sum_(j in S) p_j*||mu_j-o_full||/(1-P_S),
    P_S=sum_(j in S) p_j.

Initialize skipped set S empty, all legal support retained. Rank optional
tiles in increasing max_valid_row[p_j*||mu_j-o_full||/nu], stable tile-ID ties.
Skip a candidate only if all valid rows retain positive support and the
updated cumulative bound divided by nu is **strictly below epsilon**. Keep
equality and all mandatory current tiles. Continue examining candidates after
a rejection. Track stable masses; audit near-unit omitted mass and cancellation.

Sorting order is a heuristic, not a globally optimal subset solver. The bound
is for full-dimensional attention at the current refresh state in exact
arithmetic; neither floating-point execution, held steps, logits nor final
accuracy are certified by the formula. Use ordinary sparse output on all calls.
Report its extra D512 PV/reduction/sorting/memory work separately.

## 7. Efficiency work before full benchmark evaluation

The user explicitly requests kernel optimization before finals. Implement a
transparent correct baseline, profile it, optimize measured bottlenecks, and
freeze the qualified optimized implementation **before final calibration and
full benchmark generation**. Microbenchmarks alone are not native efficiency.

1. Build independent CPU FP64/FP32 references from section 6 and simple CUDA
   kernels. Establish correct native attention inputs/cache coordinates and
   all-kept behavior first. No optimization based on final accuracy.
2. Obtain representative native GLOBAL states on fixed small development
   requests: short/long inputs, first and later canvases, call1/history/held,
   aligned and unaligned boundaries. Keep tensors private. Include realistic
   D512/GQA/two-Q128 shapes; synthetic tests supplement native states.
3. Measure selector discovery, projection/full-value PV, scan/sort/compaction,
   D512 consumer, entire GLOBAL module and complete native request. Separate
   refresh from held calls. Inspect occupancy/register/shared-memory pressure,
   memory traffic, launch gaps and synchronization, using available profilers.
4. Candidate optimizations: asynchronous KV prefetch/double buffering; Hopper
   TMA/WGMMA and producer/consumer warp specialization where profiling supports
   it; KV-load sharing across GQA heads without sharing masks; fused QK/tile
   statistics; cached committed-prefix projections plus fresh current V;
   device-resident lists; avoid host-per-tile dispatch and dense mask materialization;
   bounded chunk scans and fewer launches; graph-compatible workspace reuse.
5. Hide only independent latency. V2's sequential o dependence cannot be
   parallelized by evaluating all decisions against stale states. BLASST's
   preceding-max semantics must survive a prefix-scan implementation. Cumulative
   bound needs a full reference and ordered admissions; pipeline its independent
   statistics, not future-dependent decisions. Extra QK/PV passes must be counted.
6. Use a real D512 sparse consumer via qualified upstream primitives or new
   custom code. A dense attention call with -inf masking is not physical sparse
   execution. If dimension decomposition is necessary, preserve a common softmax
   denominator across all 512 output dimensions; do not independently normalize
   D128 pieces. Validate the actual path and memory/access counters.
7. Requalify each selected optimization against the simple new reference at
   identical thresholds and inputs. Preserve selector masks, mandatory support,
   tie/order behavior and numerical/native replay requirements. Optimization
   choices use correctness and measured runtime only. Freeze a distinct arm
   if arithmetic changes materially alter masks or native decisions; do not
   overwrite the reference and call a changed method an optimization.
8. Final optimization receipt: reference versus optimized kernels, shape coverage,
   warmup/compile counts, p50/p95 latency, memory, launch/capture counters,
   masks/output errors and repeated native controls. Choose the best qualified
   schedule; a reliable negative speed result is acceptable. Do not continue
   an unbounded speculative optimization search or claim dense speedup from
   tile sparsity. Benchmark all methods with their qualified efficient paths.

Initial tile lengths should span mandatory-only geometry through the actual
maximum prompt + 8192 output contexts. D512 statistics can be large: process
bounded head/Q groups, reuse workspaces and avoid persistent full NxL scores.
Check peak device memory alongside PyTorch allocation under MPS. Do not reduce
the canvas/output cap or selector dimensions to avoid memory pressure.

## 8. Pre-generation gates and native reproducibility

- Freeze committed spec -> source/model/runtime/input/scorer identities ->
  attempt binding -> CPU/CUDA/operator/native qualification -> optimization
  qualification -> frozen final source -> count calibration -> full panels.
- CPU and independent CUDA mask tests: multiple current tiles; unaligned/partial
  canvas; invalid/padded rows and keys; GQA; ties; first valid support; thresholds
  zero/large; lambda below/equal/above1; different scan orders; chunk boundaries.
- Independent full-D512 masked attention comparison against the sparse consumer,
  FP32/FP64 scalar oracle for small cases and stable tiled reference for long
  cases. Freeze error tolerances from native dense/all-kept behavior before
  candidate tests. Record row tails/max as well as global norm; do not silently
  relax tolerances after failures. Exact discrete cases must obey specified ties.
- Full-dimensional cumulative identity/triangle-bound checks, including constant
  values, zero local-error/nonzero final-error examples, missing support,
  nearly-unit omitted mass and floating-point cancellation. Fail closed when
  support/numerics are unsafe; count fallbacks in benchmark sparsity.
- Ordinary GLOBAL consumer outputs on refresh/held both use current Q/K/V.
  Reuse masks only. All-kept tests prove no stale canvas V, wrong KV pages,
  causal-mask inversion, duplicate current contribution or GQA aliasing.
- Gate observation must preserve native sampler operations/RNG exactly, with
  event parity against the native accepted/re-noised masks. Verify prior-call
  ordering and reset behavior at every canvas, including early native stopping.
- Repeated same-arm dense/all-kept and sparse qualification requests must have
  reproducible output hashes, N/C/T and work. Historical dense identity replay
  is useful where exactly matched. Distinct dense/all-kept consumers need not
  be bit-identical to each other; quantify numerical/trajectory differences
  and retain separate controls rather than forcing false equivalence.
- Explicit layer receipts show only five GLOBAL layers sparse; LOCAL zero
  skips; prefill/commit dense. Confirm expected Q/K/V head dimensions in every
  attention route and actual sparse kernel dispatch.
- Warmup/autotune/capture before scored timed regions; assert capture/compile
  counters do not increase inside clean timing. No extra random draws in
  routing/observation. Freeze actual request seed derivation, not just labels.

Keep failures immutable and rebind repaired source in new attempts. Do not
repair native sampler math or change graph modes mid-panel. Private inputs,
raw generations, tokens, tensors, gold and credentials never enter Git.

## 9. Count-only calibration and final panels

Use six fixed prompt-length-stratified prompts per task, seed 42, frozen before
any new correctness score. Prefer existing validated development manifests if
their provenance matches. The old HE calibration IDs were 59/39/8/100/142/127;
verify identities, do not assume list positions are IDs. Freeze the AIME
six-ID manifest similarly. All cohorts are previously examined exploratory;
benchmark-derived calibration must be labeled transductive count-only.

V2, length-V2, C-gated V2, BLASST and cumulative-bound thresholds calibrate
independently for each task; none transfer across methods/tasks. Run the
small 6-request sample at native caps for at most 10 prespecified threshold
candidates, choose closest measured pooled GLOBAL sparsity to 50%, aim 48-52%.
Never run the full 90 AIME requests per calibration candidate. Do not choose
thresholds using gold, score, parseability or output length. Count-only search
must tolerate nonmonotonic online/native trajectories and retain all trials.

V31 uses the effective-context budget in section 6, with no answer-based tuning.
Mandatory current-canvas tiles can make 50% unattainable on short geometry:
report the ceiling and actual result. Online methods have the same mandatory
floor; do not make one method's current support optional to force a match.

Freeze selected thresholds and optimized source before final panels. Run each
of the 9 arms once on AIME 90 and HE 164. **Do not recalibrate from final-panel
accuracy or chase final sparsity with repeated full runs.** Retain misses,
identify unmatched comparisons and report calibration/full drift. Any later
count-only rematch would be a separately proposed result family.

Retain per-request/per-seed records and resumable immutable shards. Do not
select the best attempt after scoring or drop cap/failure cases. Native model
failures, scorer failures and infrastructure failures are distinct statuses.

## 10. Metrics, interpretation and final audit

Report official accuracy/full-credit/Nrequests; paired question-clustered 95%
intervals (three AIME seeds clustered by problem); all paired gains/losses.
Native trajectories: total denoising N, canvases C, output T; N/request,
C/request,T/request,N/C; accepted/re-noised events, EOS, output cap and native
denoising-cap counts. HumanEval: parse/syntax, entry point, substantive function,
docstring/stub diagnostics in addition to official functional correctness.

Work: GLOBAL/LOCAL eligible/kept/skipped physical tiles; overall denominator;
mandatory/optional, request, prompt-length strata, current KV bins, layer/head,
first/history/held, true prompt-only/mixed/generated-prefix/current positions.
Count unaligned current tiles and fallback/dense calls explicitly. Full benchmark
position summaries should be implemented now, not inferred from KV thirds later.

Discovery: QK pairs/passes, Gaussian projections or D512 PV inputs/reductions,
sort/scan/compaction work, cache refreshes and memory. Distinguish refresh
discovery from retained output work and held calls. Include calibration/qualification
and diagnostic resource use separately. Kernel/module/clean request timing,
instrumented timing and GPU allocation seconds have different meanings.

Provide an operator-quality diagnostic on common native states at comparable
physical counts: retained mass, full-D512 attention errors/tails, mask IoU,
held-versus-fresh sensitivity. Keep this separate from actual native accuracy;
an improved attention approximation can still alter reasoning adversely.
Do not assume old Gemma V2 failed for the same reason as LLaDA.

Before final reporting: independent official rescoring; complete shard/input/
seed/cap/scorer/runtime joins; source/kernel/layer receipts; recomputed physical
work and calibration choices; private-output hashes; historical-file integrity;
privacy/ignored/tracked checks. No superiority from a few selected examples,
noninferiority from nonsignificance, or speedup from sparsity alone.

## 11. GPU reservation, monitoring and hand-back

One H100 computational worker at a time. Check live device/process ownership
before acquisition, then hold the UUID lock + exclusive-process + private MPS
reservation per `docs/GPU_RESERVATION.md` throughout development/compilation/
calibration/generation/audit/reporting gaps. Inspect live nvidia-smi automatically
every 900 seconds; durable health/progress logs plus periodic human-readable
worker updates. Respect active peer reservations; no historical PID kill lists.
No GPU-hour restriction. Bind MPS and runtime identity to all controls/arms.

The main agent is preparing this document only and has not claimed the GPU is
currently idle. Verify immediately before worker launch. On interruption retain
failed attempts and transfer live reservation ownership explicitly. Release
only after all scheduled work, official scoring, audits and a reviewable report
are complete; verify prior compute mode restored and owned processes gone.

At completion update the mutable section below, root `HANDOFF.md`, append
decisions and complete-results ledger entries, and point the main agent to
report/tables/receipts. Preserve the original sections 1–11 in a hashed snapshot
before implementation; material changes get dated amendments/new protocols.
The main agent will review and independently analyze the worker's results.

## 12. Mutable worker status and hand-back log

```text
Last updated UTC: 2026-11-16 18:04
Status: COMPLETE; official scoring, independent audits, final report and resource release verified
Branch: multi-models
Frozen generation continuation: attempt004, protocolcec143c7; original qualified sparse/native sources unchanged
Primary results:18panels/2286requests;2166inherited+120continued;8exact new-owner replay gates
All HumanEval:9x164; all AIME26:9x90; no missing or duplicate final requests
Official independent rescore:2286primary+164superseded, zero correctness differences
Fairness/source/scorer/shard/privacy/history audits:pass;144logical primaryshards;816historical+492preserved files exact
Clean timing:18cells, each3timed repeats; outputs/N/C/T/physicalwork match; zero timed capture/JIT
Common-state diagnostics:97GLOBAL5states; conditional count-match coverage explicitly reported
Canonical scoring:checkpoint decode with special tokens retained; official extractors/scorers unchanged
Final report:attempt004/final_report/attempt003/README.md (prior report001/002 are formatting drafts)
Final evidence:attempt004/publication/attempt002/manifest.json,878sanitized files; attempt001 superseded for host-path redaction
Final audit:attempt004/publication_audit/attempt001/final_complete.json
Worker handoff:attempt004/worker_handoff.json; final marker:attempt004/final_complete.json
Reservation attempt003:RELEASED2026-11-16 18:02:11UTC; DEFAULT/0MiB/noGPUprocesses,zeroECC,lockavailable
All generation,postprocessing,scoring coordinators and owned keeper/MPS gone
No further worker execution pending; supervisor independent scientific review remains pending
```

Append dated progress, protocol amendments and final hand-back below. Include
all failed or unrun scope, optimization limits, unmatched sparsity, numerical
differences and unresolved interpretation issues. Do not describe planned
experiments as executed evidence.


### 2026-11-13 10:28 UTC — Worker takeover and native qualification

Verified multi-models at7e254312, idleH100/default/nopeerprocess. Heldnew
reservation/attempt001 via testedUUID/exclusive/privateMPS; holder997903,
900shealthautomatic. Initialbrief preserved/hash inattempt001/preflight.json.
Fresh mathematicalCPUoracles andnative-onlyintegration/probe committedb42ba88e;
newnamespace only. No previousprojectsparsecode opened/imported. Native
upstreamsource confirms GLOBALV!=postRoPEK; useactualV. StageAbinding
attempt001/protocol.json; nativeprobeactive(cap256qualificationonly,notfinal
8192). Allfinalpanels/calibration/kernelqualification/profilingstillpending.
UserV3massranking mapped explicitly tobriefV31massdefinition; nochange in
selectionformula. Existingdirtydocs/historicalfilespreserved; noremotepush.


### 2026-11-13 10:41 UTC — Native repeatability passed; kernel gates repairing discrete issues

NativePIECEWISEcap256two repeats match outputhashes andcallsequence;
geometryQ256x16x512,K/V256x2x512,pagedKV32tokens,scale1,softcap0,
causalpersistentint32,KnotnumericallyequalV. SevenfreshCPUequationtests pass.
CUDAattempts001argsortAPI,002finitepredicatecompile,003upstreamemptyfull
listcompile retained;attempt004passed40checksbutpartialQ131masspadding
NaNvote causedmaskmismatch. Fixedexplicitpaddingexclusion;attempt005active.
Noaccuracycalibration/fullpanelstarted. Nativeadapter18unscoredreplaygates
frozen0df21998; directnativeeb_mask/top1/probabilityextraoutputs preserve
samplerAST/RNG, awaitoutputparity. SixGiBKVcache bound fornextnativefamily
(afterinitial21.55GiBprobe) preservescontext12288/output8192; allfreshcontrols
willusethesamecachebinding. Countdevelopment6promptquantiles frozenbefore
anyscores indevelopment_manifest.json. Oldsampler/selectorimplementations
notimported. Reservationheld900shealth; freshownerreceiptclarifieslegacy
toollabel. Full2286requests,profile/optimization/audits/reportremainpending.


### 2026-11-13 10:46 UTC — Fresh consumer operator gate passed

53independentCPU/CUDAD512checks pass inqualification/kernels/attempt007,
unchanged.004relativeL2gate. FreshlistdrivenTritonconsumer common512softmax,
KV64,query16CTAs,onesharedmemorypipelinestage; physicalQ128maskstillperhead.
Attempt005currentupstreamFA4sparsebindingallkeptpassesbutpartialmask5.8%
error; preserveunresolvedbinding/upstreamfailure. Attempt006freshconsumer
defaultpipelinesharedmemory280576>232448; single-stage repairs without
tolerancechange. Nativeadapterattempts001/002supersededbeforegeneration;
attempt003sourcebound17a25126active18unscoredrequests. Firstactualnative
repeatcontrolswith/withoutobservation, thenallkept andeachsparsemethod.
PrivatecapturednativeQKVstatesforprofiling; noaccuracyselection. Final
sourceprofiling/optimization/calibration/fullpanelsstillpending. Lockheld.


### 2026-11-13 10:50 UTC — Native adapter gates pass; profiling active

Nativeadapterattempt00318requestsallnineconfigsrepeat exacthash/N/C/T/work.
Observednativevsunobservednativeexactoutput/N/C,ASTonlyextraoutputs with
realnativeeb_mask/top1/probability; noRNGadded. AllkeptvsnativeGLOBAL5relative
L2.000701,rowp95.001658,rowmax.006369 (globalgate.004unchanged), trajectories
differ;retainseparatecontrols. SixGiBcachefamily nativeunobservedN15 vs
initial21.55GiBprobeN10: do notreuseearlierprobeasnumericcontrol;allfinal
controls freshsame6GiBconfig. Native mayexecutea next-canvascallbefore
requestcompletion; N/Ccountsallactualcalls/startedcanvases, committedcount
alsoavailable, neverdropwork. Noaccuracygenerated. Profilecollector2d97962b
activeunscoredAIME29/HE127native8192caps;futureFULLpointer/capturegate
87c290e8queuedserially. GLOBALonly/mandatory5boundarytiles/r4replaypasses.
Optimization/calibration/final2286requestsstillpending; reservationheld.


### 2026-11-13 11:01 UTC — Profile-selected optimization and adversarial gates

Profile30nativeGLOBALstates477..8413keys (AIME29capped8192,HE1271420
tokens;unscored). Consumerrows32bitidenticalall30,median32/16CUDAevent
ratio.8250. Chosenpendingreplay: rows32,reusecompactlistsheldcalls, runtime
L/J/thresholdscalars reduceJITspecializations. Freshreferencesourceprivately
preserved; componenttimingsactive, noaccuracyused. FullDensegatepasses
repeatN10/outputhash,persistentint32pointerphase0/1,no2ndrequestcaptures.
Do notequateFULLandPIECEWISEtrajectories orpooltheircontrols.
Adversarialattempt001foundmissinginvalidmandatorymassguard; alsooracle
incorrectlyusedVinvalidityforvaluefreeBLASST. Source506cf1bdrepairsboth;
operatorattempt00853checks andadversarialattempt00224checks pass. Cgate
actualrisk-votingrowandweightaggregatesnowrecorded,notmaxweightproxy.
Kernelcomponentprofileandnative18requestoptimizedreplaystillpending;then
finalsourcefreeze andindependentcountcalibrations. Noofficialaccuracyyet.
Reservationheld900shealth. Allfailed/supersededattemptsretained.


### 2026-11-13 11:10 UTC — Cross-process native gate unresolved; finals held

Optimizednativeattempt004passesown18requestrepeatgates, butcross-version
referenceauditfailsincludingnative_unobservedanddensePIECEWISE (N12vs15),
so do notattributechanges tooptimizedsparsekernels orclaimoptimization
replayexact. Failurepreservedcross_reference_failure.json. Component
profiles8nativegeometriespassfreshreferenceexactstats/masks/consumer;median
consumer16+.compact.13270ms,32+.compact.10703ms,32reuse.07456ms;online
scan.08661ms,BLASST.06803ms,massrank.37026ms,cumulative.49746ms.
No full source selected. Twoidenticalnative-onlyworkerRNG/tensor probes
8b0679edrunningserially; firstcanvas/inputlogits/scaledlogits/RNGbefore/after
fingerprintsprivate/sanitizedhashes, no sparseimports. Needdistinguishnative
RNGstreamfrommodelnumericvariationbeforecalibration. Kernel/reference
NaNguardfailure/oraclecorrectionretained. No officialaccuracy/calibration
orfullpanelstarted. Reservationheld automatic900schecks; nopeerprocess.


### 2026-11-13 11:25 UTC — Native mismatch localized before sampling

Twoidenticalnative-onlyprocesses: sameinitialcanvasandCUDA RNGbeforefirst
sample, butfirstlogitsrelL2.129926,47/256greedyflips. Integration-onlynative
probealsochangesfirstlogitswithsameRNG; sparse routingnotinvolved. Two
layer/weightprobes:900loadedparameteredgehashes+FP64momentsidentical,
inputembeddingsexact,layer0attentionQ/K/V/outputexact. Firstdifference
atlayer1QprefillrelL2~5e-5, growsafterlayers; sourcebetweenattentionsis
nativefeedforward/MoE/residual. No random-weight/statecause established;
checkpointencoder/decoderlayerscalarvaluesallidentical.
Deterministicruntimeisolationfrozeninnative_rng/deterministic_plan.json:
PYTHONHASHSEED0/CUBLAS_WORKSPACE_CONFIG:4096:8,twoidenticalnative-only
processes; do notclaimsparseoptimizationparityorlaunchcalibrationyet.
Files/invariants/samplerunchanged; freshattemptsbeforeanymodelruns.
Reservationheld15minhealth. Fullstudyremainsauthorizedandactive.


### 2026-11-13 11:31 UTC — Deterministic BLAS/hash isolation negative

FixedPYTHONHASHSEED0/CUBLAS_WORKSPACE_CONFIG:4096:8 twofreshnativeworkers
stillfirstlogitsdifferwithsameRNG/inputcanvas; notsolvedbytheseenvpins.
Detailed900parameterfingerprintcomparisonzerochanges,layer0attentionexact,
firstlayer1Q5e-5relativeprefill and8e-5denoise;growsbylayer29. Native
FFNboundarytwo-workertraces10c0c82drunningtoisolateMLP/MoE/norm/output
operations. No pendingfinalcalibration/fullgenerationprocess. Reservation
continuesheldwithautomatic15minhealth; 2286finalrequestsnotyetstarted.


### 2026-11-13 11:35 UTC — Native diagnosis coverage and next bounded runtime test

FFNsubmodulePythonhookprobeproduces0capturesbecausecompileddecoderdirectly
bypasseshooks; emptycapturesnotparity. Markcoverage_gap.json, preserve.
Existingattentionbackendtracesvalidandlocatefirstdifferencebetweenlayer0
andlayer1. FixedBLASenvnegative. UpstreamVLLM_BATCH_INVARIANTdiagnostic
optionprospectivelyfrozene54611d4,twofreshworkersqueuedafterFFNworker.
Thisisnativekernelruntimeamendmentonly,nosampler/math/settingschange.
Ifselectedafterpassingreproducibility, allcontrolsandmethodsrequirefresh
requalificationundernewidentity; donotmixearlierprofiles/timingsasfinal.
15minH100checkhealthy41C~57.7GB,soleverifiedworkerplusownedkeeper/MPS.
Noaccuracy/calibration/fullpanelstarted. Reservationpersists.


### 2026-11-13 11:47 UTC — Disk incident preserved; eager evidence narrows compiled drift

Ownprivatecapturedlogits/tensorsfilledrootfilesystem. Activeeagerdiagnostic
failedbeforecompletion;preservepartialattempt/failure. Validfirstrequest26
FFNmodulefingerprintsandfirstlogitsmatchacrosseagerworkers; donotclaim
complete secondreplay. Migratedonlynewcampaignprivateleavestosecondary
ownedvolumeusingrsync-aHAX/checksumdryrunbeforeduplicatesremoval;original
absoluteprivatepathssymlinked,receiptprivate/storage_relocation001/002.
Historicalresultsunchanged. Reservationholder/keeper/MPSsurvivedverified
live;healthcontinues. Futurelogitcaptureboundedtofirststep,notallsteps.
Compilednative driftstillopen; source3617977fprospectivelytestsupstream
custom_opsall whilepreservingFA4/FULL/PIECEWISE,notbatch-invarianceFA2.
Twofreshcompilednativeonlyworkersactive;finalruntimeunselected, noaccuracy
calibration/finalbenchmarkgenerationyet. NoEOS/stopping/samplermathchanges.


### 2026-11-13 11:56 UTC — Native compiled runtime still under investigation

Nativecustom_opsall twoInductorworkersstilldifferfirstlogits. Eager
diagnosticfirstrequestoutputs/N11exactacrossprocesses (secondworkerpartial
afterdiskfull); all26FFNmoduleboundaryhashesmatch. Upstreambatch-invariance
FA2attemptcancelledSIGTERMbeforegeneration; noFA2finalallowed. Nextbounded
isolationa86927edbackend=eager insideactualPIECEWISEgraphs(not enforce_eager),
customopsall/FA4 retained; ifreproduciblemustrequalifyFULLandallsparsearms
undernewnumericalidentity beforefinalsourcefreeze. No accuracy/threshold
calibrationhasrun. Profiling/timingnumberspriortoanyruntimeamendment
remaindevelopmentonly. Reservationheld,storageprivatecopieschecksumverified
sourcepathssymlinked;root56GBfreeandsecondary231GBfreeafterrelocation.


### 2026-11-13 12:03 UTC — Reproducible graph runtime selected prospectively

backend_eager_attempt001/002fourrequests matchpercallRNG/canvas/logits and
completeoutput/callcounts exactly. Selectedruntimeamendmentcommitteda7699699:
mode3/backendeager/customopsall/actualFULLorPIECEWISEgraphs/FA4/6GiBcache,
not enforce_eager. Native sampler/acceptance/re-noising/EOS/stoppingunchanged.
Newqualificationnative_adapterattempt005/006(twofreshprocesses,36requests)
comparesconsumer16vs32withineacharm andcrossprocessoutputs/work; FULL
attempt002andnativeprofileattempt002queuedserially. No final source choice
orcalibrationuntilallgatespass. OldInductorprofiles/failuresdevelopmentonly.
Reservationheld900shealth; nopeerGPUworkers. Rootspace restoredviaverified
new-private relocation. Main-agent mustreviewthisexplicitnumericruntime
change; noreuseofhistoricaldefaultdenseaccuracy/timing.


### 2026-11-13 12:25 UTC — Final implementation frozen; 2286-request campaign launched

Finalrootattempt002/protocol.jsona97908fd,source847881a1+laterbindingcommit
withmodel/input/scorer/upstreamhashesandGaussianbankhashes. Selectednative
backend=eager/customopsall retainsactualFULL/PIECEWISEgraphs/FA4; full2
exactoutput/N14matchesPIECEWISEnative,zero2ndcaptures. Crossprocess36
method/controlrequestsand18finalsourceguardreplaysmatchoutput/N/C/T/work.
Kernel01053/adversarial00442checks pass. Profile2native lengths477..8413,
medianconsumer16.11299ms/32.09430ms; eachmatchedoutputbitexact. Raw
upstreamFA4sparsebindingfailurepreserved;freshD512consumerqualified.
Tokenizeraudit194/194exactthinkingtemplate inputs; initialaudittypeerror
(BatchEncodingkeys)preserved;fixedinput_idsauditcommitted. Gold/template
hashes additionallyboundinprelaunch_input_binding.json. No accuracyused.

SerialqueueHumanEvalthenAIME,ninearms each254requests, independent6ID
countonlythresholdcalibrationmax10points,nofinalretuning. Actualseedlaw
frozenSHAderivedperquestion/panel seed. Firstfixedrequestseed42sparseGLOBAL5
QKVdiagnosticsprivate; recordedtiminginstrumented, cleanrequestpasslater.
All18panelsnowpending/active; inspectattempt002/private/active_worker.json,
progress.json,coordinator.log,worker_receipts.jsonl. Reservationunchanged,
health900sautomatic; releasesonlyafterofficialscoring/audits/report.
No othermodel/benchmark/stoppedcoordinator scope expanded.


### 2026-11-13 12:33 UTC — First final HumanEval control complete

HumanEval correctedFULLdense164/164 generationcomplete,8shards;noaccuracy
scored yet. Workerreceipt320.13s includesload/warmup/generation;notGPUbusy
time. PIECEWISEdenseHumanEvalactive; active_worker.jsonPID/startidentity
iscurrentauthority,progress.json maystillshowlastcompletedpanelduringload.
Finalprotocolsourcesremainunchanged;addedindependentCPUfinalauditscript
andseparateclean-timingscript(outsidefrozenprimarysourceallowlist). Strict
cleanpass stripsauditreturns/weightstores/assertionswithASTreceipts, keeps
actualgatingmathandnative sampler, andmustmatchfrozenbenchmarkoutput/N/C/T/
physicalwork foreachfixedtimedrequest. CPUgatehistory/weightsparitypasses.
Warm/capture/JITgatesexplicit; no latencyclaimsfrominstrumentedpanels.
Officialscorersandboxsyntheticpass/failpreflightpass,nobenchmarkgoldused
forcalibration. Remaining17panels pluscountcalibration/scoring/clean timing/
commonstatequality/independentaudit/publicreportpending. Reservationheld.


### 2026-11-13 12:50 UTC — Controls complete; postprocessing bound

HumanEval FULL/PIECEWISE/all-kept generation panels complete (164 each,
8 shards each); mass-ranking generation is active. No official benchmark
accuracy has been calculated. Current active identity is in private/active_worker.json.
Reservation remains held, sole computational worker plus owned keeper/MPS,
zero volatile uncorrected ECC; automatic health logging every 900 seconds.
Frozen primary source/protocol still exact. Serial postprocessing coordinator
1018513/start84488843 waits for all 2286 requests before scoring, common-state
mask diagnostics, isolated GLOBAL-adapter timing, 18 exact-trajectory clean
request timing cells, and independent rescoring/audit. New source 1fff117b,
post protocol in attempt002/postprocessing/attempt001; it cannot release the
reservation. Final reporting/publication/release remain this worker's task.
An auxiliary default Python3.13 stdlib-only status check printed successfully
but aborted on exit (malloc invalid size, exit134); pinned Python3.12 campaign
and coordinators remain healthy, host memory and GPU ECC normal. Preserve this
auxiliary failure; subsequent campaign checks use pinned Python3.12. No model
worker was killed or restarted. Frozen HumanEval diagnostic no-code category
loses extraction failure reason; supplemental reason-aware diagnostics will
separate syntax/missing-function/no-final failures without changing scoring.


### 2026-11-13 13:06 UTC — Count-only calibration amendment before further arms

Attempt002 five HumanEval generation panels complete. V2 tau .003 gave1.30%
sparsity; tau1.2103 gave34.72%; larger taus plateau34.18% with shorter native
trajectories. One-sided bisection did not explore intermediate/lower intervals,
so cannot establish 50%unattainability. No benchmark accuracy scored/used.
Stopped coordinator at completed V2 boundary (verifiedPID/startticks, SIGSTOP
then SIGTERM/SIGCONT); no computational worker remains. Pending postprocessor
was stopped before scoring/GPU jobs. All completed panels/old bindings remain
immutable, including V2 miss. Newattempt003 prospectively uses a fixed two-sided
log grid and count-only interval refinement (same10candidate limit, six IDs,
48–52early stop). All selector/native/runtime/sampler math unchanged. Four HE
fixed controls/mass panels may be explicitly inherited via hashed read-only
symlinks; V2 recalibrates in new attempt. Final drift still retained, no
accuracy-directed retuning. Reservationheld, automatic900shealth continues.
See CALIBRATION_AMENDMENT_1304.json and scripts/dg_fresh_recovery.py.


### 2026-11-13 13:07 UTC — Amended count-only campaign launched

New finalroot attempt003/protocol.json 5b2a34bd, prepared95201f4b and bound
57205004. All original selector/native/runtime sources remain byte-identical.
Only count-search proposal logic changes through two reversible source edits;
receipt generated before every panel. Seven prespecified two-sided log-grid
points then up to three count-only interval refinements, no accuracy selection,
no full-panel retuning. Reuse four already completed HE fixed controls/mass
via read-only symlinks with explicit public SHA inventories and original root
identity; old V2 miss remains separately preserved in attempt002. New V2 HE
worker1021159, coordinator1021111/start84619922; post coordinator1021112 same
starttick waits for all panels. Look up private identities before acting.
PinnedPython3.12 launching/status parent also showed malloc-on-exit134 after
successfully writing receipts/launching children, so the earlier defaultPython
version is not established as cause. Both persistent coordinators and GPUworker
verified alive; no failure marker. Auxiliary parent aborts are unresolved and
recorded, no hidden generation restart. Reservation same held owner,900shealth.


### 2026-11-13 13:22 UTC — V2 HumanEval complete, calibration repair validated by counts

Amended count-only search tests tau .003 (1.30%), .022167 (13.65%), .163794
(50.13%); stops in target after three six-prompt candidates. This directly
shows the old one-sided search miss was avoidable, without accuracy selection.
All164 unique full V2 HE requests complete; fullGLOBALsparsity58.73%, N8411,
startedC1062, returnedT207936. Retain this final drift, no recalibration or
claim of a matched48–52% full-panel comparison. BLASST-CTI HE active next.
No official correctness scoring yet. All source/runtime/native invariants
unchanged; persistentreservationheld and900shealthautomatic.


### 2026-11-13 13:37 UTC — BLASST and length-V2 HumanEval complete

BLASST log_kappa8 calibration50.35% (two candidates), full164requests52.36%.
LengthV2 theta.99346356 calibration48.15% (ten candidates), full164requests
54.2208%. Both completed normally, no final retuning/accuracy selection.
Native C-gatedV2 active next. Persistent reservation and serial execution
continue; final scoring/common-state/clean timing/audits/report still pending.
Shared adapter computes an unused V RMS reduction for mass/BLASST refreshes;
selector math remains value-free, no Gaussian/value-mean PV, but this is real
extra overhead included in timings and explicitly disclosed in IMPLEMENTATION.md.
No post-freeze kernel optimization or hidden consumer change is applied.


### 2026-11-13 13:56 UTC — All HumanEval generation complete; AIME started

Nine HE panels1476requests complete, including four explicitly inherited
controls/mass. Count-only snapshot attempt003/humaneval_generation_accounting/
attempt001: no accuracy. Cgate closest calibration53.60% (ten points), full
67.84%: clearly unmatched, retain without retuning. CumulativeD512 epsilon
.6091247 calibration51.07% (nine points), full58.9074%.
AIME90requests/arm now starts fresh correctedFULL dense; next PIECEWISE,
all-kept, mass, and five independent count-calibrated methods. No correctness
scoring started. Reservationheld; automatic15minH100checks persist.


### 2026-11-13 14:21 UTC — Scoring representation issue caught before any official score

Saved vLLM display text strips special channel delimiters: 0/164 HE FULL
strings contain final marker, but canonical decode of immutable IDs retains
it in163/164 (other one may be incomplete; no correctness inferred). Native
backend decode(skip_special_tokens=True) exactly matches164/164 saved strings.
AIMEFULL0/90display vs60/90canonicalmarkers. Scorer requires final marker, so
display strings must not be used as raw scorer inputs. Stopped pending post
coordinator before any scoring or GPU post job. Generation continues untouched.
New scoring-only attempt will decode IDs with bound checkpoint tokenizer and
skip_special_tokens=False, preserving native thought/final boundary, and feed
the unchanged official extractors/scorers. No sampler, mask, output IDs, caps,
threshold or saved payload is modified; no generation rerun. Reversible source
edits expose only the scorer text argument and supplemental code diagnostics.
Canonical source qualification/HF-backend decode parity pending before launch.
Root generation remains5b2a34bd. Old stopped post attempts remain immutable.


### 2026-11-13 14:23 UTC — Canonical scoring representation qualified

Checkpoint Tokenizer.decode(skip_special_tokens=False) exactly equals native
HF.decode(clean_up_tokenization_spaces=False) for all1476 HE outputs. All1476
saved display strings exactly equal skip_special_tokens=True; IDs/hashes
unchanged.1469 contain canonical final marker,7 do not; no correctness scored
or inferred. Four synthetic final-boundary tests pass. Source/decoder hashes
in attempt003/scoring_decoding_qualification/attempt001. Original official
extractors and scoring functions stay unchanged; reversible wrappers replace
only their text argument, plus corresponding supplemental code diagnostics.
New postprocessing/attempt002 will bind canonical scorer and independent
rescorer sources; old postprocessing/attempt001 stopped before scoring.
Generation continues uninterrupted: AIME FULL/PW complete, all-kept active.
No output, threshold, seed, sampler, cap, mask or frozen generation source
changed. Private original display strings and token IDs remain immutable.


### 2026-11-13 14:50 UTC — Canonical postprocessing bound; mandatory geometry audited

Generationroot attempt003/protocol5b2a34bd unchanged. All1476 HE requests
complete. AIME FULL/PW/all-kept90 each complete; current active arm v2_cti_r4
(PID1031020); recheck private/active_worker.json before action.
Canonical post coordinator1029736/start85082297 waits under postprocessing/
attempt002; source binding d5468507. Original post001 stopped before scoring.
Use dg_fresh_score_canonical / independent_audit_canonical / result_tables_canonical;
manual superseded-panel scoring MUST use dg_fresh_superseded_score_canonical.
Do not use stripped display text with the final-channel extractor. All official
benchmark scoring still pending; token IDs and native generation unchanged.

Static native256canvas geometry: no optional first-canvas half-budget tile for
162/164 HE prompts and30/30 AIME prompts; mandatory floor exceeds roundedhalf
for138/164 and28/30 respectively. Native first-canvas captured lengths and
all completed-record mandatory counters match. Evidence mandatory_geometry/
attempt001; this constrains allocation and exact-count diagnostics, but does
not by itself establish an accuracy cause. Warmup vs first audited full fixed/
control request matches outputhash/allcounts on7 completed cells (warm_capture_
parity/attempt001). Publication helper now copies portable public regular files,
canonical source bindings/qualification and preserved failed/old panels; no
private inputs/rawtext/token IDs/tensors are included. Publication helper edits
are outside frozen generation/post sources. Reservationheld, automatic900s
health, no uncorrected ECC errors reported. Final audit/report/release pending.


### 2026-11-13 15:39 UTC — AIME V2 and BLASST complete

AIME V2 tau .02846321 calibration51.76% (ten candidates), full90requests
48.81%GLOBALsparsity,N27250,C2102,T508272,37output-cap requests. Mass
full90requests48.93%,N18586,C1080,T244514,12outputcaprequests. These count
results do not establish correctness; no official benchmark score yet. BLASST
log_kappa7.25 closest calibration46.82% (ten points; explicitmiss), full90
requests45.0509%; keepdrift/misses, no final retuning. LengthV2 AIME
active next, then Cgate/cumulative. Canonical post coordinator remains waiting
for all panels. Reservationheld,900shealth; frozen source/protocol exact.
Native observer accounting passes completed14panels1926requests: accepted
+renoised==256*N and N==actualdenoiseforwards. Auxiliary status checks do not
score correctness or publish any private payload.


### 2026-11-13 16:04 UTC — Length-V2 AIME complete; final two generation arms

Length-V2 theta .4692789565 calibration48.38% (ten6promptcandidates),
full90requests45.0753%GLOBALsparsity. Native C-gatedV2 AIME now
active worker1037564/start85679278; final cumulativeD512 follows. Root
protocol and all14primarysources exact; no official benchmark accuracy scored.
Post coordinator1029736/start85082297 waiting under postprocessing/attempt002
with canonical decoder wrappers d5468507. Keep original private display text
and tokens immutable; use only *_canonical scorers/tables/rescore. GPU lease
997903 persists, oneworker plusownedMPS/keeper;900shealth automatic.
Review packaging script dg_fresh_publication.py has uncommitted additions
(outside frozen source lists) to include parent protocol, calibration-source
receipts, qualification/operator/replay/profile receipts, canonical bindings,
source-ID gold join and portable regular-file copies. Commit before executing.
Official scoring, strict request timing, common-state/adapter diagnostics,
independent rescoring/audits, superseded V2 canonical scoring, publication,
final report and verified release all remain required; do not end/release yet.


### 2026-11-13 16:25–16:27 UTC — User pause and verified resource release

User explicitly requested stop/free resource and said continuation will be
requested later. This overrides prior hold-through-report instruction. Sent
SIGTERM only to live-verified generation coordinator1021111, canonical post
coordinator1029736, deferred scorer1040320 and active C-gate worker1037564.
All exited; no SIGKILL used. Released tested UUID lease: original DEFAULT mode
restored, no GPUprocesses,0MiB,0%utilization, lock available, ownedkeeper/MPS
also gone. Release receipt reservation/attempt001/released.json; sanitized
verification attempt003/pause/attempt001/resource_release_verification.json.

Checkpoint:16completepanels, onepartial(CgateAIME60/90), oneunstarted
(cumulativeAIME0/90),2166/2286primarygenerations saved;120remain. All records
parse, uniqueplannedIDs/seeds, public/private fields/counts match; fiveCgate
shardscomplete and three records inpartialshard005, no fabricatedcompletion.
Frozen Cgate calibration retained. Official scoring has not started. Extra
supersededHEV2164panel remains separate. All816protectedhistorical and492
new-development/supersededpublichashes unchanged.646public sanitized files
were copied byte-identically into pause snapshot, with source inventories;
private payloads/tensors/inputs remain ignored and intact.

RESUME.md is the authoritative next-worker instruction. Current helpers refuse
the released lease; continuing requires a new reservation, immutable binding
and native/all-kept replay under the new MPS owner, then only120missing cells,
with original per-record/shard provenance retained. Do not silently rewrite
root hashes or append old partial attempts. Canonical decoding is mandatory
for all official scoring/code diagnostics. No automatic process remains.


### 2026-11-16 01:25 UTC — User stopped before continuation setup

User again requested stop and resource release. The new reservation
`reservation/attempt002/` was held for about108seconds and then released before
any generation worker, replay, calibration, coordinator or continuation
protocol was launched. The prior attempt003 checkpoint remains2166/2286; no
panel files were modified. The new release receipt is
`reservation/attempt002/released.json`; preflight handoff is in
`attempt003/pause/attempt002_preflight/`. H100 recheck: DEFAULT,0MiB,0%,zero
uncorrected ECC, no compute apps, lease/keeper/MPS gone and UUID lock available.
All continuation work awaits explicit instruction.


### 2026-11-16 15:58 UTC — Explicit user resume; immutable attempt004 active

User confirmed availability and requested continuation. NewUUID/exclusive/private
MPS reservation attempt003 held (holder847279/start111501451, keeper847290,
server847332); automatic900shealth. Original released leases remain immutable.
Verified savedpublic/private,816historical+492preservedfiles, fullcheckpoint
SHA256,input/package/upstream identities exact. Newgeneration rootattempt004,
protocolcec143c7,source5ba6a779, unchanged14primaryselector/runtime/scorer
sources.16completedpanels inherited explicitly; CgateAIME missing30only at
frozen tau.09487735836, cumulativeAIME independent countcalibration+90.
Eightfixed first-request replay gates(FULL/PW/all-kept/Cgate eachtask) precede
primarygeneration. FirstFULLHE replayoutput/allcounts exact; nextPWactive.
Coordinator847897, liveworkeridentity in attempt004/private/active_worker.json.
New cgate assembly will copy original+continuedrecord bytes without rewriting
recordprotocol hashes, with perrecord sourcehashprovenance; partialoldattempt
untouched. Mixedprovenance audit helper verifies originals explicitly.
Official scoring remains pending until generationcomplete; canonical decoder
wrappers mandatory. Newpostprocessor source separate from frozenprimary.
Finalscoring/diagnostics/18cleanrequestcells/independentrescoring/audits/report
andverifiedresource release remain required; holdreservationthroughout.


### 2026-11-16 16:18 UTC — All new-owner replay gates passed

Eightfirst-request replays(FULL/PW/all-kept/Cgate eachHE/AIME) exactly match
saved outputhash,N/C/T,allcounts,finishreason andcanvas-callhistogram under
newlease. replay_gate.json pass. Focused independentCPU equationtests7/7 pass
again; officialsandbox/syntheticnumeric checks pass, no benchmarkscoreused.
Missing30CgateAIME worker851415(start111669889) active; frozen tau retained,
no calibrationretry. Next finalunstartedcumulativeAIMEcalibration+90. Oldpanels
remain immutable. Waiting canonicalpostprocessor848824, newmixedprovenance
audit bound; do not use oldscorer on strippeddisplay text. Reservationheld
owner847279,900shealth. Before any action verify liveprivate activeidentities.


### 2026-11-16 16:36 UTC — Cgate missing30 complete; last cumulative panel generating

Exact60old+30newCgateAIME disjointjoin passes90uniquecells at originaltau.
CumulativeD512AIME calibratedepsilon.17451714787309208,51.0776%GLOBAL
sparsity on sixfixedcount-onlyprompts after10candidates; accuracyunused.
Full90nowrunning underoriginal cap8192/native sampler/source. Oneallocator
retry at16:24:41(922746880bytes) recovered;workercontinued, nofatalOOM.
Memory~73.7GB at16:32health,63C,zeroECC,soleownedworker854026. Preserve
warning asrealD512memorypressure, no outputcap/rank/cache/runtime change.
All8newownerreplaygatespass, primarysourcesunchanged. Postprocessor848824
waits for generationcomplete, canonicalscoringandmixedprovenanceauditbound.
Finalreport/publication/releaseawaitallrequiredstages. Leaseattempt003held.


### 2026-11-16 16:51 UTC — All2286primarygenerationcomplete; officialscoring active

Attempt004generation_complete.json verifies18panels/2286requests,2166
inherited+120newprimary,8new-ownerreplays. Cgate90 assembled with perrecord
sourcefiles/hashes, oldrecordprotocolsunchanged; cumulative90complete. Actual
AIMEGLOBALsparsity Cgate49.5181%, cumulative49.8198%. No finalretuning.
Postprocessing/attempt001 officialcanonicalscoring activePID855887; next
mixedprovenancefairness/tables/commonstate/adapter/18strictrequesttiming/
independentrescore. SupersededV2HE164 separatelydouble-scoring CPU-only
coordinator857316 afterallgenerationfinished. Reservation847279held,
900shealth. Finalreport/audit/publication/releasepending; noheadlineclaims
untilofficialsummary andindependentchecks. Keep scopepreviouslyexamined.


### 2026-11-16 17:09 UTC — Official primary scoring/audits pass; timing underway

Canonicalofficialscoring2286 complete, mixedprovenancefairnesspass(all original
recordbytes/protocoljoins). FULL/PW outputhash,N/C/T identical254/254; allkept
consumerdifferenthash254/254, retainedseparatecontrol. Initial AIME FULL47/90,
allkept50,mass47,V248,BLASST48,length54,Cgate48,cumulative53. HE FULL/PW158/164,
allkept157,mass149,V2157,BLASST158,length/Cgate/cumulative159. Do notpromote
smallrawdifferences tosuperiority/noninferiority; fullSPmisses explicit.
SupersededoldV2HE147/164 independenttwoCPUrescores perrecordexact, distinct
fromprimaryV2. No accuracyusedforcountcalibration. Commonstatediagnostic97
statescomplete; exactnontrivialheadcountcoverageconditionalanddifferentby
method, compareeachagainstitsownsameunitmassreferenceonly. Adaptertiming
complete. SixHEcleanrequestcells passed output/N/C/T/work andzero timed
capture/JIT; lengthHEactive next. All18cells plusfinalindependentprimary
rescore/model/history/privacy auditremainqueued. Reservationattempt003held
847279,automatic900shealth. Reportgenerator dg_fresh_final_report.py frozen
source3ad7fd63, finalpublication dg_fresh_continue_publish.py; do not run final
reportuntilallpostgatespass. Workerfinalreport/sanitizedpublication/verified
release/supervisorhandbackstillpending. No remote push requested.


### 2026-11-16 18:04 UTC — Completed worker hand-back; resource released

All18primarypanels2286requests complete and scored. Independent canonical
rescore reproduces everycorrectness value; supersededV2HE164alsoindependently
reproduced. Sources/model/gold/scorer/runtime/shard/provenance/mandatory/LOCAL/
reuse/privacy/history audits pass. All18requesttimingcells pass exactsaved
output/N/C/T/work, withzero timedcapture/JIT. Commonstate97captures and
adaptertimingcomplete. Fullreport and CSV/JSON tables in final_report/attempt003;
public878fileevidence inpublication/attempt002. Publication001unpublished
draft hasunredactedabsolute projectpath inqueueargv;002redactsonefilewith
sourceandpublishedhashes, alloriginalevidenceuntouched. Report001/002 are
unpublishedformattingdrafts. Finalpublicationauditpass, privatepayloadsoutGit.

AIMEscoreFULL47/90,allkept50,mass47,V248,BLASST48,length54,Cgate48,
cumulative53. HEscoreFULL158/164,allkept157,mass149,V2157,BLASST158,
length/Cgate/cumulative159. FULL/PW identical254/254outputs/counts. MassHE
actualSP39.53%,V258.73%,BLASST52.36%,length54.22%,Cgate67.84%,
cumulative58.91%; AIME48.93%,48.81%,45.05%,45.08%,49.52%,49.82%
respectively. Retainallmisses,noretuning. HighestrawAIMEleadlength-V2uses
moreGLOBALworkthanV2; small exploratorypairedintervals donotestablish
universalsuperiority/noninferiority. D512allocatorretriesduringcalibration
andtimingwarmup recovered; preciseoldInductordrift andauxparentmalloccause
remainunresolved. GPUbusyseconds/isolatedS/nativefullmodulelatencynotknown.

Afterreviewable reportandfinalaudit, releasednewlease usingtestedtool at
18:02:11UTC; verifiedDEFAULT,0MiB,0%,noGPUprocesses,zeroECC,UUIDlockfree.
Finalreleaseverification attempt004/resource_release_verification.json.
Allworker/coordinator/keeper/MPSprocessesgone. Newworker neednotresumeany
experiment; onlysupervisorindependentscientificreviewpending. Frozenprivate
inputs/rawoutputs/tokens/tensors/history remainpreserved andignored.
