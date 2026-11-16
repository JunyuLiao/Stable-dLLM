# Completed — 2026-11-16

The explicitly authorized continuation finished in `attempt004/`: all2286primary
requests across18panels are scored and independently audited; no missing work
remains. Report: `attempt004/final_report/attempt003/README.md`. Final worker
handoff: `attempt004/worker_handoff.json`; evidence `attempt004/publication/
attempt002/`. All18timingcells passed. Reservationattempt003released18:02:11UTC,
DEFAULT/0MiB/noGPUprocesses/UUIDlockavailable. No coordinator or automatic
restart remains. Supervisor independent scientific review is pending.

The earlier pause/resume record below is historical and remains preserved.

# User pause — 2026-11-13 16:25 UTC

**Do not launch work until the user explicitly asks to continue.** The user
requested that the experiment stop and the H100 be freed. All identified
generation/waiting coordinators and the active worker were stopped with SIGTERM
after checking live PID/start-time/command identity. The tested reservation tool
then stopped its keeper/private MPS and restored DEFAULT compute mode.
Verification: no processes,0MiB,0% utilization; UUID advisory lock available.
Original release receipt: `reservation/attempt001/released.json`.

## Exact saved state

Branch `multi-models`. Frozen qualified implementation is in
`experiments/diffusiongemma_fresh_20261113/`; primary14source hashes remain
identical to the original qualification. Generation root `attempt003/`,
protocol SHA256 `5b2a34bdc6fe96f82102ce4a1c9f7ce45c9938299d0381a3b188fc19bf76f4a2`.
Count-only search amendment: `scripts/dg_fresh_recovery.py` and
`scripts/dg_fresh_count_search.py`, separately bound in the protocol.

| Scope | Saved primary generation requests | State |
|---|---:|---|
| HumanEval: all9arms |1476/1476|Complete generation; not officially scored|
| AIME FULL/PW/all-kept/mass/V2/BLASST/length-V2 |630/630|Complete generation; not officially scored|
| AIME native C-gated V2 |60/90|Paused partial;30 requests remain|
| AIME cumulative D512 |0/90|Not started; calibration also pending|
| Total primary |2166/2286|16 complete panels,1 partial,1 unstarted|

C-gate AIME has five complete shards (`shard000`–`shard004`) with57requests,
plus3complete public/private record pairs in incomplete `shard005`. Shards006
and007 do not exist. One in-flight request was interrupted and has no completed
generation record. Public/private counts and fields match for every saved
request, including the partial shard. Do not append to or overwrite this attempt.
The exact30 missing `(id,seed)` pairs are in the resume manifest below.

C-gate's completed count-only calibration is frozen: tau
`0.0948773583635853`, calibration sparsity53.0105%,10six-prompt candidates.
Keep this threshold when continuing its missing requests. Do not recalibrate it
from full-panel outputs. Cumulative AIME still needs its own6prompt count-only
calibration under the bounded, source-bound search.

The superseded complete V2 HE164request panel in `attempt002/` remains separate
and unscored. Its calibration-source miss and all earlier failed/partial
qualification attempts remain immutable. Four fixed/control HE panels were
explicitly inherited from attempt002 by attempt003 with original root hashes
and public inventories. Do not relabel them as newly generated under another
root. Protected historical816files and492new-development/superseded public
files passed hash verification at pause.

## Resume evidence

- `attempt003/pause/attempt001/resume_checkpoint.json`: totals, source hashes,
  release verification and inventory hashes.
- `attempt003/pause/attempt001/panel_resume_manifest.json`: all18panel states,
  shard counts, exact missing requests and frozen calibrations.
- `attempt003/pause/attempt001/public_evidence_inventory.json`: original public
  evidence hashes.
- `attempt003/pause/attempt001/private/private_generation_inventory.json`:
  private generation hashes, kept ignored/private.
- `attempt003/pause/attempt001/public_panels/` and `frozen/`:646sanitized
  regular-file copies including frozen metadata; copied payloads remain byte-identical to originals.
  `public_snapshot_manifest.json` binds the copies. Incomplete shards retain
  their incomplete status; there is no fabricated panel completion marker.
- `attempt003/pause/attempt001/stop_receipt.json` and
  `resource_release_verification.json`: positive process identities/signals and
  verified H100 release.

Original private inputs/completions/IDs/tensors and symlinks remain intact on
disk and out of Git. Qualification private tensors/logits that were previously
checksum-relocated to the secondary volume retain their original-path symlinks;
see attempt001/private/storage_relocation001/002.json. Do not remove these.

## Required continuation sequence after authorization

1. Read AGENTS, current HANDOFF, this file and the worker progress log. Verify
   branch/commits, source hashes, all saved public/private hashes, live GPU and
   process state, model/cache/upstream/scorer identities and historical guards.
2. Acquire a **new reservation attempt** only after checking live ownership.
   Bind its MPS identity, restore prior mode on eventual release, and retain the
   same batch1/native sampler/context/cap/numerical runtime and frozen kernels.
   Never change the released old lease back to held.
3. Create a **new immutable continuation protocol/attempt**. Existing
   `c.verify(old_root)` deliberately rejects a released reservation; the old
   coordinator is not an in-place resume command. Rebind the new reservation
   prospectively and qualify native/all-kept historical output/N/C/T/work replay
   before inheriting numerical results under the new MPS owner.
4. Reference complete panels/shards and all60completed C-gate requests by their
   original hashes. Generate only the missing30C-gate requests at its frozen
   threshold, using the existing per-request SHA-derived seeds and fresh reset
   per request. Calibrate and generate cumulative AIME90requests. Do not mutate
   old record/protocol hashes to pretend they came from the continuation.
   Aggregation must explicitly join mixed original/continuation provenance;
   the present generic queue/scorer is not a mixed-shard resume implementation.
5. Only after all2286primaryrequests are complete, score officially using
   **canonical special-token-preserving output decoding**, not vLLM display
   text. The latter strips final-channel delimiters and would invalidate the
   frozen extractor. `scoring_decoding_qualification/attempt001` verifies native
   HF/backend decode equality on1476HE outputs and4synthetic boundary checks.
   Use the `dg_fresh_*_canonical.py` wrappers and preserve official scorer math.
6. Resume the remaining postprocessing in a new source-bound attempt: official
   scoring, detailed code diagnostics/paired question-cluster intervals,
   common-state mask comparisons, adapter timing,18strict request timing cells,
   independent official rescoring, source/fairness/shard/privacy/history audits,
   and separately score the superseded V2 HE panel twice for disclosure.
   Existing postprocessing attempt001 was stopped before scoring; attempt002
   was also stopped while waiting. No benchmark accuracy has been computed.
7. Produce the reviewable final report and sanitized evidence package, then
   release the new reservation and verify it. All cohort claims are exploratory
   and previously examined. Report calibration/full sparsity misses rather
   than calling them matched. Do not infer speed from sparsity or noninferiority
   from nonsignificance. Supervisor independent review remains pending.

The original serial postprocessor source is bound in
`attempt003/postprocessing/attempt002/protocol.json`; it is preserved, not
running. The deferred superseded scorer (`superseded_scoring/`) is also stopped
before scoring. No automatic restart, scoring, GPU work or reservation is active.

## Important interpretation limits retained for final reporting

Default Inductor failed native cross-process logits repeatability; the exact
operation remains unresolved. The selected mode3/backend=eager/custom_ops=all
retains actual FULL/PIECEWISE graphs and FA4, and passed repeated qualification.
Do not pool old Inductor timings or accuracy. Upstream D512 sparse-list partial
mask integration failed and was not adopted; the fresh consumer passed the
unchanged53operator+42adversarial gates. All failed attempts remain preserved.

Six methods use GLOBAL5/11/17/23/29,D512,Q128/KV64,r4,all current/boundary
tiles mandatory, ordinary masked output on refresh and held calls. LOCAL,
prefill and commit are native dense; no sticky/carry/sampler/EOS changes.
Returned T includes thinking. N/C includes started native lookahead canvases;
committed canvases are separate. Consumer row CTAs are32 while decision tiles
are Q128; LOCAL denominators are mapped legal opportunities, not native CTAs.
Discovery extra QK/projection/fullPV, full-KV gathering and unused shared V RMS
reductions for mass/BLASST are real overhead. Separate request timing retains
fused auxiliary kernel outputs/lightweight bookkeeping; no fully uninstrumented
all-panel latency or isolated denoising S is available.

Matched-state errors are normalized by full-value RMS, not by dense-output norm.
Count-matched coverage excludes trivial mandatory-only units. On refresh
captures, the diagnostic's `actual_held_*` fields describe the pre-refresh old
map; use them as actual consumed held work only when `current_is_refresh=false`.
Local error/bounds do not certify held calls, logits or final task quality.
Auxiliary Python status/launcher parents twice aborted with malloc-on-exit134;
campaign workers completed normally. The auxiliary cause remains unresolved.

## Second user pause — 2026-11-16 01:25 UTC

The user requested stopping again and freeing the resource before continuation
setup. A fresh reservation was held at `reservation/attempt002/`, then released
at 01:25:39 UTC. No generation worker, coordinator, replay, calibration or
continuation protocol was launched or created. The old attempt003 checkpoint
remains exactly 2166/2286 requests with no scoring. New reservation receipt:
`reservation/attempt002/released.json`; pause evidence:
`attempt003/pause/attempt002_preflight/`.

Verified after release: DEFAULT,0MiB,0% utilization,zero volatile uncorrected
ECC, no compute apps; holder, keeper and MPS PIDs are gone and the UUID advisory
lock is available. Continue only after a further explicit user instruction.
