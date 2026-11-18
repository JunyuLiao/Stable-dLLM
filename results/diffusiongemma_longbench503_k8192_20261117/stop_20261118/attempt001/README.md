# Experiment stopped at user request — 2026-11-18

All LongBench workers, automatic coordinators and monitors were stopped. The owned
GPU reservation was released at 15:43:35 UTC. Verification found DEFAULT compute
mode, 0 MiB used, no compute processes, no uncorrected ECC errors, and an available
UUID lock. The reservation holder, private MPS server and keeper exited. Nothing
will auto-resume.

## Setup

DiffusionGemma-26B-A4B-it runs all 503 official LongBench v2 questions with seed 42,
thinking ON and an 8,192-token output cap. Every arm shares a 131,072-token runtime
limit; 230 prompts required disclosed middle truncation. Native 256-token canvases,
up to 48 denoising calls per canvas, and native sampling/stopping remain unchanged.

The four reference arms are corrected native FULL, native PIECEWISE, all-kept
through the sparse consumer, and mass ranking. Mass ranking keeps 128 optional
prefix KV64 tiles (K8192), plus all mandatory current/boundary support. Sparsity
applies only to the five GLOBAL layers. LOCAL layers, prefill and commits remain
dense. Selection refreshes on calls 1, 5, 9, etc., and is reused for the intervening
three calls, resetting per canvas. Both refresh and reuse consume selected sparse
support. C-gate history/real-row accounting and bounded D512 memory were repaired;
the optimized FA4 consumer reads selected live KV pages.

After complete reference generation, scoring, work audits and clean full-cohort
timing, mass ranking's measured sparsity would become the target for independent
count-only calibration of V2-CTI, BLASST-CTI, length-adapted V2-CTI, C-gated V2-CTI
and cumulative D512. Each calibration uses six questions and at most ten threshold
candidates, followed by a full 503-question evaluation. Accuracy cannot choose
thresholds. These calibrations and adaptive evaluations have not started.

## Preserved state

All 2,012 reference audit requests completed and were independently rescored:
FULL 253/503, PIECEWISE 253/503, all-kept 250/503, and mass ranking 251/503.
Measured mass GLOBAL sparsity is 91.1558457162%: 2,306,134,880 kept out of
26,075,244,800 eligible tiles, including mandatory support and every denoising call.
The calibration target remains unfrozen pending Stage A completion.

Clean timing saved 63 FULL and 10 PIECEWISE requests; all-kept and mass have none.
The first FULL shard completed; the PIECEWISE shard was interrupted and retained.
All 73 saved clean replays match audit outputs and trajectories, with zero timed
capture/JIT/retry events. There is no complete-cohort latency result or speedup
claim. No full-experiment completion marker was created.

Exact saved counts and hashes: `checkpoint.json`, `preserved_shard_manifest.json`.
Stop and release evidence: `signals.json`, `release_verification.json`.
Any future continuation requires explicit user instruction, a fresh reservation
and new immutable continuation leaves; interrupted attempts remain intact.
