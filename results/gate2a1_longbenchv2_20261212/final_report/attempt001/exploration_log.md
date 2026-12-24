# Gate 2A-1 (D-060) exploration log

Chronological record of every attempt, failure and protocol-relevant decision (retained attempts are not
deleted). All Stage 0 work used label-free exposed dev material (RULER 32K / 64K / 128K exposed dev cohorts of
Gates 1.14 / 1.8 / 1.18); no LongBench-v2 item was opened before the protocol freeze, and no sealed Gate 2 reserve
(RULER 32K / 128K / 4K seed 20261215, DG GW-45K parents n = 31, DG GW-90K BFS n = 26) was touched.

## Stage 0A

- Commit `7b3dda663` staged exactly the 4 `Global_Supervisor/` files (explicit paths, no `git add -A`, no push).
  Pre-existing unrelated working-tree modifications (HANDOFF.md, README.md, docs/DECISIONS.md,
  docs/RESULTS_LEDGER.md, two graphwalks result docs, one llada_online worker handoff) were left unstaged and
  untouched.

## Stage 0B (runner / tests / GPU parity)

- Lease acquired 2026-12-12T19:47:21Z after a peer pytest process on the H100 finished (not preempted).
- SDAR gputest attempt 1 failed in `gate1_16_sdar_runner.pin_receipt()`: the receipt asserts a populated
  autotune cache, which exists only after a forward. Fix: the harness checks the `gate116_pinned` attribute and reads
  the autotune configs only once a forward has run. Attempt 2 passed (log retained).
- Both gputests passed: shared-prefill vs fresh-prefill tokens identical (SDAR prefix K bitwise equal), 3 repeated
  runs identical, Gate 3 `fast_lse` / `select_principled_fast` vs frozen Policy113: lse max |diff| 0.0, 0 keep
  mismatches, tokens equal (SDAR 144 refreshes, commit `search`; LLaDA 220 refreshes, commit `radix`).
- Cross-process determinism: the calibration process reproduced the gputest output digest on dev item 0 for both
  models (recorded in the protocol `cross_process_determinism`).

## Stage 0C (calibration / probes / cohorts / plan / freeze)

- Calibration (n = 8 exposed RULER-32K dev items per model): every selecting SOTA's nominal 0.95 knob and its
  `max_sparse_1tile` setting stay below geo@95's physical skip (0.949), so all five @match arms are capped at
  `max_sparse_1tile` (RISA flagged `capped_by_method_minimum_reads`, the others `capped_by_dense_calls`).
  SDAR BLASST c = 12448.92 fitted with Alg. 2 on 26 exposed dev items; LLaDA BLASST c = 6589.92 reused from the frozen
  Gate 1.15 calibration.
- LLaDA 128K probe attempt 1 failed: `ModuleNotFoundError: experiments.gate1_study1a` (AllKeptRoute imported `llada`
  after the harness swapped the `experiments` package). Attempt 2 failed: `ModuleNotFoundError: llada` (the archive
  path is only added by `experiments.gate1_8_llada_runner`). Fix: `preimport_all()` imports
  `experiments.gate1_8_llada_runner`, `scripts.ruler.llada4k` and `llada` first. Attempt 3 passed at 128K and 64K.
  Failed probe directories (`llada_ruler128k`, `llada_ruler64k`, `*_r2`) are retained.
- Truncation bound: briefly set to window - 128 (historical 20261104 runner), reverted to the handoff contract
  `prompt_tokens <= window - 128 - 32` (SDAR 32,608; LLaDA 130,912) before any cohort was prepared. Consequence: the
  LLaDA previously_examined_395 inputs equal the 20261104 inputs for 296 / 395 items (the 99 truncated items differ by
  the 32-token reserve); disclosed in the cohort manifest.
- Cohort preparation attempt 1 (serial, ~4 s / item) was stopped by this worker and rerun with a fork pool; the
  label-free cohort files are identical by construction (deterministic tokenization, seeded order).
- Execution plan attempt 1 (`execution_plan.failed_fit_attempt001.json`, retained) extrapolated a per-call cost
  slope from SDAR probes that share one prompt length (degenerate least-squares fit: 134.7 h projected). The
  plan fit was guarded (constant cost when the probe lengths span < 10 %) and the plan recomputed before the freeze.
- Protocol frozen 2026-12-12T20:17:44Z at lease 0.507 h, commit `6e555f754` (code and tests committed before the
  freeze; working tree dirty only in pre-existing unrelated files).

## Stage 1 (SDAR, unseen <= 32K, n = 116)

- One pass, lease 0.51 -> 1.40 h, all 18 pre-registered arms x 116 items complete (`final_complete.json` per arm);
  the monotone SOTA budget rule never dropped an arm (`sota_coverage.json`, `stopped_at = null`).
- Real keep maps of the first 16 items recorded for geo@90, geo@95 and em:2 under `private/real_maps/sdar/`.

## Stage 2 (LLaDA2.2-mini)

- Stage 2A (unseen_108, every arm): lease 1.40 -> 4.36 h, 18 arms x 108 items complete, SOTA rule never dropped an
  arm; first-16 real maps recorded under `private/real_maps/llada/`.
- Stage 2B (previously_examined_395, 6 in-house arms): lease 4.36 -> 8.28 h. The pre-registered stop (8.25 h, checked
  before each item) ended the pass after 388 / 395 items of the seeded order (unbiased random subset; 7 items not
  run). The handoff estimate for 2B (0.8-1.2 GPU-h) was too low: with one shared prefill per item the pass still
  costs ~36 s / item (mean prompt 76.7K tokens, ~20 s prefill + 6 audited arms). Every 2B arm is reported as
  partial (`partial.json`), and `full_503` is reported as the 496 items actually run (108 + 388).
- Stage 2C (stretch) was skipped by its pre-registered gate (2B incomplete, lease 8.28 h >= 7.5 h).
- Execution-plan accuracy: the frozen plan projected Stage 1 at 2.87 h (per-call cost fitted on cap-128 dev probes
  with N = 25 calls / item); the real SDAR LongBench-v2 items stop after N ~ 5 calls (T ~ 11 tokens), so Stage 1
  took 0.89 h. LLaDA 2A was projected at 4.58 h and took 2.96 h.

## Stage 3 (clean timing, locked 1755 MHz, audit off)

- Live B = 1 SDAR (16 items, 2 warm-up + 14 timed): complete; 0 timed compiles / captures; every timed output
  digest equals the Stage 1 audit-pass digest (84 / 84).
- Live B = 1 LLaDA attempt 1 (`stage3_timing/attempt001/live_llada/`, retained) failed before any timing:
  `ModuleNotFoundError: experiments.gate1_18_e2e` inside `gate3_stage1.locked_clocks.__enter__` (its lazy `smi()`
  import ran after the LLaDA harness had swapped the `experiments` package; same failure class as the Stage 0
  probes). The `-lgc 1755` call had already succeeded, so that context's `-rgc` did not run; the following Gate 3
  suites re-lock and reset the clocks themselves and the queue ends with `-rgc` (verified in `clock_reset.json`).
  Fix (runtime import only, no numerical change): `cmd_timing` imports `experiments.gate1_18_e2e` before building the
  harness, and a worker cutoff now writes the finished items with `status = cutoff`. Rerun:
  `stage3_timing/attempt001/live_llada_r2/`.
- Gate 3 CUDA-graphed E2E suites (SDAR {1, 4, 8} x 32K real maps; LLaDA {1, 4} x 128K real maps + 8 x 64K synthetic
  Primal-budget maps): both complete, bitwise parity pass, clocks locked 1755 MHz and reset by the suite.
