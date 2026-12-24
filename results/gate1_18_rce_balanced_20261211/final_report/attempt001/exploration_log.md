# Gate 1.18 exploration log

All times are UTC on 2026-12-11. GPU: one MPS lease on `GPU-1ef41b0c-…`, held from 09:29:07 to 10:35:29 (1.106 GPU-h).
Only one compute worker ran at a time.

Each entry records what happened, why, and any deviation from the handoff. Bugs found by smoke runs are listed with
their fixes, and failed attempts are retained.

## Stage 0A (before the lease)

- Committed the verified Gate 1.17 code (`b1db24e7f`) and the governance docs, public Gate 1.17 report and Gate 1.18
  design reviews (`570da11c0`).
- Both commits had zero privacy findings. Nothing was pushed. There were no commits afterwards.
- Generated and checked the dev cohorts. `dev_cohort_disjointness.json`: zero SHA-256 overlap with the sealed
  inventory and the Gate 2 seed `20261215`, and no reserve opened.
- Recorded the read-only snapshot (Global_Supervisor, Gate 1.17 sources, design reviews, frozen kernels) and the
  weights manifest.

## Stage 0B: E2E hygiene (09:29–09:54)

1. **p1, r1, r2 (diagnostic).** With the native clocks and a fixed arm rotation, two arms consuming an identical map
   (`primal` and `primal_dup`) differed by 0.54–0.81 % in non-attention residual.
   - Root cause: unlocked boost clocks under the 700 W software power cap (throttle reason 0x4), combined with a fixed
     arm order. Successive arms ran at different clocks.
   - Fix:
     - Lock the SM clock at 1755 MHz (`nvidia-smi -lgc 1755,1755` inside a context manager that always resets with
       `-rgc`).
     - Draw a fresh seeded random arm order every round.
   - The diagnostics are kept in `stage0_forensic/attempt001/hygiene/` and summarized under `root_cause_diagnostics`
     in `e2e_hygiene_audit.json`.
2. **LLaDA native MoE routing differs by 4.6 % across arms even after the fix.** The sparse arms change the synthetic
   hidden states, so the router sends tokens to different experts and the step does different expert work.
   - This is a real effect of synthetic states, not timer noise.
   - Pinned routing, where every arm reuses the dense pass's expert assignment, gives |residual| ≤ 0.22 % over three
     rounds (s1–s3). LLaDA passes with pinned routing.
3. **SDAR fails the hygiene check.** Its sparse arms' non-attention residual is −1.4 % to −2.1 % relative to dense,
   consistent over s1–s3.
   - The cause was not isolated. The untested hypothesis is that dense attention's heavier K/V streaming interferes
     with the following MLP through L2/HBM.
   - C1 records it as a failure.

## Stage 0B: capture and screen (09:53–10:24)

4. **The first LLaDA calibration smoke failed** with `ModuleNotFoundError: experiments.gate1_study1a`. The inherited
   harness swaps the `experiments` package, so `import llada` must come first. Fixed in the capture and runner row
   loaders; the failed smoke is retained (`smoke_llada_cal`).
5. **λ grid (before any real capture).** The smoke capture showed RCE at λ = 0.256 keeping 40–310 tiles against
   Primal's 25, so the grid was extended up to 4.096.
   - This was done before the calibration captures.
   - The screen SHA-256 `eb4ce357…` in each capture receipt pins the final grid.
6. **SDAR 4K skip.** The capture constant was corrected to the inherited 0.95892. SDAR 4K was not run in this gate, so
   the change has no effect on any result.
7. **Captures:**

   | Capture | Duration | Items | Layer events | Probe points | Note |
   |---|---|---|---|---|---|
   | LLaDA `ruler32k_cal` | 11 min | 26 | 2,980 | 41 | in-session all-kept 91.54 |
   | SDAR `ruler32k_cal` | 17 min | 26 | 8,820 | 40 | |

8. **The Stage 0B chain was stopped after the SDAR calibration capture** (SIGTERM to the chain shell only; the
   running capture worker finished normally). The HumanEval captures were skipped.
   - A CPU dry run of the screen on the LLaDA capture found all three LLaDA G0.3 cells (niah, agg, qa_vt) above 0.85×
     for every RCE variant.
   - G0.3 needs ≥ 6/8 cells at ≤ 0.85×, so the gate was already impossible for every variant.
   - The official decision (`stage0_decision.json`) was computed afterwards on both calibration captures.
9. **Stage 0 decision: FAST-FAIL.** No variant passes any full row of G0.1–G0.5. `summary.md` has the details.
   - **G0.1 is degenerate on the synthetic half.** The real-data λ (real ω = ‖W_O‖₂ and σ) is applied to the ω = 1
     synthetic problem, and every selector keeps 0 tiles there, the needle included.
   - The real half had no qualifying events.
   - This is disclosed rather than repaired after the fact. The decision does not depend on G0.1: every variant also
     fails G0.2, G0.3 and G0.4.

## Stage 1: consumer proof on Primal and Gate 1.17 maps (10:22–10:35)

Under FAST-FAIL, the maps were:
- Primal capped (`geo:2:disc=fast`, cap 2B) and uncapped, from the Stage 0 calibration captures (first t = 0 refresh of
  each item, all layers).
- Gate 1.17's recorded Primal@95 maps and Cond-Winner `cond:damp:0.50:c128` maps (read-only), in a second G1.4 pass.
  The two sources were kept separate because they cover different requests.

10. **Smoke 1 (retained as `stage1_kernels/smoke001_failed_selector_compile/`).** The fused RCE selector `_rce_select`
    failed to compile on the GPU. A scalar loop variable `t` was later re-bound to a block, which is a loop-carried
    type change.
    - The Triton interpreter accepts this, which is why the CPU tests passed.
    - Fixed by renaming the variable to `tm`.
11. **Smoke 2, capture maps (`smoke001/`).** It ran end to end and exposed four issues:
    - **Consumer bug.** Without explicit `lens`, CUDA mode assumed `tiles × 64` keys. A partial last tile then read
      past the request's K/V length; only the interpreter path clamped.
      - G1.2's partial-tile edge cases showed errors of 3–7.
      - The real-map lengths in G1.1 are multiples of 64, so G1.1 did not catch it.
      - Fixed: the consumer uses min(K/V length, tiles × 64) when `lens` is omitted.
    - **Recompile-audit bug.** Both "warm" lengths (33,856 → T = 529 and 65,536 → T = 1024) fall in the selector's
      TP2 = 1024 bucket, against the audit's own note of one warm length per bucket. Unseen lengths below 32K therefore
      opened the 512 bucket.
      - Fixed: the warm lengths are now 32,000 and 65,536.
      - Compiles and spills are now counted per kernel, and the consumer-only verdict `pass_g12_consumer` is reported
        next to the full `pass_g12`.
    - **Config sweep.** The bench originally fixed BalancedSparse's mode by the φ rule. The handoff allows per-head
      when GQA-union does not win, so both modes are now in every consumer's tuned sweep; the φ-rule mode is still
      recorded per row. Every consumer gets its best configuration, as in Gate 1.17.
    - **Shared workspaces.** Each arm's Balanced consumers now share one merge workspace across layers, as in
      production.
12. **Full Stage 1 run (10:28–10:31).**
    - The CUDA tests ran 9/10. The one failure is the test bug in item 14; the Stage 1 command exits 0 whatever the
      test result, so the chain log alone does not show it.
    - The bench completed on the capture maps, and the Gate 1.17-map G1.4 pass followed.
    - Results are in `summary.md`. G1.3 fails. G1.4's symmetric held ratios: BalancedSparse is slower than
      FoldedSparse on every C2 cell of capped Primal.
13. **D512 probe.** It found that a unit with zero kept tiles (`seqused_k = 0`, no mandatory tile) was never written:
    its output stayed stale.
    - Production LLaDA/SDAR maps always keep a mandatory tile, so they never reach this case.
    - Fixed: every unit gets at least one work item, which writes the BOS-only row. Added the interpreter test
      `test_balanced_sparse_empty_unit_writes_bos_only`.
    - Re-verified on the GPU in `stage1_kernels/attempt001/rerun_emptyunit_fix/`:
      - G1.1: pass.
      - G1.2: consumer pass.
      - D512 rows = 32: exact (5.6e-4).
      - CUDA tests: 11/11, after the test fix below.
    - The G1.3 and G1.4 timings were measured before this fix. The fix adds one `max` on the work-item count and does
      not change the work list of any map with a kept tile. Every timed map keeps its mandatory last tile, so those
      timings are valid for the final kernel.
14. **CUDA test bug.** `test_fused_selector_matches_reference` moved the contrast cache to CUDA before calling the CPU
    FP64 reference. On CPU the move is a no-op, so the interpreter run could not catch it. G1.1's selector parity
    already checked the selector on the GPU.
    - Fixed: the kernel gets a device copy and the reference keeps the CPU cache.
    - The pre-fix result is retained as `rerun_emptyunit_fix/cuda_tests_before_testfix.json`.
15. **FlashInfer** is not usable in the pinned env: its JIT `plan` build failed (Ninja). This is logged in
    `g14_bench.json`, and no FlashInfer column exists.

## Stage 4: closeout (10:35–)

16. **Purge.** Deleted `private_cache/` and every Stage 0 raw capture snapshot directory, 821 files, after recording
    each file's SHA-256 in `purge_receipt.json`.
17. **Release.** Reset the clocks (`-rgc`, rc 0) and released the lease through `gpu_release_verification.json`:
    verified, Default, 0 MiB, 0 compute clients, 0 ECC, 1.106 GPU-h.
18. **Report hardening.** Before the final computation, several closeout checks were made non-vacuous:
    - `sealed_untouched`: the earlier check passed trivially. It now requires the Stage 0A disjointness record and
      that the sealed inventory is byte-identical.
    - Global_Supervisor, the Gate 1.17 sources and the reviews are SHA-compared with the Stage 0A snapshot. The
      earlier check used git status, which fails on untracked paths.
    - The weights-manifest comparison was fixed to read the right level of the manifest: 55 and 60 files, identical.
    - `clocks_reset` reads the reset receipt.
    - The SDAR RMSNorm pin is checked against the receipts of every SDAR model run. It previously passed on an empty
      list of Stage 2 bindings.
    - The `final` command was rerun after each hardening fix. The result was NO-GO every time, and C5 passed every
      time.

## Not run

- Stage 2 and Stage 3, by the FAST-FAIL rule.
- DiffusionGemma: no capture hook and no runner were built.
- Causal swaps (best effort).
- The HumanEval captures (item 8).
