# Gate 1.17 exploration log (D-054, conditional post-sink top-p frontier)

All times UTC, 2026-12-10. Lease hours from `reservation/attempt001/lease.json` (`started_utc` 20:47:49).

## Stage 0 (CPU, before the lease)
- Two local commits on `multi-models` above `fdeb2205c` (Gate 1.16 code + tests `0e84055cb`; governance docs + public
  Gate 1.16 report `daaeabc0d`); privacy scans 0 findings (19 + 33 staged files), 0 private files, not pushed
  (`stage0_prep/attempt001/git_commits.json`).
- Weights manifest baseline (SDAR-8B-Chat-b32, LLaDA2.2-mini) recorded in `stage0_prep/attempt001/weights_manifest_start.json`.
- Pre-registration before the lease: `stage2_screen/attempt001/wave2a_plan.json` (fast-fail, DG adaptive rule,
  Cond-Winner, cap, lambda_r32 in {0.50, 0.55}, lambda_dg in {0.75, 0.80}, Stage 2B / 3 ordering) and
  `queue/plans/stage1_2a.json`. The C2 / C3 reading (`criteria_interpretation.json`) was written while LLaDA 32K was
  running and before any Stage 2A or Stage 3 number was read.
- Interpreter note: `TRITON_INTERPRET=1` kernel tests run under the pinned interpreter + overlay (the base env's Triton
  interpreter fails the same way on the Gate 1.16 test, unrelated to Gate 1.17 code).

## Stage 1 (20:47:56-20:50:51, 0.05 lease-h)
- CUDA tests 5/5; chain capture (both modes, LLaDA / SDAR / DG, B = 1 / 4 / 8) bitwise replay-equal, 0 replay
  captures / compiles; 0 recompiles at 5 unseen lengths per model; 16 `_cond_tail` binaries, 0 spills.
- Selector vs `select_principled` at the GO states: SDAR 32K B=1 0.448x (rel_topp c128) / 0.448x (rel_damp c128);
  LLaDA 128K B=1 0.715x / 0.717x (bar 0.80x).
- Dead-head check (128K, 48 dead + 16 needle units): at sink 0.995 rel_topp keeps the full cap (128 tiles) on dead
  units, rel_damp keeps 0, needle retention 1.0 for both; CUDA vs reference parity on 20 cases.

## Stage 2A
- 20:50:51 LLaDA RULER 32K started (9 arms: rel / damp c128 at 0.40 / 0.50 / 0.65, rel sq4 at 0.50 / 0.65, Primal @95).
- `fix1` slot filled with a Stage 3 harness smoke (2 x 2 rounds, `stage3_smoke/attempt001`, not a result) of the new
  `gate1_17_e2e.py` on Wave 2A maps (DG: Gate 1.13 Primal maps + read-only Gate 1.16 dual maps under a cond selector).
- 21:26:43 LLaDA RULER 32K done (2152 s; lease 0.65 h). Accuracy (physical GLOBAL skip): Primal @95 89.10 (0.9489;
  reproduces the cited 89.10); rel_damp c128 0.40 / 0.50 / 0.65 = 88.72 (0.9358) / 88.72 (0.9564) / 85.06 (0.9773);
  rel_topp c128 = 86.41 (0.9316) / 87.37 (0.9539) / 80.83 (0.9750); rel_topp sq4 0.50 / 0.65 = 85.64 / 78.40. Paired
  vs Primal @95: rel_damp 0.50 -0.38 [-2.31, +1.54]; rel_topp 0.50 -1.73 [-2.69, -0.77]. Fast-fail passed (best 88.72
  at 0.50, 85.06 at 0.65). sq4 does not help rel_topp (cap stays c128 unless the rule says otherwise).
- 21:26:43 SDAR RULER 32K started (rel / damp c128 at 0.45 / 0.55 / 0.65, Primal @95, allkept_fa4; RMSNorm pin).
- 21:35:17 SDAR RULER 32K done (514 s; lease 0.79 h; RMSNorm pin active in all 8 arms). Primal @95 63.14 (0.9490;
  equals Gate 1.16's in-session value), allkept_fa4 60.96; rel_damp c128 0.45 / 0.55 / 0.65 = 61.79 (0.9304) / 60.32
  (0.9523) / 56.73 (0.9677); rel_topp c128 = 62.37 (0.9280) / 59.36 (0.9496) / 56.73 (0.9660). Paired vs Primal @95:
  damp 0.55 -2.82 [-6.28, +0.64], rel 0.55 -3.78 [-6.60, -0.96]. Four-cell 32K means: rel 71.07, damp 72.71
  (|diff| 1.63 pp > 1.5 -> the pre-declared DG rule runs DG GW-45K for rel_damp only).
- 21:35:17 fix1 smoke steps started (Stage 3 harness check on Wave 2A maps).
- 21:35-21:36 fix1 smoke (2 x 2 rounds; `stage3_smoke/attempt001`, not results): LLaDA module latency OK; LLaDA E2E
  OK with graphed-vs-eager parity logits bitwise equal (max |diff| 0.0) and maps equal in all 20 layers; DG real-mask
  attention OK. SDAR E2E FAILED (rc 1) before timing: `gate1_16_sdar_runner.pin_receipt()` asserts a non-empty
  RMSNorm autotune cache, which only fills on the first forward, and `gate1_17_e2e.py` called it right after model
  load. Fix: assert the pin is installed (`gate116_pinned`) after load and take `pin_receipt()` after the parity
  forward and again at the end. The failed smoke directory is retained; the freeze-generated plan re-runs the SDAR
  smoke first into `stage3_smoke/attempt002` (an added plan step only; no decision rule changed).
- Post-prereg report edits (disclosed): Stage 3 plan generation only (attention-module config lists aligned with the
  spec, DG latency includes the second recorded DG lambda point, `--parity-arm`, the SDAR smoke re-check) and the
  Stage 4 section; `dgrule` / `freeze` decision code unchanged since `wave2a_plan.json`.
- 21:36:46 dgrule: mean 32K damp 72.71 vs rel 71.07 -> DG GW-45K runs rel_damp c128 at 0.75 and 0.80 only.
- 21:36:47 LLaDA RULER 4K started (rel / damp c128 at 0.50 / 0.80).
- 21:56:57 LLaDA RULER 4K done (1210 s; lease 1.15 h). rel_topp c128 0.50 / 0.80 = 82.03 (0.8872) / 79.68 (0.9449);
  rel_damp c128 = 81.90 (0.8977) / 77.64 (0.9502). vs archived allkept 81.63: rel 0.50 +0.40 [-1.06, +2.31], damp 0.50
  +0.27 [-1.72, +2.73]; vs cited Primal 4K-95 75.90: rel 0.50 +6.13 [+3.06, +9.64], damp 0.50 +6.00 [+2.58, +9.79].
- 21:56:57 DG GW-45K rel_damp c128 lambda 0.75 started (then 0.80).
- 22:09:14 DG GW-45K rel_damp c128 lambda 0.75 done (737 s incl. ~90 s load; lease 1.36 h): 33.06 % (physical GLOBAL
  skip 0.9108, N/C 12.36, 4 / 15 runaways) vs Gate 1.13 Primal B=64 43.02 % (0.923, 4 / 15): -9.96 [-39.44, +19.77].
- 22:09:14 DG GW-45K rel_damp c128 lambda 0.80 started.
- 22:18:15 DG GW-45K rel_damp c128 lambda 0.80 done (542 s; lease 1.51 h): 46.03 % (0.9153, N/C 9.48, 4 / 15
  runaways).
- 22:18:15 FREEZE (`cond_freeze.json`, mechanical): five-cell score rel_topp 73.26 vs rel_damp 74.55 (diff -1.28 pp ->
  argmax rel_damp); cap c128 (rel_topp sq4 LLaDA 32K mean 82.02 < c128 84.10); lambda_r32 margins {0.50: -0.44,
  0.55: -1.18} -> 0.50 (LLaDA 32K 88.72 measured; SDAR 32K at 0.50 interpolated 61.06, measured in Stage 2B);
  lambda_dg: both DG points have 4 / 15 runaways -> max accuracy -> 0.80 (46.03 %). Cond-Winner = `cond:damp:0.50:c128`
  (DG: `cond:damp:0.80:c128`). The generated Stage 2B / 3 plan (14 steps) starts with the SDAR E2E smoke re-check.
- 22:18:40 SDAR E2E smoke re-check (`stage3_smoke/attempt002`) passed: parity logits bitwise (max |diff| 0.0), maps
  equal in all 36 layers; RMSNorm pin receipt N=4096 -> 8 warps, N=128 -> 1 warp after parity and at the end.
- 22:18:41 Stage 2B Primal mask recordings started (LLaDA 32K @90, @97; SDAR 32K @90), then SDAR 32K at lambda_r32.
- 22:27:20 LLaDA 32K Primal @90 / @97 recorded in session (261 s / 259 s; maps for Stage 3): 89.49 % (0.8992) and
  87.18 % (0.9688), each 26 / 26 item scores identical to the cited Gate 1.13 runs.
- 22:30:11 SDAR 32K Primal @90 recorded (171 s): 62.76 % (0.8993, N/C 10.49); vs Primal @95 -0.38 [-1.15, +0.38].
- 22:33:00 SDAR 32K at lambda_r32 = 0.50 (rel_damp c128; 169 s): 59.74 % (0.9428, N/C 10.98); vs Primal @95 -3.40
  [-6.60, -0.19] (significantly worse); vs allkept_fa4 -1.22 [-8.91, +7.05]. Below the C3 SDAR 32K bar (61.5) and
  the C2 bar (62.0); no rel_damp SDAR curve point reaches 62.0 (0.45: 61.79), so C2 / C3 cannot pass on SDAR. The
  SDAR 32K rel_damp curve is non-monotone (61.79 / 59.74 / 60.32 at 0.45 / 0.50 / 0.55): n = 26 item noise. No
  post-freeze stop rule exists (only the Stage 2A fast-fail), so Stage 3 and the Stage 2B matrix continue as planned.
- 22:33:00 Stage 3 started (LLaDA attention module).
- 22:33-22:36 Stage 3 real-mask attention modules (LLaDA 88 s, SDAR 75 s; 20 x 10 rounds). LLaDA rel_damp 0.50 x dense:
  8 x 32K 0.491 (Primal @95 0.535, EM@2B 0.748), 8 x 64K 0.501 (0.523, 0.773), 4 x 128K 0.407 (0.537, 0.787). SDAR
  rel_damp 0.50 x dense: 1 x 32K 0.677 (Primal @95 0.755, EM@2B 0.650), 4 x 32K 0.487 (0.489, 0.664), 8 x 32K 0.450
  (0.433, 0.691), 4 x 64K 0.467 (0.444, 0.677).
- 22:41:30 LLaDA E2E done (322 s): parity bitwise (max |diff| 0.0, 20 / 20 layer maps equal). rel_damp 0.50: step /
  EM@2B 0.955 / 0.912 / 0.826 (CI_hi < 1) and step / Primal @95 1.010 / 1.017 / 0.933 at 8 x 32K / 8 x 64K / 4 x 128K;
  dense speedup 8 x 64K 1.214, 4 x 128K 1.404; rel_damp 0.65 / Primal @97 1.015 / 1.044 / 0.971.
  Diagnosis of the 8 x 32K / 8 x 64K Primal gap: the cond selector's refresh is cheaper (8 x 32K in-graph attention
  refresh 3.63 vs 3.99 ms) but the HELD FoldedSparse pass is slower (attention-only 1060 vs 1001 us; inside the full
  step held - non-attention 1.80 vs 1.43 ms) although rel_damp keeps fewer optional tiles per unit (17.1 vs 25.8): its
  per-unit maximum is the c128 cap (128 tiles) vs Primal's balanced 2B cap (52), so the held consumer's critical path
  is set by the few concentrated units (load imbalance). At 4 x 128K Primal's cap is 204 and rel_damp wins (0.933).
- 22:46:32 SDAR E2E done (302 s): parity bitwise (max |diff| 0.0, 36 / 36 layer maps equal), RMSNorm pin receipt
  present. rel_damp 0.50 dense speedup 1 x / 4 x / 8 x 32K, 4 x 64K = 1.067 / 1.298 / 1.497 / 1.492 (Primal @95 1.053
  / 1.302 / 1.518 / 1.529; EM@2B 1.078 / 1.208 / 1.268 / 1.285); step / EM@2B 1.011 / 0.930 / 0.847 / 0.861; step /
  Primal @95 0.987 / 1.003 / 1.014 / 1.025. SDAR misses 1 x 32K <= EM@2B, 4 x 64K >= 1.50x and <= Primal @95 at
  B >= 4 (same held-consumer imbalance as LLaDA).
- 22:46:32 DG real-mask attention started.
- 22:47:22 DG real-mask attention done (50 s): rel_damp 0.80 real GW-45K 2633 us = 0.429x dense, 0.821x EM@2B (Primal
  B=64 2749 us = 0.448x); 128K stress 3912 us = 0.222x dense, 0.652x EM@2B (Primal 0.285x); rel_damp 0.75 0.467x /
  0.220x. DG C2 latency bars met at lambda_dg.
- 22:47:22 Stage 2B matrix started: LLaDA HumanEval (rel_damp 0.50, full mode).
- 23:11:06 LLaDA HumanEval done (rel_damp 0.50, full mode, 1444 s; lease 2.39 h): 78.66 % (physical skip 0.4971, N/C
  3.357 = 0.937x archived allkept); vs allkept 84.15 -5.49 [-10.98, 0.00]; vs cited Primal @0.50 81.71 -3.05
  [-9.15, +3.05]. Below the C3 LLaDA HE bar (81.0).
- 23:11:06 DG HumanEval (rel_damp 0.80, full mode) started.
- 23:22:00 DG HumanEval done (rel_damp 0.80, full mode, 654 s; lease 2.57 h): 96.95 % (physical skip 0.5881, N/C
  7.92) vs cited Primal @0.50 95.73 (N/C 8.34): +1.22 [-1.22, +3.66]. Meets the C3 DG HE bar (94.5).
- 23:22:00 SDAR RULER 4K (rel_damp 0.50 + allkept_fa4, full mode) started.
- 23:34:15 SDAR RULER 4K done (rel_damp 0.50 + allkept_fa4, full mode, 700 s; lease 2.76 h): rel_damp 84.73 %
  (physical skip 0.8932, N/C 5.98 = 0.96x allkept, clean S 1.192 s) vs in-session allkept_fa4 86.99 % (equals Gate
  1.16; S 1.177 s): -2.26 [-4.83, -0.14]. Below the C3 SDAR 4K bar (85.0).
- 23:34:15 SDAR HumanEval (rel_damp 0.50 + allkept_fa4, full mode) started (last step).
- 00:09:26 SDAR HumanEval done (rel_damp 0.50 + allkept_fa4, full mode, 2153 s; lease 3.36 h): rel_damp 72.56 %
  (physical skip 0.4166, N/C 8.12 = 0.964x allkept) vs in-session allkept_fa4 71.34 % (equals Gate 1.16): +1.22
  [-4.88, +7.32]. Meets the C3 SDAR HE bar (70.0). Queue drained (`final_include_fix` absent -> skipped, queue_done).

## Stage 4
- 00:09:41 Lease released and verified (`gpu_release_verification.json`): 3.364 GPU-h, compute mode Default, 0 MiB,
  0 compute clients, 0 ECC; the holder restored DEFAULT and exited; every `private/` dir already 0700 (incl.
  `reservation/attempt001/private`).
- `private_cache/` purged (2004 files; per-file SHA-256 in `purge_receipt.json` written before deletion).
- CPU closeout: a scratch dry run of `final` (outside the study) before the release showed one intermittent CPU-suite
  failure (`test_gate1_17_queue.py::test_include_order_and_fix_slots`) that did not reproduce in 5 isolated and 2
  full-suite runs; `cpu_tests()` now records failure detail and `final --retest` re-runs the suites.
- 00:11 `final --retest`: NO-GO (C1 pass, C2 fail, C3 fail, C4 pass); CPU suite 57 passed / 6 skipped, interpreter
  parity 21 passed / 5 skipped; privacy 595 files, 0 findings.
- Narrative-only correction: the worker note in summary.md gave rel_damp's LLaDA 32K gain over rel_topp at lambda 0.40
  as +1.35 pp; the matrix says +2.31 (88.72 vs 86.41). The note was fixed, an SDAR interpolation note added, and
  `final` rerun; the first computation (identical mechanical decision) is retained in `superseded_r1/`.
