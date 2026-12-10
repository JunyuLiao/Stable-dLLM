# Gate 1.16 exploration log (draft, appended during the run)

- 09:19:38Z lease acquired (EXCLUSIVE_PROCESS + private MPS), GPU idle / Default before.
- Stage 0B first launch failed in my diagnostic wrapper (plain runs logged logits with the logger disabled);
  retained as `sdar_determinism/procA_failed001`; fixed and relaunched.
- Stage 0B: unpinned processes A/B -> 0/20 checksum streams identical across processes (16/16 within);
  first divergence = prefill K (layer 0 / 17) -> root cause flash_attn Triton RMSNorm autotune (per-process
  timing). Pin (legacy heuristic num_warps) -> 20/20 identical across processes, 84,964 checksums each.
- Stage 0C capture: 8 cells. DG HumanEval worker exited rc=1 after generation in the inherited post-run
  verify (needs `--mode full` clean files); snapshots complete, receipt discloses it.
- Queue incident 09:51Z: two Stage 1 waiters (a `bash -c` waiter I believed had exited, plus its
  replacement) both launched `gate1_16_stage1.py all` 4 s apart. The later one was stopped with SIGTERM
  after 29 s (rc 241), during the CUDA unit-test phase, before any timed section. The surviving worker's
  test receipt is re-verified by a standalone `tests` rerun.
- Stage 1 first `all` run failed: Triton 3.7 `JITFunction` has no `.cache` (compiled binaries live in
  `device_caches[dev][0]`); the unit test's recompile check had been vacuous. Fixed with
  `gate1_16_kernels.compiled_binaries()`; failed log kept (`s1_all_failed001.log`).
- Stage 1 chain audit saw 1 compile at an unwarmed power-of-two bucket; the bucket-warmed `recompile`
  subcommand shows 0 unseen-length compiles on LLaDA / SDAR / DG (rule: BT / BC / BK pow2 buckets).
- Stage 0C mechanical minimax decision was degenerate (cap c128, geo lambda 0.76 -> ~99 % skip); a
  disclosed amendment (`stage0_decision_amendment.json`, mechanical file untouched) chose cap sq4 and
  lambda_u geo 0.37 / georen 0.54 / naive 0.33. The mechanical point ran on LLaDA 32K as a labelled
  check: 73.72 % at 99.03 % skip (degenerate, as predicted).
- Wave 2A LLaDA 32K: in-session Primal reproduces Gate 1.13 32K-95 bit-for-bit (26 / 26 output SHA-256,
  89.10 %). Dual geo 85.64 % @ 95.64 % skip, georen 84.10 % @ 95.75 %, naive 81.79 % @ 95.73 %.
- Stage 2A SDAR masks: `--record-masks 20` keeps 20 of SDAR's 36 layers; Stage 3's 36-layer own-mask E2E
  therefore uses the Wave 2B SDAR 32K step, which re-runs lambda_u and Primal with `--record-masks 36`
  (doubles as a cross-session determinism check under the RMSNorm pin).
- Wave 2A SDAR 32K (RMSNorm pin, one process, item-major): Dual geo 63.33 % @ 93.01 % skip, Primal
  63.14 % @ 94.90 %, georen 62.05 %, naive 61.67 %, allkept_fa4 60.96 % (= the Gate 1.15 value).
- Wave 2A LLaDA 4K: Dual geo 81.67 % @ 90.13 % (allkept 81.63 %, Primal 4K-95 75.90 %), georen 82.95 % @
  90.14 %, naive 81.37 % @ 90.78 %, matched stress lambda 0.91: 70.76 % @ 97.11 % (Primal 4K-97 71.79 % @ 96.65 %).
- Adaptive rule (pre-declared): georen mean 76.37 vs geo 76.88 over LLaDA 32K / SDAR 32K / LLaDA 4K ->
  no DG georen arm (`adaptive_rule_outcome.json`).
- Wave 2A DG GW-45K Dual geo lambda_u: 27.63 % @ 86.86 % skip, 5 / 15 runaways (Primal B=64 43.02 % @ 92.3 %,
  4 / 15). The DG constraint (<= 2 / 15) fails at lambda_u. At sq4 the cap binds for ~90 % of DG units
  (Stage 0C: lambda 0.10 -> 0.40 moves skip_all only 84.5 -> 85.5 %), so a per-block-size lambda cannot buy
  coverage. Before any lambda_dg run, the coded default (which duplicated the tiles:64 stress lambda) was
  replaced by `LAMBDA_DG_RULE` (coverage-max sweep lambda with skip_all >= 0.75 at the frozen cap -> 0.10).
- DG worker naming (inherited, read-only Gate 1.8 worker): the per-arm protocol file is
  `Path(arm_dir).with_suffix('.json')`, so `dual_geo_0.37_sq4` writes `dual_geo_0.json`; two geo arms in one
  DG output dir would collide, so every Gate 1.16 DG step runs at most one arm per family per directory.
- Wave 2A DG GW-45K naive_topp: 46.80 % @ 87.06 % skip, 4 / 15 runaways (geo 27.63 %, 5 / 15); winner - naive
  on DG -19.17 pp [-45.61, +7.27] (15 items, runaway-dominated F1). On every R = 32 cell geo beats naive:
  LLaDA 32K +3.85 [-0.77, +8.46], SDAR 32K +1.67 [0.00, +3.33], LLaDA 4K +0.29 [-0.92, +1.51].
- 11:02Z freeze (pre-registered rule, `gate1_16_report.py freeze`): winner dual:geo:0.37:sq4 (mean 76.88 vs
  georen 76.37 on the common cells; both meet the 32K >= 90 % skip constraint); DG constraint missed ->
  lambda_dg_needed (Criterion 3 at best PARTIAL_R32_UNIVERSAL). Wave 2B plan generated (`wave2b_plan.json`),
  driver launched 11:04Z at 1.71 lease-h.
- Wave 2B LLaDA 32K Pareto: lambda 0.14 89.10 % @ 90.77 %; 0.37 85.64 % @ 95.64 %; 0.54 78.72 % @ 97.60 %
  (Primal 89.49 @ 89.92 / 89.10 @ 94.89 / 87.18 @ 96.88).
- Wave 2B LLaDA 4K Pareto: 0.14 80.21 % @ 77.30 %; 0.54 81.06 % @ 93.62 %; 0.77 76.24 % @ 96.01 %
  (Primal 4K-95 75.90 @ 95.02, 4K-97 71.79 @ 96.65).
- Wave 2B SDAR 32K (one process, --record-masks 36): lambda_u and Primal reproduce Wave 2A 26 / 26 output
  SHA-256 across sessions (RMSNorm pin confirmed); 0.14 60.26 % @ 86.68 %; 0.54 60.00 % @ 95.96 %.
- Wave 2B LLaDA HumanEval (full, clean timing): lambda_u 81.10 % @ 54.02 % skip, N/C 3.394 (0.948x allkept
  3.581); vs allkept 84.15 -3.05 [-7.93, +1.83]; vs Primal HE-50 81.71 -0.61 [-6.10, +4.88].
- Wave 2B SDAR 4K (full): lambda_u 86.17 % @ 87.84 % skip vs in-session allkept 86.99 %: -0.82 [-2.09, +0.33];
  0 timed captures / compiles, 130 / 130 clean token matches.
- Wave 2B SDAR HumanEval (full): lambda_u 73.17 % @ 40.94 % skip vs in-session allkept 71.34 %: +1.83
  [-3.05, +7.32] (Primal HE-50 reference 60.98 %).
- Wave 2B DG GW-45K stress lambda 0.73: 48.49 % @ 90.62 % skip, 3 / 15 runaways (Primal B=64 43.02 % @ 92.30 %,
  4 / 15): +5.46 [-15.00, +26.38]. lambda_u gave 27.63 % (5 / 15): a ~21 pp swing between neighbouring
  lambdas on 15 runaway-dominated items.
- Stage 3 plan (`stage3_plan.json`): matched-95 arm none for LLaDA (lambda_u realizes 95.64 %), SDAR
  dual:geo:0.54:sq4 (95.96 %).
- Wave 2B DG per-block-size lambda_dg = 0.10 (LAMBDA_DG_RULE): 45.42 % @ 86.26 % skip, 5 / 15 runaways (fails
  the <= 2 bar; +2.40 [-27.25, +33.13] vs Primal B=64). No clean separate lambda_dg exists at cap sq4.
  Report rule made precise before the final computation: PARTIAL_R32_UNIVERSAL requires the labelled
  lambda_dg to pass the DG GW-45K bar; otherwise C3 = FAIL.
- Wave 2B DG HumanEval (full): lambda_u 96.34 % @ 41.57 % skip vs Primal HE-50 95.73 %: +0.61 [-3.05, +4.27].
  Wave 2B ended 13:13Z at 3.90 lease-h. Stage 3 CPU pre-check: every recorded map set yields complete first
  refresh events (LLaDA 20 / SDAR 36 / DG 5 layers) and refresh rates; Stage 3 queue launched 13:14Z.
- Stage 3 attempt (13:14Z) halted after 26 s in `s3_llada_latency` (log `s3_llada_latency_failed001.log`;
  empty output dir `stage3_latency/attempt001/llada_latency` retained): the planted-stress maps were
  replicated batch x (batch * heads) times, so 4 x 131072 produced B^2 units and the FoldLists shape check
  refused them (1 x 32K-real, 4 / 8 x real and 1 x 131072 had completed but were not written). Fix:
  `replicate()` takes units per request (unit test `test_replicate_rows_are_batch_times_units_per_request`);
  relaunched as `stage3_r2.json` with the LLaDA latency output in `llada_latency_r2` (other steps unchanged).
- Stage 3 r2 `s3_dg_latency` failed in warm-up (24.5 s; log `s3_dg_latency_failed001.log`; non-halting step,
  queue continued): the no-BOS consumer path (EM@2B held) read `.value` from `G.sparse(..., lse=False)`, which
  returns the output tensor itself (as in Gate 1.13 `held_em`). The fix waits until the running E2E workers exit,
  because each worker hashes its source files at completion; DG then reruns into `dg_latency_r2`.
- Stage 3 LLaDA module latency (`llada_latency_r2`, 20 x 10 rounds, real ragged 32K maps, planted 128K): Dual
  lambda_u / Primal 0.815 / 0.910 / 0.935 at 32K B = 1 / 4 / 8; 0.836 / 0.850 / 0.847 at 128K B = 1 / 4 / 8.
- Stage 3 SDAR module latency: lambda_u / Primal 0.902 (1 x 32K), 1.020 (4 x 32K), 1.102 (8 x 32K), 1.021 /
  1.097 (64K B = 1 / 4): at 93.0 % realized skip vs Primal 94.9 % the Dual keeps more tiles; matched-95
  (lambda 0.54) / Primal 0.836 / 0.872 / 0.916 at 32K.
- Stage 3 E2E (parity pass on both models: bitwise logits, argmax 1.0, every layer's selection map equal).
  LLaDA lambda_u speedup vs dense 1.067 (1 x 32K) ... 1.228 (8 x 64K), 1.355 (4 x 128K); step / EM@2B CI_hi
  0.905 and 0.859. SDAR lambda_u 1.296 / 1.470 / 1.514 (4 x 32K / 8 x 32K / 4 x 64K) but 1 x 32K step / EM@2B
  1.006 (> 1); matched-95 1.350 / 1.569 / 1.551 and 0.997.
- 13:24Z: DG consumer fix applied after the E2E workers exited (their source hashes are pre-fix and
  consistent with what ran; the DG fix touches only `dg_latency`). DG latency relaunched as `dg_latency_r2`.
- Stage 3 DG latency (`dg_latency_r2`, 20 x 10 rounds): 45K real maps lambda_u 0.439x dense (stress lambda
  0.73: 0.426x; Primal B=64 0.448x; EM@2B 0.523x); planted 128K lambda_u 0.270x dense (Primal B=102 0.285x,
  EM@2B 0.339x). Stage 3 ended 13:25Z at 4.10 lease-h.
- Stage 4: purge (Stage 0 Q/K snapshots + private_cache, 2672 files, per-file SHA-256 in
  `final_report/attempt001/purge_receipt.json`), then lease released 13:26Z and verified (Default compute mode,
  0 MiB, 0 clients, 0 ECC, 4.114 GPU-h). The report's CPU dry run before release showed NO-GO driven by C2
  (LLaDA 32K stress pair significantly worse) and C3 (LLaDA 32K and DG GW-45K); no further GPU measurement
  could change that, so no extra GPU time was spent.
- First `final` computation (13:27Z, kept in `final_report/attempt001/superseded_r1/`): NO-GO with C1 = False and
  C5 = False in addition to the substantive C2 / C3 failures. Two closeout defects, both remediated:
  (1) privacy scan: `reservation/attempt001/private` had mode 0775 (created by the reservation tool); chmod 0700
  after release, no other private dir affected. (2) C1 CPU parity: my harness had run the whole Gate 1.16 suite
  under `TRITON_INTERPRET=1`; 3 `test_dual_refresh_matches_reference` cases then fail because the frozen
  Gate 1.13 fast-lse discovery kernel is outside its documented interpreter scope (interpreter log-mass off by
  up to 1.5e10 vs its CPU reference), while `select_threshold` equals `threshold_reference` bit-for-bit on either
  log-mass (`cpu_interpreter_diagnosis.json`). The CPU check now mirrors the Gate 1.13 protocol (plain CPU suite +
  interpreter run of the select_threshold kernel tests); the full-suite interpreter run stays in
  `cpu_tests.json` as informational. Neither remediation can change the NO-GO (C2, C3).
