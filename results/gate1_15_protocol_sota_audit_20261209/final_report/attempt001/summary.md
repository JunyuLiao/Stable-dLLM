# Gate 1.15 (D-049): Protocol & SOTA Audit — Final Summary

Date 2026-12-10. Decision: **GO** (5/5 criteria pass).

## Official configuration audit (Stage 0)
- **LLaDA2.2-mini:** matches the official settings (threshold 0.5, editing 0, max_post 16, temp 0, block 32). The handoff's expected "0.95 / 1.0 default" is refuted by the publisher code.
- **SDAR-8B-Chat-b32:** greedy, `denoising_steps = block_length`, `low_confidence_dynamic` with threshold 0.9.
  - The publisher README's dynamic example is the documented choice; OpenCompass uses 0.95 / 1.0.
- **DiffusionGemma:** generation_config is matched (canvas 256, max 48 calls, confidence 0.005, stability 1, t 0.8→0.4, EntropyBound 0.1).
- **Dense recheck:** no material sampler difference, so the official-config dense recheck was not required.
- **AIME26 cap unified:** 8192 (sealed controls) vs 32768 (Gate 0 external) resolved to **32000** for all models and arms, seeds 1001–1003, seed law `gate2|suite|id|seed`.
- **RULER 32K exposed cohorts** used a uniform cap of 128. The Gate 2 lock uses the official per-task caps.
- **LongBench-v2:** official 0-shot (128 new tokens; CoT 1024), middle truncation, "The correct answer is (X)" scorer.

## Faithful SOTA re-implementations (Stage 1)
- All methods are in `experiments/gate1_15_sota.py`, with the traceability matrix in `sota_fidelity_audit.md`.
- **Tests:** CPU 34/34 (SOTA + report) and H100 59/59.
- **Methods:** SparseD, vanilla BLASST (Alg. 1 + Alg. 2), FlashBlock and FlashBlock + SparseD (exact LSE merge), MAGE, Step-dLLM (`k_min = 1`, dense anchors), RISA (HOT/COLD, G = 8, max-after-dot pages, COLD recovery, ≠ MAGE), DUET (prefix-KV part), LoSA.
- **Gate 0 defects fixed:**
  - SparseD: now a dense selection call.
  - MAGE: first-step, per-KV-head, prefix-only selection.
  - Step-dLLM: `k_min = 1` with dense anchors.
  - RISA: the full pipeline.
  - BLASST: now vanilla rather than CTI.
- **Physical skip counts dense warm-up, anchor and seed calls as 0 %.** BLASST reads every K tile, so its physical skip is 0; its softmax/PV skip is shown separately.

## Key findings
- **Nominal budget ≠ physical work.** On the RULER cells, at the same nominal budget the selecting SOTAs physically skip 27–87 % of eligible KV64 tiles, against 95–97 % for geo. On DG B = 64 the range is 10–91 % vs 91–92 %. BLASST (0 %) and the all-kept control are excluded from these ranges.
  - Dense first, anchor and seed calls count as 0 % skip, and the canvas is always read.
  - Accuracy comparisons at a matched nominal budget therefore compare different amounts of work.
  - Gate 2 adds a matched-physical-skip rule (`gate2_candidate_protocol.json`, `operating_point_matching`).
- **SDAR 32K-95:** geo scores above every selecting SOTA, while also skipping the most. Seven of nine SOTA paired CIs exclude 0; the exceptions are LoSA (−8.1, CI includes 0) and vanilla BLASST, which ties geo (+0.6 [−9.5, +8.7]) at 0 % physical skip. The all-kept controls are within noise of geo (n = 26).
- **LLaDA 32K-95:** MAGE (34 % physical skip) and FlashBlock + SparseD (73.5 %) tie geo, which skips 94.9 %.
- **LLaDA 4K-97 (stress regime B):** geo (96.6 % physical skip) is 9.8 pp below `allkept_fa4` (71.8 vs 81.6). Step-dLLM (66 %, +5.7) and BLASST (0 % physical, 91 % PV, +9.0) score higher than geo, at far lower physical skip. MAGE and RISA tie geo at 61–65 %. `fsem:2` (Exact Mass 2B, 94.9 %) is +2.5 [−1.8, +6.8].
- **DG GraphWalks 45K B = 64 (stress regime B, n = 5):** geo scores F1 20.0 vs 60.0 for the exact all-kept control (+40 [0, +80]); RISA scores 10.7. The gw-639 smoke (n = 1) is a crash / NaN check only: MAGE 100 (10 % skip), BLASST 77.8, and Step-dLLM, SparseD and FlashBlock + SparseD 0 vs geo 100.
- **Vanilla BLASST saturates.** λ ≤ 1 caps its PV skip at 91–93 % on these trajectories, so the 95–98 % targets are unreachable, and its physical skip is 0.
- **FlashBlock's exact residual merge** recovers most of SparseD's loss on LLaDA (28.9 → 55.5 on 4K-97, 81.8 → 89.1 on 32K-95), but not on SDAR 32K-95 (48.5 → 43.9).

## Disclosed deviations
- **LLaDA in-house controls:** `em:1` / `em:2` were run as `fsem:1` / `fsem:2` (Exact Mass B / 2B with the frozen fast-lse discovery), because the Gate 1.8/1.13 LLaDA harness has no `em:k` grammar. SDAR ran `em:1` / `em:2` directly.
- **In-house controls** (`allkept_fa4`, Exact Mass B / 2B) ran on LLaDA 4K-97 and SDAR 32K-95 only. LLaDA 32K-95 and DG ran geo plus the faithful SOTAs, with `sota:allkept_exact` as the exact all-kept control.
- **DG geo reference:** the same-session geo arm of `dg_gw45k_b64_attempt002`, paired item by item (gw-639 only for the attempt004 smoke cell).
- **DG attempts (all retained):**
  - `dg_gw45k_b64`: a pre-flight refusal. The archived protocol pins `git HEAD == source_commit`, and the Gate 1.14 local commits moved HEAD. Fixed by checking ancestry plus all 43 per-file SHA-256, which are identical.
  - `attempt002`: geo completed. The first SOTA request hit a CUDA caching-allocator retry, a successful re-allocation and not an OOM, and the inherited timing guard aborted the run.
  - `attempt003`: SOTA arms only. Retries are recorded as `sota_emulation_allocation_retries`; in-house arms keep the strict abort. `sota:allkept_exact` and `sota:risa` completed at n = 5.
  - `attempt003` was then stopped with one graceful SIGINT at the arm boundary (identity-verified pid, KeyboardInterrupt unwind, the BLASST calibration written in `finally`, no SIGKILL). The remaining five arms at n = 5 could have started a ~10 min request after 3.4 h and overrun the strict 3.5 h worker cutoff. The interrupted `sota_step_dllm` directory (0 requests) is retained.
  - `attempt004`: the remaining five arms (`step_dllm`, `mage`, `sparse_d`, `blasst`, `flashblock_sparsed`) on gw-639 only (n = 1, a smoke test), with the frozen attempt003 BLASST calibration.
- **SDAR BLASST:** ran as its own cell (`sdar_ruler32k_95_blasst`, with a same-cell geo), because the item-major SDAR runner needs the Algorithm-2 calibration before routes are built.
- **Queue drivers** were replaced four times, only while waiting or while a worker ran under the previous driver. Apart from the SIGINT above, no worker or MPS client was signalled. Each replacement and the stop are logged in `queue.jsonl`.

## Exposed-dev sanity (Stage 2; previously examined prompts, not a claim)
SOTA arms are algorithmic emulations over one exact FP32 consumer, so S/N and W are instrumented audit-pass times and not kernel speed. Δ is the item-paired difference vs `geo:2:disc=fast` with a 95 % bootstrap CI.

In-house controls: `allkept_fa4`, `em:1`/`em:2` (`fsem:1`/`fsem:2` = Exact Mass B/2B with fast discovery on LLaDA) ran on LLaDA 4K-97 and SDAR 32K-95. LLaDA 32K-95 and DG GW-45K ran geo plus the faithful SOTAs. This session's LLaDA `geo:2:disc=fast` outputs are bit-identical to Gate 1.13 (4K-97 130/130, 32K-95 26/26).

| Cell | Arm | n | Acc | Phys. skip | PV skip | Dense calls | N/C | T | S/N ms | W s | Δ vs geo [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| RULER 4K-97 (llada) | `geo:2:disc=fast` | 130 | 71.79 | 96.6% | — | — | 4.77 | 43.0 | 220.1 | 2.5 | ref |
| RULER 4K-97 (llada) | `sota:allkept_exact` | 130 | 80.91 | 0.0% | 0.0% | 100.0% | 3.82 | 44.6 | 360.2 | 3.4 | +9.12 [+4.37, +14.03] |
| RULER 4K-97 (llada) | `sota:sparse_d` | 130 | 28.87 | 85.2% | 85.2% | 11.9% | 8.42 | 43.5 | 190.3 | 4.0 | -42.92 [-51.47, -34.36] |
| RULER 4K-97 (llada) | `sota:mage` | 130 | 71.81 | 61.2% | 61.2% | 23.8% | 4.20 | 44.0 | 255.5 | 2.6 | +0.01 [-6.35, +6.22] |
| RULER 4K-97 (llada) | `sota:step_dllm` | 130 | 77.46 | 66.0% | 66.0% | 28.9% | 4.10 | 42.8 | 268.6 | 2.7 | +5.67 [+0.69, +10.78] |
| RULER 4K-97 (llada) | `sota:risa` | 130 | 72.31 | 65.3% | 65.3% | 0.0% | 3.90 | 44.9 | 283.3 | 2.7 | +0.51 [-6.19, +6.87] |
| RULER 4K-97 (llada) | `sota:blasst` | 130 | 80.82 | 0.0% | 91.0% | 0.0% | 3.91 | 44.0 | 268.5 | 2.6 | +9.03 [+4.58, +13.73] |
| RULER 4K-97 (llada) | `sota:flashblock_sparsed` | 130 | 55.54 | 83.7% | 83.7% | 13.4% | 7.46 | 45.6 | 209.9 | 3.9 | -16.26 [-24.28, -8.58] |
| RULER 4K-97 (llada) | `allkept_fa4` | 130 | 81.63 | 0.0% | — | — | 3.75 | 44.6 | 235.3 | 2.2 | +9.83 [+4.99, +14.79] |
| RULER 4K-97 (llada) | `fsem:1` | 130 | 50.38 | 96.6% | — | — | 5.55 | 40.7 | 201.1 | 2.6 | -21.41 [-28.53, -14.50] |
| RULER 4K-97 (llada) | `fsem:2` | 130 | 74.31 | 94.9% | — | — | 4.12 | 43.6 | 230.7 | 2.3 | +2.51 [-1.77, +6.78] |
| RULER 32K-95 (llada) | `geo:2:disc=fast` | 26 | 89.10 | 94.9% | — | — | 3.82 | 29.2 | 1249.5 | 9.2 | ref |
| RULER 32K-95 (llada) | `sota:allkept_exact` | 26 | 90.26 | 0.0% | 0.0% | 100.0% | 3.92 | 29.7 | 1275.9 | 9.9 | +1.15 [+0.00, +3.08] |
| RULER 32K-95 (llada) | `sota:risa` | 26 | 83.33 | 64.2% | 64.2% | 0.0% | 3.84 | 29.7 | 1186.7 | 9.0 | -5.77 [-15.38, +0.77] |
| RULER 32K-95 (llada) | `sota:step_dllm` | 26 | 81.79 | 60.3% | 60.3% | 29.7% | 4.24 | 29.8 | 1110.2 | 9.1 | -7.31 [-19.23, +0.77] |
| RULER 32K-95 (llada) | `sota:mage` | 26 | 89.49 | 34.2% | 34.2% | 24.4% | 4.10 | 30.0 | 1103.1 | 8.9 | +0.38 [+0.00, +1.15] |
| RULER 32K-95 (llada) | `sota:sparse_d` | 26 | 81.79 | 71.1% | 71.1% | 25.1% | 3.98 | 29.8 | 1129.6 | 8.9 | -7.31 [-16.92, -0.38] |
| RULER 32K-95 (llada) | `sota:blasst` | 26 | 82.18 | 0.0% | 91.1% | 0.0% | 4.14 | 29.3 | 1150.0 | 9.2 | -6.92 [-18.85, +1.15] |
| RULER 32K-95 (llada) | `sota:flashblock_sparsed` | 26 | 89.10 | 73.5% | 73.5% | 22.6% | 4.43 | 30.2 | 1067.1 | 9.3 | +0.00 [+0.00, +0.00] |
| RULER 32K-95 (sdar) | `geo:2:disc=fast` | 26 | 65.26 | 94.9% | — | — | 10.43 | 27.5 | 115.0 | 6.2 | ref |
| RULER 32K-95 (sdar) | `allkept_fa4` | 26 | 60.96 | 0.0% | — | — | 10.78 | 31.3 | 89.4 | 6.0 | -4.29 [-16.99, +6.15] |
| RULER 32K-95 (sdar) | `em:1` | 26 | 60.00 | 94.9% | — | — | 10.48 | 28.0 | 99.6 | 6.0 | -5.26 [-14.68, +1.60] |
| RULER 32K-95 (sdar) | `em:2` | 26 | 64.68 | 90.0% | — | — | 10.61 | 29.9 | 98.3 | 6.0 | -0.58 [-2.88, +1.15] |
| RULER 32K-95 (sdar) | `sota:allkept_exact` | 26 | 64.81 | 0.0% | 0.0% | 100.0% | 10.60 | 28.2 | 421.0 | 12.3 | -0.45 [-10.58, +7.76] |
| RULER 32K-95 (sdar) | `sota:sparse_d` | 26 | 48.53 | 86.4% | 86.4% | 9.0% | 11.14 | 32.3 | 235.6 | 9.2 | -16.73 [-29.62, -5.58] |
| RULER 32K-95 (sdar) | `sota:mage` | 26 | 47.76 | 50.1% | 50.1% | 9.3% | 10.70 | 32.1 | 231.8 | 8.9 | -17.50 [-29.94, -6.67] |
| RULER 32K-95 (sdar) | `sota:step_dllm` | 26 | 47.76 | 69.0% | 69.0% | 20.6% | 11.96 | 29.5 | 243.7 | 9.5 | -17.50 [-30.19, -6.73] |
| RULER 32K-95 (sdar) | `sota:risa` | 26 | 50.19 | 78.9% | 78.9% | 0.0% | 10.28 | 31.8 | 258.2 | 9.2 | -15.06 [-27.88, -3.53] |
| RULER 32K-95 (sdar) | `sota:flashblock_sparsed` | 26 | 43.91 | 86.6% | 86.6% | 8.8% | 11.39 | 33.6 | 253.9 | 9.8 | -21.35 [-36.73, -7.69] |
| RULER 32K-95 (sdar) | `sota:flashblock` | 26 | 23.97 | 74.3% | 74.3% | 25.5% | 14.00 | 42.5 | 263.4 | 12.3 | -41.28 [-59.10, -23.97] |
| RULER 32K-95 (sdar) | `sota:duet` | 26 | 51.60 | 26.5% | 26.5% | 24.3% | 10.92 | 29.5 | 226.3 | 8.6 | -13.65 [-25.96, -3.40] |
| RULER 32K-95 (sdar) | `sota:losa` | 26 | 57.12 | 71.1% | 71.1% | 8.2% | 12.27 | 29.7 | 451.4 | 14.5 | -8.14 [-20.19, +1.60] |
| RULER 32K-95 (sdar) | `geo:2:disc=fast` | 26 | 62.24 | 94.9% | — | — | 10.19 | 27.2 | 105.9 | 5.9 | ref |
| RULER 32K-95 (sdar) | `sota:blasst` | 26 | 62.88 | 0.0% | 93.0% | 0.0% | 12.10 | 31.3 | 271.2 | 10.3 | +0.64 [-9.49, +8.65] |
| GraphWalks 45K dev15 B=64 (first 5) (dg) | `geo:2:disc=fast` | 5 | 20.00 | 92.4% | — | — | 8.91 | 21590.8 | 31.8 | 29.4 | ref |
| GraphWalks 45K dev15 B=64 (first 5) (dg) | `sota:allkept_exact` | 5 | 60.00 | 0.0% | 0.0% | 100.0% | 9.48 | 13694.4 | 147.6 | 80.8 | +40.00 [+0.00, +80.00] |
| GraphWalks 45K dev15 B=64 (first 5) (dg) | `sota:risa` | 5 | 10.67 | 64.7% | 64.7% | 0.0% | 36.32 | 16120.2 | 91.4 | 218.3 | -9.33 [-28.00, +0.00] |
| GraphWalks 45K dev15 B=64 (gw-639 smoke) (dg) | `geo:2:disc=fast` | 1 | 100.00 | 90.6% | — | — | 7.06 | 4041.0 | 28.5 | 5.7 | ref |
| GraphWalks 45K dev15 B=64 (gw-639 smoke) (dg) | `sota:step_dllm` | 1 | 0.00 | 49.3% | 49.3% | 13.4% | 18.57 | 32768.0 | 106.5 | 262.4 | -100.00 [-100.00, -100.00] |
| GraphWalks 45K dev15 B=64 (gw-639 smoke) (dg) | `sota:mage` | 1 | 100.00 | 10.3% | 10.3% | 14.5% | 6.88 | 3730.0 | 83.1 | 11.4 | +0.00 [+0.00, +0.00] |
| GraphWalks 45K dev15 B=64 (gw-639 smoke) (dg) | `sota:sparse_d` | 1 | 0.00 | 85.7% | 85.7% | 7.7% | 12.95 | 24914.0 | 96.4 | 129.2 | -100.00 [-100.00, -100.00] |
| GraphWalks 45K dev15 B=64 (gw-639 smoke) (dg) | `sota:blasst` | 1 | 77.78 | 0.0% | 91.1% | 0.0% | 10.81 | 9113.0 | 105.5 | 45.3 | -22.22 [-22.22, -22.22] |
| GraphWalks 45K dev15 B=64 (gw-639 smoke) (dg) | `sota:flashblock_sparsed` | 1 | 0.00 | 90.9% | 90.9% | 2.2% | 45.59 | 22212.0 | 91.2 | 371.4 | -100.00 [-100.00, -100.00] |

**Cross-session reproducibility** (per-item output SHA-256 vs earlier gates):
- llada_ruler4k_97 geo vs Gate 1.13: 130/130 identical outputs; score 71.79 now vs 71.79 then.
- llada_ruler32k_95 geo vs Gate 1.13: 26/26 identical outputs; score 89.10 now vs 89.10 then.
- sdar_ruler32k_95 geo vs Gate 1.14: 18/26 identical outputs; score 65.26 now vs 61.67 then.
- sdar_ruler32k_95 em:1 vs Gate 1.14: 19/26 identical outputs; score 60.00 now vs 59.68 then.
- sdar_ruler32k_95 em:2 vs Gate 1.14: 18/26 identical outputs; score 64.68 now vs 60.26 then.
- sdar_ruler32k_95 allkept_fa4 vs Gate 1.14: 26/26 identical outputs; score 60.96 now vs 60.96 then.
- sdar_ruler32k_95 geo vs the geo rerun in sdar_ruler32k_95_blasst (same session): 18/26 identical outputs; score 65.26 now vs 62.24 then.
- LLaDA reproduces bit-for-bit. SDAR's all-kept path reproduces, but its in-house sparse selection path is not bit-reproducible across sessions.
  - So the SDAR exposed-dev accuracy has cross-session variance at n = 26.
  - Gate 2 should pin, or average over, run-to-run variation for SDAR.

## Gate 2 candidate protocol (`gate2_candidate_protocol.json`)
- **Primary endpoints:** fresh RULER (seed 20261215) at 4K (n = 260) and 32K (n = 130) for LLaDA and SDAR, with Holm correction and item-paired bootstrap.
- **Secondary endpoints:**
  - RULER 128K (n = 65).
  - DG GraphWalks: 45K parents reserve (n = 31) and 90K BFS reserve (n = 26). The GW-45K BFS reserve was exposed by the 2026-11-23 sweep and is excluded.
  - SDAR LongBench-v2 (503, never examined by SDAR).
- **Previously examined stress:** AIME26 (30 problems × 3 seeds, cap 32000), DG/LLaDA LongBench-v2 and HumanEval.
- **Dual-Regime operating points:**
  - A (lossless): RULER 32K-95, RULER 4K-95, HE-50.
  - B (stress): RULER 4K-97, GW B = 64.
- **GPU-hour estimate:** 78.8 h in total (formula and caveats in the JSON).

## Hygiene, sealing and release
- **Frozen kernels:** both hashes asserted in every stage. Global_Supervisor untouched: True. Historical results and code untouched: True. SDAR weights untouched: True.
- **Sealing:** Stage 0 read the Gate 2 reserves for metadata only. Stage 2 opened only the exposed-dev cohorts. GW reserve 0-overlap proofs pass: True.
- **Privacy scan:** 0 findings, 0 exceptions, 0 private dirs not at 0700, private_cache purged: True.
- **H100 release:** verified, Default / 0 MiB / 0 clients / ECC {'corrected_aggregate': 0, 'corrected_volatile': 0, 'uncorrected_aggregate': 0, 'uncorrected_volatile': 0}, GPU hours 3.36 (< 4.0).

## GO / NO-GO

- 1_official_audit: **PASS**
- 2_faithful_sota_tests: **PASS**
- 3_exposed_dev_clean_all_models: **PASS**
- 4_inventory_and_protocol: **PASS**
- 5_hygiene_sealing_release: **PASS**
