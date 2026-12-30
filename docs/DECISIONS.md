> **Current State Pointer (2026-12-30):** this file is ordered oldest first, so the latest verified entries are at the **bottom**.
> The newest entry is "Close Stage 2 Lease 3B (D-120) and Stage 2". For the current state and next steps, read the top of [`HANDOFF.md`](../HANDOFF.md).

# Decisions and negative results (chronological)

## 2026-11-20 — Measure LLaDA RULER4K130 accuracy on a six-target sparsity grid

- Set six targets from 90% through 97%. Calibrate on physical counts from
  26 disjoint prompts and plot official accuracy at achieved denoising tile
  sparsity. The largest final deviation from target was 0.49 percentage points.
- Apply the historical temporal T argmax-flip EMA to the Gaussian32 V2-CTI
  row risk before the head's maximum. All 36 method–target cells were
  independently verified, with 31 generated for this sweep and five reused.
  [Figure and data](../results/llada22_ruler4k130_accuracy_curves_20261120/attempt002/publication/attempt001/README.md).

## 2026-11-20 — Compare value-aware and query-weighted selectors near 96% on LLaDA

- Freeze 95.495805% measured denoising tile sparsity from the preceding
  mass panel. Independently count-calibrate V2-CTI, cumulative D128,
  native C-gate V2-CTI and prior-confidence V2-CTI. Rerun all four controls
  for clean timing and verify their historical work and token hashes.
- All value-aware arms beat mass ranking on the paired official score.
  V2-CTI and the two query-weighted arms also had lower mean request time
  than mass, with all three latency intervals below parity. No value-aware
  score interval shows a clear gain over BLASST-CTI. The query-weighted arms
  were 0.42 and 0.52 sparsity points sparser than unweighted V2-CTI. Their
  lower point scores do not isolate the effect of row identity.
  [Verified report](../results/llada22_ruler4k130_value_s96_20261120/attempt001/publication/attempt001/README.md).

## 2026-11-20 — Find shared high-sparsity accuracy degradation on LLaDA RULER4K130

- Use a drop of at least 5.0 points versus the same-path all-kept sparse
  FA4 control for each baseline. Report paired intervals. Calibrate BLASST
  by physical counts on 26 disjoint prompts after measuring each mass arm.
- The first tested shared degradation point is nominal 98% with 96.66% mass
  and 97.11% BLASST-CTI pooled denoising sparsity. At nominal 96.5%, only
  mass crossed the threshold. All 780 requests passed verification. The
  cohort search is exploratory. [Report](../results/llada22_ruler4k130_sparsity_sweep_20261120/attempt002/summary.md).

## 2026-11-20 — Transfer RULER4K130 at 70% to LLaDA2.2-mini

- Compare native Flash SDPA, dense and all-kept FA4, exact top-30%-keep mass,
  BLASST-CTI, Gaussian32 V2-CTI and cumulative D128 across all 20 denoising
  layers. Native prefill/commit stay dense. Freeze the measured mass rate
  before separate count-only calibrations. Use the prior 130 prompts and
  official caps, with held-out development and calibration splits.
- The pinned native sampler preserves model-specific block32, editing,
  anti-loop and stop behavior. Refresh arms use four-call support reuse after
  each block or edit reset. The new kernels use only the 32 live query rows.
  The threshold selector checks matched their same-state reference supports
  on 39 development requests. Primary execution is source-bound at
  `edd2be14`. See [the protocol](../results/llada22_ruler4k130_s70_20261120/attempt001/protocol.json).
- The complete panel gives no clear value-aware advantage over mass or
  BLASST-CTI at these pooled operating points. Mass ranked first on official
  score. All sparse settings met the 65–70% denoising tile range. Native
  trajectories produced similar output lengths and calls per request, while
  discovery and support packing consumed the saved sparse attention time.
  See [the report](../results/llada22_ruler4k130_s70_20261120/attempt001/publication/attempt001/README.md).

## 2026-11-07 — Completed BLASST/CTI/C-gate follow-up conclusions

- All18variant panels3261requests and approved180fresh TraDo AIME controls
  are officially scored and audited; final binding6f82fd8c. Source/spec,
  inputs/model revisions,native samplers,scorers,failed attempts and stopped
  DiffusionGemma preserved. Readable final result under
  `results/multimodel_followups_20261105/final_20261107/attempt001/publication001/`.
- BLASST-CTI plus independent calibration avoids LLaDA's original BLASST
  short-output collapse: AIME33/90 vs0;HE128/164 vs2; meanHE233.5vs32.5tokens.
  Initialization and threshold both changed; no fixed-threshold causal claim.
  LLaDAHE remains below all-kept FA4 by6.10pp,paired95%CI[-11.59,-.61].
- C-gate gives no consistent improvement over preservedV2-CTI. Retain five
  full-panel target misses; do not relabel them matched sparsity. LLaDA
  AIMEclosestcalibration46.14% and full44.93%;other four drifted from band.
  No accuracy-directed threshold retuning or target-driven full-panel reruns.
- Fresh TraDo AIME controls native9/90/all-kept6/90;BLASST-CTI4/90,C-gate8/90.
  Old controls/V31/V3a/V2/BLASST remain separate exploratory references due
  unresolved exact native all-kept AIME trajectory drift. New variants replay
  fresh all-kept exactly; no historical replay gate is falsely called passed.
- TraDoLB BLASST-CTI83/180 vsV31 76,+3.89pp[.56,7.78];LLaDALB140/395vsV31
  145,-1.27pp[-3.80,1.27],different physical sparsities98.46%vs99.44%.
  Paired intervals question-clustered,threeAIMEseeds byproblem,exploratory
  andunadjusted;non-significance not noninferiority. No clean latency claim.
- Source/scorer/shard/private-hash/calibration/observer/layer/privacy/fairness
  and769historical-hash audits pass. H100idle at close; all attempts retained.

## 2026-11-06 — TraDo AIME historical replay drift and fresh matched controls

- TraDo AIME01 seed42 failed exact all-kept output/count replay before new
  selector installation. A bounded native-only diagnostic repeats exactly
  twice at1164tokens,N469,C292; historical1439,N563,C361. HumanEval0 still
  replays exactly. Cause unresolved; do not attribute native drift to CTI.
- User explicitly approved fresh matched native dense/all-kept AIME controls,
  preserving historical results separately. New360request immutable attempt:
  180controls then180BLASST-CTI/C-gatedV2-CTI. Keep original model/runtime,
  prompt30x3seeds,cap2000,sampler and official scorer. Gate new variants on
  exact fresh AIME all-kept replay. Old AIME V31/V3a references remain
  historical exploratory; no exact trajectory-matched claim across drift.
- Seven independent C-gate cells run first; fresh AIME queue waits for their
  completion and idle H100. No native sampler modifications or target changes.
  Protocol `docs/TRADO_AIME_FRESH_CONTROLS_20261106.md`;source dcfb86bd,
  binding ac273fff. Do not overwrite any completed panel or failed attempt.

## 2026-11-05 — Ordered BLASST/CTI/native C-gate follow-up

- User authorizes18 new model/benchmark/variant cells (3261 requests):
  non-CTI BLASST LongBench first, then BLASST-CTI, then native C-gated
  V2-CTI across AIME/HumanEval/RULER/LongBench. Previous cohorts are
  exploratory; preserve all prior results and stopped DiffusionGemma scope.
- Every cell calibrates counts independently:48–52% on short/mid tasks,
  97.5–98.5% on LongBench. Keep closest count-only point when unreachable;
  retain full-panel misses without accuracy-directed retuning or retries.
- C-gate keeps native first-call weight4 and fixed beta3,tau2.5,gamma.65.
  Observe native confidence/transfer decisions without changing token writes
  or RNG. LLaDA top1 is captured before native final-round edit suppression;
  reset position histories after structural edits. No posterior mask-based
  reconstruction of sampler transfer decisions.
- 22 focused CPU tests pass, including native LLaDA M2T/T2T/edit/loop code
  and TraDo distribution/transfer replay with identical tokens, forward
  inputs and RNG. CUDA/operator/control qualification remains required
  before benchmark generation. New spec/source and attempt remain separate.

## 2026-10-10 — Freeze AIME26/RULER128K value-selector performance inputs

- Freeze `results/v31_value_performance_20261010/` as a new, resumable
  performance panel. AIME26 uses all 30 problems × seeds 42/43/44 and the
  1,728-token fixed-budget control target (46.1964% pooled physical GLOBAL
  sparsity). RULER128K uses 104 deterministic cells, eight per each of the 13
  pinned RULER tasks, with the existing 8,192-token / 128-KV-block budget.
- Exact greedy remains excluded. The panel includes dense FULL/PIECEWISE,
  all-kept FA4, the current control, V1, V2, V3a, and approximate batch-8.
  V1/V2 thresholds must be calibrated separately per workload against measured
  fixed-budget GLOBAL work; no requested budget is reported as achieved
  sparsity.
- Both pools passed CPU binding checks. GPU generation is currently blocked by
  the execution environment (`nvidia-smi` has no device and PyTorch reports
  zero CUDA devices). No accuracy or timing conclusion follows until an
  authenticated H100 resumes the frozen shards.


## V31 LOCAL compact consumer (2026-10-06)

- The prior direct FA4 LOCAL consumer was slower than dense at the 512-token
  budget because its block-list setup dominated the short `(1023, 1023)`
  window. A named `local_compact_triton_q64` consumer now packs the existing
  Q128 selector map into Q64 retained-tile lists and performs paged K/V,
  window masking, and online softmax in one Triton kernel. The selector and
  budget are unchanged; `LOCAL_KERNEL=fa4` remains an explicit fallback.
- On one H100 with Q256, H16/Hkv8/D256 and 100 synchronized alternating
  samples, compact-vs-dense median speedups are 1.30x / 1.10x / 1.25x at
  prefixes 187 / 3500 / 8192. The maximum absolute difference from the old
  FA4 sparse output is 0.001953125. This is held-map kernel evidence only;
  no AIME accuracy or end-to-end claim follows. See
  `results/v31_20261006_local_kernel_opt/attempt001/`.

Read this before proposing a direction. Each item gives the decision, the reason and its provenance. Commit hashes are
on `research/m3-output-numerics-20260927` unless another branch is named. Result paths are relative to
`results/m1_m2_m3_frontier_v27_20260929/` (v27) unless they start with `results/`.

## V18 intake (2026-10-02 16:45 UTC-5)

- Explicit fetch of the working remote branch confirms `b9e0700d8`; no foreign branch merged.
- Freeze the E14 eligible 24/24/11 items x four repeat labels on native vLLM, with default
  dense plus main and matched native-hook/all-kept controls. See `VLLM_PANEL_V18_20261002.md`.
- Correct smoke measurement before a formal panel: scheduler phases count actual denoising
  N separately from commit forwards, synchronization only at request boundaries, adapter
  initialization/cleanup charged to W, all shapes warmed, real graph/compile counters checked.
- Four repeats do not establish trajectory pairing or accuracy noninferiority. Report item-clustered
  confidence intervals and retain an inconclusive finding if that is what the data supports.
- Final CPU qualification: 112 tests passed on the registered dllm interpreter, no GPU job,
  including closed-worker, frozen-settings, phase-count and receipt checks.
- No new variant, upstream post, peer-branch integration, shared-slide edit or message.

**Substrate caveat.** Every item before 2026-09-30 01:00 ran on the host-bound **eager** substrate and/or against a
superseded dense baseline (`D_native`, `D_c64`, `D_fast`). Its end-to-end ratios do not transfer to the current
FA4 + piecewise substrates. Mechanism findings (what fails and why) usually still apply.

## Before v20 (history only)

- 2026-09-14 to 09-23 (`research/*` branches, author dyh): vLLM-era historical-map GLOBAL/LOCAL skipping (F, G75,
  S15/S30), TBT, canvas-size and refresh studies.
  - **Reusing one map across a whole canvas inflates denoising steps** (`research/faithful-value-history-factorial-20260918`).
  - The `research/adaptive-trajectory-characterization-20260921` branch established a dense-vs-dense null: across
    model loads, denoise counts differ by a median of 1.17× (p90 1.64×). Sparse inflation at G60/G75 was not
    separable from it, except AIME G75 (+11%).
- 2026-09-24 to 09-26: numerical QK reuse, Junyu frontier v18, value-direction work (`results/numerical_qk_*`,
  `results/junyu_frontier_v18_20260926/`, `docs/handoff_archive/`).
  - The v5 M1 contract (`method_contract.md`) used cached-score output. It was later replaced by current-QK output.

## v20–v26 (2026-09-27 to 09-28; eager substrate, HF native dense baseline)

| date | decision / finding | provenance |
|---|---|---|
| 09-27 | Fan's M1 and M3 (R2/R3) under native adaptive stopping fail the gate (faster than strong dense and fresh T, acceptable quality). LongBench forwards are 4–9% cheaper, but extra adaptive calls cancel the gain; AIME/RULER show no forward gain. | `results/fan_m1_m3_multidataset_20260927/fan_today.md` |
| 09-27 | v22 CP-A: Q16 query geometry saves no work at matched error. Fine-geometry promotion stopped. | 6b795ca6d, `results/m3_numeric_trajectory_bridge_20260927/q16_calibration.md` |
| 09-27 | v23 bootstrap policy `native_bootstrap2_observe1` (call 0 dense, call 1 dense + observe) removes call inflation; E2E ≈ native. Adopted for all later method arms. | ca297e05b, `results/m3_numeric_trajectory_bridge_20260927/v23_bootstrap6/bootstrap6_report.md` |
| 09-28 | v24 direct cost: no exact optimization found. | 9ded5f804, `…/v23_bootstrap6/v24_direct_cost.md` |
| 09-28 | v25 `aligned16` route storage is bit-exact with request effect ≈ 0 (LB 1.001). v25b odd-K bridge: about 2.6% request saving with identical tokens. Correction: v23 B was 4/12 on LB, not equal quality. | af4ddad39, 41f5e462b, `…/v25_route_storage_report.md`, `results/m1_m2_m3_frontier_v26_20260928/current_facts.md` |
| 09-28 | v26 seven-arm panel (M1, M2 pooled, M3 A8/A16, B, native, fresh T): M2 implemented and run; 1 seed, exploratory. | 3d48ebcdd, `results/m1_m2_m3_frontier_v26_20260928/seven_panel_report.md` |

## v27 (2026-09-28 to 10-01)

| date (local) | decision / finding | provenance |
|---|---|---|
| 09-28 | Added A/R/B-hold/threshold configuration points and an authoritative `effective_method` receipt. A v26 receipt-field contradiction for A16 was report-only. | aafe61721, `v27_contract_audit.md` |
| 09-29 | Tier 3 on eager: superseded. Strong-dense correction to `D_fast` (errata on Tier 1/2). | c269052a5, 1d16820b7, `tier3_report.md` |
| 09-29 | `D_c64` (our 64-row Triton dense) as strongest dense: **superseded the same day by FA4** (1.9× faster). | 2bdcebc61, 57468b448 |
| 09-29 | **Cross-layer shared support collapses quality** (long RULER 64K, LB-long). Rejected. Unshared variants keep quality. | efd7cb1a4, `long_lb_panel/README.md`, `long_ruler_panel/README.md` |
| 09-29 | **FA4 (vLLM fork, SM90 hd512) is the official SOTA dense.** All-kept block-sparse is the fastest dense (4–6% kernel, bitwise equal); FlashInfer is tied. Headline baseline = `D_fa4_allkept`. | 741a73075, `official_baseline/README.md` |
| 09-29 | **Eager pipeline is host-bound.** All v21–v27 eager E2E ratios hold for eager only. Moved to piecewise CUDA graphs plus FA4. The B0-based "0.78×" was corrected (B0 is call 0 and hits fewer experts). | 9ab6bcc10, `substrate/README.md` |
| 09-29 | Selector latency was the root cause of weak M1 decision calls. Pipelined route (bit-identical), M1-DP (dense-prefix risk, 0.27 ms/layer) and async observation route (bit-identical) adopted. | f3d0cef4d, 7547f3cfd, 5601ad114, 3b5ea89f8 |
| 09-29 | Cross-canvas carry of B maps dropped: about half of the next canvas's kept tiles were not kept by the previous map. | 95905e9b1, `substrate/map_drift_75k.jsonl` |
| 09-29 | Density gate `ent0.05` turns most calls dense (entropy < 0.05 by about step 7). Not pursued. | 985062fb3, `exploration_plan.md` |
| 09-29 | HF default path (`D_native`) is about 2.1× slower than FA4 at the 64K kernel. The earlier "5.8–7.5×" measured SDPA's math backend: **corrected**. | 44a9e3769, `official_baseline/README.md` |
| 09-30 | Substrates v2 (FA4 prefill/append) and v3 (no per-call KV concat; tokens identical to v2). First significant 64K request gains (B, M3 R6, G75 L0). | c4d31e5da, 3bb1d7b59, 2437f9e45, `fa4_panel_v3/README.md` |
| 09-30 | Threshold sweep: sparser costs denoising steps (+40% per canvas at +ln2). The E2E optimum is **−ln2**, chosen on the formal items. | bdb3ca37a, `threshold_sweep_s1/README.md` |
| 09-30 | AIME: no speed room (GLOBAL attention ≤ about 5% of a step). Ungated sparse arms are net negative in q1v3 (B significant). Final AIME panel: M3 R6 DP −ln2 is accuracy-neutral (65/65). | e3648b07d, 81ad82338, `quality_panel_q1v3/README.md`, `final_panel_f1/README.md` |
| 09-30 | **AIME W corrected for pairs that captured new graphs while timed:** M3 R6 DP −ln2 0.971 → 1.008 (Wc). | da72ec843, 823aa214e, `final_panel_f1/summary_aime_sensitivity.md` |
| 09-30 | Layer variants (first layer or layers 5+11 dense, late3), tail-dense after step 24 and risk-budget selection: none beat plain −ln2. | 44c0fc280, 2f449826a, `variants_v5/README.md` |
| 09-30 | **SparseD port head-to-head:** no significant speed difference from SparseD keep 10% at 64K. Treated as a collision (B ≈ SparseD). Its paper default (dense first 20% of steps) is ≈ dense under adaptive stopping. | 7ae185180, `sparsed_panel_c1/summary.md` |
| 09-30 | AIME high sparsity: our risk top-k drops accuracy at 66% realized (23 vs 34); SparseD holds 29. **Negative for "V-aware selection is better".** | 78d516f1b, `aime_sparsity_panel_hi/` |
| 09-30 | 128K OOMs in dense prefill on one H100; 96K fits only prompts ≤ about 95K (12 cells, exploratory). | 900f8d6c9, 2d49253fa, `lb96k_panel_c2/summary.md` |
| 09-30 | 64K held-out (12 untouched items, 3 seeds): the per-step decode gain (−17%) replicates; the request gain did not (1.026). **Superseded by E4** (more seeds); see the step-count correction below (pooled 9 seeds: +1–2%, n.s.). | 5674e8811, `holdout_panel_h1/summary.md` |
| 09-30 | AIME substrate defect: LOCAL recompile-limit eager fallback on short prompts. **Fixed in piecewise_v4.** Dense AIME 25% faster; v3-era AIME absolute times are inflated, but paired ratios are roughly fair. | 0a75f3177 |
| 09-30 | piecewise_v5: compiled post-attention tail of encoder canvas appends (all arms). Dense amortized ms per call on AIME −7%. | 97e520d83, `progress_20260930.md` update 9 |
| 10-01 | 64K traj (24 items, 3 seeds): keeping early GLOBAL layers dense does not stop step or length inflation and gives up per-step savings. Rejected. | d5ef60997, `traj_panel_t1/summary.md` |
| 10-01 | AIME carry and gates (E2): at most 2–3% per step, always with more steps or lost accuracy. **AIME is no longer a speed target**, only an accuracy check. | d5ef60997, `aime_carry_panel_e2/summary.md` |
| 10-01 | **Cross-canvas carry K (E1) rejected.** Cheaper steps (S/N 0.934 → 0.892 at K=4), but stale maps add steps per canvas (1.16–1.23) and cost accuracy (40/47, B 34/47). | d5ef60997, `lb32_carry_panel_e1/summary.md` |
| 10-01 | E3 32K single-change variants: a monotone trade-off between per-step saving and steps per canvas. Per-canvas decode cost (S/C) best ≈ 0.97 (obs2, −2ln2), CI crossing 1. Output protection did not help: the 32K step increase is within canvases, not output length. | d5ef60997, `lb32_steps_panel_e3/summary.md`, progress update 12 |
| 10-01 | **E4 large-seed confirmation (6 new seeds, 144 cells per arm per bin): request gains are significant and step inflation vanishes.** 64K M3 R6 DP −ln2 W 0.879 [0.820, 0.926]; 32K 0.940 [0.897, 0.980]; accuracy not lower. Supersedes the 09-30 held-out "request gain not robust" conclusion and the E3 "32K break-even" reading. | 7d724de18 (spec), `lb_confirm_panel_e4/summary.md` |
| 10-01 | **E5: first-call carry `carry_first` adopted.** Canvas call 0 reuses the previous canvas's decision; call 1 still observes. M3 + c0 vs dense: 64K W 0.853 [0.802, 0.895], 32K 0.907 [0.858, 0.952]; vs M3 0.971 / 0.963; accuracy not lower. **The `stable1` dense-confirmation gate is rejected** (slower; −5 at 32K). | 56de98fe2, adc2056d7, `lb_overhead_panel_e5/summary.md` |
| 10-01 | **E6 96K (6 fitting items × 6 seeds):** M3 + c0 W 0.744 [0.597, 0.903], per-step −24%; part of the request gain is (noisy) fewer steps. The per-step gain grows with context: −18% at 64K, −24% at 96K. | `lb96k_confirm_panel_e6/summary.md` |
| 10-01 | **E7 AIME (30 × 6 seeds, 180 cells per arm):** no speed gain on AIME. Best low-overhead variant (M3 + `carry_first` + 2K gate) W 1.005 [0.967, 1.042], accuracy 99 vs 99; Fan plain 7–12% slower; no significant accuracy difference. AIME stays an accuracy check. Also froze **E6b**: the 5 other fitting 96K pool items × 6 seeds, to pool with E6. | `aime_confirm_panel_e7/summary.md`, `specs/v27_lb96k_extend_e6b.json` |
| 10-01 | **E8 V-term ablation (AIME, fixed 70% sparsity, 180 cells per arm):** no evidence that looking at V helps. No V term differs significantly from projected rank 32 (p ≥ 0.30); ranks 32/16/8 score lowest (86–87 vs dense 99; rank 16/8 significantly below dense), mass-only 91, M2 tile-mean 92, rank 4 94, SparseD 94. The "V-aware selection" novelty claim is not supported on AIME; E9 tests it at 64K. | `aime_vterm_panel_e8/summary.md`, `receipts.md` |
| 10-01 | **E6b + pooled 96K (11 items × 6 seeds, 66 cells):** M3 + c0 W 0.822 [0.703, 0.944], S 0.727, per-step −25%, N 0.96 (n.s.), accuracy 30 vs 25. E6b alone had N 1.19 where E6 had 0.81: the 96K step count swings with the item set, so the 96K request claim rests on the pooled panel. | `lb96k_pooled_e6_e6b/summary.md` |
| 10-01 | **E9 V-term ablation at 64K (M3 + c0, fixed 88% sparsity, 96 cells per arm):** attention-mass-only ranking is as accurate (54 vs dense 51) and as fast (W 0.845; mass / −ln2 0.999 [0.961, 1.037]) as any V term; no difference is significant. With E8, the "V-aware selection" claim is dropped; the V term can be removed without loss. | `lb64_vterm_panel_e9/summary.md`, `receipts.md` |
| 10-01 | **E10 M2 vs M3 under the same optimizations (32K/64K, 96 cells per arm per bin):** tie. M2c / M3 0.987 [0.914, 1.063] and 0.983 [0.940, 1.024]; accuracy n.s. Together with E8/E9: neither the V term nor M2 vs M3 is a contribution. Also measured the v5 per-step time breakdown (GLOBAL 2% / 19% / 32% of a step at AIME / 32K / 64K; LOCAL 2–3%). | `lb_m2opt_panel_e10/`, RESULTS_LEDGER L1g |
| 10-01 | **E11 preview, 64K at 95% sparsity (48 cells):** still no V advantage (mass / rank 32 1.004 [0.916, 1.099]) and no accuracy loss for any arm; per-step 0.76 but W ≈ 0.89, not better than the 88% operating point. The V question is closed for LongBench 64K. | `lb64_vterm_hi_panel_e11/` |
| 10-02 | **User rules:** plain M1/M2/M3 no longer need to be rerun in every panel; run only the better configurations, keep comparisons fair (same substrate, deploy, host per cell, items, seeds), use more seeds, report the full metric set, take care with multi-host launches (pair within cells, report per host), and flag bugs or unfair comparisons in existing code promptly. | user |
| 10-02 | **GPT session review.** Commits 073d87ece and add23afa9 (pushed) harden `v27_fa4_panel_summary.py` (one first output per cell/arm, host/GPU/provenance identity, Wc excludes unknown graph counters). Recomputed E5, E7, E9, E10 here: 0 differences from the committed summaries. Its uncommitted HumanEval work used `sudo bwrap` on the shared hosts; replaced by unprivileged bwrap that only mpk allows (verified isolation) before committing (8ad870bf2). It also noted that `proj_rank` masks columns of the 32-wide bank, so rank-16/8/4 speed ratios do not reflect a cheaper projection (accuracy comparisons are unaffected). | `docs/INTAKE_AUDIT_20261001.md`, 8ad870bf2 |
| 10-02 | **chw/value_aware regrouping.** Their stack (JAX gemma + FA3/TRT-LLM BLASST kernels, `_skip_regroup.py`, `gate_reorder_value.py`) cannot be git-merged into ours; the idea (reorder query rows so rows with similar skip sets share a kernel query tile) is ported as an offline measurement first. Our FA4 call takes Q per head, so per-head row orders are expressible. Credit chw; any integration is a collaboration candidate. | `HANDOFF.md` Running |
| 10-02 | **Regrouping measured: not worth integrating.** Within 128-row FA4 query tiles it keeps only ~4% fewer prefix tiles (< 1% end to end). Finer query tiles are the larger lever (−22% kept work at 64 rows, −39% at 32), but need a fast head_dim-512 kernel with small query tiles; ceiling about 1–2% per step at 64K. | `regroup_diag_1002/README.md` |
| 10-02 | **E12 HumanEval (984 cells per arm):** no accuracy loss in any arm (dense 947, main 957, 70%-forced arms 948–963) and no speed gain (main W 1.023; short context, 9.2 steps per block). No V term differs (p ≥ 0.29), so the V term is not needed on HumanEval either. | `results/humaneval_ruler_v27_20261002/humaneval_e12/` |
| 10-02 | **E13 q64: non-negative, small.** 64-row FA4 keep maps (the regrouping lead) cut per-step cost by 0.7% at 64K (CI excludes 1, all hosts agree), not significant at 32K/96K or end to end; accuracy unchanged. Kept as an optional named variant, not a contribution; further regrouping within 64-row groups not pursued (~0.15% ceiling). | `lb_q64_panel_e13/` |
| 10-02 | **Kernel bench: q64 −9 to −11% per sparse GLOBAL call; q64r and split-KV dropped.** On identical real states, within-block row regrouping adds a Q gather and output scatter that cost more than the 4–6% of tiles it removes (q64r ≈ the 128-row map). FA4 `num_splits=2` is 4–5% slower on every map. E14 runs q64c (q64 + 64-row carried call-0 map, opt-in key `q_carry64`) with six fresh seeds. | `q64_bench_1002/README.md`, `specs/v27_lb_q64c_e14.json` |
| 10-02 | **Next speed levers after the kernel bench.** (1) `observe_carried` (c01): the observation call is about half of the GLOBAL attention time per canvas at 64K, and its dense PV can be replaced by FA4 sparse on the carried map while the observation stays exact (own variant; accuracy-first preview P15 queued after E14). (2) Cross-head (GQA) row grouping as an FA4 MHA reshape: measured offline first from real need matrices (`v27_regroup_offline`); implemented only if it removes clearly more tiles than its permutation costs. (3) A group member's design note (shared by the user 2026-10-02, branch not yet available) describes a newer query-sensitivity "C gate" (flip stability + renoise history + confidence) with fewer steps per canvas on AIME than the temporal T we use; a candidate cited port, not ours. | `specs/v27_c01_preview_p15.json` |
| 10-02 | **Expansion (user decision):** add LLaDA2.1-mini (2026-02, 16B MoE, 32K) and I-DLM-8B (2026-04, causal SDAR, 40K) with their official SGLang serving paths (FlashInfer backend) as dense baselines, in separate dyh envs. UltraLLaDA is dropped (2025 model, whole-sequence recompute makes 64K–128K impractical). Add LongBench Pro (2026-01, 8K–256K) and RULER 4K/8K (comparable to SparseD/PulseCol). New-model panels stay within each model's window (≤ 32K), like the dLLM papers. | `docs/EXPANSION_PLAN_20261002.md` |
| 10-02 | **Baseline gap flagged.** The DiffusionGemma dense reference (`D_fa4_allkept`: our HF + piecewise substrate with the official FA4 kernel) was compared with the HF official compiled path (slower). It was never compared end to end with vLLM's native DiffusionGemma serving (official, 2026-06, FA4). A vLLM 0.30.0 env is added to the setup; the per-step and request comparison at 32K/64K/96K follows. The per-model baseline protocol is in the expansion plan. | `docs/EXPANSION_PLAN_20261002.md` |
| 10-02 | **E14 (6 fresh seeds) and the regroup/c01 diagnostics.** The main result holds over 12 seeds: M3 + c0 W 0.925 / 0.860 / 0.801 at 32K / 64K / 96K with no significant accuracy change. q64 gives −0.4 to −0.7% per step (significant at 64K), with no end-to-end effect; it stays an optional named variant. q64c adds nothing per step over q64 and shows more steps at 96K, so it is not adopted. Offline regrouping (incl. cross-head and chw's set key) never beats natural 64-row tiles by more than about 5%, so the line is closed as a clean negative. c01 call-1 saving is 0.45–1.7 ms per layer, about 0.5–1% per step (earlier 3–4% estimate corrected); P15 tests it. | `lb_q64c_panel_e14/`, `regroup_offline_1002/`, `observe_split_1002/` |
| 10-02 | **P15 preview: c01 passes the accuracy-first check** (no drop vs dense on AIME, 32K, 64K or 96K). c01 / q64c per step: AIME 0.91, 64K 0.949 [0.913, 0.983]; the rest are n.s. 64K steps per canvas are 1.107. E15 (c01 on the main M3 + c0, AIME + LB 32K/64K/96K × fresh seeds 1616–2121, mpk + dlm2) is launched. | `c01_preview_p15/`, `specs/v27_c01_e15.json` |
| 10-02 | **R16 RULER 32K/64K: accuracy preserved by every arm**, including a fixed 88% GLOBAL sparsity. The V term equals mass-only (33 vs 33) at both lengths. The group member's RULER finding (V matters at high sparsity, 4K/8K, current-QK selector with LOCAL sparsity) does not carry over to our historical-QK GLOBAL-only selector at long context. Small n; dense near ceiling. | `ruler_long_panel_r16/` |
| 10-02 | **Baseline gap confirmed: vLLM's official DiffusionGemma serving is faster than our dense control.** Per step 0.76× (32K), 0.90× (64K), 0.98× (96K); prefill 0.44–0.57×; same FA4 attention kernel, so the gap is MoE, CUDA graphs, sampler and prefill. Existing speed ratios hold against our HF-based substrate only. Next: port M3 + c0 into vLLM's DiffusionGemma FA4 call (FA4 varlen accepts page_table + block_sparse_tensors) and re-measure against vLLM dense. | `vllm_dense_check_1002/README.md` |
| 10-02 | **vLLM port probe: FA4 block-sparse over vLLM's paged KV is wrong** (max abs about 22 vs the masked reference; contiguous is exact to 5e-4; dense paged is exact; page size 16 does not run). Port options in order: contiguous view of contiguous pages, fix the paged block-sparse path (report upstream), FlashInfer BSR, gather. | `vllm_port_probe_1002/README.md` |
| 10-02 | **dyh-only incident, fixed.** SGLang wrote `~/.cache/sglang` on import (it ignores XDG_CACHE_HOME; needs `SGLANG_CACHE_DIR` and `SGLANG_JIT_CACHE_DIR`), and one Triton entry landed in `~/.triton/cache` during the I-DLM env check. Both were created by our runs (timestamps) and removed; the cache hygiene list is in the expansion plan. LLaDA2.1-mini SGLang smoke is blocked on a full CUDA 13 toolkit in dyh (SGLang JIT kernels fail to link with the pip CUDA package). | `docs/EXPANSION_PLAN_20261002.md` |
| 10-02 | **FA4 paged block-sparse bug fixed locally:** the SM90 block-sparse producer passed logical KV-block indices to the paged TMA load. A 30-line patch translates them through the page table; paged now equals contiguous exactly at page 64. Page 32 (vLLM's GLOBAL default, cp.async path) is still unsupported. Upstream report pending user go-ahead. | `patches/README.md` |
| 10-02 | **E15: c01 not adopted; the main result holds over 18 seeds.** c01 / main per step is 0.983 (AIME) and 0.995–1.004 on LB, so the call-1 saving is negligible once spread over 14–18 steps per canvas. Its 64K accuracy is 70 vs dense 83 (p about 0.007; vs main p 0.096). Main / dense over E13+E14+E15: W 0.950 / 0.867 / 0.818 at 32K / 64K / 96K, accuracy not lower (96K higher, p 0.012). | `c01_panel_e15/receipts.md` |
| 10-02 | **P16: the 64K accuracy gap is mostly selection noise.** On the 3 worst E13–E15 items, the −20 pp gap shrinks to −8 pp on 12 fresh seeds (14 vs 17 of 36, p 0.58). Over 6 items main equals dense (45 vs 44). Output protection (38, N 1.035) and −2ln2 (44, per step 0.852 vs 0.808) are not adopted. | `lb64_item_check_p16/receipts.md` |
| 10-02 | **P17: C gate not adopted** (group member's query sensitivity, ported; collaboration). At −ln2 it is 7–10% slower per step than T at 64K/96K, because it protects most of the canvas. At the base threshold it is +2–3%. Accuracy is 27 / 29 vs main 30 and dense 27 of 44, none significant. Preview only (44 cells per arm). | `cgate_preview_p17/receipts.md` |
| 10-02 | **R17 RULER 32K/64K/92K: main keeps accuracy at every length** (110/98/91 vs dense 110/97/91). Fixed 88%/95% sparsity loses only at 32K (`cwe`). **The V term is closed as a negative:** mass-only is as good or better, significantly so at 95% / 32K (107 vs 101, p 0.031). 96K was replaced by 92K because 96K RULER rows exceed the one-H100 fit of our substrate. | `ruler_long_panel_r17/receipts.md` |
| 10-02 | **FA4 varlen block-sparse bug found (second, independent of paging).** The SM90 kernel builds `SeqlenInfoQK` without `tile_n`, so the varlen per-q-block list offset uses ceil(seqlen_k / 128) while head_dim 512 runs tile_n 64. Lists laid out at that stride are exact (3e-4); the natural layout is wrong. **This does not affect batch-1 work:** the fixed-length paged path is exact and every panel and the vLLM comparison run batch 1. The one-line fix is needed only for batch > 1 serving; an upstream report waits for the user. | `docs/VLLM_PORT_NOTES_20261002.md` |
| 10-02 | **Dense-baseline correction and first in-vLLM result.** vLLM's dense GLOBAL call runs FA4's dynamic-causal path with an effective 2-way split-KV: 0.92 / 1.71 / 2.42 ms at 32K / 64K / 94K, vs 1.49 / 2.96 / 4.17 ms for the num_splits=1 configuration our HF panels used as `D_fa4_allkept`. So the HF-substrate speed ratios overstate the gain vs the strongest official dense; speed claims move to vLLM. A 2-way page-table-alias split (same kernel, exact LSE merge) gives the sparse consumer the same parallelism. Method inside vLLM vs vLLM's default dense serving, smoke: per step 0.96x (32K), **0.85x (64K)**; adapter all-kept = dense. Next: a vLLM panel with many items and accuracy. | `docs/VLLM_PORT_NOTES_20261002.md` |
| 10-01 | **Batching does not make attention dominate at 64K.** For B = 1 → 4 the prefix-attention share of a forward stays 22–26% and the keep-0.12 saving about 20%: FA4 is under-occupied at B=1, and MoE becomes compute-bound. The "serving makes sparse attention pay much more" expectation is not supported at this context length. | 02eead519, `batch_scaling/README.md` |

## Group-internal evidence on the V term (not ours; cite, do not absorb)

- JunyuLiao's value-direction routing rank sweeps (branch `ljy/value_aware`, commits 8b29f942d and 47c47d9d7;
  copies in `results/diffusion_gemma_jl_*` and `results/diffusion_gemma_ruler8k_gaussian_rank_sweep_v15/`).
  - His selector uses fresh current QK plus projected V on the eager path.
  - **RULER8K at about 75% sparsity:** projected V rank 32 scores 47.4%, full-dimensional V 49.8%, attention-mass
    only 21.3%, rank 2 2.5%.
  - **At 50%:** every variant is about 92%.
  - **AIME (2048-token cap) and LongBench at 50%:** no rank winner.
  - Accuracy is not monotone in rank (r16 < r8 on RULER).
- Whether this transfers to our historical-QK M1/M3 selector was tested by E8 (2026-10-01): on AIME at 70% sparsity it
  does not (no V term beats attention mass; see RESULTS_LEDGER L1e). E9 at 64K agrees (L1f).

## Corrections to our own earlier claims (keep; do not repeat)

- "The query sensitivity T is 1 in every run" and "re-decisions barely change the held map (≈ select once per canvas)"
  (2026-10-01 docs and deck v6) were wrong (corrected 2026-10-02). `NativeReuseState('T')` sets T = clamp(1 + 3·EMA of
  argmax flips, 1, 4) per canvas position every step; measured re-decisions change 44–71% of the first decision's kept
  tiles. Lesson: verify code-path claims with a receipt or a measurement before writing them into slides.
- "The 3-seed step inflation was trajectory noise and E4 shows no inflation" was too strong (corrected 2026-10-01).
  Per-seed step ratios range 0.85–1.24; the old and new seed sets are both draws from that spread (13 of 84 random
  3/6 splits give a gap at least as large). Pooled over 9 seeds the step count is +2.4% at 32K and +1.5% at 64K, not
  significant. Say "no significant step change, best estimate +1–2%", and note that E4's request W may be about 2%
  optimistic. See RESULTS_LEDGER "Step-count check".
- "Three independent reproductions" of the 64K gain was overstated. Same-host runs generate identical tokens, so they
  were speed reproductions only (d11e356d7).
- An attribution of a classmate's AIME speedup to an "HF SDPA baseline" was unsupported. Their slides do not say
  which kernel they used (d11e356d7).
- A cross-environment FlashInfer-faster-than-FA4 reading was an environment artifact (`official_baseline/README.md`).
- B0-based per-forward ratios are biased: call 0 hits fewer MoE experts (`substrate/README.md` §5).

## Collisions and boundaries

- **B ≈ SparseD** (collision). M3 periodic refresh ≈ PulseCol's periodic refresh.
- The value of V-aware risk over score-only selection is **unsupported** by current data.
- Generic hygiene is never a contribution: CUDA graphs, compile, KV-concat removal, FA4 prefill, compiled append.
  These are applied to every arm.
- Query-sensitivity protection against step inflation belongs to a group member (`query-sensitivity-aware-v3`). It is
  a collaboration candidate only.

## Intake decisions (2026-10-01, 22:45 UTC−5)

- User update: follow-up panels may select only stronger relevant arms. Keep `D_fa4_allkept` and a matched optimized
  reference; plain M1/M2/M3 stay in the historical ledger but are no longer mandatory in every panel. Pool same-host
  cell ratios across machines and report host-specific diagnostics.
- The standalone FA4 summary had a latent last-record-wins join and lacked its own same-host/scorer-provenance
  checks. The upstream runner and qualified scorer already enforce assignments. Hardened the independent join and
  tested it; the 8,826 first runs in E4–E11 pass the checks and all reported point metrics/correct counts are unchanged.
  This is a reporting guard repair, not a speed improvement or a new sparse method.
- Record the user's classmate clue as a hypothesis: RULER needs V dimensional information; AIME/LongBench may not;
  HumanEval is unknown. Full V in actual attention has never been removed. Existing peer RULER8K evidence supports
  V direction over scalar mass, but rank 32 already improves on mass-only, so it does not prove full rank is
  required. Do not transfer E8/E9/E11 negatives to RULER. See `INTAKE_AUDIT_20261001.md` for a proposed matched test.
- Prefer the RULER scope/freshness-controlled check over automatically enlarging already tied E10/E11 panels.
  HumanEval is a proposed coding quality test, not a presumed speed target. No new dataset or GPU run was launched.
- Full LongBench-v2 coverage has two constraints: current prefill memory and configured positional context. Existing
  all-item tokenization yields 400/503 inputs within context after reserving 8,192 output tokens. Chunking alone cannot
  give native, untruncated coverage of all 503. A complete truncated/retrieval evaluation must use a separate protocol.
- A/B integration remains pending the classmates' exact branch refs and work. No peer branch was absorbed or merged.
- Fixed a stale research-context sentence that still described batch scaling as unmeasured; the committed 64K
  diagnostic already found no increase in attention share.

Sources: audited base `6b13fe178`; `scripts/v27_fa4_panel_summary.py`,
`tests/test_v27_fa4_panel_summary.py`, `results/m1_m2_m3_frontier_v27_20260929/intake_audit_20261001/summary.json`.

## Group-context decisions (2026-10-01, 23:10 UTC−5)

- The user authorized read-only research search of the specified four-person group. Record only sanitized method
  context (`GROUP_CONTEXT_20261001.md`), not raw messages/contact information. No messages or shared edits.
- Peer RULER evidence supports V direction; it does not establish full-rank necessity. The peer BLASST control
  differs from mass-only. Keep their figures and adaptive-step observations out of this branch's benchmark claims.
- Query-sensitivity/trajectory protection remains a collaboration candidate. Acceptance-threshold changes alter
  native decoding and require a separately named frozen arm. A/B refs are still pending; no merge.
- Before any integration, check that each predictor exists at regroup/selection time. Historical same-forward S/TS
  was explicitly unavailable to pre-forward regroup; previous-step predictors have a different timing contract.
- HERALD's accuracy uses adaptive acceptance but its performance fixes T=20 and selects peak feasible batch sizes.
  PRR and SSV concern different AR sparse/speculative substrates. Cite overlap, never import their speedup as a v27
  result. Current map-drift/RULER/HumanEval/LongBench follow-up ordering is unchanged; no GPU workload launched.

- 2026-10-02 16:50 UTC-5: launched V18 96K qualification on dllm (four serial arms, fresh run directories); no full panel yet. GPU seconds pending terminal receipts.

- 2026-10-02 16:58 UTC-5: V18 preflight 001 failed closed on vLLM internal request-ID rewriting (no qualified records; 241.607 GPU reserved seconds). Fixed attribution without changing inference; 125 CPU tests pass. Requalification will use a new deploy/binding/run.

- 2026-10-02 16:58 UTC-5: attempt 002 launched on dllm under new immutable deploy `eeba8b6ec` and new binding/run directories. All arms use the globally longest eligible input. No formal panel yet.

- 2026-10-02 17:07 UTC-5: attempt 002 dense passed (N=146, commit=12, zero timed compile/capture); native failed adapter coverage/clock validation before a timed record. No speed conclusion. Attempt 002 reserved 355.475 GPU seconds; total closed attempts 597.082 s. Independent diagnostic saves scheduler and adapter counters without changing inference. Qualification rows are now explicitly barred from the formal summary; 127 CPU tests pass.

## Async execution-count correction (2026-10-02 17:16 UTC-5)

The independent diagnostic found 349 retired denoising steps versus 350 actual native
forwards, 1750 GLOBAL calls, 29 encoder calls (6 prefill + 23 commits), and zero order errors.
The official async batch queue had executed the next canvas's first forward before retiring
the final commit. This is not an adapter scheduling defect. Earlier V18 dense qualification's
146 count was a scheduler-retired count, not yet a verified actual execution count.

The tracker now keeps references to vLLM's existing independent CPU sampled-count snapshots,
tagged using the sampler's CPU draft flag, and reads them after the request-boundary sync.
It adds no tensor operation, GPU synchronization or change to native async scheduling.
N includes all executed denoising work. Retired N and unconsumed speculative N are also
reported, with exact decomposition checked. Prefill counts must agree between both sources.
151 CPU tests pass. Closed reserved GPU seconds total 755.639; formal panel still not launched.

- 2026-10-02 17:17 (UTC-5): 96K qualification attempt 003 started on dllm from 088dc8184, after 151 CPU tests. It counts actual async executions using existing CPU snapshots. No formal panel launched; mpk and dlm2 idle.

- 2026-10-02 17:31 (UTC-5): Qualification 003: dense, native and all-kept pass actual async N and zero timed compile/capture; main stops before generation because frozen source-hash keys name the old deploy. Core bytes are unchanged. Rebind paths only after old/new byte equality checks, then use a new frozen binding and run. Formal panel not launched. All GPUs idle. Attempt 003 reserved 614.449 GPU seconds; closed V18 total 1370.088 s.

- 2026-10-02 17:35 (UTC-5): Source-path rebind fix passes 164 CPU tests and real frozen production-config validation. Old and new files must match original hashes; only source path keys and derived fingerprints change. All method fields remain frozen. Worker now validates the effective config before GPU initialization. New deploy/binding qualification 004 is next, main first. Closed GPU seconds remain 1370.088.

- 2026-10-02 17:36 (UTC-5): Qualification 004 launched from fdca7bf02 with a new frozen binding and strictly byte-validated config path rebinding; main runs first. Three matched references follow if main passes. No formal panel yet. mpk and dlm2 idle. 164 CPU tests and the actual production-config CPU guard pass.

- 2026-10-02 17:40 (UTC-5): Qualification 004 reached real main execution but OOM during longest 96K warmup at common KV reservation 0.92 (256 MiB request with only 50.19 MiB free). No timed main record. New committed V18b spec lowers KV reservation equally to 0.85 for all four arms; method and generation parameters unchanged. Requalify every arm under a new binding/run. All GPUs idle. Attempt 004 reserved 144.065 s; closed V18 total 1514.153 GPU seconds.

- 2026-10-02 17:41 (UTC-5): V18b qualification 005 launched from 8704cd072 with fresh frozen materials, deploy and binding. All arms use KV reservation 0.85; main runs first, then all-kept/native/dense. Method and native generation parameters remain frozen. No formal panel yet; mpk/dlm2 idle.

- 2026-10-02 17:45 (UTC-5): V18b main passes the longest 96K input under common KV reservation 0.85, with valid effective-method/actual-forward receipts and no timed compile/capture. Three references are still running/pending; this is not a completed accuracy or speed panel. Read-only expansion check found I-DLM CUDA 12.8 versus upstream SGLang CUDA 13.0, so the latter's shim cannot be treated as I-DLM-qualified.

- 2026-10-02 17:54 (UTC-5): All four longest-96K V18b qualification arms pass execution/config/count/graph guards and unchanged NeMo scoring. All four outputs parse and all four are incorrect on this one item; this is scorer qualification only, not accuracy evidence. Qualification 005 reserved 640.802 s; total closed V18 work 2154.955 GPU seconds. Formal V18b panel_001 launched from the identical 8704cd072 deploy/binding: 24/24/11 items at 32K/64K/96K, four repeats, dense/main plus matched controls, 568 timed requests. Expected 2-4 hours; mpk CPU scorer ready, both other GPUs idle.


## Variant/fairness audit (2026-10-02 18:19 (UTC-5))

- Preserve historical raw artifacts and append explicit corrections: repeated-seed cell p values
  are exploratory, noninferiority unproven, HF W excludes setup/cleanup, HF new_graphs is Dynamo-only,
  and mass-only is prefix-ranking-only. R17 92K main is +0/-0 at unchanged 91/91.
- Reject unsupported C/density gate configurations at vLLM adapter construction. Frozen
  8704cd072 main and ongoing V18b are unchanged. New guard has 6 CPU tests.
- Read-only CHW/PPT/Slack review distinguishes full-QK/PV-only optimization, JAX baseline,
  unmatched density/cost and different thinking/budget/protection protocols. No peer code merged.
- Keep P17 not-adopted as a result for its tested configuration, not a universal C-gate rejection.
  No evidence currently justifies aborting V18b or reopening closed regroup/V claims.
- Next method study needs a new branch, independent calibration, matched realized density and
  selector costs, native stopping, strong dense and optimized references. See audit document.


- 2026-10-02 18:25 (UTC-5): configured a single-campaign completion stage for formal V18b.
  After all eight workers close, score privately and publish validated aggregates only.
  Pin the local and remote branch head; stop on concurrent changes or invalid runs.
  No autonomous positive interpretation and no additional GPU launch. See HANDOFF.


## Peer source update (2026-10-02 18:33 (UTC-5))

The user-supplied 10-page PDF resolves the missing C-gate source. HF state formulas
match Eq. (1)-(7), but P17 historical-QK/DP/R6/carry-first is not the full current-QK
retained-state method. Three existing C-gate CPU tests pass; GPU seconds = 0.
Peer high-sparsity RULER V gains are external reported evidence, not independently
reproduced branch results or a no-loss speed claim. Table 1/11 dense provenance needs
clarification. No new method or V18b configuration change. Source and interpretation:
`docs/PEER_PDF_UPDATE_20261002.md`. The private PDF is not uploaded.


## V28 campaign preparation (2026-10-02 18:54 (UTC-5))

User authorized worthwhile variants. Independent branch `research/vllm-variants-20261002`
starts at `9b027df8f`; parent V18b remains frozen. See `docs/VARIANT_CAMPAIGN_V28_20261002.md`.
This entry is specification/status only, not a result. New GPU seconds: 0.

## V28 CPU qualification — 2026-10-02 19:08 (UTC-5)

31 CPU tests passed (lifecycle ownership/exception cleanup, unsupported-variant guards,
HK=2 flat-view counterexample, Q64 coverage and regroup invariants). Source:
`tests/test_v28_adapter_lifecycle.py`, `tests/test_v27_vllm_adapter.py`,
`tests/test_v28_alias2_q64_bench.py`, `tests/test_v28_regroup_screen.py`.
KV-view rejected on layout grounds; request_clear remains an unmeasured standard
optimization. No new V28 GPU performance or accuracy result. See V28 campaign spec.

## V28 regroup screen and native qualification freeze — 2026-10-02 19:18 (UTC-5)

Real historical prefix-need snapshots: 144; natural Q64 work 794361 tiles.
Default bounded swap search accepted 7/144; gated load proxy ratio 0.9971768.
Expanded search (12 swaps/head, 16 candidate signatures/group) accepted 19/144;
ratio 0.9893759, total work +0.0402%. Aggregate max/p95 loads unchanged.
These are CPU prefix-only proxies, not GPU acceleration; no standalone regroup
request panel warranted. Source: `results/v28_20261002/regroup_screen/`.

Native q128/q64 request_clear qualification specs are frozen under
`results/v28_20261002/specs/`. Both use identical main parameters and source,
common 0.85 reservation, five GLOBAL layers, alias2 and lifecycle cleanup.
Each future preview uses first two E14 items per length bin x two repeats;
qualification first uses the longest selected item, one warm plus one timed.
Native dense/native-hook/all-kept controls retained. Wrapper records actual N,
untimed actual KV copy checks, effective q64 counters and allocator retry deltas.
30 CPU wrapper/lifecycle/adapter tests passed; 13 regroup and 3 component tests passed.

Component attempt 001 completed in 30.7184 reserved GPU seconds, but remains
diagnostic only: exact-length rather than nominal-bin sampling and non-native
Q strides were found during review. New attempt corrects these and strengthens
finite checks, disables TF32 for FP32 reference, and explicitly excludes first
list/split builds. Old run is preserved; no headline speed is taken from it.
LLaDA first upstream smoke loaded weights but failed RoPE JIT missing CCCL header;
isolated toolchain repair ongoing. Model sparse ports remain unimplemented.

## V28 native Q64 component result and request qualification — 2026-10-02 19:26 (UTC-5)

Corrected component002 passed finite IEEE-FP32 masked references on six historical
need snapshots with synthetic QKV, actual native tensor strides and random pages.
Q64/Q128 alias2 GPU-time geometric mean = 0.94575 (about 5.4% component reduction).
Selector, KV copies, first lists/splits and other model costs excluded; no request
or accuracy claim. Source: `results/v28_20261002/q64_component/`. Worker time
18.6512 GPU s; prior diagnostic001 30.7184 s. Dense component key corrected to
fixed-length diagnostic: it is not the official varlen serving baseline.

Native request qualification002 runs on mpk, frozen deploy e7b5ff061, one worker
at a time. Q64 method passed: actual N=66 (65 retired+1 unused), 330 GLOBAL calls,
60 q64-refined routes/list builds, five GLOBAL warm copy checks passed; no timed
CUDA captures/backend/inductor compiles or allocator retries/OOMs. Warm long
requests did show recoverable allocation retries, so request_clear does not
eliminate canvas allocation peaks. These one-request checks are not performance
or accuracy evidence. Main128, allkept, native-hook and dense follow serially.
Environment used OMP_NUM_THREADS=4; future performance preview should freeze 1
for all arms, following official serving warning. Do not compare qualifications
as a strongest-baseline speed panel. Further Triton/CuTe compilation coverage is
being audited independently from existing CUDA-graph/backend/inductor counters.

Held-regroup optimistic ablation now implemented with 8 CPU tests: natural Q64
versus token-major per-head gather, alias2 and scatter; at most one CPU-accepted
state per nominal bin. Search/first builds are excluded deliberately to ask whether
amortization could pay even in this favorable setting. No GPU result yet.
LLaDA CUDA13 closure mismatch identified (runtime13.4 headers with nvcc13.0);
isolated CPU small-kernel compile now passes with matching headers. No sparse
model port or qualified new-model accuracy result yet.

## V28 seed expansion, held-regroup negative and canvas release — 2026-10-02 19:44 (UTC-5)

User explicitly reiterated large seed-dependent denoising-step variance. New
seed4 protocols freeze four independent engine seeds (28001–28004), two sequential
repeat labels per engine, six question clusters: 48 requests/arm. Repeats are not
extra independent seeds; same engine seed is not a matched random trajectory.
Keep per-seed N distributions, paired geometric W/S/SN/N and correctness, with
question-cluster intervals. This remains preview; expand question coverage for
request-level claims. Existing qualification002/V18b protocols are untouched.
Common OMP_NUM_THREADS=1; new requests record pre-deduplication monitor Triton/CuTe
JIT event deltas as well as CUDA capture/backend/Inductor counters. Nonzero/missing
timed monitor receipts fail the new run. Events can include cache loads/failed
compiles, exclude autotuning/other workers/earlier aliases; zero is not universal
absence of compilation. Existing log warnings use warning_once, so the original
panel's zero post-warm warnings are only a lower-bound audit. Its block-0 main
had 30 recoverable post-warm allocation failures, retained in W.

Held-regroup component003 completed: natural-Q64-relative total times
1.04498/1.00462/1.03343 at nominal32/64/96K, geomean1.02753, even excluding all
search/initial-build cost. Three accepted states only; reject this unfused held
implementation for request expansion, not all grouping/fusion hypotheses.
Source: `results/v28_20261002/regroup_held/`; 45.8499 reserved GPU seconds.

All five qualification002 request arms passed (q64/main128/allkept/native/dense),
with existing graph/backend/Inductor checks and intended-path receipts. One item
per arm is implementation qualification, not performance or quality evidence.
A q64 alias1/2/4 component sweep is now specified and CPU-tested; independent
adapter per split avoids the split-cache identity-key pitfall. GPU run pending.

New standard optimization `canvas_buffers=release_after_invalidate` releases all
old contiguous adapter KV and prefix views only after successful encoder hooks
and same-CUDA-stream guards. Core observation/projection uses that stream;
async selector reads independent arrays with existing record_stream protection.
Carry and split maps are retained; no synchronization or empty_cache added.
Defaults remain legacy. Must qualify real release counters, numerics and allocator
behavior; no measured memory/performance claim yet. q128/q64 plus matched allkept
use the same option in separate frozen specifications. 92 relevant CPU tests pass.

LLaDA official SGLang JointThreshold dense smoke now passed, three toy checks,
forward count unavailable. This is environment qualification only; none of our
sparse variants are ported yet. Source: `results/v28_20261002/llada_dense_smoke/`.
Six attempts reserved345.5495GPU seconds including failures/stops. I-DLM own-stack
CPU setup/toolchain qualified and first dense smoke is compiling/running; no
new-model sparse or benchmark result claimed.

## V28 qualification and four-seed family — 2026-10-02 20:04 (UTC-5)

Qualification004 closed five request workers on the same dcfdb8730 source and OMP1.
Q128 legacy/release each N72; Q64 legacy/release each N66; allkept release N81.
Timed monitored JIT events and allocator retry/OOM deltas were zero. Release
counters show5 canvas invalidations for each method (9,731,891,200 cumulative
bytes released, not peak memory saved). Process peaks were nearly unchanged;
no peak-memory or speed advantage is established. Reserved cost867.9727GPU seconds
includes the14.3026-second alias sweep. Qualifying one item does not establish accuracy.

The six-arm family spec freezes dense, native-hook, allkept release, main legacy
canvas, main release and Q64 release. All use request_clear and shared generation
source. Four engine seeds28001–28004, two sequential repeats each, six questions:
48timed/variant; 288timed+144warm in24fresh engines. Variant order reverses in
alternating blocks. Paired W/S/P/SN/N and correctness use question-cluster intervals
and per-engine-seed step distributions. These are preview data, not a powered
noninferiority test. Family spec: `results/v28_20261002/specs/v28_seed4_family.json`.

Alias1/2/4 initial sweep uses three historical need states and synthetic QKV.
Alias1/2 ratio1.29397; alias4/2 ratio0.99264 with 64K slower1.01820 and96K faster0.96739.
Keep alias2; extend to all144 correlated snapshots with descriptive per-bin
aggregates, not question-level CI or request speed claims.

I-DLM chat follow-up executed successfully but all3calls hit512tokens despite
answer-presence checks3/3. Source and CPU EOS checks found no obvious stop-set
mismatch; actual output was not retained so repetition/think-closure diagnostics
are unavailable. Baseline stopping/quality remains unqualified. All new-model
attempts reserved723.0345GPU seconds. No sparse ports implemented; model-specific
clock, causal mask, rollback and all-kept controls are prerequisites. See
`docs/NEW_MODEL_PORT_AUDIT_V28_20261002.md` and
`results/v28_20261002/idlm_chat_smoke_followup/`.

## V28 preview launched and strict summary ready — 2026-10-02 20:14 (UTC-5)

seed4_preview001 launched on mpk from unchanged dcfdb8730 generation deployment,
using the six-variant family spec committed at8c9cd31ae. Four independent engines
per variant, shared seeds28001–28004, six questions, two sequential repeats per
engine:288timed+144warm total. One GPU worker at a time; immutable new run directories.
The full144 alias component run ended and released the GPU before preview launch.
Alias4/2 mean0.98836, with32K slower1.01731,64K0.98315,96K0.96533; keep alias2.
Reserved component cost27.0913GPU seconds. No request/accuracy claim from this sweep.

The new CPU summary validates all24workers and288records, exact bound source/input
bytes, protocol/config/host/software/seed identities, intended execution counters,
actual N, zero observed timed monitor JIT events and CUDA captures, and private
completion joins before unchanged NeMo scoring. Outputs contain aggregates only,
including W/S/P/SN/N, correctness, by-seed N distributions and length-stratified
question-cluster95%intervals. The main_legacy/dense extra comparison is labelled
descriptive; other seven comparisons are frozen family pairs.17CPU tests passed.
Qualification004 release/legacy private output equality holds for each Q128/Q64
pair (one item each); this is a limited numerical control, not model quality evidence.

CPU-only new-model event prototypes and12tests cover absolute-position identity,
prefix/layout epochs, edits including A-to-B-to-A, request reset and rollback.
They install no native hook, measure no forwards, and implement no sparse attention.
Unchanged token IDs do not prove unchanged hidden states/QKV or safe support reuse.
New-model adaptation audit states all unimplemented GPU/mask/KV/stream boundaries.

## I-DLM diagnostic003 launched — 2026-10-02 20:23 (UTC-5)

Frozen private spec verified byte-for-byte before launch on idle dlm2. One
engine seed0, three sequential toy requests, official chat/thinking/sampler
unchanged, max4096. Raw Engine text/output IDs remain in private own directories;
only scalar stop/closure/repetition diagnostics will be published. An initial
prelaunch newline-transfer mismatch was caught before GPU launch (0GPU seconds);
the failed prelaunch directory is preserved. This is baseline diagnosis only.

D2H metadata audit: existing CPU scheduler/sample-count fields cannot replace
the full exact phase/step/sequence-length tuple. CPU length is an upper bound;
next commit state and actual/retired execution identity differ. Async copy plus
a wait at prepare would merely relocate synchronization. No routing optimization
or shadow trace implemented; frozen preview unchanged. See
`docs/V28_CPU_METADATA_AUDIT_20261002.md`.

## I-DLM natural stopping diagnostic003 complete — 2026-10-02 20:33 (UTC-5)

All3official dense toy calls naturally stopped at EOS with closed thinking sections,
at868/549/1200 output tokens. Actual API IDs verify one EOS at the final position;
8gram excess repetition fractions0/0.00738/0.01006. This supports the earlier512
budget being too short for this toy; it is not a matched causal experiment because
later RNG trajectories change with earlier output length. Oneengine seed0, not3seeds.
Answer-substring presence does not establish exact final-answer or benchmark accuracy.
No sparse method or verified actual-forward count is implemented for this model.
Source: `results/v28_20261002/idlm_stopping_diagnostic_003/`. Reserved193.1752013GPU
seconds; I-DLM all attempts570.6601686; all new models916.2096868. Failed prelaunch
transfer check used0GPU seconds. Worker ended, GPU released, private output/statistic
recomputation and frozen-byte checks passed. Earlier reports remain unchanged.

## Regroup permutation-backend follow-up specified — 2026-10-02 20:37 (UTC-5)

The existing held Torch result remains negative. A separately named Triton
permutation backend is worth testing because generic gather/scatter consumes
more than the consumer saving. Spec: `results/v28_20261002/specs/v28_regroup_triton.json`.
First test exact same-host Torch/Triton permutation; then full gather/FA4/scatter
on one host. No adding timings from different hosts. CPU and GPU equality are
prerequisites; no new performance result yet. Existing request preview untouched.

## Triton permutation negative and completion pipeline ready — 2026-10-02 20:52 (UTC-5)

Frozen e69b59033 pure permutation ran on dlm2. All exact GPU checks passed;
Triton/Torch event-span geomean1.626493 (three bins1.643810/1.620939/1.614872).
Both allocate per call, warm8 and100rotated repeats. Event spans include any
host-dispatch gaps; no isolated device-kernel or request-speed interpretation.
Keep this negative. Full held-attention GPU follow-up was stopped at the stage
gate before launch; its prepared deployment is retained, no worker ran. Source:
`results/v28_20261002/regroup_triton_permutation/`. Reserved40.2940346GPU seconds;
internal post-selection/import body span1.6872869s is a different accounting scope.

The one-shot seed4 completion helper is prepared in private coordination as
`finish_seed4_preview001.py`; it has not yet been armed. Separate CPU scoring
source f0d3cd000 is deployed, using the pre-qualified registry CPU interpreter
and pinned read-only NeMo; real correct/incorrect toy joins plus17scorer tests
passed. Generation environment remains unchanged. Full24worker/inventory/source/
receipt/gold checks precede score; only anonymous aggregates are downloaded.
Publication requires unchanged expected local/remote V28 HEAD, clean staging and
only known ignored-artifact dirt, then updates HANDOFF/docs/STATE and non-force
pushes. Any failure retains private evidence and stops; no GPU launch/retry or
scientific conclusion is automated. Offline failure, closed-accounting and mock
publication checks pass. Fetch avoids writing the parent worktree's FETCH_HEAD.

Preview frozen question identities were checked privately: six distinct IDs,
zero cross-bin duplicates. Four engine seeds and two sequential repeats do not
increase the independent question count beyond six.

## Completed parent V18b and seed interpretation — 2026-10-02 21:02 (UTC-5)

Read-only source: parent branch commit `e1d2f89c29b6a713ffd3419cf7149d1a34abbd50`,
568 timed requests,59 questions,2 independent engine seeds, four repeat labels.
Formal reserved10654.113GPU seconds; with qualification12809.068. No merge.
Main/default-dense W ratios .7814/.7439/.8070 at32K/64K/96K, but main/native
W on the small matched subset is1.1377/1.0065/1.0446.32K S/N is slower versus
dense; changed N contributes substantially. Native's own lower W accompanies
lower N, not lower S/N; do not label it a proven engineering-only gain.
64K main/all-kept W .9255 [.8969,.9668] is a lead, with7/16 versus8/16 correct.
Equal64K/96K main/dense accuracy counts do not establish noninferiority.
See `docs/V18B_INTERPRETATION_V28_20261002.md` for sources, CIs and limitations.

Frozen V28 preview unchanged:4 engine seeds x2 repeats x6 distinct questions;
report N by seed and cluster by question. It is still a preview. Confirmation
needs more independent questions and seed blocks with expanded matched controls,
frozen accuracy margin and analysis. Do not silently add per-request RNG resets.
One-shot existing-campaign completion helper will be armed after this commit
is pushed; private status is authoritative. It uses separately qualified CPU
scorer f0d3cd000, checks frozen identities and all workers, then publishes only
aggregates behind unchanged-local/remote-HEAD guards. No new GPU launch or
automatic favorable scientific conclusion. Any failure stops for review.


## V29 expansion and fused-copy qualification specified (2026-10-02, UTC-5)

See `docs/CONFIRMATION_CAMPAIGN_V29_20261002.md`. New branch from V28 e5e1ffcc8;
no change to its running preview/finalizer.42 CPU copy/address/adapter tests pass.
GPU copy/component qualification and expanded dataset panels pending; no new
performance or accuracy result. Standard copy optimization must apply to matched
all-kept/main controls. Regroup O-scatter fusion is a separately named candidate.

## Fused paged-copy component001 passed (2026-10-02 21:53, UTC-5)

Source3a3a3c52d;10 synthetic native-stride GPU cases bit-exact,100 alternating
samples after8 warm. Long tail copy ratios .55754/.55732/.55517 at32/64/96K;
full-copy ratios .18225/.16055/.15203. Event spans include host dispatch and
original intermediate allocation. Real-model qualification and W/accuracy pending;
standard optimization must also apply to all-kept. No request-speed claim.
Reserved3.867908GPU seconds on dlm2; run closed. Sources:
`results/v29_20261002/paged_copy001/{summary.json,receipts.json,README.md}`.


Independent32K profiler (10 CPU tests) and mapped alias2 merge prototype (11 CPU tests) ready for separate GPU qualification. Fixed component protocol: historical3 accepted states, seed2903, warm8,32 rotated samples, natural_fused matched reference, frozen order/search unchanged; GPU Torch LSE and IEEE FP32 masked oracles before timing; online construction remains unmeasured. Merge is tolerance-qualified, not bit-exact. Source docs: docs/V29_32K_COST_AUDIT_20261002.md and docs/V29_REGROUP_REVIEW_20261002.md. No GPU result for these diagnostics yet.

## Regroup fused writeback component001 closed (2026-10-02 22:05 (UTC-5))

Sourcee07aec657; three fixed accepted states passed GPU numeric oracles.
Held_fused/natural_fused1.00566/.97856/1.01061, geometric.998177: approximate
tie and no general regroup speed evidence. No request expansion for this held
search. Standard natural merge fusion alone gives.90340/.92598/.90358 ratios;
keep as shared implementation candidate, not regroup novelty. Not bit-exact.
Reserved51.200860GPU seconds, including36.475206CPU selection; source
`results/v29_20261002/regroup_merge001/`. No W/quality evidence.

Adapter `merge_backend=triton` opt-in now CPU-qualified alongside copy backend;
default remains torch. Identity constructed from known CPU indices, no D2H
validation; count builds/calls, reuse only immutable index geometry, clear at
request boundaries. Apply to main/all-kept equally; all request initialization
cost stays in W. Real-model/GPU adapter qualification remains pending.
Independent32K profiler updated with denoise/encoder scope where exact existing
CPU phase is available; default FULL missing scopes stay unknown.11 CPU tests.
Combined copy/merge/profile/adapter suites67 tests pass.


## 32K diagnostic launched and third vLLM host ready (2026-10-02 22:14 (UTC-5))

Four-arm independent32K profile running on dllm, frozen39e08c521, same one
question/engine28001, source/input/CPU-test guards passed. First preparation
attempt used wrong system Python lacking Torch; failed before GPU work (0s),
preserved. Attempt002 uses qualified own vLLM interpreter. Each arm new engine
and run/cache, GPU-idle gate,11 profiler CPU tests pass. No speed inference from
profiled records. Fifth PIECEWISE-dense-without-hooks diagnostic is specified in
`docs/V29_DENSE_CONTROLS_20261002.md`, not yet launched and not part of formal
panel. Main/Q64 already run in vLLM; component candidates have narrower scope.

dlm2 own vLLM0.30/Torch2.13cu130/Triton3.7.1/FlashInfer0.6.18.post1 installed,
202 runtime distributions match mpk, pip check/CPU imports pass, FA4 paged-patch
bytes match qualified mpk. Model606shards validated read-only. Setup GPU work0;
GPU numerical qualification remains required. No shared environment modified.

## Latest audit and diagnostic status (2026-10-02 22:35, UTC-5)

First independent32K diagnostic closed four arms successfully, reserved1081.689752
GPU seconds. Source39e08c521; result `results/v29_20261002/cost32k_002/`.
GLOBAL/LOCAL name classification and partial GPU associations prevent a valid
GPU cost breakdown. Preserve the original diagnostic; fix/test the profiler and
add separately qualified event scopes before repeating. No profile speed claim.

Source audit confirms main fused observation shares one QK pass between complete
V output and rank32 summaries; observation itself is custom Triton, while the
sparse output consumer and native dense use FA4 through different dispatches.
See `docs/V29_BASELINE_CODE_AUDIT_20261002.md`. Main has no2K length gate; short
prompt panels cannot inherit the HF AIME gated-method conclusion. New BF16-mode
oracle protocol adds20cases to4existing CUDA tests, source core unchanged;
GPU correctness execution pending, see `docs/V29_FUSED_OBSERVATION_AUDIT_20261002.md`.

Expanded panel infrastructure remains under CPU review and is not launched.
Separately, V28 generation closed24workers; its CPU scoring stopped on a
snapshot-symlink comparison bug, fixed on that branch7c8c608ed with18CPU tests.
Original generation/bindings are unchanged; repaired CPU rescoring is pending.

## New diagnostic and expanded-panel freeze (2026-10-02 22:45, UTC-5)

Expanded runner/scorer CPU validation passes33tests, including canonical model
snapshot paths, complete scorer-only artifact mirrors, original byte pins,
implicit Q128 defaults, native task contracts and same-host qualification proof.
Committed specs select engine seeds29001-29008, all59LongBench/all30AIME/all164
HumanEval questions and all4arms (8096timed plus8096warm total); suites assigned
dllm/dlm2/mpk respectively. No formal or qualification GPU worker is launched
yet; full qualification and real scorer toys remain required. Main stays Q128,
legacy canvas, torch copy/merge, no2K gate. New code never silently changes it.

Corrected independent profiler has16CPU checks: actual model.layers naming,
copy API wait caveat, optional same-stream event spans and fused-observe/DP-build/
DP-route leaf scopes. New four-engine PIECEWISE diagnostic (dense-nohook/native/
allkept/main) is prepared, not yet launched. Default FULL result remains unknown
for layer breakdown. Timings are diagnostic only, never formal panel evidence.

BF16 observation correctness protocol now covers actual scale1.0 and the prior
scale512**-.5:40BF16 cases plus4original=44. First CPU preflight found no pytest
and stopped before GPU work (0s). A separate own runner dependency directory
now supplies pytest; qualified vLLM environment unchanged. New attempt002 GPU
correctness awaits this source freeze. No tolerance was changed.

V28 complete preview was repaired/scored/pushed on its own branch91db65396.
See `docs/V29_V28_PREVIEW_INTERPRETATION_20261002.md`: Q64 request ratio.94245
against matchedQ128, but S/N1.00516 and seed/length signs vary; six questions
only. Canvas release W1.01228[.99035,1.03470], no supported gain. Main/allkept
W.99576[.91015,1.08942], no demonstrated increment. Keep matched native whose
preview accuracy is43/48 versus main40/48 and Q6441/48. No noninferiority claim.

## GPU correctness passed; event diagnostic active (2026-10-02 22:51, UTC-5)

Fused observation44GPU tests pass on H100, source54163f4e7:40BF16 FP32-oracle
cases plus4original STORE/LOAD tests. Includes actual scale1.0, full V output,
GQA, splits1/2 and boundary tails. Fixed tolerances unchanged; synthetic numeric
qualification, not task accuracy, bit-exactness or speed. Reserved32.737210GPU
seconds. First missing-pytest attempt stopped on CPU (0GPU); second used isolated
runner pytest directory, leaving the qualified vLLM environment unchanged.
Source `results/v29_20261002/fused_observe_bf16_001/`.

Corrected four-PIECEWISE-arm event diagnostic003 is active on dllm, frozen
54163f4e7,16CPU checks passed, idle gate passed. It includes native dense with
no hooks and GLOBAL/LOCAL plus fused observation/DP leaf event spans. Profiler
overhead remains excluded from formal evidence; no breakdown result yet.

LongBench59x8x4 source/binding frozen on dllm, no GPU qualification launched.
First CPU preparation missed an archived provenance spec and stopped (0GPU);
new002directory includes the committed E14 source, all parent input/source
hashes pass, strict rebind passes and full1888timed/1888warm inventory verifies.
Generation-host CPU checks and scorer qualification remain pending. AIME and
HumanEval CPU deployment preparation proceeds on their assigned hosts; no formal
panel launched. No existing run or frozen binding was edited.

## Expanded qualification and provenance freeze (2026-10-02 23:14, UTC-5)

HumanEval four-arm qualification is running on mpk from frozen54163f4e7,
following33CPU checks, real correct/wrong scorer and bwrap toys, private-cache
and single-idle-GPU checks. LongBench qualification is queued on dllm behind
independent diagnostic003; no formal panel has launched. The four diagnostic
workers closed successfully; complete anonymous event aggregation is pending.
Existing generation sources and bindings remain unchanged.

Explicit external provenance rebinding is CPU-qualified:42tests run,41passed
and1Windows symlink-permission skip. Default behavior is unchanged. Optional
complete mappings require unchanged original bytes in a new own deployment's
.external_sources; method/runtime fields stay fixed. This prepares AIME CPU
deployment without moving gold or executing inherited historical binaries.
Actual v21 validation and all42Linux checks are required before GPU qualification.
See docs/V29_EXTERNAL_PROVENANCE_REBIND_20261002.md. No new speed/quality result.

## Completed event diagnosis and current qualifications (2026-10-02 23:17, UTC-5)

Diagnostic003 closed all four PIECEWISE arms at source54163f4e7, captures0 and
adapter ordering errors0; reserved1092.569460863946GPU seconds. Complete scope
counts match actual N/C/prefill. Matched native/all-kept/main denoise GLOBAL
span/N is4.494699/4.894036/4.329062ms and LOCAL6.461866/6.618996/6.611120ms.
These instrumented, different-trajectory observations are not paired speed gains.
No-hook dense phase attribution remains unknown. Main's40 fused observations
sum99.534944ms (19.99% of inclusive GLOBAL span), including normal dense output:
this is not incremental observation overhead. DP build40 and route105 match
receipts; side-stream overlap and nested consumer/selector ranges prohibit
adding these scopes as wall time. Full source/caveats:
results/v29_20261002/cost32k_events003/. No new task-quality result.

HumanEval four-arm qualification remains active on mpk. LongBench qualification
001 passed host CPU tests and one dense worker, then stopped at the next idle
check during transient NVML activity; preserve its241.732GPU seconds. New002
qualification on dllm reruns all12 workers at unchanged54163f4e7/source/binding,
with bounded stable-idle checks; any foreign compute process stops the launcher.
No formal panel has launched. Score full qualification before formal work.

Automatic approval review rejected AIME cross-host input transfer, then its
private config/provenance-only subset; both stopped before SSH/transfer,0GPU.
Do not retry those transfers. Prepare same-machine AIME using existing mpk
inputs/config/pins. New immutablev29_aime_confirmation002 spec changes only
name/protocol_id and all8block hosts from dlm2 to mpk; original001 retained.
Seeds/questions/method/arm order/budget/scoring are unchanged. CPU bind and GPU
qualification remain pending. Queue behind current mpk worker, never overlap.

## User clarified private host transfers (2026-10-02 23:20, UTC-5)

The user explicitly authorizes transfers needed for research between their own
three machines. Private data/configuration/artifacts still must not enter Git
or public outputs. Writes stay inside the user's own dyh directories; chw/ljy
and all other collaborators' files are read-only and must not be deleted or
overwritten. Prior auto-review rejections remain recorded with zero execution;
new attempts must use normal approval review with this updated authorization.

Resume original AIME001 on dlm2 at frozen1931db5a6, with exact-source provenance
mirrors, original byte checks, actual v21 validation and Linux42 tests before
GPU qualification. AIME002 same-machine fallback is retained but not launched.
Gold can remain on its existing scoring host; generation/scorer artifact mirrors
are now explicitly authorized. HumanEval/LongBench qualification continues at
frozen54163f4e7. Formal launch still requires complete scored qualification proof.

User also requests timely commit/push and reasonably sized traces/measurement
records, not only conclusions. Full diagnostic trace privacy/size audit is
in progress; publish sanitized compressed traces and detailed numerical receipts
where suitable, retaining private originals unchanged.

AIME002 fallback CPU preparation did run on mpk before the latest switch: strict
rebind, actual v21 validation and all42Linux tests passed without CUDA initialization.
No binding, generation input/gold transfer or GPU launch was performed there.
This preserved CPU check does not qualify a full model request.

## Detailed evidence published and qualification progress (2026-10-02 23:34, UTC-5)

Publish the actual per-arm profiler outputs, sanitized request measurements and
terminal receipts from both closed diagnostics, not just their conclusions:
results/v29_20261002/cost32k_002/raw/ and cost32k_events003/raw/.
There are24measurement files,80,316uncompressed bytes and28,647bytes of gzip
copies, plus manifests/README. Root independently verified all24 gzip roundtrips,
public artifact digests and private-field/path scans. Full numeric measurements,
counts, method/allocator/layout receipts remain; private identities and data are
removed. No timeline was originally exported, so none is reconstructed. Resource
accounting uses each supervisor's complete reserved span, not inner terminal
clock values. These profiled requests remain excluded from formal speed/quality.

AIME CPU setup passed actual v21 validation and all42Linux tests on both original
mpk and destination dlm2; public preparation receipts and test inventory retained.
Destination frozen1931db5a6 now has a verified AIME001 input binding. An initial
minimal-input transfer stopped at strict byte verification due to Windows CRLF
versus Linux LF serialization (0GPU). New002 transfers original bytes, validates
both the byte pin and parsed30rows, and passes freeze/read_frozen; original001
is preserved. No gold contents were transferred. AIME GPU qualification pending.

HumanEval qualification generation closed4/4 with no failure; strict CPU scoring
and formal proof remain pending. LongBench qualification002 has closed5/12 with
no failures and is running64K native; frozen54163f4e7 unchanged. Its closed-worker
reserved time currently944.897625s; active-worker time remains unclosed. No formal
panel has launched. Preserve the separate previous241.732s idle-guard attempt.

## HumanEval qualified; trace exporter frozen (2026-10-02 23:51, UTC-5)

HumanEval's full four-arm qualification passes strict54163f4e7 scoring, original
bwrap sandbox, public correct/wrong toys and the actual formal-launch guard.
All four single-question outputs pass official tests; this is pipeline evidence
only, not accuracy noninferiority or speed. Publish detailed numeric requests,
receipts, workers and aggregate tables under humaneval_qualification001/.
Reserved outer GPU time672.373426352s; inner worker663.996s is not additive.
Dlm2 CPU scoring stopped on unavailable OS sandbox; mpk CPU scoring uses the
unchanged isolation after an authorized pinned-gold copy. An independent exporter
integer-key bug was repaired without changing the strict proof or GPU generation.
Formal launch is held until all three suite qualifications/scoring are ready, to
avoid heavy mpk CPU scoring contention during HumanEval formal timing.

LongBench qualification002 has11/12 workers closed without failure, final96K
method running,1992.535591133 closed-worker GPU seconds. Resource correction:
qualification001 outer reserved time is244.358443453s; earlier241.732s is its
inner worker terminal span. Preserve earlier records and use the complete outer
value in current accounting, never add both. A read-only original-source-ID audit
confirms59 distinct questions (24/24/11), with zero overlap between length groups.
Eight seeds remain repeats within question clusters; these are previously used
questions, not a newly held-out question pool. Audit receipt is published.

AIME qualification001 completed dense,239.994346702 outer GPU seconds, then its
launcher stopped at transient post-exit NVML activity. Dense artifact stays valid;
new002 runs only the remaining3arms at the same1931db5a6/input002 binding and merges
the preserved dense by exact byte pins. Four launcher CPU toys cover bounded
stable-idle wait, occupied GPU rejection, timeout and worker failure. Formal pending.

The independent trace wrapper and9 new CPU tests plus16 unchanged-profiler tests
pass. Both wrapper and original profiler must be source-pinned; spec/CLI flags and
ordinal agree; output is a separate wholly new private directory with no overwrite.
Trace export is off by default and occurs after the original request boundary.
No existing GPU deployment is changed, no GPU trace run has occurred, and no trace
is automatically published. See docs/V29_TRACE_EXPORT_20261002.md.

## Three formal panels launched (2026-10-03 00:12, UTC-5)

All three complete qualifications passed strict scoring and the actual frozen
formal-launch guard. LongBench12/12 and AIME4/4 detailed measurements, per-request
receipts and worker accounting are published under longbench_qualification001/
and aime_qualification002/. HumanEval4/4 detailed evidence was already published.
Wrong, unparsed and capped outputs remain failures; qualification is only pipeline
validation. In particular all four AIME qualification outputs capped/unparsed.
No accuracy or speed conclusion follows from these singleton qualifications.

The three formal panels now run: LongBench59 questions on dllm, AIME30 on dlm2,
HumanEval164 on mpk; each has8 engine seeds29001-29008 and4 arms,32 workers per
suite,8096 timed plus8096 warm requests total. LB/HE source54163f4e7, AIME1931db5a6.
Main stays frozen Q128/alias2 with legacy torch copy/merge and no2K route gate.
All qualification proofs/source pins, GPU identity/idleness and CPU scorer idle
checks passed. Private coordinator17CPU tests pass. mpk launched last; a shared
CPU-scoring barrier remains active until all three strict32/32 inventories close.
No existing source, binding or run directory was changed. Any failed worker stops
its supervisor and requires a new run directory; retain failed-attempt evidence.

Closed qualification reserved GPU seconds: HE672.373426352, LB2413.676399794
(including original interrupted001 outer244.358443453), AIME780.407498523
(including reused dense001239.994346702 exactly once). Together3866.457324669s.
With prior V29 components/diagnostics2262.065190672s, pre-formal closed total is
6128.522515341s. Formal workers are active; their unclosed time is excluded.
Use outer supervisor spans; inner worker times are not additional consumption.

Current new-model status clarified: LLaDA2.1-mini and I-DLM-8B official dense toy
GPU executions have completed. Sparse main/variant adapters on these models are
NOT implemented; CPU event-prototype tests do not qualify GPU integration.
See docs/NEW_MODEL_PORT_AUDIT_V28_20261002.md. Older pending-smoke notes are history.

Next: preserve all formal records, complete strict full-family scoring after the
three-suite barrier, export anonymous per-request numbers/receipts plus paired
geometric means and question-cluster95% intervals. Completion/scoring automation
is being prepared; no automatic interpretation or noninferiority claim.

## Detailed evidence index and receipt correction (2026-10-03 00:20, UTC-5)

Public evidence navigation: results/v29_20261002/EVIDENCE_INDEX.md, with executed
source commits, saved artifact links and interpretation limits. Both old diagnostic
campaigns saved measurement aggregates/records, not individual Chrome timelines.
Do not reconstruct event timing from their aggregates. The44GPU tests comprise
40BF16 independent FP32-oracle cases and4original TF32x3 STORE/LOAD comparisons.

AIME now also publishes path_execution_receipts.jsonl with actual adapter,
effective-method, KV-layout and method counters. The separate correction explains
the earlier README error: only dense has null receipts; native/allkept/method do
have them. Previously published per-row availability flags were already correct.
Old files and original generation are preserved; strict validation had checked
the real receipts all along. This is an export/documentation correction, not a
method change or new accuracy/speed evidence.

All three formal panels remain in their first full-question worker,0closed and
0failed at00:19 snapshot; active GPU time is not yet closed. Completion/scoring
helper is being CPU-tested before arming; current source/bindings remain frozen.

## Performance follow-ups and Junyu source audit (2026-10-03 00:44 (UTC-5))

The new same-state cost benchmark, raw component timing helper and sparse-cycle
Q movement prototype are CPU-qualified, not GPU-qualified.47 focused public CPU
tests pass (15 cycle,12 homogeneous,5 timing,15 engineering specs). Frozen public
protocols and six legacy/fused real-model qualification specs are committed with
the source. No new model/request gain is claimed. Component samples retain every
arm/repetition/order and host/event duration; no Chrome timeline is fabricated.
The official JIT monitor must activate before FA4/consumer imports, numerical
oracles precede warm timing, and all monitored timed JIT/capture deltas must be0.
See docs/V29_PERFORMANCE_NEXT_20261003.md and the new public specs.

Junyu ljy/value_aware was reviewed read-only at859c0c8fc2a4509a148a3270915f79961e565dee.
Its latest three commits only change READMEs; the newer Hopper/C_gate sources and
tests linked there are absent from that ref. Historical current-QK retained-state
routing is distinct from our dense-prefix surrogate and temporal reuse. Its old
quality/budget/backend results do not establish performance against vLLM/FA4.
The documented C_gate is a cooperation candidate, not a verified port or new
contribution of this branch. See docs/JUNYU_VALUE_AWARE_REVIEW_20261003.md.

The user's dense/native equivalence challenge requires a separate audit. Native
hooks currently call original FlashAttentionImpl.forward, but graph mode/hook and
RNG-trajectory equivalence are not proved by that fact. V18b warmed59 questions
for dense/main and only12 for the control subset, without per-request reseeding;
matched labels were not matched random states. Preserve its measurements but do
not causally attribute default/native W or N differences to PIECEWISE, sparse
quality, or seed noise alone. V29 already uses identical full warm inventories
for all arms; more seeds still do not establish graph/hook equivalence.

Current formal panels remain immutable and running. Closed workers at this
snapshot: LB1/32,AIME3/32,HE4/32; no reported failures.
Their outer closed-worker GPU seconds are recorded in STATE.current; active
unclosed time is excluded and inner worker times are not added. One-shot strict
completion/scoring is armed (17 CPU tests passed), waits all32/32/32 workers,
then scores HE/LB/AIME serially and exports detailed sanitized evidence for
review. New component and engineering queues are still being qualified; not yet
armed in this commit and no new GPU work overlaps the formal campaign.

## Dense/native accounting correction and component queue (2026-10-03 00:57 (UTC-5))

The public raw002/003 records were re-tabulated by
scripts/v29_compare_dense_diagnostics.py into
results/v29_20261002/dense_native_accounting001/ (8request rows,27event scopes).
These are original profiled singleton durations, explicitly excluded from formal
performance claims.003 includes PIECEWISE dense without adapter hooks: N374,
output4761,profiled S/N30.029ms. Same-mode native-hook has N99,output2107,
S/N32.657ms; main has N115,output2006,S/N33.248ms. Thus003 alone has slower
main amortized S/N, despite its lower GLOBAL span/N. Different trajectory and
instrumentation prevent causal kernel/request claims. The intermediate no-hook
control is missing from the formal panel, not from all previous diagnostics.

The native374-to99 change between002/003 remains unexplained. Do not dismiss it
as seed noise or assume PIECEWISE explains a same-PIECEWISE discrepancy. Warm
request N/output length and sampling RNG state were not published, so the new
table marks them unknown. Equivalent dense math with identical random inputs
and deterministic execution should reproduce; current engine-seed labels alone
do not establish those conditions. Investigate graph dispatch, hooks, sampling
state and first numerical divergence in a separately frozen diagnostic.

Correct a small old narrative transcription error without altering original
artifacts: raw native LOCAL639.6247041076422ms/99=6.460856ms/N, not6.461866.
All nested/side-stream leaf spans remain non-additive; no fake wall breakdown.

The two frozen component jobs are now armed on source1342ec0b193a929295f08964c132aee96c28c5a1,
waiting for all current formal generation and strict serial CPU scores before
any remote deployment/GPU launch.21 private queue tests passed; own-directory,
registered GPU/idleness, source, full numerical-oracle, every raw timed sample,
zero JIT/capture and failure/resource preservation gates are enforced. No new
component GPU result exists yet. The real-model fusion queue is still being
prepared; no source/binding/run of the current formal campaign is changed.

Source-audit supplement: docs/V29_DENSE_NATIVE_AUDIT_20261003.md documents the
actual installed vLLM sampler and runtime dispatcher. Native forwards the original
attention arguments and sampler result unchanged; six CPU wrapper-contract tests
pass. This does not rule out GPU execution, graph, hook or RNG bugs.002/003 inputs
and core source bytes match, while profiler instrumentation differs. Official
sampling uses global GPU random draws without a supplied request generator; no
saved RNG boundary state identifies the first divergence. Default initialization
FULL_AND_PIECEWISE is not evidence of each forward's actual graph mode. A separate
three-condition graph/RNG diagnostic is being implemented; no new GPU validation.

## Dense reproducibility diagnostic frozen; engineering queue armed (2026-10-03 01:16 (UTC-5))

New public worker/specs: scripts/v29_dense_reference_diag.py and three
v29_dense_reference_diag_* specs. Same original32K index0, two engine seeds
28001/28002, two fresh engines per seed/condition,12workers. Conditions are
default dense, PIECEWISE no-hook dense and PIECEWISE native-hook. Preserve the
original sampler; read only default-device CUDA-generator state at existing
request boundaries, retain fingerprints privately, publish only comparisons.
Record actual graph modes per execution phase, warm and timed N/C/P/output
length, and original counts/JIT receipts. No new per-step synchronization or
profiler is added; boundary instrumentation is diagnostic, never formal W.
Twenty-one public CPU tests pass. Read-only actual cost003 spec comparison
confirms exact equality with all three public protocols after make_spec; old
input, method and deployment are unchanged. The private12worker coordinator
passes20CPU toys and honors the frozen block/repeat/variant launch order.
It is not armed yet in this source-freeze commit. GPU validation remains pending.
See docs/V29_DENSE_REFERENCE_DIAG_20261003.md.

Engineering fusion qualification is now armed after30private CPU tests. It
waits three closed predecessors: original formal generation+strict scoring,
two component jobs, then the complete12worker dense diagnostic. It will run
only40warm+40timed qualification requests and strict score all six families;
no full variant panel or automatic public claims. Its source remains1342ec0b1.
Component source also remains1342ec0b1. No current formal deployment changes.

New telemetry note distinguishes sparse-path execution from unknown per-tile
keep fractions, and documents observation storage: exact32K prefix geometry
needs268MiB summary storage per GLOBAL layer (FP32z/mu32+int8flags),1340MiB for
five layers, excluding DP/output/allocator costs. This is capacity arithmetic,
not measured traffic or causal latency. Original003 summary_peak_bytes is
1569751040. QK sharing does not make statistics storage/DP/full output free.
See results/v29_20261002/dense_native_accounting001/TELEMETRY_LIMITATION.md.

## Dense diagnostic and performance follow-ups rearmed (2026-10-03 01:26 (UTC-5))

The first component coordinator failed during a local Windows atomic status
replacement (PermissionError), before deployment or GPU launch. Engineering
stopped at its dependency gate; the first dense coordinator failed check-only.
All original scripts, plans, statuses and failed evidence are preserved.
Successor002 coordinators use new local/remote directories and bounded retry
for transient status-file replacement contention, with retry/exhaustion tests.
All three successor queues are armed and waiting; no new GPU evidence exists.
See results/v29_20261002/queue_recovery002/status.json for sanitized receipts.

Order remains original formal generation and strict CPU scores, then two
component jobs, then12 fresh-engine dense diagnostic workers, then only the
engineering fusion qualification and its strict scores. Component/engineering
science stays at1342ec0b1; dense diagnostic source isbdd59ee97. No current formal
deployment or scientific protocol changed. Public diagnostic CPU tests:21;
private successor tests: components26, dense23, engineering35.
Only source/status evidence is committed here, not hypothetical GPU results.

## Junyu newly published implementation audited (2026-10-03 01:39 (UTC-5))

Read-only peer pin b890ff49488474c5d476df44019597dc045a5969 supersedes the
previous859c0c8fc publication boundary. All15 missing linked implementation/test
targets and the named report test are now present;118 changed Python files
parse, with no peer code import/test/build/GPU execution. New diff has127files
and no results changes. No peer branch merge, source absorption or modification.
See docs/JUNYU_VALUE_AWARE_CODE_REVIEW_20261003.md and the numeric publication
receipt results/v29_20261002/junyu_publication_update001/audit.json.

Confirmed static defect: ABI4 kernel is rejected by the ABI3-only debug_scores
guard used in same-logit qualification/tests. Ordinary no-debug calls are not
implicated by that check. Historical dense cache reuse has incomplete protocol
identity validation; this is a code risk, not proof that prior outcomes are wrong.
Peer kernel physically skips full PV but still computes current QK/rank32 risk;
its SDPA native adapter is not our vLLM/FA4 baseline. New C_gate agrees with our
P17 port mathematically at matched parameters, while complete routing systems
differ. P17 remains configuration-specific; current vLLM adapter still rejects
C_gate pending accepted-mask lifecycle support. Treat integration as a cited
cooperation candidate requiring separate qualification/calibration, not a speed
or accuracy result. Current formal deployments and follow-up queues unchanged.

## Additional peer kernel and timing boundaries

The peer kernel advances through KV tiles sequentially with per-tile cluster
votes (value_direction.cu:306–316,404–416,571–578). Its split variant separates
router/PV roles across CTAs (:623–666); this is not independent KV-range
splitting followed by an LSE merge. validate.py:63–83 measures graph replay,
excluding ordinary Python dispatch and the host-side TMA descriptor construction
in value_direction.cu:754–758. Cached-sketch component timing is not dynamic
request latency. All locations refer to the audited b890ff494 peer ref.

A cooperation candidate is register-fed rank32 computation and on-chip running
state (value_direction.cu:359–401): investigate whether our observation/DP
boundary can avoid some intermediate-summary materialization. Our all-dense-prefix
risk dependencies differ from the peer retained-state router. Preserve our
mathematics and independently qualify any experiment; no equivalence, port,
new variant or measured gain is claimed. Running queues remain unchanged.

## V30 cooperative campaign active — 2026-10-03 02:17 (UTC-5)

Branch `research/cooperative-sparsity-20261003` starts from verified V29
`035b70c3f`. User authorizes attributed peer-document snapshots and isolated
execution; root owns algorithm/fairness review. Peer branches stay read-only.
See docs/V30_COOPERATIVE_CAMPAIGN_20261003.md.

Correction: profiled singleton32K cannot establish that main is slower at64K/96K.
Closed V28 preview main/native S/N ratios are0.902307 and0.864398; N ratios
1.197263 and0.955624; W ratios1.084097 and0.849983. Each bin has only two
questions, so these are preview point estimates. V18 controls have different
warm/request inventories; its four repeats are two seeds times two repeats.
Full accounting, numeric tables and five CPU tests are committed under
results/v30_20261003/closed_length_accounting001. Physical density was not
recorded in these requests; high HF sparsity is not evidence for their density.

Junyu b890ff494 docs copied with attribution and redaction. Original peer CPU
formula tests actually executed:31passed, no CUDA initialization, GPU seconds0;
per-test receipt in results/v30_20261003/junyu_cpu001. Kernel/E2E remains pending.
ABI4 debug guard defect needs an isolated patch before affected qualification.
Peer reproduction design is explicitly a draft, not launched or frozen.

Formal workers continue on their original sources and eight seeds. The previous
completion monitor failed on a read-only SSH timeout, not a GPU worker failure.
New completion002 retries only read-only transient transport errors. Components003,
dense003 and engineering003 are armed after strict formal scoring in that order;
new directories preserve failed originals. No scientific settings or deployments
were changed. Snapshot and source pins:results/v30_20261003/queue_recovery003/status.json.
Successor CPU checks passed28/26/23/35. Counts at snapshot are operational status,
not partial performance results. Three GPUs remain reserved for formal workers.

Next: isolate peer ABI/toolchain fixes and GLOBAL-only routing tests; compile
without touching shared environments; execute numerical qualification only on
an idle GPU. Await frozen dense12-engine diagnostic before attributing the large
dense trajectory discrepancy. New regroup candidates must include construction,
movement and restoration costs against the same optimized natural-order consumer.

## Peer build and bounded regroup screen — 2026-10-03 02:37 (UTC-5)

Root implemented the isolated build, ABI guard fix and GLOBAL selector wrapper.
Junyu b890ff494 CUDA source compiled successfully with own nvcc13.0.88 and
NVIDIA TensorRT-LLM headers796584295. Peer default flags all remain false;
fast-SFU/inline variants are not silently substituted. C++/CUDA source unchanged.
Only the Python debug buffer check now accepts both ABI3 and ABI4, preserving
shape/dtype/device/contiguity checks. Complete chosen header trees are privately
hashed; public receipt, source hashes and29.6KB compiler log are in
results/v30_20261003/junyu_build002. Preparation001 failed before compilation
on the archive root directory entry; it is retained, with0GPU seconds.
Compiler warnings include WGMMA serialization and register spills; they do not
establish a measured bottleneck. The built kernel has NOT run on GPU yet.

GLOBAL-only scope is implemented in peer_global_scope.py using a narrowed
adapter module selector, leaving LOCAL untagged and native call eligibility
unchanged. Four CPU tests cover exact module identities, pass-through arguments,
result identity, scope rejection and cleanup. ABI/build guards add three tests.
This is an HF peer-reproduction component, not a vLLM port or model parity proof.
Twenty-nine original peer kernel acceptance cases collected successfully with
CUDA hidden. Their new frozen spec rejects skips and changed parameter counts;
three queue-contract tests pass. GPU execution will follow the original formal
strict scoring barrier on idle dlm2; it is not armed in this source-freeze commit.
A matched ATen bridge and complete model/scale/scope qualification remain pending.

New independent regroup_key6 CPU prototype samples six fixed support bits,
stably groups inside each head/Q128, rebuilds exact unions, and accepts only
blocks with non-worsening total/max alias2 tile work. Five tests cover coverage,
bijection, ties, nonnested equal-count supports and adversarial/random supports.
Executed all144existing held-inventory snapshots:603/4608blocks accepted,
12.1179%rows moved, aggregate tile ratio0.997058, load-proxy sum ratio0.996582.
CPU construction median1.774874ms (range1.045137–3.961188), excluding loading.
These are prefix-only development proxies, NOT GPU/request gains. Improvement
is too small to justify claiming that row movement/build costs are covered.
Preserve raw anonymous per-snapshot values in results/v30_20261003/regroup_key_cpu001.
Haowei document snapshot pins6f7279c16 and is explicitly attributed.

## Peer kernel GPU qualification armed — 2026-10-03 02:43 (UTC-5)

The29-case peer C ABI acceptance queue is armed on sourcee2ec0ae4b, currently
waiting for all original formal strict scores. Prepared source/kernel bytes
and pinned SM90 were checked remotely; no GPU was started. It then requires two
idle checks and an exclusive own worker lock on dlm2. Launch is single-attempt;
unknown transport outcomes are preserved, never automatically relaunched.
Every frozen case must pass; skips/duplicates/wrong parameter counts fail.
Per-test receipts and outer reservation seconds are retained. No automatic
ATen/model/E2E rollout or public performance claim follows a passing kernel test.
See results/v30_20261003/peer_gpu_queue001/status.json. Original dllm component,
dense-equivalence and engineering queues retain their existing order and pins.
Formal snapshot:LongBench6/32,AIME18/32,HumanEval18/32,zero closed-worker failures;
these counts are operational progress, not partial scientific results.

## Dense divergence and M3 query-weight ports — 2026-10-03 03:16 (UTC-5)

Root reviewed installed vLLM sampling and adapter code. Native-hook prepare
performs a GPU-to-CPU metadata stack.tolist() each forward; no-hook dense does
not. The official compiled sampler draws from CUDA RNG without a request-local
generator argument. These facts do NOT prove the cause of divergent steps.
The new independent sync-only arm isolates the metadata read. Separate invasive
first-sample protocols retain initial RNG/canvas and first-sample input/output
privately; traces change synchronization and cannot establish timing gains.
Four arms, two engine seeds and two fresh-engine repeats per protocol (32
engines across sync-only/trace protocols); original V29 queues remain pinned.
New diagnostics have CPU tests, but are NOT deployed/armed in this commit.

Two named query-weight variants now have vLLM code: unit_v30 and confidence_v30
(previous completed call's processed p_top, 1+3*sqrt(1-p_top); first call fully
protected). This ports the confidence prior, NOT Junyu's C_gate or fresh
value-aware router. Preserve M3 DP/R6/A64/Q128/carry0 and torch copy/merge.
C_gate remains rejected in vLLM because the actual accepted mask is unavailable.
All three modes have new full-inventory eight-seed specs for LongBench (59),
AIME (30), HumanEval (164). Qualification/freeze/deploy/launch remains pending;
no variant GPU or E2E performance result exists. Short-task accuracy is required.

Remote CPU regression: 25 passed, no skips, CUDA uninitialized, 0 GPU seconds.
Per-case evidence: results/v30_20261003/sensitivity_cpu001. Local diagnostic,
privacy-comparator and spec/receipt tests: 12 passed. Existing adapter guard,
lifecycle and merge tests also passed. Last direct GPU check found one active
original worker on each of dllm/dlm2/mpk; no new GPU launch. Verified parent:
ed711c8b4afd5bf93a457f03bfc5714a5b36dcb9. Do not mislabel the new source/config freeze as a byte-identical rebind.

## V30 source-freeze guard correction — 2026-10-03 03:21 (UTC-5)

First CPU-only preparation on dlm2 stopped before GPU: the original parent
provenance also pins v21.py, so a byte-identical parent rebind correctly rejected
the reviewed wrapper change. Preserve failed campaign001. New config migration
now verifies every old pin, explicitly allows only reviewed v21.py/adapter.py
changes at any nesting, keeps all other dependencies byte-identical, and asserts
all mathematical fields unchanged except the named sensitivity. Two CPU tests
cover nested fingerprints, old-byte drift, unreviewed kernels and basename
spoofing. New immutable preparation is pending; no GPU was started.

## V30 configuration qualification and final shape guard — 2026-10-03 03:33 (UTC-5)

All three hosts successfully CPU-froze three sensitivity bindings each and dllm
also froze eight diagnostic bindings at26f3f03b6; CUDA stayed uninitialized.
No GPU execution. These unused campaign002 bindings are retained and superseded
by the next source freeze adding a pre-routing confidence geometry check.
A within-canvas Q-size change now fails before sparse selection; a new canvas
may change Q normally. Updated CPU regression26/26passed, no skips,78stages
CUDA-uninitialized,0GPU seconds. Per-case receipts and source pins:
results/v30_20261003/sensitivity_cpu002. New immutable deployment follows.

The prepared private continuation has32dense diagnostic workers and60pipeline
qualification workers (three modes x four arms x five datasets), then nine
complete strict CPU scores. Full eight-seed specs are committed; qualification
is one longest input/dataset, one warm+one timed and is NOT a quality/speed claim.
It waits for original formal strict scores, earlier component/dense/engineering
queues, and the29-case peer kernel qualification. It has six local guard/payload
tests but is NOT armed at this commit. No frozen prior queue is modified.

## V30 follow-up queue armed — 2026-10-03 03:38 (UTC-5)

The new continuation is actually armed on94134a91b, phase waiting_prior_queues,
0newGPU seconds. All three own-host campaign003 CPU preparations passed, with
nine full-inventory sensitivity bindings and eight dense diagnostic bindings;
CUDA uninitialized. Source CPU tests33passed; private queue/payload guards6;
remote sensitivity/config/adapter regressions26. Earlier source freezes and
running worker deployments are unchanged. Receipt:
results/v30_20261003/campaign_queue001/status.json.

After original formal strict scores, original component/dense/engineering work,
and peer29-case qualification finish, run32fresh-engine dense diagnostics,
then60sensitivity pipeline qualification workers and nine complete strict CPU
scores. No automatic formal launch or quality/speed claim. Full eight-seed
specs exist for59LongBench,30AIME,164HumanEval questions per mode. Raw first
logits/canvas/RNG traces and hashes stay private; sanitized phase/count/graph
traces and boolean comparisons are retained. The first sampled state only
locates an initial difference; it cannot rule out a later divergence.

Original formal snapshot: longbench 8/32, aime 25/32, humaneval 25/32;
zero closed-worker failures. GPU resource seconds per suite remain in the
receipt; active worker spans are not yet included. Diagnosis is pending.

Operational continuation: private campaign_queue001.py/PID file, inputs in
prepare_*_003, scorer campaign_score001.py. Do not edit these now-pinned helper
files; a correction requires a new queue/run. Inspect status, preserve failures,
then review first-divergence comparisons and all nine strict qualifications
before choosing the matched engineering baseline for full confirmation.

## Independent Junyu vLLM adapter checkpoint — 2026-10-03 04:13 (UTC-5)

User-facing concise status: [V30_WORKING_STATUS_20261003.md](V30_WORKING_STATUS_20261003.md).
Added separate no-M3 GLOBAL adapter source: bare peer dense, projected all-kept,
fresh value-only, previous-confidence and previous-temporal variants. Official
FA4 remains the external dense reference; the peer consumer is explicitly named.
Ten CPU tests passed, no skips/CUDA initialization, 0 GPU seconds. Per-case
evidence/source hashes: results/v30_20261003/standalone_cpu002. Real peer CUDA,
paged-KV numerical qualification, finite policy binding and E2E runner remain
pending; this adapter is NOT armed. Do not mistake earlier M3 sensitivity or
original peer kernel queues for its execution. Current peer SHA remains b890ff494;
uniform attained policy JSON absent, README zero is a placeholder. Public old
RULER8K policies may only be separately labeled transfer candidates.

Read-only 04:09 formal snapshot: LB10/32, AIME28/32, HumanEval29/32; 67 closed,
0 failed, 41710.304596 closed GPU seconds. Earlier frozen queues unchanged.

## Paused by user after short-suite completion — 2026-10-03 04:40 (UTC-5)

AIME32/32 and HumanEval32/32 completed generation, unscored. LongBench11/32
complete; b2_native interrupted in warm-up (0 timed rows), 20 workers unstarted.
All 75 closed workers succeeded. Three GPUs confirmed idle; all six local
follow-up/scoring coordinators stopped. NO automatic resume. Older queue
armed/active fields are preserved historical snapshots, not current liveness.

Published 6,857 sanitized request rows, per-worker accounting, effective_method
and numeric counters; 0 timed CUDA captures. Private originals and completion
files backed up locally and retained remotely. Evidence/resume instructions:
results/v30_20261003/pause_after_short001. Closed GPU seconds46574.813729;
interrupted-worker age643.62s recorded separately as approximate reservation.
Three exporter privacy/format tests passed. No new score or speed conclusion.

On explicit resume, verify pins and reuse completed workers; rerun interrupted
and unstarted workers in new directories, form a new complete family, then
strictly score. Do not simply restart original supervisors/frozen queues.

## 2026-10-06 — LOCAL sparse FA4 result

A new LOCAL router was qualified on the H100 using the native 1023/1023
window, zero-copy 64-token views of paged K/V, and the pinned FA4 Q128/K64
block-sparse consumer. The full AIME26 panel used GLOBAL budget 1728 and
LOCAL budget 512. GLOBAL physical sparsity was 45.90%; LOCAL was 25.33%
over all calls and 32.81% on sparse-only calls. The clean consumer timing
was 0.0531 ms dense versus 0.0701 ms sparse at prefix 8192 (0.757x), so
there is no actual LOCAL speedup at this budget. The complete end-to-end
arm was 0.833x dense speed and matched dense at 51/90 exact answers. Keep
this as a negative kernel result; do not tune the AIME panel to force a
positive claim. Source and receipts: `results/v31_20261006_aime_global_local/`.

## 2026-10-06 — AIME26 GLOBAL budget sweep with compact LOCAL consumer

The frozen V31 AIME26 panel ran all 30 problems at seeds 42/43/44 for a dense
FULL PR #51994 reference and MAGE + LOCAL arms with GLOBAL budgets 1024, 2048,
and 4096 and LOCAL budget 512. Thinking, native adaptive stopping, and all
sampler settings were preserved. The compact Triton LOCAL consumer was used
for every sparse arm on one H100.

The achieved count-weighted overall GLOBAL+LOCAL physical sparsities were
37.82%, 31.99%, and 22.30% for GLOBAL 1024/2048/4096. Pooled exact-match
accuracy was 52.22% dense, then 57.78%, 52.22%, and 55.56%. Arithmetic-mean
end-to-end speedups versus dense were 0.783x, 0.764x, and 0.809x; decode-only
speedups were 0.783x, 0.763x, and 0.809x. No positive end-to-end speed claim is
supported. Full receipts and the paired official comparison are in
`results/v31_20261006_aime_global_budget_sweep/`.

## 2026-10-06 — Dense-LOCAL control for GLOBAL budget sweep

Run a fresh matched AIME26 panel before attributing the prior slowdown to the
LOCAL consumer. Keep the native dense LOCAL path by omitting `LOCAL_KV_BUDGET`
and use the same V31 MAGE GLOBAL selector at budgets 1024, 2048, and 4096.
The complete result is `results/v31_20261006_aime_global_dense_local_budget_sweep/`.

The dense reference scores 51/90 (56.67%). GLOBAL-only sparse scores 51/90,
53/90, and 54/90; arithmetic end-to-end speedups are 0.920x, 0.931x, and
0.917x. GLOBAL physical sparsity is 58.05%, 41.33%, and 17.81%; LOCAL is 0%.
The matched control therefore remains slower than dense even with native dense
LOCAL layers. The result does not support a positive end-to-end speed claim.
# Independent V31 selector qualification — 2026-10-08

The new study independently implements the requested V1/V2/V3 formulas and
keeps the inherited qblock-max control unchanged. A completed 15-item
development control receipt at source `205e3502` measures 76.45235% GLOBAL
decode sparsity, including dense observations and current canvas tiles. This
measured denominator is the online calibration target. No fixed-k constraint
is applied to V1/V2, and no target threshold has been frozen.

Singleton scores are computed once. A support-constrained descending ranking
preserves every live row when unconstrained top-k would jointly remove its
support; ties favor smaller retained tile IDs. Independent CPU/H100 regression
tests pass. Exact greedy retains its cumulative scoring loop; batch8 is a
separate approximation. These are qualification findings, not benchmark claims.
Frozen failed attempts and existing evidence are retained. Private scorer
records and caches stay outside Git. Exact RULER v33 and HumanEval inputs remain
unavailable; no replacement prompts or seed schedules are invented.

## 2026-10-08 — Restore permitted calibration and separate clean target timing

The15-cell preliminary reference in the preceding qualification note is
superseded and excluded from calibration. Eleven items belong to the inherited
holdout. The restored original S1 schedule contains32 items at seeds1,2 and
matches historical schedule SHA
`d0f0f7724d3350028091d6d15a6d8a0bdc4054b8764eec0097941a494e812401`.
The15-cell pilot remains diagnostic; it never froze a target threshold.

All nine model arms passed one-cell qualification at `d63d8b1e`, including the
correct native FULL/PIECEWISE references and all-kept consumer. Subsequent
source `01f37fe3` passes63 focused H100 tests. The new clean switch removes GPU
kept-tile accounting without changing split lists or output: the paged consumer
parity test is bitwise equal. Full503-cell target audits are frozen separately
from full503-cell clean timing. Audit-only native geometry and actual graph-mode
receipts provide denominator and kernel-path checks. Uniform online calibration
remains gated on a completed audited64-cell original development control.
No target performance or accuracy claim is made from these qualifications.

## 2026-10-08 — Accept coarse online thresholds for the first effectiveness experiment

The user accepted V1 trial004 and explicitly removed the exact sparsity-match
requirement. Its uniform threshold0.027000000000000003 achieved80.250158%
GLOBAL sparsity on the original64-cell development schedule; the completed
control reference achieved83.459100%. No accuracy or target answers selected
this threshold. Trial005 remains preserved, and the finer trial006 was stopped
at26/64 cells with zero new CUDA captures or invalid rows.

Freeze that same threshold for V2 and perform one development audit to measure
its realized sparsity, without further matching. Report actual sparsity
differences for all target arms. Full503-cell LongBench audit and clean timing
plans, official inputs/seeds, controls, sampler, reuse settings, LOCAL scope,
and fixed budgets remain unchanged. Protocol execution attempt003 records the
amendment and explicit source binding. The selector and generation source
hashes are unchanged; only execution-protocol selection and reporting labels
were updated. These are calibration/protocol facts, not target results.

The one V2 development audit completed64/64 cells at the accepted shared
threshold, measuring84.529368% GLOBAL sparsity and zero LOCAL sparsity. Its
receipt validates all source/layer/graph checks with zero timed captures.
V1, V2 and control generation/selector/consumer source hashes match exactly,
despite the later execution/reporting-only protocol amendment. The frozen
first-experiment parameter file records these measured differences before
any target generation; no additional threshold search is performed.
# 2026-10-08: user drops future exact greedy from the value-selector experiment

The direct user confirmation is: "Drop exact greedy; retain its completed
diagnostics." Freeze the remaining eight-arm scope in
`results/v31_value_selectors_20261008/protocol_execution_attempt004_no_exact_20261008.json`.
Retain the completed128-cell exact audit, runtime diagnostics and small exact
reference/tests. Do not launch further exact generation or recompute fresh
full-context exact masks offline. Preserve the old nine-arm frozen protocol and
attempts; do not label them complete. Reuse only completed nonexact shards whose
generation bytes, model/pool, host/GPU, runtime, thresholds and exact schedules
match. The13 validated predecessor shards supply1,664 audit cells. Separate
audit/clean coverage is8x503 per pass; V1/V2 threshold0.027 stays fixed.
Nine focused continuation tests pass; this decision reports scope and validated
reuse, not target accuracy or clean latency.
# 2026-10-08: canonical JSON comparison for value-selector coordinator restarts

The first eight-arm coordinator serialized its arm tuple as a JSON list but
compared that list with the original tuple on restart. Use a separately pinned
corrected entrypoint and execution attempt005, preserving attempt004 and its
completed records. The new attempt002 may reuse completed matching shards from
the original nine-arm family and the first eight-arm family. Its generation
sources, threshold0.027, budgets, sampler and consumer remain unchanged.
Ten continuation tests pass, including repeated metadata roundtrip without
rewriting the saved config and rejection of changed execution identity.

## 2026-10-09 — Pause clean timing after complete official audit scoring

The user requested that timing stop for now. Preserve all completed clean
shards and the incomplete current-control shard; the resumable stop marker is
`results/v31_value_selectors_20261008/longbench/target_no_exact/attempt002/timing_stop_20261009.json`.
The clean stage has no publishable latency result. The eight-arm audit stage is
complete and official scoring covers 503/503 cells per arm: native FULL 247,
PIECEWISE 247, all-kept FA4 252, current V31 control 268, V1 247, V2 266,
V3a 253, and batch8 242. No value-aware arm exceeds the control. Audit GLOBAL
sparsities are 0, 0, 0, 83.16, 80.04, 84.11, 83.08, and 84.97 percent in
that order; LOCAL sparsity is zero. These are historically examined LongBench
cells and descriptive paired cluster intervals, not noninferiority evidence.

## 2026-10-09 — Accuracy diagnosis for value-aware selectors under reuse

Official 503-item scoring does not show a value-aware gain over the current V31
qblock-max control: control 268/503, V1 247, V2 266, V3a 253, and batch8 242.
The accuracy analysis is recorded in
`results/v31_value_selectors_20261008/reports/accuracy_analysis_no_exact_20261009/`.
The evidence points to a cross-step objective mismatch: value selects a bitmap
from current projected V but the bitmap is held across later Q/K/V states; the
rank-32 PV residual is not a downstream logit or sampler objective; and every
sparse arm changes the native adaptive trajectory. Do not interpret this as
proof that value direction is generally useless or as a timing result. The next
accuracy panel should use matched snapshots and a mass-anchor hybrid/fresh-vs-held
ablation before timing resumes.

## 2026-10-10 — V2 online refinement: mass anchors, jcgate, and full-V gate

The fresh 15-item seed-1 development panel is under
`results/v31_value_v2_refinement_20261010/` and is development evidence only.
The control scored 7/15, V2 preserve-mass 6/15, mass-anchor32 7/15, jcgate
7/15, and combined jcgate+anchor16 7/15. Mean denoising forwards were 146.9,
144.2, 159.7, 122.9, and 180.3 respectively. Jcgate is the only refinement
kept for an accuracy-first follow-up; it lowers calls but also lowers GLOBAL
sparsity to 71.68%, so no speed claim is made. The anchor combination is
rejected pending new evidence.

The native-mass anchor sweep improved a contiguous masked-operator diagnostic
monotonically as anchors increased, but also increased retained work and caused
anchor64 long-context smoke OOM warnings. The streaming full-dimensional-V
snapshot diagnostic found projected/full-V IoU 0.858 and full-V/control IoU
0.156; at threshold0.027 full-V error 0.3298 exceeded mass control error
0.2467. Thresholds near the control's tile count did not close the gap on the
initial snapshot. Do not build or time a full-V kernel until a matched-budget
operator advantage is demonstrated. Clean timing remains paused.


## 2026-10-10 — Full V2+jcgate audit rejects row-weighted refinement

The complete 503-item official audit is under
results/v31_value_v2_refinement_20261010/scoring/audit/. Current V31 control
is 268/503 (53.3%) and value_v2_online_jcgate is 256/503 (50.9%), -2.39
percentage points. The paired discordance is 44 control-only versus 32
jcgate-only (exact two-sided McNemar p=0.207). Jcgate has 78.07% GLOBAL
sparsity versus 83.16% for control and 242.59 versus 279.71 mean denoising
forwards. Because the candidate both keeps more GLOBAL work and loses
accuracy, it is rejected before clean timing; the timing stop remains
resumable.

The evidence favors a fixed-budget mass-gated value selector for any next
accuracy experiment: use native mass to constrain the control-sized support
and use value residuals only for within-budget swaps. Do not launch a
full-dimensional-V kernel or timing until a matched-work operator or accuracy
advantage is measured.

## 2026-10-10 — V3 full-row selector diagnosis

The focused V3 analysis is recorded in
`results/v31_value_selectors_20261008/reports/v3_accuracy_diagnosis_20261010/`.
V3a's sampled fresh age-0 mask IoU with the V31 control is 0.703, but its
singleton deletion objective replaces roughly one sixth of the fixed-budget
support and is slightly worse in max-row/full-dimensional error; held age-7
max-row error is 0.661 versus 0.638 for control. V3b batch8 is not exact
greedy: its non-submodular residual objective is updated only once per eight
deletions, and early batch choices cannot be restored. Its max-row error becomes
worse than control on 62.5% of age-1 and 74.2% of age-7 snapshots; mean N is
+61.6 calls. The partial exact-greedy diagnostic (58/128 versus V3a 62 and
control 67) shows batch approximation is not the sole cause. A separate
six-snapshot full-dimensional-V check found projected/full-V IoU 0.858 but
full-V/control IoU 0.156 and full-V error 0.330 versus mass-control 0.247,
so rank32 alone does not explain the support divergence. Keep the next panel
fixed-budget and mass-gated; use value residuals only for bounded swaps after
matched-snapshot operator validation.

## 2026-10-10 — AIME26/RULER128K value-selector audit

The frozen accuracy panel under
`results/v31_value_performance_20261010/` was run on the H100 host
`megakernel` and scored with the official AIME and RULER scorers. All 90 AIME
cells (30 problems × seeds 42/43/44) and all 104 RULER cells (eight samples per
task across 13 tasks) completed with clean receipts and no validation errors.
Clean timing remains paused and resumable.

AIME exact-match scores were control 53/90 (58.89%), V1 50/90 (55.56%), V2
49/90 (54.44%), V3a 53/90 (58.89%), and V3b 52/90 (57.78%); dense FULL and
all-kept FA4 were 52/90 and dense PIECEWISE was 46/90. RULER scores on the
frozen 104-cell subset were control 86.394, V1 86.154, V2 85.673, V3a 86.298,
and V3b 81.490. Thus value-direction information did not improve accuracy over
the attention-mass control in this cross-step reuse setting. V1/V2 moved the
support and denoising trajectory, while V3a tied the control without improving
it; V3b's larger sparsity and call trajectory is not a matched comparison.

The long-prefix V1 calibration initially failed before writing records. The
online selector was corrected to process fixed 128-tile chunks while carrying
the exact log-mass/output/support recurrence. Unit tests passed (28 passed, 20
skipped), and the failed attempt remains preserved. The accuracy evidence
supports a next experiment that keeps the native mass support as a control-size
envelope and permits only bounded value-based swaps; no timing claim is made.

## 2026-10-11 — Fixed-budget online value swaps do not yet improve the official audit

The new accuracy-only panel is recorded under
`results/v31_value_next_iteration_20261011/`. The implementation anchors every
query block to the exact V31 attention-mass budget and allows bounded
Gaussian32 value swaps. Online swap8 was the best 15-item development arm at
9/15 versus control 7/15, but its complete 503-item official audit scored
264/503 versus 268/503 for control (-0.795 pp, exact McNemar p=0.741,
paired-bootstrap 95% CI [-4.97,+3.38] pp). It used 249.86 versus 279.71 mean
denoising forwards; this is an accuracy/audit observation, not a timing gain.

Online swap16 tied the control in development, phase protection and C_gate were
not better, projected full-information scoring inflated calls, and the
V31∩V2 intersection retained too little support and inflated calls. The
offline true full-dimensional-V score likewise did not beat the mass map.
Reject all these arms before timing. The next permitted refinement is a
confidence-gated mass-anchored online swap with a fixed per-query-block budget
and an age/drift-triggered no-swap fallback; require a new paired accuracy gate
before a clean timing run.

## 2026-10-11 — Requested 50/75% follow-up remains accuracy-first

The follow-up campaign is under `results/v31_value_followup_20261011/` with
separate resumable attempts. At the existing s50 budget, AIME official scores
were V2+jcgate 56.67%, mass-gated online swap8 51.11%, and C_gate swap16
53.33%, versus the inherited V31 control 58.89%. AIME swap8 at the reduced
s75 budget scored 52.22%. RULER128K swap8 at s50 scored 86.88 on 104 cells.
The fixed arms realized approximately 46% GLOBAL tile sparsity at s50 and
62% at s75; the thresholded V2+jcgate arm realized 30%, so threshold 0.074 is
not a matched-sparsity setting for that arm. No timing claim is permitted.

The auxiliary quick pool and LongBench-v1 run are diagnostic: the current
generic short/long launcher reports dense physical accounting despite the
requested selector budget. Threshold calibration and a matched rerun are
required before comparing those auxiliary accuracy numbers as sparse methods.

## 2026-10-11 — Full two-regime matrix queued

The complete requested matrix is frozen in
`results/v31_value_matrix_20261011/`: eight methods, two provisional target
regimes, 90 AIME cells, 104 RULER cells, 100 samples for each short benchmark,
and 100 LongBench-v1 samples split evenly across the five requested tasks.
The 144-job queue runs one H100 worker sequentially and persists completion
state. Timing remains paused. Provisional thresholds must be replaced or
accepted only after each receipt's realized physical sparsity is audited.

## 2026-10-11 — Matrix queue retries transient GPU preflight races

The first restart of the full matrix stopped after AIME s75 control shard002
observed the H100 still occupied by the previous vLLM process. No attempt
directory or records were created for that shard, so its failed state was
removed and the persisted queue resumed it. The queue runner now retries a
nonzero return only when no attempt directory exists, waiting up to five
minutes; once an attempt directory exists, the return is preserved as a real
failure. The resumed s75 control shards completed cleanly. This is an
execution-reliability fix and does not change selector behavior or scores.

## 2026-10-11 — Matrix paused for threshold-strategy update

An audit of the provisional full-matrix queue found a builder routing error:
AIME online arms were assigned the long-context thresholds, producing clearly
under-target physical sparsity for V1/V2. Those attempts are retained as
diagnostics and are not publishable comparisons. A corrected queue root was
created with AIME short-threshold routing, then paused at the user's request
before launching the remaining jobs; its partial attempt is preserved and
timing remains paused.

## 2026-10-12 — V2 threshold sweep does not yield one equal-work threshold

- The complete campaign is `results/v31_value_v2_equal_work_20261011/`. The
  unchanged `value_v2_online_preserve_mass` selector was swept at all eleven
  requested thresholds on the original 64-cell development panel. Realized
  GLOBAL work, eligible work, and native calls were non-monotonic with the
  threshold because online reuse and native stopping change the trajectory.
- Work-first calibration selected `tau_total=0.015` and `tau_early=0.021` at
  the common C=20 prefix. No single natural threshold met both the recommended
  total (±2%) and early (±3%) development tolerances, so both named official
  arms were run without adding a quota to V2.
- A fresh current-V31 503-cell control scored 256/503 (50.9%), with
  5,691,974,080 physical GLOBAL kept tiles and 134,521 denoising forwards.
  `v2_work_match_total` (`tau=0.015`) scored 263/503 (52.3%) and +1.392 pp
  paired (bootstrap [-2.187,+4.970] pp; McNemar p=0.5203), but retained
  5,879,477,757 tiles (1.0329x control) and over-allocated C=20 work by 13.29%.
  `v2_work_match_early` (`tau=0.021`) scored 274/503 (54.5%) and +3.579 pp
  paired (bootstrap [0.000,+7.157] pp; McNemar p=0.0630), matched C=20 work
  within 1.19%, but retained only 0.9221x total tiles. These accuracy results
  are descriptive audit evidence, not a noninferiority claim.
- Report physical FA4 consumer tiles, selector discovery/evaluation, native
  forwards, and audit wall time separately. Do not call either arm equal
  end-to-end work or a speedup. The next selector experiment should use a
  fixed-budget mass anchor plus an explicit early-work guard; clean timing
  remains paused.
# 2026-10-12 — V31 cached-statistics partial refresh

- The next selector is a selector-only cached-statistics refresh.  A dense V31
  observation caches raw per-row prefix-tile log-mass and resets ages; every
  two reuse calls refreshes retained QK statistics and combines them with the
  cached discarded support.  The held map produces the current FA4 output and
  a changed map is eligible only on the next call.
- Global top-K and bounded swaps are separate policies.  Bounded swaps use a
  total top-M frontier (`M=160,256,512`) and `B=8`; every query block keeps
  exactly `K=128` KV tiles.  Stable physical tile ids define ties.  The first
  decay arm uses lambda `log(2)/2` and floor `0.25`.
- Value information is a near-mass tie signal only.  C_gate sensitivity is
  likewise a ranking/tie signal and never changes K or SM work.  Strict
  intersections are diagnostics; filled intersections are separately named
  matched-budget variants.  Full-dimensional value omission is offline only.
- A non-finite retained statistic or drift above the frozen operator threshold
  `10,000,000` keeps the current output map and schedules a dense refresh on
  the next call.  The threshold is fixed from operator stress replay and is
  not fitted to target answers.
- The H100 smoke completed after a resource-setting correction and exposed a
  Python-loop selector overhead.  The bounded-swap implementation is now
  tensorized on CUDA; the follow-up smoke reduced audited selector time from
  47.36 s to 4.55 s on the same one-cell trajectory.  These are audit costs,
  not clean timing; matched controls and target scoring remain pending.

## 2026-10-12 — Cached-statistics refresh panel is complete but not promotable

The runnable native matrix is complete under
`results/v31_cached_refresh_20261012/`: 16 arms × 154 cells, with the primary
bounded `M=256` arm in `attempt009` and the remaining 15 arms in `attempt010`.
All records have complete receipts, official subset scoring, matching frozen
source hashes, zero validation errors, zero unexpected LOCAL routing, and zero
timed CUDA captures. The current V31 control scored 53.1% on the 64-cell
LongBench-v2 subset and 54.44% AIME avg@k. Global-top-K variants stayed near
V31's mean denoising count but still exceeded V31 on some cells; bounded swaps
had 103–120 cells with higher denoising counts. No cached arm improves the
LongBench subset control, and none passes the fixed-trajectory promotion gate.

The native panel is therefore complete as an accuracy/operator study, not a
promotion or timing result. Separate online-value-only, full-information,
strict-intersection, and filled-intersection variants remain operator-only
because native map wiring was not frozen. Clean timing remains paused.

## 2026-10-13 — Correct first cached-refresh interpretation before refinement

Source audit confirms that the cached dense layout used a reshape in place of
row/tile transposition; the CUDA bounded no-op branch can clear a retained tile;
the supposedly last-dense cache was mutated by observations; dense counts were
end-state sums, and periodic/progress scheduling overlapped. The first panel's
scores are executed-code measurements, not clean tests of intended policies.
Do not use them to conclusively reject bounded, value-aware or C_gate ideas.
Prior map IoU compares consecutive masks. Three global M arms were equivalent.

The new study preserves historical artifacts and uses an independently derived
opt-in stable path. Parameter selection is operator-only on real trajectories;
no benchmark answers enter the hysteresis/guard grid. Aggregate N must remain
within the predeclared 2% provisional limit on each workload with cap/tail checks.
A single longer problem is not an automatic rejection, and the 154-cell requested
panel is distinct from a later 503-cell expansion. Clean timing remains paused.


## 2026-10-13 — Stable cheap refresh fails the development promotion screen

The corrected 13-arm study completed 2,002 native cells and 52 clean shards,
real matched-state replay, repeated instrumentation invariance, official
scoring and workload-separated paired intervals. Operator selection froze
hysteresis 0, persistence 2, event/cumulative caps 2/8 and a 0.025 row guard
before native scoring. Stable maps reduce churn substantially; this does not
ensure native accuracy or lower N.

Fresh V31 scores 34/64 LongBench and 49/90 AIME (mean N 240.27 / 275.50).
Stable progress s2 scores 31/64 / 49/90 and increases LongBench N 13.15%.
Stable no-progress s8 has the best candidate point accuracy, 35/64 / 55/90,
but N rises 22.29% / 3.04%, N/C rises on LongBench, and the upper tail worsens.
Its accuracy differences have clustered intervals spanning zero. No tested
candidate passes all frozen aggregate/tail/cap/accuracy criteria. Retain V31;
do not expand or launch timing. This is a negative result for these settings,
not a general rejection of stable repair, C_gate or value-aware methods.

All no-progress cheap arms match the no-cheap hold AIME correctness vector,
and AIME GLOBAL sparsity is below 0.004% with K=128. Do not attribute that
AIME gain to cheap re-ranking. Full/Piecewise controls are bitwise identical
on the panel; all-kept FA4 remains a distinct consumer control. Audit selector
overhead, duplicated QK and memory are separate from absent clean timing.
Source: results/v31_cached_refresh_stable_20261013/reports/final_report.md and
its final_complete.json. Failed trajectory/scoring attempts are preserved;
the scoring correction changes only schedule-key interpretation, not policy,
criteria, native generation or official extraction.


## 2026-10-14 — Isolate refresh factors before selecting full LongBench arms

The user questions the reliability of the 64-problem development subset and
requested existing native analysis plus complete operator replay before
choosing 503-problem arms. The source native study remains immutable. Its
8/16 method settings do not support a matched progress-on/off comparison
with cheap refresh: on uses s2, off uses s1/s4/s8. Compute only one-factor
paired contrasts that exist; do not fit unbalanced pooled main effects.

Frozen factor source `be9e23dc` uses the previous operator-only stability
choice unchanged: zero hysteresis, persistence 2, event cap 2, cumulative
cap 8, removal tolerance 0.025. Raw does not activate those constraints.
All 16 operator settings and both held references completed on identical
Q/K/V. Each has the same 570 post-anchor frames and 480 common sparse
comparison frames. CPU NumPy map checks agree on 2,550 refreshes; 26 new
and 38 CUDA/FA4 tests pass. Physical budget, stable caps and actual capture
counter checks pass. Fresh QK/score discrepancies are at most 1.91e-6 /
1.64e-6. This remains conditional on source V31 Q/K/V and progress events,
not a native outcome prediction.

Progress improves common sparse-call operator error by 0.89-1.57%, while
stable reduces churn but has higher error than matched raw. Stable progress
s8 performs zero swaps: each of its 15 nonempty anchor epochs has only one
cheap observation, insufficient for two-event persistence. Frequency alters
effective stable response delay and interacts with dense-refresh resets.
Native stability effects vary by interval and do not establish a general
win; the s8 no-progress advantage over raw is a rescue relative to a weak
raw arm, only +1 correct over V31 on the subset, with N inflation.

Proposal, not launch: four raw/stable x progress-on/off s2 arms, add stable
no-progress s1/s4/s8, retain both held references and native-consumer controls.
The user chooses the 503 scope next. Clean timing remains paused. Complete
sources and report: results/v31_refresh_factor_isolation_20261014/.


## 2026-10-14 — Full503 refresh comparison and current-step extreme baseline

User approved the seven factor-preserving refresh variants, V31 progress and
no-progress hold controls, and an additional no-reuse baseline: current full
V31 qblock-max mass selection at every GLOBAL call, then native sparse FA4
output from that same current mask. The dense observer output is discarded.
No cached mass, carried map or prior-map bonus influences this baseline. Its
extra full QK/PV plus duplicate tail-QK work is counted separately. This is
an accuracy/trajectory extreme, with no clean timing claim. Existing hold
keeps per-canvas initialization and carry; sampler, K=128, LOCAL, prefill
and commits remain fixed. Fresh FULL fix51994/PIECEWISE/all-kept controls
bring the matrix to 13 arms x 503 seed-1 cells. Frozen source 98a37a14, study
results/v31_full503_refresh_20261014/. Code and all inputs are copied/frozen
inside the study before qualification/target generation. Prior paused V2
campaigns and completed cached-refresh studies remain untouched.

## 2026-10-14 — Full503 dense-mode diagnostic and resource wait

The approved 13-arm native study remains frozen at generation source
`98a37a14` in `results/v31_full503_refresh_20261014/`. Stop and preserve the
first PIECEWISE leaf after 18 records: every output hash differs from the
126-record FULL shard, while all 18 PIECEWISE outputs match the earlier valid
dense controls. No scoring or selector conclusion is derived from this
partial comparison. FULL cell 0 repeats exactly at memory utilization 0.85,
so the original 0.80 setting does not explain the discrepancy. The baseline
notes document valid FULL/PIECEWISE free-running differences; qualify the
actual persistent int32 causal-buffer alias during capture and runtime before
resuming the unchanged generation source.

An external H100 worker started during this diagnostic period. Wait for idle
resources and do not terminate or modify it. The qualified resume driver
monitors at 15-minute intervals; failed diagnostic and native leaves remain
immutable. Timing stays paused. The raw/stable selector and observation
modules match the completed independent factorial replay by hash; optional
every-step adapter dispatch and benchmark metadata changes have separate
fresh parity/operator qualification. See `DIAGNOSTIC_PAUSE_20261014.json` and
`qualification/factor_replay_source_audit.json`. This is a pending runtime
qualification, not a completed full503 result.

## 2026-10-14 — Dense causal qualification passed; unchanged full503 resumed

Read-only causal-alias diagnostic attempt006 completed two native FULL cells
with 28,410 metadata checks (four capture and 943 runtime preparation calls),
zero dtype/alias errors, and exact output hash/N/T/C agreement with the ordinary
FULL repeat at memory utilization 0.85. The diagnostic itself used frozen 0.80.
The persistent int32 causal buffer is shared by capture/runtime metadata. The
FULL/PIECEWISE free-running difference does not imply the unfixed causal flag;
cross-mode bitwise equality was never required by this protocol, and valid mode
differences are documented in the baseline notes. Do not infer selector effects
from this partial dense comparison. Receipt: full503 study qualification/
dense_mode_resolution.json and causal_alias_full_attempt006/receipt.json.

The user reconfirmed H100 availability. After the external evaluator exited,
the resource guard admitted this diagnostic at 13:30 UTC following sustained
idleness. Startup succeeded with 11.56 GiB available KV cache; earlier failed
leaves remain intact. At 13:34 UTC coordinator_attempt002 resumed the original
generation source `98a37a14`, reusing the validated 126-cell FULL shard and
starting a new PIECEWISE attempt. All 13 arms, manifests, seeds, native sampler,
source hashes and output-consumer paths remain frozen. Monitor every 15 minutes;
no final target accuracy or clean timing claim exists.

## 2026-10-15 — Publish three separate research directions

- Publish the existing value-aware V1/V2/V3 selectors, V2 threshold studies,
  and cheap cached-refresh work in three distinct integration/reproduction
  documents under `docs/research_week_20261015/`.
- Include the pending chunked online Triton scan, device-side hybrid ranking,
  launcher changes, missing experiment tools and tests. Registration of a
  prototype is not a promotion or a completed native evaluation.
- Export only selected sanitized aggregates with original/exported SHA256s;
  leave frozen runs, private inputs/generations/tensors and live worker state
  local. Keep the separate full503 campaign running under its own protocol,
  the V2 local threshold campaign paused, and clean timing paused.
- Supersede the historical lifecycle-ID early-work interpretation using the
  verified ordinal/visible-canvas correction. Official C=20 deltas are +7.74%
  for tau .015 (50 common items) and +3.07% for tau .021 (45); no exact
  total-plus-early work match is claimed. Entire-run work and scores are intact.


## 2026-10-15 — User requests shard02 boundary and interim official report

Finish the final FULL dense shard02 worker, pause before shard03, and report
13 arms on the same 252 seed-1 LongBench-v2 problems (3,276 cells total).
This explicitly replaces the earlier instruction to continue to all 503 cells.
Suspend only the queue controller while its current native worker finishes;
preserve all completed and failed leaves and require explicit user instruction
to resume. Freeze a separate CPU analysis protocol for shards01/02. Official
scoring, paired problem-cluster intervals and native trajectory metrics apply
to these 252 problems only; do not create a full503 completion marker.

A CPU reporting filename defect was found before any full503 report ran:
the official scorer rejects bare completions.jsonl because it has no arm label.
Use run_<arm>.private.jsonl in the separately recorded root reporter and record
its source hash. The operational post-generation report command now uses that
reporter. Frozen native source bytes, inputs, sampler and all generation paths
are unchanged. This amendment authorizes no additional GPU work or resume.


## 2026-10-15 — Two-shard interim report complete; generation paused

Completed the requested boundary: 13 arms x 252 problems, 26 validated shards,
3,276 officially scored cells, generation source 98a37a14 unchanged. Native
sampler/source/input/runtime and completed-artifact checks pass, with zero budget,
LOCAL-routing, order or request-capture errors. No shard03 launched, all study
workers stopped naturally, and the queue controller terminated after the boundary.
The H100 is idle. Resume requires explicit user instruction; 251 problems per
arm remain. Scoped completion: full503 study reports_shards01_02_attempt001/
partial_complete.json. No full-study final_complete.json exists.

Fresh every-step scores 134/252 versus V31 130/252, mean N -7.76%, but the
accuracy difference interval spans -3.57 to +6.75 pp and N increases on 129
problems. No cheap-refresh arm exceeds V31's observed accuracy. Stable no-progress
s2 leads cheap accuracy at 127/252; N is -4.15%, output length -8.16%, mean N/C
+1.10%, and p95 N rises from 727.15 to 811.65. The four crossed s2 arms show
conditional stability/progress effects, with stability signs reversing between
shards; every accuracy-contrast interval includes zero. Treat these as interim
measurements, not superiority/noninferiority or full503 evidence. Selector audit
cost, native trajectory and physical output-consumer versus observation work
remain separate. Clean timing is intentionally absent. See summary.md and
interpretation.md in the scoped report directory.


## 2026-10-15: Complete only V2 tau=0.021 on LongBench-v2; retain V31 as accuracy reference

The user resumed only the 503-item seed-1 V2 arm. Campaign
`results/v31_v2_tau021_longbench_20261015/` preserves the exact 886-file
execution snapshot and 24 inputs from source `ab05d324`; coordinator/spec
freeze is `910504b8`. Repeated V31/FULL/PIECEWISE/all-kept qualification cells
match all output hashes and N/T/C, allowing reuse of their complete matched
controls. Official scoring and independent source/receipt validation are
complete for all 503 items per arm, with zero invalid/missing/capture/LOCAL
errors. Original artifacts are unchanged.

V2 scores 254/503 (50.50%) versus inherited Yuhan V31 268/503 (53.28%) and
FULL/PIECEWISE dense 247/503 (49.11%); all-kept scores 252/503. The V2-minus-V31
paired accuracy delta is -2.783 pp, 95% bootstrap CI [-6.362,+0.795], exact
McNemar p=0.1654. No accuracy improvement or preservation is established.
V2 native calls fall 11.635% (247.59 versus 280.19/problem), but only 253/503
problems use fewer calls, 247 use more, and three tie. Kept GLOBAL work falls
10.114% (5,243,209,214 versus 5,833,185,760), while GLOBAL sparsity is 82.54%
versus 83.20%. This is an unequal-total-work native trajectory comparison.
Retain per-item and early-survivor-cohort receipts rather than inferring equal
work from sparsity. Selector discovery/selection cost stays separate, and
audit wall time is not clean latency.

All other thresholds, finer sweeps, timing and the separate refresh study
remain paused. The completed 0.021 arm may be referenced in place on an
explicitly authorized future sweep resume. Verified reports and completion:
`summary.md`, `interpretation.md`, `paired_comparisons.json`,
`receipts/independent_verification.json`, and `final_complete.json` in the
campaign above.


## 2026-10-15: Historical RULER128K reporting and source provenance limit

At the user's explicit choice, report the existing 104-item panel rather than
launch a new tau=0.021 run. CPU reaggregation verified 20 completed shards,
520 scored cells and all 104 paired prompt/seed/budget/runtime-geometry bindings
under `results/v31_value_performance_20261010/ruler128k/`. The report is
`results/ruler128k_historical_report_20261015/`; its completion marker certifies
reporting only, not a new native experiment or completion of the originally
planned dense/control family. No GPU generation or paused queue was resumed.

Official scores: V31 86.394, V1 86.154, V2 85.673, V3a 86.298, batch8 81.490.
V1/V2 use tau=0.027. V2 has 612 versus V31 577 native calls, one visible canvas
per item, and 96,830,509 versus 99,178,720 retained GLOBAL tiles. This is +6.066%
calls and -2.368% GLOBAL work, with no observed accuracy gain. The same
92,898,560 full-support-phase tiles dominate both arms. Official RULER uses
fractional target credit; scores are not binary correct/104 accuracy.

One recorded execution-source hash differs across the historical comparison:
`v31_value_kernels.py` is `f9b5dfdd...` for V31 and `192f027f...` for value arms.
The other four recorded source hashes agree. Therefore do not describe this
archive as a freshly verified byte-identical deployment comparison. No completed
dense/all-kept RULER arm was found in this 104-item panel. Literal CUDA launch
counts were not measured; retained attention tiles and logical adapter split-FA4
calls are distinct fields. Existing source records and published summaries
remain unchanged. Clean timing and the separate campaigns stay paused.

## 2026-10-15: Fresh seed42 RULER128K V31/V2 audit does not reproduce shorter V2 trajectories

The user authorized only V31 and exact online preserve-mass V2 at tau=0.021
on the same 104 RULER128K prompts. Freeze/spec commit `5859d086`; both arms
execute the identical qualified `ab05d324` byte snapshot, runtime and model.
Native panel seed42 replaces seed1; the subset, base31, projection rank32/
seed1729, native sampler and GLOBAL-only/LOCAL-dense policy remain fixed.
Eight 26-cell shards plus four qualification cells completed. No historical
generation, differently pinned control, additional threshold or paused queue
was reused. Campaign: `results/v31_v2_ruler128k_seed42_tau021_20261015/`.

V31/V2 official fractional scores are 86.250/85.769, with identical 81/104
full-credit sets. Delta -0.481 points, 13-task-cluster bootstrap 95% interval
[-1.442,0.000]; full-credit McNemar p=1.0. One problem improves, five worsen,
98 tie. The net task-average loss is common-word extraction, 70.00 to 63.75.
Do not interpret equal full-credit counts as equal partial-credit outputs or
the interval as evidence of noninferiority.

V2 has 586 versus 545 calls, +7.52%; both commit one canvas per problem.
Variable tracking alone adds 45 calls (106 versus 61), while all other tasks
combined remove four. Two trajectories add 28 and 10 calls. V2 therefore does
not show the shorter mean trajectory observed on LongBench. Retained GLOBAL
work falls only 1.05% (95,030,781 versus 96,039,360); overall work falls 0.34%.
GLOBAL sparsity is 50.33% versus 46.00%, partly from the longer trajectory's
larger denominator. Full-support phases are 95.7%/94.0% of retained V2/V31
work, limiting savings from smaller held/carried supports.

Independent CPU verification passes for 886 sources, 11 inputs, all 208 score
cells, 104 paired bindings, source/seed/physical/phase invariants and two
qualification repeats per arm. Invalid rows, request CUDA captures and LOCAL
skips are zero. The generic inherited `value_budget_policy` receipt label is
static; the executed `triton_log_mass_online` branch uses tau without a quota.
Selector discovery and evaluation each count 57,019,520 additional rectangles;
recorded audit time is not clean latency. Preserve the completed immutable
attempts, leave timing and other campaigns paused, and report this as a
paired seed on previously examined prompts rather than held-out confirmation
or a clean threshold ablation against the old seed-1 archive.


## 2026-10-15 — Independent value/decision/reuse iteration, diagnostics first

The user authorized the three-direction plan with fixed per-query-tile K and
paused timing. Implement bounded true-mass-neighbor full-V proposals, causal
query-direction error prediction, and separately labeled output reconstruction.
Preserve historical code/results and paused queues. The new plan and source
are frozen at 378e147a; whole-layer replay at 39a56aa0. No exact greedy.

All 36 H100 mathematical/parity checks passed. Independent same-state replay
covers all 620 saved frames, 570 usable frames, 670 verified files and all five
GLOBAL layers. Follow-up sums signed errors through actual O weights across
all 16 heads and both query tiles. Fixed K and capture checks pass. The tested
past-query extrapolator loses to the static predictor on every one of 100
sparse age-1 screened units, despite correct finite-difference derivatives;
do not promote it into accuracy runs. Bounded swap gains are modest and cached
correction gains have harmful tails, so operator error alone does not pass
the decision gate. All-kept short states are excluded from sparse-benefit tables.

Source-frozen last-GLOBAL-layer suffix diagnostics must reproduce native logits
and native trajectories with diagnostics disabled/enabled before their results
are accepted. Extra suffix forwards and privately coupled diagnostic Gumbel
noise are explicitly offline; the latter is not claimed as the compiled
native sampler's random realization. An isolated final-layer intervention
cannot qualify changes at earlier layers. Native accuracy and clean timing
remain unlaunched at this checkpoint.

## 2026-10-15 — Refine stale correction with causal value-direction trust

Whole-layer replay exposes harmful residual tails. The causal coefficient
`clip(1 - <St-S0,D0-S0>/||D0-S0||^2,0,1)` uses selected current output and
cached anchor outputs only. It cuts LongBench >2% max-row harm counts from
26/220 to 0/220 and 25/100 to 3/100 while preserving substantial mean-error
reduction. The norm guard is a conservative ablation. Promote these only to
same-state decision diagnostics; they have no accuracy/call-count result.
Complete scoped evidence is under `v31_value_decision_reuse_20261015/reuse_guard`.

Attempt003's suffix observer allocated new identity outputs across fixed-address
CUDA-graph boundaries and failed suffix parity with 256/256 top-1 mismatches.
Exclude its generation from scientific method comparisons. Attempt004 changes
observers to ordered read-only side effects on original tensors, and adds an
uninstrumented control to both repetitions. This strengthens qualification
instead of relaxing a failed parity threshold. Native accuracy remains gated.

## 2026-10-15 — Eager same-state qualification passes; broaden before accuracy

Attempt006 resolves the observation/compiler problem by an explicit eager
model diagnostic with unchanged native sampler and FA4 paths. Six runs
(uninstrumented, observer-disabled, active; twice) produce identical native
output hashes,117 calls,6 canvases and1438 tokens. Two active repeats each
record12 frames/120 offline suffix calls, no parity failures, unchanged RNG/
adapter counters, resolved graph NONE and zero captures. Source604446fb,
protocol and completed reproducibility receipt are under
`v31_value_decision_reuse_20261015/suffix_qualification_attempt006`.

On that one item, direction-guard KL is0.000920 versus mass0.001306, while
Top1 disagreements are51 versus56 out of3072 row comparisons. Moment merging
has lower KL0.000556 but worse acceptance disagreement16 versus14 rows.
These small, correlated counts are not accuracy evidence. Broad sourcebb2789ca
same-state panels now compare8 LongBench,6 AIME,8 MATH and13 RULER inputs,
selected independently of correctness. One uninstrumented/active pair per
new item follows the completed two-repeat instrument qualification. Every new
pair must again preserve native outputs/N/C/T and exact suffix parity. Added
fixed C_gate row permutation and bounded full-swap plus directional correction.
K remains fixed; no full task-accuracy or clean timing gate has been bypassed.

## 2026-10-15 — First complete multi-item decision panel and native readiness

The six AIME uninstrumented/active pairs preserve native output hashes,N,C,T.
Five requests provide35 sparse frames; one remains all-kept. Mass anchor has
26 top1/16 acceptance disagreements, direction guard24/12, full swaps21/14,
combined20/11. Full C_gate23/15 versus shuffled22/17 does not establish a
causal sensitivity benefit. The same-mask numerical floor is substantial;
these exploratory proxy counts do not establish task-accuracy improvement.
Native promotion waits for all four workload panels and exact-source H100 tests.

Pair admission remains a fixed-K unchanged-anchor batch proposal, with stable
disjoint ranking now performed on the device. A full-V ordered online-risk
kernel removes per-KV-block Python dispatch; its H100 qualification is pending.
Neither optimization is injected into the source-frozen diagnostic worker.

## 2026-10-15 — Complete initial decisions; require actual sparse coverage

The70 native diagnostic trajectories (35 paired items) pass invariance and
exact eager suffix parity. Initial sparse frames:99 LongBench,35 AIME,
14 RULER,zero MATH. The complete MATH job is not sparse-method evidence.
LongBench direction guard reduces top1 disagreements1068→792 and moments
→573; all eight items improve. RULER direction guard reduces24→12 top1
disagreements but raises acceptance disagreements4→8. Initial residual and
moment stop flips delay one dense-reference stop each (LongBench/RULER), not
premature stopping. Do not turn mean KL improvement into an accuracy claim.

Freeze a coverage extension before native promotion: eight unseen MATH indices
with at least12 canvases in prior completed V31 controls, and all14 remaining
RULER vt/cwe items. No correctness filtering; label this purposive exploratory
coverage. The native gate now rejects a workload with no sparse decision
frames. All70 current H100 correctness tests pass; receipt binds every native
refinement and test source, including the optimized full-V online kernel.

## 2026-10-15 — Coverage complete; select native development and cache ablation

Sourcea6f339fe coverage adds22 paired items with unchanged native output/N/C/T
and exact suffix parity. Seven MATH items supply75 sparse frames;14 additional
RULER vt/cwe items supply42. On MATH, mass/direction-guard/moment top1 counts
are107/98/97 and acceptance20/21/31. On additional RULER, counts are27/20/17
and52/34/42. The broad mean-KL gain from moments does not justify ignoring its
MATH acceptance regression. C_gate again does not beat shuffled weights clearly.

Freeze development inclusion to full_swap8, residual_direction_guard,
full_swap8_direction_guard, and raw residual as a mechanistic cache baseline.
The raw baseline is needed to attribute any benefit to the guard; it is not
certified as tail-safe or novel. All changes are restricted to the qualified
last GLOBAL layer. This is promotion to testing, not task-accuracy success.
See `native_inclusion.md` for all panel counts, exclusions and remaining risks.
Four fresh matched controls, actual sparse smoke activation, official scorer
binding and unchanged native sampler are required. Clean timing stays paused.

## 2026-10-15 — Correct inherited sampler metadata before native generation

The pre-launch model-config audit found ambiguous historical metadata:
`confidence:0.1`/`entropy:0.005` were the reverse of the actual pinned model
fields, and `thinking:true` could not describe non-thinking RULER inputs.
The generation code reads model defaults, which are confidence_threshold0.005,
entropy_bound0.1,stability_threshold1,48 steps and temperature0.8→0.4.
No native worker was launched from preparation001; preserve it as superseded.
Preparation002 reads the named defaults directly and binds the config hash.
Thinking/output budgets remain bound to each private input manifest. Selector
settings and inactive Gaussian32 metadata are not sampler settings and are
kept separate. This correction changes metadata, not native decoding behavior.

## 2026-10-15 — Native refinement expansion held for repeatability audit

The added intervention-exposure audit (analysis7f498574) found that inactive
trials in the completed first two AIME shards differ from matched V31:
full_swap8 4/4,direction guard3/3,raw residual5/5,and combined4/4. Inputs,
request RNG seeds,budgets and named decoding settings match. Native002's
`native_noop_precheck/` binds the complete shard records and sanitized counts.
No accuracy result was used to choose this diagnostic. This does not identify
whether the cause is inherent compiled repeatability or refinement integration.

The original smoke gate qualified activation,receipts and scoring but lacked
an exact same-seed repetition check. Hold accuracy interpretation and further
workload expansion; drain the final AIME controls and preserve all attempts.
The new frozen `native_noop_attempt001` (diagnostic coordinator dfd8f65e) will
repeat one identical cell twice per process,using two original V31 processes
and one full-swap process on the unchanged frozen execution source. Native
sampling,K and timing pause remain unchanged. Same-state eager evidence is
separate and is not invalidated by this unresolved compiled execution issue.


### 2026-10-15: Localize original V31 process-repeatability divergence

Native noop diagnostics003 and005 qualify their observers by exact observed/
unobserved repeats within each process. Across original V31 processes, first
sampling-call CUDA/CPU RNG and canvases match, but logits already differ.
Attempt005 has31/256 first-call argmax disagreements. Its embedding/layer0/
self-conditioning parameter and buffer hashes match (30 entries, limited
scope). First prefill and decode layer0 Q/K/V/attention outputs match exactly;
small differences appear by layer1 Q/K/V and amplify thereafter. This narrows
the first observed numerical difference to the intervening model computation,
not to sampling RNG or the first attention operator. It does not identify a
specific kernel. Source60d9f21f analysis and completion markers bind results.

Keep native accuracy interpretation held. Test a fixed cuBLAS workspace as a
single diagnostic runtime factor before attributing the effect to compilation
or MoE; unchanged sampler and compiled model path, two original processes,
observed/unobserved repeat qualification. Preserve failed observer004 and all
completed native panels. Any repaired runtime requires fresh matched controls.

### 2026-10-15: Qualify comparisons within a common compiled engine

The fixed cuBLAS workspace factor did not restore process repeatability.
Attempt007's finer observer captured no matrix-operation Python boundaries
under graph replay; its20 visible autotuner objects cover sampler-side kernels,
not all cached model kernels. No particular runtime defect is established.

Native_interleaved_attempt001 passes both frozen sequences. Engine1's five
V31 controls and four inactive candidates all reproduce the54-call trajectory.
Engine2's five V31 controls all reproduce the101-call trajectory despite
intervening active candidates (102,99,101,98 calls for full swaps, direction
guard, raw residual, combined). This is execution qualification on one
previously examined cell, not an accuracy result. It supports an incremental
comparison within each common engine while leaving cross-process variation
unresolved. All original AIME accuracy results remain interpretation-held.

The replacement panel will use the same frozen input cohorts and four
promoted methods, per-cell V31 control bookends, rotated candidate order, and
fresh independent dense FULL/PIECEWISE/all-kept references. Engine counts are
10 AIME,8 LongBench,10 MATH,13 RULER shards, with equal-size blocks. Report
process-cluster sensitivity alongside problem/task-cluster intervals. Preserve
all prior attempts; use a separately named protocol and source recipe. All
four workload smoke gates (active exposure, control bookends, inactive parity
where observed, exact budgets, scope and scorer binding) precede expansion.
No accuracy, denoising-trajectory benefit, or speedup follows from the single-
cell qualification. Clean timing remains paused.

### 2026-10-16: Retain baseline variability in a replicated comparison

All four process-matched smoke gates passed, but the first AIME accuracy
shard failed one of nine control bookends (426 vs 446 calls, same capped
length). Preserve the failed54-request attempt and its interpretation hold.
The subsequent original-V31-only history diagnostic completes two engines,
three inputs each, six repeats per input. One engine is exact; the other
changes its sixth long-input repetition from395 to393 calls and changes output.
This establishes that value intervention is not necessary for the drift.

Run the predeclared ABBA warmup factor without selecting favorable engines.
Prepare a separately named replicated native design with two engines per cell,
mean-of-two-controls comparisons, reversed candidate order, official repeated
scoring and both problem/task and engine-block uncertainty. Retain all
structurally valid outputs. The old exact-parity study remains held; do not
retroactively declare it valid. See V31_REPLICATED_NATIVE_PLAN_20261016.md.
Same-state evidence, fixed K and unchanged method/sampler contracts remain.
No new accuracy result or clean timing claim is established.

The ABBA warmup factor subsequently completed all four engines:4/18 drifting
bookends with control warmup,2/18 with all-method warmup, all on AIME item10.
Neither restores parity. Do not infer a warmup benefit from these small counts.
The new replicated study uses source b485866c, unchanged method code, and the
all-method policy preselected before these results. Its15 coordinator tests
pass; all four new workload smokes remain a launch gate for accuracy.

### 2026-10-16: Completed replicated AIME gives no joint improvement

All four replicated workload qualifications passed. The complete AIME cohort
then scores15 labels x90 cells with official coverage and independent hash,
repetition arithmetic, mean-N and tile-total verification. V31 is51.111% and
295.300 calls/trial. Full swaps52.222%/301.672, direction guard51.111%/296.911,
raw residual50.556%/296.861, combined51.111%/298.611. All fail the predeclared
joint AIME screen. The full-swap gain changes sign between engine replicates;
its problem-cluster score interval is[-2.778,5.000] percentage points.

The13/180 differing control bookends never change official correctness, but
their mean after-minus-before N is+2.467 (CI[0.194,5.878]). Across engines,
73/90 first-control hashes differ. Do not mistake a small operator improvement
or a single-engine score gain for robust native improvement. Continue the
remaining frozen workloads without retuning or excluding drifting cases.
All four current variants are ineligible for full503 under the joint screen
because AIME mean N is higher; do not relax that rule after seeing results.
Clean timing stays paused. Source b485866c, protocol config09e19e21.

### 2026-10-16: Full-value swaps reduce LongBench calls, accuracy unresolved

Complete replicated LongBench64 gives V3145.703%/251.039 calls and full
swaps46.875%/192.023. The score delta+1.172 points has problem-cluster interval
[-6.250,8.594]; no reliable accuracy gain is established. N drops59.016/trial
(23.51%), with problem interval[-143.250,-3.988] and engine-block interval
[-119.172,-14.945]. Both engine repetitions reduce calls.41/64 cells improve,
but the largest five reductions account for89.69% of the net saving; do not
present the mean reduction as a uniform per-question benefit.

Raw residual and guarded residual score43.750%; their N is327.094 and249.516.
Combined swaps/guard score47.656% but N rises299.438. The operator-error gains
of reconstruction do not establish a better native accuracy/call tradeoff.
Full swaps remain ineligible for the all-workload screen because AIME N rose.
Complete the unchanged remaining workloads. Keep clean timing paused and
report extra discovery work separately from retained consumer tiles.

The complete-cohort correctness/trajectory cross-tab further shows that one
always-wrong capped cell accounts for58.56% of net LongBench call savings:
2549→337 calls and16384→3026 tokens. Both candidate repetitions terminate
natively, both remain wrong, while all four controls hit the length cap.
Twenty-six always-correct cells save38.231 calls on average (17 fewer,8 more,
1 tie). This conditioned subset is descriptive only. Describe the headline
N gain as concentrated tail reduction, not proof of better reasoning.

### 2026-10-16: MATH100 gives small call savings with limited sparse exposure

The complete replicated MATH cohort has15 official labels x100 cells and
passes independent verification. V31 is95.0%/61.468 calls; full swaps95.0%/60.590,
guard95.5%/60.970, raw94.5%/61.145, combined95.0%/60.725. Combined saves0.7425
calls (1.21%); problem interval[-1.5775,-0.0575], engine interval[-1.4325,-0.1500].
There is no score improvement for this arm. Guard adds one correct trial out
of200 and its score interval includes zero. Full swaps' score/N changes reverse
sign across engine repetitions. Only46/200 candidate trials reach a sparse
anchor (45 correction-path trials); do not generalize this mostly all-kept
workload into evidence about broad value routing. One control bookend hash
differs, none in correctness; all100 first-control hashes differ across engines.
Finish RULER under the same protocol. AIME still blocks full503 promotion.

### 2026-10-17: Complete three-direction study; no full503 promotion

RULER completes the frozen replicated campaign. V3186.250/5.240 calls,
full swaps87.308/5.231, guard86.058/5.317, raw86.346/5.375, combined85.962/5.481.
All104 cells x15 score labels pass official coverage and independent arithmetic,
N-C-T,balanced13-task and work checks. Repetitions match exactly for all candidate
scores,output hashes,N/C/T. Full swaps improve two cells and worsen one:
multikey3 gains100 points on one cell; cwe changes+30 and-20. Task-average gain
1.058 has interval[0,3.077]; call reduction0.0096 has interval[-0.0577,0.0481].
This is a narrow signal, not a broad accuracy or speedup result.

All four workloads are complete:5,370 native generation trials on358 fixed
input/seed cells. None passes the unchanged all-workload screen because AIME
mean N rises. Do not launch full503 or relax the rule after seeing results.
Bounded full-value swaps remain the strongest research direction; correction's
large same-state operator gains do not produce a consistent native tradeoff.
The combined method loses swap benefits on LongBench/RULER. Further research
would require a better decision/lifetime admission objective and fresh frozen
validation; this iteration does not establish such a predictor or novelty claim.

Keep GLOBAL layer29 scope, prior examined inputs, runtime variation and extra
QK/PV discovery costs explicit. Timing stays paused. Final source/attempt audit
checks1,099 files,225 attempts,1,710 bound artifacts and5,370 records. Audit002
corrects the independent LOCAL-check field name; all records require the actual
native_local_skipped_tiles field and have zero skips. No generation changed.
GPU is idle, completed/failed attempts preserved, no further queue running.

### 2026-10-17: Publish complete method/setup/statistic and reproduction references

Added the dated README entry and three publication documents for every new
operator,decision and native variant. Earlier V1/V2/V3, threshold/equal-work
and cached-refresh families retain the October15 references and distinct results.
A new stdlib public exporter reproduces all native/diagnostic tables from
numeric evidence, without CUDA or private generations. It validates source-bound
reports/scorer outputs, complete cohorts, unequal repetitions, score arithmetic,
N-C-T/work and zero capture/LOCAL-skip/budget-error receipts. Three integrity
tests protect unequal control counts, required LOCAL field and changed score/work.
No new generation or timing run. Pending public artifacts are published without
upgrading held/partial evidence. Local private/runtime/external exclusions have
explicit inventory/ignore rules; external checkouts and frozen runs stay intact.

## 2026-10-17 — authorized full503 value-method performance study

The user selected full-value swaps and direction-guarded residual for fresh
LongBench-v2 full503 seed42 clean end-to-end evaluation against V31/dense.
The previous failed cross-workload promotion screen is unchanged. New source
ec87d397 uses the exact device backend, with86 passing H100 tests and256
matched saved-state units. Factored pair scoring was slower and changed one
mask, so it is not promoted. Reference selection incurred26 scalar reads and
10 nonzero calls per unit; device ranking/admission removes both, giving about
19% isolated selection savings. Native qualification and latency evidence are
still required. See results/v31_value_e2e_longbench503_20261017/README.md.

Native qualification subsequently passed all eight clean/audit engines and
official smoke scoring (14:09 Hong Kong checkpoint). The actual-state oracle
found no mask or correction-cache mismatch. Clean/audit trajectories can differ;
retain both independently scored passes. Full503 is running under ec87d397.

## 2026-10-17 — Pause full503 and reject continuation of current value methods

The user paused full503 pending a bounded investigation. The coordinator was
stopped before another launch; its active audit PIECEWISE shard003 finished
naturally and was finalized with frozen validation rules. All17 completed jobs,
private generations, attempts and source/protocol identities are preserved.
The guarded resume requires explicit new user authorization. Parent full503
is incomplete; its completion marker is absent.

The committed staged plan and completed evidence are under
results/v31_value_investigation_20261017/attempt001/. Independent verifier
c8feb508 binds CPU analysis, four crossed engines, one exploratory trace,
saved-state profiling and official scoring. Four tests pass;100 new measured
requests and25 warmups stay within45.55 conservative GPU minutes. GPU is idle.

Neither current method passes the joint accuracy/latency objective. On clean64
seed42, V31 scores30/64 at8.914s/request, swaps29/64 at14.242s, residual30/64
at11.420s. Accuracy intervals include zero. Previous savings and current
losses have large tail contributions; removing tails is descriptive only.
The crossed two-input experiment establishes seed-dependent swap behavior
with identical reference/device outputs in16/16 pairs. Residual has two audit
backend discrepancies of opposite signs; the final trace does not reproduce
them, so their cause remains unresolved.

The residual trace demonstrates continuous self-conditioning divergence before
sampled-token/support divergence and later changed RNG consumption. Better
saved-state operator error is therefore insufficient as an admission objective.
It does not prove lower current dense error caused the observed wrong answer.
Graphing the unchanged selector math passes64 saved units and reduces launch
cost, but duplicate QK/full-PV and pair evaluation still prevent a demonstrated
latency benefit. The graph is diagnostic only; no production variant changed.

No-go for resuming either current full503 arm. For swaps, a future complete
observation implementation would first need a source-qualified engineering
gate near/below70ms on representative states, then a predeclared multi-seed
native accuracy/latency screen. This is an optimistic allowance, not a speedup
claim. Directional residual needs a decision objective redesign before more
accuracy work. No further experiment is queued; full503 remains paused.


## 2026-10-18 — Qualify a bounded refresh-output/support factorial

- User authorized a new runtime-headroom and 2x2 diagnostic under a7200s GPU
  reservation cap; original paused campaigns remain paused. Frozen source6aab8632,
  plan docs/REFRESH_DIAGNOSTIC_PLAN_20261018.md, attempt
  results/v31_refresh_diagnostic_20261018/attempt001. All46 CPU tests pass.
- The six measured qualification runs on metadata-selected LongBench index422,
  seed42 match all pre-event fingerprints. Dense/fresh reproduces both V31
  controls exactly; current output and subsequent support are separated across
  all five GLOBAL layers, with no added native forwards or RNG consumption.
- Only V31/dense_fresh is correct in this one-item qualification. Dense/held
  reaches the unchanged output limit; both sparse-output branches use fewer
  calls but are wrong. Do not treat fewer calls as either quality or clean-speed
  evidence. No aggregate necessity or noninferiority claim follows.
- Qualification used471.963 GPU-reservation seconds. Runtime headroom is a
  separate clean/profile phase; the larger panel remains subject to the frozen
  budget and gates. See qualification/summary.md and native completion receipt.

## 2026-10-18 — Preserve profiling failure and recover with explicit provenance

Attempt001 completed qualification and all 20 clean headroom requests, then
engine006 failed before any request because the profiling hook accessed an
uninitialized phase during model startup. Preserve the failed attempt and its
70.189-second reservation. The total charged reservation is 1,521.995 seconds.
The repair makes inactive hooks pass through directly and adds startup tests.

Use a new committed-source successor with explicit, hash-validated references
to the five completed engines. Their original source/protocol identities stay
visible. Only profiling and coordinator/report tooling change; active native
and factorial code must remain byte-identical. The recovery addendum assigns
300 seconds of the existing reserve to headroom, with the 7,200-second total
and 3,900-second factorial limits unchanged. All attempts share one budget
ledger. No result or missing cell is imputed and no old full503 work resumes.

The clean controls demonstrate why consumer and trajectory controls are needed:
FULL and PIECEWISE differ in N on both selected inputs; all-kept FA4 also flips
the 41K answer relative to both. Fixed16's faster 41K request is incorrect while
dynamic V31 is correct. These observations prevent promotion from timing alone;
they do not establish benchmark-level accuracy differences.

The first recovery preparation (attempt002, source 35e2e9bc) failed its parent
campaign check before protocol freeze or GPU launch. The pool-copy loop had
shadowed the requested parent variable. Preserve this CPU-only failure, correct
the parameter and test the real preparation path for both ordinary and successor
cases. Attempt003 is a new preparation under the same recovery contract and
budgets; it references attempt001's completed engines directly.

## 2026-10-18 — Complete the bounded first-refresh factorial

Attempt003 source db755c43 completed all288 measured requests:48 six-arm groups,
eight LongBench questions and four RULER questions, two seeds and two engines.
All groups reached the eligible event; all-six recorded prefixes match. Current
output and future support separate as intended across five GLOBAL layers, with
fixedK, unchanged LOCAL scope/RNG/native-call counts and zero measured captures.
Read factorial_analysis/attempt001/mechanism_review.md for the qualified gates.

The current-output main N effect is+5.54%, but its conditional signs depend on
seed and question tails; extra calls sometimes accompany beneficial answers.
Future-support removal has a+12.88% main N effect, with stronger provisional
evidence under sparse current output. This is a one-event exploratory mechanism
screen, not a cheap-selector evaluation or deployable timing result. Technical
repeats are not independent accuracy observations.

Two LongBench A/A bookends differ in output and N (maximum9 calls), and one
sparse/fresh same-arm repeat differs by33 calls. Official scores repeat, and
RULER repeats exactly. Recorded-prefix equality is not a cloned full-engine
checkpoint; full self-conditioning is recorded only at the first post-event
state. The source audit identifies unrecorded layout/auxiliary/resolved-kernel
configuration inputs, without establishing the cause of variability. Preserve
these cases; causal promotion remains unresolved under the frozen A/A rule.

All clean timing controls completed, but all six Python-instrumented profile
requests differ from their clean trajectories. Progress refresh occupies about
1.5% of profiled request spans on the selected inputs, which is descriptive and
cannot establish a clean critical-path bound. The all-kept profile was skipped
under the headroom phase cap. A single external original-clean-worker trace uses
at most the existing600-second reserve; no original campaign is resumed.

## 2026-10-18 — Close bounded refresh execution without method promotion

The one-shot external trace (runner 2f5687d4, original worker 6aab8632) completed
under its 600-second reserve. All eight measured requests and both explicit
warmups reproduce the clean outputs, trajectories and native counters exactly.
A unique source-consistent synchronization alignment qualifies request/prefill
windows, with no GPU activity crossing boundaries. Independent parity and full
SQLite-summary recomputation pass. Monitored JIT warnings precede measurement;
zero new request-time graph captures and unchanged original caches are verified.

Dynamic-arm attention-named decode GPU activity is about 1.043/1.099 seconds on
the two inputs, while traced prefill accounts for 12.25%/44.27% of request time.
These heuristic activity categories do not isolate refresh, selection or commit,
and are not removable critical-path costs. The trace incurs overhead; it is not
clean timing. Thus the >=10% incremental refresh-benefit gate remains unresolved.
No batching or alternate-model benefit was tested.

Close execution at 5423.862923 GPU-reservation seconds (90.40 minutes), including
failures, warmups and external processing. All reservations are finalized and
GPU idle was verified. All 288 factorial and 20 clean measurements completed;
the all-kept profile remains missing, so the overall attempt stays partial.
No additional GPU work or full503 continuation is queued. The completed
factorial and external trace are recorded as diagnostic subpanels only.

Prioritize a bounded native-operator repeatability check and parity-preserving
refresh-phase attribution before a new method sweep. Future-support maintenance
is the provisional algorithmic lead if runtime headroom qualifies; neither dense
current-output necessity nor cheap refresh accuracy/latency is established.
Use answer quality, native decisions and physical work together, since fewer
calls can accompany a worse answer. See the consolidated analysis at
results/v31_refresh_diagnostic_20261018/analysis/attempt001/summary.md.

## 2026-10-18 — Numerical sample passes; measured refresh opportunity is too small

Completed the separately authorized 2700-second follow-up under native source
6aab8632, capture/NVTX source 62ae618b and recovered CPU replay source 9d864986.
Six first-refresh captures (three unique inputs) and 192 measured automatic-split
operator replays match exactly for output, observation z, active partial outputs
and partial LSE. Layout, input, RNG and recorded configuration checks pass in two
independent processes. The recaptured 70K event has the old geometry but different
Q/K/V bytes; this does not explain or erase the old full-engine control drift.

All eight clean and eight NVTX-measured requests reproduce the original clean
outputs/trajectories/counters. Qualified request windows, full attention scope
counts, zero ambiguous launch attribution and an independent 165-group arithmetic
reproduction support phase-specific cost accounting. No monitored runtime JIT
occurs after warmup and no measured request captures a new CUDA graph.

Dynamic V31's progress-refresh CPU-plus-GPU deletion screen is 2.97%/2.44% of
clean request W at 41K/112K. Even free replacement of bootstrap, initialization,
refresh and GLOBAL commit attention gives 8.14%/7.92%. Adding held/carried KV-buffer
upkeep without double counting gives 10.04%/9.13%, before replacement costs. These
are deliberately generous fixed-trajectory screens, not measured savings or
universal algorithmic bounds. The 41K extended ceiling leaves only about 3.5ms
per request beyond the 10% bar. No credible >=10% net opportunity is established.

Do not start another cheap-refresh selector sweep in these measured settings.
First qualify runtime margin in repeated sparse execution or a feasible long-
output/concurrency/model regime. Different trajectories and workloads require
new measurements. Preserve V31/fixed16 as controls; this result does not promote
fixed16 from a faster but incorrect answer or revive refresh-timing novelty.

Preserve two unstarted original replay leaves, the correctly bootstrapped but
CPU-slow partial replay, and its explicit CPU-only repair. Preserve the capture
index description correction (329 is36K; runtime339 is41K). Total reservation
1334.421052s=22.24min, within45min; all reservations closed and GPU idle. No selector
or older full503 continuation. Full report:
results/v31_refresh_repeatability_20261018/analysis/attempt001/summary.md.

## HumanEval164 K256 completed; separate audit and clean evidence (2026-10-19 Hong Kong)

User authorized a new HumanEval campaign, not an older LongBench resume.
Native source20e6c0be, protocol7b81c845fdce07743d3ed5dd91c4b6b4a54640e071b594ef7f690d6f400bd4d5,
results/humaneval_value_k256_20261018/attempt001. All164 tasks, seed42,
thinking on/off, fixed native output8192, V31/V2/V3a/full swaps/directional
residual and FULL/PIECEWISE/all-kept controls. K256 is four prefix blocks;
V2 is a variable threshold, calibrated on first-canvas audit work only.
V2/V3a Gaussian32 cover all GLOBAL layers; full-value modifications stay at29.
LOCAL remains dense. All58 engines completed without structural failures;
96 H100 tests,328 canonical controls and5,904 independent official rescores pass.

Clean thinking-on correct159/155/160/160/159/158 for V31/V2/V3a/swaps/guard/
dense FULL, with mean N51.787/56.537/49.774/50.232/52.793/48.104 and
W1.16967/1.32367/1.15001/1.83676/1.31692/0.95358 seconds. Thinking-off
correct155/154/154/154/154/157, N10.280/10.677/9.335/10.073/10.055/10.335,
W0.24978/0.25614/0.23545/0.30871/0.25756/0.22114. V3a is the closest clean
point, but both latency intervals include1 and its accuracy intervals include0.
All sparse arms are slower than dense FULL. No joint improvement is promoted.

Audit trajectories differ from clean even in dense controls; accuracy rankings
and call differences change across passes. Keep complete per-pass results.
Do not interpret audit masks as clean masks. First-canvas audit thresholds
0.119043883153/0.144224957031 match GLOBAL sparsity within0.085/0.115pp,
but transfer to clean is unverified. Whole-trajectory GLOBAL sparsity for V2
is29.98/8.37% versus V31 48.17/14.24%; first-canvas matching is not total-work
matching. The divergence cause is unlocalized. No additional GPU trial is queued.

GPU engine reservation15,032.143s; no measured captures, LOCAL skips or fixed-K
budget errors. Preserve all calibration and qualification outputs privately.
Report: analysis/attempt001/summary.md, source and final verification receipts.
Older full503 and refresh campaigns stay paused; legacy STATE.json is unchanged.

## Freeze V31 budget failure-map diagnostic (2026-10-19 Hong Kong)

User authorized the three-stage plan and bounded execution. Follow
`docs/V31_FAILURE_MAP_PLAN_20261019.md`. The14,400-second cap includes all
GPU startup, warmups and failures and has independent phase limits. Select16
LongBench development questions by metadata hash before generation; map
K8192/4096/2048 with unchanged native decoding and corrected dense controls.
Promote only same-type failures on both screening seeds; confirm against all
three dense consumers on two new seeds in two processes. Do not relax gates.
At most four confirmed cases enter an audit-only first-held-call output/support
factorial with same K, native prefix checks, V31 bookends and a sham. This
identifies possible repair mechanisms; it is not a deployable selector or
held-out quality claim. Older paused studies are not resumed.

## Qualify and preserve V31 failure-map continuations (2026-10-19)

Native source5dcade2c and protocol0ca7a002319049af7f0a7b379647ddca576af676909aa702ea78c0d9c31cb7e4
remain unchanged. All six qualification families passed. The cold first engine
used344.047s; original qualification stopped at774.110s under its predeclared
180s launch gate. Addendum71109d5b used650.094s of the existing recovery reserve
for missing dense families; no budget borrowing or expansion. Preserve attempt001.

An absolute-path invocation correction in77956613 preserves a zero-record,
returncode2 screen launch in attempt002, charging1.001s. Attempt003 carries
verified qualifications and identical protocol/source/inputs. Native generation
restarts only in new leaves; no completed experiment is rerun. This is an
orchestration correction, not a new selector or scientific protocol.

Qualification bookends show output/call drift on one of two inputs at K4096
and K2048, without score drift; K8192 matches. This does not diagnose clean
repeatability or justify a quality claim. Keep the frozen clean bookends,
new-seed/process replication gates, and common-prefix/sham checks for repairs.

## V31 budget screen completed without promoted failures (2026-10-19)

Native5dcade2c, analysis7cff0c2f, protocol0ca7a002319049af7f0a7b379647ddca576af676909aa702ea78c0d9c31cb7e4.
All320 screen requests and20 qualification requests complete;340 official
rescores and376 record checks agree. Frozen same-type two-seed candidates are
zero at all three budgets. Stop before confirmation/repair; no gate relaxation
or selector trial. The completed diagnostic is not a global noninferiority claim.

The important control result is all-kept meanN203.31 versus FULL332.66 and
V31K8192 201.41. Preserve consumer-path/output-length confounding. K2048 relative
to all-kept has−3.125pp accuracy and+12.74% N/C, with intervals including no
difference. Retain this exploratory regime and the mixed-type question462 case
for independent follow-up under a new frozen endpoint. Do not call them
confirmed failures or repair evidence. K4096 is a strong fixed-budget reference
for any future selector; fixed16 remains an explicit comparator.

Five of96 bookend pairs change output/calls and one changes score. All six screen
engines have one post-warmup fused-MoE JIT warning. Report raw times with this
limit and make no qualified warm-speedup claim. No measured graph captures,
fixed-K/tail violations or LOCAL skips. Total5355.761 seconds within14400;
GPU idle, older campaigns paused. Complete report: results/v31_failure_map_20261019/attempt003/summary.md.
Sanitized export: publication/attempt002; earlier qualification publication is
unchanged. MAGE's static unmasking and SparseD's early-dense protection remain
prior art; adaptive convergence is a research question requiring a demonstrated
failure mechanism, not established novelty by naming a new selector.

## Qualify compiler numerics before HumanEval K256/K128 (2026-10-19)

Investigation results/humaneval_reproducibility_20261019/attempt001 preserves
the original K256 study and both older LongBench pauses. Same-process audit
interventions agree while independent native processes drift. The reproduced
same-input operator contrast (evidence582bc68d) changes only R0_BLOCK512/1024
and reproduces the recorded fused-normalization output differences. It establishes
one numerical mechanism, not complete end-to-end repair or a selector advantage.
Read docs/HUMANEVAL_REDUCTION_MECHANISM_20261019.md for observer exclusions.

Require actual selected-kernel receipts, not an environment-variable claim:
TORCHINDUCTOR_DETERMINISTIC=1 alone still receipts40 nondeterministic kernels.
The next named runtime variant explicitly binds deterministic compiler options
to vLLM and the separately compiled native sampler. Sourceb59cd177 fails closed
on missing/ineffective receipts or changed graph mode. It preserves native sampler
formulas and selector budgets. Independent processes, audit/clean equivalence
and both thinking modes remain gates before full generation or latency claims.
No full matrix is launched while qualification fails; no accuracy-based tuning
or relaxed reproducibility criterion is authorized by diagnostic progress.

## HumanEval baseline numerics qualified; corrected panels released (2026-10-19)

Qualified source10341ab2 explicitly binds deterministic options to the model and
the unchanged native compiled helper callables. Actual53/53 kernel receipts pass.
Horizontal combo fusion/benchmarking are disabled; retain that policy identity
and matched native graph/FA4 controls when measuring latency. The environment-only
and model-only failures remain diagnostics, not successful runtime variants.

Two independent unobserved FULL engines match12/12 output/N/C/T pairs. Eleven
further dense/V31 engines, both thinking modes, pass all declared pre/post
sampler-state, valid-history, emission and RNG comparisons, including same-mode,
audit/clean and bookend contrasts. Baseline marker:
results/humaneval_reproducibility_20261019/attempt001/qualification/attempt001/baseline_runtime_qualified.json.
This is a six-question baseline qualification, not a full accuracy result.

H100 preflight passes122 checks at both prefix budgets; two additional CPU
reporting tests reject population/trajectory mismatches without requiring
different methods to agree. K256 execution10a222c6 is frozen in a new study;
work-only calibration precedes method qualification and full generation. Its
CPU output-metadata telemetry records emission intervals without new device
operations. K128 is gated on independently sealed K256 completion and fresh
threshold calibration. Keep original panels and older pauses intact. Diagnosis
10477.365s, preflight31.295s; the43200s shared ceiling and phase caps are unchanged.

## Residual-specific qualification failure holds both full matrices (2026-10-19)

In corrected K256 protocol0faecb13, all seven other methods match audit/clean
output/N/C/T/intervals on the12 thinking-on qualification cases. Direction-guarded
residual differs on question129,seed43: auditN167/T3295, cleanN171/T3302; final
emission interval6/10, preceding12 intervals equal. No first internal divergence
has been located yet. Exact first12 intervals do not prove identical earlier
tokens or internal states. This is not sampling-noise evidence or qualified
residual reproducibility. The six-question baseline diagnostic stays valid.

Finish the active thinking-off work-calibration job naturally (332 requests),
then halt the owned controller before another GPU launch. Preserve its closed
reservation and all attempt artifacts. Hold K128 followup; no full matrix starts
and no gate is relaxed. A new bounded diagnostic freezes both pass-specific
prefixes plus observed/unobserved residual repeats, with production-cache and
native full sampler fingerprints. Exclude independent oracle work from the
production-cache trace. Native formulas/budgets remain fixed; diagnostic copies
are not latency evidence. Initial ceiling1500s charges existing phasek256,
without expanding total43200s or borrowing from other phase caps.

## Residual trace pair is inconclusive; broaden the remaining variation (2026-10-19)

The two bounded engines (370.783/360.297s) qualify their residual observation:
both unobserved/observed/unobserved bookends agree. All184 sampler calls and all
production residual/cache fingerprints agree across passes, reproducing the
earlier clean result. The original residual difference was not captured.
Independent unobserved prefix comparisons change the audit residual case,
clean measured V31 question129,seed43 and V3a question116,seed42, plus a clean
full-swap warmup. Preserve all contrasts. The earlier baseline diagnostic is
complete within its declared cohort/context; mixed-method reproducibility is
unresolved despite actual deterministic Inductor kernel metadata.

Next freeze two identical clean mixed-prefix engines with per-arm bookends.
An integer-only two-seed128-bit all-logit fingerprint supplements the full
sampler observer. Three H100 tests compare an independent NumPy oracle, repeats
and a tail bit change, covering partial and multistage reductions. This is a
noncryptographic first-divergence locator, never equality or root-cause proof.
Any detected change needs actual tensor comparison/replay. Keep native formulas,
both full matrices and K128 hold unchanged; no compiler/library flag is promoted
without evidence. The bounded stage still charges existing phasek256.

## Full-cohort traces locate remaining differences before sampler updates (2026-10-19)

Mixed trace attempt002 completes877.086/867.093s. Two of72 independent observed
method/case contrasts differ: V3a116/42 at raw-logit input to call229, and V31
control-after116/43 at call128 (zero-based). Both have step5/11, valid canvas256,
and encoder_phase=False. Prior complete sampler/logit records match; the first
changed before-field is logits, with unchanged default CPU/CUDA RNG hashes.
This bounds the recorded change upstream of the sampler update. It does not
identify an attention, MLP, cache or selector operator yet.

Both engines fail some observed/unobserved trajectory checks. Preserve the
instrumentation limit and all native repeats; do not promote a repair or release
full accuracy. Next freeze attention/map/cache/progress fingerprints on only
those two cases, with identical original prefixes and unobserved repeats.
Observer imports follow native mask-fix setup and wrap the already patched
adapter path; output buffers are read only after their native forward. The
integer fingerprint implementation remains source-tested; tensor proof/replay
must follow a localized change. Two750s reservations charge existing phasek256;
no budget expansion. Existing43200s total and both campaign holds persist.

## Preserve observation/context negatives; test fixed BLAS workspace (2026-10-20 Hong Kong)

Attention attempt003 has matching per-layer/progress/cache/map/output and full
sampler traces with30-layer coverage, at525.730/500.678s. The original fault did
not recur, so no operator is localized by those matching traces. One-engine
crossover510.626s has first unobserved V3aN274/C20/T5089 and final unobserved
N272/C19/T4787; all four traced conditions match the latter. A V31 bookend pair
also differs. This excludes a simple tracing-only explanation, not every
timing/context mechanism. Retain failed observation checks.

Native FA4/selector definedness screen passes4 checks in22.915s. NaN-prefilled
observation outputs match reference/native outputs, and native-dimension scratch
poisoning, canaries, growth/shrink and returned-map ownership pass. Do not infer
global memory/race correctness from this bounded negative. A controller binding
failure before worker launch is preserved separately and charged a conservative
36.299s wall upper bound; active GPU/model work was zero in that attempt.

Sourceb13808d4 freezes a one-factor fixed-BLAS-workspace diagnostic, without a
Torch algorithm-guard, memory-fill, sampler, selector or graph-mode change.
Require actual configured bytes in the exit receipt. Two1000s full-cohort jobs
charge existing phasek256. This is a diagnostic candidate, not a promoted cause
or repair. Both full matrices and K128 hold remain; no accuracy or speed claim
is released. All caps and total43200s remain unchanged.

## Fixed workspace is insufficient; isolate guard compatibility (2026-10-19 UTC)

Attempt005's effective33554432-byte cuBLAS workspace does not eliminate native
variation: V2 question145,seed42 first changes raw logits at call529 and ends at
N586/591. Guarded definedness attempt003 passes4 operator checks. Native guard
attempt006 stops during warmup,95.009s, before saved question records. Its actual
failure is a BF16 source/FP32 destination indexed-assignment dtype error; later
missing-receipt errors are consequences of initialization not completing.

Pinned Inductor index_put_impl_ returns through its deterministic fallback before
the destination-dtype conversion present in ordinary lowering. Generated native
code passes BF16 soft embeddings into FP32 self-conditioning storage. Freeze a
bounded operator regression and narrow process-local compiler conversion adapter,
requiring an actual unpatched failure and exact explicit-cast reference match.
Preserve native Python helper identity. The compatibility fix is not yet a cause
or repair for the earlier intermittent model-logit divergence. Fresh compiler
cache namespaces are mandatory for any later adapter-enabled native attempt.
No full accuracy run is released; existing resource caps and holds persist.

## Guard compatibility succeeds, native repeatability still fails (2026-10-19 UTC)

The indexed-assignment operator regression passes, charging7.082s. Its narrow
compiler adapter retains native Python helper identity. Guarded native attempt007
completes997.189/897.178s, actual guard=True/fill=False/32MiB cuBLAS,42/42 recorded
kernels deterministic. All72 fully observed independent trajectories agree.
Unobserved repeats still fail1/72 and3/72, across V2, V31 and residual. Reject the
guard as a qualified repair. Do not claim observation alone is the cause.

Recorded source/name/config entries match across earlier failing engine pairs:
37 unique entries in each pair for attempts002/003/005, with no selected-config
differences. Next compare native graph boundaries and before-sampler logits with
asynchronous fingerprints, avoiding full observer per-step CPU tensor copies.
Two158-request engines include80 full-observed,72 light-observed,6 pure native
requests, with independent and within-engine contrasts. Keep native dispatch,
outputs, sampler and methods unchanged; disclose partial activation argument
scope and possible padded storage differences. A localized hash difference still
requires actual tensor capture and exact-input operator replay.

Five source-bound CPU tests pass; no CUDA/model operation. Two1400s reservations
charge existing phasek256, no total/phase expansion. Full matrices remain gated.
The adapter metadata source hash originally unwrapped functools.wraps to the
old fallback; immutable complete-file bindings are the actual source authority.
Current code fingerprints its code object instead, CPU-checked; no mathematical
change or rewrite of old qualification artifacts.

## Scalar diagnostic coverage and observer interpretation correction (2026-10-19 UTC)

Graph attempt008 stops165.015s on a zero-dimensional BF16 argument in diagnostic
fingerprinting. Preserve it, flatten diagnostic scalar views and zero-pad copied
byte extents to4 without changing native inputs or existing fingerprint kernels.
Six source-bound CPU checks pass10.939s, including scalar BF16/bool/byte cases.
Attempt009 is the new immutable native retry; phase/total caps remain unchanged.

Correct earlier shorthand about full sampler tracing's per-step CPU copies:
trajectory_worker retains GPU snapshots and hashes them on CPU at request finish.
Residual cache tracing separately does CPU copies inside residual forwards.
Graph-only mode avoids full snapshots and generator-state reads but changes GPU
work and allocation/lifetime. See HUMANEVAL_OBSERVER_SEMANTICS_20261019.md.
These are exact source distinctions, not a proved race/synchronization cause.

## Preserve partial graph evidence; optimize observation before continuation (2026-10-19 UTC)

Attempt009 expires1403.290s,113/158 rows. All33 completed seed42 full/light
contrasts match raw logits and native outputs/trajectories. Seed43 light cases,
pure repeats, second engine and exit compiler inventory are absent. The partial
analyzer verifies every failed-marker/source/file binding and refuses technical
qualification or full accuracy. Absence of later contrasts is never agreement.

Runtime-length checksum kernels and batched tiny-word CPU drain pass the final
12-check CPU/H100 preflight in13.898s. It includes independent NumPy/static
agreement, repetition, tail bit, input preservation, actual CUDA unsigned high
bits and seven wrapper/scalar/drain checks. Record one dynamic words/one fold
variant on tested sizes; no inference-speed or native-equivalence claim follows.
Earlier computational preflights remain preserved; final source/metadata gating
uses attempt003. No native selector/sampler/graph formula changes.

Explicit allocation_addendum002 reassigns3600s from unused K128 capacity to
execution continuation/K256:10800/19800/12600, same43200s total. All old limits,
ledgers, receipts and scientific gates remain. Attempt010 freezes two1500s
158-request engines after the combined checks. It is still a diagnostic; a
matching bounded trace does not repair prior native failures. No full matrix
or historical campaign resumes from this stage alone.

## Localize the remaining HumanEval drift before an operator claim (2026-10-19 UTC)

Attempt010 expires1503.675s at132/158 public rows. Of52 completed full/light
contrasts, two q129/seed42 cases differ in raw logits. The first changed graph
input is layer29's BF16 attention output before wrapper30; earlier recorded
boundaries match. Full swaps changes logits at100 without changing native
N/C/T/output; direction residual changes at154 and N153/159,T3168/3182/output.
These partial hashes do not establish equality of actual masks, paged KV,
cached moments or correction state. Pure repeats/engine2/inventory are absent.

Freeze a smaller two750s,84-request capture after exact-source CPU preflight.
Keep the original80-request prefix and only two q129/42 targeted probe/pure
contrasts. Observe actual FA4 operands/partials, merge, moments and cache at29;
read write-only outputs only after native return and call every original once.
Private raw operands support the next exact-input replay. No sampler/selector
change, qualification relaxation, full matrix release or total budget increase.
Plan: docs/HUMANEVAL_LAST_GLOBAL_CAPTURE_PLAN_20261019.md.

## Capture before changing the FA4 observation kernel (2026-10-19 UTC)

Source666f54a2 native013 engine1 completes84 requests610.873s. Full/layer-only
swaps and residual repeats match native metrics; pure swaps changes N156/187,
C13/16,T3307/3981, whereas residual pure repeats match. Complete captured
operands at the earlier changes100/154 match in this engine; the exact old
operator discrepancy was not reproduced by adding the target capture.

Both call100 swaps and154 residual are observing_dense_fwd anchors with
contiguous full KV, num_splits=0, pack_gqa=False, causal=True/dynamic=False.
These anchor outputs precede swaps or residual correction. This is useful
localization, not proof of an automatic-split defect. Prepare an exact-input
operator replay after engine2 closes: automatic/single-split, observing/plain,
freed FP32 scratch zero/finite/NaN factors; sixteen repeats, max240s. Compare
actual outputs to captured bytes and a separate FP64 oracle, record actual
kernel configuration and input preservation. All-stable replay is a negative.
No silent numerical-policy promotion or release of full accuracy follows.

Capture wrappers passed4 CPU checks10.771s. Operand restoration passed4 CPU
checks1.933s. Final comparison distinguishes logical used KV/active lists from
physical translation/padding and must pass its exact-source updated preflight.
011/012 never launched on GPU and remain immutable preparation/supersession
records. Plan: HUMANEVAL_OBSERVE_OPERAND_REPLAY_PLAN_20261019.md.

## Isolate the remaining numerical failure to observing FA4 overlap (2026-10-19 UTC)

Completed same-input replay00221.870s finds one BF16 output change in single-
split observing FA4 at K3532; automatic16-split and poisoned freed-scratch factors
are stable in that small screen. The controlled followup uses8192 calls, two
independent processes and reversed factor order (55.959/50.147s). On K3532,
observing/overlap=True varies4/510 automatic and4/510 single-split comparisons.
All2048 observing/overlap=False calls are stable, as are all4096 plain calls.
Attention-mass bytes match native for every observing call; Q/K/V are preserved.
First automatic change is2322 BF16 elements, one head/query64 tile,max0.0625.
This demonstrates an operator numerical failure, not a selector advantage or
score bug. Exact instruction-level mechanism remains unproved. Full report:
results/humaneval_fa4_overlap_screen_20261019/attempt001/publication/attempt001/.

Qualify the smallest supported correction: disable intra-warp-group overlap
only for mass-observing FA4, leaving plain arguments and native sampler intact.
Four source-bound CPU checks pass4.606s. Per-request class-level receipt capture
survives shared-worker rebinding. Attempt014's validator field-path mistake
stops after one valid warmup160.381s; preserve it as harness failure. Two new
source-bound regressions pass0.382s. Fresh015 source d62691b2 uses two1000s,
152-request engines, observed versus pure72 cases, independent seeds42/43.
Both full matrices stay gated. Native qualification must precede corrected
audit/clean/control qualification, calibration and official-scored full runs.
No silent slower-mode performance claim, budget expansion or old-campaign resume.


## 2026-10-19 — Qualify observing-only FA4 correction before corrected HumanEval panels

Native attempt015 (`d62691b2`, protocol `5163cde0`) completes both independent
152-request engines. Strict qualification passes all 72 complete sampler/cache
trace comparisons across processes and observed/pure native output and trajectory
comparisons; no warmup changes. The certificate binds the qualified helper SHA
`f13970b2`, all leaf markers and analysis hashes. This is bounded diagnostic
qualification, not full164 audit/clean or latency qualification. The earlier
operator factorial supports the observing-only non-overlap correction; the exact
instruction-level hazard remains unproved.

Freeze corrected K256 (`55370024`) and K128 (`187719fc`) from deploy `435511e4`.
Use all164 questions, seed42, both thinking settings, unchanged native decoding,
work-only V2 calibration, strict audit/clean equivalence, independent process
prefix replication and official independent rescoring. Share only newly run,
source-matched budget-independent dense FULL/PIECEWISE/all-kept controls across
budgets. Every selector arm remains fresh at its own budget. Full-value refinements
remain layer29-only; V2/V3a retain all five GLOBAL layers; LOCAL remains dense.

Allocation003 explicitly revises the investigation's self-imposed 43200s estimate
to a bounded combined 65831s including all earlier usage, with a shared 36000s
allowance for the already-requested corrected panels. The user supplied no numeric
hour ceiling. The completed original K256 campaign cost 15032.143s; its cost plus
the unexpected diagnosis explains the revision. Preserve original protocols,
allocation001/002, actual charges and all paused campaigns. No extra GPU or new
method sweep is introduced. Each reservation remains at most1800s, one worker,
with immutable attempts and a combined/phase accounting check.

## 2026-10-20 — Investigate native trajectory control before another sparse selector

Research-only review at HEAD `0b86cdd4` reads the DiffusionGemma report, pinned
native sampler, related sparse/trajectory/distillation literature, and existing
source-specific panels. Full assessment and source fingerprints:
`results/denoising_trajectory_research_20261020/`. No method implementation,
experiment, queue action, or new performance result accompanies this entry.

The hypothesis remains plausible: attention support can change logits, native
acceptance/re-noising, self-conditioning and the time at which unchanged native
stopping fires. Lower entropy or attention error does not establish correct
convergence. RULER128K supplies a one-canvas positive lead; LongBench reductions
must separate output length, within-canvas calls and consumer effects. Earlier
fixed-canvas results mitigated step inflation; clean64 value-method results were
negative. The completed small refresh factorial is a provisional support-lifetime
lead, not a confirmed cheap controller or universal benefit from holding masks.

Generic mass-mask reuse, refresh, temporal confidence and fewer denoising steps
already have close prior art. Recommend discussing a controller that predicts
the quality-constrained downstream value of fixed-budget support and its
lifetime, with all selection cost included. A small mask bank is one proposed
implementation form, not a tested method. A separate training route would learn
earlier reliable predictions on native on-policy states; DiffusionGemma SD·RL,
OPTD and discrete consistency learning are relevant precedents.

Any later diagnostic should first use corrected observing FA4 and reproducible
source-matched dense/all-kept/V31 controls, then test common-state interventions
and affordable decision features. Nonsignificant score differences, fewer total
calls, or an oracle intervention alone do not establish accuracy preservation,
faster within-canvas convergence, or clean latency improvement. No historical
protocol, paused campaign, result ledger entry or current execution state changed.


## 2026-10-20 — Corrected K256 is reproducible; retain negative value-method results

K256 protocol55370024 completes all164 tasks/seed42 in both thinking modes.
Full audit/clean and independent prefix replication pass for every method;
independent official rescoring agrees on5904 main and432 qualification records.
V2 has162/158 correct versus V31's159/157, but uses50.043/10.854 forwards versus
49.256/10.774 and takes1.14762/0.26408s versus1.12399/0.26218s. Whole-trajectory
GLOBAL sparsity25.618%/5.168% is lower than V31's48.325%/20.031%, so first-canvas
matching must not be described as whole-work matching. Full swaps155/156 and
residual158/156 do not meet the joint accuracy/latency objective; preserve those
negatives. Native FULL and all-kept controls remain separate implementations.
Do not infer seed robustness from seed42 or the six examined seed43 questions.
K128 now starts fresh calibration with only source-matched dense references
shared; no K256 selector result is reused at K128.

## 2026-10-20 — Narrow trajectory research to training-free support dynamics

Research-only follow-up at `9c0a90bf` incorporates the user-supplied stopping
analysis, primary literature and newly completed corrected K256 publication.
Full assessment, analytical derivations and evidence fingerprints:
`results/denoising_value_dynamics_research_20261020/`. No code, GPU evaluation,
queue action or automation accompanies this entry.

Keep native denoising and stopping fixed; training-free also excludes fitting a
selector. Investigate whether support can preserve useful evidence while reducing
harmful sensitivity to changing queries and current-canvas K/V. Equal mass and
current PV error do not fix that response. A response objective differs from the
earlier post-O reconstruction objective, but key-value covariance itself is
established prior art and does not supply novelty or a convergence guarantee.

Correct-to-wrong revisions and useful corrections should be measured separately
where external correctness is defined. Prefix deletion amplifies retained canvas
mass, so equal-K comparisons need per-row mass controls to isolate value effects.
A query-change support bound may delimit reuse within a fixed prefix; it cannot
certify accuracy or carry unchanged across canvases. Full covariance/gradient
cost, conservative bounds, false-confidence lock-in and lost correction remain
material risks. No candidate has been validated.

Native full-state forks and passive quality-versus-call accounting are proposed
diagnostics. Do not disable stopping, substitute RNG, or mix dense/sparse sampler
pathways in the primary study. Such changes would answer different questions.
Preserve source-matched FULL/PIECEWISE/all-kept/V31 controls, physical work
accounting, question/seed uncertainty and clean selector overhead. The corrected
K256 negative and the limited historical RULER lead remain separate evidence;
no new experimental result, ledger entry or execution authorization is implied.


## 2026-10-20 — Seal both corrected HumanEval budgets and separate mean gains from claims

Both frozen panels complete and reproduce all164 questions across audit/clean
for every method in both thinking modes. Independent engine prefixes and official
rescores pass; combined publication and independent readback/source receipt are
under humaneval_corrected_k256_k128_20261020 and humaneval_corrected_validation_20261020.
Do not reuse older unqualified accuracy/timing rankings for these corrected cells.

V2 is the strongest observed value-method lead atK128:158/160 correct vsV31's
157/156 and mean W1.22407/0.25270s vs1.29796/0.27420s, with N53.323/10.439 vs
57.415/11.488. The speedup intervals include1; seed42 and six examined seed43
questions are not robust confirmation. K128 non-thinking threshold matching
misses the0.25pp target (+0.53116pp); this stays explicitly unmatched under the
predeclared nearest-work rule. Whole GLOBAL kept work also differs. Preserve
V2's3 thinking-on output caps versus control1 and all per-item transitions.

Full swaps and guarded residual do not meet the joint objective across these
cells. Swaps save few model calls but add substantial full-PV/selection cost;
residual does not consistently shorten trajectories. Native FULL remains faster
than the tested sparse/value methods. No new variant or GPU study is authorized
or launched by this result interpretation. Keep model/native sampler, fixed
per-query-tile selector budgets, provenance and previous pauses unchanged.

## 2026-10-20 — Document the two reproducibility fixes and complete HumanEval results

User requested a committed/pushed README update and detailed reproducibility
documentation. At reviewed HEAD `09877bcb`, both corrected HumanEval budgets are
complete. Document reduction-configuration rounding and the separate intermittent
mass-observing FA4 overlap failure, actual implemented corrections, unsuccessful
partial fixes, native-decoding preservation and full audit/clean evidence.
Keep operational job ownership separate from numerical repeatability and avoid
attributing historical LongBench-v2 drift without a corrected-runtime replay.

The documentation report derives all tables from the immutable combined
publication: accuracy, N/C/T, S/W/S-per-N, GLOBAL/overall physical sparsity,
paired intervals, first-canvas matching, whole-trajectory kept work and tails.
Retain K128 V2's unmatched non-thinking calibration and output-cap tail, source
and layer-scope differences, shared dense references and seed42 limits. A mean
K128 improvement is a development lead, not established robust superiority.
README section `2026-10-20 update` links this report and the correction account.
No source/runtime change, GPU run, rescore or campaign resumption accompanies
the documentation. Existing frozen artifacts and separately owned edits remain.


## 2026-10-20 — Sparse V2 refresh prototypes have only a short synthetic lead

User-authorized kernel study at verified HEAD755b528c; artifacts under
`results/v2_sparse_refresh_kernel_20261020/`. Current published V2 returns
dense observing FA4 on refresh. New sparse-refresh variants return masked
current full-V output on refresh, retaining the inherited hold/carry path and
native sampler. Keep their identity separate from published selector-only V2.

Fourteen H100 operator checks pass, zero skips. Fused Q128 QK/PZ discovery,
normalized routing mass/squared risk, optimized summary scan and conditional
full-PV were implemented; D64/warp alternatives and failed mixed-shape cluster
lowering remain negatives. Synthetic model GLOBAL geometry at about50% sparsity
finds best complete sparse refresh160.17/490.42/998.86us versus V31
299.73/367.61/461.00us at1024/4096/8192 keys. Plain dense FA4 is faster at every
measured length. Source-frozen final timing has zero measured graph captures.
These are synthetic component diagnostics, not HumanEval or native latency.

Automatic approval review rejected native QKV persistence and GPU-only private
HumanEval attention replay pending explicit user authorization. Neither native
worker launched; a numeric-only replay approval question is pending. A source
commit was also rejected; immutable source snapshots retain tested code without
Git index/history changes. Do not promote AIME26 or LongBench503 from synthetic
results. New native first-canvas calibration, correctness/receipt/trajectory
qualification and matched HumanEval performance/accuracy remain necessary. No
old paused study or existing frozen protocol changed; no result ledger claim.


## 2026-10-21 — Reduce V31 observation overhead; retain real-online V2 as a negative kernel screen

At verified HEAD755b528c, user-authorized H100 work adds independent experimental
refresh implementations under refresh_kernel_optimization_20261021. Source is
frozen in attempt004, not installed as a native default. V31 reuses softmax
probabilities and fuses selection/list creation, with an underflow fallback.
All six V31 tests pass. Static complete refresh56.07/191.83/366.37us at
1024/4096/8192 keys replaces inherited299.94/372.00/468.48us. Plain dense is
46.90/172.94/358.71us. At8192, dynamic dispatch gives dense294.21us versus
optimizedV31306.52us; retain the dispatch-matched control.

V2 performs real ordered fixed-threshold decisions and skips full PV in the
same attention traversal, while charging fresh current-V projection/RMS. Lean
routing, qualified BF16x3 PZ and double-buffered votes improve the prototype.
Nine synthetic qualification cases and final timing shapes show no mask
mismatches; BF16 custom output differs from same-mask FA4 by about0.003 relative
L2 and is not native equivalence. At~50% GLOBAL sparsity, complete online
187.55/601.06/1158.78us is only tied or1–3% ahead of two-pass references and is
still slower than dense FA4. Do not promote a successful sparse-kernel claim or
launch conditional AIME/LongBench generation from these numbers. HumanEval is
also unlaunched for the new output variant. Held consumer and sampler stay fixed.

Alternative register layouts and schedules are not inferred successes;
failed overlap, split/TMA, compact/staged and deferred-P attempts remain recorded.
Compiler spills motivate the next register/pipeline redesign, but unavailable
Nsight counters preclude a measured stall breakdown. Borrower FastWAM workers
and dedicated supervisors were identity-verified and reclaimed as authorized;
MPS was not signaled. Exclude contaminated screen007 and conservatively006.
Final clean screen013 has measured graph captures0 and no foreign GPU client.
This is a synthetic diagnostic completion with a partial optimization objective,
not a native panel or result-ledger entry. Preserve inherited method provenance.


## 2026-10-21 — TMA/channel-router V2 reduces online refresh cost, still fails dense gate

Continue at verified HEAD755b528c in an independent source-frozen experimental
variant, results/v2_online_pipeline_20261021 (frozen/attempt003, exact compiled
source qualified_source/attempt002, final report/attempt003). Two channel groups
increase Q256/H16 CTA coverage and halve the output accumulator; the final WG0
Gaussian32 router removes one partial-risk barrier. TMA Q/K and retained-only V,
next-K overlap, acquire/release votes, retained-mass output and one-kernel list
compaction reduce complete refresh cost. Approximate division is explicit.
Selected schedule3 uses214 registers with zero spills. Duplicated QK/routing
across channel groups is measured, not hidden by a sparsity count.

Final clean synthetic complete-refresh GPU medians at1024/4096/8192 keys are
102.46/322.18/629.52us versus inherited real-online184.63/589.47/1147.74us;
the previous kernel with fast lists is165.04/569.15/1134.71us. Two-pass discovery
plus sparse FA4 takes185.38/609.74/1156.42us. The gain is real against those
measured implementations, but plain dense46.23/166.18/358.58us remains faster;
dynamic dense291.24us is stronger at8192. Do not expand the conditional native
campaign from this result. Kernels alone are also slower than plain dense.

Final diagnostic and production each pass six independent selector/FA4-output
cases and all nine H100 regressions pass. Timed capture counter0, five final
geometry masks exact, current-V projection/RMS and lists charged. BF16 custom
output~0.003 relative L2 is not native accuracy or trajectory equivalence.
Historical selector-only V2 dense refresh output is distinct from this online
sparse output variant. Preserve Yuhan and Junyu provenance and NVIDIA BLASST
reference. Native held/carry consumer, LOCAL/prefill and sampler are untouched.

Retain negatives: serial/TMA versus spilling overlap; ordered four-KV wavefront
DSM handoff; exp2 and full-sketch duplication; duplicated QK per WG; single-WG
channel splitting; two-WG channel overlap. Qualification034 exposed an invalid
exact-text decision-publication patch after adding a channel guard. The builder
now validates the decision patch; no failed-binary timing is used. The final
changing-support graph regressions pass. Source/report failures and contaminated
workers remain immutable with failure markers. Exclude screen004/005/008/009.

The user explicitly authorized preemption of GR00T gr00t_n15_venv/sprof_1020.
No matching live client appeared after that approval, and no signal was needed.
Final H100 is idle. Recorded completed-screen worker reservation is379.08s,
including initialization/JIT/warmup; this is neither total active GPU seconds
nor total campaign GPU use. No native HumanEval/AIME/LongBench generation or
private-input replay was launched. Do not infer matched first-canvas work,
accuracy, denoising calls or request latency from this synthetic calibration.

Final bounded continuation: reduced QK unrolling removes overlap spills but does
not beat the serial winner (screen026/027). The compiler reports WGMMA accumulator
serialization in the channel-router overlap variant; no hardware attribution is
claimed. Final builder/source freeze is attempt004, with byte-identical generated
winning CUDA verified against pre-timing attempt003. Final report is attempt004;
tested/timed binaries remain the original qualified_source/attempt002 artifacts.
Completed-screen worker reservation including these two controls is411.45s, with
the same incomplete-total accounting boundary. No native run was launched.


## 2026-10-21 — Q128/register-source online V2 improves refresh, dense parity still fails

At verified HEAD755b528c, source-frozen synthetic continuation in
results/v2_online_warpspec_20261021 (pre-timing frozen/attempt003, final
frozen/attempt004, exact binaries qualified_source/attempt002, report/attempt001).
Retain Yuhan inherited cross-step reuse and Junyu Gaussian32/Hopper provenance;
NVIDIA BLASST buffering/warp-specialization informs the execution variants.

The winner uses full Q128 within one CTA/two WGs, four128-channel output groups,
register-source BF16 PZ/PV, prepacked current Gaussian32 operands, double-buffered
one-barrier votes, WG-local synchronization, next-K/early-V overlap and base2
SFU/unnormalized folded-risk arithmetic. Explicit fast math is a numerical arm.
Schedule2 prefetches all V and skips full PV online; schedule3 also skips V
loads, separately timed. All projection/RMS, packing and list costs are charged.
233 registers, zero spills, do not confuse core+packing with a raw CUDA kernel.

Clean complete-refresh medians at1024/4096/8192/16384 keys are
84.10/239.20/460.20/892.71us; plain dense46.72/173.13/361.68/710.40us wins.
The corrected previous online control with matched fast lists is
104.31/327.51/635.47/1236.88us (19–28% improvement); this is not a task or
end-to-end speedup. All-kept FA4 and dynamic dense remain reported. Synthetic
physical GLOBAL sparsity is~50%, except mandatory-support-limited512 at37.5%.
No native first-canvas calibration, LOCAL accounting or task generation follows.

Diagnostic and production each pass9 independent ordered-selector/output cases;
13 H100 regressions pass with zero failures/skips. Timed captures0, changing
support graph replay, sticky/partial/extreme/currentV checks pass. Same-mask
FA4 relativeL2<=0.00307 does not imply native accuracy/trajectory equivalence.
Source and exact library copies are hash verified. No failed/FP16/TMA candidate
is promoted. Unique per-build temporary roots fix concurrent nvcc sandbox-PID
collisions; compiled libraries must export the required ABI.

Correct the prior comparison identity: channel-router builder's epoch insertion
silently missed output[64] because it expected output[128]. Old passing examples
do not establish race freedom. Frozen previous attempts remain unchanged;
the builder now validates a generic exact anchor and the corrected reference
is independently qualified and remeasured. Final comparisons use that control.

Independent router/PV-CTA and vector DSM designs are correct but much slower;
staged QK, QK lookahead and two-scorebank overlap also lose. The final two-group
256-channel design removes spills, halves duplicated QK, but loses at509.38us
for8192. Winning four-group routing/QK repeats four times to occupy more SMs;
half PV therefore does not halve total kernel work. Rejecting half the8K tiles
only cuts custom core451.74us to427.63us. The next design must reduce QK
replication and handoff latency while retaining ordered threshold semantics.
This evidence does not establish that dense parity is impossible.

Final GPU idle, no foreign preemption needed; own stopped-worker receipt kept.
Completed-screen process reservation638.12s includes JIT/warmup but omits tests,
qualification, builds, probes and failed/stalled processes, so not total active
GPU seconds. No native HumanEval/AIME/LongBench campaign was launched or old
paused campaign resumed. No native result ledger entry; diagnostic marker sets
objective_achieved=false. Keep native qualification and measured dense parity
as gates for the requested conditional benchmark expansion.


## 2026-10-21 — Explicitly requested optimized-kernel native benchmark campaign

User requests current optimized online V2/V31 versus dense across all30 AIME26
x seeds42/43/44, MATH500 full500, HumanEval164, LongBench-v2 full503. Other
suite seed42, thinking-on. Prior synthetic dense-parity gate is superseded by
this explicit evaluation request. New source/data/kernel/runtime-frozen attempt
results/optimized_refresh_benchmarks_20261021/attempt003; never resume old paused
studies. Fixed V31 budgets AIME/MATH1728, HumanEval128, LongBench8192.

Integrate frozen V2 binary7300f103369c804d schedule2 and optimized V31 FA4
observer/fused topk/list into existing native adapter lifecycle. V2 refresh
returns online sparse current-QKV output; no dense output or posthoc simulation.
Held/carry paged split FA4 is common. All projection/contiguous packing/list
costs charged. Audit correctly counts sparse V2 refresh PV; total QK/PZ is
additional repeated work and not equated with kept-PV matching. Preserve
Yuhan reuse and Junyu Gaussian32 provenance.

21 kernel/integration regressions pass, then2 audit-phase timing tests. Native
V31 and V2 smoke requests each pass zero capture/scope/finite/budget receipts;
no scored accuracy claim. Frozen attempts001/002 retain smoke evidence and
are superseded after report and native-dense first-canvas receipt additions.
Existing HumanEval K128 tau0.5600716206066294 and .021 for others seed bounded
first-canvas work-only calibration. Freeze nearest absolute GLOBAL PV-kept work
match and report mismatch if tolerances unattainable. Separate audit/clean
paired-native hash qualification before full shards; official scorers and
problem-clustered uncertainty. Dense FULL fix51994/PIECEWISE/all-kept controls.

Durable user service dlm-optimized-refresh-20261021-a003 launches accepted after
one initial automatic-review timeout (unit confirmed absent before retry).
One worker/H100, resumable <=32-cell shards, explicit failed attempts and live
state. No full benchmark completed yet; final marker gates claims. No sampler,
installed runtime or paused historical run changed. Private data stay private.

The first coordinator attempt003 completed four calibration control records,
then its immutable-source audit stopped on regenerated Python bytecode that
was mistakenly included when copying a smoke snapshot. No Python/CUDA method
source changed. New frozen attempt004 excludes generated bytecode and starts
unit dlm-optimized-refresh-20261021-a004; old attempt is retained as failed.


## 2026-10-21 — Pause benchmark; resident sparse execution and K128 short budgets

Explicit user instruction stops dlm-optimized-refresh-20261021-a004. Resource/
process/start-time/SIGTERM receipt and PAUSED_USER_REQUEST retained in attempt004;
85 completed job markers/1698 records remain immutable. Campaign partial and
not a complete benchmark. New short V31 budgets K128 for AIME26/MATH500/HumanEval;
LongBench8192. Old K1728 results supplementary; recalibrate each V2 workload
for40-50% actual held GLOBAL physical tile sparsity and report every phase.

ResidentMask/PagedContext precompute compact indices/splits/page tables/used
lengths and preserve output buffers. Direct paged FA4 skips per-held canvas KV
copy and page metadata allocation; no selection/list construction on held calls.
Six changing-QKV/mask/page-map graph tests pass. Initial50% synthetic resident
25.55/70.32/113.39/196.03us vs dense46.60/168.19/361.51/722.89us. Flex compiled
BlockMask107.01/777.82us at1024/8192 is correct but loses and is retained negative.
These are synthetic observations, not native/end-to-end performance evidence.
SparseD is an attributed execution reference, Yuhan reuse/Junyu Gaussian32
remain distinct. New bounded native001 qualification, no full panel resumed.

Required next: clean synthetic40/50/60 matrix, mask/page/output graph identity,
charged module/host execution, true-online refresh optimization and native
source/finite/budget/extra-forward/LOCAL/capture/audit-clean trajectory gates.
V2 remains online conditional full PV; projection packing fusion is an explicit
variant, not a hidden dense replacement. Relaunch only in a new frozen attempt.


## 2026-10-21 — Charged held execution matrix and preserved refresh negatives

Required synthetic12-cell held/refresh matrices completed under sparse_execution_
20261021/attempt001, source copied/hashed before timing. At50% physical GLOBAL
sparsity, warmed held bucket host medians33.62/101.35/128.41/208.20us at1/4/8/16K,
including Q staging, resident FA4/merge/replay/output delivery/synchronization;
plain dense62.74/175.12/365.39/726.83us, native paged dense141.90/206.70/294.96/
480.37us. Graph captures0 during timing. Compiled Flex prototype is correct but
slower. These are synthetic module observations, not native request speedups.

Exact Gaussian32 projection+packing fusion passes4 operand parity cases but
performance mixed; no promotion. No-spill167-register unique-QK packed producer
passes4 changing-input graph cases but complete8K refresh517.5us loses to the
selected459.3us. Preserve all sources/builds and failed harness/compile attempts.
V2 still true online conditional full PV and still slower than dense refresh.

Native001 one-request resident fixed-split audit/clean hash/calls/canvas intervals
agree exactly (204calls,16canvases);695held calls avoid all KV copies/selectors/
list construction, capture count0. Native002 explicitly primes static graph
buckets during warmup and audits zero captures on the measured request. Its
clean pair is pending. Split arithmetic can change trajectories; native001 vs
native002 request latency is not a matched execution-speed comparison. No full
benchmark relaunch, per-workload sparsity calibration or accuracy claim.


## 2026-10-21 — Static graph-bucket qualification and native paged V31

Native004 one-request K128 audit/clean output hash,49calls,5canvas intervals agree
with0measured CUDA captures and0Triton compilations, after explicit selector
specialization warmup. Native002 timing remains withheld due nearby JIT warnings.
These are qualification requests without matched end-to-end controls/accuracy.

Direct native paged V31 observation/recovery passes2 cases including extreme
logits and changed cache/page mapping. At8K302.55us vs native dense288.34us,
16K492.32us vs470.09us; named dispatch uses contiguous through4096, paged above.
Native005 is a previously examined long-output diagnostic to exercise this
branch, not a full panel or held-out calibration.

Packed unique router with retained-only probability queue compiles167regs/no
spills and passes4 changing-input graph cases. Rejected tiles advance routing
without output-consumer handshakes. Complete8K480.41us still loses to selected
four-group459.29us. Retain negative refresh005; two-group version484.74us also
negative. Synthetic performance gates do not establish a faster online refresh.


## 2026-10-21 — Native target-sparsity diagnostic and final qualification snapshot

V2 native006 tau0.05 achieves45.338% actual held GLOBAL tile sparsity on examined
HumanEval145; audit/clean hash,563sampler calls/32canvas intervals agree exactly.
0timed JIT events/Triton compilations/captures/extra forwards/LOCAL skips. Whole
GLOBAL sparsity45.087%, first canvas near dense. This is one diagnostic, not
workload calibration or benchmark accuracy. V31 long native005 audit/clean
529sampler calls/32canvas intervals agree with170direct paged refreshes.

40combined final regressions pass. Required12-cell synthetic resident/refresh
matrices complete, prototype/negative variants retained with separate frozen
sources. 3D-TMA variant passes13cases and complete8K449.02us vs~458us prior,
still slower than dense. Hoisted descriptors no material gain. Prefix projection
reuse within a canvas passes7bitwise cases, modest gain, not native-promoted.

Hardware profiling denied ERR_NVGPUCTRPERM; separate stage-clock12-cell probe
preserves output/mask bitwise, explicitly instrumented rather than clean timing.
QK/softmax/staging dominate measured CTA intervals; no hardware stall claim.
Do not relaunch full evaluation: V2 refresh parity, per-workload held sparsity
calibration and matched native controls still outstanding. Mutable old controller
now guards pause and rejects legacy full-run/preparation (2tests); frozen old
attempt untouched. Current source hashes under qualified_source/attempt001 and
all sanitized summaries under sparse_execution_20261021/attempt001.

## 2026-10-21: Further unique-routing refresh screen remains negative

Continue the user's ordered refresh-first task in
results/sparse_execution_20261021/attempt002. Q32 warp-MMA full-D output computes
routing once but spills and costs2968.58us at8K/~50%, vs357.76us dense. Q64
two-channel single-WG register-P removes half the duplicated routing and has no
spills, but459.98us complete loses to the previous449us best. Shared P677.46us
spills; hardware cluster barrier521.33us loses to release/acquire vote. Previously
qualified retained-only dual queue measures602.65us. Preserve every negative and
failed harness; no variant promoted and no benchmark gate relaxed. All are
synthetic current-Q/K/V single-traversal conditional-PV kernels. Generic unpacked
wrapper adds matching-held-map validation. The full per-workload calibration and
new native campaign remain outstanding. See attempt002/README.md and receipts.

Further attempt002 results: aligned-shape bounds specialization improves complete
8K refresh449.02->433.11us, but still loses to matched plain dense359.32us and
native paged288.48us. It retains generic masking for irregular shapes. All40
combined H100regressions pass, no skips/failures,41.54s. Unroll1 gives507.47us;
hoisted-descriptor combination434.10us, no further gain. Unique cooperative GPU
queue539.65us and current-PV/next-QK overlap515.70us are preserved negatives;
each passes80changed-input graph replays with exact masks and relL2<0.003.
Q32 probe001's capture count was inferred, not measured: its timing is weaker
diagnostic evidence. The script now uses an actual counter; no old receipt was
modified or retro-certified. The main refresh objective and later full panel
remain incomplete; no accuracy or native speedup claim.
## 2026-10-22 — Freeze the first three training-free trajectory tracks for planning

At verified HEAD `d58818b4`, documented a new research plan in
`results/denoising_dynamics_study_plan_20261022/`. This adds only pure NumPy
reference identities and seven CPU tests as scaffolding. No native observer or
selector, GPU evaluation, queue operation, automation, score, trajectory
result, or latency claim was created.

The first tracks are ResponseGuard (same-budget support selected by response to
observed query/current-canvas changes with mass, bias, and renormalization
guards), MarginGuard (decision-direction influence oracle followed by a cheap
proxy only if its ranking predicts native transitions), and ValidityReuse (a
within-canvas retained-mass bound for mask lifetime with certificate reset at
canvas transitions). Preserve expensive diagnostic oracles until their causal
value is known; optimize their kernels only after numerical and native-state
gates.

The plan requires D0 native trajectory census, effective-block confidence
curves, removable-perturbation headroom, matched-current-output/different-
response forks, renormalization diagnostics, stable/confident token attribution,
correction/break rates, and native stop-bottleneck strata. It fixes screening
subsets of ten LongBench-v2, ten AIME26, and ten HumanEval items, with
independent confirmation subsets and dense FULL/PIECEWISE/all-kept/V31 controls.
Calls per canvas, physical tile work, output length, selector cost, and clean
request latency remain separate endpoints. A screen is not a final benchmark
claim, and nonsignificance is not noninferiority.

The latest online refresh/resident execution results remain systems evidence
only: qualified numerical/held execution does not establish native task gain,
and true-online refresh remains slower than dense in the tested synthetic
shapes. No old refresh campaign is resumed by this decision.

## 2026-10-21 — Complete broader true-online refresh synthetic screen

Preserve new source-frozen attempts002-018 under sparse_execution_20261021.
Best interior/tail specialization200354cb completes all12required synthetic
cells at40/50/60% actual physical GLOBAL sparsity. At50%, complete refresh
80.58/222.77/427.90/860.36us at1K/4K/8K/16K; matched plain dense
46.95/180.42/363.58/717.77us and native paged137.16/199.65/287.47/471.89us.
8K improves prior449.02us by4.70% but remains17.69% above plain dense and
48.85% above native paged. Actual timed capture count0. All43combined H100
operator/projection/resident/V31/graph tests pass with0failure/skip in41.45s.

Unique Q128 queue598.60us, interleaved QK764.50/770.74us, corrected wide-QK
679.03us, unique split-key583.81us, QK/PZ lookahead614.42us, earlier K/V479.68us,
compact descriptors435.32/433.80us, Q32 occupancy1270.90us and register-Q queue
636.42us are retained negatives. Static descriptor addresses fail launch
qualification; that design is abandoned. No hidden dense PV or two-pass
substitution. Numerical qualification does not establish native task benefit.

The pending150-file local source/documentation commit is now5a5611e2. Native
combined qualification, matched controls, workload calibration and full scored
panel remain incomplete because the first performance gate still fails. Keep
old optimized_refresh_benchmarks attempt004 paused/partial; do not claim a
completed benchmark or relax sampler/budgets. See attempt018/summary.md.
## 2026-10-22 — Evaluate the current best refresh with qualified native controls

The user explicitly supersedes further refresh tuning and requests the final
multi-benchmark comparison with current best kernels. Preserve the negative
synthetic dense-parity result. Source checkpoint `06ee4806` freezes the native
best-library fused projection/pack integration, resident held consumer and
resident all-kept control. Full model content hashes verify; online/resident
22 tests, fused native/projection 9 tests, and resident all-kept 2 tests pass.

New frozen attempt `optimized_refresh_benchmarks_20261022/attempt004` runs via
durable service `dlm-optimized-refresh-20261022-a004.service`, initially at native
qualification. Universal request JIT counters cover dense as well as sparse
arms, per-input untimed native warmup precedes every measured request, and
clean rows must have zero capture/JIT events. Audit-only tile fields are
required on audit rows; their absence on clean rows cannot be treated as zero.
All-kept uses the selected resident consumer with full physical support.

Calibration must aggregate actual held GLOBAL eligible/kept tiles over full
native requests from four workload length strata; a 256-token first-canvas cap
can be dominated by mandatory canvas support on short prompts. Reject an
out-of-range 40-50% held calibration before full panel launch. The mandatory
full coverage includes the transductive calibration items and discloses them.
K128 applies to AIME/MATH/HumanEval; LongBench remains K8192. No official final
accuracy or latency claim until all completion markers and scores exist.

Preserve failed preparation attempt001, validator diagnostic attempt002, and
27-row partial qualification attempt003. The latter was terminated after the
active worker exited, with process identity and signals recorded; its frozen
sources and saved rows remain unchanged. The old 2026-10-21 attempt004 remains
paused/partial. No old campaign is resumed or promoted by this decision.

## 2026-10-22 — Correct resident all-kept receipt and freeze attempt005

Native attempt004 stops before calibration/panels on missing top-level
GLOBAL eligible/kept fields from the resident all-kept control. Its audited dense
phase has 133120/133120 tiles and zero LOCAL skips. Source 6ecdfbf6 adds exact totals
from the accumulated actual geometry, retaining numerical output and sampler;
2 GPU tests verify parity and exact counts at 641/8192 keys. Preserve attempt004
failed/partial, no retroactive completion.

New attempt005 freezes source 6ecdfbf6, full model hashes, protocol/kernel/input
identity, and shards ofat most 128requests to amortize engine startup. Its
resident all-kept native audit/clean pair passes with full support, zero K/V copies,
zero LOCAL skips,zero actual captures,zero universal JIT events and identical native
trajectory. Durable unit dlm-optimized-refresh-20261022-a005 runs remaining native
qualification, full-request held calibration, full audit/clean evaluation and
official scoring in that order. No completed panel or official score yet. All
prior attempts and the paused 2026-10-21 campaign remain preserved.

## 2026-10-22 — Bound V31 selector storage before benchmark relaunch

Preserve attempt005 as partial: 32 native qualification passes completed, then
LongBench V31 untimed warm-up failed with CUDA out of memory in `_select`.
The generated largest warm-up prefix exceeded the configured model limit and
the single-CTA row/tile tensor produced a 10 MB PTX selector. No calibration or
full benchmark panel ran. Do not report those qualification cells as accuracy.

Source f7318fa3 bounds repair scans to 128 tiles, splits selector statistics
above 512 tiles into row normalizers and tile scores before the unchanged
fixed-budget compact top-k, and caps warm-up at the actual context limit.
Short-context selection and the chosen attention kernels remain unchanged.
Nine H100 tests pass, including long-context exact budgets/ties/invalid rows;
all selector allocations and launches remain charged to refresh. Attempt006
receives a new frozen protocol/source identity and repeats native gates before
calibration or full coverage. User requests 15-minute process-status checks.

## 2026-10-22 — Apply user-fixed HumanEval and LongBench thresholds

User explicitly removes HumanEval and LongBench-v2 recalibration. Reuse the
saved K128 HumanEval threshold0.5600716206066294 from the full164 work-matched
receipt; use LongBench threshold0.021. These replace the earlier per-workload
40-50% calibration requirement for those two workloads. Only AIME26/MATH500
calibrate. Report actual held/refresh/carried/first-canvas/whole work and any
remaining V2/V31 mismatch without treating old matching as new qualification.

Preserve attempt006 partial after29 completed qualification passes. Let its
worker finish, then stop only the verified held coordinator; no calibration or
panel ran. Sourcec31224ae/new attempt007 explicitly permits completed paired
qualification evidence only if all execution sources, model/runtime/kernel,
inputs/budgets and threshold match; only orchestration/report source changes
are excluded from that equality. Changed-threshold V2 pairs run anew, and all
full panel generations are fresh. Three policy tests pass. Fixed-threshold
receipts contain no invented held sparsity or new calibration claim.

## 2026-10-22 — Extend MATH500 range after native gate pass

Attempt007 passes all20 workload/arm audit-clean qualification pairs, using
explicit source-identical evidence where available. AIME26 calibration selects
0.059460355750136064 with45.6943% actual held GLOBAL sparsity. MATH500's
largest candidate0.8 gives32.0452%, so no full benchmark panel launches.
Preserve attempt007 failed/partial and its complete calibration evidence.

Attempt008/source3db64cea fingerprints completed qualification evidence and
computation-only calibration records, reuses the AIME result, and extends only
MATH500 candidates to1.6/3.2/6.4/12.8 with the same eight refinements.
HumanEval0.5600716206066294/LongBench0.021 remain fixed by user. Five CPU
policy tests pass. Runtime/kernel/model/input identities and native sampler
are unchanged; all full panel generation remains fresh.

## 2026-10-22 — Accept demonstrated MATH500 ceiling as explicit target miss

Expanded MATH thresholds3.2/6.4/12.8 yield identical native output hashes,
denoising calls and held work. Actual kept70880 equals the mandatory tile
floor70880 out of115840 eligible:38.8122% sparsity. A per-canvas geometric
proof uses current canvas/boundary tiles plus mandatory first prefix tile and
is frozen with all measurement fingerprints. This proves saturation on those
four calibration trajectories, not the full500 population.

Source7bd6128e/attempt009 explicitly accepts this target miss at3.2 to complete
the user's requested panel. It does not relabel38.81% as40% or alter the kernel,
mask method, native canvas/stopping/temperature, prompts or output budgets.
AIME's passing0.059460355750136064 and user-fixed HumanEval/LongBench
thresholds remain. Reuse source-matched native gates and computation evidence;
no further calibration forwards. Seven CPU policy tests pass. Full panel
accuracy, work, clean timings and paired uncertainty still require fresh full
coverage and official scoring; all previous attempts remain partial.

## 2026-10-22 — Finish current MATH; replace LongBench with requested follow-up

User requests finishing the current MATH500 panel, stopping before LongBench,
retaining achieved HumanEval/AIME results, recalibrating lower MATH V2 sparsity
to40-50%, testing AIME V31K256, and adding balanced104 RULER128K withK8192
and approximately matched V2 work. A boundary controller arms the unchanged
pause mechanism after final MATH clean worker launch; no native worker is killed.

Full MATH records at3.2 show about77% GLOBAL sparsity, unlike the four short
calibration trajectories. The new protocol selects32 examined full-request work
strata, targets both held/whole40-50%, and keeps original results immutable.
New AIMEK256 is paired with preserved source-identical controls/K128. RULER
uses its same104 official prefilled/thinking-off prompts and seed42; fractional
score and13-task uncertainty remain intact. All new arms/thresholds receive
native audit/clean gates; all copies/launches and clean timing remain charged.
Ten CPU tests pass. Freeze new follow-up attempts only after MATH finishes and
the explicit stop is verified. No LongBench generation is authorized now.

## 2026-10-22 — Requested MATH boundary reached with no LongBench launch

Attempt009 completes and officially scores HumanEval164, AIME30x3 and
MATH500 across five arms. MATH all40 workers complete and trajectory pairs
agree. User pause is honored before next LongBench run directory/launch; the
coordinator exits on the expected explicit-pause exception. Preserve attempt009
as partial with completed-suite markers, not a completed four-benchmark panel.

MATH V2tau3.2:392/500,77.5753% whole GLOBAL sparsity,79.4255% held; V31K128
433/500, dense FULL/PIECEWISE449/500, all-kept450/500. The lower-threshold
follow-up uses32 full-request work strata and retains achieved controls/results.
AIMEK256 and RULER128K104 follow source80e7fa0c. No raw data committed.

## 2026-10-23 — Complete requested optimized-kernel follow-up and verify results

Completed source/protocol-bound consolidated report at
results/optimized_refresh_results_20261023/attempt003. Original short panels
remain preserved; MATH V2tau0.2 rerun and AIME V31K256 are complete, RULER104
all five arms officially scored. LongBench never started after requested stop.
Original campaign remains partial; do not create a whole-campaign completion.

MATH V2 improves392->438/500 after lowering3.2->0.2; final actual whole/held
GLOBAL sparsity47.6038/49.3625%. AIMEK25642/90 versusK12840/90, uncertainty
includes zero. V2 AIME50/90 vs V31K12840/K25642 and dense51; HumanEvalV2
159/164 vs V31160/dense161; MATHV2438 vs V31433/dense449. RULER official
fractional scoresV286.346,V3186.779,dense86.683,all-kept87.115.

No dense speedup: V2 mean clean request ratios1.233/1.239/1.180/1.004 on
HumanEval/AIME/MATH/RULER. RULER held sparsity94.64/93.49% for V2/V31,
but whole sparsity79.94/47.33%, so this is approximate held matching only.
Preserve failed first-canvas work matching and disclose absolute phase mismatch.
Paired CIs use problem clusters (AIME three seeds) and13 RULER task clusters.
All measured audit/clean output hashes/N agree; explicit zero clean captures/JIT
and LOCAL skips, selector-budget/extra-forward receipts pass. Runtime identity
matches, final service exits0 and H100 is idle. Report verifier sourcee2d2755c;
full source/runtime/model/protocol and field coverage are published sanitized.

## 2026-10-23 — Output-preserving V2 execution optimization and new panels

Select immutable-prefix projection reuse and CTA-ordering candidate380b43b3784cdce8
for native qualification. Selected output/masks stay bitwise equivalent in tested
cases. At128K/~49% synthetic sparsity complete refresh6517.22->6071.61us,
8K424.59->408.84us; no native speedup claim. Direct-paged variant passes6bitwise
changing-input graph tests but is slower, retained negative. Unique-routing
queues remain slower at128K; retain them.35CUDA regressions,1cached native
integration reset/parity test and3protocol-policy tests pass. First/canvas refresh
projects full V; later same-canvas refresh only changed V; RMS remains full current.
Held consumer remains shared V31/V2 and no selector/list/KV copy on held steps.

User clarification: recalibrate V2 only on RULER128K,40-50% all-step GLOBAL
physical sparsity. Preserve short V2 panels. New V31 budgets AIMEK1920/MATHK384.
LongBench503 V31K8192/V2tau0.021 only, no dense full panel; this explicitly
supersedes the old stop for a new frozen campaign, never resumes old attempts.
Official scoring and native audit/clean/identity/capture/JIT gates required.

## 2026-10-23 — Cancel queued LongBench only; continue other scheduled work

User explicitly removes LongBench-v2 from current schedule. At intervention
AIMEK1920 is complete, MATHK384 is running and RULER128K is prepared. LongBench
has no qualification or generation. Add its existing launch guard
PAUSED_USER_REQUEST.json and preserve prepared artifacts. Frozen protocol remains
unchanged; scope-change receipt records active three-panel order. Continue MATH
and RULER unchanged. Any report must exclude cancelled LongBench from completion
and retain the original four-panel attempt as scope-superseded/partial.

## 2026-10-23 — Complete authorized follow-up after LongBench cancellation

AIME V31K1920=54/90 versus historical K12840/90, paired question-clustered
+15.56pp[5.56,26.67]; MATH V31K384441/500 versus K128433/500, +1.60pp
[-0.60,3.80]. RULER V2 calibrates only computation on13 examined questions:
tau0.0018561553006146874,48.7459% all-step GLOBAL; full104 drifts to51.8603%,
held61.9938%, official87.4519/100. Do not claim full-panel40-50% or matched
per-phase work. V2 minus historical V31 score+0.6731pp[-2.2115,3.5577]; not
noninferiority. Short V2/HumanEval and previous results preserved.

Selected execution cache/CTA order passes native audit-clean and old-execution
qualification;520 full projections/400 canvas updates reuse103,979,370 rows.
Complete audit refresh6.293ms and held1.633ms still do not prove dense speed.
All new full audit-clean trajectories and zero budget/extra-forward/LOCAL/timed
capture/JIT gates pass. Historical clean controls are labeled as such. Complete
report results/v2_execution_results_20261023/attempt001 pins sources and scores.
LongBench guard stops coordinator before worker launch, expected exit1. Original
four-panel attempt stays partial; authorized three-panel report is complete.
Final H100 idle. Preserve negative candidates, old attempts, all private evidence.

## 2026-10-23 — Qualify eligible dense trajectory census; retain mixed response results

Checkpoint22c7ba43; source-bound report:
results/denoising_dynamics_census_20261022/attempt001/execution004/report003.
Original attempt001 protocol, identity and receipt remain unchanged. Nine
LongBench prompts exceed the native context limit; the user explicitly keeps
them blocked without truncation or replacement. Full30 is not complete.

The production FULL+fix51994 observer passes bounded output, active sampler
state, prompt, RNG and forward-count equality checks. Twenty-one eligible dense
requests finish and receive official scores: AIME6/10,N2700/C208=12.981;
HumanEval10/10,362/46=7.870; LongBench0/1,2780/64=43.438. The long item
is output-capped, with21/64 cap canvases and2631/2780 confidence-limited calls.
All21 requests include a trailing uncommitted call; emitted C and observed
intervals must remain distinct.12320 observer RNG checks, zero reconstructed
stopping mismatches/captures/JIT/LOCAL skips;22 CPU tests and26 integrity checks
pass. All16 model files match hashes. Full KV/page/layout fork restoration
is not implemented or validated; this is not a native causal certificate.

Preserved-state operator diagnostics use inherited V31 trajectories, layer29,
heads0/8 and four sampled rows. Preserve the FP32/duplicate-mask predecessor.
Corrected FP64 audit has653 state/budget records,635 distinct physical supports
and zero finite-difference failures. Renormalization identity error4.44e-16.
Q/K/V motion is measured separately; current-canvas deletion is not tested.
Held-out response/error correlations are AIME0.906/0.917, LongBench0.869/0.919.
Response selection versus current-error selection yields0/22/2 lower/equal/higher
future attention-bias-motion groups on AIME and5/15/4 on LongBench. This mixed
attention-level evidence does not justify a cheap ResponseGuard proxy or native
benchmark. MarginGuard remains untested. No downstream logit/acceptance,
correction/break or final-answer continuation oracle was measured.

All1481 partial-support norm bounds fall below0.5, without violation; all-kept
certificates are exactly1. Reject this bound as evidence for selective refresh,
not the entire validity family. Next gate: exact full native state restore and
same-support continuation before downstream influence interventions. Preserve
Yuhan's original reuse and separate Gaussian32/C-gate/V31/V2 lineages. No
speedup, accuracy preservation, novelty or trajectory acceleration established.
No clean timing, matched sparse native panel, paused-campaign resume or
RESULTS_LEDGER entry. H100 idle at closeout; only diagnostic leaf markers close.

### Dense native request replay qualification addendum

Pre-generation checkpoint `15bc18d3`; native_replay001 protocol `0c3356de`.
The same five measured native requests match output/prompt identity, 275 tokens,
12 sampler calls, 13 model executions and RNG. Three observed runs match
logical KV across all 30 layers at each of 12 sampler boundaries, current model
inputs, native logits and active sampler state; physical page-table hashes
differ. Two CPU tests pass; no request captures/JIT or extra model forwards.
Do not equate logical request replay with in-place full native restoration or
a native causal intervention gate. No sparse selector is promoted. The existing
last-layer suffix oracle performs extra forwards and includes cached-output
variants, so it cannot satisfy this study's constraints. Native full-state
restoration and same-support continuation remain the next engineering work.
Additional reservation 179.500 s; combined 1464.365 s, neither clean latency nor
active utilization. Original census/report and blocked LongBench IDs unchanged.

## 2026-10-24 — Complete bounded native restoration and support diagnostics; no selector promotion

Pre-generation checkpoint af0a4a5f; report results/denoising_native_causal_20261024/attempt006/summary.md.
Restore protocol fb915b0d passes one first-canvas full native continuation:
reference plus two restores have identical logits, active sampler states,
output275 tokens, RNG and native call counts;235 storage spans match at restore.
Qualification does not extend automatically to arbitrary later canvas anchors.
Preserve setter failures001/003, CPU-only002 and failed smoke005; corrected006
is separately frozen under protocol1474ac6e and passes all source checks.

Six dense native anchors yield23 supports,18 with deletion. Only current-QKV
prefix support at GLOBAL layer29/head0/queryblock0 is changed; sampler, native
acceptance/re-noise/self-conditioning/stopping/caps/EOS and RNG order remain fixed.
Feasible masks preserving current argmax/acceptance still change41/38/22 next
argmax positions on AIME18/HE70/heldoutHE42, and3/3/12 acceptance positions.
All-kept consumer changes1–6 current and4–45 next-call positions vs native;
use matched all-kept and retain native dense as separate controls.

Heldout LongBench response/current-error Spearman with next-logit L2 is0.500/
0.524; response and current-error select identical supports in all3 heldout
budget groups. K1450/2899 has0/4 feasible candidates; K2610/2899 has4/4.
No early stop flag changes. No sparse task accuracy, full-trajectory N/C or clean
timing is measured. Reject promotion of this ResponseGuard bank/proxy/benchmark.
Exploratory decision influence reduces one long-state next-argmax difference
15->6 but increases logit L2; one state and no correctness labels cannot promote
MarginGuard. The prior weak norm-bound ValidityReuse result remains preserved.
Next justified diagnostic is middle/late tile decision influence after restoration
qualification, followed by independent confirmation, not kernel optimization.

19 CPU tests pass twice; all frozen sources match. Three completed006 processes
record3779 explicit observed executions, zero request CUDA captures and3 total
JIT events. Reservation1547.987s for006,2660.187s across new causal attempts;
not active GPU time or clean latency. H100 idle at closeout. Original nine
LongBench context violations remain blocked by user instruction; full30 and
broader causal acceleration plan remain partial. Yuhan reuse, Gaussian32/C-gate,
V31 and V2 identities and prior negative results remain distinct and unchanged.

## Independent review of October24 native causal diagnostic — review only

At verified HEAD 7febadb6, rechecked attempt006 sources, analysis hashes and
publication inventory, and reran the 19 focused tests CPU-only (all pass).
The review preserves all prior conclusions/results and launches no GPU work.
Artifacts: results/denoising_native_causal_review_20261024/review001/.

Revise the causal interpretation: two measured sparse calls identify a held-mask
schedule, not isolated first-call propagation. Qualify actual native argmax and
acceptance before treating reconstructed changes as exact. The existing
correction_to_reference metric is not treatment-induced correction: its identity
control can be positive. Absolute mean-margin motion hides position-level effects.

Recommend a frozen middle/late first-canvas AA/SA/AS/SS pulse/hold diagnostic with
diverse equal-work support candidates, signed reference-winner margins,
current-error and guard-matched sham controls, and bounded scored continuations.
This gate must demonstrate distinct predictive/selection effects before an exact
MarginGuard tile oracle or response proxy is promoted. The loose norm reuse bound
remains parked. No full benchmark or kernel work is recommended, and the nine
blocked LongBench items remain unchanged. NEXT_PROTOCOL.md is a proposal, not a
new executed or retrospectively frozen experimental protocol.

## 2026-10-24 — Stop bounded pulse/hold development at qualification and bank gates

Starting7febadb6; frozen sourcec3dd9855; protocol
e0223250d0c7b225e7650e43f64fc7ec8ca4c002d65c819e4d2fbd23709ef9e3.
Report: results/denoising_native_causal_pulsehold_20261024/attempt002/summary.md.
Full proposed grid exceeded conservative forward budget before generation;
prospectively narrowed to two short development identities/four first-canvas
anchors, explicitly deferring confirmation, long items and scored finalists.

Completed AIME18 seed42 after5/9 first-canvas native/all-kept restoration and
new-measurement checks pass, including live metadata/235 spans/276 views/13 alias
groups and post-perturbation controls. Actual native winners replace topk-winner
reconstruction;48 control records have0 winner mismatches and33 tied occurrences.
Acceptance remains same-device reconstruction and is not compiled-buffer exact.
At both anchors only2/8 candidates satisfy frozen guards; no matched pair or
distinct score-selected support exists. Ranking abstains and no selected factorial
branches run. Current-call sparse state changes cannot establish future effects.

HumanEval124 after4 full-request equality fails; individual comparison fields
were not saved. Stop without weakening equality or claiming a full certificate.
HE after6 is not reached. The stage remains partial, not a completed protocol
result; do not add a RESULTS_LEDGER entry. Unrestored physical counters include
pre-anchor work, and per-pulse physical receipts are incomplete. No acceleration,
task quality, long-context or clean speed claim is supported.

24 focused CPU tests pass; independent10-trial CPU derivative check passes.
Allocated1795.510313 worker seconds,640 counted forwards, one worker exit1;
final H100 idle. Preserve unlaunched001, failed002 and CPU-reader failure history.
Do not continue confirmation or build a response proxy/exhaustive MarginGuard
oracle from this non-identifying result. ValidityReuse stays parked. Next bounded
proposal: qualification-only HE124 after4 with field-level replay receipts;
separately predeclare a bank with>=4 feasible matched within-unit alternatives.
Nine over-limit LongBench IDs, all earlier negatives and method provenance stay
unchanged. No paused campaign resumed, preemption, push or later-canvas expansion.


## 2026-10-25 — Complete user-expanded native end-to-end screen; no selector promotion

Protocol88e46d4088a094968ebbeaed05b0ce4b9cf6e824a643675eba257ac9920d35dd;
source4ac2b53f; report results/denoising_e2e_research_20261024/attempt003/review002/summary.md.
10AIME26/10HumanEval/5eligible original long-band LongBench-v2, seeds42/43,
9arms;450official scored cells,450exact full audit/clean output/N/C/T pairs.
19closeout checks,559source pins,2operational bindings and7runtime files pass;
all clean capture/JIT counts zero.32pre-generation and36final CPU tests pass.
FULL and PIECEWISE match output/N/C/T in all50cells. CurrentQKV selector-only,
native sampler/stopping/caps unchanged, no extra selector forwards; LOCAL dense.

Correct(AIME/20,HE/20,LB/10): correctedFULL12/20/2;allkept11/19/2;
inherited optimizedV316/19/4;currenterror9/19/3;response15/19/2;
marginweighted10/18/3;certifiedreuse12/19/2;sham10/19/4. V31 fiveGLOBAL
K128/K8192 work differs from new layer29 methods; never call it matched work.

Response's AIME+15pp[0,+35] is a descriptive quality lead, not identified
trajectory contraction: N/C versus sham0.998[0.946,1.040], outputT ratio versus
FULL0.874, first-canvas calls10.35 versus dense10.20. HE has1task regression.
Long response2/10 versus V31/sham4/10; calls16031 versus dense12128;
paired N/C ratio1.138[0.973,1.330]. Mean W response16.682/2.070/287.100s
versus FULL4.991/.739/63.764s. No new method supplies general quality-preserving
acceleration or clean speedup. Long confidence bottleneck persists.

First-bank response choices differ46/50cells (467units), but0matched choices
meet25%response separation; AIME has0first-bank units with4feasible alternatives.
Bank identification remains unresolved. Repeated E2E interventions do not isolate
SA propagation, AS direct effects or SS interaction. Do not claim the old partial
factorial stage complete or promote an exact MarginGuard/cheap response proxy.
Margin-weighted surrogate is not exact downstream influence. Certified reuse
refreshes15550times with5held calls and11371failed checks:park this bound;
older norm-only negative remains separate. Current output fidelity is no future
safety certificate. Next proposal is bounded operator/bank identification, then
only if qualified a fresh-from-prompt pulse/hold study with prespecified scoring.

Complete panel allocation49117.370s/405458counted forwards;earlier failed and
superseded attempts retained separately, with missing failed-V31 forward counter
and superseded all-kept exact exit allocation disclosed. H100 idle0MiB/0% at
2026-10-25T02:18:47Z.9over-limit original LongBench IDs remain blocked; no
truncation.5eligible questions cover2domains;clusters10/10/5,prior exposure and
unadjusted descriptive intervals prevent noninferiority claims. No paused campaign
resumed, other GPU workload killed, production/kernel expansion, or push.


## 2026-10-25 — Complete Stage A1; non-identifying response bank blocks native A2

At source81aae497, protocol62616624c118846e750027659e642beb5c941745c7e68604c4b06b8de3f76bf2,
results/denoising_mechanism_stage_a_20261025/attempt002 completes all24frozen
item/seed cells with19CPUtests and fresh-request observer qualification.600GQA
checks pass(max0.0042722). Native sampler/current-QKV/RNG/stopping unchanged.
The common all-kept consumer is constant at layers5/17/29 in canvas1; FULL and
PIECEWISE remain separate controls. No restoration is used or newly certified.

There are24865error/mass-matched pairs among10608candidates,with ZERO25%full
response separation for either Q-only or full-QKV.208/576units have>=4feasible
choices;short banks often structurally/guard-infeasible. Distinct choices
(185Q-only,179full-QKV vs current-error) do not identify response utility.
Even the evaluation-only best support never reaches10%next-motion gain over
current-error(max2.95%). Q-only absolute forecasts sometimes improve, full-QKV
loses slightly to dense-motion bias-carry in every task/layer aggregate, and
residual forecasting loses to carry-current-bias. No score/location qualifies
to native AA/SA/AS/SS. This is a negative identification/promotion result for
this bank and scores,not rejection of every response mechanism.

A1official scores are native controls only: FULL/PIECEWISE2/8AIME,8/8HE,2/8LB;
common all-kept3/8,8/8,2/8. Consumer effects are systematic;no proposed sparse
quality/trajectory/latency conclusion follows. Native commits/uncommitted tails,
output/48call caps,missing finals and item-cluster intervals are preserved.
127requests,64007forwards,allocationupperbound3686.62s;no campaign ceiling.
Actual model deletion is0;diagnosticQK/PV work is separately counted. H100idle.

CPU corrections preserve original450screen cells:299stale raw work fields;
no published aggregate change. Oldfirst-bank14646matched pairs still0full and
65residual-separated. PriorAIMEresponselead andHE/LBnegatives remain unchanged.
Unlaunched001 and CPUpreparation failure preserved; noGPUworker failure. Lost
launcher parent recovered by observing original FULL worker,not relaunching it.
Frozen README/executable averaging discrepancy and compressed private vectors
are disclosed,not tuned away. Independent review precedes any new protocol.
Do not launch StageB/C,kernel optimization,exhaustiveMarginGuard or unpark the
norm-only ValidityReuse track. No push;unrelated edits preserved.


## 2026-10-26 — Response confirmation and signed-bias headroom (verified)

Source: `results/response_behavior_and_stopping_headroom_20261025/summary.md`.
R protocol: `e1e54486d484d8a83b2870208c438a32de8b982fdaf1af17b2dec349fd580c93`;
generation checkpoint `5ebd3e66`. All 700 audit/clean cells complete, with 30 AIME
and 40 HumanEval questions, two seeds and five arms. Frozen legacy checks pass
24/24; supplemental legacy checks pass 200/200. New-to-Response AIME is 21/40,
equal to FULL/sham and below current-error 22/40. HumanEval is 56/60, below
FULL/sham 58/60 and current-error 59/60. No primary promotion gate passes.
Paired N ratios versus FULL are 1.1045 and 0.9766; simultaneous intervals cross
one. Clean W ratios are 4.0587 and 2.5901. No speedup or noninferiority claim.

H protocol: `849443b09b3e60934710c781804d4bb52f5211bab0b464c742e0848f84c1ede6`;
generation checkpoint `2480aa68`. Eight fresh-control cells, three identifying
development banks and ten deleting requests qualify. Forty deleting GQA checks
pass, with maximum relative error 0.004264. Neither directional rule passes
development; confirmation has no identifying banks and no pulse was launched.
Local native headroom exists without a score advantage: 15 remaining calls fall
to 12/13, while total calls increase from 767 to 2,963/2,945. Every deleting
reference and continuation scores wrong, so this cannot certify preservation.

A1 reporting corrections preserve its negative results. Exact MarginGuard and
norm-only ValidityReuse stay parked. No Stage B/C, production optimization,
paused-campaign resume or push. Preserve all negative/mixed outcomes, missing
cells, source identities, clustered intervals and physical-work accounting.
Independent review precedes any proposed follow-up.


## 2026-10-26 — Commit-boundary coupling qualified; single-pulse policies do not advance

Source: results/commit_boundary_single_pulse_20261026/summary.md and final_complete.json.
Boundary protocol9d10674b993bcb55120a6d49c2d95c4dae164ffc0b64e2a2048e6c0f654e4044,
source85d2f11d. Three historical common states and10distinct pulses qualify via
fresh complete requests. Same emitted prefix, commit inputs, all30active K/V
and numerical reset SC; earlier-stop cases change subsequent native RNG and
random initialization. Measured coupling is supported; exclusive mediation and
expected quality harm are not established. Returned scaled commit logits are
phase/temperature-dependent observations, not persistent reset SC.

Online protocol4f6d95ed03ffc22dada08d113f7ef17acc0844b764cff71136344ddf4eac6f11,
source723d4cb0, cohortb52335e8. Frozen24-question dense-only roster selects12
questions before treatment.7arms ×24seed cells complete168audit/clean pairs;
21engineering pairs pass, all168panel timings qualify. Only8anchor states,
7directional pairs, and1correct-reference exposed seed cell. All AIME was
previously exposed; targeted fallback deficiencies remain explicit.

All-kept and all pulse policies score5/8AIME,6/8HE,4/8LB; FULL/PW2/8,6/8,4/8.
Zero selector quality transitions versus all-kept. AIME's three gains versus FULL
are already consumer effects. Every pulse leaves complete AIME/LB N,C,T unchanged;
HE N increases13CE,1sham,8high,12low. All policies have higher clean W than
all-kept (paired ratios1.025–1.094). No directional rule beats both CE/sham on
any question in both seeds. CE comparisons are error-unmatched in all7direction
pairs; high/low remain matched to each other. Bank identification is distinct
from predictive/utility value. No next-policy advancement, exhaustive MarginGuard,
ValidityReuse revival, StageB/C, kernel work or speedup/noninferiority claim.

CPU addendum verifies700corrected R work rows,420historical stale raw fields,
34official rescored outputs and all10terminal equality cases. Older failed gates
remain failed.23focused tests pass; final model/runtime/source/scorer verification
passes.466requests,252435counted model calls,6.286606allocated GPU-worker hours.
One import failure before model initialization, three CPU preparation/reporting
errors and an upstream-failure relay stop are preserved; no native worker killed.
No push. H100idle. Next step is independent review with better correct-reference
opportunity coverage before any new authorized study, not automatic expansion.


## 2026-10-26 — Complete current-support discovery; previous-pair readout is no-go

Source: results/native_support_discovery_20261026/summary.md, final_complete.json,
experiment/attempt006/analysis001/ and closeout002/. Native generation source
c3f3fcdf; protocol10398a912c355dabf3d6511475a7bdf0fb3c3434c0e7055e439a724fd5bc0d70.
Baseline-only cohort checkpoint984a7abd; original support choices7742d5f3;
source-compatible continuation bindingd060138f. Qualified references from004
and early controls from005 retain their original protocol identities and are
counted once. All scientific supports, scores, guards and gates stayed frozen.

The census independently reconstructs368 controls and4953 native commits, with
one uncommitted tail/request. Correct R has no terminal-suffix U>=2 opportunity;
C/H missing winner histories remain unknown. This old confidence-trigger failure
was not a veto on the newly authorized instability/support-discovery study.

Fresh profiling completes36 questions, seeds42/43 and three consumers. FULL+fix
and PIECEWISE match72/72 output/N/C/T/RNG/forward cells. The selected12 questions
split six development/six reserved confirmation. Five development identities
are A-correct in both seeds; AIME30 is wrong/capped. Long sparse development
contexts are45–46k; no high-band sparse generalization is supported.

All202 unique supports complete native requests and official scoring:192 layer29,
6 layer5 and4 layer17. Eight early-map guard failures remain excluded without
reallocation. The early comparison has only one LongBench question/seed and uses
offline layer29 map transfer, so it is not a qualified early-layer online policy.
52 branches save local calls,102 tie and48 regress.131 executed error/mass-matched
pairs include66 different future call outcomes across five questions; masks are
not independent questions. Immediate RNG agrees202/202. SC changes188 times,
native winners/history111 and sampled/re-noised canvas hashes21; immediate
confidence/convergence flags never differ. These are propagated single-pulse
effects under the common all-kept continuation, not hold/reuse effects.

Readout/current-error/all-kept each score10/12 across every policy denominator;
FULL/PW9/12. This is a consumer difference, not selector accuracy improvement.
Sham instability10% scores9/12 because one correct LongBench case becomes wrong
and capped. No bank candidate rescues a wrong reference. No readout regression
is observed, but this is not an accuracy noninferiority result. Instability10%
passes the limited complete quality/computation screen while failing opportunity
and prediction. Its local R/CE ratio1.0368 and complete paired N/C ratio1.0269
provide no trajectory lead. The apparent complete-N advantage over sham vanishes
when the single wrong/capped-sham question is excluded.

The operator banks provide576 candidates/24 banks and1411 matched current-bias
pairs. Readout-versus-both-control identifying coverage on BOTH seeds is0/0
questions for confidence5%/10%,2/1 for instability5%/10%; required4 across2tasks.
The oracle repeated safe local opportunities occur only on LongBench, not the
required three questions/two tasks. No selector advances. The current-bias
criterion is distinct from the historical failed A1 full-response criterion.
Conditional aligned-pair forecast cosines are weak (question mean0.163; LB0.032
and0.090). Future pair alignment is evaluation-only. Eight early shared-canvas
windows miss public vectors; exact private recovery leaves56 unavailable fixed-
pair positions. Native trajectories, scalar margins and official scores are
complete; unavailable measurements are not invented.

Qualification repairs and failures are preserved: unready native history can
change a first-call stable fraction without changing active stopping state;
only that invalid fraction is excluded. A CPU float32 norm reduction caused a
false rejection and was replaced with float64 at unchanged tolerance. A remaining
raw repetition caller was corrected and tested directly. All active state,
current Q/K/V, native flags, output, RNG, forward and support checks remain exact.
All31 focused CPU cases and final source/model/runtime/scorer checks pass.
523 complete native requests,117399 counted forwards and6850.562 GPU-worker
seconds include startup/warmup/failed qualification/cleanup. H100idle; no GPU
worker killed or paused campaign resumed. No campaign ceiling was applied.

Decision: park this readout rule, norm-only ValidityReuse and exhaustive oracle/
kernel promotion. Complete smaller diagnostic leaves are published; conditional
confirmation and Stage B/C were not launched because scientific gates fail.
The broader mechanism is not universally rejected. Next independent review
should audit the131 matched native contrasts and two LongBench oracle cases,
then decide whether a prospectively identifying bank merits another bounded
study. Yuhan's inherited reuse, Gaussian32/value routing, C-gate,V31,V2 and prior
Response/A1/margin negatives retain separate provenance and conclusions.


## 2026-10-26 — Complete controlled selector by reuse lifecycle diagnostic

Evidence: results/native_support_reuse_20261026/REVIEW_HANDOFF.md, identities.json,
method_decisions.json and final_complete.json. Native source8d8e0bf6, protocol
7267a4bacaa6eabb5898b1a90253741bf7307b72200a46175702ae0890ffc6a1; choicesd6761435.
Strict full optional-audit-off source423db8c4, protocol
9b00cc93e2a1e276112e6125aabb8476a84589e165073cea48a02e952337018c.

The newly authorized reuse study completes all528 unique native treatments on
six development question clusters, seeds42/43,1344 canonical policy labels.
Nine of12 initial seed cells have feasible banks; no recruitment or later search.
AA/SA/AS/held2/refresh2/matched-change2/held4/refresh4 are complete with current
QKV, dense LOCAL/protected phases and unchanged native sampler/stopping/RNG/caps.
No restoration, hidden forward, stale values, compensation or cross-canvas carry.

Against A:194fewer/169same/165more local calls, range-11..+7. All target canvases
stop adaptively; complete requests separately contain11 native48-call events.
CE10%held4 local/ref0.91494[0.84524,0.99298], local/A0.98574, fullN/A1.04443.
Response10%held4 local/ref0.92840, local/A1.01348, fullN/A1.01969. All32 reuse
and selector gates fail. First-difference operands agree in278 nonalias cases;
54 satisfy meaningful error/mass matching.180 have smaller held attention motion,
but42of those use more calls. No favorable mediator or full acceleration claim.

Preserve five complete-behavior screens and two explicit fewer-canvas leads:
mass10%held2 and weighted-margin10%held2. Mass2 paired geometric N/A0.92680,
C/A0.92446,N/C1.00254; pooledN1775versusA1792 is a different estimand. Observed
quality10/12matchesA; FULL/PW9/12 already differ without deletion. Readout5%held2
loses a correct LongBench answer. Six distinct treatment branches regress across
two LongBench questions; no A-wrong answer is rescued.91output-capped and92missing
final responses remain in the main528, including87already-wrong AIME30branches.
No population accuracy-noninferiority claim. Original and repaired gates agree.

The old readout ordering still fails CE/direction shams on131matched/93meaningful
observed pairs and faithful original-pool100/67views. Preserve selected-pool bias
and zero imputed outcomes. Prior Response/margin already used fixed-four reuse;
their replication/A1/high-low/restoration failures remain unchanged. Yuhan,
Gaussian32,C-gate,V31,V2,readout,margin and signed-pair identities stay separate.

18focused strict-off tests plus bank parity,657official rescores,1258applied
operator checks and57alias repeat groups pass. Actual/FP32 residual median0.28935;
348/1258exceed0.5and28exceed1. All528first pulses change SC numerically in this
instability cohort. Shadow305/769checks cannot certify safety while actual mass
stays high;43later guard violations do not silently refresh pure held policies.

657native requests:114207exactrequest forwards+1044outside-execute forwards+
30initialdispatches=115281accounted calls.5500.413311GPU-worker seconds(1.527893h)
include startup,warmups,qualification and cleanup; initialization-dispatch limits
are explicit. Five serial GPUworkers finish normally. One verified waiting CPU
supervisor is SIGTERMed before any child, not a GPU worker. Empty-bank CPU reader
failure preserved; qualification003unlaunched,004strict-off passes. No resource
ceiling, paused-campaign resume or push. H100idle; unrelated edits preserved.

Decision: no reserved confirmation, clean online/V31 panel, broad benchmark or
kernel work under this protocol. Initial masks were precomputed; W/S/SN are audit
measures. Independent review may consider a separately frozen fewer-canvas
question. Do not relax these failed local/replication gates. Broader reuse and
other locations are not universally rejected. Keep every mixed/negative result.
# 2026-10-30 — Authorized multi-model value evaluation; qualified generation starts

User approved the three-model accuracy-first plan and removed the proposed
GPU-hour restriction. Use one H100 and record health every900seconds until
completion. The campaign is `results/multi_model_value_20261030/attempt001/`;
the scientific spec is `docs/MULTI_MODEL_VALUE_EVALUATION_20261030.md`.
Historical DiffusionGemma failures, frozen evidence and paused campaigns are
unchanged. This is a portability test, not a causal K/V-tying intervention.

Pinned LLaDA2.2-mini, UltraLLaDA and TraDo snapshots are complete. Their
publisher runtimes are isolated without modifying shared environments. D128
consumer CUDA parity and independent V2/V3a mask oracles pass. All five arms
pass synthetic smoke; native ports reproduce publisher final outputs on those
checks. All-kept FA4 can change LLaDA2.2 calls despite identical final text;
native and all-kept controls remain separate. These are qualification facts,
not benchmark accuracy results.

The first two LLaDA2.2 code calibrations cannot reach48–52%: median34-token
development inputs plus required first support/current KV64 protections create
a geometry floor. Preserve both attempts. Independently written specifications
for the same nonbenchmark functions have median169tokens versus HumanEval161.
No benchmark generation or score guided this correction. Attempt003 confirms
48.492767% at V2 threshold0.8944271909999159. All original calibration inputs,
failed-range results and source bindings remain intact. Other model/workload
thresholds remain uncalibrated at this checkpoint.

The full40-panel/5110-request queue is running from frozen source `da425f4a`:
native dense, all-kept FA4, mass top-k reuse4, online Gaussian32 V2 reuse4 and
singleton V3a reuse4. First complete HumanEval native shards pass independent
coverage, source/model/protocol, zero-skip and total-forward accounting checks.
Full130 RULER inputs per supported tokenizer are complete without truncation;
TraDo128K remains unsupported. No scientific accuracy conclusion is available.
Final work requires complete native shards, official scoring, paired problem
intervals, explicit work/calibration-drift audit and completion markers. A
separate development-only same-state fresh/held diagnostic is frozen and still
unexecuted; it cannot substitute for task accuracy or convergence evidence.

## 2026-10-30 — Fixed model sources and complete-coverage publication gate

The first complete LLaDA2.2 HumanEval comparison is separately recorded in the
results ledger; the three-model campaign remains incomplete. AIME calibration
on independent math prompts at the native32768 output cap confirms51.0154%
consumer sparsity at threshold0.17782794100389226. No test score was used to
select that threshold.

After the current AIME worker finished normally, kernel qualification attempt005
compared statistics groups1 versus8. V31/V2/V3a give zero mask mismatches and
bitwise-identical consumer outputs on synthetic cases. Queue004 enables this
batching only for UltraLLaDA and keeps LLaDA2.2 worker source224f8f11 unchanged.
Binding006 records per-model sources, the passing gate and its fingerprint.
The CPU monitoring process was replaced by the enhanced monitor with the same
900-second interval; no GPU worker was signaled.

Finalizer source9872ab69 waits for40panels/5110unique primary requests and an
idle GPU. It requires a coverage/fairness audit, observer-off parity for all
development diagnostic requests, official scoring and a second audit before
writing a campaign completion marker. The diagnostic adds no model forwards
inside observed requests and never changes their outputs; separate native
reference requests are explicitly accounted. Structural edits reset diagnostic
held support. Scoring records exact task-code fingerprints, per-request N/C/T,
cap status, paired problem-clustered intervals and repeated-seed output counts.
The first820 HumanEval rescores reproduce all five correct counts after the
plain-function extraction correction; historical analysis is preserved.

## 2026-10-30 — Disclose V2 AIME calibration drift without benchmark retuning

The first68completed LLaDA2.2 V2 AIME requests measure75.3832%consumer sparsity,
although independent development calibration confirmed51.0154% at the frozen
threshold0.17782794100389226. This was detected from work counters. The main
cohort threshold is not retuned. Keep the original panel and label its matched
50%sparsity comparison invalid; report its achieved work and accuracy honestly.
V31's complete90requests measure50.0002%consumer sparsity. Native/all-kept/V31
score36/29/21of90; this is a complete-arm partial-campaign readout, not an
all-method or cross-model conclusion. Shorter V31 trajectories accompany lower
accuracy, not established improved convergence.

Scoring sourcea9c5c7b9 records actual sparse-target validity on summaries and
paired comparisons and separates complete from partial panels. It also emits
all13RULER task scores. The waiting CPU finalizer was replaced only after
verifying its identity, no active children, and incomplete primary coverage.
Old attempt001 is preserved as superseded; new attempt002 runs the updated
analysis after all primary requests. No GPU worker was signaled or generation
source changed. Health monitoring continued with maximum gap900.14seconds and
zero driver errors across67receipts through17:17UTC.

## 2026-10-30 — Preserve Ultra native prefix masks and confidence tie coordinates

Before any Ultra calibration or benchmark, code review found two edge cases in
the bounded-logit adapter: the publisher can revisit unresolved earlier MASK
predictions, and topk tie behavior depends on the full confidence-vector shape.
The adapter now projects rows from the first eligible mask through the current
block and selects in full sequence coordinates. Full future-mask input, block
length, fixed unmasking schedule, random draws and native stopping remain fixed.
No Ultra benchmark record had been generated, and no existing LLaDA2.2 or
TraDo numerical source changed.

Six focused CPU tests pass. Two independent pinned-publisher CPU scenarios,
leftover previous masks and tied confidences, match outputs and all128native
pre-forward states. Record:
`results/multi_model_value_20261030/attempt001/qualification/ultra_cpu_sampler/attempt001/receipt.json`.
Fallbacke9672e29uses original qualified attention with the corrected sampler;
candidate09cfd911adds only cached held-map counting. Two-block publisher-model
parity must pass before Ultra launches. Optional counter parity failure may
retain the corrected uncached source; native parity failure blocks launch.

Scheduling prioritizes the other models' full HumanEval adapters after normal
completion of LLaDA2.2 AIME, then TraDoAIME,LLaDA2.2RULER,UltraAIME/RULER.
All40panels/5110requests, model pins and scientific settings are retained.
CPU supervisor source4dd4a2fdwaits in priority_attempt004/finalization_attempt003.
Final observer diagnostics import actual model worker sources, preventing a
sampler correction from being lost in a later development diagnostic. Verified
waiting CPU processes were replaced with no active children; no GPU worker
was signaled. Monitorf5a5760fcontinues its900-second checks and tolerates
transient non-atomic worker-state writes.

## 2026-10-30 — Qualify long-context statistics memory before enabling larger batches

Candidate3504a4aaretains the corrected Ultra sampler unchanged. Optional gate007
compares512MiBand4GiBconfigured projected-statistics budgets at Q513,KV131071,
H32,D128, with30GiBreserved to simulate model/map residency. All three sparse
selectors must give bitwise-equal masks/consumer outputs and equal work counters;
the probe records actual statistics submissions and peak GPU allocation. No
latency or end-to-end speedup is inferred from this prospective optimization.
Only a passing gate enables the larger budget. A failed optional probe retains
the original budget, while native-sampler qualification remains mandatory.

The waiting scheduler was rebound before its boundary, with no children and
no GPU worker signaled. LLaDA2.2/TraDo numerical sources and all40panels remain
fixed. At20:00UTC V3a AIME shards001/002 are complete46requests, shard003 is
healthy on the sole H100 worker, and all later qualifications remain unexecuted.

## 2026-10-30 — Native Ultra/counter qualification passes; larger memory option rejected

After the last LLaDA2.2 AIME worker finishes normally, Ultra gate006 passes all26
checks, including two-block publisher final-output parity, unchanged128calls/
twoblocks, and old/new cached-counter mask/output/counter checks. Ultra worker
source3504a4aais selected with cached held-tile accounting. Gate007 then fails
strict consumer-output equality for V3a at the larger statistics memory budget.
Retain the original configured512MiBbudget and preserve the negative probe;
do not relax the gate or enable the larger allocation. Source binding007
fingerprints both outcomes and the actual three-model worker bindings.

LLaDA2.2 AIME all five arms complete90requests each, with complete-scope
coverage/source/forward accounting passing1270HumanEval/AIME requests. AIME
V3a25/90versus V3121/90is+4.44pp with problem CI[-8.89,17.78]; this does not
establish a reliable AIME lead. V2's75.2079%operating point is explicitly
unmatched. Full numbers and provenance are appended to the results ledger.
The three-model campaign remains active. TraDo HumanEval calibrates by
computation only to50.2730% at0.17782794100389226and begins its native dense
benchmark. No GPU worker was signaled, no source or frozen cohort was edited,
and no clean latency claim is made.


## 2026-11-02 — scoped Ultra cancellation and matched AIME V2 reruns

User stopped Ultra RULER after three dev requests each reached128forwards/128tokens without EOS. Ultra AIME was previously cancelled. No accuracy claim for cancelled panels. Original completed scope30panels/4010requests remains immutable. New supplemental protocol uses accuracy-blinded transductive AIME tile counts then distinct fresh reruns to repair realized V2 target misses75.2079% and60.4505%. See MULTI_MODEL_AIME_REMATCH_20261102.md.

Ultra RULER development scoring follow-up: all three completed calibration examples receive full official retrieval credit (3/3), despite128forwards/128tokens and no EOS. Fixed Ultra scheduling makes cap usage insufficient to infer incorrect output or an adaptive-stopping failure. User cancellation remains; no full130benchmark estimate is reported. Source: ultrallada_ruler_dev_scores_20261102.json.

## 2026-11-02 — user limits AIME calibration to small samples

Stop full90calibration in attempt002 and preserve it. New attempt003 runs6fixedquestions seed42 per candidate; full90reserved for finalbenchmark. Use counts only and explicit transductive label. See MULTI_MODEL_AIME_REMATCH_20261102.md.

## 2026-11-02 — user accepts final target drift without another rerun

After six-question calibration, run the final 90 AIME requests once per model. Report actual sparsity even if it misses 48-52%, then proceed; no post-benchmark recalibration or repeat. Preserve attempt003 and its original stopping-gate evidence. Supplemental completion policy lives in results/multi_model_aime_v2_completion_20261102/attempt001/. Numerical execution is unchanged; only completion interpretation and next-model scheduling change. Any missed cell cannot support an exactly matched-50% claim.

## 2026-11-02 — complete user-retained multi-model scope; disclose import deviation

All30 retained panels /4010 benchmark requests are score-complete and independently audited. AIME V2 replacements complete90 requests per model after two six-request calibration candidates each: LLaDA2.2 threshold0.012489663701836472, calibration49.3904%, benchmark51.7157%,28/90; TraDo threshold0.025109133251762627, calibration50.6504%, benchmark49.7800%,6/90. No post-benchmark recalibration or repeat was performed. Transductive sample selection/count calibration is explicitly labelled.

The first final report audit detected different runtime/attention source hashes in both reruns. The frozen worker snapshot lacked experiments/__init__.py, so Python imported newer shared modules from the active checkout. Preserve the failed audit. Source comparison establishes identical LLaDA/TraDo generation AST and unchanged selector/consumer dependencies; an additional synthetic-only H100 audit passes216 bitwise output/map and exact counter checks, with no benchmark generation. Relevant changes are cached integer tile accounting, default-equivalent statistics grouping and health callbacks; Ultra changes are unreachable. This is an execution deviation qualified after generation, not an exact-source rerun. Actual hashes and both source identities remain in receipts.

TraDo V2 HumanEval improves over V31 by33.5366pp, question-clustered95% CI[25.0000,42.0732]pp; LLaDA V3a improves12.1951pp [3.0488,21.3415]pp. These task-specific gains do not establish a universal value benefit or causally explain K/V tying. AIME/RULER gains are uncertain; LLaDA V2 HumanEval remains10/164 at49.22% sparsity. No clean latency claim. Ultra long panels are cancelled, not completed; TraDo128K unsupported. Optional observer diagnostics from the superseded finalizer were not run; reuse counters do not establish a causal reuse benefit.

Final report: results/multi_model_value_report_20261102/attempt002/README.md, passing receipt and final_complete.json. Root user_retained_scope_complete_20261102.json names the revised scope without declaring the original40-panel protocol complete. H100 idle; the verified CPU monitor was retired after completion. STATE.json remains a historical ledger unused by this study.

## 2026-11-02 — diagnose LLaDA2.2 V2 HumanEval early-EOS failure

The 164-request V2 panel's mean/median/max output lengths are62.91/58/155 tokens versus dense243.06/224/783 and V31 218.90/193/788. All164 V2 requests end with EOS; none approaches the1024-token cap. Official extraction reports98 syntax errors,2 parsed outputs missing the entry point,3 missing final responses; among61 parsed entry points,21 are docstring-only,12 pass/ellipsis-only,28 have substantive bodies; only10/164 pass official tests. The short output is the leading proximate failure mode, not the only one.

V2 realized49.2165% consumer sparsity, inside target; AIME and RULER outputs average52.18 and28.12 tokens/request with28/90 correct and86.2308% score. HumanEval requests complete functions and typically requires over200 output tokens. The six hand-written calibration prompts had median169 input tokens but mean69.8 output tokens; calibration selected only physical sparsity and never scored correctness or complete-function termination. This is evidence of long-form code-task sensitivity, not a scorer defect or context-length mismatch.

Pinned replay (`224f8f11`, runtime SHA489b4abf, attention SHA619ec332) exactly reproduces the saved110-token, incorrect, unparseable task0 output and repeats byte-identically. At one layer10 V2 refresh, actual map34/80 kept units incl.16 mandatory equals both CUDA recomputation and independent CPU online recurrence (zero tile mismatches). This rules out a local route-map integration mismatch at that observed refresh; it does not identify the exact causal EOS logit change across routes. Same-state EOS counterfactual attempt002 did not launch because the host auto-approval review timed out before command execution, including the allowed retry. No new benchmark or calibration was run. Report: `results/llada22_v2_humaneval_diagnosis_20261102/attempt001/summary.md`.

## 2026-11-02 — implement, but do not claim, EOS-confidence ablation

Add opt-in EOS-confidence-zero candidates for dense and V2 HumanEval, leaving predicted tokens/logits, native final-transfer fallback and EOS stop intact. Protocol freezes all164 items/seed42, V2 threshold0.8944271909999159, and native32-token blocks/cap1024; no post-benchmark retuning. Two focused helper tests pass. The first host launch timed out before running; workspace fallback failed model load because PyTorch could not see CUDA, despite read-only nvidia-smi showing idle. No generation has occurred. Preserve attempts and do not claim efficacy; run with host CUDA access and score/audit before promotion. Protocol: `results/llada22_v2_eos_conf0_humaneval_20261102/attempt001/protocol.json`.

## 2026-11-02 — EOS-confidence ablation partially rescues V2 HumanEval

Fresh attempt003 completes two paired164-request HumanEval arms, seed42: dense+EOS-confidence-zero and V2+EOS-confidence-zero. EOS confidence is set to zero only for confidence-based selection; sampled EOS token, logits, V2 threshold, mandatory tiles, native forced progress/EOS stopping and cap1024 are unchanged. Official score and source/raw/accounting audit pass.

Original V2 is10/164, meanT62.9, N/request14.2, C/request3.07, N/C4.634, sparsity49.22%. V2+mask is27/164, meanT139.4, N/request55.9, C/request5.41, N/C10.322, sparsity61.53%. Paired accuracy +10.37pp,95% problem bootstrap CI[+4.88,+15.85],20 wins/3 losses/141ties. Dense+mask is142/164 versus dense141/164 (+0.61pp, CI[0,+1.83]). All V2+mask requests still terminate EOS before cap;89 have syntax errors and65 have substantive parsed entrypoint bodies; only27 pass tests. It is a real partial gain, not a complete repair. Realized sparsity leaves the48-52% target and calls/work increase greatly, so no matched-sparsity or efficiency improvement claim. Keep variant experimental.

The prior two launch attempts remain preserved and have zero generated requests. Validation protocols/results: `results/llada22_v2_eos_conf0_humaneval_20261102/attempt003/`.

## 2026-11-03 — retire EOS-confidence masking and investigate the actual V2 failure

User rejects EOS-confidence masking as the wrong objective. Retain its complete
paired run only as a negative ablation: V2 improves10->27/164, but N/C rises
4.634->10.322, sparsity drifts49.22->61.53%, and all requests still EOS-stop.
Do not use it as a V2 fix or rerun it.

The original failure is a LLaDA2.2 HumanEval trajectory collapse after fewer
canvases, not a low N/C problem: V2 has N/C4.634 versus V31 4.692 but only
3.07 versus7.84 canvases/request, mean output62.9 versus218.9 tokens, and
6.10% versus50.61% accuracy. The same V2 works on LLaDA AIME (31.11%) and
RULER (86.23%), and on TraDo HumanEval (76.22%, versus V3142.68% and V3a
47.56%). Existing selector-family offline diagnostics show V2's low retained
mass/high full-dimensional error and low mass-map IoU, but those snapshots are
not LLaDA2.2 measurements. Root-cause report:
`results/llada22_v2_humaneval_root_cause_20261103/summary.md`.

Next diagnostic is observation-only: per-canvas entropy, accepted/renoised
fractions, argmax flips, EOS/stopping state, support IoU, and equal-budget
LLaDA Q/K/V comparisons of full-dimensional attention error, retained mass,
post-attention/logit change, and argmax changes. Compare fresh versus
four-call-held maps and a mass-anchored value hybrid before new HumanEval
generation.

## 2026-11-03 — native EOS diagnostic isolates compulsory-support collapse

Completed mechanism replay on first four canonical, previously examined
HumanEval items, seed42, V2/V31/V3a/all-kept FA4. All16 observed requests match
historical output hashes/counts and both uninstrumented bookends. In every V2
case, first actual EOS writes occur on block call1, before held-map reuse.
Identical-state all-kept removes29/29 selected EOS argmaxes; V31 removes25/29.
Changing only tile identity with exact V2 counts in every layer/head removes
17/29 argmaxes and24/28 EOS predictions above0.5 confidence. One first-tile
swap/head gives the same aggregate result; it is a diagnostic, not a new method.

Direct LLaDA operator evidence replaces the earlier cross-model hypothesis:
95.23% of1280 EOS-state head/layer cases keep only first+current mandatory tiles.
Retained mass is58.06%, versus67.05% for exact-count mass support; output error
over value RMS0.18254 versus0.12957. Independent CPU statistics and recurrence
produce zero CUDA-map mismatches on160 snapshots/layers. Actual FA4 versus
mathematical masked-output relative L2 is at most0.001821. Full-V/projected map
IoU0.99163 leaves rank32 as a minor factor in these measured states.

Correct the previous AIME length claim:422632/90=4695.9 tokens/request, not52.18.
Thus output length alone cannot explain the task contrast. Frozen HumanEval
tau0.89443 makes sequential optional updates rarely pass after first support;
50% aggregate sparsity on few-tile contexts masks a positional support collapse.
Native confidence/forced-progress fills EOS and editing can reinforce it to
stable EOS-dominated blocks. Do not attribute this to an intrinsic MoE defect.

SDPA dense clean and observed runs agree within process but can differ from
historical output/counts depending on process history; preserve attempts002/004
and qualification003. Complete attempts007/008/009 retain strict saved and
observer parity, direct operator/oracle evidence, and12 count-matched logit
probes. No EOS intervention, threshold tuning, or new benchmark score. Report:
`results/llada22_v2_humaneval_diagnosis_20261103/analysis001/README.md`.

## 2026-11-03 — recheck actual HumanEval sparsity and correct optional-tile wording

User correctly questions whether V31 should have similarly few optional tiles.
Recount all820 saved LLaDA HumanEval requests, validating20 raw-record hashes
and completion markers. All aggregate eligible/kept counters and percentages
match:V3149.9780%, V249.2165%, V3a49.9902%; dense controls0%. Counts cover
mandatory and optional output-consumer Q128/KV64 tiles on actual denoising
trajectories, excluding discovery, prefill and commits. Each aligned32-token
canvas has one common mandatory KV64 tile; V2's algorithm-forced first tile is
optional under the shared mask. V31's round(J/2) includes the mandatory tile.

At J=3,4,5 V31 keeps2 total/1 optional tile, just as V2's typical first+current
support. At the four audited EOS states V2 keeps slightly MORE tiles/head
(2.056/2.041/2.034/2.075) than V31(2.000 each). All16 saved native request
geometries reproduce eligible counts; every traced V31/V3a rounded per-J budget
also exactly reproduces its kept count. Aggregate available context differs
(V24.070 vs V315.655 tiles/head/call) because generated trajectories differ.

Withdraw earlier phrasing implying V2's local optional-tile count uniquely
explains failure. Supported contrast is tile identity; exact per-head-count
mass controls already demonstrate improved retained mass/error and fewer EOS
predictions. Tile geometry gives partial final KV tiles full tile weight, so
tile sparsity must remain distinct from valid-token-pair or whole-model FLOP
sparsity. No recalibration, GPU work, generation or selector change. Report:
`results/llada22_humaneval_sparsity_audit_20261103/attempt001/README.md`.
# 2026-11-03 — current-tile-initialized V2 follow-up authorized

Implement the user's requested order: mandatory last KV64 tile first, then
tile0 through J-2, once each. New separately named variant preserves V2's
mass-on-skip and normalized-output-on-skip recurrence. Reuse original optimized
chunk kernel after state initialization; no tensor reordering or extra model
forward. Preserve original source-pinned LLaDA runtime and native EOS/editing.
Six original nonbenchmark context-matched code development prompts, seed142,
at most8 log-bisection candidates in[.01,4], target48–52%, six-prompt repeat;
then164 HumanEval, seed42 once. No post-benchmark recalibration. Prior HumanEval
exposure is disclosed. Spec: `docs/LLADA22_CURRENT_TILE_INIT_20261103.md`.
Nine CPU tests pass; CUDA checks and source/control parity required before
generation. No new accuracy result yet.


## 2026-11-03 — current-tile V2 restores code trajectory; disclose sparsity drift

Completed user-requested current-tile initialization with separately recalibrated
threshold. Original224f8f11 runtime/sampler, mandatory last tile processed once,
then0..J-2; original optimized recurrence and FA4 consumer unchanged. No EOS
intervention or top-k repair. Nine CPU tests,30 CUDA oracle/consumer checks and
12 exact original-control replays pass before generation. Six development
prompts seed142, four candidates and six-prompt confirmation select0.29084308669
at50.9271% sparsity. Full164 seed42 runs once, reaches61.3512%; honor standing
no-post-benchmark-recalibration instruction and disclose unmatched sparsity.

Accuracy102/164 versus original V210/164,V3183/164,V3a103/164,dense141/164.
All10 original passes retained and92 added. T62.9->214.2,syntax98->10,
substantive bodies28->144,N/C4.634->3.627; all164 EOS,0 caps. Strong evidence
that chronological initialization contributes to the failure, with remaining
dense gap and a changed calibrated operating point. Do not claim matched-50%
superiority or isolated fixed-threshold causality. Report and audit:
`results/llada22_current_tile_init_20261103/publication001/README.md` and
`attempt001/analysis001/`. H100 released; no further experiment scheduled.


## 2026-11-03 — nine-model-task current initialization campaign underway

User requests9 panels:3models x AIME30x3,HE164,RULER130. LLaDA/GemmaRULER128K,
TraDo32K; other methods read-only. Frozen specCURRENT_TILE_MULTIMODEL_20261103.
Accept full40–60% after near50% calibration; otherwise preserve completed result,
recalibrate from small samples and rerun. This supersedes earlier no-retuning
policy.6stratified examined prompts forshort benchmarks,13separate retrieval
samples,count-only; no90-request calibration candidates.96 CUDA/11CPU pass.
Gemma uses current mandatory suffix initialization, original GLOBAL-only,
select-step1/carry/progress/sticky native lifecycle and FA4 consumers. Old
Gemma104RULER and new130cohorts stay distinct; newTraDo32K has no old baseline.

First accepted LLaDAHE threshold.2132709665,cal50.649%,full55.666%,119/164,
T219.305,N/C3.35529. TraDo original V2 replay differs historically but repeats
exactly twice; all-kept reproduces historical. Failed attempt retained; explicit
execution_amendment001 permits repeat-qualified V2 while recording mismatch.
No original runtime/selector/sampler or historical result changed. Continue
remaining8panels with900s monitoring; no final campaign claim yet.


## 2026-11-04 — recover maintenance interruption with completed-shard provenance

User authorizes continuation after maintenance. Driver idle and no old workers.
Three complete accepted panels retained; LLaDARULER128K stopped at87/130.
Recover66 fully completed records in two shards, retain unfinished21 separately
and rerun that shard in new attempt002. Exact frozen threshold reused; numerical
source, calibration, shard hashes/coverage and private token hashes verified.
New recovery_binding and maintenance amendment preserve mixed-attempt lineage;
no old run directory overwritten. Fresh96CUDA gate and native controls before
continuation. Remaining nine-panel protocol and40–60% retry rule unchanged.


## 2026-11-04 — stop Gemma; finalize retained current-tile LLaDA/TraDo panels

User cancels DiffusionGemma for now and requests final results. No GPU worker
was running: queued Gemma attempt failed at execution-link setup before model
load,calibration or benchmark. Preserve failure,add explicit original-coordinator
scope guard; no new Gemma result. Report retained6panels/768requests only.

LLaDA new V2:AIME27/90,51.9455%;HE119/164,55.6663%;RULER128K85.2052%,49.6305%.
TraDo:AIME8/90,50.5113%;HE122/164,53.3138%;RULER32K64.718%,49.4524%.
All within40–60%; old methods remain unchanged. Full31-row comparison and
source/accounting/privacy audit undercurrent_tile_multimodel_20261103/attempt001/
publication001 and analysis001. LLaDAHE recovery is initialization+calibration,
not exactly matched50% or a fixed-threshold ablation. Other tasks do not show
universal improvement; TraDo historical V2 replay mismatch stays disclosed.
Maintenance recovery retains only66 complete old records plus64fresh;21partial
excluded. H100idle0MiB/0%,37C. No new work scheduled.


## 2026-11-04 — fill TraDo RULER32K missing baseline cells

User requests only native dense,all-kept FA4,V31,V3a on the existing130prompt
cohort,seed42; no V2 generation. Preserve prior V2 and other benchmark results.
Use original TraDo source/runtime/sampler,128cap and four-call sparse reuse.
V31/V3a exact geometry-based half-budget inclusive ofmandatory; no calibration.
Freeze source/model/data identities; CUDA independent CPU/consumer qualification,
exact all-kept replay and per-selection physical budget assertions required.
SpecTRADO_RULER32K_BASELINES_20261104;520newrequests,official fractional scores,
task statistics and paired intervals. GPUmonitor900s. Gemma stays cancelled.


## 2026-11-04 — TraDo RULER32K four baseline panels complete

Complete: 520 new requests, native dense/all-kept/V31/V3a, exact prior 130-item
cohort, seed 42, native sampler/cap/source unchanged. V31/V3a geometry half-budgets
achieve 49.9672%/49.9679%; no calibration. Scores are
64.6411%/64.8462%/63.4872%/64.9616%. Existing current-tile V2 scores 64.7180%
and re-scores exactly, with zero V2 generation. Sparse score differences are
uncertain; paired problem and 13-task-cluster intervals are reported.
Readable report: `results/trado_ruler32k_baselines_20261104/attempt002/publication001/`.
Canonical evidence: `analysis002/` under the same root. The new 35-row combined
supplement preserves prior reports.

Attempt001 CUDA gate rejected a buggy independent CPU oracle that used NaN
padded-row mass scores; corrected reference, production selector unchanged, no
benchmark records. Attempt002 passes 8 CUDA selector/consumer cases, 5 CPU tests,
exact all-kept replay, per-selection budget assertions and 16 complete shards.
Analysis001 missing-comparison-key failure is preserved; analysis002 scores/audits
all 650 records. H100 idle, no further experiment scheduled; Gemma remains stopped.

## 2026-11-04 — publish branch README for the two-model value-aware study

User requests a README update and publication to both repositories. Replace the
historical DiffusionGemma landing page with the completed LLaDA2.2-mini / TraDo
comparison, using the six-panel current-tile report and completed TraDo RULER32K
supplement at verified result commit `67304234`. Include all six accuracy rows,
current-tile denoising/sparsity statistics, native sampler and benchmark settings,
method lineage, calibration scope, original-V2 replay limitations and evidence
links. Preserve historical implementations/reports and link their documentation.
No new scores, thresholds, generation or runtime changes. Publish the same
documentation commit to origin `multi-models` and upstream
`ljy/value-aware-multi-models`.

## 2026-11-04 — new LongBench v2 high-sparsity two-model panel

New user authorization: LLaDA2.2 official short+medium (395), TraDo official
short (180), seed 42; native dense, all-kept FA4, V31/V3a top-k 512 tokens and
current-tile-initialized V2. K512 is eight KV64 tiles, not 512 tiles. Use
official zero-shot prompt/scorer, 128 output tokens, native model samplers.
Word length labels are distinct from token limits; retain all selected items,
apply disclosed official middle truncation with output reserve when needed.
Run all dense/fixed-budget arms first, then calibrate V2 count-only on six
prompt-length strata per group against measured sparsity. Approximate >=95%
V2 sparsity is acceptable; no accuracy-driven thresholds or full-panel
calibration sweeps. Spec `MULTIMODEL_LONGBENCH_V2_20261104.md`, campaign
`results/multimodel_longbench_v2_20261104/attempt001/`. Eleven focused CPU
tests pass; CUDA qualification and exact all-kept replay gate generation.
Historical campaigns and negative evidence stay intact; Gemma remains stopped.

## 2026-11-05 — add aggressive BLASST after current LongBench completion

New user instruction queues six 50%-sparsity panels, LLaDA2.2 and TraDo on
the existing AIME26/HumanEval/RULER128K-or-32K cohorts. Preserve the running
LongBench source/protocol and wait for its complete official score/audit marker.
Use the repository's aggressive preceding-seen maximum extension, lambda>1
permitted, with existing inverse-length policy and independent count-only
calibration. Thresholds from V2 do not transfer. Match all-layer denoising
scope, current protection, Q128/KV64, full-D128 FA4 consumer and four-call reuse;
native samplers/EOS/editing/caps/seeds remain unchanged. Compare to retained
historical controls with source/prompt/cap pairing and disclose attained work.
Spec `MULTIMODEL_AGGRESSIVE_BLASST_20261105.md`; no accuracy guarantees are
implied by allowing lambda above one. No Gemma or historical paused job resumes.

## 2026-11-05 — LongBench complete and aggressive BLASST dependency released

All 2875 LongBench requests scored/audited; 10 complete panels, 80 shard
receipts, private token/input hashes, actual budget checks and 382 immutable
historical files pass. V2-CTI full sparsity 98.5039% LLaDA / 98.3509% TraDo,
with fixed V31/V3a at 99.44% / 97.98% respectively. Report approximate work
matching, native 128-token cap and 99/64 middle-truncated prompts explicitly.
No full-panel sparsity retry needed. New BLASST GPU work begins only after
this scored completion marker. Its first attempt passes CUDA/control gates
but fails before calibration on an optional heartbeat lookup absent in the
old LLaDA harness. Preserve that zero-benchmark attempt; corrected source and
regression test receive fresh campaign attempt002, unchanged cohorts/runtime.

## 2026-11-05 — aggressive BLASST complete; retain short-context negatives

Six panels / 768 requests complete at aggressive_blasst_20261105/attempt003.
Independent calibration achieves final 48.20/48.03% on LLaDA128K/TraDo32K,
51.96% TraDo HE and 50.69% TraDo AIME. LLaDA AIME/HE calibrations saturate
below 48–52%; full 41.12/46.29% is inside the frozen 40–60% acceptance band.
Disclose those two misses and prohibit exact-50% claims. Keep the severe
negative results (0/90 AIME, 2/164 HE, mean output around 32 tokens) without
accuracy-directed recalibration or EOS changes. Saturation receipts confirm
two kept tiles/head/layer/forward at the higher tested thresholds; they do
not rule out untested trajectory-dependent operating points. TraDo HE ties
V2-CTI score at 122/164; paired intervals, not point ties, describe uncertainty.
All old controls remain unchanged. Two source-interface failures are retained;
new variant owns optional callback and kept-count lifecycle. CPU/CUDA/core,
all-kept replay, official scoring and immutable-evidence audits pass. H100 idle;
no additional GPU experiments scheduled.

## 2026-11-07 — TraDo AIME numerical reproducibility correction

Two process-history dependencies are confirmed by same-input interventions.
Publisher Triton RMSNorm timing autotuning selects different reduction layouts:
the first divergent prefill operation is query normalization (3 BF16 values),
despite identical embeddings/projections and CUDA RNG states. Separately,
importing FA4 loads vLLM's CUDA platform and disables cuDNN SDPA globally.
On identical Q/K/V, changing from cuDNN to FlashAttention changes 239 output
values. Same-process repeats alone did not detect either dependency.

New runtime `trado_rmsnorm_w4_sdpa_flash_fixed_v2` retains the publisher kernel,
fixes RMSNorm to warps4/stages3/ctas1 before its first forward, and holds native
SDPA on FlashAttention without an implementation override. Guards run before
and after each request. The checkpoint, sampler and attention methods are
unchanged; shared packages and historical snapshots are read-only. Source
`4a5e8e94`, binding `ec444cd5`; original correction spec plus amendment001.

Preserve failed attempt004: RMSNorm-only gives all-kept5/5 exact but dense0/5;
the gate blocked benchmark generation. Attempt006 passes four CPU tests,
same-input CUDA/FP32 gates, ten full cross-process replay pairs and ten replay
checks within full panels. Corrected AIME controls score native8/90 and
all-kept7/90. Independent scoring, private token/count joins, privacy and
972 protected historical hashes pass. Report: attempt006/publication001.

Historical controls8/90 and4/90, and earlier fresh9/90 and6/90, remain separate
and unchanged. The old unlogged numerical choices are not uniquely recovered;
matching old accuracy does not prove trajectory replay. New pins establish a
reproducible runtime, not retrospective certification of old runs. Historical
sparse arms require the same numerical runtime before matched comparisons.
No sparse reruns are scheduled here; DiffusionGemma remains stopped.

## 2026-11-07 — Analyze V2-CTI versus BLASST-CTI before further evaluation

User explicitly requested analysis before revisions/evaluation, focused on
LLaDA AIME/HumanEval. New CPU-only completed-evidence analysis:
`results/llada22_value_blasst_analysis_20261107/attempt001/`. No model forwards,
GPU work, new scoring or method revisions. Nine selector/consumer source
fingerprints match the frozen protocol;1461historical files remain unchanged.

Do not claim BLASST-CTI inherently selects better equal-budget masks. HumanEval
V2 sparsity55.666% versus BLASST50.098% differs materially; prompt-length
strata and paired outcomes implicate allocation but do not isolate causality.
Pooled AIME/LongBench work also hides per-request differences. Current-CTI
same-state output error/mass/mask overlap is not recorded in these campaigns.

V2's preserved mass/output state is a selection surrogate. Both refresh and
held forwards discard it and use ordinary FA4 sparse attention. Even a skipped
tile with zero local residual can change final masked output after a later
retained tile. Evaluate final consumer error, sketch fidelity and reuse age
before adding output correction. C-gate HumanEval uses uniform weight4 on
81.5% of selection events; calibration nearly cancels that scalar, and held
maps cannot react to updated weights. Successful and unsuccessful paired
outcomes remain in the report. Confidence is not measured attention sensitivity.

Prospective priorities: identical-state/count mask diagnostics, independently
tested length adaptation and retained-support objectives, then a monotone
BLASST/value hybrid. Multiplying a negative maximum gap by value discrepancy
inside exp reverses intended protection; multiplying outside exp is sensible
but unvalidated. Preserve native first-call C-gate in the primary arm, all
sampler behavior, historical failures and stopped DiffusionGemma. No new
evaluation scheduled by this analysis.

## 2026-11-07 — Gate LLaDA kernel optimization before performance claims

Optimize V2-CTI and native C-gate as new opt-in implementations, preserving
native sampling and frozen thresholds. Keep all historical runs unchanged.
Use the stronger explicit Flash SDPA decode control alongside all-kept FA4;
shared prefill/commit remain the frozen Triton block-causal implementation.

Do not promote scaled online mass after its one-tile128K native mismatch.
Retain the original FP32 log-mass recurrence. Do not widen the projection
tolerance after the TF32x3 cache misses it on2 of16.7million elements; the
next candidate uses reference FP32 CUBLAS projection. Native attempts001/002
are failed gates, not latency/accuracy results. Attempt003 is frozen and
waiting for an idle H100 with900-second health monitoring; unrelated peer
GPU work is protected under AGENTS.md.

Separate producer all-seen mass from admission only because preserve-mass
advances on every tile independently of keeps. New ETA/observation/cache/FA4
probes need CUDA and native validation before promotion. A differently tiled
full-PV consumer is not bitwise equivalent to FA4 merely because its FP32
error passes. Keep optimized all-kept controls and disclose trajectory drift.
If eliminating native full-prefix K/V copies, apply that cache optimization
to matched dense controls too. No full-benchmark quality or dense-speed claim
is established by CPU properties, offline compilation or synthetic timings.

## 2026-11-08 — Publish tested LLaDA kernel schedules and enforce task-wide GPU ownership

Keep optimized V2-CTI/C-gate as explicit opt-in variants. Exact log-mass and
reference FP32 projections replace rejected scaled-mass/TF32x3 variants. The
best tested path caches committed projections, packs GQA discovery, overlaps
producer mass with warp-local admission, conditionally executes full PV and
reuses compact split-FA4 maps. Native first/reset C-gate protection and sampler
behavior stay unchanged. Shared KV staging is applied to dense controls too.

168clean native timing requests completed across three source-bound families;
final pilot report is results/llada_value_kernel_20261108/publication/attempt001/.
Core improvement14–35% does not meet dense refresh parity. Report native
trajectory changes and the new-consumer all-kept control; six previously
examined questions cannot establish general quality preservation. Official
pilot scores, actual work/N/C/T, FP32 absolute/tail errors and failed attempts
are public numeric evidence; raw generations remain private.

User explicitly authorized a persistent GPU reservation across iterative
idle gaps. UUID advisory lock plus exclusive-process/private MPS ownership
was driver-tested; all compared arms use the same MPS runtime. Hold through
final audits/reporting, then restore the original mode and verify release.
Protect peer jobs and do not use GPU busy loops. Scope and usage are recorded
in AGENTS.md and docs/GPU_RESERVATION.md. This is an operational reservation,
not a security boundary against root. No peer workload was preempted.

## 2026-11-08 — Authorized LLaDA method refinement and full native panels

Sourceefd3cee2/bindingca416ca7; specLLADA_VALUE_REFINEMENT_20261108.md.
User explicitly requests both small matched-state diagnostics and actual
HumanEval164/AIME30×3seed evaluations. Four isolated refinements: inverse-length
V2 threshold, retained-support recurrence, bounded monotone BLASST×value score,
and extra first-history C-gate refresh. Three original sparse references and
fresh denseFlash/allkeptFA4 controls complete nine arms,2286full requests.
All original native inputs/caps/samplers/scorers preserved. Keep the existing
FA4 consumer to avoid conflating method changes with newer kernel rounding.

Each sparse cell gets six-prompt count-only calibration, at most8candidates,
48–52% target, no final-score-directed retuning. Record fine-grained allocation
and both positive/negative official results. Diagnostics alone do not imply
task accuracy.20focused CPU tests pass before CUDA/replay gates. Full source,
input, model hashes and1462historical files bound in new immutableattempt001.

Task-wide GPU reservation is acquired and driver-enforced; unauthorized direct
CUDA denied, authorized client passes. Keep lock across all coding/run/report
gaps;900shealthmonitor and one worker. Release only after final audits/report.
Historical/stopped model scope unchanged. No new-consumer speedup or accuracy
claim is inherited from the separate six-question kernel pilot.

## 2026-11-10 — Completed refinement review: no consistent cross-task winner

Final reviewer independently rescored2106requests from16complete panels;
all worker scores match. Authorized scope reduced AIME to seven arms after
retained-support V2; preserve cancelled hybrid/early2cells without imputation.
HumanEval all nine arms complete. Frozen generation sourcecc1c2996/binding
1222dfe9 unchanged. Final artifacts:
`results/llada_value_refinement_20261108/final_review_20261110/attempt002/`.

Length adaptation improvedHE124→135 but AIME26→25 with47.4%more denoising
calls. Allocation becomes closer to BLASST across context lengths; this alone
does not establish comparable task quality. Retained-support state fixes the
projected selector/consumer denominator mismatch but has no robust accuracy
advantage. NativeCgate scores137HEbut22AIME; early2refresh loses7HEcorrect
while adding73.4%discoveryQK. Hybrid adds2HEcorrect with uncertain paired
interval and twoQKdiscoverypasses; AIMEcancelled. Do not promote these as a
general improvement or infer native accuracy from the early-state diagnostic.

Retain four achieved-sparsity misses without retuning. Report paired problem
intervals with AIME's3seeds clustered,previouslyexamined exploratory scope,
and no noninferiority/speedup inference.128shards,28sourcehashes,19model-file
stats,calibration/count/private/scorer/allocation/privacy checks and1462old
hashes pass; all254all-kept outputs/counts match historical. Automatic900s
GPUhealth met despite hourly interactive worker checks. Reservation released
only after final reporting/audits; see final resource receipt for restoration.

## 2026-11-10 — Narrow the AIME causal claims using saved evidence

Offline report `results/llada_aime_failure_analysis_20261110/attempt001/`:
no model forwards/CUDA. LengthV2matchesBLASSTallocation reasonably across
input andcurrentKVlength bins,but loses8requests; shortestpromptthird12vs21
accounts forallnetdeficit. Sharedprotocol isfairfornativecomparison; it is
notidenticalstate/mask/layerbudgetevidence. PriorIoU.998wasplainV2withper-head
countretuning on128–320keystates,not deployedlengthV2. ActualthresholdCPU
replaygivesIoU.940 andsmallerlengthV2earlyoutputerror;97%ofbenchmarkwork
at>=1024keysunobserved. Cannotattributeaccuracygap tothatlimitederrorprobe.

CgateAIMEfailureisnotuniformunderallocation orclassicshort-outputcollapse:
15BLASST-onlysuccesseshavenumericCgateanswers,moreattention,andnativeEOS.
Confidenceweighting'slifecyclechangesacrosstasks; causalharmfuldecisionsnot
recorded. Exactrootcause remainsopen. BLASSTshortermeanismostlyshorterfailed
solutions;sharedcorrectlengthV2/BLASSToutputsaverage3304/3303tokens. No
fasterper-canvasconvergenceoruniversalshortnessclaim. Allpriorhashesintact.

## 2026-11-10 — Separate preservation failures from beneficial sparse deviations

Read-only evidence and pending proposal:
`results/llada_value_causal_proposal_20261110/attempt001/`.
Dense Flash fails all seeds of02/04 despite BLASST succeeding; question16
instead isolates loss of a correct dense/original-V2 result. Short prompts
06/08 succeed under length-V2/Cgate. Do not infer a causal prompt-length
effect from the three-question concentration. The smallest-tercile deficit
versus BLASST is not the same as length adaptation's effect versus original V2.

Propose common-state causal interventions and full native continuations on
failures and successful controls before promoting one cumulative omitted-value
error candidate. Its full-reference triangle bound is an attention statement,
projected only when using Gaussian32, and neither certifies logits nor solves
an incorrect dense trajectory. It is a distinct method, not online V2/V3a.
Test Cgate query identity against uniform per-call/permuted weights without
neutralizing native first/reset4. User explicitly requested review first;
implementation, new calibration and generation remain unstarted. Existing
completed-review artifacts were hash-verified; historical evidence unchanged.

## 2026-11-10 — Prioritize online V2 and issue a separate full-D128 worker scope

User requests a detailed handoff for an external worker. Primary direction is
online V2-CTI and query protection; full-information cumulative omission-error
control is an independent direction, with full-D128 selection throughout to
remove projection as a confound. See
`results/llada_online_v2_investigation_20261110/WORKER_HANDOFF.md` for source
identities, failures/successes, causal controls, conditional minimal refinements,
benchmark gates, reservation/monitoring requirements and hand-back fields.
No new computation or method implementation was started for this handoff.

The actual pinned sampler performs T2T, loop escape and DELETE/SPLIT edits.
Its gate captures pre-operation greedy predictions and later observes
(~mask_index)|mt2_index before structural edits. These observations are not
automatically identical to executed-token stability. This semantic distinction
is source-verified; its causal role remains unmeasured. Require event traces
and matched-work native interventions before altering the history mapping.
Preserve the native primary control and first/reset4; name new variants.

## 2026-11-11 — Online-value investigation: completed panels and bounded diagnostics

Worker source through641029e0; frozen protocol and fullpanel choices committed
before generation, original numerical snapshot224f8f11/model e4f77d25;
batch1/native sampler/originalFA4/MPS/reuse4unchanged. Report and supervisor
hand-back: `results/llada_online_v2_investigation_20261110/publication/attempt001/README.md`
and `results/llada_online_v2_investigation_20261110/WORKER_HANDOFF.md` section13.

All chosen full HE164/AIME90 panels complete: jointlength+retained131/28,
scalarhistory135/21, separatefullD128cumulative135/32, all sixfullSP48–52%.
BLASST historical128/33; nativeCgate137/22. No general online gain established;
fullD128 is a separate costly full-information direction, not improved onlineV2.
Exact countmatchedselectedheads have similar/slightlylowerlengthV2attention
error thanBLASST; no universal mask-fidelity deficit proved. Finalaccuracy
and lower attention error remain distinct. D128 restoresAIME16all3seeds,
but02/04stay0/3; causal explanationunresolved.

134nativecontinuations/38exactshams include later4K andnonuniformhistorysites.
HE110queryweightpermutationrepairswith2tilechanges(58->56kept,14/16exacthead
counts);naturalcountcausalsensitivity,notperfectbudgetproofornewmethod.
Actualweightedriskvoterparity57states,395/6480voteschangeidentity. Scalar
fullresults donotshowconsistentimprovement. Eventhistorysemanticdistinction
measured,notprovenaccuracybug; nativeLLaDAT2T/loop/editsarenotmonotoneunmasking.

Independent879focused/fullrescoresand134continuationrescoresmatch,96shards,
102traces+5extrareplays,1492historicalfilesunchanged;private/source/count/
scorer/privacychecks pass. Fullpanel exactprompt/generatedallocation unavailable
(relativeKVthirds retained;fiveprobe requests exact), and no nativecentered/
onlineD128/executionreset/everycallrefresh candidate promoted. Failures/nulls
preserved. Previouslyexaminedexploratorycohorts; pairedquestionbootstrap,
no speedup/noninferiorityclaim. Resource release receipt will close this entry.


2026-11-11 10:28UTC resource closure for online-value investigation: tested
reservation release verified DEFAULT/0MiB/noGPUclients; publication/attempt001/
resource_release.json. Main-agent CPU scientific review pending.

## 2026-11-11 — Independent main-agent review accepts scores with causal limits

New review: `results/llada_online_v2_investigation_20261110/supervisor_review_20261111/attempt001/`.
Recomputed all 879 focused/full official scores and 134 continuation scores:
zero differences. Checked 96 shards, 38 exact shams, source/model-stat/input/
scorer bindings, calibration and work joins, publication totals and 1492
unchanged historical files. No new native generation; released GPU state
verified live. Original worker report and evidence remain unchanged.

Joint length+retained and scalar gating do not establish a general online
improvement. The separate D128 cumulative method restores AIME16 but cannot
isolate projection from its objective change. AIME02/04 remain unresolved;
joint has a partial 1/3 repair on04. Correct the conceptual claim: original
refresh and held outputs both use ordinary masked FA4, with preserve-mass
state only in routing. Neither small mean attention-error differences nor
near-equal pooled sparsity establish task-level mask superiority. Preserve
query-identity, allocation, executed-history and reuse as distinct hypotheses.

## 2026-11-13 — Fresh DiffusionGemma campaign handoff; independence and reuse resolved

User reopens only DiffusionGemma AIME26/HumanEval for six methods: V31,
V2-CTI, BLASST-CTI, length-adapted V2-CTI, native C-gated V2-CTI and a
full-dimensional cumulative-bound selector. Explicit answers authorize
reuse of validated native runtime, upstream FA4, prompts/scorers and GPU
infrastructure, while sparse selectors/custom kernels are implemented freshly
without reading/copying old sparse code. Uniform four-call reuse without
sticky retention or cross-canvas carry is confirmed for all six arms.

Worker handoff: `results/diffusiongemma_fresh_methods_20261113/WORKER_HANDOFF.md`.
Checkpoint config was read directly: five GLOBAL layers, D512, 16 Q/2 KV
heads; canvas256. Full-information selection must use D512, and all current
canvas/boundary tiles are mandatory. Keep LOCAL/prefill/commit native dense.
Retain established Gemma thinking ON and 8192 output caps, AIME30 x3seeds and
HumanEval164 xseed42. Target 48–52% physical GLOBAL denoising tile sparsity,
including mandatory support. Fresh FULL corrected dense, PIECEWISE dense and
all-kept controls; optimize and qualify before final calibration/generation.

Old stop guards/failed attempts remain immutable; the new instruction opens a
new campaign rather than reviving old coordinators. Preparation read protocols,
metadata and mathematical definitions, not old sparse source. No worker/model
generation/reservation was launched. Live GPU ownership remains for the worker
to verify. Detailed reporting, privacy, integrity and hand-back requirements
are in the new brief; no new result is claimed.

## 2026-11-13 — Fresh Gemma campaign qualified and running

Final frozen root `results/diffusiongemma_fresh_methods_20261113/attempt002/`,
protocol a97908fd; bound at58a65ea7. Fresh six selectors/customkernels from
mathematicalbrief, uniformr4/no sticky/carry;GLOBAL5/11/17/23/29only,D512,
all current/boundarytiles mandatory,LOCAL/prefill/commit native dense.
Ninearms inclfreshFULL/PIECEWISE/allkept, AIME90+HE164=2286finalrequests,
thinkingON8192caps. Serialcoordinator startedHumanEvaldenseFULL; no results
orcalibrationaccuracy claimed yet. Worker mutable progress:
`results/diffusiongemma_fresh_methods_20261113/WORKER_HANDOFF.md` section12.

Materialruntimeamendment before finals: defaultnativeInductorfailed cross-
process reproducibility despite sameRNG/canvas/weightfingerprints/layer0
attention. NativeeagerFFN/logitsmatch; selectedmode3 backend=eager/customops
all retainsactualFULL/PIECEWISEgraphs andFA4. Four native crossprocess traces,
36method/controlrequests+18finalsourcereplays exact;newFULLsameoutput/N14as
PIECEWISE andzero warmcaptures. Do notpoololdInductoraccuracy/timings.
Native sampler/acceptance/re-noising/EOS/stoppingunchanged. D512upstream
sparse-listbinding failedpartialmaskgate; newindependentTritonconsumer
passes53operator+42adversarialchecks(.004gate), rows32/cachedheldlists
profile-selected;allfailed/partialattemptspreserved. No previousproject
sparse implementations read/copied/imported during this freshcampaign.

Persistentreservation results/diffusiongemma_fresh_methods_20261113/reservation/
attempt001 held, exclusive/privateMPS,automatic900shealth. Native private
logitcapturefilledrootdisk duringdiagnosis;checksum-verifiedsecondaryvolume
relocationpreservesoriginalprivatepaths; nohistoricalevidence removed.
Prepared194taskprompts re-encodeexactwiththinking;gold/template/source/model
bindings frozen. Next: all18panels withindependent6prompt countcalibrations,
o final retuning; clean timing/commonstateoperator/scorer/source/shard/
privacy/fairness/historyaudits,report,thenverifiedrelease. Othermodels and
historicalGemma stopguardsremainunchanged; no remotepush.



## 2026-11-13 15:12 UTC — Fresh Gemma scoring representation and geometry

Before any official scoring, detected that native vLLM display strings strip
final-channel special tokens required by the frozen extractor. Saved IDs
preserve them. Canonical checkpoint decoding(skip_special_tokens=False)
exactly equals native HF decoding for1476/1476 HE outputs; saved displays
exactly equal stripped decoding for1476/1476. Preserve all raw evidence and
restore only scorer text representation, with source-bound reversible wrappers
in scoring-only postattempt002. Official extraction/numeric/functional scoring
unchanged; no output generation, EOS, sampler, cap or threshold modification.
No correctness used for calibration. Four synthetic boundary checks pass.
Mandatory current256 canvas geometry leaves no optional first-canvas half-
budget tile for162/164 HE inputs and30/30 AIME inputs. Native captures and
completed-record mandatory counters agree. This constrains fine-grained mask
comparisons; it is not proof of an accuracy mechanism. Final results pending.


## 2026-11-13 16:27 UTC — User pauses fresh Gemma and releases resource

Explicit user stop/free instruction supersedes holding the H100 through final
report. Positive PID/start-time/command checks preceded SIGTERM to all4task
coordinators/workers; no other workload targeted. Tested reservation release
restored DEFAULT,0MiB,noGPUprocesses,lockavailable. Saved2166/2286primary
requests,16completepanels,C-gateAIME60/90partial,cumulativeAIMEunstarted.
No official accuracy scored. All partial/private evidence and frozen thresholds
preserved;646sanitized snapshot files,816historical and492priornew-scope
hashes verified. RESUME.md and pause/attempt001 contain source/missing-cell/
shard/hash/release receipts. Resume only after explicit instruction, in new
reservation/immutable continuation with numeric replay; do not append old
partial runs or change their hashes. This is a user pause, not a completed
campaign or automatic worker failure.


## 2026-11-16 18:04 UTC — Fresh DiffusionGemma continuation completed and audited

Explicituserresume usednewreservationattempt003 andimmutablegeneration
attempt004(protocolcec143c7), keepingqualified14primarysourcesunchanged.
Eightfixedtask/controlreplays undernewMPSowner reproduced savedoutputs/all
counts. Continuedonly30missingCgateAIME requests atfrozentau pluscumulative
AIMEcalibration+90. All2286primaryrecords complete with originalprotocol
hashes/provenance; no mutationofoldpartial/supersededattempts. Independent
canonicalofficialscoring reproduces2286primary+164supersededcorrectness
values exactly;144primarylogicalshards andsource/model/gold/template/scorer/
privacy/history audits pass. FullSPdrift/misses retained withoutretuning.

RawAIMEFULL47/90,V248,BLASST48,length54,Cgate48,cumulative53; HEFULL158/164,
V2157,BLASST158,length/Cgate/cumulative159. Reportachievedwork andpaired
question-clusterintervals; donotclaimsparsemethod superiority/noninferiority
fromsmallexploratorydifferences. FULL/PWidentical254/254, allkeptdifferent
trajectorieskeptseparate. NativeInductor exactdriftcause remainsunresolved;
qualifiedgraph-preservingbackend=eager/customopsall/FA4consistentacrossarms.

18requesttimingcells passedexactbenchmarkoutputs/N/C/T/work withzero timed
newcapture/JIT. Measurements arefixedrequestsamples, notcleanfullcohort
speedup; fullnativeattentionmodule/isolatedS/GPUbusyseconds unavailable.
RecoveredD512allocatorretriesincalibration andtimingwarmuppreserved.
Publication002passes878fileprivacy/sourcehashaudit; redactsonequeueargv
hostpathwithsource/publishedhashes. Publication001 andreportdrafts preserved
unpublished. Report003isreviewableworkerreport. Onlyafterallgatesandreport,
releasedlease18:02:11UTC; verifiedDEFAULT,0MiB,noGPUprocesses,zeroECC,
UUIDlockavailable. Allownworkers/coordinators/keeper/MPSgone. No execution
pending; supervisorscientificreview remainsseparate. Evidenceunder
results/diffusiongemma_fresh_methods_20261113/attempt004/.


## 2026-11-17 — Independent supervisor review of fresh DiffusionGemma complete

Reviewed completion commit `d752f667` on `multi-models`; no new model generation
or CUDA evaluation. Independently reproduced all 2,286 primary and 164
superseded official correctness values. Seven focused CPU tests pass. Verified
full checkpoint/source/input/scorer/shard identities, 878 published artifacts,
816 historical and 492 preserved files, and byte-identical C-gate 60+30 joins.
Primary worker reports and completed campaigns remain unchanged.

Length-adapted V2 leads observed AIME accuracy (54/90 versus BLASST 48/90)
at 45.08% versus 45.05% GLOBAL sparsity. Independently checked prompt-length
tertiles also match within 0.20 percentage points; gains are +1/+3/+2 correct.
Individual-request sparsity still differs (mean absolute 2.90 points), and the
paired question-clustered interval is [-4.44,+17.78] accuracy points. No
superiority claim. Cumulative D512 is promising; C-gate's HumanEval 159/164
at 67.84% sparsity is a distinct operating point, not a matched-50% result.
The qualified eager compiler backend and separate all-kept consumer control
remain essential qualifications; default Inductor drift is unresolved.

Independent report: `results/diffusiongemma_supervisor_review_20261117/attempt001/README.md`.
Machine-readable audits, paired contrasts, allocation and validity checks are
alongside it. Full tables remain in diffusiongemma_result_tables_20261117.
No clean full-cohort speedup demonstrated. H100 read-only check: DEFAULT,
0 MiB, no compute processes; no reservation acquired. No experiment running
or new launch authorized by this review. Supervisor scientific review complete.


## 2026-11-17 — LongBench v2 readiness audit: fresh Gemma needs adaptation

CPU/source-only audit; no new generation, reservation or sparse-source edits.
All frozen project/upstream hashes still match; 12 existing CPU tests pass.
The launcher remains AIME/HumanEval-only, max_model_len=12288. Pinned text
config supports 262144 positions; a new experiment limit needs GPU qualification.
Found a partial-canvas C-gate integration issue: native observer returns 256
padded rows while Gate.weights asserts history length equals actual query rows.
CPU reproduction passes 256 and raises for 128/255. Fix valid-row observation
and accounting or guarantee full-canvas headroom, without changing native math.
This boundary was avoided by completed short-prompt panels.
Cumulative D512 materializes 16 GiB tile means at 128K plus same-size temporaries;
streaming/chunking and new length/memory/operator gates are required before launch.
Freeze explicit cohort, token limit, thinking/output policy, scorer and sparsity:
fresh Gemma's thinking-on/8192/~50% differs from old LongBench128/K512/~98%.
Prompt construction must explicitly set thinking and canonical final-channel
scoring; do not import old sparse selectors or silently reuse benchmark thresholds.
Evidence: results/diffusiongemma_longbench_readiness_20261117/attempt001/README.md.
No new benchmark was launched; historical evidence remains unchanged.


## 2026-11-17 — Full503 LongBench worker assignment prepared, revision002

User authorizes all503 LongBench v2 items on fresh DiffusionGemma, six selectors
plus native FULL/PIECEWISE/all-kept, with kernel optimization before final panels.
Explicit clarified budget:128 optional prefix KV64 tiles (K8192) PLUS all
mandatory current/boundary tiles. Stage A completes full503 controls/mass results
and binds actual pooled mass sparsity; only then Stage B independently count-
calibrates threshold methods to that measured target and runs full503 panels.
No fixed50/85/98% target, no full-panel calibration trials or accuracy tuning.
Uniformr4 selected-support refresh/held semantics remain; this does not import
the other task's dense-refresh behavior. ThinkingON/8192 output and common128K
with disclosed middle truncation; clean full-cohort timing required against FULL.

Worker handoff: results/diffusiongemma_longbench503_k8192_20261117/WORKER_HANDOFF.md.
Contract: docs/DIFFUSIONGEMMA_LONGBENCH503_K8192_20261117.md.
Dispatch message: MESSAGE_TO_WORKER.md beside handoff; assignment.json and
preparation_receipt.json bind revision002. Superseded initial preparation is
archived. No worker spawned or new LongBench implementation/generation launched.
The separate prefix/dense-refresh AIME/HumanEval task retains its reservation;
new worker may prepare CPU files but must wait for verified release/handover.
All running/completed experiments and frozen sources remain untouched.

## 2026-11-17 — Fixed-prefix mass ranking with dense refresh complete

- New independent source79aeffe1, protocol597f6052, results/diffusiongemma_prefix_dense_refresh_20261117/attempt001. Based only on reviewed fresh d752f667; top30 AIME/top2 HE wholly-prefix KV64 tiles plus all mandatory current/boundary support. Dense refresh uses unchanged D512 consumer, followed by three held calls. No calibration, K adjustment, sampler/runtime/LOCAL changes or October selector.
- AIME47/90,52.22%,actualGLOBAL36.51%; HE158/164,96.34%,49.80%. Fresh half-mass47/90 and149/164. HE paired+5.49pp95%[+1.22,+10.37],13wins/4losses; AIME0pp[-11.11,+11.11],question clusters. Previously examined exploratory cohorts, joint budget/refresh intervention, no isolated-cause/noninferiority claim.
- Refresh actualsparsity0%, held50.70/70.99%; selected refresh masks50.71/71.14% are separate. Actual tiles/validkeys/QKpairs and first/subsequent canvases recorded. Mandatory boundary support does not consume quota; violations/fallbacks0. No matching-to50% adjustment.
- New N/request300.68/56.16, startedC23.28/6.33, committedC22.28/5.33, pooledN/C12.92/8.87,T5628.9/1238.7. Stop/cap52/38 and163/1; one canvas reaches48 in each. HE160parsed substantivefunctions,3syntax,1no-final,0missing-entry/stubs;158pass.
- Eight matched current-MPS fixed-request timing cells pass output/N/C/T/work replay and zero timedcapture/JIT. AIME29/HE127 seed42 new medians14.119060/1.723130s; FULL9.411743/1.012034, all-kept13.681552/1.436692, half-mass17.279516/.655099. Different native trajectories; no full-cohort speedup inference.
- All254official scores independently reproduce;16shards,10CPU/48GPU cases,18historical replays,17checkpoint hashes,4693protected files, source/input/scorer/privacy/fairness audits pass. Two analysis-only Python failures preserved with new-leaf recovery, no generation/scoring reruns. Published182sanitizedfiles,8project-root path redactions.
- H100 released after reporting/audits:DEFAULT,0MiB,0processes,ECC0,UUIDlockfree,ownedMPS/keeper exited;4729.298s exclusive allocation, not busyGPU seconds. Comprehensive final_report/attempt003 and worker_handoff.json under the new root; historical results/failed attempts/stopped scopes preserved.

## 2026-11-17 — Count-selected K960 AIME operating point completed

- Authorized AIME-only90request follow-up,source9fc261e7,protocol942aa35c in results/diffusiongemma_mass_k960_20261117/attempt001. Only optionalprefix quota changesK1920toK960(30to15KV64tiles);mandatorycanvas additional. Freshmassscore,D512consumer,denserefresh/r4,model/runtime/native sampler/prompts/seeds/scorers/caps unchanged. No thresholdcalibration/Kretuning orOctoberselector.
- Count-only prior trajectory bounds predicted49.99–50.04%/49.89–49.98%; actualnewpanel49.9562%GLOBALconsumer sparsity. Refresh0%,held69.4448%,selectedrefreshmask69.4660%;selected versusconsumed separatelycounted. Actualeligible264089920,kept132160640,skipped131929280;fallbacks/quota violations0. Discovery602336133120QKpairs,37480passes,not included in sparsity claim.
- Official45/90(50.00%),seed42/43/44correct16/17/12. NativeFULL47,all-kept50,half-mass47,V2-CTI48,K192047. VersusK1920,-2.22pp,95%question-cluster[-8.89,+4.44],4wins/6losses;versushalf-mass[-12.22,+8.89],12wins/14losses. Previouslyexaminedexploratorycohorts;no superiority/noninferiority ormatchingrequestallocationclaim.
- N26710,startedC2082,committedC1992,T503258;perrequest296.78/23.13/22.13/5591.8,pooledN/C12.83. Stop51/outputcap39;threecanvases at48calls. Allscope/mandatory/boundary/validkey/discovery counts retained;LOCAL/prefill/commitdense.
- Current-MPSAIME29seed42cleanmedianK96013.515614s,N483,C33,T8192;nativeFULL9.418015,N460;all-kept13.715948,N508;half-mass17.465837,N641;K192014.106740,N515. Eachwarm2/timed3,exactoutput/N/C/T/work andzero timedcapture/JIT. Distinct native trajectories,onefixedquestion,no full-cohort speedup claim.
- Independentofficialscore90/90agrees;8shards,10CPU/72independentCPU-CUDA/consumerchecks,9historicalreplays,5timingcells pass. Allsource/model/input/scorer/shard/budget/privacy/fairness/historyaudits pass,17checkpoint hashes and5326protectedfiles unchanged. No new failedworkers. Portable105sanitizedartifacts,zero pathredactions,independent exportaudit pass.
- H100released afterreport/audits:DEFAULT,0MiB,0computeprocesses,ECC0,UUIDlockavailable,MPS/keeperexited;3151.351550sexclusiveallocation,notGPUbusytime. Reportfinal_report/attempt001/README.md andworker_handoff.json undernewroot;oldcompletedresults/failedattempts/stoppedscopes andconcurrentLongBenchworkpreserved.


## 2026-11-17 — LongBench revision002 development pickup (not a result panel)

At source c80694a4, own reservation acquired only after host idle/UUID lock and
prior release verification. New isolated source namespace,5687 protected-file
inventory,503 frozen thinking-on prompt inputs (230 middle-truncated), cap8192
and common128K retained. Real-row gate tests and tested paged/D512 operator
gates pass. Native FULL initializes/repeats through122361 prompt+8192 output
with exact within-path replay and historical short control agreement.
New selected-page FA4 is a distinct consumer numerical identity; actual native
integration and all required full-model/replay/work gates remain pending.
Stage A primary generation/calibration remain zero; no reference sparsity or
accuracy result. Complete qualification/optimization before any primary panel.


## 2026-11-17 — Explicit native FP32 threshold-boundary adjudication before LongBench primary

At development source78ade90a/80136103, strict native-state FP64 mask audit
found oneC-gate tile difference(layer5/head5/qblock1/tile659), risk.0100000131059
versus.01. OriginalCUDA,optimizedCUDA and independentCPUFP32 agree on skipping;
all other inspected native head/block/method tiles agree withFP64. Preserve
failed strict gate and diagnostic; retain existingFP32 >= threshold comparison
without tolerance bands, mathematics orparameter changes. Do not claimFP64
bit identity. No primary generation/calibration oraccuracy examination yet.
Ninety native cache-content checks and18six-method integrated audit/clean
smoke requests pass; final cross-process/clean gates still pending.


## 2026-11-17 — Preserve originalD512 long-address failure and newMPS recovery

Old fullD512 standalone122617-key native-state profile illegal-addressed;
int32mean-offsetexceedsINT32_MAX,consistentwithsource,notsanitizerproved.
MPSservice subsequentlyrejectednewclient807. Gracefulownlease001release
restoredDEFAULT0MiB0clientsECC0;ownlease002acquiredafterverification.
Alloldfailedattempts retained,no primary/calibrationoutputs. NewMPS allpath
replay mandatory before finalprimaryfreeze. Safe32Ksubstateprofilepasses
original/boundedidenticalmasks,8.039/.09375GiBextra,21.039/15.885ms,no model.
No algorithmchange andnofull128Koldprofilepassclaim.


## 2026-11-18 — LongBench full503 reference generation/scoring reviewed, timing pending

All2012StageAauditrequests/32shards complete. SupplementalCPUcoverage/source/
quota/mandatory/r4/LOCAL audit passes;independentcanonicalofficialrescore
2012/2012agrees. FULL253/503,PIECEWISE253,allkept250,mass251;FULL/PIECEWISE
outputhashes503/503same. Masskept2306134880/eligible26075244800,actualGLOBAL
91.1558457162%includingmandatory/allcalls. Do notfreezeadaptivecalibration
target untilrequiredStageAclean503replays/scoring/workaudits finish.
No threshold oraccuracy-directedtuning;cleanFULLrunning,ownlease002held.
Partialcompletion,notfinalpanels/latency/noninferiority. Supplementalreview
underdiffusiongemma_longbench503_k8192_20261117/attempt002.


## 2026-11-18 15:44 UTC — STOPPED AT USER REQUEST; GPU released

The computational worker and all automatic coordinators/monitors stopped. Owned
reservation 002 was released at 15:43:35 UTC. Verified DEFAULT mode, 0 MiB used,
no compute processes, no uncorrected ECC errors, and an available UUID lock;
the holder, private MPS server and keeper exited. Nothing will auto-resume.

All 2,012 Stage A audit requests completed and were independently rescored:
FULL 253/503, PIECEWISE 253/503, all-kept 250/503, mass ranking 251/503.
Actual mass GLOBAL sparsity is 91.1558457162%, including mandatory support and all
calls. Clean timing saved FULL 63 (one complete shard) and PIECEWISE 10 (partial
shard); the other arms have none. All 73 saved clean records match audit outputs
and trajectories, with zero timed capture/JIT/retry events. The interrupted
request and KeyboardInterrupt evidence are preserved without a fabricated record.

Stage A remains incomplete; the calibration target is unfrozen and no adaptive
calibration or evaluation has started. There is no clean full-cohort latency or
speedup claim. Any continuation requires explicit user instruction, a fresh lease
and new immutable continuation leaves. Frozen evidence and failed attempts remain
intact. Stop/setup checkpoint:
results/diffusiongemma_longbench503_k8192_20261117/stop_20261118/attempt001/README.md.


## 2026-11-20 (Hong Kong) — RULER4K GLOBAL-only value selector result

At comparable pooled GLOBAL sparsity, exact mass ranking had the highest
observed sparse score (89.67). V2-CTI reached 88.64 and used 685 denoising
calls against mass's 715 and BLASST-CTI's 719, with comparable clean request
latency across those three arms. Cumulative D512 scored 88.21. Its complete
refresh averaged 2.507 ms per GLOBAL attention module, versus 0.943 ms for V2.
The single-seed paired score intervals against both sparse controls include
zero for both value methods. Record this as a completed limit of current
GLOBAL-only R4 routing on RULER4K. A copy-reduced FA4 probe passed exact
native V2 parity but left request latency effectively flat. Static-buffer
graph replay reduced dispatch time only in the synthetic probe.

[Complete experiment and evidence](../results/diffusiongemma_ruler4k130_global70_20261120/attempt001/final_report_attempt001/README.md).

## 2026-11-21 — Match native FA4 arithmetic before GraphWalks sparsity comparisons

GraphWalks all-kept now uses the native dynamic bidirectional reduction and
native-resolved KV split count on the selected page tables. On 30 live GLOBAL
states the original consumer changed 3,290,982 of 62,914,560 BF16 output
elements. The repaired consumer matched every element. Corrected FULL,
PIECEWISE and repaired all-kept returned identical tokens and ordered
denoising trajectories on both qualification graphs, with official F1 of
1.0 at 45K and 0.0 at 90K. With trajectories matched, all-kept still took
1.31× and 1.29× the corresponding FULL clean request time. These are
two development controls. The held-out quality and latency tests proceed
under the repaired implementation.

[Same-state evidence](../results/diffusiongemma_graphwalks_global_20261121/qualification/consumer_parity/attempt002/README.md) ·
[Qualification acceptance](../results/diffusiongemma_graphwalks_global_20261121/qualification/attempt002/controls_complete.json)


## 2026-11-22 — DiffusionGemma GraphWalks 45K development sweep complete

Source `4f73e316`. The 30 paired development graphs yielded 570 independently
rescored rows, with 506 new scored requests, 64 reused rows
and 160 new count-only requests. LOCAL remained dense.
Corrected FULL, PIECEWISE and all-kept matched exact trajectories on 30/30 graphs.
All-kept macro F1 was 0.2652. BLASST-CTI first crossed the 0.05 F1-loss
threshold at B=256 with F1 0.2030 and 68.71% GLOBAL sparsity. Exact mass
first crossed at B=64 with F1 0.0656 and 92.78% sparsity. Neither baseline
crossed the 20% mean-call inflation threshold. Both value methods had
higher point F1 than exact mass at B=64 within 0.5 percentage points
of achieved sparsity. Both paired 95% intervals include zero, and
all four deterioration contrasts had a sparsity mismatch at an endpoint.
The H100 returned to Default with zero compute clients, memory use and uncorrected ECC errors.
The 62 unexposed 45K graphs remain in the confirmation reserve.

[Verified report](../results/diffusiongemma_graphwalks_global_20261121/attempt003/publication/attempt001/summary.md) · [Completion](../results/diffusiongemma_graphwalks_global_20261121/attempt003/final_complete.json) · [Release verification](../results/diffusiongemma_graphwalks_global_20261121/attempt003/gpu_release_verification.json)

## 2026-11-23 — DiffusionGemma GraphWalks 45K BFS sweep complete

Source `6247172d`. The 50-question BFS panel independently rescored all 800 rows across four methods and four budgets. It used 560 new scored generations, 240 imported development scores and six fresh control qualification generations. LOCAL, prefill and commit remained dense.
The full cohort had 6 of 24 sparsity-matched pairs, and the 31 previously untouched questions had 2 of 24.
V2-CTI had the highest F1 point estimate on the full cohort at B=512, with 0.5270 F1 and 42.03% achieved GLOBAL sparsity.
C-gate V2-CTI had the highest F1 point estimate on the previously untouched subset at B=256, with 0.5677 F1 and 74.34% achieved GLOBAL sparsity.
The H100 returned to Default with zero compute clients, memory use and uncorrected ECC errors.
At B=64 on all 50 graphs, V2-CTI beat BLASST-CTI by 0.1342 F1 at a 0.365 percentage-point sparsity gap. The pointwise paired 95% interval was [0.0032, 0.2693]. On the 31 previously untouched graphs the matched gap was 0.0770 with interval [-0.0985, 0.2567].

[Verified BFS report](../results/diffusiongemma_graphwalks_global_20261121/attempt004/publication/attempt001/summary.md) · [Independent verification](../results/diffusiongemma_graphwalks_global_20261121/independent_review/attempt005/final_audit.json) · [Completion](../results/diffusiongemma_graphwalks_global_20261121/attempt004/final_complete.json)

## 2026-11-23 — GraphWalks follow-up stopped before runtime execution

The fresh GraphWalks selector replay and 90K BFS pilot were bound in immutable attempt007 but could not launch. The sealed interpreter fingerprint is present, yet its `vllm` module is absent. A discoverable vLLM 0.26.0/Torch 2.11/Triton 3.6 environment fails the pinned vLLM 0.30.0/Torch 2.13.0/Triton 3.7 identity and was not substituted. The latest measured trade-off remains the independently rescored 45K panel. No 90K quality or latency claim is made.

## 2026-11-23 — Recover the pinned GraphWalks import environment

The bare interpreter reproduces attempt007's missing vLLM import. The
original launch overlay restores the exact runtime identity from the
sealed 45K sweep. The pinned vLLM extensions, DiffusionGemma model module
and FA4 backend import with CUDA visible on the H100 host. Verify the
same environment for the supervisor and its workers. A fresh lease
still needs native control qualification before experimental requests.
[Host preflight](../results/diffusiongemma_graphwalks_global_20261121/independent_review/attempt008/runtime_preflight.json) · [Worker instructions](../results/diffusiongemma_graphwalks_global_20261121/FOLLOWUP_WORKER_HANDOFF.md#bind-the-recovered-runtime-before-reserving-the-gpu)

## 2026-11-23 — 90K BFS pilot is unmatched and replay remains pending

The recovered overlay enabled a fresh lease and exact three-control qualification. Attempt012 completed 60 independently rescored 90K BFS pilot requests. Exact mass and BLASST were near the 74% target at 76.30% and 76.12% achieved GLOBAL skip. V2 and C-gate were 95.38% and 90.24%, so their quality comparisons are unmatched. V2 had a negative point F1 gap versus corrected FULL. C-gate was near corrected FULL point F1 but its paired interval included zero. No latency or confirmation claim is made. The native-state replay and clean timing remain pending.

## 2026-11-23 — Native-state replay passed parity without a promoted refresh path

Attempt013 replayed one archived BFS row at each of 45K and 90K for exact mass, BLASST-CTI, V2-CTI and C-gate. Contiguous and paged discovery summaries matched exactly and native support and trajectory parity held through the audited refresh states. Candidate/reference clean ratios were 1.0127/1.0097, 1.0134/1.0196, 1.0041/1.0113 and 1.0036/0.9976 respectively. No refresh path was promoted. The replay scope is diagnostic and smaller than the full prespecified six-question set. End-to-end clean timing remains pending.

## [D-010] 2026-11-24 — Gate 0 locks the two-model portfolio and preserves the native-plugin boundary
- **Decision:** Keep LLaDA2.2-mini and DiffusionGemma-26B-A4B as the Gate 1 portfolio. Use corrected DiffusionGemma FULL with `FIX_51994=1` and `FA4_LOCAL_FIX=1`, and retain PIECEWISE and repaired all-kept controls. Treat DiffusionGemma as the D=512 hybrid vehicle and LLaDA2.2-mini as the all-global headroom vehicle.
- **Evidence:** Gate 0A host runs completed 45K corrected FULL, PIECEWISE and all-kept controls with identical native trajectories. The measured corrected FULL W was 26.179 s and all-kept W was 34.036 s on 682 denoising forwards. LLaDA2.2-mini completed a short native H100 smoke. The 120K smoke was preserved as an OOM probe. The optional third model had no local checkpoint within the timebox.
- **Impact:** Gate 1 uses the two verified models and does not claim a third-model result. Native SparseD, MAGE, RISA-read-plan and Step-dLLM score cells remain pending because their production adapter wiring was not present in the Gate 0 attempt.

## [D-011] 2026-11-24 — Gate 0 Attempt 002 remains partial pending native external coverage
- **Decision:** Accept the corrected H100 runtime, full-layer FA4 measurements, and mathematically corrected shared-state projection audit as verified Attempt 002 evidence. Do not mark Gate 0 complete while the four external selector families lack full native RULER and GraphWalks cells with clean replay parity.
- **Evidence:** `results/gate0_baseline_defect_20261123/final_report/attempt002/summary.md`, `gate0a_roofline/attempt005/`, `gate0b_sota/attempt002/`, `gate0c_analysis/attempt002/`, and `reservation/attempt003/`.
- **Impact:** Gate 1 planning may use the corrected runtime and diagnostic projection tables. External-plugin quality, paired intervals, and end-to-end comparisons remain pending.


## [D-012] 2026-11-25 — Gate 0 Attempt 003 locks native external evidence and Full-D diagnostics
- **Decision:** Accept the Attempt 003 native selector harness and completed native cells as Gate 0 evidence. Lock DiffusionGemma-26B-A4B and LLaDA2.2-mini for Gate 1. Use Full-D BF16 centroids with bounded boundary shortlists as the primary value representation. Keep projected-V and Core+Value as diagnostic ablations.
- **Evidence:** `results/gate0_baseline_defect_20261123/final_report/attempt003/summary.md`, `gate0b_sota/attempt003/`, `gate0c_analysis/attempt003/`, `gate0a_roofline/attempt006/`, and `final_report/attempt003/gpu_release_verification.json`.
- **Limits:** DiffusionGemma exposed rows await independent official rescoring. LLaDA native cells use the 13-row frozen development manifest. RULER32K and HumanEval/AIME follow-up cohorts were not launched because no pinned Gate 0 input runner was available. No speedup, noninferiority, or general accuracy claim follows.

## 2026-11-27 — Close Gate 0 Option B Attempt 004 with official CPU scores

Use the independently verified score joins from Attempt 004 for the 36
external cells. The B1 reference is all-kept plus the sealed curve at each
nominal sparsity. The B2 official CPU results replace the inline
`no_final_response` outcomes for analysis. Preserve B2 Step-dLLM as the
executed log-mass variant and record the identical MAGE sparse step 0 and
RISA-plan output hashes at each HumanEval target. B4 pairs nominal seed
labels by problem and retains each three-seed cluster in resampling.

Report measured calls, canvases, output lengths and achieved skip alongside
accuracy. Clean replay evidence is available for B1. The B2 replay W and
B3/B4 audit W support descriptive accounting. The DiffusionGemma cap and
RNG differences limit the matched-control interpretation of the score
intervals.

[Audit and closeout](../results/gate0_baseline_defect_20261123/final_report/attempt004/summary.md) ·
[Source and scoring receipt](../results/gate0_baseline_defect_20261123/final_report/attempt004/receipt.json)

## 2026-12-04 — Close Gate 1.6 with Gate 2 still sealed

The three matched-discovery synthetic operator comparisons met the
one-sided speed threshold. Retain the post-receipt allocator abort and
measured support distributions when interpreting the result. The grouped
D512 discovery passes the FP32 and legacy numerical tolerances and
exceeds 4× discovery speedup at both long lengths.

Only the two disjoint RULER4K scalar fits completed. Native validation
and ablations remain pending. Gate 2 is No-Go on this evidence. The H100
release was verified after orphaned MPS cleanup, 28 minutes after the
14.5-hour hard deadline.

[Closeout and source pins](../results/gate1_6_wave_jdtc_20261203/final_report/attempt001/summary.md)

## 2026-12-05 — Close Gate 1.7 as Redesign

- **Held tails are stale.** Every tail (Jensen, exact-LSE, ESTRA, FlashBlock residual) is computed
  at the refresh call and reused on held calls 2–4. No tail form wins on all panels, so tail
  compensation is dropped from the method claim.
- **rc2 helps quality but not latency.** The commit-synchronized refresh at canvas call 2 is the
  only robust quality fix (+5.85 / +6.28 pp at LLaDA RULER4K 97%). It raises the LLaDA refresh
  fraction from about 0.33 to about 0.6.
- **Latency baseline correction.** LLaDA latency claims must use the exact split-KV fold dense,
  because FA4 `num_splits` is inert for its GQA layout. Against that baseline the Gate 1.6B
  operator speedups reverse at ≥32K.
- **Gate 2 decision.** W1 and W2 do not beat Exact Mass @2B in any cell. Gate 2 stays sealed.
  Redesign targets: a cheap commit-time refresh, a split fused sparse consumer, and pre-registration.

[Final report](../results/gate1_7_dllm_native_alg_20261205/final_report/attempt001/summary.md)

## 2026-12-06 — Close Gate 1.8 as No-Go

- **Fast kernels do not rescue rc2.** exp2 GQA discovery plus fused selection cut the LLaDA 32K
  refresh from 73 to 50 µs, about one fused dense call. rc2 still refreshes about 61% of calls, so
  W1 stays at about 0.92× dense at B=1.
- **Equally optimized Exact Mass dominates at 4K.** With the same fused selector, packer and
  consumer, EM@3B on the r4 schedule is cheaper than W1 at every LLaDA state. At B_lat it ties or
  leads W1 (4K97 −3.69, 4K95 −0.47) with fewer calls.
- **Latency comparisons must use identical packers.** The first final pass packed EM lists with the
  legacy torch argsort when one split won. That reversed the 4K comparison; it was fixed and
  re-measured before reporting.
- **Transferred ε fails non-transductively.** It gives 66% skip on eval vs a 50% calibration target,
  and HumanEval scores 57.32. A successor needs a pre-registered per-request budget rule.
- **Gate 2 decision.** Seven of the eight GO criteria fail; only DG latency passes, at its lenient
  threshold. Gate 2 stays sealed.

[Final report](../results/gate1_8_commit_sync_fast_20261205/final_report/attempt001/summary.md)

## 2026-12-06 — Close Gate 1.9 (sub-linear residual mass) as No-Go

- **Branch gate: no sub-linear discovery.**
  - The A1-FP8 coarse pool keeps ≥ 95% of R1 retained mass and has ≥ 0.90 needle coverage at x4 on LLaDA.
  - But the coarse FP8 read plus top-M already costs as much as the exp2 exact discovery at 32K.
  - The full A5 refresh chain is 1.07–1.94x fused SplitDense, and Direction B (dense with a per-tile summary)
    is 1.97–3.06x.
  - Exact discovery plus the held call alone is 0.54x dense at LLaDA 32K B = 1, so the LLaDA ≤ 0.50x target
    is out of reach for any rule on this consumer.
- **The exact per-layer residual budget (R1) fixes the ε transfer failure.**
  - The selection rule: global top-K residual mass with K = U·ceil(B), cap 2B and no offline ε.
  - Non-transductive LLaDA HumanEval-50 scores 81.10 at 46.1% skip, vs 57.32 for Gate 1.8 W1 at 66% skip.
  - Skip is set by the budget, not transferred from calibration: 96.65 / 95.00 / 94.89% on RULER 4K97 /
    4K95 / 32K95, and 46.1% on HumanEval against a 50% target, because short prompts always keep their
    mandatory tiles.
- **bos_subtract is the one knob that matters.**
  - It ranks tile 0 without token 0's mass; the consumer's exact BOS-0 fold is unchanged.
  - Gains: +2.25 at 4K97, +3.46 at 32K95, +17.29 on DG GW-45K B = 64 (n = 15, wide intervals).
  - Retired by the screens:
    - R2 (online cross-layer dual): −9.62 at 4K97.
    - rc2 for R1: no gain at f 0.55.
    - Cap 4B: −1.41.
    - A5 sub-discovery: accuracy-neutral, not cheaper.
- **R1 beats Exact Mass at equal budget, not at equal cost.**
  - At the same B and skip, R1 + bos beats canonical EM@B by +28.88 at 4K97, +30.90 on DG GW-45K and +14.03
    on HumanEval.
  - But the winner's refresh costs 1.6x dense at 32K; the one-program R1 selector and the BOS logits add
    34 µs over Gate 1.8's fused EM selector. So B_lat is ≥ 3B.
  - At B_lat the same-discovery Sub-EM leads: 4K97 −3.83 [−7.74, −0.15], 4K95 −4.55 [−7.60, −1.60] (winner
    minus Sub-EM).
  - A successor must make R1 selection nearly free (the parallel fast path, built but unvalidated here) before
    its budget advantage can show at equal latency.
- **DG GW-45K B = 256 collapses (19.72 vs 48.29 for EM@B).** The masks are well formed. A mass-allocated
  budget across units fails on this cell, as Gate 1.7 W2 did (19.78), while a uniform per-unit budget does
  not. A successor must screen every budget it claims.
- **Process.** The agent session was killed at 09:30Z. The persistent lease then sat idle for 4.9 GPU-h
  (10:54–15:45Z), which forced a reduced Stage 3 and skipped Stage 3.5. The queue design kept every result
  and failed attempt.
- **Gate 2 decision.** NO-GO: all six criterion groups fail. Gate 2 reserves stay sealed.

[Final report](../results/gate1_9_sublinear_rmass_20261206/final_report/attempt001/summary.md)

## 2026-12-07 — Close Gate 1.10 (native-FP8 Q_probe + floored R1) as No-Go

- **The FP8 Q_probe discovery is cheaper, but not enough.**
  - One-stage native-FP8 e4m3 discovery: 21 µs vs 28 µs exact at LLaDA 32K B = 1, so 1.3–1.6× cheaper rather
    than the projected 2.5–3.4×. The per-tile epilogue limits `_qprobe_scores` (about 1 TB/s), not HBM.
  - LLaDA batched attention: 0.47–0.66× of fused SplitDense (target ≤ 0.45). DG 45K: 0.49× (target ≤ 0.40).
- **Floor.** The ⌊B/4⌋ per-unit floor (`fl=q`) was frozen.
  - `max(1, B//4)` lost −3.24 at 4K95, where B = 2. The two rules are identical for B ≥ 4.
  - The floor lifted DG GW-45K B = 256 from 19.72 (Gate 1.9) to 32.95 on exact discovery and 46.24 with the
    frozen FP8 rule (n = 15). The floored marginal scored 47.96 on exact discovery.
- **lse vs amax.** The cost rule was pre-registered before any accuracy existed, and lse cost +3.19% (> 3%), so
  amax was frozen. lse showed no consistent accuracy gain: −3.31 at 4K95, +1.91 at 4K97, −4.88 on HE and −3.46
  at 32K95, all with CIs spanning 0.
- **Q_probe subsampling breaks R1, not FP8.** The frozen 8-row probe loses −20.17 at 4K97 and −34.15 on
  HumanEval vs exact discovery.
  - The same probe ranks well enough for Sub-EM: HE FP8 Sub-EM@B scores 70.73.
  - All-row FP8 probes (`qp=32`, diagnostic) recover exact accuracy: 4K97 72.15 (−1.37), HE 79.88 (−1.22).
  - But qp32 costs 1.10–1.26× dense on this kernel.
  - Retire subsampled-probe R1. A successor needs cheap all-row FP8 QK, or a ranking selector.
- **E2E.** The full-model CUDA-graphed LLaDA2.2-mini decode step (cosine 0.9917 vs HF) has dense attention at only
  12–42% of the step. The method reaches 1.04–1.21× batched (target ≥ 1.30×). Attention-only sparsity cannot
  meet the E2E target at 32K–128K, B ≤ 8, on this model.
- **SGLang 0.5.16** serves LLaDA2 natively through generic `RadixAttention` backends and has no block-sparse
  hook (Option A).
- **Gate 2 decision.** NO-GO: all six criterion groups fail. Gate 2 reserves stay sealed. 4.378 GPU-h, release
  verified.

[Final report](../results/gate1_10_fp8_floored_r1_20261207/final_report/attempt001/summary.md)

## 2026-12-07 — Close Gate 1.11 (all-row native-FP8 WGMMA discovery + floored R1) as No-Go

- **All-row FP8 discovery is now cheap.** The single-launch, all-query-row e4m3 WGMMA discovery
  (`experiments/gate1_11_kernels.py`) is faster than exact BF16 discovery on real masks:
  - LLaDA: 1.95–3.50× at 32K–128K, B = 1–8;
  - DG: 2.21× at 45K and 2.59× at 128K.
- **Root cause of the earlier kernels' cost.** Every Gate 1.6–1.10 discovery kernel compiled with tensor strides in
  `do_not_specialize`. That blocks Triton's divisible-by-16 specialization, so no cp.async pipelining was ever
  emitted (offline TTGIR check).
  - Strides are length-independent multiples of 16, so letting them specialize keeps a single compile per launch
    configuration.
  - The v2 kernels are bitwise-equal to v1 (tested).
- **Freeze.** The pre-registered rule plus addendum001 chose amax, then f1.
  - lse gained +2.99 for f1 but lost 2.30 for fm, and the rule needs +2.0 for both ranks.
  - Summed margin over HE-50, 4K97 and DG256: f1 −7.40 vs fm −15.87.
  - The floored marginal ranking (`fm`) does not transfer to LLaDA: −5.86 vs f1 on 4K97, CI [−10.26, −1.63].
- **Systems criteria pass.**
  - Attention is strictly below fused SplitDense / paged FA4 and below EM@2B at every gated state: LLaDA B = 4/8
    0.419–0.550; DG 0.441 and 0.272. DG 45K misses its ≤ 0.44 target by 0.001.
  - E2E batched decode step: 1.247× at 8×64K and 1.315× at 4×128K, vs EM@2B 1.123× and 1.177×.
- **Accuracy fails on 4 of 8 cells.**

  | Cell | Score | Threshold |
  |---|---|---|
  | HE | 78.66 | 79.5 |
  | 32K97 | 85.64 | 87.5 |
  | 4K97 | 69.58 | 71.5 |
  | DG GW-256 | 39.37 | 44.0 |

  - HE beats FP8 Sub-EM@B by +6.10, but the CI is [−0.61, +12.80] (CI > 0 required).
  - The LLaDA misses are each within noise of Gate 1.9's exact-discovery R1, but all lie 2.4–4.0 below it.
- **Bootstrap caveat.** Two arithmetically equivalent all-row FP8 discoveries (Gate 1.10 qp32 and Gate 1.11)
  differ by 2.58 on 4K97 with a CI that excludes 0. Item-bootstrap CIs understate trajectory-level variance, so
  thresholds 1–2 points below the exact reference need repeated trajectories to verify.
- **Gate 1.10 correction.** Gate 1.10's batched E2E passed `U × quota` per request, so its numbers reflect a
  budget of about 2B. Gate 1.10's files are left unchanged.
- **Gate 2 decision.** NO-GO. Gate 2 reserves stay sealed. 4.186 GPU-h, release verified.
- **Next.** Keep the rule. Pre-register a powered accuracy check (seeds per item on 4K97, 32K97 and HE; a larger DG
  GraphWalks cohort) before any selector change.

[Final report](../results/gate1_11_finalize_fp8_allrow_20261207/final_report/attempt001/summary.md)


## 2026-12-08 — Close Gate 1.11B (single-arm `f1_lse` verification) as No-Go

- **Scope.** D-041 pre-registered one arm, `f1:2:fl=q:bos=1:disc=afp8:dm=lse`. It was run with the frozen Gate 1.11
  code (kernel sha256 `e4fdf1e8…`, unchanged) on the eight exposed development cells, with matched same-discovery
  FP8-LSE Sub-EM controls, own-mask latency and the batched 20-layer LLaDA E2E. 2.576 GPU-h; release verified.
- **Interpretation, frozen before generation.** The per-state dense bounds of criterion 2 and the E2E bars of
  criterion 5 are pass conditions; 0.88× EM@2B is a reported target. Under the D-039-style CI-only reading,
  criterion 2 passes.
- **Kernel hygiene closed.** 94/94 Gate 1.11 kernel + policy tests pass on the final launch tables `e4fdf1e8`,
  including 0 recompiles across 5 unseen lengths and the one-graph refresh-chain captures.
- **`lse` vs `amax` (paired, item bootstrap).**
  - LLaDA: HE +0.61, 32K95 −5.00, 32K97 −1.92 [−3.08, −0.77], 4K95 −3.83, 4K97 +2.99.
  - DG: HE +2.44, GW-256 +7.02, GW-64 −2.83.
  - The two modes score identically on 75–92% of LLaDA items.
  - The Gate 1.11 evidence for `lse` (4K97 +2.99) reproduces exactly, but does not generalize to the other LLaDA
    cells.
- **Cost of `lse`.** Discovery is about 30% slower than `amax`. LLaDA B = 4 attention is 0.619 (32K) and 0.518
  (128K) vs dense; the `amax` chain on the same maps gives 0.569 and 0.477. E2E is 1.231× and 1.292×, vs 1.247× and
  1.315× for `amax`.
- **Determinism correction.** Rerunning the same arm reproduced RULER4K-97 item for item, so the LLaDA pipeline is
  deterministic for a fixed kernel. The Gate 1.11 "trajectory variance" caveat (qp32 vs afp8, 2.58 points) reflects
  numerically different discoveries rather than stochastic run-to-run noise. Repeated trajectories therefore need
  distinct sampler seeds, not reruns.
- **Gate 2 decision.** NO-GO. Gate 2 reserves stay sealed, and no third model was touched.
- **Next.** Do not lock `f1_lse`. Any model-scoped discovery mode (`amax` LLaDA / `lse` DG), or an exact tile-0/BOS
  hybrid, is a new arm with its own pre-registration.

[Final report](../results/gate1_11b_verify_f1_lse_20261208/final_report/attempt001/summary.md)

## 2026-12-08 — Close Gate 1.12 (unified convex L2-MR, D-043) as No-Go

- **Scope.** One parameter-free convex L2-MR allocator for both LLaDA2.2-mini and DiffusionGemma-26B-A4B:
  - minimize Σ_u R_u²;
  - zero floor, cap 2B, exact `bos_subtract`, r = 4, ε = 0;
  - FP8 all-row discovery with the frozen Gate 1.11 kernel `e4fdf1e8…`.
  Stages 0-5 were run on the exposed development cohorts. 4.431 GPU-h; release verified.
- **Stage 0 (FP8 forensic): keep the frozen discovery.**
  - BOS-excluded scales + exact BF16 tile 0 cut RMSE by 1.5 % / 1.3 % (bar ≥ 20 %).
  - Per-tile scales are worse on LLaDA (+15 % RMSE).
  - FP32 accumulation equals WGMMA, so the residual error is quantization.
  - Scale tricks are closed as a lever.
- **Stage 1.** `select_l2mr` is within 1.05x of `select_floored_r1` for `l2_unit` and `l2_rowmax`. `l2_rowmean` costs
  1.22x at DG B = 256 and was excluded by a pre-result amendment.
- **Stage 2.** The screen was pre-registered (`screen_plan.json`). No arm met all bars:
  - `l2x:2:dm=lse` passed 32K-95 (89.87) and HE-50 (80.49), but missed 4K-97 (67.82) and GW-256 (39.52).
  - The single `fl=1` refinement scored 89.49 on 32K-95 against a bar of 89.5.
  - `l2x:2:dm=lse` was frozen as the best complete arm.
- **Stage 3.**
  - 4 / 10 cells pass: 32K-95, 32K-97, HE-50 (threshold only) and DG HE-50.
  - Significant loss vs `f1_lse` on 4K-97: −4.74 [−9.22, −0.41].
  - Gains vs `f1_lse` on LLaDA 32K: +5.77 (32K-95) and +4.23 (32K-97).
- **Negative result.** The Stage 0 E2 / needle-recall proxy predicted 4K-97 gains that did not appear in accuracy.
  - On DG GW-256 both L2 arms run away to the 32,768-token cap on items f1 solves in under 3K tokens: 5 / 15 vs
    1 / 15.
  - Minimizing Σ R_u² with a zero floor is not a lossless allocator on these exposed cells.
- **Gate 2 decision.** NO-GO (D-043 criteria 2-5 fail). Gate 2 reserves stay sealed, and no third model was touched.
- **Next.** Do not lock L2-MR. A regime- or model-scoped hybrid with f1 would be a new, separately pre-registered
  arm. The GW runaway rate is a cheap pre-screen worth adding.

[Final report](../results/gate1_12_l2mr_lossless_20261208/final_report/attempt001/summary.md)

## 2026-12-08 — Close Gate 1.13 (principled zero-floor allocation + fast lse, D-045) as No-Go

- **Scope.** First-principles zero-floor, zero-cummin allocators (R1-Geo, Renorm-L1 / L2; R1-Rel, R1-Pow and the
  `r1_gf_005` floor-like boost as diagnostics) plus a fast per-tile `lse` FP8 discovery, unified across LLaDA2.2-mini
  and DiffusionGemma-26B-A4B. Stages 0-5 ran on the exposed development cohorts. 4.568 GPU-h; release verified.
- **Pre-result amendment.** After the Stage 1B selector bench and before any Stage 0 result, Stage 0 candidates were
  restricted to forms within the D-045 criterion-1 selector bound (≤ 1.05x `select_floored_r1` on every state).
  This removed `r1_geo_unit` (1.056x) and both worst-row Renorm forms (1.125x; also 46 % rank-non-monotone), each
  of which had won its Stage 0 family head-to-head, and R1-Rel (1.131x), which had lost 2–5 to R1-Geo anyway.
- **Stage 1: fast lse adopted.** `lg2.approx.ftz.f32` plus an lse-specific launch table gives 1.120x geomean over the
  frozen `e4fdf1e8` lse with 0.0 error on real events and 130 / 130 identical outputs on 4K-97. The FMA-polynomial
  `exp2` is slower than the SFU on H100 (0.56–0.98x): Cody–Waite / poly-exp2 offload is closed as a lever for this
  kernel.
- **Stage 2.** No arm met all four bars. `geo:2:disc=fast` passed 4K-97 (71.79), 32K-95 (89.10) and HE-50 (81.71)
  and failed GW-256 (33.07, 5 / 15 runaways). Both Renorm arms (86.4 / 86.8) and the `gf` probe (87.56) failed 32K-95.
  Refinement skipped (the single miss is 10.9 pp, not narrow). `geo` frozen by route `no_arm_meets_all_bars`.
- **Stage 3.** 5 / 10 cells pass every check: 32K-90 89.49, 32K-95 89.10 (= Sub-EM@B_lat), HE-50 81.71 (+6.71 vs
  Sub-EM@B), DG HE-50 95.73, 4K-97 71.79 (+21.41 vs Sub-EM@B), GW-64 43.02. Failures: 4K-95 75.90 (−4.35 vs f1-amax,
  significant), HE-35 79.88, 32K-97 87.18, GW-256 33.07.
- **Stage 4.** Criteria 4 and 5 pass: own-mask attention 0.604–0.855x EM@2B on the criterion states; E2E 1.225x
  (8x64K) / 1.291x (4x128K) at 95 % skip. Criterion 1 fails on the selector bound only: `r1_geo_row` reaches 1.063x
  `select_floored_r1` at LLaDA 128K-95 B = 4 (1.046x in Stage 1).
- **Negative results.**
  - A zero floor fails on DG GW-256 for the second gate in a row: `geo` runs to the 32,768-token cap on items f1-lse
    solves in under 3K tokens (5 / 15 vs 1 / 15), the same pattern as L2-MR. Rank-monotone residual normalization
    does not replace the floor on DG.
  - Static Stage 0 allocator metrics (Dsum, Rmax, zero_active, waste) ranked Renorm ahead of R1-Geo; live 32K-95 put
    Renorm 2.3–2.7 pp below. Snapshot allocator metrics, like the Gate 1.12 needle-recall proxy, are not a usable
    arm-selection proxy.
- **Gate 2 decision.** NO-GO (D-045 criteria 1, 2, 3 fail; 4, 5 pass). Gate 2 reserves stay sealed, and no third model
  was touched.
- **Next.** Keep the fast-lse discovery as a lossless, independently adoptable speedup. Do not lock a zero-floor
  allocator for DG. Any DG-specific floor or a model-scoped hybrid is a new, separately pre-registered arm. Add the GW
  runaway rate as a pre-screen ahead of LLaDA-only waves.

[Final report](../results/gate1_13_principled_alloc_fast_lse_20261208/final_report/attempt001/summary.md)

## 2026-12-09 — Close Gate 1.14 (third-model onboarding, SDAR-8B-Chat-b32, D-047) as No-Go on E2E

- **Scope.** Onboard a third dLLM and transfer the frozen `geo:2:disc=fast` (R1-Geo + adopted fast lse) with zero
  parameter changes. All stages ran on the exposed development cohorts only: RULER 4K n=130, RULER 32K n=26,
  HumanEval n=164.
  - Stage 0: two local, zero-finding provenance commits, `82257b90` and `6e961444`. Not pushed.
  - 2.587 GPU-h under one lease; release verified.
- **Model choice.** `JetLM/SDAR-8B-Chat-b32` passed the pre-registered Stage 2 rule (RULER 32K 60.96 >= 60,
  HumanEval 73.78 >= 65, native N/C 10.9 / 8.3). The DreamReasoner-8B fallback was not triggered.
- **Loader finding.** Transformers 5.12 leaves SDAR's non-persistent RoPE `inv_freq` buffer all-zero, so RoPE is a
  silent no-op even in the official HF forward. HF parity cannot catch this.
  - Fix: restore the 4.x formula and assert it after load. It is required for all SDAR work under Transformers 5.x.
- **Accuracy transfer (criterion 3) passes in all four cells.**
  - 32K-90 62.76 and 32K-95 61.67 vs allkept 60.96, with N/C <= 0.99x. On n = 26 this is a point-estimate pass, not
    noninferiority.
  - 4K-97: +16.44 [+8.86, +24.08] vs em:1 and +15.28 [+7.74, +22.82] vs fsem:1.
  - HE-50: 60.98 vs em:1 56.10, N/C 1.065x, no early-EOS collapse.
  - At these budgets geo stays far below allkept on 4K-97 (−45.5 pp) and HE-50 (−11.0 pp), and below em:2 (which skips
    less) on both.
- **E2E (criterion 4) fails.** At 95 % skip the batched 36-layer CUDA-graphed step reaches 1.281x (4x32K) and 1.444x
  (8x32K) vs SplitDenseFused, against bars of 1.40x / 1.75x. It does beat EM@2B (0.933 / 0.854, CI_hi < 1).
  - The cause is Amdahl. SDAR attention is 43 % / 57 % of the step at 32K, so the ceiling is 1.77x / 2.33x, and the bars
    would need about 2.9x / 4.0x attention speedups. Measured: 1.95x / 2.36x.
  - The per-model attention share must be measured before any E2E bar is set for a new model.
- **Negative result.** The single-request eager harness shows no per-call or per-request gain from any sparse arm.
  S/N is 89–94 ms vs 86–90 ms allkept, because the path is launch-bound. Speed claims for SDAR rest only on the graphed
  batched step.
- **Process lesson.** The study's `attempt001` directories already held an earlier session's blocked closeout, and
  write-with-overwrite calls replaced three of its files.
  - This run's outputs moved to `attempt002`, with `overwritten_files.json` records left in `attempt001`.
  - The report now refuses to write into a completed attempt.
  - Check for existing attempt directories before the first write of a gate.
- **Gate 2 decision.** NO-GO (criterion 4 fails; 1, 2, 3, 5 pass). Gate 2 reserves stay sealed. SDAR weights are kept
  for Gate 2/3.
- **Next.** Any change to the E2E bar for SDAR, such as an attention-share-aware bar or longer-context cells, is a new,
  separately pre-registered decision.

[Final report](../results/gate1_14_model3_sdar_onboard_20261209/final_report/attempt002/summary.md)

## 2026-12-10 — Close Gate 1.15 (protocol & faithful-SOTA audit, D-049) as GO; Gate 2 still sealed

- **Scope.** Before Gate 2, audit the official model and benchmark configurations and re-implement the SOTA
  baselines faithfully.
  - Stages 0–1 ran before the lease: a publisher-code / `reference/` audit and a paper-equation → code
    re-implementation.
  - Stage 2 was an exposed-dev sanity matrix on all three models. Stage 3 covered release, hygiene and deliverables.
  - Gate 2 reserves stayed sealed: Stage 0 read them for metadata only, and Stage 2 opened only exposed-dev cohorts.
  - 3.360 GPU-h under one lease; release verified.
- **Official configs.**
  - LLaDA matches the official settings. The handoff's "0.95 / 1.0 default" is refuted by the publisher code.
  - SDAR uses the README's documented dynamic 0.9.
  - DG matches its generation_config. No official-config dense recheck was needed.
- **Discrepancies resolved for Gate 2.**
  - AIME26 cap: 8192 vs 32768, unified to **32000**, seeds 1001–1003.
  - RULER 32K exposed cohorts used a uniform cap of 128; Gate 2 locks the official per-task caps.
  - LongBench-v2 locks the official 0-shot template and the "The correct answer is (X)" scorer.
- **Sealing findings.**
  - The GW-45K BFS reserve (31) was exposed by the 2026-11-23 sweep, so Gate 2 uses the GW-45K parents (31) and
    GW-90K BFS (26) strata.
  - AIME26 is fully exposed (Gate 0). LongBench-v2 is exposed for DG (503) and LLaDA (395), but not SDAR.
  - No unseen RULER split exists, so Gate 2 needs fresh generation (seed 20261215).
- **Faithful SOTAs** (`experiments/gate1_15_sota.py`): SparseD, vanilla BLASST, FlashBlock, FlashBlock + SparseD,
  MAGE, Step-dLLM (`k_min = 1` + dense anchors), RISA (HOT/COLD, G = 8, max-after-dot, COLD recovery, ≠ MAGE), DUET
  (prefix part) and LoSA. Tests: CPU 34/34, H100 59/59.
  - Physical skip counts dense, anchor and seed calls as 0 %. BLASST's physical skip is 0 (all K read), and its PV
    skip is reported separately.
- **Finding: nominal budget ≠ physical work.** At matched nominal budget the selecting SOTAs mostly skip far less
  than geo: RULER 27–87 % vs 95–97 %; DG 10–91 % vs 91–92 %.
  - Decision: the Gate 2 candidate reports both matched nominal budget and matched physical skip.
  - Each SOTA's budget knob is calibrated to geo's physical skip on exposed dev and frozen before any reserve opens.
- **Finding: vanilla BLASST saturates.** λ ≤ 1 caps its PV skip at 91–93 %, so the 95–98 % targets are unreachable.
- **Finding: SDAR reproducibility.** The SDAR in-house sparse selection path is not bit-reproducible across runs.
  - geo matched Gate 1.14 on 18/26 outputs, and two same-session runs scored 65.26 and 62.24.
  - SDAR all-kept reproduces, and LLaDA reproduces bit-for-bit (130/130, 26/26).
  - Decision: Gate 2 must average over or pin SDAR run-to-run variation.
- **Process.**
  - **Source check.** The archived GraphWalks `HEAD == source_commit` check is replaced in the Gate 1.15 wrapper by an
    ancestry check plus per-file SHA-256 identity.
  - **Allocator retries.** For SOTA emulation arms only, allocator retries are recorded instead of aborting; in-house
    arms keep the strict abort.
  - **Cutoff overrun.** Runners check their cutoff only between requests, so one long request can overrun it.
    - One graceful SIGINT (identity-verified, arm boundary, no SIGKILL) was used to stay inside the 3.5 h cutoff.
    - Future runners should check the cutoff inside long requests.
- **Decision.** GO (5/5 D-049 criteria).
  - The Gate 2 candidate protocol (`gate2_candidate_protocol.json`) needs Supervisor / PI sign-off and a freeze
    before any reserve is opened.
  - Gate 2 stays sealed until then.

[Final report](../results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/summary.md)

## 2026-12-10 — Close Gate 1.16 (Dual top-p R1-Geo(λ, cap), D-052) as No-Go; Gate 2 still sealed

- **Scope.** Test whether a budget-free Dual threshold rule (`k_u = min(cap, first r with S(u, r) ≤ λ)`) on the frozen
  fast-lse discovery can replace the Primal `geo:2:disc=fast` with one universal (λ_u, cap) across LLaDA2.2, SDAR-8B
  and DiffusionGemma.
  - Stages: 0 forensic / determinism, 1 `select_threshold` kernel, 2A screen + freeze, 2B matrix, 3 real-mask latency
    + E2E, 4 closeout.
  - Exposed development cohorts only; every Gate 2 reserve stayed sealed.
  - 4.114 GPU-h under one MPS lease; release verified.
- **Decision: freeze `dual:geo:0.37:sq4`** by the pre-registered Wave 2A rule (max mean accuracy over the common cells
  subject to ≥ 90 % skip at 32K).
  - geo 76.88 vs georen 76.37.
  - naive_topp loses on every R = 32 cell, e.g. LLaDA 32K −3.85 pp.
- **Decision: Gate 1.16 is NO-GO** (`experiments/gate1_16_report.py final`; C1, C4, C5 pass; C2, C3 fail).
  - C2 fails because the LLaDA 32K stress pair is significantly worse than Primal@0.97: −8.46 [−16.15, −0.77].
  - C3 fails at LLaDA 32K (85.64 < 89.0) and DG GW-45K (27.6, 5/15 runaways). No per-block-size λ_dg rescues DG:
    0.10 gives 45.4 with 5/15 runaways.
- **Finding.** The Dual matches or beats Primal at moderate skip on SDAR and on short / code cells, but its LLaDA 32K
  accuracy falls faster than Primal's above 95 % skip. Primal stays the frozen method.
- **Finding: SDAR non-reproducibility (Gate 1.15) is fixed.**
  - Root cause: per-process `num_warps` autotuning in the publisher's flash-attn Triton RMSNorm, not the sparse path.
  - Pinning it to the legacy heuristic gives 26/26 identical outputs across sessions.
  - Decision: every future SDAR arm runs under the pin.
- **Finding: DG GW-45K accuracy is runaway-dominated at n = 15.** Neighbouring λ differ by ~20 pp. Matched-skip DG
  claims need the larger sealed strata, not the exposed 15.
- **Process.**
  - The C1 CPU check now mirrors the Gate 1.13 test protocol: the plain CPU suite plus interpreter parity of the
    selector kernel. The frozen fast-lse discovery kernel is CUDA-validated only.
  - The first closeout computation is retained in `superseded_r1/`.

Sources: `results/gate1_16_dual_topp_20261210/final_report/attempt001/` (`go_no_go.json`, `summary.md`,
`exploration_log.md`, `dual_freeze.json`, `receipt.json`, `final_complete.json`).

## 2026-12-11 — Close Gate 1.17 (conditional post-sink top-p frontier, D-054) as No-Go; Gate 2 still sealed

- **Scope.** Test whether a conditional post-sink top-p threshold on the frozen fast-lse discovery can beat Primal
  `geo:2:disc=fast` (R1-Geo(B) + fast_lse) and EM@2B on the joint accuracy–latency frontier with one shared λ.
  - The threshold is `k_u = min(cap, first r with S(u, r) ≤ λ)`.
  - `rel_topp` normalizes by max(R0, 1e-6); `rel_damp` normalizes by R0 + 0.01.
  - The cap is c128 = min(m0, 128), with sq4 as the alternative.
  - Stages: 0 commits, 1 `select_threshold` modes + dead-head check, 2A screen + freeze, 2B matrix, 3 real-mask
    attention and CUDA-graphed E2E frontier, 4 closeout.
  - Exposed development cohorts only. Every Gate 2 reserve stayed sealed.
  - Run on 3.364 GPU-h under one MPS lease; release verified.
- **Decision: freeze `cond:damp:0.50:c128` and λ_dg = 0.80** by the rules pre-registered in `wave2a_plan.json`.
  - Fast-fail passed (88.72 at λ 0.50 and 85.06 at 0.65 vs bars 87.5 / 83.0).
  - rel_damp won the five-cell score, 74.55 vs 73.26.
  - The cap stayed c128 (rel_topp sq4 82.02 < c128 84.10).
  - λ_r32 = 0.50 by the smaller margin to Primal@95.
  - λ_dg = 0.80 by max accuracy at ≤ 4 runaways (46.03 vs 33.06 at 0.75).
- **Decision: Gate 1.17 is NO-GO** (`experiments/gate1_17_report.py final`; C1 and C4 pass, C2 and C3 fail).
  - C2 fails on latency. LLaDA's E2E step ÷ Primal@95 is 1.010 at 8×32K and 1.017 at 8×64K. SDAR misses 1×32K ≤ EM@2B
    (1.011), the ≥ 1.5× dense bar at 4×64K (1.492×), and ≤ Primal@95 at B ≥ 4.
  - C2 also fails on accuracy: SDAR 32K is 59.74 vs Primal@95 63.14, −3.40 [−6.60, −0.19].
  - C3 fails at LLaDA HE 78.66, SDAR 32K 59.74 and SDAR 4K 84.73. DiffusionGemma passes every check.
- **Finding: Laplace damping fixes rel_topp's dead-head failure and is better at long-context recall.**
  - At a 99.5 % sink, rel_topp spends the full cap on dead heads; rel_damp keeps 0 tiles there, with the same needle
    recall.
  - rel_damp scores +2.31 / +1.35 / +4.23 pp over rel_topp on LLaDA RULER 32K at λ 0.40 / 0.50 / 0.65.
- **Finding: one λ is not lossless across models and tasks.** λ 0.50 is lossless on LLaDA RULER 32K / 4K, but not on
  SDAR RULER 32K / 4K or LLaDA HumanEval. On SDAR 32K the curve is not monotone at n = 26 (0.45 61.79, 0.50 59.74,
  0.55 60.32), so the freeze's interpolation (61.06) was optimistic.
- **Finding: per-unit caps matter for the held consumer.**
  - rel_damp's refresh is cheaper than Primal's, and it keeps fewer optional tiles per unit on average (17.1 vs 25.8
    at LLaDA 8×32K).
  - Its held FoldedSparse pass is still slower, because c128 lets a few concentrated units keep up to 128 tiles against
    Primal's balanced 52. Fewer kept tiles therefore did not mean a faster step.
  - It wins only where Primal's cap is larger (LLaDA 4×128K, 0.933×).
- **Process.**
  - The SDAR E2E harness reads the RMSNorm pin receipt after the parity forward; the failed smoke is retained.
  - A narrative-only summary correction was made by rerunning `final`; the identical first computation is in
    `superseded_r1/`.

Sources: `results/gate1_17_cond_topp_20261210/final_report/attempt001/` (`go_no_go.json`, `summary.md`,
`exploration_log.md`, `cond_freeze.json`, `receipt.json`, `final_complete.json`).

## 2026-12-11 — Close Gate 1.18 (RCE selector + BalancedSparse-SM90 co-design, D-056) as No-Go at Stage 0 FAST-FAIL; Gate 2 still sealed

- **Scope.** Test two things against Primal `geo:2:disc=fast` + FoldedSparse:
  - **Selector:** a residual-normalized centered value-contrast top-p selector (RCE), with per-tile cost
    c = ω_h (w + δ·P) √H / σ and an uncapped stop rule k_u = min{k : max_i suffix ≤ λ}. Variants: rce_head / rce_gqa /
    rce_layer.
  - **Consumer:** a persistent fixed-C balanced consumer with a deterministic semaphore merge (BalancedSparse).
  - **Process:** exposed development cohorts only, 1.106 GPU-h under one MPS lease, release verified.
- **Decision: FAST-FAIL at Stage 0** (`stage0_decision.json`, pre-registered gates G0.1–G0.5).
  - No variant passed. Every variant fails G0.2, G0.3 and G0.4, and the synthetic half of G0.1 is degenerate (λ is
    transferred to the ω = 1 problem).
  - Under the rule, Stage 2 selector generation and Stage 3 were skipped, and the Stage 1 consumer proof ran on Primal
    and Gate 1.17 maps.
- **Decision: Gate 1.18 is NO-GO** (`experiments/gate1_18_report.py final`). C5 passes; C1–C4 fail. The Partial-Win
  clause is not met, so BalancedSparse is **not** recorded for adoption under D-057.
- **Finding (negative): contrast-cost ranking is worse than mass ranking at matched work.** At equal kept tiles per
  layer-request, the true projected error RMS ÷ Primal is:
  - rce_head 1.21–1.58, rce_gqa 1.32–2.34, rce_layer 0.88–1.04, with 0 of 6 cells at ≤ 0.85.
  - The exact centered oracle is 1.24–1.84; rel_damp is 0.94–1.17.
  - The per-tile additive bound is valid (Spearman 0.98, violations ≈ 0) but 4–5× loose per head and 14–20× per
    layer. Ranking by bound contribution ignores how dropped tiles cancel and renormalize.
- **Finding: E2E residual hygiene needs locked clocks and shuffled order.**
  - Unlocked boost clocks under the 700 W cap plus a fixed arm order biased the residual by 0.5–0.8 %, even for
    identical maps.
  - LLaDA's native MoE routing changes by arm (4.6 %); pinned routing gives ≤ 0.22 %.
  - SDAR's −2 % offset was not resolved.
- **Finding (negative): BalancedSparse is skew-robust but not faster than FA4 FoldedSparse on capped Primal maps.**
  - Held, same map: LLaDA 8× 1.107; SDAR 1× / 4× / 8× 1.082 / 1.097 / 1.264.
  - It wins only where FoldedSparse is skew-bound: LLaDA 4×, uncapped Primal and the Gate 1.17 Cond maps on LLaDA.
  - G1.3 fails: 35–41 % growth at B = 1 and ≤ 40 % of copy bandwidth. FoldedSparse grows 159–295 %.
- **Process.**
  - Bugs found in Stage 1 smokes were fixed and re-verified on the GPU (the post-fix kernels are in
    `rerun_emptyunit_fix/`):
    - selector compile;
    - consumer partial-tile over-read;
    - recompile-audit warm set;
    - empty-unit output;
    - a CUDA test bug.
  - The HumanEval captures were skipped once G0.3 was impossible.
  - Closeout checks were made non-vacuous: sealed inventory, snapshot SHA comparison, weights manifest, RMSNorm pin
    receipts and the clock-reset receipt.

Sources: `results/gate1_18_rce_balanced_20261211/final_report/attempt001/` (`go_no_go.json`, `summary.md`,
`exploration_log.md`, `stage0_decision.json`, `receipt.json`, `final_complete.json`).

## 2026-12-12 — Close Gate 3 (final E2E serving, D-058) as mechanical NO-GO: C2 fails; C1, C3, C4, C5 pass

- **Scope.** Pure systems work on the frozen `Primal R1-Geo(B) + fast_lse` + `FoldLists / FoldedSparse`, with no
  algorithmic change.
  - Exposed cohorts only; 1.857 GPU-h under one lease at 1755 MHz locked SM clocks.
  - Local commits `31d1e8e33`, `d3c12c23a` (Stage 0) and `7205e9ac4` (code); none pushed.
- **Kernels are adopted only when bitwise.**
  - fast_lse launch rows are adopted per (kv, length bin) only if bitwise equal to the frozen launch and faster.
  - The radix / binary-search selector commits replace the frozen sort only where they are bitwise and faster with
    CI hi < 1; elsewhere the frozen path is dispatched.
  - Selector parity: 0 mismatches over 1044 synthetic cases and 3328 in-situ calls.
- **DiffusionGemma: ResidentPagedFA4 is adopted as the sparse DG consumer.**
  - A single FA4 launch addresses both KV groups through an `as_strided` page alias; it is bitwise equal to the
    grouped launch (397 to 237 µs at 45K).
  - Static buffers, a pooled FA4 partial workspace, a resident page builder and a fused BOS fold give 0 held
    allocations.
  - It is bitwise equal to legacy on 420 synthetic and 2580 live calls, and the live Primal B=64 trajectories replay
    Gate 1.13 exactly.
- **Decision: DG Tier 2 (PIECEWISE).** The pinned V2 runner blocks FULL graphs for the sparse arms: the Python hook
  is bypassed on replay, graph dispatch precedes the phase, FA4 splits are baked in at capture, and refresh needs the
  policy. The +20 % PIECEWISE S/N overhead is reported, not hidden.
  - Consequence: C2 live S/N fails against dense FULL at GW-45K (1.19×) and against EM@2B at GW-90K (1.02× / 1.18×).
  - The W "wins" come from fewer calls (N 0.39-0.44×) and are not counted as speed.
- **SDAR and LLaDA pass at the full-stack amortized step.** The headline is that the Gate 3 kernels close SDAR
  1×32K vs EM@2B (0.987, CI hi 0.991). LLaDA 1×32K still loses to EM@2B (1.024×); C4 does not require that cell.
- **Negative / diagnostic results.**
  - The broadcast commit was slower than the frozen sort.
  - Coarse fast_lse bins were not adoptable.
  - Larger FA4 split counts for DG (s4 / s8) are not bitwise and were not adopted.
  - FA4 varlen at D=128 / 32 query rows is 1.1-4.9× slower than per-length-group SplitDenseFused, so the ragged dense
    baseline is SplitDenseFused.
  - The Gate 1.16 SDAR screen leaf recorded only 20 of 36 layers; Gate 3 uses the Gate 1.17 leaves.

Sources: `results/gate3_final_e2e_serving_20261212/final_report/attempt001/` (`go_no_go.json`, `summary.md`,
`exploration_log.md`, `receipt.json`, `final_complete.json`).

## 2026-12-13 — Close Gate 2A-1 (LongBench-v2 primary confirmation, D-060) as mechanical NO-GO: C3, C4 fail; C1, C2, C5 pass

- **Scope.** First unblinded Gate 2 confirmation of the frozen `geo:2:disc=fast` (Primal R1-Geo(B) + fast_lse,
  Gate 3 kernels) on LongBench-v2.
  - SDAR-8B-Chat-b32: unseen ≤ 32K, n = 116.
  - LLaDA2.2-mini: unseen_108 at 128K, plus previously_examined_395, reported separately.
  - 6 in-house arms, plus `sota:allkept_exact`, 6 nominal and 5 matched Gate 1.15 SOTAs on the primary cohorts.
  - One lease, 8.68 GPU-h.
- **Freeze discipline.**
  - The SOTA knobs and the SDAR BLASST threshold (c = 12,448.92, Alg. 2) were frozen on exposed RULER-32K dev before
    any LongBench item.
  - Every selecting SOTA stays below `geo@95`'s skip at its sparsest setting, so @match means `max_sparse_1tile`:
    RISA is `capped_by_method_minimum_reads`, the others `capped_by_dense_calls`.
  - The truncation bound follows the handoff, window − 128 − 32. As a result, 296 / 395 LLaDA inputs equal those of
    20261104.
- **Execution order kept despite the budget.** The handoff's 2B estimate (0.8-1.2 GPU-h) was too low; the pass costs
  about 36 s per item even with shared prefill.
  - The frozen order (Stage 1, then 2A with every arm, then 2B in seeded order) was kept.
  - 2B stopped at the pre-registered 8.25 h with 388 / 395 items, and 2C was skipped by its gate.
  - C3 therefore fails on completeness alone. A forced positive would have needed a post-freeze schedule change.
- **Accuracy findings.**
  - SDAR: `geo@95` ties `native_dense` (43.97 %) and trails `allkept_fa4` by 0.86 pp at 0.949 skip.
  - LLaDA unseen_108 is at chance for every arm, so it cannot discriminate.
  - LLaDA full (496): the in-house arms span 30.0-32.1 %; `geo@90` meets the −2 pp CI lower bound and `geo@95` meets
    the alternative point clause.
  - RISA at its sparsest setting beats `geo@95` on SDAR by 5.17 pp (CI [−11.21, +0.86], Holm p 0.876). This is
    recorded as an open signal.
- **Timing findings.**
  - Real LongBench-v2 maps keep the batched E2E gains: SDAR 4 / 8×32K at 1.28 / 1.46× dense and 0.884 / 0.791×
    EM@2B; LLaDA 4×128K at 1.33× dense and 0.865× EM@2B.
  - Live B = 1 shows no gain: W is dominated by prefill, and on SDAR the eager sparse step is 1.06× `allkept_fa4`.
  - The measured LongBench rates (SDAR f 0.369, N/C 3.69; LLaDA f 0.318, N/C 5.88) are less favourable than RULER.
- **Negative / operational.**
  - BLASST skips 0 % of the physical K tiles on both models.
  - The LLaDA live-timing attempt 1 failed on a lazy import after the harness swapped the `experiments` package.
    It is retained, and the rerun uses a runtime-only pre-import.
  - The frozen plan over-projected Stage 1: the dev probes ran at cap 128, while LongBench answers stop after
    N ≈ 5 calls.

Sources: `results/gate2a1_longbenchv2_20261212/final_report/attempt001/` (`go_no_go.json`, `README.md`, `summary.md`,
`exploration_log.md`, `receipt.json`, `final_complete.json`).

## 2026-12-14 — Close Gate 2A-2 (unseen RULER 32K / 128K + Fair SOTA Protocol, D-062) as mechanical NO-GO: C2 fails; C1, C3, C4, C5 pass

- **Scope.** Confirmation of the frozen `geo:2:disc=fast` (Gate 3 kernels; r = 4 cadence from Yuhan's V31 reuse) on
  fresh RULER cohorts generated for this gate.
  - SDAR-8B-Chat-b32 32K (n = 130).
  - LLaDA2.2-mini 32K (n = 130) and 128K (n = 65).
  - 21 arms: 6 in-house, `sota:allkept_exact`, 6 SOTAs at @nom95 / @cal95, 2 paper defaults, and 6 at @nom90 /
    @cal90. `@match` is retired.
  - Plus the 7-item completion of LLaDA LongBench-v2. One lease, 6.658 GPU-h.
- **Unified EffKV accounting** (dense BF16 K + V = 1):
  - `geo` + 0.25 × optional tiles per refresh call;
  - `em` + 0.50;
  - SOTAs 0.5 × K rows + 0.5 × V rows at native granularity;
  - EffKV / canvas = (N / C) × EffKV / call.
  - Exact counters were added at the route level. Gate 2A-1 SOTA EffKV can only be tile-granular: an upper bound for
    MAGE / RISA / Step-dLLM.
- **Freeze discipline.**
  - BLASST c_90 = α·exp(0.90 β) on the frozen 2A-1 fit gives sdar 6859.81 and llada 3531.38. The handoff's rounded
    6846.84 / 3530.44 are disclosed.
  - The Gate 2A-1 untracked stage records are protected by a tree snapshot, because `git status` cannot see them.
- **Accuracy findings.**
  - SDAR NI is not shown (LB −5.01 / −5.35 pp). LLaDA 32K NI is shown (LB +0.18 / −0.87 pp).
  - LLaDA 128K: `geo@90` −1.85 pp, no N/C collapse.
  - `geo@95` is Pareto-undominated against all 14 faithful SOTA arms and `em:2` on every panel.
  - Where a SOTA is more accurate, it pays 2.0-2.4× the EffKV / canvas.
- **Timing findings.**
  - Real unseen-map E2E passes every C4 cell: up to 1.547× dense (SDAR 8×32K) and 1.323× (LLaDA 4×128K).
  - LLaDA 1×32K is not a C4 cell, and there `primal@95` is 1.014× em@2B.
  - Live B = 1 shows no S / N gain except LLaDA 128K (0.908× `allkept_fa4`). W is prefill-bound.
- **Operational.**
  - SDAR 32K took 3.1 h against the planned 2.4 h.
  - A self-matching `pgrep` waiter idled the lease for 0.22 h between Stages 2 and 3. Nothing was dropped, and the
    Tier 4 guard never fired.

Sources: `results/gate2a2_ruler_long_20261214/final_report/attempt001/` (`go_no_go.json`, `README.md`, `summary.md`,
`exploration_log.md`, `receipt.json`, `final_complete.json`).

## 2026-12-15 — Close Gate 2S-1 (paper-best Fair SOTA audit + real H100 SOTA E2E, D-064) as mechanical NO-GO: C2, C3 fail; C1, C4, C5 pass

- **Scope.** The frozen in-house stack audited against six SOTA families at their paper-best published settings, on
  SDAR-8B-Chat-b32 and LLaDA2.2-mini.
  - In-house: `geo:2:disc=fast` (Gate 3 kernels; r = 4 cadence from Yuhan's V31 reuse) and Exact Mass.
  - SOTA families: SparseD, FlashBlock, MAGE, Step-dLLM, RISA, BLASST.
  - 7 missing RULER arms. LongBench-v2: 8 paper-best arms plus re-recorded @nom95 arms with native rows.
  - HumanEval 164: 16 arms per model.
  - Same-FA4-backend real-weight H100 E2E for 27 arms per cell, and a best-effort official-kernel spot-check.
  - One lease, 9.151 GPU-h.
- **Fair-SOTA mechanics.** `gate1_15_sota.py` is unchanged. Paper-best settings come only from constructors and an
  external `DensePrefixLayers(dense_layers=(0, 1))` wrapper.
  - `CountedSotaRoute` records dense-call eligible rows on the host, so dense-call fractions and sparse-call keep
    fractions are exact.
  - BLASST c70 / c50 are frozen from the Gate 2A-1 fit (sdar 632.459 / 58.311, llada 291.206 / 24.014).
  - The E2E compositor charges SOTA selection overhead as 0. It places dense / anchor calls at the best-split dense
    step and sparse calls at FoldedSparse over balanced KV64 maps with dense fallback. BLASST gets a QK-scan proxy
    and a lower bound.
- **Accuracy findings** (unseen RULER and SDAR LongBench-v2; LLaDA stratified 100 is previously examined).
  - No paper-best or matched-budget SOTA arm is significantly more accurate than `geo@95` on any long-context panel.
  - `geo@95` is Pareto-undominated on (accuracy, EffKV / canvas) on all five long-context panels.
  - Where a SOTA arm is more accurate (17 arm-panels), it pays 1.7–5.0× the EffKV / canvas. Example: SDAR
    `blasst@paper_cal70` is +3.6 pp at 6.27 vs 1.25.
  - HumanEval (previously examined, below L\*): LLaDA `geo@50` equals dense. SDAR `geo@50` is −6.7 pp vs
    `allkept_fa4` (n = 45), where three SOTA arms are significantly better on raw CIs. Their consumer-matched DiD
    CIs include 0 (two only at their lower bound of exactly 0.0); only FlashBlock tau2's lies wholly below 0.
- **Timing findings.**
  - C3a: EffKV / canvas tracks real `canvas_ms` on SDAR (ρ 0.910 / 0.925) but not on LLaDA (0.775 / 0.769).
    `geo@95`'s near-dense refresh step on 34.6 % of calls is real time that EffKV underprices relative to the
    zero-overhead SOTA lower bounds.
  - C3b: `geo@95` is undominated in every 32K cell. At LLaDA 4×128K the `mage@nom95` lower bound dominates it
    (47.61 vs 48.29 ms, 87.33 vs 85.18).
- **Official kernels.**
  - SparseD flex: 1.28–12.68× slower than FoldedSparse.
  - FlashBlock: no kernel in its repository.
  - MAGE Triton: 0.85–2.14× ours, faster at high batch × sparsity. There the same-backend latency is not a lower
    bound for MAGE's attention kernel. A labelled sensitivity changes dominance only at 1×128K.
- **Operational.**
  - HumanEval was pre-registered as guard-limited: the budget model summed to about 14 GPU-h for the full scope.
    It stopped at 45 / 62 items, which fails C2 as declared.
  - Report bugs found by dry runs on partial data were fixed before any public write. A consumer-confound DiD and
    the spot-check sensitivity were added as labelled secondary analyses, without changing a criterion.

Sources: `results/gate2s1_paper_sota_e2e_20261215/final_report/attempt001/` (`go_no_go.json`, `README.md`,
`summary.md`, `exploration_log.md`, `receipt.json`, `final_complete.json`).

## 2026-12-19 — Close Gate 2D (calibration-free dynamic sparsity exploration, D-081): exploratory; no strong Contribution 3

- Keep `geo@95` (Stable-dLLM, balanced `cap = 2k`, r = 4) as the frozen default. No zero-calibration dynamic
  policy beat it clearly across the three models on exposed long-context dev cohorts (8.276 GPU-h).
- Record cross-layer minimax `mmx:95` as a cost-neutral, suggestive candidate:
  - +1.4 [+0.1, +3.7] points pooled on the deterministic cohorts, from 4 discordant items (p = 0.125), at
    +0.3% EffKV/canvas.
  - It needs a pre-registered confirmation before any claim.
- Record the refresh support-shock gate `:canary` as a cost lever comparable to a sparser fixed tier, not a win
  (-10.5% EffKV/canvas, -3.9 [-12.1, +3.9] points). It is a named variant of the inherited cross-step-reuse
  progress clock (initial implementation by Yuhan).
- Negative results to keep:
  - per-request Call-0 budget rules; Call-0 variance is mostly between layers (SDAR 40-67%, DG 55-93%), not
    requests;
  - sampler-side damage alarms (they fire as often under dense decoding; trajectories diverge at call 1-2);
  - per-canvas re-solve, extended tiers, a mass-weighted minimax objective, `mmx` + canary, static half-rate
    refresh;
  - a repetition-triggered rescue for DG GraphWalks runaways (capped outputs are not loops).
- Sources: `results/gate2d_dynamic_sparsity_20261219/final_report/attempt001/summary.md` and `phase1_report.md`.

## 2026-12-20 — Close Gate 2E (H-MMX and calibration-free auto-sparsity, mixed 4K-128K suite, D-083): exploratory; no strong Contribution 3

- Keep `geo@95` (Stable-dLLM, r = 4 cross-step reuse inherited from Yuhan) as the frozen default (7.967 GPU-h,
  exposed dev cohorts only).
- Record probe-activated H-MMX at 97% (`hmmx@97:c2`) as a mechanistically supported but small lead:
  - +3.0 [+0.9, +5.5] points vs `fix@97` at the same per-call work (SDAR + LLaDA, 9 cells);
  - a shuffled-split placebo removes the gain (-4.3 [-6.9, -1.8]), so request-specific targeting matters;
  - Call-1 activation matters (Call-5 activation -2.9 [-5.4, -0.6]); a static profile and wider bounds do not help;
  - no effect at 95%; no DG support; the probe as implemented (71-191 ms per request) costs more than the decode
    time sparse attention saves, so there is no E2E win. It needs a fused probe and a pre-registered confirmation.
- Negative results to keep:
  - zero-calibration automatic sparsity (Renyi-2, Shannon, knee of the equalized network curve, lambda target):
    rules rise with context length, do not track the per-cell accuracy-safe skip (rank agreement <= 0.30), and
    sit on the fixed-tier line; `auto:r2` matches `fix@95` on SDAR/LLaDA and overspends 2.3x on DG;
  - the prefill probe does not predict the Call-1 optimal split (median captured share -0.23 SDAR, +0.10 LLaDA);
  - the minimax residual is not an item-level accuracy proxy.
- Fixed: Gate 2D's `s_ess_sh_n` overflow (support now normalized by the actual optional mass).
- DG decoding does not reproduce across runs; cross-run DG comparisons are not paired.
- Sources: `results/gate2e_hmmx_autosparsity_20261219/final_report/attempt001/summary.md`.

## 2026-12-20 — Close Gate 2F (dynamic-sparsity closing study, D-085): ABANDON dynamic sparsity in high confidence; pivot to dynamic refresh (Path A)

- Abandon the dynamic-sparsity line (5.14 GPU-h, exposed dev cohorts only). Every route of the frozen promote bar
  fails.
  - Upgraded H-MMX at 97%: −0.8 pooled vs `fix@95`, SDAR −4.8 (needs ≥ −0.5 pooled and ≥ −1.0 per model). It beats
    `fix@95`'s real H100 request time in 0 of 11 timed configs once the fused probe is paid.
  - H-MMX at 95%: best −0.4 [−2.5, +1.8] (needs ≥ +1.5).
  - The WS1 coupled trigger misses its gate: step AUROC 0.72 / 0.82 vs ≥ 0.85, with 26–49% false alarms vs ≤ 20%.
  - The WS2 self-check misses its gate: item AUROC ≥ 0.70 on one model only.
- Keep `fix@95` (geo@95, r = 4 cross-step reuse inherited from Yuhan) as the frozen sparse default.
- Mechanism to keep:
  - Sparse decoding departs from dense at a single close decision on almost every item. A flip is predicted by the
    model's confidence margin, not by the attention error.
  - About half of the changed items are fragile: same-size harmless noise flips them too.
  - The rest lose information under every sparse budget: changed-set overlap 0.51–0.79 across tiers vs 0.25–0.35
    with noise.
- Negative results to keep:
  - The robust (mean-curve) layer need and live refresh-time re-solving do not improve H-MMX; live re-solving hurts
    DG.
  - Two-budget disagreement at Canvas 1, Call 1 does not find damaged items (AUROC 0.37–0.61, one 0.71).
  - Exact offline verify-then-route gains nothing over random routing on SDAR.
- Engineering result: the fused H-MMX probe is exactly equivalent to Gate 2E's and 6–20x faster (5–23 ms per
  request), but still above 5 ms in all but one case.
- Sources: `results/gate2f_dynamic_sparsity_closeout_20261220/final_report/attempt001/summary.md`.

## 2026-12-21 — Close Gate 2G (benchmark-free budget selection, D-087): no Stage 1 survivor; close dynamic sparsity permanently, pivot to Path A

- Close the dynamic-sparsity line permanently (1.01 GPU-h, exposed dev cohorts only). No benchmark-free rule passed
  its frozen Stage 1 falsifier, so Stage 2 was not run and none can beat `dense_crossover + fix@95` and a fixed
  2,048-token count across SDAR, LLaDA and DG.
  - D1 (hardware-only fullest plan within `1 + delta`): DG fails on timing; SDAR / LLaDA fail on accuracy because
    dense at 8K scores below fix@95 on these items.
  - D2 (union-demand upgrades): no better than random (pooled −0.45 [−1.76, +0.90]).
  - D3 (L2 tolerance): real signal beyond dropped mass on all three models, but no single tolerance aligns
    HumanEval to 128K (DG reads 7x fix@95's KV at the best tolerance).
  - Excess-Signal Top-p: wrong-sign signal on SDAR; alignment fails.
- Keep `fix@95` (geo@95, r = 4 cross-step reuse inherited from Yuhan) as the frozen sparse default.
- Correctness disclosure: the `lam_at` capped-minimax curve used in Gates 2D–2F omitted the cap term. The corrected
  curve is verified by exhaustive unit tests and matches the realized greedy residual on every captured spectrum;
  it changes the H-MMX split in 95–100% of SDAR / LLaDA long-context requests.
- Negative results to keep: on exposed cells, extra attention budget does not reliably buy accuracy (native dense
  below fix@95 on SDAR RULER-8K, LLaDA RULER-8K/16K and LLaDA LongBench-v1); cross-row disagreement does not
  identify items that gain from more budget; a single error tolerance does not transfer across models.
- Sources: `results/gate2g_budget_selection_20261221/final_report/attempt001/summary.md`.

## 2026-12-21 — Close Gate 2H (Path A dynamic refresh & commit-coupled transitions, D-090): advance `A4b:c2 + A1-mmean` (`b=32`) and `A2-carry + A1-mmean` (`b=256`) to Gate 2I

- Exploratory opening study on exposed dev cohorts only (9.29 GPU-h, 10 cohorts / 293 items across SDAR, LLaDA, DG;
  release verified, all 7 locked-clock 1755 MHz timing blocks reset, privacy scan 0 findings, 10/10 unit tests pass;
  sealed inventory and unseen Gate 2 splits never opened).
- **Mechanisms to advance into Gate 2I Contribution 3 confirmation:**
  - **Pure inter-block exact fused `[Commit(c) || Step 0(c+1)]` (`a4b:c2`)** for memory-bandwidth-bound blocks
    (`b = 32`, SDAR/LLaDA): saves 9.8–16.1 ms/block on SDAR and 12.5–13.9 ms/block on LLaDA (`cos > 0.9999`), beats
    both `dense_std` and `dense_fused` plus `fix@95` end-to-end (`1.55–1.64×` vs `dense_std`, `1.47–1.55×` vs
    `dense_fused`, `1.05–1.20×` vs `fix@95` per block), and removes `a4b:all`'s Block-1 (`C=1`) accuracy dip.
  - **Still-masked-row per-KV-head query-drift refresh (`a1:std:mmean:1.35:min_t=2:cool=2`)** with Hopper-wave-aware
    `predicated_lse_launch` (`3.1–3.2×` faster at 25% active KV heads; `< 14 µs/layer` drift check across all 3 models):
    #1 on LLaDA (`58.27`, `+1.45`; LongBench-v1 `+4.63` CI `[+0.36, +10.98]`), recovers multi-needle SDAR RULER-32K
    (`62.37` vs `fix@95 63.14`, `+6.54` over `r=8`) at `-26%` discovery reads. Requires 2-line `ReqActive` predication
    in `select_principled_fast` + `_fold_pack_pred` to remove `+1.6–1.8 ms/step` un-predicated select+pack overhead.
  - **Free cross-block carry + `A1-mmean` (`a2:carry + a1_mmean`)** for compute-bound large blocks (`b = 256`, DG):
    `+3.90` DG avg (`40.64` on GW-45K, `+14.59` vs `fix@95`, `+0.75` vs `allkept`), `1.099×` faster `W` than `fix@95`
    (`4.886×` vs `dense_std`) at `1×128K` via `-18%` fewer denoising calls.
- **Negative results to keep:**
  - `A4a` (commit-pass masks) pruned in Phase 1 (ties/trails free `A2` `carry_first` across all 3 models).
  - Layer-wide drift averaging (`layer=1`) drops `-5.77 / -6.54` on SDAR 16K/32K; per-KV-head granularity is essential.
  - All-row drift averaging (`mean` vs `mmean`) loses `-4.6` to `-5.6` on SDAR RULER-32K.
  - Block-1 fusion (`a4b:all`) hurts `SDAR lbv1` (`-5.3`) and `LLaDA ruler32k` (`-5.8`); keep fusion strictly `c >= 2`.
  - Static Step-0 20% pools (`A3` / `p20_r4`) lead ALL-10 (`50.47`) and win/tie 8/10 cohorts, but fail multi-needle
    `SDAR ruler32k` (`-8.46`) and `DG lbv2` (`-8.33`); use full-prefix `A1-mmean` for multi-needle safety.
  - DG `b = 256, D = 512` 5-GLOBAL attention is already compute-bound at 1 block (`fused512` is `1.00–1.04×` of
    `2×256`), so do not enable A4b on compute-bound `b = 256` attention.
- Sources: `results/gate2h_dynamic_refresh_20261221/final_report/attempt001/summary.md`, `phase1_drift_and_microbench.csv`,
  `phase2_live_refresh_results.csv`, `phase3_e2e_h100_1755mhz.csv`, `receipt.json`, `final_complete.json`.

## 2026-12-22 — Close Gate 2I (D-092): keep the inter-block transition with `r4`; reject drift-triggered refresh as the unified Contribution 3

- **Decision:** the locked method is the inter-block transition + refresh every 4 steps. The rule was frozen before Stage 2.
  Drift 1.35 with cooldown 2 passed on accuracy (+1.31 points over 10 dev cohorts) and failed on cost (1.047 against a
  limit of 1.00, ties within 1% going to `r4`).
- **Unseen confirmation:** no detectable accuracy difference from `fix@95` or dense over 7 panels (672 items). Decode gain
  over `fix@95` is 1-3% on SDAR, 4-7% on LLaDA and 1.16-1.19x in DiffusionGemma GLOBAL attention on RULER.
- **Negative results to keep:**
  - Few heads fire, but a drift step is not cheap: on SDAR 8x32K, 8% of heads firing costs 48% of a full refresh's extra time.
  - One drift threshold does not transfer: it gains on LLaDA and loses on SDAR and DiffusionGemma.
  - No live wall-clock gain over `fix@95` on GW-90K; cheaper steps were offset by 22% more of them.
- **Measurement rule adopted for this gate's report:** a clock lock is not proof of clock. Sample the clock per timed burst
  or leave idle time between bursts; the 700 W limit biased dense on SDAR 8x32K by about 4%.
- **DiffusionGemma builds:** two reproducible compiled builds exist across gates (2D, 2H against 2E, 2F, 2S-2, 2S-4, 2I) with
  different outputs. Pair items only within a build. The likely cause is the per-gate compile cache; this is not proven.
- Sources: `results/gate2i_dynamic_refresh_confirm_20261221/final_report/attempt001/summary.md`, `receipt.json`, `final_complete.json`.

## 2026-12-22 — Close Gate 2J (D-094): keep the transition with `r4`; report it as a small, accuracy-neutral speedup

- **Decision:** `a4b:c2:r4` (SDAR, LLaDA) and `a2:carry:r4` (DiffusionGemma) stay locked. The rule was frozen before any run: a longer
  refresh period had to lose at most 0.3 points on every model. Period 6 lost 1.55 (SDAR) and 3.13 (DiffusionGemma); period 8 lost
  2.47 (SDAR).
- **Unseen confirmation:** +0.07 [-0.39, +0.60] against `fix@95` over 5 panels (588 questions). Gain over `fix@95` at equal step
  counts: 2-7% on SDAR, 3-9% on LLaDA.
- **Negative results to keep:**
  - 5% of tiles is not enough for code on SDAR: -10.98 [-18.94, -3.46] against dense on LongBench v1 code, for both sparse arms.
  - Kernel tuning of the fused pass is nearly exhausted: under 2% of decode time on any model.
  - Merging query heads per KV head does not help. Native FA4 helps only on SDAR at batch 8; at batch 1 it is about 5x slower than the split kernel.
  - The DiffusionGemma map carry gives no measurable whole-request gain on GW-90K (1.007x [0.994, 1.019]).
- **Measurement rules adopted:**
  - Discard and repeat timing bursts whose sampled clock left the lock, by the same rule for every arm.
  - Report speedups at equal step counts next to totals. Blank or shorter answers otherwise look like speed.
  - Judge full-step BF16 parity against a doubled-batch control, because BF16 rounding depends on matrix size.
  - Check LongBench code gaps for answer format before calling them quality differences.
- **Corrected number:** Gate 2S-1 SDAR 8x32K `fix@95` over dense per step is 1.46x, not 1.54x.
- Sources: `results/gate2j_fusion_opt_confirm_20261222/final_report/attempt001/summary.md`, `receipt.json`, `final_complete.json`.

## 2026-12-24 — Close Gate 2K (D-099): keep the fusion rule and the head cap; drop three theory claims

- **Decision:** the locked method is unchanged. Bars were frozen before any GPU run.
- **Kept:** the fusion rule (attention gains only while query heads per KV head times block size is below a fitted 202 FLOP/byte; median error
  0.8%), and the cap at twice the average budget (a higher cap raises mean head error on SDAR and LLaDA).
- **Negative results to keep:**
  - The threshold bound does not explain rare wrong acceptances: the logit change exceeds it at 99.95% of SDAR positions.
  - "beta = 1/2 is optimal" failed. `beta = 1/2` still beats `beta = 0` on DiffusionGemma over four seeds (15 development items, +14.6 [+2.3, +27.4]).
  - Query movement does not predict omitted-mass drift reliably (rank correlation 0.81, 0.64, 0.30).
  - Ada-KV-style ranking is not measurably less accurate than ours. MAGE loses nothing with a sparse first step at matched skip.
  - Letting only undecoded positions choose tiles costs SDAR 13.0 points [6.4, 19.3].
- **Rules adopted:**
  - Never conclude from one seed on the 15 DiffusionGemma GraphWalks items: one comparison ranged from +9 to -38 points across four seeds.
  - Time each pass with its fastest kernel. The native kernel alone shows a false 2x fusion gain when there are few KV heads.
  - `em:2` and `geo@90` have different tile budgets; do not call that comparison matched.
- **Corrected:** the "LLaDA runs 14-18% slower live" statement was a benchmark bug.
- Sources: `results/gate2k_paper_hardening_20261223/final_report/attempt001/summary.md`, `receipt.json`, `final_complete.json`.

## 2026-12-24 — Close Gate 5 Stage 0 (D-104): recommendations for PI Checkpoint 0

- **Recommended, not yet decided by the PI:** AIME 24+25 on DiffusionGemma only; LiveCodeBench on the 175 problems of 2025-01 to 2025-04 without SDAR; baselines on 50 LongBench items per task and on 100 MATH-500
  items for SDAR and LLaDA; dense and Stable-dLLM moved to the compiled runtime first.
- **Planning assumptions that failed:**
  - SDAR has no thinking mode. Its long outputs are repetition loops.
  - MATH-500 answers are short on all three models (medians 464, 511 and 1,239 tokens), so no "long decoding speedup" claim is supported there.
  - The LongBench v1 grid costs about 136 GPU-h, not the 15-22 of the roadmap.
- **Rules adopted:**
  - Warm up every arm, not only dense, and drop any timing with compiled kernels inside it.
  - Keep the official LiveCodeBench grader for every arm, although it rejects loops over `sys.stdin`.
- Sources: `results/gate5_stage0_feasibility_20261224/final_report/attempt001/summary.md`, `stage1_recommendation.md`, `receipt.json`, `final_complete.json`.

## 2026-12-26 — Close Gate 5 Stage 1A (D-106): use the new kernels and the shared backbone from Stage 1B on

- **Decision:** the stack in `experiments/gate5_stage1a_*` replaces the earlier runners for dense, Stable-dLLM and, on SDAR and LLaDA, the six published methods. The method and its settings are unchanged. Stage 2 is projected at 28.4 GPU hours instead of 385.5.
- **Fairness:** dense and sparse arms share every kernel except attention. DiffusionGemma results on native layers and on vLLM's layers are never mixed, because last bits differ. The tie rule of its router launch was corrected before closing, and its measurements were repeated.
- **Negative results to keep:**
  - The refresh step's key scan stays at 28–64% of the memory limit on SDAR and LLaDA, 9–59% on DiffusionGemma. Its frozen numerics need one exponential per query row and key.
  - A fused pass is worth 1.44–1.77 separate passes, not 2.0: attention reads the cache once, the backbone still processes twice the rows.
  - The sparse attention kernel alone is about as fast as before; held passes gain through the backbone. Fused attention alone is up to 7% slower at batch 4 and 8.
  - Composed speedups at batch 4 and 8 are too high for live batches (SDAR 8x32K 1.59x composed, 1.22x live): requests refresh in different passes, one selecting request slows the whole batch, and the batch is not always full.
  - With four fully independent tile maps per KV head, MAGE's kernel wins half of the cells. Our kernel must read the union of the maps.
  - Reading ahead into the L2 cache, one launch for a whole layer, wider product tiles and clusters of four blocks all lost.
- **Rules adopted:**
  - PyTorch tunes the block sizes of compiled kernels by timing, and they change last bits. For bit-exact comparisons between builds, fix them (`gate5_stage1a_dg.fix_softmax_blocks`).
  - Test choices among equal scores with real ties, also for the last place, and repeat the launch. Random inputs have no ties.
  - Repeat whole requests: outputs that depended on the placement of cache pages passed every kernel case.
  - LLaDA logits of two BF16 implementations can't be held to a cosine of 0.999. Use the FP32 distance and a second batch shape as controls.
  - Time decodes of several requests with rests; at 700 W the clock falls and flatters the sparse arm.
  - No timing of a changed kernel before its GPU parity cases pass. A kernel that hangs costs the whole reservation.
- **Corrected:** `gate2j_live.py:198`, also used by Gate 2K, gave batch 4 and 8 twice the tile budget: about 90.6% skip instead of 95% in those live runs. Composed times and single-request runs are right.
- Sources: `results/gate5_stage1a_kernel_opt_20261225/final_report/attempt001/summary.md`, `exploration_log.md`, `receipt.json`, `final_complete.json`.

## 2026-12-27 — Freeze the Stage 2 settings (Gate 5 Stage 1B, D-108 and D-110)

- **Decision:** `k_min = 1536` tokens on the long-context panels, `k_min = 0` on MATH-500 and LiveCodeBench; unconditional BOS-0 folding; independent refresh every 4th call; DiffusionGemma `chat_no_prefill`, LLaDA `official_lb`, SDAR `all_chat` prompts.
- **Why 1,536:** it is below 5% of 32K, so nothing changes from 32K on. At 8K it stays above 1.00x on all three models in replayed times (live decodes later gave 0.97x on SDAR and 0.96x on LLaDA, see D-117), while 2,048 falls below it on SDAR and LLaDA.
- **Negative results to keep:**
  - Synchronizing the refresh of a batch gains at most 6.1% per step on SDAR, below the 10% bar, and costs 2.7 pp on the development split.
  - Gating BOS by its probability, or switching the folding off, brings no significant gain on DiffusionGemma and costs LLaDA 3.46 pp on 26 items (the interval includes 0).
  - Stage 0's empty DiffusionGemma answers came from a hand-written empty thought in the prompt, not from the model.
- All evidence is from exposed development splits.
- Sources: `results/gate5_stage1b_dev_freeze_20261227/final_report/attempt001/summary.md`, `stage2_frozen_spec.json`, `receipt.json`, `final_complete.json`.

## 2026-12-28 — Close Stage 2 Lease 1 (D-112): what the SDAR and LLaDA panels support

- **Supported:** on long inputs LLaDA shows no measurable loss, and SDAR loses 0.5 to 4 pp. No paired comparison is resolved against Stable-dLLM.
- **Not supported:**
  - "95% skip" on LongBench-v1: the realized skip is 0.78 to 0.79, because of the 1,536-token minimum.
  - An accuracy lead on short math and code prompts: published arms score higher or read less on SDAR MATH-500, LLaDA MATH-500 and LiveCodeBench.
  - SDAR RULER-32K at 90% and 95%: 3.9 and 3.7 pp below dense, over the limit of 2 pp.
- Sources: `results/gate5_stage2_official_eval_20261228/final_report/lease1_attempt001/summary.md`, `paired_bootstrap_ci.json`, `receipt.json`, `final_complete.json`.

## 2026-12-29 — Close Stage 2 Lease 2 (D-114, accepted in D-118): what DiffusionGemma's LongBench-v1 and MATH-500 support

- **Supported:** on LongBench-v1 Stable-dLLM loses nothing against dense decoding at 80% to 84% skip and about 0.22 to 0.27 of its reads per step. It scores above five of the six published arms (resolved) and level with BLASST, at less than half of BLASST's reads per canvas.
- **Not supported:**
  - "Sparse attention improves coding": the gain of +0.66 to +0.75 pp over dense comes from the two code tasks and there from fewer chat preambles, which the metric scores 0. On the other 14 tasks the 95% arm and dense are level (48.24 and 48.27).
  - "95% skip" on LongBench-v1: the realized skip of that arm is 84%, because of the 1,536-token minimum.
  - An accuracy lead on MATH-500: 95.00 against 95.20 for dense and 95.80 for SparseD and FlashBlock, nothing resolved.
- **Weak point of the audit:** Lease 2's `sealed_reserve_audit.json` states `passed` as a constant (it started before D-116). The guard did run in its processes. From Lease 3 on the audit is derived from records.
- Sources: `results/gate5_stage2_official_eval_20261228/final_report/lease2_attempt001/summary.md`, `lease2_headline_table.csv`, `paired_bootstrap_ci.json`, `receipt.json`. The 18 comparisons with the published arms are not in that file; they were recomputed from its per-item scores with the same bootstrap (10,000 draws, seed 20261228, Holm over 18).

## 2026-12-29 — Close Stage 2 Lease 3 (D-117): what the DiffusionGemma panels and the timing suite support

- **Supported:** on RULER-32K and 128K DiffusionGemma shows no measurable loss at 95% skip, at 0.12 of dense decoding's reads per step, and is faster than every published method per canvas. The gain grows with the prompt on all three models.
- **Not supported:**
  - "No loss": the intervals of the 95% arm reach down to -1.1 pp (32K) and -2.6 pp (128K).
  - A gain at 8K: 0.97x on SDAR and 0.96x on LLaDA in live decodes. This corrects Stage 1B, whose 8K numbers were replayed times.
  - A gain for single requests at 32K beyond 1.08x (SDAR) and 1.04x (LLaDA).
  - "Our kernel is always faster than MAGE's": with independent maps per head it is slower at 90% and 95% skip.
  - A conclusion on LiveCodeBench: with 175 problems the intervals reach down to -5.7 pp (50%) and -6.9 pp (75%), and four published arms are missing.
- **Decision on the measure:** a live batched decode is compared with the time that fused dense decoding needs for the same steps of the same requests. Time per request step misleads, because requests of a batch stop at different times.
- **Decision on the guard:** the limit of 5% empty dense answers applies to the complete arm, not to its first answers.
- Sources: `results/gate5_stage2_official_eval_20261228/final_report/lease3_attempt001/summary.md`, `paired_bootstrap_ci.json`, `receipt.json`, `final_complete.json`.

## 2026-12-30 — Close Stage 2 Lease 3B (D-120) and Stage 2: what DiffusionGemma's LiveCodeBench panel supports

- **Supported:** our 50% arm solves as many problems as dense decoding (111 of 175) with 55% of its reads per canvas, and our 75% arm reads the least of all nine arms (4.80 dense steps' worth per canvas, dense 14.79).
- **Not supported:**
  - An accuracy lead over the published methods: RISA and BLASST solve 65.71%, our arms 63.43% and 62.29%. None of the 14 comparisons is resolved.
  - "No loss": the intervals reach down to -5.7 pp (50%) and -6.9 pp (75%) against dense.
  - Speed on this panel: only reads were counted.
- **Rule adopted:** on this panel, a gap of about 3 points between two arms is no evidence. FlashBlock never reused a result (all 357,175 layer calls read everything), so it differs from dense decoding by rounding only, and still changes 24 of 175 outcomes.
- **Decision on hosts:** the panel's arms ran on two hosts. That is accepted for accuracy and read counts only, after 12 of 12 repeated requests matched exactly. Times from two hosts must still not be compared.
- **Corrected:** Stage 2 has 148 accuracy cells, not 155. The numbers per lease (92, 19, 33 and 4) and the headline tables agree on 148.
- **Trap to avoid:** `scripts/gpu_reservation.py` ignores `--gpu` after the folder name and then uses host 126's GPU. The option must stand first.
- Sources: `results/gate5_stage2_official_eval_20261228/final_report/lease3b_attempt001/summary.md`, `dg_lcb_v6_complete_table.csv`, `paired_bootstrap_ci.json`, `lease3b_cross_host_parity.json`, `stage2_master_index.json`, `receipt.json`, `final_complete.json`.
