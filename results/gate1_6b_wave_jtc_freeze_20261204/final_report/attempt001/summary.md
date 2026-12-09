# Gate 1.6B Wave-JTC Freeze Verification — Attempt 001

**Freeze verdict — bars as written (point estimates): NOT CLEARED, 5 of 6 criteria pass. Paired-CI reading: NOT CLEARED, 2 of 6.** The H100 release was verified after 1.824 GPU-hours (hard cap 2.2). All cells used exposed development cohorts; the Gate 2 confirmation reserves were not opened.

Checks that fail the bars as written: (5) GW-45K B=256: Wave-JTC − Exact Mass @2B = -0.65 pp, CI [-20.12, +18.99]; matches/beats; (5) GW-45K B=256: Wave-JTC − dense = -6.25 pp, CI [-40.12, +27.26]; approaches (≥ −5).

`Wave-JTC` is `wave_static_bos0`: wave-clipped support (one ε, cap `min(L_opt, max(3, 2·B_ref))`), the static Jensen-damped tail without query drift, and the exact zero-copy BOS-0 term, refreshed every 4 calls. LLaDA RULER4K 97% and DiffusionGemma GW-45K B=64 are attempt002 cells, imported and re-verified; the other five Wave-JTC cells are new. The consumer and cadence inherit Yuhan's V31 cross-step reuse and FA4 port. The static tail follows FlashBlock-style normalizer reuse. Wave selection, grouped discovery and the drift retirement are current-study changes.

## Master development table

| Model / panel / point | Arm | Evidence | Score % | GLOBAL skip % | N/C | S/N ms | Mean W s | Wave-JTC − arm, pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llada/ruler4k/95 | **wave_static_bos0** | gate1_6b_live | 80.46 | 95.27 | 3.821 | 235.1 | 2.21 | — |
| llada/ruler4k/95 | allkept_fa4 | archived_reference | 81.63 | 0.00 | 3.748 | 233.8 | 2.14 | -1.17 [-3.62, +1.22] |
| llada/ruler4k/95 | exact_mass_b | archived_smoke_verified | 70.94 | 94.96 | 4.078 | 221.3 | 2.22 | +9.53 [+5.04, +13.92] |
| llada/ruler4k/95 | exact_mass_2b | archived_smoke_verified | 80.28 | 91.69 | 3.659 | 235.7 | 2.11 | +0.18 [-2.44, +2.78] |
| llada/ruler4k/95 | wave_jdtc | attempt002_live | 79.17 | 95.29 | 3.844 | 234.9 | 2.23 | +1.29 [-0.04, +3.14] |
| llada/ruler4k/97 | **wave_static_bos0** | attempt002_live_imported | 67.29 | 97.05 | 4.944 | 202.4 | 2.48 | — |
| llada/ruler4k/97 | allkept_fa4 | archived_reference | 81.63 | 0.00 | 3.748 | 233.8 | 2.14 | -14.33 [-19.78, -9.00] |
| llada/ruler4k/97 | exact_mass_b | archived_smoke_verified | 44.64 | 96.61 | 5.953 | 196.7 | 2.71 | +22.65 [+15.69, +29.35] |
| llada/ruler4k/97 | exact_mass_2b | archived_smoke_verified | 72.47 | 94.94 | 4.056 | 228.7 | 2.29 | -5.18 [-10.26, -0.27] |
| llada/ruler4k/97 | bvsa_fulld | archived_reference | 60.79 | 96.61 | 5.421 | 199.3 | 2.52 | +6.50 [-0.63, +13.91] |
| llada/ruler4k/97 | wave_jdtc | attempt002_live | 66.58 | 97.08 | 4.994 | 204.9 | 2.53 | +0.72 [-2.20, +3.77] |
| llada/humaneval/50 | **wave_static_bos0** | gate1_6b_live | 79.88 | 49.84 | 3.363 | 145.5 | 4.14 | — |
| llada/humaneval/50 | allkept_fa4 | archived_reference | 84.15 | 0.00 | 3.581 | — | — | -4.27 [-9.76, +0.61] |
| llada/humaneval/50 | blasst_cti | archived_reference | 78.05 | 50.10 | 3.442 | — | — | +1.83 [-3.66, +7.32] |
| llada/humaneval/50 | exact_mass_b | archived_smoke_verified | 67.07 | 45.68 | 4.069 | — | 4.51 | +12.80 [+6.10, +20.12] |
| llada/humaneval/50 | exact_mass_2b | archived_smoke_verified | 81.10 | 7.38 | 3.442 | — | 4.07 | -1.22 [-6.71, +4.27] |
| llada/humaneval/50 | bvsa_fulld | archived_reference | 75.61 | 49.56 | 3.416 | — | 4.08 | +4.27 [-0.61, +9.15] |
| llada/humaneval/50 | wave_jdtc | attempt002_live | 83.54 | 45.04 | 3.393 | 146.9 | 4.24 | -3.66 [-9.15, +1.83] |
| llada/ruler32k/95 | **wave_static_bos0** | gate1_6b_live | 87.95 | 94.90 | 3.860 | 1170.4 | 8.75 | — |
| llada/ruler32k/95 | allkept_fa4 | archived_reference | 90.26 | 0.00 | 4.078 | 1076.1 | 8.67 | -2.31 [-3.85, -0.77] |
| llada/ruler32k/95 | exact_mass_b | archived_smoke_verified | 81.79 | 94.89 | 4.160 | 1061.8 | 8.55 | +6.15 [-0.77, +13.08] |
| llada/ruler32k/95 | exact_mass_2b | archived_smoke_verified | 90.26 | 89.98 | 3.760 | 1193.8 | 8.69 | -2.31 [-4.62, +0.00] |
| llada/ruler32k/95 | bvsa_fulld | archived_reference | 82.95 | 94.89 | 4.000 | 1111.1 | 8.60 | +5.00 [-2.69, +12.69] |
| llada/ruler32k/95 | wave_jdtc | attempt002_live | 87.56 | 94.86 | 4.098 | 1101.5 | 8.91 | +0.38 [+0.00, +0.77] |
| llada/ruler32k/95 | uniform_jdtc | attempt002_live | 89.87 | 94.89 | 3.882 | 1161.0 | 8.90 | -1.92 [-3.85, +0.00] |
| llada/ruler32k/97 | **wave_static_bos0** | gate1_6b_live | 88.72 | 97.51 | 4.059 | 1116.7 | 8.95 | — |
| llada/ruler32k/97 | allkept_fa4 | archived_reference | 90.26 | 0.00 | 4.078 | 1076.1 | 8.67 | -1.54 [-3.08, +0.00] |
| llada/ruler32k/97 | exact_mass_b | archived_smoke_verified | 83.33 | 96.88 | 4.100 | 1104.7 | 8.77 | +5.38 [+1.54, +9.23] |
| llada/ruler32k/97 | exact_mass_2b | archived_smoke_verified | 87.56 | 93.96 | 3.980 | 1105.1 | 8.69 | +1.15 [-2.31, +4.62] |
| llada/ruler32k/97 | bvsa_fulld | archived_reference | 81.41 | 96.88 | 3.880 | 1132.4 | 8.51 | +7.31 [-0.38, +15.00] |
| llada/ruler32k/97 | wave_jdtc | attempt002_live | 84.87 | 97.48 | 3.980 | 1136.7 | 8.76 | +3.85 [+0.00, +7.69] |
| llada/ruler32k/97 | uniform_jdtc | attempt002_live | 88.72 | 96.88 | 3.820 | 1174.9 | 8.69 | +0.00 [-1.54, +1.54] |
| dg/graphwalks45k/64 | **wave_static_bos0** | attempt002_live_imported | 55.87 | 94.28 | 11.229 | 28.7 | 28.32 | — |
| dg/graphwalks45k/64 | dense_full | archived_smoke_verified | 53.05 | 0.00 | 14.932 | — | 31.63 | +2.82 [-23.95, +29.04] |
| dg/graphwalks45k/64 | exact_mass_b | archived_smoke_verified | 13.13 | 92.73 | 10.955 | — | 40.22 | +42.74 [+11.89, +72.99] |
| dg/graphwalks45k/64 | exact_mass_2b | archived_smoke_verified | 48.12 | 84.88 | 10.010 | — | 25.55 | +7.75 [-12.46, +29.69] |
| dg/graphwalks45k/64 | exact_mass_2b_gqa | attempt002_live | 42.32 | 85.53 | 13.711 | 28.1 | 30.78 | +13.55 [-10.94, +39.73] |
| dg/graphwalks45k/64 | wave_jdtc | attempt002_live | 21.64 | 93.43 | 9.708 | 29.4 | 29.67 | +34.23 [+2.25, +61.19] |
| dg/graphwalks45k/256 | **wave_static_bos0** | gate1_6b_live | 46.80 | 68.40 | 9.698 | 34.4 | 27.10 | — |
| dg/graphwalks45k/256 | dense_full | archived_smoke_verified | 53.05 | 0.00 | 14.932 | — | 31.63 | -6.25 [-40.12, +27.26] |
| dg/graphwalks45k/256 | exact_mass_b | archived_smoke_verified | 48.29 | 71.90 | 14.003 | — | 42.77 | -1.49 [-33.87, +30.76] |
| dg/graphwalks45k/256 | exact_mass_2b | archived_smoke_verified | 47.45 | 41.46 | 11.298 | — | 35.76 | -0.65 [-20.12, +18.99] |
| dg/graphwalks45k/256 | wave_jdtc | attempt002_live | 26.09 | 73.06 | 14.432 | 31.0 | 36.71 | +20.71 [+1.08, +40.80] |

RULER reports equal-task official scores, GraphWalks mean official F1, HumanEval sandboxed pass@1. The last column is Wave-JTC minus the row's arm, with a 10,000-draw paired stratified bootstrap. Clean W ratios against archived controls cross sessions; attempt002's one-item replay smokes set the evidence labels. [Full matrix](wave_jtc_dev_matrix.csv) · [Paired comparisons](paired_comparisons.json)

## HumanEval skip lock

The ε lock used the 32 tasks at one-based ordinals divisible by 5 and read physical GLOBAL tile counts only. That subset skips 3.4–5.0 pp more than the full panel at fixed ε, so a pre-registered predictor mapped each subset skip to the 164-task skip by interpolating per-task counts between two attempt002 full-panel anchors (ε = 0.1875 → 45.04%, ε = 0.5 → 61.58%). [Protocol](../../cells/attempt001/he_skip_lock_protocol.json)

| Trial | ε | Subset skip % | Predicted 164-task skip % |
| --- | --- | --- | --- |
| 0 | 0.28 | 55.300 | 51.023 |
| 1 | 0.26572 | 54.977 | 50.717 |
| 2 | 0.257215 | 54.129 | 49.914 |

Locked ε = 0.257215. Realized 164-task skip: 49.837% (window 49.6–50.6%; BLASST-CTI 50.098%).

## Drift-free BOS-0 ablation

| Model / panel / point | Arm | Evidence | Drift | BOS-0 split | Score % | GLOBAL skip % | N/C | Mean W s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dg/graphwalks45k/64 | wave_static_bos0 | attempt002_live_imported | no | yes | 55.87 | 94.28 | 11.229 | 28.32 |
| dg/graphwalks45k/64 | wave_static_no_bos0 | gate1_6b_live | no | no | 33.63 | 93.56 | 9.462 | 27.16 |
| dg/graphwalks45k/64 | wave_jdtc_no_bos0 | attempt002_live_drift_confounded | yes | no | 26.08 | 93.00 | 8.866 | 28.79 |
| dg/graphwalks45k/64 | wave_jdtc | attempt002_live_drift_confounded | yes | yes | 21.64 | 93.43 | 9.708 | 29.67 |
| llada/ruler4k/97 | wave_static_bos0 | attempt002_live_imported | no | yes | 67.29 | 97.05 | 4.944 | 2.48 |
| llada/ruler4k/97 | wave_static_no_bos0 | gate1_6b_live | no | no | 66.36 | 96.98 | 5.558 | 2.65 |
| llada/ruler4k/97 | wave_jdtc_no_bos0 | attempt002_live_drift_confounded | yes | no | 66.77 | 96.98 | 5.459 | 2.60 |
| llada/ruler4k/97 | wave_jdtc | attempt002_live_drift_confounded | yes | yes | 66.58 | 97.08 | 4.994 | 2.53 |

`dg/graphwalks45k/64`, no BOS-0 split − BOS-0 split: -22.24 pp, paired 95% CI [-49.12, +4.49]; N/C ratio CI [0.672, 1.064]; clean W ratio CI [0.756, 1.182] (no-BOS / BOS).

`llada/ruler4k/97`, no BOS-0 split − BOS-0 split: -0.94 pp, paired 95% CI [-6.03, +4.29]; N/C ratio CI [1.049, 1.203]; clean W ratio CI [1.026, 1.115] (no-BOS / BOS).

[BOS ablation rows](bos_ablation.csv)

## Drift-overshoot diagnostic

Graph `gw-605` at B=64 (ε = 0.78125): `wave_static_bos0` scored 100% and `wave_jdtc` 0% in attempt002. The probe ran the static trajectory and computed, on every held global-layer call, what drift would have added; the native output never used it. Trajectory replay against attempt002: replay key true, support sequence true, counts true. Held layer calls: t=1: 810, t=2: 730, t=3: 660. Unit observations: {'k=0': 5440, 'k>0': 64960}.

| Metric (t = 1–3 pooled) | Stratum | Rows | Median | p90 | p99 | Max |
| --- | --- | --- | --- | --- | --- | --- |
| abs_drift_logit | k=0 | 696320 | 0.2026 | 0.8363 | 1.8620 | 4.6205 |
| merge_weight_shift | k=0 | 696320 | 0.0099 | 0.0656 | 0.2306 | 0.7995 |
| effective_merge_weight_shift | k=0 | 696320 | 0.0095 | 0.0634 | 0.2227 | 0.7972 |
| static_logz_error | k=0 | 696320 | 1.2609 | 2.9642 | 4.3035 | 6.8066 |
| drift_logz_error | k=0 | 696320 | 1.2837 | 2.9282 | 4.3797 | 6.8220 |
| static_weight_error | k=0 | 696320 | 0.1510 | 0.3503 | 0.5306 | 0.8575 |
| drift_weight_error | k=0 | 696320 | 0.1570 | 0.3518 | 0.5291 | 0.9321 |
| exact_tail_weight | k=0 | 696320 | 0.2619 | 0.5635 | 0.8045 | 0.9891 |
| abs_drift_logit | k>0 | 8314880 | 0.4037 | 1.6474 | 3.2820 | 10.1099 |
| merge_weight_shift | k>0 | 8314880 | 0.0288 | 0.1910 | 0.4671 | 0.9697 |
| effective_merge_weight_shift | k>0 | 8314880 | 0.0287 | 0.1907 | 0.4642 | 0.9658 |
| static_logz_error | k>0 | 8314880 | 1.7509 | 3.3531 | 5.1946 | 11.2228 |
| drift_logz_error | k>0 | 8314880 | 1.9417 | 3.5789 | 5.3113 | 11.6384 |
| static_weight_error | k>0 | 8314880 | 0.2590 | 0.5299 | 0.7680 | 0.9820 |
| drift_weight_error | k>0 | 8314880 | 0.2822 | 0.5253 | 0.7512 | 0.9856 |
| exact_tail_weight | k>0 | 8314880 | 0.4535 | 0.7526 | 0.8958 | 0.9991 |

| Held call t | Stratum | Absolute drift logit p99 | Merge-weight shift p99 | Fraction where drift worsens log Z |
| --- | --- | --- | --- | --- |
| 1 | k=0 | 1.6418 | 0.1839 | 0.539 |
| 1 | k>0 | 3.0009 | 0.4206 | 0.579 |
| 2 | k=0 | 1.8880 | 0.2299 | 0.551 |
| 2 | k>0 | 3.3277 | 0.4757 | 0.593 |
| 3 | k=0 | 2.0341 | 0.2742 | 0.556 |
| 3 | k>0 | 3.5084 | 0.5024 | 0.598 |
| 1-3 | k=0 | 1.8620 | 0.2306 | 0.548 |
| 1-3 | k>0 | 3.2820 | 0.4671 | 0.589 |

Log-normalizer errors are measured against the exact omitted-partition normalizer from grouped exact discovery at the held query. [Diagnostic table](drift_overshoot.csv)

**Reading.** Optional-tile-free (k = 0) units were 5440 of 70400 unit observations. The drift logit was smaller on k = 0 rows than on k > 0 rows (median 0.203 vs 0.404 nats; p99 1.862 vs 3.282), and so was the merge-weight shift (p99 0.231 vs 0.467). Drift moved the folded log normalizer away from the exact value in 54.8% of k = 0 rows and 58.9% of k > 0 rows; the mean absolute error rose from 1.509 to 1.558 nats (k = 0) and from 1.901 to 2.133 nats (k > 0), and both effects grow from t = 1 to t = 3. On this graph the overshoot is not concentrated on k = 0 heads: first-order drift is a net-harmful correction across both strata. The D-030 attribution to k = 0 heads is not supported by this one-graph diagnostic. The static Jensen tail itself carries a sizeable log-normalizer error at the held query (median 1.26 / 1.75 nats), which drift does not repair. One graph and one trajectory are a mechanism probe, not a population estimate.

## Freeze criteria

Each bar is read two ways. The point reading compares estimates with the thresholds as written in GATE1_6B_FREEZE_HANDOFF.md §4. The paired-CI reading requires the 95% interval to clear the same threshold: lower bound above 0 for “beats”, at or above −m for “within m pp”, upper N/C-ratio bound at or below the stated multiple. “Approaches dense” has no number in the handoff; this report uses −5 pp. Nonsignificance is not evidence of noninferiority.

Criterion 2's “equal-skip SOTA” is scored here against Exact Mass @ B, the equal-skip arm in this matrix; the handoff's “bvsa_unified (60.79%)” is the `bvsa_fulld` row. The Gate 0 external baselines at 97% (RISA, MAGE, Step-dLLM, SparseD) were not re-paired in this check. Outside the bars, Wave-JTC at 97% trails Exact Mass @ 2B (94.94% skip) on RULER4K, and the 97% N/C exceeds all-kept: see the master table.

| # | Criterion | Point reading | Paired-CI reading |
| --- | --- | --- | --- |
| 1 | H100 operator speed (attempt001 Stage 1, imported) | PASS | PASS |
| 2 | LLaDA RULER4K 95% and 97% | PASS | FAIL |
| 3 | LLaDA HumanEval at matched BLASST-CTI skip | PASS | FAIL |
| 4 | LLaDA RULER32K 95% and 97% | PASS | FAIL |
| 5 | DiffusionGemma GW-45K B=64 and B=256 | FAIL | FAIL |
| 6 | Privacy, timed captures and clean release | PASS | PASS |

1. **H100 operator speed (attempt001 Stage 1, imported)**
   - llada22_mini 131072 legacy discovery: 0.696x Exact Mass @2B (upper95 0.697); 7.58x faster than dense FA4 — point pass, CI pass
   - diffusiongemma 46080 legacy discovery: 0.911x Exact Mass @2B (upper95 0.914); 1.26x faster than dense FA4 — point pass, CI pass
   - diffusiongemma 46080 gqa discovery: 0.846x Exact Mass @2B (upper95 0.850); 2.27x faster than dense FA4 — point pass, CI pass
   - diffusiongemma 131072 legacy discovery: 0.949x Exact Mass @2B (upper95 0.952); 1.53x faster than dense FA4 — point pass, CI pass
   - diffusiongemma 131072 gqa discovery: 0.889x Exact Mass @2B (upper95 0.893); 3.38x faster than dense FA4 — point pass, CI pass
2. **LLaDA RULER4K 95% and 97%**
   - RULER4K 95%: Wave-JTC − Exact Mass @2B = +0.18 pp, CI [-2.44, +2.78]; bar ≥ −2.00 — point pass, CI fail
   - RULER4K 95%: N/C 3.821 vs 1.05 × all-kept 3.935; ratio CI [0.964, 1.080] — point pass, CI fail
   - RULER4K 97%: Wave-JTC − exact_mass_b (equal-skip Exact Mass @ B) = +22.65 pp, CI [+15.69, +29.35]; beats cleanly — point pass, CI pass
   - RULER4K 97%: Wave-JTC − bvsa_fulld (Gate 1 BVSA, 60.79%) = +6.50 pp, CI [-0.63, +13.91]; beats cleanly — point pass, CI fail
3. **LLaDA HumanEval at matched BLASST-CTI skip**
   - Realized 164-task GLOBAL skip 49.837% inside 50.1 ± 0.5 — point pass, CI n/a
   - pass@1 79.88% vs BLASST-CTI 78.05%: +1.83 pp, CI [-3.66, +7.32]; strictly beats — point pass, CI fail
   - N/C 3.363 vs 1.03 × all-kept 3.688; ratio CI [0.848, 1.016] — point pass, CI pass
   - No length heuristic: one ε, wave cap 2 × B_ref — point pass, CI n/a
4. **LLaDA RULER32K 95% and 97%**
   - RULER32K 95%: Wave-JTC − exact_mass_b = +6.15 pp, CI [-0.77, +13.08]; clearly beats — point pass, CI fail
   - RULER32K 95%: Wave-JTC − bvsa_fulld = +5.00 pp, CI [-2.69, +12.69]; clearly beats — point pass, CI fail
   - RULER32K 95%: Wave-JTC − Exact Mass @2B = -2.31 pp, CI [-4.62, +0.00]; bar ≥ −2.50 — point pass, CI fail
   - RULER32K 97%: Wave-JTC − exact_mass_b = +5.38 pp, CI [+1.54, +9.23]; clearly beats — point pass, CI pass
   - RULER32K 97%: Wave-JTC − bvsa_fulld = +7.31 pp, CI [-0.38, +15.00]; clearly beats — point pass, CI fail
   - RULER32K 97%: Wave-JTC − Exact Mass @2B = +1.15 pp, CI [-2.31, +4.62]; bar ≥ −2.50 — point pass, CI pass
5. **DiffusionGemma GW-45K B=64 and B=256**
   - GW-45K B=64: Wave-JTC − Exact Mass @2B = +7.75 pp, CI [-12.46, +29.69]; matches/beats — point pass, CI fail
   - GW-45K B=64: Wave-JTC − dense = +2.82 pp, CI [-23.95, +29.04]; approaches (≥ −5) — point pass, CI fail
   - GW-45K B=64: N/C 11.229 vs 1.05 × dense 15.679; ratio CI [0.488, 1.275] — point pass, CI fail
   - GW-45K B=256: Wave-JTC − Exact Mass @2B = -0.65 pp, CI [-20.12, +18.99]; matches/beats — point fail, CI fail
   - GW-45K B=256: Wave-JTC − dense = -6.25 pp, CI [-40.12, +27.26]; approaches (≥ −5) — point fail, CI fail
   - GW-45K B=256: N/C 9.698 vs 1.05 × dense 15.679; ratio CI [0.446, 0.990] — point pass, CI pass
6. **Privacy, timed captures and clean release**
   - Raw-text keys in public files: 0 — point pass, CI n/a
   - Every private directory has mode 0700 — point pass, CI n/a
   - Timed captures + compiles over 506 new clean replays: 0 — point pass, CI n/a
   - H100 release verified: Default, 0 MiB, 0 compute clients, ECC 0, 1.824 GPU-h < 2.2 — point pass, CI n/a

## Execution

Steps: llada_ruler32k_95_wave_static_bos0 exit 0; llada_ruler32k_97_wave_static_bos0 exit 0; dg_graphwalks45k_256_wave_static_bos0 exit 0; llada_humaneval_skip_lock exit 0; llada_humaneval_50_wave_static_bos0 exit 0; llada_ruler4k_95_wave_static_bos0 exit 0; dg_graphwalks45k_64_drift_diag_gw605 exit 0; dg_graphwalks45k_64_wave_static_no_bos0 exit 0; llada_ruler4k_97_wave_static_no_bos0 exit 0. Skipped: none. Timing levels: kernel cycles come from Stage 1; this check measured synchronized end-to-end W only.
