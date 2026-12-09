# Gate 1.6 Wave-JDTC Attempt 002

**Gate 2 recommendation — No-Go.** 24 of 24 scheduled native cells completed. H100 release was verified after 8.861 reservation hours. The 12-hour cap was met. All runs used exposed cohorts.

Stage 1 and the two RULER4K scalar fits carry over from Attempt 001. Its operator replays met the three numerical speed gates. The stage retains its post-receipt worker abort and synthetic-mask limits. [Stage 1 operator table](../../final_report/attempt001/stage1_r4_operator.csv)

## Calibration and transfer

HumanEval used tasks at one-based ordinals 10 through 160 in steps of ten. Bisection used physical GLOBAL skip alone. The score belongs to the separate zero-calibration transfer replay. All 16 tasks also appear in the 164-task development panel. LLaDA HumanEval coefficients were transferred to DiffusionGemma HumanEval. [Scalar fits](stage2_calibration.json)

| Calibration panel | Point | Requests | ε | Physical GLOBAL skip % |
| --- | --- | --- | --- | --- |
| LLaDA RULER4K | 95% | 12 | 0.5 | 95.041 |
| LLaDA RULER4K | 97% | 12 | 0.875 | 97.042 |
| LLaDA HumanEval | 50% | 16 | 0.1875 | 50.048 |
| LLaDA HumanEval | 70% | 16 | 0.5 | 70.027 |
| DiffusionGemma GW-45K | B=64 eq. | 3 | 0.78125 | 92.587 |
| DiffusionGemma GW-45K | B=256 eq. | 3 | 0.3828125 | 64.472 |
| LLaDA RULER32K | 90% | 4 | 0.09375 | 89.936 |
| LLaDA RULER32K | 95% | 4 | 0.125 | 94.713 |
| LLaDA RULER32K | 97% | 4 | 0.25 | 97.358 |

| Zero-shot recipient, ε = 0.500 | Target skip | Requests | Achieved skip % | Score % |
| --- | --- | --- | --- | --- |
| LLaDA HumanEval | 50% | 16 | 69.499 | 68.75 |
| LLaDA RULER32K | 90% | 4 | 97.360 | 80.00 |
| LLaDA RULER32K | 95% | 4 | 97.619 | 95.00 |
| LLaDA RULER32K | 97% | 4 | 98.309 | 92.50 |

## Native development

| Model | Panel | Point | Arm | Evidence | Score % | GLOBAL skip % | N/C | Mean W s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llada | ruler4k | 95 | exact_mass_b | archived_smoke_verified | 70.936 | 94.961 | 4.078 | 2.224 |
| llada | ruler4k | 95 | exact_mass_2b | archived_smoke_verified | 80.282 | 91.685 | 3.659 | 2.112 |
| llada | ruler4k | 95 | bvsa_fulld | archived_reference | 79.962 | 94.956 | 3.771 | 2.165 |
| llada | ruler4k | 95 | allkept_fa4 | archived_reference | 81.628 | 0.000 | 3.748 | 2.145 |
| llada | ruler4k | 95 | uniform_jdtc | archived_smoke_verified | 70.192 | 94.998 | 4.104 | 2.342 |
| llada | ruler4k | 95 | wave_jdtc | live | 79.167 | 95.292 | 3.844 | 2.231 |
| llada | ruler4k | 95 | wave_qk_prune | live | 76.705 | 95.196 | 4.006 | 2.215 |
| llada | ruler4k | 97 | exact_mass_b | archived_smoke_verified | 44.641 | 96.607 | 5.953 | 2.712 |
| llada | ruler4k | 97 | exact_mass_2b | archived_smoke_verified | 72.475 | 94.942 | 4.056 | 2.285 |
| llada | ruler4k | 97 | bvsa_fulld | archived_reference | 60.795 | 96.610 | 5.421 | 2.518 |
| llada | ruler4k | 97 | allkept_fa4 | archived_reference | 81.628 | 0.000 | 3.748 | 2.145 |
| llada | ruler4k | 97 | uniform_jdtc | archived_smoke_verified | 52.628 | 96.628 | 5.955 | 2.747 |
| llada | ruler4k | 97 | wave_jdtc | live | 66.577 | 97.082 | 4.994 | 2.526 |
| llada | ruler4k | 97 | wave_qk_prune | live | 62.679 | 96.887 | 5.542 | 2.500 |
| llada | ruler4k | 97 | wave_static_bos0 | live | 67.295 | 97.047 | 4.944 | 2.479 |
| llada | humaneval | 50 | native_dense | archived_reference | 85.976 | 0.000 | 3.357 | — |
| llada | humaneval | 50 | allkept_fa4 | archived_reference | 84.146 | 0.000 | 3.581 | — |
| llada | humaneval | 50 | blasst_cti | archived_reference | 78.049 | 50.098 | 3.442 | — |
| llada | humaneval | 50 | exact_mass_b | archived_smoke_verified | 67.073 | 45.681 | 4.069 | 4.507 |
| llada | humaneval | 50 | exact_mass_2b | archived_smoke_verified | 81.098 | 7.376 | 3.442 | 4.074 |
| llada | humaneval | 50 | bvsa_fulld | archived_reference | 75.610 | 49.556 | 3.416 | 4.076 |
| llada | humaneval | 50 | wave_jdtc | live | 83.537 | 45.044 | 3.393 | 4.242 |
| llada | humaneval | 50 | wave_qk_prune | live | 82.927 | 45.384 | 3.457 | 4.141 |
| llada | humaneval | 50 | uniform_jdtc | live | 73.780 | 45.656 | 3.880 | 4.542 |
| llada | humaneval | 70 | native_dense | archived_reference | 85.976 | 0.000 | 3.357 | — |
| llada | humaneval | 70 | allkept_fa4 | archived_reference | 84.146 | 0.000 | 3.581 | — |
| llada | humaneval | 70 | blasst_cti | archived_reference | 78.049 | 50.098 | 3.442 | — |
| llada | humaneval | 70 | exact_mass_b | archived_smoke_verified | 37.195 | 58.658 | 4.607 | 4.055 |
| llada | humaneval | 70 | exact_mass_2b | archived_smoke_verified | 82.927 | 37.656 | 3.550 | 4.284 |
| llada | humaneval | 70 | wave_jdtc | live | 76.829 | 61.577 | 3.463 | 4.119 |
| dg | graphwalks45k | 64 | dense_full | archived_smoke_verified | 53.048 | 0.000 | 14.932 | 31.632 |
| dg | graphwalks45k | 64 | allkept_fa4 | archived_smoke_verified | 53.048 | 0.000 | 14.932 | 46.554 |
| dg | graphwalks45k | 64 | exact_mass_b | archived_smoke_verified | 13.129 | 92.733 | 10.955 | 40.219 |
| dg | graphwalks45k | 64 | exact_mass_2b | archived_smoke_verified | 48.119 | 84.883 | 10.010 | 25.548 |
| dg | graphwalks45k | 64 | bvsa_fulld | archived_smoke_verified | 35.211 | 92.614 | 16.548 | 53.119 |
| dg | graphwalks45k | 64 | uniform_jdtc | archived_reference | 45.430 | 92.484 | 9.405 | 30.677 |
| dg | graphwalks45k | 64 | wave_jdtc | live | 21.645 | 93.429 | 9.708 | 29.666 |
| dg | graphwalks45k | 64 | wave_qk_prune | live | 30.650 | 92.616 | 10.275 | 30.106 |
| dg | graphwalks45k | 64 | wave_static_bos0 | live | 55.871 | 94.278 | 11.229 | 28.324 |
| dg | graphwalks45k | 64 | exact_mass_2b_gqa | live | 42.322 | 85.530 | 13.711 | 30.777 |
| dg | graphwalks45k | 256 | dense_full | archived_smoke_verified | 53.048 | 0.000 | 14.932 | 31.632 |
| dg | graphwalks45k | 256 | allkept_fa4 | archived_smoke_verified | 53.048 | 0.000 | 14.932 | 46.554 |
| dg | graphwalks45k | 256 | exact_mass_b | archived_smoke_verified | 48.293 | 71.900 | 14.003 | 42.774 |
| dg | graphwalks45k | 256 | exact_mass_2b | archived_smoke_verified | 47.452 | 41.459 | 11.298 | 35.765 |
| dg | graphwalks45k | 256 | bvsa_fulld | archived_smoke_verified | 46.167 | 72.398 | 18.536 | 63.507 |
| dg | graphwalks45k | 256 | wave_jdtc | live | 26.090 | 73.059 | 14.432 | 36.712 |
| llada | ruler32k | 90 | allkept_fa4 | archived_reference | 90.256 | 0.000 | 4.078 | 8.668 |
| llada | ruler32k | 90 | exact_mass_b | archived_smoke_verified | 90.256 | 89.918 | 3.720 | 8.526 |
| llada | ruler32k | 90 | exact_mass_2b | archived_smoke_verified | 89.487 | 80.033 | 3.920 | 8.681 |
| llada | ruler32k | 90 | bvsa_fulld | archived_reference | 89.102 | 89.916 | 3.880 | 8.463 |
| llada | ruler32k | 90 | wave_jdtc | live | 89.872 | 90.210 | 3.820 | 8.701 |
| llada | ruler32k | 95 | allkept_fa4 | archived_reference | 90.256 | 0.000 | 4.078 | 8.668 |
| llada | ruler32k | 95 | exact_mass_b | archived_smoke_verified | 81.795 | 94.886 | 4.160 | 8.552 |
| llada | ruler32k | 95 | exact_mass_2b | archived_smoke_verified | 90.256 | 89.979 | 3.760 | 8.690 |
| llada | ruler32k | 95 | bvsa_fulld | archived_reference | 82.948 | 94.886 | 4.000 | 8.604 |
| llada | ruler32k | 95 | wave_jdtc | live | 87.564 | 94.860 | 4.098 | 8.913 |
| llada | ruler32k | 95 | wave_qk_prune | live | 88.718 | 94.755 | 4.040 | 8.696 |
| llada | ruler32k | 95 | uniform_jdtc | live | 89.872 | 94.887 | 3.882 | 8.901 |
| llada | ruler32k | 97 | allkept_fa4 | archived_reference | 90.256 | 0.000 | 4.078 | 8.668 |
| llada | ruler32k | 97 | exact_mass_b | archived_smoke_verified | 83.333 | 96.878 | 4.100 | 8.768 |
| llada | ruler32k | 97 | exact_mass_2b | archived_smoke_verified | 87.564 | 93.955 | 3.980 | 8.686 |
| llada | ruler32k | 97 | bvsa_fulld | archived_reference | 81.410 | 96.877 | 3.880 | 8.506 |
| llada | ruler32k | 97 | wave_jdtc | live | 84.872 | 97.485 | 3.980 | 8.759 |
| llada | ruler32k | 97 | wave_qk_prune | live | 88.333 | 97.402 | 3.980 | 8.834 |
| llada | ruler32k | 97 | uniform_jdtc | live | 88.718 | 96.881 | 3.820 | 8.691 |
| dg | humaneval | 50 | dense_full | archived_reference | 94.512 | 0.000 | 7.676 | 1.040 |
| dg | humaneval | 50 | allkept_fa4 | archived_smoke_verified | 94.512 | 0.000 | 7.676 | 1.324 |
| dg | humaneval | 50 | exact_mass_2b | archived_smoke_verified | 94.512 | 15.986 | 8.121 | 1.430 |
| dg | humaneval | 50 | bvsa_fulld | archived_smoke_verified | 95.732 | 51.163 | 8.260 | 1.444 |
| dg | humaneval | 50 | wave_jdtc | live | 96.341 | 31.942 | 7.920 | 1.379 |
| dg | humaneval | 50 | wave_qk_prune | live | 97.561 | 31.700 | 7.761 | 1.342 |
| dg | humaneval | 70 | dense_full | archived_reference | 94.512 | 0.000 | 7.676 | 1.040 |
| dg | humaneval | 70 | allkept_fa4 | archived_smoke_verified | 94.512 | 0.000 | 7.676 | 1.324 |
| dg | humaneval | 70 | exact_mass_2b | archived_smoke_verified | 96.341 | 49.204 | 8.248 | 1.364 |
| dg | humaneval | 70 | bvsa_fulld | archived_smoke_verified | 95.732 | 60.152 | 8.909 | 1.458 |
| dg | humaneval | 70 | wave_jdtc | live | 96.341 | 55.589 | 8.015 | 1.360 |

RULER uses equal-task official scores. GraphWalks reports mean official F1. HumanEval reports sandboxed pass@1. The paired intervals use 10,000 draws within RULER tasks or GraphWalks strata. Archive evidence labels identify the available one-item replay receipts. [Full matrix](stage3_dev_matrix.csv) · [Paired comparisons](paired_comparisons.json)

## Wave selection and tail compensation

| Model / panel / point | Wave effect with JDTC | Wave effect with pruning | Tail effect with Wave | Tail effect with uniform support | Interaction |
| --- | --- | --- | --- | --- | --- |
| dg/graphwalks45k/64 | -23.79 [-52.27, +4.86] pp | +17.52 [-8.53, +44.10] pp | -9.00 [-34.03, +15.42] pp | +32.30 [+0.03, +59.89] pp | -41.31 [-86.27, +0.95] pp |
| llada/humaneval/50 | +9.76 [+3.05, +16.46] pp | +15.85 [+9.76, +22.56] pp | +0.61 [-3.05, +4.27] pp | +6.71 [+0.00, +13.41] pp | -6.10 [-14.02, +1.22] pp |
| llada/ruler32k/95 | -2.31 [-4.62, +0.00] pp | +6.92 [+0.77, +13.08] pp | -1.15 [-5.38, +3.08] pp | +8.08 [+1.92, +14.23] pp | -9.23 [-16.92, -1.54] pp |
| llada/ruler32k/97 | -3.85 [-8.46, +0.77] pp | +5.00 [+0.77, +9.23] pp | -3.46 [-7.69, +0.77] pp | +5.38 [+0.77, +10.00] pp | -8.85 [-17.69, -0.00] pp |
| llada/ruler4k/95 | +8.97 [+3.64, +14.44] pp | +5.77 [+1.68, +9.91] pp | +2.46 [-1.30, +6.24] pp | -0.74 [-5.58, +4.00] pp | +3.21 [-2.77, +9.18] pp |
| llada/ruler4k/97 | +13.95 [+7.24, +20.55] pp | +18.04 [+10.67, +25.41] pp | +3.90 [-2.60, +10.32] pp | +7.99 [+1.46, +14.64] pp | -4.09 [-13.70, +5.33] pp |

Native support and denoising trajectories can differ across arms. The paired records retain the achieved GLOBAL skip gap and intervals for calls, canvases, calls per canvas, output tokens, generation time and synchronized wall time.

## Gate 2 comparisons

| Model / panel / point | Control | Evidence | Score Δ pp | Score 95% CI pp | GLOBAL skip Δ pp | Clean W ratio 95% CI | N/C ratio 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| llada/ruler4k/95 | allkept_fa4 | archived_reference | -2.462 | [-5.346, 0.166] | 95.292 | [1.009, 1.077] | [0.964, 1.097] |
| llada/ruler4k/95 | exact_mass_2b | archived_smoke_verified | -1.115 | [-4.167, 1.680] | 3.607 | [1.020, 1.097] | [0.976, 1.130] |
| llada/ruler4k/97 | allkept_fa4 | archived_reference | -15.052 | [-20.642, -9.692] | 97.082 | [1.123, 1.238] | [1.228, 1.444] |
| llada/ruler4k/97 | exact_mass_2b | archived_smoke_verified | -5.898 | [-11.025, -0.987] | 2.140 | [1.050, 1.166] | [1.128, 1.343] |
| llada/humaneval/50 | allkept_fa4 | archived_reference | -0.610 | [-5.488, 3.659] | 45.044 | — | [0.868, 1.016] |
| llada/humaneval/50 | blasst_cti | archived_reference | 5.488 | [0.000, 10.976] | -5.054 | — | [0.940, 1.032] |
| llada/humaneval/50 | exact_mass_2b | archived_smoke_verified | 2.439 | [-2.439, 7.317] | 37.668 | [0.998, 1.081] | [0.946, 1.022] |
| llada/humaneval/70 | allkept_fa4 | archived_reference | -7.317 | [-12.805, -1.829] | 61.577 | — | [0.907, 1.031] |
| llada/humaneval/70 | exact_mass_2b | archived_smoke_verified | -6.098 | [-11.585, -0.610] | 23.921 | [0.893, 1.019] | [0.913, 1.031] |
| dg/graphwalks45k/64 | dense_full | archived_smoke_verified | -31.403 | [-60.138, 0.000] | 93.429 | [0.605, 1.619] | [0.398, 1.128] |
| dg/graphwalks45k/64 | exact_mass_2b_gqa | live | -20.678 | [-47.573, 6.223] | 7.900 | [0.640, 1.503] | [0.458, 1.129] |
| dg/graphwalks45k/256 | dense_full | archived_smoke_verified | -26.957 | [-52.814, -6.725] | 73.059 | [0.743, 2.014] | [0.627, 1.676] |
| dg/graphwalks45k/256 | exact_mass_2b | archived_smoke_verified | -21.361 | [-41.811, -2.477] | 31.599 | [0.689, 1.530] | [0.936, 1.723] |
| llada/ruler32k/90 | allkept_fa4 | archived_reference | -0.385 | [-1.538, 0.769] | 90.210 | [1.001, 1.007] | [0.895, 0.980] |
| llada/ruler32k/90 | exact_mass_2b | archived_smoke_verified | 0.385 | [-1.538, 2.308] | 10.178 | [0.997, 1.007] | [0.933, 1.022] |
| llada/ruler32k/95 | allkept_fa4 | archived_reference | -2.692 | [-4.615, -0.769] | 94.860 | [1.018, 1.038] | [0.958, 1.043] |
| llada/ruler32k/95 | exact_mass_2b | archived_smoke_verified | -2.692 | [-5.385, 0.000] | 4.882 | [1.016, 1.035] | [1.035, 1.135] |
| llada/ruler32k/97 | allkept_fa4 | archived_reference | -5.385 | [-10.000, -0.769] | 97.485 | [1.006, 1.014] | [0.922, 1.035] |
| llada/ruler32k/97 | exact_mass_2b | archived_smoke_verified | -2.692 | [-8.462, 3.077] | 3.529 | [1.001, 1.016] | [0.921, 1.088] |
| dg/humaneval/50 | dense_full | archived_reference | 1.829 | [-1.829, 6.098] | 31.942 | [1.255, 1.406] | [0.989, 1.078] |
| dg/humaneval/50 | exact_mass_2b | archived_smoke_verified | 1.829 | [-1.829, 5.488] | 15.956 | [0.884, 1.047] | [0.929, 1.026] |
| dg/humaneval/70 | dense_full | archived_reference | 1.829 | [-1.829, 6.098] | 55.589 | [1.245, 1.377] | [1.012, 1.080] |
| dg/humaneval/70 | exact_mass_2b | archived_smoke_verified | 0.000 | [-3.659, 3.659] | 6.385 | [0.922, 1.083] | [0.928, 1.018] |

0 required paired comparisons met the joint score, clean W, and native N/C criteria. The decision uses a zero score margin since the protocol supplies no noninferiority margin. [Gate 2 decision evidence](gate2_decision.json)

## Mechanistic evidence

The cap timing uses a captured exposed LLaDA state. The timing receipt records actual cap hits and held-query repeats. The DiffusionGemma audit residual includes FFN/MoE, sampler, and other uninstrumented operations. [Ablations and profiling](stage4_ablations.csv)

| Ablation | Model / panel | Evidence | Score % | GLOBAL skip % | N/C | Mean W s | 128K r=4 μs | Peak optional tiles | Cap hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_bos0 | llada/ruler4k | live | 66.769 | 96.979 | 5.459 | 2.600 | — | — | — |
| no_bos0 | dg/graphwalks45k | live | 26.076 | 93.002 | 8.866 | 28.794 | — | — | — |
| 1.5B | llada/ruler4k | live | 66.577 | 97.082 | 4.994 | 2.557 | 692.598 | 99 | false |
| 2B | llada/ruler4k | live | 66.577 | 97.082 | 4.994 | 2.526 | 693.802 | 99 | false |
| 4B | llada/ruler4k | live | 66.795 | 97.013 | 5.034 | 2.520 | 691.960 | 99 | false |
| unbounded | llada/ruler4k | live | 66.141 | 96.956 | 5.230 | 2.567 | 696.958 | 99 | false |

| DiffusionGemma GW-45K audit component | Legacy discovery ms | GQA discovery ms |
| --- | --- | --- |
| local fa4 | 1527.765 | 1441.406 |
| global discovery legacy | 4099.658 | — |
| jdtc tail summary | 230.752 | 216.875 |
| global sparse fa4 and wrapper | 6151.871 | 5962.133 |
| jdtc merge | 150.214 | 140.804 |
| other denoising residual | 22236.432 | 21076.315 |
| wall | 38485.426 | 33549.882 |
| global discovery gqa | — | 792.877 |

The consumer and cadence inherit Yuhan’s V31 cross-step reuse and FA4 port. The static ablation follows FlashBlock-style normalizer reuse. Wave selection and grouped discovery are current-study changes.
