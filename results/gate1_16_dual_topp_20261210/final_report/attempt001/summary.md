# Gate 1.16 Dual top-p R1-Geo(lambda, cap): NO-GO

Winner (frozen in Wave 2A): `dual:geo:0.37:sq4` (mode geo_thr, lambda_u 0.37, cap sq4). Criterion 3 status: FAIL.

Computed mechanically by `experiments/gate1_16_report.py final`; all cohorts are exposed development cohorts (Gate 2 reserves sealed). LLaDA Primal references are cited prior-gate runs (Gate 1.16 re-ran Primal 32K-95 in session: 26/26 identical output SHA-256).

## GO / NO-GO

| Criterion | Passed | Checks |
|---|---|---|
| C1 | yes | all pass |
| C2 | NO | fail: no_matched_pair_significantly_worse |
| C3 | NO | fail: llada_ruler32k, dg_gw45k |
| C4 | yes | all pass |
| C5 | yes | all pass |

## Universal operating point (Criterion 3)

| Cell | Accuracy | Physical skip | N/C | n | Pass |
|---|---|---|---|---|---|
| llada_ruler32k | 85.64 | 0.9564 | 3.961 | 26 | False |
| llada_ruler4k | 81.67 | 0.9013 | 3.678 | 130 | True |
| llada_humaneval | 81.10 | 0.5402 | 3.394 | 164 | True |
| sdar_ruler32k | 63.33 | 0.9301 | 10.830 | 26 | True |
| sdar_ruler4k | 86.17 | 0.8784 | 5.879 | 130 | True |
| sdar_humaneval | 73.17 | 0.4094 | 8.032 | 164 | True |
| dg_humaneval | 96.34 | 0.4157 | 8.058 | 164 | True |
| dg_gw45k | 27.63 | 0.8686 | 10.231 | 15 | False |

## Matched-skip Pareto vs Primal (Criterion 2)

| Cell | Primal | Primal skip / acc | Dual | Dual skip / acc | Diff [95% CI] | Interp. Dual acc |
|---|---|---|---|---|---|---|
| llada_ruler32k | geo:2:disc=fast | 0.9489 / 89.10 | dual:geo:0.37:sq4 | 0.9564 / 85.64 | -3.46 [-8.08, 1.15] | 86.18 |
| llada_ruler32k | cited:primal@0.90 | 0.8992 / 89.49 | dual:geo:0.14:sq4 | 0.9077 / 89.10 | -0.38 [-0.77, 0.00] |  |
| llada_ruler32k | cited:primal@0.95 | 0.9489 / 89.10 | dual:geo:0.37:sq4 | 0.9564 / 85.64 | -3.46 [-8.08, 1.15] | 86.18 |
| llada_ruler32k | cited:primal@0.97 | 0.9688 / 87.18 | dual:geo:0.54:sq4 | 0.9760 / 78.72 | -8.46 [-16.15, -0.77] | 81.27 |
| llada_ruler4k | cited:primal@0.95 | 0.9502 / 75.90 | dual:geo:0.77:sq4 | 0.9601 / 76.24 | 0.35 [-2.99, 3.78] | 78.24 |
| llada_ruler4k | cited:primal@0.97 | 0.9665 / 71.79 | dual:geo:0.91:sq4 | 0.9711 / 70.76 | -1.04 [-6.12, 4.04] | 73.07 |
| llada_humaneval | cited:primal@0.50 | 0.4572 / 81.71 | dual:geo:0.37:sq4 | 0.5402 / 81.10 | -0.61 [-6.10, 4.88] |  |
| llada_humaneval | cited:primal@0.35 | 0.2827 / 79.88 | dual:geo:0.37:sq4 | 0.5402 / 81.10 | 1.22 [-4.27, 6.71] |  |
| sdar_ruler32k | geo:2:disc=fast | 0.9490 / 63.14 | dual:geo:0.54:sq4 | 0.9596 / 60.00 | -3.14 [-6.67, 0.38] | 61.20 |
| sdar_ruler32k | geo:2:disc=fast#2B | 0.9490 / 63.14 | dual:geo:0.54:sq4 | 0.9596 / 60.00 | -3.14 [-6.67, 0.38] | 61.20 |
| dg_gw45k | cited:primal@64 | 0.9230 / 43.02 | - |  /  |  [, ] |  |
| dg_humaneval | cited:primal@0.50 | 0.4696 / 95.73 | - |  /  |  [, ] |  |
| dg_gw45k_lambda_dg | cited:primal@64 | 0.9230 / 43.02 | - |  /  |  [, ] |  |

## Real-mask attention module (Stage 3)

| Model | Config | Arm | Opt. skip | Module us | Layer us min / med / max | x dense | x EM@2B | x Primal |
|---|---|---|---|---|---|---|---|---|
| dg | dg_131072_stress | dense |  | 17670.8 | 3534.2 / 3534.2 / 3534.2 | 1.000 | 2.950 | 3.506 |
| dg | dg_131072_stress | dual:geo:0.37:sq4 | 0.9190 | 4773.9 | 951.5 / 955.4 / 957.6 | 0.270 | 0.797 | 0.947 |
| dg | dg_131072_stress | dual:geo:0.73:sq4 | 0.9208 | 4813.1 | 961.4 / 961.5 / 963.1 | 0.272 | 0.804 | 0.955 |
| dg | dg_131072_stress | em2b |  | 5990.0 | 1198.0 / 1198.0 / 1198.0 | 0.339 |  | 1.188 |
| dg | dg_131072_stress | primal | 0.9501 | 5040.9 | 971.4 / 1006.0 / 1031.0 | 0.285 | 0.842 |  |
| dg | dg_45054_real | dense |  | 6136.8 | 1227.4 / 1227.4 / 1227.4 | 1.000 | 1.912 | 2.234 |
| dg | dg_45054_real | dual:geo:0.37:sq4 | 0.8564 | 2691.7 | 531.2 / 539.7 / 544.0 | 0.439 | 0.838 | 0.980 |
| dg | dg_45054_real | dual:geo:0.73:sq4 | 0.8984 | 2615.5 | 505.9 / 527.5 / 534.9 | 0.426 | 0.815 | 0.952 |
| dg | dg_45054_real | em2b |  | 3210.4 | 642.1 / 642.1 / 642.1 | 0.523 |  | 1.169 |
| dg | dg_45054_real | primal | 0.9084 | 2747.4 | 484.1 / 549.6 / 619.6 | 0.448 | 0.856 |  |
| llada | 1x131072 | dense |  | 2341.7 | 117.1 / 117.1 / 117.1 | 1.000 | 1.141 | 1.262 |
| llada | 1x131072 | dual:geo:0.37:sq4 | 0.9620 | 1550.9 | 77.0 / 77.6 / 78.0 | 0.662 | 0.756 | 0.836 |
| llada | 1x131072 | em2b |  | 2051.9 | 102.6 / 102.6 / 102.6 | 0.876 |  | 1.106 |
| llada | 1x131072 | primal | 0.9502 | 1854.8 | 92.1 / 92.8 / 93.7 | 0.792 | 0.904 |  |
| llada | 1x33856 | dense |  | 1011.3 | 50.6 / 50.6 / 50.6 | 1.000 | 1.374 | 1.206 |
| llada | 1x33856 | dual:geo:0.37:sq4 | 0.9856 | 683.5 | 29.9 / 33.2 / 39.8 | 0.676 | 0.929 | 0.815 |
| llada | 1x33856 | em2b |  | 736.0 | 36.8 / 36.8 / 36.8 | 0.728 |  | 0.878 |
| llada | 1x33856 | primal | 0.9508 | 838.5 | 41.4 / 41.8 / 43.4 | 0.829 | 1.139 |  |
| llada | 4x131072 | dense |  | 7367.1 | 368.4 / 368.4 / 368.4 | 1.000 | 1.273 | 1.881 |
| llada | 4x131072 | dual:geo:0.37:sq4 | 0.9620 | 3328.3 | 165.5 / 166.4 / 167.2 | 0.452 | 0.575 | 0.850 |
| llada | 4x131072 | em2b |  | 5787.0 | 289.3 / 289.3 / 289.3 | 0.786 |  | 1.478 |
| llada | 4x131072 | primal | 0.9502 | 3916.3 | 194.9 / 195.6 / 196.8 | 0.532 | 0.677 |  |
| llada | 4x33856 | dense |  | 2341.4 | 117.1 / 117.1 / 117.1 | 1.000 | 1.353 | 1.558 |
| llada | 4x33856 | dual:geo:0.37:sq4 | 0.9609 | 1367.1 | 49.6 / 68.6 / 76.0 | 0.584 | 0.790 | 0.910 |
| llada | 4x33856 | em2b |  | 1730.8 | 86.5 / 86.5 / 86.5 | 0.739 |  | 1.152 |
| llada | 4x33856 | primal | 0.9508 | 1502.9 | 73.8 / 74.7 / 76.5 | 0.642 | 0.868 |  |
| llada | 8x131072 | dense |  | 14046.9 | 702.3 / 702.3 / 702.3 | 1.000 | 1.276 | 2.135 |
| llada | 8x131072 | dual:geo:0.37:sq4 | 0.9620 | 5576.3 | 276.7 / 278.4 / 279.5 | 0.397 | 0.507 | 0.847 |
| llada | 8x131072 | em2b |  | 11008.1 | 550.4 / 550.4 / 550.4 | 0.784 |  | 1.673 |
| llada | 8x131072 | primal | 0.9502 | 6580.2 | 326.3 / 328.3 / 329.3 | 0.468 | 0.598 |  |
| llada | 8x33856 | dense |  | 4056.4 | 202.8 / 202.8 / 202.8 | 1.000 | 1.329 | 1.866 |
| llada | 8x33856 | dual:geo:0.37:sq4 | 0.9655 | 2033.3 | 67.8 / 102.6 / 119.8 | 0.501 | 0.666 | 0.935 |
| llada | 8x33856 | em2b |  | 3052.7 | 152.6 / 152.6 / 152.6 | 0.753 |  | 1.404 |
| llada | 8x33856 | primal | 0.9512 | 2174.1 | 105.7 / 108.8 / 110.1 | 0.536 | 0.712 |  |
| sdar | 1x32480 | dense |  | 2454.7 | 68.2 / 68.2 / 68.2 | 1.000 | 1.539 | 1.313 |
| sdar | 1x32480 | dual:geo:0.37:sq4 | 0.9465 | 1685.7 | 39.6 / 46.9 / 51.7 | 0.687 | 1.057 | 0.902 |
| sdar | 1x32480 | dual:geo:0.54:sq4 | 0.9730 | 1563.9 | 35.1 / 44.6 / 47.3 | 0.637 | 0.981 | 0.836 |
| sdar | 1x32480 | em2b |  | 1594.7 | 44.3 / 44.3 / 44.3 | 0.650 |  | 0.853 |
| sdar | 1x32480 | primal | 0.9507 | 1869.6 | 51.2 / 51.6 / 53.2 | 0.762 | 1.172 |  |
| sdar | 1x65536 | dense |  | 4138.2 | 115.0 / 115.0 / 115.0 | 1.000 | 1.482 | 1.739 |
| sdar | 1x65536 | dual:geo:0.37:sq4 | 0.9368 | 2429.7 | 66.9 / 67.5 / 68.0 | 0.587 | 0.870 | 1.021 |
| sdar | 1x65536 | dual:geo:0.54:sq4 | 0.9435 | 2413.0 | 66.4 / 67.0 / 67.6 | 0.583 | 0.864 | 1.014 |
| sdar | 1x65536 | em2b |  | 2792.5 | 77.6 / 77.6 / 77.6 | 0.675 |  | 1.173 |
| sdar | 1x65536 | primal | 0.9501 | 2379.8 | 65.7 / 66.0 / 66.6 | 0.575 | 0.852 |  |
| sdar | 4x32480 | dense |  | 7005.0 | 194.6 / 194.6 / 194.6 | 1.000 | 1.513 | 2.062 |
| sdar | 4x32480 | dual:geo:0.37:sq4 | 0.9375 | 3466.7 | 79.0 / 95.2 / 117.0 | 0.495 | 0.749 | 1.020 |
| sdar | 4x32480 | dual:geo:0.54:sq4 | 0.9652 | 2963.1 | 62.8 / 83.6 / 91.6 | 0.423 | 0.640 | 0.872 |
| sdar | 4x32480 | em2b |  | 4629.7 | 128.6 / 128.6 / 128.6 | 0.661 |  | 1.362 |
| sdar | 4x32480 | primal | 0.9507 | 3398.0 | 91.4 / 94.5 / 97.5 | 0.485 | 0.734 |  |
| sdar | 4x65536 | dense |  | 13004.2 | 361.2 / 361.2 / 361.2 | 1.000 | 1.475 | 2.243 |
| sdar | 4x65536 | dual:geo:0.37:sq4 | 0.9368 | 6359.9 | 175.3 / 176.6 / 177.9 | 0.489 | 0.721 | 1.097 |
| sdar | 4x65536 | dual:geo:0.54:sq4 | 0.9435 | 6051.2 | 166.7 / 168.1 / 169.6 | 0.465 | 0.686 | 1.044 |
| sdar | 4x65536 | em2b |  | 8816.7 | 244.9 / 244.9 / 244.9 | 0.678 |  | 1.521 |
| sdar | 4x65536 | primal | 0.9501 | 5797.2 | 159.9 / 160.9 / 162.2 | 0.446 | 0.658 |  |
| sdar | 8x32480 | dense |  | 12729.0 | 353.6 / 353.6 / 353.6 | 1.000 | 1.455 | 2.323 |
| sdar | 8x32480 | dual:geo:0.37:sq4 | 0.9368 | 6040.2 | 129.3 / 170.2 / 203.6 | 0.475 | 0.690 | 1.102 |
| sdar | 8x32480 | dual:geo:0.54:sq4 | 0.9649 | 5018.3 | 108.5 / 142.2 / 167.9 | 0.394 | 0.573 | 0.916 |
| sdar | 8x32480 | em2b |  | 8751.1 | 243.1 / 243.1 / 243.1 | 0.687 |  | 1.597 |
| sdar | 8x32480 | primal | 0.9507 | 5479.0 | 148.9 / 152.5 / 155.8 | 0.430 | 0.626 |  |

## Full CUDA-graphed batched E2E decode step (Stage 3)

| Model | Config | Arm | Step ms | Speedup vs dense | Step / EM@2B [CI hi] | Step / Primal [CI hi] |
|---|---|---|---|---|---|---|
| llada | 1x131072 | dense | 9.623 | 1.000 |  [] |  [] |
| llada | 1x131072 | dual:geo:0.37:sq4 | 8.433 | 1.141 | 0.939 [0.940] | 0.940 [0.941] |
| llada | 1x131072 | em2b | 8.976 | 1.072 |  [] |  [] |
| llada | 1x131072 | primal | 8.969 | 1.073 | 0.999 [1.000] |  [] |
| llada | 1x33856 | dense | 8.135 | 1.000 |  [] |  [] |
| llada | 1x33856 | dual:geo:0.37:sq4 | 7.627 | 1.067 | 0.974 [0.974] | 0.968 [0.968] |
| llada | 1x33856 | em2b | 7.832 | 1.039 |  [] |  [] |
| llada | 1x33856 | primal | 7.880 | 1.032 | 1.006 [1.007] |  [] |
| llada | 4x131072 | dense | 17.194 | 1.000 |  [] |  [] |
| llada | 4x131072 | dual:geo:0.37:sq4 | 12.687 | 1.355 | 0.854 [0.859] | 0.953 [0.954] |
| llada | 4x131072 | em2b | 14.851 | 1.158 |  [] |  [] |
| llada | 4x131072 | primal | 13.319 | 1.291 | 0.897 [0.901] |  [] |
| llada | 4x33856 | dense | 11.743 | 1.000 |  [] |  [] |
| llada | 4x33856 | dual:geo:0.37:sq4 | 10.821 | 1.085 | 0.955 [0.956] | 0.980 [0.981] |
| llada | 4x33856 | em2b | 11.326 | 1.037 |  [] |  [] |
| llada | 4x33856 | primal | 11.038 | 1.064 | 0.975 [0.975] |  [] |
| llada | 4x65536 | dense | 13.299 | 1.000 |  [] |  [] |
| llada | 4x65536 | dual:geo:0.37:sq4 | 11.825 | 1.125 | 0.958 [0.961] | 0.996 [0.998] |
| llada | 4x65536 | em2b | 12.337 | 1.078 |  [] |  [] |
| llada | 4x65536 | primal | 11.868 | 1.121 | 0.962 [0.964] |  [] |
| llada | 8x33856 | dense | 15.235 | 1.000 |  [] |  [] |
| llada | 8x33856 | dual:geo:0.37:sq4 | 13.746 | 1.108 | 0.944 [0.946] | 0.997 [0.999] |
| llada | 8x33856 | em2b | 14.566 | 1.046 |  [] |  [] |
| llada | 8x33856 | primal | 13.782 | 1.105 | 0.946 [0.948] |  [] |
| llada | 8x65536 | dense | 18.554 | 1.000 |  [] |  [] |
| llada | 8x65536 | dual:geo:0.37:sq4 | 15.104 | 1.228 | 0.903 [0.905] | 0.983 [0.984] |
| llada | 8x65536 | em2b | 16.735 | 1.109 |  [] |  [] |
| llada | 8x65536 | primal | 15.373 | 1.207 | 0.919 [0.921] |  [] |
| sdar | 1x32480 | dense | 10.350 | 1.000 |  [] |  [] |
| sdar | 1x32480 | dual:geo:0.37:sq4 | 9.670 | 1.070 | 1.006 [1.009] | 0.984 [0.985] |
| sdar | 1x32480 | dual:geo:0.54:sq4 | 9.579 | 1.081 | 0.997 [0.999] | 0.975 [0.975] |
| sdar | 1x32480 | em2b | 9.611 | 1.077 |  [] |  [] |
| sdar | 1x32480 | primal | 9.829 | 1.053 | 1.023 [1.025] |  [] |
| sdar | 4x32480 | dense | 15.710 | 1.000 |  [] |  [] |
| sdar | 4x32480 | dual:geo:0.37:sq4 | 12.120 | 1.296 | 0.916 [0.922] | 1.004 [1.006] |
| sdar | 4x32480 | dual:geo:0.54:sq4 | 11.640 | 1.350 | 0.880 [0.885] | 0.965 [0.965] |
| sdar | 4x32480 | em2b | 13.226 | 1.188 |  [] |  [] |
| sdar | 4x32480 | primal | 12.067 | 1.302 | 0.912 [0.917] |  [] |
| sdar | 4x65536 | dense | 22.816 | 1.000 |  [] |  [] |
| sdar | 4x65536 | dual:geo:0.37:sq4 | 15.075 | 1.514 | 0.861 [0.871] | 1.041 [1.046] |
| sdar | 4x65536 | dual:geo:0.54:sq4 | 14.714 | 1.551 | 0.840 [0.849] | 1.016 [1.020] |
| sdar | 4x65536 | em2b | 17.516 | 1.303 |  [] |  [] |
| sdar | 4x65536 | primal | 14.488 | 1.575 | 0.827 [0.837] |  [] |
| sdar | 8x32480 | dense | 25.036 | 1.000 |  [] |  [] |
| sdar | 8x32480 | dual:geo:0.37:sq4 | 17.034 | 1.470 | 0.860 [0.868] | 1.039 [1.047] |
| sdar | 8x32480 | dual:geo:0.54:sq4 | 15.956 | 1.569 | 0.806 [0.812] | 0.973 [0.979] |
| sdar | 8x32480 | em2b | 19.798 | 1.265 |  [] |  [] |
| sdar | 8x32480 | primal | 16.398 | 1.527 | 0.828 [0.832] |  [] |

## Disclosures

- Stage 0C mechanical decision was degenerate; the disclosed amendment (`stage0_decision_amendment.json`) chose cap sq4 and the promoted lambdas; the mechanical lambda_u ran as a labelled check.
- EM@2B's fixed-count `select_fused` is faster than both threshold and principled selectors (selector_bench.csv); the C1 ratio is against `select_principled` as specified.
- Stage 3 real maps share one capacity per batch (ragged requests; dense / EM run the full common length); 64K / 128K use the Gate 1.7 planted-stress geometry with each rule's own maps (no exposed cohort that long).
- The optional AIME26 dynamic-length probe was not run (no Gate 1.16 AIME runner; disclosed in the Wave 2B plan rule).
- DG GW-45K misses at lambda_u; the pre-declared per-block-size lambda_dg (LAMBDA_DG_RULE -> 0.10) also has 5 / 15 runaways, so no separate lambda_dg rescues DG (C3 = FAIL, not PARTIAL_R32_UNIVERSAL). DG GW-45K has 15 runaway-dominated items: neighbouring lambdas swing accuracy by ~20 pp.
- C4 SDAR passes only at the matched-95 arm (lambda 0.54): at lambda_u the 1 x 32K step / EM@2B is 1.006.
- The first `final` computation (C1 / C5 false from two closeout defects: a 0775 reservation private dir, and a CPU harness that ran the frozen Gate 1.13 discovery kernel in the Triton interpreter) is retained in `superseded_r1/`; remediation and evidence in exploration_log.md and cpu_interpreter_diagnosis.json.
- See exploration_log.md for incidents (failed attempts retained) and hygiene.json / privacy_scan.json.
