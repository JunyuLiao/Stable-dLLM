# Gate 1.17 conditional post-sink top-p frontier: NO-GO

Cond-Winner (frozen in Wave 2A): `rel_damp` cap `c128`; shared lambda_r32 = 0.5 (`cond:damp:0.50:c128`); lambda_dg = 0.8. Fast-fail: passed.

Computed mechanically by `experiments/gate1_17_report.py final` under the pre-registered rules (`wave2a_plan.json`, `criteria_interpretation.json`). Exposed development cohorts only; Gate 2 reserves sealed.

## GO / NO-GO

| Criterion | Passed | Failing checks |
|---|---|---|
| C1 | yes | - |
| C2 | NO | llada (8xreal_le_primal95, 8x65536_le_primal95, aggressive_8xreal_faster_than_primal97, aggressive_8x65536_faster_than_primal97); sdar (acc, ci_hi_vs_primal95, 1xreal_le_em2b, 4x65536_dense_speedup_ge_1.5, 4xreal_le_primal95, 8xreal_le_primal95, 4x65536_le_primal95) |
| C3 | NO | llada_humaneval; sdar_ruler32k; sdar_ruler4k |
| C4 | yes | - |

## Zero per-benchmark tuning (C3)

| Cell | Arm | Accuracy | Bar | Physical skip | N/C | N/C / allkept | Pass |
|---|---|---|---|---|---|---|---|
| llada_ruler32k | `cond:damp:0.50:c128` | 88.72 | 88.5 | 0.9564 | 4.275 | 1.048 | True |
| llada_ruler4k | `cond:damp:0.50:c128` | 81.90 | 80.5 | 0.8977 | 3.833 | 1.023 | True |
| llada_humaneval | `cond:damp:0.50:c128` | 78.66 | 81.0 | 0.4971 | 3.357 | 0.937 | False |
| sdar_ruler32k | `cond:damp:0.50:c128` | 59.74 | 61.5 | 0.9428 | 10.979 | 0.984 | False |
| sdar_ruler4k | `cond:damp:0.50:c128` | 84.73 | 85.0 | 0.8932 | 5.978 | 0.963 | False |
| sdar_humaneval | `cond:damp:0.50:c128` | 72.56 | 70.0 | 0.4166 | 8.119 | 0.964 | True |
| dg_humaneval | `cond:damp:0.80:c128` | 96.95 | 94.5 | 0.5881 | 7.917 |  | True |
| dg_gw45k | `cond:damp:0.80:c128` | 46.03 | 43.0 | 0.9153 | 9.476 |  | True |

## Accuracy-latency joint frontier (E2E step / DG attention)

| Model | Config | Arm | Accuracy | Diff vs Primal95 [CI] | Latency | x dense | / EM@2B [CI hi] | / Primal95 | Pareto |
|---|---|---|---|---|---|---|---|---|---|
| llada | 1xreal | `cond:damp:0.40:c128` | 88.72 | -0.38 [-1.54, 0.77] | 7.734 | 1.051 | 0.988 [0.988] | 0.982 | False |
| llada | 1xreal | `cond:damp:0.50:c128` | 88.72 | -0.38 [-2.31, 1.54] | 7.607 | 1.069 | 0.971 [0.972] | 0.966 | True |
| llada | 1xreal | `cond:damp:0.65:c128` | 85.06 | -4.04 [-8.85, 0.77] | 7.411 | 1.097 | 0.946 [0.947] | 0.941 | True |
| llada | 1xreal | `dense` | 90.26 | 1.15 [0.77, 1.54] | 8.130 | 1.000 |  [] |  | True |
| llada | 1xreal | `em2b` |  |  [, ] | 7.832 | 1.038 |  [] | 0.995 | None |
| llada | 1xreal | `primal@0.90` | 89.49 | 0.38 [0.00, 0.77] | 8.145 | 0.998 | 1.040 [1.040] | 1.034 | False |
| llada | 1xreal | `primal@0.95` | 89.10 |  [, ] | 7.874 | 1.033 | 1.005 [1.006] |  | True |
| llada | 1xreal | `primal@0.97` | 87.18 | -1.92 [-3.85, 0.00] | 7.960 | 1.021 | 1.016 [1.017] | 1.011 | False |
| llada | 4x131072 | `cond:damp:0.40:c128` | 88.72 | -0.38 [-1.54, 0.77] | 12.381 | 1.387 | 0.837 [0.839] | 0.945 | False |
| llada | 4x131072 | `cond:damp:0.50:c128` | 88.72 | -0.38 [-2.31, 1.54] | 12.229 | 1.404 | 0.826 [0.829] | 0.933 | True |
| llada | 4x131072 | `cond:damp:0.65:c128` | 85.06 | -4.04 [-8.85, 0.77] | 12.391 | 1.386 | 0.837 [0.840] | 0.946 | False |
| llada | 4x131072 | `dense` | 90.26 | 1.15 [0.77, 1.54] | 17.169 | 1.000 |  [] |  | True |
| llada | 4x131072 | `em2b` |  |  [, ] | 14.800 | 1.160 |  [] | 1.129 | None |
| llada | 4x131072 | `primal@0.90` | 89.49 | 0.38 [0.00, 0.77] | 15.638 | 1.098 | 1.057 [1.060] | 1.193 | True |
| llada | 4x131072 | `primal@0.95` | 89.10 |  [, ] | 13.104 | 1.310 | 0.885 [0.888] |  | True |
| llada | 4x131072 | `primal@0.97` | 87.18 | -1.92 [-3.85, 0.00] | 12.768 | 1.345 | 0.863 [0.865] | 0.974 | False |
| llada | 4xreal | `cond:damp:0.40:c128` | 88.72 | -0.38 [-1.54, 0.77] | 11.186 | 1.056 | 0.988 [0.990] | 1.013 | False |
| llada | 4xreal | `cond:damp:0.50:c128` | 88.72 | -0.38 [-2.31, 1.54] | 10.994 | 1.074 | 0.972 [0.973] | 0.996 | True |
| llada | 4xreal | `cond:damp:0.65:c128` | 85.06 | -4.04 [-8.85, 0.77] | 10.774 | 1.096 | 0.952 [0.953] | 0.976 | False |
| llada | 4xreal | `dense` | 90.26 | 1.15 [0.77, 1.54] | 11.811 | 1.000 |  [] |  | True |
| llada | 4xreal | `em2b` |  |  [, ] | 11.316 | 1.044 |  [] | 1.025 | None |
| llada | 4xreal | `primal@0.90` | 89.49 | 0.38 [0.00, 0.77] | 11.125 | 1.062 | 0.983 [0.984] | 1.008 | True |
| llada | 4xreal | `primal@0.95` | 89.10 |  [, ] | 11.039 | 1.070 | 0.976 [0.977] |  | True |
| llada | 4xreal | `primal@0.97` | 87.18 | -1.92 [-3.85, 0.00] | 10.624 | 1.112 | 0.939 [0.940] | 0.962 | True |
| llada | 8x65536 | `cond:damp:0.40:c128` | 88.72 | -0.38 [-1.54, 0.77] | 15.057 | 1.230 | 0.901 [0.903] | 1.004 | False |
| llada | 8x65536 | `cond:damp:0.50:c128` | 88.72 | -0.38 [-2.31, 1.54] | 15.253 | 1.214 | 0.912 [0.914] | 1.017 | False |
| llada | 8x65536 | `cond:damp:0.65:c128` | 85.06 | -4.04 [-8.85, 0.77] | 15.135 | 1.224 | 0.905 [0.907] | 1.009 | False |
| llada | 8x65536 | `dense` | 90.26 | 1.15 [0.77, 1.54] | 18.522 | 1.000 |  [] |  | True |
| llada | 8x65536 | `em2b` |  |  [, ] | 16.716 | 1.108 |  [] | 1.114 | None |
| llada | 8x65536 | `primal@0.90` | 89.49 | 0.38 [0.00, 0.77] | 16.373 | 1.131 | 0.979 [0.981] | 1.091 | True |
| llada | 8x65536 | `primal@0.95` | 89.10 |  [, ] | 15.000 | 1.235 | 0.897 [0.899] |  | True |
| llada | 8x65536 | `primal@0.97` | 87.18 | -1.92 [-3.85, 0.00] | 14.497 | 1.278 | 0.867 [0.868] | 0.966 | True |
| llada | 8xreal | `cond:damp:0.40:c128` | 88.72 | -0.38 [-1.54, 0.77] | 13.873 | 1.099 | 0.953 [0.954] | 1.007 | False |
| llada | 8xreal | `cond:damp:0.50:c128` | 88.72 | -0.38 [-2.31, 1.54] | 13.913 | 1.095 | 0.955 [0.956] | 1.010 | False |
| llada | 8xreal | `cond:damp:0.65:c128` | 85.06 | -4.04 [-8.85, 0.77] | 13.540 | 1.126 | 0.930 [0.931] | 0.983 | False |
| llada | 8xreal | `dense` | 90.26 | 1.15 [0.77, 1.54] | 15.240 | 1.000 |  [] |  | True |
| llada | 8xreal | `em2b` |  |  [, ] | 14.565 | 1.046 |  [] | 1.057 | None |
| llada | 8xreal | `primal@0.90` | 89.49 | 0.38 [0.00, 0.77] | 14.689 | 1.038 | 1.009 [1.010] | 1.066 | True |
| llada | 8xreal | `primal@0.95` | 89.10 |  [, ] | 13.777 | 1.106 | 0.946 [0.947] |  | True |
| llada | 8xreal | `primal@0.97` | 87.18 | -1.92 [-3.85, 0.00] | 13.338 | 1.143 | 0.916 [0.918] | 0.968 | True |
| sdar | 1xreal | `cond:damp:0.45:c128` | 61.79 | -1.35 [-4.23, 1.54] | 9.755 | 1.060 | 1.017 [1.019] | 0.993 | True |
| sdar | 1xreal | `cond:damp:0.50:c128` | 59.74 | -3.40 [-6.60, -0.19] | 9.694 | 1.067 | 1.011 [1.013] | 0.987 | False |
| sdar | 1xreal | `cond:damp:0.55:c128` | 60.32 | -2.82 [-6.28, 0.64] | 9.611 | 1.076 | 1.002 [1.005] | 0.979 | True |
| sdar | 1xreal | `cond:damp:0.65:c128` | 56.73 | -6.41 [-12.82, 0.00] | 9.507 | 1.088 | 0.991 [0.993] | 0.968 | True |
| sdar | 1xreal | `dense` | 60.96 | -2.18 [-10.13, 5.64] | 10.342 | 1.000 |  [] |  | False |
| sdar | 1xreal | `em2b` |  |  [, ] | 9.591 | 1.078 |  [] | 0.977 | None |
| sdar | 1xreal | `primal@0.90` | 62.76 | -0.38 [-1.15, 0.38] | 9.982 | 1.036 | 1.041 [1.043] | 1.016 | False |
| sdar | 1xreal | `primal@0.95` | 63.14 |  [, ] | 9.821 | 1.053 | 1.024 [1.026] |  | True |
| sdar | 4x65536 | `cond:damp:0.45:c128` | 61.79 | -1.35 [-4.23, 1.54] | 14.859 | 1.485 | 0.865 [0.872] | 1.029 | False |
| sdar | 4x65536 | `cond:damp:0.50:c128` | 59.74 | -3.40 [-6.60, -0.19] | 14.792 | 1.492 | 0.861 [0.869] | 1.025 | False |
| sdar | 4x65536 | `cond:damp:0.55:c128` | 60.32 | -2.82 [-6.28, 0.64] | 14.703 | 1.501 | 0.856 [0.863] | 1.018 | False |
| sdar | 4x65536 | `cond:damp:0.65:c128` | 56.73 | -6.41 [-12.82, 0.00] | 14.630 | 1.509 | 0.852 [0.859] | 1.013 | False |
| sdar | 4x65536 | `dense` | 60.96 | -2.18 [-10.13, 5.64] | 22.072 | 1.000 |  [] |  | False |
| sdar | 4x65536 | `em2b` |  |  [, ] | 17.170 | 1.285 |  [] | 1.189 | None |
| sdar | 4x65536 | `primal@0.90` | 62.76 | -0.38 [-1.15, 0.38] | 18.537 | 1.191 | 1.080 [1.089] | 1.284 | False |
| sdar | 4x65536 | `primal@0.95` | 63.14 |  [, ] | 14.438 | 1.529 | 0.841 [0.848] |  | True |
| sdar | 4xreal | `cond:damp:0.45:c128` | 61.79 | -1.35 [-4.23, 1.54] | 12.283 | 1.277 | 0.945 [0.946] | 1.019 | False |
| sdar | 4xreal | `cond:damp:0.50:c128` | 59.74 | -3.40 [-6.60, -0.19] | 12.090 | 1.298 | 0.930 [0.932] | 1.003 | False |
| sdar | 4xreal | `cond:damp:0.55:c128` | 60.32 | -2.82 [-6.28, 0.64] | 11.880 | 1.321 | 0.914 [0.915] | 0.986 | True |
| sdar | 4xreal | `cond:damp:0.65:c128` | 56.73 | -6.41 [-12.82, 0.00] | 11.561 | 1.357 | 0.890 [0.891] | 0.960 | True |
| sdar | 4xreal | `dense` | 60.96 | -2.18 [-10.13, 5.64] | 15.691 | 1.000 |  [] |  | False |
| sdar | 4xreal | `em2b` |  |  [, ] | 12.993 | 1.208 |  [] | 1.078 | None |
| sdar | 4xreal | `primal@0.90` | 62.76 | -0.38 [-1.15, 0.38] | 13.077 | 1.200 | 1.006 [1.008] | 1.085 | False |
| sdar | 4xreal | `primal@0.95` | 63.14 |  [, ] | 12.048 | 1.302 | 0.927 [0.928] |  | True |
| sdar | 8xreal | `cond:damp:0.45:c128` | 61.79 | -1.35 [-4.23, 1.54] | 17.133 | 1.454 | 0.872 [0.879] | 1.044 | False |
| sdar | 8xreal | `cond:damp:0.50:c128` | 59.74 | -3.40 [-6.60, -0.19] | 16.646 | 1.497 | 0.847 [0.854] | 1.014 | False |
| sdar | 8xreal | `cond:damp:0.55:c128` | 60.32 | -2.82 [-6.28, 0.64] | 16.192 | 1.539 | 0.824 [0.830] | 0.987 | True |
| sdar | 8xreal | `cond:damp:0.65:c128` | 56.73 | -6.41 [-12.82, 0.00] | 15.477 | 1.610 | 0.787 [0.795] | 0.943 | True |
| sdar | 8xreal | `dense` | 60.96 | -2.18 [-10.13, 5.64] | 24.920 | 1.000 |  [] |  | False |
| sdar | 8xreal | `em2b` |  |  [, ] | 19.654 | 1.268 |  [] | 1.198 | None |
| sdar | 8xreal | `primal@0.90` | 62.76 | -0.38 [-1.15, 0.38] | 18.656 | 1.336 | 0.949 [0.958] | 1.137 | False |
| sdar | 8xreal | `primal@0.95` | 63.14 |  [, ] | 16.411 | 1.518 | 0.835 [0.842] |  | True |
| dg | 131072 | `cond:damp:0.75:c128` | 33.06 |  [, ] | 3874.651 | 4.553 | 0.645 [0.647] |  | True |
| dg | 131072 | `cond:damp:0.80:c128` | 46.03 |  [, ] | 3912.454 | 4.509 | 0.652 [0.654] |  | True |
| dg | 131072 | `dense` |  |  [, ] | 17640.248 |  | 2.939 [2.952] |  | None |
| dg | 131072 | `em2b` |  |  [, ] | 6002.732 | 2.939 |  [] |  | None |
| dg | 131072 | `primal@64` | 43.02 |  [, ] | 5033.937 | 3.504 | 0.839 [0.841] |  | False |
| dg | real | `cond:damp:0.75:c128` | 33.06 |  [, ] | 2868.335 | 2.141 | 0.894 [0.894] |  | False |
| dg | real | `cond:damp:0.80:c128` | 46.03 |  [, ] | 2632.904 | 2.332 | 0.821 [0.821] |  | True |
| dg | real | `dense` |  |  [, ] | 6140.552 |  | 1.914 [1.917] |  | None |
| dg | real | `em2b` |  |  [, ] | 3208.833 | 1.914 |  [] |  | None |
| dg | real | `primal@64` | 43.02 |  [, ] | 2749.148 | 2.234 | 0.857 [0.857] |  | False |

## Disclosures

- Primal 90 / 95 / 97 % LLaDA 32K and 90 / 95 % SDAR 32K maps and accuracies are in-session runs; LLaDA 4K / HumanEval Primal and allkept references are cited prior-gate runs (read-only); DiffusionGemma Primal B = 64 maps / accuracy are the Gate 1.13 GW-45K run (read-only), EM@2B DG rates the Gate 1.7 canonical leaf.
- Stage 3 real maps share one capacity per batch (ragged requests; dense / EM run the full common length); 64K / 128K use the Gate 1.7 planted-stress geometry with each rule's own maps.
- EM@2B accuracy is not re-measured in Gate 1.17 (latency reference only). The frontier's `dense` row pairs SplitDenseFused latency with the allkept_fa4 accuracy (LLaDA: archived control; SDAR: in-session).
- See exploration_log.md for the run log, incidents and decisions; hygiene.json / privacy_scan.json for C4.

## Worker notes (narrative; not part of the mechanical decision)

- **rel_damp beats rel_topp on every LLaDA 32K point** (+2.31 / +1.35 / +4.23 pp at lambda 0.40 / 0.50 / 0.65) and
  won the pre-registered five-cell score (74.55 vs 73.26). The 128K dead-head microcheck matches the mechanism: at a
  99.5 % sink, rel_topp spends the full 128-tile cap on dead heads while rel_damp keeps 0 and both keep the needle.
- **Where one shared lambda_r32 = 0.50 holds:** LLaDA RULER 32K 88.72 (vs in-session Primal @95 -0.38 [-2.31, +1.54])
  and LLaDA RULER 4K 81.90 (lossless vs all-kept, +6.0 pp over Primal 4K-95); the aggressive lambda 0.65 keeps LLaDA
  32K at 85.06 (rel_topp 80.83).
- **SDAR's lambda_r32 interpolation was optimistic:** the freeze estimated SDAR 32K at 0.50 as 61.06 (linear between
  0.45 = 61.79 and 0.55 = 60.32); the measured point is 59.74, so the SDAR curve is not monotone at n = 26.
- **Where it does not:** SDAR RULER 32K 59.74 (significantly below Primal @95: -3.40 [-6.60, -0.19]), SDAR RULER 4K
  84.73 (significantly below all-kept: -2.26 [-4.83, -0.14]) and LLaDA HumanEval 78.66 (-5.49 [-10.98, 0.00] vs
  all-kept). The cond rule is not lossless across tasks at one lambda.
- **DiffusionGemma at lambda_dg = 0.80 passes every DG check:** GW-45K 46.03 (4 / 15 runaways; Primal B=64 43.02),
  HumanEval 96.95 (Primal 95.73), real-mask attention 0.429x dense / 0.821x EM@2B at 45K and 0.222x / 0.652x at 128K.
- **Speed:** rel_damp beats EM@2B end to end on LLaDA at every configuration and on SDAR at B >= 4, and beats Primal at
  LLaDA 4 x 128K (0.933x step). It is 1.0-2.5 % slower per E2E step than Primal @95 at LLaDA 8 x 32K / 8 x 64K and SDAR
  B >= 4: its refresh is cheaper, but its held FoldedSparse pass is slower because c128 lets a few concentrated units
  keep up to 128 tiles (Primal's balanced cap is 2B = 52 at 32K), which lengthens the consumer's critical path. A
  balanced cap or a load-aware consumer split would be a new arm for a later gate.
- **Code / short cells:** SDAR HumanEval 72.56 (vs all-kept 71.34) and DG HumanEval 96.95 pass at the shared /
  per-model lambda; LLaDA HumanEval (78.66) does not.
- **Budget:** 3.364 GPU-h under one MPS lease (target 3.5-4.5, cap 6.0); release verified.
