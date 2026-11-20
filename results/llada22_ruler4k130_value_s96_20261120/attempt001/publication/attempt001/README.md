# Value-aware LLaDA2.2-mini RULER4K130

One H100, seed 42 and 130 previously examined prompts. Measured mass target 95.4958%. Each adaptive threshold used counts on 26 disjoint prompts. Accuracy is the official equal-task RULER macro. Latency is the clean synchronized warm replay.

| Method | Score / 100 | Denoise sparsity | Overall sparsity | N | N/C | T | W mean / p90 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense Flash SDPA | 81.24 | 0.00% | 0.00% | 9.19 | 3.78 | 44.4 | 2.142 / 2.887 |
| All-kept FA4 | 81.63 | 0.00% | 0.00% | 9.14 | 3.75 | 44.6 | 2.176 / 2.989 |
| Mass ranking | 66.71 | 95.50% | 37.34% | 11.09 | 4.61 | 42.8 | 2.428 / 4.313 |
| BLASST-CTI | 79.64 | 95.59% | 33.31% | 9.05 | 3.81 | 42.3 | 2.150 / 2.853 |
| V2-CTI | 81.45 | 95.15% | 33.55% | 9.20 | 3.78 | 43.9 | 2.204 / 2.896 |
| Cumulative D128 | 77.32 | 95.33% | 37.20% | 10.85 | 4.45 | 44.0 | 2.380 / 3.682 |
| C-gate V2-CTI | 79.78 | 95.57% | 34.10% | 9.40 | 3.84 | 44.2 | 2.212 / 3.000 |
| Confidence V2-CTI | 79.37 | 95.67% | 34.37% | 9.49 | 3.88 | 43.9 | 2.242 / 2.954 |

| Paired comparison | Δ score, pp [95% CI] | W ratio [95% CI] | Sparsity gap, pp |
|---|---:|---:|---:|
| V2-CTI vs All-kept FA4 | -0.18 [-2.22, +2.33] | 1.013 [0.987, 1.040] | +95.15 |
| V2-CTI vs Mass ranking | +14.74 [+10.38, +19.27] | 0.908 [0.871, 0.943] | -0.35 |
| V2-CTI vs BLASST-CTI | +1.81 [-0.69, +4.64] | 1.025 [0.991, 1.063] | -0.44 |
| Cumulative D128 vs All-kept FA4 | -4.31 [-8.28, -0.35] | 1.094 [1.057, 1.136] | +95.33 |
| Cumulative D128 vs Mass ranking | +10.62 [+4.92, +16.27] | 0.980 [0.934, 1.030] | -0.17 |
| Cumulative D128 vs BLASST-CTI | -2.32 [-5.99, +1.24] | 1.107 [1.059, 1.161] | -0.26 |
| Cumulative D128 vs V2-CTI | -4.13 [-7.80, -0.74] | 1.080 [1.045, 1.118] | +0.18 |
| C-gate V2-CTI vs All-kept FA4 | -1.85 [-4.60, +1.06] | 1.017 [0.994, 1.040] | +95.57 |
| C-gate V2-CTI vs Mass ranking | +13.08 [+8.26, +17.94] | 0.911 [0.871, 0.951] | +0.07 |
| C-gate V2-CTI vs BLASST-CTI | +0.14 [-2.90, +3.29] | 1.029 [0.994, 1.069] | -0.02 |
| C-gate V2-CTI vs V2-CTI | -1.67 [-3.76, +0.03] | 1.004 [0.982, 1.026] | +0.42 |
| Confidence V2-CTI vs All-kept FA4 | -2.26 [-5.71, +1.19] | 1.031 [1.002, 1.057] | +95.67 |
| Confidence V2-CTI vs Mass ranking | +12.67 [+7.27, +17.92] | 0.923 [0.878, 0.967] | +0.17 |
| Confidence V2-CTI vs BLASST-CTI | -0.27 [-3.88, +3.29] | 1.043 [1.009, 1.077] | +0.08 |
| Confidence V2-CTI vs V2-CTI | -2.08 [-5.00, +0.42] | 1.017 [0.990, 1.045] | +0.52 |

Intervals are pointwise paired bootstraps within task. Full task scores, work counters, calibration receipts and attention spans are in [summary.json](../../summary.json).

## Work and request latency

| Arm | Retained tile work (M) | Skipped tiles / all phases | QK / PV discovery (G pairs) | CUDA discovery + packing (ms/request) | Sparse or dense denoise consumer (ms/request) | Mean W / Flash |
|---|---:|---:|---:|---:|---:|---:|
| Dense Flash SDPA | 22.87 | 0.00% | 0.00 / 0.00 | 0.0 | 13.4 | 1.000× |
| All-kept FA4 | 22.72 | 0.00% | 0.00 / 0.00 | 13.2 | 38.7 | 1.016× |
| Mass ranking | 1.22 | 37.34% | 20.49 / 0.00 | 55.4 | 41.3 | 1.133× |
| BLASST-CTI | 0.99 | 33.31% | 18.30 / 0.00 | 33.4 | 33.2 | 1.003× |
| V2-CTI | 1.11 | 33.55% | 18.01 / 18.01 | 50.9 | 34.1 | 1.029× |
| Cumulative D128 | 1.26 | 37.20% | 21.69 / 21.69 | 81.1 | 40.2 | 1.111× |
| C-gate V2-CTI | 1.04 | 34.10% | 18.45 / 18.45 | 52.0 | 34.6 | 1.033× |
| Confidence V2-CTI | 1.02 | 34.37% | 19.28 / 19.28 | 54.3 | 35.3 | 1.047× |

Audit event spans are separate from clean timing. PV discovery uses D32 except for cumulative D128. Dense prefill and commit are included in request latency and in the overall tile denominator.

## Paired outcomes and trajectories

| Comparison | Item score | Count | Δ N | Δ C | Δ T | Δ W (ms) | Δ kept tiles / request |
|---|---|---:|---:|---:|---:|---:|---:|
| V2-CTI vs Mass ranking | higher | 33 | -6.39 | +0.12 | +4.58 | -683.0 | -2677 |
| V2-CTI vs Mass ranking | lower | 5 | +2.80 | +0.00 | +0.00 | +246.4 | +2848 |
| V2-CTI vs Mass ranking | same | 92 | -0.53 | -0.01 | -0.16 | -85.3 | -320 |
| V2-CTI vs BLASST-CTI | higher | 11 | +4.09 | +0.82 | +22.82 | +592.0 | +4919 |
| V2-CTI vs BLASST-CTI | lower | 7 | +5.00 | +0.00 | -1.57 | +546.3 | +6677 |
| V2-CTI vs BLASST-CTI | same | 112 | -0.54 | -0.02 | -0.31 | -29.1 | +191 |
| Cumulative D128 vs Mass ranking | higher | 31 | -4.19 | +0.13 | +5.03 | -462.1 | -390 |
| Cumulative D128 vs Mass ranking | lower | 9 | +5.67 | +0.00 | +3.00 | +563.9 | +5363 |
| Cumulative D128 vs Mass ranking | same | 90 | +0.53 | +0.00 | -0.33 | +33.3 | +76 |
| Cumulative D128 vs BLASST-CTI | higher | 11 | +5.91 | +0.73 | +21.64 | +792.9 | +10498 |
| Cumulative D128 vs BLASST-CTI | lower | 12 | +6.08 | +0.00 | -3.00 | +675.3 | +7456 |
| Cumulative D128 vs BLASST-CTI | same | 107 | +0.91 | +0.00 | +0.19 | +122.9 | +596 |
| C-gate V2-CTI vs Mass ranking | higher | 34 | -5.65 | +0.12 | +5.12 | -632.8 | -3266 |
| C-gate V2-CTI vs Mass ranking | lower | 9 | +2.00 | +0.00 | +0.33 | +114.4 | -870 |
| C-gate V2-CTI vs Mass ranking | same | 87 | -0.53 | +0.01 | +0.00 | -87.8 | -697 |
| C-gate V2-CTI vs BLASST-CTI | higher | 10 | +6.00 | +1.00 | +27.00 | +801.9 | +5010 |
| C-gate V2-CTI vs BLASST-CTI | lower | 9 | +2.89 | +0.00 | -0.78 | +312.3 | +1396 |
| C-gate V2-CTI vs BLASST-CTI | same | 111 | -0.36 | -0.01 | -0.15 | -24.5 | -148 |
| C-gate V2-CTI vs V2-CTI | higher | 3 | -6.33 | +0.00 | +3.67 | -641.2 | -8376 |
| C-gate V2-CTI vs V2-CTI | lower | 10 | +1.60 | +0.00 | -0.70 | +131.9 | -2607 |
| C-gate V2-CTI vs V2-CTI | same | 117 | +0.25 | +0.02 | +0.32 | +13.9 | -212 |
| Confidence V2-CTI vs Mass ranking | higher | 34 | -6.00 | +0.15 | +4.32 | -651.2 | -3966 |
| Confidence V2-CTI vs Mass ranking | lower | 7 | +1.00 | +0.00 | -0.14 | +107.2 | -632 |
| Confidence V2-CTI vs Mass ranking | same | 89 | -0.12 | +0.00 | -0.08 | -31.2 | -596 |
| Confidence V2-CTI vs BLASST-CTI | higher | 9 | +6.22 | +1.00 | +27.11 | +883.0 | +4686 |
| Confidence V2-CTI vs BLASST-CTI | lower | 12 | +3.00 | +0.00 | -1.50 | +424.8 | +939 |
| Confidence V2-CTI vs BLASST-CTI | same | 109 | -0.31 | +0.00 | -0.17 | -9.0 | -184 |
| Confidence V2-CTI vs V2-CTI | higher | 5 | -6.80 | +0.00 | +0.00 | -637.3 | -11704 |
| Confidence V2-CTI vs V2-CTI | lower | 10 | +2.40 | +0.00 | -1.10 | +277.8 | -867 |
| Confidence V2-CTI vs V2-CTI | same | 115 | +0.42 | +0.02 | +0.12 | +46.9 | -188 |

Each row pairs the same prompts. These are descriptive differences within score groups.

## Calibration and task scores

| Arm | Threshold | Count-only calibration | Final gap to mass (pp) | Candidates |
|---|---:|---:|---:|---:|
| V2-CTI | 0.16 | 95.208% | -0.347 | 1 |
| Cumulative D128 | 0.65 | 95.433% | -0.167 | 1 |
| C-gate V2-CTI | 0.7529149 | 95.551% | +0.070 | 3 |
| Confidence V2-CTI | 0.7662163 | 95.626% | +0.172 | 2 |

| Task | Dense Flash SDPA | All-kept FA4 | Mass ranking | BLASST-CTI | V2-CTI | Cumulative D128 | C-gate V2-CTI | Confidence V2-CTI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cwe | 22.00 | 27.00 | 13.00 | 22.00 | 23.00 | 26.00 | 18.00 | 31.00 |
| fwe | 86.67 | 86.67 | 76.67 | 73.33 | 73.33 | 76.67 | 66.67 | 73.33 |
| niah_multikey_1 | 100.00 | 100.00 | 90.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multikey_2 | 100.00 | 100.00 | 100.00 | 90.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multikey_3 | 100.00 | 100.00 | 80.00 | 100.00 | 100.00 | 80.00 | 90.00 | 80.00 |
| niah_multiquery | 100.00 | 100.00 | 60.00 | 100.00 | 100.00 | 97.50 | 100.00 | 97.50 |
| niah_multivalue | 97.50 | 97.50 | 47.50 | 90.00 | 92.50 | 75.00 | 92.50 | 90.00 |
| niah_single_1 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_single_2 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_single_3 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 90.00 | 100.00 | 100.00 |
| qa_1 | 70.00 | 70.00 | 60.00 | 70.00 | 80.00 | 70.00 | 80.00 | 70.00 |
| qa_2 | 80.00 | 80.00 | 40.00 | 90.00 | 90.00 | 90.00 | 90.00 | 90.00 |
| vt | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

[Frozen run protocol](../../protocol.json) · [Paired scores and work counts](../../summary.json) · [Execution completion](../../final_complete.json)
