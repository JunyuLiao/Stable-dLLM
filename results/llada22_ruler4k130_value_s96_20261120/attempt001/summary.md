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

Intervals are pointwise paired bootstraps within task. Full task scores, work counters, calibration receipts and attention spans are in [summary.json](summary.json).
