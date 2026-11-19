| Arm | Score / 100 | GLOBAL skipped | N / request | N / canvas | T / request | Mean W (s) | p90 W (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense_full_fix51994 | 90.00 | 0.00% | 5.05 | 2.53 | 41.7 | 0.2175 | 0.2598 |
| dense_piecewise | 90.00 | 0.00% | 5.05 | 2.53 | 41.7 | 0.2448 | 0.2955 |
| allkept_fa4 | 88.97 | 0.00% | 5.18 | 2.59 | 41.8 | 0.2594 | 0.3336 |
| mass_keep30_global_r4 | 89.67 | 69.55% | 5.50 | 2.75 | 42.0 | 0.2637 | 0.3208 |
| blasst_cti_r4 | 88.90 | 69.29% | 5.53 | 2.77 | 42.1 | 0.2632 | 0.3232 |
| v2_cti_r4 | 88.64 | 68.83% | 5.27 | 2.63 | 42.2 | 0.2629 | 0.3161 |
| cumulative_d512_r4 | 88.21 | 69.66% | 5.28 | 2.64 | 42.2 | 0.2807 | 0.3521 |

Mean W is synchronized, warmed request wall time. Scores are official equal-task RULER points.
GLOBAL skipped is pooled across all denoising calls. N / canvas is the ratio of total calls to total canvases.

| Paired comparison | Score difference, pp [95% CI] | Mean W ratio [95% CI] | Mean absolute request sparsity gap, pp |
|---|---:|---:|---:|
| dense_full_fix51994 vs allkept_fa4 | +1.03 [+0.00, +2.82] | 0.839 [0.820, 0.856] | 0.00 |
| dense_full_fix51994 vs mass_keep30_global_r4 | +0.33 [+0.00, +0.92] | 0.825 [0.796, 0.853] | 69.52 |
| dense_full_fix51994 vs blasst_cti_r4 | +1.10 [+0.00, +2.90] | 0.826 [0.805, 0.848] | 69.58 |
| dense_piecewise vs dense_full_fix51994 | +0.00 [+0.00, +0.00] | 1.126 [1.123, 1.128] | 0.00 |
| dense_piecewise vs allkept_fa4 | +1.03 [+0.00, +2.82] | 0.944 [0.923, 0.965] | 0.00 |
| dense_piecewise vs mass_keep30_global_r4 | +0.33 [+0.00, +0.92] | 0.928 [0.895, 0.960] | 69.52 |
| dense_piecewise vs blasst_cti_r4 | +1.10 [+0.00, +2.90] | 0.930 [0.906, 0.955] | 69.58 |
| allkept_fa4 vs dense_full_fix51994 | -1.03 [-2.82, +0.00] | 1.192 [1.168, 1.219] | 0.00 |
| allkept_fa4 vs mass_keep30_global_r4 | -0.69 [-2.31, +0.23] | 0.984 [0.948, 1.018] | 69.52 |
| allkept_fa4 vs blasst_cti_r4 | +0.08 [+0.00, +0.23] | 0.985 [0.956, 1.016] | 69.58 |
| mass_keep30_global_r4 vs dense_full_fix51994 | -0.33 [-0.92, +0.00] | 1.212 [1.173, 1.257] | 69.52 |
| mass_keep30_global_r4 vs allkept_fa4 | +0.69 [-0.23, +2.31] | 1.017 [0.982, 1.055] | 69.52 |
| mass_keep30_global_r4 vs blasst_cti_r4 | +0.77 [-0.15, +2.38] | 1.002 [0.975, 1.030] | 4.09 |
| blasst_cti_r4 vs dense_full_fix51994 | -1.10 [-2.90, +0.00] | 1.210 [1.180, 1.242] | 69.58 |
| blasst_cti_r4 vs allkept_fa4 | -0.08 [-0.23, +0.00] | 1.015 [0.984, 1.046] | 69.58 |
| blasst_cti_r4 vs mass_keep30_global_r4 | -0.77 [-2.38, +0.15] | 0.998 [0.971, 1.025] | 4.09 |
| v2_cti_r4 vs dense_full_fix51994 | -1.36 [-3.15, -0.15] | 1.209 [1.183, 1.236] | 68.96 |
| v2_cti_r4 vs allkept_fa4 | -0.33 [-0.92, +0.00] | 1.014 [0.990, 1.039] | 68.96 |
| v2_cti_r4 vs mass_keep30_global_r4 | -1.03 [-2.82, +0.08] | 0.997 [0.962, 1.032] | 6.04 |
| v2_cti_r4 vs blasst_cti_r4 | -0.26 [-0.77, +0.00] | 0.999 [0.972, 1.026] | 2.90 |
| cumulative_d512_r4 vs dense_full_fix51994 | -1.79 [-4.10, +0.00] | 1.291 [1.260, 1.322] | 69.55 |
| cumulative_d512_r4 vs allkept_fa4 | -0.77 [-2.31, +0.00] | 1.082 [1.056, 1.109] | 69.55 |
| cumulative_d512_r4 vs mass_keep30_global_r4 | -1.46 [-3.77, +0.15] | 1.065 [1.022, 1.107] | 3.35 |
| cumulative_d512_r4 vs blasst_cti_r4 | -0.69 [-2.31, +0.15] | 1.066 [1.034, 1.099] | 2.28 |
