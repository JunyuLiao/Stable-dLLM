# LLaDA2.2-mini RULER4K at 70% denoising sparsity

130 archived RULER4K prompts, 10 per task and seed 42. Score is the official equal-task mean out of 100. Sparsity pools consumed denoise tiles across all 20 layers, including mandatory tiles and every denoising call. The overall rate additionally counts dense prefill and commit. Mean W and p90 W use synchronized, warmed request replays. The released panel uses the prior set of prompts, which has been examined on DiffusionGemma.

| Arm | RULER | Denoise skipped | Overall skipped | N / request | C / request | N / C pooled | Output T | W mean / p90 (ms) | W / Flash SDPA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Flash SDPA | 81.24 | 0.00% | 0.00% | 9.19 | 2.43 | 3.78 | 44.4 | 2114.1 / 2836.9 | 1.000× |
| Dense FA4 | 80.74 | 0.00% | 0.00% | 9.34 | 2.43 | 3.84 | 44.5 | 2132.4 / 2979.9 | 1.009× |
| All-kept sparse FA4 | 81.63 | 0.00% | 0.00% | 9.14 | 2.44 | 3.75 | 44.6 | 2144.5 / 2914.8 | 1.014× |
| Mass ranking | 82.53 | 69.09% | 23.33% | 8.65 | 2.42 | 3.57 | 44.3 | 2142.5 / 2743.5 | 1.013× |
| BLASST-CTI | 81.40 | 68.13% | 23.56% | 8.96 | 2.43 | 3.69 | 44.5 | 2143.4 / 2719.2 | 1.014× |
| Gaussian32 V2-CTI | 81.40 | 69.09% | 23.81% | 8.90 | 2.43 | 3.66 | 44.3 | 2169.7 / 2802.9 | 1.026× |
| Cumulative D128 | 81.53 | 69.15% | 23.66% | 8.82 | 2.43 | 3.63 | 44.6 | 2193.0 / 2773.3 | 1.037× |

## Value-aware comparisons

| Method | Baseline | Paired score delta, pp [95% CI] | Improved / worsened items | W ratio [95% CI] | Mean absolute paired sparsity gap, pp |
|---|---|---:|---:|---:|---:|
| Gaussian32 V2-CTI | Mass ranking | -1.13 [-3.00, +0.41] | 3 / 6 | 1.013 [0.995, 1.030] | 5.80 |
| Gaussian32 V2-CTI | BLASST-CTI | +0.00 [-0.69, +0.69] | 1 / 1 | 1.012 [0.999, 1.027] | 2.49 |
| Gaussian32 V2-CTI | Dense Flash SDPA | +0.15 [-0.54, +0.85] | 3 / 2 | 1.026 [1.008, 1.043] | 68.55 |
| Cumulative D128 | Mass ranking | -1.00 [-2.69, +0.15] | 1 / 4 | 1.024 [1.004, 1.045] | 5.60 |
| Cumulative D128 | BLASST-CTI | +0.13 [-0.67, +0.90] | 3 / 3 | 1.023 [1.004, 1.042] | 2.04 |
| Cumulative D128 | Dense Flash SDPA | +0.28 [-0.38, +0.85] | 5 / 1 | 1.037 [1.017, 1.057] | 68.46 |

Intervals resample paired IDs within each of the 13 tasks using unrounded answer credit. Intervals are unadjusted and describe this cohort. W ratios divide paired aggregate mean request times.

| Method vs baseline | Item score change | n | Δ N | Δ C | Δ T | Δ W (ms) |
|---|---|---:|---:|---:|---:|---:|
| Gaussian32 V2-CTI vs Dense Flash SDPA | gains | 3 | -3.00 | +0.00 | +0.00 | +79.3 |
| Gaussian32 V2-CTI vs Dense Flash SDPA | losses | 2 | -1.00 | +0.00 | +0.00 | +92.9 |
| Gaussian32 V2-CTI vs Dense Flash SDPA | ties | 125 | -0.22 | +0.00 | -0.14 | +54.5 |
| Gaussian32 V2-CTI vs Mass ranking | gains | 3 | -2.00 | +0.00 | +0.00 | -207.6 |
| Gaussian32 V2-CTI vs Mass ranking | losses | 6 | +5.67 | +0.00 | -0.17 | +485.8 |
| Gaussian32 V2-CTI vs Mass ranking | ties | 121 | +0.04 | +0.01 | +0.04 | +10.2 |
| Gaussian32 V2-CTI vs BLASST-CTI | gains | 1 | -4.00 | +0.00 | +0.00 | -131.8 |
| Gaussian32 V2-CTI vs BLASST-CTI | losses | 1 | +2.00 | +0.00 | +0.00 | +176.1 |
| Gaussian32 V2-CTI vs BLASST-CTI | ties | 128 | -0.05 | +0.00 | -0.16 | +26.4 |
| Cumulative D128 vs Dense Flash SDPA | gains | 5 | -5.80 | +0.00 | +0.00 | -75.7 |
| Cumulative D128 vs Dense Flash SDPA | losses | 1 | -1.00 | +0.00 | +8.00 | +39.3 |
| Cumulative D128 vs Dense Flash SDPA | ties | 124 | -0.15 | +0.00 | +0.05 | +85.5 |
| Cumulative D128 vs Mass ranking | gains | 1 | -10.00 | +0.00 | +0.00 | -1025.8 |
| Cumulative D128 vs Mass ranking | losses | 4 | +5.50 | +0.00 | -0.25 | +644.9 |
| Cumulative D128 vs Mass ranking | ties | 125 | +0.08 | +0.01 | +0.30 | +40.1 |
| Cumulative D128 vs BLASST-CTI | gains | 3 | -5.67 | +0.00 | +0.00 | -176.8 |
| Cumulative D128 vs BLASST-CTI | losses | 3 | -1.00 | +0.00 | +2.67 | +37.0 |
| Cumulative D128 vs BLASST-CTI | ties | 124 | +0.01 | +0.00 | +0.02 | +55.5 |

Each group pairs the exact same prompts. Deltas are descriptive means within each item-credit group.

## Physical work and native trajectory

| Method | Denoise kept / eligible tiles (M) | Valid denoise pairs skipped | Discovery QK / PV pairs (B) | Held-call share | Mean S (ms) | Amortized S / N (ms) | EOS / cap requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense Flash SDPA | 22.87 / 22.87 | 0.00% | 0.00 / 0.00 | 0.0% | 2106.0 | 229.10 | 110 / 20 |
| Dense FA4 | 23.27 / 23.27 | 0.00% | 0.00 / 0.00 | 0.0% | 2124.7 | 227.52 | 110 / 20 |
| All-kept sparse FA4 | 22.72 / 22.72 | 0.00% | 0.00 / 0.00 | 61.8% | 2136.6 | 233.81 | 110 / 20 |
| Mass ranking | 6.63 / 21.46 | 69.40% | 17.24 / 0.00 | 60.3% | 2134.5 | 246.88 | 110 / 20 |
| BLASST-CTI | 7.10 / 22.27 | 68.43% | 17.11 / 0.00 | 62.0% | 2135.7 | 238.32 | 110 / 20 |
| Gaussian32 V2-CTI | 6.84 / 22.14 | 69.38% | 17.16 / 17.16 | 61.7% | 2161.9 | 242.91 | 110 / 20 |
| Cumulative D128 | 6.76 / 21.91 | 69.45% | 17.19 / 17.19 | 61.3% | 2185.3 | 247.90 | 110 / 20 |

Discovery PV pairs are evaluated at D32 for Gaussian32 V2-CTI and D128 for the cumulative bound. The FA4 consumer runs at D128 for each retained tile. S runs from native generate entry to token decode and includes prefill, commit and native denoising. S / N is an amortized generation cost.

| Method | Dense prefill + commit (ms) | Discovery + selection (ms) | Support packing (ms) | Denoise consumer (ms) |
|---|---:|---:|---:|---:|
| Dense Flash SDPA | 21.5 | 0.0 | 0.0 | 13.1 |
| Dense FA4 | 21.5 | 0.0 | 0.0 | 47.8 |
| All-kept sparse FA4 | 21.6 | 0.0 | 13.1 | 51.3 |
| Mass ranking | 21.6 | 31.5 | 11.1 | 31.3 |
| BLASST-CTI | 21.5 | 15.7 | 12.6 | 34.7 |
| Gaussian32 V2-CTI | 21.4 | 35.2 | 12.5 | 34.1 |
| Cumulative D128 | 21.6 | 52.7 | 11.0 | 33.4 |

Audit CUDA event spans per request cover attention and selector dispatch. These measurements include stream gaps and are collected separately from clean timing.

## Official task scores

| Task | Dense Flash SDPA | Dense FA4 | All-kept sparse FA4 | Mass ranking | BLASST-CTI | Gaussian32 V2-CTI | Cumulative D128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cwe | 22.00 | 18.00 | 27.00 | 32.00 | 24.00 | 24.00 | 29.00 |
| fwe | 86.67 | 86.67 | 86.67 | 83.33 | 86.67 | 86.67 | 83.33 |
| niah_multikey_1 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multikey_2 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multikey_3 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multiquery | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multivalue | 97.50 | 95.00 | 97.50 | 97.50 | 97.50 | 97.50 | 97.50 |
| niah_single_1 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_single_2 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_single_3 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| qa_1 | 70.00 | 70.00 | 70.00 | 80.00 | 70.00 | 70.00 | 70.00 |
| qa_2 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 |
| vt | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Calibrated operating points

| Method | Candidates | Threshold parameter | Calibration skipped | Final skipped | Final minus calibration, pp |
|---|---:|---:|---:|---:|---:|
| BLASST-CTI | 8 | 4 | 68.65% | 68.13% | -0.52 |
| Gaussian32 V2-CTI | 10 | 0.005114229 | 69.38% | 69.09% | -0.29 |
| Cumulative D128 | 7 | 0.03475479 | 69.09% | 69.15% | +0.06 |

Calibration uses only physical counts from 26 disjoint prompts after Stage A freezes the measured mass reference. BLASST’s parameter is its log offset before subtraction of log KV length.

## Development kernel checks

| Method | Mean reference discovery span (µs) | Mean optimized discovery span (µs) |
|---|---:|---:|
| BLASST-CTI | 644.4 | 388.8 |
| Gaussian32 V2-CTI | 6699.8 | 1754.6 |
| Cumulative D128 | 10555.0 | 2382.9 |

Development CUDA event spans use the 13 separate development prompts. Each span covers discovery and selection at a refresh. Measured spans are diagnostic and exclude support packing and attention consumption. The main report retains these components and full attention-route spans separately from request timing.

[Frozen protocol](../../protocol.json) · [Per-task, timing and work tables](../../final_review/summary.json) · [Independent verification](../../postprocessing/attempt001/verification.json) · [Completion](../../final_complete.json)
