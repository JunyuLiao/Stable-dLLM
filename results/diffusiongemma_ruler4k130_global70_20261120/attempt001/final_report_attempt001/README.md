# DiffusionGemma RULER4K130 • GLOBAL-only value selection with four-call reuse

Gaussian32 V2-CTI scored **88.64**, and cumulative D512 scored **88.21**. Exact mass ranking scored **89.67**, BLASST-CTI scored **88.90**, and corrected FULL scored **90.00**. The paired comparisons below quantify the score differences and latency trade-offs.

All 910 primary requests and 910 clean replays passed independent verification. Source commit `3374d8a2`, one H100 with private MPS, seed 42. Each arm used the same 130 previously examined prompts, 10 per official task, with their original output limits. The five GLOBAL layers used Q128×KV64 support. LOCAL layers, prefill and commits stayed dense. Refresh occurred on calls 1, 5, 9, … per canvas, with sparse consumption on refresh and reuse.

## Accuracy, work and clean request time

| Method | Official score / 100 | GLOBAL skipped | All attention tiles skipped | Mean calls/request | Calls/canvas | Mean output tokens | Mean W (ms) | p90 W (ms) | W / FULL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Corrected native FULL | 90.00 | 0.00% | 0.00% | 5.05 | 2.53 | 41.7 | 217.52 | 259.76 | 1.000× |
| Native PIECEWISE | 90.00 | 0.00% | 0.00% | 5.05 | 2.53 | 41.7 | 244.83 | 295.47 | 1.126× |
| All-kept paged FA4 | 88.97 | 0.00% | 0.00% | 5.18 | 2.59 | 41.8 | 259.39 | 333.56 | 1.192× |
| Exact mass ranking | 89.67 | 69.55% | 9.18% | 5.50 | 2.75 | 42.0 | 263.70 | 320.81 | 1.212× |
| BLASST-CTI | 88.90 | 69.29% | 9.18% | 5.53 | 2.77 | 42.1 | 263.24 | 323.23 | 1.210× |
| Gaussian32 V2-CTI | 88.64 | 68.83% | 8.85% | 5.27 | 2.63 | 42.2 | 262.93 | 316.07 | 1.209× |
| Cumulative D512 | 88.21 | 69.66% | 8.97% | 5.28 | 2.64 | 42.2 | 280.71 | 352.08 | 1.291× |

W is warmed, synchronized request wall time. Tile counts pool all requests and calls. The overall denominator includes prefill, commit and denoising opportunities in both attention scopes. Sparsity counts the consumer only. Discovery costs are listed separately below. Calls/canvas pools over started canvases.

## Paired value-aware comparisons

| Method | Baseline | Score Δ in points [95% CI] | Mean W ratio [95% CI] | Mean absolute per-request GLOBAL sparsity gap (pp) |
|---|---|---:|---:|---:|
| Gaussian32 V2-CTI | Exact mass ranking | -1.026 [-2.821, 0.077] | 0.997 [0.962, 1.032] | 6.04 |
| Gaussian32 V2-CTI | BLASST-CTI | -0.256 [-0.769, 0.000] | 0.999 [0.972, 1.026] | 2.90 |
| Gaussian32 V2-CTI | Corrected native FULL | -1.359 [-3.154, -0.154] | 1.209 [1.183, 1.236] | 68.96 |
| Cumulative D512 | Exact mass ranking | -1.462 [-3.769, 0.154] | 1.065 [1.022, 1.107] | 3.35 |
| Cumulative D512 | BLASST-CTI | -0.692 [-2.308, 0.154] | 1.066 [1.034, 1.099] | 2.28 |
| Cumulative D512 | Corrected native FULL | -1.795 [-4.103, 0.000] | 1.291 [1.260, 1.322] | 69.55 |

The paired 95% intervals use 10,000 prompt bootstrap draws stratified by RULER task. Bootstrap scores use unrounded item credit. The official macro rounds within each task. These are single-seed development estimates.

## Calibration and native trajectory

The complete mass reference skipped **69.54828%** of eligible GLOBAL consumer tiles. Each threshold used physical tile counts on the same 26 disjoint calibration prompts.

| Method | Selected parameter | Candidates | Calibration sparsity | Full-panel sparsity | In 65–70% band |
|---|---:|---:|---:|---:|---|
| BLASST-CTI | 7.8125 | 8 | 69.162% | 69.288% | yes |
| Gaussian32 V2-CTI | 0.0469279 | 9 | 69.856% | 68.833% | yes |
| Cumulative D512 | 0.3694528 | 4 | 69.603% | 69.657% | yes |

| Method | Denoise calls | Started / committed canvases | Canvases reaching 48 calls | Output cap requests | Mean prefill span (ms) | Mean denoise span S (ms) | Mean commit span (ms) | Amortized S/N (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Corrected native FULL | 657 | 260 / 130 | 0 | 12 | 98.50 | 94.97 | 20.48 | 18.79 |
| Native PIECEWISE | 657 | 260 / 130 | 0 | 12 | 97.82 | 119.30 | 25.24 | 23.61 |
| All-kept paged FA4 | 674 | 260 / 130 | 0 | 12 | 98.09 | 132.10 | 25.35 | 25.48 |
| Exact mass ranking | 715 | 260 / 130 | 0 | 12 | 97.85 | 137.05 | 25.32 | 24.92 |
| BLASST-CTI | 719 | 260 / 130 | 0 | 12 | 97.78 | 138.16 | 25.27 | 24.98 |
| Gaussian32 V2-CTI | 685 | 260 / 130 | 0 | 12 | 97.57 | 135.84 | 25.30 | 25.78 |
| Cumulative D512 | 686 | 260 / 130 | 0 | 12 | 97.83 | 154.72 | 25.39 | 29.32 |

Phase spans are instrumented CUDA elapsed spans through the native sampler, including scheduling gaps.

| Method | Prompts with same calls-per-canvas histogram as FULL | Mean clean W / FULL within these prompts |
|---|---:|---:|
| All-kept paged FA4 | 62 | 1.167× |
| BLASST-CTI | 43 | 1.147× |
| Cumulative D512 | 46 | 1.254× |
| Native PIECEWISE | 130 | 1.126× |
| Exact mass ranking | 51 | 1.154× |
| Gaussian32 V2-CTI | 53 | 1.174× |

The same-call subset is selected by the realized trajectories and supplies a descriptive latency comparison.

## Consumer work and refresh costs

| Method | GLOBAL eligible / consumed | LOCAL denoise eligible | Refresh / held GLOBAL layer calls | Discovery QK pairs | Projected / D512 discovery PV pairs | Mean refresh / held module (μs) |
|---|---:|---:|---:|---:|---:|---:|
| Corrected native FULL | 6,622,080 / 6,622,080 | 10,496,800 | 0 / 0 | 0 | 0 / 0 | — / — |
| Native PIECEWISE | 6,622,080 / 6,622,080 | 10,496,800 | 0 / 0 | 0 | 0 / 0 | — / — |
| All-kept paged FA4 | 6,790,880 / 6,790,880 | 10,773,600 | 1,525 / 1,845 | 0 | 0 / 0 | 527.2 / 462.2 |
| Exact mass ranking | 7,186,720 / 2,188,480 | 11,428,000 | 1,575 / 2,000 | 26,150,133,760 | 0 / 0 | 616.5 / 167.3 |
| BLASST-CTI | 7,227,520 / 2,219,727 | 11,491,200 | 1,605 / 1,990 | 26,611,200,000 | 0 / 0 | 563.4 / 260.9 |
| Gaussian32 V2-CTI | 6,907,200 / 2,152,773 | 10,945,600 | 1,540 / 1,885 | 25,607,864,320 | 25,607,864,320 / 0 | 943.0 / 243.4 |
| Cumulative D512 | 6,919,360 / 2,099,535 | 10,964,800 | 1,540 / 1,890 | 76,904,202,240 | 0 / 51,269,468,160 | 2506.8 / 219.2 |

Native PIECEWISE GLOBAL module events averaged 138.4 μs. On one development request, the five GLOBAL denoising layers represented 1.51–1.74% of clean corrected-FULL wall time as measured by the sum of FA4 kernel durations, bounded over the commit position. That estimate holds the trajectory fixed and excludes dispatch and discovery. Prepared page lists are reused on held calls. The selected pages alias native KV storage. V2 updates the cached projections only for the changed portion of the prefix/current canvas.

### Supplemental copy-reduced held consumer

- 4,209 keys, 16-token pages. The existing consumer took 247.2 μs and the copy-reduced variant took 218.6 μs with bitwise-identical outputs on the synthetic state. Static-buffer graph replay took 157.9 μs and matched after changing Q/K/V.
- 4,209 keys, 32-token pages. The existing consumer took 241.1 μs and the copy-reduced variant took 214.4 μs with bitwise-identical outputs on the synthetic state. Static-buffer graph replay took 152.8 μs and matched after changing Q/K/V.
- 4,465 keys, 32-token pages. The existing consumer took 241.7 μs and the copy-reduced variant took 213.1 μs with bitwise-identical outputs on the synthetic state. Static-buffer graph replay took 160.9 μs and matched after changing Q/K/V.

These are synthetic matched-state measurements. The seven-arm panel uses the frozen paged consumer.
The bounded D512 selector took 2049.5 μs with 64-tile chunks and 2032.5 μs with 32-tile chunks and 32/32 query rows per full-output and cost kernel block. The support matched on this synthetic state.

On 13 native development prompts at the frozen V2 threshold, buffer reuse changed mean per-request median latency from 245.85 to 245.89 ms across four interleaved repeats per path. Support, outputs and trajectories matched exactly. The seven-arm timing table uses the shared consumer qualified before generation.

## Official per-task scores

| Task | Corrected native FULL | Native PIECEWISE | All-kept paged FA4 | Exact mass ranking | BLASST-CTI | Gaussian32 V2-CTI | Cumulative D512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cwe | 100.00 | 100.00 | 100.00 | 99.00 | 99.00 | 99.00 | 100.00 |
| fwe | 100.00 | 100.00 | 96.67 | 96.67 | 96.67 | 93.33 | 96.67 |
| niah_multikey_1 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multikey_2 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multikey_3 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multiquery | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_multivalue | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_single_1 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_single_2 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| niah_single_3 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| qa_1 | 90.00 | 90.00 | 90.00 | 90.00 | 90.00 | 90.00 | 80.00 |
| qa_2 | 80.00 | 80.00 | 70.00 | 80.00 | 70.00 | 70.00 | 70.00 |
| vt | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

9/13 task means were identical across all seven arms. Most tasks reached the score ceiling, and variable tracking scored zero across arms. The 30-token variable-tracking budget is part of the official workload.

The archived development and failed smoke attempts are retained. The first smoke expected one started canvas per short request. The native runtime starts a second canvas after the first commit on this workload, so validation now counts executed calls from the per-canvas histogram. The task caps and sampler were preserved.

FULL and PIECEWISE matched all 130 output hashes. All-kept paged FA4 matched FULL on 77/130 outputs.

[Frozen protocol](../protocol.json) · [Independent review](../independent_review/attempt001/table.md) · [Full paired intervals and allocation](../independent_review/attempt001/analysis.json) · [Verification and work accounting](verification.json) · [Resource release](resource_release.json)
