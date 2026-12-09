# Gate 1.5B JDTC validation

**NO-GO for unseen Gate 2 confirmation.** Both JDTC variants passed the cross-model operator speed gate. The validation closed with incomplete exposed development coverage. All Gate 2 reserves remained sealed.

## Step 1 · Complete four-call operator

Component and cycle medians are in microseconds. Commit metadata is amortized per cycle. Held FA4 requests natural-log LSE for the three tail arms. The static ablation uses exact discovery on the same support as jdtc_exact. Totals come from complete cycle replays. The comparison denominator is the faster of native dense FA4 and Exact Mass @ 2B in each paired bootstrap draw. Both candidates passed the one-sided upper bound at all three geometries. Timed captures and compiles were zero.

| Geometry | Arm | Commit | Discovery | Rank/pack/tail | Held FA4 | Held merge | Full cycle | Ratio | 95% CI | Upper 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLaDA 128K | dense_fa4 | 0.0 | 0.0 | 0.0 | 1317.8 | 0.0 | 5302.8 | 5.273 | [5.207, 5.306] | 5.305 |
| LLaDA 128K | exact_mass_b | 0.0 | 175.6 | 125.2 | 85.4 | 0.0 | 668.5 | 0.665 | [0.654, 0.669] | 0.668 |
| LLaDA 128K | exact_mass_2b | 0.0 | 176.9 | 141.1 | 165.4 | 0.0 | 1005.6 | 1.000 | [1.000, 1.000] | 1.000 |
| LLaDA 128K | jdtc_exact | 2.0 | 175.8 | 148.7 | 86.5 | 4.5 | 701.9 | 0.698 | [0.691, 0.707] | 0.705 |
| LLaDA 128K | jdtc_env | 2.5 | 17.1 | 86.5 | 86.6 | 4.5 | 477.7 | 0.475 | [0.471, 0.479] | 0.478 |
| LLaDA 128K | static_tail_bos0 | 2.0 | 176.0 | 143.8 | 86.3 | 4.0 | 707.1 | 0.703 | [0.693, 0.707] | 0.707 |
| DG 46K | dense_fa4 | 0.0 | 0.0 | 0.0 | 1239.1 | 0.0 | 4953.1 | 1.139 | [1.138, 1.139] | 1.139 |
| DG 46K | exact_mass_b | 0.0 | 2328.2 | 107.1 | 276.7 | 0.0 | 3532.8 | 0.812 | [0.812, 0.813] | 0.813 |
| DG 46K | exact_mass_2b | 0.0 | 2329.7 | 107.3 | 477.0 | 0.0 | 4349.3 | 1.000 | [1.000, 1.000] | 1.000 |
| DG 46K | jdtc_exact | 4.2 | 2329.6 | 170.7 | 278.5 | 9.5 | 3656.5 | 0.841 | [0.840, 0.841] | 0.841 |
| DG 46K | jdtc_env | 5.2 | 46.3 | 75.4 | 273.5 | 10.0 | 1259.8 | 0.290 | [0.290, 0.290] | 0.290 |
| DG 46K | static_tail_bos0 | 4.4 | 2329.6 | 163.6 | 278.1 | 7.9 | 3633.2 | 0.835 | [0.835, 0.836] | 0.836 |
| DG 128K | dense_fa4 | 0.0 | 0.0 | 0.0 | 3465.4 | 0.0 | 13906.8 | 1.429 | [1.428, 1.431] | 1.430 |
| DG 128K | exact_mass_b | 0.0 | 6609.5 | 196.5 | 410.3 | 0.0 | 8424.4 | 0.866 | [0.865, 0.866] | 0.866 |
| DG 128K | exact_mass_2b | 0.0 | 6609.5 | 216.0 | 735.3 | 0.0 | 9729.8 | 1.000 | [1.000, 1.000] | 1.000 |
| DG 128K | jdtc_exact | 4.4 | 6610.3 | 285.2 | 412.5 | 9.7 | 8580.7 | 0.882 | [0.881, 0.882] | 0.882 |
| DG 128K | jdtc_env | 5.4 | 89.6 | 124.7 | 398.1 | 9.3 | 1841.3 | 0.189 | [0.189, 0.189] | 0.189 |
| DG 128K | static_tail_bos0 | 4.4 | 6609.4 | 270.5 | 411.8 | 7.9 | 8556.9 | 0.879 | [0.879, 0.880] | 0.880 |

## Step 2 · Exposed native trajectories

RULER scores give each of 13 tasks equal weight. GraphWalks uses official independently decoded F1, and HumanEval uses sandboxed pass@1. GLOBAL skip uses consumed native support per denoising call. The CSV also gives dense LOCAL work and the W sum. Early EOS counts compare early stops with fewer canvases and lower score against the corresponding dense or all-kept reference. Clean S uses the native generation span on LLaDA and first denoising prepare through generation return on DG. The archived DG CUDA denoising spans are instrumented and have a separate column. Blank archive fields indicate timing or metrics absent from the corresponding archived clean receipt. All five GraphWalks archive arms passed one live output, count, and support-hash replay. LLaDA smokes used Exact Mass @ B at each operating point reached. The other LLaDA archive arms use the archived protocol, scorer and completion receipts.

| Panel | Arm | Evidence | Items | Score % | GLOBAL skip % | ΣN | ΣC | ΣN/ΣC | ΣT | Early EOS | Parse fails | ΣS (s) | S/N (ms) | Mean W (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| graphwalks45k/b64 | jdtc_exact | live | 15 | 45.43 | 92.48 | 13176 | 1401 | 9.40 | 353664 | 0 | 6 | 435.59 | 33.1 | 30.677 |
| graphwalks45k/b64 | jdtc_env | live | 15 | 22.86 | 92.17 | 19133 | 602 | 31.78 | 148534 | 2 | 6 | 452.19 | 23.6 | 31.767 |
| graphwalks45k/b64 | static_tail_bos0_exact | live | 15 | 42.63 | 92.22 | 12431 | 1250 | 9.94 | 314792 | 1 | 7 | 395.76 | 31.8 | 28.016 |
| graphwalks45k/b64 | dense_full | archived | 15 | 53.05 | 0.00 | 17112 | 1146 | 14.93 | 288350 | 0 | 6 | — | — | 31.632 |
| graphwalks45k/b64 | allkept_fa4 | archived | 15 | 53.05 | 0.00 | 17112 | 1146 | 14.93 | 288350 | 0 | 6 | — | — | 46.554 |
| graphwalks45k/b64 | exact_mass_b | archived | 15 | 13.13 | 92.73 | 18623 | 1700 | 10.95 | 430391 | 2 | 9 | — | — | 40.219 |
| graphwalks45k/b64 | exact_mass_2b | archived | 15 | 48.12 | 84.88 | 10761 | 1075 | 10.01 | 270173 | 1 | 3 | — | — | 25.548 |
| graphwalks45k/b64 | bvsa_fulld | archived | 15 | 35.21 | 92.61 | 22009 | 1330 | 16.55 | 335208 | 2 | 6 | — | — | 53.119 |
| ruler4k/s97 | jdtc_exact | live | 130 | 52.63 | 96.63 | 1846 | 310 | 5.95 | 5464 | 9 | — | 355.98 | 192.8 | 2.747 |
| ruler4k/s97 | jdtc_env | live | 130 | 13.92 | 96.63 | 2343 | 281 | 8.34 | 4364 | 29 | — | 405.99 | 173.3 | 3.132 |
| ruler4k/s97 | static_tail_bos0_exact | live | 130 | 51.76 | 96.64 | 1941 | 315 | 6.16 | 5531 | 9 | — | 372.18 | 191.7 | 2.871 |
| ruler4k/s97 | exact_mass_b | archived | 130 | 44.64 | 96.61 | 1786 | 300 | 5.95 | 5162 | 15 | — | 351.32 | 196.7 | 2.712 |
| ruler4k/s97 | exact_mass_2b | archived | 130 | 72.47 | 94.94 | 1294 | 319 | 4.06 | 5695 | 1 | — | 295.88 | 228.7 | 2.285 |
| ruler4k/s97 | bvsa_fulld | archived | 130 | 60.79 | 96.61 | 1637 | 302 | 5.42 | 5095 | 12 | — | 326.29 | 199.3 | 2.518 |
| ruler4k/s97 | allkept_fa4 | archived | 130 | 81.63 | 0.00 | 1188 | 317 | 3.75 | 5794 | 0 | — | 277.76 | 233.8 | 2.145 |
| ruler4k/s95 | jdtc_exact | live | 130 | 70.19 | 95.00 | 1297 | 316 | 4.10 | 5651 | 2 | — | 303.31 | 233.9 | 2.342 |
| ruler4k/s95 | exact_mass_b | archived | 130 | 70.94 | 94.96 | 1301 | 319 | 4.08 | 5687 | 1 | — | 287.90 | 221.3 | 2.224 |
| ruler4k/s95 | exact_mass_2b | archived | 130 | 80.28 | 91.69 | 1160 | 317 | 3.66 | 5708 | 1 | — | 273.40 | 235.7 | 2.112 |
| ruler4k/s95 | bvsa_fulld | archived | 130 | 79.96 | 94.96 | 1203 | 319 | 3.77 | 5780 | 0 | — | 280.39 | 233.1 | 2.165 |
| ruler4k/s95 | allkept_fa4 | archived | 130 | 81.63 | 0.00 | 1188 | 317 | 3.75 | 5794 | 0 | — | 277.76 | 233.8 | 2.145 |
| humaneval/s50 | jdtc_exact | pending | — | — | — | — | — | — | — | — | — | — | — | — |
| ruler32k/s95 | jdtc_exact | pending | — | — | — | — | — | — | — | — | — | — | — | — |
| ruler32k/s97 | jdtc_exact | pending | — | — | — | — | — | — | — | — | — | — | — | — |
| ruler32k/s97 | jdtc_env | conditional_skip | — | — | — | — | — | — | — | — | — | — | — | — |
| dg_humaneval/s50 | winning_jdtc | conditional_skip | — | — | — | — | — | — | — | — | — | — | — | — |

Incomplete cells at closeout were humaneval/s50/jdtc_exact (143 of 164 timed rows), ruler32k/s95/jdtc_exact (0 of 26 timed rows), ruler32k/s97/jdtc_exact (0 of 26 timed rows). The worker supervisor paused as the reservation approached the 3.5 GPU-hour hard cap.

- graphwalks45k/b64 jdtc_exact versus Exact Mass @ 2B. -2.69 pp, 95% CI [-29.24, 24.76]. Clean wall ratio 95% ci [1.068, 1.402].
- graphwalks45k/b64 jdtc_env versus Exact Mass @ 2B. -25.26 pp, 95% CI [-51.44, 1.79]. Clean wall ratio 95% ci [0.634, 2.163].
- ruler4k/s97 jdtc_exact versus Exact Mass @ 2B. -19.85 pp, 95% CI [-26.40, -13.38]. Clean wall ratio 95% ci [1.135, 1.272].
- ruler4k/s97 jdtc_env versus Exact Mass @ 2B. -58.55 pp, 95% CI [-63.50, -53.49]. Clean wall ratio 95% ci [1.297, 1.450].
- ruler4k/s95 jdtc_exact versus Exact Mass @ 2B. -10.09 pp, 95% CI [-14.85, -5.63]. Clean wall ratio 95% ci [1.068, 1.149].

## Paired comparisons

Each interval uses 10,000 paired draws within task on RULER and within bin and problem type on GraphWalks. HumanEval resamples item pairs. See paired_comparisons.json for the N, C, N/C, T and timing intervals.

| Panel | Arm | Control | Δ score (pp) | 95% CI (pp) | W ratio 95% CI |
| --- | --- | --- | --- | --- | --- |
| graphwalks45k/b64 | jdtc_exact | dense_full | -7.62 | [-35.24, 20.00] | [0.634, 1.656] |
| graphwalks45k/b64 | jdtc_exact | allkept_fa4 | -7.62 | [-35.24, 20.00] | [0.421, 1.173] |
| graphwalks45k/b64 | jdtc_exact | exact_mass_b | 32.30 | [0.03, 59.89] | [0.557, 1.012] |
| graphwalks45k/b64 | jdtc_exact | exact_mass_2b | -2.69 | [-29.24, 24.76] | [1.068, 1.402] |
| graphwalks45k/b64 | jdtc_exact | static_tail_bos0_exact | 2.80 | [-20.18, 26.74] | [0.892, 1.320] |
| graphwalks45k/b64 | jdtc_env | dense_full | -30.19 | [-59.20, 0.00] | [0.432, 2.278] |
| graphwalks45k/b64 | jdtc_env | allkept_fa4 | -30.19 | [-59.20, 0.00] | [0.288, 1.605] |
| graphwalks45k/b64 | jdtc_env | exact_mass_b | 9.73 | [-12.93, 33.33] | [0.362, 1.517] |
| graphwalks45k/b64 | jdtc_env | exact_mass_2b | -25.26 | [-51.44, 1.79] | [0.634, 2.163] |
| graphwalks45k/b64 | jdtc_env | static_tail_bos0_exact | -19.77 | [-45.73, 6.42] | [0.598, 1.890] |
| ruler4k/s97 | jdtc_exact | exact_mass_b | 7.99 | [1.46, 14.64] | [0.942, 1.087] |
| ruler4k/s97 | jdtc_exact | exact_mass_2b | -19.85 | [-26.40, -13.38] | [1.135, 1.272] |
| ruler4k/s97 | jdtc_exact | allkept_fa4 | -29.00 | [-35.12, -23.09] | [1.214, 1.352] |
| ruler4k/s97 | jdtc_exact | static_tail_bos0_exact | 0.87 | [-2.47, 4.35] | [0.908, 1.004] |
| ruler4k/s97 | jdtc_env | exact_mass_b | -30.72 | [-37.23, -24.10] | [1.075, 1.246] |
| ruler4k/s97 | jdtc_env | exact_mass_2b | -58.55 | [-63.50, -53.49] | [1.297, 1.450] |
| ruler4k/s97 | jdtc_env | allkept_fa4 | -67.71 | [-72.21, -63.14] | [1.387, 1.540] |
| ruler4k/s97 | jdtc_env | static_tail_bos0_exact | -37.83 | [-44.20, -31.14] | [1.021, 1.168] |
| ruler4k/s95 | jdtc_exact | exact_mass_b | -0.74 | [-5.58, 4.00] | [1.016, 1.089] |
| ruler4k/s95 | jdtc_exact | exact_mass_2b | -10.09 | [-14.85, -5.63] | [1.068, 1.149] |
| ruler4k/s95 | jdtc_exact | allkept_fa4 | -11.44 | [-16.60, -6.49] | [1.059, 1.126] |

The RULER4K envelope deficit closed the optional RULER32K envelope arm. The GW-45K point Pareto rule did not qualify a DiffusionGemma HumanEval bonus arm.

## Provenance and release

The implementation inherits Yuhan’s V31 cross-step reuse and FA4 port, uses the Quest axis-aligned envelope for summary discovery, and tests FlashBlock-style static normalizer reuse in the drift ablation. JDTC refers to this study’s Jensen-damped summary and drift correction with exact BOS separation.

The single H100 reservation lasted 3.410 GPU-hours. Fresh host checks showed Default mode, 0 MiB used, zero compute clients and zero corrected or uncorrected ECC errors.
