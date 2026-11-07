# Follow-up evaluation: complete results

18variant panels/3261requests plus180fresh TraDo AIME dense controls. Previously examined exploratory cohorts.

| Model | Benchmark | Method | Official accuracy | Full credit | N | C | T | N/request | C/request | N/C | T/request | Sparsity | EOS / output cap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llada22 | aime26 | Native dense | 40.00% | 36/90 | 138512 | 19813 | 631678 | 1539.02 | 220.14 | 6.991 | 7018.6 | 0.000% | 85 / 5 |
| llada22 | aime26 | All-kept FA4 | 32.22% | 29/90 | 154593 | 20767 | 662063 | 1717.70 | 230.74 | 7.444 | 7356.3 | 0.000% | 86 / 4 |
| llada22 | aime26 | V31 | 23.33% | 21/90 | 119064 | 13271 | 422252 | 1322.93 | 147.46 | 8.972 | 4691.7 | 50.000% | 90 / 0 |
| llada22 | aime26 | V3a | 27.78% | 25/90 | 125912 | 14869 | 473315 | 1399.02 | 165.21 | 8.468 | 5259.1 | 49.997% | 90 / 0 |
| llada22 | aime26 | V2-CTI | 30.00% | 27/90 | 130126 | 16858 | 536775 | 1445.84 | 187.31 | 7.719 | 5964.2 | 51.946% | 87 / 3 |
| llada22 | aime26 | blasst | 0.00% | 0/90 | 1232 | 216 | 2907 | 13.69 | 2.40 | 5.704 | 32.3 | 41.123% | 90 / 0 |
| llada22 | aime26 | blasst_cti | 36.67% | 33/90 | 125063 | 13880 | 441573 | 1389.59 | 154.22 | 9.010 | 4906.4 | 51.015% | 90 / 0 |
| llada22 | aime26 | cgate_v2_cti | 24.44% | 22/90 | 128356 | 14832 | 472209 | 1426.18 | 164.80 | 8.654 | 5246.8 | 44.931% | 90 / 0 |
| llada22 | humaneval | Native dense | 85.98% | 141/164 | 4717 | 1405 | 39862 | 28.76 | 8.57 | 3.357 | 243.1 | 0.000% | 164 / 0 |
| llada22 | humaneval | All-kept FA4 | 84.15% | 138/164 | 5153 | 1439 | 40870 | 31.42 | 8.77 | 3.581 | 249.2 | 0.000% | 163 / 1 |
| llada22 | humaneval | V31 | 50.61% | 83/164 | 6029 | 1285 | 35900 | 36.76 | 7.84 | 4.692 | 218.9 | 49.978% | 164 / 0 |
| llada22 | humaneval | V3a | 62.80% | 103/164 | 6941 | 1422 | 40227 | 42.32 | 8.67 | 4.881 | 245.3 | 49.990% | 163 / 1 |
| llada22 | humaneval | V2-CTI | 72.56% | 119/164 | 4278 | 1275 | 35966 | 26.09 | 7.77 | 3.355 | 219.3 | 55.666% | 164 / 0 |
| llada22 | humaneval | blasst | 1.22% | 2/164 | 1516 | 406 | 5334 | 9.24 | 2.48 | 3.734 | 32.5 | 46.286% | 164 / 0 |
| llada22 | humaneval | blasst_cti | 78.05% | 128/164 | 4664 | 1355 | 38288 | 28.44 | 8.26 | 3.442 | 233.5 | 50.098% | 164 / 0 |
| llada22 | humaneval | cgate_v2_cti | 75.00% | 123/164 | 4513 | 1311 | 36926 | 27.52 | 7.99 | 3.442 | 225.2 | 59.207% | 164 / 0 |
| llada22 | ruler128k | Native dense | 85.44% | 97/130 | 1015 | 237 | 3663 | 7.81 | 1.82 | 4.283 | 28.2 | 0.000% | 130 / 0 |
| llada22 | ruler128k | All-kept FA4 | 84.82% | 97/130 | 1044 | 237 | 3664 | 8.03 | 1.82 | 4.405 | 28.2 | 0.000% | 130 / 0 |
| llada22 | ruler128k | V31 | 86.01% | 100/130 | 1017 | 237 | 3689 | 7.82 | 1.82 | 4.291 | 28.4 | 49.997% | 130 / 0 |
| llada22 | ruler128k | V3a | 85.03% | 98/130 | 1040 | 237 | 3662 | 8.00 | 1.82 | 4.388 | 28.2 | 49.996% | 130 / 0 |
| llada22 | ruler128k | V2-CTI | 85.21% | 99/130 | 1041 | 236 | 3640 | 8.01 | 1.82 | 4.411 | 28.0 | 49.631% | 130 / 0 |
| llada22 | ruler128k | blasst | 84.01% | 98/130 | 1049 | 236 | 3677 | 8.07 | 1.82 | 4.445 | 28.3 | 48.198% | 130 / 0 |
| llada22 | ruler128k | blasst_cti | 85.06% | 99/130 | 1021 | 237 | 3668 | 7.85 | 1.82 | 4.308 | 28.2 | 49.436% | 130 / 0 |
| llada22 | ruler128k | cgate_v2_cti | 86.55% | 101/130 | 993 | 235 | 3680 | 7.64 | 1.81 | 4.226 | 28.3 | 47.975% | 130 / 0 |
| llada22 | longbench_v2 | Native dense | 31.65% | 125/395 | 8251 | 1012 | 18690 | 20.89 | 2.56 | 8.153 | 47.3 | 0.000% | 288 / 107 |
| llada22 | longbench_v2 | All-kept FA4 | 32.91% | 130/395 | 8424 | 1030 | 19253 | 21.33 | 2.61 | 8.179 | 48.7 | 0.000% | 285 / 110 |
| llada22 | longbench_v2 | V31 K512 | 36.71% | 145/395 | 3253 | 722 | 9026 | 8.24 | 1.83 | 4.506 | 22.9 | 99.443% | 360 / 35 |
| llada22 | longbench_v2 | V3a K512 | 34.94% | 138/395 | 3444 | 724 | 9119 | 8.72 | 1.83 | 4.757 | 23.1 | 99.441% | 358 / 37 |
| llada22 | longbench_v2 | V2-CTI | 33.92% | 134/395 | 4053 | 761 | 10633 | 10.26 | 1.93 | 5.326 | 26.9 | 98.504% | 346 / 49 |
| llada22 | longbench_v2 | blasst | 31.90% | 126/395 | 3722 | 715 | 9240 | 9.42 | 1.81 | 5.206 | 23.4 | 98.156% | 361 / 34 |
| llada22 | longbench_v2 | blasst_cti | 35.44% | 140/395 | 3568 | 718 | 9202 | 9.03 | 1.82 | 4.969 | 23.3 | 98.460% | 357 / 38 |
| llada22 | longbench_v2 | cgate_v2_cti | 34.94% | 138/395 | 4321 | 773 | 11057 | 10.94 | 1.96 | 5.590 | 28.0 | 98.325% | 343 / 52 |
| trado | aime26 | Native dense (fresh) | 10.00% | 9/90 | 46673 | 22649 | 90320 | 518.59 | 251.66 | 2.061 | 1003.6 | 0.000% | 89 / 1 |
| trado | aime26 | All-kept FA4 (fresh) | 6.67% | 6/90 | 47840 | 22842 | 91111 | 531.56 | 253.80 | 2.094 | 1012.3 | 0.000% | 90 / 0 |
| trado | aime26 | blasst_cti | 4.44% | 4/90 | 48430 | 23451 | 93528 | 538.11 | 260.57 | 2.065 | 1039.2 | 48.477% | 89 / 1 |
| trado | aime26 | cgate_v2_cti | 8.89% | 8/90 | 47948 | 23087 | 92101 | 532.76 | 256.52 | 2.077 | 1023.3 | 56.083% | 89 / 1 |
| trado | humaneval | Native dense | 79.27% | 130/164 | 9612 | 5225 | 20383 | 58.61 | 31.86 | 1.840 | 124.3 | 0.000% | 164 / 0 |
| trado | humaneval | All-kept FA4 | 78.05% | 128/164 | 9425 | 5076 | 19796 | 57.47 | 30.95 | 1.857 | 120.7 | 0.000% | 164 / 0 |
| trado | humaneval | V31 | 42.68% | 70/164 | 11616 | 5105 | 19934 | 70.83 | 31.13 | 2.275 | 121.5 | 49.547% | 163 / 1 |
| trado | humaneval | V3a | 47.56% | 78/164 | 11233 | 5600 | 21901 | 68.49 | 34.15 | 2.006 | 133.5 | 49.675% | 162 / 2 |
| trado | humaneval | V2-CTI | 74.39% | 122/164 | 9838 | 5137 | 20038 | 59.99 | 31.32 | 1.915 | 122.2 | 53.314% | 164 / 0 |
| trado | humaneval | blasst | 74.39% | 122/164 | 9568 | 4832 | 18829 | 58.34 | 29.46 | 1.980 | 114.8 | 51.956% | 164 / 0 |
| trado | humaneval | blasst_cti | 75.61% | 124/164 | 9832 | 5255 | 20504 | 59.95 | 32.04 | 1.871 | 125.0 | 49.181% | 164 / 0 |
| trado | humaneval | cgate_v2_cti | 76.83% | 126/164 | 9550 | 5059 | 19707 | 58.23 | 30.85 | 1.888 | 120.2 | 56.629% | 164 / 0 |
| trado | ruler32k | Native dense | 64.64% | 70/130 | 2836 | 1124 | 4083 | 21.82 | 8.65 | 2.523 | 31.4 | 0.000% | 128 / 2 |
| trado | ruler32k | All-kept FA4 | 64.85% | 71/130 | 2804 | 1122 | 4068 | 21.57 | 8.63 | 2.499 | 31.3 | 0.000% | 127 / 3 |
| trado | ruler32k | V31 | 63.49% | 68/130 | 2669 | 1076 | 3886 | 20.53 | 8.28 | 2.480 | 29.9 | 49.967% | 127 / 3 |
| trado | ruler32k | V3a | 64.96% | 71/130 | 2643 | 1079 | 3899 | 20.33 | 8.30 | 2.449 | 30.0 | 49.968% | 129 / 1 |
| trado | ruler32k | V2-CTI | 64.72% | 71/130 | 2767 | 1113 | 4030 | 21.28 | 8.56 | 2.486 | 31.0 | 49.452% | 126 / 4 |
| trado | ruler32k | blasst | 63.79% | 70/130 | 2652 | 1078 | 3889 | 20.40 | 8.29 | 2.460 | 29.9 | 48.031% | 127 / 3 |
| trado | ruler32k | blasst_cti | 62.64% | 67/130 | 2733 | 1099 | 3974 | 21.02 | 8.45 | 2.487 | 30.6 | 48.922% | 127 / 3 |
| trado | ruler32k | cgate_v2_cti | 64.18% | 70/130 | 2665 | 1076 | 3893 | 20.50 | 8.28 | 2.477 | 29.9 | 49.948% | 127 / 3 |
| trado | longbench_v2 | Native dense | 38.89% | 70/180 | 1906 | 840 | 2848 | 10.59 | 4.67 | 2.269 | 15.8 | 0.000% | 176 / 4 |
| trado | longbench_v2 | All-kept FA4 | 40.56% | 73/180 | 1936 | 828 | 2799 | 10.76 | 4.60 | 2.338 | 15.6 | 0.000% | 176 / 4 |
| trado | longbench_v2 | V31 K512 | 42.22% | 76/180 | 1861 | 792 | 2666 | 10.34 | 4.40 | 2.350 | 14.8 | 97.988% | 175 / 5 |
| trado | longbench_v2 | V3a K512 | 44.44% | 80/180 | 1841 | 795 | 2680 | 10.23 | 4.42 | 2.316 | 14.9 | 97.971% | 175 / 5 |
| trado | longbench_v2 | V2-CTI | 43.89% | 79/180 | 1873 | 790 | 2655 | 10.41 | 4.39 | 2.371 | 14.8 | 98.351% | 174 / 6 |
| trado | longbench_v2 | blasst | 44.44% | 80/180 | 2079 | 858 | 2907 | 11.55 | 4.77 | 2.423 | 16.1 | 97.881% | 173 / 7 |
| trado | longbench_v2 | blasst_cti | 46.11% | 83/180 | 1985 | 839 | 2850 | 11.03 | 4.66 | 2.366 | 15.8 | 97.994% | 175 / 5 |
| trado | longbench_v2 | cgate_v2_cti | 42.78% | 77/180 | 1884 | 797 | 2682 | 10.47 | 4.43 | 2.364 | 14.9 | 98.010% | 174 / 6 |

TraDo AIME uses the fresh controls above because old all-kept AIME could not be replayed. The old dense/all-kept/V31/V3a/V2-CTI/BLASST references remain in historical_trado_aime_references.json, separately labeled; no exact trajectory-matched or paired claim against those old AIME arms. Other baseline joins retain original prompt/seed/cap/model/scorer/runtime identities.

Complete per-cell calibration, thresholds, lambda ranges, discovery QK/projection work, GPU accounting, HumanEval parsing/syntax/substantive functions, native safety caps, and paired question-cluster intervals are in analysis001/summary.json, comparison.json and paired.json. AIME seeds cluster by problem. Target misses are retained and marked; they are not matched-sparsity claims.

Setup: AIME30x3seeds42/43/44;HumanEval164seed42;RULER130balanced10/task seed42 at128K LLaDA/32K TraDo;LongBench official395Short+Medium LLaDA/180Short TraDo seed42cap128,existing middle truncation. Original native sampler settings/output caps, all denoising layers,Q128/KV64,full-D128 FA4,dense prefill/commit,four-call reuse,no cross-canvas carry. See original frozen spec and approved TraDo AIME amendment.

BLASST-CTI seeds mandatory current tiles then scans oldest-to-newest; it is an order-dependent variant of original BLASST. C-gated V2-CTI preserves native first-call weight4 and fixed beta3,tau2.5,gamma.65, with exact native transfer/confidence observation and structural reset. No sampler,EOS or stopping alteration.

Source/scorer/shard/private-hash/CPU-CUDA/operator/replay/calibration/privacy/fairness and historical-integrity audits pass. GPU seconds are instrumented accounting, not clean latency. No speedup or noninferiority claim. Stopped DiffusionGemma and all failed attempts remain preserved.
