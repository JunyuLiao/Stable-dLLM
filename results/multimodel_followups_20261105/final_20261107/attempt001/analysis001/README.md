# BLASST, CTI and native C-gate follow-up

Previously examined exploratory cohorts. Official scores; all full-panel sparsity misses retained.

| Model | Benchmark | Method | Accuracy | Full credit | N | C | T | N/request | C/request | N/C | T/request | Sparsity | EOS / output cap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llada22 | aime26 | dense_native | 40.00% | 36/90 | 138512 | 19813 | 631678 | 1539.02 | 220.14 | 6.991 | 7018.6 | 0.000% | 85 / 5 |
| llada22 | aime26 | allkept_fa4 | 32.22% | 29/90 | 154593 | 20767 | 662063 | 1717.70 | 230.74 | 7.444 | 7356.3 | 0.000% | 86 / 4 |
| llada22 | aime26 | mass_topk_reuse_r4 | 23.33% | 21/90 | 119064 | 13271 | 422252 | 1322.93 | 147.46 | 8.972 | 4691.7 | 50.000% | 90 / 0 |
| llada22 | aime26 | value_v3a_singleton_reuse_r4 | 27.78% | 25/90 | 125912 | 14869 | 473315 | 1399.02 | 165.21 | 8.468 | 5259.1 | 49.997% | 90 / 0 |
| llada22 | aime26 | value_v2_current_tile_init_gaussian32_reuse_r4 | 30.00% | 27/90 | 130126 | 16858 | 536775 | 1445.84 | 187.31 | 7.719 | 5964.2 | 51.946% | 87 / 3 |
| llada22 | aime26 | blasst_aggressive_inverse_length_reuse_r4 | 0.00% | 0/90 | 1232 | 216 | 2907 | 13.69 | 2.40 | 5.704 | 32.3 | 41.123% | 90 / 0 |
| llada22 | aime26 | blasst_aggressive_current_tile_init_inverse_length_reuse_r4 | 36.67% | 33/90 | 125063 | 13880 | 441573 | 1389.59 | 154.22 | 9.010 | 4906.4 | 51.015% | 90 / 0 |
| llada22 | aime26 | value_v2_current_tile_init_cgate_gaussian32_reuse_r4 | 24.44% | 22/90 | 128356 | 14832 | 472209 | 1426.18 | 164.80 | 8.654 | 5246.8 | 44.931% | 90 / 0 |
| llada22 | humaneval | dense_native | 85.98% | 141/164 | 4717 | 1405 | 39862 | 28.76 | 8.57 | 3.357 | 243.1 | 0.000% | 164 / 0 |
| llada22 | humaneval | allkept_fa4 | 84.15% | 138/164 | 5153 | 1439 | 40870 | 31.42 | 8.77 | 3.581 | 249.2 | 0.000% | 163 / 1 |
| llada22 | humaneval | mass_topk_reuse_r4 | 50.61% | 83/164 | 6029 | 1285 | 35900 | 36.76 | 7.84 | 4.692 | 218.9 | 49.978% | 164 / 0 |
| llada22 | humaneval | value_v3a_singleton_reuse_r4 | 62.80% | 103/164 | 6941 | 1422 | 40227 | 42.32 | 8.67 | 4.881 | 245.3 | 49.990% | 163 / 1 |
| llada22 | humaneval | value_v2_current_tile_init_gaussian32_reuse_r4 | 72.56% | 119/164 | 4278 | 1275 | 35966 | 26.09 | 7.77 | 3.355 | 219.3 | 55.666% | 164 / 0 |
| llada22 | humaneval | blasst_aggressive_inverse_length_reuse_r4 | 1.22% | 2/164 | 1516 | 406 | 5334 | 9.24 | 2.48 | 3.734 | 32.5 | 46.286% | 164 / 0 |
| llada22 | humaneval | blasst_aggressive_current_tile_init_inverse_length_reuse_r4 | 78.05% | 128/164 | 4664 | 1355 | 38288 | 28.44 | 8.26 | 3.442 | 233.5 | 50.098% | 164 / 0 |
| llada22 | humaneval | value_v2_current_tile_init_cgate_gaussian32_reuse_r4 | 75.00% | 123/164 | 4513 | 1311 | 36926 | 27.52 | 7.99 | 3.442 | 225.2 | 59.207% | 164 / 0 |
| llada22 | ruler128k | dense_native | 85.44% | 97/130 | 1015 | 237 | 3663 | 7.81 | 1.82 | 4.283 | 28.2 | 0.000% | 130 / 0 |
| llada22 | ruler128k | allkept_fa4 | 84.82% | 97/130 | 1044 | 237 | 3664 | 8.03 | 1.82 | 4.405 | 28.2 | 0.000% | 130 / 0 |
| llada22 | ruler128k | mass_topk_reuse_r4 | 86.01% | 100/130 | 1017 | 237 | 3689 | 7.82 | 1.82 | 4.291 | 28.4 | 49.997% | 130 / 0 |
| llada22 | ruler128k | value_v3a_singleton_reuse_r4 | 85.03% | 98/130 | 1040 | 237 | 3662 | 8.00 | 1.82 | 4.388 | 28.2 | 49.996% | 130 / 0 |
| llada22 | ruler128k | value_v2_current_tile_init_gaussian32_reuse_r4 | 85.21% | 99/130 | 1041 | 236 | 3640 | 8.01 | 1.82 | 4.411 | 28.0 | 49.631% | 130 / 0 |
| llada22 | ruler128k | blasst_aggressive_inverse_length_reuse_r4 | 84.01% | 98/130 | 1049 | 236 | 3677 | 8.07 | 1.82 | 4.445 | 28.3 | 48.198% | 130 / 0 |
| llada22 | ruler128k | blasst_aggressive_current_tile_init_inverse_length_reuse_r4 | 85.06% | 99/130 | 1021 | 237 | 3668 | 7.85 | 1.82 | 4.308 | 28.2 | 49.436% | 130 / 0 |
| llada22 | ruler128k | value_v2_current_tile_init_cgate_gaussian32_reuse_r4 | 86.55% | 101/130 | 993 | 235 | 3680 | 7.64 | 1.81 | 4.226 | 28.3 | 47.975% | 130 / 0 |
| llada22 | longbench_v2 | dense_native | 31.65% | 125/395 | 8251 | 1012 | 18690 | 20.89 | 2.56 | 8.153 | 47.3 | 0.000% | 288 / 107 |
| llada22 | longbench_v2 | allkept_fa4 | 32.91% | 130/395 | 8424 | 1030 | 19253 | 21.33 | 2.61 | 8.179 | 48.7 | 0.000% | 285 / 110 |
| llada22 | longbench_v2 | mass_topk_k512_reuse_r4 | 36.71% | 145/395 | 3253 | 722 | 9026 | 8.24 | 1.83 | 4.506 | 22.9 | 99.443% | 360 / 35 |
| llada22 | longbench_v2 | value_v3a_singleton_k512_reuse_r4 | 34.94% | 138/395 | 3444 | 724 | 9119 | 8.72 | 1.83 | 4.757 | 23.1 | 99.441% | 358 / 37 |
| llada22 | longbench_v2 | value_v2_current_tile_init_gaussian32_reuse_r4 | 33.92% | 134/395 | 4053 | 761 | 10633 | 10.26 | 1.93 | 5.326 | 26.9 | 98.504% | 346 / 49 |
| llada22 | longbench_v2 | blasst_aggressive_inverse_length_reuse_r4 | 31.90% | 126/395 | 3722 | 715 | 9240 | 9.42 | 1.81 | 5.206 | 23.4 | 98.156% | 361 / 34 |
| llada22 | longbench_v2 | blasst_aggressive_current_tile_init_inverse_length_reuse_r4 | 35.44% | 140/395 | 3568 | 718 | 9202 | 9.03 | 1.82 | 4.969 | 23.3 | 98.460% | 357 / 38 |
| llada22 | longbench_v2 | value_v2_current_tile_init_cgate_gaussian32_reuse_r4 | 34.94% | 138/395 | 4321 | 773 | 11057 | 10.94 | 1.96 | 5.590 | 28.0 | 98.325% | 343 / 52 |
| trado | aime26 | dense_native | 10.00% | 9/90 | 46673 | 22649 | 90320 | 518.59 | 251.66 | 2.061 | 1003.6 | 0.000% | 89 / 1 |
| trado | aime26 | allkept_fa4 | 6.67% | 6/90 | 47840 | 22842 | 91111 | 531.56 | 253.80 | 2.094 | 1012.3 | 0.000% | 90 / 0 |
| trado | aime26 | blasst_aggressive_current_tile_init_inverse_length_reuse_r4 | 4.44% | 4/90 | 48430 | 23451 | 93528 | 538.11 | 260.57 | 2.065 | 1039.2 | 48.477% | 89 / 1 |
| trado | aime26 | value_v2_current_tile_init_cgate_gaussian32_reuse_r4 | 8.89% | 8/90 | 47948 | 23087 | 92101 | 532.76 | 256.52 | 2.077 | 1023.3 | 56.083% | 89 / 1 |
| trado | humaneval | dense_native | 79.27% | 130/164 | 9612 | 5225 | 20383 | 58.61 | 31.86 | 1.840 | 124.3 | 0.000% | 164 / 0 |
| trado | humaneval | allkept_fa4 | 78.05% | 128/164 | 9425 | 5076 | 19796 | 57.47 | 30.95 | 1.857 | 120.7 | 0.000% | 164 / 0 |
| trado | humaneval | mass_topk_reuse_r4 | 42.68% | 70/164 | 11616 | 5105 | 19934 | 70.83 | 31.13 | 2.275 | 121.5 | 49.547% | 163 / 1 |
| trado | humaneval | value_v3a_singleton_reuse_r4 | 47.56% | 78/164 | 11233 | 5600 | 21901 | 68.49 | 34.15 | 2.006 | 133.5 | 49.675% | 162 / 2 |
| trado | humaneval | value_v2_current_tile_init_gaussian32_reuse_r4 | 74.39% | 122/164 | 9838 | 5137 | 20038 | 59.99 | 31.32 | 1.915 | 122.2 | 53.314% | 164 / 0 |
| trado | humaneval | blasst_aggressive_inverse_length_reuse_r4 | 74.39% | 122/164 | 9568 | 4832 | 18829 | 58.34 | 29.46 | 1.980 | 114.8 | 51.956% | 164 / 0 |
| trado | humaneval | blasst_aggressive_current_tile_init_inverse_length_reuse_r4 | 75.61% | 124/164 | 9832 | 5255 | 20504 | 59.95 | 32.04 | 1.871 | 125.0 | 49.181% | 164 / 0 |
| trado | humaneval | value_v2_current_tile_init_cgate_gaussian32_reuse_r4 | 76.83% | 126/164 | 9550 | 5059 | 19707 | 58.23 | 30.85 | 1.888 | 120.2 | 56.629% | 164 / 0 |
| trado | ruler32k | dense_native | 64.64% | 70/130 | 2836 | 1124 | 4083 | 21.82 | 8.65 | 2.523 | 31.4 | 0.000% | 128 / 2 |
| trado | ruler32k | allkept_fa4 | 64.85% | 71/130 | 2804 | 1122 | 4068 | 21.57 | 8.63 | 2.499 | 31.3 | 0.000% | 127 / 3 |
| trado | ruler32k | mass_topk_reuse_r4 | 63.49% | 68/130 | 2669 | 1076 | 3886 | 20.53 | 8.28 | 2.480 | 29.9 | 49.967% | 127 / 3 |
| trado | ruler32k | value_v3a_singleton_reuse_r4 | 64.96% | 71/130 | 2643 | 1079 | 3899 | 20.33 | 8.30 | 2.449 | 30.0 | 49.968% | 129 / 1 |
| trado | ruler32k | value_v2_current_tile_init_gaussian32_reuse_r4 | 64.72% | 71/130 | 2767 | 1113 | 4030 | 21.28 | 8.56 | 2.486 | 31.0 | 49.452% | 126 / 4 |
| trado | ruler32k | blasst_aggressive_inverse_length_reuse_r4 | 63.79% | 70/130 | 2652 | 1078 | 3889 | 20.40 | 8.29 | 2.460 | 29.9 | 48.031% | 127 / 3 |
| trado | ruler32k | blasst_aggressive_current_tile_init_inverse_length_reuse_r4 | 62.64% | 67/130 | 2733 | 1099 | 3974 | 21.02 | 8.45 | 2.487 | 30.6 | 48.922% | 127 / 3 |
| trado | ruler32k | value_v2_current_tile_init_cgate_gaussian32_reuse_r4 | 64.18% | 70/130 | 2665 | 1076 | 3893 | 20.50 | 8.28 | 2.477 | 29.9 | 49.948% | 127 / 3 |
| trado | longbench_v2 | dense_native | 38.89% | 70/180 | 1906 | 840 | 2848 | 10.59 | 4.67 | 2.269 | 15.8 | 0.000% | 176 / 4 |
| trado | longbench_v2 | allkept_fa4 | 40.56% | 73/180 | 1936 | 828 | 2799 | 10.76 | 4.60 | 2.338 | 15.6 | 0.000% | 176 / 4 |
| trado | longbench_v2 | mass_topk_k512_reuse_r4 | 42.22% | 76/180 | 1861 | 792 | 2666 | 10.34 | 4.40 | 2.350 | 14.8 | 97.988% | 175 / 5 |
| trado | longbench_v2 | value_v3a_singleton_k512_reuse_r4 | 44.44% | 80/180 | 1841 | 795 | 2680 | 10.23 | 4.42 | 2.316 | 14.9 | 97.971% | 175 / 5 |
| trado | longbench_v2 | value_v2_current_tile_init_gaussian32_reuse_r4 | 43.89% | 79/180 | 1873 | 790 | 2655 | 10.41 | 4.39 | 2.371 | 14.8 | 98.351% | 174 / 6 |
| trado | longbench_v2 | blasst_aggressive_inverse_length_reuse_r4 | 44.44% | 80/180 | 2079 | 858 | 2907 | 11.55 | 4.77 | 2.423 | 16.1 | 97.881% | 173 / 7 |
| trado | longbench_v2 | blasst_aggressive_current_tile_init_inverse_length_reuse_r4 | 46.11% | 83/180 | 1985 | 839 | 2850 | 11.03 | 4.66 | 2.366 | 15.8 | 97.994% | 175 / 5 |
| trado | longbench_v2 | value_v2_current_tile_init_cgate_gaussian32_reuse_r4 | 42.78% | 77/180 | 1884 | 797 | 2682 | 10.47 | 4.43 | 2.364 | 14.9 | 98.010% | 174 / 6 |

New-cell calibration and physical work:

| Variant/model/task | Parameter | Calibration sparsity | Full sparsity | Target met | Eligible | Kept | Skipped | Discovery QK pairs | GPU ownership seconds |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| blasst/llada22/longbench_v2 | 11.020153 | 98.001% | 98.156% | True | 1931851840 | 35619643 | 1896232197 | 1400602624000 | 11589.0 |
| blasst/trado/longbench_v2 | 9.6 | 97.948% | 97.881% | True | 906370560 | 19207344 | 887163216 | 96529305600 | 857.1 |
| blasst_cti/llada22/aime26 | 3.86897495 | 51.628% | 51.015% | True | 2191123840 | 1073313128 | 1117810712 | 1397006663680 | 16367.8 |
| blasst_cti/llada22/humaneval | 5.34487361 | 49.317% | 50.098% | True | 9226880 | 4604425 | 4622455 | 7151616000 | 783.0 |
| blasst_cti/llada22/ruler128k | 1.46470272 | 49.103% | 49.436% | True | 662873600 | 335177083 | 327696517 | 517432606720 | 6994.0 |
| blasst_cti/llada22/longbench_v2 | 9.216 | 98.105% | 98.460% | True | 1764911680 | 27185950 | 1737725730 | 1250443264000 | 11671.9 |
| blasst_cti/trado/aime26 | 2.41848328 | 48.951% | 48.477% | True | 633708288 | 326507410 | 307200878 | 77291421696 | 7832.2 |
| blasst_cti/trado/humaneval | 4.42343893 | 49.602% | 49.181% | True | 51630336 | 26238036 | 25392300 | 6416381952 | 1545.5 |
| blasst_cti/trado/ruler32k | 2.08182119 | 49.124% | 48.922% | True | 1581563520 | 807828252 | 773735268 | 162674823168 | 986.7 |
| blasst_cti/trado/longbench_v2 | 8.44704171 | 98.241% | 97.994% | True | 897859584 | 18009187 | 879850397 | 96440205312 | 853.5 |
| cgate_v2_cti/llada22/aime26 | 0.00906295437 | 46.142% | 44.931% | False | 2299077760 | 1266079821 | 1032997939 | 1475664609280 | 25723.8 |
| cgate_v2_cti/llada22/humaneval | 0.873276527 | 48.862% | 59.207% | False | 8787840 | 3584823 | 5203017 | 6686310400 | 782.4 |
| cgate_v2_cti/llada22/ruler128k | 7.17684754e-05 | 48.225% | 47.975% | False | 644540480 | 335321633 | 309218847 | 483913564160 | 6534.6 |
| cgate_v2_cti/llada22/longbench_v2 | 0.0328917738 | 97.876% | 98.325% | True | 1999555200 | 33498171 | 1966057029 | 1461005189120 | 12212.0 |
| cgate_v2_cti/trado/aime26 | 0.0710359285 | 50.514% | 56.083% | False | 628413696 | 275981436 | 352432260 | 74866065408 | 8014.2 |
| cgate_v2_cti/trado/humaneval | 0.8 | 51.950% | 56.629% | False | 50978304 | 22110022 | 28868282 | 6151661568 | 1370.1 |
| cgate_v2_cti/trado/ruler32k | 0.0005726018 | 50.518% | 49.948% | True | 1541389824 | 771496207 | 769893617 | 159239485440 | 1133.4 |
| cgate_v2_cti/trado/longbench_v2 | 0.0942718595 | 98.281% | 98.010% | True | 830621952 | 16525797 | 814096155 | 90833467392 | 788.1 |

Native samplers/output caps, input contexts, exact benchmark cohorts and selector definitions are frozen in the linked specification and protocol.json. AIME has 30 questions x seeds42/43/44, HumanEval164 seed42, RULER130 balanced10/task seed42 at128K LLaDA/32K TraDo; LongBench395 Short+Medium LLaDA/180 Short TraDo seed42 cap128 with existing middle truncation.

All denoising layers; Q128/KV64; full-D128 FA4 sparse consumer; dense prefill/commit; four-call reuse; no cross-canvas carry. BLASST-CTI seeds all current mandatory tiles before its oldest-to-newest prefix scan and updates seen-max on skipped tiles. C-gated V2-CTI weights row risk before Q128 maximum, with native first-call weight4, causal prior-call native transfer/confidence and structural reset; native proposal/acceptance/edit/EOS/stopping untouched.

Count-only calibration is independent per cell, with no accuracy/output-length/parseability selection. The target is48-52% for AIME/HumanEval/RULER and97.5-98.5% for LongBench. Calibration and full-panel misses remain; no matched-sparsity claim for misses. Parameter means log_kappa for BLASST variants (lambda=exp(log_kappa)/context_tokens) or V2 risk threshold for C-gate; exact achieved lambda ranges and candidate records are in summary.json.

Sparsity is skipped/eligible physical denoising-consumer tiles including mandatory and reused tiles. Selector discovery, dense prefill/commits are excluded and reported separately. GPU ownership seconds include model loading/qualification/calibration/generation within each worker; instrumented generation seconds are also retained. These are accounting runs, not clean latency measurements; no speedup inference.

HumanEval parse/syntax/substantive-function diagnostics are in comparison.json. Native safety-cap rates are recorded for new variants; historical arms without per-canvas cap instrumentation are null, not zero. EOS/output-cap counts and rates are separate.

Paired 10000-resample question bootstrap intervals are in paired.json. Three AIME seeds cluster by problem. Previously examined cohorts are exploratory; nonsignificance does not establish noninferiority. Source, official scorer, native observer AST, exact all-kept replay, CPU/CUDA mask/FP32 consumer, shard/private hash, coverage/privacy/fairness and protected historical-file audits pass. Stopped DiffusionGemma remains stopped.
