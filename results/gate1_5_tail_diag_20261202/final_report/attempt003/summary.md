# Gate 1.5 attempt003

**NO GO.** The cohorts contain 10 exposed RULER4K prompts and three exposed GW-45K graphs. The conclusion applies to this diagnostic and these fixed budgets.

The DiffusionGemma BOS-split estimator passed the same-state and causal gate and scored 1.0 F1 on all three graphs. It used 15.5% more denoising calls than Exact Mass @ 2B and missed the strict speed bar at both lengths. LLaDA’s closest estimator missed the joint error and flip gate. The Hoeffding bound gave median state widths of 0.989 and 0.944, limiting its practical value as a fallback trigger.

## Filter 1A · Same-state estimators

LLaDA yielded 10 complete native four-call windows and 10 shorter windows. DiffusionGemma yielded 9 complete windows and 0 shorter windows. Dense output hashes agreed with the archives on 10/10 LLaDA and 3/3 DiffusionGemma requests. LLaDA used the all-kept FA4 route. DiffusionGemma used fixed native attention and sampler settings with eager diagnostic hooks.

The projected errors use the model's output projection in FP32. Each mean weights items equally. The p95 column averages the calculated state-wise query-row p95 within each item before averaging items. LLaDA measured eight layers at every offset and all 20 layers at paired offsets. DiffusionGemma measured all five GLOBAL layers.

| Model | Estimator | Projected L2 | Mean state p95 | Relative projected L2 | Tail-mass MAE | Tail log Z MAE |
|---|---|---|---|---|---|---|
| LLaDA | pure_prune_b | 15.084 | 24.274 | 29.85% | 0.191 | — |
| LLaDA | exact_mass_2b | 8.201 | 13.709 | 15.99% | 0.116 | — |
| LLaDA | static_tail_exact | 15.478 | 26.256 | 29.76% | 0.071 | 0.714 |
| LLaDA | drift_tail_exact | 13.689 | 23.414 | 26.32% | 0.038 | 0.365 |
| LLaDA | static_tail_meankey | 14.125 | 23.202 | 27.71% | 0.154 | 2.695 |
| LLaDA | drift_tail_meankey | 13.900 | 22.660 | 26.81% | 0.150 | 2.631 |
| LLaDA | drift_tail_meankey_bos0 | 12.296 | 20.784 | 23.41% | 0.135 | 2.357 |
| LLaDA | oracle_exact_m0_static_z | 9.252 | 17.515 | 15.77% | 0.071 | 0.714 |
| LLaDA | oracle_exact_zt_m0 | 4.521 | 9.319 | 8.26% | 0.000 | 0.000 |
| LLaDA | oracle_exact_z0_drift_k | 4.371 | 8.662 | 8.09% | 0.033 | 0.409 |
| DiffusionGemma | pure_prune_b | 19.982 | 27.729 | 26.95% | 0.336 | — |
| DiffusionGemma | exact_mass_2b | 14.636 | 20.488 | 19.68% | 0.266 | — |
| DiffusionGemma | static_tail_exact | 16.773 | 23.932 | 24.83% | 0.108 | 0.649 |
| DiffusionGemma | drift_tail_exact | 15.583 | 22.260 | 22.46% | 0.081 | 0.527 |
| DiffusionGemma | static_tail_meankey | 15.116 | 21.329 | 21.40% | 0.218 | 1.826 |
| DiffusionGemma | drift_tail_meankey | 14.194 | 19.853 | 20.40% | 0.222 | 1.972 |
| DiffusionGemma | drift_tail_meankey_bos0 | 14.190 | 19.846 | 20.40% | 0.222 | 1.969 |
| DiffusionGemma | oracle_exact_m0_static_z | 13.315 | 21.631 | 20.48% | 0.108 | 0.649 |
| DiffusionGemma | oracle_exact_zt_m0 | 11.887 | 20.738 | 17.37% | 0.000 | 0.000 |
| DiffusionGemma | oracle_exact_z0_drift_k | 10.442 | 15.946 | 15.01% | 0.146 | 1.249 |

| Model | Statistic | Median state median | Median state p90 | Max |
|---|---|---|---|---|
| LLaDA | tile0_sigma | 8.216 | 9.110 | 132.172 |
| LLaDA | tile0_key_radius | 29.824 | 34.534 | 74.916 |
| LLaDA | a | 42.509 | 65.155 | 169.625 |
| LLaDA | b | 10.283 | 26.162 | 168.782 |
| LLaDA | H | 1120.713 | 2476.309 | 19587.648 |
| LLaDA | h_upper_gap | 0.989 | 0.999 | 1.000 |
| LLaDA | BOS mass within Tile 0 | 29.20% | — | — |
| LLaDA | Tile 0 in B support | 72.53% | — | — |
| DiffusionGemma | tile0_sigma | 19.729 | 20.101 | 20.645 |
| DiffusionGemma | tile0_key_radius | 1.620 | 1.694 | 1.795 |
| DiffusionGemma | a | 40.679 | 42.408 | 44.424 |
| DiffusionGemma | b | 20.090 | 26.129 | 36.960 |
| DiffusionGemma | H | 1019.343 | 1171.759 | 1586.924 |
| DiffusionGemma | h_upper_gap | 0.944 | 0.993 | 1.000 |
| DiffusionGemma | BOS mass within Tile 0 | 17.15% | — | — |
| DiffusionGemma | Tile 0 in B support | 97.50% | — | — |

**LLaDA.** Exact-LSE drift correction on held calls passed the two-metric static ablation. Held tail-mass MAE moved from 0.143 to 0.075, and projected L2 moved from 19.704 to 15.868.

- `static_tail_exact` did not pass the joint tail-compensation gate on LLaDA. The projected-error ratio to pruning was 1.026 and the item-balanced flip rate was 20.44% versus 12.79% for pruning.
- `drift_tail_exact` did not pass the joint tail-compensation gate on LLaDA. The projected-error ratio to pruning was 0.907 and the item-balanced flip rate was 20.17% versus 12.79% for pruning.
- `drift_tail_meankey_bos0` did not pass the joint tail-compensation gate on LLaDA. The projected-error ratio to pruning was 0.815 and the item-balanced flip rate was 13.31% versus 12.79% for pruning.

**DiffusionGemma.** Exact-LSE drift correction on held calls passed the two-metric static ablation. Held tail-mass MAE moved from 0.144 to 0.108, and projected L2 moved from 17.509 to 15.923.

- `static_tail_exact` did not pass the joint tail-compensation gate on DiffusionGemma. The projected-error ratio to pruning was 0.839 and the item-balanced flip rate was 10.53% versus 2.19% for pruning.
- `drift_tail_exact` did not pass the joint tail-compensation gate on DiffusionGemma. The projected-error ratio to pruning was 0.780 and the item-balanced flip rate was 2.39% versus 2.19% for pruning.
- `drift_tail_meankey_bos0` passed the joint tail-compensation gate on DiffusionGemma. The projected-error ratio to pruning was 0.710 and the item-balanced flip rate was 1.58% versus 2.19% for pruning.

The refresh comparisons swap one approximation at a time. On held calls, oracle_exact_zt_m0 removes normalization error while retaining anchor values, so its residual measures omitted value drift.

| Model | Projected-L2 comparison | First estimator | Second estimator |
|---|---|---|---|
| LLaDA | Refresh centroid value error | 11.644 | 0.000 |
| LLaDA | Refresh mean-key normalizer error | 12.407 | 11.644 |
| LLaDA | Held normalization error with exact anchor values | 18.658 | 8.968 |
| LLaDA | Held first-order exact gradient | 18.658 | 8.812 |
| DiffusionGemma | Refresh centroid value error | 14.564 | 0.000 |
| DiffusionGemma | Refresh mean-key normalizer error | 12.468 | 14.564 |
| DiffusionGemma | Held normalization error with exact anchor values | 17.754 | 15.850 |
| DiffusionGemma | Held first-order exact gradient | 17.754 | 13.923 |

## Filter 1B · Discovery

The mean-key radius screener used the review’s log U/L formulation with a Jensen denominator across legal tiles. The CSV contains every paired tail estimator at both quotas. The table uses the estimator with the lowest overall projected error on fixed B support.

| Model | Paired tail | Quota × B | Screener | Recall | IoU | Projected L2 | Ratio to exact mass |
|---|---|---|---|---|---|---|---|
| LLaDA | drift_tail_meankey_bos0 | 1 | exact_mass | 100.00% | 100.00% | 11.713 | 1.000 |
| LLaDA | drift_tail_meankey_bos0 | 1 | meankey_plain | 51.59% | 51.59% | 16.240 | 1.386 |
| LLaDA | drift_tail_meankey_bos0 | 1 | meankey_radius | 76.58% | 76.58% | 13.563 | 1.158 |
| LLaDA | drift_tail_meankey_bos0 | 1 | key_minmax_envelope | 75.31% | 75.31% | 13.733 | 1.172 |
| LLaDA | drift_tail_meankey_bos0 | 1 | key_minmax_envelope_bos0 | 66.91% | 66.91% | 13.867 | 1.184 |
| LLaDA | drift_tail_meankey_bos0 | 2 | exact_mass | 100.00% | 100.00% | 6.748 | 1.000 |
| LLaDA | drift_tail_meankey_bos0 | 2 | meankey_plain | 63.84% | 54.43% | 12.579 | 1.864 |
| LLaDA | drift_tail_meankey_bos0 | 2 | meankey_radius | 56.67% | 44.22% | 11.961 | 1.773 |
| LLaDA | drift_tail_meankey_bos0 | 2 | key_minmax_envelope | 68.24% | 58.89% | 10.561 | 1.565 |
| LLaDA | drift_tail_meankey_bos0 | 2 | key_minmax_envelope_bos0 | 63.72% | 53.68% | 10.683 | 1.583 |
| DiffusionGemma | drift_tail_meankey_bos0 | 1 | exact_mass | 100.00% | 100.00% | 12.467 | 1.000 |
| DiffusionGemma | drift_tail_meankey_bos0 | 1 | meankey_plain | 59.02% | 44.98% | 15.211 | 1.220 |
| DiffusionGemma | drift_tail_meankey_bos0 | 1 | meankey_radius | 34.02% | 21.14% | 18.060 | 1.449 |
| DiffusionGemma | drift_tail_meankey_bos0 | 1 | key_minmax_envelope | 46.15% | 31.78% | 15.068 | 1.209 |
| DiffusionGemma | drift_tail_meankey_bos0 | 1 | key_minmax_envelope_bos0 | 46.12% | 31.76% | 15.263 | 1.224 |
| DiffusionGemma | drift_tail_meankey_bos0 | 2 | exact_mass | 100.00% | 100.00% | 9.065 | 1.000 |
| DiffusionGemma | drift_tail_meankey_bos0 | 2 | meankey_plain | 58.98% | 44.70% | 11.988 | 1.323 |
| DiffusionGemma | drift_tail_meankey_bos0 | 2 | meankey_radius | 41.08% | 26.83% | 15.088 | 1.665 |
| DiffusionGemma | drift_tail_meankey_bos0 | 2 | key_minmax_envelope | 48.70% | 33.42% | 11.322 | 1.249 |
| DiffusionGemma | drift_tail_meankey_bos0 | 2 | key_minmax_envelope_bos0 | 48.69% | 33.41% | 11.355 | 1.253 |

## Filter 1C · Paired decisions and native trajectories

LLaDA live rows are native masks eligible for mask-to-token transfer. DiffusionGemma uses the native entropy acceptance mask over real canvas rows. The native entropy decision is a deterministic function of scaled logits, so both candidates receive the same native sampler state and the coupled Gumbel draw cannot affect the flip metric.

| Model | Offset | Arm | Live rows | False reject | False accept | Δ accepted | Mean logit L∞ | Mean signed Δ top-1 conf. |
|---|---|---|---|---|---|---|---|---|
| LLaDA | 0 | drift_tail_exact | 528 | 24.43% | 0.76% | -125 | 11.669 | -0.18871 |
| LLaDA | 3 | drift_tail_exact | 13 | 38.46% | 0.00% | -5 | 14.222 | -0.28514 |
| LLaDA | 0 | drift_tail_meankey_bos0 | 528 | 11.55% | 2.84% | -46 | 9.303 | -0.05865 |
| LLaDA | 3 | drift_tail_meankey_bos0 | 13 | 46.15% | 0.00% | -6 | 12.520 | -0.34290 |
| LLaDA | 0 | exact_mass_2b | 528 | 2.46% | 4.17% | 9 | 6.244 | 0.01938 |
| LLaDA | 3 | exact_mass_2b | 13 | 7.69% | 7.69% | 0 | 10.300 | -0.01145 |
| LLaDA | 0 | pure_prune_b | 528 | 10.42% | 3.60% | -36 | 9.874 | -0.06406 |
| LLaDA | 3 | pure_prune_b | 13 | 38.46% | 0.00% | -5 | 11.875 | -0.32367 |
| LLaDA | 0 | static_tail_exact | 528 | 24.43% | 0.76% | -125 | 11.669 | -0.18871 |
| LLaDA | 3 | static_tail_exact | 13 | 46.15% | 0.00% | -6 | 15.012 | -0.37188 |
| DiffusionGemma | 0 | drift_tail_exact | 2304 | 0.65% | 0.82% | 4 | 14.362 | -0.00373 |
| DiffusionGemma | 3 | drift_tail_exact | 2304 | 2.39% | 0.91% | -34 | 20.030 | 0.00773 |
| DiffusionGemma | 0 | drift_tail_meankey_bos0 | 2304 | 0.43% | 0.61% | 4 | 13.692 | 0.01593 |
| DiffusionGemma | 3 | drift_tail_meankey_bos0 | 2304 | 0.95% | 1.17% | 5 | 18.108 | 0.01571 |
| DiffusionGemma | 0 | exact_mass_2b | 2304 | 0.69% | 0.95% | 6 | 12.604 | 0.00247 |
| DiffusionGemma | 3 | exact_mass_2b | 2304 | 1.78% | 0.48% | -30 | 20.121 | -0.00189 |
| DiffusionGemma | 0 | pure_prune_b | 2304 | 0.69% | 1.17% | 11 | 14.761 | 0.00117 |
| DiffusionGemma | 3 | pure_prune_b | 2304 | 1.52% | 1.00% | -12 | 20.680 | 0.01039 |
| DiffusionGemma | 0 | static_tail_exact | 2304 | 0.65% | 0.82% | 4 | 14.362 | -0.00373 |
| DiffusionGemma | 3 | static_tail_exact | 2304 | 19.36% | 0.22% | -441 | 22.844 | -0.00973 |

| Model | Arm | Items | Mean official score | Σ N | Σ C | Σ N / Σ C | Σ T | Median first divergence | Early EOS | Parse failures |
|---|---|---|---|---|---|---|---|---|---|---|
| LLaDA | dense | 10 | 100.00% | 67 | 21 | 3.19 | 358 | — | 10 | — |
| LLaDA | pure_prune_b | 10 | 55.83% | 93 | 20 | 4.65 | 328 | 1.0 | 10 | — |
| LLaDA | exact_mass_2b | 10 | 100.00% | 71 | 22 | 3.23 | 361 | 1.0 | 10 | — |
| LLaDA | static_tail_exact | 10 | 62.50% | 167 | 20 | 8.35 | 307 | 1.0 | 10 | — |
| LLaDA | drift_tail_exact | 10 | 67.50% | 216 | 21 | 10.29 | 348 | 1.0 | 10 | — |
| LLaDA | drift_tail_meankey_bos0 | 10 | 80.83% | 95 | 20 | 4.75 | 349 | 1.0 | 10 | — |
| DiffusionGemma | dense | 3 | 100.00% | 1391 | 122 | 11.40 | 30279 | — | 0 | 0 |
| DiffusionGemma | pure_prune_b | 3 | 0.00% | 6427 | 387 | 16.61 | 98304 | 1.0 | 0 | 3 |
| DiffusionGemma | exact_mass_2b | 3 | 100.00% | 1413 | 95 | 14.87 | 23287 | 1.0 | 0 | 0 |
| DiffusionGemma | static_tail_exact | 3 | 33.33% | 2899 | 201 | 14.42 | 50437 | 1.0 | 1 | 2 |
| DiffusionGemma | drift_tail_exact | 3 | 66.67% | 1584 | 123 | 12.88 | 30396 | 1.0 | 0 | 0 |
| DiffusionGemma | drift_tail_meankey_bos0 | 3 | 100.00% | 1632 | 120 | 13.60 | 29618 | 1.0 | 0 | 0 |

Trajectory wall times in the CSV include diagnostic work. Early EOS counts use stop before the RULER generation cap, or a native stop without a parsed answer for GraphWalks. The reported divergence is the first different native post-call canvas state. LLaDA also ran the BOS candidate as an exposed diagnostic ablation.

## Filter 2 · Four-call H100 operator

LLaDA dense uses plain FA4. DiffusionGemma dense uses native paged dynamic bidirectional FA4 with native splits. Each sparse control uses its exact per-unit quota with the same configured raw B. The comparison resamples interleaved rounds. The pass condition is a one-sided 95% upper ratio strictly below 1.0.

| Model | KV length | Operator | Tiles | Commit µs | Discover µs | Rank/pack/tail µs | Held no LSE µs | Held LSE µs | Held merge µs | r4 µs | Ratio vs best [95% CI] | Upper 95% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaDA | 131072 | dense_fa4 | 2048 | — | — | — | 1322.4 | — | — | 5267.9 | 5.270 [5.202, 5.309] | 5.30205 |
| LLaDA | 131072 | exact_mass_b | 103 | — | 177.0 | 126.2 | 85.5 | — | — | 670.3 | 0.671 [0.661, 0.673] | 0.67234 |
| LLaDA | 131072 | exact_mass_2b | 205 | — | 175.8 | 140.9 | 163.8 | — | — | 999.6 | 1.000 [1.000, 1.000] | 1.00000 |
| DiffusionGemma | 46080 | dense_fa4 | 720 | — | — | — | 1238.7 | — | — | 4948.3 | 1.142 [1.141, 1.142] | 1.14195 |
| DiffusionGemma | 46080 | exact_mass_b | 68 | — | 2328.3 | 108.2 | 276.8 | — | — | 3528.2 | 0.814 [0.813, 0.815] | 0.81455 |
| DiffusionGemma | 46080 | exact_mass_2b | 132 | — | 2328.1 | 109.4 | 476.7 | — | — | 4334.4 | 1.000 [1.000, 1.000] | 1.00000 |
| DiffusionGemma | 46080 | static_tail_meankey_bos0_exact_support | 68 | 71.6 | 2327.3 | 454.5 | 276.6 | 278.2 | 86.8 | 4333.1 | 1.000 [0.999, 1.000] | 1.00002 |
| DiffusionGemma | 46080 | drift_tail_meankey_bos0_exact_support | 68 | 71.0 | 2328.9 | 454.1 | 276.7 | 278.4 | 124.5 | 4489.7 | 1.036 [1.035, 1.036] | 1.03613 |
| DiffusionGemma | 131072 | dense_fa4 | 2048 | — | — | — | 3464.6 | — | — | 13902.2 | 1.427 [1.425, 1.428] | 1.42782 |
| DiffusionGemma | 131072 | exact_mass_b | 106 | — | 6609.0 | 198.3 | 409.7 | — | — | 8416.4 | 0.864 [0.863, 0.864] | 0.86421 |
| DiffusionGemma | 131072 | exact_mass_2b | 208 | — | 6608.0 | 216.3 | 735.1 | — | — | 9742.9 | 1.000 [1.000, 1.000] | 1.00000 |
| DiffusionGemma | 131072 | static_tail_meankey_bos0_exact_support | 106 | 71.6 | 6607.8 | 1034.9 | 409.9 | 411.4 | 85.9 | 9720.3 | 0.998 [0.997, 0.998] | 0.99795 |
| DiffusionGemma | 131072 | drift_tail_meankey_bos0_exact_support | 106 | 71.7 | 6608.6 | 1036.3 | 409.4 | 411.9 | 124.4 | 9884.4 | 1.015 [1.014, 1.015] | 1.01479 |

DiffusionGemma's best summary screener, key_minmax_envelope, reached 1.209× the exact-support projected error at B. The tested BOS tail operators use the exact-mass discovery binding from the live diagnostic.

- LLaDA tail timing was skipped because no eligible operator was nominated by the measured Filter 1 evidence.
- DiffusionGemma timed drift_tail_meankey_bos0_exact_support, static_tail_meankey_bos0_exact_support. The fastest passing drift operator must also satisfy the Filter 1 gate on that model.

The inherited cross-step support reuse and FA4 port are credited to Yuhan. The frozen tail-normalizer ablation follows the static external-attention reuse idea attributed to FlashBlock in the handoff.

## Closeout

H100 release verified. Reservation duration was 0.62 GPU-hours, including idle gaps.

Selected IDs and the historical binding hashes are in the Filter 1 [config](../../filter1_state_causal/attempt003/config.json). Stage 0 used the sealed attempt002 receipt. The prepared exposed RULER final inputs were read from their hash-verified archive. The three new CPU tests check live-harness GQA indexing and exact quotas, window coverage, and the pinned DiffusionGemma acceptance calculation.
