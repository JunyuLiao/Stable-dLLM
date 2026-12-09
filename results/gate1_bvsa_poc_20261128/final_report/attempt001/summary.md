# Gate 1 closeout

**No-Go**

Gate 1 recorded 39.72 GPU worker-hours.

## 1. H100 Pre-Flight

The sealed 64-row operator panel measures dense and held sparse FA4, rerank overhead,
and head-count skew at matched work. [Microbench summary](microbench_summary.csv)

| Model | Context | Dense FA4 | B | 2B | Value-norm overhead | Shortlist overhead | Bounded head | Unbounded head |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llada22_mini | 4K | 46.365 µs | 6.797 µs | 9.146 µs | 49.736 µs | 65.95 µs | 8.828 µs | 11.429 µs |
| llada22_mini | 32K | 331.018 µs | 24.406 µs | 44.512 µs | 64.186 µs | 102.428 µs | 30.12 µs | 81.958 µs |
| llada22_mini | 64K | 656.208 µs | 43.729 µs | 83.3 µs | 75.699 µs | 136.716 µs | 59.98 µs | 158.162 µs |
| llada22_mini | 128K | 1305.007 µs | 83.495 µs | 161.518 µs | 91.535 µs | 198.409 µs | 103.165 µs | 314.04 µs |
| diffusiongemma | 4K | 137.206 µs | 57.987 µs | 67.187 µs | 48.5 µs | 141.593 µs | 63.111 µs | 75.032 µs |
| diffusiongemma | 32K | 894.922 µs | 142.872 µs | 226.13 µs | 80.066 µs | 905.379 µs | 157.001 µs | 395.018 µs |
| diffusiongemma | 64K | 1753.149 µs | 230.635 µs | 390.804 µs | 114.806 µs | 1747.828 µs | 257.359 µs | 728.562 µs |
| diffusiongemma | 128K | 3494.854 µs | 399.017 µs | 722.629 µs | 185.439 µs | 3512.687 µs | 415.488 µs | 1402.628 µs |

### Shortlist-reference systems ablation

| Model | Context | Dense-reference r4 | Shortlist-reference r4 | Exact Mass @ 2B r4 |
| --- | ---: | ---: | ---: | ---: |
| llada22_mini | 4K | 219.037 µs | 238.038 µs | 118.835 µs |
| llada22_mini | 32K | 767.555 µs | 545.363 µs | 357.718 µs |
| llada22_mini | 64K | 1248.918 µs | 767.183 µs | 568.927 µs |
| llada22_mini | 128K | 2286.799 µs | 1231.239 µs | 1016.917 µs |
| diffusiongemma | 4K | 779.92 µs | 762.29 µs | 509.821 µs |
| diffusiongemma | 32K | 4094.63 µs | 3489.591 µs | 2601.261 µs |
| diffusiongemma | 64K | 7839.222 µs | 6535.634 µs | 4947.419 µs |
| diffusiongemma | 128K | 15317.963 µs | 12650.77 µs | 9693.941 µs |

Each cycle comprises one refresh and three held calls. Graph replay recorded zero captures or compiles. The shortlist reference stays a systems ablation after its 2.09 pp RULER95 loss.
[Replay receipt](../../microbench/attempt002/microbench_receipt.json)

## 2. Study 1A value integration

Retire relative LOTO. Retain ordinary shortlist reranking at α=0.3 with optional self-reference.
[Value comparison and selector decision](../../study1a_value/attempt002/value_selection.json)

| Setting | Arm | Official score | Physical skip | N | N/C | T | Parse failures | Clean W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ruler4k 95% | `exact_mass_b` | 70.94 | 94.96% | 1301 | 4.078 | 5687 | — | 2.224 s |
| ruler4k 95% | `exact_mass_2b` | 80.28 | 91.69% | 1160 | 3.659 | 5708 | — | 2.112 s |
| ruler4k 95% | `val_norm_mass` | 74.67 | 94.97% | 1265 | 3.978 | 5650 | — | 2.300 s |
| ruler4k 95% | `bvsa_shortlist_2b_alpha0` | 74.24 | 94.99% | 1369 | 4.278 | 5842 | — | 2.411 s |
| ruler4k 95% | `bvsa_shortlist_2b_alpha3` | 74.24 | 94.99% | 1369 | 4.278 | 5842 | — | 2.394 s |
| ruler4k 95% | `bvsa_shortlist_2b_alpha5` | 72.73 | 95.01% | 1340 | 4.227 | 5711 | — | 2.365 s |
| ruler4k 97% | `exact_mass_b` | 44.64 | 96.61% | 1786 | 5.953 | 5162 | — | 2.712 s |
| ruler4k 97% | `exact_mass_2b` | 72.47 | 94.94% | 1294 | 4.056 | 5695 | — | 2.285 s |
| ruler4k 97% | `val_norm_mass` | 52.01 | 96.60% | 1707 | 5.767 | 4978 | — | 2.596 s |
| ruler4k 97% | `bvsa_shortlist_2b_alpha0` | 54.33 | 96.58% | 2008 | 6.217 | 5848 | — | 2.880 s |
| ruler4k 97% | `bvsa_shortlist_2b_alpha3` | 54.33 | 96.58% | 2008 | 6.217 | 5848 | — | 2.891 s |
| ruler4k 97% | `bvsa_shortlist_2b_alpha5` | 54.33 | 96.58% | 2008 | 6.217 | 5848 | — | 2.868 s |
| humaneval 50% | `exact_mass_b` | 67.07 | 45.68% | 5408 | 4.069 | 37364 | 13 | 4.507 s |
| humaneval 50% | `exact_mass_2b` | 81.10 | 7.38% | 4853 | 3.442 | 40022 | 2 | 4.074 s |
| humaneval 50% | `val_norm_mass` | 62.80 | 46.03% | 6744 | 4.729 | 40311 | 18 | 5.494 s |
| humaneval 50% | `bvsa_shortlist_2b_alpha0` | 73.78 | 45.72% | 6627 | 4.490 | 41925 | 13 | 5.526 s |
| humaneval 50% | `bvsa_shortlist_2b_alpha3` | 74.39 | 45.64% | 6612 | 4.489 | 41824 | 13 | 5.559 s |
| humaneval 50% | `bvsa_shortlist_2b_alpha5` | 73.17 | 45.80% | 6536 | 4.449 | 41718 | 8 | 5.471 s |
| humaneval 70% | `exact_mass_b` | 37.20 | 58.66% | 5091 | 4.607 | 30245 | 54 | 4.055 s |
| humaneval 70% | `exact_mass_2b` | 82.93 | 37.66% | 4984 | 3.550 | 39661 | 2 | 4.284 s |
| humaneval 70% | `val_norm_mass` | 29.27 | 57.88% | 5579 | 5.147 | 29494 | 58 | 4.581 s |
| humaneval 70% | `bvsa_shortlist_2b_alpha0` | 46.34 | 59.08% | 6766 | 5.400 | 34725 | 39 | 5.423 s |
| humaneval 70% | `bvsa_shortlist_2b_alpha3` | 46.34 | 59.13% | 6778 | 5.409 | 34714 | 39 | 5.486 s |
| humaneval 70% | `bvsa_shortlist_2b_alpha5` | 47.56 | 59.04% | 6724 | 5.341 | 35009 | 36 | 5.428 s |
| ruler4k 95% | `bvsa_loto_2b` | 67.53 | 94.97% | 1367 | 4.312 | 5632 | — | 2.379 s |
| ruler4k 95% | `bvsa_loto_2b_selfref` | 72.05 | 94.95% | 1348 | 4.252 | 5638 | — | 2.392 s |
| ruler4k 97% | `bvsa_loto_2b` | 11.15 | 96.57% | 1620 | 6.807 | 2981 | — | 2.504 s |
| ruler4k 97% | `bvsa_loto_2b_selfref` | 9.04 | 96.57% | 1546 | 6.635 | 2835 | — | 2.466 s |
| humaneval 50% | `bvsa_loto_2b` | 38.41 | 45.57% | 4897 | 4.408 | 30202 | 43 | 4.140 s |
| humaneval 70% | `bvsa_loto_2b` | 10.37 | 56.45% | 4472 | 5.831 | 19038 | 89 | 3.588 s |

## 3. Study 1B coarse budgets

D-025 locked dense-reference `bvsa_unified` with a length law, nonzero long-prefix layer quotas and tightly bounded probability-based head quotas.
[Full physical-work matrix](../../study1b_budgets/attempt005/matrix.csv)

| Setting | Arm | Official score | Physical skip | N | N/C | T | Parse failures | Clean W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ruler4k 95% | `bvsa_unified` | 79.96 | 94.96% | 1203 | 3.771 | 5780 | — | 2.165 s |
| ruler4k 97% | `bvsa_unified` | 60.79 | 96.61% | 1637 | 5.421 | 5095 | — | 2.518 s |
| humaneval 50% | `bvsa_unified` | 78.05 | 48.89% | 4703 | 3.448 | 38483 | 3 | 4.192 s |
| humaneval 70% | `bvsa_unified` | 36.59 | 62.16% | 7031 | 6.056 | 31867 | 55 | 5.454 s |
| ruler4k 95% | `bvsa_unified_selfref` | 77.87 | 94.95% | 1276 | 3.987 | 5850 | — | 2.285 s |
| ruler4k 97% | `bvsa_unified_selfref` | 60.55 | 96.62% | 2047 | 6.498 | 5599 | — | 2.966 s |
| humaneval 50% | `bvsa_unified` | 75.61 | 49.56% | 4601 | 3.416 | 37989 | 5 | 4.076 s |

The work-match cell scored 124/164 at 49.56% skip and 0.954× all-kept N/C. The carried effective skip was 0.928571.

The work-match result missed the 126/164 advance target. D-025's explicit pause boundary was below 124/164, so the frozen evaluation proceeded.

| Setting | Single axis | Physical skip | Work gap vs. uniform | Score delta | N/C ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| ruler4k 95% | `alloc_length` | 94.96% | -0.03 pp | +0.00 pp | 0.986× |
| ruler4k 95% | `alloc_step` | 94.58% | -0.41 pp | +1.56 pp | 0.914× |
| ruler4k 95% | `alloc_layer` | 95.00% | +0.01 pp | +0.15 pp | 1.021× |
| ruler4k 95% | `alloc_head_calibrated` | 95.02% | +0.02 pp | +2.33 pp | 0.890× |
| ruler4k 97% | `alloc_length` | 96.58% | +0.00 pp | +0.00 pp | 1.000× |
| ruler4k 97% | `alloc_step` | 96.67% | +0.09 pp | -22.49 pp | 1.206× |
| ruler4k 97% | `alloc_layer` | 96.61% | +0.03 pp | -2.68 pp | 0.914× |
| ruler4k 97% | `alloc_head_calibrated` | 96.61% | +0.03 pp | +6.46 pp | 0.872× |
| humaneval 50% | `alloc_length` | 41.95% | -7.55 pp | +8.54 pp | 0.742× |
| humaneval 50% | `alloc_step` | 50.19% | +0.69 pp | -34.76 pp | 1.391× |
| humaneval 50% | `alloc_layer` | 49.80% | +0.30 pp | -14.02 pp | 0.929× |
| humaneval 50% | `alloc_head_calibrated` | 49.95% | +0.45 pp | -7.32 pp | 0.942× |
| humaneval 70% | `alloc_length` | 62.92% | +0.00 pp | +0.00 pp | 1.000× |
| humaneval 70% | `alloc_step` | 68.02% | +5.10 pp | -18.29 pp | 1.237× |
| humaneval 70% | `alloc_layer` | 63.24% | +0.32 pp | -4.88 pp | 1.014× |
| humaneval 70% | `alloc_head_calibrated` | 63.10% | +0.18 pp | -6.10 pp | 0.860× |

The single-axis study selected no standalone axis. D-024 uses length, safe layer allocation and tight head bounds together. The operator panel measures the held-call cost of uneven work across heads.

### Attention-Sink & Previous-Canvas Anchor Verdict

- `anchor_sink0_uncond` -11.78 pp score, -0.03 pp skip gap, and 1.158× N/C.
- `anchor_prev_even` -3.90 pp score, -0.01 pp skip gap, and 1.071× N/C.
- `anchor_cond_gated` -14.21 pp score, -0.03 pp skip gap, and 1.184× N/C.
- `anchor_prev_even_cond` -6.71 pp score, -0.27 pp skip gap, and 1.086× N/C.
- `anchor_sink0_cond` -3.05 pp score, -0.25 pp skip gap, and 1.015× N/C.

[Same-state retention](../../study1a_value/attempt002/anchor_retention_diag.json) · [Paired counterfactuals](../../study1b_budgets/attempt002/paired_comparisons.json)

Drop explicit Tile 0 and even-boundary previous-canvas forcing. Each intervention reduced the observed score, and the relative LOTO variant increased Tile 0 retention while degrading retrieval.

## 4. Study 1C refresh timing

The selected clock is `refresh_r4`.
[Refresh comparison](../../study1c_refresh/attempt001/matrix.csv)

| Setting | Arm | Official score | Physical skip | N | N/C | T | Parse failures | Clean W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ruler4k 95% | `bvsa_unified` | 79.96 | 94.96% | 1203 | 3.771 | 5780 | — | 2.165 s |
| ruler4k 95% | `refresh_oneshot` | 79.69 | 94.97% | 1246 | 3.906 | 5775 | — | 2.246 s |
| ruler4k 95% | `refresh_progress_025` | 81.13 | 94.97% | 1227 | 3.846 | 5773 | — | 2.322 s |
| ruler4k 95% | `refresh_progress_035` | 80.49 | 94.97% | 1259 | 3.947 | 5768 | — | 2.299 s |
| ruler4k 97% | `bvsa_unified` | 60.79 | 96.61% | 1637 | 5.421 | 5095 | — | 2.518 s |
| ruler4k 97% | `refresh_oneshot` | 53.59 | 96.60% | 1853 | 6.239 | 4975 | — | 2.699 s |
| ruler4k 97% | `refresh_progress_025` | 61.04 | 96.60% | 1828 | 5.822 | 5454 | — | 2.821 s |
| ruler4k 97% | `refresh_progress_035` | 61.78 | 96.59% | 1766 | 5.809 | 5197 | — | 2.652 s |
| humaneval 50% | `bvsa_unified` | 75.61 | 49.56% | 4601 | 3.416 | 37989 | 5 | 4.076 s |
| humaneval 50% | `refresh_oneshot` | 75.00 | 50.29% | 4663 | 3.467 | 38133 | 3 | 4.001 s |
| humaneval 50% | `refresh_progress_025` | 75.00 | 49.75% | 4602 | 3.414 | 37996 | 8 | 4.209 s |
| humaneval 50% | `refresh_progress_035` | 76.83 | 50.60% | 4703 | 3.499 | 37878 | 10 | 4.199 s |

## 5. Study 1D frozen verification

[Frozen specification](frozen_method_spec.json) · [Matrix](gate1_matrix.csv) · [Paired comparisons](paired_comparisons.json) · [Gate 3 readiness](gate3_readiness.md)

| Setting | Arm | Official score | Physical skip | N | N/C | T | Parse failures | Clean W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ruler4k/70/bvsa_fulld | `bvsa_fulld` | 81.71 | 69.11% | 1179 | 3.719 | 5775 | — | 2.176 s |
| ruler32k/90%/bvsa_fulld | `bvsa_fulld` | 89.10 | 89.92% | 194 | 3.880 | 755 | — | 8.463 s |
| ruler32k/95%/bvsa_fulld | `bvsa_fulld` | 82.95 | 94.89% | 200 | 4.000 | 771 | — | 8.604 s |
| ruler32k/97%/bvsa_fulld | `bvsa_fulld` | 81.41 | 96.88% | 194 | 3.880 | 757 | — | 8.506 s |
| ruler4k/95/bvsa_fulld | `bvsa_unified` | 79.96 | 94.96% | 1203 | 3.771 | 5780 | — | 2.165 s |
| ruler4k/97/bvsa_fulld | `bvsa_unified` | 60.79 | 96.61% | 1637 | 5.421 | 5095 | — | 2.518 s |
| humaneval/50/bvsa_fulld | `bvsa_unified` | 75.61 | 49.56% | 4601 | 3.416 | 37989 | 5 | 4.076 s |
| humaneval/70/bvsa_fulld | `bvsa_unified` | 36.59 | 62.16% | 7031 | 6.056 | 31867 | 55 | 5.454 s |
| graphwalks45k_exposed/b64/bvsa_fulld | `gate1_bvsa_shortlist_2b` | 35.21 | 92.61% | 22009 | 16.548 | 335208 | 6 | 53.119 s |
| graphwalks45k_exposed/b256/bvsa_fulld | `gate1_bvsa_shortlist_2b` | 46.17 | 72.40% | 19574 | 18.536 | 264780 | 5 | 63.507 s |
| humaneval/s50/bvsa_fulld | `gate1_bvsa_shortlist_2b` | 95.73 | 51.16% | 8310 | 8.260 | 194716 | 3 | 1.444 s |
| humaneval/s70/bvsa_fulld | `gate1_bvsa_shortlist_2b` | 95.73 | 60.15% | 8553 | 8.909 | 182293 | 3 | 1.458 s |

| Setting | Reference | Candidate − reference | Paired 95% CI | N/C ratio |
| --- | --- | ---: | ---: | ---: |
| graphwalks45k_exposed/b256 | `allkept_fa4` | -6.88 pp | [-27.10, +13.23] pp | 1.241× |
| graphwalks45k_exposed/b256 | `dense_full` | -6.88 pp | [-27.10, +13.23] pp | 1.241× |
| graphwalks45k_exposed/b256 | `exact_mass_2b` | -1.28 pp | [-20.22, +18.72] pp | 1.641× |
| graphwalks45k_exposed/b256 | `exact_mass_b` | -2.13 pp | [-33.91, +31.16] pp | 1.324× |
| graphwalks45k_exposed/b64 | `allkept_fa4` | -17.84 pp | [-46.89, +10.30] pp | 1.108× |
| graphwalks45k_exposed/b64 | `dense_full` | -17.84 pp | [-46.89, +10.30] pp | 1.108× |
| graphwalks45k_exposed/b64 | `exact_mass_2b` | -12.91 pp | [-32.91, +1.84] pp | 1.653× |
| graphwalks45k_exposed/b64 | `exact_mass_b` | +22.08 pp | [+4.61, +44.76] pp | 1.511× |
| humaneval/50 | `allkept_fa4` | -8.54 pp | [-14.02, -3.05] pp | 0.954× |
| humaneval/50 | `blasst_cti` | -2.44 pp | [-7.93, +3.05] pp | 0.992× |
| humaneval/50 | `exact_mass_2b` | -5.49 pp | [-11.59, +0.61] pp | 0.992× |
| humaneval/50 | `exact_mass_b` | +8.54 pp | [+0.61, +16.46] pp | 0.839× |
| humaneval/50 | `mage_sparse_s0` | +22.56 pp | [+13.41, +31.71] pp | 0.772× |
| humaneval/50 | `mass` | +25.00 pp | [+15.85, +34.15] pp | 0.728× |
| humaneval/50 | `native_dense` | -10.37 pp | [-16.46, -4.27] pp | 1.017× |
| humaneval/50 | `sparse_d` | +0.61 pp | [-7.32, +8.54] pp | 0.993× |
| humaneval/50 | `step_dllm` | +13.41 pp | [+4.88, +21.95] pp | 0.784× |
| humaneval/50 | `step_dllm_dense_anchor` | -1.83 pp | [-8.54, +4.88] pp | 0.903× |
| humaneval/50 | `v2_cti` | +3.05 pp | [-2.44, +8.54] pp | 1.018× |
| humaneval/70 | `allkept_fa4` | -47.56 pp | [-55.49, -39.63] pp | 1.691× |
| humaneval/70 | `blasst_cti` | -41.46 pp | [-50.00, -32.93] pp | 1.759× |
| humaneval/70 | `exact_mass_2b` | -46.34 pp | [-54.27, -38.41] pp | 1.706× |
| humaneval/70 | `exact_mass_b` | -0.61 pp | [-9.15, +8.54] pp | 1.314× |
| humaneval/70 | `mage_sparse_s0` | +17.68 pp | [+9.76, +26.22] pp | 1.078× |
| humaneval/70 | `mass` | -14.02 pp | [-24.39, -3.66] pp | 1.291× |
| humaneval/70 | `native_dense` | -49.39 pp | [-57.32, -41.46] pp | 1.804× |
| humaneval/70 | `sparse_d` | -23.17 pp | [-31.71, -14.63] pp | 1.634× |
| humaneval/70 | `step_dllm` | +3.05 pp | [-5.49, +11.59] pp | 1.166× |
| humaneval/70 | `step_dllm_dense_anchor` | -31.71 pp | [-40.85, -22.56] pp | 1.701× |
| humaneval/70 | `v2_cti` | -35.98 pp | [-44.51, -27.44] pp | 1.805× |
| humaneval/s50 | `allkept_fa4` | +1.22 pp | [-1.83, +4.88] pp | 1.076× |
| humaneval/s50 | `dense_full` | +1.22 pp | [-1.83, +4.88] pp | 1.076× |
| humaneval/s50 | `exact_mass_2b` | +1.22 pp | [-1.83, +4.88] pp | 1.017× |
| humaneval/s70 | `allkept_fa4` | +1.22 pp | [-2.44, +4.88] pp | 1.161× |
| humaneval/s70 | `dense_full` | +1.22 pp | [-2.44, +4.88] pp | 1.161× |
| humaneval/s70 | `exact_mass_2b` | -0.61 pp | [-4.27, +3.05] pp | 1.080× |
| ruler32k/90% | `allkept_fa4` | -1.15 pp | [-2.31, +0.00] pp | 0.951× |
| ruler32k/90% | `exact_mass_2b` | -0.38 pp | [-0.77, +0.00] pp | 0.990× |
| ruler32k/90% | `exact_mass_b` | -1.15 pp | [-3.08, +0.77] pp | 1.043× |
| ruler32k/95% | `allkept_fa4` | -7.31 pp | [-15.00, +0.38] pp | 0.981× |
| ruler32k/95% | `exact_mass_2b` | -7.31 pp | [-15.00, +0.38] pp | 1.064× |
| ruler32k/95% | `exact_mass_b` | +1.15 pp | [-5.00, +7.31] pp | 0.962× |
| ruler32k/97% | `allkept_fa4` | -8.85 pp | [-16.54, -1.15] pp | 0.951× |
| ruler32k/97% | `exact_mass_2b` | -6.15 pp | [-13.85, +1.54] pp | 0.975× |
| ruler32k/97% | `exact_mass_b` | -1.92 pp | [-6.92, +3.08] pp | 0.946× |
| ruler4k/70 | `allkept_fa4` | +0.08 pp | [-2.00, +2.23] pp | 0.992× |
| ruler4k/70 | `blasst_cti` | +0.31 pp | [-1.77, +2.38] pp | 1.009× |
| ruler4k/70 | `cumulative_d128` | +0.18 pp | [-2.05, +2.41] pp | 1.026× |
| ruler4k/70 | `mage_sparse_s0` | -0.08 pp | [-2.38, +2.23] pp | 1.039× |
| ruler4k/70 | `mass` | -0.82 pp | [-2.74, +0.74] pp | 1.042× |
| ruler4k/70 | `risa_plan` | -1.28 pp | [-3.85, +0.79] pp | 1.021× |
| ruler4k/70 | `sparse_d` | -0.15 pp | [-2.31, +2.00] pp | 1.008× |
| ruler4k/70 | `step_dllm` | -0.69 pp | [-3.46, +1.85] pp | 0.998× |
| ruler4k/70 | `v2_cti` | +0.31 pp | [-1.85, +2.46] pp | 1.016× |
| ruler4k/95 | `allkept_fa4` | -1.67 pp | [-4.82, +1.47] pp | 1.006× |
| ruler4k/95 | `blasst_cti` | -0.40 pp | [-2.86, +2.09] pp | 0.993× |
| ruler4k/95 | `cumulative_d128` | -0.38 pp | [-2.99, +2.28] pp | 0.932× |
| ruler4k/95 | `exact_mass_2b` | -0.32 pp | [-3.55, +3.06] pp | 1.031× |
| ruler4k/95 | `exact_mass_b` | +9.03 pp | [+4.27, +13.68] pp | 0.925× |
| ruler4k/95 | `mage_sparse_s0` | +5.55 pp | [+0.97, +10.17] pp | 0.983× |
| ruler4k/95 | `mass` | +5.76 pp | [+1.42, +10.12] pp | 0.944× |
| ruler4k/95 | `risa_plan` | +5.55 pp | [+0.97, +10.17] pp | 0.983× |
| ruler4k/95 | `sparse_d` | +1.47 pp | [-2.15, +5.28] pp | 1.004× |
| ruler4k/95 | `step_dllm` | +8.97 pp | [+4.63, +13.67] pp | 0.854× |
| ruler4k/95 | `v2_cti` | -1.63 pp | [-4.26, +0.63] pp | 1.004× |
| ruler4k/97 | `allkept_fa4` | -20.83 pp | [-27.17, -14.73] pp | 1.446× |
| ruler4k/97 | `blasst_cti` | +33.87 pp | [+26.91, +40.54] pp | 1.019× |
| ruler4k/97 | `cumulative_d128` | +2.79 pp | [-4.99, +10.54] pp | 0.674× |
| ruler4k/97 | `exact_mass_2b` | -11.68 pp | [-18.92, -4.78] pp | 1.336× |
| ruler4k/97 | `exact_mass_b` | +16.15 pp | [+7.81, +24.32] pp | 0.911× |
| ruler4k/97 | `mage_sparse_s0` | +41.08 pp | [+33.50, +48.40] pp | 0.744× |
| ruler4k/97 | `mass` | +26.92 pp | [+17.88, +35.69] pp | 0.696× |
| ruler4k/97 | `risa_plan` | +41.08 pp | [+33.50, +48.40] pp | 0.744× |
| ruler4k/97 | `sparse_d` | +13.20 pp | [+4.55, +21.49] pp | 1.037× |
| ruler4k/97 | `step_dllm` | +8.53 pp | [+1.08, +15.88] pp | 1.090× |
| ruler4k/97 | `v2_cti` | +8.03 pp | [+0.22, +15.74] pp | 0.984× |

The sealed Gate 0 cells provide RULER4K 70% controls. No qualified Exact Mass @ 2B 70% control was available for reuse under D-025's one new cell limit.
GraphWalks historical Exact Mass runs are accuracy-only. Clean timing controls use the same exposed 15 prompts and native FA4 fixes as the frozen candidate.

An early-EOS failure is a paired regression in which the candidate ends at least one canvas earlier, scores zero, and the dense or all-kept control scores above zero.

| Go/No-Go criterion | Outcome |
| --- | --- |
| RULER high-sparsity dominance | Fail |
| HumanEval beats BLASST-CTI at matched skip | Fail |
| N/C ≤ 1.03× all-kept or native dense and zero early-EOS failures | Fail |
| Exact Mass @ 2B accuracy and measured overhead | Fail |
| DiffusionGemma transfer with no per-task retuning | Fail |

At RULER4K 95%, the frozen candidate scored -0.40 pp against BLASST-CTI. At HumanEval 50%, its score delta against BLASST-CTI was -2.44 pp. RULER4K 97% used 1.446× all-kept calls per canvas. Dense-reference r4 matched or beat Exact Mass @ 2B latency in 0/8 operator geometries.

D-025 authorized the frozen verification. The scorecard applies the Gate 1 handoff criteria to those frozen measurements.
