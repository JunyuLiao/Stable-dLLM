# Gate 2S-2 summary tables

All numbers are generated from `accuracy_summaries.json`, `paired_stats.json`, `effkv_vs_e2e_correlation.json` and `../../stage4_e2e/attempt001/dg_e2e.json`.

## dg_ruler32k (unseen; common items 130 / planned 130)

| arm | setting | acc | n | N/C | T | EffKV/call | EffKV/canvas | skip | 5G ms/step | 5G ms/canvas | full ms/canvas | retries(emul) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense_full_fix51994` | control | 89.83 | 130 | 2.4 | 27 | 1.000 | 2.43 | - | 4.780 | 11.6 | 61.7 | 0 |
| `dense_piecewise` | control | 89.83 | 130 | 2.4 | 27 | 1.000 | 2.43 | - | 4.780 | 11.6 | 61.7 | 0 |
| `allkept_fa4` | control | 89.83 | 130 | 2.4 | 27 | 1.000 | 2.43 | 0.000 | 4.793 | 11.7 | 61.8 | 0 |
| `em:2` | in_house | 91.01 | 130 | 2.4 | 26 | 0.330 | 0.80 | 0.908 | 1.673 | 4.1 | 54.1 | 0 |
| `geo:2:disc=fast@90` | in_house | 89.01 | 130 | 2.5 | 27 | 0.218 | 0.53 | 0.899 | 1.895 | 4.7 | 55.2 | 0 |
| `geo:2:disc=fast@95` | in_house | 91.54 | 130 | 2.4 | 25 | 0.168 | 0.41 | 0.949 | 1.502 | 3.6 | 53.5 | 0 |
| `sota:allkept_exact` | control | 88.26 | 130 | 2.5 | 28 | 1.000 | 2.52 | 0.000 | 4.780 | 12.0 | 63.8 | 0 |
| `sota:sparse_d@nom95` | matched_budget | 85.49 | 130 | 2.6 | 27 | 0.423 | 1.08 | 0.577 | 2.142 | 5.5 | 58.1 | 0 |
| `sota:flashblock_sparsed@nom95` | matched_budget | 82.55 | 130 | 3.7 | 26 | 0.308 | 1.14 | 0.692 | 1.623 | 6.0 | 81.9 | 0 |
| `sota:mage@nom95` | matched_budget | 88.38 | 130 | 2.5 | 28 | 0.436 | 1.07 | 0.564 | 2.199 | 5.4 | 56.1 | 0 |
| `sota:step_dllm@nom95` | matched_budget | 86.60 | 130 | 2.9 | 27 | 0.454 | 1.30 | 0.546 | 2.269 | 6.5 | 65.4 | 0 |
| `sota:risa@nom95` | matched_budget | 71.19 | 130 | 4.2 | 26 | 0.280 | 1.17 | 0.720 | 1.424 | 6.0 | 92.0 | 0 |
| `sota:blasst@cal95` | matched_budget | 90.00 | 130 | 2.4 | 25 | 0.534 | 1.27 | 0.932 | 2.481 | 5.9 | 54.7 | 0 |
| `sota:mage@paper_k1024` | paper_best | 87.69 | 130 | 2.5 | 27 | 0.424 | 1.06 | 0.576 | 2.145 | 5.4 | 56.9 | 0 |
| `sota:mage@paper_k1024_d5` | paper_best | 86.73 | 130 | 2.5 | 27 | 0.543 | 1.34 | 0.457 | 2.688 | 6.7 | 57.6 | 0 |
| `sota:mage@paper_k512_d5` | paper_best | 87.46 | 130 | 2.6 | 27 | 0.526 | 1.34 | 0.474 | 2.608 | 6.7 | 59.2 | 0 |
| `sota:sparse_d@paper_r30` | paper_best | 89.55 | 130 | 2.5 | 27 | 0.581 | 1.46 | 0.419 | 2.815 | 7.1 | 58.6 | 0 |
| `sota:flashblock_sparsed@paper_r30` | paper_best | 86.91 | 130 | 2.9 | 27 | 0.540 | 1.59 | 0.460 | 2.624 | 7.7 | 68.2 | 0 |
| `sota:flashblock@tau2` | paper_best | 90.17 | 130 | 2.4 | 28 | 1.000 | 2.42 | 0.000 | 4.780 | 11.6 | 61.3 | 0 |
| `sota:step_dllm@paper_d4` | paper_best | 87.49 | 130 | 2.6 | 27 | 0.587 | 1.55 | 0.413 | 2.864 | 7.6 | 61.8 | 0 |
| `sota:risa@paper_def` | paper_best | 88.60 | 130 | 2.5 | 28 | 0.563 | 1.41 | 0.437 | 2.723 | 6.8 | 58.2 | 0 |
| `sota:blasst@paper_cal70` | paper_best | 90.00 | 130 | 2.4 | 25 | 0.534 | 1.27 | 0.932 | 2.481 | 5.9 | 54.7 | 0 |

## dg_ruler128k (unseen; common items 65 / planned 65)

| arm | setting | acc | n | N/C | T | EffKV/call | EffKV/canvas | skip | 5G ms/step | 5G ms/canvas | full ms/canvas | retries(emul) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense_full_fix51994` | control | 88.00 | 65 | 3.0 | 28 | 1.000 | 3.02 | - | 17.892 | 54.0 | 116.0 | 0 |
| `dense_piecewise` | control | 88.00 | 65 | 3.0 | 28 | 1.000 | 3.02 | - | 17.892 | 54.0 | 116.0 | 0 |
| `allkept_fa4` | control | 88.00 | 65 | 3.0 | 28 | 1.000 | 3.02 | 0.000 | 17.991 | 54.2 | 116.3 | 0 |
| `em:2` | in_house | 89.41 | 65 | 2.9 | 26 | 0.316 | 0.92 | 0.902 | 5.520 | 16.1 | 76.1 | 0 |
| `geo:2:disc=fast@90` | in_house | 88.41 | 65 | 2.9 | 27 | 0.208 | 0.61 | 0.900 | 6.092 | 17.8 | 77.9 | 0 |
| `geo:2:disc=fast@95` | in_house | 85.41 | 65 | 2.8 | 27 | 0.160 | 0.46 | 0.950 | 4.063 | 11.6 | 70.1 | 0 |
| `sota:allkept_exact` | control | 86.38 | 65 | 3.2 | 27 | 1.000 | 3.17 | 0.000 | 17.892 | 56.7 | 121.9 | 0 |
| `sota:sparse_d@nom95` | matched_budget | 85.03 | 65 | 3.2 | 27 | 0.350 | 1.11 | 0.650 | 6.477 | 20.5 | 85.5 | 0 |
| `sota:flashblock_sparsed@nom95` | matched_budget | 76.49 | 65 | 4.8 | 27 | 0.249 | 1.19 | 0.751 | 4.691 | 22.4 | 120.7 | 0 |
| `sota:mage@nom95` | matched_budget | 85.56 | 65 | 3.1 | 27 | 0.354 | 1.11 | 0.646 | 6.536 | 20.4 | 84.7 | 0 |
| `sota:step_dllm@nom95` | matched_budget | 82.23 | 65 | 4.8 | 27 | 0.359 | 1.71 | 0.641 | 6.629 | 31.6 | 129.5 | 0 |
| `sota:risa@nom95` | matched_budget | 71.41 | 65 | 3.9 | 28 | 0.291 | 1.15 | 0.709 | 5.222 | 20.6 | 101.8 | 0 |
| `sota:blasst@cal95` | matched_budget | 83.72 | 65 | 2.9 | 26 | 0.512 | 1.49 | 0.975 | 8.321 | 24.1 | 83.8 | 0 |
| `sota:mage@paper_k1024` | paper_best | 84.41 | 65 | 2.9 | 26 | 0.346 | 1.02 | 0.654 | 6.343 | 18.7 | 79.3 | 0 |
| `sota:mage@paper_k1024_d5` | paper_best | 86.77 | 65 | 3.0 | 26 | 0.470 | 1.42 | 0.530 | 8.532 | 25.8 | 88.0 | 0 |
| `sota:mage@paper_k512_d5` | paper_best | 80.41 | 65 | 3.0 | 27 | 0.466 | 1.42 | 0.534 | 8.454 | 25.8 | 88.4 | 0 |
| `sota:sparse_d@paper_r30` | paper_best | 83.38 | 65 | 3.6 | 27 | 0.492 | 1.79 | 0.508 | 8.842 | 32.2 | 107.0 | 0 |
| `sota:flashblock_sparsed@paper_r30` | paper_best | 82.08 | 65 | 4.5 | 27 | 0.455 | 2.05 | 0.545 | 8.175 | 36.9 | 129.8 | 0 |
| `sota:flashblock@tau2` | paper_best | 86.38 | 65 | 3.1 | 27 | 1.000 | 3.13 | 0.000 | 17.892 | 56.0 | 120.4 | 0 |
| `sota:step_dllm@paper_d4` | paper_best | 84.85 | 65 | 4.5 | 27 | 0.519 | 2.32 | 0.481 | 9.360 | 41.9 | 134.0 | 0 |
| `sota:risa@paper_def` | paper_best | 69.79 | 65 | 4.0 | 27 | 0.298 | 1.20 | 0.702 | 5.379 | 21.7 | 104.6 | 0 |
| `sota:blasst@paper_cal70` | paper_best | 88.08 | 65 | 2.8 | 26 | 0.571 | 1.59 | 0.858 | 9.547 | 26.5 | 83.6 | 0 |

## dg_gw90k (unseen; common items 26 / planned 26)

| arm | setting | acc | n | N/C | T | EffKV/call | EffKV/canvas | skip | 5G ms/step | 5G ms/canvas | full ms/canvas | retries(emul) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense_full_fix51994` | control | 42.89 | 26 | 20.6 | 14962 | 1.000 | 20.64 | - | 12.661 | 261.3 | 685.8 | 0 |
| `allkept_fa4` | control | 42.89 | 26 | 20.6 | 14962 | 1.000 | 20.64 | 0.000 | 12.624 | 260.5 | 685.1 | 0 |
| `em2b_b128` | in_house | 31.85 | 26 | 16.3 | 18844 | 0.218 | 3.55 | 0.918 | 2.942 | 48.0 | 383.6 | 0 |
| `primal_b64` | in_house | 47.98 | 26 | 12.4 | 17765 | 0.114 | 1.41 | 0.956 | 2.586 | 32.1 | 287.6 | 0 |
| `primal_b128` | in_house | 37.98 | 26 | 15.0 | 16065 | 0.152 | 2.27 | 0.917 | 3.552 | 53.1 | 360.9 | 0 |

## dg_lbv2_strat60 (previously_examined_stratified_60; common items 41 / planned 60)

| arm | setting | acc | n | N/C | T | EffKV/call | EffKV/canvas | skip | 5G ms/step | 5G ms/canvas | full ms/canvas | retries(emul) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense_full_fix51994` | control | 46.34 | 41 | 21.6 | 3450 | 1.000 | 21.61 | - | - | - | - | 0 |
| `allkept_fa4` | control | 46.34 | 41 | 21.6 | 3450 | 1.000 | 21.61 | 0.000 | - | - | - | 0 |
| `em:2` | in_house | 53.66 | 41 | 19.4 | 3157 | 0.231 | 4.48 | 0.903 | - | - | - | 0 |
| `geo:2:disc=fast@90` | in_house | 36.59 | 41 | 18.0 | 2986 | 0.168 | 3.02 | 0.900 | - | - | - | 0 |
| `geo:2:disc=fast@95` | in_house | 39.02 | 41 | 18.5 | 2719 | 0.118 | 2.18 | 0.950 | - | - | - | 0 |

## C3 non-inferiority (geo vs allkept_fa4, margin -2.0 pp, Holm over 4, one-sided 0.025)

| panel | arm | delta pp | 95% CI | p (NI) | Holm p | pass |
|---|---|---|---|---|---|---|
| dg_ruler32k | `geo:2:disc=fast@90` | -0.82 | [-2.78, 0.73] | 0.1070 | 0.3210 | no |
| dg_ruler32k | `geo:2:disc=fast@95` | 1.71 | [-0.69, 4.58] | 0.0004 | 0.0016 | yes |
| dg_ruler128k | `geo:2:disc=fast@90` | 0.41 | [-3.74, 4.46] | 0.1332 | 0.3210 | no |
| dg_ruler128k | `geo:2:disc=fast@95` | -2.59 | [-7.15, 1.23] | 0.5943 | 0.5943 | no |

## dg_gw90k clean locked-clock live B=1 (26 items)

| arm | W mean s | S mean s | S/N ms | T mean | captures | compiles | retries | discarded |
|---|---|---|---|---|---|---|---|---|
| `dense_full_fix51994` | 45.39 | 41.04 | 33.23 | 14962 | 0 | 0 | 0 | 0 |
| `dense_piecewise` | 52.19 | 47.83 | 38.73 | 14962 | 0 | 0 | 0 | 0 |
| `em2b_b128` | 38.50 | 34.14 | 27.95 | 18844 | 0 | 0 | 0 | 0 |
| `primal_b64` | 31.37 | 27.01 | 30.74 | 17765 | 0 | 0 | 0 | 0 |
| `primal_b128` | 33.41 | 29.05 | 30.29 | 16065 | 0 | 0 | 0 | 0 |

| ratio | value | 95% CI | geo-mean |
|---|---|---|---|
| em2b_b128 / dense_full_fix51994 W | 0.848 | [0.550, 1.343] | 0.906 |
| em2b_b128 / dense_full_fix51994 S | 0.832 | [0.513, 1.391] | 0.889 |
| em2b_b128 / dense_piecewise W | 0.738 | [0.477, 1.176] | 0.800 |
| em2b_b128 / dense_piecewise S | 0.714 | [0.439, 1.197] | 0.766 |
| primal_b64 / dense_full_fix51994 W | 0.691 | [0.499, 0.959] | 0.810 |
| primal_b64 / dense_full_fix51994 S | 0.658 | [0.456, 0.951] | 0.786 |
| primal_b64 / dense_piecewise W | 0.601 | [0.432, 0.840] | 0.715 |
| primal_b64 / dense_piecewise S | 0.565 | [0.391, 0.820] | 0.677 |
| primal_b128 / dense_full_fix51994 W | 0.736 | [0.507, 1.062] | 0.795 |
| primal_b128 / dense_full_fix51994 S | 0.708 | [0.465, 1.070] | 0.752 |
| primal_b128 / dense_piecewise W | 0.640 | [0.438, 0.931] | 0.702 |
| primal_b128 / dense_piecewise S | 0.607 | [0.398, 0.922] | 0.647 |

## Parity

| check | identical / n |
|---|---|
| dg_ruler32k dense_piecewise == dense_full | 130 / 130 |
| dg_ruler128k dense_piecewise == dense_full | 65 / 65 |
| dg_gw90k clean dense_piecewise == audit dense_full | 26 / 26 |
| dg_gw90k clean == audit dense_full_fix51994 | 26 / 26 |
| dg_gw90k clean == audit em2b_b128 | 26 / 26 |
| dg_gw90k clean == audit primal_b64 | 26 / 26 |
| dg_gw90k clean == audit primal_b128 | 26 / 26 |
| dg_lbv2_strat60 clean dense_full_fix51994 == audit dense_full_fix51994 | 30 / 30 |
| dg_lbv2_strat60 clean dense_piecewise == audit dense_full_fix51994 | 0 / 0 |
| dg_lbv2_strat60 clean em:2 == audit em:2 | 0 / 0 |
| dg_lbv2_strat60 clean geo:2:disc=fast@90 == audit geo:2:disc=fast@90 | 0 / 0 |
| dg_lbv2_strat60 clean geo:2:disc=fast@95 == audit geo:2:disc=fast@95 | 0 / 0 |

## EffKV/canvas vs H100 ms/canvas

| panel | n arms | Spearman (5G) | Pearson (5G) | Spearman (full) | geo@95 Pareto (ms) | geo@95 Pareto (EffKV) |
|---|---|---|---|---|---|---|
| dg_ruler32k | 21 | 0.985 | 0.985 | 0.584 | yes [] | yes [] |
| dg_ruler128k | 21 | 0.993 | 0.993 | 0.780 | yes [] | yes [] |

## Mechanical go / no-go

- **C1**: PASS
- **C2**: FAIL
- **C3**: FAIL
- **C4**: FAIL
- **C5**: PASS
