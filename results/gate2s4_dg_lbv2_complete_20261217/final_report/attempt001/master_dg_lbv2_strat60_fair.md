# Master table — DiffusionGemma-26B-A4B LongBench-v2 strat60 fair comparison (Gate 2S-4, D-070)

Cohort `previously_examined_stratified_60`: n = 57 items common to all 14 audit arms (19 short / 19 medium / 19 long, interleaved; the 60-item cohort is 20 / 20 / 20), `enable_thinking=True`, cap 8192, official final-channel scorer. The audit arms come from Gate 2S-2 items 0..40 (dense 0..59) plus Gate 2S-4 (in-house 41..59, SOTA 0..59). Deltas are paired item bootstrap 95% CIs (10,000 draws). This previously examined benchmark is descriptive; nonsignificance is not noninferiority. SOTA arms are an exact FP32 algorithmic emulation: their accuracy and EffKV are measured, and their 5G ms is a generous lower bound with 0 selection cost.

| arm | acc % | short | medium | long | Δ vs dense pp [95% CI] | EffKV/canvas | GLOBAL skip | 5G ms/canvas 71K | 5G ms/canvas 105K | 5G ms/canvas 122K | live W / FULL (n=30) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense_full_fix51994` | 50.88 | 63.16 | 52.63 | 36.84 | ref | 20.64 | 0.000 | 204.8 | 301.5 | 350.1 | 1 (ref) |
| `dense_piecewise` (clean30) | 50.00 | 50.00 | 60.00 | 40.00 | - | - | - | 204.8 | 301.5 | 350.1 | 1.116 [1.097, 1.131] |
| `allkept_fa4` | 50.88 | 63.16 | 52.63 | 36.84 | +0.00 [+0.00, +0.00] | 20.64 | 0.000 | 204.9 | 303.8 | 348.5 | - |
| `em:2` | 56.14 | 68.42 | 47.37 | 52.63 | +5.26 [-5.26, +15.79] | 4.17 | 0.903 | 43.2 | 62.2 | 71.9 | 0.830 [0.681, 1.022] |
| `geo:2:disc=fast@90` | 42.11 | 47.37 | 47.37 | 31.58 | -8.77 [-17.54, +0.00] | 2.89 | 0.900 | 51.0 | 69.4 | 82.1 | 0.860 [0.693, 1.075] |
| `geo:2:disc=fast@95` | 45.61 | 42.11 | 52.63 | 42.11 | -5.26 [-15.79, +5.26] | 2.20 | 0.950 | 38.3 | 52.6 | 56.1 | 0.815 [0.635, 1.084] |
| `sota:allkept_exact` | 47.37 | 52.63 | 52.63 | 36.84 | -3.51 [-14.04, +5.26] | 19.69 | 0.000 | 197.3 | 290.3 | 337.2 | - |
| `sota:mage@paper_k1024_d5` | 45.61 | 57.89 | 52.63 | 26.32 | -5.26 [-15.79, +5.26] | 5.67 | 0.758 | 61.3 | 88.3 | 101.7 | - |
| `sota:mage@nom95` | 49.12 | 52.63 | 47.37 | 47.37 | -1.75 [-10.53, +7.02] | 1.83 | 0.902 | 22.9 | 32.2 | 36.7 | - |
| `sota:sparse_d@paper_r30` | 42.11 | 57.89 | 42.11 | 26.32 | -8.77 [-19.30, +1.75] | 6.46 | 0.684 | 66.2 | 96.5 | 110.8 | - |
| `sota:flashblock_sparsed@paper_r30` | 36.84 | 47.37 | 36.84 | 26.32 | -14.04 [-28.07, +0.00] | 9.00 | 0.695 | 91.3 | 135.9 | 156.9 | - |
| `sota:flashblock@tau2` | 47.37 | 52.63 | 52.63 | 36.84 | -3.51 [-14.04, +7.02] | 21.07 | 0.000 | 211.1 | 310.6 | 360.8 | - |
| `sota:step_dllm@paper_d4` | 50.88 | 57.89 | 57.89 | 36.84 | +0.00 [-10.53, +10.53] | 10.21 | 0.580 | 104.4 | 154.0 | 178.4 | - |
| `sota:risa@paper_def` | 35.09 | 57.89 | 31.58 | 15.79 | -15.79 [-28.07, -3.51] | 3.05 | 0.857 | 34.3 | 48.6 | 56.8 | - |
| `sota:blasst@paper_cal70` | 45.61 | 57.89 | 47.37 | 31.58 | -5.26 [-17.54, +7.02] | 9.66 | 0.825 | 90.1 | 132.1 | 153.7 | - |

## In-house + dense arms on the full 60/60 cohort (20 / 20 / 20)

| arm | n | acc % | short | medium | long | EffKV/canvas | N/C |
|---|---|---|---|---|---|---|---|
| `allkept_fa4` | 60 | 50.00 | 60.00 | 50.00 | 40.00 | 20.44 | 20.44 |
| `dense_full_fix51994` | 60 | 50.00 | 60.00 | 50.00 | 40.00 | 20.44 | 20.44 |
| `em:2` | 60 | 53.33 | 65.00 | 45.00 | 50.00 | 4.16 | 17.94 |
| `geo:2:disc=fast@90` | 60 | 40.00 | 45.00 | 45.00 | 30.00 | 2.90 | 17.27 |
| `geo:2:disc=fast@95` | 60 | 43.33 | 40.00 | 50.00 | 40.00 | 2.20 | 18.69 |

### Paired deltas on 60/60 (pp, item bootstrap 95% CI)

| contrast | overall | short | medium | long |
|---|---|---|---|---|
| em:2 vs allkept_fa4 | +3.33 [-6.67, +13.33] | +5.00 [+0.00, +15.00] | -5.00 [-20.00, +10.00] | +10.00 [-15.00, +35.00] |
| em:2 vs dense_full_fix51994 | +3.33 [-6.67, +13.33] | +5.00 [+0.00, +15.00] | -5.00 [-20.00, +10.00] | +10.00 [-15.00, +35.00] |
| geo:2:disc=fast@90 vs allkept_fa4 | -10.00 [-18.33, -1.67] | -15.00 [-30.00, +0.00] | -5.00 [-15.00, +0.00] | -10.00 [-30.00, +10.00] |
| geo:2:disc=fast@90 vs dense_full_fix51994 | -10.00 [-18.33, -1.67] | -15.00 [-30.00, +0.00] | -5.00 [-15.00, +0.00] | -10.00 [-30.00, +10.00] |
| geo:2:disc=fast@90 vs em:2 | -13.33 [-25.00, -3.33] | -20.00 [-40.00, -5.00] | +0.00 [-15.00, +15.00] | -20.00 [-40.00, +0.00] |
| geo:2:disc=fast@95 vs allkept_fa4 | -6.67 [-16.67, +3.33] | -20.00 [-45.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [-20.00, +20.00] |
| geo:2:disc=fast@95 vs dense_full_fix51994 | -6.67 [-16.67, +3.33] | -20.00 [-45.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [-20.00, +20.00] |
| geo:2:disc=fast@95 vs em:2 | -10.00 [-21.67, +1.67] | -25.00 [-50.00, +0.00] | +5.00 [-10.00, +20.00] | -10.00 [-30.00, +10.00] |

## Consumer-matched DiD vs geo@95 / geo@90 (pp; positive = SOTA loses less than geo)

| SOTA arm | DiD vs geo@95 | DiD vs geo@90 |
|---|---|---|
| `sota:mage@paper_k1024_d5` | +3.51 [-10.53, +19.30] | +7.02 [-7.02, +21.05] |
| `sota:mage@nom95` | +7.02 [-7.02, +21.05] | +10.53 [-1.75, +22.81] |
| `sota:sparse_d@paper_r30` | +0.00 [-15.79, +17.54] | +3.51 [-8.77, +17.54] |
| `sota:flashblock_sparsed@paper_r30` | -5.26 [-19.30, +10.53] | -1.75 [-12.28, +8.77] |
| `sota:flashblock@tau2` | +5.26 [-8.77, +21.05] | +8.77 [-5.26, +22.81] |
| `sota:step_dllm@paper_d4` | +8.77 [-5.26, +22.81] | +12.28 [+0.00, +26.32] |
| `sota:risa@paper_def` | -7.02 [-21.05, +7.02] | -3.51 [-17.54, +8.77] |
| `sota:blasst@paper_cal70` | +3.51 [-8.77, +15.79] | +7.02 [-5.26, +19.30] |

## Mechanical go / no-go

- **C1: PASS**
- **C2: FAIL**
- **C3: PASS**
- **C4: PASS**
- **C5: PASS**

Full tables: `summary_tables.md`; statistics: `paired_stats.json`; E2E: `dg_lbv2_5global_e2e_h100.csv`.
