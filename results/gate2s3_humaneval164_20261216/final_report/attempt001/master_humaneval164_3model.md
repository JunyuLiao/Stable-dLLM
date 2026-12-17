# Gate 2S-3 (D-068): 3-model HumanEval 164/164 Paper-Best Fair SOTA stress suite

> **Label:** `previously_examined_short_context_stress_test` — HumanEval n = 164 was examined in Gates 0–2S-1; all prompts are short (`L < L*`, below the serving dense-fallback crossover where production serving falls back to dense FA4). Instrumented audit pass; no timing claim. Descriptive stress test: nonsignificance is not noninferiority.

## Verdict

Mechanical **GO** (C1 PASS, C2 PASS, C3 PASS, C4 PASS, C5 PASS). H100 released at lease 7.508 h (`Default`, 0 MiB, 0 compute apps, ECC 0); SM clocks reset (`-rgc`).

- **C1: PASS**
- **C2: PASS**
- **C3: PASS**
- **C4: PASS**
- **C5: PASS**

## Headline (Pass@1, official isolated sandbox, 164/164 per arm)

- **SDAR-8B-Chat-b32:** dense `native_dense` 71.34%, `allkept_fa4` 71.34%, `sota:allkept_exact` 74.39%, `geo@50` 61.59%, `geo@35` 71.34%, `em:1@50` 56.10%, `em:2@50` 70.73%; best SOTA `sota:step_dllm@paper_short` 76.83%, worst SOTA `sota:flashblock@tau2` 39.02%.
- **LLaDA2.2-mini:** dense `native_dense` 81.71%, `allkept_fa4` 84.15%, `sota:allkept_exact` 83.54%, `geo@50` 81.71%, `geo@35` 79.88%, `em:1@50` 67.68%, `em:2@50` 80.49%; best SOTA `sota:sparse_d@paper_short` 83.54%, worst SOTA `sota:flashblock_sparsed@paper_short` 76.22%.
- **DiffusionGemma-26B-A4B-it:** dense `dense_full_fix51994` 94.51%, `allkept_fa4` 94.51%, `sota:allkept_exact` 95.73%, `geo@50` 95.73%, `geo@35` 98.17%, `em:1@50` 94.51%, `em:2@50` 94.51%; best SOTA `sota:sparse_d@paper_short` 98.17%, worst SOTA `sota:risa@nom50` 94.51%.

Integrity: item-0 bit-exact parity vs Gate 2S-1 (SDAR True, LLaDA
True; in-process re-check True /
True); SDAR RMSNorm pin active on all 19
receipts (True); DG `dense_piecewise == dense_full_fix51994` on
164/164; nonfinite layer calls
{'sdar': 0, 'llada': 0, 'dg': 0}; DG SOTA emulation allocator retries 0
(untimed), in-house retries 0. Official re-score parity on the Gate 2S-1
prefixes: SDAR True, LLaDA True.

## Full tables

**SDAR-8B-Chat-b32** — `previously_examined_short_context_stress_test` (HumanEval 164/164, `L < L*`)

| Arm | Setting | Pass@1 % | Δ vs dense pp [95% CI] | DiD vs geo@50 pp [95% CI] | N/C | T | EffKV/call | EffKV/canvas | Phys. skip | Dense-eq. req. |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `native_dense` | control | 71.34 | ref | — | 8.38 | 100 | 1.000 | 8.383 | 0.000 | 164/164 |
| `allkept_fa4` | control | 71.34 | +0.00 [-2.44, +2.44] | — | 8.43 | 97 | 1.000 | 8.425 | 0.000 | 164/164 |
| `em:1@50` | in_house | 56.10 | -15.24 [-22.56, -7.93] | — | 9.03 | 158 | 0.684 | 6.180 | 0.440 | 4/164 |
| `em:2@50` | in_house | 70.73 | -0.61 [-4.88, +3.05] | — | 8.23 | 98 | 1.016 | 8.367 | 0.096 | 37/164 |
| `geo:2:disc=fast@50` | in_house | 61.59 | -9.76 [-17.07, -2.44] | — | 8.93 | 140 | 0.622 | 5.556 | 0.436 | 4/164 |
| `geo:2:disc=fast@35` | in_house | 71.34 | +0.00 [-5.49, +5.49] | — | 8.66 | 121 | 0.791 | 6.853 | 0.266 | 4/164 |
| `sota:allkept_exact` | control | 74.39 | +3.05 [+0.61, +6.10] | — | 8.38 | 99 | 1.000 | 8.377 | 0.000 | 164/164 |
| `sota:sparse_d@paper_short` | paper_best | 70.12 | -1.22 [-7.32, +4.28] | +5.49 [-1.83, +12.80] | 8.17 | 103 | 0.647 | 5.286 | 0.353 | 0/164 |
| `sota:flashblock_sparsed@paper_short` | paper_best | 68.29 | -3.05 [-9.15, +2.44] | +3.66 [-4.27, +11.59] | 8.69 | 100 | 0.638 | 5.545 | 0.362 | 0/164 |
| `sota:flashblock@tau2` | paper_best | 39.02 | -32.32 [-40.85, -23.78] | -25.61 [-34.15, -17.07] | 9.48 | 163 | 0.499 | 4.732 | 0.501 | 0/164 |
| `sota:mage@paper_k512_d2` | paper_best | 74.39 | +3.05 [+0.61, +6.10] | +9.76 [+2.44, +17.07] | 8.33 | 99 | 0.990 | 8.247 | 0.010 | 161/164 |
| `sota:mage@nom50_d2` | matched_budget | 73.17 | +1.83 [-3.05, +6.71] | +8.54 [+0.61, +16.46] | 8.77 | 97 | 0.569 | 4.992 | 0.431 | 0/164 |
| `sota:step_dllm@paper_short` | paper_best | 76.83 | +5.49 [+0.00, +10.98] | +12.20 [+5.49, +18.90] | 8.07 | 112 | 0.739 | 5.959 | 0.261 | 0/164 |
| `sota:risa@paper_def` | paper_best | 74.39 | +3.05 [+0.61, +6.10] | +9.76 [+2.44, +17.07] | 8.38 | 99 | 1.000 | 8.377 | 0.000 | 164/164 |
| `sota:risa@nom50` | matched_budget | 74.39 | +3.05 [+0.61, +6.10] | +9.76 [+2.44, +17.07] | 8.33 | 99 | 0.998 | 8.318 | 0.002 | 160/164 |
| `sota:blasst@paper_cal50` | paper_best | 73.78 | +2.44 [-2.44, +7.32] | +9.15 [+1.22, +17.07] | 8.40 | 105 | 0.866 | 7.272 | 0.269 | 0/164 |

**LLaDA2.2-mini** — `previously_examined_short_context_stress_test` (HumanEval 164/164, `L < L*`)

| Arm | Setting | Pass@1 % | Δ vs dense pp [95% CI] | DiD vs geo@50 pp [95% CI] | N/C | T | EffKV/call | EffKV/canvas | Phys. skip | Dense-eq. req. |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `native_dense` | control | 81.71 | ref | — | 3.56 | 249 | 1.000 | 3.559 | 0.000 | 164/164 |
| `allkept_fa4` | control | 84.15 | +2.44 [+0.00, +5.49] | — | 3.58 | 249 | 1.000 | 3.581 | 0.000 | 164/164 |
| `em:1@50` | in_house | 67.68 | -14.02 [-21.34, -6.71] | — | 4.00 | 235 | 0.688 | 2.749 | 0.458 | 0/164 |
| `em:2@50` | in_house | 80.49 | -1.22 [-5.49, +3.05] | — | 3.61 | 248 | 1.076 | 3.884 | 0.072 | 7/164 |
| `geo:2:disc=fast@50` | in_house | 81.71 | +0.00 [-5.49, +5.49] | — | 3.45 | 242 | 0.618 | 2.131 | 0.457 | 0/164 |
| `geo:2:disc=fast@35` | in_house | 79.88 | -1.83 [-6.10, +2.44] | — | 3.37 | 244 | 0.793 | 2.674 | 0.283 | 0/164 |
| `sota:allkept_exact` | control | 83.54 | +1.83 [-1.83, +5.49] | — | 3.44 | 248 | 1.000 | 3.441 | 0.000 | 164/164 |
| `sota:sparse_d@paper_short` | paper_best | 83.54 | +1.83 [-3.05, +6.10] | +2.44 [-4.27, +9.76] | 3.40 | 246 | 0.662 | 2.251 | 0.338 | 0/164 |
| `sota:flashblock_sparsed@paper_short` | paper_best | 76.22 | -5.49 [-11.59, +0.00] | -4.88 [-12.80, +3.05] | 3.56 | 248 | 0.656 | 2.338 | 0.344 | 0/164 |
| `sota:flashblock@tau2` | paper_best | 79.88 | -1.83 [-5.49, +1.83] | -1.22 [-9.15, +6.11] | 3.82 | 253 | 0.743 | 2.835 | 0.257 | 39/164 |
| `sota:mage@paper_k512_d2` | paper_best | 82.32 | +0.61 [-3.66, +4.28] | +1.22 [-4.27, +6.71] | 3.45 | 248 | 0.941 | 3.250 | 0.059 | 135/164 |
| `sota:mage@nom50_d2` | matched_budget | 80.49 | -1.22 [-4.88, +2.44] | -0.61 [-7.32, +6.10] | 3.49 | 251 | 0.658 | 2.296 | 0.342 | 0/164 |
| `sota:step_dllm@paper_short` | paper_best | 76.83 | -4.88 [-9.76, +0.00] | -4.27 [-11.59, +3.05] | 3.45 | 243 | 0.747 | 2.579 | 0.253 | 0/164 |
| `sota:risa@paper_def` | paper_best | 82.32 | +0.61 [-3.66, +4.28] | +1.22 [-4.27, +6.71] | 3.42 | 247 | 0.970 | 3.317 | 0.030 | 129/164 |
| `sota:risa@nom50` | matched_budget | 81.71 | +0.00 [-4.27, +4.27] | +0.61 [-4.88, +6.10] | 3.54 | 251 | 0.931 | 3.291 | 0.069 | 117/164 |
| `sota:blasst@paper_cal50` | paper_best | 78.05 | -3.66 [-8.54, +1.22] | -3.05 [-10.37, +4.27] | 3.54 | 248 | 0.907 | 3.212 | 0.187 | 0/164 |

**DiffusionGemma-26B-A4B-it** — `previously_examined_short_context_stress_test` (HumanEval 164/164, `L < L*`)

| Arm | Setting | Pass@1 % | Δ vs dense pp [95% CI] | DiD vs geo@50 pp [95% CI] | N/C | T | EffKV/call | EffKV/canvas | Phys. skip | Dense-eq. req. |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `dense_full_fix51994` | control | 94.51 | ref | — | 7.68 | 1183 | 1.000 | 7.676 | 0.000 | 164/164 |
| `dense_piecewise` | control | 94.51 | +0.00 [+0.00, +0.00] | — | 7.68 | 1183 | 1.000 | 7.676 | 0.000 | 164/164 |
| `allkept_fa4` | control | 94.51 | +0.00 [+0.00, +0.00] | — | 7.68 | 1183 | 1.000 | 7.676 | 0.000 | 164/164 |
| `em:1@50` | in_house | 94.51 | +0.00 [-4.27, +4.27] | — | 8.33 | 1188 | 0.649 | 5.411 | 0.468 | 0/164 |
| `em:2@50` | in_house | 94.51 | +0.00 [-4.27, +4.27] | — | 8.12 | 1233 | 0.960 | 7.793 | 0.160 | 0/164 |
| `geo:2:disc=fast@50` | in_house | 95.73 | +1.22 [-2.44, +4.88] | — | 8.33 | 1185 | 0.589 | 4.908 | 0.469 | 0/164 |
| `geo:2:disc=fast@35` | in_house | 98.17 | +3.66 [+0.61, +7.32] | — | 8.26 | 1221 | 0.736 | 6.080 | 0.324 | 0/164 |
| `sota:allkept_exact` | control | 95.73 | +1.22 [-2.44, +4.88] | — | 7.86 | 1239 | 1.000 | 7.861 | 0.000 | 164/164 |
| `sota:sparse_d@paper_short` | paper_best | 98.17 | +3.66 [+0.00, +7.32] | +1.22 [-2.44, +4.88] | 8.18 | 1247 | 0.765 | 6.256 | 0.235 | 0/164 |
| `sota:flashblock_sparsed@paper_short` | paper_best | 96.34 | +1.83 [-1.83, +5.49] | -0.61 [-5.49, +3.66] | 8.85 | 1327 | 0.747 | 6.613 | 0.253 | 0/164 |
| `sota:flashblock@tau2` | paper_best | 97.56 | +3.05 [+0.00, +6.71] | +0.61 [-4.27, +5.49] | 7.86 | 1231 | 1.000 | 7.864 | 0.000 | 164/164 |
| `sota:mage@paper_k512_d5` | paper_best | 96.34 | +1.83 [-1.83, +6.10] | -0.61 [-5.49, +4.27] | 8.37 | 1251 | 0.615 | 5.146 | 0.385 | 16/164 |
| `sota:mage@nom50_d5` | matched_budget | 97.56 | +3.05 [-0.61, +7.32] | +0.61 [-3.66, +5.49] | 9.54 | 1257 | 0.646 | 6.157 | 0.354 | 0/164 |
| `sota:step_dllm@paper_short` | paper_best | 97.56 | +3.05 [+0.00, +6.10] | +0.61 [-4.27, +5.49] | 8.56 | 1267 | 0.860 | 7.357 | 0.140 | 0/164 |
| `sota:risa@paper_def` | paper_best | 95.73 | +1.22 [-2.44, +4.88] | -1.22 [-4.88, +2.44] | 8.17 | 1261 | 0.969 | 7.912 | 0.031 | 125/164 |
| `sota:risa@nom50` | matched_budget | 94.51 | +0.00 [-4.27, +4.27] | -2.44 [-6.71, +1.83] | 8.00 | 1219 | 0.928 | 7.417 | 0.072 | 125/164 |
| `sota:blasst@paper_cal50` | paper_best | 98.17 | +3.66 [+1.22, +6.71] | +1.22 [-3.05, +5.49] | 7.81 | 1216 | 0.791 | 6.174 | 0.419 | 0/164 |

## `geo@50` raw paired contrasts (item bootstrap 95% CI, exact McNemar)

### SDAR-8B-Chat-b32: `geo@50` raw paired contrasts

| Contrast | Δ pp | 95% CI | McNemar p |
|---|---:|---|---:|
| `geo:2:disc=fast@50 vs allkept_fa4` | -9.76 | [-17.07, -2.44] | 0.014 |
| `geo:2:disc=fast@50 vs native_dense` | -9.76 | [-17.07, -2.44] | 0.011 |
| `geo:2:disc=fast@50 vs em:1@50` | +5.49 | [-0.61, +12.20] | 0.136 |
| `geo:2:disc=fast@50 vs sota:allkept_exact` | -12.80 | [-20.12, -6.08] | 0.001 |
| `geo:2:disc=fast@50 vs sota:sparse_d@paper_short` | -8.54 | [-15.24, -1.83] | 0.020 |
| `geo:2:disc=fast@50 vs sota:flashblock_sparsed@paper_short` | -6.71 | [-14.02, +0.61] | 0.099 |
| `geo:2:disc=fast@50 vs sota:flashblock@tau2` | +22.56 | [+14.02, +31.10] | 0.000 |
| `geo:2:disc=fast@50 vs sota:mage@paper_k512_d2` | -12.80 | [-20.12, -6.08] | 0.001 |
| `geo:2:disc=fast@50 vs sota:mage@nom50_d2` | -11.59 | [-18.90, -4.27] | 0.003 |
| `geo:2:disc=fast@50 vs sota:step_dllm@paper_short` | -15.24 | [-21.34, -9.15] | 0.000 |
| `geo:2:disc=fast@50 vs sota:risa@paper_def` | -12.80 | [-20.12, -6.08] | 0.001 |
| `geo:2:disc=fast@50 vs sota:risa@nom50` | -12.80 | [-20.12, -6.08] | 0.001 |
| `geo:2:disc=fast@50 vs sota:blasst@paper_cal50` | -12.20 | [-19.51, -4.88] | 0.002 |

### LLaDA2.2-mini: `geo@50` raw paired contrasts

| Contrast | Δ pp | 95% CI | McNemar p |
|---|---:|---|---:|
| `geo:2:disc=fast@50 vs allkept_fa4` | -2.44 | [-7.93, +3.05] | 0.503 |
| `geo:2:disc=fast@50 vs native_dense` | +0.00 | [-5.49, +5.49] | 1.000 |
| `geo:2:disc=fast@50 vs em:1@50` | +14.02 | [+7.32, +21.34] | 0.000 |
| `geo:2:disc=fast@50 vs sota:allkept_exact` | -1.83 | [-7.32, +3.66] | 0.664 |
| `geo:2:disc=fast@50 vs sota:sparse_d@paper_short` | -1.83 | [-7.93, +3.66] | 0.678 |
| `geo:2:disc=fast@50 vs sota:flashblock_sparsed@paper_short` | +5.49 | [-1.22, +12.20] | 0.150 |
| `geo:2:disc=fast@50 vs sota:flashblock@tau2` | +1.83 | [-4.27, +7.93] | 0.690 |
| `geo:2:disc=fast@50 vs sota:mage@paper_k512_d2` | -0.61 | [-6.10, +4.88] | 1.000 |
| `geo:2:disc=fast@50 vs sota:mage@nom50_d2` | +1.22 | [-3.66, +6.10] | 0.815 |
| `geo:2:disc=fast@50 vs sota:step_dllm@paper_short` | +4.88 | [-0.61, +10.98] | 0.152 |
| `geo:2:disc=fast@50 vs sota:risa@paper_def` | -0.61 | [-6.10, +4.88] | 1.000 |
| `geo:2:disc=fast@50 vs sota:risa@nom50` | +0.00 | [-5.49, +5.49] | 1.000 |
| `geo:2:disc=fast@50 vs sota:blasst@paper_cal50` | +3.66 | [-1.83, +9.15] | 0.286 |

### DiffusionGemma-26B-A4B-it: `geo@50` raw paired contrasts

| Contrast | Δ pp | 95% CI | McNemar p |
|---|---:|---|---:|
| `geo:2:disc=fast@50 vs allkept_fa4` | +1.22 | [-2.44, +4.88] | 0.754 |
| `geo:2:disc=fast@50 vs dense_full_fix51994` | +1.22 | [-2.44, +4.88] | 0.754 |
| `geo:2:disc=fast@50 vs em:1@50` | +1.22 | [-2.44, +4.88] | 0.754 |
| `geo:2:disc=fast@50 vs sota:allkept_exact` | +0.00 | [-4.27, +4.27] | 1.000 |
| `geo:2:disc=fast@50 vs sota:sparse_d@paper_short` | -2.44 | [-4.88, -0.61] | 0.125 |
| `geo:2:disc=fast@50 vs sota:flashblock_sparsed@paper_short` | -0.61 | [-3.66, +2.44] | 1.000 |
| `geo:2:disc=fast@50 vs sota:flashblock@tau2` | -1.83 | [-5.49, +1.83] | 0.508 |
| `geo:2:disc=fast@50 vs sota:mage@paper_k512_d5` | -0.61 | [-4.27, +3.05] | 1.000 |
| `geo:2:disc=fast@50 vs sota:mage@nom50_d5` | -1.83 | [-5.49, +1.83] | 0.508 |
| `geo:2:disc=fast@50 vs sota:step_dllm@paper_short` | -1.83 | [-4.88, +1.22] | 0.453 |
| `geo:2:disc=fast@50 vs sota:risa@paper_def` | +0.00 | [-4.27, +4.27] | 1.000 |
| `geo:2:disc=fast@50 vs sota:risa@nom50` | +1.22 | [-3.05, +5.49] | 0.791 |
| `geo:2:disc=fast@50 vs sota:blasst@paper_cal50` | -2.44 | [-4.88, -0.61] | 0.125 |

## Reading guide

- *Consumer-matched DiD* `(SOTA − sota:allkept_exact) − (geo@50 − allkept_fa4)`: each family against the all-kept
  control of its own consumer (SOTA = exact FP32 emulation consumer; in-house = FA4 / ResidentPagedFA4), removing the
  consumer-numerics shift (`sota:allkept_exact − allkept_fa4`, reported in `paired_stats.json`).
- *Dense-equivalent requests*: requests on which an arm read every eligible K/V row (SOTA, exact native rows) or
  KV64 tile (in-house): e.g. MAGE `k = 512` or RISA `dense_below = 512` on prompts + outputs shorter than the
  threshold do dense work by construction.
- *EffKV* (D-062): `0.5·K + 0.5·V` native rows for SOTA; kept tiles + 0.25 (FP8 K-scan, geo) / 0.50 (BF16 K-scan,
  em) × refresh discovery tiles for in-house; dense = 1.000. A secondary hardware-agnostic traffic metric; this gate
  makes no latency claim.
- DG BLASST `c50 = 9042.07` (= `alpha·exp(beta·0.50)` on the frozen Gate 1.15 fit; the handoff text quoted 9045.80, a
  0.04 % rounding slip); effective `λ = min(1, c/L)` per request in the DG CSV inputs / `accuracy_summaries.json`.
