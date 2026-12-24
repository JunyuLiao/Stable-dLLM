# Gate 2S-1 (D-064) summary

Protocol frozen 2026-12-15T07:13:32.046937+00:00; verdict C1 PASS, C2 FAIL, C3 FAIL, C4 PASS, C5 PASS

**Overall: NO-GO** — C2 fails: incomplete llada_humaneval, sdar_humaneval (pre-registered guard stops); C3 fails: Spearman < 0.85 at llada:4x131072 ρ = 0.769, llada:8x32768 ρ = 0.775; geo@95 dominated on (accuracy, canvas_ms) at llada:1x131072 by sota:mage@nom95, sota:sparse_d@nom90, sota:mage@nom90; llada:4x131072 (headline) by sota:mage@nom95.

## Headline per panel (headline in-house arm vs every SOTA arm)

| panel | label | headline arm | acc | EffKV/canvas | best-accuracy SOTA (acc, EffKV/canvas) | SOTA arms within CI of headline | Pareto (EffKV) undominated |
|---|---|---|---|---|---|---|---|
| llada_humaneval | previously_examined_short_context_stress_test | geo:2:disc=fast@50 | 88.71 | 2.067 | sota:mage@paper_k512_d2 (88.71, 3.284) | 9/9 | yes |
| llada_lbv2_strat100 | previously_examined_stratified_100 | geo:2:disc=fast@95 | 35.00 | 0.736 | sota:step_dllm@paper_d4 (37.00, 3.273) | 14/14 | yes |
| llada_ruler128k | unseen | geo:2:disc=fast@95 | 85.18 | 0.574 | sota:sparse_d@nom90 (87.64, 1.328) | 19/21 | yes |
| llada_ruler32k | unseen | geo:2:disc=fast@95 | 89.86 | 0.540 | sota:sparse_d@nom90 (90.36, 1.306) | 10/21 | yes |
| sdar_humaneval | previously_examined_short_context_stress_test | geo:2:disc=fast@50 | 68.89 | 6.122 | sota:mage@nom50_d2 (86.67, 4.874) | 5/9 | no |
| sdar_lbv2 | unseen | geo:2:disc=fast@95 | 43.97 | 0.529 | sota:mage@nom95 (45.69, 1.144) | 14/14 | yes |
| sdar_ruler32k | unseen | geo:2:disc=fast@95 | 64.67 | 1.252 | sota:blasst@paper_cal70 (68.23, 6.268) | 5/21 | yes |

## EffKV/canvas vs real H100 canvas_ms (headline batched cells)

- llada:4x131072: Spearman ρ = 0.769, Pearson r = 0.788 (27 arms); geo@95 undominated on (accuracy, canvas_ms): no — dominated by sota:mage@nom95
- llada:8x32768: Spearman ρ = 0.775, Pearson r = 0.820 (27 arms); geo@95 undominated on (accuracy, canvas_ms): yes
- sdar:4x32768: Spearman ρ = 0.910, Pearson r = 0.857 (27 arms); geo@95 undominated on (accuracy, canvas_ms): yes
- sdar:8x32768: Spearman ρ = 0.925, Pearson r = 0.850 (27 arms); geo@95 undominated on (accuracy, canvas_ms): yes

## Completion

Complete: sdar_ruler32k, llada_ruler32k, llada_ruler128k, sdar_lbv2, llada_lbv2_strat100.

- sdar_humaneval: all 16 arms 45/164 paired items (pre-registered guard stop)
- llada_humaneval: all 16 arms 62/164 paired items (pre-registered guard stop)

## Consumer-matched secondary analysis (labelled; not a criterion)

SOTA arms run on the exact FP32 consumer, in-house arms on BF16 FA4. DiD = (SOTA − sota:allkept_exact) − (headline geo − allkept_fa4), paired per item; counts of SOTA arms whose 95 % CI lies wholly below 0 (the SOTA selection loses more than ours), wholly above 0 (ours loses more), or spans 0:

| panel | headline geo vs allkept_fa4 [95% CI] | DiD < 0 | DiD spans 0 | DiD > 0 |
|---|---|---|---|---|
| llada_humaneval | -1.61 [-8.06, +4.84] | 0 | 9 | 0 |
| llada_lbv2_strat100 | +1.00 [-3.00, +5.00] | 0 | 14 | 0 |
| llada_ruler128k | -3.03 [-6.92, +0.21] | 1 | 20 | 0 |
| llada_ruler32k | +1.76 [-1.41, +4.99] | 12 | 9 | 0 |
| sdar_humaneval | -6.67 [-22.22, +8.89] | 1 | 8 | 0 |
| sdar_lbv2 | -0.86 [-4.31, +2.59] | 0 | 12 | 2 |
| sdar_ruler32k | -2.36 [-5.94, +1.12] | 16 | 5 | 0 |

## Official kernels (Stage 4B spot-check)

- SparseD official flex path: 1.28–12.68× our FoldedSparse at the same keep fraction (no split-KV for a 32-row query).
- MAGE released Triton kernel: 0.85–2.14× ours; faster than ours at 8x32768@0.95, 8x32768@0.9, 4x131072@0.95, 4x131072@0.9, 8x131072@0.95, 8x131072@0.9, 8x131072@0.7 — there the same-backend canvas_ms is not a lower bound for MAGE's attention kernel. Re-pricing MAGE @nom95 / @nom90 sparse-call attention at its own kernel changes geo@95 dominance in: 1x131072 sota:mage@nom90.
- FlashBlock: no kernel in the pinned official repository (web demo only).

## Labels and limits

- RULER 32K / 128K (seed 20261215) and SDAR LongBench-v2 <= 32K are unseen cohorts unblinded by Gates 2A-2 / 2A-1 and reused read-only; the LLaDA LongBench-v2 stratified 100 and HumanEval 164 are previously examined.
- SOTA accuracy uses exact FP32 algorithmic emulation of each method (gate1_15_sota, unchanged); paper-best settings come only from constructors and the external DensePrefixLayers wrapper.
- canvas_ms is a same-FA4-backend generous lower bound for every SOTA (balanced KV64 packing of its native read fraction, zero selection overhead, dense fallback at the dense step); the official-kernel spot-check reports what the released kernels achieve.
- HumanEval contexts are below the serving crossover L*: accuracy stress test only.
- RULER 4K (seed 20261215), DG GW-45K parents and DG GW-90K BFS stay sealed.
