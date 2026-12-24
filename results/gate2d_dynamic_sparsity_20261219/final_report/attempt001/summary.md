# Gate 2D (D-081) summary: calibration-free dynamic sparsity on top of Stable-dLLM (exploratory)

**Bottom line.** No zero-calibration policy beat the fixed `geo@95` tier clearly across the three models, so a
*strong* Contribution 3 did not emerge from this study. One mechanism is a cost-neutral, suggestive improvement
worth a proper confirmation. One cost lever is real but trades accuracy for work. Everything else either failed
or did no better than the fixed tiers.

- **Cross-layer minimax (`mmx:95`, Direction 1 at layer granularity) is the clean positive.** It keeps
  `geo@95`'s total budget and re-splits it across layers once per request. The split water-fills the Call-0
  minimax curves (Theorem 3.3 applied across layers) over the discrete tiers 97 / 95 / 90 / 85. On the three
  deterministic cohorts it never lost: pooled **+1.4 [+0.1, +3.7] points (100 items) at +0.3% [-2.1, +2.6]
  EffKV/canvas**. But only 4 items differ, all in its favour (exact sign test p = 0.125). Over all 175 item
  clusters, DG included, it is +1.0 [-3.3, +5.2] (16 wins / 12 losses) at +0.2% cost. Suggestive, cost-neutral,
  not established.
- **Refresh support-shock gate (`:canary`, Direction 2 on the attention side) is a real cost lever, not a free
  win.** At the 95% tier the r = 4 discovery schedule is about half of EffKV. Re-running discovery in the other
  layers only when the first GLOBAL layer's kept support turned over by more than half cuts EffKV/canvas by
  10.5% [3.2, 16.3] (80 pairs). The accuracy cost is -3.9 [-12.1, +3.9]: about the same trade as dropping to
  `geo@97` (-3.6 [-9.4, +2.1] at -12.6%). Head to head at equal cost it is +5.1 [-4.7, +15.3] better than `geo@97`
  (65 pairs), not significantly. On SDAR it saves 22% for -2.7 [-5.8, 0.0]. On one DG GraphWalks seed it raised N/C
  (14.2 vs 10.3 calls per canvas) and lost 19 points.
- **Falsified or no better than fixed tiers:**
  - Per-request Call-0 budget rules: Spearman |rho| <= 0.3 vs the per-item oracle on every cohort; the rules
    saturate at the widest tier.
  - Sampler-side step indicators as damage alarms: they fire about as often under normal dense decoding, and
    trajectories diverge at call 1-2.
  - Per-canvas re-solve of the minimax: identical accuracy to the once-per-request solve.
  - Extended tier sets and a mass-weighted minimax objective (-0.8 to -1.5 on SDAR).
  - Minimax plus canary (not additive: worse than the canary alone on SDAR, -2.6 [-8.7, +3.3] pooled).
  - A static half-rate refresh schedule (`:r8`).
  - A repetition-triggered rescue for DG GraphWalks runaways: the runaways are not loops.
- The cost-neutral fragility switch (`d2s`) sits slightly above a cost-matched mix of `geo@97` and `geo@95` on the
  deterministic models (+1.9 [-1.4, +6.7] SDAR, +1.2 [-0.4, +4.0] LLaDA). The near-threshold signal carries a
  little information, but not enough to beat `geo@95` (-0.5 [-5.5, +4.6] pooled at -3.0% cost).

Exploratory throughout: exposed dev cohorts only, n = 15-60 per cohort (GW-45K: 3 sampling seeds). Nothing here is
a confirmation claim.

## What ran

- One H100 MPS lease of **8.276 GPU-h** (08:27:53Z to 16:44Z, under the 9.5 h soft cutoff and the 10.5 h hard
  cap). The watchdog never fired. Release verified: `Default / 0 MiB / 0% / 0 apps / 0 ECC`
  (`gpu_release_verification.json`).
- **Phase 1** (`phase1/attempt002`): paired dense / all-kept vs `geo@97/95/90/85` on 5 exposed cohorts, with
  per-step sampler traces and a per-refresh spectrum. Report: `phase1_report.md`.
- **Wave A** (`phase2_waveA/attempt001`): 15 dynamic arms screened on SDAR, 5 on LLaDA, 5 on DG.
- **Wave B** (`phase2_waveB/attempt001`): survivors on broadened cohorts (LLaDA LBv2 48 items, DG LBv2 60 items,
  DG GW-45K seeds 43 and 44), plus block granularity (`mmx:95:canvas`).
- Every arm choice was frozen in a dated protocol addendum before the runs it governed (`protocol/addendum_001`
  to `009`). Post-hoc additions are labelled as such there.

## Per-cohort results

Accuracy (paired difference vs `fix@95`) / EffKV per canvas. `[n=..]` marks cells on fewer items than `fix@95`.
Full table with CIs: `summary_table.md`; every arm and stratum: `phase2_closed_loop.csv`.

| cohort (n) | dense (all-kept) | fix@97 | fix@95 | fix@90 | mmx:95 | fix@95:canary | mmx:95:canary |
|---|---|---|---|---|---|---|---|
| SDAR RULER-32K (26) | 61.0 (-2.2) / 10.04 | 57.4 (-5.8) / 1.06 | 63.1 / 1.29 | 62.8 (-0.4) / 1.65 | 63.5 (+0.4) / 1.31 | 60.4 (-2.7) / 0.91 | 59.3 (-3.8) / 0.98 |
| LLaDA RULER-32K (26) | 90.3 (+1.2) / 3.85 | 87.2 (-1.9) / 0.45 | 89.1 / 0.53 | 89.5 (+0.4) / 0.72 | 90.3 (+1.2) / 0.51 | - | - |
| LLaDA LBv2 (48) | 22.9 (+0.0) / 5.88 | 16.7 (+0.0) / 0.47 [n=24] | 22.9 / 0.57 | 16.7 (+0.0) / 0.88 [n=24] | 25.0 (+2.1) / 0.57 | - | - |
| DG LBv2 (60) | 48.3 (+1.7) / 17.47 | 41.7 (-5.0) / 1.58 | 46.7 / 1.89 | 48.3 (+1.7) / 2.82 | 50.0 (+3.3) / 1.78 | 41.7 (+0.0) / 1.65 [n=24] | 41.7 (-5.0) / 1.63 |
| DG GW-45K seed 42 (15) | 39.9 (+13.8) / 13.39 | 25.9 (-0.1) / 1.11 | 26.0 / 1.36 | 15.7 (-10.3) / 2.23 | 26.1 (+0.0) / 1.31 | 29.1 (+3.1) / 1.15 | 32.2 (+6.2) / 1.15 |
| DG GW-45K seed 43 (15) | 53.0 (+21.1) / 11.44 | 25.7 (-6.2) / 1.03 | 31.9 / 1.12 | - | 32.5 (+0.6) / 1.19 | - | 32.5 (+0.6) / 1.32 |
| DG GW-45K seed 44 (15) | 34.0 (-5.0) / 17.12 | - | 38.9 / 1.26 | - | 29.1 (-9.8) / 1.32 | 19.7 (-19.2) / 1.37 | - |

Pooled paired differences vs `fix@95` (item-clustered bootstrap; GW seeds share an item cluster;
`phase2_pooled.csv`):

| arm | pool (pairs / clusters) | accuracy (points) | wins / losses | EffKV/canvas |
|---|---|---|---|---|
| `mmx:95` | deterministic (100 / 100) | +1.40 [+0.10, +3.70] | 4 / 0 (p = 0.125) | +0.3% [-2.1, +2.6] |
| `mmx:95` | all (205 / 175) | +0.99 [-3.27, +5.18] | 16 / 12 | +0.2% [-2.1, +2.7] |
| `fix@95:canary` | all (80 / 65) | -3.89 [-12.06, +3.88] | 5 / 9 | -10.5% [-16.3, -3.2] |
| `fix@97` | all (166 / 151) | -3.58 [-9.44, +2.10] | 8 / 18 | -12.6% [-15.4, -9.8] |
| `fix@95:r8` | all (95 / 65) | -2.78 [-10.81, +4.95] | 12 / 13 | -10.1% [-16.6, -2.3] |
| `mmx:95:canary` | all (116 / 101) | -2.58 [-8.66, +3.30] | 8 / 13 | -8.5% [-12.6, -3.7] |
| `d2s:near_any:97/95` | all (130 / 115) | -0.53 [-5.53, +4.63] | 10 / 8 | -3.0% [-7.0, +1.1] |
| dense (all-kept) | all (205 / 175) | +2.55 [-3.48, +8.64] | 27 / 13 (p = 0.038) | +867% |

## Direction 1: pre-execution (Call-0) budgets

- **Per request: falsified** (`phase1_report.md` sections 3-4). On the deterministic models, even a perfect
  per-item tier oracle saves only 4-9% EffKV at equal accuracy. No Call-0 statistic (normalized knee, Shannon /
  Renyi-2 effective support, coverage, minimax residuals) ranks items by their oracle tier.
- **Why:** most Call-0 variation is between layers, not requests. The layer share is 40-67% on SDAR and 55-93% on
  DG, vs 3-28% for the request; LLaDA RULER is balanced (`phase1_call0_variance.csv`).
- **Per layer: the minimax does what the theorem says on SDAR and LLaDA, not on DG** (`phase2_mmx_receipt.csv`).
  - On SDAR and LLaDA RULER, the allocation solved after call 1 still lowers the worst layer's minimax residual
    at later refreshes and later canvases, at 93-99% of the budget. SDAR: 0.69 -> 0.61 within canvas 1 and
    0.63 -> 0.59 on later canvases. LLaDA RULER: 0.62 -> 0.59 and 0.46 -> 0.44.
  - The mean mass-weighted residual rises slightly (SDAR 0.286 -> 0.298), the expected minimax trade. Accuracy did
    not follow the mean residual; it held or improved.
  - On LLaDA LBv2 and DG the worst-layer residual barely moves (DG 0.89-0.92 either way). On GW's long
    generations, later canvases are slightly worse (0.92 vs 0.91). On DG the allocation spends 6-9% less budget:
    with only 5 diffuse GLOBAL layers, the discrete tiers leave little room to re-split.
- The allocation is stable and structured: on SDAR, layers 0-2 and a few deep layers get more budget and most
  middle layers drop to 97%. On LLaDA, layers 2-8 drop to 97% on both RULER and LBv2. It is re-solved per request,
  with no per-model profile.
- Per-canvas (block) re-solve gives the same accuracy as per-request (SDAR 63.53 vs 63.53; LLaDA 89.87 vs 90.26).
  A wider tier set (0.99-0.85) and a mass-weighted objective were worse on SDAR (-0.8 to -1.5).

## Direction 2: online trajectory control

- **Sampler-side indicators cannot tell sparsity damage from normal dense unevenness** (`phase1_report.md`
  section 5). Trajectories diverge from dense at call 1-2. The best step indicator (rows within 10-20% of the
  native acceptance boundary) reaches AUROC 0.79-0.83 at the damaging step on LLaDA, but 0.63 on SDAR. On DG,
  confidence and acceptance counts fire in 83-99% of dense steps.
- **Attention-side temporal signal works.** A within-canvas refresh changes 36-64% of the kept support but
  improves the weighted residual by only 2-6%. The first layer's support turnover predicts which refreshes matter
  in the other layers (SDAR Spearman 0.70 with their turnover, -0.68 with their residual gain). This is the basis
  of `:canary`. It holds less well on DG, where the canary fires at 62% of refreshes (SDAR 21%).
- **GraphWalks runaways are the dominant DG damage.** Sparse arms hit the 32,768-token cap on 20-60% of GW items
  per seed, vs 13-20% for dense. Capped outputs are not repetition loops (distinct 16-gram share 0.90, vs 0.72 for outputs
  that stopped), so no repetition rule can catch them. No arm reduced them reliably across seeds. Over three
  seeds, dense vs `fix@95` on GW is +10.0 [-12.8, +33.6] (16 / 7): single-seed GW swings by 15+ points, and on
  seed 44 `fix@95` even beat dense.

## Hardware-friendliness check (`hardware_check.json`)

- `mmx:95`:
  - Each request uses 3 discrete tiers on average (at most 4).
  - Each layer's tier is set once, after call 1, and then fixed: at most one switch per layer per request.
  - The per-layer budget spread is 3-6x, but layers run one after another, so no single kernel launch becomes
    unbalanced.
  - The intra-layer balanced `cap = 2k` allocator is untouched, so there is no cross-head load skew.
  - Consumer shapes per tier are static, so the arm stays CUDA-graph friendly.
  - The solve is a greedy over at most a few dozen layers x 4 tiers on the host, between calls.
- `:canary`:
  - Held refreshes skip discovery entirely, so the saving is real work, not bookkeeping.
  - The verdict is one device-to-host read per scheduled within-canvas refresh, taken mid-forward: about 4 per
    SDAR request, 50-290 per DG request.
  - That is graph-unfriendly unless the decision is made on device (predicated discovery).
- No clean timing pass was run. All timings are audit-pass only, so there are **no speed claims**.

## Disclosures

- **Exposed dev cohorts only.** RULER 64K / 128K, `ruler32k_unseen`, SDAR LBv2 `le32k / gt32k`, GW-90K and the
  sealed reserves were never touched.
- **Pooling is post hoc.** The deterministic pool, the all-cohort pool and the cost-matched `d2s` comparison
  were defined after seeing the data.
- **DG parity.** DG trajectories do not reproduce Gate 2S-4 / Gate 2M records (LBv2 1/24, GW 0/15 identical;
  cause not found). All Gate 2D DG arms share one deterministic runtime, and dense PIECEWISE = all-kept on 24/24
  LBv2 items. Gate 2M's DG `geo_full` used a fixed B = 64 budget, so it is not a `fix@95` reference.
- **Small effective sample.** DG accuracy CIs span +/-12-30 points. LLaDA LBv2 was at floor on its first 24 items.
  `mmx:97` with 4 tiers equals `fix@97` bit for bit, as it should: the top tier leaves no room to move budget.
- **Aborted run.** `phase1/attempt001` was aborted after a shard-namespace collision with the smoke run (1 record,
  unused); kept with `ABORTED.md`.
- **Attribution.** The canary is a new variant of the inherited cross-step-reuse progress clock (initial
  implementation by Yuhan), not a new method family.
- **Code identity.** Code at `4a25b8ca2` plus later edits in the dirty tree, committed with this report.
  Receipts carry the git identity of each run.

## Files

`phase1_report.md`, `phase1_signal_audit.csv`, `phase1_items.csv`, `phase1_call0_variance.csv`,
`phase1_summary.json`, `phase2_closed_loop.csv`, `phase2_pooled.csv`, `phase2_mmx_receipt.csv`,
`summary_table.md`, `tables.md`, `hardware_check.json`, `receipt.json`, `privacy_scan.json`,
`gpu_release_verification.json`, `final_complete.json`.
