# Gate 2S-4 (D-070) — DiffusionGemma-26B-A4B LongBench-v2 `dg_lbv2_strat60`: summary

**Mechanical verdict: NO-GO on C2. C1, C3 and C4 pass. C5 passes at the local commit.**

C2 fails mechanically. Stage 3 hit the pre-registered 9.25 h item-boundary guard and stopped after items 0..56 for all
9 SOTA arms. That prefix is exactly length-balanced (19 short / 19 medium / 19 long), which is the outcome the
handoff's C2 clause anticipates. All other parts are complete:

- the dense and in-house audit arms: 60/60;
- the clean live timing: 30/30 × 5 arms;
- the 5-GLOBAL E2E: 15 arms × 3 cells.

The H100 was released and verified at lease 9.18 h. That is one H100, ≈ 9.18 GPU-h: above the 5–7 h target, below
the 9.25 h soft cutoff and the 10.5 h hard cap. The release left compute mode Default, 0 MiB, 0 compute apps, 0
uncorrected ECC, SM clocks reset and the private cache purged.

Cohort `previously_examined_stratified_60`: the Gate 2S-2 private cohort, reused read-only. It is a **previously
examined** benchmark, so every number is **descriptive**. Nonsignificance does not establish noninferiority.

Run settings: `enable_thinking=True`, cap 8192, official LongBench-v2 final-channel regex (`skip_special_tokens=False`).
Paired item bootstrap 95% CIs (10,000 draws).

## Accuracy

Headline 15-arm comparison on the 57 items common to every audit arm (19 / 19 / 19):

| arm | acc % | Δ vs dense pp [95% CI] | short | medium | long | EffKV/canvas |
|---|---|---|---|---|---|---|
| `dense_full_fix51994` | 50.88 | ref | 63.16 | 52.63 | 36.84 | 20.64 |
| `em:2` | 56.14 | +5.26 [−5.26, +15.79] | 68.42 | 47.37 | 52.63 | 4.17 |
| `geo:2:disc=fast@90` | 42.11 | −8.77 [−17.54, +0.00] | 47.37 | 47.37 | 31.58 | 2.89 |
| `geo:2:disc=fast@95` | 45.61 | −5.26 [−15.79, +5.26] | 42.11 | 52.63 | 42.11 | 2.20 |
| `sota:allkept_exact` | 47.37 | −3.51 [−14.04, +5.26] | 52.63 | 52.63 | 36.84 | 19.69 |
| `sota:step_dllm@paper_d4` | 50.88 | +0.00 [−10.53, +10.53] | 57.89 | 57.89 | 36.84 | 10.21 |
| `sota:mage@nom95` | 49.12 | −1.75 [−10.53, +7.02] | 52.63 | 47.37 | 47.37 | 1.83 |
| `sota:risa@paper_def` | 35.09 | −15.79 [−28.07, −3.51] | 57.89 | 31.58 | 15.79 | 3.05 |
| `sota:flashblock_sparsed@paper_r30` | 36.84 | −14.04 [−28.07, +0.00] | 47.37 | 36.84 | 26.32 | 9.00 |

`allkept_fa4` scores the same as dense on every item. The remaining SOTA arms are in `master_dg_lbv2_strat60_fair.md`.

Dense and in-house arms on the complete 60/60 cohort (20 / 20 / 20):

| arm | acc % | Δ vs dense pp [95% CI] | short | medium | long |
|---|---|---|---|---|---|
| `dense_full_fix51994` / `allkept_fa4` | 50.00 | ref | 60.00 | 50.00 | 40.00 |
| `em:2` | 53.33 | +3.33 [−6.67, +13.33] | 65.00 | 45.00 | 50.00 |
| `geo:2:disc=fast@90` | 40.00 | **−10.00 [−18.33, −1.67]** | 45.00 | 45.00 | 30.00 |
| `geo:2:disc=fast@95` | 43.33 | −6.67 [−16.67, +3.33] | 40.00 | 50.00 | 40.00 |

Negative deltas, reported as required:

- **The short-bucket drop persists.** geo@95 loses −20.0 pp on short items (60 → 40; CI [−45, 0]), and geo@90 loses
  −15.0 pp. Both geo arms also trail em:2:
  - geo@90 − em:2 = **−13.33 [−25.00, −3.33]** overall on 60/60;
  - geo@95 − em:2 = −10.00 [−21.67, +1.67] overall, and −25.0 [−50, 0] on short items.
- **geo@90 is significantly below dense on 60/60**: the CI excludes 0.
- geo@95 is not distinguishable from dense on medium and long items (+0.0 and +0.0).
- em:2 is the only in-house arm whose point estimate is above dense.

## Consumer-matched DiD

DiD = (SOTA − `sota:allkept_exact`) − (geo − `allkept_fa4`), computed on 57 items. No DiD CI excludes 0 against
geo@95. Against geo@90, `step_dllm@paper_d4` is +12.28 [+0.00, +26.32] and `mage@nom95` is +10.53 [−1.75, +22.81].
The point estimates favor most SOTA arms over the geo arms; RISA and FlashBlock-SparseD are the exceptions.

## Timing

**Clean live B=1** (items 0..29, 10/10/10; locked 1755 MHz; 0 captures / compiles / retries in accepted requests):

| ratio [95% CI] | W | S |
|---|---|---|
| geo@95 / FULL | 0.815 [0.635, 1.084] | 0.734 [0.500, 1.134] |
| em:2 / FULL | 0.830 [0.681, 1.022] | 0.756 [0.559, 1.036] |
| geo@90 / FULL | 0.860 [0.693, 1.075] | 0.799 [0.582, 1.122] |
| geo@95 / PIECEWISE | **0.730 [0.564, 0.977]** | **0.627 [0.428, 0.965]** |
| geo@95 / em:2 | 0.982 [0.804, 1.178] | 0.971 [0.705, 1.304] |
| dense_piecewise / FULL | 1.116 [1.097, 1.131] | 1.170 [1.163, 1.179] |

Against FULL, no sparse arm's live W CI is below 1.0. Against the consumer-matched PIECEWISE dense, all three in-house
arms are faster with CIs below 1.0. Live W does not separate geo@95 from em:2.

**5-GLOBAL attention E2E** (H100, locked 1755 MHz, same FA4 backend, real LBv2 keep maps):

| cell (context length) | geo@95 step / dense | geo@95 step / em:2 |
|---|---|---|
| 71K (71,071) | 0.204 [0.204, 0.205] | 0.850 [0.849, 0.851] |
| 105K (105,646) | 0.191 [0.190, 0.191] | 0.811 [0.810, 0.812] |
| 122K (122,616) | 0.175 [0.174, 0.176] | 0.749 [0.746, 0.750] |

The 71K and 105K cells bracket the cohort mean of 88,234 tokens. geo@95 is strictly faster than dense FA4 and em:2 in
every cell, which is C4.

## Correlation and Pareto

EffKV/canvas tracks 5G ms/canvas closely: Spearman ρ 0.97–0.98 and Pearson r ≈ 0.996 in all three cells (14 arms).
Against the full-model projection, ρ is 0.82–0.92. **geo@95 is not on the accuracy-cost Pareto front.**
`sota:mage@nom95` dominates it in all three cells on both the EffKV and ms axes:

| | acc % | EffKV/canvas | 5G ms/canvas, 71K / 105K / 122K |
|---|---|---|---|
| `sota:mage@nom95` | 49.12 | 1.83 | 22.9 / 32.2 / 36.7 |
| `geo:2:disc=fast@95` | 45.61 | 2.20 | 38.3 / 52.6 / 56.1 |

Caveat: SOTA arms are an exact FP32 algorithmic emulation. Their 5G ms replays their real schedules through the same
FA4 consumer with zero selection cost, so it is a lower bound. em:2, geo@95 and mage@nom95 dominate geo@90.

## Integrity

Every parity check is bit-exact:

- item 0 vs Gate 2S-2 Stage 5A, for `allkept_fa4` and `geo@95`;
- 30/30 clean ↔ audit for dense FULL, em:2, geo@90 and geo@95;
- `dense_piecewise == dense_full_fix51994` on 30/30;
- Stage 2A clean dense FULL against both Gate 2S-2 audit and its clean30.

Other integrity results:

- Re-scoring matches Gate 2S-2 on 100% of items: 60/60 dense and 41/41 for each in-house arm.
- 0 nonfinite calls. `FA4_LOCAL_FIX=1` and `FIX_51994=1` on every process.
- The frozen-file `git diff` is empty, and the sealed reserves were not touched.

Two things to disclose:

- **12 clean requests were discarded and replayed.** In each, a JIT or Triton re-specialization fired inside the
  timed window on that arm's first request at a new length: dense FULL 1, PIECEWISE 1, em:2 4, geo@90 3, geo@95 3.
  The accepted replays are bit-identical and capture-free.
- **The SOTA audit pass had 547 CUDA caching-allocator retries** (`num_alloc_retries`) across 513 untimed requests.
  These come from memory pressure in the FP32 emulation at long context. They do not change numerics and are not in
  any timed measurement.

The BLASST threshold uses the frozen-formula value c70 = 48147.546, which Gate 2S-2 also used. The handoff's quoted
48148.94 is a rounding slip. See `exploration_log.md`.

## Files

- `master_dg_lbv2_strat60_fair.md`: the paper table.
- `summary_tables.md`: every table.
- `dg_lbv2_strat60_full15.csv`, `dg_lbv2_live_clean30.csv`, `dg_lbv2_5global_e2e_h100.csv`.
- `accuracy_summaries.json`, `paired_stats.json`, `effkv_vs_e2e_correlation.json`, `go_no_go.json`.
- `clock_reset.json`, `gpu_release_verification.json`, `scoring_receipt.json`, `privacy_scan.json`, `receipt.json`,
  `final_complete.json`.
