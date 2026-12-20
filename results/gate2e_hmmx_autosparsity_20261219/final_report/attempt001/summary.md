# Gate 2E: H-MMX and Auto-H-MMX on a mixed 4K-128K suite (D-083)

**Takeaway.** At a tight 97% sparsity, splitting a fixed budget across layers by a per-request prefill probe
(`hmmx@97:c2`) is worth about +3 points over the uniform `fix@97` at the same per-call work. A placebo that deals
the same budgets to random layers loses that gain, so which layer gets the budget really matters. On a real H100
the re-split costs nothing per decode step, but the prefill probe as implemented (71-191 ms per request) costs
more than the decode time sparse attention saves, so there is no end-to-end win yet. The effect is modest,
appears only when the budget is tight, does not carry to DiffusionGemma, and zero-calibration automatic sparsity
(Track B) is no better than plain `fix@95`. Contribution 3 is a mechanistically clean but small "budget-neutral,
request-specific layer reallocation at aggressive sparsity" lead, not a strong standalone contribution.

Everything here is exploratory and post hoc on exposed development cohorts (single seed, deterministic
decoding). It is not a held-out confirmation.

## What was run

- One H100 MPS lease (`GPU-1ef41b0c…`), 2026-12-19T23:07:58Z to 2026-12-20T07:05:59Z: **7.967 GPU-h** (plan
  8-11 h, soft cutoff 11.0 h, hard cap 12.0 h). The watchdog never fired. Release verified: Default, 0 MiB, 0%,
  0 compute apps, 0 ECC; SM clocks reset (`-rgc`) after every timing block.
- Models: SDAR-8B-Chat-b32 (36 layers), LLaDA2.2-mini (20 layers), DiffusionGemma-26B-A4B (5 GLOBAL layers, vLLM
  PIECEWISE). Frozen allocator: Stable-dLLM `geo:2:disc=fast` with the inherited cross-step reuse (refresh every 4
  calls, created by Yuhan).
- Exposed dev cohorts, 4K-128K:
  - New: LongBench v1 dev (GovReport, MultiNews, LCC, RepoBench-P, HotpotQA, 2WikiMQA, MuSiQue, 6 each, 42 items,
    official metrics); RULER 8K and 16K (13 tasks x 2, fresh seed 20261220, disjoint from the sealed 20261215).
  - Inherited exposed: RULER 32K dev26, LongBench-v2 slices (LLaDA 24 items to 131K tokens; DG 24 items), DG
    GraphWalks-45K dev15.
  - Sealed and unseen Gate 2 material was never touched.
- Arms: `allkept_fa4`, fixed `fix@{97,95,90,85,80}`, H-MMX variants, Auto variants. Every arm choice was written
  in a protocol addendum (`protocol/addendum_001`-`006`) before its runs.
- Work unit: EffKV = kept KV tiles + 0.25 x discovery-scanned tiles, per eligible tile. "Per call" is one denoising
  forward; "per canvas" multiplies by calls per canvas `N/C`. The prefill probe is charged once per request in
  EffKV units; tables show work with and without that charge.

## Stage 1: regimes, prefill fidelity, auto criteria

**Fixed-tier regimes** (accuracy change vs all-kept, points; oracle = mean skip of the sparsest lossless tier per
item):

| Cell | n | fix@95 | fix@97 | Oracle skip | Regime |
|---|---|---|---|---|---|
| SDAR RULER 8K | 26 | +2.7 | -10.0 | 0.958 | 95 ok, 97 fails |
| SDAR RULER 16K | 26 | -9.9 | -13.6 | 0.886 | 95 fails (fix@85 recovers) |
| SDAR LongBench v1 | 42 | -0.4 | -8.9 | 0.885 | 95 ok, 97 fails |
| SDAR RULER 32K | 26 | +2.2 | -3.6 | 0.918 | 95 ok |
| LLaDA RULER 8K / 16K / 32K | 26 each | +1.2 / -1.2 / -1.2 | +1.5 / +0.8 / -3.1 | 0.93 / 0.93 / 0.89 | near lossless at 97 |
| LLaDA LongBench v1 | 42 | +4.2 | +3.8 | 0.935 | all-kept is the lowest arm (code family) |
| LLaDA LongBench-v2 (to 131K) | 24 | 0.0 | 0.0 | 0.970 | lossless at 97 |
| DG LongBench v1 | 42 | -4.4 | -5.2 | 0.899 | 95 loses ~4 |

- Pooled over the 10 cells with a same-run all-kept: `fix@95` -0.7 [-3.3, +2.1], `fix@97` -3.8 [-6.3, -1.4].
  `fix@97` - `fix@95` = -7.7 [-11.9, -4.0] on SDAR and 0.0 on LLaDA.
- So the "97% fails" regime is SDAR (all four cells) and DG; LLaDA is lossless at 97% on every cell.

**Prefill-probe fidelity (Fix 1 premise).** The probe reads the last prompt block's attention during the shared
prefill, at no extra forward.
- Per-layer rank agreement of the probe's residual curves with canvas-1 Call-1 curves: Spearman 0.66 (SDAR), 0.52
  (LLaDA).
- But as a predictor of the Call-1 *split*, the probe is no better than uniform: share of the uniform-to-oracle
  residual gap it captures, median -0.23 (SDAR) and +0.10 (LLaDA).
- 66-75% of the variance of the Call-1 split is a stable per-model layer pattern. In the probe's split, the
  per-request part is about as large as the per-layer part (log-multiplier sd 0.23-0.27 within a layer across
  requests vs 0.27 between layers).

**Zero-calibration criteria** (implied mean skip vs the oracle, 306 items with an oracle):

| Rule | Mean skip | Oracle | Per-item Spearman | Cell rank agreement |
|---|---|---|---|---|
| Renyi-2 support `r2` | 0.907 | 0.918 | 0.17 | -0.03 |
| Shannon perplexity `sh` | 0.834 | | 0.14 | -0.10 |
| Kneedle knee of `Lambda*(K)` (`lknee`) | 0.870 | | 0.31 | 0.30 |
| `Lambda*(K) <= 0.5` | 0.908 | | 0.30 | 0.27 |

- All attention-statistic rules imply more skip at longer context, while the oracle says SDAR 16K needs *less*.
- `r2` lands near the right average on SDAR/LLaDA (about 0.94-0.96) only by coincidence; on DG it implies about
  0.68-0.81 skip.
- Gate 2D's `s_ess_sh_n` overflow (508,579 on LLaDA) is fixed: support is now normalized by the actual optional
  mass, so `1 <= N_eff^(2) <= exp(H) <= m0` by construction.

## Stage 2, Track A: H-MMX (budget-neutral layer split)

H-MMX keeps the fixed tier's total budget and re-splits it across layers to lower the worst layer's residual
(each layer bounded to `[b/c, c*b]`). Results, SDAR + LLaDA, paired by item, equal weight per cell, cell-stratified
bootstrap 95% CI:

| Contrast | Cells | Items | Delta (points) | 95% CI | Cells +/- | Work, no probe |
|---|---|---|---|---|---|---|
| `hmmx@97:c2` (probe, from Call 1) - `fix@97` | 9 | 264 | **+3.04** | [+0.92, +5.55] | 8/1 | 1.02x |
| ... SDAR / LLaDA | 4 / 5 | | +3.89 / +2.35 | [+0.10, +8.20] / [+0.24, +4.93] | | |
| Placebo `hmmx@97:c2:shuf` - `hmmx@97:c2` | 8 | 240 | **-4.31** | [-6.89, -1.76] | 2/6 | 1.05x |
| Placebo `hmmx@97:c2:shuf` - `fix@97` | 8 | 240 | -1.42 | [-3.59, +0.71] | 3/4 | 1.05x |
| Call-5 activation `hmmx@97:c2:call1` - probe | 8 | 240 | **-2.87** | [-5.41, -0.58] | 2/6 | 1.00x |
| Static profile `hmmx@97:c2:prof` - `fix@97` | 10 | 306 | -0.04 | [-1.64, +1.50] | 6/3 | 1.00x |
| Wider bounds `hmmx@97:c3` - `hmmx@97:c2` | 8 | 240 | -1.28 | [-3.79, +1.13] | 4/4 | 1.01x |
| `hmmx@97:c2` - `fix@95` | 9 | 264 | -0.37 | [-2.77, +2.20] | 5/4 | 0.86x |
| `hmmx@95:c2` - `fix@95` | 9 | 264 | -0.82 | [-2.68, +1.08] | 4/4 | 1.01x |
| Placebo at 95 `hmmx@95:c2:shuf` - `hmmx@95:c2` | 8 | 240 | -0.35 | [-2.49, +1.90] | 3/5 | 1.01x |

**Core mechanism (what the data support).**
- At 97%, *which* layer receives the scarce budget matters, and the right answer is request-specific.
  - Same budgets, random layers: no better than uniform (placebo vs `fix@97` -1.4), and 4.3 points worse than the
    probe's split. The pre-registered rule (addendum 005) is met on both models (SDAR +5.2, LLaDA +3.5).
  - The per-model average layer pattern alone (`:prof`) gives nothing (-0.04), although it ranks layers like the
    probe on average (Spearman 0.77 SDAR, 0.57 LLaDA). The gain lives in the per-request part of the split.
- Timing matters (Fix 1 supported at 97%): the same idea switched on at Call 5 instead of Call 1 loses 2.9 points.
  SDAR requests are short (about 6 calls per canvas), so a Call-5 split leaves most of the first canvas at
  `fix@97`.
- At 95% none of this matters (placebo -0.35, Call-5 vs probe +0.8): the uniform 95% budget is rarely the
  bottleneck.
- Wider bounds (Fix 2, `c = 3`) do not help; the c = 3 static profiles were identical to c = 2 (every multiplier
  already inside [0.56, 1.73]; addendum 004).
- What is *not* supported: the minimax residual `lambda` as an accuracy proxy. Item-level Spearman of the residual
  improvement vs score change is about 0; the probe split does not reproduce the Call-1 optimum. The probe
  carries request-specific layer need, but our residual objective is only a rough handle on it.

**Where it fails.** SDAR LongBench v1 (`hmmx@97:c2` -3.0 vs `fix@97`); `hmmx@97:c2` stays below `fix@95` on SDAR
(-3.8 [-7.8, +0.3]); DG has no probe on the vLLM path, and its profile / Call-1 arms are within noise (see below).

**Mixed-regime view** (SDAR + LLaDA, 9 cells, accuracy vs all-kept, work vs `fix@95`): `fix@97` -3.67 at 0.84x;
`hmmx@97:c2` -0.63 at 0.86x without the probe charge (1.08x with it); `fix@95` -0.27 at 1.00x. Without the probe
charge H-MMX@97 sits about 2.7 points above the line through the fixed tiers; with the EffKV probe charge it does
not. Stage 3 measures the probe's real cost.

## Stage 2, Track B: Auto-H-MMX (no user sparsity level)

- `auto:r2:uni:call1` - `fix@95`: SDAR -1.0 [-3.8, +0.9] at 1.05x work; LLaDA +0.6 [+0.1, +1.1] at 1.04x;
  DG -5.1 [-13.2, +3.0] at 2.3x. Mixed view (SDAR + LLaDA): -0.40 vs all-kept at 1.04x, the same point as `fix@95`.
- `auto:r2:mmx:c2` (probe): -0.04 [-2.94, +2.87] vs `fix@95` at 1.01x (no probe charge).
- Offline, every rule sits on the fixed-tier line (for example the knee rule: +1.4 at 1.64x, about where
  `fix@90`-`fix@85` already are). The per-item oracle shows +2.8 points of headroom at 1.37x, but no zero-calibration
  signal from attention statistics finds it (cell rank agreement <= 0.30).
- Mechanism of the failure: attention concentration grows with context length, so every concentration rule asks
  for more skip at longer context, while the accuracy-safe skip depends on the task (SDAR RULER 16K needs 0.89, 8K
  tolerates 0.96).

## DiffusionGemma

- DG decoding does not reproduce across runs: Gate 2E `fix@95` matches Gate 2D on 0/15 GW-45K and 1/24
  LongBench-v2 items (SDAR and LLaDA match 26/26 and 24/24). Gate 2D tiers were therefore not joined into those DG
  cells; only same-run Gate 2E arms are compared there.
- DG LongBench v1 (same run, 42 items): H-MMX arms are within about ±3 points of `fix@95`/`fix@97`
  (`hmmx@95:c2:prof` +2.6, `hmmx@97:c2:prof` -2.5). LongBench-v2 (24 items) and GW-45K (15 items) swing by 4-12
  points per arm; one item is 4.2 or 6.7 points. No DG claim is made.
- Auto on DG chooses about 0.78-0.81 skip, 2.3x the work of `fix@95`, with no accuracy gain.

## Stage 3: H100 E2E at 1755 MHz

Locked SM clock 1755 MHz, CUDA-graphed decode steps, real keep maps recorded from live Gate 2E runs (8 items per
cohort; LLaDA 128K from 4 LongBench-v2 items of at least 100K tokens), per-config call counts from the Gate 2E
records. 0 CUDA graphs were captured during timing (the cumulative capture counter after timing equals the
counter after the last warm-up). `W` is the decode time per request (decode step x that policy's own calls per
request); it excludes prefill.

| Model, batch x length | Dense step (ms) | fix@95 step speedup | fix@97 | hmmx@97:c2 step / fix@97 | Probe + solve (ms/req) | W dense / fix@97 / hmmx@97 (s) | hmmx@97 W + probe (s, B serial) |
|---|---|---|---|---|---|---|---|
| SDAR 1x8192 | 9.31 | 1.01x | 1.02x | 1.005 | 131 | 0.089 / 0.090 / 0.092 | 0.223 |
| SDAR 4x8192 | 11.12 | 1.05x | 1.07x | 1.016 | 133 | 0.106 / 0.102 / 0.106 | 0.639 |
| SDAR 8x8192 | 14.22 | 1.06x | 1.08x | 1.005 | 133 | 0.136 / 0.130 / 0.132 | 1.198 |
| SDAR 1x32768 | 10.54 | 1.09x | 1.09x | 0.993 | 190 | 0.231 / 0.190 / 0.194 | 0.385 |
| SDAR 4x32768 | 15.96 | 1.32x | 1.36x | 0.990 | 190 | 0.349 / 0.231 / 0.236 | 0.997 |
| SDAR 8x32768 | 24.97 | 1.54x | 1.62x | 0.996 | 191 | 0.546 / 0.304 / 0.312 | 1.841 |
| LLaDA 4x8192 | 8.73 | 1.02x | 1.02x | 1.003 | 71 | 0.059 / 0.066 / 0.067 | 0.353 |
| LLaDA 8x8192 | 11.23 | 1.03x | 1.04x | 1.005 | 72 | 0.076 / 0.083 / 0.085 | 0.663 |
| LLaDA 4x32768 | 10.18 | 1.11x | 1.14x | 1.006 | 93 | 0.081 / 0.067 / 0.070 | 0.440 |
| LLaDA 8x32768 | 13.62 | 1.16x | 1.20x | 1.003 | 93 | 0.109 / 0.085 / 0.088 | 0.833 |
| LLaDA 4x131072 | 15.42 | 1.34x | 1.43x | 1.001 | 135 | 0.465 / 0.268 / 0.310 | 0.851 |

- **The layer split is free at decode time.** `hmmx@97:c2` decode steps take 0.990-1.016x the time of `fix@97`
  steps in every config. Budget-neutral re-splitting does not change kernel cost.
- **Sparse decode speedups are small at 8K and grow with batch and length:** `fix@97` is 1.02-1.08x over dense
  at 8K, 1.62x at SDAR 8x32K and 1.43x at LLaDA 4x128K.
- **The probe, as implemented, is too slow.** It costs 71-191 ms per request. Its discovery pass is only 0.8-1.3
  ms; the rest is the unoptimized budget-curve computation (a host-side loop of per-budget top-k). That is larger
  than the whole per-request decode time and larger than the decode time sparse attention saves over dense (at
  most 0.24 s per batch). With the probe charged, `hmmx@97:c2` is slower than dense in every config (for example
  SDAR 1x32K: 0.385 s vs 0.231 s). The Call-1-activated auto arm pays the same curve cost.
- Against the Gate 3 `em@2B` reference, decode steps follow the same pattern: `fix@97` / `hmmx@97:c2` take
  0.97-1.01x `em@2B`'s step time at 8K, 0.78x at SDAR 8x32K and 0.83x at LLaDA 4x128K (the two arms within 0.5%
  of each other).
- The static profile arm (`hmmx@97:c2:prof`) has no per-request cost and `fix@97`'s step time, but no accuracy
  gain (Stage 2).
- DiffusionGemma, 5-GLOBAL attention module on the GW-45K geometry (batch 1): `fix@95` 0.187 of dense,
  `hmmx@95:c2:prof` 0.189, `hmmx@97:c2:prof` 0.168 (0.90x `fix@95`), `em@2B` 0.256, auto 0.381 (2.04x `fix@95`).
- Not measured: a fused / vectorized probe. Whether it can be made cheap enough is an open engineering question,
  not a result.

## Disclosures

- Stage 1 `attempt001` was aborted after 15 SDAR items: re-applying the split through an equivalent skip inflated
  small H-MMX budgets (up to 1.2x `fix@95`). Fixed (largest-remainder mapping, unit-tested) and relaunched as
  `attempt002`; the aborted run is kept (`ABORTED.md`) and unused.
- Stage 2 `attempt001` was stopped when the c = 3 profile arms turned out to duplicate c = 2 (`STOPPED.md`,
  addendum 004). Its records are valid and pooled with `attempt002`: all 152 repeated arm-item pairs were
  bit-identical.
- Gate 2D fixed tiers are joined only where the Gate 2E `fix@95` re-run reproduces Gate 2D bit for bit (SDAR /
  LLaDA RULER 32K 26/26, LLaDA LongBench-v2 24/24). DG cells use same-run Gate 2E arms only.
- LLaDA LongBench v1 all-kept (28.1) is below every sparse arm, driven by the code family; sparse arms can beat it.
- Stage 3 timing policies were extended after Stage 2 (addendum 006, before any timing) to include the
  probe-activated `hmmx@97:c2`, which Stage 2 showed to be the strongest Track A policy.
- The EffKV probe charge (0.25 x probe tiles) is an accounting proxy; Stage 3 shows the real cost of the current
  implementation is much higher.
- The optional MATH-500 / AIME24/25 slice was not run; the time went to the placebo and activation ablations.
  Sealed aime26 was never touched.
- The lease used 7.97 GPU-h, just under the planned 8-11 h.

## What is proven vs measured

- Proven by construction (unit tests): H-MMX re-splits never exceed the fixed tier's per-refresh budget; the
  placebo keeps the exact budget multiset; the support statistics are bounded.
- Measured, exploratory: every accuracy number above. All cohorts are exposed dev material, single seed, analysed
  after the fact (pooling and contrasts were defined in addenda before the relevant runs, but cohort choice and
  several arms followed earlier results). Equal-weight pooled CIs across about 30 contrasts are not
  multiplicity-corrected.

## Contribution 3 verdict

- A real but small effect: budget-neutral, request-specific layer reallocation from a prefill probe (no extra
  forward) recovers about 3.0 of the 3.4 points `fix@97` loses vs `fix@95` on SDAR + LLaDA (mixed view), at the
  same per-call work. The placebo and activation ablations give it a clean causal story.
- It is not a strong standalone contribution: the gain appears only at 97%, it does not beat `fix@95` on SDAR,
  it has no DG support, and in real wall time the probe as implemented costs more than the decode time sparse
  attention saves.
- Track B (automatic sparsity without a user level) is a negative result.
- Next: pre-register `hmmx@97:c2` vs `fix@97` (and the placebo) on a fresh, larger split with several seeds; try
  to make the probe signal cheaper and better aligned with accuracy than the residual objective.

## Files

`stage1_mixed_regime_audit.csv`, `stage1_oracle.csv`, `stage1_prefill_fidelity.csv` (+ `_items`),
`stage1_layer_profile_items.csv`, `stage1_auto_signal_audit.csv` (+ `stage1_signal_items.csv`),
`stage2_hmmx_and_auto.csv`, `stage2_pooled_contrasts.csv`, `stage2_mixed_pareto.csv`,
`stage3_e2e_h100_1755mhz.csv`, `receipt.json`, `privacy_scan.json`, `gpu_release_verification.json`,
`final_complete.json`.
