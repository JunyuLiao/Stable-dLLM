# Gate 2G (D-087): budget selection without a benchmark — verdict: PIVOT TO PATH A

## Verdict in plain words

**Pivot to Path A (dynamic refresh) and close dynamic sparsity permanently.** None of the four benchmark-free budget
rules passed its frozen Stage 1 falsifier, so Stage 2 was not run. No rule can meet the promote bar, which requires
beating both `dense_crossover + fix@95` and a fixed 2,048-token budget on all three models.

- **D1 (hardware-only plan choice) fails.** No single model-wide margin `delta` does all three jobs on every model:
  dense at 8K, fuller plans at 16K, and @95-level speed at 32K–128K.
  - DG fails on timing alone.
  - SDAR and LLaDA pass the timing conditions in a narrow `delta` window, but then fail on accuracy. Dense at 8K
    scores below fix@95 on these items (SDAR RULER-8K −1.5, LLaDA LongBench-v1 −3.7 to −4.4 points).
- **D2 (spend upgrades on items with high cross-row "union demand") fails.** Ranking items by union demand gains
  nothing over random upgrades (pooled −0.45 points, CI −1.76 to +0.90). No model beats both controls.
- **D3 (L2 output-perturbation tolerance) and Excess-Signal Top-p fail.**
  - The L2 prediction is a real signal: it adds information about the actual output error beyond the dropped mass
    on all three models.
  - But no single tolerance spans HumanEval to 128K. The same tolerance gives 81–89% skip on SDAR and 84–94% on
    LLaDA, but only 59–64% on DG, where it reads 7x fix@95's KV.
  - Excess-Signal Top-p fails both parts. Its signal points the wrong way on SDAR.
- **The `lam_at` cap-term fix is real and material.**
  - Unit tests and every captured spectrum confirm the corrected capped minimax.
  - The old curve ignored the cap in 80–93% of SDAR/LLaDA long-context observations.
  - With the fix, the H-MMX layer split changes in 95–100% of those requests.
  - So the historical H-MMX / Λ*(K) numbers (Gates 2D–2F) were not the minimax they were described as. This is a
    disclosure, not a rescue: no corrected H-MMX was run live here.

Scope: exploratory falsification on exposed dev cohorts only. No sealed, unseen or confirmation cohort was opened.
Nothing here is a held-out claim.

## How to read the names

- `fix@NN` = skip NN% of eligible KV tiles with the frozen allocator (`geo:2:disc=fast`). Higher = sparser:
  `fix@85` keeps more than `fix@95`. `primal@NN` is the same plan in the timing tables.
- `primal_bNN` = keep a fixed NN tiles of 64 tokens per (head, query-block) unit, mandatory canvas tile included.
  `primal_b32` = 2,048 tokens. Dense when the context has at most NN tiles.
- `dense` = the frozen fastest dense kernel. `allkept_fa4` = the sparse kernel keeping every tile.
- `dense_crossover + fix@95` = native dense below the frozen Gate 3 crossover length, else fix@95.
  - LLaDA switches at 7,074 tokens (batch 1).
  - SDAR's crossover is 0, so it is fix@95 everywhere.
  - DG has no crossover table, so it is fix@95 on every long cell (disclosed).
- `F` / `U` / `A` = time of one refresh decode step / one held (map-reused) decode step / the once-per-block commit.
- "Worst ratio" = how much slower a plan can be than the fastest plan, over all block lengths.
- "Partial rho" = rank correlation after removing what the dropped mass already explains.

## What was run

- **GPU.** One H100 (exclusive process + private MPS, UUID lock), lease 00:30Z–01:31Z: **1.01 GPU-hours**.
  - The target was 6–8 h with a hard cap of 9.0 h. The rest went unused because no rule survived Stage 1, and the
    dispatch requires releasing the GPU immediately.
  - Release verified: Default mode, 0 MiB, 0%, 0 compute apps, 0 uncorrected ECC.
  - All four timing blocks (three D1 + one smoke) were locked at 1755 MHz and reset (`-rgc`, return code 0). Timed
    sections captured no new CUDA graphs (`Gate` assertion).
- **Items.** Exposed dev cohorts only.
  - SDAR and LLaDA: RULER 8K / 16K / 32K (26 each), LongBench-v1 (42), HumanEval dev slice (first 26).
  - LLaDA also: LongBench-v2 (24, up to 128K).
  - DG: LongBench-v1 (42), LongBench-v2 (24), GraphWalks-45K (15), HumanEval (26).
- **D1 timing** (`d1_timing/attempt001`). CUDA-graphed decode steps at 1755 MHz, 15 rounds x 10 replays in seeded
  random order.
  - SDAR at 1x/8x 8K, 16K, 32K. LLaDA at the same configs plus 4x128K.
  - Plans timed: dense, all-kept, @85/90/95/97 and B16/32/64.
  - DG: the 5-GLOBAL attention module at 8K–128K, plus the length-independent non-GLOBAL step from Gate 2S-4
    (20.84 ms, not re-measured).
- **Matched capture** (`capture/attempt001`). One observation per item at Canvas 1, Call 1 on the fix@95 path,
  the same timing for all three models (423 items: SDAR 146, LLaDA 170, DG 107).
  - The capture re-ran the frozen selector at 18 budgets. It matched the live fix@95 keep map on every item and
    layer (parity 100%).
  - SDAR / LLaDA: exact Q/K/V output errors on every row, projected through each layer's output projection.
  - DG: exact errors on every 8th canvas row. DG uses head-summed errors, because its output projection was not
    reachable as a floating-point weight.
- **Accuracy** for fixed tiers comes from the recorded Gate 2D / 2E / 2F per-item scores of the same items. SDAR and
  LLaDA trajectories are deterministic, so a recorded tier score is an exact replay. DG cells use one-process
  records.

## Results

### D1 — the fullest plan that is never much slower than the fastest (`stage1_d1_hardware_plans.csv`)

The rule: for each context and batch, take the fullest plan whose worst-case slowdown is within `1 + delta`. Dense
counts as fullest. The worst case over all block lengths is exact from three block lengths (1, 4 and very long),
which `tests/test_gate2g.py` checks against direct enumeration.

What the hardware says (worst ratio vs the fastest plan):

| Config | dense | @85 | @90 | @95 | @97 | B32 |
|---|---|---|---|---|---|---|
| SDAR 1x8K | **1.038** | 1.077 | 1.080 | 1.055 | 1.047 | 1.084 |
| SDAR 8x16K | 1.328 | 1.193 | 1.120 | 1.048 | **1.000** | 1.157 |
| SDAR 8x32K | 1.682 | 1.399 | 1.203 | 1.062 | **1.000** | 1.087 |
| LLaDA 1x8K | **1.027** | 1.068 | 1.048 | 1.043 | 1.038 | 1.074 |
| LLaDA 4x128K | 1.549 | 1.373 | 1.178 | 1.054 | **1.000** | 1.030 |
| DG 1x8K | 1.038 | 1.007 | 1.007 | **1.003** | **1.003** | 1.012 |
| DG 1x64K | 1.364 | 1.059 | 1.031 | 1.009 | **1.000** | 1.006 |
| DG 1x128K | 1.709 | 1.111 | 1.070 | 1.020 | **1.000** | 1.007 |

How each model fares against the falsifier (dense at 8K; at least @90's tiles at SDAR 16K; within 1.02x of @95 at
32K–128K; per-cell accuracy no worse than 1.0 point below the baseline):

- **SDAR.**
  - Per-config choice: no `delta` passes. Getting @90 at 8x16K needs `delta` ≥ 0.12, which already picks dense at
    1x32K (1.10x slower than @95).
  - Batch-invariant choice (one plan per context for all batches): passes the timing conditions for `delta` in
    0.1225–0.2025. That gives dense at 8K, @90 or @85 at 16K and @95 at 32K.
  - Accuracy then fails. Versus fix@95, the cell deltas are RULER-8K −1.54 (native dense scores below fix@95 here),
    RULER-16K +11.9, RULER-32K 0.0 and LongBench-v1 −0.55.
- **LLaDA.**
  - Timing passes for `delta` 0–0.0625 (per config) or 0.0575–0.0775 (batch-invariant).
  - Accuracy fails on LongBench-v1 (−4.39 / −3.73). Items around 8K go dense, and native dense scores below fix@95
    on them. RULER-8K is +2.31, RULER-16K −1.15 / +4.23, RULER-32K and LongBench-v2 0.0.
- **DG.** No `delta` passes the timing conditions. Dense at 8K needs `delta` ≥ 0.038. At 64K that `delta` already
  admits @90, which is 1.022x slower than @95 (bar 1.02).
  - The 20.8 ms non-GLOBAL step compresses every DG ratio toward 1. A few percent of `delta` therefore spans "dense
    at 8K" to "@90 at 64K".
- **Fixed counts (B16/32/64)** have no recorded accuracy, so the extended menu cannot pass the accuracy bar
  (reported as unverified).
  - Timing alone: B32 is about as fast as @95 at 32K+ on LLaDA and DG (0.97–1.01x vs @95), but 2–14% slower than
    @95 at SDAR 8K–16K.

**D1: REJECTED.** The deeper reason it cannot win: on these exposed cells, spending more attention does not reliably
buy accuracy. Native dense is below fix@95 on SDAR RULER-8K, LLaDA RULER-8K/16K and LLaDA LongBench-v1. So a rule
that picks fuller plans when they are cheap can only tie the baseline on accuracy, while paying the speed margin.
SDAR RULER-16K is the one place where fuller is clearly better (+11.9).

### D2 — upgrade the items whose rows disagree most (`stage1_d2_union_demand.csv`)

Union demand `D` sums, over KV tiles, the largest attention mass any query row puts on that tile. It is high when
rows want different tiles. Within each cell, the top 25% of items by `D` moved from fix@95 to fix@85. Controls:
the same rule on row-permuted attention (keeps each row's own spread, destroys cross-row agreement) and random
upgrades.

- Rows mostly agree. Real `D` is 4–10x below its permuted value (SDAR about 1.7–2.9 vs 13–17).
- That agreement varies between items, but the variation does not pick out the items that gain from more budget.

| Model (items) | upgrade gain, real | permuted | random | real − random (95% CI) |
|---|---|---|---|---|
| SDAR (120) | +0.04 | −0.82 | +0.24 | −0.19 (−2.42, +2.05) |
| LLaDA (144) | +0.09 | −0.13 | +0.40 | −0.31 (−2.13, +1.70) |
| DG (81) | +0.64 | +1.65 | +1.73 | −1.09 (−4.19, +2.16) |
| Pooled (345) | — | — | — | −0.45 (−1.76, +0.90); real − permuted +0.16 (−1.53, +1.87) |

Gains are cell-mean points from upgrading 25% of items. f = 10% and 50% also fail (all CIs include 0). The row-max
envelope perplexity, row perplexity and row k80 are reported in the CSV; none is consistently better than
random.

**D2: STOP.**

### D3 and Excess-Signal Top-p (`stage1_d3_l2_and_excess_topp.csv`)

(i) Does the predicted error carry information beyond the dropped mass? Test: widen each layer from @95 to @85, and
correlate the predicted error drop with the actual output-error drop, controlling for dropped mass.

| Predictor | SDAR | LLaDA | DG |
|---|---|---|---|
| L2 perturbation ‖p − q‖² | **0.13** (0.08, 0.18) | **0.42** (0.38, 0.46) | **0.55** (0.47, 0.60) |
| above-uniform excess left out | −0.35 (−0.38, −0.32) | 0.11 (0.08, 0.13) | 0.35 (0.26, 0.43) |

Partial rho, 95% item-clustered CI; 4,320 / 2,880 / 405 layer observations from 120 / 144 / 81 items. The L2
signal passes on all three models (bar ≥ 0.10, CI above 0). The excess signal fails on SDAR.

(ii) Can one tolerance span HumanEval to 128K? The targets: HumanEval skip ≤ 50%; 8K–16K / LongBench-v1 skip
79–90%; 32K–128K skip 93–98%; DG KV traffic ≤ 2x fix@95.

- **L2 at its best tolerance (`eps` = 0.01)** meets 10 of 16 targets.
  - SDAR: 8K–16K at 81–85% (in band), but 32K only 89%.
  - LLaDA: 16K is too sparse at 94%.
  - DG: 59–64% skip on every long-context cell, i.e. 7.0x fix@95's KV.
  - No `eps` on the 51-point grid fixes this. Raising SDAR 32K to 93% pushes SDAR 16K and LLaDA 8K–16K over 90%.
- **Excess-Signal Top-p at its best `p` (0.95)** meets 9 of 16. DG skip is 71–77% (4.6x fix@95's KV) and SDAR 32K
  is 90%.

Why it fails: the same tolerance means different things in different models. DG's predicted errors are much larger
at equal skip, so one number cannot transfer across models without per-model calibration, which is exactly the
benchmark tuning this study set out to avoid.

**D3: REJECTED** (signal yes, alignment no). **Excess-Signal Top-p: REJECTED** (both parts).

### `lam_at` cap-term audit (`stage1_lamcap_audit.csv`)

- **Proven** (unit tests, `tests/test_gate2g.py`, 17 pass):
  - The corrected curve `max(lambda*, max_h S_h(c_h))` equals the exhaustive capped optimum on 1,500 random cases
    (max error 0).
  - It reproduces the advisor's counterexample (0.1000 → 0.5692).
  - The old curve is never above the corrected one.
- **On captured spectra** (423 items):
  - The cap term is active in 80–93% of SDAR / LLaDA long-context (layer, budget) points, 56–65% on DG, and about 0%
    on HumanEval.
  - The corrected value equals the selector's realized greedy residual in 100% of points.
  - The old curve falls below the uncapped optimum, an impossible ordering, in the same share.
  - Recount of the Gate 2D logs: 2,072 of 2,131 first-refresh layer observations show the impossible ordering,
    matching the advisor.
- **It changes rankings.**
  - H-MMX 95 / 97 (c = 2) layer splits from the prefill probe change in 95–100% of SDAR / LLaDA long-context
    requests. The mean |log budget ratio| per layer is 0.23–0.45, so budgets move by roughly 25–57%.
  - Request rankings by Λ* change a lot: Spearman between old and corrected ranges from −0.02 to 0.80 across cells.
- **Interpretation.** Every historical H-MMX / Λ*(K) allocation (Gates 2D–2F) used an incomplete curve.
  - Measured: those allocations were not the capped minimax.
  - Not measured: whether a corrected H-MMX would score better. Gate 2F found that damage follows decision fragility,
    not attention error, which makes a rescue unlikely, but that is a judgment.

## Stage 2 and the exit gate

- Stage 2 (live cross-benchmark runs and E2E timing) runs only for Stage 1 survivors. There were none, so
  `stage2_live_cross_benchmark.csv` and `stage2_e2e_h100_1755mhz.csv` were not produced.
- **Exit gate: PIVOT.** No benchmark-free rule survived, so none can match or beat both `dense_crossover + fix@95`
  and the fixed 2,048-token count across SDAR, LLaDA and DG. Per D-087, dynamic sparsity is closed permanently.
  Effort moves to Path A: make fresh refresh information cheaper rather than choosing budgets.

## What is proven and what is only measured

- Proven by math and unit tests: the three-vertex worst-case rule (D1); the corrected capped minimax and that the
  old curve under-reports it; the L2 identity ‖p − q‖² for renormalized kept mass.
- Measured on exposed dev items (no held-out claim):
  - every falsifier outcome above;
  - the sign and size of each upgrade gain;
  - the alignment gaps.
- Small cells: 15–42 items per cell, so per-cell accuracy deltas of 1–4 points are within noise. The verdict does
  not rest on any single cell. Each rule fails at least one predeclared bar by a wide margin or on more than one
  model.

## Deviations and disclosures

- DG output projection: not reachable as a floating-point weight, so DG's "actual error" is the head-summed
  relative output error pooled over every 8th canvas row (the protocol fallback). SDAR / LLaDA are projected
  through the layer's real output projection.
- DG full-step time = measured 5-GLOBAL module + the Gate 2S-4 non-GLOBAL constant (20.84 ms), not a fresh
  full-model measurement.
- DG has no Gate 3 crossover table, so its baseline is fix@95 on every long cell.
- Three analysis-code fixes were made after data collection. None changed any data or any verdict.
  - DG's fallback error was computed only when the output projection existed. It is now computed from the stored
    per-head errors.
  - The skip ladder drops repeated budgets and keeps the sparsest label. The analysis now looks budgets up by value,
    which adds 15 DG LongBench-v1 and 3 SDAR / 2 LLaDA short items to the D3 point set.
  - A pre-run fix: the DG GraphWalks loader returns a (rows, prep) pair.
- The queue's extra stand-alone `nvidia-smi -rgc` failed for lack of permission. Every timing worker reset its own
  clock lock (receipts: return code 0); the GPU is back at its default 345 MHz idle clock.
- D3 uses 2,000 bootstrap draws (D2: 10,000).

## Files

- `stage1_d1_hardware_plans.csv`: per (model, config, plan) `F`, `U`, `A`, the three vertex costs, worst ratios
  (tier and extended menus) and ratio to @95, plus the chosen plan per `delta` / variant.
- `stage1_d2_union_demand.csv`: per cell and pooled, real / permuted / random upgrade gains with CIs, at f =
  10 / 25 / 50%.
- `stage1_d3_l2_and_excess_topp.csv`: partial-correlation tests (i) and the alignment sweeps (ii) per tolerance /
  `p`, model and cohort.
- `stage1_lamcap_audit.csv`: cap-term incidence, corrected-vs-realized check, H-MMX split and Λ* ranking changes,
  Gate 2D recount, exhaustive unit check.
- `stage1_verdict.json`: machine-readable Stage 1 outcome (no survivors).
- `receipt.json`, `privacy_scan.json`, `gpu_release_verification.json`, `final_complete.json`.
- Code: `experiments/gate2g_{common,math,d1,capture,analysis,report,release}.py`; tests:
  `tests/test_gate2g.py`.
