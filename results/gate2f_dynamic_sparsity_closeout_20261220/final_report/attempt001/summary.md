# Gate 2F (D-085): dynamic sparsity closing study — verdict: ABANDON (high confidence)

## Verdict in plain words

**Abandon dynamic sparsity, in high confidence, and pivot to dynamic refresh (Path A).** Nothing tested here beats the
plain fixed 95% skip (`fix@95`) across models on accuracy and real H100 time.

- **Why sparse runs fail.** Almost every sparse run departs from the dense run early, at a single close decision.
  - Most departures are harmless. The ones that matter are of two kinds:
    - About half are "fragile" items that harmless random noise of the same size also flips.
    - The rest are items that lose information under every sparse budget.
  - Whether a decision flips is predicted by the model's own confidence margin, not by the attention error. Nothing
    cheap that is visible at run time picks out the damaged items in advance.
- **H-MMX (per-layer budget split) cannot rescue that.**
  - The fused probe is exactly equivalent to Gate 2E's and 6–20x faster (5–23 ms per request).
  - The robust and live-reallocation fixes do not help. At 97% H-MMX gains on LLaDA (+2.0 to +2.5) and loses on SDAR
    (−4.8 to −6.6).
  - On the real H100 it beats fix@95's request time in 0 of 11 timed configs once the probe is paid.
- **The two cheap safety nets fail their frozen gates.** The attention × confidence trigger reaches step AUROC 0.72 /
  0.82 (needed 0.85). The two-budget self-check reaches item AUROC 0.71 on one model only (needed two). So neither
  was run live.

Scope: exploratory closing study on Gate 2E's exposed dev cohorts only (no sealed or confirmation cohort opened).
Nothing here is a held-out confirmation claim.

## How to read the names

- `fix@NN` = skip NN% of eligible KV tiles with the frozen allocator. Higher = sparser. `fix@85` is *denser* than
  `fix@95`.
- `allkept_fa4` = the same sparse kernel keeping every tile (the matched reference). `native_dense` = the
  publisher's dense attention. Deltas below are against `allkept_fa4` unless stated.
- H-MMX = a per-layer budget split solved once from a short prefill probe (budget-neutral: the same total).
  `:rob` = robust (mean-curve) layer need; `:live` = re-solve the split at every refresh call; `c2` / `c1.5` =
  how far one layer may move from the nominal budget.
- "Changed item" = the score moved by at least the change threshold. "phi" = overlap of two changed-item sets
  (0 = unrelated, 1 = identical).
- EffKV = attention work actually done, as a fraction of eligible tiles (probe/discovery charged).

## What was run

- One H100 (exclusive process + private MPS, UUID lock), lease 09:17Z–14:26Z: **5.14 GPU-hours** (target 6.5–8.0, hard
  cap 9.0). Released and verified: Default mode, 0 MiB, 0%, 0 compute apps, 0 uncorrected ECC; all 5 timing blocks
  locked at 1755 MHz and reset (`-rgc`).
- Items: Gate 2E's exposed dev cohorts only. SDAR and LLaDA: RULER 8K / 16K / 32K (26 each) + LongBench-v1 (42);
  LLaDA also LongBench-v2 (24, WS3 only). DG: LongBench-v1 (42) and LongBench-v2 (24). The fixed-tier arms
  (`fix@85/90/97`) for SDAR / LLaDA come from Gate 2E / 2D records of the same items.
- Every Gate 2F re-run of a Gate 2E arm was byte-identical: SDAR fix@95 with the dense shadow attached (120
  items), LLaDA all-kept and fix@95 (120 + 120), `hmmx@97:c2` (222). DG is deterministic within a process (`fix@95` repeat: 42/42 identical), so all DG arms of a cell
  ran in one process.

| Run | What | Items x arms |
|---|---|---|
| `ws12_sdar/attempt001`, `attempt002` | SDAR fix@95 with a dense shadow at every step, + native dense; exact Canvas-1/Call-1 audit | 120 x 2 (attempt001 stopped by an out-of-memory error at RULER-32K item 12; resumed in attempt002) |
| `ws12_llada/attempt002` | LLaDA all-kept, fix@95, native dense + Canvas-1/Call-1 audit at 5 budgets | 120 x 8 (attempt001 stopped after 2 items, same memory fix) |
| `ws1b/attempt001` | same-size noise (SDAR 4 levels/seeds, LLaDA 2 seeds) + SDAR canvas splices | SDAR 120 x 4 + 26 x 4; LLaDA 120 x 2 |
| `ws_dg/attempt001` | DG LongBench-v1: all-kept, dense PIECEWISE, fix@85/90/95/97, repeat, H-MMX live 95/97 | 42 x 9 |
| `ws3_acc/attempt001` | wave 1: `hmmx@97` c2 / rob / c1.5 / live, + fused-probe parity | SDAR 120 x 4, LLaDA 102 x 4 |
| `ws3_acc/attempt002` | wave 2: `hmmx@95` rob / live; LLaDA LongBench-v1 for `hmmx@97` rob / live | SDAR 120 x 2, LLaDA 144 x 2 + 42 x 2 |
| `ws_dg/attempt002` | DG LongBench-v2: fix@95/97, `hmmx@97:c2:uni:live`, `hmmx@97:c2:call1` | 24 x 4 |
| `ws3_e2e/attempt001` | fused-probe timing bench (valid); first decode-step suites failed before timing (retained) | — |
| `ws3_e2e/attempt002` | decode-step suites, CUDA graphs, 1755 MHz (addendum 003) | SDAR 6 configs, LLaDA 5 configs, 10 arms each |

Protocol: `protocol/gate2f_protocol.json` (frozen before any generation) + addenda 001 (noise levels, splices,
wave 2, DG LongBench-v2, timing plan), 002 (LLaDA noise level) and 003 (suite relaunch), each frozen before the runs
it governs.

## WS1 — why do fix@95 items fail?

### 1. The run splits early on almost every item, but the score usually survives

SDAR is exact here. At every fix@95 step, the runner also computed the dense decision on the very same state (a
"shadow"), so each step is a true counterfactual.

- 95% of the 120 items have at least one step where fix@95 accepts different tokens than dense would; 37% of all
  steps differ. The first difference is usually at Canvas 1, Call 1–2 (44% exactly at Canvas 1, Call 1).
- Yet the score changes on only 22% of items (16 worse, 10 better).
- Damaged items look like unaffected ones: same share of flipped steps (0.37 vs 0.37), same first-flip position
  (Canvas 1).
- The flipped row is usually the least-confident masked row (74%), with a median confidence margin of 0.045.
- Forcing one layer back to dense fixes the first flip in 40% of items; on average ~10 of 36 layers are each
  enough on their own. No single "culprit layer" exists.
- LLaDA and DG cannot be shadowed exactly. Up to the first point where fix@95's input differs from all-kept's:
  - LLaDA leaves the all-kept path on 79% of items (59% at the very first step).
  - DG leaves it on 95% (81% at the first step).
  - Every damaged item diverged, but so did most unchanged ones.

| Model (items) | Arm | Mean Δ vs all-kept [95% CI] | Changed items | Worse / better |
|---|---|---|---|---|
| SDAR (120) | fix@97 | −9.0 [−13.6, −4.5] | 26.7% | 29 / 3 |
| | fix@95 | −1.2 [−6.2, +3.8] | 21.7% | 16 / 10 |
| | fix@90 | −3.0 [−7.2, +1.3] | 19.2% | 18 / 5 |
| | fix@85 | −0.2 [−3.0, +2.9] | 10.8% | 7 / 6 |
| | native dense | +1.1 [−0.1, +3.0] | 1.7% | 0 / 2 |
| | noise ε (seed 1 / 2) | −1.0 / −0.3 | 12.5% / 16.7% | 9 / 6, 10 / 10 |
| | noise ε/4 | −0.2 | 7.5% | 5 / 4 |
| | noise ε/16 | +1.7 | 4.2% | 1 / 4 |
| LLaDA (120) | fix@97 | +1.2 [−2.7, +5.2] | 17.5% | 11 / 10 |
| | fix@95 | +1.2 [−2.9, +5.5] | 17.5% | 10 / 11 |
| | fix@90 | +3.5 [+0.7, +6.9] | 11.7% | 4 / 10 |
| | fix@85 | +3.3 [−0.3, +7.2] | 15.8% | 8 / 11 |
| | native dense | −0.8 [−2.2, +0.4] | 5.8% | 5 / 2 |
| | noise ε (seed 1 / 2) | −1.1 / +0.6 | 8.3% / 8.3% | 5 / 5, 4 / 6 |
| DG LBv1 (42) | fix@97 | −5.2 [−12.4, +1.2] | 23.8% | 7 / 3 |
| | fix@95 | −4.4 [−10.4, −0.1] | 11.9% | 4 / 1 |
| | fix@90 / fix@85 | −2.8 / −2.5 | 9.5% / 4.8% | 3 / 1, 2 / 0 |
| | dense PIECEWISE | 0.0 (all 42 outputs identical) | 0% | 0 / 0 |

### 2. Same-size harmless noise: how much is just sensitivity?

The noise arm keeps every tile and adds seeded random noise to each attention output, scaled to fix@95's typical
relative error (ε = 0.254 for SDAR, 0.1235 for LLaDA: the median over items of fix@95's median-layer error at
Canvas 1, Call 1; addenda 001–002, frozen before the runs).

- Noise of the same size changes 12.5–16.7% of SDAR items and 8.3% of LLaDA items, with no net loss. Smaller
  noise changes fewer items (SDAR: 7.5% at ε/4, 4.2% at ε/16). So the decoders are sensitive: some items flip
  under any disturbance.
- But fix@95's changed items are mostly *not* the noise's items. Overlap (phi) with each arm's changed items:

| Pair | SDAR | LLaDA |
|---|---|---|
| fix@95 vs fix@90 | 0.67 | 0.79 |
| fix@95 vs fix@97 | 0.51 | 0.71 |
| fix@95 vs noise ε (seed 1 / 2) | 0.35 / 0.25 | 0.34 / 0.34 |
| noise seed 1 vs seed 2 | 0.37 | 0.46 |
| fix@95 vs native dense | 0.09 | 0.35 |

- Reading: roughly a third to a half of fix@95's changed items are "fragile" items that random noise also flips.
  The rest are hit by every sparse budget but not by noise, and on SDAR those changes lean strongly negative
  (fix@97: 29 worse vs 3 better). That part is real missing information, not chaos.

### 3. What predicts a flipped decision?

Label: "fix@95's accepted tokens differ from dense on this exact state". Features: the attention error of fix@95
(estimated or measured), the model's own confidence margin, and their ratio (the coupled signal).

| Feature (step AUROC; false alarms at 80% recall) | SDAR (2,651 steps, 35% flipped) | LLaDA (227 censored steps, 42% flipped) |
|---|---|---|
| attention-error features alone | 0.48–0.55; 73–84% | 0.49–0.59; 73–89% |
| confidence margin alone | 0.71; 49% | 0.82; 27% |
| coupled (error / margin) | 0.71–0.72; 47–49% | 0.81–0.82; 26–31% |
| shadow at fix@85 disagrees (costs a 2nd forward) | 0.84 (71% hit, 4% false alarm) | — |
| item level: exact flip count → damaged item | 0.64 | — |

- The frozen gate (step AUROC ≥ 0.85 with ≤ 20% false alarms, and item AUROC ≥ 0.70) is not met on either model,
  so no live coupled trigger was run.
- The coupled signal adds nothing to the margin alone. What decides a flip is how close the decision already was,
  not how badly attention was approximated. That is exactly the situation in which any small disturbance flips it.

### 4. Where in the output does the damage start?

On SDAR's 26 fix@95-changed items, four splice arms switched between dense and fix@95 at a canvas boundary.

- Sparse only on Canvas 1, then dense: changes 20 of 26 items, 18 of them to exactly fix@95's score (11 of the
  26 items have only one canvas, so for them this arm *is* fix@95).
- Dense on Canvas 1, then fix@95: 6 changes, all losses (mean −5.7; fix@95 on these items: −5.5).
- Dense on Canvases 1–2, then fix@95: 1 change. Dense on Canvases 1–4, then fix@95: none.
- Caveat: these items are short (1–3 canvases), so "later canvases are safe" is *not* shown. On the 15
  multi-canvas items, the change traces to Canvas 1 alone on 8, to later canvases alone on 4 (all losses), to both
  on 1 and to neither on 2. So a change usually comes from one tipping canvas, and it is not always the first.

## WS2 — can a cheap two-budget self-check find the damaged items?

At Canvas 1, Call 1, every arm sees the same state, so comparing two budgets there is an exact, cheap probe. The
question: does disagreement between two budgets (accepted-set distance, top-token flips, confidence change, KL)
predict which items end up damaged?

| Signal at Canvas 1, Call 1 (item AUROC for damage) | SDAR (16 dmg / 120) | LLaDA (10 / 144) | DG (10 / 81) |
|---|---|---|---|
| fix@95 vs fix@85: accepted-set distance | 0.54 | 0.54 | 0.47 |
| fix@95 vs fix@85: top-token flips | 0.57 | 0.71 | 0.52 |
| fix@95 vs fix@85: max confidence change | 0.61 | 0.58 | 0.37 |
| fix@97 vs fix@90: max confidence change | 0.59 | 0.67 | 0.55 |
| fix@95 vs all-kept: accepted-set distance | 0.54 | 0.64 | 0.55 |
| KL to all-kept (needs a dense forward; reference) | 0.74 | 0.73 | — |

- The best signal reaches 0.71 on one model only, and its ranking of which cells are risky agrees weakly across
  the 9 cells (0.09–0.51). The frozen rule (≥ 0.70 on ≥ 2 models and cell-rank agreement > 0.30) fails, so the
  live closed loop (Stage 2B) was not run.
- Exact offline routing (SDAR / LLaDA trajectories are deterministic, so "send this request to the denser budget"
  replays that budget's recorded run exactly; one extra Canvas-1 forward charged):
  - fix@95 → fix@85 on SDAR: −0.9 to +0.8 vs routing the same share at random (all CIs include 0). Perfect
    hindsight routing would gain up to +5.9: the room exists, the signal cannot find it.
  - fix@97 → fix@90, top 10% routed: LLaDA 72.1 at 0.83 EffKV/canvas vs fix@95's 69.7 at 0.79 (+2.4 at 1.05x).
    SDAR 54.8 at 1.08 vs fix@95's 60.3 at 1.10 (−5.5). Opposite signs; best of four thresholds on one model.
    Exploratory only.

## WS3 — the upgraded H-MMX

### Probe cost (locked 1755 MHz)

The Gate 2E probe ran layer by layer with a host sync per layer. The fused probe launches every layer's scoring
kernel back to back and evaluates all layers' curves in one batched pass. Same inputs, same arithmetic:

- On the real runs it is exactly equivalent. On all 264 SDAR+LLaDA accuracy items the per-layer curve difference
  was 0.0 and all three tested allocations were identical. Re-running `hmmx@97:c2` gave byte-identical outputs to
  Gate 2E on all 222 items that both runs cover.
- Per request, CUDA-synchronized, median over 15 reps (synthetic Q/K at the real layer shapes):

| Model, length | Gate 2E probe + solve | Fused, standalone | Fused, reusing the FP8 key copy | One live re-solve |
|---|---|---|---|---|
| SDAR 8K | 134.2 ms | 10.8 ms | 7.0 ms | 1.9 ms |
| SDAR 32K | 193.4 ms | 22.8 ms | 9.7 ms | 4.5 ms |
| LLaDA 8K | 71.7 ms | 6.8 ms | 4.6 ms | 1.5 ms |
| LLaDA 32K | 92.5 ms | 8.8 ms | 5.5 ms | 2.2 ms |
| LLaDA 128K | 137.3 ms | 22.6 ms | 8.2 ms | 4.4 ms |

- 6–20x faster, but the < 5 ms target is met only in one case (LLaDA 8K, reusing the key copy). Most of the
  remaining time is the per-layer scan over the keys; the curve pass plus solve is 2–6 ms.
- The timing tables below charge the conservative standalone figure; the key-reuse figure is listed alongside.

### Accuracy

Wave 1 tested the shift fixes at 97% on all cells. Wave 2 (addendum 001, chosen from wave 1) tested them at 95% and
completed LLaDA LongBench-v1. Pooled over 9 SDAR+LLaDA cells (264 items), vs fix@95, item-clustered bootstrap:

| Arm | Pooled Δ vs fix@95 [95% CI] | SDAR (4 cells) | LLaDA (5 cells) | Attention work vs fix@95 (SDAR / LLaDA) |
|---|---|---|---|---|
| fix@97 | −3.6 [−5.9, −1.3] | −7.8 | −0.1 | 0.85 / 0.83 |
| `hmmx@97:c2` (Gate 2E, re-run byte-identical) | −0.8 [−3.3, +1.9] | −4.8 | +2.5 | 1.00 / 1.04 |
| `hmmx@97:c2:rob` | −1.1 [−3.9, +1.8] | −4.8 | +2.0 | 1.04 / 1.02 |
| `hmmx@97:c2:live` | −1.7 [−4.3, +1.1] | −6.6 | +2.4 | 1.01 / 1.04 |
| `hmmx@97:c1.5` (8 cells) | −5.0 [−7.6, −2.6] | −8.9 | −0.5 | 1.01 / 1.14 |
| `hmmx@95:c2` (Gate 2E) | −1.0 [−2.9, +0.8] | −2.0 | −0.1 | 1.15 / 1.20 |
| `hmmx@95:c2:rob` | −0.4 [−2.5, +1.8] | −2.4 | +1.3 | 1.12 / 1.18 |
| `hmmx@95:c2:live` | −1.6 [−3.3, −0.2] | −4.2 | +0.5 | 1.17 / 1.18 |

- No shift fix beats plain `hmmx@97:c2`. The robust layer need and live re-solving change which layers get budget
  but not the outcome.
- The split pattern is model-specific and stable: H-MMX helps LLaDA (+2.0 to +2.5 at 97%) and hurts SDAR
  (−4.8 to −6.6 at 97%) in every variant.
- Charged honestly, H-MMX at 97% does about as much attention work as fix@95, because the probe and discovery
  scans are paid per request and these outputs are short. So it is not a cheaper way to reach fix@95's accuracy.
- DG (5 GLOBAL layers, vLLM PIECEWISE; all arms of a cell in one process):

| DG cell | fix@95 | fix@97 | `hmmx@97:c2:uni:live` | `hmmx@97:c2:call1` | `hmmx@95:c2:uni:live` |
|---|---|---|---|---|---|
| LongBench-v1 (42) | 38.2 | 37.4 | 36.4 (6.6 re-solves/req) | — | 38.8 |
| LongBench-v2 (24) | 37.5 | 41.7 | 29.2 (58.5 re-solves/req) | 41.7 | — |

  On DG the live re-solve at 97% loses to fix@95 on both cells (−1.7 and −8.3). One LongBench-v2 item is worth
  4.2 points, so the fix@95 / fix@97 / call1 differences there are within one or two items.

### Real H100 decode time including the probe

Decode steps were timed with CUDA graphs at 1755 MHz on Gate 2E's frozen suite. Each policy's measured rates were
applied: refresh share, calls per canvas and its own calls per request. Three levels are reported separately in
`ws3_fused_probe_e2e_1755mhz.csv`: attention module, decode step and request time `W`. Request time vs fix@95
(< 1 = faster):

| Model, batch x length | fix@97 | `hmmx@97:c2`: decode only / + probe once per batch / + probe per request | `hmmx@97:c2:rob` (same three) |
|---|---|---|---|
| SDAR 1 x 8K | 1.01 | 1.03 / 1.15 / 1.15 | 1.06 / 1.19 / 1.19 |
| SDAR 8 x 8K | 1.00 | 1.02 / 1.10 / 1.68 | 1.05 / 1.13 / 1.71 |
| SDAR 1 x 32K | 1.00 | 1.02 / 1.14 / 1.14 | 1.00 / 1.12 / 1.12 |
| SDAR 8 x 32K | 0.95 | 0.98 / 1.05 / 1.55 | 0.96 / 1.03 / 1.54 |
| LLaDA 8 x 8K | 1.03 | 1.06 / 1.14 / 1.73 | 1.06 / 1.15 / 1.74 |
| LLaDA 8 x 32K | 0.99 | 1.03 / 1.13 / 1.84 | 0.98 / 1.08 / 1.79 |
| LLaDA 4 x 128K | 0.83 | 0.96 / 1.03 / 1.24 | 0.74 / 0.81 / 1.02 |

- Across all 11 configs, `hmmx@97:c2` beats fix@95 in 3 decode-only, 0 with the probe charged once per batch (the
  most generous charge) and 0 with Gate 2E's per-request charge.
- The best variant (`:rob`) beats fix@95 in 1 config even under the most generous charge (LLaDA 4 x 128K, 0.81x).
  There its accuracy equals fix@95's (16.7 vs 16.7 on 24 LongBench-v2 items) and SDAR has no such config.
- Why there is no speed-up even before the probe: the per-step attention saving at 97% vs 95% is small at these
  lengths (decode step 15.3 vs 16.2 ms at SDAR 8 x 32K; 10.84 vs 10.88 ms at LLaDA 8 x 8K), and H-MMX runs slightly more
  denoising calls per request (SDAR 10.0 vs 9.7 at 8K; LLaDA 7.8 vs 7.4). fix@97 gets the same step saving
  without the extra calls or the probe, and it is the cheapest arm in 8 of 11 configs (fix@95 or dense in the
  other 3).
- Live re-solving costs 1.5–4.5 ms per re-solve, 2.5–5.3 re-solves per request on these cells: it is the slowest
  H-MMX variant everywhere.

## Decision against the frozen bar

The bar (frozen in `gate2f_protocol.json` before any generation): promote only if
(a) an upgraded H-MMX at 97/98% is within 0.5 points of fix@95, pooled over SDAR + LLaDA, with each model at −1.0 or
better, and its total W + probe beats fix@95 in ≥ 2/3 of timed configs including both models; or (b) an upgraded
H-MMX at 95% beats fix@95 by ≥ +1.5 points pooled, with a CI excluding 0, at ≤ 1.05x total W; or (c) a WS1 / WS2
rule clearly dominates fix@95 on (accuracy, real E2E).

| Route | Needed | Best measured | Met? |
|---|---|---|---|
| (a) accuracy | pooled ≥ −0.5, each model ≥ −1.0 | `hmmx@97:c2` −0.8 pooled; SDAR −4.8 | No |
| (a) speed | beats fix@95 in ≥ 2/3 of configs, both models | `hmmx@97:c2` 0 of 11; best variant (`:rob`) 1 of 11, only with the probe charged once per batch | No |
| (a) 98% | only if 97% reaches fix@95 | not unlocked | — |
| (b) | ≥ +1.5, CI excluding 0, ≤ 1.05x W | `hmmx@95:c2:rob` −0.4 [−2.5, +1.8] at 1.06–1.89x total W | No |
| (c) WS1 trigger | step AUROC ≥ 0.85, ≤ 20% false alarms, item AUROC ≥ 0.70 | margin-coupled 0.72 (SDAR) / 0.82 (LLaDA); 26–49% false alarms; item 0.64 | No (not run live) |
| (c) WS2 self-check | item AUROC ≥ 0.70 on ≥ 2 models, cell-rank > 0.30 | 0.71 on LLaDA only (same signal: SDAR 0.57, DG 0.52) | No (Stage 2B not run) |

**Verdict: ABANDON dynamic sparsity, in high confidence.** Pivot to Path A (dynamic refresh).

Why high confidence, not just "not significant":
- Every route fails on more than one independent count. Accuracy fails on SDAR in every H-MMX variant, and speed fails in every
  config even with the probe charged once per batch, which is generous.
- The mechanism explains the failure instead of leaving it open:
  - Sparse damage hinges on single close decisions. Their flips are predicted by the model's own margin, not by the
    attention error (WS1 §3).
  - About half of the changed items are fragile enough that harmless noise also flips them (WS1 §2).
  - A self-check cannot find them in advance (WS2): perfect hindsight routing would gain +5.9, but no signal at
    Canvas 1 can find those items.
  - A smarter per-layer split moves budget between layers, but the losses are not concentrated in a fixable layer
    (about 10 of 36 layers are each sufficient to rescue a flip).
- The one consistent positive, H-MMX on LLaDA (+2.0 to +2.5 at 97%), comes with an equally consistent negative on
  SDAR (−4.8 to −6.6). On real hardware it is also slower than fix@95 once the probe is paid.

## What is proven, what is only measured

- Exact by construction:
  - SDAR's step counterfactuals: the dense shadow runs on the very same state.
  - Canvas-1/Call-1 comparisons on all models: the state is shared by every arm.
  - The fused probe's equivalence to Gate 2E's probe: curve difference 0.0 and identical allocations on all 264
    items, plus byte-identical re-runs.
  - Offline routing replays on SDAR / LLaDA: trajectories are deterministic and re-runs byte-identical.
- Measured, with sampling error:
  - All accuracy deltas and AUROCs.
  - Overlap (phi) between changed-item sets.
  - The share of changes explained by noise.
  - All timing. Medians come from CUDA-synchronized repetitions; the probe bench uses synthetic Q/K at the real
    layer shapes.
- The LLaDA "+2.4 at 1.05x" routing result and every per-cell H-MMX gain are exploratory (best of several, exposed
  items).

## Limits

- All items are exposed dev items already examined in Gates 2D/2E; nothing here is held-out confirmation. The
  verdict is negative, so this matters less: a held-out panel would have to *reverse* consistent cross-model
  failures.
- Small damaged sets (SDAR 16, LLaDA 10, DG 10 items) limit AUROC precision; the strongest signals miss the frozen
  bars by wide margins rather than by noise.
- LLaDA and DG step-level analyses are censored at the first divergence (no exact shadow); the SDAR analysis is
  exact.
- The splice test covers only short outputs (1–3 canvases).
- The 95% H-MMX timing rows use Gate 2E's recorded `:prof` per-layer maps as a stand-in for the plain / robust split
  (same per-refresh total; addendum 003). The 97% rows use the exact recorded maps of `hmmx@97:c2`.
- DG decode timing was not re-run: DG H-MMX at 97% already loses accuracy to fix@95 while doing 0.80–1.05x its work.
- The fused probe misses the < 5 ms target except in one case (LLaDA 8K, reusing the key copy); a further kernel
  merge would not change the verdict, because `hmmx@97:c2`'s decode-only time already loses to fix@95 in 8 of 11
  configs.

## Files

`final_report/attempt001/`:
- `summary.md` (this file), `receipt.json`, `privacy_scan.json` (0 findings), `gpu_release_verification.json`,
  `final_complete.json`.
- `ws1_failure_autopsy.csv`: per-arm outcome tables, changed-set overlap, censored divergence, SDAR exact first-flip
  autopsy (per item and summary).
- `ws1_coupled_signal_audit.csv`: step and item AUROC of attention / margin / coupled features.
- `ws2_counterfactual_audit.csv`: Canvas-1/Call-1 two-budget signals (per cell, pooled, cell-rank agreement) and exact
  offline routing.
- `ws3_hmmx_refined.csv`: per-cell and pooled H-MMX accuracy / attention work, fused-probe parity.
- `ws3_fused_probe_e2e_1755mhz.csv`: decode-step suites with probe / live-re-solve charges (three levels).
- `ws3_fused_probe_timing_1755mhz.csv`: the probe bench.

Code: `experiments/gate2f_*.py`, tests `tests/test_gate2f.py` (26 pass). Frozen kernels, prior `results/gate2*` and
`Global_Supervisor/` unchanged (read-only check in `receipt.json`). Raw shards (token ids, per-row arrays) stay in
the 0700 `private/`; `private_cache/` purged.
