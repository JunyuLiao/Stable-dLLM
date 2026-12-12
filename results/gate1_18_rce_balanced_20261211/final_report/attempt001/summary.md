# Gate 1.18 (D-056): RCE selector + BalancedSparse-SM90 co-design: FAST-FAIL at Stage 0, NO-GO

Source base `570da11c0` on `multi-models`. Stage 0A committed the Gate 1.17 code (`b1db24e7f`) and the governance docs
and public Gate 1.17 report (`570da11c0`). Nothing was pushed, and nothing was committed after Stage 0A. The Gate 1.18
code is uncommitted: `experiments/gate1_18_*.py` and `tests/test_gate1_18_*.py`.

- The frozen kernels `e4fdf1e8…` (Gate 1.11) and `146f1750…` (Gate 1.13) were SHA-256 asserted in every stage and are
  unchanged.
- `Global_Supervisor/`, the Gate 1.17 sources, the Gate 1.18 design reviews and the SDAR and LLaDA2.2 weights match the
  Stage 0A snapshot byte for byte.
- Only exposed development cohorts were used (`ruler32k_cal`, n = 26 per model). Their SHA-256 overlap with the sealed
  inventory and the Gate 2 seed is zero, and no Gate 2 reserve was opened.
- Every SDAR model run (hygiene s1–s3, capture, smoke) ran under the Gate 1.16 flash-attn RMSNorm `num_warps` pin, with
  a receipt.

**Verdict: NO-GO.** No RCE variant cleared G0.1–G0.5, so the pre-registered FAST-FAIL rule applied:
- Stage 2 selector generation and Stage 3 were skipped.
- The Stage 1 consumer proof ran on Primal and Gate 1.17 maps.
- Closeout came at 1.106 GPU-h, against the < 3.5 GPU-h FAST-FAIL budget.

The Partial-Win clause (BalancedSparse passes C1 and C2 symmetrically on Primal) is **not met**. BalancedSparse is not
recorded for adoption under D-057.

| Criterion | Result |
|---|---|
| C1. Provenance, determinism, hygiene | **FAIL**. Pass: Gate 1.17 commits clean, SDAR pin active, LLaDA residual ≤ 0.5 % (pinned routing), G1.1 parity + batch invariance, 0 timed captures. Fail: SDAR residual −1.4 to −2.1 %, the RCE kernels recompile and spill (the consumer alone is clean), and E2E graph parity is not run (Stage 3 skipped). |
| C2. Standalone consumer proof | **FAIL**. G1.3 fails. On real Primal maps BalancedSparse is slower than tuned FoldedSparse in every C2 cell (held, same map: LLaDA 8×32K 1.107×; SDAR 1× / 4× / 8×32K 1.082× / 1.097× / 1.264×). |
| C3. Powered accuracy | **FAIL**: not run (FAST-FAIL); unevaluated cells count as failed. |
| C4. Per-request frontier, budget regret | **FAIL**: not run (FAST-FAIL). |
| C5. Operational and sealing hygiene | **pass**. 1.106 GPU-h. Release verified: Default, 0 MiB, 0 clients, 0 ECC, clocks reset. 0 privacy findings (87 public files), every `private/` 0700, purge receipts (821 files with SHA-256), frozen kernels / Global_Supervisor / weights / sealed inventory untouched. |

## Stage 0B: E2E hygiene, capture and FP64 selector screen

### E2E hygiene

The check is the non-attention step residual relative to dense, measured on synthetic 8×32K states with real weights.
- The SM clock was locked at 1755 MHz, and the arm order was freshly shuffled every round.
- The diagnostic rounds (p1, r1, r2) found the bias: unlocked boost clocks under the 700 W software power cap, plus a
  fixed rotation order, moved the residual by 0.5–0.8 % even between two identical maps.

| Model, routing | primal | primal_dup (same map) | skewed | ≤ 0.5 % |
|---|---|---|---|---|
| LLaDA, pinned routing (s1 / s2 / s3) | 0.014 / 0.008 / −0.005 % | 0.092 / 0.064 / 0.069 % | 0.219 / 0.220 / 0.214 % | **pass** |
| LLaDA, native routing | 4.60 / 4.59 / 4.57 % | 4.59 / 4.56 / 4.57 % | 2.27 / 2.25 / 2.23 % | fail |
| SDAR | −1.99 / −2.00 / −2.05 % | −1.74 / −1.38 / −1.48 % | −2.01 / −1.86 / −2.24 % | fail |

- **LLaDA native routing.** The native MoE routing sends tokens to different experts in different arms, so the step
  does different expert work. This is a real effect of the synthetic states, not timer noise. Pinning the routing to
  the dense pass's assignment removes it.
- **SDAR.** The sparse arms' non-attention time is about 2 % lower than dense, consistently across all three rounds.
  The cause was not isolated. One hypothesis, not tested: dense attention streams far more K/V through L2/HBM and slows
  the following MLP.

### Capture and screen

| Capture | Items | Layer events | Probe points |
|---|---|---|---|
| LLaDA `ruler32k_cal` | 26 | 2,980 | 41 |
| SDAR `ruler32k_cal` | 26 | 8,820 | 40 |

The screen's SHA-256 is `eb4ce357…`. The HumanEval captures were not run, for the reason given under "What was not
run".

**λ calibration.** For each variant, the calibrated λ is the smallest grid point whose mean kept tiles are ≤ Primal's.
One cross-model λ was available for every variant:

| Variant | λ | LLaDA kept (Primal 24.3) | SDAR kept (Primal 24.1) |
|---|---|---|---|
| rce_head | 1.024 | 9.7 | 6.9 |
| rce_gqa | 1.024 | 24.3 | 15.9 |
| rce_layer | 2.048 | 10.6 | 20.5 |

**Union inflation φ at λ (rce_head).** LLaDA 2.53 (Primal 2.39), SDAR 2.76 (Primal 2.24).

| Gate | rce_head | rce_gqa | rce_layer |
|---|---|---|---|
| G0.1 dead-head / sunk needle | fail (degenerate, see note) | fail | fail |
| G0.2 proxy validity (ρ ≥ 0.80, tightness ≤ 3.0×, violations ≤ 1 %) | fail: ρ 0.984 / 0.979, tightness **4.78 / 4.38** | fail: ρ 0.984 / 0.982, tightness **4.87 / 4.48** | fail: ρ 0.987 / 0.986, tightness **14.5 / 19.8** |
| G0.3 matched-work error ÷ Primal (≤ 0.85 on ≥ 6/8 cells; t0) | fail: 1.21–1.58, 0 cells | fail: 1.32–2.34, 0 cells | fail: 0.88–1.04, 0 cells |
| G0.4 KL CV ÷ Primal ≤ 0.50, adaptation ≥ 2.0× | fail: 1.26 / 0.84; 2.37 / 1.47 | fail: 0.84 / 0.65; 1.85 / 1.47 | fail: 0.89 / 1.65; 2.72 / 1.08 |
| G0.5 accept-set agreement ≥ Primal | LLaDA 0.537 = 0.537; SDAR 0.50 < 0.725 | fail | fail |

Model pairs read LLaDA / SDAR. Every proxy has violation rate ≤ 0.014 % and Spearman ρ ≥ 0.979; tightness is the
failing part of G0.2.

**G0.1 note.** The synthetic half is degenerate. A λ calibrated with real ω (‖W_O‖₂) and σ is transferred to the ω = 1
synthetic problem, and there every selector keeps 0 optional tiles, including the needle. The real-data half had no
qualifying pure-sink or sunk-needle events. The decision does not depend on G0.1, because every variant also fails
G0.2, G0.3 and G0.4. The controls fail as predicted on the synthetic problem:
- `postbos_renorm` keeps 40 pure-sink tiles.
- `rel_topp` keeps 45.
- `val_err` drops the needle.

**Main finding: at equal kept tiles, ranking by the residual-normalized centered value-contrast cost raises the true
projected error relative to Primal's mass-based R1-Geo ranking.**

The metric is the per-layer RMS of ‖W_O(ô − o)‖ / σ at equal kept tiles per layer-request, divided by Primal's (t0 /
held):

| Variant | LLaDA niah | LLaDA agg | LLaDA qa_vt | SDAR niah | SDAR agg | SDAR qa_vt |
|---|---|---|---|---|---|---|
| rce_head | 1.25 / 1.29 | 1.31 / 1.33 | 1.21 / 1.26 | 1.37 / 1.39 | 1.58 / 1.55 | 1.50 / 1.38 |
| rce_gqa | 1.52 / 1.51 | 1.60 / 1.54 | 1.32 / 1.31 | 2.00 / 1.91 | 2.34 / 1.94 | 1.88 / 1.66 |
| rce_layer | 0.88 / 0.91 | 0.90 / 0.92 | 0.93 / 0.93 | 0.92 / 0.93 | 0.95 / 0.93 | 1.04 / 0.96 |

The same screen also scored the exact centered oracle and the controls on the same six cells (t0 / held ranges):
- Exact centered oracle: LLaDA 1.24–1.67, SDAR 1.50–1.84.
- `rel_damp`: 0.94–1.17.
- `postbos_renorm`: 1.11–1.34.
- `val_err`: 1.10–1.35.

Even the exact oracle ranking, which uses the true per-tile cost, loses to Primal at equal work. The additive per-tile
bound c_it is a valid upper bound: violations are ~0 and Spearman is 0.98. But it is 4–5× loose per head and 14–20×
per layer, and summing it tile by tile ignores how the dropped tiles' contributions cancel and renormalize. Selecting
tiles by their bound contribution is therefore not error-optimal. rce_layer comes closest, at 0.88–0.95 on 5 of 6
cells, but no cell reaches the 0.85 bar.

## Stage 1: BalancedSparse consumer proof (FAST-FAIL scope)

- **Implementation.** BalancedSparse is a Triton persistent kernel with a fixed chunk size C, a strided work list and a
  deterministic in-kernel semaphore merge with an inline BOS-0 fold. It runs in GQA-union mode (BLOCK_M = 128) or
  per-head mode.
- **Configuration.** Every consumer was given its best configuration on the real map at the middle layer, chosen from
  C ∈ {8, 16, 32}, grid ∈ {1, 2}× SMs, and both modes. FoldedSparse got splits {1, 2, 4, 8}, and ChunkPack got the
  same splits.
- **FlashInfer.** Unavailable in the pinned env: its JIT `plan` build failed (Ninja).
- **Timing conditions.** H100 at a locked 1755 MHz, CUDA-graph replays, 21 rounds × 10 repeats, 0 timed captures or
  compiles.

| Gate | Result |
|---|---|
| CUDA tests (BF16) | 11 / 11 after fixes (see the exploration log); interpreter (FP16) 11 / 11 |
| G1.1 exactness + bitwise batch invariance | **pass**: within the FA4 BF16 envelope on real uncapped maps, bitwise across 100 replays, bitwise per-unit invariance when other requests' maps change, selector parity |
| G1.2 edges, recompiles, spills | **consumer pass**: k_u = 0 including a fully empty unit, k_u = T, partial last tile, empty tail slots, tile 0 omitted; 0 unseen-length recompiles; 0 spills in `_balanced`. **Full gate fail**: the fused RCE selector `_rce_select` spills 742 at 255 registers, and `_rce_disc` / `_rce_select` recompile on unseen lengths |
| G1.3 skew immunity (≤ 5 % growth; ≥ 70 % of copy BW at B ≥ 4) | **fail** (table below) |
| G1.4 symmetric break-even | not applicable (no RCE winner); the symmetric Primal / Cond results are below |
| D512 probe | rows = 32: compiles, 0 spills, exact (5.6e-4) and finite with an empty unit. rows = 64: infeasible (needs 320 KB shared memory > 227 KB). No DG paged-FA4 comparison on real maps |

**G1.3.** Fixed-sum skewed synthetic maps at 33,856 tokens; max_k_u sweeps 1–8× the mean, with mean_k_u = 5 % of T.
Each entry is the worst-case latency growth across the sweep, followed by the minimum unique-byte bandwidth as a
fraction of measured copy bandwidth (3,014 GB/s):

| Cell | Balanced GQA | Balanced per-head | FoldedSparse |
|---|---|---|---|
| LLaDA B = 1 / 4 / 8 | 40.9 / 12.6 / 3.7 %; BW 0.08 / 0.27 / 0.37 | 54.6 / 43.7 / 55.4 % | 211 / 233 / 294 % |
| SDAR B = 1 / 4 / 8 | 34.7 / 4.5 / 1.3 %; BW 0.15 / 0.36 / 0.40 | 46.8 / 64.5 / 92.3 % | 198 / 295 / 159 % |

BalancedSparse in GQA mode is far more skew-robust than FoldedSparse, whose latency grows 1.6–2.9× across the sweep.
It still misses the ≤ 5 % bar at B = 1 and at LLaDA B = 4, and it reaches at most 40 % of copy bandwidth.

**G1.4.** Real maps, held per-layer time summed over layers. Each entry is BalancedSparse ÷ FoldedSparse on the same
map, as ratio [one-sided 95 % upper bound]:

| Maps | LLaDA 1× | LLaDA 4× | LLaDA 8× | SDAR 1× | SDAR 4× | SDAR 8× |
|---|---|---|---|---|---|---|
| Primal@95 capped, Stage 0 capture | 1.216 | **0.926** | 1.107 | 1.082 | 1.097 | 1.264 |
| Primal uncapped, Stage 0 capture | 1.040 | **0.802** | **0.971** | **0.901** | **0.956** | 1.142 |
| Primal@95, Gate 1.17 recorded | 1.209 | **0.907** | 1.094 | 1.068 | 1.105 | 1.272 |
| Cond-Winner `cond:damp:0.50:c128`, Gate 1.17 recorded | **0.812** | **0.863** | **0.976** | 1.007 | 1.013 | 1.146 |

The one-sided upper bounds are within 0.002 of the ratios, so each ratio is effectively exact. Bold marks cells where
BalancedSparse is faster.

BalancedSparse helps where FoldedSparse is skew-bound: uncapped and Cond maps, and LLaDA at B = 4. On the capped
Primal maps of the C2 cells it is 8–27 % slower.

Amortized with refresh (f = 1/4; the refresh runs the arm's own selector, packs its map and consumes it), BalancedSparse
on Primal maps is 1.30–1.73× FoldedSparse. The torch pack (sort and scatter) dominates its refresh.

Step totals at LLaDA 8×32K (µs per step over 20 layers):

| Arm | µs / step |
|---|---|
| Dense SplitDenseFused | 3,908 |
| EM@2B | 2,473 |
| Primal@95 + Folded | 1,757 |
| Primal@95 + Balanced | 2,321 |

## What was not run, and why

- **Stage 2** (λ freeze, Tier 1 / Tier 2 accuracy) **and Stage 3** (symmetric E2E frontier, per-request W_req, budget
  regret, `e2e_parity.json`): skipped by the pre-registered FAST-FAIL rule. Their report files state `not_run`.
- **HumanEval captures:** the Stage 0B chain was stopped after the two calibration captures. All three LLaDA G0.3 cells
  were already above 0.85× for every variant, so ≥ 6/8 was impossible. The SDAR calibration capture still completed, and
  the official decision used both models.
- **DiffusionGemma:** not run (no DG capture hook, no DG runner). C3's DG cells count as failed.
- **Causal swaps** (best effort): not run.

## Files

- `go_no_go.json`: C1–C5, Partial-Win clause, consumer-only C1, pin receipts.
- `stage0_decision.json`, `physics_audit.json`, `e2e_hygiene_audit.json`.
- `stage1_consumer_bench.csv`: both map sources, per layer, with the chosen config and mode.
- `hygiene.json`, `privacy_scan.json`, `purge_receipt.json`, `gpu_release_verification.json`, `clock_reset.json`,
  `receipt.json`.
- `lambda_freeze.json`, `stage2_matrix.csv`, `task_clustered_comparisons.json`, `budget_regret.json`,
  `per_request_frontier.csv`, `e2e_parity.json`: `not_run` (FAST-FAIL).
- Full Stage 0 screen: `../../stage0_forensic/attempt001/selector_screen.json`.
- Stage 1 artifacts: `../../stage1_kernels/attempt001/` (post-fix re-verification in `rerun_emptyunit_fix/`;
  Gate 1.17-map G1.4 in `g117_maps/`).
- `exploration_log.md`: every deviation, bug and fix.
