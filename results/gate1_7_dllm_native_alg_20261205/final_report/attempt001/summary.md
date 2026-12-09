# Gate 1.7 dLLM-native sparse attention: final report, attempt 001

**Verdict: REDESIGN. Do not open Gate 2 with Wave-JTC, W1 or W2 as frozen.**

Gate 1.7 found one robust, dLLM-specific improvement and no method that beats the cleanest
baselines at matched latency.

- **The improvement.** A commit-synchronized extra refresh at canvas call 2 ("rc2") fixes
  Wave-JTC's worst cell: LLaDA RULER4K 97%, +5.85 / +6.28 pp with CIs excluding 0.
- **Quality.** Neither frozen winner beats Exact Mass @2B in any cell. Both stay 8.0–8.5 pp below
  all-kept at RULER4K 97%.
- **LLaDA latency.** rc2's gain is paid for in refresh cost. Against a correctly tuned split-KV
  dense baseline, the LLaDA sparse path is at parity at 4K and slower at 32K and 128K.
- **End-to-end on LLaDA.** Attention is under 1% of the measured step cost, so no attention change
  can produce an end-to-end speedup there.
- **DiffusionGemma.** The operator advantage is real: W1 is 0.50× split-KV dense attention per
  call. But n=15 GraphWalks cannot rank methods (the implementation-noise floor is about ±20 pp).
  W2's ESTRA tail collapses at B=256 (19.78 vs dense 53.05, CI excludes 0).

Run conditions:
- The H100 was released clean at 11.50 GPU-h (`gpu_release_verification.json`: Default, 0 MiB,
  0 clients, 0 ECC).
- About 2.7 GPU-h of that was an idle reservation during an agent session gap, disclosed in
  `exploration_log.md`.
- All cells use exposed development cohorts. Gate 2 reserves were never accessed.

Conventions:
- CIs are 10,000-draw paired stratified bootstraps (RULER strata = task, seed 1729).
- "Skip" is physical GLOBAL tile skip. LLaDA2.2-mini has no LOCAL layers.
- On DiffusionGemma the LOCAL layers are dense (LOCAL skip 0.00%, asserted in every audit). The
  overall-denominator skip (GLOBAL + LOCAL tile-calls) is listed separately.
- Clean W ratios against archived controls are cross-session. W1-vs-W2 ratios are same-session.

## Stages

| Stage | Content | Directory |
|---|---|---|
| 0 Hygiene | v2 kernels (structural `drift=False`, no `anchor`/`mean_k`, `do_not_specialize` geometry, zero-read commit-time `v_norm`/`v_std`/`v_rad`); 130/130 LLaDA output identity; DG parity probe; exit-134 probe | `stage0_hygiene/attempt001/` |
| 1 Attribution and latency | 4 tail arms × 3 panels; real-mask latency vs split-KV dense; B_lat from real masks; live B_lat | `stage1_attribution_latency/attempt001/` |
| 2 Exploration | Idea A (A0/A1/A2), Idea B (B1 drift diagnostic, B3 rc2), Idea C (C1 capped exact budget, C2 aggregation; C3 infeasible) | `stage2_exploration/attempt001/` |
| 3 Full verification | 2 frozen winners × 8 cells, full mode, 0 timed captures; winner latency on real maps | `stage3_full_verify/attempt001/` |
| 4 Closeout | this report, tables, receipts, H100 release | `final_report/attempt001/` |

## Frozen winners

The spec is `stage3_full_verify/attempt001/frozen_winner_spec.json` (sha256 08346a73…). It was
frozen at 16:04:44Z, before the first Stage 3 job (16:27:59Z).

- **W1 `wave_qk_bos0_rc2`** = `wave:frozen:2:none:rc2`.
  - Gate 1.6 Wave selection: worst-row cumulative exact mass, frozen per-panel ε, cap
    min(opt, max(3, ⌈2B⌉)).
  - No tail; exact BOS-0 fold.
  - Refresh at canvas calls 1, 5, 9, … plus call 2.
  - Its HumanEval ε is the Gate 1.6B transductive skip lock (disclosed).
- **W2 `capmass2b_estra_rc2`** = `budget:mass:2:estra_var:rc2`.
  - Zero-calibration global top-(U·B) exact mass with a per-unit cap of max(3, ⌈2B⌉). Physical skip
    equals Exact Mass @B.
  - ESTRA variance tail clamped to the exact log-mass; BOS-0; rc2.

## Stage 3 accuracy (full mode; every winner leaf: 0 timed Triton / 0 CuTe / 0 captures)

| Cell (n) | W1 | W2 | Wave-JTC | EM@2B | EM@B | all-kept / dense |
|---|---|---|---|---|---|---|
| LLaDA RULER4K 97 (130) | 73.14 | 73.58 | 67.29 | 72.47 | 44.64 | 81.63 |
| LLaDA RULER4K 95 (130) | 80.36 | 78.82 | 80.46 | 80.28 | 70.94 | 81.63 |
| LLaDA HumanEval 50 (164) | 81.71 | 81.71 | 79.88 | 81.10 | 67.07 | 84.15 |
| LLaDA RULER32K 95 (26) | 89.87 | 88.72 | 87.95 | 90.26 | 81.79 | 90.26 |
| LLaDA RULER32K 97 (26) | 86.41 | 88.33 | 88.72 | 87.56 | 83.33 | 90.26 |
| DG GW-45K B=64 (15) | 39.64 | 37.72 | 55.87 (frozen) / 47.80 (v2) | 48.12 | 13.13 | 53.05 |
| DG GW-45K B=256 (15) | 46.18 | **19.78** | 46.80 | 47.45 | 48.29 | 53.05 |
| DG HumanEval 50 (164) | 94.51 | 96.34 | — | 94.51 | — | 94.51 |

Paired differences (pp, 95% CI) and N/C ratios:

| Cell | W1 − all-kept/dense | W1 − EM@2B | W1 − Wave-JTC | W2 − all-kept/dense | W2 − EM@2B | W2 − Wave-JTC |
|---|---|---|---|---|---|---|
| RULER4K 97 | −8.49 [−12.88, −4.23]; N/C ×1.26 | +0.67 [−4.35, +5.58] | **+5.85 [+0.42, +11.47]** | −8.05 [−11.08, −5.04]; N/C ×1.20 | +1.10 [−2.33, +4.60] | **+6.28 [+1.33, +11.49]** |
| RULER4K 95 | −1.27 [−3.04, +0.81] | +0.08 [−1.82, +2.23] | −0.10 [−1.97, +2.03] | −2.81 [−5.33, −0.24] | −1.46 [−2.63, −0.29] | −1.64 [−4.23, +0.96] |
| HumanEval 50 | −2.44 [−7.93, +3.05] | +0.61 [−4.88, +6.71] | +1.83 [−3.66, +7.32] | −2.44 [−6.71, +1.83] | +0.61 [−3.66, +4.88] | +1.83 [−3.66, +7.32] |
| RULER32K 95 | −0.38 [−0.77, 0.00] | −0.38 [−0.77, 0.00] | +1.92 [0.00, +3.85] | −1.54 [−1.54, −1.54] | −1.54 [−2.31, −0.77] | +0.77 [−0.77, +2.31] |
| RULER32K 97 | −3.85 [−5.38, −2.31] | −1.15 [−3.08, +0.77] | −2.31 [−5.38, +0.77] | −1.92 [−3.08, −0.77] | +0.77 [0.00, +1.54] | −0.38 [−3.08, +2.31] |
| GW-45K B=64 | −13.41 [−40.00, +13.16]; N/C ×0.62 | −8.48 [−31.24, +13.97] | −16.23 [−42.44, +9.58] (frozen) | −15.33 [−41.81, +11.16] | −10.40 [−33.39, +12.46] | −18.15 [−43.30, +6.03] |
| GW-45K B=256 | −6.87 [−33.85, +20.00] | −1.27 [−33.11, +31.95] | −0.62 [−26.80, +26.22] | **−33.27 [−59.65, −13.27]** | **−27.67 [−51.51, −7.67]** | **−27.02 [−52.03, −6.97]** |
| DG HumanEval 50 | 0.00 [−4.27, +4.27] | 0.00 [−4.27, +4.27] | — | +1.83 [−2.44, +6.10] | +1.83 [−1.83, +6.10] | — |

Additional comparisons:
- **GW-45K B=64 vs the live latency-matched EM@B_lat (EM@82, 46.27):** W1 −6.63 [−20.18, +0.46],
  W2 −8.55 [−23.62, 0.00].
- **W1 − W2, same session:** RULER32K 95 +1.15 [+0.77, +1.54]; GW-45K B=256 +26.40 [−0.04, +53.33].
  All other cells n.s.

Skip values:
- Skip is matched to the reference arms within about 0.5 pp on RULER (W1 96.93 / 95.09 / 94.56 /
  97.32%; W2 96.65 / 94.99 / 94.89 / 96.88%).
- HumanEval: W1 47.80%, W2 45.70% (EM@B 45.68%).
- DG GW-45K GLOBAL skip: B=64 92.50 / 92.57%; B=256 68.14 / 71.82%. The overall-denominator
  equivalents are 83.27 / 83.56% and 61.40 / 64.82%.
- DG HumanEval: W1 32.81%, W2 46.64% GLOBAL (overall 7.73 / 10.59%). W1's frozen ε under-skips
  that target, so the two are not skip-matched there.

Full rows (N, C, N/C, T, S, S/N, W, timed captures, including screen arms and archived controls)
are in [`stage3_matrix.csv`](stage3_matrix.csv). Every pairwise comparison, with clean-W and clean-S
ratio CIs, is in [`paired_comparisons.json`](paired_comparisons.json).

## Latency on real recorded masks vs tuned split-KV dense

Source: [`real_mask_latency_pareto.csv`](real_mask_latency_pareto.csv), harness job 108.
- CUDA graphs, randomized interleaved rounds, 0 timed captures.
- Dense is the best of FA4 native `num_splits` {1, 2, 4, 8, 16} and an exact split-KV fold
  {2, 4, 8, 16, 32} (LLaDA), or FA4 paged splits (DG).
- Kernel level: one held call (sparse FA4 + merge) and one refresh (discovery + selection + packing
  + tail).
- Attention-module level: per call, amortized with each arm's measured refresh fraction f, and per
  denoising step (× 20 LLaDA layers, × 5 DG GLOBAL layers).

| State | Arm | Score | held call µs | refresh µs | f | amortized µs/call/layer | × split-KV dense | attention ms/step |
|---|---|---|---|---|---|---|---|---|
| RULER4K 97 | W1 | 73.14 | 9.0 | 46 | 0.542 | 33.9 | **0.93** | 0.68 |
| RULER4K 97 | Wave-QK+BOS-0 (r=4) | 69.09 | 9.0 | 46 | 0.322 | 23.9 | 0.66 | 0.48 |
| RULER4K 97 | Wave-JTC v2 | 67.29 | 9.3 | 59 | 0.326 | 28.6 | 0.79 | 0.57 |
| RULER4K 97 | W2 | 73.58 | 8.9 | 174 | 0.555 | 105.2 | **2.80** | 2.11 |
| RULER4K 97 | split-KV dense (fold s8) | 81.63 | — | — | — | 36.4 | 1.00 | 0.73 |
| RULER4K 95 | W1 | 80.36 | 9.3 | 47 | 0.613 | 37.7 | **1.05** | 0.76 |
| RULER4K 95 | W2 | 78.82 | 11.2 | 171 | 0.609 | 115.2 | **3.04** | 2.30 |
| RULER32K 95 | W1 | 89.87 | 48.4 | 97 | 0.608 | 107.3 | **1.47** | 2.15 |
| RULER32K 95 | Wave-JTC v2 | 87.95 | 48.8 | 128 | 0.358 | 94.7 | 1.30 | 1.89 |
| RULER32K 95 | W2 | 88.72 | 48.9 | 332 | 0.586 | 243.1 | **3.26** | 4.86 |
| RULER32K 95 | split-KV dense (fold s16) | 90.26 | — | — | — | 72.9 | 1.00 | 1.46 |
| RULER32K 97 | W1 | 86.41 | 30.9 | 92 | 0.612 | 87.1 | **1.20** | 1.74 |
| RULER32K 97 | Wave-JTC v2 | 88.72 | 31.3 | 123 | 0.357 | 75.3 | 1.03 | 1.51 |
| GW-45K B=64 | W1 | 39.64 | 302.5 | 764 | 0.401 | 608.6 | **0.50** | 3.04 |
| GW-45K B=64 | Wave-JTC v2 | 47.80 | 303.4 | 826 | 0.279 | 533.7 | 0.43 | 2.67 |
| GW-45K B=64 | W2 | 37.72 | 474.7 | 945 | 0.359 | 813.7 | **0.66** | 4.07 |
| GW-45K B=64 | split-KV dense (paged s2) | 53.05 | — | — | — | 1228.5 | 1.00 | 6.14 |

EM references at the nominal r=4 cycle (× dense):

| State | EM@B | EM@2B | EM@B_lat |
|---|---|---|---|
| RULER4K 97 | 0.72 | 0.77 | — |
| RULER4K 95 | 0.78 | 0.82 | — |
| RULER32K 95 | 0.93 | 1.22 | 1.11 (B_lat = 42 = 1.62B) |
| RULER32K 97 | 0.82 | 0.98 | 0.85 (B_lat = 18) |
| GW-45K B=64 | 0.37 | 0.53 | 0.41 (B_lat = 82) |

On the same r=4 schedule, Wave-JTC's amortized-to-cycle factor is 1.19 at RULER4K 97. Applying it
puts EM@2B at about 0.92× dense, next to W1 (73.14 at 0.93×). **W1 sits on the EM quality–latency
frontier, not beyond it.**

Stress states (r=4 cycle × split-KV dense):

| State | Wave-JTC | EM@B | EM@2B | EM@B_lat | cap-hit |
|---|---|---|---|---|---|
| LLaDA 128K | 1.75 | 1.18 | 1.81 | 1.76 (B_lat = 198) | 25% |
| DG 128K | 0.32 | 0.24 | 0.33 | — | 3.1% |

Per-unit optional tiles on the recorded maps (min / mean / p90 / max, cap-hit):

| State | min | mean | p90 | max | cap-hit |
|---|---|---|---|---|---|
| RULER32K 95, Wave maps | 0 | 23.9 | 50 | 52 | 38.4% |
| RULER32K 95, W2 maps | 1 | 24.8 | 50 | 52 | 16.1% |
| GW-45K B=64 | 0 | 43.7 | 106 | 128 | 2.0% |

- **The Gate 1.6B "7.58× faster than dense at 128K" is withdrawn.** It was measured against FA4,
  whose `num_splits` is inert for LLaDA's GQA layout (outputs bitwise identical; 4 CTAs at 32
  query rows). Against the exact split-KV fold, Wave-JTC is 1.75× *slower* at 128K.
- **rc2 costs latency on LLaDA.** RULER blocks average only about 4 denoising calls, so one extra
  refresh per block raises f from about 0.33 to about 0.6. On DG (about 9–15 calls per canvas) it
  raises f from 0.28 to 0.40.
- **W2 is not latency-viable as implemented.** Its torch budget selection (int64 keys, two topk
  passes) costs 170–330 µs per refresh. A fused selector could remove most of that, but it was not
  built.
- **A KV-folded sparse consumer (diagnostic only)** would bring the 128K held call from 166 to
  68 µs. Refresh, specifically exact discovery, then dominates (176 of 293 µs). See
  `stage1_attribution_latency/attempt001/latency/llada_sparse_fold_probe.json`.

## End-to-end level (kept separate from the attention module)

| Cell | arm | S/N ms | attention module ms/step (amortized) |
|---|---|---|---|
| LLaDA RULER4K 97 | W1 / all-kept | 217.7 / 233.8 | 0.68 / 0.73 (dense) |
| LLaDA RULER32K 95 | W1 / all-kept | 1145 / 1076 | 2.15 / 1.46 (dense) |
| DG GW-45K B=64 | W1 / frozen Wave-JTC | 30.2 / 28.7 | 3.04 / 6.14 (dense) |

S/N is generation time per denoising call, amortized over the request (including the prefill
share). It is not a per-forward price, and W/N is not used anywhere.

- **LLaDA.** The attention module is 0.2–0.3% of S/N. Every clean W difference between LLaDA arms
  (cross-session vs all-kept: W1 ×1.017–1.121, W2 ×1.022–1.189) is therefore driven by the
  trajectory (N/C), not attention cost. With this runtime, no LLaDA attention method can deliver an
  end-to-end speedup.
- **DiffusionGemma.** GLOBAL dense attention is about 6.1 of about 30 ms per step (about 20%). W1
  halves it.
  - Its clean W vs dense is 0.830 [0.555, 1.384] at B=64 and 0.950 [0.559, 1.701] at B=256 (both
    cross-session, n.s.). The W1 gain at B=64 comes mostly from fewer calls (N/C ×0.62).
  - DG HumanEval is short-context: W1/W2 clean W is ×1.37 vs dense_full and ×1.07 vs all-kept FA4
    (cross-session).

## Stage 1–2 findings that drove the redesign verdict

1. **No tail form wins.** At the frozen Wave ε on RULER4K 97 / RULER4K 95 / GW-45K:

   | Tail | Score (97 / 95 / GW) | Δ vs Wave-JTC |
   |---|---|---|
   | Wave-JTC (Jensen tail) | 67.29 / 80.46 / 47.80 | — |
   | Wave-QK+BOS-0 (no tail) | 69.09 / 78.46 / 40.03 | all n.s. |
   | Exact-LSE | 62.77 / 76.33 / 23.32 | worst on every panel; −4.13 [−7.18, −1.05] at 95 |
   | ESTRA | 72.23 / 79.99 / 13.67 | n.s. at 4K; collapses on DG (−34.12 [−63.4, −3.4]) |
   | FlashBlock exact residual | 76.76 / — / 27.38 | DG N/C ×1.85 |

   Mechanism: every tail is computed at the refresh call and **reused stale on held calls 2–4**,
   while queries drift about 45%. "Exact" residuals are exact only at refresh calls. Any tail's
   held-call error grows with the mass it claims.
2. **The refresh schedule is the lever.** B3 rc2 is the only change that helped robustly:
   - Wave+rc2 scores 73.14 with no tail and 73.15 with ESTRA, so the tail becomes irrelevant.
   - Capped mass + ESTRA + rc2 scores 73.58.
   - Value-aware ranking (A0/A1/A2) did not beat plain mass at matched exact skip. A2 scored 16.18
     and C2 mean aggregation 39.23; both were killed.
3. **The DG implementation-noise floor.** v2 kernels are 1 bf16 ulp from the frozen kernels at one
   geometry (46080 tokens). That was enough to change 9 of 15 GW-45K trajectories (N 590→928,
   4366→750, …) and move one item's F1 by 100 pp. v2 − frozen = −8.08 [−22.16, 0.00]. Differences
   within about ±20 pp at n=15 are noise.

## Go / Redesign

**Redesign.** The criteria for "Go" (a clean, matched-latency win over all-kept or EM@2B without
quality regressions) are not met.

- **Accuracy.** No cell shows W1 or W2 beating EM@2B with a CI excluding 0. The only significant
  wins are over Wave-JTC (RULER4K 97) and EM@B/pure pruning.
  - At RULER4K 97 both winners still lose 8 pp to all-kept, with N/C ×1.20–1.26.
  - W1 also loses significantly to all-kept at RULER32K 97 (−3.85 [−5.38, −2.31]).
  - W2 loses significantly to EM@2B at RULER4K 95 and RULER32K 95, and collapses at GW-45K B=256.
- **Latency.** On LLaDA, W1 is 0.93–1.05× split-KV dense at 4K and 1.20–1.47× at 32K. W2 is
  2.8–3.3×. Only DG shows a real operator gain (0.50×), where accuracy cannot be resolved at n=15.

The redesign should target, in order:

1. **A refresh that is cheap enough to run at commit time.**
   - Exact discovery is a full QK pass: 46 µs at 4K, 97 µs at 32K, 176 µs at 128K.
   - rc2 shows staleness is the error source, but it doubles refresh frequency on LLaDA.
   - Candidates: incremental discovery restricted to newly committed tiles plus a carried top-p
     support; refreshing only the units whose committed rows changed; a fused selection kernel.
2. **A split, fused sparse consumer.**
   - Per-head masks forbid `pack_gqa` and FA4 sparse `num_splits` is inert, so the LLaDA held call
     cannot use the 132 SMs.
   - The fold diagnostic shows 2.4× at 128K, but only with an in-kernel split combine.
3. **Drop tail compensation from the method claim.** It is not separable from no tail on LLaDA,
   ESTRA and exact-LSE are harmful on DG, and held-call staleness swamps it.
   - Keep the exact BOS-0 sink. It is cheap and was decisive on DG in Gate 1.6B (−22.24 pp without
     it).
4. **Before any Gate 2 opening,** pre-register:
   - the decision rule (primary: accuracy vs measured attention-module time at matched latency);
   - a two-sided N/C criterion;
   - RULER panel sizes from reviewer 2 §4.4;
   - GraphWalks as a stress endpoint only.
   Also add faithful same-session Step-dLLM / RISA / DUET baselines, which were not run here.

## Answers to the two neutral reviews

### Reviewer 1 (`review_report.md`)

| Point | Gate 1.7 evidence | Status |
|---|---|---|
| §6.1 Incremental combination | The tail is not the contributor (no tail form wins; rc2 makes it irrelevant). What remains is top-p selection + exact sink + a refresh schedule: *more* incremental, not less. The one dLLM-specific finding is that held-call staleness is the dominant error, and a refresh synchronized with the first commit fixes it on the 97% cell. | Conceded; reframe |
| §6.2 No robust Pareto | Confirmed. The winners are parity with EM@2B (±1.1 pp at RULER4K 97, n.s.) and −8 pp vs all-kept at 97%. Against split-KV dense, the LLaDA sparse path is at parity at 4K and slower at ≥32K. W1 lies on the EM frontier. | Confirmed |
| §6.3 Theorems vs implementation | Stronger than stated. Tails are reused stale on 3 of every 4 calls, where no per-call proposition applies. Exact-LSE (the "correct mass" tail) is the worst tail on every panel. "Bit-exact" is replaced by measured parity: LLaDA 130/130 identical trajectories; DG 1 bf16 ulp at one geometry. | Confirmed; demote propositions |
| §6.4 Operator speed ≠ serving speed | Confirmed and corrected. The 7.58× was against FA4 with inert splits; vs split-KV dense it is 1.75× slower at 128K. LLaDA attention is 0.2–0.3% of S/N, so no end-to-end gain is possible on LLaDA in this runtime. On DG, attention is about 20% of the step, W1 halves it, and the W gain is n.s. and N/C-driven. | Confirmed |
| §6.5 Nearest baselines | Added on the same runtime and cohorts: FlashBlock-style exact residual reuse, exact-LSE tail, ESTRA, Wave-QK + exact BOS, and EM at the real-mask latency-matched budget. Not added: Step-dLLM, PulseCol, ResKV/CompKV, RISA, LoSA. | Partly |
| §7.1 Implementation contract | Done (Stage 0). Plus a multi-length 0-recompile CUDA test, and exit 134 not reproducible (4/4 probes exit 0). | Done |
| §7.2 / §7.5 Gate 2 rule, serving gate | Not done; out of scope. See the redesign list. | Open |
| §7.4 Measure the tail | Live attribution done. A BF16 omitted-output error envelope was not measured. | Partly |

### Reviewer 2 (`review_report_2.md`)

The §5.3.4 decisive ablations, all run on RULER4K 95/97 and GW-45K B=64:

| Ablation | Result | Decision rule outcome |
|---|---|---|
| (a) Wave-QK + exact BOS, no tail | 69.09 / 78.46 / 40.03 vs Wave-JTC 67.29 / 80.46 / 47.80, all n.s. | (a) ≈ Wave-JTC, so **simplify to top-p + sink**. W1 is that, plus rc2. |
| (b) Exact-LSE tail | 62.77 / 76.33 / 23.32. Wave-JTC is better at 95% (+4.13 [+1.05, +7.18]); n.s. elsewhere. | Not CI-separated on all panels. |
| (c) ESTRA corrected tail | 72.23 / 79.99 / 13.67. Wave-JTC is better on DG only (+34.12 [+3.4, +63.4]). | "Damping beats correction" holds on DG only, so it is not a paper-level finding. |
| (d) EM at latency-matched budget | DG: EM@82 = 46.27, Wave-JTC − EM@B_lat = +1.52 [−25.17, +27.98]. LLaDA 4K: B_lat undefined (EM@1 is slower than Wave-JTC), so EM@B is the bar, and Wave-JTC wins by +22.65 / +9.53. LLaDA 32K: B_lat = 1.62B / 1.20B, logged, not run live. | On DG the selection claim is a **latency trade**. At LLaDA 4K, Wave's fused selection has a real latency advantage, but it is lost to rc2's refresh cost. |

Other reviewer 2 items:
- **§4.3 split-KV.** Confirmed and quantified above.
- **§5.3.2 `do_not_specialize` and exit 134.** Done.
- **§5.3.6 systems truth-telling.** Done:
  - per-unit min/mean/p90/max and cap-hit rates logged;
  - real-mask latency at the accuracy ε against the strongest split-KV dense;
  - kernel, attention-module and end-to-end levels reported separately.
  - The cap binds on real masks: 16–38% of units at RULER32K 95, 25% on the 128K stress state.
- **§4.5 "N/C control at 97%".** Still open: N/C is ×1.20–1.26 vs all-kept for both winners.
- **§5.3.3 and §5.3.5, pre-registration and faithful RISA / Step-dLLM / DUET.** Open.

## Deviations and disclosures

- **Two Stage 3 harness failures,** retained and relaunched in new directories (see
  `stage3_full_verify/attempt001/README.md`):
  - the inherited DG refresh-count assertion was stale for rc2;
  - the frozen budget selector could not be captured in a CUDA graph. A bit-identical
    timing-harness copy was used.
- **Source hashes.** Method sources match the freeze: `gate1_7_policy.py`, `gate1_7_dllm_kernels.py`,
  `gate1_7_llada_runner.py`. `gate1_7_dg_runner.py` (one accounting line) and the harness
  `gate1_7_latency.py` changed after the freeze.
- **Archived references.**
  - LLaDA trajectories are deterministic. The v2 runtime reproduced the frozen Wave-JTC outputs
    130/130, and Stage 3 full-mode scores equal the Stage 2 screens.
  - DG archived references were produced by the frozen kernels. Paired DG claims against them
    inherit the ±20 pp implementation-noise floor.
  - Clean W ratios against archived controls are cross-session.
- **Not done:**
  - live RULER32K B_lat runs;
  - an EM held-call timing (EM latency is cycle-only);
  - a split DG dense fold;
  - cross-layer allocation (C3: layers are routed sequentially inside the forward);
  - Step-dLLM / RISA / DUET / ResKV baselines.
- **GPU budget.** 11.50 GPU-h of the 13.0 h worker cutoff, released at 20:25:03Z (deadline
  22:24:58Z). About 2.7 h of it was an idle held reservation (agent session gap, 13:09–15:49Z).
- **Privacy.** No prompts, gold answers, token IDs or generations are outside 0700 `private/`
  directories. Every stage receipt includes a privacy scan (all passed).
- **Git.** Nothing was committed.

## Files

| File | Content |
|---|---|
| `summary.md` | this report |
| `exploration_log.md` | chronological, append-only log |
| `stage3_matrix.csv` | all Stage 3 cells, arms and metrics |
| `paired_comparisons.json` | paired bootstrap, N/C, clean W/S ratios |
| `real_mask_latency_pareto.csv` | latency vs split-KV dense on real maps |
| `gpu_release_verification.json` | H100 release verification |
| `receipt.json` | SHA-256 of every Gate 1.7 artifact and source, plus privacy scans |
| `final_complete.json` | completion marker |
