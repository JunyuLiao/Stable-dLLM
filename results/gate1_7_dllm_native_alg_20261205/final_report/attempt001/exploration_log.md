# Gate 1.7 exploration log (chronological, append-only)

All times UTC, 2026-12-05. Lease `reservation/attempt001` started 08:54:58. Worker cutoff 13.0 GPU-h
(21:54:58). Clean release deadline 13.5 GPU-h (22:24:58). One compute worker at a time.
Exposed-dev cohorts only. Gate 2 reserves are sealed and were not accessed.

## 08:55 to 09:00: Stage 0, kernel hygiene

- New module `experiments/gate1_7_dllm_kernels.py`, a rewrite of the frozen Gate 1.5B/1.6 operators.
  Frozen files are untouched.
  - No drift path exists, so `drift=False` is structural.
  - `TailWorkspaceV2` has no `anchor` or `mean_k` buffer and makes no anchor copy.
  - Every runtime geometry argument is `do_not_specialize`: length, tile counts, rows, Q128 blocks,
    strides and scale. Only D, page size, block sizes, mode and group are constexpr.
  - Commit-time `v_norm`, `v_std`, `v_rad` (and optional diagonal `k_var`) come from the same single
    K/V read that forms the tile means: zero extra reads, with token 0 (BOS) excluded.
- Tests: `tests/test_gate1_7_kernels.py` passes 30/30 on CPU+CUDA under the lease.
  - This includes FP64 references for metadata, the tail modes, the FlashBlock exact-residual
    partition identity and the merge.
  - `wave_select_v2` matches the frozen Wave selector on 150 random CPU trials and on CUDA,
    including Q128 padding.
  - `test_cuda_zero_recompile_across_unseen_lengths` warms one geometry, then runs 5 unseen
    (length, rows, tiles) geometries with 0 Triton compiles.

## 09:01 to 09:13: Stage 0 live identity check

- LLaDA RULER4K 97%, 130 items. `wave_static_bos0_v2` (v2 kernels, static Jensen tail, BOS-0, r=4)
  reproduces the frozen Gate 1.6 `wave_static_bos0` trajectories exactly:
  - output SHA-256 identical on 130/130 items;
  - physical skip 97.047% in both;
  - equal-task score 67.29 in both.
- Conclusion: the hygiene rewrite is output-identical. The drift path, anchor allocation and
  per-length specialization were dead weight.

## 09:20: Stage 1 first attribution reading (RULER4K 97%, screening audit pass, n=130)

| arm | equal-task score |
|---|---|
| wave_static_bos0_v2 (Wave-JTC) | 67.29 |
| wave_qk_bos0 (same support, BOS-0 only, no tail) | 69.09 |

(Continued below as the arms complete.)

## Design note (CPU test finding, 09:15): A2 dispersion term

The A2 within-tile term γ·sqrt(2·KL(u||w))·σ_v is a worst-case alignment bound. With weakly
correlated token values, the true within-tile reweighting error averages as about σ_v/sqrt(n_j)
(n_j=64). The bound is then about 8× too large, and it pushes budget toward diffuse heads.
Candidate refinement for Idea A: CLT-normalized σ_v/sqrt(n_j) dispersion.

## 09:27: RULER4K 97% attribution, tail arms (screening audit pass, n=130, same Wave support rule)

| arm | tail | equal-task score |
|---|---|---|
| wave_static_bos0_v2 | Jensen mean-key (static) | 67.29 |
| wave_qk_bos0 | none (BOS-0 only) | 69.09 |
| wave_exact_lse_tail_bos0 | exact omitted LSE + tile-mean value | 62.77 |
| wave_estra_var_tail_bos0 | Jensen + ½s²·qᵀdiag(Var k)q, clamped ≤ exact | 72.23 |

Per-task pattern:
- The Jensen tail helps aggregation (CWE: 20 vs 5 without a tail).
- The Jensen tail hurts single-needle retrieval (niah_single_3: 70 vs 90).
- The exact-LSE tail is worst overall. Giving an omitted spiky tile its full exact mass, but with the
  uniform tile-mean value, injects a wrong value with a large weight.
- Jensen damps exactly those tiles, by γ = exp(-KL(u‖w)).

Mechanism hypothesis: the tail is beneficial only where the tile-mean value is a good proxy for
the attention-weighted tile value, that is, diffuse tiles with γ→1. Implication for Idea A:
- with a tail, selection should keep spiky tiles (low γ), which is the A0 score p(1−γ);
- without a tail, plain mass is the matched selection score.

## 09:33: FlashBlock ceiling, RULER4K 97%

`flashblock_exact_res_bos0` scores 76.76. It uses the same Wave support, with the exact omitted
residual (partition) computed at refresh and held for the 3 held calls. Reference points:
allkept_fa4 81.63 (archived) and ESTRA 72.23.

The static-tail gap to the ceiling is:
- Jensen: 9.5 pp;
- ESTRA: 4.5 pp;
- QK-only: 7.7 pp.

The remaining 4.9 pp from FlashBlock to all-kept is the held-call residual staleness plus the support.

## 09:40: RULER4K 97% Stage 1 panel complete (screening audit pass, n=130, paired stratified bootstrap 10k)

| arm | score | skip % | N/C | Δ vs Wave-JTC [95% CI] | Δ vs Wave-QK+BOS0 [95% CI] |
|---|---|---|---|---|---|
| wave_static_bos0_v2 (Wave-JTC) | 67.29 | 97.05 | 4.944 | — | −1.79 [−7.15, +3.47] |
| wave_qk_bos0 | 69.09 | 96.98 | 5.019 | +1.79 [−3.47, +7.15] | — |
| wave_exact_lse_tail_bos0 | 62.77 | 97.06 | **7.284** | −4.53 [−10.35, +1.46] | −6.32 [−11.97, −0.67] |
| wave_estra_var_tail_bos0 | 72.23 | 97.09 | 5.115 | +4.94 [−0.62, +10.36] | +3.14 [−1.26, +7.68] |
| flashblock_exact_res_bos0 (ceiling) | 76.76 | 97.19 | 4.890 | +9.46 [+3.50, +15.49] | +7.67 [+2.36, +13.09] |
| exact_mass_b_r4 | 44.64 | 96.61 | 5.953 | −22.65 [−29.62, −15.76] | −24.45 |
| exact_mass_2b_r4 | 72.47 | 94.94 | 4.056 | +5.18 [+0.19, +10.19] | +3.38 [−1.56, +8.32] |

Readings:
1. On this panel the Jensen tail adds no measurable value over the BOS-0-only support.
   Its point estimate is −1.8 pp.
2. The exact-LSE tail is harmful.
   - It costs −6.3 pp vs QK-only, and that CI excludes 0.
   - It inflates N/C by 1.45×: wrong tail values lower token confidence, which adds denoising steps.
3. ESTRA is the best static tail by point estimate. Its CI vs both Jensen and QK-only still includes 0.
4. The FlashBlock ceiling shows that the omitted-residual information is worth +7.7 pp over QK-only.
   A better static compensator has headroom.
5. Exact Mass @2B, at 1.9 pp lower skip, beats Wave-JTC.
   The B_lat measurement decides which of the two wins at matched latency.

## 09:43 to 09:55: Stage 0, DG checks, exit-134 probe, parity

- DG smoke (GW-45K B=64, gw-611, 5 arms) completed. Official GraphWalks rescoring agrees with
  independent decoding.
  - Fresh `exact_mass_b_r4` reproduces the archived Gate 1 `exact_mass_b` output hash exactly.
    This validates the runtime binding (FA4_LOCAL_FIX=1, FIX_51994=1), the FA4 consumer, the
    protocol and the source pins.
- `wave_static_bos0_v2` on gw-611 diverged from the frozen Gate 1.6 trajectory: it hit the 32K
  output cap where the frozen run stopped at 13,925 tokens. Root cause, from the exact-difference
  probe in `stage0_hygiene/attempt001/dg_parity/parity.json`, live DG layout (32-token pages,
  QB=2, non-contiguous q):
  - tile metadata, q·k̄ logits and Wave selection are bit-identical to frozen, including tie and
    -inf patterns at 720, 1203 and 47 tiles;
  - tail weights, mean value and merged output are bit-identical at lengths 2981, 46113 and 77000;
  - at exactly 46080 tokens (720 tiles) they differ by 1 bf16 ulp (mean_v 1.2e-4). This comes
    from the frozen kernel's per-length constexpr specialization versus v2's runtime geometry.
  - Conclusion: v2 is the same method. Removing per-length JIT costs bitwise identity in rare
    geometries.
  - A DG GraphWalks trajectory runs about 1000–4000 denoising calls and is chaotic, so a 1-ulp
    perturbation can flip its fate.
  - The LLaDA trajectories stayed bit-identical on 130/130 items.
  - All Gate 1.7 DG arms run on v2, so within-panel comparisons stay exact-implementation matched.
- Exit 134 did not reproduce. Four probe processes captured FA4 (CuTe) and Triton CUDA graphs for
  LLaDA 32K and DG 46K Wave-JTC cycles plus split-KV dense, and all exited 0: normal ×2,
  release-graphs ×1, explicit `os._exit` ×1. `gpu_reservation exec` propagates the child exit code.
  The Gate 1.6 crash (`malloc(): invalid size (unsorted)` at interpreter exit, after receipts) is
  therefore not a deterministic property of graph-held CuTe kernels. Defensive hygiene stays:
  the latency worker fsyncs every receipt, then skips interpreter teardown via `os._exit(0)`.

## 10:00: Idea B diagnostic (LLaDA RULER4K 97% and 95%, first 40 items each, Wave-JTC audit)

- Refreshes at c>1: 13.3% at 97%, 10.6% at 95%. With r=4 and N/C ≈ 4–5, most canvases have only
  the c=1 refresh.
- At the first held call (c=2), 88% of canvas rows are already committed: 50,920 committed vs
  6,680 [MASK] row-observations at 97%. LLaDA2.2 commits most of a 32-token block in its first
  denoising step.
- Held-call relative query drift ‖q_t − q_0‖/‖q_0‖ (mean over heads and rows):

  | call | [MASK] rows (97%) | committed rows (97%) | [MASK] rows (95%) | committed rows (95%) |
  |---|---|---|---|---|
  | 2 | 0.40 | 0.46 | 0.40 | 0.45 |
  | 3 | 0.42 | 0.49 | 0.41 | 0.48 |
  | 4 | 0.44 | 0.48 | 0.48 | 0.50 |

  From c≥6 the committed-row drift falls to about 0.2.
- Interpretation: committed rows are not quasi-stationary. A row's query changes by about 45% when
  its token goes from [MASK] to committed.
  - B1's premise (down-weight committed rows) is refuted on LLaDA. Committed rows dominate the held
    calls, and their queries are the least like the refresh queries. B1 is dropped without a live run.
  - The r=4 hold serves calls 2–4 with a support chosen from all-[MASK] queries at c=1.
- New dLLM-native lever, B3 (commit-synchronized refresh): one extra refresh at c=2, right after
  the bulk commit; arm suffix `:rc2`. Its cost is one extra refresh per canvas. This is charged in
  the latency model, as amortized per-call cost over the measured canvas call histogram.
- DG: the vLLM attention hook does not expose canvas token state. Capturing it would need a hook
  inside the piecewise-compiled graph. The DG Idea B diagnostic is therefore not run; the
  schedule-only B3 needs no token state.

## 10:05: Stage 2 screen 1 queued (screening audit pass)

Every budget arm uses exact skip matched to Exact Mass @B (zero ε calibration), with the cap
max(3, ⌈c·B⌉).
- RULER4K 97%:
  - C1: mass + no tail; mass + ESTRA;
  - A: A0 / A1 / A2 + ESTRA;
  - C2: mean-row aggregation;
  - B3: Wave + rc2, with no tail and with ESTRA.
- RULER32K 95%: the same arms, plus cap 1.5B. At 4K the floor of 3 makes 1.5B identical to 2B.

## 10:20: DG GW-45K B=64, v2 Wave-JTC vs frozen Gate 1.6 (implementation-noise floor)

- `wave_static_bos0_v2`: 47.80 (skip 95.11%, N/C 13.39). Frozen Gate 1.6 `wave_static_bos0` on
  the same 15 items, same runtime pins: 55.87 (skip 94.30%, N/C 11.23).
- Per item: 6/15 outputs are bit-identical (same output hash, N, T). 9/15 trajectories diverge,
  with N changing in both directions (gw-612 590 vs 928, gw-639 115 vs 242, gw-611 4366 vs 750,
  gw-616 941 vs 1079). Official F1 changes on 3 items: gw-611 100→0, gw-643 98.3→87.0,
  gw-631 35.6→25.7. 12 are unchanged.
- Paired bootstrap v2 − frozen: −8.08 pp, CI [−22.16, 0.00]. No item improved, which is
  consistent with but not proof of noise (sign test on 3 items, p≈0.25).
- Reading: identical selection and metadata plus 1-ulp tail differences produce trajectory changes
  on 60% of DG items, and the changes move official F1 by up to 100 pp on a single item. At n=15,
  differences within about ±20 pp on GW-45K are inside the implementation-noise floor of this
  method family.
  - LLaDA RULER (130/130 identical, 32-token blocks, about 10 calls per item) is not affected.
  - Consequence: within-panel DG comparisons use only v2-kernel arms. Archived frozen arms are
    reported as references, not paired claims.
  - DG claims need differences well above ±20 pp or more items; the unseen reserves stay sealed.

## 11:21 to 13:09: queue results. The GPU then sat idle until 15:49 (agent session gap, reservation held)

The agent session was interrupted. The queue drained at 13:09, and the H100 stayed reserved and
idle until 15:49: about 2.7 GPU-h of the 13.0 h budget lost. The plan below is replanned for the
remaining ~6 h.

## 15:55: Stage 1 checkpoint

### Tail attribution (panels at the frozen Wave ε, same support rule; paired stratified bootstrap, 10k draws)

| Arm | RULER4K 97 (n=130) | RULER4K 95 (n=130) | GW-45K B=64 (n=15) |
|---|---|---|---|
| Wave-JTC v2 (Jensen tail) | 67.29 | 80.46 | 47.80 |
| Wave-QK + BOS-0 (no tail) | 69.09 (+1.79 [−3.47, +7.15]) | 78.46 (−2.00 [−5.27, +1.05]) | 40.03 (−7.77 [−35.4, +19.9]) |
| Exact-LSE tail | 62.77 (−4.53 [−10.35, +1.46]) | 76.33 (−4.13 [−7.18, −1.05]) | 23.32 (−24.48 [−51.8, +2.0]) |
| ESTRA variance tail | 72.23 (+4.94 [−0.62, +10.36]) | 79.99 (−0.47 [−3.62, +2.73]) | 13.67 (−34.12 [−63.4, −3.4]) |
| FlashBlock exact residual | 76.76 (+9.46 [+3.50, +15.49]) | — | 27.38 (−20.42 [−47.5, +6.7]) |

References:
- RULER4K 97: all-kept 81.63, EM@2B 72.47, EM@B 44.64.
- RULER4K 95: all-kept 81.63, EM@2B 80.28, EM@B 70.94.
- GW-45K: dense 53.05, EM@2B 48.12, EM@B 13.13. These are archived and bit-reproduced for LLaDA;
  DG references are frozen-kernel.

- **No tail winner.**
  - Exact-LSE is the worst tail on all three panels. Putting the exact omitted mass on the
    tile-mean value hurts (N/C ×1.12–1.31).
  - ESTRA helps at 97% only (n.s.), is neutral at 95%, and collapses on DG.
  - The Jensen tail is not separable from no tail (95%: +2.0, n.s.).
- **Mechanism: tails are held stale.**
  - Every tail is computed at the refresh call with that call's queries and merged unchanged into
    the held calls 2–4 (`gate1_7_policy.py:256-272`, inherited from Gate 1.5B/1.6).
  - "FlashBlock exact residual" is therefore exact only at refresh calls. On held calls it adds
    the refresh-time residual to the current kept output, and on DG its N/C is ×1.85 (24.8 vs
    dense 14.9). It is not an oracle.
  - With the measured held-call query drift (~45%, Idea B diagnostic), any tail's held error grows
    with the mass it claims. This explains the ordering exact-LSE < Jensen ≈ none < ESTRA, and why
    no tail form wins robustly.
- **True B_lat bar.** B_lat is the largest uniform Exact Mass budget whose r=4 cycle is at or under
  Wave-JTC's, measured on real recorded masks with CUDA graphs, randomized interleaved rounds and
  0 timed captures.

  | State | B | Wave-JTC cycle (µs/layer, 4 calls) | B_lat | B_lat/B | B_lat skip |
  |---|---|---|---|---|---|
  | RULER32K 95 | 26 | 325 | 42 | 1.62 | 91.9% |
  | RULER32K 97 | 15 | 249 | 18 | 1.20 | — |
  | RULER4K 95 | 2 | 98 | none | <0.5 | EM@1 = 103 µs > Wave-JTC |
  | RULER4K 97 | 1 | 97 | none | <1 | EM@1 = 103 µs > Wave-JTC |
  | LLaDA 128K stress, cap_hit 25% | 102 | 983 | 198 | 1.94 | 90.3% |
  | GW-45K B=64 | 64 | 2041 | 82 | 1.28 | — |
  | DG 128K stress | 102 | 4513 | 185 | 1.81 | — |

  Per-unit optional counts on the timed event: RULER32K 95 min 0 / mean 15.8 / p90 52 /
  max 52 / cap-hit 19.7%; 128K stress min 21 / mean 102 / p90 204 / max 204 / cap-hit 25%.
  - At 4K the latency-matched EM bar is at or below EM@B. Wave's fused selection is cheaper than
    the top-k uniform selection, and EM@B is the B_lat live result there (97: 44.64; 95: 70.94).
  - GW-45K B=64 live B_lat (EM@82, plain) is queued.
- **Dense baseline correction.** FA4 SM90 `num_splits` (batched and varlen entries) is inert for
  LLaDA's GQA layout: outputs are bitwise-identical to unsplit and time is flat over splits 1–32
  (`llada_dense_split_probe.json`, `llada_split_dense_probe.json`).
  - The earlier "dense_best" for LLaDA was therefore unsplit dense FA4 (4 CTAs at 32 query rows).
  - An exact zero-copy split-KV dense (KV folded into varlen chunks of the unmodified cache, query
    rows replicated, LSE merge, error 1e-4 vs fp32) cuts eager 131K dense from 1419 µs to 235 µs
    per call.
  - The LLaDA latency states are being re-timed with the fold variants included in `dense_best`.
    DG dense is unaffected: the paged entry's splits engage, best s2.

## 16:15: LLaDA latency vs tuned split-KV dense (`latency/llada_splitkv`, 24 rounds × 8 replays, 0 timed captures)

Dense candidates are FA4 native num_splits {1,2,4,8,16} (inert) and exact split-KV fold {2,4,8,16,32}.
Times are per layer per r=4 cycle (4 denoising calls plus one refresh):

| State | dense unsplit | best split-KV dense | Wave-JTC cycle | ratio (95% CI) | Wave-QK+BOS-0 ratio | held call (FA4+merge) | refresh (disc + select + pack) |
|---|---|---|---|---|---|---|---|
| RULER4K 97 (L=3968) | 176 | 145 (fold s8) | 97 | 0.67 [0.667, 0.673] | 0.57 | 9.3 | ≈60 |
| RULER4K 95 | 175 | 145 (fold s8) | 98 | 0.68 [0.675, 0.685] | 0.58 | 9.7 | ≈61 |
| RULER32K 97 (L=33856) | 1379 | 289 (fold s16) | 250 | 0.86 [0.862, 0.865] | 0.74 | 31.2 | ≈134 |
| RULER32K 95 | 1379 | 293 (fold s16) | 325 | **1.11** [1.111, 1.113] | 0.99 | 48.9 | ≈134 |
| LLaDA 128K stress (B=102) | 5228 | 566 (fold s16) | 985 | **1.74** [1.725, 1.772] | — | 169.6 | 257 + 36 |

- The Gate 1.6B claim "7.58× faster than dense FA4" at 131072 was measured against unsplit dense
  FA4: 4 CTAs at 32 query rows, because FA4's `num_splits` is inert for this layout. Against an
  exact split-KV dense it reverses: Wave-JTC is 1.74× slower at 128K and 1.11× slower at
  RULER32K 95%.
- Two bottlenecks on LLaDA's 32-row decode-like steps:
  1. The sparse FA4 consumer. Per-head masks forbid `pack_gqa`, so there are 16 CTAs, and sparse
     `num_splits` is also inert (bitwise-identical outputs, `latency/split_probe`). At 128K one
     held call (≈100 tiles per head, 170 µs) is slower than a split-KV dense call (141 µs).
  2. Refresh cost. Exact discovery is a full QK pass (51 µs at 32K, 176 µs at 128K), plus
     selection and packing (≈84 µs at 32K).
- Sparse wins at 4K (0.67×) and at RULER32K 97% (0.86×) only.
- DG (256 query rows, d=512) is compute-bound, and FA4's paged `num_splits` engages (s1 9450 →
  s2 4930 µs at 45K). Wave-JTC is 0.41× dense at GW-45K B=64 and 0.32× at 128K stress. The DG
  dense fold variant was not built (limitation).

## 16:28: B_lat live runs (Stage 1 closure)

- **GW-45K B=64**, `uniformx:1.28125:plain` = EM@82 (B_lat from real-mask latency), skip 90.66%:
  46.27 official F1, N/C 14.46.
  - Wave-JTC v2 − EM@B_lat = +1.52 pp, CI [−25.17, +27.98], N/C ×0.93.
  - Wave-JTC does not separate from the true latency-matched Exact Mass bar on DG. EM@B (13.13)
    was a strawman. EM@2B (48.12) is also latency-feasible only at 0.53× dense vs Wave-JTC 0.41×.
- **RULER4K 95/97:** B_lat is undefined. Even EM@1 (103 µs/cycle) is slower than Wave-JTC
  (97–98 µs), so the latency-matched EM bar is at or below EM@B and EM@B is its live run:
  97% 44.64, 95% 70.94 (Wave-JTC 67.29 / 80.46).
  - Wave-JTC beats the latency-matched EM bar at 4K by +22.65 [+15.76, +29.62] (97%) and
    +9.53 [+5.08, +14.00] (95%).
  - Wave-QK+BOS-0 is cheaper still (0.57× split-KV dense) and scores 69.09 / 78.46.
- RULER32K (logged, not run live): B_lat = 42 (1.62B) at 95%, 18 (1.20B) at 97%.

**Stage 1 decision.** No tail is the winner. The dominant error is held-call staleness, so
Stage 2 targets the refresh schedule (B3) and zero-calibration exact budgets (C1).

## 16:28: Kernel what-if: KV-folded sparse consumer (diagnostic, `latency/llada_sparse_fold_probe.json`)

Each head's kept-tile list is dealt round-robin over s batch copies, q/k/v are read through
stride-0 batch views (no copy), and partitions are merged exactly by LSE: lse error ≤ 2e-6,
value error ≤ 1 bf16 ulp. Held-call FA4 times (CUDA graphs):

| Map | max / mean kept tiles per head | unsplit | best fold |
|---|---|---|---|
| RULER4K 97 | 4 / 2.8 | 7.7 µs | 31.0 µs (s4): worse, merge-overhead floor |
| RULER32K 97 | 31 / 19.3 | 28.7 µs | 37.0 µs (s4): worse |
| RULER32K 95 | 53 / 40.7 | 46.5 µs | 39.3 µs (s8) |
| 128K stress-like | 205 / 103 | 165.6 µs | 67.9 µs (s8): 2.4× faster |

- With a folded consumer, the 128K r=4 cycle would fall from 985 to about 581 µs, near parity
  with split-KV dense (566 µs). It is then refresh-bound: exact discovery is 176 µs of a 293 µs
  refresh.
- At ≤32K the unfused torch LSE merge (~10–20 µs) erases the gain. A fused in-kernel split
  combine would be needed.
- Reading: matching split-KV dense on LLaDA needs two changes. (1) A split, fused sparse consumer.
  (2) A refresh far cheaper than a full exact QK pass. This is a redesign, not a selector tweak.

## 16:04 to 16:20: Stage 2 screen 1/2 results and freeze (LLaDA, audit screens)

RULER4K 97% (n=130) vs Wave-JTC v2 (67.29):

| Arm | Score | Δ vs Wave-JTC [95% CI] | Skip | N/C |
|---|---|---|---|---|
| B3 Wave + rc2, no tail | 73.14 | +5.85 [+0.42, +11.47] | 96.93% | 4.71 |
| B3 Wave + rc2, ESTRA | 73.15 | +5.86 [+0.76, +11.04] | 97.05% | 4.70 |
| C1 capped mass + ESTRA + rc2 | 73.58 | +6.28 [+1.33, +11.49]; vs EM@2B +1.10 [−2.33, +4.60] | 96.6% | 4.50 |
| C1 capped mass + ESTRA | 70.59 | +3.29 [−2.83, +9.45] | 96.64% | 4.73 |
| A0 = p(1−γ) + ESTRA | 69.49 | +2.19 [−3.76, +8.18] | 96.62% | 5.18 |
| C1 capped mass, no tail | 64.82 | −2.47 [−8.88, +3.87] | 96.63% | 4.98 |
| C1 capped mass, no tail, rc2 | 65.68 | −1.62 [−7.31, +4.06] | — | — |
| A1 radius + ESTRA | 62.50 | −4.79 [−11.63, +1.88] | — | 5.79 |
| C2 mean-row aggregation | 39.23 | −28.06 (killed) | — | 5.62 |
| A2 dispersion + ESTRA | 16.18 | −51.12 (killed; N/C ×2.0) | — | 9.94 |

Other panels:
- RULER32K 95% (n=26): every C1/B3 arm is within −2.7 to +1.9 pp of Wave-JTC (87.95). All-kept
  is 90.26, so this panel is at ceiling.
- RULER4K 95%: Wave + rc2 80.36 (−0.10 [−1.97, +2.03]); capped mass none + rc2 75.19
  (−5.27 [−9.17, −1.47]).

Idea A, compensability:
- A0 does not beat plain mass under the same tail (69.49 vs 70.59).
- A1 and A2 are worse. A2's Cauchy–Schwarz dispersion bound is about √n loose and moves the
  budget onto diffuse heads.
- The value-aware ranking hypothesis is refuted at matched exact skip.

Idea B: the B3 commit-synchronized refresh is the only change that helps robustly.
- Wave + rc2 makes the tail irrelevant (none ≈ ESTRA). This is consistent with held-call
  staleness as the error source.
- Capped mass without a tail does not benefit from rc2; with ESTRA it does.

Idea C:
- C1 gives exact skip with zero calibration and is competitive with ESTRA + rc2.
- C2 mean aggregation fails at 4K. Cross-layer allocation (C3) was not implemented: layers are
  routed sequentially inside the forward.

**Frozen winners** (`stage3_full_verify/attempt001/frozen_winner_spec.json`, sha256 08346a73…,
frozen_utc 16:04:44, before any Stage 3 run (first Stage 3 job started 16:27:59)):
- W1 = `wave:frozen:2:none:rc2` (Wave-QK + BOS-0 + rc2);
- W2 = `budget:mass:2:estra_var:rc2` (zero-calibration capped exact budget + ESTRA + rc2).

Pre-registered risk: ESTRA collapsed on DG in Stage 1.

## 16:28 to 17:43: Stage 3 LLaDA RULER cells (full mode: audit + synchronized clean timing, `Gate()` 0 timed Triton/CuTe/capture)

| Cell | W1 Wave-QK+BOS-0+rc2 | W2 capped mass+ESTRA+rc2 | Wave-JTC (frozen) | EM@2B | all-kept |
|---|---|---|---|---|---|
| RULER4K 97 (n=130) | 73.14 | 73.58 | 67.29 | 72.47 | 81.63 |
| RULER4K 95 (n=130) | 80.36 | 78.82 | 80.46 | 80.28 | 81.63 |
| RULER32K 95 (n=26) | 89.87 | 88.72 | 87.95 | 90.26 | 90.26 |
| RULER32K 97 (n=26) | 86.41 | 88.33 | 88.72 | 87.56 | 90.26 |

- Full-mode scores equal the Stage 2 audit screens wherever both exist (deterministic trajectories).
- W2 at RULER4K 95 is its first measurement at that point: −1.46 [−2.63, −0.29] vs EM@2B.
- W1 at RULER32K 97: −2.31 [−5.38, +0.77] vs Wave-JTC, −3.85 [−5.38, −2.31] vs all-kept.

## 17:45: two Stage 3 harness failures, retained, fixed and relaunched in new directories

1. `104_s3_dg_gw45k64` raised `Unexpected support dispatch or mass quota` on the first audit request.
   - The inherited GraphWalks `Worker.request` asserts `refresh_layer_calls == 5·Σ⌈n/4⌉`, which is
     the plain r=4 schedule. rc2 adds a refresh at canvas call 2, so the count was correct and the
     assertion was stale. rc2 had never run on DG before.
   - Fix: `gate1_7_dg_runner.patch_refresh_accounting` substitutes exactly that one line with the
     arm's own schedule (`5·Σ_c is_refresh(c)`). Every other check is unchanged, and it refuses to
     patch unexpected source. The patched source SHA-256 is recorded in `runtime_receipt.json`.
   - Test: `tests/test_gate1_7_dg_refresh_patch.py`, 2 tests on CPU.
   - Disclosure:
     - The frozen spec's hash for `gate1_7_dg_runner.py` (1377d555…) no longer matches.
     - Method sources match the freeze: `gate1_7_policy.py`, `gate1_7_dllm_kernels.py`,
       `gate1_7_llada_runner.py`.
     - `gate1_7_latency.py` (measurement harness) also differs from its frozen hash.
   - The failed partial leaf `dg_graphwalks45k_64/` is retained. The relaunch writes to
     `dg_graphwalks45k_64_retry001/`.
2. `104b_s3_latency_pareto` found no recorded maps. Stage 3 RULER jobs did not pass
   `--record-masks`, so the plan pointed at empty leaves.
   - The relaunch `105c` (`latency_pareto/plan_v2.json`) times each winner on recorded maps of
     the same items.
   - W1 is timed on the Stage 1 `wave_static_bos0_v2` maps. Its first-event Wave selection is
     identical, because selection does not depend on the tail.
   - W2 is timed on its own Stage 2 capped-mass maps.
   - On DG, both winners are timed on maps recorded by the retry.
   - Each arm is charged its own measured refresh fraction, including rc2.

## 17:46 to 19:12: Stage 3 LLaDA HumanEval and DG GW-45K B=64 (retry001)

- **LLaDA HumanEval 50% (n=164).**
  - W1 81.71 (GLOBAL skip 47.80%); W2 81.71 (skip 45.70%, which equals EM@B's skip by construction).
  - Same-session clean W ratio W1/W2: 0.895 [0.847, 0.937].
  - Paired differences (pp):

    | Arm | vs all-kept 84.15 | vs EM@2B 81.10 | vs Wave-JTC 79.88 |
    |---|---|---|---|
    | W1 | −2.44 [−7.93, +3.05] | +0.61 [−4.88, +6.71] | +1.83 [−3.66, +7.32] |
    | W2 | −2.44 [−6.71, +1.83] | +0.61 [−3.66, +4.88] | — |

  - W2 uses zero calibration. W1 uses the frozen, transductively skip-locked HumanEval ε (disclosed in
    the frozen spec).
- **DG GW-45K B=64 (n=15), retry001.**
  - W1 39.64 (skip 92.50%, N/C 9.29). W2 37.72 (skip 92.57%, N/C 12.66).
  - Same-session clean W ratio W1/W2: 0.757 [0.548, 0.998].
  - Paired differences (pp):

    | Arm | vs dense 53.05 | vs EM@B_lat (EM@82) 46.27 |
    |---|---|---|
    | W1 | −13.41 [−40.00, +13.16] | −6.63 [−20.18, +0.46] |
    | W2 | −15.33 [−41.81, +11.16] | −8.55 [−23.62, 0.00] |

  - All differences are inside the ±20 pp DG implementation-noise floor.
  - W1 N/C is ×0.62 of dense: a trajectory change, not neutral.

## 19:12 to 19:16: real-mask latency of the winners (105c, partial: both processes crashed at their W2 state)

- Every Wave state was timed. Then the first W2 state failed in CUDA graph capture.
  - Cause: `gate1_7_dllm_kernels.budget_select` ends with `chosen[idx] = True`, an advanced-index
    assignment of a Python scalar, which copies from the CPU during capture. No budget arm had been
    latency-benchmarked before.
  - Fix, timing harness only: the frozen kernels file is untouched.
    `gate1_7_latency.capture_safe_budget_select` differs in that one line (`index_fill_`). It is
    verified bit-identical against the frozen selector on 64 random cases (ties, NaN, cap
    saturation) before every bench, and `tests/test_gate1_7_latency_selector.py` covers it.
- Job 108 re-times everything into fresh directories with completion markers:
  `llada_final`, `llada_w2`, `dg_final`, `dg_w2`. Results of 105c, per layer:

| State | Arm | Score | r=4 cycle × split-KV dense | refresh fraction (own audit) | amortized µs/call | amortized × dense |
|---|---|---|---|---|---|---|
| RULER4K 97 | W1 Wave-QK+BOS+rc2 | 73.14 | 0.57 | 0.542 | 33.9 | **0.94** |
| RULER4K 97 | Wave-QK+BOS (r=4) | 69.09 | 0.57 | 0.322 | 23.8 | 0.66 |
| RULER4K 97 | Wave-JTC v2 | 67.29 | 0.66 | 0.326 | 28.6 | 0.79 |
| RULER4K 97 | EM@2B / EM@B | 72.47 / 44.64 | 0.77 / 0.72 | — | — | — |
| RULER4K 95 | W1 | 80.36 | 0.58 | 0.613 | 37.6 | **1.05** |
| RULER4K 95 | Wave-JTC v2 | 80.46 | 0.68 | 0.347 | 30.3 | 0.84 |
| RULER32K 95 | W1 | 89.87 | 0.98 | 0.608 | 107.5 | **1.45** |
| RULER32K 95 | Wave-JTC v2 | 87.95 | 1.09 | 0.358 | 94.7 | 1.27 |
| RULER32K 95 | EM@2B / EM@B_lat=41 | 90.26 / — | 1.20 / 1.08 | — | — | — |
| RULER32K 97 | W1 | 86.41 | 0.74 | 0.612 | 87.3 | **1.20** |
| RULER32K 97 | Wave-JTC v2 | 88.72 | 0.85 | 0.357 | 75.4 | 1.03 |
| GW-45K B=64 | W1 | 39.64 | 0.40 | 0.401 | 608.9 | 0.50 |
| GW-45K B=64 | Wave-JTC v2 | 47.80 | 0.42 | 0.279 | 533.1 | 0.43 |
| GW-45K B=64 | EM@2B / EM@B_lat=82 | 48.12 / 46.27 | 0.53 / 0.41 | — | — | — |

- **rc2's quality gain is paid in refresh cost on LLaDA.**
  - LLaDA RULER blocks average only about 4 denoising calls, so one extra refresh per block raises
    the refresh fraction from about 0.33 to about 0.6.
  - W1's amortized attention cost is therefore at parity with split-KV dense at 4K (0.94–1.05×)
    and 1.20–1.45× dense at 32K. Without rc2, Wave-QK was 0.66× at 4K.
  - On DG (about 9–15 calls per canvas) rc2 raises the fraction 0.28 → 0.40, and W1 stays at 0.50×
    dense.
- **EM caveat.** EM rows have only the nominal r=4 cycle; EM held-call times were not measured.
  - On the same r=4 schedule, Wave-JTC's amortized-to-cycle factor is 1.19 at RULER4K 97.
    Applying it, EM@2B is about 0.92× dense at RULER4K 97.
  - So W1 (73.14 at 0.94×) sits on the EM quality–latency frontier, not beyond it.

## 19:15 to 20:25: Stage 3 completion, W2 latency, H100 release

- **DG GW-45K B=256 (n=15).**
  - W1 46.18. Every arm in this cell sits at 46–49, against dense 53.05, so the cell stays
    unresolved.
  - W2 **19.78**: −33.27 [−59.65, −13.27] vs dense and −27.67 [−51.51, −7.67] vs EM@2B. This is
    the DG ESTRA collapse pre-registered as a risk in the frozen spec.
- **DG HumanEval 50 (n=164).**
  - W1 94.51 (GLOBAL skip 32.81%; the frozen ε under-skips this target).
  - W2 96.34 (skip 46.64%).
  - All references sit at the 94.51 ceiling.
- **Job 108** re-timed every latency state into fresh directories with completion markers. It
  reproduces 105c within 0.01×. W2 was timed with the bit-identical capture-safe selector.
  - W2 amortized cost: 2.80× / 3.04× / 3.26× split-KV dense at RULER4K 97 / 95 / 32K 95, and
    0.66× on DG.
  - Cause: torch budget selection costs 170–330 µs per refresh.
- **Module vs end-to-end.** The LLaDA attention module is 0.2–0.3% of S/N (0.68 of 218 ms at 4K;
  2.15 of 1145 ms at 32K). LLaDA clean W differences are therefore trajectory (N/C) effects. On DG,
  GLOBAL dense attention is about 6.1 of about 30 ms per step.
- **Release.** The queue was stopped after job 108 (20:24:41Z), with no worker running.
  `experiments.gate1_7_release` then released the lease. Verified at 20:25:04Z: compute mode
  Default (restored), 0 MiB, 0 compute clients, ECC 0/0/0/0, 11.50 GPU-h (cap 13.5). An
  independent `nvidia-smi` re-check found no hold, keeper or MPS processes left.
- **Final verdict: REDESIGN.** See `summary.md`.
