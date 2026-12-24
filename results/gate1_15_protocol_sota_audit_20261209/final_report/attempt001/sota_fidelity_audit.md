# Gate 1.15 Stage 1: SOTA Fidelity Audit (paper equation → code traceability)

Date 2026-12-10. Code: `experiments/gate1_15_sota.py`. Tests: `tests/test_gate1_15_sota.py`. Paper texts and
official repositories were fetched read-only into `private/sota_refs/` and were never executed.

## Shared conventions (all methods)

- **Interface.** Each method is a route over one denoising layer call:
  - `q[H,R,D]` holds the live canvas rows.
  - `k, v[KV,L,D]` hold the committed prefix `[0,start)` followed by the canvas `[start,L)`.
  - Each method decides only *which KV rows each query reads*.
- **Consumer.** One exact consumer computes the output: `exact_attention`, an FP32 softmax over exactly the read rows.
  - Products use TF32 tensor cores, which are exact on BF16-valued inputs, with FP32 accumulation.
  - TF32 is enabled only inside the consumer, so the LLaDA FP32 router is untouched.
  - FlashBlock and LoSA reuse merge partial states by exact LSE (FlashBlock Eq. 9).
- **This is an algorithmic emulation.**
  - What it measures: accuracy, the native trajectory (`N`, `C`, `N/C`, `T`) and the physical read accounting are those of each method.
  - What it does not measure: wall time is not a kernel claim, since each paper ships its own kernel. The in-house `geo` arm uses its production FA4 consumer.
- **Budget point.** Every SOTA uses the same panel budget as the in-house arms: `B = prefix_budget(J, mandatory, S_target)`.
  - Token-budget methods (MAGE `k`, DUET `B_P`, LoSA per-query budget) get `B·64` tokens.
  - Ratio methods (SparseD `ρ = 1 − S`, Step-dLLM `ρ = S`) take the target directly.
  - RISA uses its own read fraction, with the HOT cap scaled to `4B` pages and the COLD quota to `B` pages.
  - BLASST is calibrated to `S` (Algorithm 2).
- **Physical accounting** (`Stats`; test `test_stats_dense_calls_count_zero_skip`):
  - Unit: query head × 128-row query block, the FA4 CTA granularity shared with `geo`/`em`. Sub-unit read sets are OR-ed.
  - A KV64 tile is skipped only if the unit reads **neither its K nor its V rows** (headline `skip_tiles`).
  - **Dense, anchor, seed, warm-up and calibration calls count as 0 % skip.**
  - BLASST computes `QKᵀ` on every tile, so its headline tile skip is 0. Its softmax/V/PV skip is reported separately (`skip_pv_tiles`).

## Traceability matrix

| Method | Paper / official source | Equation → code | Schedule | Deviations (disclosed) | Tests |
|---|---|---|---|---|---|
| **SparseD** | arXiv 2509.24014 (ICLR'26); `INV-WZQ/SparseD` `SparseD_utils.create_attention_block_mask`, `modeling_llada.py` L739–771 | Eq. 1 `A=softmax(QKᵀ/√d)` → `SparseD._pool_select`; Eq. 6 avg-pool of \|A\| over zero-padded `(b×b)` blocks; `keep = max(1, int(n·ρ)+1)` per query block; Eq. 5 isolated selection: global top-k, generation key blocks (from the official `self.last = ceil(prompt/b)`) cleared and re-selected under their own softmax and quota, then OR-ed | **FlashBlock App. D block-dLLM adaptation:** call 1 of each canvas dense (selection from that full attention); mask reused for calls 2.. | (1) official code scales logits by `1/√num_heads`; we use the paper's `1/√d` (Eq. 1); (2) block 128 (paper's RULER setting) with KV-tile accounting at 64; (3) `ρ = 1 − S_target`; (4) canvas rows always read; (5) on LLaDA/SDAR the prompt boundary falls back to the first canvas start when the prompt length is not passed (≤ 1 block difference) | `test_sparse_d_selection_matches_official` (bit-equal to a verbatim port of the official function, ρ ∈ {0.05, 0.3}); `test_sparse_d_schedule_dense_first_then_reuse` |
| **BLASST** (vanilla) | arXiv 2512.12087 v3 (MLSys'26); AE repo `cameronshinn/blasst-ae-mlsys26` (hopper_decode = TRT-LLM XQA, read only) | Alg. 1: `m̃ = rowmax(S_ij)`, `m^(j) = max(m^(j−1), m̃)` (running max includes the current block), skip iff `m̃ − m^(j) < ln λ` for **every** row of the tile (warp VOTE + block ATOMIC) → `blasst_block_max`, `blasst_skip`; λ = c/L (Eq. 3), clamped ≤ 1; Alg. 2 calibration `λL = α·exp(βs)` fitted by least squares over s ∈ [0.05, 0.995] → `blasst_fit` | per call, per layer (dynamic, no reuse) | (1) forward KV order as written in Alg. 1; (2) decision unit = query head × 128 rows, no pack-GQA; (3) calibration is a single dense pass on the exposed-dev panel (label-free), transductive, disclosed | `test_blasst_skip_matches_algorithm1_and_threshold_is_dynamic` (vectorized == literal loop at 3 λ; monotone in c; λ=c/L dynamic); `test_blasst_calibration_fit_recovers_exponential`; `test_blasst_calibration_call_is_dense` |
| **FlashBlock** | arXiv 2602.05305 (ICML'26); `caesarhhh/FlashBlock` (web page + PDF) | Eq. 3–5 internal (canvas `[start,L)`) / external (prefix) split; Eq. 6 cache `(A_out, log Z_out)`; Eq. 8–9 LSE merge `m = max(L_out, L_in)` → `merge_lse`; reuse iff `M < τ`, τ = 2, M = canvas tokens whose layer-0 K changed since the previous call | call 1 computes and caches; later calls reuse while M < τ, else recompute and re-cache | reuse-aware LoRA distillation is training (not applicable) | `test_flashblock_reuse_exact_on_static_q` (merge vs full attention < 1e-4); `test_merge_lse_partition_is_exact` |
| **FlashBlock + SparseD** | FlashBlock App. D | SparseD mask at call 1; residual over the unselected keys `J_out` cached as `(A_out, log Z_out)` from the same full pass; later calls: fresh sparse attention over `J_in` + Eq. 9 merge | as SparseD | as SparseD | `test_flashblock_sparsed_residual_merge_exact_on_static_q` (< 1e-4 vs full attention) |
| **MAGE** | arXiv 2602.14209; `SNU-ARC/MAGE` (SGLang `srt/dllm/algorithm/mage.py`) | Alg. 1 / Eq. 5: prefix-only softmax at the all-[MASK] first step, averaged over the G mapped query heads × B block rows, **per KV head**, token top-k (k = B·64), shared by the mapped heads → `Mage.select` | call 1 dense with selection; calls 2.. attend `[selected prefix ∣ canvas]` | `dense_layers` = none (official default; the paper's eval kept two exact layers for all methods); fixes all three Gate 0 port deviations (2nd-call queries, per-query-head selection, canvas in the softmax) | `test_mage_matches_reference_and_schedule` (top-k set == independent float64 reference) |
| **Step-dLLM** | arXiv 2611.01320 (no public code) | Eq. 3 anchor saliency `M_pq^(h) = max_(m,n) q·k/√d` over (b × b) blocks; Eq. 4 per query block global top-K over heads × prefix key blocks, `K = H·⌊(1−ρ)N_b⌋`, `c_h` = wins; Eq. 5 `k_{h,p} = max(c_h, k_min)`, **k_min = 1**, per-head top-k_{h,p} → `StepDLLM.anchor` | **dense anchors** at calls 1, 1+Δ, 1+2Δ, … of each canvas (Δ = round(0.2 · 32) = 6 for LLaDA/SDAR; 0.2 · 48 → 10 for DG); masks reused with fresh Q/K/V | b = 16 attention block; ρ = S_target; partial last prefix block scored on its valid rows; the floor may exceed the budget (paper reports nominal sparsity, we report physical) | `test_step_dllm_budget_kmin_and_anchor` (counts == brute-force Eq. 4, k_min floor, anchor cadence) |
| **RISA** (training-free mass-only) | arXiv 2611.22191 (no public code) | Eq. 2 `π = log(1 + w)`, `w` = grace-window attention mass from the **executed** attention (no teacher); App. B allocator: top 8/32 without history, else above the (1 − 8/32) quantile of the previous min(n, 24) blocks, clamped [2, 24]; HOT / COLD both exact; prompt KV HOT; 16-slot pages; Eq. 1 plan `S_b = R_b ∪ rows(H_prot ∪ Top_kb(u, E_b) ∪ Top_q(u, C_b))`, `u = Σ_rows,heads max(q·k_min, q·k_max)` (max-after-dot), `H_prot` = first 4 + last 8 sealed HOT pages, `k_b = round(ρ\|E_b\|)` clipped to the cap, ≥ 1 | G = 8; **seed** = full HOT + recent + top-q COLD, observes the outgoing 8th block, then admission; **plan** (calls 2..) reads the 7 newer blocks + active block; one softmax; prefixes < 512 dense | ρ = 0.5 (LLaDA, DG) / 1.0 (SDAR) per paper; cap = 4B pages, q = B pages (budget-matched instead of 512 / 128); learned admission not used | `test_risa_hot_cold_tiers_grace_and_recovery` (HOT/COLD disjoint and complete, first admission 8, [2, 24] clamp, COLD recovery, seed > plan reads, grace 8/7); `test_risa_admission_allocator_matches_reference` (30 blocks vs independent allocator); `test_risa_differs_from_mage_on_long_trajectory` (all 8 plan calls of blocks 8–11 differ) |
| **DUET** (prefix-KV sparsity) | arXiv 2611.09239 (no code) | Sec. 3.2: layers `l > l_Q`, one block- and head-shared prefix subset; per-row top-m candidates, `m = max(1, ⌈B_P/(B·H_q)⌉)`; `r_j = max_{i,h} ⟨q, k_j⟩` (unscaled, Eq. 6); fill / trim to `min(B_P, P)` → `Duet.select` | call 1 dense with selection; reuse within the block; layers ≤ l_Q dense | **early query sparsity (Sec. 3.3) not ported**: it changes the native per-step update set (native decoding is fixed in this study); l_Q = 1 (LLaDA), 5 (SDAR) per paper; DG l_Q = 1 by analogy | `test_duet_shared_prefix_set` (set == independent reference) |
| **LoSA** | arXiv 2604.12056 (ICML'26) | Eq. 1 locality `Δ = mean((1/d)‖q_t − q_{t−1}‖²)` vs the previous step; top-5 active rows recompute prefix attention with per-query QUEST pages (16 tokens, `Σ_d max(q_d kmin_d, q_d kmax_d)` = `q⁺·kmax + q⁻·kmin`, exact); stable rows reuse cached `(o_p, L_p)`; suffix (canvas) dense; online-softmax merge | **first iteration of each block: dense prefix** (Sec. 4, "crucial"); locality from call 2 | locality on Q only (paper scores Q/K/V; Q drives the prefix attention); per-query budget B·64 | `test_losa_dense_first_then_active_rows` |

## Handoff-specific verifications

- **MAGE schedule** (official `sglang/srt/dllm/algorithm/mage.py`, `MAGE.prepare_inputs`):
  - `first = [s == 0 for s in states]`, so **seed_calls = 1**. The first forward of every block attends the whole prefix and selects; the remaining forwards of the block reuse the selection.
  - Prompt blocks run dense without selection.
  - Scoring is per layer and per KV head, top-k over prefix tokens (`selection_kernels.py`, `TOPK_IDX[req, h, :]`).
  - **No sink or local-window protection** exists in the official attention or selection kernels (grep for sink / window / recent finds none). The canvas is always attended.
  - Our port matches all of these points.
- **BLASST online vs exact max.** Alg. 1 compares each block max with the *online* running row max `m^(j)`, which includes the current block.
  - An exact-max variant would test against the final row max. Because that max is at least the running max, it skips a superset of the blocks, monotone in λ.
  - On a full prefix the two agree only for blocks after the row's global-max block.
  - We implement the paper's online rule, in forward KV order. The calibration (Alg. 2) is pre-registered on exposed dev as a label-free dense pass (`sota:allkept_exact`). `c` is chosen so the *softmax/PV* skip matches the panel target.
  - The headline *physical* skip stays 0 % because every K tile is read.
- **BLASST saturation (found in Stage 2 calibration, a property of the method).** Skip increases with λ, and λ is
  bounded by 1: with λ > 1 every tile, including the row-max tile, would satisfy the skip test.
  - At λ = 1 a tile is skipped iff its block max is strictly below the previous running max for every voting row.
  - On the LLaDA RULER 4K dense calibration trajectory this caps the softmax/PV skip at 91.48 % (grid c ≥ 4217).
  - The 98.05 % target is unreachable. The Alg. 2 exponential fit extrapolates to c = 5717, which the clamp turns into λ = 1, the maximum-skip setting.
  - Measured PV skip: 91.0 %. The other cells' calibration records (`blasst_calibration_*.json`) state their reachable maxima.
- **Step-dLLM.** The sparse-anchor ablation (`step_dllm_k1_sparse_anchor`) was not run. The paper-exact dense anchor with `k_min = 1` is the only named baseline.
- **DUET / LoSA.** DUET early query sparsity (Sec. 3.3) changes which canvas positions are recomputed per step, i.e. the native update set. It is out of scope under the fixed-native-decoding rule; the prefix-KV component is implemented. LoSA is implemented fully, with Q-only locality.

## Reference identities (read only, never executed; `private/sota_refs/`, purged with the private cache at release)

| Repository | Commit |
|---|---|
| `INV-WZQ/SparseD` | `52155b4aa78368695f96744cade06d2e0865d085` |
| `SNU-ARC/MAGE` | `a2042b323458bd838dc61df0ea64735f2c2eb560` |
| `caesarhhh/FlashBlock` | `ae473916312d6cb726fca569d245d206ae69bc0c` |
| `cameronshinn/blasst-ae-mlsys26` | `108bf9b3f29e29c5b5c055edc52f5c42491a4509` |
| `JetAstra/SDAR` (Stage 0 sampler audit) | `4c2749ba103448f45520e8411533710a1e66574d` |

arXiv abstracts and HTML full texts: 2509.24014, 2512.12087, 2602.05305, 2602.14209, 2604.12056, 2611.01320, 2611.09239,
2611.22191.

## Non-degeneracy checks (Stage 1 requirement)

- **RISA ≠ MAGE.** On a 12-block trajectory every plan call of blocks 8–11 has a different read set from MAGE. The
  HOT/COLD tiers update every block after the grace window, and COLD pages are recovered into plans.
- **Step-dLLM.**
  - `k_min = 1`: every head keeps at least one prefix block per query block, even at ρ = 0.99.
  - Dense anchor cadence: calls 1, 4, 7 at Δ = 3, and calls 1, 7, … at Δ = 6.
- **BLASST.**
  - The threshold is dynamic: λ = c/L changes with L, and skip is monotone in c.
  - The vectorized code is bit-equal to Algorithm 1 written as a literal loop.
- **FlashBlock / FlashBlock+SparseD.** With static Q the merges equal full attention within 1e-4.

## Gate 0 defects fixed (vs `experiments/gate0_sota_selectors.py`, read only)

- **SparseD.**
  - Was: selection on the 1st/2nd call was itself sparse, with logit-mass ranking.
  - Now: a dense selection call, post-softmax avg-pool, and official isolated selection.
- **MAGE.**
  - Was: selection from the 2nd call, per query head, with the canvas inside the softmax.
  - Now: the first-step all-[MASK] dense selection, per KV head, over the prefix-only softmax.
- **Step-dLLM.**
  - Was: `k_min = ⌊B/4⌋` and no dense anchor.
  - Now: `k_min = 1`, dense anchors, and the Eq. 4 global budget.
- **RISA.**
  - Was: a `risa_plan` heuristic with a `budget//10` grace.
  - Now: the full grace / admission / HOT-COLD / page-plan pipeline.
- **BLASST.**
  - Was: none (only the in-house BLASST-CTI).
  - Now: vanilla Algorithm 1 + Algorithm 2.

## Test status

- CPU: `python3 -m pytest -q tests/test_gate1_15_sota.py -m "not cuda"`: 31 passed.
- H100, under the lease: `59 passed` (31 CPU + 28 CUDA parameterizations) in `stage2_exposed_sanity/attempt001/h100_tests.txt`.
  - The first H100 attempt (`h100_tests_attempt1_failed_tf32_pv.txt`, retained) failed one CUDA tolerance test (2e-4 > 1e-4). TF32 had been applied to the `p·V` product, whose softmax probabilities are not BF16-exact.
  - Fix: TF32 is now confined to the BF16-exact logits, and `p·V` runs in full FP32 under an explicit `allow_tf32 = False` context.
  - The rerun passed 59/59 on H100 and 31/31 on CPU.
