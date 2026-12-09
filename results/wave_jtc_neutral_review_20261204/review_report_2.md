# Independent Pre-Gate-2 Review of `Wave-JTC` — Reviewer 2

**Date:** 2026-12-04 · **Reviewer posture:** independent, neutral; this report was written without reading the first reviewer's `review_report.md` in the same directory.
**Scope:** `Global_Supervisor/WAVE_JTC_METHOD_SPEC.md` (frozen candidate, `D-031`), the four production source files, and the public receipts of Gates 0 → 1.6B.
**Method of audit:** (a) direct reading of code, CSV, and JSON files on branch `multi-models` at `HEAD e182b410`; (b) CPU-only numerical checks, committed beside this report as [`review2_cpu_checks.py`](review2_cpu_checks.py) with output in [`review2_cpu_checks.log`](review2_cpu_checks.log); (c) live web search of arXiv, OpenReview, and conference pages, run on 2026-12-04.
**Not done:** no GPU work, no `private/` directory opened, no Gate 2 cohort touched, no file modified outside `results/wave_jtc_neutral_review_20261204/`. I ran the CPU-marked unit tests (`tests/test_gate1_6_wave.py`, `tests/test_gate1_5b_jdtc.py`, `tests/test_gate1_6b_freeze.py`): 16 passed and 36 CUDA tests were skipped.

---

## Section 1 — Executive verdict and scorecard

### Verdict: **Proceed conditionally after targeted revisions. Do not open Gate 2 with the protocol as frozen.**

The method is implemented correctly where I could check it on CPU. The selector's CPU path matched an independent reimplementation of the spec in 300 of 300 randomized trials, and Propositions 1.2, 2.1, 2.2 and 3 hold as stated. The experimental hygiene is better than most papers I review: there are receipts, paired bootstrap intervals, capture counters, all-kept controls, and honest NOT CLEARED verdicts. Wave-JTC beats equal-skip pure pruning (`Exact Mass @ B`) robustly.

Three problems should be fixed before the one-shot Gate 2 reserves are spent:

1. **The tail mechanism already exists in published work.** Mean-key/mean-value compensation of omitted blocks with a count (log n) term is the compensation token of RazorAttention (ICLR 2025). The same idea, applied per block, appears in at least five 2026 training-free sparse-attention papers: SVG-EAR, Sol-Attn, PISA, ClusterAttention and ESTRA. Caching the residual attention of unselected keys across block-diffusion steps and merging it by log-sum-exp is FlashBlock (ICML 2026), which the project already names as its antecedent. The reverse-KL identity is a textbook restatement of the Jensen gap, and ClusterAttention, Sol-Attn and ESTRA already analyze that gap explicitly. A tail-centred paper as currently framed would very likely be judged incremental.
2. **The current Gate 2 comparison set cannot rule out the most damaging alternative explanations.** Physical skip is not cost: with wave selection, FA4 latency follows the busiest unit, not the mean. On DiffusionGemma, the largest gain is attributable to the exact BOS sink term (+22.2 pp), not to the Jensen tail (≈ +3 pp). Several key arms are missing: a BOS-only arm, a latency-matched baseline, a corrected-tail arm, and faithful external ports.
3. **Several spec claims are inaccurate or selectively reported** (details in §4.1). Examples: the "≈27.7 ms dense S/N" is actually W/N. The operator speedups come from synthetic tensors with ε fitted to a mean-B mask. Paired CIs that exist on disk are reported as "(point)". The spec omits rows where Wave-JTC loses (HumanEval Wave-QK; RULER4K 95% BLASST-CTI and in-house `v2_cti`/`cgate_v2_cti`).

None of these requires redesigning the selector or kernels. Each is cheap compared with wasting the sealed reserves: CPU edits plus a few exposed-dev GPU-hours. The minimal action list is in §5.3.

### Scorecard

| Axis | Rating | One-line justification |
|---|---|---|
| (1) Novelty and literature differentiation | **3 / 10** as framed; 5–6 / 10 if reframed | The tail, sink, top-p and GQA-loading components each have close 2024–2026 antecedents. The most distinctive asset is the native-adaptive-stopping `N/C` analysis, which the spec lists but does not lead with. |
| (2) Mathematical and algorithmic soundness | **Correct, low depth (5 / 10)** | Props 1.2, 2.1, 2.2 and 3 are correct; the CPU checks confirm them. None bounds the merged output error. The premise of Prop 1.1 fails on the one real mask measured. Prop 3 does not explain why drift loses to static reuse. |
| (3) Empirical evidence vs SOTA | **4 / 10** | Clean, significant wins over equal-skip pure pruning. Parity with `Exact Mass @ 2B` and the in-house baselines at 95%. A significant loss to 2B at 97%. GraphWalks n=15 cannot discriminate methods. Comparisons with external SOTA are cross-session and partly unfaithful. |
| (4) Systems / hardware rigor | **Measurement 7 / 10; demonstrated speedup 2 / 10** | Measurement discipline is excellent. Operator wins are synthetic-mask and relative to an unsplit Q=32 dense FA4. LLaDA end-to-end W is *slower* than all-kept at 32K. DiffusionGemma W gains are not significant and come from changes in `N/C`, not cheaper calls. |
| (5) Venue fit | **ICML: weak · MLSys: not ready · ICLR/NeurIPS: best path** | The strongest defensible paper is an empirical-insight paper on sparse attention under native adaptive stopping, with Wave-JTC as the method. MLSys requires the Gate 3 serving result against FlashInfer/FA3-class decode baselines. |

---

## Section 2 — Online literature search and novelty audit (2024 – Dec 2026)

All entries marked ✔ were opened or confirmed in this session via arXiv abstract/HTML pages or conference pages. Entries marked ◇ are cited from reviewer knowledge (IDs not re-fetched today).

### 2.1 Ledger of the closest prior art

| # | Work | Venue / date | What it does | Overlap with Wave-JTC |
|---|---|---|---|---|
| 1 ✔ | **FlashBlock** — Chen, Cai, Zhuang. [arXiv 2602.05305](https://arxiv.org/abs/2602.05305), [ICML 2026 poster](https://icml.cc/virtual/2026/poster/66319), [PMLR](https://proceedings.mlr.press/v306/chen26g.html) | ICML 2026 | Caches the block-external attention output and its log-normalizer (Eq. 6). It merges them with fresh block-internal attention via LSE (Eq. 9) and reuses them across denoising steps. It is also combined with SparseD: "caching and reusing the residual attention term associated with 𝒥_out [unselected keys] across diffusion steps, while recomputing sparse attention over 𝒥_in". It reports accuracy recovery under aggressive sparsification (e.g., GSM8K 34.72 → 42.68 at 20% density on Trado-4B). | **Direct antecedent of the static tail plus held-call reuse plus LSE merge, in block diffusion.** Delta: FlashBlock's residual is exact (it needs the omitted KV once per block). Wave-JTC approximates it from 1/64-size tile metadata without reading omitted V. |
| 2 ✔ | **RazorAttention** — Tang et al. [arXiv 2407.15891](https://arxiv.org/abs/2407.15891) | ICLR 2025 | For non-retrieval heads it keeps sinks and a recent window and folds dropped tokens into a *compensation token*: k̂ = mean of dropped keys, v̂ = mean of dropped values (Eq. 4). It enters attention as `N_d·exp(q k̂ᵀ)·v̂` in a joint normalizer (Eq. 5), equivalent to a +log N_d logit. | **The Wave-JTC tail formula for one omitted region**, plus sink retention, in AR LLMs. Wave-JTC applies it per omitted tile (multi-centroid). RazorAttention gives no error bound for the token. |
| 3 ✔ | **ESTRA** — Liu et al. [arXiv 2611.10448](https://arxiv.org/abs/2611.10448) | Nov 2026 (training-free video DiT) | Eq. 3: `softmax([S_sel, S_rep + log n_rep])·[V_sel; V_rep]` with block-mean values. It notes that the mean logit misses `E[e^ε]` and **corrects** it with a variance term (VCM: `l = z + log r + δ`). | **Same formula, including the log-count term.** ESTRA treats the Jensen gap as an error to correct; Wave-JTC claims it is beneficial damping. That is a testable disagreement (see §5). |
| 4 ✔ | **Sol-Attn** — Li et al. (NVIDIA). [arXiv 2607.24027](https://arxiv.org/abs/2607.24027) | Jul 2026 | Zeroth-order Taylor term around the block mean key: `D_i = Σ_{j∈U} B·exp(Q_i K̄_jᵀ) + exact`, with block value sums. It bounds the denominator underestimate as "second order in the centered score spread". | Same compensation, plus an explicit Jensen-gap bound. |
| 5 ✔ | **PISA** — Li et al. [arXiv 2602.01077](https://arxiv.org/abs/2602.01077), [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/150938) | NeurIPS 2026 | Exact critical blocks. Non-critical blocks are approximated by a block-wise Taylor expansion around each block's mean: a zeroth-order term (aggregated values) plus a first-order covariance correction. Block selection is error-aware. | Zeroth-order term = Wave-JTC tail; the first-order term corrects the Jensen gap. |
| 6 ✔ | **SVG-EAR** — Zhou et al. (Berkeley). [arXiv 2603.08982](https://arxiv.org/abs/2603.08982) | Mar 2026 | Centroid logits for masked blocks inside one softmax, with `ln(W_j)` count weights and mean values. Exact compute goes to the highest-error blocks. | Same compensation with count term; error-aware routing. |
| 7 ✔ | **ClusterAttention** — Nordenram & Dittmann. [arXiv 2608.26965](https://arxiv.org/abs/2608.26965) | Aug 2026 | "Striped mean-compensation" in a joint normalizer. It explicitly states that "|c|δ_c is the attention-mass error … caused by Jensen's inequality". | **The Jensen-gap analysis of mean-key compensation already exists.** |
| 8 ✔ | **DecoupAttn** — Li et al. [arXiv 2611.05917](https://arxiv.org/abs/2611.05917) | Nov 2026 | Cluster centroids compensate all keys, exact attention on budgeted blocks, and a per-step cache refresh of the compensation ("Reassign Cache"). | Compensation plus cross-step reuse (video). The formula was not verifiable from the PDF. |
| 9 ✔ | **MC-Sparse** — [arXiv 2610.06801](https://arxiv.org/abs/2610.06801) | Oct 2026 | Training-free additive residual `R_τ = O_full − O_sparse` computed at anchor steps and reused across denoising steps with the selected indices. | Cross-step tail-compensation reuse (DiT), additive form. |
| 10 ✔ | **SparsePR** — Taghavi et al. [arXiv 2608.18484](https://arxiv.org/abs/2608.18484) | Aug 2026 | Training-free reconstruction of the omitted-mass residual `R_i = p_{U,i}(O_U − O_sp)` via a ridge map. | Same problem statement (residual of omitted support), different estimator. |
| 11 ✔ | **Twilight** — Lin et al. [arXiv 2502.02770](https://arxiv.org/abs/2502.02770) | NeurIPS 2025 | Top-p (cumulative-mass) token pruning gives adaptive per-head budgets on top of any base selector. | Cumulative-mass selection rule. |
| 12 ✔ | **FlexPrefill** — Lai et al. [arXiv 2502.20766](https://arxiv.org/abs/2502.20766) | ICLR 2025 | Per head, query-aware blocks are selected until cumulative score exceeds γ; there are `min_budget` and `max_budget` parameters. | Top-p plus floor/cap; Wave-JTC's cap is a `max_budget`. |
| 13 ✔ | **Native Sparse Attention** — Yuan et al. [arXiv 2502.11089](https://arxiv.org/abs/2502.11089); **FSA** [arXiv 2508.18224](https://arxiv.org/abs/2508.18224) (ICLR 2026) | 2025 / ICLR 2026 | "Group-centric data loading": all query heads of a GQA group share each KV block load. NSA also has a *compressed* (trained) block-summary branch alongside selected blocks. | `dg_gqa_exact_discovery`'s loading strategy, and the trained analogue of "selected blocks + compressed rest". |
| 14 ✔ | **LeanAttention** — [arXiv 2405.10480](https://arxiv.org/abs/2405.10480) | MLSys 2025 | Stream-K style decode attention. Associative softmax rescaling balances unequal KV splits across SMs. | Solves the CTA skew that motivates the wave cap without capping budgets. |
| 15 ✔ | **RISA** — Zhong et al. [arXiv 2611.22191](https://arxiv.org/abs/2611.22191) | Nov 2026 | Block-diffusion sparse attention with recoverable HOT/COLD tiers, a G=8-block grace window, page summaries scored by max-after-dot from a seed forward, and a 512-page cap. Quality runs on **LLaDA2.2-mini** keep "native commit and stopping rules"; the default uses a small learned admission correction. | Same model, and native stopping in quality runs. The spec's blanket claim that prior dLLM baselines are fixed-step is too broad for RISA. |
| 16 ✔ | **Step-dLLM** — Zeng et al. [arXiv 2611.01320](https://arxiv.org/abs/2611.01320) | NeurIPS 2026 | Periodic anchor-step mask refresh, head-adaptive global top-K, floor `k_min` (all experiments use `k_min = 1`), fixed steps. | Periodic refresh plus head-adaptive budgets. The project's port uses `k_min = ⌊B/4⌋`, which differs from the paper's setting. |
| 17 ✔ | **DUET** [arXiv 2611.09239](https://arxiv.org/abs/2611.09239); **LoSA** [arXiv 2604.12056](https://arxiv.org/abs/2604.12056); **MAGE** [arXiv 2602.14209](https://arxiv.org/abs/2602.14209); **SparseD** [arXiv 2509.24014](https://arxiv.org/abs/2509.24014) (ICLR 2026); **Focus-dLLM** [arXiv 2602.02159](https://arxiv.org/abs/2602.02159); **BA-Att** [arXiv 2605.19726](https://arxiv.org/abs/2605.19726) | 2025–2026 | dLLM prefix-KV sparsity with per-block reuse. None does tail compensation or cumulative-mass with a cap. BA-Att uses mean-pooled block logits for ranking only. | Competitors for Gate 2. DUET (Nov 2026) reports 1.34× E2E at 32K on LLaDA2.1-mini, a near-identical setting, and should be added. |
| 18 ✔ | **Lost in a Few Heads** — [arXiv 2611.21917](https://arxiv.org/abs/2611.21917) | Nov 2026 | Diagnoses that mean-pooled key summaries dilute needles in selectors. Repairs by full attention in flagged heads. | Supports Wave-JTC's choice of *exact* discovery. It is also a reviewer argument that per-head failure, not tail mass, drives retrieval loss. |
| 19 ◇ | StreamingLLM (Xiao et al., ICLR 2024, arXiv 2309.17453); Quest (ICML 2024, arXiv 2406.10774); XAttention (arXiv 2503.16428); SpargeAttn (arXiv 2502.18137); SeerAttention (arXiv 2410.13276); MoBA (arXiv 2502.13189); MagicPIG (ICLR 2025, arXiv 2410.16179); Scatterbrain (NeurIPS 2021, arXiv 2110.15343); Tactic (arXiv 2502.12216); FlashInfer (MLSys 2025, arXiv 2501.01005); Ada-KV (arXiv 2407.11550) | — | Sinks; block min/max discovery; threshold block selection; mean-pooled block prediction with self-similarity checks; sampling-based tail estimation; sparse + low-rank residual; cumulative-target selection; LSE `merge_state`/cascade attention; adaptive head budgets. | Background antecedents for each component. |

### 2.2 Direct novelty judgment

**Already known or incremental:**
- *Mean-key/mean-value tail with count multiplicity and joint/LSE merge* — RazorAttention (2024/ICLR 2025) for one region. SVG-EAR, Sol-Attn, PISA (zeroth order), ClusterAttention, ESTRA and DecoupAttn (2026) apply it per block.
- *Static reuse of the omitted-region contribution across denoising steps, merged by LSE with a fresh sparse kernel* — FlashBlock (ICML 2026), plus MC-Sparse and DecoupAttn for DiTs.
- *The identity γ = exp(−KL(u‖w))* — the Gibbs/Donsker–Varadhan form of the log-sum-exp Jensen gap; one line of algebra. ClusterAttention, Sol-Attn and ESTRA already discuss this underestimate.
- *Exact sink token* — StreamingLLM. RazorAttention also keeps sinks beside its compensation token, and RISA protects the initial pages. The zero-copy fold inside the merge kernel is good engineering, not a research contribution.
- *Cumulative-mass (top-p) per-head budgets with floor/cap* — Twilight, FlexPrefill and XAttention, and the repository's own V27 cumulative-mass selector (Gate 0 sealed control `cumulative_d128`).
- *GQA-shared KV loading in a scoring kernel* — NSA, FSA, and arXiv 2609.20888.
- *Periodic r=4 refresh* — inherited from Yuhan's V31; also Step-dLLM and PulseCol.

**Plausibly new (if supported by evidence):**
1. A controlled, receipt-backed study of how training-free sparse attention distorts **native adaptive stopping** in block-diffusion LLMs (N/C inflation, early EOS, the four separated mechanisms). The closest work, RISA, keeps native rules for quality but replays dense trajectories for timing. This is the strongest asset.
2. The empirical claim that, in LLM retrieval workloads, **leaving the Jensen gap uncorrected beats correcting it** (static mean-key tail vs exact-LSE tail). This directly contradicts the design choices of ESTRA, PISA and Sol-Attn in video DiTs. It would be an interesting, citable finding, but today it rests on a 10-prompt / 3-graph projected-L2 diagnostic (`gate1_5_tail_diag_20261202/.../attempt003/summary.md`), not on live accuracy.
3. The **refutation of first-order query-drift extrapolation** for reused tails (6/6 cells). It is a useful negative result, but small.
4. Approximating FlashBlock's residual **without reading omitted V**, at refresh only, in a block-diffusion setting where the exact-QK discovery pass is already paid for.

**Collision verdict.** No single paper does all of Wave-JTC. A reviewer can still write, accurately: *"This is FlexPrefill/Twilight-style top-p selection + RazorAttention/ESTRA-style mean-key compensation + FlashBlock-style cross-step residual reuse + an attention sink, applied to block-diffusion LLMs."* I consider that sentence the single most likely rejection argument.

**Venue calibration.**
- **ICML main track:** weak. The algorithmic novelty is incremental (above), and the theory is elementary and does not bound the quantity of interest (§3).
- **MLSys:** not ready. Its central question is whether the method delivers end-to-end serving speed against the best dense and sparse decode stacks. Today: LLaDA end-to-end is slower than all-kept at 32K, DiffusionGemma end-to-end gains are statistically unestablished and come from fewer calls, and the operator wins are synthetic-mask and relative to an unsplit Q=32 FA4 baseline. If Gate 3 delivers, a co-design paper (GQA discovery + allocation-free selection + fused merge + resident paged consumer) could fit MLSys, but the algorithmic pieces would be presented as engineering.
- **ICLR / NeurIPS:** the best fit. Lead with an empirical-insight paper: "Sparse attention under native adaptive stopping: trajectory distortion and a training-free fix". Wave-JTC is the method; mean-key damping vs correction and the BOS/sink failure created by top-p selection are the analysed mechanisms. This framing turns the prior-art collision into related work rather than a refutation. Check current deadlines; I did not verify 2027 dates.

---

## Section 3 — Mathematical, algorithmic and implementation audit

### 3.1 Propositions

**Proposition 1 (mass guarantee and wave bound).**
- *1.2 is correct but tautological.* With one shared order π_u and k_u = max_i k_{u,i}, any row feasible within k_u retains ≥ 1−ε. My CPU check found 0 violations in 300 randomized trials, including padding rows, exact ties, ε ∈ {0, 0.05, 0.5, 0.875, 1}, and k_max ∈ {0, 1, 3, 6, 100}.
- The guarantee is weak exactly at the headline operating points. ε = 0.50 / 0.875 / 0.78 means rows may retain only **50% / 12.5% / 22%** of refresh-time mass. It also holds only at refresh (t = 0), not on held calls. "Exact refresh mass retention" should be stated with that caveat.
- *1.1's "≤ 2× worst-to-mean whenever k̄ ≈ B_ref" has a premise that fails on the one real mask measured.* `results/gate1_6_wave_jdtc_20261203/final_report/attempt002/stage4_ablations.csv` (cap rows) shows the captured LLaDA 128K state with **optional mean 11.0, max 99** (≈ 9× worst-to-mean, `cap_hit = False` at 1.5B, 2B, 4B and unbounded caps). The cap bounds the absolute maximum (|M| + 2B_ref tiles). It does not bound the skew relative to the mean, and the mean is set by ε, not by B_ref.
- In the same file, RULER4K 97% accuracy is insensitive to the cap: 66.58 / 66.58 / 66.79 / 66.14 for 1.5B / 2B / 4B / unbounded. **No measured real workload shows the cap binding.**

**Proposition 2 (Jensen–reverse-KL identity, Pinsker coupling, BOS singleton).**
- *2.1 is exact* (max deviation 7.2e-15 over 2000 random tiles in my check). It is a restatement of the Jensen/Gibbs gap (§2.2). It holds for post-RoPE keys because the logit is linear in the cached key.
- With BF16 inputs (the production `bmm` uses BF16 q and BF16 k̄), γ̂ ∈ (0, 1] is no longer guaranteed. On near-homogeneous synthetic tiles, γ̂ > 1 occurred in **1045/2000** cases (max 1.011). This is harmless numerically but contradicts the wording "∈ (0, 1]" for the implementation.
- *2.2 is correct* (0 violations in 2000 trials) but loose: median lhs/bound = 0.082. Two caveats matter more.
  - (i) It bounds the per-tile **value proxy error**, not the merged output error. Write α = Z_D/Z and α̂ = Ẑ_D/(Z_K + Ẑ_D). Then ô − o = (α̂ − α)(μ_D − u_K) + α̂(v̂_D − μ_D): a *mass-deficit* term and a *value* term. Mean-key damping shrinks the second term and inflates the first. **Neither exact-LSE weighting nor mean-key weighting dominates.** My constructed cases show both orderings. With homogeneous values and spread keys: exact-LSE error 0.000, mean-key 0.170, pruning 1.262. With a needle tile: exact-LSE 1.178, mean-key 1.111, pruning 1.148. The needle case also shows the tail cannot recover a needle; recovering needles is entirely up to selection.
  - (ii) The useful content is that injected value error per unit of true tile mass is at most max_γ γ·√(2 log 1/γ) = e^{−1/2} ≈ **0.607 r_v**, versus ≤ 2 r_v for undamped weighting. That is a factor of ≈ 3.3 in the worst case, at the price of dropping (1 − γ) of the mass. Present it as a **bias–variance (shrinkage) trade-off**, not as "mathematically resolves diffuse-mass collapse" (RESEARCH_PLAN §0.3).
- *Empirical magnitude:* the Gate 1.5 tail-log-Z MAE of the mean-key tail is 2.70 nats (LLaDA) and 1.83 nats (DiffusionGemma). The mean-key tail therefore restores only about **7–16% of omitted mass** on average; it is closer to "soft pruning" than to compensation.
- *2.3 (BOS singleton)* is trivially correct (n = 1 ⇒ γ = 1). Note the causal story: k_u = 0 units are *created by the top-p rule*, since a row with mandatory mass ≥ 1 − ε keeps zero optional tiles. Those units drop Tile 0 and the sink with it. Gate 1.5 reports Tile 0 inside uniform-B support 97.5% of the time on DiffusionGemma. The BOS term therefore mostly repairs a failure that wave selection introduces.

**Proposition 3 (convexity and drift).**
- *The ordering z_drift ≤ log Ẑ(q_t) ≤ log Z(q_t) is exact* (0 violations in 2000 trials).
- *It does not explain why drift loses to static reuse.* The static estimate log Ẑ(q_0) has **no ordering** relative to log Z(q_t). With tight tiles and held queries that scale along q_0, it was above the exact value in 1158/2000 cases and below in 842. Drift helps when it moves toward log Z(q_t) and hurts otherwise.
- The data agree: drift worsened log Z on only 54.8% (k=0) and 58.9% (k>0) of rows. That is barely above a coin flip, so the −34.23 / −20.71 pp accuracy collapses more plausibly come from the heavy tail (p99 |drift| 3.28 nats, max 10.11; p99 merge-weight shift 0.467) than from a systematic sign effect.
- The diagnostic itself (`gate1_6b_wave_jtc_freeze_20261204/final_report/attempt001/summary.md`) also shows the *static* tail carries **median 1.26 / 1.75 nats** log-Z error and a median tail-weight error of 0.15 / 0.26 at held queries. Static reuse is less bad than drift, not accurate.
- Recommendation: keep Prop 3 as a lemma ("first-order drift is a lower bound and cannot repair the Jensen gap"). Drop "explains drift failure" and present the drift result empirically (6/6 cells, paired CIs on 2 cells).

### 3.2 Algorithmic weak points

1. **ε is a per-cell knob, not a global constant.** The seven reported cells use seven ε values (0.125 → 0.875), each chosen by skip-only bisection. HumanEval's ε was locked on 32 tasks drawn *from the 164 evaluated tasks* (`cells/attempt001/he_skip_lock_protocol.json`), which is transductive label-free calibration. The phrases "zero-heuristic" and "two global parameters" should go. Gate 2 needs a pre-registered ε(L, target) rule fitted on non-Gate-2 prompts.
2. **k_max = 2·B_ref couples the cap to a reference uniform budget defined per operating point.** B_ref = `prefix_budget(tiles, 1, skip)` for LLaDA, or the raw B for DiffusionGemma. At 4K/97% this gives a cap of max(3, ≈4) tiles. The cap is therefore a length-and-target-dependent hyperparameter, not hardware-derived.
3. **Worst-row ranking vs packing.** Ranking tiles by max_i p_{u,j,i} and taking a shared prefix is conservative. A single outlier row can pull a whole unit to k_max. A row-coverage set cover (or ranking by mean mass with a coverage check) could cut tiles at equal coverage. This was not ablated.
4. **Static tail aging.** The tail summary is frozen for three held calls while u_K and log Z_K are fresh. The merge weight therefore mixes refresh-time and current-time normalizers, and the measured weight error is large (above). The r=4 sensitivity of *Wave-JTC* (not BVSA) is not reported; RESEARCH_PLAN Gate 4 lists it.

### 3.3 Code-vs-spec audit

All four files hash to the spec's prefixes: `gate1_6_wave_selector.py` 4d3898ea…, `gate1_5b_jdtc_kernels.py` 2fd164e6…, `gate1_6_dg_gqa_discovery.py` 283e54ca…, `gate1_6b_freeze.py` 3837b3b3….

| # | Finding | Severity | Evidence |
|---|---|---|---|
| C1 | **The frozen sources, their tests and the spec are untracked in git** (`git status`: `?? experiments/gate1_6_*.py`, `?? tests/test_gate1_6_wave.py`, `?? Global_Supervisor/`). A "freeze" identified only by SHA-256 of untracked files does not meet AGENTS.md's "spec (committed) → frozen protocol → deploy/source pins". | **High (provenance)** | `git status --short` |
| C2 | **Triton `tl.constexpr` specialization on geometry that changes every canvas.** Examples: `FIRST`, `LENGTH`, `TILES` in `_update_tiles` (`gate1_5b_jdtc_kernels.py:115`); `TILES`, `Q` in `_masked_weights`; `TILES` in `_merge`; `T`, `M0`, `M1`, `CAP` in all selector kernels (`gate1_6_wave_selector.py:33–99`). Every new prompt length or canvas position JIT-compiles new variants. The "0 timed compiles" receipt holds because each clean replay follows an **audit pass of the same request** and a compiling clean replay is retried (`cells/attempt001/wave_jtc_dg.py:386–398`). The steady-state measurement is legitimate, but first-request JIT cost on unseen prompts is unmeasured and could be seconds per request. The discovery kernel already shows the fix: `do_not_specialize=["L", "TILES"]`. | **High for Gate 3 / any serving claim** | code lines cited |
| C3 | `drift=False` saves **1 of 3** tail `bmm`s (33%), not "50% of tail BMM FLOPs" (spec §2.4). The frozen code still copies q into `workspace.anchor` and uses it as the `bmm` input (`bf16_tail_summary`, line 186). "The finalized production workspace omits both buffers" describes code that does not exist yet. | Low (claim accuracy) | `gate1_5b_jdtc_kernels.py:180–196` |
| C4 | "Bit-exact" discovery: the measured max abs error vs FP32 is 1.43e-5 and vs legacy 9.54e-7. That is FP32-accumulation-accurate, not bit-exact. The kernel defaults (`rows=16, stages=3, warps=4`) differ from the spec's `32/2/8`; the runner passes a config dict, so make the frozen config explicit in the spec or the code. | Low | `gate1_6_dg_gqa_discovery.py:42–43` |
| C5 | Merge-kernel edge cases are handled correctly. With z = −∞ and BOS omitted, `mean_v = 0`, σ(+∞) = 1 ⇒ mean = v₀ and z = b, so no NaN. With no omitted tiles, the weights are zero and LSE = −∞ (a no-op). Padding rows in the selector get mandatory mass 1 ⇒ k = 0. When Tile 0 lies inside M, the BOS fold is skipped. | OK | read |
| C6 | `_prefix` uses `tl.cumsum`. A parallel scan need not produce monotone partial sums bit-for-bit, so k_{u,i} could differ by ±1 from the sequential definition in rare float ties. The CPU path matched my sequential reference in 300/300 trials. | Nit | `gate1_6_wave_selector.py:77–79` |
| C7 | BF16 storage of k̄, v̄, the softmax weights and û (`TailWorkspace.weights` is BF16). Weight rounding means the weights need not sum exactly to 1, and γ̂ can exceed 1 (§3.1). Harmless at the accuracy level observed, but the "exact" wording should be scoped. | Nit | `gate1_5b_jdtc_kernels.py:73–77` |
| C8 | Wave-QK skips the merge entirely, in both runners (`compensate = arm != "wave_qk_prune"`). It therefore lacks the exact BOS term as well as the tail. **Wave-JTC − Wave-QK conflates tail and BOS** (see §4.2). | **High (attribution)** | `stage2_calibration/attempt002/wave_llada.py:55`; `cells/attempt001/wave_jtc_dg.py:139` |
| C9 | The "Uniform JDTC (no wave)" ablation row is `jdtc_exact`, which **uses drift**. The drift-free no-wave arm exists (`static_tail_bos0_exact`, Gate 1.5B): 51.76% (RULER4K 97) and 42.63% (GW-45K B=64). Use it. | Medium | `gate1_5b_jdtc_val_20261203/.../summary.md` |
| C10 | Stage 1 teardown exit 134 (`malloc(): invalid size`) is unresolved (disclosed in spec §6.5b). | Medium (release hygiene) | spec |

---

## Section 4 — Empirical proof audit

### 4.1 Numbers on disk vs the spec

I recomputed or cross-read every §5.2 entry from `results/gate1_6b_wave_jtc_freeze_20261204/final_report/attempt001/{wave_jtc_dev_matrix.csv, paired_comparisons.json}`. **Every listed score, skip, N/C and W value matches the CSV.** The discrepancies are about what is omitted or mislabelled:

| # | Spec statement | What the files show |
|---|---|---|
| D1 | Wave-QK / Uniform JDTC deltas reported as "(point)" | Paired CIs exist in `paired_comparisons.json`: RULER4K 95% vs Wave-QK **+3.76 [+0.29, +7.40]**; 97% vs Wave-QK **+4.62 [−1.65, +10.79]**; 97% vs uniform_jdtc **+14.67 [+8.13, +21.08]**; GW-45K B=64 vs Wave-QK **+25.22 [−0.31, +50.85]**, vs uniform_jdtc **+10.44 [−18.71, +39.98]**. Two of the five headline synergy deltas are not significant. |
| D2 | HumanEval 50% table | Omits **wave_qk_prune 82.93%** (45.38% skip; Wave-JTC − it = **−3.05 [−7.93, +1.83]**), uniform_jdtc 73.78%, and the paired delta vs native dense **−6.10 [−11.59, −0.61]**, which is significantly worse. |
| D3 | RULER4K 95% table | Omits bvsa_fulld **79.96%** (Δ +0.50 [−2.85, +3.69]) and uniform_jdtc 70.19% (Δ +10.27 [+5.04, +15.50]). Also omits the Gate 0 sealed controls at ~95% skip: **blasst_cti 80.36, v2_cti 81.59, cgate_v2_cti 82.44** (`gate0_baseline_defect_20261123/final_report/attempt004/summary.md`). These match or exceed Wave-JTC's 80.46, albeit cross-session and unpaired. |
| D4 | "Live DG Wave-JTC already beats dense_full wall time (1.12–1.17×)" | Paired clean-W ratio CIs vs dense: **[0.541, 1.575]** (B=64) and **[0.533, 1.462]** (B=256). Neither is significant, and dense is an archived cross-session run. |
| D5 | "per-call S/N (28.7/34.4 ms) does not yet beat dense_full (~27.7 ms)" | Dense has **no clean S** in the CSV. 27.7 ms = clean W_sum / N = 474.48 s / 17,112, a W/N quantity. Dense audit S/N = 412.84 s / 17,112 = **24.1 ms**; Wave-JTC audit S/N = 462.26 / 13,935 = 33.2 ms. Per call, Wave-JTC is ≈ 10% (W/N) to ≈ 38% (audit S/N) slower than dense. |
| D6 | §5.1 "Isolated H100 operator speed" | `stage1_kernels_r4/attempt001/benchmark.py` uses **synthetic** Q/K/V with a deterministic concentration sweep, held queries = q₀ + N(0, 0.01–0.03), and ε bisected so mean optional tiles = B exactly (ε = 0.9476 / 0.9949 / 0.9943). Its receipt says: "Epsilon fitted to synthetic operator mean B only." These ε values bear no relation to the accuracy cells' ε. Label it synthetic. |
| D7 | Mean-key "cut LLaDA acceptance flip rate (20.44% → 13.31%)" | 13.31% is **`drift_tail_meankey_bos0`** (the retired drift variant). Pure pruning's flip rate was **12.79%**, lower than both. The static mean-key flip rate is not the number quoted (Gate 1.5 attempt003 summary). |
| D8 | "Static tail vs drift won 6/6 cells (+0.38 to +34.23 pp)" | True as point estimates. Paired CIs exclude 0 only on GW-45K B=64/256 (and touch 0 on RULER32K 95/97). Say "6/6 point, 2/6 CI-significant". |

### 4.2 SOTA comparison audit

**(a) vs equal-skip `Exact Mass @ B`: proven and robust.** +9.53 [+5.04, +13.92] (RULER4K 95), +22.65 [+15.69, +29.35] (RULER4K 97), +12.80 [+6.10, +20.12] (HumanEval 50), +5.38 [+1.54, +9.23] (RULER32K 97), +42.74 [+11.89, +72.99] (GW B=64). Caveat: *equal skip is not equal cost.* In the Stage 1 replays, Wave-JTC's held FA4 call costs **1.38×** (DG 46K: 383.7 vs 278.0 µs) and **1.47×** (DG 128K: 608.0 vs 413.9 µs) the uniform-B call at the *same mean tile count*, because FA4 latency follows the busiest unit. Relative to uniform 2B, the Wave-JTC FA4 call costs 0.79–0.82×. The fair comparator is uniform exact mass at the budget whose **measured** latency equals Wave-JTC's (≈ 1.6–1.7 B on DiffusionGemma). That arm does not exist yet.

**(b) vs stronger-budget `Exact Mass @ 2B`: not proven.**
- *Same-target pairs:* RULER4K 95% +0.18 [−2.44, +2.78] (parity); 97% **−5.18 [−10.26, −0.27]** (significant loss; N/C ratio vs 2B [1.136, 1.310]); RULER32K 95% −2.31 [−4.62, 0.00]; 97% +1.15 [−2.31, +4.62]; GW B=64 +7.75 [−12.46, +29.69]; GW B=256 −0.65 [−20.12, +18.99].
- *Pareto reading on the skip axis:* Wave-JTC@95 (80.46% at 95.27% skip) dominates 2B@97-target (72.47% at 94.94%), and Wave-JTC@97 on RULER32K (88.72% at 97.51%) dominates 2B@97-target (87.56% at 93.96%). These are favourable points, but on the *skip* axis. On a measured-latency axis the gap shrinks by the skew factor above. That plot is the one a reviewer will ask for, and it has not been produced.

**(c) vs external dLLM SOTA: suggestive, not clean.**
- Gate 0's numbers come from a different session and are not re-paired with Wave-JTC (the Gate 1.6B summary says so explicitly).
- **The MAGE and RISA-plan ports produce bit-identical rows** in every Gate 0 RULER4K cell (same score, N, C, T). The prior internal review already noted "these ports coincide at the small optional quota". The RISA paper (§2.1 #15) has HOT/COLD tiers, a G=8 grace window, max-after-dot page summaries and recovery reads. A port that collapses to MAGE is not RISA, and an ICML/MLSys reviewer who knows RISA will reject that comparison.
- The Step-dLLM port uses `k_min = ⌊B/4⌋`; the paper uses `k_min = 1`.
- At RULER4K 95%, BLASST-CTI (80.36) is at parity with Wave-JTC. At 97%, BLASST-CTI collapses (26.92) and Wave-JTC wins clearly. "CTI" is the project's own fix, so this is not vanilla BLASST.

**(d) Ablations: the attribution is weaker than claimed.**

| Cell | Exact Mass @ B | + wave (Wave-QK) | + tail, BOS in centroid (`static_no_bos0`) | + exact BOS (= Wave-JTC) |
|---|---|---|---|---|
| DG GW-45K B=64 | 13.13 | 30.65 (+17.5) | 33.63 (+3.0) | **55.87 (+22.2)** |
| LLaDA RULER4K 97 | 44.64 | 62.68 (+18.0) | 66.36 (+3.7) | 67.29 (+0.9) |

On DiffusionGemma, **the exact BOS sink term carries almost all of the gain over Wave-QK**. The Jensen tail adds about 3 pp, and the BOS ablation CI is [−49.12, +4.49] at n=15. On LLaDA 4K, the tail adds about 4 pp and BOS about 1 pp (n.s.; BOS does reduce N/C by 12.4%, CI [1.049, 1.203]). On RULER32K, neither component helps (vs Wave-QK −0.77 / +0.38; vs uniform_jdtc −1.92 / 0.00). On HumanEval, Wave-QK scores higher than Wave-JTC (at 4.5 pp less skip). The missing arm is **Wave-QK + exact BOS, no tail**. If it matches Wave-JTC, the method simplifies to "top-p + sink", and the tail collision with prior work becomes moot.

**(e) vs Dense FULL / All-kept FA4.**
- LLaDA RULER32K 95%: −2.31 [−3.85, −0.77] vs all-kept, **significantly worse**.
- HumanEval: −6.10 [−11.59, −0.61] vs native dense, **significantly worse**.
- RULER4K 97%: −14.33 [−19.78, −9.00], with N/C **+32%** (ratio CI [1.221, 1.425]) and W 1.108–1.208× all-kept.
- DiffusionGemma: no significant difference (n=15).

### 4.3 Answers to the specific weak-point questions

- **Why huge gains on GW B=64 and RULER4K 95/97%, but a tie on RULER32K?**
  - At 32K the calibrated ε is small (0.125 / 0.25), so each row keeps ≥ 75–87.5% of refresh mass. The omitted tail weight α is small and the tail has little to add.
  - Every reasonable variant (uniform+tail, wave without tail, Wave-JTC, 2B) lands at 87.6–90.3, within about 2.5 pp of all-kept's 90.26. The components are near-ceiling substitutes, and n=26 cannot resolve 1–2 pp.
  - At 4K/97% (ε = 0.875) most mass is omitted, so the tail matters.
  - On DiffusionGemma, the gain is mostly the restored sink (above).
  - Large gains appear where pure pruning fails catastrophically, and those failures (sink loss, mass collapse) are exactly what prior work's sink retention and mean compensation address.
- **How serious is GW-45K B=256 (46.80%)?** Serious as a signal, not as a failure.
  - Plain `Exact Mass @ B` at B=256 scores *higher* (48.29%) at *higher* skip (71.90% vs 68.40%).
  - Wave-JTC is non-monotone in budget (55.87 at B=64 vs 46.80 at B=256).
  - The paired SD of the GW score difference is about 39–52 pp, so n=15 cannot rank methods.
  - Conclusion: Wave-JTC shows no advantage over plain exact mass at moderate sparsity on DiffusionGemma, and GraphWalks at this n is a stress test, not evidence.
- **How serious is RULER4K 97% vs 2B?** Moderate.
  - At equal targets it is a significant loss: −5.18 pp, and +14% calls vs 2B.
  - At 2B's actual operating point (94.94% skip), Wave-JTC@95 is better (+7.99 pp, unpaired cross-cell).
  - The honest statement: Wave-JTC moves the skip frontier outward between 91% and 95%, but the 97% regime is not solved. It loses 14.3 pp to all-kept and inflates N/C by 32%, which is the trajectory distortion the paper claims to fix.
- **How serious is the absence of E2E speedups?**
  - **Fatal for MLSys and serious for ICML/ICLR.** On LLaDA, clean W is *slower* than all-kept: RULER32K ratio CIs [1.005, 1.013] and [1.027, 1.037]; RULER4K 95% [1.000, 1.059]. On DiffusionGemma, the W gain is not significant and comes from lower N/C, while per-call cost is higher (D5).
  - The DiffusionGemma profile (`stage4_ablations.csv`, `profile_gqa`) puts all GLOBAL-attention work at ≈ 7.1 s of 33.5 s wall (21%), with MoE/FFN and other work at 63%. That caps the attention-only speedup at ≈ 1.27× even with free global attention.
  - The **7.58× vs dense at LLaDA 128K is against an FA4 call with H_q·Q_B = 16 CTAs and no KV splits on a 132-SM H100.** At 1,328 µs per call, this dense baseline runs far below bandwidth and compute rooflines; a split-KV decode kernel (FlashDecoding/FlashInfer/LeanAttention) would shrink that ratio substantially.
- **How serious is per-length ε calibration?** Moderate. It is a normal operating-point knob, but it contradicts "zero-heuristic / two global parameters", and its current use is transductive. Fix it by pre-registration (§5.3).
- **Wave-JTC vs Wave-QK on 32K?** Not distinguishable: −0.77 [−4.62, +3.08] and +0.38 [0.00, +0.77].

### 4.4 Statistical power for Gate 2

The table below derives paired SDs from the on-disk CI widths (half-width ≈ 1.96·SD/√n). The "n for ±m" columns give the sample size at which a 95% CI half-width reaches ±m pp at zero true difference. Roughly double them for 80% power.

| Comparison | n now | CI half-width | paired SD | n for ±2 pp | n for ±5 pp |
|---|---|---|---|---|---|
| RULER4K 95 vs 2B | 130 | 2.61 | 15.2 | 221 | 35 |
| RULER4K 97 vs 2B | 130 | 4.99 | 29.1 | 810 | 129 |
| RULER32K 95 vs 2B | 26 | 2.31 | 6.0 | 34 | 5 |
| HumanEval 50 vs BLASST-CTI | 164 | 5.49 | 35.9 | 1234 | 197 |
| GW-45K B=64 vs dense | 15 | 26.49 | 52.4 | 2632 | 421 |
| GW-45K B=256 vs 2B | 15 | 19.56 | 38.6 | 1434 | 229 |

**Gate 2's GW-45K (n=31) and GW-90K (n=26) cannot establish noninferiority at any reasonable margin.** Pre-register them as secondary or stress endpoints. Size the RULER panels for the claimed margins. Control multiplicity across roughly 7 cells × several baselines.

### 4.5 Two-column ledger

| **(A) Proven today (exposed dev)** | **(B) Not yet proven** |
|---|---|
| Wave-JTC beats equal-skip pure pruning (`Exact Mass @ B`) with significant paired CIs on 5 of 7 cells. | Beating `Exact Mass @ 2B` (or uniform mass at matched *measured latency*); currently parity at 95%, a loss at 97% on 4K. |
| Static tail reuse ≥ linear drift (6/6 point, 2/6 CI-significant); first-order drift is a convex lower bound. | That the Jensen tail contributes beyond the exact BOS sink (no Wave-QK + BOS arm); that damping beats ESTRA/PISA-style correction in live accuracy. |
| `dg_gqa_exact_discovery`: 4.19–4.34× isolated, 5.17× live discovery speedup, at 1.43e-5 error. | That the wave cap matters: it never bound in measured real masks; real-mask skew is ≈ 9× mean on the one 128K state. |
| Fused merge 4–8 µs; FA4 `return_lse` ≈ +0.6%; tail summary 0.65% of DiffusionGemma wall. | Any E2E serving speedup: LLaDA W ≥ all-kept; DiffusionGemma W gain n.s. and N/C-driven; per-call slower than dense. |
| Selector CPU path matches the spec; Props 1.2, 2.1, 2.2, 3 are mathematically correct. | Operator speed on real masks at the accuracy operating points (Stage 1 is synthetic, ε fit to mean B); comparison vs split-KV dense decode. |
| N/C ≤ all-kept on RULER4K 95, HumanEval 50, RULER32K. | N/C control at 97% (+32%); a two-sided N/C criterion (DiffusionGemma N/C −25–35% is also a trajectory change). |
| Gate 0: external ports inflate N/C under native stopping (useful empirical finding, modulo port fidelity). | Wins vs faithful RISA / Step-dLLM (`k_min = 1`) / DUET / FlashBlock-on-sparse in the same session, paired. |
| — | Held-out generalization (Gate 2), length-invariant ε, behaviour on AIME/LongBench-v2, r-sensitivity of Wave-JTC itself. |

**Blunt answer:** current results do **not** prove a clean idea beating existing SOTA. They prove a solid, well-engineered improvement over pure top-k pruning, and that its main mechanisms (top-p allocation, sink retention, mean-key compensation, residual reuse) behave in block-diffusion LLMs as prior work would predict. Whether the combination beats the strongest *cost-matched* baselines is open.

---

## Section 5 — Likely reviewer objections and pre-Gate-2 recommendations

### 5.1 The five strongest rejection arguments

1. **"Incremental combination of known parts."** Top-p allocation (Twilight, FlexPrefill), mean-key compensation (RazorAttention, SVG-EAR, Sol-Attn, PISA, ESTRA), cross-step residual reuse (FlashBlock), an attention sink (StreamingLLM) and group-centric loading (NSA), ported to dLLMs. The reverse-KL identity is textbook, and ClusterAttention already attributes the mass error to Jensen. → **Structural/framing.** Partially fixable by reframing (§2.2) and by turning "damping beats correction" into a demonstrated, CI-backed finding.
2. **"Sparsity is not speed; no end-to-end win; weak dense baseline."** Skip-matched rather than latency-matched comparisons. Synthetic-mask operator numbers. LLaDA W slower than all-kept. DiffusionGemma W gain from fewer calls with per-call cost higher. An unsplit Q=32 FA4 dense baseline. → **Fixable in Gate 3**, but the latency-matched accuracy comparison must be designed into Gate 2 now.
3. **"Evidence is post hoc and underpowered."** The method was selected on the same exposed cells it is reported on. ε is tuned per cell on evaluation prompts. GW n=15 has ±20–27 pp CIs. Two synergy deltas are not significant. The spec omits losing rows. Main wins are against pure pruning, with parity against 2B and in-house methods at 95%. → **Fixable in Gate 2** only if the protocol is pre-registered and powered (§4.4).
4. **"The theory does not bound the quantity that matters."** Prop 2 bounds a per-tile proxy, not ô − o. Prop 1's skew bound premise is false on real masks. Prop 3 explains a lower bound, not the static-vs-drift ranking. → **Lightweight refinement before Gate 2.** State the exact two-term output-error decomposition (§3.1), present damping as a bounded shrinkage (≤ 0.607 r_v per unit mass), and demote the rest to lemmas.
5. **"Baselines are unfaithful or cross-session."** RISA-plan ≡ MAGE bit-for-bit; Step-dLLM's floor changed; Gate 0 numbers not re-paired; FlashBlock, the self-declared antecedent, is not a baseline; DUET is missing. → **Fixable before Gate 2** with re-ported or official-code baselines run in the same session as Wave-JTC.

### 5.2 Classification summary

| Objection | Fixable in Gate 2/3 | Fixable before Gate 2 (light) | Structural / framing |
|---|---|---|---|
| 1 Incremental | — | Partly (damping-vs-correction arm) | **Yes** |
| 2 No E2E / skip ≠ speed | **Gate 3** | Latency-matched arm design | — |
| 3 Post hoc / underpowered | **Gate 2** (if pre-registered) | Power and ε pre-registration | — |
| 4 Theory | — | **Yes** | Partly |
| 5 Baseline fidelity | — | **Yes** | — |

### 5.3 Minimal, high-leverage actions before opening Gate 2

Ordered by leverage per cost. Items 1–3 need zero GPU; items 4–5 need a few exposed-dev GPU-hours.

1. **Correct and reframe the spec (CPU only).**
   - Fix D1–D8 and C3–C4; restore the omitted rows.
   - Label Stage 1 as synthetic-mask; correct the dense S/N.
   - Remove "zero-heuristic", "bit-exact", "mathematically resolves", "≤ 2× skew" and "50% FLOPs".
   - Attribute the tail to RazorAttention, FlashBlock and the 2026 mean-compensation family (§2.1). State the delta as approximating the omitted residual from tile metadata without reading omitted V, plus exact sink folding in the merge.
   - Lead the contribution list with the native-adaptive-stopping analysis.
2. **Commit the frozen code, tests, spec and protocol to git (C1)** and record the commit hash in the Gate 2 freeze. Replace `tl.constexpr` geometry arguments with runtime arguments (`do_not_specialize`) or bucket them (C2), then re-run the existing unit tests. Report first-request JIT cost separately from steady-state W. Resolve the exit-134 teardown.
3. **Pre-register Gate 2 properly.**
   - (a) An ε(L, target) rule fitted only on a non-Gate-2 calibration pool, frozen in writing.
   - (b) A primary metric of **accuracy vs measured attention-module time** (Pareto), with skip as secondary.
   - (c) A **two-sided** N/C criterion (e.g., 0.95–1.05× all-kept) and reported T.
   - (d) Primary endpoints and a multiplicity procedure.
   - (e) Sample sizes from §4.4; GW-45K/90K declared secondary or stress tests.
   - (f) All arms in one session on one host, paired.
4. **Run four decisive exposed-dev ablations first** (RULER4K 95/97 and GW-45K B=64 suffice; roughly 2–4 GPU-hours).
   - (a) **Wave-QK + exact BOS, no tail.**
   - (b) **Wave + exact-LSE tail** using the exact omitted log Z already available from discovery.
   - (c) **Wave + corrected tail** (ESTRA variance term or PISA first-order term).
   - (d) **Uniform exact mass at the latency-matched budget** (budget chosen so measured FA4 time equals Wave-JTC's on real masks).

   Decision rule:
   - If (a) ≈ Wave-JTC, simplify the method to top-p + sink before Gate 2. It is cleaner and sidesteps the tail collision.
   - If Wave-JTC > (b) and (c) with CIs excluding 0, "uncorrected Jensen damping beats correction in LLM retrieval" becomes the paper's distinctive algorithmic finding.
   - If (d) ≈ Wave-JTC, the selection claim must be reframed as a latency trade, not a Pareto gain.
5. **Fix the baseline set for Gate 2.** Add FlashBlock (residual reuse over unselected tiles on the same support), a faithful RISA (official code or a port with tiers, grace window and page summaries, validated against the paper's DreamReasoner/LLaDA2.2-mini setting), Step-dLLM with `k_min = 1` (keep `⌊B/4⌋` as a labelled variant), and DUET if code is available. Use the same session, prompts and host.
6. **Systems truth-telling (can run alongside Gate 2; needed before any MLSys claim).** Log per-unit max/mean optional tiles and cap-hit rates in every Gate 2 cell. Benchmark sparse FA4 on *recorded real masks* at the accuracy ε. Compare the wave cap against a split-KV / stream-K consumer (LeanAttention / FlashInfer-style). Use the strongest dense decode baseline (split-KV, CUDA graphs) for every "× vs dense" number.

If items 1–5 are done, Gate 2 becomes a fair, one-shot test of a clearly scoped claim. If item 4 shows the tail is not needed, or is beaten by a corrected tail, the team will have learned that cheaply, without spending the sealed reserves.

---

### Appendix — files and commands used

- Spec and brief: `Global_Supervisor/WAVE_JTC_METHOD_SPEC.md`, `Global_Supervisor/REVIEW_HANDOFF_WAVE_JTC.md`, `Global_Supervisor/RESEARCH_PLAN.md`, `Global_Supervisor/LITERATURE_REVIEW.md`, `Global_Supervisor/DECISION_LOG.md` (D-028–D-031), `results/besa_design_review_20261201/review_opinion.md`.
- Code: `experiments/gate1_6_wave_selector.py`, `experiments/gate1_5b_jdtc_kernels.py`, `experiments/gate1_6_dg_gqa_discovery.py`, `experiments/gate1_6b_freeze.py`. Runners: `results/gate1_6b_wave_jtc_freeze_20261204/cells/attempt001/{freeze_llada.py, wave_jtc_dg.py}`, `results/gate1_6_wave_jdtc_20261203/stage2_calibration/attempt002/wave_llada.py`, `results/gate1_6_wave_jdtc_20261203/stage1_kernels_r4/attempt001/benchmark.py`.
- Data:
  - `results/gate1_6b_wave_jtc_freeze_20261204/final_report/attempt001/{summary.md, wave_jtc_dev_matrix.csv, paired_comparisons.json, receipt.json}`
  - `results/gate1_6_wave_jdtc_20261203/final_report/attempt001/stage1_r4_operator.csv`, `.../attempt002/{stage4_ablations.csv, gate2_decision.json}`
  - `results/gate1_5_tail_diag_20261202/final_report/attempt003/summary.md`
  - `results/gate1_5b_jdtc_val_20261203/final_report/attempt001/summary.md`
  - `results/gate1_bvsa_poc_20261128/final_report/attempt001/{summary.md, microbench_summary.csv}`
  - `results/gate0_baseline_defect_20261123/final_report/attempt004/summary.md`
- CPU checks: `python3 results/wave_jtc_neutral_review_20261204/review2_cpu_checks.py` (log: `review2_cpu_checks.log`). Unit tests: `python3 -m pytest -q tests/test_gate1_6_wave.py tests/test_gate1_5b_jdtc.py tests/test_gate1_6b_freeze.py -m "not cuda and not model"` → 16 passed, 36 skipped.
