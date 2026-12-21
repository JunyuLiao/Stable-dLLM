# Stable-dLLM | Choosing a budget without a benchmark name

**Keep the current allocator. Test the largest tile budget that stays fast whether denoising stops early or runs long.** Use one slowdown allowance per model. The strongest algorithmic alternative is to count how many different parts of the prefix the block’s queries need simultaneously. I would stop work on predicting individual failures from the first step.

**One finding changes the interpretation of Gate 2F.** The standard curve used to choose budgets omits a term in the paper’s own theorem. The measured losses and timing failures stand. The claim that the experiments tested the true capped minimax curve needs correction.

Independent review, 20 December 2026, `multi-models` at `cf6fad7c1`, dirty checkout. CPU analysis of existing exposed development records only. No new generation, GPU timing or held-out evaluation. The [2D](../gate2d_dynamic_sparsity_20261219/final_report/attempt001/final_complete.json), [2E](../gate2e_hmmx_autosparsity_20261219/final_report/attempt001/final_complete.json) and [2F](../gate2f_dynamic_sparsity_closeout_20261220/final_report/attempt001/final_complete.json) completion markers identify the exploratory runs.

## What the evidence changes

### 1. A cutoff was mistaken for the worst error

For a fixed layer budget, imagine one diffuse head hitting its cap while the other heads have nearly finished. The price of the next **legal** tile can be tiny while that capped head still has a large leftover. The [theorem](../../paper/sections/methodology.tex#L140-L165) explicitly includes both.

Write $S_h(j)$ for head $h$'s worst normalized leftover after $j$ ranked tiles, $c_h$ for its cap and $\lambda$ for the largest unselected legal priority. The exact optimum is

$$
L(K)=\max\{\lambda,\ \max_h S_h(c_h)\}.
$$

It is safe to include all heads in the second maximum. For an uncapped head, monotonicity puts its value at the cap below or equal to its first unselected priority. Equivalently, a target $t$ is feasible exactly when each head’s required count $d_h=\min\{j:S_h(j)\le t\}$ fits its cap and $\sum_h d_h\le K$, assuming the total fits. This gives an inverse budget rule if someone can justify a tolerance.

[2D](../../experiments/gate2d_spectrum.py#L160-L180), [2E](../../experiments/gate2e_spectrum.py#L96-L112) and [2F](../../experiments/gate2f_fused.py#L59-L107) normally return just the $(K+1)$-st legal priority for the standard curve. The [2E network knee](../../experiments/gate2e_spectrum.py#L274-L295) inherits this. Fused parity preserved it. The separate mean curve, entropy tests and fixed-budget consumer have different roles.

- **CPU counterexample.** Two heads, one row each, ten optional tiles each, $k=2,\ K=4,\ c=4$. Each optional tile has mass .09 in head A and .001 in B. The rest is mandatory. A wins all four. All three routines give .1000. A still has $.54/\sqrt{.9}=.5692$, the best possible over all five allocations. Adding the cap term matched exhaustive allocation in 105 further small CPU cases.
- **Real incidence.** In [2D Phase 1](../gate2d_dynamic_sparsity_20261219/final_report/attempt001/phase1_report.md#L17-L38), I counted `lamcap@95 < lam@95 − 0.0001` in the first refresh of the first canvas of `fix@95`, using the [logged spectra](../../experiments/gate2d_analysis.py#L445-L455). A constraint cannot lower the optimum. This impossible ordering occurred in **2,072/2,131 layer observations** across 115 requests, including SDAR RULER 929/936, LLaDA RULER 520/520 and DG GraphWalks 66/75. These are dependent observations.

**Implication.** Check the corrected curve against realized residuals, including ties, before citing capped optimality for H-MMX. One diffuse head could dominate it. Correcting the objective provides no evidence of recovered quality. [2F’s standard H-MMX at 97% skip](../gate2f_dynamic_sparsity_closeout_20261220/final_report/attempt001/summary.md#L243-L270) beat fixed 95% in only 3/11 decode estimates even with the probe free, and 0/11 with it charged.

### 2. The “safe skip” label hides two different questions

Here @95 means the nominal 95% skip setting. The [2E oracle](../../experiments/gate2e_analysis.py#L127-L145) assigns zero when **every** sparse tier misses all-kept by more than one score point. On [SDAR RULER 16K](../gate2e_hmmx_autosparsity_20261219/final_report/attempt001/stage1_oracle.csv), two zeros pull the mean to 88.58%. Among the other 24, it is **95.96%**, versus 95.77% on all 26 at 8K. Neither mean is a recommended tier. The 16K score loss is real in this sample. All-kept scored 77.31, @95 scored 67.37 and @85 scored 79.23, with [1.77× the attention work per canvas of @95](../gate2e_hmmx_autosparsity_20261219/final_report/attempt001/stage1_mixed_regime_audit.csv) under the study’s discovery charge.

I paired the 306 model–item records in those ten cells by index and item key, checking exact @95 output parity before using inherited [2D tiers](../gate2e_hmmx_autosparsity_20261219/final_report/attempt001/summary.md#L189-L197). On the four common tiers, **25/306** passed the one-point rule at a sparser tier and failed at a denser one. With [2F’s ≥10-point damage definition](../../experiments/gate2f_analysis.py#L38-L46), moving from @95 to @85 removed 18 of 30 damage flags, left 12 and introduced 5. Only 5 of SDAR’s 16 damaged items were damaged at all four tiers. Changed-set correlations cannot identify a causal fraction due to noise.

**Score the action.** Estimate paired score change from widening, including new losses, and its added milliseconds. A selector can predict damage perfectly and still pay to widen the wrong requests. Also match observation time. [2E’s offline signal audit](../../experiments/gate2e_analysis.py#L407-L428) used a prefill probe on SDAR/LLaDA and the first denoising call on DG. That comparison mixes architecture and query source.

### 3. A denoising disagreement is a weak objective

[2F](../gate2f_dynamic_sparsity_closeout_20261220/final_report/attempt001/summary.md#L69-L106) found a decision difference on 95% of SDAR items, with a large score change on 22%. I compared **each** [shadow](../../experiments/gate2f_sdar.py#L327-L355) directly to all-kept on the 2,651 visited @95 states. @85 corrected 418 disagreements and introduced 69. Net corrections per call at map ages 0, 1, 2, 3 were **14.8%, 12.5%, 13.1%, 11.8%**. There is little case for automatically widening older maps. These are step-weighted local comparisons. A mixed policy would visit different states.

Even perfect key statistics cannot guarantee accuracy. With identical keys, queries and drop mass, setting all values equal gives zero error. Opposite kept and dropped values can attain the [worst-case bound](../../paper/sections/background.tex#L59-L82). Downstream sensitivity adds another unknown. This limits universal guarantees while leaving room for a useful average operating point.

## Four directions, in priority order

Keep [Yuhan’s inherited four-call reuse cadence](../gate2e_hmmx_autosparsity_20261219/final_report/attempt001/summary.md#L20-L22), all-row FP8 key discovery, BOS fold, mandatory canvas, geometric allocator and balanced FA4. Each rule sets the average $k$ optional tiles across $H$ query-head/tile pairs. The allocator still shares $K=Hk$ between sharp and diffuse heads under $c_h=\min(J_h,\max(3,2k))$, with $J_h$ available tiles. DG has two query tiles per head, five GLOBAL layers and 25 dense LOCAL layers. Native dense fallback at the hardware crossover already covers [HumanEval](../gate2s3_humaneval164_20261216/final_report/attempt001/summary.md#L1-L9). No candidate needs an extra model forward at deployment.

### 1. Choose the fullest plan that stays fast for any block duration

A one-call block pays for discovery immediately. Four calls amortize it. Profile each static plan per model, batch and KV geometry at installation, without task labels. Let $F,U,A$ be refresh-step, held-step and once-per-block commit times. For a block of $n$ calls,

$$
T(n)=A+nU+\lceil n/4\rceil(F-U).
$$

For each plan compute its worst ratio to the fastest plan at the same $n$. **Three costs per plan suffice** when $n$ is unbounded. Compare $F+A$, $(F+3U+A)/4$ and $(F+3U)/4$ across plans. Indeed, $T(n)/n$ is affine in $(\lceil n/4\rceil/n,1/n)$. All points lie in the triangle with vertices at 1, 4 and the infinite-call limit. A proposed ratio holds against each competitor everywhere if it holds at those vertices. For a finite native cap, enumerating allowed counts can be tighter.

Choose the largest quota within one model-wide slowdown allowance, with dense ranked fullest. If infeasible, flag it and use the minimum worst ratio. Precompute dispatch before graph replay. Including DG’s dense LOCAL layers and MoE work lets the cost of a GLOBAL tile vary by architecture. The guarantee assumes fixed geometry, component times and identical call counts. Changes in calls, output length or batch composition can reverse a live speedup.

**First screen, already done.** Using component medians from [SDAR](../gate2f_dynamic_sparsity_closeout_20261220/ws3_e2e/attempt002/sdar/suite_sdar.json) and [LLaDA](../gate2f_dynamic_sparsity_closeout_20261220/ws3_e2e/attempt002/llada/suite_llada.json), the minimum worst ratio chose dense in all five 8K configurations, @95 at SDAR 1×32K and @97 in the other five. Selected worst slowdowns over the fastest of these three plans follow.

| H100 batch × nominal context | Dense | @95 | @97 |
|---|---:|---:|---:|
| SDAR 1×8K | 3.6% | 10.9% | 9.6% |
| SDAR 1×32K | 11.1% | 9.5% | 10.7% |
| SDAR 8×32K | 66.3% | 6.2% | 0.0% |
| LLaDA 4×128K | 47.2% | 6.8% | 0.0% |

Pure speed selection risks quality. On SDAR 32K, @97 lost 5.77 score points to @95 on 26 development items. For batch-invariant output, require one quota across supported batches and check numerical parity. [2F’s request estimates](../../experiments/gate2e_e2e.py#L157-L177) combine timed steps with observed call counts and exclude prefill. The timing suite [pinned LLaDA expert routing](../../experiments/gate3_e2e_suite.py#L281-L305) and lacks DG and 16K full-step measurements.

**Fast falsifier, 1–2 hours.** Add 16K and time @85/90 and absolute quotas alongside the existing plans. Find the allowances that select at least @85’s tile count on SDAR 16K and preserve @95’s 32K speed within timing uncertainty across batches. Reject the rule if the intersection is empty or unstable. This is a feasibility screen on exposed items. Never fit a separate allowance per length.

### 2. Count distinct demands across the block

Thirty-two rows asking for the same tile and thirty-two asking for different tiles can have identical individual entropies. Their shared lists need radically different capacities. Sum the scores already used for ranking, $D_h=\sum_j\max_i p_{hij}$, where $p_{hij}$ is row $i$’s mass on optional tile $j$ in head $h$. For equal prefix mass $a$, identical rows give $a$ even when flat, and disjoint rows give $32a$ for a 32-row block.

There is an exact interpretation. $D_h$ is the smallest multiplier $D$ for which one distribution $q$ over tiles satisfies $p_{hij}\le Dq_j$ for every row and tile. Sum the column maxima for the lower bound and normalize them for equality when positive. For unit-mass rows this is related to [maximal leakage](https://arxiv.org/abs/1807.07878). The proposed budget law is a hypothesis.

Set $k=\lceil b\,\mathrm{mean}_h D_h\rceil$, clipped to feasible counts, with one model-level count $b$ per unit of demand. Reduce on device at each layer refresh before allocation. Use fixed launch sizes, preallocated lists and device counts. Charge the maximum selector workspace and padding. DG’s flat shared background contributes little extra, but its 128-row groups can inflate maxima. Shared diffuse aggregation can need many tiles even at $D_h=1$.

**Fast falsifier, 1–2 hours.** On a small exposed first-refresh capture, rank items by mean $D_h$ over layers and heads within model and length. Spend a fixed number of @85 upgrades from @95 on the top items. Permute optional tile identities independently within each row, preserving entropy and coverage counts, and repeat. Stop if the real ranking cannot beat the permuted and random rankings on paired score gain. Aggregate entropy logs alone cannot run this test.

### 3. Price the whole output perturbation

Let $p$ and $q$ be the dense and renormalized kept tile weights for a row, including mandatory mass. Conditional on the weights, assume centered, mutually uncorrelated tile outputs with expected squared norm one. Then the expected squared output error is exactly

$$
\|p-q\|_2^2=\sum_{\rm dropped}p_j^2+
\left(\frac{R}{1-R}\right)^2\sum_{\rm kept}p_j^2,
$$

where $R$ is dropped mass. With uniform weights over $J$ tiles and $m$ kept, this is $1/m-1/J$. A diffuse DG head can tolerate a large missing fraction in this model. A sharp retained sink can make renormalization expensive. At each refresh choose the cheapest of a fixed menu of balanced layer plans meeting one model-level tolerance on the worst row’s mean squared error across heads, defaulting to the widest plan. Use device counts in fixed buffers and fuse second moments into selection, with no V reads. Multiple capped solves could erase the gain.

**Fast falsifier, 1–2 hours.** On a small exposed Q/K/V replay, compare predicted and actual reductions in projected output error when widening, conditional on omitted mass. Stop if it adds no information on DG or SDAR aggregation. Real tile outputs can align or cancel across heads. [Gate 1.18](../gate1_18_rce_balanced_20261211/final_report/attempt001/summary.md#L102-L119) already warns against per-tile bounds. Its [raw snapshots were purged](../gate1_18_rce_balanced_20261211/final_report/attempt001/purge_receipt.json), so plan a fresh diagnostic capture. Passing only justifies testing native outcomes.

### 4. Calibrate one policy against observed harm

If one model-level calibration is acceptable, freeze a finite set of complete policies, including fixed counts, fixed fractions and direction 1’s allowance settings. On an independent, representative mixture, choose the fastest whose simultaneous upper confidence bound on the probability of a ≥10-point loss against dense meets one agreed risk limit. Use paired independent requests and one-sided binomial bounds corrected for policy count, following [Learn then Test](https://arxiv.org/abs/2110.01052). Cluster repeated seeds by item. Keep mean score as a separate check. No deployment overhead or shared attention scale is required.

**Fast falsifier, under an hour.** Check sample feasibility before collecting anything. Even zero events in 26 independent items gives a one-sided 95% upper bound of 10.9% for one policy. If the target is tighter than the best attainable bound, stop. This covers a specified mixture only. The exposed studies cannot certify an unseen mixture.

## Publication decision

**Fund direction 1 first and give direction 2 one small screen.** The first has a precise diffusion-specific cost result. The second tests information lost by row-wise concentration. [Step-dLLM](https://arxiv.org/abs/2611.01320) already combines periodic refresh with allocation inside a global budget. The potential contribution is choosing the total under native stopping. Novelty and a three-model win remain unverified. Directions 3 and 4 are a diagnostic and a deployment option.

Freeze one rule per model before fresh evaluation. Compare with native dense (DG FULL fix51994 plus matched PIECEWISE), all-kept FA4, dense crossover plus @95, one absolute count and the fixed-tier frontier. Require paired official scores with predeclared noninferiority margins per model, including moderate contexts, and clean synchronized request time with all overhead paid. Report physical GLOBAL/LOCAL work, calls, blocks, calls per block, output length, decode time and time per call separately. Check actual graph captures and compiles are zero. Keep DG comparisons within a matched runtime across repeated seeds.

If the rule cannot beat that simple crossover control, keep a transparent model-wide budget and invest in cheaper refresh. The [2D canary](../gate2d_dynamic_sparsity_20261219/final_report/attempt001/summary.md#L15-L21) already showed that skipping refreshes can sacrifice quality. Reducing the cost of obtaining fresh information is the safer next question.
