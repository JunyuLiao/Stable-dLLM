# Gate 1.18 Design Review — Reviewer 2 (independent, read-only)

**Scope.** Critical review of the proposed Gate 1.18 co-design (Pillar 1: an output-error top-p selector; Pillar 2: a work-balanced
split-KV consumer). I checked it against the code and the primary public artifacts of Gates 1.16 and 1.17 in
`/home/exouser/ljy/dlm` (branch `multi-models`, HEAD `daaeabc0d`).

**Rules followed.** Strictly read-only: no repository file was modified, no GPU was used, and nothing under any `private/`
directory or any Gate 2 reserve was read. The only exception is this file. All analysis ran on the base CPU interpreter over
public `records.jsonl`, `audit.jsonl`, `score.json`, `stage2_matrix.csv`, latency CSV/JSON and E2E JSON files. The ad-hoc
scripts lived in a session scratchpad and are not part of the repo. I did not read any other `reviewer*.md`.

**Data gap.** The Gate 1.16 Stage 0 capture directory now holds only receipts; the snapshots were purged. So I could not compute
value-norm statistics myself, and every value-space claim below is a prediction for Stage 0 to test.

---

## 0. Executive summary

**Verdict: revise before spending GPU hours.** The objective is right: error-controlled adaptive sparsity plus a balanced consumer.
Both pillars are worth building. But the forensic diagnosis behind them is substantially wrong, both in its statistics and in its
mathematics. Two of the three proposed selectors will predictably reproduce the dead-head failure that Gate 1.17 already fixed.
The latency verdicts that motivate Pillar 2 are partly measurement artifacts.

Highest-conviction findings (each is verified in §1 and §2):

1. **The long-context accuracy decisions come from 1–4 items that jump between discrete output attractors. They are not graded
   algorithmic signals.**
   - On SDAR RULER 32K, 16 of 26 items score identically in all six arms I compared.
   - The "significant" −3.40 pp of `cond:damp:0.50` versus Primal@95 is four items.
   - `cwe/001` scored 0 under `damp` with output SHA `470bd9…`. That byte-identical output is produced by six different arms
     (`damp` at 0.45/0.50/0.55/0.65 and `rel` at 0.55/0.65).
   - Gate 1.16's LLaDA 32K "collapse" (−3.46 pp) is one item: `qa_2/003` went from 100 to 0.
   - On SDAR 32K every sparse arm beats all-kept (60.96), because of two items that all sparse arms fix.
   - DG GW-45K accuracy ranges from 27.6 to 48.5 % across six configurations with 4–5/15 runaways each. It carries no ranking
     information.
2. **Root cause #2 ("missing 1/(1−R)") is mathematically incorrect.** The exact identity against the computed sparse output is
   ô − o = R·(ô − v̄_D). The error is linear in R. The 1/(1−R) factor is an artifact of using o − v̄_D as the reference, and
   ‖o − v̄_D‖ already contains a factor (1−R). The frozen spec's bound 2V_max·R/(1−R) is loose by exactly 1/(1−R). The real
   missing ingredient is value contrast and coherence, not renormalization.
3. **`postbos_renorm` and `val_err` are scale-invariant per head, so both reintroduce dead-head bloat.**
   - For a pure-sink head (p_M → 0, and for `val_err` also ‖v_0‖ → 0), both scores at k = 0 equal 1/(1−R_0) > λ.
   - The head therefore keeps tiles until it covers most of its negligible optional mass. That is exactly the `rel_topp` failure
     (128 cap tiles on 99.5 % sink units).
   - The `+0.01` in `rel_damp` was a crude absolute-error floor, and it did a real job. It needs a principled replacement, not
     removal.
   - The existing dead-head microcheck cannot catch this regression: `deadhead_problem` lumps BOS and mandatory mass into one
     column.
4. **`val_err` is not translation-invariant in value space.** The true error is invariant to v_j → v_j + c for every j; raw
   ‖v_t‖ is not. It is also close to VATP-style attention×‖v‖ scoring (EMNLP 2024), which is a novelty risk.
5. **Most of the Gate 1.17 latency verdicts are consumer-balance or measurement effects, not selector effects.**
   - LLaDA 8×32K: cond's attention is faster (refresh −365 µs, held +58 µs in the E2E harness; module-level amortized
     1998 µs vs 2177 µs). The +136 µs E2E step deficit comes from a ~+300 µs shift in the non-attention residual
     (step − attention), which should be arm-invariant. That residual varies by up to 6 % across arms on LLaDA.
   - SDAR's held deficit (+601 µs at 8×32K) is real.
   - DG 128K "4.51×": cond keeps more tiles than Primal (126 vs 102 per unit) and wins only because c128 caps 84 % of units,
     which forces balance. Primal's cap of 204 creates skew.
6. **The C2 frontier uses per-step latency, but N/C differs between arms by as much as the step latencies being
   adjudicated.** On LLaDA 32K, cond:damp:0.50 takes N = 8.39 calls per request versus Primal's 7.35 (+14 %), against a 1–3 %
   step-latency difference. The 64K/128K frontier rows pair 32K/45K accuracy with planted-stress latency; they are not joint
   points.
7. **The short cells (4K, HumanEval) have no latency upside at all: every sparse arm is slower than all-kept.**
   - SDAR HumanEval prompts have a median of 149 tokens.
   - Clean S/N, all-kept vs cond: SDAR 4K 0.0899 vs 0.0949; SDAR HE 0.0887 vs 0.0931; LLaDA 4K 0.2338 vs 0.2443.
   - "Lossless on HumanEval" therefore cannot motivate top-p; a cost-model dense fallback solves it. The motivation must come
     from heterogeneity at the same long length.
8. **There is a consistent, real signal: every sparse method damages aggregation tasks (CWE/FWE) at ≥ 90 % skip, at both 4K and
   32K.** Mass-based top-p adapts only 2–4× in kept fraction across 32K tasks, which is not enough. This is the failure the new
   selector must fix. A coherent-value (L1, non-cancelling) error proxy is the mechanistically right tool.

What I recommend instead (§3, §4):

- **Selector: RCE, a residual-normalized value-contrast error budget.** For unit (layer l, head h, block) and row i, bound
  ‖W_O^h Σ_{j∉K} p_ij(ô_i − v_j)‖ by ω_h[Σ_{t∉K} w_{i,t} + δ_i R_{i,K}], and stop when it is ≤ λ·σ_{l,i}/√H_l.
  - w_{i,t} = Σ_{j∈t} p_ij‖v_j − a_h‖ comes out of the discovery kernel with one extra accumulator.
  - σ is the residual-stream norm, or the attention-output norm for sandwich-norm models.
  - It has one constant (λ), physical units, dead-head shutoff and sunk-needle protection from one rule, and exact
    translation invariance.
- **Consumer: GQA-union packing first, balance second.** Select and consume at the KV-group level (4 heads × 32 rows = 128
  rows = FA4 `tile_m`). Each K/V tile is then loaded once per group instead of up to four times. Schedule fixed-size chunks
  (stream-K or a fixed C) on a persistent grid with a deterministic merge order. Do not size chunks from the global W_tot,
  because that makes numerics depend on batch composition.
- **Experiments:** fresh synthetic RULER items (the generator is unlimited; Gate 2 reserves stay sealed); task-clustered paired
  statistics; per-request latency; arm-invariant non-attention checks; a symmetric consumer comparison (Primal on the new
  consumer too); and a fixed-canvas KL / accept-set agreement metric as the Stage 0 gate.

---

## 1. Claim-by-claim verification

| # | Claim in the request | Verdict | Evidence (public files) |
|---|---|---|---|
| V1 | LLaDA HE: cond:damp mean item skip 0.399 vs dual:geo 0.441 | **Verified** (pooled 0.497 vs 0.540; Primal@50 0.430 mean) | `counts.{eligible,kept}_tiles` in the three `llada_humaneval` `records.jsonl` |
| V2 | LLaDA HE: cond:damp Rmax 0.464 vs dual:geo 0.344 | **Provenance error.** These are Gate 1.16 Stage 0 snapshot values for `rel_topp` c128 λ = 0.50 and `geo_thr` sq4 λ = 0.35, first call only (c5/c9+ = NaN). They are not the live cond:damp or dual:geo:0.37 arms. Rmax is a max-over-events extreme statistic. | `stage0_forensic/attempt001/threshold_sweep.csv` |
| V3 | LLaDA HE −2.44 pp (damp 78.66 vs dual:geo 81.10) shows a denominator bug | **Not distinguishable from noise.** Discordant pairs 10 vs 14, exact McNemar p ≈ 0.54. Every sparse arm loses to the archived all-kept, including Primal at 28 % skip (12 vs 5, −4.27 pp). | per-item `passed` across arms (table A1) |
| V4 | SDAR 32K `cwe/001`: rel:0.45 = 60, damp:0.45 = 0 "at +0.8 % skip" | **Numbers verified, causal reading not.** It is one item, and 0 is a shared attractor (SHA `470bd9` in six arms). +0.8 % skip means about 14 % fewer kept tiles (8.9 % → 7.8 % kept): a dose-response effect. | `sdar_ruler32k/*/records.jsonl` |
| V5 | SDAR 32K cond:damp:0.50 is significantly worse than Primal (−3.40 [−6.60, −0.19]) | **Arithmetic verified, inference fragile.** Four items differ: cwe/000 +10, cwe/001 −40, fwe/003 −33.3, mq/009 −25. The CI ignores the 13-task × 2-item clustering. Versus in-session all-kept the diff is −1.22 [−8.91, +7.05]. | table A2 |
| V6 | LLaDA 8×32K held 1,080 vs 1,037 µs, max layer 75.8 vs 52.9 µs, "≈ +376 µs imbalance tax" | **First two verified; the +376 µs is not an attention effect.** Module-level held differs by +43 µs; amortized attention favors cond (1998 vs 2177 µs). The in-step "held − non-attention 1.80 vs 1.43 ms" comes from a +310 µs shift in the non-attention residual. | `stage3_frontier/.../latency_llada.csv`, `e2e_llada.json` (table A3) |
| V7 | SDAR 8×32K held 3,658 vs 3,059 µs; SDAR 1×32K held 963 vs 754 µs | **Verified, and real** (SDAR's non-attention residual is arm-invariant within ±4 µs) | `latency_sdar.csv`, `e2e_sdar.json` |
| V8 | DG: cond:damp:0.80 beats Primal in accuracy and speed (GW 46.03 vs 43.02; 2.33× vs 2.23× at 45K; 4.51× vs 3.50× at 128K) | **Accuracy: noise** (n = 15, 4/15 runaways; λ_dg chosen as argmax of 2 points on the same 15 items). **45K latency:** one request's maps; cond keeps 65.7 tiles per unit vs Primal 64.0 (same work). **128K:** planted stress; cond keeps more tiles (126.3 vs 102.0) and wins only through c128-forced balance (84 % at cap, min 96) against Primal's skew (min 59, max 204). | `latency_dg.json` `states`; Gate 1.16/1.17 `stage2_matrix.csv` |
| V9 | "3.1× budget reallocation across DG's 5 GLOBAL layers" | **Verified** (layer keep fraction 0.1443/0.0465 = 3.1), from one request snapshot | `latency_dg.json` |
| V10 | LLaDA 4×128K 1.404× E2E record | **Not a joint point.** Planted-stress maps with cap-hit 0.25, paired with 32K accuracy. Per request, cond's +14 % N on LLaDA 32K would erase a 6.7 % step gain. | `e2e_llada.json` `map_stats`; `stage2_matrix.csv` N |
| V11 | "only ~1.5 % of top-p heads reach 128 tiles" | **True for LLaDA 8×32K** (cap-hit 1.76 %). SDAR CWE/FWE items hit c128 on 6–15 % of units, up to 32 % in layer 17. | `records.jsonl` `policy.cap_hit_unit_rate`, `layer_profile` |
| V12 | FA4 `tile_mn=(128,64)` pads R = 32 rows 4× | **Verified** (`FoldedSparse.__call__`). Per-head lists also forbid `pack_gqa`; the repo already notes this in `experiments/gate1_7_sparse_fold.py`. | `experiments/gate1_8_kernels.py` |

### Supporting tables

**A1 — LLaDA HumanEval paired discordance (n = 164, pass@1).** Columns: a better than b / a worse than b / byte-identical outputs.

| a vs b | a > b | a < b | identical |
|---|---|---|---|
| cond:damp:0.50 vs dual:geo:0.37 | 10 | 14 | 62 |
| all-kept (archived 2026-11-02) vs cond:damp | 15 | 6 | 49 |
| all-kept vs Primal@0.50 | 12 | 8 | 42 |
| all-kept vs Primal@0.35 (28 % skip) | 12 | 5 | 60 |
| all-kept vs dense_native (two dense controls) | 1 | 4 | 87 |

Two dense controls produce byte-identical outputs on only 87/164 items: the trajectories are chaotic. All sparse arms sit
2.4–5.5 pp below an all-kept control from a different code vintage (`results/multi_model_value_report_20261102/...`). That is
not a matched control under `AGENTS.md`.

**A2 — SDAR RULER 32K, the 10 of 26 items where any of the six arms differ** (score:SHA prefix; the other 16 are identical in all six).

| item | all-kept | Primal@95 | Primal@90 | rel 0.45 | damp 0.45 | damp 0.50 |
|---|---|---|---|---|---|---|
| cwe/000 | 50 | 0 | 10 | 10 | 10 | 10 |
| cwe/001 | 60 | 40 | 50 | 60 | 0 (`470b`) | 0 (`470b`) |
| fwe/003 | 100 | 100 | 100 | 100 | 100 | 66.7 |
| fwe/004 | 100 | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 |
| niah_multikey_2/008 | **0** | 100 | 100 | 100 | 100 | 100 |
| niah_single_1/003 | **0** | 100 | 100 | 100 | 100 | 100 |
| niah_multiquery/000 | 75 | 75 | 50 | 75 | 75 | 75 |
| niah_multiquery/009 | 100 | 100 | 75 | 75 | 75 | 75 |
| niah_multivalue/003 | 100 | 100 | 100 | 75 | 100 | 100 |
| vt/009 | 100 | 60 | 80 | 60 | 80 | 60 |

**A3 — The "non-attention residual" (E2E step minus attention-only, both measured in `e2e_*.json`, µs).** This should be arm-invariant.

| config | arm | attn held | attn refresh | step held | non-attn (held) | non-attn (refresh) |
|---|---|---|---|---|---|---|
| LLaDA 8×32K | cond:damp:0.50 (S=4) | 1059.7 | 3628.3 | 13035.6 | **11976.0** | **11842.3** |
| LLaDA 8×32K | Primal@95 (S=2) | 1001.2 | 3993.1 | 12667.2 | **11666.1** | **11542.4** |
| LLaDA 8×64K | cond:damp:0.50 | 2195.0 | 6087.3 | 13896.9 | 11701.9 | 11632.6 |
| LLaDA 8×64K | Primal@95 | 1952.8 | 6673.1 | 13242.9 | 11290.1 | 11176.3 |
| LLaDA 1×128K | (range over 8 arms) | | | | 6878 – 7310 | 6761 – 7171 |
| SDAR 8×32K | cond:damp:0.50 | 3654.5 | 10889.8 | 14569.6 | 10915.1 | 10690.3 |
| SDAR 8×32K | Primal@95 | 3053.5 | 11828.1 | 13972.8 | 10919.3 | 10485.8 |

On LLaDA the ±300–430 µs swing in a component that should not depend on the arm is larger than every cond-vs-Primal gap the
C2 criterion adjudicated. The per-config `ratio_ci` intervals are tight because they capture only replay jitter, not between-arm
systematic drift.

---

## 2. The four diagnosed root causes, and what was missed

### 2.1 Root cause #1 — denominator R_{i,0} = 1 − p_bos − p_M

- **Partly agree on direction.** Normalizing by optional mass alone over-serves local heads (large p_M, small optional mass).
- **The evidence offered does not show it.** V2 is a provenance error and V3 is noise.
- **The proposed fix, 1 − p_bos, has a failure mode Gate 1.17 already paid for.** For a pure-sink head with p_M ≈ 0,
  1 − p_bos = R_0, so `postbos_renorm` reduces to R_k/((1−R_k)R_0). That is `rel_topp` with an extra 1/(1−R) factor, and
  it bloats dead heads (§3.2).

### 2.2 Root cause #2 — "missing 1/(1−R)": incorrect

Let K be the kept set (BOS and mandatory always kept), D its complement, R_i = Σ_{j∈D} p_ij, ô_i = Σ_{j∈K} p_ij v_j / (1−R_i),
and v̄_{D,i} = Σ_{j∈D} p_ij v_j / R_i. Then:

  o_i = (1−R_i)·ô_i + R_i·v̄_{D,i}
  ⇒ **ô_i − o_i = R_i·(ô_i − v̄_{D,i}) = Σ_{j∈D} p_ij·(ô_i − v_j)**   … (★)

The identity `R/(1−R)·(o − v̄_D)` is also exact, because o − v̄_D = (1−R)(ô − v̄_D). But bounding ‖o − v̄_D‖ ≤ 2V_max, as
`R1_GEO_FAST_LSE_METHOD_SPEC.md` §1.2 does, is loose by exactly (1−R). The tight worst case is

  ‖ô − o‖ ≤ R·diam(V)

which is **linear**. Consequences:

- The "82 % renormalization distortion" for R = 0.45 is 0.45·‖ô − v̄_D‖, a 45 % contrast term, not 82 %.
- Adding (1 − R_{i,k}) to the denominator (as in `postbos_renorm` and `val_err`) is an unjustified extra superlinear penalty.
  It may still help empirically, because it makes diffuse heads keep more, but it must not be presented as "exact".
- (★) shows what truly matters: the **dropped mass times the contrast between the dropped values and the computed output**.
  The contrast is translation-invariant and can cancel.

### 2.3 Root cause #3 — "+0.01 broke SDAR CWE": unsupported causally; and +0.01 had a real job

- **One item, one attractor.** The SDAR 32K evidence is one item whose output SHA is identical across six arms (A2). At equal or
  higher sparsity, Primal@95 keeps 40 on `cwe/001` while damp at 0.45–0.50 gets 0. This is equally consistent with "this item
  needs about 9 % kept tiles on the right heads" (dose-response) as with any damping effect.
- **The role of +0.01.** It shut off heads whose absolute optional output is negligible: an absolute-error floor in mass units.
  That job is correct, and Gate 1.17's 128K dead-head microcheck proves it was needed. The principled replacement is an
  external absolute scale (§3.3), not "no floor".

### 2.4 Root cause #4 — ranking–stopping mismatch and a forced shared λ

- **Agree that aligned ranking is cleaner.** Rank by the same per-row normalized quantity used to stop.
- **The impact is probably small** next to the issues above.
- **On the shared λ:** the deeper issue is that a mass-ratio λ has no portable meaning, because mass is not output error. A
  per-model λ_m is a patch. The fix is a λ expressed in model-native units (§3.3), which makes cross-model universality a
  testable hypothesis rather than an aspiration.

### 2.5 Deeper causes the diagnosis missed

1. **Statistical resolution.** Every long-context cell where sparsity actually saves latency is a tiny cohort:
   - LLaDA 32K: 26 items, 9 of which differ across the eight arms compared.
   - SDAR 32K: 26 items.
   - DG GW-45K: 15 items with 4–5 runaways.
   
   Outputs fall into a handful of discrete attractors, so pass/fail is decided by which side of a bifurcation one or two items
   land on. Paired bootstrap CIs that treat items as i.i.d. and ignore the 2-items-per-task clustering are anti-conservative here.
   RULER is a generator: fresh exposed items with new seeds are unlimited, so this is fixable without touching Gate 2 reserves.
2. **Aggregation tasks are systematically under-served by any mass rule at ≥ 90 % skip.**
   - SDAR 4K, all-kept vs cond: 90/130 byte-identical, 3 better, 10 worse. Per-task sums of item-score differences: CWE −110
     (−11 pp task mean), FWE −33, qa_2 −100 (one item), multikey_3 −100 (one item).
   - SDAR 32K: CWE falls from 55 (all-kept) to 5–35 in every sparse arm.
   - At 32K, cond adapts kept fraction only 1.5 % → 6 % across tasks on LLaDA and 4.6 % → 10 % on SDAR. Per-task mean skip:
     LLaDA damp:0.50 CWE 0.942 vs `niah_single_*` 0.974–0.985; SDAR damp:0.45 FWE 0.899, CWE 0.924, VT 0.954.
   - **Mechanistic hypothesis for Stage 0:** in CWE/FWE the dropped tokens' values are coherent in the task-relevant direction
     (many occurrences of the same word), so the error Σ_D p_j(ô − v_j) does not cancel. A mass criterion implicitly treats
     diffuse mass as cancelling. A non-cancelling (L1, triangle-bound) value-contrast proxy is conservative exactly where CWE
     needs it.
3. **The latency adjudication measured the consumer and the harness, not the selector** (V6–V8, A3).
4. **Per-step versus per-request latency.** C2 (Gate 1.17 handoff, line 107) uses E2E step latency. Calls per request differ
   by up to 14 % between arms (LLaDA 32K N: cond:damp:0.50 8.39, Primal@95 7.35, all-kept 8.00). Per-request latency is the
   quantity `AGENTS.md` asks for (N, N/C, S/N, S, W).
5. **The LLaDA HumanEval deficit looks pipeline- or control-related, not selection-related.** Primal at 28 % skip loses as much
   as top-p at 50 %, and the reference is archived. The missing control is an in-session all-kept run, plus a "λ → 0, keep
   every optional tile" run through the *same* discovery → selector → FoldedSparse + BOS-fold path.

---

## 3. The selector: critique of the three candidates and a cleaner rule

### 3.1 What the exact identity (★) implies

For a single head, row i, and a selection decision made before ô is known:

- **Translation invariance.** Replacing v_j by v_j + c for all j (BOS, M and optional) leaves (★) unchanged, because ô shifts
  by c (its weights sum to 1). Any principled proxy must be invariant too. Raw-norm proxies are not. This matters especially
  with V-projection biases or strong common-mode value components; check each model.
- **Absolute versus relative.** What propagates is W_O^h(ô − o), added to the residual stream and seen by the next layer through
  RMSNorm. Per-head relative criteria (divide by ‖o_i‖, R_0, 1 − p_bos or Z^(V)) are blind to how much the head contributes, so
  they must either bloat dead heads or add ad hoc floors.
- **Cancellation.** If the dropped values are incoherent (roughly zero-mean around ô), E‖e‖² ≈ Σ_{j∈D} p_ij²‖v_j − ô‖², the L2
  moment, which is far below (Σ_{j∈D} p_ij‖v_j − ô‖)², the L1 triangle bound. For a diffuse head with isotropic values the
  relative error then scales like √(Σ_D p²/Σ p²), close to √R, not R.
  - *Conjecture:* this is a plausible reason the χ²/√R_0 normalization of R1-Geo worked as well as it did. It implicitly
    discounts diffuse mass the way cancellation would.
  - Coherent aggregation (CWE) breaks the cancellation assumption, which fits the observed failure pattern.
  - Stage 0 can measure the coherence ratio κ_i = ‖Σ_D p_ij(ô_i − v_j)‖ / Σ_D p_ij‖ô_i − v_j‖ per task.

### 3.2 Ruthless critique of the three candidates

**`val_err` (proposed primary).**

1. *Not translation-invariant* (§3.1). It uses ‖v_t‖, ‖v_0‖ and Z^(V) = Σ p‖v‖.
2. *Scale-invariant per head, so it is guaranteed to bloat dead heads in the regime the proposal itself assumes* (‖v_0‖ ≈ 0).
   With ν_0 = 0 and p_M = 0, Z_i^(V) = R_{i,0}^(V), so S_V(u, 0) = 1/(1 − R_{i,0}) ≥ 1 > λ. The head must keep tiles until
   R_{i,k}^(V) ≤ λ(1 − R_{i,k})R_{i,0}^(V): it covers about (1−λ) of a negligible output. This is `rel_topp`'s 128K dead-head
   failure.
3. *Mixed units.* A value-weighted numerator sits over an unweighted (1 − R_{i,k}), and that factor is the unjustified
   superlinear term from §2.2.
4. *Per-tile RMS of ‖v_j‖ is neither an upper bound nor attention-aware.* A tile where 63 tokens have small values and one
   attended token has a large one (a needle, or a secondary sink with tiny value and large mass) is mis-scored in both
   directions.
5. *It largely collapses to `postbos_renorm`.* Numerator and denominator are both non-cancelling sums, so where ν is roughly
   uniform across tiles S_V ≈ R/((1−R)(1−p_bos)). It differs only through ν_0 and tile-to-tile ν variation. **Check whether any
   model normalizes V** (some Gemma-family variants apply an RMSNorm to values; verify in DG's vLLM model file). If DG does,
   ν is constant and `val_err` ≡ `postbos_renorm` there, and the "v_0 ≈ 0 sink" premise fails as well.
6. *Novelty.* Attention × ‖v‖ is VATP's indicator (Guo et al., EMNLP 2024). VATP also reports small sink value norms, which
   supports the premise but weakens the novelty claim.

**`postbos_renorm` (value-free control).** It fixes local-mass heads relative to `rel_topp`. For pure-sink heads (p_M → 0) it
reduces to 1/(1−R_0) at k = 0 and bloats dead heads, the same as `val_err`. It is a useful control, but it should be expected to
fail the dead-head check.

**`val_layer_err` (layer-residual control).** This is the right direction, and I would make it the primary candidate. As written
it still uses raw norms instead of contrast, and it normalizes by the layer's mean value-weighted signal Z̄ rather than the
quantity the next layer actually sees. §3.3 fixes both.

**Test-design bug to fix first.** `experiments/gate1_17_kernels.py::deadhead_problem` puts "the exact mandatory + BOS-0 sink mass
M_i" in a single column. It therefore cannot distinguish p_bos from p_M, and it will pass `postbos_renorm` and `val_err` on
synthetic data even though they fail on real pure-sink heads. Split the column into BOS (with an explicit ν_0) and M, and add
unit types for pure-sink, sink+local, and sunk-needle (p_bos 0.9, needle p 0.05–0.08).

### 3.3 Proposed rule: RCE (Residual-normalized Contrast Error)

Notation: unit u = (layer l, query head h, query block); rows i; kept set K ⊇ BOS ∪ M; H_l query heads; anchor a_h = any fixed
per-KV-head reference vector (the running mean of committed values is near-optimal).

**Target (exact, in model-native units):**

  ‖W_O^h Σ_{j∉K} p_ij(ô_i − v_j)‖ ≤ λ · σ_{l,i} / √H_l

- σ_{l,i} = ‖x_{l,i}‖ is the residual-stream norm at the layer's input. RMSNorm computes it anyway, so expose it.
- For a sandwich-norm model, where the attention output passes through a post-attention RMSNorm before the residual add, use
  σ_{l,i} = ‖attn_out_{l,i}‖ from the previous call. Verify DG's block structure in its vLLM model file; Gemma-family models
  have historically used post-attention norms.
- √H_l assumes head errors add roughly in quadrature. Using H_l instead gives a worst-case additive budget; ablate the two.

**Computable monotone bound** (triangle inequality via the anchor; exact data from discovery):

  ‖·‖ ≤ ω_h · [ Σ_{t∉K} w_{i,t} + δ_i · Σ_{t∉K} p_{i,t} ]

- w_{i,t} = Σ_{j∈t} p_ij · n_j with n_j = ‖v_j − a_h‖: a per-token scalar written at KV commit.
- δ_i = ‖ô_i − a_h‖. In held calls the previous call's exact sparse output is a natural proxy; at refresh, a tile-mean sketch
  ô_i ≈ (p_bos v_0 + Σ_t p_{i,t} μ_t)/(…) costs a [R×T]·[T×D] GEMM, about 1/64 of the discovery FLOPs.
- ω_h = ‖W_O^h‖_2 (static) gives a bound; ‖W_O^h‖_F/√D gives a typical-gain variant. Ablate.

**Selection.** Define c_{i,t} = ω_h(w_{i,t} + δ_i p_{i,t})·√H_l/σ_{l,i}. Rank tiles by max_i c_{i,t} (aligned ranking), and set

  k_u = min{k : max_i Σ_{r≥k} c_{i,π(r)} ≤ λ}.

The per-row sequence is non-increasing in k, so the first crossing is a contiguous prefix with no `cummin`. This drops straight
into the existing `_cond_tail` structure: replace `p` by `c` and `1 − md` by 1.

**How the hard cases are handled by one rule, with no constants:**

| Head type | What happens |
|---|---|
| Dead head (p_bos ≈ 1) | c ∝ tiny p, so k = 0. No +0.01 needed. |
| Sunk-needle head (Gate 1.16's LLaDA 32K failure) | Protected exactly when the needle's projected contribution ω_h·p_needle·‖v_needle − ô‖ exceeds λσ/√H: a physical criterion instead of a mass cutoff. |
| Local head | Large p_M makes ô ≈ local values and the optional mass small, so few tiles. |
| Coherent aggregation head (CWE) | The non-cancelling L1 bound is conservative and keeps more, the direction the data says is missing. |

**Kernel cost.** One extra per-token scalar read in discovery (+2 B/token: about 1.6 % of FP8-K bytes at D = 128, 0.4 % at
D = 512) and one extra accumulator. A neat way to get it is to replace the per-tile row-sum reduction with a small MMA
P·[1 | n | n²] using an 8-column B operand. The ones column yields the existing tile mass, the n column yields w_{i,t}, and an
optional n² column yields the L2 moment for the cancellation-aware variant.

**Optional refinement (choose with Stage 0 data, not a priori).** Report both the worst-case (L1) and random-phase (L2) error
estimates per unit. If κ (§3.1) separates tasks cleanly, a bound of the form √(L2² + κ̂²·L1²) is justified. If not, keep L1.

**The universality claim becomes falsifiable.** If σ-normalized error is the right currency, one λ should yield approximately
the same downstream masked-row logit KL across cells and models while the kept fraction varies widely. That is precisely the
operational definition of "adapts sparsity without per-benchmark tuning".

### 3.4 Answers to the specific questions

- **‖v_t − v_0‖ or ‖v_t − o_i‖ instead of ‖v_t‖?** It should be ‖v_j − ô_i‖ (★), bounded through an anchor as above. v_0 is not
  the right anchor unless the head is fully sunk.
- **‖o_i‖ ≪ Z^(V) because of cancellation?** Yes, and Z^(V) is the wrong denominator for that reason. Use an external scale
  (σ_{l,i}), not a head-internal one.
- **L1 versus L2 / variance / entropy?** L1 is the safe worst case and fits coherent aggregation; L2 is the incoherent typical
  case. Measure κ and decide. Entropy-based rules add nothing beyond these two moments, which are what (★) actually depends on.
- **Max over masked versus unmasked rows; step-dependent tolerance.** Keep the max over all live rows by default: decoded rows'
  hidden states feed later layers' in-block attention. But measure where the max is attained. The Gate 1.16 call profile keeps
  *more* tiles in later calls (LLaDA `rel_topp` skip 0.958 at c1 → 0.916 at c9+). If decoded rows drive that, a mask-aware
  variant is worth one Stage 0 ablation. Do not reintroduce per-row sensitivity gating without a new argument: it was retired
  in D-002 over the Q128×K64 granularity paradox.
- **Outlier tokens or secondary sinks inside a tile?** Per-tile RMS is not faithful. The attention-weighted per-token
  accumulation w_{i,t} is exact for the bound and costs about the same.
- **Hybrid worth one arm: error-targeted Primal.** Primal at budget K is the dual of a per-layer threshold λ*_l on S_geo. Gate
  1.16's finding that per-layer competition protects sharp heads (D-053) argues for keeping Primal's global per-layer order and
  replacing the fixed K with the smallest K at which the layer-level RCE bound is ≤ λ. Its selector cost is close to
  `select_principled`. It isolates "adaptive total budget" from "independent per-head thresholds", which is exactly the
  confound Gates 1.16 and 1.17 could not separate.

---

## 4. Dynamic CTA / execution critique

### 4.1 What the data says before any design

1. **Balance, not tile count, decided held latency.** DG 128K is the cleanest case: more tiles but balanced won by 23 %. SDAR
   B = 1 is another: U = 32 units, and cond needed S = 8 (two waves) where Primal ran at S = 4 (one wave).
2. **Refresh dominates amortized attention.**
   - Refresh fraction f ≈ 0.36 on LLaDA 8×32K (implied by the amortized/held/refresh sums) and 0.29 on SDAR (`rates.f`).
   - Refresh is about 3.4× held per layer and about 0.9× dense attention per layer (LLaDA 8×32K: 181 vs 200 µs).
   - So refresh is about 54–65 % of amortized sparse attention.
   - The selector alone is 31.4 µs per layer (LLaDA 32K B = 8), about 17 % of refresh.
   - Pillar 2 attacks the minority term; temper the expected E2E gains (§4.6).
3. **E2E harness noise is ±3–6 % on LLaDA** (A3). Fix the measurement before adjudicating 1–2 % effects.

### 4.2 The three consumers

**K3 (ChunkPack-FA4).** The FA4 grid's batch dimension is static, so variable s_u still means padding to max s_u copies, and
contiguous rank//C chunks do not remove the max-unit critical path. Keep it only as a control. Expect it to lose to K1/K2 on
skewed maps.

**K2 (VirtualPaged-FA4).** Attractive because the WGMMA/TMA kernel stays unmodified. Caveats to verify in the pinned overlay
before building:
- *Paged KV support on SM90 in this CuTe build.* Confirm that `page_table` and `seqused_k` are honored on the SM90 path (not
  only SM100) together with `return_lse`, and whether TMA paging requires `page_size == tile_n` (64). If it needs a non-TMA
  `cp.async` path, the bandwidth advantage shrinks.
- *Empty slots (`seqused_k = 0`).* Your `_split_merge` assumes empty partitions return LSE = −∞
  (`experiments/gate1_8_kernels.py`, "Empty partitions (lse = -inf) contribute 0"). FlashAttention generations have
  historically written LSE = +∞ for fully masked rows in non-split mode. If FA4 does that, the merge computes
  exp(+∞ − +∞) = NaN. Mask by `seqused > 0` in the merge rather than trusting the LSE, and check whether empty CTAs still run
  the Q-load prologue: they take SM time if they do not exit immediately.
- *DG.* D = 512 tiles are 128 KB of K+V each, which limits pipelining stages. DG's vLLM cache block size may not be 64. If it
  is 16, a 64-token tile spans four non-contiguous pages, and TMA cannot fetch it as one box.
- *The merge pass is unavoidable* in K2, even for single-chunk units, because the output lands in packed slots.

**K1 (persistent Triton).** Fine as a fallback and the easiest to make deterministic.
- BLOCK_M = 32 cannot use `wgmma` (it needs M = 64 per warpgroup). Triton falls back to `mma.sync`, which is acceptable for
  this memory-bound shape: R = 32 rows, D = 128, about 32 FLOP/B per tile versus an H100 ridge of about 300.
- The real Triton gap is achieved bandwidth. Indirect tile-list loads go through `cp.async` software pipelining rather than
  TMA plus warp specialization. Budget 60–80 % of HBM peak unless you use Triton's newer TMA and warp-specialization features.
- GQA packing (§4.3) fixes both: BLOCK_M = 128 (4 heads × 32 rows) enables `wgmma` and quarters KV traffic.
- "85–90 % of heads bypass the merge" holds only when C_dyn is large (B = 8). At B = 1, C_dyn ≈ 5 tiles and most units split.

### 4.3 GQA-union packing: the larger prize

The current design rule ("per-head maps forbid `pack_gqa`") forces one CTA per query head. Each K/V tile kept by several sibling
heads is loaded several times, and FA4's 128-row tile carries 32 real rows.

**Proposal: select and consume at the KV-group level.**
- Unit = (KV head, query block) with 4 × 32 = 128 rows for LLaDA and SDAR.
- The kept list is the union ∪_h K_h, or is selected natively at group level with the RCE constraint maxed over all 128 rows.
  That keeps every head's per-row error guarantee.
- Per-head masking can be kept if you want per-head exactness. Without it, siblings get the union's extra tiles at zero memory
  cost, so accuracy can only improve.

**Why it pays.** In the memory-bound regime the cost unit is the tile load. Unique-bytes traffic falls from Σ_h|K_h| to |∪_h K_h|
(a 4/φ saving, where φ = |∪|/mean|K_h| ∈ [1, 4] is the union inflation). The MMA rows become real work. Unit count, CTA count and
selector programs all drop 4×.

**Roofline check (LLaDA 8×32K).** Primal moves about 128 units × 26.75 tiles × 32 KB ≈ 110 MB per layer in about 50 µs, roughly
2.2 TB/s: close to bandwidth-bound already, so traffic reduction is the lever. cond moves about 74 MB in 54 µs, 2.4× off
roofline, so balance is its lever.

**Stage 0 must measure φ per model.** If φ ≲ 2.5, build this first.

**DG differs.** R = 128 already fills `tile_m`, and with 8:1 GQA and D = 512 a fully packed group is compute-bound (about
1000 FLOP/B). For DG, pack at most two heads, or keep per-head CTAs and co-schedule siblings over the same tile ranges for L2 reuse.
The sparse working set (about 9 % of 184 MB per GLOBAL layer at 45K) fits in the 50 MB L2.

### 4.4 Scheduling details that matter for this project's invariants

- **Use a fixed chunk size C**, a constexpr or a per-(L, B)-bucket table, **not C_dyn = ⌈W_tot/P⌉.** With C_dyn, a unit's split
  points and merge arithmetic depend on other requests' maps, which loses batch invariance of numerics. The repo cares about
  bitwise determinism (the SDAR RMSNorm pin, 26/26 identical SHA). Fixed C costs at most one chunk of imbalance per CTA.
- **Stream-K split-anywhere** (LeanAttention, MLSys 2025) gives perfect balance with no rounding waste, but its partition
  depends on global prefix sums: the same batch-invariance problem. Use it only if batch invariance is explicitly waived.
- **Dynamic or LPT work queues do not break determinism** as long as each chunk writes its own partial slot and the merge reads
  partials in fixed chunk order. The SM assignment then does not change the arithmetic.
- **Fuse the merge with a per-unit semaphore** ("last CTA of a unit reduces in fixed order"). That makes one kernel per layer
  instead of FA4 plus `_split_merge`, saving a graph node and launch gap per layer per call. Reset the semaphores with a memset
  node in the graph.
- **Order descriptors by (KV head, tile range)** so sibling work is dispatched together.
- **Two-tier fast path** (unsplit plus split launches): each tier needs a static grid, which reintroduces caps on tier sizes.
  It is dominated by one persistent kernel.
- **Off-the-shelf baseline.** FlashInfer's plan/run persistent scheduler is load-balanced, CUDA-graph compatible (fixed grid,
  fixed workspace pointers) and documents a deterministic aggregation order. K1 is essentially that design, so it must be cited
  and preferably benchmarked as a consumer baseline. Per-head patterns can be expressed by flattening (head, block) pairs as
  separate ragged "requests", the same trick as K2.

### 4.5 Uncapped means request-dependent cost

With caps removed, a unit's cost is bounded only by T. That is correct when the error genuinely needs it, but it changes what
must be reported:
- per-step and per-request latency distributions (p50, p90, p99), not just means;
- a dense fallback per unit, or per layer, at the physical crossover (where sparse is slower than dense split-KV). That is a
  cost-model rule, not a tuned knob.

### 4.6 Expected gains (back-of-envelope; validate in Stage 1)

**LLaDA 8×32K.**
- A balanced consumer at roughly 1.4 µs per tile per SM brings cond held from 54 to about 33 µs per layer.
- Adding GQA packing at φ ≈ 2 brings it to about 20 µs.
- Gain: about 0.3–0.6 ms per step on top of refresh-side consumer gains, or 3–5 % E2E (attention is 26 % of the dense step).

**SDAR 8×32K** (attention 56 % of the step): held from about 102 to 50 µs per layer gives about 8–10 % E2E.

**Refresh.**
- Fusing the selector's four launches (`_normalize_v2`, `_rank_v2`, `_bos_fix`, tail) into one per-unit program: perhaps
  5–10 µs per layer of graph-node gaps, i.e. 0.1–0.36 ms per refresh step.
- Cross-canvas map carry with cheap validation, to cut f below about 0.3: the largest remaining lever, though outside this
  gate's scope. The policy plumbing exists (`events.carry` = 0 in every run). It would be a new named arm.

---

## 5. Selector overhead with no hard cap

- **The sort is already full-width.** In `_cond_tail` and `_threshold_tail`, `keys = tl.sort(...)` sorts all `BT = pow2(width)`
  keys whatever the cap is. The cap bounds only `BC`, the width over which residuals are evaluated. Removing the cap adds no sort
  cost; it adds the [BC × RB] residual work and `LM` reads.
- **Uncapped and done naively** (BC = pow2(T) up to 2048–4096), the [BC, RB] FP32 tiles plus `cumsum` will spill or shrink
  occupancy. A **chunked early-exit loop** (128 ranks per chunk, carrying per-row cumulative mass) is correct.
  - Use a `while` loop with a dynamic condition rather than `break`; check what the pinned Triton version supports.
  - Most units exit after one chunk, so the cost is at most one LM read pass for the rare heavy units.
  - The selector kernel inherits a small tail from its own heavy units; negligible against refresh.
- **The selector is launch-bound, not sort-bound.** It is four launches per layer: 31.4 µs per layer at LLaDA 32K B = 8 for a
  4 MB `LM` read (B = 1). Fusion beats any sorting-algorithm change.
- **Sort-free alternatives.** For a fixed unit, the kept prefix equals {t : key_t ≥ τ_u}, so a bisection or radix-select on τ
  with an order-free masked residual reproduces k_u exactly (ties aside). But it needs about 10–32 passes over [T × R], more
  memory traffic than one bitonic sort of ≤ 2048 keys. A two-pass histogram (bin keys, cumulate per-row mass per bin, sort only
  the crossing bin) is the only variant likely to win at T ≥ 2048. FlashPrefill's critique that cumulative thresholding is hard
  to parallelize applies to per-query selection; here one program per unit already sidesteps it.
- **Capture traps.** None new, provided the `while` bound is a device value and workspaces are sized for T.

---

## 6. Experimental design and go/no-go rigor

### 6.1 Stage 0 (capture + CPU/FP64 analysis; about 45 min GPU for captures)

Capture per cell: Q, K, V, W_O^h, x_l (residual norms), exact o, BOS logits, and the masked/unmasked row flags, at refresh and at
the three held calls that follow. **GO requires all of the following:**

- **G0.1 Dead-head and sunk-needle synthetic with separate BOS and M columns** (§3.2). The candidate keeps ≤ 1 optional tile per
  unit on average on pure-sink units (p_bos ≥ 0.99, p_M ≤ 0.01) and retains 100 % of needles in sunk-needle units.
  *Prediction:* `postbos_renorm` and `val_err` fail the first part; RCE passes.
- **G0.2 Proxy validity on real captures.** At each candidate's own k_u, Spearman ρ(bound, true ‖W_O^h(ô−o)‖/σ) ≥ 0.8 pooled;
  median tightness (bound/true) ≤ 3×; under-prediction violations (true > λ while proxy ≤ λ/2) ≤ 1 % of units.
- **G0.3 Matched-work superiority.** At equal kept tiles per layer-request (the fair Pareto test), layer-level true error RMS
  is ≤ 0.85× Primal's on ≥ 6/8 cells and never > 1.1×. Evaluate at refresh *and* held calls t = 1..3 with the stale map: a tight
  top-p may drift worse than Primal's headroom.
- **G0.4 Universality, the core claim.** Fixed-canvas, all-layers-sparse, teacher-forced on the dense trajectory: at one λ
  (cross-model ideally, per-model at most), the masked-row logit KL has a coefficient of variation across cells ≤ 0.5× that of
  Primal at its fixed budget, while realized kept fraction varies ≥ 2× across 32K tasks.
- **G0.5 Decision-level agreement.** The fraction of native-sampler accept decisions identical to dense at those fixed canvases
  is ≥ Primal's at matched tiles. Accept flips are what change N/C and trajectories.
- **G0.6 Diagnostics to log, not gate on:** coherence κ for CWE/FWE versus NIAH units; ‖v_0‖/median‖v_j‖; common-mode ratio
  ‖mean v‖/RMS‖v‖ and any V bias or V norm per model; sibling union inflation φ; where the row max is attained (masked versus
  decoded rows).

### 6.2 Stage 1 (kernels)

- **G1.1 Exactness:** within FA4's own BF16 envelope versus an FP32 reference on real uncapped maps; bitwise across 100 replays;
  and, with fixed C, bitwise per-unit outputs when *other* units' maps change (batch invariance).
- **G1.2 Edge cases:** k_u = 0 (BOS plus mandatory only), k_u = T, empty virtual slots, D = 512, last partial tile, a BOS fold
  with tile 0 dropped.
- **G1.3 Capture:** 0 recompiles across 5 unseen lengths; 0 timed captures; fixed grid.
- **G1.4 Skew immunity:** on synthetic maps with fixed Σk_u and max k_u swept from 1× to 8× the mean, held time grows ≤ 5 %
  (FoldedSparse's growth is the reference); unique-byte bandwidth ≥ 70 % of HBM peak at B ≥ 4.
- **G1.5 Symmetric comparison:** time Primal maps *and* top-p maps on the new consumer. Otherwise the frontier confounds
  selector with consumer, as Gate 1.17 did. Add an "uncapped Primal" arm, since Primal's 2B cap exists for the old consumer.

### 6.3 Stage 2+3 changes

1. **Fresh, larger long-context cohorts from the generator.** Draw new RULER items with new seeds so Gate 2 reserves stay sealed:
   - at least 5, preferably 10 items per task at 32K for LLaDA and SDAR (65–130 items);
   - real 64K/128K RULER for LLaDA, at least 5 per task;
   - DG GraphWalks: at least 40 items, or report runaway rate separately with accuracy conditional on non-runaway, paired by item.
2. **An in-session all-kept control in every cell.** LLaDA HE's is archived. Also add a "λ → 0 through the full pipeline"
   control to separate pipeline drift from selection error.
3. **Statistics:** task-clustered paired bootstrap; report discordant counts and exact McNemar for binary cells; a pre-registered
   non-inferiority margin versus all-kept, with Primal as co-comparator rather than the bar. Primal beats all-kept on SDAR 32K by
   2.2 pp from two lucky items.
4. **λ selection on a calibration split** disjoint from the evaluation items. λ_dg = argmax over two points on the same 15 items
   is a winner's-curse estimate.
5. **The frontier uses per-request latency:** W_req = Σ over the request's actual calls of step_refresh or step_held at the
   serving batch, with item-paired CIs on N. Do not pair one context length's accuracy with another length's planted-map latency;
   label planted maps as kernel stress tests.
6. **Timing hygiene:** lock clocks; ABAB interleaving across ≥ 3 fresh processes; **assert the non-attention residual is
   arm-invariant within 0.5 %** (it is not today on LLaDA: A3).
7. **A cost-model length gate** (dense below the measured crossover) applied uniformly to all arms. Report 4K and HE as
   robustness checks and say plainly that sparse is slower than all-kept there today.

### 6.4 Paper positioning if top-p wins some regimes and ties others

- **Lead with controllability and zero tuning, not universal dominance.** Report **budget regret**: in each cell, the latency
  of the best lossless *per-task-oracle* Primal budget versus top-p at one λ. Near-zero regret without tuning is a clean,
  defensible claim even where top-p only ties Primal at Primal's best budget.
- **Present the consumer as a separate, selector-agnostic contribution**, with its own ablation showing that it also speeds up
  Primal.
- **Related work to engage directly:**
  - Twilight (NeurIPS 2025; hierarchical top-p over a base selector) and its concurrent work Tactic;
  - FlexPrefill (ICLR 2025; per-head cumulative-attention threshold γ);
  - VATP (EMNLP 2024; attention × ‖v‖);
  - LeanAttention (MLSys 2025; stream-K decode);
  - FlashInfer (MLSys 2025; load-balanced persistent plan/run kernels).
  
  Your differentiators should be (i) the value-contrast, residual-normalized error currency, (ii) GQA-union work-unit selection
  for memory-bound dLLM decode, and (iii) the refresh/held drift analysis under native adaptive stopping.

---

## 7. Highest-conviction recommendations (ranked)

1. **Fix the measurement before the method.** Use fresh larger long-context cohorts, in-session controls, clustered statistics,
   per-request latency, and an arm-invariant E2E residual check. Without these, Gate 1.18 will again adjudicate 1–3 item flips
   and harness drift.
2. **Drop "missing 1/(1−R)" as a principle**, and correct the bound in the frozen spec text the next time it is legitimately
   revised. The exact error is R·‖ô − v̄_D‖.
3. **Make RCE (σ-normalized, value-contrast, W_O-weighted, translation-invariant) the primary selector.** Keep `postbos_renorm`
   as a control. Do not run `val_err` as primary: it is predicted to fail the corrected dead-head check, and it is not
   translation-invariant.
4. **Fix `deadhead_problem`** so BOS, ν_0 and M are separate, before any selector is promoted.
5. **Build GQA-union packing with a fixed-C persistent schedule and a deterministic in-kernel merge.** Benchmark it against
   FlashInfer and against Primal on the same consumer.
6. **Treat refresh as the dominant cost.** Fuse the four selector launches, and plan a separate map-carry arm.
7. **Re-motivate adaptivity with same-length heterogeneity** (CWE/FWE versus NIAH at 32K, GraphWalks versus NIAH at 45K), not
   with HumanEval or 4K. Use a cost-model dense fallback for short contexts.

---

## Appendix A — Files inspected (all public or read-only)

- **Governance:** `Global_Supervisor/DECISION_LOG.md` (D-052 to D-055), `R1_GEO_FAST_LSE_METHOD_SPEC.md`,
  `GATE1_17_COND_TOPP_FRONTIER_HANDOFF.md` (C2 definition).
- **Kernels:** `experiments/gate1_8_kernels.py` (`_split_merge`, `_fold_pack`, `FoldLists`, `FoldedSparse`),
  `gate1_16_kernels.py`, `gate1_17_kernels.py` (`_cond_tail`, `deadhead_problem`), `gate1_16_forensic.py` (metric definitions),
  `gate1_7_sparse_fold.py`, `gate1_7_split_probe.py`, `numerical_qk_reuse/v27_fa4.py`.
- **Gate 1.16:** `final_report/attempt001/summary.md`; `stage0_forensic/attempt001/{threshold_sweep.csv, primal_reference.json}`;
  `stage2_*/attempt001/*/*/records.jsonl` (LLaDA 32K and HE).
- **Gate 1.17:** `final_report/attempt001/{summary.md, exploration_log.md, stage2_matrix.csv, selector_and_deadhead.csv}`;
  `stage2_screen|stage2_matrix/attempt001/*/*/{records,audit,policy}.jsonl, score.json`;
  `stage3_frontier/attempt001/{llada,sdar}_latency/*`, `dg_latency/latency_dg.json`, `{llada,sdar}_e2e/e2e_*.json`.
- **Archived control:** `results/multi_model_value_report_20261102/attempt002/scored_records.jsonl` (LLaDA HE all-kept and
  dense_native).
- **Not used:** `stage0_forensic/attempt001/capture/*/snapshots` hold receipts only (snapshots purged), so no value-space
  statistics could be recomputed. Nothing under `private/` was read.

## Appendix B — Literature consulted

- Twilight: Adaptive Attention Sparsity with Hierarchical Top-p Pruning (NeurIPS 2025) — https://arxiv.org/abs/2502.02770
- FlexPrefill (ICLR 2025) — https://arxiv.org/abs/2502.20766
- Guo, Kamigaito, Watanabe, "Attention Score is not All You Need for Token Importance Indicator in KV Cache Reduction: Value Also
  Matters" (VATP, EMNLP 2024) — https://aclanthology.org/2024.emnlp-main.1178
- LeanAttention (MLSys 2025) — https://arxiv.org/abs/2405.10480
- FlashInfer (MLSys 2025) — https://arxiv.org/abs/2501.01005
- Gu et al., "When Attention Sink Emerges in Language Models: An Empirical View" (ICLR 2025) — https://arxiv.org/abs/2410.10781
