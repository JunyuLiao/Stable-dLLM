# Gate 2A-2 (D-062) summary: unseen RULER 32K / 128K, Fair SOTA Protocol, LLaDA LongBench-v2 503 / 503

## Verdict: mechanical NO-GO (C2 fails; C1, C3, C4, C5 pass)

| criterion | status | deciding fact |
|---|---|---|
| C1 freeze / disjointness / parity / hygiene | PASS | freeze before the first unseen binding (02:35:22 < 02:46:52 UTC); 0 overlap with 173 prior RULER sources and the sealed inventory; 32 unit tests; Gate 3 lse diff 0.0 / 0 keep mismatches; 0 timed captures; frozen files unchanged; 0 privacy findings; clocks reset; release at 6.658 h; reserves sealed; LBv2 503 / 503 |
| C2 SDAR RULER 32K (n = 130) | **FAIL** | 21 / 21 arms complete; `geo@95` undominated. Non-inferiority is **not shown**: one-sided 95 % LB −5.01 pp (`geo@90`) and −5.35 pp (`geo@95`), both below −2.0 pp |
| C3 LLaDA RULER 32K (n = 130) + 128K (n = 65) | PASS | 32K: `geo@90` +1.95 pp (LB +0.18), `geo@95` +1.76 pp (LB −0.87), `geo@95` undominated. 128K: all 21 arms 65 / 65; `geo@90` −1.85 pp, N/C 1.003x `allkept_fa4` |
| C4 CUDA-graphed E2E, real unseen maps | PASS | `primal@95` > SplitDenseFused and em@2B CI hi < 1.0 in all 7 required cells; LLaDA pinned-MoE drift 0.068 %; SDAR pin on |
| C5 artifacts | PASS | every required file is present |

Overall rule: GO iff C1-C5 all pass. The only failing test is the SDAR non-inferiority bound. The SDAR point deficits
(−1.6 / −2.4 pp) are inside a ±3.5-4 pp CI half-width. So n = 130 cannot establish NI at −2.0 pp for SDAR, and
nonsignificance is not noninferiority.

## Accuracy vs effective KV traffic (official RULER scorer, equal-task average %)

| panel | `allkept_fa4` | `native_dense` | `em:2` | `geo@90` | `geo@95` | `geo@95` EffKV / call | `geo@95` EffKV / canvas | best SOTA by accuracy (EffKV / canvas) |
|---|---|---|---|---|---|---|---|---|
| SDAR 32K | 67.03 | 67.22 | 65.76 | 65.38 | 64.67 | 0.123 | 1.25 | `blasst@cal90` 64.17 (5.64) |
| LLaDA 32K | 88.10 | 89.15 | 90.21 | 90.05 | 89.86 | 0.138 | 0.54 | `sparse_d@nom90` 90.36 (1.31) |
| LLaDA 128K | 88.21 | 86.67 | 89.38 | 86.36 | 85.18 | 0.137 | 0.57 | `sparse_d@nom90` 87.64 (1.33) |

### EffKV and Pareto

`geo@95` has the lowest EffKV / canvas of any sparse arm on every panel except one: on SDAR, `mage@paper_k512` reaches
1.18, but at 39.6 % accuracy. On every panel, `geo@95` is undominated on (accuracy, EffKV / canvas) against all 14
faithful SOTA arms and `em:2`.

Where a SOTA is more accurate, it pays 2.0-2.4x more effective traffic per canvas:
- LLaDA 32K: `sparse_d@nom90`, +0.5 pp at 1.31 vs 0.54.
- LLaDA 128K: `sparse_d@nom90` / `mage@nom95`, about +2 pp at 1.33 / 1.17 vs 0.57.

### SDAR: geo vs the SOTAs

On SDAR, the faithful nominal-budget SOTAs lose 7-25 pp to `geo@95` (Holm-adjusted secondary p < 0.01 for 10 of 14).
BLASST holds accuracy (64.2 %), but its EffKV is 0.53-0.55 / call, because it reads every K row.

### Primary paired statistics (task-stratified bootstrap, 10,000 draws; Holm over the 4 primary NI tests)

| panel | comparison | delta pp | 95 % CI | one-sided LB | NI (margin) | Holm p |
|---|---|---|---|---|---|---|
| SDAR 32K | `geo@90` vs `allkept_fa4` | −1.64 | [−5.72, +2.38] | −5.01 | no (−2.0) | 0.85 |
| SDAR 32K | `geo@95` vs `allkept_fa4` | −2.36 | [−5.94, +1.12] | −5.35 | no (−2.0) | 0.85 |
| LLaDA 32K | `geo@90` vs `allkept_fa4` | +1.95 | [−0.05, +4.41] | +0.18 | yes (−2.0) | 0.0004 |
| LLaDA 32K | `geo@95` vs `allkept_fa4` | +1.76 | [−1.41, +4.99] | −0.87 | yes (−2.0) | 0.023 |
| LLaDA 128K | `geo@90` vs `allkept_fa4` | −1.85 | [−3.85, 0.00] | −3.54 | point ≥ −3.0 | secondary |
| LLaDA 128K | `geo@95` vs `allkept_fa4` | −3.03 | [−6.92, +0.21] | −6.26 | point < −3.0 | secondary |

### SDAR per-task deficit

The SDAR `geo@95` deficit is concentrated in four tasks, each with n = 10, so the per-task values are coarse.

| task | `geo@95` vs `allkept_fa4` |
|---|---|
| cwe | −15 pp |
| vt | −14 pp |
| niah_multiquery | −12 pp |
| niah_multikey_2 | −10 pp |

Partly offsetting this are niah_single_3 (+10 pp) and niah_multivalue (+8 pp).

### Secondary signal: LLaDA 128K vs `em:2`

At LLaDA 128K, `geo@95` vs `em:2` is −4.21 pp, CI [−8.31, −0.82]. Its unadjusted p is 0.006, but the Holm-adjusted
secondary p is 0.23. That is a signal to watch, not a confirmed loss.

## Serving speed (Stage 4, locked 1755 MHz, 0 timed captures)

CUDA-graphed full-model E2E step, using real unseen RULER keep maps and measured f / N/C.

| model | config | `primal@95` speedup vs SplitDenseFused | ratio vs em@2B [95 % CI] | `primal@90` speedup |
|---|---|---|---|---|
| SDAR | 1 x 32K | 1.087 | 0.990 [0.988, 0.991] | 1.037 |
| SDAR | 4 x 32K | 1.324 | 0.906 [0.890, 0.908] | 1.192 |
| SDAR | 8 x 32K | 1.547 | 0.813 [0.807, 0.818] | 1.337 |
| LLaDA | 1 x 32K (not a C4 cell) | 1.022 | 1.014 [–, 1.017] | 1.009 |
| LLaDA | 4 x 32K | 1.109 | 0.973 [–, 0.974] | 1.066 |
| LLaDA | 8 x 32K | 1.175 | 0.929 [–, 0.935] | 1.113 |
| LLaDA | 1 x 128K | 1.083 | 0.977 [–, 0.980] | 1.004 |
| LLaDA | 4 x 128K | 1.323 | 0.869 [–, 0.877] | 1.163 |

Live B = 1 eager generation (14 timed items per panel; reported only, not gating C4). Every timed output matches its
audit-pass output on 14 / 14 items for every arm.

| panel | `geo@95` / `allkept_fa4`, median S/N | `geo@95` / `native_dense`, median S/N | `geo@95` / `allkept_fa4`, median W |
|---|---|---|---|
| SDAR 32K | 1.077 | 1.204 | 1.014 |
| LLaDA 32K | 1.064 | 1.096 | 1.001 |
| LLaDA 128K | 0.908 | 1.071 | 0.998 |

The speedup is real on the batched, graphed serving path. At eager B = 1, Python / launch overhead and the
32-row canvas leave no gain, and W is dominated by the dense prefill: 4 s at SDAR 32K and 41 s at LLaDA 128K.

## LLaDA LongBench-v2 503 / 503 (Stage 0D)

The 7 previously unrun items were completed under the frozen Gate 2A-1 protocol. Every in-house arm is now at 503 / 503.

| arm | full_503 accuracy (%) | EffKV / call |
|---|---|---|
| `native_dense` | 30.02 | 1.000 |
| `allkept_fa4` | 31.01 | 1.000 |
| `em:1` | 31.81 | 0.204 |
| `em:2` | 32.21 | 0.253 |
| `geo@90` | 31.61 | 0.176 |
| `geo@95` | 30.82 | 0.127 |

On full_503, `geo@90` / `geo@95` vs `allkept_fa4` are +0.60 / −0.20 pp, with LB −0.99 / −1.99. full_503 mixes
the unseen_108 cohort with previously examined items and is not an unseen claim.

The fair-EffKV re-tabulation of Gate 2A-1 is in `longbenchv2_llada_full503_and_fair_kv.md`. Gate 2A-1 recorded only
tile counts for its SOTAs, so:
- MAGE / RISA / Step-dLLM rows there are tile-granularity upper bounds;
- BLASST is exact;
- SparseD / FlashBlock are near-exact.

## Caveats and disclosures

- **SOTA emulation.** SOTA arms are exact-softmax emulations of each method's read set. They support accuracy and
  traffic claims only, not kernel speed. EffKV is an analytic traffic model, not a measured byte count.
- **BLASST c_90.** It uses the formula on the frozen full-precision fit (sdar 6859.81, llada 3531.38). The handoff
  quoted rounded approximations (6846.84 / 3530.44).
- **Pareto checks.** They use point estimates. The 128K panel (n = 65, 5 items per task) is secondary and coarse.
- **Throughput.** SDAR 32K took 3.1 h rather than the planned 2.4 h. A waiter-script slip left the H100 idle for
  0.22 h between Stages 2 and 3; see `exploration_log.md`. No arm, item or tier was dropped. The Tier 4 guard never
  fired.
- **Sealed reserves.** RULER 4K (seed 20261215), DG GW-45K parents and DG GW-90K BFS were never generated or opened.
- **Lease.** One H100 MPS lease, 02:28:56-09:08:25 UTC: 6.658 GPU-h.
