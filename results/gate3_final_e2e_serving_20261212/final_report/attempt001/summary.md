# Gate 3: final E2E serving (D-058)

**Decision: NO-GO (mechanical).** C1, C3, C4 and C5 pass. C2 fails: on DiffusionGemma's live serving panels, Primal's
clean S/N does not beat dense FULL at GW-45K, and it does not beat EM@2B at GW-90K.

Run identity:
- Branch `multi-models`, run commit `d3c12c23a0cf59a555d20ff86f86df7828cee92a`. The Gate 3 sources were untracked
  during the run and are committed in the closeout commit.
- One H100 MPS lease: 06:07:33Z to 07:58:57Z, **1.857 GPU-h**.
- SM clock locked at 1755 MHz for every timed block, then reset and verified.
- Method frozen: `Primal R1-Geo(B) + fast_lse` (`geo:2:disc=fast`) with `FoldLists / FoldedSparse`. Gate 3 changes
  only launch configuration, commit implementation and consumer plumbing. Every change is bitwise-exact to the
  frozen path.
- Exposed cohorts only: GW-45K dev15 (n=5 stratified), GW-90K pilot (n=3 exposed IDs), the recorded RULER-32K maps
  and synthetic geometries. No Gate 2 reserve was opened.

The full mechanical tables are in `summary_tables.md`, and the chronology is in `exploration_log.md`.

## Criteria

| | Result | Evidence |
|---|---|---|
| **C1** provenance, parity, hygiene | **PASS** | See the C1 list below. |
| **C2** DiffusionGemma live E2E | **FAIL** | Resident held ≥ 1.69× legacy (real GW-45K 1.795×) with 0 held allocations; 128K attention 0.157×/0.198× dense, beating EM@2B (CI hi ≤ 0.749). The live S/N comparisons fail (table below). |
| **C3** SDAR | **PASS** | Primal@95 vs SplitDenseFused: 1.320× at 4×32K, 1.536× at 8×32K, 1.567× at 4×64K. Vs EM@2B, CI hi is 0.991, 0.908 and 0.827 at B = 1, 4, 8. |
| **C4** LLaDA, ragged, crossover | **PASS** | 1.316× at 8×64K and 1.329× at 4×128K, with EM@2B CI hi 0.863 / 0.850. Ragged batches 0.400-0.618× genuinely ragged dense (CI hi < 1). Crossover table complete for 4K-128K, B = 1, 4, 8, both models. |
| **C5** operations, sealing | **PASS** | 1.857 GPU-h (< 7.5); clocks reset (345..1980 MHz); GPU released (Default / 0 MiB / 0 clients / 0 ECC); 0 privacy findings; every `private/` at 0700; reserves sealed (mechanical audit). |

C1 evidence:
- Stage 0 commits `31d1e8e33` and `d3c12c23a` exist; the frozen `gate1_11` / `gate1_13` kernels, `Global_Supervisor/`
  and the sealed inventory show no diff.
- `select_principled_fast`: 0 keep-map mismatches over 1044 synthetic cases and 3328 in-situ calls.
- `fast_lse`: the adopted rows are bitwise equal to the frozen launch (kv=8 included), with 0 spills and 0 unseen
  recompiles.
- Eager-vs-graphed refresh and held logits: 0.0 difference on 36-layer SDAR and 20-layer LLaDA.
- DG: resident vs legacy is bitwise equal on 420 synthetic and 2580 live calls.
- SDAR RMSNorm pin receipt present.
- 0 timed captures or compiles.
- LLaDA pinned-routing drift 0.032 %.

## DiffusionGemma (Tier 2: sparse arms under vLLM PIECEWISE)

Tier 1 (FULL graphs for the sparse arms) was investigated within its 45-min budget and blocked by four structural
issues in the pinned V2 runner:
- FULL replays bypass the Python attention hook.
- The graph is dispatched before the commit-vs-denoise phase is known.
- FA4 `num_splits` is baked in at capture.
- Refresh needs the Python policy.

The cost is measured directly: on identical trajectories, dense PIECEWISE S/N is 30.82 ms and dense FULL is 25.59 ms,
about +20 %.

| panel | arm (mode) | sum W (s) | N | S/N (ms) | N/C | W ratio vs dense FULL [CI] | S/N ratio vs dense FULL [CI] | S/N ratio vs EM@2B [CI] |
|---|---|---|---|---|---|---|---|---|
| GW-45K | dense_full_fix51994 (FULL) | 280.5 | 10639 | 25.59 | 25.0 | | | |
| GW-45K | dense_piecewise / allkept_fa4 | 336.0 / 335.6 | 10639 | 30.82 / 30.78 | 25.0 | | | |
| GW-45K | em2b_b128 | 216.5 | 8232 | 25.31 | 21.7 | | | |
| GW-45K | **primal_b64** | 149.6 | 4659 | 30.38 | 10.2 | 0.534 [0.343, 1.417] | 1.187 [1.046, 1.272] | 1.200 [1.018, 1.276] |
| GW-90K | dense_full_fix51994 (FULL) | 164.3 | 4436 | 34.09 | 17.5 | | | |
| GW-90K | **primal_b64** | 70.5 | 1799 | 31.98 | 10.1 | 0.429 [0.233, 0.649] | 0.938 [0.861, 1.010] | 1.023 [0.981, 1.034] (vs B128) |
| GW-90K | **primal_b128** | 70.0 | 1731 | 32.94 | 9.9 | 0.426 [0.243, 0.569] | 0.966 [0.892, 1.031] | 1.177 [1.018, 1.235] (vs B256) |

Reading the table:
- Primal's W wins come from fewer denoising calls: N is 0.39-0.44× dense, because N/C is about 10 vs 17-25. They do
  not come from a cheaper step. At n=5 the GW-45K W CIs span 1.
- Primal's S/N equals PIECEWISE dense and all-kept (0.986×) but trails dense FULL by the PIECEWISE overhead.
- At matched state, the 5-GLOBAL attention module of Primal on the resident consumer is 0.879× EM@2B at real GW-45K
  (amortized), 0.88× at 90K B=64 and 0.74× at 128K. The live S/N deficit against EM@2B therefore reflects different
  trajectories (N/C, output length, per-canvas commit passes), not attention cost.
- Trajectories are exact:
  - live Primal B=64 replays Gate 1.13's scored outputs on 5 of 5 items;
  - dense FULL == PIECEWISE == all-kept on 5 of 5 items;
  - GW-90K dense replays the pilot on 3 of 3.
- Accuracy was not re-scored in Gate 3.

## SDAR-8B-Chat-b32 (36 layers) and LLaDA2.2-mini (20 layers)

Each row is an amortized full CUDA-graphed step: (1 − f) held + f refresh + FP8 commit / (N/C), with each arm's
recorded f and N/C. EM@2B uses Primal@95's f (the Gate 1.16 convention). The run used 21 rounds × 10 replays at
1755 MHz. The 32K rows use recorded exposed RULER-32K maps; the 64K and 128K rows use synthetic Primal-budget maps.

| model | config | dense ms | EM@2B ms | Primal@95 ms | Primal@95 vs dense | vs EM@2B [CI hi] | attention vs dense (Primal@95 / EM@2B) |
|---|---|---|---|---|---|---|---|
| SDAR | 1×32K | 10.564 | 9.812 | 9.685 | 1.091× | 0.987 [0.991] | 0.608 / 0.647 |
| SDAR | 1×32K, frozen Gate 1.13 kernels | | | 10.055 | 1.051× | 1.025 [1.029] | 0.773 |
| SDAR | 4×32K | 15.923 | 13.432 | 12.059 | 1.320× | 0.898 [0.908] | 0.456 / 0.667 |
| SDAR | 8×32K | 25.019 | 19.871 | 16.285 | 1.536× | 0.820 [0.827] | 0.377 / 0.630 |
| SDAR | 1×64K | 12.244 | 10.866 | 10.429 | 1.174× | 0.960 [0.960] | 0.548 / 0.700 |
| SDAR | 4×64K | 22.173 | 17.511 | 14.146 | 1.567× | 0.808 [0.819] | 0.391 / 0.674 |
| LLaDA | 1×32K | 6.677 | 6.484 | 6.638 | 1.006× | 1.024 [1.024] | 0.863 / 0.758 |
| LLaDA | 4×32K | 10.398 | 9.731 | 9.484 | 1.096× | 0.975 [0.980] | 0.662 / 0.750 |
| LLaDA | 8×32K | 13.838 | 12.730 | 11.939 | 1.159× | 0.938 [0.938] | 0.543 / 0.764 |
| LLaDA | 4×64K | 12.116 | 10.852 | 9.957 | 1.217× | 0.918 [0.920] | 0.516 / 0.775 |
| LLaDA | 8×64K | 17.028 | 15.206 | 12.942 | 1.316× | 0.851 [0.863] | 0.439 / 0.767 |
| LLaDA | 1×128K | 8.162 | 7.802 | 7.594 | 1.075× | 0.973 [0.974] | 0.763 / 0.869 |
| LLaDA | 4×128K | 15.181 | 13.602 | 11.422 | 1.329× | 0.840 [0.850] | 0.486 / 0.778 |

- At SDAR 1×32K the Gate 3 kernels (fast_lse launch rows plus the bitwise radix/search selector commit) close
  Gate 1.17's 1.024× EM@2B deficit. The frozen kernels reproduce it here as 1.025×.
- One cell loses and is outside C4's required cells: LLaDA 1×32K, at 1.024× EM@2B.
- Ragged batches (attention module, Primal@95 on per-slot maps):
  - vs the faster of per-length-group SplitDenseFused and FA4 varlen (always SplitDenseFused): 0.428 / 0.400 (SDAR
    B=4 / 8) and 0.618 / 0.470 (LLaDA B=4 / 8);
  - vs EM@2B: 0.66 / 0.58 / 0.62 / 0.59.
  - The refresh discovery runs over the common capacity, a conservative choice. No slot fell below L*, so the dense
    fallback was unused.
- Hygiene: LLaDA pinned-routing drift is 0.032 % (native 4.6 %, logged). SDAR native residual variation is 2.45 %,
  logged and not a criterion.

## Stage 1 kernels

- **fast_lse:** launch rows adopted per (kv, length bin), only when bitwise equal to the frozen launch and faster.
  Numerics stay frozen at split=0, deg=3. Coverage is `gate3_fast_lse_adoption.json`.
- **select_principled_fast:** adopted radix/search commits replace the frozen sort/top-k only where they are
  bitwise-equal and faster with CI hi < 1 on every benched instance; elsewhere the frozen path is dispatched. See
  `selector_fast_bench.csv`.
- **Crossover** (`crossover_table.csv`, observed f, Primal@95 vs SplitDenseFused): L* is ≤ 4096 for SDAR at every B,
  and 7074 / 5589 / 4401 for LLaDA at B = 1, 4, 8.

## Limits

- DG ran under PIECEWISE (Tier 2), so C2's live comparison against dense FULL includes a measured +20 % runner
  overhead that applies only to the sparse arms.
- The DG panels are small (n=5 and n=3) and trajectory-dominated. W and S/N are not per-forward prices.
- The SDAR/LLaDA serving rows and W_req (in the CSVs) are matched-trajectory compositions of measured CUDA-graph
  replays at synthetic K/V. They are not live request timings.
