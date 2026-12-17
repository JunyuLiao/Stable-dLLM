# Gate 2M (D-072): motivation diagnostics and unified component ablation

This report gives paper-ready tables for Section 2 (motivation) and Section 5 (ablation) of the frozen
zero-parameter allocator `geo:2:disc=fast@95` ("Primal"). The allocator combines:

- the score `max_{i∈I_u} R_{i,r} / √max(R_{i,0}, 1e-6)`;
- BOS-0 decoupled selection with a zero-copy fold;
- periodic `r = 4` `fast_lse` re-discovery at 95% skip.

Every number below is generated from the CSVs in this directory.

**Scope and labels.**

- Cohorts are exposed development cohorts only, previously examined: SDAR and LLaDA on RULER 32K dev26, DG on
  GW-45K dev15. No sealed reserve or unseen Gate 2 cohort was opened. All results are descriptive.
- Diagnostic sizes:
  - M1: SDAR 5 / LLaDA 5 / DG 3 items;
  - M2: 13 / 13 / 3;
  - M3: 5 / 5 / 3.
- M4 covers 26/26 items × 10 arms on SDAR and LLaDA, plus the optional M4-DG stretch (5 arms, GW-45K dev15).
- Uncertainty:
  - pooled M2A rates: item-clustered bootstrap;
  - accuracy deltas: paired bootstrap;
  - both use 10,000 draws and report 95% intervals.

  With n = 13–26 most accuracy intervals are wide, and a non-significant delta is not evidence of no effect.
- DG M1–M3 use the handoff's `max_tokens = 2048` diagnostic cap. M4-DG uses the native production limit, 32768
  (addendum 002).
- Native decoding is unchanged everywhere. SDAR runs with the Gate 1.16 RMSNorm `num_warps` pin. DG runs vLLM
  PIECEWISE with `FA4_LOCAL_FIX=1`, `FIX_51994=1`, `ResidentPagedFA4` and `enable_thinking=True`.
- `geo_full` is bit-identical to the frozen `geo:2:disc=fast@95` on 26/26 items on both SDAR and LLaDA (output
  sha, N, C).

---

## 1. Section 2: motivation

### 1.1 Dense-seed dilution (Stage 0C; public Gate 2S-1 / 2S-2 CSVs)

SOTA methods seed their sparse map with one dense call per canvas. Their dense share `f_dense ≈ 1/(N/C)` is
therefore largest exactly where adaptive decoding is efficient (small N/C): about 24% on LLaDA RULER and 33–41% on
DG RULER, against 10% on SDAR RULER 32K. Primal has no dense call (`f_dense = 0`). It replaces the dense seed with
FP8 `fast_lse` discovery, which EffKV charges at 0.25 per refreshed tile.

| model | benchmark | dense N/C | 1/(N/C) | SparseD f_dense | MAGE f_dense | Step-dLLM f_dense | Primal f_dense | SOTA source |
|---|---|---|---|---|---|---|---|---|
| SDAR | ruler32k | 10.01 | 0.100 | 0.099 | 0.093 | 0.205 | 0.0 | measured |
| SDAR | longbench_v2 | 3.82 | 0.262 | 0.274 | 0.182 | 0.260 | 0.0 | measured |
| LLaDA | ruler32k | 4.17 | 0.240 | 0.237 | 0.232 | 0.276 | 0.0 | measured |
| LLaDA | ruler128k | 4.38 | 0.228 | 0.233 | 0.225 | 0.258 | 0.0 | measured |
| LLaDA | longbench_v2 | 8.45 | 0.118 | 0.134 | 0.125 | 0.219 | 0.0 | measured |
| DG | ruler32k | 2.43 | 0.411 | 0.391 | 0.406 | 0.368 | 0.0 | measured |
| DG | ruler128k | 3.02 | 0.332 | 0.316 | 0.320 | 0.258 | 0.0 | measured |
| DG | gw90k_bfs | 20.64 | 0.048 | 0.048 | 0.048 | 0.145 | 0.0 | projected |

### 1.2 M1: mid-canvas drift of the Call-0 support

The tables show means over items, canvases, layers and heads: the step-t exact top-5% tile set compared with
(a) the Call-0 set and (b) the most recent `r = 4` refresh, plus the cosine drift of the query against Call 0 for
rows unmasked by step t and rows still masked.

| model | t | states | unmasked frac | Call-0 recall@5% |   p10 head | Call-0 Jaccard@5% | r=4 recall@5% | r=4 Jaccard@5% | q-drift unmasked | q-drift masked |
|---|---|---|---|---|---|---|---|---|---|---|
| SDAR | 1 | 11 | 0.08 | 0.997 | 0.995 | 0.892 | 0.997 | 0.892 | 0.173 | 0.023 |
| SDAR | 2 | 11 | 0.17 | 0.992 | 0.982 | 0.819 | 0.992 | 0.819 | 0.197 | 0.049 |
| SDAR | 3 | 11 | 0.34 | 0.984 | 0.963 | 0.749 | 0.984 | 0.749 | 0.221 | 0.079 |
| SDAR | 4 | 11 | 0.53 | 0.976 | 0.946 | 0.695 | 1.000 | 1.000 | 0.235 | 0.116 |
| SDAR | 5 | 8 | 0.51 | 0.981 | 0.958 | 0.715 | 0.997 | 0.881 | 0.223 | 0.114 |
| SDAR | 8 | 6 | 0.62 | 0.981 | 0.957 | 0.687 | 1.000 | 1.000 | 0.229 | 0.089 |
| SDAR | 12 | 4 | 0.66 | 0.976 | 0.936 | 0.673 | 1.000 | 1.000 | 0.225 | 0.090 |
| LLaDA | 1 | 10 | 0.55 | 0.990 | 0.979 | 0.759 | 0.990 | 0.759 | 0.167 | 0.065 |
| LLaDA | 2 | 7 | 0.55 | 0.989 | 0.978 | 0.757 | 0.989 | 0.757 | 0.170 | 0.068 |
| LLaDA | 3 | 6 | 0.61 | 0.991 | 0.978 | 0.758 | 0.991 | 0.758 | 0.180 | 0.081 |
| LLaDA | 4 | 6 | 0.74 | 0.987 | 0.968 | 0.721 | 1.000 | 1.000 | 0.184 | 0.103 |
| LLaDA | 5 | 6 | 0.83 | 0.985 | 0.964 | 0.693 | 0.998 | 0.879 | 0.190 | 0.110 |
| LLaDA | 8 | 3 | 0.90 | 0.975 | 0.935 | 0.629 | 1.000 | 1.000 | 0.185 | 0.161 |
| LLaDA | 12 | 3 | 0.99 | 0.969 | 0.919 | 0.599 | 1.000 | 1.000 | 0.205 | 0.165 |
| DG | 1 | 10 | 0.04 | 0.946 | 0.850 | 0.612 | 0.946 | 0.612 | 0.357 | 0.424 |
| DG | 2 | 10 | 0.11 | 0.922 | 0.776 | 0.564 | 0.922 | 0.564 | 0.418 | 0.493 |
| DG | 3 | 10 | 0.24 | 0.904 | 0.717 | 0.541 | 0.904 | 0.541 | 0.530 | 0.528 |
| DG | 4 | 10 | 0.38 | 0.896 | 0.699 | 0.537 | 1.000 | 1.000 | 0.575 | 0.546 |
| DG | 5 | 9 | 0.46 | 0.884 | 0.665 | 0.502 | 0.988 | 0.780 | 0.598 | 0.556 |
| DG | 8 | 5 | 0.63 | 0.884 | 0.662 | 0.449 | 1.000 | 1.000 | 0.632 | 0.601 |
| DG | 12 | 2 | 0.76 | 0.943 | 0.853 | 0.478 | 1.000 | 1.000 | 0.645 | 0.609 |

Findings:

- **The Call-0 support drifts in set terms but keeps most of the mass on SDAR and LLaDA.**
  - Jaccard@5% falls to about 0.67–0.69 (SDAR) and 0.60–0.63 (LLaDA) by t = 8–12.
  - Call-0 mass recall stays ≥ 0.969, and the worst-head p10 stays ≥ 0.917.
- **DG drifts more.**
  - Call-0 recall falls to 0.88–0.90, its worst-head p10 to 0.66–0.70, and Jaccard to 0.45–0.54 by t = 4–8.
  - The `r = 4` refresh restores recall to 1.0 at each refresh point (t = 4, 8, 12) and keeps it ≥ 0.97 in the
    later windows. The first window, t = 1–3, is the Call-0 window itself. This sawtooth is the direct motivation
    for periodic re-discovery.
- **Query drift is concentrated in rows that change state on SDAR and LLaDA.**
  - Unmasked rows drift by 0.17–0.23; still-masked rows drift by 0.02–0.12 (LLaDA rises to 0.15–0.21 late).
  - On DG both classes drift strongly (0.36–0.65), consistent with self-conditioning updating masked embeddings.

### 1.3 M2A: paired same-state single-step causal effect (forced dense replay)

Every arm is evaluated on the identical dense trajectory state: the same canvas, sampler state and RNG. The
replay reproduces the dense output on every item and model. Calls 0..7 are pooled.

- False reject: a position dense accepts but the arm does not, so the canvas needs more calls.
- False accept wrong: a position the arm accepts with a token different from dense's, an irreversible commitment.

| model | arm | items | steps | dense accepts | false-reject [95% CI] | false-accept-wrong | top-1 flip | accept-set Jaccard | step Rmax p95 |
|---|---|---|---|---|---|---|---|---|---|
| SDAR | Primal (geo@95) | 13 | 93 | 209 | 0.115 [0.026, 0.256] | 0.000 | 0.029 | 0.855 | 0.666 |
| SDAR | EM (em@95) | 13 | 93 | 209 | 0.148 [0.061, 0.228] | 0.000 | 0.010 | 0.842 | 0.771 |
| SDAR | MAGE@95 | 13 | 93 | 209 | 0.292 [0.118, 0.457] | 0.000 | 0.024 | 0.814 | 0.560 |
| SDAR | SparseD@95 | 13 | 93 | 209 | 0.191 [0.082, 0.347] | 0.000 | 0.043 | 0.806 | 0.670 |
| SDAR | FlashBlock@95 | 13 | 93 | 209 | 0.187 [0.069, 0.333] | 0.000 | 0.038 | 0.842 | 0.633 |
| SDAR | Step-dLLM@95 | 13 | 93 | 209 | 0.297 [0.136, 0.451] | 0.000 | 0.043 | 0.775 | 0.720 |
| SDAR | allkept_fa4 (ctl) | 13 | 93 | 209 | 0.019 [0.000, 0.035] | 0.000 | 0.000 | 0.963 | 0.000 |
| SDAR | allkept_exact (ctl) | 13 | 93 | 209 | 0.014 [0.000, 0.027] | 0.000 | 0.000 | 0.981 | 0.000 |
| LLaDA | Primal (geo@95) | 13 | 79 | 509 | 0.026 [0.012, 0.045] | 0.012 | 0.022 | 0.900 | 0.539 |
| LLaDA | EM (em@95) | 13 | 79 | 509 | 0.031 [0.012, 0.055] | 0.018 | 0.022 | 0.865 | 0.607 |
| LLaDA | MAGE@95 | 13 | 79 | 509 | 0.024 [0.004, 0.049] | 0.001 | 0.002 | 0.937 | 0.377 |
| LLaDA | SparseD@95 | 13 | 79 | 509 | 0.016 [0.000, 0.037] | 0.003 | 0.004 | 0.913 | 0.464 |
| LLaDA | FlashBlock@95 | 13 | 79 | 509 | 0.014 [0.004, 0.028] | 0.003 | 0.004 | 0.922 | 0.454 |
| LLaDA | Step-dLLM@95 | 13 | 79 | 509 | 0.028 [0.009, 0.054] | 0.009 | 0.004 | 0.874 | 0.587 |
| LLaDA | allkept_fa4 (ctl) | 13 | 79 | 509 | 0.006 [0.000, 0.013] | 0.000 | 0.000 | 0.978 | 0.000 |
| LLaDA | allkept_exact (ctl) | 13 | 79 | 509 | 0.012 [0.002, 0.023] | 0.000 | 0.000 | 0.972 | 0.000 |
| DG | Primal (geo, B=64) | 3 | 22 | 1337 | 0.016 [0.009, 0.034] | 0.000 | 0.000 | 0.901 | 0.860 |
| DG | EM (uniform, B=64) | 3 | 22 | 1337 | 0.014 [0.010, 0.026] | 0.001 | 0.000 | 0.880 | 0.898 |
| DG | MAGE@95 | 3 | 22 | 1337 | 0.103 [0.035, 0.274] | 0.000 | 0.003 | 0.871 | 0.833 |
| DG | SparseD@95 | 3 | 22 | 1337 | 0.162 [0.035, 0.317] | 0.000 | 0.026 | 0.874 | 0.839 |
| DG | FlashBlock@95 | 3 | 22 | 1337 | 0.405 [0.041, 0.600] | 0.000 | 0.016 | 0.742 | 0.834 |
| DG | Step-dLLM@95 | 3 | 22 | 1337 | 0.297 [0.070, 0.577] | 0.000 | 0.011 | 0.745 | 0.853 |
| DG | allkept_fa4 (ctl) | 3 | 22 | 1337 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 1.000 | 0.000 |
| DG | allkept_exact (ctl) | 3 | 22 | 1337 | 0.008 [0.002, 0.020] | 0.000 | 0.000 | 0.966 | 0.000 |

Findings:

- **The dominant single-step failure is false reject, not false accept.** False-accept-wrong is 0 on SDAR and
  ≤ 0.001 on DG for every arm. On LLaDA it is small: Primal 0.012, EM 0.018, SOTA ≤ 0.009. Irreversible wrong
  commitments are therefore rare in a single step; the closed-loop damage runs mainly through re-masking and N/C.
  This is a nuance against the "both modes" hypothesis.
- **SDAR and DG: Primal has the lowest sparse false-reject rate.**
  - SDAR: 0.115 [0.026, 0.256], against 0.19–0.30 for SOTA.
  - DG: 0.016 [0.009, 0.034], against 0.10–0.41 for SOTA.
- **LLaDA: no separation.** All sparse arms sit at 0.014–0.031, and the SOTA arms (0.014–0.028) are at or below
  Primal (0.026). LLaDA at its 0.5 threshold accepts most positions at Call 0, where the SOTA arms are exactly
  dense.
- **All-kept controls set the numerics floor:** `allkept_fa4` 0.019 / 0.006 / 0.000 and `sota:allkept_exact`
  0.014 / 0.012 / 0.008 (SDAR / LLaDA / DG). Part of every sparse arm's false-reject rate is borderline-confidence
  flipping that dense-equivalent kernels also show.

### 1.4 M2A: Rmax cliff (6 sparse arms pooled; bins of the per-step p95 Rmax)

| model | step Rmax p95 bin | steps | items | dense accepts | false-reject [95% CI] | top-1 flip | accept-set Jaccard |
|---|---|---|---|---|---|---|---|
| SDAR | [0.0, 0.1) | 78 | 13 | 119 | 0.000 [0.000, 0.000] | 0.000 | 1.000 |
| SDAR | [0.5, 0.6) | 33 | 7 | 109 | 0.367 [0.068, 0.570] | 0.000 | 0.788 |
| SDAR | [0.6, 0.7) | 108 | 12 | 249 | 0.169 [0.096, 0.238] | 0.008 | 0.813 |
| SDAR | [0.7, 0.8) | 136 | 13 | 350 | 0.237 [0.067, 0.469] | 0.069 | 0.794 |
| SDAR | [0.8, 1.0) | 203 | 13 | 427 | 0.215 [0.108, 0.371] | 0.030 | 0.783 |
| LLaDA | [0.0, 0.1) | 98 | 13 | 1592 | 0.006 [0.000, 0.017] | 0.000 | 0.966 |
| LLaDA | [0.2, 0.3) | 6 | 3 | 75 | 0.013 [0.000, 0.091] | 0.000 | 0.985 |
| LLaDA | [0.3, 0.4) | 27 | 7 | 285 | 0.049 [0.014, 0.116] | 0.028 | 0.881 |
| LLaDA | [0.4, 0.5) | 61 | 10 | 373 | 0.021 [0.000, 0.063] | 0.011 | 0.908 |
| LLaDA | [0.5, 0.6) | 58 | 11 | 254 | 0.016 [0.000, 0.049] | 0.000 | 0.963 |
| LLaDA | [0.6, 0.7) | 73 | 11 | 197 | 0.051 [0.012, 0.082] | 0.036 | 0.895 |
| LLaDA | [0.7, 0.8) | 95 | 11 | 152 | 0.066 [0.041, 0.099] | 0.053 | 0.845 |
| LLaDA | [0.8, 1.0) | 56 | 12 | 126 | 0.111 [0.036, 0.246] | 0.016 | 0.825 |
| DG | [0.0, 0.1) | 12 | 3 | 48 | 0.083 [0.000, 0.250] | 0.000 | 0.867 |
| DG | [0.7, 0.8) | 3 | 2 | 113 | 0.009 [0.000, 0.009] | 0.000 | 0.921 |
| DG | [0.8, 1.0) | 117 | 3 | 7861 | 0.169 [0.038, 0.305] | 0.010 | 0.830 |
| pooled | [0.0, 0.1) | 188 | 29 | 1759 | 0.007 [0.000, 0.019] | 0.000 | 0.974 |
| pooled | [0.2, 0.3) | 6 | 3 | 75 | 0.013 [0.000, 0.091] | 0.000 | 0.985 |
| pooled | [0.3, 0.4) | 27 | 7 | 285 | 0.049 [0.014, 0.116] | 0.028 | 0.881 |
| pooled | [0.4, 0.5) | 61 | 10 | 373 | 0.021 [0.000, 0.063] | 0.011 | 0.908 |
| pooled | [0.5, 0.6) | 91 | 18 | 363 | 0.121 [0.017, 0.284] | 0.000 | 0.900 |
| pooled | [0.6, 0.7) | 181 | 23 | 446 | 0.117 [0.062, 0.171] | 0.020 | 0.846 |
| pooled | [0.7, 0.8) | 234 | 26 | 615 | 0.153 [0.048, 0.316] | 0.052 | 0.817 |
| pooled | [0.8, 1.0) | 376 | 28 | 8414 | 0.170 [0.072, 0.294] | 0.011 | 0.804 |

- **Pooled over all 3 models, false reject rises from 0.7% at Rmax p95 < 0.1, through 1–5% in [0.2, 0.5), to
  12–17% at ≥ 0.5.** The lowest bin is dominated by the SOTA arms' exact dense first calls.
- **SDAR's step Rmax is bimodal** (exact calls at 0, sparse calls ≥ 0.5), so the cliff location below 0.5 cannot
  be resolved there.
- **LLaDA shows a gradual rise:** 1–5% in [0.2, 0.7), then 6.6–11% above 0.7.
- **DG.** Almost every sparse step has Rmax p95 ≥ 0.8 (false reject 0.169). The DG [0, 0.1) bin (0.083) is
  4 rejects out of 48 dense accepts on the SOTA arms' exact dense first call, the same consumer-numerics floor that
  `sota:allkept_exact` shows.

### 1.5 M2B: closed-loop trajectory distortion (free-running native stopping, same items)

| model | arm | n | acc % | Δ vs dense pp [95% CI] | N/C | N/C ÷ dense | T mean | EffKV/call | EffKV/canvas | at cap |
|---|---|---|---|---|---|---|---|---|---|---|
| SDAR | dense | 13 | 63.5 | – | 9.24 | 1.000 | 29 | 1.000 | 9.24 | 0 |
| SDAR | Primal (geo@95) | 13 | 67.3 | +3.8 [-11.5, 23.1] | 10.00 | 1.082 | 23 | 0.132 | 1.32 | 0 |
| SDAR | EM (em@95) | 13 | 69.2 | +5.8 [-9.6, 25.0] | 9.82 | 1.063 | 23 | 0.217 | 2.13 | 0 |
| SDAR | MAGE@95 | 13 | 61.7 | -1.8 [-16.5, 18.6] | 9.54 | 1.033 | 30 | 0.197 | 1.88 | 1 |
| SDAR | SparseD@95 | 13 | 58.5 | -5.0 [-25.0, 17.3] | 10.12 | 1.095 | 32 | 0.196 | 1.98 | 1 |
| SDAR | FlashBlock@95 | 13 | 50.8 | -12.7 [-27.3, 0.0] | 10.31 | 1.116 | 34 | 0.189 | 1.95 | 1 |
| SDAR | Step-dLLM@95 | 13 | 57.3 | -6.2 [-28.8, 18.1] | 9.36 | 1.013 | 23 | 0.295 | 2.76 | 0 |
| SDAR | allkept_fa4 (ctl) | 13 | 63.5 | +0.0 [0.0, 0.0] | 9.52 | 1.030 | 29 | 1.000 | 9.52 | 0 |
| SDAR | allkept_exact (ctl) | 13 | 63.5 | +0.0 [0.0, 0.0] | 9.60 | 1.039 | 29 | 1.000 | 9.60 | 0 |
| LLaDA | dense | 13 | 86.7 | – | 4.31 | 1.000 | 29 | 1.000 | 4.31 | 0 |
| LLaDA | Primal (geo@95) | 13 | 87.4 | +0.8 [-2.3, 4.6] | 3.96 | 0.920 | 29 | 0.148 | 0.59 | 0 |
| LLaDA | EM (em@95) | 13 | 86.7 | +0.0 [-4.6, 4.6] | 4.31 | 1.000 | 29 | 0.241 | 1.04 | 0 |
| LLaDA | MAGE@95 | 13 | 88.2 | +1.5 [0.0, 4.6] | 3.92 | 0.911 | 29 | 0.367 | 1.44 | 0 |
| LLaDA | SparseD@95 | 13 | 76.7 | -10.0 [-29.2, 3.1] | 4.27 | 0.991 | 29 | 0.377 | 1.61 | 0 |
| LLaDA | FlashBlock@95 | 13 | 87.4 | +0.8 [-2.3, 4.6] | 3.92 | 0.911 | 29 | 0.375 | 1.47 | 0 |
| LLaDA | Step-dLLM@95 | 13 | 72.8 | -13.8 [-36.9, 3.1] | 4.46 | 1.036 | 29 | 0.394 | 1.76 | 0 |
| LLaDA | allkept_fa4 (ctl) | 13 | 88.2 | +1.5 [0.0, 4.6] | 4.23 | 0.982 | 29 | 1.000 | 4.23 | 0 |
| LLaDA | allkept_exact (ctl) | 13 | 88.2 | +1.5 [0.0, 4.6] | 4.12 | 0.955 | 29 | 1.000 | 4.12 | 0 |
| DG | dense | 3 | 33.3 | – | 9.00 | 1.000 | 1572 | 1.000 | 9.00 | 2 |
| DG | Primal (geo, B=64) | 3 | 0.0 | -33.3 [-100.0, 0.0] | 7.70 | 0.856 | 2048 | 0.175 | 1.35 | 3 |
| DG | EM (uniform, B=64) | 3 | 0.0 | -33.3 [-100.0, 0.0] | 6.93 | 0.770 | 2048 | 0.250 | 1.73 | 3 |
| DG | MAGE@95 | 3 | 0.0 | -33.3 [-100.0, 0.0] | 13.56 | 1.506 | 2048 | 0.122 | 1.66 | 3 |
| DG | SparseD@95 | 3 | 0.0 | -33.3 [-100.0, 0.0] | 12.67 | 1.407 | 2048 | 0.131 | 1.65 | 3 |
| DG | FlashBlock@95 | 3 | 0.0 | -33.3 [-100.0, 0.0] | 24.74 | 2.749 | 2048 | 0.097 | 2.39 | 3 |
| DG | Step-dLLM@95 | 3 | 0.0 | -33.3 [-100.0, 0.0] | 18.07 | 2.008 | 2048 | 0.258 | 4.66 | 3 |
| DG | allkept_fa4 (ctl) | 3 | 33.3 | +0.0 [0.0, 0.0] | 9.00 | 1.000 | 1572 | 1.000 | 9.00 | 2 |
| DG | allkept_exact (ctl) | 3 | 33.3 | +0.0 [0.0, 0.0] | 9.83 | 1.092 | 1691 | 1.000 | 9.83 | 2 |

- **SDAR.** All sparse arms inflate N/C (1.01–1.12 × dense; Primal 1.08). Accuracy deltas are within noise at
  n = 13 (Primal +3.8 [−11.5, +23.1]). FlashBlock is the worst arm: −12.7 [−27.3, 0.0].
- **LLaDA.**
  - Primal, MAGE and FlashBlock reduce N/C (0.91–0.92 × dense) at equal accuracy.
  - SparseD (−10.0 [−29.2, +3.1]) and Step-dLLM (−13.8 [−36.9, +3.1]) lose accuracy, but their intervals cross 0.
- **DG at the 2048 cap.**
  - The SOTA arms inflate N/C strongly (1.41–2.75 × dense); Primal (0.86) and EM (0.77) do not.
  - Accuracy at this cap is uninformative: dense finishes one of 3 graphs under the cap, and every sparse arm
    reaches the cap on all 3.
- **EffKV/canvas, the KV traffic per finished canvas: Primal is the lowest on every model.**
  - SDAR 1.33, against 1.88–2.76 for SOTA.
  - LLaDA 0.59, against 1.44–1.76.
  - DG 1.35, against 1.66–4.66.

  Dense is 9.24 / 4.31 / 9.00.

### 1.6 M3: online-tensor RMS output error vs omitted mass R

Each layer-call has a per-(row, head) attention output error `e = ‖o_sparse − o_dense‖ / ‖o_dense‖` under
95%-skip selection, with omitted softmax mass R. The tables give a log-log fit of e against R, overall and by
Call-0 retained mass R0, plus rank and linear correlation of e with three candidate scores.

| model | R0 tertile | n (row, head) samples | γ (e ∝ R^γ) | R² |
|---|---|---|---|---|
| SDAR | all | 536369 | 0.877 | 0.815 |
| SDAR | low | 172863 | 1.001 | 0.954 |
| SDAR | mid | 181190 | 0.891 | 0.834 |
| SDAR | high | 182316 | 0.692 | 0.631 |
| LLaDA | all | 193204 | 0.921 | 0.915 |
| LLaDA | low | 63362 | 1.011 | 0.915 |
| LLaDA | mid | 64575 | 0.966 | 0.933 |
| LLaDA | high | 65267 | 0.859 | 0.891 |
| DG | all | 1966050 | 0.947 | 0.863 |
| DG | low | 655356 | 1.085 | 0.977 |
| DG | mid | 655362 | 1.052 | 0.854 |
| DG | high | 655332 | 0.911 | 0.713 |

| model | Spearman / Pearson: R (β=0) | R/√R0 (β=0.5) | R/R0 (β=1) | zero-active starvation β=0 | β=0.5 | β=0.75 |
|---|---|---|---|---|---|---|
| SDAR | 0.874 / 0.661 | 0.838 / 0.659 | 0.720 / 0.556 | 0.003 | 0.001 | 0.000 |
| LLaDA | 0.958 / 0.738 | 0.928 / 0.780 | 0.817 / 0.718 | 0.005 | 0.000 | 0.000 |
| DG | 0.867 / 0.776 | 0.878 / 0.811 | 0.737 / 0.720 | 0.080 | 0.045 | 0.023 |

- **The √R hypothesis is not supported.**
  - The fitted exponent is γ = 0.88 (SDAR), 0.92 (LLaDA) and 0.95 (DG), close to linear in R rather than 0.5.
  - γ declines with R0: ≈ 1.0–1.09 in the low-R0 tertile, 0.69–0.91 in the high tertile.
  - We therefore report "error is near-linear in omitted mass, sub-linear for high-R0 heads" and drop the √R
    claim.
- **The score normalization (β = 0.5) helps on DG but not on SDAR or LLaDA.**
  - R/√R0 is the best predictor on DG (Spearman 0.878 against 0.867 for raw R; Pearson 0.811 against 0.776) and
    has the best Pearson on LLaDA.
  - Raw R has the best rank correlation on SDAR (0.874 against 0.838) and LLaDA (0.958 against 0.928).
  - R/R0 (β = 1) is worst everywhere.
- **The normalization reduces head starvation.** Zero-active starvation (a head with zero optional tiles while it
  omits material mass) falls from 0.3% / 0.5% / 8.0% with raw R to 0.1% / 0.0% / 4.5% with β = 0.5, and to
  0% / 0% / 2.3% with β = 0.75.

### 1.7 M3: double heterogeneity (heads × canvas rows) and BOS-0

| model | metric | n | p10 | p50 | p90 | max |
|---|---|---|---|---|---|---|
| SDAR | R0 | 2880 | 0.328 | 0.678 | 0.946 | 1.000 |
| SDAR | p_bos | 2880 | 0.000 | 0.000 | 0.000 | 0.002 |
| SDAR | bos_share_of_tile0 | 2880 | 0.000 | 0.000 | 0.561 | 1.000 |
| SDAR | k90_tiles | 2880 | 7.900 | 70.000 | 187.000 | 345.000 |
| SDAR | head_gini_k90 | 90 | 0.330 | 0.428 | 0.547 | 0.660 |
| SDAR | k90_max_over_min_across_heads | 90 | 28.980 | 55.900 | 196.800 | 315.000 |
| LLaDA | R0 | 1040 | 0.149 | 0.450 | 0.818 | 1.000 |
| LLaDA | p_bos | 1040 | 0.000 | 0.034 | 0.289 | 0.571 |
| LLaDA | bos_share_of_tile0 | 1040 | 0.000 | 0.176 | 0.983 | 1.000 |
| LLaDA | k90_tiles | 1040 | 2.000 | 24.000 | 157.100 | 376.000 |
| LLaDA | head_gini_k90 | 65 | 0.347 | 0.545 | 0.713 | 0.761 |
| LLaDA | k90_max_over_min_across_heads | 65 | 18.759 | 74.500 | 244.400 | 277.000 |
| DG | R0 | 1280 | 0.369 | 0.725 | 0.898 | 0.998 |
| DG | p_bos | 1280 | 0.001 | 0.006 | 0.049 | 0.299 |
| DG | bos_share_of_tile0 | 1280 | 0.018 | 0.174 | 0.418 | 0.879 |
| DG | k90_tiles | 1280 | 292.900 | 462.000 | 563.100 | 613.000 |
| DG | head_gini_k90 | 80 | 0.052 | 0.098 | 0.170 | 0.203 |
| DG | k90_max_over_min_across_heads | 80 | 1.441 | 2.054 | 528.900 | 580.000 |

| model | states | row Jaccard all pairs | unmasked vs masked | masked vs masked | worst-row omitted: mean-row | Q_probe 8 | max-row | p95-row omitted: mean-row | max-row |
|---|---|---|---|---|---|---|---|---|---|
| SDAR | 60 | 0.483 | 0.439 | 0.489 | 0.337 | 0.340 | 0.325 | 0.267 | 0.271 |
| LLaDA | 40 | 0.497 | 0.459 | 0.513 | 0.196 | 0.199 | 0.190 | 0.150 | 0.151 |
| DG | 50 | 0.272 | 0.240 | 0.276 | 0.759 | 0.768 | 0.759 | 0.608 | 0.618 |

- **BOS-0 contamination is model-specific.**
  - LLaDA has a real token-0 sink: p_bos median 0.034, p90 0.29, max 0.57. BOS is a median 18% (p90 98%) of
    tile-0 mass.
  - DG's sink is small: p90 0.05.
  - SDAR has none: p_bos ≈ 0, and its tile-0 mass sits on tokens 1–63.
- **Cross-head skew is large on SDAR and LLaDA** (head Gini of k90 0.43 / 0.55; median max/min k90 across heads
  56× / 75×). DG's GLOBAL heads are diffuse and similar (Gini 0.10, median ratio 2.1×), except for rare sink heads
  (p90 ratio 529×).
- **Coexisting rows disagree.** The Jaccard of per-row top sets is 0.48 / 0.50 / 0.27, and masked and unmasked
  rows overlap least.
- **At a fixed 95%-skip budget, the row pooling barely changes the worst-row omission in this static diagnostic.**
  Max-row selection gives 0.325 / 0.190 / 0.759, mean-row 0.337 / 0.196 / 0.759, and Q_probe 0.340 / 0.199 /
  0.768. DG's worst row omits about 76% of its mass whatever the pooling: its diffuse GLOBAL attention (median k90
  ≈ 460 tiles) cannot be covered by 5% of tiles. The closed-loop M4 row-aggregation effect (§2) is larger than this
  static gap suggests.

---

## 2. Section 5: unified single-axis ablation (M4)

The stack is frozen (`fast_lse` + `FoldedSparse`, 95% skip, cap 2B), and each arm toggles exactly one axis against
`geo_full`. EffKV uses the geo weight (kept + 0.25·refresh)/eligible for every ablation arm.
`f_refresh` for `allkept_fa4` comes from the inherited Gate 2S-1 accounting (its observation calls) and has no
selection meaning.

### SDAR, RULER 32K dev26 (26/26)

| arm | axis | n | acc % | Δ vs geo_full pp [95% CI] | Δ vs allkept_fa4 pp [95% CI] | N/C | EffKV/call | EffKV/canvas | global skip | f_refresh | mean Rmax |
|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | 26 | 61.0 | -2.2 [-15.4, 8.7] | – | 11.16 | 1.000 | 11.16 | 0.000 | 0.145 | 0.000 |
| geo_full | reference | 26 | 63.1 | – | +2.2 [-8.7, 15.4] | 10.87 | 0.128 | 1.39 | 0.949 | 0.309 | 0.405 |
| ablate_r_inf | refresh_cadence | 26 | 50.6 | -12.5 [-24.0, -2.7] | -10.3 [-22.1, 2.2] | 11.27 | 0.085 | 0.96 | 0.949 | 0.135 | 0.418 |
| ablate_r_1 | refresh_cadence | 26 | 58.7 | -4.4 [-13.1, 0.8] | -2.2 [-10.7, 8.1] | 11.26 | 0.301 | 3.38 | 0.949 | 1.000 | 0.394 |
| ablate_row_mean | row_aggregation | 26 | 58.5 | -4.6 [-8.5, -1.2] | -2.4 [-14.9, 11.7] | 10.60 | 0.128 | 1.35 | 0.949 | 0.307 | 0.417 |
| ablate_row_qprobe | row_aggregation | 26 | 52.6 | -10.6 [-22.1, -1.7] | -8.4 [-15.2, -2.7] | 10.71 | 0.128 | 1.38 | 0.949 | 0.310 | 0.419 |
| ablate_uniform_em | cross_head_allocator | 26 | 60.8 | -2.4 [-11.5, 4.4] | -0.2 [-8.8, 10.4] | 10.69 | 0.129 | 1.38 | 0.949 | 0.313 | 0.389 |
| ablate_raw_r1 | normalization_beta | 26 | 63.0 | -0.1 [-3.5, 2.7] | +2.1 [-8.6, 15.1] | 11.11 | 0.128 | 1.42 | 0.949 | 0.309 | 0.408 |
| ablate_rel_r1 | normalization_beta | 26 | 58.9 | -4.2 [-12.3, 0.0] | -2.1 [-15.5, 12.9] | 10.45 | 0.128 | 1.33 | 0.949 | 0.306 | 0.407 |
| ablate_geo_nobos | bos0_separation | 26 | 63.5 | +0.4 [0.0, 1.2] | +2.6 [-8.2, 15.5] | 10.74 | 0.128 | 1.38 | 0.949 | 0.309 | 0.406 |
| geo_frozen_ref | parity_ref | 26 | 63.1 | +0.0 [0.0, 0.0] | +2.2 [-8.7, 15.4] | 10.87 | 0.128 | 1.39 | 0.949 | 0.309 | 0.405 |

### LLaDA, RULER 32K dev26 (26/26)

| arm | axis | n | acc % | Δ vs geo_full pp [95% CI] | Δ vs allkept_fa4 pp [95% CI] | N/C | EffKV/call | EffKV/canvas | global skip | f_refresh | mean Rmax |
|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | 26 | 90.3 | +1.2 [0.0, 3.1] | – | 4.08 | 1.000 | 4.08 | 0.000 | 1.000 | 0.000 |
| geo_full | reference | 26 | 89.1 | – | -1.2 [-3.1, 0.0] | 3.82 | 0.151 | 0.58 | 0.949 | 0.400 | 0.195 |
| ablate_r_inf | refresh_cadence | 26 | 89.9 | +0.8 [0.0, 1.9] | -0.4 [-1.2, 0.0] | 3.60 | 0.136 | 0.49 | 0.949 | 0.341 | 0.197 |
| ablate_r_1 | refresh_cadence | 26 | 84.9 | -4.2 [-12.7, 0.8] | -5.4 [-13.8, 0.0] | 4.06 | 0.301 | 1.22 | 0.949 | 1.000 | 0.184 |
| ablate_row_mean | row_aggregation | 26 | 89.1 | +0.0 [-1.9, 1.5] | -1.2 [-3.1, 0.0] | 3.92 | 0.147 | 0.58 | 0.949 | 0.385 | 0.200 |
| ablate_row_qprobe | row_aggregation | 26 | 88.3 | -0.8 [-2.7, 0.8] | -1.9 [-4.2, 0.0] | 3.82 | 0.150 | 0.57 | 0.949 | 0.395 | 0.200 |
| ablate_uniform_em | cross_head_allocator | 26 | 86.4 | -2.7 [-6.9, 0.0] | -3.8 [-8.5, 0.0] | 4.24 | 0.148 | 0.63 | 0.949 | 0.387 | 0.198 |
| ablate_raw_r1 | normalization_beta | 26 | 89.5 | +0.4 [0.0, 1.2] | -0.8 [-1.9, 0.0] | 3.82 | 0.148 | 0.57 | 0.949 | 0.389 | 0.198 |
| ablate_rel_r1 | normalization_beta | 26 | 88.7 | -0.4 [-2.3, 1.2] | -1.5 [-3.5, 0.0] | 4.08 | 0.149 | 0.61 | 0.949 | 0.394 | 0.199 |
| ablate_geo_nobos | bos0_separation | 26 | 87.2 | -1.9 [-5.8, 0.8] | -3.1 [-7.7, 0.0] | 3.86 | 0.149 | 0.57 | 0.949 | 0.391 | 0.196 |
| geo_frozen_ref | parity_ref | 26 | 89.1 | +0.0 [0.0, 0.0] | -1.2 [-3.1, 0.0] | 3.82 | 0.151 | 0.58 | 0.949 | 0.400 | 0.195 |

### DG, GW-45K dev15 (optional M4-DG stretch: 5 arms, B = 64, 15/15, max_tokens 32768)

| arm | axis | n | acc % | Δ vs geo_full pp [95% CI] | Δ vs allkept_fa4 pp [95% CI] | N/C | EffKV/call | EffKV/canvas | global skip | f_refresh | mean Rmax |
|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | 15 | 53.0 | +10.0 [-16.1, 36.6] | – | 14.93 | 1.000 | 14.93 | 0.000 | 0.290 | – |
| geo_full | reference | 15 | 43.0 | – | -10.0 [-36.6, 16.1] | 10.17 | 0.153 | 1.55 | 0.919 | 0.290 | – |
| ablate_r_inf | refresh_cadence | 15 | 27.5 | -15.5 [-45.9, 15.2] | -25.5 [-52.8, 1.1] | 19.61 | 0.096 | 1.89 | 0.920 | 0.065 | – |
| ablate_uniform_em | cross_head_allocator | 15 | 33.1 | -9.9 [-33.3, 13.1] | -19.9 [-46.6, 6.7] | 13.93 | 0.151 | 2.10 | 0.920 | 0.286 | – |
| ablate_geo_nobos | bos0_separation | 15 | 55.2 | +12.1 [-13.7, 37.9] | +2.1 [-25.1, 28.2] | 10.11 | 0.152 | 1.54 | 0.920 | 0.289 | – |

- **Why it ran:** SDAR + LLaDA M4 finished at 0.881 h, under the 2.4 h gate. All 15 items × 5 arms completed
  without a guard stop, by 1.959 h.
- **Accuracy is unresolved:** with GW F1 scores at n = 15, the intervals span about ±25–35 pp and no accuracy delta
  is significant.
- **Cost is resolved:**
  - Without refresh (r = ∞), N/C nearly doubles (19.6 vs 10.2, 1.93×). EffKV/canvas therefore rises 22%
    (1.89 vs 1.55) even though the per-call cost is 37% lower.
  - A uniform per-head budget raises N/C 1.37× and EffKV/canvas 35% (2.10).
- **BOS-0 separation:** removing it gives +12.1 [−13.7, +37.9] on DG, the opposite direction from LLaDA. It is
  not supported on DG accuracy.
- **Rmax:** `mean_rmax` is not recorded for DG, because the inherited DG audit accounting does not expose per-call
  Rmax. M2A gives the DG step Rmax.


### Reading of the ablation

| component (arm) | SDAR Δ vs geo_full | LLaDA Δ vs geo_full | DG Δ vs geo_full (n = 15) | reading |
|---|---|---|---|---|
| r = 4 refresh vs none (`ablate_r_inf`) | −12.5 [−24.0, −2.7] | +0.8 [0.0, +1.9] | −15.5 [−45.9, +15.2]; N/C 1.93× | **Supported** on SDAR (largest single effect) and by DG cost (EffKV/canvas +22%). Neutral on LLaDA (N/C ≈ 4, so few calls fall between refreshes). |
| r = 4 vs refresh every call (`ablate_r_1`) | −4.4 [−13.1, +0.8] | −4.2 [−12.7, +0.8] | – | r = 1 costs 2.0–2.4× EffKV/call (0.301 vs 0.128 / 0.151) and is not more accurate (both point estimates negative). **r = 4 is the better trade-off.** |
| max-row vs mean-row pooling (`ablate_row_mean`) | −4.6 [−8.5, −1.2] | +0.0 [−1.9, +1.5] | – | **Supported** on SDAR (significant); neutral on LLaDA. |
| max-row vs Q_probe 8 rows (`ablate_row_qprobe`) | −10.6 [−22.1, −1.7] | −0.8 [−2.7, +0.8] | – | **Supported** on SDAR (significant vs geo_full and vs allkept_fa4); neutral on LLaDA. |
| per-head allocation vs uniform per-head budget (`ablate_uniform_em`) | −2.4 [−11.5, +4.4] | −2.7 [−6.9, 0.0] | −9.9 [−33.3, +13.1]; N/C 1.37× | **Directional** on all 3 models (negative point estimates, no CI excludes 0). DG cost +35% EffKV/canvas. |
| β = 0.5 vs raw R1, β = 0 (`ablate_raw_r1`) | −0.1 [−3.5, +2.7] | +0.4 [0.0, +1.2] | – | **Not supported by accuracy** (indistinguishable). The case for β = 0.5 rests on M3: fewer starved heads, best predictor on DG. |
| β = 0.5 vs β = 1 (`ablate_rel_r1`) | −4.2 [−12.3, 0.0] | −0.4 [−2.3, +1.2] | – | β = 1 is directionally worse on SDAR (CI upper bound 0.0), consistent with M3, where R/R0 is the worst predictor. |
| BOS-0 separation + fold vs none (`ablate_geo_nobos`) | +0.4 [0.0, +1.2] | −1.9 [−5.8, +0.8] | +12.1 [−13.7, +37.9] | **Not supported** as a general accuracy component: no effect on SDAR (no sink), a directional benefit only on the sink model LLaDA, and the opposite direction on DG. |
| Primal 95% skip vs all-kept (`allkept_fa4`; Δ = allkept − geo_full) | −2.2 [−15.4, +8.7] | +1.2 [0.0, +3.1] | +10.0 [−16.1, +36.6] | No significant accuracy cost at EffKV/call 0.13–0.15 vs 1.0. LLaDA's interval touches 0. |

---

## 3. Integrity and limits

- C1–C5 are in `go_no_go.json`. Frozen files and the prior Gate 2 / Supervisor trees have 0 diff. The RMSNorm pin
  is active in every SDAR process, there are 0 nonfinite layer calls, and the privacy scan has 0 findings.
- Small diagnostic n. M2B and M4 accuracy intervals are wide. Several "no effect" results (for example β = 0 vs
  β = 0.5) are non-significant, not equivalence.
- M2A runs every arm on the dense teacher-forced trajectory: each arm's route history evolves along dense states,
  not along its own. M2B gives the free-running counterpart.
- The M3 row-pooling diagnostic is static: one state, a fixed 95% budget, an exact reference. M4 is the closed-loop
  test.
- Incidents (SDAR M4 OOM and resume, DG sampler install, the M4-DG output limit) are in `exploration_log.md` and
  addenda 001–002. None changed a reported numeric path, as the cross-process parity check confirms.
