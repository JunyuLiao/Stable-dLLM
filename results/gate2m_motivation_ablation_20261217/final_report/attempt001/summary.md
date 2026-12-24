# Gate 2M (D-072) summary: motivation diagnostics M1–M3 and unified component ablation M4

Verdict: **GO**. C1–C5 all pass (`go_no_go.json`). The H100 was released and verified at **1.964 h** (target
1.8–2.5 h, hard cap 4.0 h): Default compute mode, 0 MiB, 0%, 0 compute apps, 0 ECC, clocks reset.

Cohorts are exposed development cohorts only, previously examined, so all results are descriptive. No sealed
reserve or unseen Gate 2 cohort was opened.

| part | SDAR (RULER 32K dev26) | LLaDA (RULER 32K dev26) | DG (GW-45K dev15) |
|---|---|---|---|
| M1 mid-canvas drift | 5 items | 5 | 3 (cap 2048, canvases 1/2/4/8) |
| M2A forced-replay causal + M2B closed loop (6 sparse + dense + 2 all-kept controls) | 13 | 13 | 3 (cap 2048) |
| M3 online-tensor diagnostics | 5 | 5 | 3 |
| M4 unified ablation (10 arms + frozen parity reference) | 26/26 | 26/26 | M4-DG stretch: 5 arms × 15/15 (cap 32768) |

Integrity:

- `geo_full` is bit-identical to the frozen `geo:2:disc=fast@95` on 26/26 items on both SDAR and LLaDA.
- The RMSNorm pin was active in every SDAR process.
- There were 0 nonfinite layer calls.
- Frozen files and the prior Gate 2 / Supervisor trees have 0 diff.
- The privacy scan has 0 findings.

## Section 2 (motivation): what holds, and what does not

- **Dense-seed dilution holds.** SOTA dense-first calls are 10% (SDAR), 23–24% (LLaDA) and 33–41% (DG RULER) of
  calls. Primal spends 0 dense calls.
- **Mid-canvas drift holds, and is strongest on DG.**
  - The Call-0 top-5% set loses overlap: Jaccard 0.60–0.69 on SDAR / LLaDA and 0.45–0.54 on DG.
  - It keeps most of the mass on SDAR / LLaDA (recall ≥ 0.969) but not on DG (recall 0.88, worst-head p10 0.66).
  - `r = 4` refresh restores recall to 1.0 at every refresh point.
- **Closed-loop distortion runs through false rejects, not false accepts.**
  - Single-step false-accept-wrong is ≈ 0 on every model.
  - False rejects: Primal is lowest among sparse arms on SDAR (0.115 vs 0.19–0.30) and DG (0.016 vs 0.10–0.41).
    There is no separation on LLaDA (0.014–0.031 for every arm).
  - All-kept controls set a numerics floor of 0.000–0.019.
  - Pooled false reject rises from 0.7% at step Rmax p95 < 0.1 to 12–17% at ≥ 0.5.
  - Closed loop: the SOTA arms inflate DG N/C 1.4–2.7×. Primal has the lowest EffKV/canvas on all 3 models (SDAR
    1.33 / LLaDA 0.59 / DG 1.35, against 1.44–4.66 for SOTA). Accuracy deltas at n = 13 are within noise.
- **√R error scaling is NOT supported.**
  - The fitted exponent is γ = 0.88 / 0.92 / 0.95: near-linear in R, sub-linear for high-R0 heads (0.69–0.91).
  - Raw R ranks error best on SDAR / LLaDA; R/√R0 is best on DG.
  - The β = 0.5 normalization cuts zero-active head starvation (DG 8.0% → 4.5%).
- **Double heterogeneity holds on SDAR / LLaDA.**
  - Head k90 Gini is 0.43 / 0.55, with a median max/min across heads of 56× / 75×.
  - Coexisting rows disagree (top-set Jaccard 0.48 / 0.50 / 0.27).
- **BOS-0 contamination is model-specific:** a LLaDA sink (p_bos p90 0.29), small on DG (0.05), none on SDAR.

## Section 5 (unified ablation, Δ accuracy vs geo_full, paired 95% CI)

| toggled axis | SDAR | LLaDA | DG (n = 15) |
|---|---|---|---|
| no refresh (r = ∞) | **−12.5 [−24.0, −2.7]** | +0.8 [0.0, +1.9] | −15.5 [−45.9, +15.2]; N/C 1.93× |
| refresh every call (r = 1) | −4.4 [−13.1, +0.8], 2.4× EffKV | −4.2 [−12.7, +0.8], 2.0× EffKV | – |
| mean-row pooling | **−4.6 [−8.5, −1.2]** | +0.0 [−1.9, +1.5] | – |
| Q_probe 8-row pooling | **−10.6 [−22.1, −1.7]** | −0.8 [−2.7, +0.8] | – |
| uniform per-head budget | −2.4 [−11.5, +4.4] | −2.7 [−6.9, 0.0] | −9.9 [−33.3, +13.1]; N/C 1.37× |
| β = 0 (raw R1) | −0.1 [−3.5, +2.7] | +0.4 [0.0, +1.2] | – |
| β = 1 (R/R0) | −4.2 [−12.3, 0.0] | −0.4 [−2.3, +1.2] | – |
| no BOS-0 separation | +0.4 [0.0, +1.2] | −1.9 [−5.8, +0.8] | +12.1 [−13.7, +37.9] |
| all-kept control (Δ = allkept − geo) | −2.2 [−15.4, +8.7] | +1.2 [0.0, +3.1] | +10.0 [−16.1, +36.6] |

Reading:

- **Supported by significant evidence:** periodic `r = 4` refresh and max-row pooling (both on SDAR). DG supports
  refresh by cost: without it, EffKV/canvas rises 22%.
- **Directional only:** per-head allocation, with negative point estimates on all 3 models.
- **Accuracy is indistinguishable for β = 0.5 vs β = 0.** Keep β = 0.5 for its M3 starvation and DG-correlation
  rationale, not as an accuracy claim.
- **Not supported as a general accuracy component:** BOS-0 separation (SDAR none, LLaDA directional benefit, DG
  directionally opposite).
- **LLaDA RULER 32K sits near its ceiling** (89–90%), and most of its toggles are within ±3 pp.

## Incidents (all disclosed in `exploration_log.md` and `protocol/addendum_001.json` / `addendum_002.json`)

- SDAR M4 hit a CUDA OOM at item 22, caused by reference-cycle leaks. Fixed with an explicit `gc.collect()` +
  `empty_cache()` per run, then resumed. 244 completed records were kept, and parity holds across processes.
- The first DG smoke stopped on the sampler-observer guard; the observer is now installed once per process.
- M4-DG uses the production output limit, 32768. At the 2048 diagnostic cap every arm scored 0.
- M2 gained all-kept controls on all models after the LLaDA smoke exposed a dense-kernel numerics floor.

Read next: `master_motivation_ablation.md` (all tables), then the CSVs in this directory.
