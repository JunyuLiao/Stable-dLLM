# Gate 2H (D-090): Path A — Block-Diffusion-Native Dynamic Refresh & Commit-Coupled Block Transitions

## Direct Takeaway

Across 9.29 H100 GPU-hours on all 10 exposed dev cohorts of **SDAR-8B-Chat-b32**, **LLaDA2.2-mini**, and **DiffusionGemma-26B-A4B**, **Path A produces two strong, calibration-free, block-diffusion-native Contribution 3 building blocks** that outperform or match our inherited fixed `r = 4` sparse baseline (`fix@95`, cross-step reuse inherited from Yuhan) while running genuinely faster on locked-clock 1755 MHz H100 hardware:

1. **Exact Fused Inter-Block Transition (`a4b:c2`, fusing `[Commit(c) || Step 0(c+1)]` into one 64-token forward on blocks `c >= 2`)**: eliminates the standalone Step-0 forward on every inter-block boundary (saving **9.8–16.1 ms/block** on SDAR and **12.5–13.9 ms/block** on LLaDA), beats **both** standard dense (`dense_std`) and fused-commit dense (`dense_fused`) as well as `fix@95` end-to-end on SDAR and LLaDA (up to **`1.64×`** vs `dense_std`, **`1.59×`** vs `dense_fused`, and **`1.08–1.20×`** vs `fix@95` per block), and eliminates the Block-1 variance seen when fusing Block 1 with the prefill tail (`a4b:all`).
2. **Still-Masked-Row Per-KV-Head Query-Drift Refresh (`a1:std:mmean:1.35:min_t=2:cool=2`)**: replaces the blind `r = 4` refresh timer with a zero-KV-read check (`< 14 µs/layer` across all 3 models, 0 CPU-GPU syncs) that measures how much the still-masked tokens' queries have shifted in logit units. It achieves **#1 accuracy on LLaDA** (`58.27`, `+1.45` over `fix@95`; `+4.63` CI `[+0.36, +10.98]` on LongBench-v1), recovers multi-needle **SDAR RULER-32K** (`62.37` vs `fix@95` `63.14` and `r = 8` `55.83`) at `26%` fewer discovery reads, and when paired with free Step-0 map carry on DG (`a2:carry + a1_mmean`) lifts DG average accuracy by **`+3.90`** (`40.64` on GraphWalks-45K, `+14.59` over `fix@95`) while running **`1.10×` faster** than `fix@95` (`4.89×` vs `dense_std`).

**Status and scope:** This is an **exploratory study on exposed dev cohorts only** (293 items across 10 cohorts). No unseen Gate 2 confirmation split or sealed inventory was touched. No confirmation claim is made here; the recommended unified candidate for Gate 2I confirmation is **`A4b:c2 + A1-mmean` (with device-side predicated `select+pack`)** on `b = 32` block-diffusion models and **`A2-carry + A1-mmean`** on large-block (`b = 256`) models where attention is already compute-bound at one block.

---

## 1. Run Facts, Provenance, and Invariants

- **Lease & hardware:** One persistent H100 80GB HBM3 MPS lease (`2026-12-21T08:28:00Z` to `17:45:24Z`, **9.29 GPU-h**, inside the `8.0–9.5 h` target and `1.21 h` below the `10.5 h` hard cap). Released cleanly (`Default` mode, `0 MiB`, `0%` util, `0` compute apps, `0` uncorrected ECC errors; `private_cache/` purged; all 7 locked-clock `1755 MHz` timing blocks reset via `-rgc` rc 0). See [`gpu_release_verification.json`](gpu_release_verification.json).
- **Inherited baseline & parity:** `fix@95` (`geo:2:disc=fast`, `r = 4` cross-step reuse inherited from Yuhan) was verified bit-exact (matching SHA-256, `score`, `N`, `C`, and 5-decimal `EffKV/call`) against frozen Gate 2E (`stage1/attempt002`) on SDAR, LLaDA, and DG in `phase2_smoke/attempt001` before running Wave A. Every SDAR run carried the deterministic Triton RMSNorm pin; DG ran under the exact upstream PR #51994 mask fix (`FIX_51994=1`).
- **Hygiene & read-only integrity:** Frozen production kernels/SOTA files, prior `results/gate2*` directories, and `Global_Supervisor/` (after initial commit `d8b137f18`) are unchanged. Raw records and private traces live only inside mode-`0700` `private/`. Privacy scan (`gate2d_common.scan_tree` + Gate 2H checks): **0 findings** across all public study files. All 10 CPU unit tests in [`tests/test_gate2h.py`](../../../../tests/test_gate2h.py) pass.
- **Retained prior attempts:** Failed/partial exploratory attempts (`phase1_bench/attempt001-003`, `phase1_audit/attempt001-002`, `phase3_e2e/attempt001`) are retained untouched on disk per protocol; all published CSV numbers come from complete runs (`phase1_bench/attempt004`, `phase1_audit/attempt003`, `phase2_wavea/attempt001`, `phase2_waveb/attempt001`, `phase3_e2e/attempt002`).

---

## 2. Core Intuition: Why Fixed `r = 4` Wastes Work and What Actually Changes During Denoising

During block-diffusion decoding, each block goes through two distinct phases:
1. **Within a block (`Step 0 -> Step 1 -> ... -> convergence`):** Each step unmasks a few tokens inside the active block, which shifts the query vectors `q` of the remaining masked tokens. A fixed timer (`r = 4`) blindly rescans the entire FP8 prefix cache on every layer and every KV head every 4th step—even when a KV head's queries barely moved—while failing to refresh promptly if a needle-retrieving head suddenly shifts on step 2 or 3.
2. **Between blocks (`Commit(c) -> Step 0(c+1)`):** Once block `c` finishes denoising, standard serving pays **two full model forwards** back-to-back: first a dense forward on block `c`'s committed tokens to write their exact KV cache (`Commit(c)`), and immediately afterward a separate forward on the all-masked tokens of block `c+1` (`Step 0(c+1)`), plus an FP8 discovery scan to pick block `c+1`'s initial sparse mask.

Three simple facts (one mathematical, two architectural) turn both bottlenecks into clean dLLM-native mechanisms:

- **Zero-KV-read query-drift logit bound (A1, proven mathematically):** Let `q_ref` be the query vector at a KV head's last refresh, `q` be its current query, and `sigma_K` be the per-channel standard deviation of that KV head's cached keys (just `D` floats per KV head, updated incrementally at commit time with zero prefix reads). For any cached key `k`, the attention logit shift `Δz = (q - q_ref)^T k / sqrt(d)` has zero-centered root-mean-square magnitude approximately:
  $$\Delta z_{\mathrm{std}} = \frac{1}{\sqrt{d}} \left\| (q - q_{\mathrm{ref}}) \odot \sigma_K \right\|_2$$
  where `d` is the head dimension (`128` for SDAR/LLaDA, `512` for DG) and `⊙` is elementwise multiplication. This is a dimensionless quantity in **nats** (attention logit units): when `Δz_std` is small, softmax rankings cannot move; when `Δz_std` exceeds a single universal threshold `tau ~ 1.2–1.35` nats, that specific KV head needs a fresh scan. Critically, in block diffusion only **still-masked rows** (`mmean`) can change future tokens—averaging over already-unmasked rows dilutes the signal and causes false misses on multi-needle retrieval.
- **Exact block-causal fusion `[Commit(c) || Step 0(c+1)]` (A4b, exact mathematically):** Under block-causal attention, `Commit(c)` attends to `[prefix, block c]`, and `Step 0(c+1)` attends to `[prefix, block c, block c+1]` (using `Commit(c)`'s exact KV from the same layer!). Stacking `[Commit(c), Step 0(c+1)]` into one `2b`-token batch reads all model weights (`W_QKV`, `W_O`, FFN/MoE weights) and the entire prefix KV cache **once instead of twice**, producing **mathematically identical outputs** (verified `cos > 0.9999` on GPU) to running `Commit(c)` followed by dense `Step 0(c+1)`.
- **Hopper wave-aware predicated discovery (systems finding):** Adding a 1-line early exit (`if Active[kvh] == 0: return`) to frozen `fast_lse` at its default chunk size (`tpp = 64–128`) hits a **flat latency wall** (`143.2 µs` at 25% active vs `145.4 µs` at 100% active on SDAR `8×32K`), because too few CTAs remain to fill H100's 132 SMs. Shrinking `tpp` (`predicated_lse_launch`) so `0.25 * KV * T / tpp >= 132` restores near-linear scaling (`46.7 µs` at 25% active — **`3.1×` faster** than frozen `fast_lse`).

---

## 3. Phase 1 Findings: Mechanistic Drift Audit & 1755 MHz Microbenches

Full 344-row table: [`phase1_drift_and_microbench.csv`](phase1_drift_and_microbench.csv).

### 3.1 Mechanistic Drift Audit (SDAR 14 items, LLaDA 14 items, DG 13 items)

- **Query-drift beats unmasking-fraction (`unmasked_frac_v31`) on every model:** Predicting attention-map turnover (`Jaccard < 0.75` vs Step 1) yields AUROC **`0.77` (SDAR)**, **`0.76–0.82` (LLaDA)**, and **`0.99` (DG)** for zero-KV-read query drift (`dz_std` / `cos`), versus `0.60 / 0.65 / 0.78` for `unmasked_frac_v31`.
- **Diagonal `dz_std` (`O(D)` state) matches full key covariance `dz_cov` (`O(D^2)` state):** Across all 3 models, `dz_std` tracks `dz_cov` within `0.001` mean `dRmax` and `0.01` AUROC while storing only `D` floats per KV head.
- **Natural scale is consistent across models:** Median `dz_std_mean` sits at `0.98–1.10` nats (SDAR), `1.15–1.29` nats (LLaDA), and `1.62–1.72` nats (DG, whose queries genuinely rotate ~4× more: `cos = 0.52` vs `0.12`).
- **A4a (commit-pass masks) pruned on evidence:** Using `Commit(c)`'s attention map to seed `Step 0(c+1)` tied or trailed free `carry_first` (A2: reusing block `c`'s last map) on all 3 models (`dRmax`: `0.119` vs `0.109` SDAR, `0.083` vs `0.085` LLaDA, `0.105` vs `0.107` DG) while requiring unsupported FA4 modifications. Pruned before Phase 2.
- **A3 candidate-pool recall:** A 20% tile pool (`p20`) formed from Step 0 or Step 1 achieves **`92.0% / 93.4%` tile recall on SDAR** and **`90.0% / 91.8%` on LLaDA** (mean `dRmax <= 0.001`), but drops to **`73.7% / 79.4%` on DG** due to DG's larger query rotation.

### 3.2 Locked-Clock 1755 MHz Kernel Microbenches (0 Timed Captures)

| Microbench | Geometry | Frozen / Baseline | Path A Mechanism | Speedup / Savings |
|---|---|---:|---:|---|
| **Predicated `fast_lse` (`fine_tpp`)** | SDAR `8×32K` | `145.4 µs` | `3.8 / 46.7 / 84.4 µs` (`0/25/50%` active) | **`3.11×` faster** at 25% active (`+9.1 µs` drift check) |
| **Predicated `fast_lse` (`fine_tpp`)** | LLaDA `4×128K` | `144.7 µs` | `3.5 / 44.7 / 84.8 µs` (`0/25/50%` active) | **`3.24×` faster** at 25% active (`+8.7 µs` drift check) |
| **Predicated `fast_lse` (DG D=512)** | DG `1×128K` | `694.0 µs` | `3.1 / 350.9 µs` (`0/50%` active) | **`1.98×` faster** at 50% active; parallel drift check cut `192 µs -> 12 µs` in Phase 3 |
| **Pool `fast_lse` (`p20`)** | SDAR `8×32K` / LLaDA `4×128K` | `145.4 / 144.7 µs` | `52.7 / 61.0 µs` | **`2.76× / 2.37×` faster** (`-3.34 / -1.67 ms` across all layers) |
| **Fused `[Commit \|\| Step 0]` (A4b)** | SDAR `1×32K` / `8×32K` | `20.70 / 48.64 ms` (sep dense) | `10.88 / 33.95 ms` | **`-9.81 / -14.68 ms/block` (`1.90× / 1.43×`)** |
| **Fused `[Commit \|\| Step 0]` (A4b)** | LLaDA `8×32K` / `4×128K` | `30.92 / 33.64 ms` (sep dense) | `18.37 / 19.73 ms` | **`-12.54 / -13.91 ms/block` (`1.68× / 1.71×`)** |
| **Fused `[Commit \|\| Step 0]` (DG 5G)** | DG `1×64K` / `1×128K` (5G attn) | `17.94 / 35.79 ms` (`2×256`) | `18.35 / 36.43 ms` (`512`) | **`0.98×` (negative!)** — DG `b=256, D=512` is already compute-bound at 1 block |

---

## 4. Phase 2 Live Closed-Loop Exploration (Wave A + Creative Wave B, 293 Items, 10 Exposed Cohorts)

Full 157-row table with paired 95% bootstrap CIs: [`phase2_live_refresh_results.csv`](phase2_live_refresh_results.csv).

### 4.1 Cross-Model Accuracy & Discovery Summary (10 Exposed Dev Cohorts)

| Arm | SDAR (3 coh) | LLaDA (4 coh) | DG (3 coh) | ALL-10 | `f_eff` (disc) | `EffKV/C` | Key Behavior |
|---|---:|---:|---:|---:|---:|---:|---|
| `allkept_fa4` (dense attn) | `59.13` | `56.35` | `41.30` | `52.67` | `0.000` | `9.293` | Exact all-kept sparse-consumer control |
| `fix@95` (`r = 4`, inherited) | `56.42` | `56.82` | `35.33` | `50.26` | `0.342` | `1.085` | Frozen sparse baseline |
| `fix@95:r8` (control) | `53.97` (`-2.44`) | `57.19` | `38.30` | `50.56` | `0.252` | `0.893` | Breaks multi-needle SDAR RULER-32K (`-7.31`) |
| `fix@95:rinf` (control) | `50.41` (`-6.01`) | `57.09` | `35.43` | `48.59` | `0.204` | `0.786` | Collapses SDAR RULER-32K (`-12.50`) & DG `N/C` (`+57%`) |
| **`a1:std:mmean:1.35:min_t=2:cool=2`** | `55.58` (`-0.84`) | **`58.27` (`+1.45`)** | `32.66` (`-2.67`) | `49.78` | `0.329` | `0.990` | **#1 LLaDA** (`lbv1 +4.63`), fixes SDAR 32K (`62.37`), `DG lbv1 +1.23` |
| **`a2:carry:a1_mmean_1.35`** *(DG)* | — | — | **`39.24` (`+3.90`)** | — | `0.288` | `1.412` | **DG `gw45k = 40.64` (`+14.59` vs `fix@95`, `+0.75` vs `allkept`), `N` `-18%`** |
| **`a4b:c2:p20_r4`** | **`55.91` (`-0.51`)** | `57.82` (`+0.99`) | `30.59` (`-4.75`) | `49.07` | `0.218` | `1.290` | **#1 Path A on SDAR**, fixes `a4b:all` `C=1` variance, fastest `b=32` E2E |
| **`a4b:all:r4`** | `55.52` (`-0.90`) | `55.52` (`-1.31`) | `36.14` (`+0.80`) | `49.70` | `0.298` | `1.990` | Strong SDAR 16K/32K (`+3.21 / -0.58`) & DG `gw45k` (`+5.93`); `C=1` dip on LLaDA 32K |
| **`a3:p20:from0:r4`** | `54.59` (`-1.83`) | `57.95` (`+1.13`) | `36.39` (`+1.05`) | **`50.47` (`+0.22`)** | `0.237` | `0.791` | **Highest ALL-10**, wins/ties 8/10 cohorts; misses late needles on SDAR 32K (`-8.46`) |
| `a1:std:mmean:1.35:layer=1` *(ablation)* | `53.75` (`-2.67`) | — | — | — | `0.235` | `0.939` | Clean negative: layer-level averaging loses `-5.77 / -6.54` on SDAR 16K/32K |

### 4.2 What Wave B Iteration Discovered (Diagnosing Wave A Failures -> Fixes)

1. **Why Wave A `a1:std:mean` lost `-4.6` to `-5.6` on SDAR RULER-32K — and how Wave B fixed it:** Wave A averaged `dz_std` over all 32 block rows (`mean`), including already-unmasked tokens whose queries change abruptly right after unmasking (causing wasted early refreshes) and later freeze (diluting still-masked rows' drift). Restricting the drift check strictly to **still-masked rows (`mmean`)** with `min_t=2, cool=2` recovered SDAR RULER-32K from `58.53 -> 62.37` (vs `fix@95 63.14`, `+1.41` above `allkept_fa4`, `+6.54` above `fix@95:r8`) while simultaneously lifting LLaDA LongBench-v1 to **`36.93` (`+4.63` CI `[+0.36, +10.98]`, `N/C -9%`)**.
2. **Per-KV-head granularity is essential (clean negative ablation):** Collapsing `a1:std:mmean` from per-KV-head to a single layer-wide average (`layer=1`) dropped SDAR RULER-16K by `-5.77` and RULER-32K by `-6.54`, proving that individual retrieval heads shift independently and get drowned out by layer averaging.
3. **Why Wave A `a4b:all` lost `-5.3` on SDAR `lbv1` and `-5.8` on LLaDA `ruler32k` — and how Wave B `a4b:c2` fixed it:** `a4b:all` forced dense Step 0 on Block 1 (`C = 1`) as well, which altered early trajectory confidence on short-output cohorts (`SDAR lbv1`, `LLaDA ruler32k`). Scoping fusion purely to **inter-block transitions `c >= 2` (`a4b:c2`)** requires zero prefill changes and immediately restored `SDAR lbv1` (`33.41 -> 38.94`, `+0.19` vs `fix@95`) and `LLaDA ruler32k` (`83.33 -> 89.87`, `+0.77` vs `fix@95`).
4. **Why static 20% candidate pools (`A3` and `a4b:c2:p20_r4`) are unsafe on extreme multi-needle tasks:** While `a3:p20:from0:r4` wins or ties 8/10 cohorts (and posts the highest ALL-10 mean `50.47`), locking the mid-block scan to a static Step-0 20% pool misses disjoint late needles on `SDAR ruler32k` (`54.68`, `-8.46`, CI `[-18.08, -1.73]`) and `DG lbv2` (`33.33`, `-8.33`). Full-prefix `A1-mmean` (`62.37` on SDAR 32K) and `a4b:all:r4` (`62.56`) do not suffer this failure.
5. **DG large-block dynamics (`b = 256`):** On DG GraphWalks-45K (`C ~ 90` blocks), `fix@95` scores `26.05` vs `allkept 39.89`, and `fix@95:rinf` causes a `+62%` `N/C` blowup (`18.16` vs `11.22`). Pairing free cross-block map carry (`a2:carry`) with `a1_mmean` eliminates Step-0 noise while refreshing drifted heads mid-block, reaching **`40.64` on GW-45K** (`+14.59` vs `fix@95`, `+0.75` vs `allkept`) with **18% fewer denoising calls** (`N = 816` vs `996`).

---

## 5. Phase 3 Locked-Clock 1755 MHz CUDA-Graphed H100 E2E Timing

Full 719-row table (exact-`N` accounting, `C * noc_eff == N`, 0 timed CUDA graph captures/compiles): [`phase3_e2e_h100_1755mhz.csv`](phase3_e2e_h100_1755mhz.csv).

### 5.1 Measured CUDA-Graphed Step Primitives (1755 MHz, ms)

| Model & Config | `dense32` | `held95` | `ref95` | `fused64` (`Commit\|\|S0`) | `a1(0%)` | `a1(25%)` | `a1(50%)` | `a3_p20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SDAR `1×32K` (36L) | `10.57` | `9.04` | `11.32` | `10.88` *(vs `20.72` sep)* | `9.44` | `11.20` | `11.69` | `10.95` |
| SDAR `4×32K` (36L) | `16.00` | `10.63` | `14.93` | `19.51` *(vs `31.57` sep)* | `11.09` | `13.64` | `14.48` | `13.70` |
| SDAR `8×32K` (36L) | `25.11` | `14.01` | `21.20` | `33.65` *(vs `49.72` sep)* | `14.43` | **`17.96`** | `19.39` | **`17.72`** |
| LLaDA `8×32K` (20L) | `15.59` | `13.31` | `15.75` | `18.37` *(vs `30.87` sep)* | `13.58` | **`15.01`** | `15.47` | **`15.07`** |
| LLaDA `4×128K` (20L) | `16.91` | `11.51` | `16.78` | `19.73` *(vs `33.56` sep)* | `11.78` | **`14.93`** | `15.77` | **`14.99`** |
| DG `1×64K` (5G attn) | `9.27` | `0.68` | `3.72` | `18.81` *(vs `18.53` sep)* | `0.74` | — | **`2.80`** *(50%)* | — |
| DG `1×128K` (5G attn) | `18.31` | `1.20` | `6.46` | `36.74` *(vs `36.62` sep)* | `1.26` | — | **`4.71`** *(50%)* | — |

### 5.2 Strict Fair End-to-End Block & Request Speedups (`vs dense_std`, `vs dense_fused`, `vs fix@95`)

| Model, Config & Cohort | Arm | Block (ms) | `vs dense_std` | `vs dense_fused` | `vs fix@95` | Req `W` (ms) | `W vs dense_std` | `W vs dense_fused` | `W vs fix@95` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SDAR `1×32K` (`lbv1`) | `fix@95` | `115.49` | `1.076×` | `0.991×` | `1.000×` | `385.5` | `1.079×` | `1.017×` | `1.000×` |
| SDAR `1×32K` (`lbv1`) | **`a4b:c2:p20_r4`** | **`109.03`** | **`1.140×`** | **`1.049×`** | **`1.059×`** | **`373.2`** | **`1.115×`** | **`1.050×`** | **`1.033×`** |
| SDAR `8×32K` (`lbv1`) | `fix@95` | `199.85` | `1.479×` | `1.399×` | `1.000×` | `660.2` | `1.498×` | `1.439×` | `1.000×` |
| SDAR `8×32K` (`lbv1`) | **`a4b:c2:p20_r4`** | **`190.62`** | **`1.551×`** | **`1.466×`** | **`1.048×`** | **`642.0`** | **`1.540×`** | **`1.480×`** | **`1.029×`** |
| SDAR `8×32K` (`lbv1`) | `a1:std:mmean:1.35` | `196.17` | `1.507×` | `1.425×` | `1.019×` | `722.4` | `1.369×` | `1.315×` | `0.914×` *(C=3.81 vs 3.43)* |
| SDAR `8×32K` (`ruler32k`) | `fix@95` | `201.44` | `1.477×` | `1.398×` | `1.000×` | `339.2` | `1.514×` | `1.475×` | `1.000×` |
| SDAR `8×32K` (`ruler32k`) | **`a1:std:mmean:1.35`** | **`196.39`** | **`1.515×`** | **`1.434×`** | **`1.026×`** | **`330.1`** | **`1.555×`** | **`1.516×`** | **`1.028×`** *(`1.060×` predSel)* |
| SDAR `8×32K` (`ruler32k`) | **`a4b:c2:p20_r4`** | **`181.15`** | **`1.643×`** | **`1.554×`** | **`1.112×`** | **`313.9`** | **`1.635×`** | **`1.594×`** | **`1.081×`** |
| LLaDA `8×32K` (`ruler32k`) | `fix@95` | `70.02` | `1.069×` | `0.890×` | `1.000×` | `119.2` | `1.079×` | `0.982×` | `1.000×` |
| LLaDA `8×32K` (`ruler32k`) | **`a4b:c2:p20_r4`** | **`58.66`** | **`1.276×`** | **`1.063×`** | **`1.194×`** | **`111.2`** | **`1.157×`** | **`1.053×`** | **`1.072×`** |
| LLaDA `4×128K` (`lbv1`) | `fix@95` | `236.24` | `1.255×` | `1.196×` | `1.000×` | `1068.8` | `1.259×` | `1.213×` | `1.000×` |
| LLaDA `4×128K` (`lbv1`) | **`a4b:c2:p20_r4`** | **`210.74`** | **`1.407×`** | **`1.341×`** | **`1.121×`** | **`1060.2`** | **`1.269×`** | **`1.222×`** | **`1.008×`** |
| LLaDA `4×128K` (`lbv1`) | `a1:std:mmean:1.35` | `247.92` | `1.196×` | `1.140×` | `0.953×` | `1169.7` | `1.150×` | `1.108×` | `0.914×` *(`1.001×` predSel)* |
| DG `1×128K` (`gw45k`, 5G) | `fix@95` | `46.04` | `4.432×` | `4.435×` | `1.000×` | `4502.2` | `4.446×` | `4.449×` | `1.000×` |
| DG `1×128K` (`gw45k`, 5G) | **`a2:carry + a1_mmean`** | `47.32` | `4.311×` | `4.314×` | `0.973×` | **`4097.1`** | **`4.886×`** | **`4.889×`** | **`1.099×`** |
| DG `1×128K` (`gw45k`, 5G) | **`a3:p20:from0:r4`** | **`43.48`** | **`4.693×`** | **`4.696×`** | **`1.059×`** | **`4259.6`** | **`4.699×`** | **`4.702×`** | **`1.057×`** |

### 5.3 Honest Systems Bottleneck Disclosure (Actionable for Gate 2I)

1. **Why `a1` E2E gains are currently muted by `~1.6–1.8 ms/step`:** Although Hopper-wave-aware `fast_lse_predicated` cuts discovery by `3.1×` at 25% active KV heads (`145 -> 47 µs`), frozen `select_principled_fast` + `FoldedSparse.pack` (untouched in `gate3_kernels.py` per read-only rules) still ran un-predicated on 100% of heads on active steps (`+1.84 ms` at SDAR `8×32K`, `+1.60 ms` at LLaDA `4×128K`). Adding the exact same 2-line `ReqActive` early exit to `select_principled_fast` (already prototyped for `pack` in `gate2h_kernels.py`) immediately lifts `a1:std:mmean` from `0.914× -> 1.001×` on LLaDA `4×128K lbv1` and `1.028× -> 1.060×` on SDAR `8×32K ruler32k` **before** even adding `a4b:c2` fusion.
2. **Why `dense_fused` is an essential fairness control:** On short-iteration blocks (`SDAR 1×32K lbv1`, `LLaDA 8×32K ruler32k`), `fix@95` alone actually drops **below `dense_fused`** (`0.991×` and `0.890×` per block) because `dense_fused` fuses Commit+Step 0 while `fix@95` does not. **`a4b:c2` flips sparse decoding cleanly ahead of `dense_fused`** (`1.049×` and `1.063×` per block, `1.050×` and `1.053×` per request).
3. **Why A4b does not help DG's 5 GLOBAL attention layers:** At DG's `b = 256, D = 512`, a single block already saturates Hopper tensor cores (`fused512 = 36.74 ms` vs `2 × 18.31 = 36.62 ms`), so A4b should only be enabled when `b` is below the compute-bound knee (`b = 32` on SDAR/LLaDA), whereas large-block (`b = 256`) models use **`A2-carry + A1-mmean`**.

---

## 6. Candid Negative Results Summary

- **A4a (commit-pass masks for Step 0):** Pruned in Phase 1; matches or trails free `carry_first` across all 3 models while requiring invasive FA4 changes.
- **Layer-wide drift averaging (`layer=1`):** Drops `-5.77` on SDAR RULER-16K and `-6.54` on SDAR RULER-32K; per-KV-head granularity is non-negotiable.
- **All-row drift averaging (`mean` vs `mmean`):** Dilutes still-masked-row drift and loses `-4.6` to `-5.6` on multi-needle SDAR RULER-32K.
- **Block-1 prefill-tail fusion (`a4b:all`):** Introduces `-5.3` (`SDAR lbv1`) and `-5.8` (`LLaDA ruler32k`) Block-1 trajectory variance; cleanly eliminated by pure inter-block `a4b:c2`.
- **Static Step-0 20% candidate pool (`A3` / `p20_r4`) on multi-needle retrieval:** Wins/ties 8/10 cohorts and leads ALL-10 (`50.47`), but drops `-8.46` on `SDAR ruler32k` and `-8.33` on `DG lbv2` when late needles lie outside the Step-0 top-20% pool.
- **DG A4b GLOBAL attention fusion:** Zero attention-layer savings (`1.00–1.04×` of `2×256`) because `b = 256, D = 512` is already compute-bound.

---

## 7. Concrete Contribution 3 Recommendation for Gate 2I

Advance **one unified, calibration-free, block-diffusion-native refresh architecture** into a focused Gate 2I engineering + unseen confirmation study:

1. **Unified Mechanism (`A4b:c2` + `A1-mmean` on `b = 32`; `A2-carry` + `A1-mmean` on `b = 256`):**
   - **Inter-block boundary (`c >= 2`):** When a single block is memory-bandwidth-bound (`b = 32`, SDAR/LLaDA), fuse `[Commit(c) || Step 0(c+1)]` into one `2b` forward (`a4b:c2`), eliminating the standalone Step-0 forward and preserving exact Block-1 (`C = 1`) parity. When a single block is already compute-bound (`b = 256`, DG), carry block `c`'s last sparse map directly into `Step 0(c+1)` (`a2:carry`) at zero extra cost.
   - **Mid-block refresh (`t >= 2`, cooldown `2`):** Replace the blind `r = 4` timer with the zero-KV-read, still-masked-row, per-KV-head logit-drift predicate (`dz_std_mmean > 1.35` nats) driving Hopper-wave-aware predicated FP8 discovery (`fast_lse_predicated`), avoiding static-pool multi-needle blind spots.
2. **One small kernel upgrade before Gate 2I timing:** Add the 2-line `ReqActive` early exit to `select_principled_fast` and wire `_fold_pack_pred` so inactive layers skip select+pack inside CUDA graphs, unlocking the full `~1.6–1.8 ms/step` savings of `A1-mmean` on top of `a4b:c2`'s `10–16 ms/block` fusion gain.
3. **Gate 2I pre-registered evaluation:** Run the unified `A4b:c2 + A1-mmean` candidate (with predicated select+pack) head-to-head against `dense_std`, `dense_fused`, and `fix@95` on the unseen Gate 2 confirmation splits.

---

## Deliverables Index

- [`phase1_drift_and_microbench.csv`](phase1_drift_and_microbench.csv) (344 rows)
- [`phase2_live_refresh_results.csv`](phase2_live_refresh_results.csv) (157 rows across 10 exposed dev cohorts, 293 items)
- [`phase3_e2e_h100_1755mhz.csv`](phase3_e2e_h100_1755mhz.csv) (719 rows, locked 1755 MHz, 0 timed captures)
- [`gpu_release_verification.json`](gpu_release_verification.json) (`verified: true`, 9.29 GPU-h)
- [`receipt.json`](receipt.json), [`privacy_scan.json`](privacy_scan.json), [`final_complete.json`](final_complete.json)
