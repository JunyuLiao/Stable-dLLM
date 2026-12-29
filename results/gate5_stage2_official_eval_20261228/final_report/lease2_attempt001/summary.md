# Gate 5 Stage 2 — Lease 2 (`DiffusionGemma-26B-A4B`: `MATH-500` + `LongBench-v1`)

- **Host / GPU:** `mpk` | `NVIDIA H100 80GB HBM3` (`GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba`)
- **Branch / Parent:** `mpk/gate5-stage2-lease2` from `bbee47571` (`pushed: false`)
- **Runtime Mode:** `exclusive_mps` | **Matched Backbone:** `FULL (vllm)` + `PIECEWISE (vllm)` (`FIX_51994=1`, `FA4_LOCAL_FIX=1`, `fix_softmax_blocks`, `layers='vllm'`)
- **GPU Hours:** `13.2708 GPU-hrs` (Target `10.5–12.0 h`, Soft cutoff `12.5 h`, Hard cap `13.5 h`)
- **Scope:** 100% unfiltered official `MATH-500` (`500` items, `enable_thinking=True`, `cap=16384`, `math_verify`) + 100% unfiltered 16-task English+Code `LongBench-v1` (`3,750` items, frozen Stage 1B `chat_no_prefill`, official `dataset2maxlen.json` caps & `metrics.py`).

## 1. Bit-Exact `FULL (vllm)` vs `PIECEWISE (vllm)` Parity Gate

- **`dg_math500` (10 items):** `10/10` bit-exact SHA-256 hashes, `10/10` identical scores (`max |Δ| = 0.0`).
- **`dg_longbench_v1` (10 items):** `10/10` bit-exact SHA-256 hashes, `10/10` identical scores (`max |Δ| = 0.0`).
- **Verdict:** **PASS (100% bit-exact matched backbone)**

## 2. Panel D2 — Official Unfiltered `MATH-500` (`n = 500`, `enable_thinking=True`, `cap = 16384`)

| Arm | Mode | Acc (%) | `Δ vs Dense` (95% Paired CI, Holm `p`) | Phys Skip (%) | `EffKV/Call` | `EffKV/Canvas` | `N` | `N/C` | `T` | Empty (%) | Cap-Hit (%) | Wall (m) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | FULL | **95.20** | — | 0.00 | 1.0000 | 9.582 | 85.6 | 9.58 | 1903.8 | 1.00 | 0.00 | 15.4 |
| `a2:carry:r4@50` | FULL | **95.00** | `-0.20` (`[-2.20, +1.80]`, p=1.0000) | 48.23 | 0.5744 | 5.706 | 89.5 | 9.93 | 1921.2 | 0.80 | 0.20 | 15.7 |
| `sota:mage@paper_k512_d5` | PIECEWISE | **94.60** | `-0.60` (`[-2.60, +1.40]`, p=1.0000) | 12.35 | 0.3893 | 4.345 | 107.9 | 11.16 | 2098.5 | 1.20 | 1.00 | 29.6 |
| `sota:sparse_d@paper_short` | PIECEWISE | **95.80** | `+0.60` (`[-1.40, +2.60]`, p=1.0000) | 15.33 | 0.7106 | 6.881 | 90.3 | 9.68 | 2007.1 | 0.20 | 0.00 | 26.9 |
| `sota:step_dllm@paper_short` | PIECEWISE | **95.60** | `+0.40` (`[-1.20, +2.00]`, p=1.0000) | 9.12 | 0.7908 | 9.007 | 107.2 | 11.39 | 2029.4 | 1.40 | 1.00 | 38.0 |
| `sota:flashblock@tau2` | PIECEWISE | **95.80** | `+0.60` (`[-1.00, +2.20]`, p=1.0000) | 0.00 | 1.0000 | 9.989 | 91.4 | 9.99 | 1959.8 | 0.60 | 0.20 | 30.4 |
| `sota:risa@paper_def` | PIECEWISE | **94.20** | `-1.00` (`[-3.00, +0.80]`, p=1.0000) | 4.44 | 0.7588 | 7.410 | 87.3 | 9.77 | 1913.2 | 0.20 | 0.20 | 25.9 |
| `sota:blasst@paper_cal50` | PIECEWISE | **95.60** | `+0.40` (`[-1.40, +2.20]`, p=1.0000) | 0.00 | 0.6984 | 6.977 | 94.8 | 9.99 | 2039.8 | 0.80 | 0.60 | 28.4 |

### `MATH-500` Accuracy by Difficulty Level (Levels 1–5)

| Arm | L1 (43) | L2 (90) | L3 (105) | L4 (128) | L5 (134) | All (500) |
|---|---:|---:|---:|---:|---:|---:|
| `native_dense` | 97.67 | 100.00 | 97.14 | 94.53 | 90.30 | **95.20** |
| `a2:carry:r4@50` | 97.67 | 98.89 | 97.14 | 92.19 | 92.54 | **95.00** |
| `sota:mage@paper_k512_d5` | 95.35 | 100.00 | 98.10 | 93.75 | 88.81 | **94.60** |
| `sota:sparse_d@paper_short` | 97.67 | 98.89 | 99.05 | 94.53 | 91.79 | **95.80** |
| `sota:step_dllm@paper_short` | 97.67 | 98.89 | 99.05 | 93.75 | 91.79 | **95.60** |
| `sota:flashblock@tau2` | 97.67 | 100.00 | 98.10 | 94.53 | 91.79 | **95.80** |
| `sota:risa@paper_def` | 97.67 | 100.00 | 95.24 | 95.31 | 87.31 | **94.20** |
| `sota:blasst@paper_cal50` | 97.67 | 98.89 | 99.05 | 95.31 | 90.30 | **95.60** |

## 3. Panel D1 — Official Unfiltered 16-Task English+Code `LongBench-v1` (`n = 3,750`, `chat_no_prefill`)

Primary headline metric is the official **16-task equal-task macro average** (micro 3,750-item average also reported).

| Arm | Mode | Macro-16 | Micro-3750 | `Δ Macro-16 vs Dense` (95% Stratified CI, Holm `p`) | Phys Skip (%) | `EffKV/Call` | `EffKV/Canvas` | `N` | `N/C` | `T` | Empty (%) | Cap-Hit (%) | Wall (m) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | FULL | **47.78** | 47.12 | — | 0.00 | 1.0000 | 5.467 | 11.5 | 5.47 | 83.2 | 0.00 | 33.23 | 38.1 |
| `allkept_fa4` | FULL | **47.78** | 47.12 | `+0.00` (`[+0.00, +0.00]`, p=1.0000) | 0.00 | 1.0000 | 5.467 | 11.5 | 5.47 | 83.2 | 0.00 | 33.23 | 37.9 |
| `a2:carry:r4@95` | FULL | **48.43** | 48.54 | `+0.66` (`[+0.24, +1.08]`, p=0.0128) | 83.98 | 0.2235 | 1.238 | 11.7 | 5.54 | 82.1 | 0.00 | 31.23 | 37.7 |
| `a2:carry:r4@90` | FULL | **48.53** | 48.57 | `+0.75` (`[+0.32, +1.17]`, p=0.0040) | 82.64 | 0.2370 | 1.304 | 11.6 | 5.50 | 82.2 | 0.00 | 31.47 | 37.2 |
| `a2:carry:r4@85` | FULL | **48.52** | 48.57 | `+0.74` (`[+0.33, +1.16]`, p=0.0054) | 79.65 | 0.2667 | 1.467 | 11.6 | 5.50 | 82.3 | 0.00 | 31.71 | 37.0 |
| `sota:mage@paper_k1024_d5` | PIECEWISE | **47.76** | 47.10 | `-0.02` (`[-0.35, +0.30]`, p=1.0000) | 10.20 | 0.4279 | 2.507 | 12.3 | 5.86 | 82.7 | 0.00 | 32.32 | 56.5 |
| `sota:sparse_d@paper_r30` | PIECEWISE | **47.70** | 47.12 | `-0.07` (`[-0.39, +0.25]`, p=1.0000) | 55.94 | 0.4385 | 2.599 | 12.5 | 5.93 | 82.2 | 0.00 | 31.76 | 57.4 |
| `sota:step_dllm@paper_d4` | PIECEWISE | **47.51** | 46.84 | `-0.27` (`[-0.64, +0.10]`, p=0.8652) | 31.99 | 0.5321 | 3.312 | 13.1 | 6.22 | 80.9 | 0.00 | 30.99 | 64.9 |
| `sota:flashblock@tau2` | PIECEWISE | **47.75** | 47.01 | `-0.03` (`[-0.34, +0.28]`, p=1.0000) | 0.00 | 1.0000 | 5.477 | 11.5 | 5.48 | 83.2 | 0.00 | 33.28 | 62.5 |
| `sota:risa@paper_def` | PIECEWISE | **47.84** | 47.27 | `+0.06` (`[-0.24, +0.35]`, p=1.0000) | 14.46 | 0.5764 | 3.187 | 11.6 | 5.53 | 82.4 | 0.00 | 32.16 | 53.3 |
| `sota:blasst@paper_cal70` | PIECEWISE | **48.35** | 48.51 | `+0.58` (`[+0.19, +0.98]`, p=0.0448) | 0.00 | 0.5919 | 3.116 | 11.1 | 5.27 | 81.8 | 0.00 | 30.11 | 53.9 |

### `LongBench-v1` 6-Category Breakdown (Equal-Task Category Means)

| Arm | Single-Doc QA | Multi-Doc QA | Summarization | Few-Shot Learning | Synthetic | Code | Macro-16 |
|---| ---:| ---:| ---:| ---:| ---:| ---:| ---:|
| `native_dense` | 43.17 | 55.53 | 25.46 | 67.79 | 50.00 | 44.31 | **47.78** |
| `allkept_fa4` | 43.17 | 55.53 | 25.46 | 67.79 | 50.00 | 44.31 | **47.78** |
| `a2:carry:r4@95` | 43.58 | 54.14 | 25.63 | 68.11 | 50.50 | 49.76 | **48.43** |
| `a2:carry:r4@90` | 43.48 | 54.78 | 25.56 | 68.14 | 50.83 | 49.44 | **48.53** |
| `a2:carry:r4@85` | 43.26 | 55.06 | 25.51 | 68.30 | 50.50 | 49.47 | **48.52** |
| `sota:mage@paper_k1024_d5` | 42.97 | 54.76 | 25.50 | 68.63 | 50.00 | 44.25 | **47.76** |
| `sota:sparse_d@paper_r30` | 42.93 | 54.60 | 25.45 | 68.23 | 50.17 | 44.65 | **47.70** |
| `sota:step_dllm@paper_d4` | 42.97 | 53.83 | 25.76 | 68.19 | 50.00 | 43.93 | **47.51** |
| `sota:flashblock@tau2` | 43.72 | 54.41 | 25.61 | 68.28 | 50.08 | 43.85 | **47.75** |
| `sota:risa@paper_def` | 43.18 | 54.90 | 25.40 | 68.29 | 50.17 | 44.88 | **47.84** |
| `sota:blasst@paper_cal70` | 43.16 | 54.97 | 25.28 | 67.69 | 50.25 | 49.92 | **48.35** |

## 4. Honest Pareto & Audit Notes

- **Consumer Disclosure:** `native_dense`, `allkept_fa4`, and `a2:carry:r4@*` execute on the matched `FULL (vllm)` FA4 path (`layers='vllm'`, `0` timed captures); the 6 published SOTA baselines execute on the bit-exact matched `PIECEWISE (vllm)` backbone (`CountedSotaRoute` exact FP32 consumer over each paper's exact read set; wall times of SOTA arms are algorithmic emulation times and not kernel-speed claims).
- **Physical Skip Accounting:** For `BLASST`, QK^T reads every KV tile so tile-level `Phys Skip = 0.00%`; its V-skip is fully credited in `EffKV/Call` (`0.5 * K + 0.5 * V`) and `native_v_row_skip_pct` in `lease2_headline_table.csv`.
- **Matched-Backbone Fairness:** All arms ran sequentially on one host (`mpk`, `GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba`) with identical seeds, prompts, output caps, official scorers, and verified `10/10` bit-exact `FULL (vllm) == PIECEWISE (vllm)` parity on both cohorts.
- **Scope & Sealed Reserves:** Zero touches to sealed reserves (`AIME26`, `RULER-4K seed 20261215`, `GW-45K parents`), frozen prior files, or out-of-scope benchmarks (`LiveCodeBench`, `RULER`, `GraphWalks`, `AIME`, `LongBench-v2`, `HumanEval`, `SDAR`, `LLaDA`).
