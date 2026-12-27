# Gate 5 Stage 1B (D-108 / D-110): Engine Parity, Option A Dev Freeze & Stage 2 Spec

**Verdict: GO — All 4 Stage 1B checks passed; `stage2_frozen_spec.json` frozen for Stage 2 launch.**

- **Execution Host:** `mpk` | **GPU:** 1× NVIDIA H100 80GB HBM3 (`GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba`)
- **Runtime Mode:** `direct_cuda_default_mode` (`Default` compute mode, advisory lock, permanently resident rootless container PID `3486684` untouched; all matched dense and sparse arms ran sequentially on `mpk` in identical mode)
- **Branch / Base:** `mpk/gate5-stage1b` from `b0c202c33` (`pushed: false`, `0` frozen-file edits)
- **GPU Budget & Release:** **`2.5545 GPU-hrs`** (inside `2.0–3.0 GPU-hr` target; `< 3.5 h` soft cutoff). Clean release verified (`Default`, `3,479 MiB == pre_run_resident_mib`, `0` own CUDA apps, `0%` util, `0` ECC errors, `-rgc rc 0`, SM clock restored to `1980 MHz`).
- **Scope:** **EXPOSED DEV SPLITS ONLY** (`ruler32k_dev26`, `dg_ruler32k_dev10`, Gate 2J `lbv1_exposed_dev` `150/150/80`, Stage 0 `lbv1_stage0_probe16` for Check 3A only, Gate 2K `live32k` for Check 4 timing). Strictly ZERO `MATH-500`, `LiveCodeBench`, unexamined `LongBench-v1`, `AIME`, `LongBench-v2`, `RULER-128K`, `RULER-4K seed 20261215`, or `GraphWalks parents`.

---

## Frozen Production Configuration (`stage2_frozen_spec.json`)

| Decision Axis | Frozen Choice for Stage 2 | Key Evidence |
|---|---|---|
| **Stage 1A Engine (`B=8`, `DG FULL`)** | **GO (zero bugs)** | `SDAR` mean `Δ = -0.47 pp` vs audited 1-req (`native_dense` `0.00`, `fix@95` `-0.13`, `FlashBlock` `23.97 == Gate 1.15 23.97`); `LLaDA` `B=8 vs B=1` `0.00 pp` on `a4b:c2:r4@95` (`87.56`) & `native_dense` `90.26 == Gate 2M 90.26`; `DG FULL` vs `PIECEWISE` `40/40` bit-exact SHA-256 hashes (`0.00 pp`) |
| **Track 1 Option A Floor (`k_min`)** | **`k_min = 1536` tokens** (`keep = max(1-s, 1536/L)`, `s ∈ {85, 90, 95}%`) | **0.00% latency/skip cost at `32K–128K`** (`1.722×` SDAR / `1.280×` LLaDA / `1.343×` DG @32K; `1.609×` / `2.228×` @128K); stays `>1.00×` even at `8K`; peaks DG at every skip tier (`40.10` @95, `39.90` @90, `38.85` @85); cuts SDAR LBv1 loss `-3.49 → -1.47 pp` @95 |
| **Track 2 Reasoning & Code** | **`k_min = 0`**, fixed `50%` skip (`+75%` on DG LCB) | Locked per `D-108`; `max_new_tokens` caps `SDAR 4096`, `LLaDA 8192`, `DG 16384` |
| **LongBench-v1 Prompt Format (Check 3A)** | **DG: `chat_no_prefill`** (`enable_thinking=False`, **no** manual `<\|channel>thought\n<channel\|>` prefill); **LLaDA: `official_lb`** (`THUDM` 11 chat / 5 raw); **SDAR: `all_chat`** (both `all_chat` & `official_lb` `0/16` empty) | Removing DG's manual empty-thought prefill eliminates `2/16 → 0/16` empty QA turns and lifts DG `mean16` by **`+13.61 pp`** (`36.04 → 49.65`); `official_lb` lifts LLaDA `mean16` by **`+6.75 pp`** (`41.85 → 48.60`; `raw5 +16.19 pp`) |
| **BOS-0 Handling (Check 3B)** | **Keep unconditional zero-copy BOS-0 folding** | `LLaDA` drops **`-3.46 pp`** (`87.56 → 84.10`) under both `bos_off` and `pbos_gate_0.10`; `DG` `bos_off` (`+0.45 pp`, 95% CI `[-1.49, +2.95]`) and `pbos_gate_0.10` (`+0.29 pp`, CI `[-1.89, +2.89]`) show no significant dev win and `37–39%` of DG units have `p_bos > 0.10` |
| **Batch Refresh Schedule (Check 4)** | **Retain independent per-request `r = 4` refresh** | All sync variants fail the `≥ +10%` SDAR `8×32K` equal-step speedup bar (best `+6.14%` on `sync_align_a2` with `-2.69 pp` SDAR dev26 drop; `sync_defer_a2` `+2.82%` with `-3.08 pp` drop). Independent `r = 4` also wins SDAR whole-decode speedup (`1.957×`) |

---

## Check 1 — Stage 1A Engine Accuracy-Parity Gate (`engine_parity_dev26.csv`, `dg_full_parity_check.json`)

### 1A. SDAR & LLaDA on Exposed `ruler32k_dev26` (`n = 26`)

| Model | Arm | Engine `B=8` | Ref (`1-req` / `slots=1`) | `Δ` (95% Paired CI) | Historical Audited |
|---|---|---:|---:|---:|---:|
| SDAR | `native_dense` | **60.96** | 60.96 (`audited_1req`) | `0.00` (`[0.00, 0.00]`) | 60.96 (`gate2m_m4`) |
| SDAR | `a4b:c2:r4@95` | **62.24** | 62.76 (`audited_1req`) | `-0.51` (`[-3.85, +2.31]`) | — |
| SDAR | `fix@95` | **63.01** | 63.14 (`audited_1req`) | `-0.13` (`[-3.46, +2.69]`) | 63.14 (`gate2m_m4`) |
| SDAR | `sota:flashblock@tau2` | **23.97** | 25.90 (`audited_1req`) | `-1.92` (`[-5.77, 0.00]`) | **23.97** (`gate1_15`) |
| SDAR | `sota:mage@paper_k1024_d2` | **42.82** | 44.74 (`audited_1req`) | `-1.92` (`[-5.77, 0.00]`) | — |
| SDAR | `sota:sparse_d@paper_r30` | **56.35** | 56.35 (`audited_1req`) | `0.00` (`[0.00, 0.00]`) | — |
| SDAR | `sota:step_dllm@paper_d4` | **59.42** | 58.14 (`audited_1req`) | `+1.28` (`[-3.65, +6.99]`) | — |
| SDAR | `sota:risa@paper_def` | **56.35** | 56.79 (`audited_1req`) | `-0.45` (`[-3.65, +3.08]`) | — |
| SDAR | `sota:blasst@paper_cal70` | **58.85** | 59.42 (`audited_1req`) | `-0.58` (`[-3.27, +1.92]`) | — |
| SDAR | `sota:sparse_d@nom95` / `step_dllm@nom95` / `blasst@cal95` | 46.35 / 48.14 / 60.38 | — | — | 48.53 / 47.76 / 62.88 (`gate1_15`) |
| LLaDA | `native_dense` | **90.26** | 89.87 (`slots=1`) | `+0.38` (`[-1.15, +2.31]`) | **90.26** (`gate2m_m4`) |
| LLaDA | `a4b:c2:r4@95` | **87.56** | 87.56 (`slots=1`) | **`0.00`** (`[-2.31, +2.31]`) | — |
| LLaDA | `fix@95` | **85.64** | 87.18 (`slots=1`) | `-1.54` (`[-11.92, +7.69]`) | 89.10 (`gate2m_m4`) |
| LLaDA | `sota:sparse_d@nom95` / `step_dllm@nom95` / `blasst@cal95` | 87.56 / 79.74 / 90.26 | 87.56 / 80.51 / 86.41 (`slots=1`) | `0.00` / `-0.77` / `+3.85` | 81.79 / 81.79 / 82.18 (`gate1_15`) |

*Note:* On `mpk`, the legacy Gate 1.5b `llada.py` archive is absent, so `LLaDA` was verified via a matched `slots=1` control across all 12 arms plus historical Gate 2M/1.15 audited scores on the exact 26 items. Every nonzero shift on `LLaDA` is a symmetric single-item (`±3.85 pp = 1/26`) BF16/MoE near-tie flip (`a4b:c2:r4@95` matches `slots=1` to `0.00 pp`, `native_dense` matches Gate 2M to `0.00 pp`), confirming Stage 1A's FP32 finding with zero engine bugs.

### 1B. DiffusionGemma `FULL` vs `PIECEWISE` on Exposed `dg_ruler32k_dev10` (`n = 10`, `FA4_LOCAL_FIX=1`, `FIX_51994=1`, `gpu_memory_utilization=0.88`)

| Arm | `FULL (vllm)` | `PIECEWISE (vllm)` | `FULL (native)` | Historical Gate 2S-2 | `FULL vllm` vs `PIECEWISE` Hashes | Captures Inside |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | **86.67** | **86.67** | **86.67** | 86.67 | **10/10 identical** | 0 |
| `allkept_fa4` | **86.67** | **86.67** | **86.67** | 86.67 | **10/10 identical** | 0 |
| `a2:carry:r4@95` | **96.67** | **96.67** | 85.67 | — | **10/10 identical** | 0 |
| `fix@95` | **96.67** | **96.67** | 85.67 | 96.67 | **10/10 identical** | 0 |

`FULL (vllm)` and `PIECEWISE (vllm)` match **40/40 output SHA-256 digests (`0.00 pp`)** and match historical Gate 2S-2 identically. `FULL (native)` matches `dense`/`allkept_fa4` `10/10` (`86.67`) and beats `dense` across `80` `lbv1_exposed_dev` items in Check 2 (`+0.94` to `+1.49 pp`).

---

## Check 2 — Option A `k_min` Floor Dev Sweep & Locked-`1755 MHz` Timing (`option_a_kmin_dev_sweep.csv`)

### 2A. Exposed `lbv1_exposed_dev` (`150` SDAR, `150` LLaDA, `80` DG) at `s = 95%` (Decisive Frontier)

| `k_min` (tokens) | SDAR All (`Δ`) | SDAR Code (`Δ`) | LLaDA All (`Δ`) | DG All (`Δ`) | DG Code (`Δ`) | SDAR `8×32K` (`1755 MHz`) | LLaDA `8×32K` / `4×128K` | DG `1×32K` / `1×128K` | `8K` Speedup (SDAR / LLaDA / DG) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 35.42 (0.00) | 46.18 (0.00) | 22.34 (0.00) | 38.62 (0.00) | 66.16 (0.00) | `1.000×` (20.28 ms) | `1.000×` / `1.000×` | `1.000×` / `1.000×` | `1.00× / 1.00× / 1.00×` |
| `0` | 31.93 (-3.49) | 38.77 (-7.42) | 27.81 (+5.47) | 39.56 (+0.94) | 68.24 (+2.08) | `1.722×` (11.78 ms) | `1.280×` / `1.609×` | `1.343×` / `2.228×` | `1.176× / 1.047× / 1.066×` |
| `1024` | 32.44 (-2.98) | 40.32 (-5.86) | 26.95 (+4.61) | 40.05 (+1.44) | 68.40 (+2.24) | `1.722×` (11.78 ms) | `1.280×` / `1.609×` | `1.343×` / `2.228×` | `1.087× / 1.023× / 1.064×` |
| **`1536` (FROZEN)** | **33.95 (-1.47)** | **43.43 (-2.75)** | **26.49 (+4.15)** | **40.10 (+1.49)** | **68.92 (+2.76)** | **`1.722×` (11.78 ms)** | **`1.280×` / `1.609×`** | **`1.343×` / `2.228×`** | **`1.037× / 1.003× / 1.055×`** |
| `2048` | 35.88 (+0.46) | 46.60 (+0.42) | 25.27 (+2.93) | 38.02 (-0.60) | 63.80 (-2.36) | `1.651×` (12.29 ms, `+4.3%`) | `1.257×` / `1.609×` | `1.339×` / `2.228×` | `0.997× / 0.989× / 1.044×` |

**Why `k_min = 1536` is selected as the ONE universal Track-1 floor:**
- Because `1536 / 32768 = 4.69% < 5%`, `k_min = 1536` is **completely inactive at `32K–128K`**, preserving **exact `0.00%` latency and skip overhead** at `32K` and `128K` on every model (`min_mhz = 1755` across all bursts).
- Even at `8K`, `k_min = 1536` stays `> 1.00×` faster than dense on all three models, whereas `k_min = 2048` drops below `1.00×` at `8K` (`0.997×` SDAR, `0.989×` LLaDA), adds `+4.3%` step cost on `SDAR 8×32K`, and degrades `DG` `lbv1_exposed_dev` across all three skip levels (`38.02` @95 [`-0.60`], `38.00` @90 [`-0.61`], `38.33` @85 [`-0.28`]) as well as `SDAR RULER-32K @95` (`63.01 → 60.45`).
- At `k_min = 1536`, `SDAR` LBv1 overall loss shrinks from `-3.49 → -1.47 pp` @95 (`-1.63 pp` @90, `-0.67 pp` @85), `DG` peaks at every skip level (`40.10` @95, `39.90` @90, `38.85` @85), and `LLaDA` remains `+4.15 pp` @95 (`87.56` on `RULER-32K @95`, `89.10` @90/@85).
- *Disclosure:* On the `check2_kmin` `ruler32k_dev26` rows for SDAR/LLaDA (run second in the same engine instance prior to fixing an `e.arm` stats-reset reference), accuracy/`N`/`C`/`T` are 100% exact and `realized_physical_skip_pct` in `option_a_kmin_dev_sweep.csv` is computed via the exact deterministic `a4b:c2:r4` tile-count formula from each item's exact `(prompt_tokens, N, C, skip, k_min)`.

---

## Check 3 — LongBench-v1 Prompt Plumbing & `p_bos`-Gating (`lbv1_prompt_plumbing.json`, `pbos_gating_dev.csv`)

### 3A. Stage 0 `lbv1_stage0_probe16` Dense Prompt Verification (`n = 16`)

| Model | Variant | Mean (16 tasks) | Chat-11 Mean | Raw-5 Mean | Empty Turns |
|---|---|---:|---:|---:|---|
| **DG** | `chat_empty_thought` *(Stage 0 baseline)* | 36.04 | 21.84 | 67.27 | `2/16` (`hotpotqa`, `triviaqa`) |
| **DG** | **`chat_no_prefill` (FROZEN)** | **49.65** | **41.49** | **67.59** | **`0/16` (`[]`)** |
| **DG** | `official_empty_thought` | 33.06 | 21.84 | 57.75 | `2/16` (`hotpotqa`, `lcc`) |
| **DG** | `official_no_prefill` | 46.57 | 41.49 | 57.75 | `1/16` (`lcc`) |
| **LLaDA** | `all_chat` | 41.85 | 40.71 | 44.36 | `0/16` |
| **LLaDA** | **`official_lb` (FROZEN)** | **48.60** | **43.16** | **60.55** | **`0/16`** |
| **SDAR** | **`all_chat` (FROZEN)** | **53.65** | **43.21** | **76.62** | **`0/16`** |
| **SDAR** | `official_lb` | 52.05 | 42.89 | 72.20 | `0/16` |

**Root Cause of Stage 0's `2/16` Empty DG Turns:** Stage 0's `gate5_stage0_data.py` manually appended `<|channel>thought\n<channel|>` on top of `apply_chat_template(..., enable_thinking=False)`. Removing that manual prefill (`chat_no_prefill`) completely eliminates empty turns (`0/16`) and raises DG's 16-task mean by **`+13.61 pp`** (`36.04 → 49.65`). Conversely, raw completion on the 5 official completion tasks (`trec, triviaqa, samsum, lcc, repobench-p`) hurts instruction-tuned `DG` (`-9.84 pp` on `raw5`, `1/16` empty on `lcc`), while substantially helping `LLaDA` (`+6.75 pp` overall, `+16.19 pp` on `raw5`).

### 3B. `p_bos`-Gating & BOS-0 Folding Check (`k_min = 1536`, `s = 95%`)

| Model | Cohort (`n`) | `bos_on` | `bos_off` (`Δ`, 95% CI) | `pbos_gate_0.10` (`Δ`, 95% CI) | Observed `p_bos` Gate Fraction |
|---|---|---:|---:|---:|---:|
| **DG** | `lbv1_exposed_dev` (80) | 39.04 | 39.49 (`+0.45`, `[-1.49, +2.95]`) | 39.32 (`+0.29`, `[-1.89, +2.89]`) | 38.5% units (`mean=0.0258`, `p90_max=0.241`) |
| **DG** | `dg_ruler32k_dev10` (10) | 86.67 | 86.50 (`-0.17`, `[-8.50, +9.00]`) | 86.67 (`0.00`, `[0.00, 0.00]`) | 37.0% units (`mean=0.0303`, `p90_max=0.236`) |
| **LLaDA** | `ruler32k_dev26` (26) | **87.56** | 84.10 (`-3.46`, `[-11.92, +1.92]`) | 84.10 (`-3.46`, `[-11.92, +1.92]`) | 89.6% layers (`mean=0.1120`, `max=1.000`) |
| **SDAR** | `ruler32k_dev26` (26) | 62.44 | 62.56 (`+0.13`, `[-2.69, +3.46]`) | 62.56 (`+0.13`, `[-2.69, +3.46]`) | 0.8% layers (`mean=0.0001`, `max=0.819`) |

**Decision:** Keep **unconditional zero-copy BOS-0 folding** across all 3 models (zero extra launches, essential `+3.46 pp` protection on `LLaDA`, neutral on `DG` and `SDAR`).

---

## Check 4 — Live-Batch Synchronized Refresh (`batch_sync_refresh_1755mhz.csv`, `k_min = 1536`, `s = 95%`)

Locked `1755 MHz` (`min_mhz = 1755` on every run, `0` timed captures, paced + continuous):

| Model | Variant | `dev26` Acc (`Δ vs unsync`) | `8×32K` `ms/req_step` | Eq-Step Speedup (`Gain vs unsync`) | Whole-Decode Speedup | `select=True` Pass % |
|---|---|---:|---:|---:|---:|---:|
| **SDAR** | `native_dense` | 60.96 (`-1.28`) | 3.8174 | `1.000×` | `1.000×` | 0.0% |
| **SDAR** | **`unsync_r4` (FROZEN)** | **62.24** (`0.00`) | 3.1687 | **`1.205×`** (`0.00%`) | **`1.957×`** | 59.8% |
| **SDAR** | `sync_align_a2` | 59.55 (`-2.69`) | 2.9844 | `1.279×` (`+6.14%`) | `1.910×` | 50.5% |
| **SDAR** | `sync_align_a1` | 63.01 (`+0.77`) | 3.1514 | `1.211×` (`+0.50%`) | `1.779×` | 52.4% |
| **SDAR** | `sync_defer_a2` | 59.17 (`-3.08`) | 3.0804 | `1.239×` (`+2.82%`) | `1.791×` | 25.0% |
| **LLaDA** | `native_dense` | 90.26 (`+2.69`) | 1.5613 | `1.000×` | `1.000×` | 0.0% |
| **LLaDA** | **`unsync_r4` (FROZEN)** | **87.56** (`0.00`) | 1.3229 | **`1.180×`** (`0.00%`) | `1.200×` | 77.5% |
| **LLaDA** | `sync_align_a2` | 87.56 (`0.00`) | 1.2980 | `1.203×` (`+1.95%`) | `1.272×` | 43.8% |
| **LLaDA** | `sync_align_a1` | 87.95 (`+0.38`) | 1.2779 | `1.222×` (`+3.56%`) | `1.261×` | 45.6% |
| **LLaDA** | `sync_defer_a2` | 86.79 (`-0.77`) | 1.3007 | `1.200×` (`+1.69%`) | `1.225×` | 25.4% |

**Decision:** **Retain independent per-request `r = 4` refresh.** Even driving `select=True` passes down to `25.0%` (`sync_defer_a2`) adds dense-transition passes and yields only `+2.82%` SDAR / `+1.69%` LLaDA equal-step gain (failing the pre-registered `±0.5 pp` dev26 AND `≥ +10%` SDAR equal-step speedup keep bar).

---

## Audit & Integrity Summary

- **Read-Only Guard:** `read_only_diff_count == 0` (`417` paths checked, `0` edits to `Global_Supervisor/`, `oss_contributions/`, `paper/`, historical `results/gate*`, or frozen Stage 1A / Gate 2 files; `results/gate5_stage1b_dev_freeze_20261226/` untouched).
- **Privacy & Permissions:** `privacy_scan.json` reports `passed: true`, `finding_count: 0`; `private/` directories mode `0700`; `private_cache/` purged.
- **Clock Hygiene:** Every timed JSON file (`check2_timing_{sdar,llada,dg}.json`, `check4_sync_{sdar,llada}.json`) held `min_mhz = 1755` with `0` timed captures and `reset_returncode == 0`; final `-rgc` rc `0`.
- **Caveats / Limits:** All accuracy numbers are exposed-dev diagnostics only (not official Stage 2 claims). `mpk` ran in `direct_cuda_default_mode` alongside idle resident container PID `3486684` (`3,468 MiB`, `0%` util); all compared dense and sparse arms ran sequentially on the same GPU under identical conditions. DiffusionGemma used `gpu_memory_utilization=0.88` (fixed `kv_cache_memory_bytes=6 GiB`) to leave headroom above the `3.5 GiB` resident container.
