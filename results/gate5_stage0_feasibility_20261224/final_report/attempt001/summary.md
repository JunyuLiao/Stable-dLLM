# Gate 5 Stage 0 (D-104): feasibility, answer length and Stage 1 cost

**Result.** The datasets and scorers work, but two planning assumptions do not hold.

1. **No model writes long reasoning on MATH-500, so it cannot show a long-decoding speedup.** Median answers are 464 tokens (SDAR), 511 (LLaDA) and
   1,239 (DiffusionGemma). SDAR has no thinking mode.
2. **The full Stage 1 grid costs about 386 GPU-hours, not tens.** A reduced plan costs about 154. LLaDA is two thirds of either.

Small samples (5 to 25 items) make every accuracy here a floor check, not a result. Nothing was tuned and no sealed set was opened.

## 1. Datasets and scorers

| Benchmark | Verified count | Notes |
|---|---|---|
| MATH-500 | 500 | Levels 1-5: 43 / 90 / 105 / 128 / 134 |
| AIME 2024 + 2025 | 30 + 30 | Answers agree 30/30 with a second source for each year. AIME26 not opened |
| LiveCodeBench | **454** from 2024-08 to 2025-04 | 279 up to 2025-01-04 (release v5) plus 175 after it (added by release v6) |
| LongBench v1, 16 English and code tasks | 3,750 | Every task count matches. Over 32K tokens: 2.5-3.0%. Only SDAR truncates (95 items) |

- **The handoff mislabels the LiveCodeBench windows.** "v6, 2024-08 to 2025-05" holds 454 problems, not 175. The 175 are only those added in 2025
  (43 easy, 52 medium, 80 hard).
- **Scorer checks:** 54 of 54 known-right and known-wrong cases pass, including time limit, 4 GB memory limit, no network and no host files.
- **One official-grader quirk:** LiveCodeBench rejects programs that loop over `sys.stdin`. It cost DiffusionGemma one problem that passes all 27
  tests with ordinary input. We keep the official score.
- **One strict MATH answer:** the reference is `12`; all three models wrote "12th" or "12th grade" and are marked wrong.

## 2. Dense accuracy and answer length

`T` is output tokens. `L*` is the total length (prompt plus answer) from which our sparse step is faster than dense.

| Model | Benchmark | n | Correct (95% interval) | T mean | T p50 | T p75 | T p90 | T >= 4K | T >= 8K | Hit cap | Steps per block | s/item |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SDAR | MATH-500 | 25 | 64% (44-80) | 1,115 | 464 | 724 | 795 | 4% | 4% | 4% | 4.5 | 10.6 |
| SDAR | AIME 24+25 | 10 | **0%** (0-28) | 3,088 | 800 | 925 | 11,018 | 20% | 20% | 0% | 3.6 | 23.8 |
| SDAR | LiveCodeBench | 15 | **7%** (1-30) | 2,302 | 148 | 230 | 9,928 | 13% | 13% | 13% | 2.7 | 14.4 |
| LLaDA | MATH-500 | 25 | 80% (61-91) | 1,842 | 511 | 1,699 | 6,852 | 16% | 8% | 8% | 8.5 | 55.7 |
| LLaDA | AIME 24+25 | 5 | 40% (12-77) | 5,349 | 8,192 | 8,192 | 8,192 | 60% | 60% | **60%** | 10.1 | 194.0 |
| LLaDA | LiveCodeBench | 15 | 33% (15-58) | 426 | 326 | 431 | 528 | 0% | 0% | 0% | 7.4 | 12.3 |
| DiffusionGemma | MATH-500 | 25 | 92% (75-98) | 1,524 | 1,239 | 1,684 | 2,484 | 4% | 0% | 0% | 8.4 | 1.3 |
| DiffusionGemma | AIME 24+25 | 10 | 90% (60-98) | 6,131 | 5,885 | 8,764 | 11,158 | 60% | 30% | 0% | 12.7 | 6.7 |
| DiffusionGemma | LiveCodeBench | 15 | 67% (42-85) | 5,187 | 3,791 | 7,165 | 10,155 | 47% | 20% | 7% | 14.7 | 6.6 |

Weighted to the official difficulty mix, LiveCodeBench is 4.9% (SDAR), 27.7% (LLaDA) and 54.3% (DiffusionGemma). LLaDA's card reports 28.1%.

| Model | `L*` (one request) | Answers that pass it: MATH / AIME / code | What this means |
|---|---|---|---|
| SDAR | 4,096 or less | 4% / 20% / 13% | Every one of these is a repetition loop, and all are wrong |
| LLaDA | 7,074 | 8% / 60% / 0% | At most 16% of denoising steps on any of the three run past `L*` |
| DiffusionGemma | between 60K and 100K | 0% / 0% / 0% | The longest probe sequence was 17K |

- `L*` for SDAR and LLaDA comes from Gate 3. For DiffusionGemma we only know a range. On matched LongBench v2 items
  (Gate 2S-2) a sparse step costs 1.16x dense below 60K tokens (12 items), 1.05x at 60-100K (7) and 0.87x above 100K (22). Its sparse arms run on a slower vLLM graph mode.
- AIME accuracy is biased high and length biased low: the 2025 items are problems 1-5 of the first paper, the easiest ones.

**LongBench v1, one item per task (16 per model).** Mean score 53.0 SDAR, 43.7 LLaDA, 31.0 DiffusionGemma. Seconds per item, prefill included: 3.3, 8.8,
0.6. Prompts past `L*`: 88%, 75%, 0%. DiffusionGemma ended its turn without an answer on 2 of 16 items (HotpotQA, TriviaQA).

## 3. Stage 1 cost

GPU-hours for one seed, one request at a time, on today's audited runners. Each cell is dense + 3 Stable-dLLM skip levels + 6 baselines = 10 arms.

| Benchmark | Model | Dense | Stable-dLLM x3 | 6 baselines | **Total** (90% interval) |
|---|---|---|---|---|---|
| LongBench v1 (3,750) | SDAR | 3.3 | 7.9 | 34.5 | **45.6** (41-50) |
| | LLaDA | 9.3 | 20.4 | 51.8 | **81.6** (76-87) |
| | DiffusionGemma | 0.6 | 2.2 | 5.5 | **8.3** (7.8-8.8) |
| MATH-500 (500) | SDAR | 1.6 | 6.0 | 32.1 | **39.7** (26-62) |
| | LLaDA | 9.8 | 31.7 | 81.6 | **123.1** (94-153) |
| | DiffusionGemma | 0.2 | 0.8 | 2.1 | **3.1** (2.4-3.9) |
| AIME 24+25 (60) | SDAR | 0.4 | 1.5 | 8.0 | **9.9** (6-13) |
| | LLaDA, 8K cap | 3.1 | 10.1 | 25.9 | **39.1** (17-62) |
| | DiffusionGemma | 0.1 | 0.4 | 1.1 | **1.7** (1.0-2.4) |
| LiveCodeBench 175 | SDAR | 0.8 | 3.0 | 15.9 | **19.7** (5-38) |
| | LLaDA | 0.6 | 2.1 | 5.3 | **8.0** (5-11) |
| | DiffusionGemma | 0.4 | 1.5 | 3.9 | **5.8** (4-8) |
| LiveCodeBench 279 | all three | 2.9 | 10.3 | 39.9 | **53.1** |
| LiveCodeBench 454 | all three | 4.7 | 16.9 | 65.1 | **86.6** |

| Plan | SDAR | LLaDA | DiffusionGemma | Total |
|---|---|---|---|---|
| Full grid (code window of 175) | 115.0 | 251.8 | 18.8 | **385.5** |
| Recommended cut (see `stage1_recommendation.md`) | 32.5 | 107.1 | 14.5 | **154.2** |

- **Sharing one prefill across arms** is already in these LongBench hours. It saves 10.6 h on SDAR and 27.5 h on LLaDA. DiffusionGemma's worker cannot share it.
- **Batching is not in these hours.** Eight requests together gave 1.7-1.8x (SDAR) and 2.8-3.7x (LLaDA) throughput in Gate 2K's compiled runtime. The audited
  baseline runners and the DiffusionGemma worker have no batch path today.
- **The compiled runtime is the larger lever.** It takes about 9 ms per step on LLaDA and 11-12 ms on SDAR at 16K-32K tokens (Gate 2K), against about 112 and
  60-65 ms on the audited runners used here.
- **RULER-128K from 65 to 130 items:** 0.9 h on LLaDA (9 arms; RISA has no earlier record) and 1.6 h on DiffusionGemma (10 arms).

**How the hours were obtained**
- Thinking panels: the probe's own seconds per item, weighted to the official difficulty mix. Other arms scale by step time.
- MAGE was timed here on every panel type and Sparse-dLLM on LongBench. The other baselines use their ratio to MAGE in Gates 2S-1, 2S-2 and 2S-3.
- LongBench: step counts per task from this probe and Gates 2F and 2J, applied to all 3,750 real prompt lengths. It reproduces the probe's own time within 9%.
- The intervals cover item sampling only. All arms are assumed to take as many steps as dense.

## 4. Run record

- **GPU:** 1.54 h, 21:16 to 22:49 UTC, inside the 1.5-2.0 h target. Released and verified: Default mode, 0 MiB, 0% use, 0 apps, 0 ECC errors.
- **Privacy:** 0 findings. Prompts, references and outputs stay in a private folder that Git ignores.
- **Repeated timing check (amendment 001):** the first DiffusionGemma timing pass compiled kernels inside 6 of 16 requests, because my warm-up covered only the
  dense arm. It was repeated with compiled kernels; the first pass is kept and unused.
- **Queue impact:** a groupmate's queued job waited about 1.5 h while this probe held the GPU. No running job was interrupted.

Files: `dataset_audit.json`, `scorer_smoke.json`, `dense_probe_table.json`, `cost_projection.json`, `stage1_recommendation.md`, `receipt.json`.
