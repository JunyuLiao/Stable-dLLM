# Follow-up results: BLASST, CTI and native C-gate

**Complete:** 18 variant panels / 3,261 requests, plus 180 fresh TraDo AIME controls. Official scoring and final audits passed. H100 idle after completion. These are previously examined exploratory cohorts.

## Accuracy across all benchmarks

Percentages below are official scores. RULER uses fractional credit. “Fresh” TraDo AIME controls replace the old controls for these two new variants; old AIME methods remain in a separate historical table.

| Model / benchmark | Native dense | All-kept FA4 | V31 | V3a | V2-CTI | BLASST | BLASST-CTI | C-gated V2-CTI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llada22/aime26 | 40.00 | 32.22 | 23.33 | 27.78 | 30.00 | 0.00 | 36.67 | 24.44 |
| llada22/humaneval | 85.98 | 84.15 | 50.61 | 62.80 | 72.56 | 1.22 | 78.05 | 75.00 |
| llada22/ruler128k | 85.44 | 84.82 | 86.01 | 85.03 | 85.21 | 84.01 | 85.06 | 86.55 |
| llada22/longbench_v2 | 31.65 | 32.91 | 36.71 | 34.94 | 33.92 | 31.90 | 35.44 | 34.94 |
| trado/aime26 (fresh controls) | 10.00 | 6.67 | — | — | — | — | 4.44 | 8.89 |
| trado/humaneval | 79.27 | 78.05 | 42.68 | 47.56 | 74.39 | 74.39 | 75.61 | 76.83 |
| trado/ruler32k | 64.64 | 64.85 | 63.49 | 64.96 | 64.72 | 63.79 | 62.64 | 64.18 |
| trado/longbench_v2 | 38.89 | 40.56 | 42.22 | 44.44 | 43.89 | 44.44 | 46.11 | 42.78 |

## New variants: trajectory, accuracy and achieved sparsity

`N` = denoising calls, `C` = canvases, `T` = generated tokens, including EOS. Values below are per request except pooled N/C. `†` marks full sparsity outside the frozen target band. Full integer totals, full-credit counts, EOS/cap counts and rates are in [all_methods.csv](all_methods.csv).

| Model | Benchmark | Variant | Score | Full credit | N/request | C/request | N/C | T/request | Cal. sparsity | Full sparsity | EOS / output cap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llada22 | longbench_v2 | BLASST | 31.90% | 126/395 | 9.42 | 1.81 | 5.206 | 23.4 | 98.001% | 98.156% | 361 / 34 |
| trado | longbench_v2 | BLASST | 44.44% | 80/180 | 11.55 | 4.77 | 2.423 | 16.1 | 97.948% | 97.881% | 173 / 7 |
| llada22 | aime26 | BLASST-CTI | 36.67% | 33/90 | 1389.59 | 154.22 | 9.010 | 4906.4 | 51.628% | 51.015% | 90 / 0 |
| llada22 | humaneval | BLASST-CTI | 78.05% | 128/164 | 28.44 | 8.26 | 3.442 | 233.5 | 49.317% | 50.098% | 164 / 0 |
| llada22 | ruler128k | BLASST-CTI | 85.06% | 99/130 | 7.85 | 1.82 | 4.308 | 28.2 | 49.103% | 49.436% | 130 / 0 |
| llada22 | longbench_v2 | BLASST-CTI | 35.44% | 140/395 | 9.03 | 1.82 | 4.969 | 23.3 | 98.105% | 98.460% | 357 / 38 |
| trado | aime26 | BLASST-CTI | 4.44% | 4/90 | 538.11 | 260.57 | 2.065 | 1039.2 | 48.951% | 48.477% | 89 / 1 |
| trado | humaneval | BLASST-CTI | 75.61% | 124/164 | 59.95 | 32.04 | 1.871 | 125.0 | 49.602% | 49.181% | 164 / 0 |
| trado | ruler32k | BLASST-CTI | 62.64% | 67/130 | 21.02 | 8.45 | 2.487 | 30.6 | 49.124% | 48.922% | 127 / 3 |
| trado | longbench_v2 | BLASST-CTI | 46.11% | 83/180 | 11.03 | 4.66 | 2.366 | 15.8 | 98.241% | 97.994% | 175 / 5 |
| llada22 | aime26 | C-gated V2-CTI | 24.44% | 22/90 | 1426.18 | 164.80 | 8.654 | 5246.8 | 46.142% | 44.931%† | 90 / 0 |
| llada22 | humaneval | C-gated V2-CTI | 75.00% | 123/164 | 27.52 | 7.99 | 3.442 | 225.2 | 48.862% | 59.207%† | 164 / 0 |
| llada22 | ruler128k | C-gated V2-CTI | 86.55% | 101/130 | 7.64 | 1.81 | 4.226 | 28.3 | 48.225% | 47.975%† | 130 / 0 |
| llada22 | longbench_v2 | C-gated V2-CTI | 34.94% | 138/395 | 10.94 | 1.96 | 5.590 | 28.0 | 97.876% | 98.325% | 343 / 52 |
| trado | aime26 | C-gated V2-CTI | 8.89% | 8/90 | 532.76 | 256.52 | 2.077 | 1023.3 | 50.514% | 56.083%† | 89 / 1 |
| trado | humaneval | C-gated V2-CTI | 76.83% | 126/164 | 58.23 | 30.85 | 1.888 | 120.2 | 51.950% | 56.629%† | 164 / 0 |
| trado | ruler32k | C-gated V2-CTI | 64.18% | 70/130 | 20.50 | 8.28 | 2.477 | 29.9 | 50.518% | 49.948% | 127 / 3 |
| trado | longbench_v2 | C-gated V2-CTI | 42.78% | 77/180 | 10.47 | 4.43 | 2.364 | 14.9 | 98.281% | 98.010% | 174 / 6 |

Targets: 48–52% on AIME/HumanEval/RULER; 97.5–98.5% on LongBench. Every threshold was calibrated independently from counts. Five full-panel misses are retained: all three LLaDA non-LongBench C-gate cells and TraDo AIME/HumanEval C-gate. LLaDA AIME calibration itself missed (closest 46.142%); the other four drifted after calibration. These cells are not matched-sparsity comparisons.

LongBench V31/V3a use K512. Actual LLaDA sparsity is 99.443%/99.441%, versus approximately 98% for the new online variants; TraDo fixed-budget sparsity is 97.988%/97.971%. The LLaDA comparison is an approximate operating-point comparison, not equal physical work.

## Interpretation

- BLASST-CTI avoids the original BLASST short-output collapse on LLaDA: AIME 33/90 versus 0/90; HumanEval 128/164 versus 2/164, with mean output 233.5 versus 32.5 tokens. CTI and independent recalibration changed together; this is not a fixed-threshold causal ablation.

- LLaDA HumanEval BLASST-CTI improves over V31 by +27.44 pp (paired question 95% CI [19.51, 35.98]), but remains below all-kept FA4 by −6.10 pp [−11.59, −0.61]. HumanEval substantive functions: 160/164 for BLASST-CTI, 151/164 for C-gated V2-CTI; syntax errors 3/5.

- TraDo LongBench BLASST-CTI scores 83/180 versus V31 76/180: +3.89 pp [0.56, 7.78]. LLaDA LongBench BLASST-CTI 140/395 remains below V31 145/395 by −1.27 pp [−3.80, 1.27], at different achieved sparsities.

- Native C-gate does not show a consistent improvement over preserved V2-CTI across these cells. Its sparsity misses prevent several matched-work conclusions. The question-cluster intervals are exploratory and unadjusted for multiple comparisons; nonsignificance is not noninferiority.

## Exact setup

| Benchmark | LLaDA2.2-mini | TraDo-8B-Instruct | Seeds | Output cap LLaDA / TraDo | Scoring |
|---|---|---|---|---|---|
| AIME26 | 30 questions × 3 seeds | Same | 42/43/44 | 32,768 / 2,000 | Existing official numeric exact |
| HumanEval | All 164 | Same | 42 | 1,024 / 2,000 | Existing complete-function extraction and isolated official tests |
| RULER | 130 at 128K | 130 at 32K | 42 | 128 / 128 | 10/task across 13 tasks; official fractional credit |
| LongBench v2 | 395 official Short + Medium | 180 official Short | 42 | 128 / 128 | Existing official zero-shot prompt and answer extraction |

Model revisions: LLaDA `e4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5`, TraDo `2d37bd3ebb743a62a3bfecc4cd27b92cf396c5a7`. Numerical snapshots `224f8f11` / `8c0d14b0`; original Python 3.12.13 / torch 2.13.0+cu130 / Triton 3.7.1 and pinned per-model Transformers compatibility. All 37 checkpoint files verified.

LLaDA native block32/steps32, M2T confidence0.5, editing threshold0, max_post_steps16, temperature0, native EOS/structural edits/loop escape, safety cap1000calls/canvas. TraDo native block4/steps4, temperature1/top-k0/top-p1, dynamic confidence0.9 and native EOS. No proposal, acceptance, re-noising, editing, EOS or stopping changes.

All denoising layers (20 LLaDA, 36 TraDo), Q128/KV64, full-D128 pinned FA4 sparse consumer, dense prefill/commit, four-call cross-step map reuse, no cross-canvas carry. Native dense uses original SDPA; all-kept FA4 exposes the consumer difference. Yuhan’s inherited map-reuse machinery and the value-direction selectors remain separate provenance.

LongBench keeps the existing middle truncation and chat wrapper with a128-token output reserve: LLaDA99/395 truncated (2Short,97Medium), TraDo64/180. Same exact prepared prompt hashes, groups, contexts and scorer across methods. No Long group is tested.

BLASST: preceding maximum over every seen tile, including skipped tiles; strict skip and retained ties; lambda(L)=exp(log_kappa)/L, lambda may exceed1. BLASST-CTI first computes/retains current tiles and seeds per-row maximum, then scans remaining prefix oldest-to-newest; missing current-row support retains its first valid prefix. This is a separate order-dependent variant.

C-gated V2-CTI retains current-tile initialization, Gaussian32 preserve-mass recurrence and reuse. Exact native completed-call accepted/transfer masks and confidence feed causal q/r/u state; beta3,tau2.5,gamma0.65, first-call maximum weight4. Row weights multiply V2 risk before Q128 maximum aggregation. Canvas/structural edits reset position history.

Count-only calibration: six fixed prompt-length strata for AIME/HumanEval;13 independent RULER dev items (seed142);six frozen strata per LongBench group (12LLaDA/6TraDo). Short-task and LongBench calibration are transductive on previously examined prompts. Up to10candidates, closest pooled physical tile count, no accuracy/parseability/output-length selection or full-panel target retry.

## Controls, accounting and audit files

TraDo AIME old all-kept could not replay despite identical model/runtime/prompt/seed/cap identity: two fresh native repeats match at1164tokens,N469,C292 versus old1439,N563,C361. Cause unresolved. User approved new90native-dense+90all-kept controls; both new variants replay the fresh all-kept record exactly. New controls score9/90 and6/90. Old AIME references are preserved separately, without exact matched-trajectory comparisons.

Sparsity = pooled skipped/eligible physical denoising-consumer tiles, including mandatory and held maps. Selector discovery and dense prefill/commit are excluded and reported separately. Calibration/achieved thresholds,lambda ranges,eligible/kept/skipped counts,QK pairs,projection work and GPU seconds: [calibration_work.csv](calibration_work.csv). Instrumented generation seconds and worker GPU ownership seconds are distinct; no clean latency/speedup claim. All new LLaDA cells recorded zero1000-call safety-cap canvases; old arms without instrumentation remain null.

23focused CPU tests, native observer AST/RNG replay, independent CPU/CUDA masks for both BLASST orders and weighted V2 recurrence, FP32 masked-attention consumer checks, exact model/benchmark all-kept replay (fresh authorized TraDo AIME exception), complete shard/hash joins, calibration reconstruction, all-layer work, privacy/fairness/scorer audits and769protected historical hashes pass. Failed attempts and stopped DiffusionGemma preserved. Health polling every900seconds during execution, no driver failures and no overlapping generation workers in recorded checks.

- [All methods: full accuracy/count/trajectory/EOS/work statistics](all_methods.csv)
- [Calibration, thresholds, physical work and GPU accounting](calibration_work.csv)
- [HumanEval extraction, syntax and substantive functions](humaneval_diagnostics.csv)
- [Paired question-cluster intervals](paired_intervals.csv)
- [Model/benchmark setup](setup.csv)
- [Complete final audit](../final_publication_audit.json)
- [Historical TraDo AIME references](../historical_trado_aime_references.json)
