# Gate 5 Stage 2, Lease 1: SDAR-8B and LLaDA2.2-mini on the official panels

**On long inputs, Stable-dLLM shows no measurable accuracy loss on LLaDA2.2-mini and loses 0.5 to 4 pp on SDAR-8B, while reading about a sixth to a third of the cache per denoising step. On short math and code prompts it is on par at best: some published methods score higher or read less.**

Three panels are a clean lead for Stable-dLLM and five are flagged. No flagged gap is statistically resolved.

| panel | best Stable-dLLM arm | best published arm | dense | flagged |
|:---|---:|---:|---:|:---|
| SDAR RULER-32K | 65.55 (85%) | 66.06 (BLASST) | 67.33 | yes |
| SDAR LongBench-v1 | 44.40 (85%) | 44.74 (SparseD) | 44.86 | yes |
| SDAR MATH-500 | 65.60 (50%) | 69.60 (MAGE) | 66.20 | yes |
| LLaDA RULER-32K | 91.09 (95%) | 89.81 (BLASST) | 89.91 | no |
| LLaDA RULER-128K | 89.10 (90%) | 87.38 (BLASST) | 87.18 | no |
| LLaDA LiveCodeBench v6 | 26.29 (50%) | 29.14 (MAGE, BLASST) | 28.57 | yes |
| LLaDA LongBench-v1 | 47.91 (90%) | 47.32 (MAGE) | 47.61 | no |
| LLaDA MATH-500 | 86.60 (50%) | 89.00 (BLASST) | 87.20 | yes |

What holds up:

- **LongBench-v1 (3,750 items) is the most precise test.** The 95% arm differs from dense by +0.28 pp on LLaDA (95% interval -0.21 to +0.78) and by -0.48 pp on SDAR (-1.00 to +0.04). It reads 0.29 and 0.28 of what dense decoding reads per step.
- **Against published methods,** 52 of the 147 paired comparisons are resolved in favour of Stable-dLLM after the Holm correction, and none against it. The three Stable-dLLM arms are close relatives, so these are not 52 independent findings.
- **Similar reading, better score:** Step-dLLM at its 95% setting reads slightly less than our 95% arm on both LongBench panels and scores 6.1 pp (SDAR) and 4.8 pp (LLaDA) lower.

What does not hold up:

- **SDAR RULER-32K:** the 90% and 95% arms are 3.9 and 3.7 pp below dense. With 130 items the intervals just include 0, but this is over the 2 pp limit set in advance. BLASST scores 0.5 pp above our best arm and reads 2.5 times as much.
- **Short prompts (MATH-500, LiveCodeBench):** Stable-dLLM at 50% stays within 0.6 pp of dense on MATH-500 and is 2.3 pp below on LiveCodeBench (4 of 175 problems). On LLaDA MATH-500 SparseD scores higher and reads less. On LiveCodeBench MAGE does too, and so does RISA when reading is counted per 32-token block.
- **Code completion inside LongBench:** the 95% arm is 3.1 pp (LLaDA) and 2.3 pp (SDAR) below dense on the Code category. This was seen after the fact and not tested.
- **The 95% arm does not skip 95% on typical LongBench prompts.** The 1,536-token minimum keeps more on short inputs, so the realized skip is 0.78 to 0.79.

## How to read the tables

- **Score** is accuracy or the task's official metric, 0-100. RULER and LongBench average over tasks; MATH-500 and LiveCodeBench average over problems.
- **Skip** is the share of 64-token cache tiles that no key or value was read from. BLASST reads every key, so its skip is 0 by this measure.
- **EffKV/call** is the share of dense decoding's key and value reads in one denoising step (dense = 1). **EffKV/canvas** multiplies it by the steps per 32-token block (N/C).
- **N** is denoising steps per answer, **T** output tokens per answer.
- **vs dense** is the paired difference to `native_dense` with a 95% bootstrap interval. `*` marks Stable-dLLM differences that hold after the Holm correction within the panel; the intervals of the other arms are descriptive.
- `allkept_fa4` is Stable-dLLM's own code path with every tile kept, on the native Stage 1A kernels.

## S1. SDAR-8B, RULER-32K (130)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 67.33 |  | 0.000 | 1.000 | 10.222 | 18.1 | 10.22 | 27.5 | 0.0 | 1.5 |
| `allkept_fa4` | 67.33 | +0.00 [+0.00, +0.00] | 0.000 | 1.000 | 10.222 | 18.1 | 10.22 | 27.5 | 0.0 | 1.5 |
| `a4b:c2:r4@85` | 65.55 | -1.78 [-5.13, +1.44] | 0.810 | 0.259 | 2.556 | 17.9 | 9.88 | 28.7 | 0.0 | 3.8 |
| `a4b:c2:r4@90` | 63.46 | -3.87 [-8.17, +0.27] | 0.858 | 0.211 | 2.080 | 17.7 | 9.85 | 28.2 | 0.0 | 3.8 |
| `a4b:c2:r4@95` | 63.64 | -3.69 [-8.08, +0.58] | 0.906 | 0.163 | 1.644 | 18.3 | 10.06 | 28.8 | 0.0 | 5.4 |
| `sota:mage@paper_k1024_d2` | 45.23 | -22.10 [-27.44, -16.97] | 0.537 | 0.171 | 1.866 | 20.8 | 10.91 | 31.0 | 0.0 | 7.7 |
| `sota:sparse_d@paper_r30` | 61.87 | -5.46 [-9.15, -2.23] | 0.633 | 0.367 | 3.903 | 19.2 | 10.65 | 28.3 | 0.0 | 2.3 |
| `sota:step_dllm@paper_d4` | 57.54 | -9.79 [-13.78, -6.00] | 0.559 | 0.378 | 4.341 | 21.4 | 11.47 | 29.6 | 0.0 | 6.2 |
| `sota:flashblock@tau2` | 32.08 | -35.26 [-40.41, -30.00] | 0.753 | 0.247 | 3.244 | 28.2 | 13.15 | 38.4 | 0.0 | 16.9 |
| `sota:risa@paper_def` | 58.00 | -9.33 [-13.64, -5.18] | 0.509 | 0.338 | 3.525 | 19.4 | 10.43 | 30.0 | 0.0 | 5.4 |
| `sota:blasst@paper_cal70` | 66.06 | -1.27 [-4.72, +2.04] | 0.000 | 0.641 | 6.501 | 18.0 | 10.14 | 27.4 | 0.0 | 3.1 |
| `sota:sparse_d@nom95` | 50.81 | -16.53 [-21.14, -12.05] | 0.856 | 0.143 | 1.476 | 19.3 | 10.31 | 29.9 | 0.0 | 7.7 |
| `sota:step_dllm@nom95` | 53.28 | -14.05 [-19.18, -9.04] | 0.689 | 0.263 | 3.017 | 21.5 | 11.46 | 29.4 | 0.0 | 6.9 |
| `sota:blasst@cal95` | 62.15 | -5.18 [-9.00, -1.54] | 0.000 | 0.534 | 5.387 | 18.5 | 10.08 | 28.4 | 0.0 | 4.6 |

`a4b:c2:r4@95` against the published arms:

| published arm | difference (pp) | 95% interval | Holm p | EffKV/canvas, ours / theirs |
|:---|---:|---:|---:|---:|
| `sota:mage@paper_k1024_d2` | +18.41 | [+12.23, +24.40] | 0.006 | 1.644 / 1.866 |
| `sota:sparse_d@paper_r30` | +1.77 | [-2.08, +5.73] | 1.000 | 1.644 / 3.903 |
| `sota:step_dllm@paper_d4` | +6.10 | [+0.49, +11.77] | 0.465 | 1.644 / 4.341 |
| `sota:flashblock@tau2` | +31.56 | [+25.81, +37.31] | 0.006 | 1.644 / 3.244 |
| `sota:risa@paper_def` | +5.64 | [+0.00, +11.18] | 0.655 | 1.644 / 3.525 |
| `sota:blasst@paper_cal70` | -2.42 | [-6.45, +1.42] | 1.000 | 1.644 / 6.501 |
| `sota:sparse_d@nom95` | +12.83 | [+7.56, +18.14] | 0.006 | 1.644 / 1.476 |
| `sota:step_dllm@nom95` | +10.36 | [+4.47, +16.29] | 0.008 | 1.644 / 3.017 |
| `sota:blasst@cal95` | +1.49 | [-1.67, +4.65] | 1.000 | 1.644 / 5.387 |

Flags: the most accurate published arm (sota:blasst@paper_cal70, 66.06) scores above the most accurate Stable-dLLM arm (a4b:c2:r4@85, 65.55); a4b:c2:r4@90 is 3.87 pp below dense decoding; a4b:c2:r4@95 is 3.69 pp below dense decoding.

By task:

| arm | cwe | fwe | niah_multikey_1 | niah_multikey_2 | niah_multikey_3 | niah_multiquery | niah_multivalue | niah_single_1 | niah_single_2 | niah_single_3 | qa_1 | qa_2 | vt |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 29.0 | 73.3 | 100.0 | 40.0 | 20.0 | 82.5 | 82.5 | 100.0 | 100.0 | 90.0 | 30.0 | 30.0 | 98.0 |
| `allkept_fa4` | 29.0 | 73.3 | 100.0 | 40.0 | 20.0 | 82.5 | 82.5 | 100.0 | 100.0 | 90.0 | 30.0 | 30.0 | 98.0 |
| `a4b:c2:r4@85` | 29.0 | 76.7 | 100.0 | 50.0 | 20.0 | 80.0 | 82.5 | 100.0 | 90.0 | 70.0 | 30.0 | 30.0 | 94.0 |
| `a4b:c2:r4@90` | 20.0 | 80.0 | 100.0 | 40.0 | 10.0 | 90.0 | 85.0 | 100.0 | 90.0 | 70.0 | 20.0 | 30.0 | 90.0 |
| `a4b:c2:r4@95` | 15.0 | 73.3 | 100.0 | 40.0 | 10.0 | 87.5 | 87.5 | 100.0 | 90.0 | 80.0 | 30.0 | 30.0 | 84.0 |
| `sota:mage@paper_k1024_d2` | 15.0 | 20.0 | 90.0 | 20.0 | 0.0 | 47.5 | 27.5 | 100.0 | 100.0 | 50.0 | 10.0 | 40.0 | 68.0 |
| `sota:sparse_d@paper_r30` | 20.0 | 73.3 | 100.0 | 40.0 | 10.0 | 67.5 | 77.5 | 100.0 | 90.0 | 80.0 | 20.0 | 30.0 | 96.0 |
| `sota:step_dllm@paper_d4` | 26.0 | 60.0 | 100.0 | 10.0 | 0.0 | 62.5 | 67.5 | 100.0 | 100.0 | 90.0 | 30.0 | 20.0 | 82.0 |
| `sota:flashblock@tau2` | 12.0 | 10.0 | 80.0 | 30.0 | 10.0 | 2.5 | 2.5 | 90.0 | 80.0 | 20.0 | 30.0 | 30.0 | 20.0 |
| `sota:risa@paper_def` | 18.0 | 70.0 | 100.0 | 40.0 | 0.0 | 57.5 | 42.5 | 100.0 | 100.0 | 70.0 | 30.0 | 30.0 | 96.0 |
| `sota:blasst@paper_cal70` | 27.0 | 83.3 | 100.0 | 40.0 | 20.0 | 85.0 | 77.5 | 100.0 | 90.0 | 80.0 | 30.0 | 30.0 | 96.0 |
| `sota:sparse_d@nom95` | 2.0 | 60.0 | 80.0 | 30.0 | 10.0 | 50.0 | 32.5 | 100.0 | 100.0 | 70.0 | 20.0 | 30.0 | 76.0 |
| `sota:step_dllm@nom95` | 17.0 | 46.7 | 90.0 | 20.0 | 0.0 | 52.5 | 42.5 | 100.0 | 100.0 | 80.0 | 40.0 | 40.0 | 64.0 |
| `sota:blasst@cal95` | 9.0 | 70.0 | 100.0 | 40.0 | 20.0 | 85.0 | 80.0 | 100.0 | 100.0 | 80.0 | 20.0 | 30.0 | 74.0 |

## S2. SDAR-8B, LongBench-v1 (3,750)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 44.86 |  | 0.000 | 1.000 | 10.238 | 27.0 | 10.24 | 52.4 | 0.8 | 17.3 |
| `allkept_fa4` | 44.86 | +0.00 [+0.00, +0.00] | 0.000 | 1.000 | 10.238 | 27.0 | 10.24 | 52.4 | 0.8 | 17.3 |
| `a4b:c2:r4@85` | 44.40 | -0.46 [-0.97, +0.03] | 0.752 | 0.316 | 3.159 | 25.9 | 9.99 | 50.9 | 1.1 | 16.1 |
| `a4b:c2:r4@90` | 44.37 | -0.49 [-1.03, +0.04] | 0.779 | 0.289 | 2.885 | 26.0 | 9.97 | 51.4 | 1.1 | 16.2 |
| `a4b:c2:r4@95` | 44.38 | -0.48 [-1.00, +0.04] | 0.789 | 0.279 | 2.789 | 25.9 | 9.98 | 50.8 | 1.1 | 16.1 |
| `sota:mage@paper_k1024_d2` | 43.64 | -1.22 [-1.75, -0.68] | 0.339 | 0.225 | 2.875 | 31.8 | 12.76 | 47.6 | 0.9 | 15.8 |
| `sota:sparse_d@paper_r30` | 44.74 | -0.12 [-0.60, +0.36] | 0.631 | 0.368 | 3.900 | 27.2 | 10.60 | 50.0 | 0.9 | 15.3 |
| `sota:step_dllm@paper_d4` | 40.31 | -4.55 [-5.36, -3.74] | 0.557 | 0.377 | 5.044 | 27.0 | 13.38 | 31.8 | 2.7 | 12.7 |
| `sota:flashblock@tau2` | 35.75 | -9.11 [-9.92, -8.30] | 0.691 | 0.307 | 2.761 | 23.2 | 8.99 | 52.6 | 1.0 | 15.4 |
| `sota:risa@paper_def` | 44.19 | -0.67 [-1.07, -0.29] | 0.200 | 0.680 | 6.978 | 27.1 | 10.26 | 52.7 | 0.8 | 17.5 |
| `sota:blasst@paper_cal70` | 43.02 | -1.84 [-2.48, -1.21] | 0.000 | 0.629 | 6.470 | 25.9 | 10.28 | 48.6 | 1.2 | 14.4 |
| `sota:sparse_d@nom95` | 36.41 | -8.45 [-9.34, -7.55] | 0.862 | 0.137 | 1.617 | 26.5 | 11.83 | 39.2 | 3.2 | 10.1 |
| `sota:step_dllm@nom95` | 38.24 | -6.62 [-7.53, -5.70] | 0.687 | 0.260 | 3.423 | 24.7 | 13.15 | 27.5 | 3.4 | 11.2 |

`a4b:c2:r4@95` against the published arms:

| published arm | difference (pp) | 95% interval | Holm p | EffKV/canvas, ours / theirs |
|:---|---:|---:|---:|---:|
| `sota:mage@paper_k1024_d2` | +0.74 | [+0.16, +1.30] | 0.125 | 2.789 / 2.875 |
| `sota:sparse_d@paper_r30` | -0.36 | [-0.88, +0.17] | 0.995 | 2.789 / 3.900 |
| `sota:step_dllm@paper_d4` | +4.07 | [+3.24, +4.89] | 0.005 | 2.789 / 5.044 |
| `sota:flashblock@tau2` | +8.63 | [+7.80, +9.45] | 0.005 | 2.789 / 2.761 |
| `sota:risa@paper_def` | +0.20 | [-0.31, +0.71] | 1.000 | 2.789 / 6.978 |
| `sota:blasst@paper_cal70` | +1.37 | [+0.80, +1.94] | 0.005 | 2.789 / 6.470 |
| `sota:sparse_d@nom95` | +7.97 | [+7.09, +8.85] | 0.005 | 2.789 / 1.617 |
| `sota:step_dllm@nom95` | +6.14 | [+5.25, +7.03] | 0.005 | 2.789 / 3.423 |

Flags: the most accurate published arm (sota:sparse_d@paper_r30, 44.74) scores above the most accurate Stable-dLLM arm (a4b:c2:r4@85, 44.40).

LongBench categories (mean of the task scores):

| arm | Single-Doc QA | Multi-Doc QA | Summarization | Few-Shot | Synthetic | Code |
|:---|---:|---:|---:|---:|---:|---:|
| `native_dense` | 37.77 | 42.64 | 27.11 | 68.74 | 43.75 | 50.73 |
| `allkept_fa4` | 37.77 | 42.64 | 27.11 | 68.74 | 43.75 | 50.73 |
| `a4b:c2:r4@85` | 37.02 | 42.15 | 27.11 | 67.98 | 45.00 | 48.81 |
| `a4b:c2:r4@90` | 36.46 | 41.92 | 27.04 | 68.21 | 46.00 | 48.54 |
| `a4b:c2:r4@95` | 36.59 | 42.32 | 26.97 | 68.19 | 45.50 | 48.47 |
| `sota:mage@paper_k1024_d2` | 36.53 | 40.16 | 25.43 | 67.31 | 45.50 | 49.52 |
| `sota:sparse_d@paper_r30` | 37.36 | 41.75 | 26.44 | 68.60 | 46.50 | 50.19 |
| `sota:step_dllm@paper_d4` | 31.64 | 37.91 | 22.21 | 64.24 | 42.25 | 46.24 |
| `sota:flashblock@tau2` | 33.75 | 37.89 | 11.59 | 59.28 | 37.00 | 35.26 |
| `sota:risa@paper_def` | 36.85 | 41.02 | 27.16 | 68.61 | 42.75 | 50.28 |
| `sota:blasst@paper_cal70` | 34.50 | 41.01 | 26.95 | 66.40 | 44.75 | 46.11 |
| `sota:sparse_d@nom95` | 32.67 | 37.00 | 23.56 | 57.68 | 31.25 | 33.69 |
| `sota:step_dllm@nom95` | 31.77 | 36.85 | 20.51 | 60.49 | 39.25 | 42.28 |

## S3. SDAR-8B, MATH-500 (500)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 66.20 |  | 0.000 | 1.000 | 6.823 | 147.7 | 6.82 | 661.8 | 0.0 | 3.2 |
| `a4b:c2:r4@50` | 65.60 | -0.60 [-4.40, +3.00] | 0.354 | 0.704 | 5.162 | 154.2 | 7.33 | 642.1 | 0.0 | 3.2 |
| `sota:mage@paper_k512_d2` | 69.60 | +3.40 [+0.40, +6.40] | 0.009 | 0.842 | 5.961 | 147.6 | 7.08 | 634.8 | 0.0 | 2.2 |
| `sota:sparse_d@paper_short` | 64.80 | -1.40 [-5.20, +2.40] | 0.199 | 0.649 | 4.668 | 144.3 | 7.20 | 610.1 | 0.0 | 2.2 |
| `sota:step_dllm@paper_short` | 64.80 | -1.40 [-5.20, +2.20] | 0.132 | 0.744 | 5.600 | 151.8 | 7.53 | 613.9 | 0.0 | 2.0 |
| `sota:flashblock@tau2` | 33.40 | -32.80 [-37.40, -28.20] | 0.242 | 0.745 | 3.617 | 247.3 | 4.86 | 1598.2 | 0.0 | 31.2 |
| `sota:risa@paper_def` | 65.60 | -0.60 [-3.40, +2.20] | 0.000 | 0.989 | 7.047 | 144.8 | 7.12 | 619.0 | 0.0 | 2.0 |
| `sota:blasst@paper_cal50` | 65.40 | -0.80 [-4.20, +2.60] | 0.000 | 0.815 | 5.831 | 151.2 | 7.15 | 645.4 | 0.0 | 3.2 |

`a4b:c2:r4@50` against the published arms:

| published arm | difference (pp) | 95% interval | Holm p | EffKV/canvas, ours / theirs |
|:---|---:|---:|---:|---:|
| `sota:mage@paper_k512_d2` | -4.00 | [-7.60, -0.40] | 0.220 | 5.162 / 5.961 |
| `sota:sparse_d@paper_short` | +0.80 | [-2.80, +4.60] | 1.000 | 5.162 / 4.668 |
| `sota:step_dllm@paper_short` | +0.80 | [-3.00, +4.60] | 1.000 | 5.162 / 5.600 |
| `sota:flashblock@tau2` | +32.20 | [+27.60, +36.80] | 0.001 | 5.162 / 3.617 |
| `sota:risa@paper_def` | +0.00 | [-3.60, +3.60] | 1.000 | 5.162 / 7.047 |
| `sota:blasst@paper_cal50` | +0.20 | [-3.40, +3.80] | 1.000 | 5.162 / 5.831 |

Flags: the most accurate published arm (sota:mage@paper_k512_d2, 69.60) scores above the most accurate Stable-dLLM arm (a4b:c2:r4@50, 65.60).

By level:

| arm | level1 | level2 | level3 | level4 | level5 |
|:---|---:|---:|---:|---:|---:|
| `native_dense` | 93.0 | 85.6 | 81.0 | 58.6 | 40.3 |
| `a4b:c2:r4@50` | 86.0 | 85.6 | 81.9 | 58.6 | 39.6 |
| `sota:mage@paper_k512_d2` | 93.0 | 85.6 | 82.9 | 66.4 | 44.0 |
| `sota:sparse_d@paper_short` | 93.0 | 82.2 | 81.0 | 59.4 | 36.6 |
| `sota:step_dllm@paper_short` | 90.7 | 83.3 | 81.0 | 55.5 | 40.3 |
| `sota:flashblock@tau2` | 53.5 | 51.1 | 38.1 | 28.1 | 16.4 |
| `sota:risa@paper_def` | 90.7 | 85.6 | 81.0 | 55.5 | 41.8 |
| `sota:blasst@paper_cal50` | 90.7 | 83.3 | 75.2 | 61.7 | 41.0 |

## L1. LLaDA2.2-mini, RULER-32K (130)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 89.91 |  | 0.000 | 1.000 | 4.038 | 7.4 | 4.04 | 28.9 | 0.0 | 0.8 |
| `allkept_fa4` | 89.91 | +0.00 [+0.00, +0.00] | 0.000 | 1.000 | 4.038 | 7.4 | 4.04 | 28.9 | 0.0 | 0.8 |
| `a4b:c2:r4@85` | 89.50 | -0.41 [-2.65, +1.81] | 0.753 | 0.331 | 1.329 | 7.3 | 4.01 | 29.1 | 0.0 | 0.0 |
| `a4b:c2:r4@90` | 89.74 | -0.17 [-2.63, +2.42] | 0.795 | 0.290 | 1.148 | 7.3 | 3.96 | 29.1 | 0.0 | 0.0 |
| `a4b:c2:r4@95` | 91.09 | +1.18 [-2.41, +4.99] | 0.835 | 0.249 | 0.948 | 7.0 | 3.81 | 29.0 | 0.0 | 0.0 |
| `sota:mage@paper_k1024_d2` | 86.85 | -3.06 [-5.59, -0.95] | 0.362 | 0.345 | 1.397 | 7.4 | 4.05 | 29.0 | 0.0 | 0.0 |
| `sota:sparse_d@paper_r30` | 88.73 | -1.18 [-3.46, +1.05] | 0.527 | 0.473 | 1.932 | 7.5 | 4.09 | 29.0 | 0.0 | 0.0 |
| `sota:step_dllm@paper_d4` | 84.67 | -5.24 [-9.79, -1.00] | 0.506 | 0.419 | 1.831 | 8.0 | 4.37 | 28.4 | 0.8 | 0.0 |
| `sota:flashblock@tau2` | 86.72 | -3.19 [-6.29, -0.21] | 0.287 | 0.713 | 3.165 | 8.2 | 4.44 | 29.3 | 0.0 | 1.5 |
| `sota:risa@paper_def` | 88.82 | -1.09 [-3.19, +0.88] | 0.398 | 0.443 | 1.840 | 7.7 | 4.16 | 29.2 | 0.0 | 0.0 |
| `sota:blasst@paper_cal70` | 89.81 | -0.10 [-2.68, +2.63] | 0.000 | 0.630 | 2.531 | 7.4 | 4.02 | 28.9 | 0.0 | 0.0 |
| `sota:sparse_d@nom95` | 85.53 | -4.38 [-7.46, -1.28] | 0.733 | 0.266 | 1.172 | 8.2 | 4.40 | 29.5 | 0.0 | 1.5 |
| `sota:step_dllm@nom95` | 82.65 | -7.26 [-12.17, -2.29] | 0.620 | 0.326 | 1.482 | 8.3 | 4.54 | 28.5 | 0.8 | 0.0 |
| `sota:blasst@cal95` | 87.00 | -2.91 [-7.21, +1.51] | 0.000 | 0.542 | 2.222 | 7.5 | 4.10 | 28.7 | 0.8 | 0.0 |

`a4b:c2:r4@95` against the published arms:

| published arm | difference (pp) | 95% interval | Holm p | EffKV/canvas, ours / theirs |
|:---|---:|---:|---:|---:|
| `sota:mage@paper_k1024_d2` | +4.24 | [+0.81, +7.87] | 0.315 | 0.948 / 1.397 |
| `sota:sparse_d@paper_r30` | +2.36 | [-0.41, +5.31] | 1.000 | 0.948 / 1.932 |
| `sota:step_dllm@paper_d4` | +6.42 | [+2.42, +10.73] | 0.052 | 0.948 / 1.831 |
| `sota:flashblock@tau2` | +4.37 | [+1.15, +7.82] | 0.166 | 0.948 / 3.165 |
| `sota:risa@paper_def` | +2.27 | [-1.19, +5.77] | 1.000 | 0.948 / 1.840 |
| `sota:blasst@paper_cal70` | +1.28 | [-1.23, +3.85] | 1.000 | 0.948 / 2.531 |
| `sota:sparse_d@nom95` | +5.56 | [+2.58, +8.64] | 0.012 | 0.948 / 1.172 |
| `sota:step_dllm@nom95` | +8.44 | [+3.97, +12.87] | 0.012 | 0.948 / 1.482 |
| `sota:blasst@cal95` | +4.09 | [+0.97, +7.36] | 0.216 | 0.948 / 2.222 |

Flags: none. No published arm matches a Stable-dLLM arm at equal or lower EffKV per canvas, and no Stable-dLLM arm is more than 2 pp below dense.

By task:

| arm | cwe | fwe | niah_multikey_1 | niah_multikey_2 | niah_multikey_3 | niah_multiquery | niah_multivalue | niah_single_1 | niah_single_2 | niah_single_3 | qa_1 | qa_2 | vt |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 92.0 | 93.3 | 100.0 | 100.0 | 90.0 | 100.0 | 97.5 | 100.0 | 100.0 | 100.0 | 60.0 | 50.0 | 86.0 |
| `allkept_fa4` | 92.0 | 93.3 | 100.0 | 100.0 | 90.0 | 100.0 | 97.5 | 100.0 | 100.0 | 100.0 | 60.0 | 50.0 | 86.0 |
| `a4b:c2:r4@85` | 90.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 97.5 | 100.0 | 100.0 | 100.0 | 50.0 | 50.0 | 86.0 |
| `a4b:c2:r4@90` | 91.0 | 86.7 | 100.0 | 100.0 | 100.0 | 100.0 | 95.0 | 100.0 | 100.0 | 100.0 | 50.0 | 50.0 | 94.0 |
| `a4b:c2:r4@95` | 94.0 | 86.7 | 100.0 | 100.0 | 100.0 | 100.0 | 97.5 | 100.0 | 100.0 | 100.0 | 50.0 | 70.0 | 86.0 |
| `sota:mage@paper_k1024_d2` | 90.0 | 80.0 | 100.0 | 100.0 | 90.0 | 100.0 | 95.0 | 100.0 | 100.0 | 100.0 | 50.0 | 40.0 | 84.0 |
| `sota:sparse_d@paper_r30` | 83.0 | 90.0 | 100.0 | 100.0 | 90.0 | 100.0 | 92.5 | 100.0 | 100.0 | 100.0 | 50.0 | 50.0 | 98.0 |
| `sota:step_dllm@paper_d4` | 85.0 | 86.7 | 100.0 | 90.0 | 90.0 | 100.0 | 95.0 | 100.0 | 100.0 | 100.0 | 40.0 | 40.0 | 74.0 |
| `sota:flashblock@tau2` | 81.0 | 83.3 | 100.0 | 100.0 | 80.0 | 100.0 | 95.0 | 100.0 | 100.0 | 100.0 | 50.0 | 50.0 | 88.0 |
| `sota:risa@paper_def` | 92.0 | 86.7 | 100.0 | 100.0 | 90.0 | 100.0 | 90.0 | 100.0 | 100.0 | 100.0 | 60.0 | 40.0 | 96.0 |
| `sota:blasst@paper_cal70` | 89.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 92.5 | 100.0 | 100.0 | 100.0 | 50.0 | 50.0 | 96.0 |
| `sota:sparse_d@nom95` | 40.0 | 83.3 | 100.0 | 100.0 | 90.0 | 100.0 | 92.5 | 100.0 | 100.0 | 100.0 | 50.0 | 60.0 | 96.0 |
| `sota:step_dllm@nom95` | 76.0 | 80.0 | 100.0 | 100.0 | 60.0 | 100.0 | 92.5 | 100.0 | 100.0 | 100.0 | 40.0 | 40.0 | 86.0 |
| `sota:blasst@cal95` | 91.0 | 70.0 | 100.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 100.0 | 100.0 | 40.0 | 50.0 | 90.0 |

## L2. LLaDA2.2-mini, RULER-128K (130)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 87.18 |  | 0.000 | 1.000 | 4.350 | 7.8 | 4.35 | 28.5 | 0.0 | 0.0 |
| `allkept_fa4` | 87.18 | +0.00 [+0.00, +0.00] | 0.000 | 1.000 | 4.350 | 7.8 | 4.35 | 28.5 | 0.0 | 0.0 |
| `a4b:c2:r4@85` | 88.41 | +1.23 [-1.00, +3.92] | 0.761 | 0.322 | 1.368 | 7.6 | 4.25 | 28.3 | 0.0 | 0.0 |
| `a4b:c2:r4@90` | 89.10 | +1.92 [+0.00, +4.31] | 0.810 | 0.272 | 1.229 | 8.2 | 4.52 | 28.7 | 0.0 | 0.8 |
| `a4b:c2:r4@95` | 87.38 | +0.21 [-2.54, +3.05] | 0.854 | 0.228 | 0.998 | 7.8 | 4.37 | 28.2 | 0.0 | 0.0 |
| `sota:mage@paper_k1024_d2` | 85.77 | -1.41 [-3.62, +0.44] | 0.574 | 0.304 | 1.381 | 8.1 | 4.55 | 28.4 | 1.5 | 0.0 |
| `sota:sparse_d@paper_r30` | 86.64 | -0.54 [-2.77, +1.69] | 0.539 | 0.461 | 2.011 | 7.8 | 4.36 | 28.8 | 0.0 | 0.8 |
| `sota:step_dllm@paper_d4` | 84.54 | -2.64 [-6.85, +1.49] | 0.517 | 0.416 | 1.995 | 8.5 | 4.80 | 28.0 | 0.0 | 0.0 |
| `sota:flashblock@tau2` | 84.21 | -2.97 [-5.28, -0.90] | 0.361 | 0.639 | 3.114 | 8.8 | 4.87 | 28.8 | 0.0 | 0.0 |
| `sota:risa@paper_def` | 85.15 | -2.03 [-4.33, +0.05] | 0.650 | 0.287 | 1.211 | 7.5 | 4.22 | 28.2 | 0.0 | 0.0 |
| `sota:blasst@paper_cal70` | 87.08 | -0.10 [-1.90, +2.05] | 0.000 | 0.627 | 2.702 | 7.7 | 4.31 | 28.3 | 0.0 | 0.0 |
| `sota:sparse_d@nom95` | 86.79 | -0.38 [-2.08, +1.69] | 0.733 | 0.267 | 1.170 | 7.9 | 4.39 | 28.7 | 0.8 | 0.0 |
| `sota:step_dllm@nom95` | 80.51 | -6.67 [-10.36, -3.05] | 0.640 | 0.309 | 1.593 | 9.1 | 5.16 | 27.6 | 1.5 | 0.8 |
| `sota:blasst@cal95` | 87.38 | +0.21 [-2.13, +2.72] | 0.000 | 0.543 | 2.515 | 8.2 | 4.63 | 27.7 | 0.8 | 0.0 |

`a4b:c2:r4@95` against the published arms:

| published arm | difference (pp) | 95% interval | Holm p | EffKV/canvas, ours / theirs |
|:---|---:|---:|---:|---:|
| `sota:mage@paper_k1024_d2` | +1.62 | [-1.44, +4.82] | 1.000 | 0.998 / 1.381 |
| `sota:sparse_d@paper_r30` | +0.74 | [-2.26, +3.90] | 1.000 | 0.998 / 2.011 |
| `sota:step_dllm@paper_d4` | +2.85 | [-0.97, +6.90] | 1.000 | 0.998 / 1.995 |
| `sota:flashblock@tau2` | +3.18 | [-0.33, +6.87] | 1.000 | 0.998 / 3.114 |
| `sota:risa@paper_def` | +2.23 | [-0.90, +5.67] | 1.000 | 0.998 / 1.211 |
| `sota:blasst@paper_cal70` | +0.31 | [-2.44, +3.18] | 1.000 | 0.998 / 2.702 |
| `sota:sparse_d@nom95` | +0.59 | [-2.21, +3.31] | 1.000 | 0.998 / 1.170 |
| `sota:step_dllm@nom95` | +6.87 | [+2.18, +11.74] | 0.108 | 0.998 / 1.593 |
| `sota:blasst@cal95` | +0.00 | [-2.77, +2.95] | 1.000 | 0.998 / 2.515 |

Flags: none. No published arm matches a Stable-dLLM arm at equal or lower EffKV per canvas, and no Stable-dLLM arm is more than 2 pp below dense.

By task:

| arm | cwe | fwe | niah_multikey_1 | niah_multikey_2 | niah_multikey_3 | niah_multiquery | niah_multivalue | niah_single_1 | niah_single_2 | niah_single_3 | qa_1 | qa_2 | vt |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 78.0 | 93.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 20.0 | 82.0 |
| `allkept_fa4` | 78.0 | 93.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 20.0 | 82.0 |
| `a4b:c2:r4@85` | 78.0 | 93.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 40.0 | 78.0 |
| `a4b:c2:r4@90` | 85.0 | 93.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 40.0 | 80.0 |
| `a4b:c2:r4@95` | 88.0 | 90.0 | 100.0 | 100.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 40.0 | 68.0 |
| `sota:mage@paper_k1024_d2` | 77.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 50.0 | 20.0 | 78.0 |
| `sota:sparse_d@paper_r30` | 75.0 | 93.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 90.0 | 60.0 | 30.0 | 78.0 |
| `sota:step_dllm@paper_d4` | 81.0 | 90.0 | 100.0 | 90.0 | 60.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 30.0 | 88.0 |
| `sota:flashblock@tau2` | 62.0 | 86.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 20.0 | 66.0 |
| `sota:risa@paper_def` | 69.0 | 80.0 | 100.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 20.0 | 88.0 |
| `sota:blasst@paper_cal70` | 78.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 30.0 | 74.0 |
| `sota:sparse_d@nom95` | 59.0 | 93.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 60.0 | 30.0 | 86.0 |
| `sota:step_dllm@nom95` | 82.0 | 96.7 | 100.0 | 90.0 | 30.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 50.0 | 20.0 | 78.0 |
| `sota:blasst@cal95` | 81.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 95.0 | 100.0 | 100.0 | 100.0 | 60.0 | 30.0 | 80.0 |

## L3. LLaDA2.2-mini, LiveCodeBench v6 increment (175)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 28.57 |  | 0.000 | 1.000 | 6.528 | 331.3 | 6.53 | 1593.2 | 0.0 | 12.6 |
| `a4b:c2:r4@50` | 26.29 | -2.29 [-6.29, +1.14] | 0.391 | 0.688 | 4.973 | 276.3 | 7.23 | 1191.2 | 0.0 | 8.0 |
| `sota:mage@paper_k512_d2` | 29.14 | +0.57 [-4.00, +5.14] | 0.122 | 0.455 | 3.506 | 313.8 | 7.71 | 1272.4 | 0.0 | 6.9 |
| `sota:sparse_d@paper_short` | 24.57 | -4.00 [-8.57, +0.57] | 0.308 | 0.574 | 3.972 | 251.0 | 6.92 | 1129.7 | 0.0 | 7.4 |
| `sota:step_dllm@paper_short` | 25.71 | -2.86 [-8.00, +2.29] | 0.193 | 0.721 | 4.976 | 328.6 | 6.90 | 1492.4 | 0.0 | 11.4 |
| `sota:flashblock@tau2` | 28.57 | -0.00 [-5.14, +5.14] | 0.400 | 0.595 | 5.019 | 463.6 | 8.44 | 1726.6 | 0.0 | 13.1 |
| `sota:risa@paper_def` | 26.86 | -1.71 [-6.29, +2.29] | 0.080 | 0.716 | 4.900 | 307.4 | 6.84 | 1406.2 | 0.0 | 9.7 |
| `sota:blasst@paper_cal50` | 29.14 | +0.57 [-3.43, +4.57] | 0.000 | 0.865 | 7.416 | 272.8 | 8.57 | 988.0 | 0.0 | 4.0 |

`a4b:c2:r4@50` against the published arms:

| published arm | difference (pp) | 95% interval | Holm p | EffKV/canvas, ours / theirs |
|:---|---:|---:|---:|---:|
| `sota:mage@paper_k512_d2` | -2.86 | [-7.43, +1.71] | 1.000 | 4.973 / 3.506 |
| `sota:sparse_d@paper_short` | +1.71 | [-2.86, +6.29] | 1.000 | 4.973 / 3.972 |
| `sota:step_dllm@paper_short` | +0.57 | [-4.57, +5.14] | 1.000 | 4.973 / 4.976 |
| `sota:flashblock@tau2` | -2.29 | [-6.86, +2.29] | 1.000 | 4.973 / 5.019 |
| `sota:risa@paper_def` | -0.57 | [-4.57, +3.43] | 1.000 | 4.973 / 4.900 |
| `sota:blasst@paper_cal50` | -2.86 | [-7.43, +1.71] | 1.000 | 4.973 / 7.416 |

Flags: the most accurate published arm (sota:mage@paper_k512_d2, 29.14) scores above the most accurate Stable-dLLM arm (a4b:c2:r4@50, 26.29); a4b:c2:r4@50 is dominated (at least the same score for no more EffKV per canvas) by sota:mage@paper_k512_d2, sota:risa@paper_def; a4b:c2:r4@50 is 2.29 pp below dense decoding.

By difficulty:

| arm | easy | medium | hard |
|:---|---:|---:|---:|
| `native_dense` | 76.7 | 26.9 | 3.8 |
| `a4b:c2:r4@50` | 79.1 | 17.3 | 3.8 |
| `sota:mage@paper_k512_d2` | 81.4 | 21.2 | 6.2 |
| `sota:sparse_d@paper_short` | 76.7 | 15.4 | 2.5 |
| `sota:step_dllm@paper_short` | 74.4 | 19.2 | 3.8 |
| `sota:flashblock@tau2` | 76.7 | 23.1 | 6.2 |
| `sota:risa@paper_def` | 74.4 | 23.1 | 3.8 |
| `sota:blasst@paper_cal50` | 72.1 | 28.8 | 6.2 |

## L4. LLaDA2.2-mini, LongBench-v1 (3,750)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 47.61 |  | 0.000 | 1.000 | 15.402 | 52.9 | 15.40 | 77.7 | 0.9 | 37.7 |
| `allkept_fa4` | 47.60 | -0.00 [-0.00, -0.00] | 0.000 | 1.000 | 15.405 | 52.9 | 15.40 | 77.7 | 0.9 | 37.7 |
| `a4b:c2:r4@85` | 47.86 | +0.26 [-0.21, +0.73] | 0.745 | 0.321 | 4.900 | 51.3 | 15.25 | 75.7 | 1.5 | 34.9 |
| `a4b:c2:r4@90` | 47.91 | +0.30 [-0.20, +0.81] | 0.768 | 0.298 | 4.545 | 51.0 | 15.24 | 75.1 | 1.5 | 34.5 |
| `a4b:c2:r4@95` | 47.89 | +0.28 [-0.21, +0.78] | 0.777 | 0.289 | 4.410 | 51.0 | 15.24 | 75.1 | 1.6 | 34.3 |
| `sota:mage@paper_k1024_d2` | 47.32 | -0.28 [-0.69, +0.14] | 0.267 | 0.267 | 4.190 | 53.5 | 15.72 | 76.8 | 1.3 | 36.9 |
| `sota:sparse_d@paper_r30` | 47.13 | -0.48 [-0.89, -0.07] | 0.651 | 0.348 | 5.308 | 49.8 | 15.25 | 72.2 | 1.8 | 34.5 |
| `sota:step_dllm@paper_d4` | 44.95 | -2.65 [-3.22, -2.06] | 0.555 | 0.374 | 5.592 | 39.4 | 14.94 | 51.9 | 2.9 | 23.3 |
| `sota:flashblock@tau2` | 45.70 | -1.90 [-2.35, -1.45] | 0.630 | 0.368 | 6.869 | 64.0 | 18.68 | 77.6 | 0.7 | 38.1 |
| `sota:risa@paper_def` | 47.23 | -0.38 [-0.79, +0.04] | 0.278 | 0.515 | 7.881 | 52.1 | 15.30 | 76.8 | 1.2 | 36.7 |
| `sota:blasst@paper_cal70` | 46.99 | -0.61 [-1.05, -0.17] | 0.000 | 0.704 | 10.855 | 50.3 | 15.43 | 72.1 | 2.4 | 31.4 |
| `sota:sparse_d@nom95` | 43.53 | -4.07 [-4.69, -3.45] | 0.874 | 0.124 | 1.698 | 35.3 | 13.69 | 49.9 | 6.0 | 22.7 |
| `sota:step_dllm@nom95` | 43.12 | -4.48 [-5.13, -3.84] | 0.686 | 0.259 | 3.347 | 27.6 | 12.90 | 35.4 | 4.4 | 15.2 |

`a4b:c2:r4@95` against the published arms:

| published arm | difference (pp) | 95% interval | Holm p | EffKV/canvas, ours / theirs |
|:---|---:|---:|---:|---:|
| `sota:mage@paper_k1024_d2` | +0.56 | [+0.06, +1.06] | 0.144 | 4.410 / 4.190 |
| `sota:sparse_d@paper_r30` | +0.76 | [+0.26, +1.26] | 0.029 | 4.410 / 5.308 |
| `sota:step_dllm@paper_d4` | +2.93 | [+2.31, +3.55] | 0.005 | 4.410 / 5.592 |
| `sota:flashblock@tau2` | +2.18 | [+1.64, +2.74] | 0.005 | 4.410 / 6.869 |
| `sota:risa@paper_def` | +0.66 | [+0.19, +1.14] | 0.054 | 4.410 / 7.881 |
| `sota:blasst@paper_cal70` | +0.89 | [+0.40, +1.40] | 0.006 | 4.410 / 10.855 |
| `sota:sparse_d@nom95` | +4.35 | [+3.72, +5.01] | 0.005 | 4.410 / 1.698 |
| `sota:step_dllm@nom95` | +4.76 | [+4.10, +5.43] | 0.005 | 4.410 / 3.347 |

Flags: none. No published arm matches a Stable-dLLM arm at equal or lower EffKV per canvas, and no Stable-dLLM arm is more than 2 pp below dense.

LongBench categories (mean of the task scores):

| arm | Single-Doc QA | Multi-Doc QA | Summarization | Few-Shot | Synthetic | Code |
|:---|---:|---:|---:|---:|---:|---:|
| `native_dense` | 42.79 | 54.75 | 27.20 | 66.79 | 51.00 | 42.55 |
| `allkept_fa4` | 42.79 | 54.75 | 27.19 | 66.79 | 51.00 | 42.55 |
| `a4b:c2:r4@85` | 43.41 | 56.11 | 26.90 | 67.45 | 52.50 | 39.59 |
| `a4b:c2:r4@90` | 43.02 | 56.18 | 27.11 | 67.78 | 52.58 | 39.54 |
| `a4b:c2:r4@95` | 43.35 | 56.26 | 27.09 | 67.84 | 51.83 | 39.43 |
| `sota:mage@paper_k1024_d2` | 42.18 | 54.25 | 26.88 | 67.26 | 51.50 | 41.23 |
| `sota:sparse_d@paper_r30` | 42.30 | 55.29 | 26.76 | 66.64 | 51.50 | 39.05 |
| `sota:step_dllm@paper_d4` | 40.33 | 54.09 | 25.34 | 63.45 | 50.60 | 34.20 |
| `sota:flashblock@tau2` | 42.35 | 54.51 | 26.58 | 63.71 | 51.12 | 33.78 |
| `sota:risa@paper_def` | 42.00 | 54.53 | 27.00 | 66.46 | 51.50 | 41.33 |
| `sota:blasst@paper_cal70` | 42.16 | 55.86 | 27.08 | 66.32 | 52.25 | 36.56 |
| `sota:sparse_d@nom95` | 39.84 | 54.39 | 23.30 | 62.36 | 51.54 | 26.92 |
| `sota:step_dllm@nom95` | 40.41 | 54.06 | 21.18 | 61.28 | 50.59 | 29.01 |

## L5. LLaDA2.2-mini, MATH-500 (500)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 87.20 |  | 0.000 | 1.000 | 7.495 | 392.7 | 7.49 | 1644.8 | 0.0 | 6.2 |
| `a4b:c2:r4@50` | 86.60 | -0.60 [-3.60, +2.40] | 0.434 | 0.633 | 4.914 | 387.7 | 7.77 | 1565.8 | 0.0 | 5.0 |
| `sota:mage@paper_k512_d2` | 86.00 | -1.20 [-3.60, +1.20] | 0.213 | 0.348 | 2.747 | 418.7 | 7.90 | 1664.1 | 0.0 | 5.4 |
| `sota:sparse_d@paper_short` | 87.80 | +0.60 [-2.40, +3.60] | 0.299 | 0.577 | 4.282 | 379.9 | 7.42 | 1607.7 | 0.0 | 6.0 |
| `sota:step_dllm@paper_short` | 85.20 | -2.00 [-5.00, +0.80] | 0.214 | 0.694 | 5.446 | 383.6 | 7.84 | 1534.7 | 0.0 | 4.4 |
| `sota:flashblock@tau2` | 86.40 | -0.80 [-3.60, +2.00] | 0.469 | 0.526 | 4.695 | 479.4 | 8.93 | 1687.5 | 0.0 | 6.4 |
| `sota:risa@paper_def` | 87.60 | +0.40 [-2.40, +3.20] | 0.090 | 0.713 | 5.357 | 376.3 | 7.52 | 1570.6 | 0.0 | 4.0 |
| `sota:blasst@paper_cal50` | 89.00 | +1.80 [-1.00, +4.60] | 0.000 | 0.859 | 6.510 | 362.8 | 7.58 | 1499.9 | 0.0 | 3.8 |

`a4b:c2:r4@50` against the published arms:

| published arm | difference (pp) | 95% interval | Holm p | EffKV/canvas, ours / theirs |
|:---|---:|---:|---:|---:|
| `sota:mage@paper_k512_d2` | +0.60 | [-2.80, +3.80] | 1.000 | 4.914 / 2.747 |
| `sota:sparse_d@paper_short` | -1.20 | [-4.40, +2.00] | 1.000 | 4.914 / 4.282 |
| `sota:step_dllm@paper_short` | +1.40 | [-1.80, +4.60] | 1.000 | 4.914 / 5.446 |
| `sota:flashblock@tau2` | +0.20 | [-2.80, +3.20] | 1.000 | 4.914 / 4.695 |
| `sota:risa@paper_def` | -1.00 | [-4.20, +2.20] | 1.000 | 4.914 / 5.357 |
| `sota:blasst@paper_cal50` | -2.40 | [-5.20, +0.20] | 0.603 | 4.914 / 6.510 |

Flags: the most accurate published arm (sota:blasst@paper_cal50, 89.00) scores above the most accurate Stable-dLLM arm (a4b:c2:r4@50, 86.60); a4b:c2:r4@50 is dominated (at least the same score for no more EffKV per canvas) by sota:sparse_d@paper_short.

By level:

| arm | level1 | level2 | level3 | level4 | level5 |
|:---|---:|---:|---:|---:|---:|
| `native_dense` | 95.3 | 96.7 | 95.2 | 85.9 | 73.1 |
| `a4b:c2:r4@50` | 95.3 | 94.4 | 93.3 | 85.9 | 73.9 |
| `sota:mage@paper_k512_d2` | 97.7 | 94.4 | 93.3 | 81.2 | 75.4 |
| `sota:sparse_d@paper_short` | 93.0 | 94.4 | 94.3 | 84.4 | 79.9 |
| `sota:step_dllm@paper_short` | 88.4 | 94.4 | 89.5 | 84.4 | 75.4 |
| `sota:flashblock@tau2` | 97.7 | 94.4 | 94.3 | 82.8 | 74.6 |
| `sota:risa@paper_def` | 97.7 | 92.2 | 92.4 | 89.1 | 76.1 |
| `sota:blasst@paper_cal50` | 97.7 | 92.2 | 99.0 | 86.7 | 78.4 |

## Parity with earlier gates

SDAR-8B, RULER-32K (130), the 130 items that both runs share:

| arm | now | before | difference (pp) | EffKV/call now | before |
|:---|---:|---:|---:|---:|---:|
| `native_dense` | 67.33 | 67.22 | +0.12 | 1.000 | 1.000 |
| `allkept_fa4` | 67.33 | 67.03 | +0.31 | 1.000 | 1.000 |
| `a4b:c2:r4@95` | 63.64 | 65.18 | -1.54 | 0.163 | 0.163 |
| `sota:mage@paper_k1024_d2` | 45.23 | 45.33 | -0.10 | 0.171 | 0.172 |
| `sota:sparse_d@paper_r30` | 61.87 | 61.22 | +0.65 | 0.367 | 0.368 |
| `sota:step_dllm@paper_d4` | 57.54 | 57.46 | +0.08 | 0.378 | 0.378 |
| `sota:flashblock@tau2` | 32.08 | 33.01 | -0.94 | 0.247 | 0.231 |
| `sota:risa@paper_def` | 58.00 | 57.83 | +0.17 | 0.338 | 0.337 |
| `sota:blasst@paper_cal70` | 66.06 | 68.23 | -2.17 | 0.641 | 0.642 |
| `sota:sparse_d@nom95` | 50.81 | 53.19 | -2.38 | 0.143 | 0.145 |
| `sota:step_dllm@nom95` | 53.28 | 52.10 | +1.18 | 0.263 | 0.260 |
| `sota:blasst@cal95` | 62.15 | 64.15 | -2.00 | 0.534 | 0.534 |

LLaDA2.2-mini, RULER-32K (130), the 130 items that both runs share:

| arm | now | before | difference (pp) | EffKV/call now | before |
|:---|---:|---:|---:|---:|---:|
| `native_dense` | 89.91 | 89.15 | +0.76 | 1.000 | 1.000 |
| `allkept_fa4` | 89.91 | 88.10 | +1.81 | 1.000 | 1.000 |
| `a4b:c2:r4@95` | 91.09 | 89.97 | +1.12 | 0.249 | 0.243 |
| `sota:mage@paper_k1024_d2` | 86.85 | 86.13 | +0.72 | 0.345 | 0.339 |
| `sota:sparse_d@paper_r30` | 88.73 | 89.21 | -0.47 | 0.473 | 0.479 |
| `sota:step_dllm@paper_d4` | 84.67 | 85.13 | -0.46 | 0.419 | 0.425 |
| `sota:flashblock@tau2` | 86.72 | 88.36 | -1.64 | 0.713 | 0.733 |
| `sota:risa@paper_def` | 88.82 | 88.28 | +0.54 | 0.443 | 0.445 |
| `sota:blasst@paper_cal70` | 89.81 | 87.79 | +2.01 | 0.630 | 0.630 |
| `sota:sparse_d@nom95` | 85.53 | 86.46 | -0.94 | 0.266 | 0.276 |
| `sota:step_dllm@nom95` | 82.65 | 83.44 | -0.78 | 0.326 | 0.325 |
| `sota:blasst@cal95` | 87.00 | 88.85 | -1.85 | 0.542 | 0.543 |

LLaDA2.2-mini, RULER-128K (130), the 65 items that both runs share:

| arm | now | before | difference (pp) | EffKV/call now | before |
|:---|---:|---:|---:|---:|---:|
| `native_dense` | 86.51 | 86.67 | -0.15 | 1.000 | 1.000 |
| `allkept_fa4` | 86.51 | 88.21 | -1.69 | 1.000 | 1.000 |
| `a4b:c2:r4@95` | 84.31 | 84.21 | +0.10 | 0.227 | 0.240 |
| `sota:mage@paper_k1024_d2` | 85.28 | 83.44 | +1.85 | 0.297 | 0.299 |
| `sota:sparse_d@paper_r30` | 84.67 | 86.26 | -1.59 | 0.457 | 0.459 |
| `sota:step_dllm@paper_d4` | 84.41 | 82.31 | +2.10 | 0.420 | 0.415 |
| `sota:flashblock@tau2` | 84.97 | 83.33 | +1.64 | 0.643 | 0.648 |
| `sota:risa@paper_def` | 85.08 | 85.23 | -0.15 | 0.288 | 0.286 |
| `sota:blasst@paper_cal70` | 86.36 | 85.90 | +0.46 | 0.627 | 0.626 |
| `sota:sparse_d@nom95` | 85.28 | 83.00 | +2.28 | 0.263 | 0.271 |
| `sota:step_dllm@nom95` | 79.33 | 76.26 | +3.08 | 0.309 | 0.310 |
| `sota:blasst@cal95` | 86.87 | 85.08 | +1.79 | 0.543 | 0.543 |

## Limits of this lease

- No timing was measured, so nothing here is a speed claim. Skip and EffKV count reads, not seconds.
- The published methods are re-implementations on one common engine with settings frozen in Gate 2S-1, not the authors' code.
- Intervals describe the sampled items under greedy decoding with one seed. An interval that contains 0 means the difference is not resolved, not that the arms are equal.
- GPU time used: 7.68 h. All eight panels are complete.
