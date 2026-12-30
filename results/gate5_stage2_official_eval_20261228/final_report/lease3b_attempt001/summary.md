# Gate 5 Stage 2, Lease 3B: DiffusionGemma on LiveCodeBench v6, all nine arms, and the close of Stage 2

**In short.** DiffusionGemma's LiveCodeBench panel is now complete (9 of 9 arms), and with it Stage 2 (148 of 148 cells). The panel does not separate the methods: none of the 14 comparisons with our arms is resolved. Two published methods solve more problems than ours: RISA and BLASST reach 65.71%, against 63.43% for dense decoding and for our 50% arm. We can't claim an accuracy lead here.

- **Our arms read less.** The 50% arm solves as many problems as dense decoding (111 of 175) with 55% of its key and value reads per canvas. The 75% arm reads the least of all nine arms, 4.80 dense steps' worth per canvas against 14.79 for dense, and solves 62.29%. MAGE comes next with 5.92 and solves 59.43%.
- **RISA is the strongest published method here.** It solves 2.3 points more than our 50% arm for 10% more reads per canvas (9.04 against 8.19). Only three arms are not beaten in both score and reads by another one: our 75% arm, our 50% arm and RISA.
- **Gaps of a few points are chance on this panel.** FlashBlock computes the same attention as dense decoding, only with other rounding, and still changes the outcome of 24 of 175 problems. RISA and BLASST change 26.
- **"No loss" is not shown.** The intervals allow our 50% and 75% arms to be up to 5.7 and 6.9 points below dense decoding.
- **Both hosts give the same answers.** Five arms ran on host 126 and four on `mpk`. All 12 requests that were repeated on `mpk` before the run matched exactly.
- **No speed is claimed.** These counts are reads, not time.

## LiveCodeBench v6 increment, 175 problems, nine arms

| arm | solved % | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % | host | front |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 63.43 |  | 0.000 | 1.000 | 14.791 | 409.4 | 14.79 | 6713.2 | 4.0 | 7.4 | 126 |  |
| `a2:carry:r4@50` | 63.43 | +0.00 [-5.71, +5.71] | 0.496 | 0.565 | 8.186 | 408.1 | 14.49 | 6832.3 | 2.9 | 7.4 | 126 | yes |
| `a2:carry:r4@75` | 62.29 | -1.14 [-6.86, +4.01] | 0.744 | 0.318 | 4.798 | 438.3 | 15.11 | 7057.5 | 6.3 | 10.3 | 126 | yes |
| `sota:mage@paper_k512_d5` | 59.43 | -4.00 [-10.86, +2.86] | 0.185 | 0.314 | 5.922 | 563.5 | 18.85 | 7278.7 | 6.9 | 10.3 | 126 |  |
| `sota:sparse_d@paper_short` | 62.86 | -0.57 [-5.71, +4.57] | 0.190 | 0.665 | 9.712 | 419.0 | 14.61 | 6965.5 | 5.7 | 7.4 | 126 |  |
| `sota:step_dllm@paper_short` | 62.86 | -0.57 [-6.86, +5.71] | 0.062 | 0.807 | 12.929 | 470.5 | 16.02 | 7145.9 | 6.3 | 9.7 | mpk |  |
| `sota:flashblock@tau2` | 64.57 | +1.14 [-4.00, +6.86] | 0.000 | 1.000 | 14.735 | 408.2 | 14.73 | 6719.1 | 3.4 | 6.9 | mpk |  |
| `sota:risa@paper_def` | 65.71 | +2.29 [-3.43, +8.00] | 0.069 | 0.605 | 9.037 | 424.4 | 14.94 | 6918.3 | 4.6 | 9.1 | mpk | yes |
| `sota:blasst@paper_cal50` | 65.71 | +2.29 [-3.43, +8.00] | 0.000 | 0.698 | 10.147 | 420.8 | 14.54 | 7031.3 | 3.4 | 6.9 | mpk |  |

- **vs dense**: paired difference with a 95% bootstrap interval (10,000 draws, problems resampled within difficulties). An interval that contains 0 means the difference is not resolved, not that the arms are equal.
- **skip**: share of 64-token cache tiles of the five GLOBAL layers from which neither a key nor a value was read. BLASST reads every key, so its skip is low by this measure.
- **EffKV/call**: share of dense decoding's key and value reads in one denoising step. **EffKV/canvas** multiplies it by the steps per 256-token canvas (N/C). N: steps per problem. T: output tokens.
- **front**: no other arm solves at least as many problems for no more reads per canvas. These are counted reads, not time.

Flags: the most accurate published arm (sota:risa@paper_def, 65.71) scores above the most accurate Stable-dLLM arm (a2:carry:r4@50, 63.43).

### By difficulty

| arm | easy (43) | medium (52) | hard (80) |
|:---|---:|---:|---:|
| `native_dense` | 97.7 | 78.8 | 35.0 |
| `a2:carry:r4@50` | 95.3 | 80.8 | 35.0 |
| `a2:carry:r4@75` | 93.0 | 75.0 | 37.5 |
| `sota:mage@paper_k512_d5` | 100.0 | 67.3 | 32.5 |
| `sota:sparse_d@paper_short` | 97.7 | 76.9 | 35.0 |
| `sota:step_dllm@paper_short` | 95.3 | 73.1 | 38.8 |
| `sota:flashblock@tau2` | 100.0 | 73.1 | 40.0 |
| `sota:risa@paper_def` | 100.0 | 78.8 | 38.8 |
| `sota:blasst@paper_cal50` | 97.7 | 71.2 | 45.0 |

### The 14 comparisons

| Stable-dLLM arm | against | difference (pp) [95% interval] | p | p, Holm (14) | resolved |
|:---|---:|---:|---:|---:|---:|
| `a2:carry:r4@50` | `native_dense` | +0.00 [-5.71, +5.71] | 1.0000 | 1.0000 | no |
| `a2:carry:r4@50` | `sota:mage@paper_k512_d5` | +4.00 [-1.14, +9.14] | 0.1382 | 1.0000 | no |
| `a2:carry:r4@50` | `sota:sparse_d@paper_short` | +0.57 [-5.14, +6.29] | 0.9129 | 1.0000 | no |
| `a2:carry:r4@50` | `sota:step_dllm@paper_short` | +0.57 [-5.14, +6.86] | 0.9217 | 1.0000 | no |
| `a2:carry:r4@50` | `sota:flashblock@tau2` | -1.14 [-7.43, +4.57] | 0.7697 | 1.0000 | no |
| `a2:carry:r4@50` | `sota:risa@paper_def` | -2.29 [-7.43, +2.86] | 0.4608 | 1.0000 | no |
| `a2:carry:r4@50` | `sota:blasst@paper_cal50` | -2.29 [-8.57, +4.00] | 0.5467 | 1.0000 | no |
| `a2:carry:r4@75` | `native_dense` | -1.14 [-6.86, +4.01] | 0.7721 | 1.0000 | no |
| `a2:carry:r4@75` | `sota:mage@paper_k512_d5` | +2.86 [-3.43, +9.14] | 0.4250 | 1.0000 | no |
| `a2:carry:r4@75` | `sota:sparse_d@paper_short` | -0.57 [-6.29, +5.14] | 0.9395 | 1.0000 | no |
| `a2:carry:r4@75` | `sota:step_dllm@paper_short` | -0.57 [-6.30, +5.71] | 0.9461 | 1.0000 | no |
| `a2:carry:r4@75` | `sota:flashblock@tau2` | -2.29 [-8.57, +3.43] | 0.5145 | 1.0000 | no |
| `a2:carry:r4@75` | `sota:risa@paper_def` | -3.43 [-8.57, +1.71] | 0.2410 | 1.0000 | no |
| `a2:carry:r4@75` | `sota:blasst@paper_cal50` | -3.43 [-8.57, +1.71] | 0.2482 | 1.0000 | no |

Lease 3 corrected for 6 tests on this panel. The family now has 14, so its corrected p-values are replaced by the ones here. Differences, intervals and uncorrected p-values of those 6 tests are identical to Lease 3's.

## How much of this is chance

Problems solved, and problems whose outcome differs from dense decoding:

| arm | solved | gained | lost | changed |
|:---|---:|---:|---:|---:|
| `a2:carry:r4@50` | 111 | 13 | 13 | 26 |
| `a2:carry:r4@75` | 109 | 11 | 13 | 24 |
| `sota:mage@paper_k512_d5` | 104 | 15 | 22 | 37 |
| `sota:sparse_d@paper_short` | 110 | 10 | 11 | 21 |
| `sota:step_dllm@paper_short` | 110 | 15 | 16 | 31 |
| `sota:flashblock@tau2` | 113 | 13 | 11 | 24 |
| `sota:risa@paper_def` | 115 | 15 | 11 | 26 |
| `sota:blasst@paper_cal50` | 115 | 15 | 11 | 26 |

FlashBlock is a useful yardstick. It reuses a cached result only when fewer than 2 canvas tokens changed, which never happened here: all 357,175 layer calls read every key and value. It therefore computes the same attention as dense decoding, with other rounding, and still changes the outcome of 24 of 175 problems. If each of 24 changes went either way by chance, the net result would typically move by about 5 problems, or 2.8 points. A difference of that size between two arms is no evidence for one method over the other.

## Same answers on both hosts

Before the first arm, this host repeated 12 requests of host 126 and had to match them exactly: 10 of 10 dense answers (SHA-256 of the output tokens, N, T; up to 14,741 tokens) and 2 of 2 SparseD requests (N, C, T, score, eligible and kept tiles, EffKV) are identical. This is a test on a sample. It allows the two halves of the table to be read together; it does not prove that every request would agree.

| arm | problem | N | T | identical |
|:---|---:|---:|---:|---:|
| `native_dense` | 0 | 48 | 1243 | yes |
| `native_dense` | 3 | 275 | 5382 | yes |
| `native_dense` | 1 | 358 | 6805 | yes |
| `native_dense` | 2 | 31 | 781 | yes |
| `native_dense` | 4 | 645 | 9994 | yes |
| `native_dense` | 6 | 302 | 6915 | yes |
| `native_dense` | 5 | 46 | 1490 | yes |
| `native_dense` | 7 | 191 | 4054 | yes |
| `native_dense` | 9 | 1152 | 14741 | yes |
| `native_dense` | 8 | 22 | 474 | yes |
| `sota:sparse_d@paper_short` | 0 | 46 | 1324 | yes |
| `sota:sparse_d@paper_short` | 1 | 469 | 8219 | yes |

## Checks of the four new arms

| arm | problems | captures inside | non-finite layer calls | layer calls = 5 N | eligible tiles | graded |
|:---|---:|---:|---:|---:|---:|---:|
| `sota:step_dllm@paper_short` | 175 | 0 | 0 | 411,660 | 1,467,787,520 | graded 159, no_code 16 |
| `sota:flashblock@tau2` | 175 | 0 | 0 | 357,175 | 1,201,346,560 | graded 164, no_code 11 |
| `sota:risa@paper_def` | 175 | 0 | 0 | 371,365 | 1,274,297,440 | graded 159, no_code 16 |
| `sota:blasst@paper_cal50` | 175 | 0 | 0 | 368,235 | 1,263,731,680 | graded 162, no_code 13 |

## Stage 2 is complete

| part | host | panels | cells | GPU-h | folder |
|:---|---:|---:|---:|---:|---:|
| lease1 | 126 | sdar_ruler32k, sdar_longbench_v1, sdar_math500, llada_ruler32k, llada_ruler128k, llada_lcb_v6, llada_longbench_v1, llada_math500 | 92 | 7.68 | `lease1_attempt001` |
| lease2 | mpk | dg_math500, dg_longbench_v1 | 19 | 13.27 | `lease2_attempt001` |
| lease3 | 126 | dg_ruler32k, dg_ruler128k, dg_lcb_v6 | 33 | 11.37 | `lease3_attempt001` |
| lease3b | mpk | dg_lcb_v6 | 4 | 3.63 | `lease3b_attempt001` |

Together 148 cells (one arm on one whole panel) and the timing files at 1755 MHz in Lease 3's folder; `stage2_master_index.json` lists all of them.

## Limits and notes

- Stage 2 has 148 accuracy cells, not 155. The planning documents quote 151 of 155, but their own numbers per lease add up to 144 of 148, and the headline tables confirm that. No cell is missing.
- The official LiveCodeBench grader was not on this host. It was cloned from the public repository at the commit that host 126 used (28fef95e) and passed the same 9 known cases before the run.
- The longest of the ten dense answers in the check between the hosts has 14,741 tokens (the work order says 9,994, which is another of the ten).
- The first reservation (`reservation/lease3b`) failed within a second, before it touched the GPU: `gpu_reservation.py` ignores a `--gpu` option that stands after the folder name, so it asked for host 126's GPU, which does not exist here. The option now stands first; the second reservation is `reservation/lease3b_attempt002`, and the clock counts both.
- vLLM planned with 88% of the GPU memory instead of Lease 3's 90%. The cache has 6 GiB in both, and the check between the hosts ran with this setting.
- The published methods are re-implementations on one common engine with settings frozen before this stage, not the authors' code.
- One seed and 175 problems: differences of less than about 6 points cannot be resolved here.
- No speed was measured on this panel. The wall times in the per-item files are logs of an instrumented run.
- GPU time: 3.63 h here, 15.00 h with Lease 3.
