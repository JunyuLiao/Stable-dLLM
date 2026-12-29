# Gate 5 Stage 2, Lease 3: DiffusionGemma on the official panels, and the final timing suite

**In short.** On DiffusionGemma's two RULER panels, Stable-dLLM skips 95% of the cache tiles in the five long-range layers and scores within 1 point of dense decoding. A canvas is 1.25x faster at 32K and 1.80x faster at 128K (replayed steps with vLLM's layers). On short prompts there is no gain: at 8K our method is 3% to 4% slower than dense decoding on SDAR and LLaDA.

**Accuracy (DiffusionGemma, official panels)**

- **RULER-32K / 128K, 130 prompts each:** the 95% arm scores 90.77 / 90.27, dense 89.83 / 90.31. Both intervals contain 0 and reach down to about -1.1 and -2.6 points, so a small loss is not excluded.
- **Against the published methods on RULER:** 14 of 54 paired comparisons are resolved for Stable-dLLM after the Holm correction, none against it. Our three arms are close relatives, so these are not 14 independent findings. FlashBlock and BLASST with its paper setting also score within 0.3 points of dense, but save less.
- **Reads:** our most expensive arm reads 0.53 (32K) and 0.60 (128K) dense steps' worth of keys and values per canvas; the most economical published arm reads 1.08 and 1.09.
- **LiveCodeBench v6, 175 problems:** dense solves 63.43%, our 50% arm 63.43% and our 75% arm 62.29%, against 62.86% for SparseD and 59.43% for MAGE. No difference is resolved; our arms could be up to 5.7 (50%) and 6.9 points (75%) below dense. Our 75% arm reads 4.8 dense steps' worth per canvas, against 14.8 for dense, 9.7 for SparseD and 5.9 for MAGE. That is no speedup: no clean timing was made on these short prompts, and in the accuracy runs our two arms took as long as dense or slightly longer (about 1,540 and 1,610 s against 1,470 s). Step-dLLM, FlashBlock, RISA and BLASST were not run.
- **Guards:** all-kept equals dense in all 260 RULER answers; the `FULL` and `PIECEWISE` builds agree in 20 of 20 answers; 4.0% of dense LiveCodeBench answers are empty (limit 5%).

**Speed (one H100, clock locked at 1755 MHz, no graph captured in a timed run)**

- **SDAR and LLaDA, live decodes, 95% arm, same steps as fused dense decoding:**

| | 8K | 16K | 32K | 64K | 128K |
|:---|---:|---:|---:|---:|---:|
| SDAR | 0.97x (B=8) | 1.07x (B=8) | 1.32x (B=8), 1.25x (B=4), 1.08x (B=1) | 1.45x (B=4) | |
| LLaDA | 0.96x (B=8) | 1.04x (B=8), 1.01x (B=1) | 1.17x (B=8), 1.04x (B=1) | 1.39x (B=8) | 1.37x (B=4) |

- **DiffusionGemma, live, per step, 95% arm:** 1.01x at 4K, 1.02x at 8K, 1.08x at 16K, 1.16x at 32K, 1.29x at 64K, 1.52x at 128K with vLLM's layers, and 1.18x and 1.64x at 32K and 128K with the native ones. Live gains are smaller than replayed ones (1.23x and 1.86x) because each live step also contains about 6 to 9 ms outside the replayed pass.
- **Failed check:** `k_min = 1536` was to stay above 1.00x at 8K. Live it gives 0.97x on SDAR and 0.96x on LLaDA. Stage 1B's 1.037x and 1.003x were replayed times.
- **SDAR's speed costs accuracy at 32K:** its 90% and 95% arms were 3.9 and 3.7 points below dense in Lease 1.
- **Official kernels, one layer, on tile maps of real decodes, eight calls per graph:** ours is 1.06x to 1.47x faster than MAGE's and 1.57x to 4.86x faster than SparseD's. With independent random maps per head MAGE's kernel is faster at 90% and 95% skip, and with one call per graph also at LLaDA 8x32K, 95%.

**ERR-001 is closed.** The earlier live runs at batch 4 and 8 skipped about 90.6% of the tiles where 95% was stated. Here the 95% arms skip 94.9% to 95.0% in every live cell from 32K on. At 16K the 1,536-token minimum allows 90.5% and at 8K 81%. The same passes take the same time live and replayed within 0.5% on SDAR. On LLaDA they are 0.6% to 3.8% slower live in every arm, dense included; the cause is not known.

## How to read the tables

- **Score** is accuracy or the official metric, 0-100. RULER averages over its 13 tasks, LiveCodeBench over problems.
- **Skip** is the share of 64-token cache tiles, in DiffusionGemma's five GLOBAL layers, that no key or value was read from. BLASST reads every key, so its skip is low by this measure.
- **EffKV/call** is the share of dense decoding's key and value reads in one denoising step (dense = 1). **EffKV/canvas** multiplies it by the steps per 256-token canvas (N/C).
- **vs dense** is the paired difference to `native_dense` with a 95% bootstrap interval. `*` marks Stable-dLLM differences that hold after the Holm correction within the panel.
- **Equal-step speedup** compares the time of the same steps with dense decoding: vLLM's dense path for DiffusionGemma, and fused dense, our fastest dense version, for SDAR and LLaDA. **Per-canvas (or per-block) speedup** also counts how many steps a method needs and compares with the better dense arm.

## D4. DiffusionGemma, RULER-32K (130)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 89.83 |  | 0.000 | 1.000 | 2.435 | 4.9 | 2.43 | 27.2 | 0.0 | 0.8 |
| `allkept_fa4` | 89.83 | +0.00 [+0.00, +0.00] | 0.000 | 1.000 | 2.435 | 4.9 | 2.43 | 27.2 | 0.0 | 0.8 |
| `a2:carry:r4@95` | 90.77 | +0.94 [-1.13, +3.31] | 0.947 | 0.119 | 0.283 | 4.8 | 2.39 | 25.3 | 0.0 | 0.0 |
| `a2:carry:r4@90` | 89.01 | -0.82 [-2.77, +0.77] | 0.898 | 0.168 | 0.414 | 4.9 | 2.46 | 26.6 | 0.0 | 1.5 |
| `a2:carry:r4@85` | 90.50 | +0.67 [-1.63, +3.00] | 0.848 | 0.220 | 0.531 | 4.8 | 2.41 | 26.0 | 0.0 | 1.5 |
| `sota:mage@paper_k1024_d5` | 86.73 | -3.10 [-5.86, -0.81] | 0.135 | 0.544 | 1.343 | 4.9 | 2.47 | 27.0 | 0.0 | 1.5 |
| `sota:sparse_d@paper_r30` | 89.55 | -0.28 [-3.09, +2.42] | 0.417 | 0.582 | 1.452 | 5.0 | 2.49 | 27.2 | 0.0 | 1.5 |
| `sota:step_dllm@paper_d4` | 87.29 | -2.54 [-4.92, -0.58] | 0.287 | 0.587 | 1.546 | 5.3 | 2.63 | 26.8 | 0.0 | 1.5 |
| `sota:flashblock@tau2` | 90.17 | +0.33 [-0.71, +1.47] | 0.000 | 1.000 | 2.419 | 4.8 | 2.42 | 27.6 | 0.0 | 0.8 |
| `sota:risa@paper_def` | 88.60 | -1.23 [-4.19, +1.54] | 0.199 | 0.563 | 1.408 | 5.0 | 2.50 | 27.5 | 0.0 | 0.8 |
| `sota:blasst@paper_cal70` | 89.92 | +0.09 [-2.36, +2.49] | 0.000 | 0.534 | 1.267 | 4.7 | 2.37 | 25.5 | 0.0 | 0.0 |
| `sota:sparse_d@nom95` | 85.33 | -4.50 [-7.69, -1.31] | 0.575 | 0.424 | 1.082 | 5.1 | 2.55 | 26.7 | 0.0 | 1.5 |
| `sota:step_dllm@nom95` | 87.03 | -2.81 [-5.65, -0.12] | 0.437 | 0.453 | 1.293 | 5.7 | 2.85 | 26.6 | 0.0 | 2.3 |
| `sota:blasst@cal95` | 89.92 | +0.09 [-2.36, +2.49] | 0.000 | 0.534 | 1.267 | 4.7 | 2.37 | 25.5 | 0.0 | 0.0 |

Flags: none. No published arm matches a Stable-dLLM arm at equal or lower EffKV per canvas, and no Stable-dLLM arm is more than 2 pp below dense.

By task:

| arm | cwe | fwe | niah_multikey_1 | niah_multikey_2 | niah_multikey_3 | niah_multiquery | niah_multivalue | niah_single_1 | niah_single_2 | niah_single_3 | qa_1 | qa_2 | vt |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 98.0 | 93.3 | 100.0 | 100.0 | 80.0 | 100.0 | 92.5 | 100.0 | 100.0 | 100.0 | 60.0 | 50.0 | 94.0 |
| `allkept_fa4` | 98.0 | 93.3 | 100.0 | 100.0 | 80.0 | 100.0 | 92.5 | 100.0 | 100.0 | 100.0 | 60.0 | 50.0 | 94.0 |
| `a2:carry:r4@95` | 92.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 100.0 | 100.0 | 60.0 | 50.0 | 98.0 |
| `a2:carry:r4@90` | 94.0 | 96.7 | 100.0 | 100.0 | 80.0 | 100.0 | 92.5 | 100.0 | 100.0 | 100.0 | 50.0 | 50.0 | 94.0 |
| `a2:carry:r4@85` | 99.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 87.5 | 100.0 | 100.0 | 100.0 | 60.0 | 40.0 | 100.0 |
| `sota:mage@paper_k1024_d5` | 97.0 | 90.0 | 100.0 | 100.0 | 80.0 | 100.0 | 82.5 | 100.0 | 100.0 | 100.0 | 40.0 | 40.0 | 98.0 |
| `sota:sparse_d@paper_r30` | 95.0 | 96.7 | 100.0 | 100.0 | 80.0 | 100.0 | 92.5 | 100.0 | 100.0 | 100.0 | 60.0 | 40.0 | 100.0 |
| `sota:step_dllm@paper_d4` | 96.0 | 93.3 | 100.0 | 100.0 | 80.0 | 100.0 | 77.5 | 100.0 | 100.0 | 100.0 | 50.0 | 40.0 | 98.0 |
| `sota:flashblock@tau2` | 100.0 | 96.7 | 100.0 | 100.0 | 80.0 | 100.0 | 87.5 | 100.0 | 100.0 | 100.0 | 60.0 | 50.0 | 98.0 |
| `sota:risa@paper_def` | 98.0 | 93.3 | 100.0 | 100.0 | 90.0 | 100.0 | 92.5 | 100.0 | 100.0 | 100.0 | 40.0 | 40.0 | 98.0 |
| `sota:blasst@paper_cal70` | 94.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 85.0 | 100.0 | 100.0 | 100.0 | 60.0 | 40.0 | 100.0 |
| `sota:sparse_d@nom95` | 56.0 | 93.3 | 100.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 100.0 | 100.0 | 50.0 | 40.0 | 80.0 |
| `sota:step_dllm@nom95` | 93.0 | 93.3 | 100.0 | 100.0 | 90.0 | 100.0 | 75.0 | 100.0 | 100.0 | 100.0 | 50.0 | 40.0 | 90.0 |
| `sota:blasst@cal95` | 94.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 85.0 | 100.0 | 100.0 | 100.0 | 60.0 | 40.0 | 100.0 |

## D5. DiffusionGemma, RULER-128K (130)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 90.31 |  | 0.000 | 1.000 | 2.677 | 5.4 | 2.68 | 26.3 | 0.0 | 0.8 |
| `allkept_fa4` | 90.31 | +0.00 [+0.00, +0.00] | 0.000 | 1.000 | 2.677 | 5.4 | 2.68 | 26.3 | 0.0 | 0.8 |
| `a2:carry:r4@95` | 90.27 | -0.04 [-2.62, +2.46] | 0.949 | 0.117 | 0.324 | 5.5 | 2.76 | 25.4 | 0.0 | 0.8 |
| `a2:carry:r4@90` | 89.58 | -0.73 [-3.85, +2.19] | 0.899 | 0.169 | 0.476 | 5.6 | 2.82 | 26.2 | 0.0 | 0.8 |
| `a2:carry:r4@85` | 91.00 | +0.69 [-1.50, +2.96] | 0.849 | 0.218 | 0.598 | 5.5 | 2.75 | 26.3 | 0.0 | 2.3 |
| `sota:mage@paper_k1024_d5` | 86.82 | -3.49 [-5.51, -1.88] | 0.353 | 0.491 | 1.376 | 5.6 | 2.80 | 26.6 | 0.0 | 2.3 |
| `sota:sparse_d@paper_r30` | 88.23 | -2.08 [-5.27, +1.15] | 0.469 | 0.531 | 1.612 | 6.1 | 3.04 | 26.3 | 0.0 | 0.8 |
| `sota:step_dllm@paper_d4` | 85.92 | -4.38 [-7.42, -1.58] | 0.331 | 0.528 | 2.193 | 8.3 | 4.15 | 25.9 | 0.0 | 1.5 |
| `sota:flashblock@tau2` | 90.50 | +0.19 [-1.23, +2.08] | 0.000 | 1.000 | 2.685 | 5.4 | 2.68 | 25.9 | 0.0 | 0.8 |
| `sota:risa@paper_def` | 71.23 | -19.08 [-22.23, -15.77] | 0.581 | 0.288 | 1.211 | 8.4 | 4.21 | 25.0 | 0.0 | 0.8 |
| `sota:blasst@paper_cal70` | 90.23 | -0.08 [-2.00, +1.46] | 0.000 | 0.573 | 1.541 | 5.4 | 2.69 | 25.5 | 0.0 | 0.8 |
| `sota:sparse_d@nom95` | 87.81 | -2.50 [-4.81, -0.12] | 0.603 | 0.397 | 1.089 | 5.5 | 2.74 | 25.8 | 0.0 | 0.8 |
| `sota:step_dllm@nom95` | 83.00 | -7.31 [-10.58, -4.15] | 0.507 | 0.363 | 1.643 | 9.0 | 4.52 | 25.5 | 0.0 | 0.0 |
| `sota:blasst@cal95` | 88.92 | -1.38 [-4.23, +1.31] | 0.000 | 0.513 | 1.287 | 5.0 | 2.51 | 25.2 | 0.0 | 0.8 |

Flags: none. No published arm matches a Stable-dLLM arm at equal or lower EffKV per canvas, and no Stable-dLLM arm is more than 2 pp below dense.

By task:

| arm | cwe | fwe | niah_multikey_1 | niah_multikey_2 | niah_multikey_3 | niah_multiquery | niah_multivalue | niah_single_1 | niah_single_2 | niah_single_3 | qa_1 | qa_2 | vt |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 64.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 80.0 | 100.0 | 100.0 | 100.0 | 80.0 | 60.0 | 100.0 |
| `allkept_fa4` | 64.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 80.0 | 100.0 | 100.0 | 100.0 | 80.0 | 60.0 | 100.0 |
| `a2:carry:r4@95` | 68.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 87.5 | 100.0 | 100.0 | 100.0 | 80.0 | 40.0 | 98.0 |
| `a2:carry:r4@90` | 76.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 82.5 | 100.0 | 100.0 | 100.0 | 80.0 | 40.0 | 96.0 |
| `a2:carry:r4@85` | 75.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 80.0 | 100.0 | 100.0 | 100.0 | 80.0 | 50.0 | 98.0 |
| `sota:mage@paper_k1024_d5` | 40.0 | 96.7 | 100.0 | 100.0 | 80.0 | 100.0 | 80.0 | 100.0 | 100.0 | 100.0 | 80.0 | 60.0 | 92.0 |
| `sota:sparse_d@paper_r30` | 71.0 | 100.0 | 100.0 | 100.0 | 70.0 | 100.0 | 80.0 | 100.0 | 100.0 | 100.0 | 80.0 | 50.0 | 96.0 |
| `sota:step_dllm@paper_d4` | 73.0 | 100.0 | 100.0 | 100.0 | 50.0 | 100.0 | 70.0 | 100.0 | 100.0 | 100.0 | 80.0 | 50.0 | 94.0 |
| `sota:flashblock@tau2` | 67.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 77.5 | 100.0 | 100.0 | 100.0 | 80.0 | 60.0 | 92.0 |
| `sota:risa@paper_def` | 27.0 | 100.0 | 100.0 | 30.0 | 0.0 | 97.5 | 67.5 | 100.0 | 100.0 | 100.0 | 80.0 | 50.0 | 74.0 |
| `sota:blasst@paper_cal70` | 73.0 | 100.0 | 100.0 | 100.0 | 90.0 | 100.0 | 80.0 | 100.0 | 100.0 | 100.0 | 80.0 | 50.0 | 100.0 |
| `sota:sparse_d@nom95` | 38.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 77.5 | 100.0 | 100.0 | 100.0 | 80.0 | 50.0 | 96.0 |
| `sota:step_dllm@nom95` | 65.0 | 100.0 | 100.0 | 90.0 | 30.0 | 97.5 | 72.5 | 100.0 | 100.0 | 100.0 | 80.0 | 50.0 | 94.0 |
| `sota:blasst@cal95` | 65.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 75.0 | 100.0 | 100.0 | 100.0 | 80.0 | 40.0 | 96.0 |

## D3. DiffusionGemma, LiveCodeBench v6 increment (175)

| arm | score | vs dense (pp) | skip | EffKV/call | EffKV/canvas | N | N/C | T | empty % | at cap % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 63.43 |  | 0.000 | 1.000 | 14.791 | 409.4 | 14.79 | 6713.2 | 4.0 | 7.4 |
| `a2:carry:r4@50` | 63.43 | +0.00 [-5.71, +5.71] | 0.496 | 0.565 | 8.186 | 408.1 | 14.49 | 6832.3 | 2.9 | 7.4 |
| `a2:carry:r4@75` | 62.29 | -1.14 [-6.86, +4.01] | 0.744 | 0.318 | 4.798 | 438.3 | 15.11 | 7057.5 | 6.3 | 10.3 |
| `sota:mage@paper_k512_d5` | 59.43 | -4.00 [-10.86, +2.86] | 0.185 | 0.314 | 5.922 | 563.5 | 18.85 | 7278.7 | 6.9 | 10.3 |
| `sota:sparse_d@paper_short` | 62.86 | -0.57 [-5.71, +4.57] | 0.190 | 0.665 | 9.712 | 419.0 | 14.61 | 6965.5 | 5.7 | 7.4 |

Flags: none. No published arm that was run matches a Stable-dLLM arm at equal or lower EffKV per canvas, and no Stable-dLLM arm is more than 2 pp below dense.

By difficulty:

| arm | easy | medium | hard |
|:---|---:|---:|---:|
| `native_dense` | 97.7 | 78.8 | 35.0 |
| `a2:carry:r4@50` | 95.3 | 80.8 | 35.0 |
| `a2:carry:r4@75` | 93.0 | 75.0 | 37.5 |
| `sota:mage@paper_k512_d5` | 100.0 | 67.3 | 32.5 |
| `sota:sparse_d@paper_short` | 97.7 | 76.9 | 35.0 |

Not run or not complete: `sota:step_dllm@paper_short`, `sota:flashblock@tau2`, `sota:risa@paper_def`, `sota:blasst@paper_cal50`.

## Parity

DiffusionGemma, RULER-32K (130) against Gate 2S-2 (same 130 prompts, item by item):

| arm | now | Gate 2S-2 | difference (pp) | N/C now / before | identical outputs |
|:---|---:|---:|---:|---:|---:|
| `allkept_fa4` | 89.83 | 89.83 | +0.00 | 2.43 / 2.43 | 130/130 |
| `native_dense` | 89.83 | 89.83 | +0.00 | 2.43 / 2.43 | 130/130 |
| `sota:blasst@cal95` | 89.92 | 90.00 | -0.08 | 2.37 / 2.37 | 129/130 |
| `sota:blasst@paper_cal70` | 89.92 | 90.00 | -0.08 | 2.37 / 2.37 | 129/130 |
| `sota:flashblock@tau2` | 90.17 | 90.17 | +0.00 | 2.42 / 2.42 | 130/130 |
| `sota:mage@paper_k1024_d5` | 86.73 | 86.73 | +0.00 | 2.47 / 2.48 | 129/130 |
| `sota:risa@paper_def` | 88.60 | 88.60 | +0.00 | 2.50 / 2.50 | 128/130 |
| `sota:sparse_d@nom95` | 85.33 | 85.49 | -0.15 | 2.55 / 2.56 | 128/130 |
| `sota:sparse_d@paper_r30` | 89.55 | 89.55 | +0.00 | 2.49 / 2.51 | 129/130 |
| `sota:step_dllm@nom95` | 87.03 | 86.60 | +0.42 | 2.85 / 2.86 | 127/130 |
| `sota:step_dllm@paper_d4` | 87.29 | 87.49 | -0.19 | 2.63 / 2.64 | 129/130 |

DiffusionGemma, RULER-128K (130) against Gate 2S-2 (panel means only: Gate 2S-2 ran 65 other prompts from its own generator run (none is shared), so this is no parity test; difference_pp takes the orig65 half):

| arm | now | Gate 2S-2 | difference (pp) | N/C now / before | identical outputs |
|:---|---:|---:|---:|---:|---:|
| `allkept_fa4` | 90.31 | 88.00 | +2.38 | 2.68 / 3.02 | other prompts |
| `native_dense` | 90.31 | 88.00 | +2.38 | 2.68 / 3.02 | other prompts |
| `sota:blasst@cal95` | 88.92 | 83.72 | +4.82 | 2.51 / 2.90 | other prompts |
| `sota:blasst@paper_cal70` | 90.23 | 88.08 | +1.92 | 2.69 / 2.78 | other prompts |
| `sota:flashblock@tau2` | 90.50 | 86.38 | +2.85 | 2.68 / 3.13 | other prompts |
| `sota:mage@paper_k1024_d5` | 86.82 | 86.77 | -0.67 | 2.80 / 3.02 | other prompts |
| `sota:risa@paper_def` | 71.23 | 69.79 | -0.18 | 4.21 / 4.03 | other prompts |
| `sota:sparse_d@nom95` | 87.81 | 85.03 | +1.05 | 2.74 / 3.16 | other prompts |
| `sota:sparse_d@paper_r30` | 88.23 | 83.38 | +0.31 | 3.04 / 3.64 | other prompts |
| `sota:step_dllm@nom95` | 83.00 | 82.23 | -3.00 | 4.52 / 4.76 | other prompts |
| `sota:step_dllm@paper_d4` | 85.92 | 84.85 | +0.46 | 4.15 / 4.48 | other prompts |

## DiffusionGemma: time per step and per request, FULL build, 1755 MHz

`step` is the replayed step (mean over the schedule with 8 calls per canvas), `live` the measured decoding of whole requests with up to 768 output tokens and native stopping.

vllm layers:

| prompt | arm | step ms | step speedup | live ms/step | live speedup per step | live speedup, decoding | crossover, step / live (cached tokens) | lowest clock, step / live |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | `a2:carry:r4@85` | 15.40 | 1.006x | 22.12 | 1.007x | 0.952x | <= 4352 / <= 4352 | 1755 / 1755 |
| 4096 | `a2:carry:r4@95` | 15.40 | 1.006x | 22.13 | 1.006x | 0.952x | <= 4352 / <= 4352 | 1755 / 1755 |
| 8192 | `a2:carry:r4@85` | 15.53 | 1.039x | 22.19 | 1.018x | 1.236x | <= 4352 / <= 4352 | 1755 / 1755 |
| 8192 | `a2:carry:r4@95` | 15.53 | 1.038x | 22.22 | 1.017x | 1.234x | <= 4352 / <= 4352 | 1755 / 1755 |
| 16384 | `a2:carry:r4@85` | 15.35 | 1.092x | 22.64 | 1.057x | 1.121x | <= 4352 / <= 4352 | 1755 / 1755 |
| 16384 | `a2:carry:r4@95` | 15.07 | 1.112x | 22.19 | 1.078x | 0.959x | <= 4352 / <= 4352 | 1755 / 1755 |
| 32768 | `a2:carry:r4@85` | 16.41 | 1.185x | 23.65 | 1.127x | 1.141x | <= 4352 / <= 4352 | 1755 / 1755 |
| 32768 | `a2:carry:r4@95` | 15.87 | 1.225x | 22.88 | 1.165x | 1.171x | <= 4352 / <= 4352 | 1755 / 1755 |
| 65536 | `a2:carry:r4@85` | 17.92 | 1.346x | 25.89 | 1.222x | 1.549x | <= 4352 / <= 4352 | 1755 / 1755 |
| 65536 | `a2:carry:r4@95` | 16.42 | 1.468x | 24.48 | 1.292x | 1.582x | <= 4352 / <= 4352 | 1755 / 1755 |
| 90112 | `a2:carry:r4@85` | 18.67 | 1.451x | 27.51 | 1.298x | 1.458x | <= 4352 / <= 4352 | 1755 / 1755 |
| 90112 | `a2:carry:r4@95` | 16.56 | 1.636x | 25.78 | 1.386x | 1.643x | <= 4352 / <= 4352 | 1755 / 1755 |
| 131072 | `a2:carry:r4@85` | 20.68 | 1.594x | 30.27 | 1.383x | 1.626x | <= 4352 / <= 4352 | 1755 / 1755 |
| 131072 | `a2:carry:r4@95` | 17.70 | 1.862x | 27.60 | 1.517x | 1.882x | <= 4352 / <= 4352 | 1755 / 1755 |

native layers:

| prompt | arm | step ms | step speedup | live ms/step | live speedup per step | live speedup, decoding | crossover, step / live (cached tokens) | lowest clock, step / live |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | `a2:carry:r4@85` | 12.28 | 1.002x | 18.51 | 1.004x | 0.997x | <= 4352 / <= 4352 | 1755 / 1755 |
| 4096 | `a2:carry:r4@95` | 12.27 | 1.003x | 18.50 | 1.004x | 0.997x | <= 4352 / <= 4352 | 1755 / 1755 |
| 8192 | `a2:carry:r4@85` | 12.31 | 1.047x | 18.54 | 1.028x | 1.219x | <= 4352 / <= 4352 | 1755 / 1755 |
| 8192 | `a2:carry:r4@95` | 12.31 | 1.046x | 18.54 | 1.028x | 1.219x | <= 4352 / <= 4352 | 1755 / 1755 |
| 16384 | `a2:carry:r4@85` | 12.10 | 1.117x | 18.84 | 1.075x | 0.902x | <= 4352 / <= 4352 | 1755 / 1755 |
| 16384 | `a2:carry:r4@95` | 11.91 | 1.135x | 18.72 | 1.082x | 1.096x | <= 4352 / <= 4352 | 1755 / 1755 |
| 32768 | `a2:carry:r4@85` | 13.17 | 1.228x | 20.30 | 1.127x | 1.579x | <= 4352 / <= 4352 | 1755 / 1755 |
| 32768 | `a2:carry:r4@95` | 12.62 | 1.281x | 19.40 | 1.180x | 1.519x | <= 4352 / <= 4352 | 1755 / 1755 |
| 65536 | `a2:carry:r4@85` | 14.60 | 1.430x | 22.36 | 1.258x | 1.618x | <= 4352 / <= 4352 | 1755 / 1755 |
| 65536 | `a2:carry:r4@95` | 13.17 | 1.586x | 20.73 | 1.358x | 1.527x | <= 4352 / <= 4352 | 1755 / 1755 |
| 90112 | `a2:carry:r4@85` | 15.51 | 1.542x | 24.23 | 1.329x | 1.550x | <= 4352 / <= 4352 | 1755 / 1755 |
| 90112 | `a2:carry:r4@95` | 13.28 | 1.801x | 21.74 | 1.480x | 1.581x | <= 4352 / <= 4352 | 1755 / 1755 |
| 131072 | `a2:carry:r4@85` | 17.42 | 1.703x | 25.87 | 1.500x | 1.018x | <= 4352 / <= 4352 | 1755 / 1755 |
| 131072 | `a2:carry:r4@95` | 14.41 | 2.060x | 23.67 | 1.640x | 1.585x | <= 4352 / <= 4352 | 1755 / 1755 |

## DiffusionGemma: accuracy against time per canvas

Ours is a measured step. A published method is the measured dense step with its five GLOBAL layers replaced by dense and sparse layers in the shares that its panel run had, plus one pass over the keys per selection; ranking is not charged, which favours the published methods.

32K:

| arm | score | N/C | ms/step | equal-step speedup | ms/canvas | per-canvas speedup | native layers | Pareto front |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 89.83 | 2.43 | 19.44 | 1.000x | 47.3 | 1.000x | 1.000x |  |
| `allkept_fa4` | 89.83 | 2.43 | 19.46 | 0.999x | 47.4 | 0.999x | 0.996x |  |
| `a2:carry:r4@95` | 90.77 | 2.39 | 15.89 | 1.224x | 37.9 | 1.247x | 1.304x | yes |
| `a2:carry:r4@90` | 89.01 | 2.46 | 16.11 | 1.206x | 39.7 | 1.193x | 1.249x |  |
| `a2:carry:r4@85` | 90.50 | 2.41 | 16.44 | 1.182x | 39.6 | 1.194x | 1.236x |  |
| `sota:mage@paper_k1024_d5` | 86.73 | 2.47 | 18.04 | 1.077x | 44.5 | 1.062x | 1.079x |  |
| `sota:sparse_d@paper_r30` | 89.55 | 2.49 | 18.33 | 1.060x | 45.7 | 1.036x | 1.049x |  |
| `sota:step_dllm@paper_d4` | 87.30 | 2.63 | 18.48 | 1.052x | 48.7 | 0.972x | 0.982x |  |
| `sota:flashblock@tau2` | 90.17 | 2.42 | 19.44 | 1.000x | 47.0 | 1.006x | 1.006x |  |
| `sota:risa@paper_def` | 88.60 | 2.50 | 17.47 | 1.113x | 43.7 | 1.084x | 1.109x |  |
| `sota:blasst@paper_cal70` | 89.92 | 2.37 | 17.31 | 1.123x | 41.1 | 1.152x | 1.182x |  |
| `sota:sparse_d@nom95` | 85.33 | 2.55 | 17.64 | 1.102x | 45.0 | 1.052x | 1.074x |  |
| `sota:step_dllm@nom95` | 87.03 | 2.85 | 17.70 | 1.098x | 50.5 | 0.937x | 0.956x |  |
| `sota:blasst@cal95` | 89.92 | 2.37 | 17.31 | 1.123x | 41.1 | 1.152x | 1.182x |  |

128K:

| arm | score | N/C | ms/step | equal-step speedup | ms/canvas | per-canvas speedup | native layers | Pareto front |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_dense` | 90.31 | 2.68 | 32.95 | 1.000x | 88.2 | 1.000x | 1.000x |  |
| `allkept_fa4` | 90.31 | 2.68 | 32.87 | 1.003x | 88.0 | 1.003x | 1.000x |  |
| `a2:carry:r4@95` | 90.27 | 2.76 | 17.76 | 1.856x | 49.0 | 1.799x | 1.989x | yes |
| `a2:carry:r4@90` | 89.58 | 2.82 | 19.25 | 1.712x | 54.3 | 1.626x | 1.771x |  |
| `a2:carry:r4@85` | 91.00 | 2.75 | 20.75 | 1.588x | 57.1 | 1.546x | 1.651x | yes |
| `sota:mage@paper_k1024_d5` | 86.82 | 2.80 | 26.19 | 1.258x | 73.4 | 1.201x | 1.237x |  |
| `sota:sparse_d@paper_r30` | 88.23 | 3.04 | 27.17 | 1.213x | 82.6 | 1.069x | 1.094x |  |
| `sota:step_dllm@paper_d4` | 85.92 | 4.15 | 27.61 | 1.194x | 114.6 | 0.770x | 0.787x |  |
| `sota:flashblock@tau2` | 90.50 | 2.68 | 32.95 | 1.000x | 88.5 | 0.997x | 0.997x |  |
| `sota:risa@paper_def` | 71.23 | 4.21 | 20.53 | 1.605x | 86.5 | 1.020x | 1.093x |  |
| `sota:blasst@paper_cal70` | 90.23 | 2.69 | 25.78 | 1.278x | 69.4 | 1.271x | 1.311x |  |
| `sota:sparse_d@nom95` | 87.81 | 2.74 | 25.19 | 1.308x | 69.1 | 1.277x | 1.322x |  |
| `sota:step_dllm@nom95` | 83.00 | 4.52 | 23.81 | 1.384x | 107.7 | 0.819x | 0.855x |  |
| `sota:blasst@cal95` | 88.92 | 2.51 | 23.65 | 1.393x | 59.3 | 1.487x | 1.555x |  |

## SDAR and LLaDA: live decodes and their composed times (closes ERR-001)

`W` is the wall time of a batched decode at the lock; `composed` the sum of replayed pass costs over the passes that this decode really took. Skip is counted from the tables of the same decode.

The equal-step speedup compares each arm with fused dense decoding for the same steps of the same requests. Time per request step alone would mislead in a batch, because requests stop at different times and a pass with fewer active requests costs more per request. Dense time for a given schedule is a least-squares fit to dense decoding's own live passes. On held-out passes its total is off by at most 0.8%; on native dense decoding, which has a kind of pass that the fit never saw, by at most 2.4%. The own-step speedup also contains how many steps each arm happened to need on these few timing prompts, so it is no result about the methods; the official step counts are used in the next table.

| cell | arm | skip, sparse steps | W ms | W / composed | device / composed | live / replay, same passes | equal-step speedup | own-step speedup | lowest clock |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sdar 1x32K | `a4b:c2:r4@85` | 0.849 | 2459.5 | 1.011 | 0.999 | 0.999 | 1.046x | 1.082x | 1755 |
| sdar 1x32K | `a4b:c2:r4@90` | 0.899 | 1328.4 | 1.013 | 1.001 | 1.001 | 1.056x | 2.004x | 1755 |
| sdar 1x32K | `a4b:c2:r4@95` | 0.949 | 1197.1 | 1.014 | 1.001 | 1.002 | 1.080x | 2.224x | 1755 |
| sdar 1x32K | `allkept_fa4` | 0.000 | 3013.4 | 1.011 | 1.001 | 1.001 | 0.883x | 0.883x | 1755 |
| sdar 1x32K | `dense_fused` | 0.000 | 2661.6 | 1.012 | 1.000 | 1.002 | 1.000x | 1.000x | 1755 |
| sdar 1x32K | `native_dense` | 0.000 | 2720.2 | 1.010 | 0.999 | 1.000 | 0.944x | 0.979x | 1755 |
| sdar 4x32K | `a4b:c2:r4@85` | 0.849 | 2767.3 | 1.005 | 0.994 | 0.995 | 1.070x | 1.039x | 1755 |
| sdar 4x32K | `a4b:c2:r4@90` | 0.899 | 1689.0 | 1.008 | 0.997 | 0.997 | 1.173x | 1.702x | 1755 |
| sdar 4x32K | `a4b:c2:r4@95` | 0.949 | 1613.7 | 1.016 | 1.002 | 0.997 | 1.249x | 1.781x | 1755 |
| sdar 4x32K | `allkept_fa4` | 0.000 | 3507.0 | 1.013 | 1.004 | 0.997 | 0.848x | 0.820x | 1755 |
| sdar 4x32K | `dense_fused` | 0.000 | 2976.1 | 1.008 | 0.999 | 0.998 | 0.999x | 0.966x | 1755 |
| sdar 4x32K | `native_dense` | 0.000 | 2874.1 | 1.000 | 0.991 | 0.999 | 0.968x | 1.000x | 1755 |
| sdar 4x64K | `a4b:c2:r4@85` | 0.850 | 2215.6 | 1.014 | 1.004 | 0.996 | 1.363x | 1.192x | 1755 |
| sdar 4x64K | `a4b:c2:r4@90` | 0.900 | 2039.1 | 1.004 | 0.995 | 0.996 | 1.441x | 1.295x | 1755 |
| sdar 4x64K | `a4b:c2:r4@95` | 0.950 | 2567.1 | 1.009 | 0.998 | 0.998 | 1.450x | 1.028x | 1755 |
| sdar 4x64K | `allkept_fa4` | 0.000 | 3091.9 | 1.008 | 1.002 | 0.998 | 0.854x | 0.854x | 1755 |
| sdar 4x64K | `dense_fused` | 0.000 | 2640.3 | 0.992 | 0.986 | 0.999 | 1.000x | 1.000x | 1755 |
| sdar 4x64K | `native_dense` | 0.000 | 2677.2 | 0.994 | 0.987 | 0.999 | 0.984x | 0.986x | 1755 |
| sdar 8x16K | `a4b:c2:r4@85` | 0.849 | 4701.0 | 1.008 | 0.996 | 1.000 | 1.045x | 0.948x | 1755 |
| sdar 8x16K | `a4b:c2:r4@90` | 0.899 | 4886.2 | 1.007 | 0.994 | 0.999 | 1.057x | 0.912x | 1755 |
| sdar 8x16K | `a4b:c2:r4@95` | 0.905 | 4617.7 | 1.010 | 0.997 | 0.999 | 1.069x | 0.965x | 1755 |
| sdar 8x16K | `allkept_fa4` | 0.000 | 5077.6 | 1.001 | 0.990 | 0.998 | 0.877x | 0.877x | 1755 |
| sdar 8x16K | `dense_fused` | 0.000 | 4455.8 | 1.000 | 0.990 | 0.999 | 1.000x | 1.000x | 1755 |
| sdar 8x16K | `native_dense` | 0.000 | 4771.8 | 1.014 | 1.002 | 0.999 | 0.980x | 0.934x | 1755 |
| sdar 8x32K | `a4b:c2:r4@85` | 0.849 | 2621.9 | 1.006 | 0.994 | 0.999 | 1.099x | 1.086x | 1755 |
| sdar 8x32K | `a4b:c2:r4@90` | 0.899 | 1551.4 | 1.014 | 1.004 | 0.999 | 1.243x | 1.836x | 1755 |
| sdar 8x32K | `a4b:c2:r4@95` | 0.949 | 1284.7 | 1.010 | 0.998 | 0.998 | 1.318x | 2.217x | 1755 |
| sdar 8x32K | `allkept_fa4` | 0.000 | 3261.9 | 1.004 | 0.997 | 0.999 | 0.867x | 0.873x | 1755 |
| sdar 8x32K | `dense_fused` | 0.000 | 2848.5 | 0.984 | 0.976 | 0.997 | 0.993x | 1.000x | 1755 |
| sdar 8x32K | `native_dense` | 0.000 | 3058.2 | 1.036 | 1.026 | 0.999 | 0.997x | 0.931x | 1755 |
| sdar 8x8K | `a4b:c2:r4@85` | 0.811 | 4591.7 | 1.008 | 0.995 | 1.000 | 0.967x | 0.902x | 1755 |
| sdar 8x8K | `a4b:c2:r4@90` | 0.811 | 4594.0 | 1.018 | 1.004 | 1.000 | 0.967x | 0.901x | 1755 |
| sdar 8x8K | `a4b:c2:r4@95` | 0.811 | 4589.9 | 1.012 | 0.999 | 0.999 | 0.968x | 0.902x | 1755 |
| sdar 8x8K | `allkept_fa4` | 0.000 | 5303.7 | 1.009 | 0.997 | 0.999 | 0.890x | 0.780x | 1755 |
| sdar 8x8K | `dense_fused` | 0.000 | 4721.3 | 1.011 | 0.999 | 1.000 | 1.000x | 0.877x | 1755 |
| sdar 8x8K | `native_dense` | 0.000 | 4139.8 | 1.016 | 1.004 | 0.999 | 0.978x | 1.000x | 1755 |
| llada 1x16K | `a4b:c2:r4@85` | 0.849 | 1747.2 | 1.032 | 1.008 | 1.015 | 0.995x | 0.944x | 1755 |
| llada 1x16K | `a4b:c2:r4@90` | 0.899 | 1722.6 | 1.024 | 1.001 | 1.015 | 1.006x | 0.958x | 1755 |
| llada 1x16K | `a4b:c2:r4@95` | 0.905 | 1810.3 | 1.043 | 1.019 | 1.015 | 1.010x | 0.911x | 1755 |
| llada 1x16K | `allkept_fa4` | 0.000 | 1782.6 | 1.025 | 1.003 | 1.015 | 0.925x | 0.925x | 1755 |
| llada 1x16K | `dense_fused` | 0.000 | 1649.7 | 1.026 | 1.001 | 1.018 | 1.000x | 1.000x | 1755 |
| llada 1x16K | `native_dense` | 0.000 | 1793.4 | 1.058 | 1.036 | 1.013 | 0.970x | 0.920x | 1755 |
| llada 1x32K | `a4b:c2:r4@85` | 0.849 | 1426.8 | 1.025 | 1.002 | 1.008 | 0.998x | 1.018x | 1755 |
| llada 1x32K | `a4b:c2:r4@90` | 0.899 | 1606.8 | 1.024 | 1.001 | 1.007 | 1.015x | 0.903x | 1755 |
| llada 1x32K | `a4b:c2:r4@95` | 0.950 | 1474.1 | 1.032 | 1.004 | 1.010 | 1.037x | 0.985x | 1755 |
| llada 1x32K | `allkept_fa4` | 0.000 | 1760.3 | 1.030 | 1.010 | 1.009 | 0.899x | 0.825x | 1755 |
| llada 1x32K | `dense_fused` | 0.000 | 1581.8 | 1.030 | 1.009 | 1.009 | 1.000x | 0.918x | 1755 |
| llada 1x32K | `native_dense` | 0.000 | 1451.8 | 1.022 | 1.002 | 1.014 | 0.954x | 1.000x | 1755 |
| llada 4x128K | `a4b:c2:r4@85` | 0.850 | 1857.3 | 1.048 | 1.035 | 1.022 | 1.182x | 1.103x | 1755 |
| llada 4x128K | `a4b:c2:r4@90` | 0.900 | 1716.6 | 1.044 | 1.030 | 1.028 | 1.276x | 1.193x | 1755 |
| llada 4x128K | `a4b:c2:r4@95` | 0.950 | 1498.1 | 1.062 | 1.047 | 1.038 | 1.369x | 1.367x | 1755 |
| llada 4x128K | `allkept_fa4` | 0.000 | 2485.6 | 1.026 | 1.017 | 1.012 | 0.824x | 0.824x | 1755 |
| llada 4x128K | `dense_fused` | 0.000 | 2048.3 | 1.006 | 0.997 | 1.006 | 1.000x | 1.000x | 1755 |
| llada 4x128K | `native_dense` | 0.000 | 2313.4 | 1.013 | 1.003 | 1.019 | 1.000x | 0.885x | 1755 |
| llada 8x16K | `a4b:c2:r4@85` | 0.849 | 3439.3 | 1.037 | 1.015 | 1.013 | 1.018x | 1.018x | 1755 |
| llada 8x16K | `a4b:c2:r4@90` | 0.899 | 3326.9 | 1.041 | 1.020 | 1.020 | 1.038x | 1.052x | 1755 |
| llada 8x16K | `a4b:c2:r4@95` | 0.905 | 3349.8 | 1.029 | 1.007 | 1.014 | 1.042x | 1.045x | 1755 |
| llada 8x16K | `allkept_fa4` | 0.000 | 3952.6 | 1.028 | 1.010 | 1.009 | 0.898x | 0.885x | 1755 |
| llada 8x16K | `dense_fused` | 0.000 | 3550.0 | 1.038 | 1.020 | 1.013 | 1.000x | 0.986x | 1755 |
| llada 8x16K | `native_dense` | 0.000 | 3499.9 | 1.031 | 1.013 | 1.010 | 0.978x | 1.000x | 1755 |
| llada 8x32K | `a4b:c2:r4@85` | 0.849 | 1748.0 | 1.046 | 1.028 | 1.026 | 1.086x | 1.051x | 1755 |
| llada 8x32K | `a4b:c2:r4@90` | 0.899 | 1586.1 | 1.041 | 1.022 | 1.020 | 1.145x | 1.158x | 1755 |
| llada 8x32K | `a4b:c2:r4@95` | 0.950 | 1557.4 | 1.045 | 1.025 | 1.023 | 1.166x | 1.179x | 1755 |
| llada 8x32K | `allkept_fa4` | 0.000 | 2090.1 | 1.042 | 1.027 | 1.018 | 0.879x | 0.879x | 1755 |
| llada 8x32K | `dense_fused` | 0.000 | 1836.9 | 1.038 | 1.023 | 1.015 | 1.000x | 1.000x | 1755 |
| llada 8x32K | `native_dense` | 0.000 | 1895.3 | 1.043 | 1.028 | 1.022 | 0.980x | 0.969x | 1755 |
| llada 8x64K | `a4b:c2:r4@85` | 0.850 | 2060.6 | 1.022 | 1.007 | 1.012 | 1.196x | 1.186x | 1755 |
| llada 8x64K | `a4b:c2:r4@90` | 0.900 | 1959.5 | 1.052 | 1.034 | 1.023 | 1.278x | 1.247x | 1755 |
| llada 8x64K | `a4b:c2:r4@95` | 0.949 | 1684.8 | 1.035 | 1.018 | 1.014 | 1.385x | 1.450x | 1755 |
| llada 8x64K | `allkept_fa4` | 0.000 | 2899.0 | 1.028 | 1.018 | 1.011 | 0.863x | 0.843x | 1755 |
| llada 8x64K | `dense_fused` | 0.000 | 2500.7 | 1.022 | 1.011 | 1.012 | 1.000x | 0.977x | 1755 |
| llada 8x64K | `native_dense` | 0.000 | 2443.6 | 1.032 | 1.020 | 1.014 | 0.995x | 1.000x | 1755 |
| llada 8x8K | `a4b:c2:r4@85` | 0.812 | 3245.5 | 1.043 | 1.022 | 1.016 | 0.960x | 0.998x | 1755 |
| llada 8x8K | `a4b:c2:r4@90` | 0.812 | 3242.8 | 1.030 | 1.009 | 1.012 | 0.961x | 0.999x | 1755 |
| llada 8x8K | `a4b:c2:r4@95` | 0.812 | 3247.5 | 1.031 | 1.011 | 1.015 | 0.960x | 0.997x | 1755 |
| llada 8x8K | `allkept_fa4` | 0.000 | 3562.8 | 1.030 | 1.010 | 1.013 | 0.910x | 0.909x | 1755 |
| llada 8x8K | `dense_fused` | 0.000 | 3242.1 | 1.040 | 1.021 | 1.011 | 1.000x | 0.999x | 1755 |
| llada 8x8K | `native_dense` | 0.000 | 3237.9 | 1.028 | 1.008 | 1.012 | 0.964x | 1.000x | 1755 |

## SDAR and LLaDA: accuracy against live time per 32-token block

Accuracy and N/C are the official ones of Lease 1; the time per step is live, with selection, commits and host, and the same number of active requests per pass for every arm.

| cell | arm | score | N/C | ms/step | equal-step speedup | ms/block | per-block speedup | Pareto front |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| sdar 8x32K | `a4b:c2:r4@85` | 65.55 | 9.88 | 3.646 | 1.099x | 36.03 | 1.140x | yes |
| sdar 8x32K | `a4b:c2:r4@90` | 63.46 | 9.85 | 3.224 | 1.243x | 31.77 | 1.293x |  |
| sdar 8x32K | `a4b:c2:r4@95` | 63.64 | 10.06 | 3.040 | 1.318x | 30.60 | 1.343x | yes |
| sdar 8x32K | `allkept_fa4` | 67.33 | 10.22 | 4.619 | 0.867x | 47.22 | 0.870x |  |
| sdar 8x32K | `dense_fused` | 67.33 | 10.22 | 4.034 | 0.993x | 41.24 | 0.996x |  |
| sdar 8x32K | `native_dense` | 67.33 | 10.22 | 4.019 | 0.997x | 41.08 | 1.000x | yes |
| sdar 8x32K | `sota:blasst@cal95` | 62.15 | 10.08 | 5.905 | 0.678x | 59.55 | 0.690x |  |
| sdar 8x32K | `sota:blasst@paper_cal70` | 66.06 | 10.14 | 6.696 | 0.598x | 67.89 | 0.605x |  |
| sdar 8x32K | `sota:flashblock@tau2` | 32.08 | 13.15 | 4.328 | 0.926x | 56.94 | 0.722x |  |
| sdar 8x32K | `sota:mage@paper_k1024_d2` | 45.23 | 10.91 | 4.504 | 0.889x | 49.14 | 0.836x |  |
| sdar 8x32K | `sota:risa@paper_def` | 58.00 | 10.43 | 19.718 | 0.203x | 205.74 | 0.200x |  |
| sdar 8x32K | `sota:sparse_d@nom95` | 50.81 | 10.31 | 4.909 | 0.816x | 50.60 | 0.812x |  |
| sdar 8x32K | `sota:sparse_d@paper_r30` | 61.87 | 10.64 | 5.629 | 0.712x | 59.92 | 0.686x |  |
| sdar 8x32K | `sota:step_dllm@nom95` | 53.28 | 11.46 | 5.701 | 0.703x | 65.35 | 0.629x |  |
| sdar 8x32K | `sota:step_dllm@paper_d4` | 57.54 | 11.47 | 6.628 | 0.605x | 76.03 | 0.540x |  |
| sdar 4x64K | `a4b:c2:r4@85` | 65.55 (at 32K) | 9.88 | 3.844 | 1.363x | 37.99 | 1.410x | yes |
| sdar 4x64K | `a4b:c2:r4@90` | 63.46 (at 32K) | 9.85 | 3.636 | 1.441x | 35.83 | 1.494x | yes |
| sdar 4x64K | `a4b:c2:r4@95` | 63.64 (at 32K) | 10.06 | 3.612 | 1.450x | 36.35 | 1.473x | yes |
| sdar 4x64K | `allkept_fa4` | 67.33 (at 32K) | 10.22 | 6.135 | 0.854x | 62.71 | 0.854x |  |
| sdar 4x64K | `dense_fused` | 67.33 (at 32K) | 10.22 | 5.239 | 1.000x | 53.55 | 1.000x | yes |
| sdar 4x64K | `native_dense` | 67.33 (at 32K) | 10.22 | 5.324 | 0.984x | 54.43 | 0.984x |  |
| sdar 4x64K | `sota:blasst@cal95` | 62.15 (at 32K) | 10.08 | 10.123 | 0.517x | 102.08 | 0.525x |  |
| sdar 4x64K | `sota:blasst@paper_cal70` | 66.06 (at 32K) | 10.14 | 10.434 | 0.502x | 105.79 | 0.506x |  |
| sdar 4x64K | `sota:flashblock@tau2` | 32.08 (at 32K) | 13.15 | 3.917 | 1.337x | 51.53 | 1.039x |  |
| sdar 4x64K | `sota:mage@paper_k1024_d2` | 45.23 (at 32K) | 10.91 | 5.118 | 1.024x | 55.84 | 0.959x |  |
| sdar 4x64K | `sota:risa@paper_def` | 58.00 (at 32K) | 10.43 | 15.788 | 0.332x | 164.73 | 0.325x |  |
| sdar 4x64K | `sota:sparse_d@nom95` | 50.81 (at 32K) | 10.31 | 4.986 | 1.051x | 51.40 | 1.042x |  |
| sdar 4x64K | `sota:sparse_d@paper_r30` | 61.87 (at 32K) | 10.64 | 5.794 | 0.904x | 61.68 | 0.868x |  |
| sdar 4x64K | `sota:step_dllm@nom95` | 53.28 (at 32K) | 11.46 | 6.566 | 0.798x | 75.27 | 0.711x |  |
| sdar 4x64K | `sota:step_dllm@paper_d4` | 57.54 (at 32K) | 11.47 | 7.425 | 0.706x | 85.18 | 0.629x |  |
| llada 8x32K | `a4b:c2:r4@85` | 89.50 | 4.01 | 1.493 | 1.086x | 5.99 | 1.093x |  |
| llada 8x32K | `a4b:c2:r4@90` | 89.74 | 3.96 | 1.416 | 1.145x | 5.61 | 1.167x |  |
| llada 8x32K | `a4b:c2:r4@95` | 91.09 | 3.81 | 1.391 | 1.166x | 5.30 | 1.235x | yes |
| llada 8x32K | `allkept_fa4` | 89.91 | 4.04 | 1.845 | 0.879x | 7.45 | 0.879x |  |
| llada 8x32K | `dense_fused` | 89.91 | 4.04 | 1.621 | 1.000x | 6.55 | 1.000x |  |
| llada 8x32K | `native_dense` | 89.91 | 4.04 | 1.654 | 0.980x | 6.68 | 0.980x |  |
| llada 8x32K | `sota:blasst@cal95` | 87.00 | 4.10 | 2.327 | 0.697x | 9.53 | 0.687x |  |
| llada 8x32K | `sota:blasst@paper_cal70` | 89.81 | 4.02 | 2.409 | 0.673x | 9.68 | 0.676x |  |
| llada 8x32K | `sota:flashblock@tau2` | 86.72 | 4.44 | 1.639 | 0.989x | 7.28 | 0.900x |  |
| llada 8x32K | `sota:mage@paper_k1024_d2` | 86.85 | 4.05 | 1.846 | 0.878x | 7.48 | 0.876x |  |
| llada 8x32K | `sota:risa@paper_def` | 88.82 | 4.16 | 4.738 | 0.342x | 19.70 | 0.332x |  |
| llada 8x32K | `sota:sparse_d@nom95` | 85.53 | 4.40 | 1.812 | 0.895x | 7.97 | 0.821x |  |
| llada 8x32K | `sota:sparse_d@paper_r30` | 88.73 | 4.09 | 1.989 | 0.815x | 8.13 | 0.805x |  |
| llada 8x32K | `sota:step_dllm@nom95` | 82.65 | 4.54 | 2.116 | 0.766x | 9.61 | 0.681x |  |
| llada 8x32K | `sota:step_dllm@paper_d4` | 84.67 | 4.37 | 2.384 | 0.680x | 10.41 | 0.629x |  |
| llada 4x128K | `a4b:c2:r4@85` | 88.41 | 4.25 | 3.191 | 1.182x | 13.57 | 1.209x |  |
| llada 4x128K | `a4b:c2:r4@90` | 89.10 | 4.52 | 2.956 | 1.276x | 13.37 | 1.227x | yes |
| llada 4x128K | `a4b:c2:r4@95` | 87.39 | 4.37 | 2.755 | 1.369x | 12.04 | 1.363x | yes |
| llada 4x128K | `allkept_fa4` | 87.18 | 4.35 | 4.578 | 0.824x | 19.91 | 0.824x |  |
| llada 4x128K | `dense_fused` | 87.18 | 4.35 | 3.772 | 1.000x | 16.41 | 1.000x |  |
| llada 4x128K | `native_dense` | 87.18 | 4.35 | 3.773 | 1.000x | 16.41 | 1.000x |  |
| llada 4x128K | `sota:blasst@cal95` | 87.39 | 4.63 | 8.612 | 0.438x | 39.87 | 0.411x |  |
| llada 4x128K | `sota:blasst@paper_cal70` | 87.08 | 4.31 | 9.562 | 0.395x | 41.23 | 0.398x |  |
| llada 4x128K | `sota:flashblock@tau2` | 84.20 | 4.87 | 3.468 | 1.088x | 16.90 | 0.971x |  |
| llada 4x128K | `sota:mage@paper_k1024_d2` | 85.77 | 4.54 | 3.442 | 1.096x | 15.64 | 1.049x |  |
| llada 4x128K | `sota:risa@paper_def` | 85.15 | 4.22 | 8.053 | 0.468x | 33.98 | 0.483x |  |
| llada 4x128K | `sota:sparse_d@nom95` | 86.80 | 4.39 | 3.623 | 1.041x | 15.90 | 1.032x |  |
| llada 4x128K | `sota:sparse_d@paper_r30` | 86.64 | 4.37 | 4.168 | 0.905x | 18.19 | 0.902x |  |
| llada 4x128K | `sota:step_dllm@nom95` | 80.51 | 5.16 | 4.923 | 0.766x | 25.41 | 0.646x |  |
| llada 4x128K | `sota:step_dllm@paper_d4` | 84.54 | 4.80 | 5.874 | 0.642x | 28.17 | 0.583x |  |

## Official kernels, one layer, microseconds

`ours, real overlap` reads the union of the maps of the heads that share keys, with the overlap seen in real decodes. MAGE's and SparseD's rows are their authors' kernels on the same tensors.

| cell | skip | ours, real overlap | ours, independent maps | ours, shared map | MAGE Triton | SparseD FlexAttention |
|:---|---:|---:|---:|---:|---:|---:|
| sdar_4x65536 | 0.7 | 227 | 280 | 119 | 312 | 558 |
| sdar_4x65536 | 0.9 | 98 | 135 | 53 | 119 | 199 |
| sdar_4x65536 | 0.95 | 60 | 81 | 34 | 68 | 107 |
| sdar_8x32768 | 0.7 | 229 | 284 | 120 | 276 | 577 |
| sdar_8x32768 | 0.9 | 100 | 139 | 54 | 110 | 210 |
| sdar_8x32768 | 0.95 | 63 | 85 | 37 | 68 | 116 |
| llada_4x131072 | 0.7 | 225 | 277 | 119 | 331 | 1092 |
| llada_4x131072 | 0.95 | 58 | 80 | 33 | 70 | 196 |
| llada_4x131072 | 0.9 | 98 | 136 | 51 | 126 | 375 |
| llada_8x32768 | 0.7 | 123 | 148 | 69 | 169 | 290 |
| llada_8x32768 | 0.9 | 58 | 78 | 34 | 69 | 108 |
| llada_8x32768 | 0.95 | 39 | 49 | 24 | 41 | 61 |

## Limits and deviations

Written into the protocol before the run:

- RULER-128K prompts are cut to 131072 - max_gen - 512 tokens, not 131072 - max_gen: 64 prompts instead of 60. vLLM shortens a canvas that would pass the end of the window and pads it, so the native stopping test cannot fire there, and the sparse path does not run on a shortened canvas. Gate 2S-2 kept the same 512 tokens free. A diagnostic on four prompts (ruler128k_literal_limit_probe.json, not scored) measures native decoding under the literal limit.
- RULER-128K cannot be compared with Gate 2S-2 item by item: that gate ran 65 other prompts of the same tasks and length. The audit compares panel means there and is labelled so. RULER-32K is the same 130 prompts.
- The published arms stop starting at 9.8 h so that the timing suite fits before the limits. Arms still missing then run after the timing suite if time is left; otherwise they are listed in resume_state.json. No arm is reported on a part of its items.

During the run:

- The guard on empty dense answers first stopped the LiveCodeBench run at 5 of 96 answers (5.2%). The work order sets the limit for the dense arm, so it is now applied once to all 175: 7 are empty (4.0%), 6 of them still thinking at the 16,384-token cap.
- On LiveCodeBench the published arms took 2.5 times (MAGE) and 2 times (SparseD) as long as dense, not 1.1 times as on RULER. The timing suite therefore ran after the first of them, and no arm was started that could not finish before the 12.3-hour stop.
- Every arm gets two paced decodes per group of requests, and of each pass the faster of its two times counts. The protocol did not name the number of repeats.
- Live SDAR and LLaDA cells: the equal-step speedup compares with fused dense decoding for the same steps of the same requests. The time per request step, which was planned, depends in a batch on when the requests happen to stop. It is kept as `raw_ms_per_request_step_ratio`.
- Engine limit: the prompts of the longest cells have 65,152 (SDAR 4x64K) and 130,688 tokens (LLaDA 4x128K). DiffusionGemma's longest prompt has 129,792 tokens, away from the end of its window, where the canvas is cut and does not stop natively.
- LLaDA 8x64K was measured twice. The first prompts were whole chat prompts joined end to end, and most answers ended after one block; that result is kept in `timing/superseded/` and not used. The new prompts are single conversations, and cells with fewer than 3 blocks per request are refused.
- DiffusionGemma's live requests ask for a summary of about 700 words, because RULER answers of 6 to 10 tokens would measure fixed costs. Lengths up to 32K use three prompts, longer ones one.
- The accuracy runner was interrupted once on purpose between two arms, and two timing steps ended with errors on the host before or between measurements; the missing parts were run again.

Limits:

- The published methods are re-implementations on one common engine with settings frozen in Gate 2S, not the authors' code.
- Intervals describe the sampled items with one seed. An interval that contains 0 means the difference is not resolved, not that the arms are equal.
- The timing prompts are cut LongBench reports; they are not scored. Accuracy and timing therefore come from different prompts.
- GPU time used: 11.37 h.
- Missing arms: {"dg_lcb_v6": ["sota:step_dllm@paper_short", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal50"]}.
- All timing cells are complete.
