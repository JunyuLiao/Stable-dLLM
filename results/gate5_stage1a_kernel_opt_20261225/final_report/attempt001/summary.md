# Gate 5 Stage 1A (D-106): faster kernels and one shared backbone for SDAR, LLaDA and DiffusionGemma

**Every pass of all three models is faster, for dense decoding and for Stable-dLLM alike.** A dense pass now takes 1.2–1.5 times less time on SDAR, 1.4–2.5 times less on LLaDA and 1.1–1.3 times less on DiffusionGemma.
Because everything except attention shrank most, attention is a larger share of a pass, and Stable-dLLM gains more over dense than before: at 8x32K 1.59x instead of 1.38x on SDAR and 1.22x instead of 1.15x on LLaDA (pass times combined with recorded decodes).

- **Live batches gain less than that on SDAR: 1.22x at 8x32K.** The composed numbers assume a full batch whose requests all refresh in the same pass. In live runs, requests end at different times and drift apart: 58% of the passes contain a request that selects tiles, and the whole batch waits for it (section 2).
- **DiffusionGemma** runs inside vLLM's `FULL` graphs, and a run that keeps every tile gives the same bits as dense at a cost of at most 0.8%. Stable-dLLM pays off from about **3,000 cached tokens** (L\*).
- **Stage 2** (every official item, three models, ten arms) is projected at **28.4 GPU hours** instead of 385.5.
- **Two goals are only partly met.** The refresh step's key scan reaches at most 64% of the memory limit, and a fused pass is worth 1.44–1.77 separate passes instead of 2.0. Section 1 says what limits them.

Method settings were not touched and no output was scored. All times are H100 device times with the clock locked at 1755 MHz and no graph captured while timing, unless a table says otherwise. "Before" is the fastest earlier code
of this repository, measured again in the same GPU reservation.

**Terms.** A *tile* is 64 tokens of the cache. A *dense* pass reads all tiles. A *refresh* pass selects tiles and reads them; a *held* pass reuses that selection. A *fused* pass writes a finished block to the cache and does the
first step of the next block at once. `8x32K` means 8 requests with 32K cached tokens each. Skip rate 95% unless noted.

## The six objectives

| Objective | Result | Met? |
|---|---|---|
| 1. Refresh step | The whole selection is one launch. 1.1–1.25x faster on SDAR and LLaDA, 1.5–1.9x on DiffusionGemma. `k_min` is a table entry: no extra launch, and 0 mismatches against the frozen selection at `k_min = 0` | Partly: the scan is limited by its exponentials, not by memory |
| 2. Held attention faster than MAGE and SparseD | 54 of 54 cells with tile maps like those of real decodes | Yes, with the limits in section 4 |
| 3. DiffusionGemma in `FULL` graphs | All-kept −0.2% to +0.8% of dense, 0 captures. Outputs identical in 132 of 132 pairs inside a build and in 44 of 44 pairs between `FULL` and `PIECEWISE` | Yes |
| 4. Commit and fused transition | FP8 store 1.7 to 9 times cheaper; fused pass worth 1.44–1.77 separate passes; DiffusionGemma's carry adds 0 launches | Partly |
| 5. Shared backbone and GPU sampler | FFN/MoE, norms and projections 1.5–1.6x (SDAR), 1.8–2.8x (LLaDA), 1.3x (DiffusionGemma) faster; 0 token differences in 11,421 sampler steps; wall time 1.008–1.027 of GPU time | Yes |
| 6. Stage 2 engine | All ten arms on SDAR and LLaDA, 28.4 hours | Yes, below the 40 h stretch goal |

## 1. Components, before → after

µs per layer; in brackets the share of the hardware limit that the new code reaches. The limit is the larger of the time to read the data at 3.0 TB/s and the time to multiply at 474 TMAC/s (BF16).

|  | FP8 store | key scan (`fast_lse`) | allocator + pack | sparse attention, 95% skip | FFN/MoE + norms + projections | sampler + host, µs per pass |
|---|---|---|---|---|---|---|
| SDAR 1x32K | 9.5 → 1.4 | 25.6 → 25.7 (39%) | 35.2 → 29.4 (2%) | 21.6 → 21.3 (34%) | 238 → 147 (85%) | 64.1 → 74.2 |
| SDAR 4x32K | 9.8 → 4.5 | 75.2 → 68.7 (58%) | 43.4 → 29.3 (8%) | 46.1 → 46.4 (64%) | 261 → 167 (75%) | 109 |
| SDAR 8x32K | 10.1 → 3.5 | 138 → 125 (64%) | 54.4 → 44.2 (11%) | 83.3 → 79.6 (74%) | 300 → 205 (61%) | 258 → 148 |
| SDAR 4x64K | 10.0 → 5.1 | 143 → 124 (64%) | 68.8 → 57.9 (9%) | 79.1 → 78.5 (76%) | 261 → 166 (75%) | – |
| LLaDA 1x32K | 9.3 → 0.0 | 17.8 → 17.8 (28%) | 30.1 → 24.3 (1%) | 17.9 → 17.4 (21%) | 372 → 134 (77%) | 1188 → 70.4 |
| LLaDA 4x32K | 10.0 → 2.4 | 43.3 → 40.6 (49%) | 33.9 → 24.6 (5%) | 29.3 → 28.6 (52%) | 475 → 236 (78%) | 106 |
| LLaDA 8x32K | 9.8 → 5.3 | 78.0 → 68.4 (59%) | 37.8 → 24.1 (10%) | 45.6 → 46.6 (63%) | 572 → 319 (74%) | 1086 → 146 |
| LLaDA 8x64K | 9.5 → 5.7 | 147 → 125 (64%) | 58.0 → 46.0 (11%) | 78.0 → 78.9 (76%) | 573 → 321 (75%) | – |
| LLaDA 4x128K | 9.4 → 3.7 | 144 → 124 (64%) | 97.2 → 80.6 (6%) | 77.5 → 78.2 (76%) | 481 → 239 (79%) | – |
| DG 1x2K | 26.3 → 3.4 | 63.6 → 53.9 (9%) | 81.3 → 44.8 (0%) | 45.8 → 58.7 (5%) | 446 → 350 | – |
| DG 1x4K | 26.2 → 5.4 | 104 → 63.1 (15%) | 89.6 → 45.2 (1%) | 46.0 → 53.0 (5%) | 462 → 358 | – |
| DG 1x8K | 26.2 → 4.4 | 106 → 77.2 (24%) | 97.6 → 52.9 (1%) | 51.2 → 64.5 (6%) | 437 → 340 | – |
| DG 1x16K | 26.2 → 3.5 | 129 → 108 (34%) | 138 → 65.4 (2%) | 63.9 → 77.0 (12%) | 450 → 349 | – |
| DG 1x32K | 26.3 → 3.2 | 207 → 158 (46%) | 149 → 87.1 (3%) | 88.4 → 95.4 (22%) | 456 → 354 | – |
| DG 1x45K | 26.4 → 3.5 | 310 → 194 (52%) | 152 → 95.8 (4%) | 107 → 120 (24%) | 455 → 353 | – |
| DG 1x64K | 26.4 → 4.2 | 409 → 265 (55%) | 209 → 114 (4%) | 136 → 150 (30%) | 456 → 354 | – |
| DG 1x90K | 26.4 → 2.8 | 710 → 350 (57%) | 247 → 147 (5%) | 175 → 190 (31%) | 453 → 351 | – |
| DG 1x128K | 26.4 → 5.2 | 710 → 488 (59%) | 341 → 176 (6%) | 241 → 255 (34%) | 448 → 346 | – |

- **Key scan: 28–64% of the limit on SDAR and LLaDA, 9–59% on DiffusionGemma** (least for short prompts). The frozen rule needs one exponential per query row and key. Without any memory reads the scan still takes 94% of its time. A faster scan would need other numerics, which would change the selected tiles.
- **FP8 store:** before, a launch of its own; now the extra time of a pass that also stores the keys. At LLaDA 1x32K that extra time was too small to measure (0.0).
- **Allocator and pack: far below the memory limit** by nature. This is sorting and counting, with little data to read.
- **The sparse attention kernel alone is about as fast as before** (0.98–1.05x). The gain of held passes comes from the backbone.
- **DiffusionGemma's held attention looks 7–15 µs slower per layer.** The new number contains a step that brings queries into the kernel's order; the old one left it out. The attention kernel is the same FlashAttention-4 kernel on both sides.
- **SDAR's host time at batch 1 rose** from 64 to 74 µs per pass, because the engine now handles any mix of requests.
- The CSV has more rows: parts of the backbone, the LM head and the attention kernels below.

|  | dense attention | fused Commit + Step 0 attention |
|---|---|---|
| SDAR 1x32K | 66.5 → 52.9 (76%) | 72.9 → 62.0 (65%) |
| SDAR 4x32K | 197 → 186 (86%) | 225 → 230 (70%) |
| SDAR 8x32K | 353 → 361 (89%) | 420 → 452 (71%) |
| SDAR 4x64K | 367 → 360 (89%) | 433 → 455 (70%) |
| LLaDA 1x32K | 49.3 → 33.9 (59%) | 50.9 → 37.5 (53%) |
| LLaDA 4x32K | 112 → 97.0 (83%) | 123 → 118 (68%) |
| LLaDA 8x32K | 196 → 186 (86%) | 222 → 229 (70%) |
| LLaDA 8x64K | 366 → 360 (89%) | 425 → 452 (71%) |
| LLaDA 4x128K | 368 → 360 (89%) | 423 → 450 (71%) |

- **Fused attention alone is 0.93–0.98x of the old speed at batch 4 and 8** on SDAR and at 8x32K, 8x64K and 4x128K on LLaDA, and dense attention 0.98x at SDAR 8x32K. Whole fused passes are still 1.09–2.21x faster.
- **Why a fused pass isn't worth two passes:** it reads keys and values once, which makes the attention worth 1.58–1.80 separate ones, but the backbone must process twice the rows.

## 2. Whole passes and decodes, before → after

| ms per pass | dense | fused | held | refresh |
|---|---|---|---|---|
| SDAR 1x32K | 10.95 → 7.20 (1.52x) | 11.55 → 7.85 (1.47x) | 9.44 → 6.09 (1.55x) | 11.76 → 8.15 (1.44x) |
| SDAR 4x32K | 16.49 → 12.69 (1.30x) | 19.44 → 15.71 (1.24x) | 11.17 → 7.75 (1.44x) | 15.66 → 11.54 (1.36x) |
| SDAR 8x32K | 23.54 → 20.38 (1.16x) | 30.34 → 27.72 (1.09x) | 14.26 → 10.29 (1.39x) | 21.51 → 16.42 (1.31x) |
| SDAR 4x64K | 22.63 → 18.95 (1.19x) | 26.71 → 23.64 (1.13x) | 12.39 → 8.94 (1.39x) | 20.55 → 15.48 (1.33x) |
| LLaDA 1x32K | 8.43 → 3.36 (2.51x) | 9.45 → 4.28 (2.21x) | 7.80 → 3.03 (2.58x) | 8.94 → 3.91 (2.29x) |
| LLaDA 4x32K | 11.75 → 6.66 (1.76x) | 13.76 → 8.46 (1.63x) | 10.11 → 5.32 (1.90x) | 11.78 → 6.72 (1.75x) |
| LLaDA 8x32K | 15.35 → 10.10 (1.52x) | 18.14 → 12.87 (1.41x) | 12.39 → 7.39 (1.68x) | 14.79 → 9.41 (1.57x) |
| LLaDA 8x64K | 18.77 → 13.62 (1.38x) | 22.14 → 17.27 (1.28x) | 13.07 → 8.10 (1.61x) | 17.34 → 11.57 (1.50x) |
| LLaDA 4x128K | 17.00 → 11.98 (1.42x) | 19.65 → 15.12 (1.30x) | 11.23 → 6.41 (1.75x) | 16.44 → 10.54 (1.56x) |

**Composed decodes.** Pass times combined with the pass sequence of recorded decodes, averaged over the workloads. The baseline is the fastest dense arm (`dense_fused`), on the same backbone as Stable-dLLM.

|  | dense, ms/step | Stable-dLLM, ms/step | dense, ms/canvas | Stable-dLLM, ms/canvas | speedup at equal steps (range over workloads) | attention share of a dense step |
|---|---|---|---|---|---|---|
| SDAR 1x32K | 10.99 → 7.24 | 10.24 → 6.79 | 102 → 67 | 95 → 63 | 1.07x → **1.07x** (1.04–1.08) | 22% → 26% |
| SDAR 4x32K | 16.67 → 12.85 | 12.97 → 9.33 | 155 → 120 | 120 → 86 | 1.29x → **1.38x** (1.34–1.41) | 43% → 53% |
| SDAR 8x32K | 23.94 → 20.81 | 17.33 → 13.12 | 223 → 193 | 160 → 121 | 1.38x → **1.59x** (1.53–1.64) | 54% → 64% |
| SDAR 4x64K | 22.88 → 19.23 | 15.62 → 11.72 | 213 → 179 | 144 → 108 | 1.47x → **1.65x** (1.57–1.70) | 58% → 68% |
| LLaDA 1x32K | 8.51 → 3.43 | 8.28 → 3.40 | 87 → 35 | 74 → 30 | 1.03x → **1.01x** (1.00–1.03) | 12% → 20% |
| LLaDA 4x32K | 11.90 → 6.80 | 10.91 → 6.01 | 122 → 69 | 98 → 54 | 1.09x → **1.13x** (1.11–1.16) | 19% → 29% |
| LLaDA 8x32K | 15.57 → 10.31 | 13.59 → 8.46 | 159 → 105 | 121 → 75 | 1.15x → **1.22x** (1.20–1.25) | 26% → 37% |
| LLaDA 8x64K | 19.03 → 13.90 | 15.11 → 9.91 | 194 → 142 | 134 → 87 | 1.26x → **1.41x** (1.36–1.46) | 39% → 53% |
| LLaDA 4x128K | 17.20 → 12.22 | 13.50 → 8.38 | 176 → 125 | 120 → 74 | 1.28x → **1.46x** (1.40–1.54) | 43% → 60% |

- **At batch 1, Stable-dLLM gains almost nothing on LLaDA** (1.01x) and 1.07x on SDAR: attention is only 20–26% of a dense step there.
- These are speedups at equal numbers of steps. The method itself also changes the number of steps, in both directions, depending on the prompt.

**Live decodes** of exposed 32K prompts, with the host's work included:

|  | arm | ms per request and step | steps per block | wall / GPU time | speedup at equal steps | whole decode | continuous run: equal steps | lowest clock, paced / continuous |
|---|---|---|---|---|---|---|---|---|
| SDAR 1x32K | Stable-dLLM 95% | 6.855 | 7.3 | 1.012 | 1.07x | 2.22x | 1.08x | 1755 / 1755 |
| SDAR 1x32K | same, no transition | 7.653 | 7.3 | 1.014 | 0.96x | 1.98x | 0.96x | 1755 / 1755 |
| SDAR 1x32K | dense | 7.369 | 15.1 | 1.010 | 1.00x | 1.00x | 1.00x | 1755 / 1755 |
| SDAR 4x32K | Stable-dLLM 95% | 3.322 | 8.3 | 1.012 | 1.24x | 1.84x | 1.28x | 1755 / 1680 |
| SDAR 4x32K | same, no transition | 3.893 | 7.9 | 1.012 | 1.06x | 1.65x | 1.10x | 1755 / 1740 |
| SDAR 4x32K | dense | 4.129 | 12.1 | 1.009 | 1.00x | 1.00x | 1.00x | 1755 / 1275 |
| SDAR 8x32K | Stable-dLLM 95% | 3.056 | 9.1 | 1.012 | 1.22x | 1.99x | 1.25x | 1755 / 1455 |
| SDAR 8x32K | same, no transition | 2.892 | 9.2 | 1.011 | 1.29x | 1.99x | 1.33x | 1755 / 1545 |
| SDAR 8x32K | dense | 3.736 | 13.2 | 1.008 | 1.00x | 1.00x | 1.00x | 1710 / 1140 |
| LLaDA 1x32K | Stable-dLLM 95% | 3.439 | 17.9 | 1.023 | 1.04x | 1.07x | 1.04x | 1755 / 1755 |
| LLaDA 1x32K | same, no transition | 3.627 | 16.6 | 1.027 | 0.98x | 1.09x | 0.98x | 1755 / 1755 |
| LLaDA 1x32K | dense | 3.566 | 18.5 | 1.020 | 1.00x | 1.00x | 1.00x | 1755 / 1755 |
| LLaDA 4x32K | Stable-dLLM 95% | 1.950 | 17.9 | 1.018 | 1.08x | 1.14x | 1.08x | 1755 / 1755 |
| LLaDA 4x32K | same, no transition | 2.026 | 17.7 | 1.018 | 1.04x | 1.11x | 1.04x | 1755 / 1755 |
| LLaDA 4x32K | dense | 2.109 | 18.9 | 1.016 | 1.00x | 1.00x | 1.00x | 1755 / 1755 |
| LLaDA 8x32K | Stable-dLLM 95% | 1.328 | 18.8 | 1.019 | 1.18x | 1.20x | 1.18x | 1755 / 1755 |
| LLaDA 8x32K | same, no transition | 1.386 | 18.2 | 1.019 | 1.13x | 1.18x | 1.13x | 1755 / 1755 |
| LLaDA 8x32K | dense | 1.569 | 19.1 | 1.014 | 1.00x | 1.00x | 1.00x | 1755 / 1665 |

**Why live batches gain less than composed ones:**

| Stable-dLLM over dense at equal steps | composed: all requests in step | live | live passes in which at least one request selects tiles | active requests per pass |
|---|---|---|---|---|
| SDAR 1x32K | 1.07x | **1.07x** | 28% | 1.0 |
| SDAR 4x32K | 1.38x | **1.24x** | 53% | 3.1 |
| SDAR 8x32K | 1.59x | **1.22x** | 58% | 4.9 |
| LLaDA 1x32K | 1.01x | **1.04x** | 26% | 1.0 |
| LLaDA 4x32K | 1.13x | **1.08x** | 54% | 3.3 |
| LLaDA 8x32K | 1.22x | **1.18x** | 78% | 6.6 |

- **Requests drift apart.** Each one refreshes every fourth step on its own clock, and a pass that selects tiles for one request costs more for all of them.
- **The batch isn't always full,** because requests end at different times, and smaller batches gain less. We did not measure the two effects separately. At batch 1 neither occurs, and the numbers agree within 0.03x.
- **The block transition doesn't pay off live at SDAR 8x32K.** The arm without it is faster per step (1.29x against 1.22x), and whole decodes take the same time. In the other five live cells the transition is faster per step.
- Letting the requests of a batch refresh together could close part of the gap, but it changes when tiles are selected. That is a method decision and was not tried here.

**Reading the live table:**

- "Whole decode" includes the change in steps. On these few SDAR prompts Stable-dLLM needs far fewer steps than dense, so 2x is not a general result.
- **How the clock was held.** Eight SDAR requests at once draw 700 W, and the clock then falls as low as 1140 MHz, mostly for dense. That flatters the sparse arm. The main columns therefore use device times of runs with short rests plus the host time of a
  continuous run; the continuous result is in its own column. In the paced runs the clock left 1755 MHz only once (1710 MHz, dense at SDAR 8x32K).
- SDAR at 4x64K has no live run, because the exposed prompts are 32K long.

## 3. DiffusionGemma in vLLM's `FULL` graphs

Replayed steps at 1755 MHz. "Native" layers are our launches for everything except GLOBAL attention, used for dense and sparse alike; numbers in brackets are with vLLM's unchanged layers.

| prompt | dense step, ms: vLLM's layers → native | all-kept against dense | held | refresh | mean Stable-dLLM step | dense / Stable-dLLM | GLOBAL attention share |
|---|---|---|---|---|---|---|---|
| 2K | 13.84 → 10.96 | +0.69% (+0.57%) | 10.92 | 11.48 | 11.06 | **0.99x** (0.97x) | 3% → 4% |
| 4K | 14.62 → 11.48 | +0.73% (+0.46%) | 11.15 | 11.74 | 11.30 | **1.02x** (1.01x) | 5% → 6% |
| 8K | 14.44 → 11.52 | +0.80% (+0.65%) | 10.59 | 11.29 | 10.77 | **1.07x** (1.05x) | 9% → 12% |
| 16K | 15.96 → 12.91 | +0.68% (+0.46%) | 10.86 | 11.74 | 11.08 | **1.17x** (1.12x) | 15% → 19% |
| 32K | 18.38 → 15.33 | +0.44% (+0.20%) | 11.10 | 12.32 | 11.40 | **1.34x** (1.26x) | 26% → 31% |
| 45K | 20.04 → 16.98 | +0.51% (+0.19%) | 11.39 | 12.82 | 11.74 | **1.45x** (1.35x) | 32% → 38% |
| 64K | 22.89 → 19.83 | -0.08% (+0.07%) | 11.56 | 13.49 | 12.04 | **1.65x** (1.50x) | 40% → 46% |
| 90K | 26.15 → 23.12 | +0.23% (+0.02%) | 11.89 | 14.35 | 12.50 | **1.85x** (1.68x) | 48% → 54% |
| 128K | 31.68 → 28.61 | -0.11% (-0.20%) | 12.49 | 15.72 | 13.30 | **2.15x** (1.93x) | 58% → 64% |

- **L\* = 3,046 cached tokens with native layers, 3,723 with vLLM's layers.**
- **Dense GLOBAL attention runs at about 31% of the tensor-core peak.** It is FlashAttention-4's kernel for a head width of 512, which we did not replace. A faster dense kernel would lower the speedups in this table.
- **Whole requests** (time per step, commit passes included; the clock can't be held here and fell to 1440 MHz at times). "Before" is the frozen sparse path in `PIECEWISE` graphs:

| prompt | dense, `FULL` | Stable-dLLM, `FULL`, native layers | before: dense, `PIECEWISE` | before: Stable-dLLM, `PIECEWISE` | Stable-dLLM, before / now |
|---|---|---|---|---|---|
| 16K | 24.8 → 20.0 | 18.6 | 30.5 | 28.0 | 1.51x |
| 32K | 26.8 → 23.3 | 18.9 | 32.2 | 29.2 | 1.55x |
| 45K | 29.4 → 25.3 | 20.8 | 35.3 | 31.1 | 1.49x |
| 64K | 33.1 → 29.3 | 22.5 | 38.8 | 31.9 | 1.42x |
| 90K | 37.9 → 33.8 | 25.1 | 41.2 | 34.2 | 1.36x |
| 128K | 45.9 → 40.6 | 26.0 | 51.7 | 37.5 | 1.44x |

- `PIECEWISE` costs vLLM's own dense path 9–23% per step against `FULL`. Stable-dLLM no longer pays that; with the native layers it is 1.36–1.55x as fast as before.
- Time per step of whole requests isn't comparable between arms with different numbers of steps, because commit passes are spread over them. L\* therefore comes from the replayed steps.

## 4. Our held attention against the official kernels of MAGE and Sparse-dLLM

µs per layer at real tile overlap, 8 launches per graph:

| µs: ours / MAGE / SparseD | 70% skip | 90% | 95% |
|---|---|---|---|
| SDAR 1x32K | **40.9** / 57.1 / 285 | **25.7** / 34.9 / 104 | **21.8** / 30.7 / 55.7 |
| SDAR 4x32K | **122** / 169 / 286 | **58.3** / 68.7 / 106 | **39.3** / 41.7 / 59.6 |
| SDAR 8x32K | **229** / 276 / 567 | **101** / 110 / 207 | **63.3** / 69.2 / 114 |
| SDAR 1x64K | **66.4** / 81.7 / 554 | **34.9** / 45.5 / 195 | **26.3** / 34.9 / 104 |
| SDAR 4x64K | **226** / 310 / 557 | **98.9** / 119 / 199 | **60.2** / 68.4 / 107 |
| SDAR 8x64K | **440** / 525 / 1111 | **179** / 193 / 391 | **102** / 111 / 208 |
| SDAR 1x128K | **118** / 146 / 1099 | **56.3** / 65.0 / 377 | **35.1** / 46.7 / 197 |
| SDAR 4x128K | **432** / 593 / 1094 | **179** / 218 / 378 | **100** / 118 / 199 |
| SDAR 8x128K | **857** / 1028 / 2199 | **344** / 360 / 756 | **184** / 194 / 395 |
| LLaDA 1x32K | **29.9** / 49.3 / 290 | **19.7** / 40.7 / 105 | **16.5** / 35.0 / 56.5 |
| LLaDA 4x32K | **69.4** / 90.8 / 287 | **36.2** / 46.9 / 105 | **25.2** / 34.0 / 58.8 |
| LLaDA 8x32K | **124** / 169 / 288 | **58.5** / 68.4 / 107 | **38.7** / 41.7 / 60.2 |
| LLaDA 1x64K | **41.9** / 66.7 / 571 | **26.4** / 44.7 / 202 | **21.2** / 40.8 / 105 |
| LLaDA 4x64K | **122** / 171 / 561 | **58.3** / 70.7 / 197 | **36.4** / 46.9 / 105 |
| LLaDA 8x64K | **226** / 311 / 564 | **97.5** / 119 / 200 | **58.9** / 68.9 / 107 |
| LLaDA 1x128K | **67.6** / 90.6 / 1126 | **35.8** / 55.4 / 387 | **26.7** / 44.5 / 203 |
| LLaDA 4x128K | **225** / 331 / 1111 | **99.9** / 126 / 380 | **58.4** / 69.9 / 199 |
| LLaDA 8x128K | **431** / 594 / 1114 | **179** / 219 / 384 | **100** / 119 / 202 |

| tile maps | launches per graph | cells won against both | against MAGE (median) | against SparseD (median) |
|---|---|---|---|---|
| overlap of real decodes | chain of 8 | 54 of 54 | 1.04–2.12x (1.28x) | 1.52–16.65x (2.56x) |
| one map per KV head | chain of 8 | 54 of 54 | 1.71–2.76x (2.19x) | 2.52–26.88x (4.77x) |
| four independent random maps | chain of 8 | 27 of 54 | 0.71–1.83x (1.00x) | 1.19–13.96x (2.08x) |
| overlap of real decodes | single | 52 of 54 | 0.94–1.89x (1.19x) | 1.31–15.61x (2.50x) |
| one map per KV head | single | 54 of 54 | 1.57–2.62x (2.02x) | 2.20–24.95x (4.52x) |
| four independent random maps | single | 22 of 54 | 0.69–1.70x (0.94x) | 1.04–13.13x (2.01x) |

- **"Real" overlap** means that the four query heads of a KV head choose partly the same tiles, as measured in decodes (0.55 tiles read per tile kept).
- **With four fully independent random maps MAGE wins half of the cells.** Our kernel must then read the union of the four maps. At 8x32K and 90% skip that alone takes as long as MAGE's whole kernel. Such maps did not occur in decodes.
- **One launch per graph:** two losses to MAGE at 95% skip (SDAR 4x32K 46.4 against 43.7 µs, LLaDA 8x32K 46.8 against 43.8 µs). In a real pass, launches follow each other as in the chain.
- **The earlier `FoldedSparse` is still faster alone at SDAR 1x32K, 95%** (19.0 against 21.8 µs). Inside a pass both take 21.5 µs.

**Selection cost of the published methods:**

| µs per layer, 32K tokens | SDAR 1x | SDAR 8x | LLaDA 1x | LLaDA 8x |
|---|---|---|---|---|
| **Stable-dLLM, whole refresh selection** | **62** | **176** | **49** | **102** |
| MAGE, official Triton + FlashInfer code | 76 | 327 | 51 | 186 |
| MAGE, our port used in the Stage 2 engine | 255 | 795 | 210 | 490 |
| BLASST, our port | 173 | 416 | 134 | 309 |
| Step-dLLM, our port | 250 | 530 | 222 | 360 |
| Sparse-dLLM, our port | 343 | 964 | 304 | 586 |
| Sparse-dLLM, official code, run eagerly | 5,275 | 15,111 | 5,445 | 7,753 |
| frozen callbacks of the earlier gates, run eagerly (MAGE / BLASST / Step-dLLM / Sparse-dLLM) | 4.9 / 2.7 / 4.6 / 10.7 ms | 27.7 / 11.5 / 21.4 / 24.8 ms | 2.9 / 1.8 / 3.7 / 2.4 ms | 20.6 / 8.4 / 13.7 / 25.0 ms |

- **Stable-dLLM's selection is cheaper than every published one,** 1.04–1.85x against MAGE's official code. It is paid every fourth step.
- **Our port of MAGE's selection is 2.4–4.1 times slower than the official code.** It reproduces the frozen callback's choices exactly (0 different tokens), but was not tuned further. For MAGE, quote the official number.
- **FlashBlock and RISA are not in this table,** because they don't build a tile list per layer. Their cost is part of the engine's time per step: 0.6–1.3 times dense for FlashBlock and 3 to 19 times dense for RISA, whose selector is still eager PyTorch.

## 5. Stage 2 projection

| GPU hours | before | now | MATH-500 | AIME 24+25 | LiveCodeBench 175 | LongBench v1 |
|---|---|---|---|---|---|---|
| DG | 18.8 | **17.56** | 2.81 | 1.51 | 5.31 | 7.92 |
| LLaDA | 251.8 | **6.28** | 2.44 | 1.18 | 0.36 | 2.30 |
| SDAR | 115.0 | **4.55** | 1.66 | 0.50 | 0.99 | 1.41 |
| all | 385.5 | **28.4** | 6.91 | 3.19 | 6.66 | 11.63 |

| GPU hours, all panels | dense | Stable-dLLM, each of 3 | MAGE | Sparse-dLLM | Step-dLLM | FlashBlock | RISA | BLASST |
|---|---|---|---|---|---|---|---|---|
| DG | 1.23 | 1.24 | 1.95 | 2.06 | 2.38 | 2.18 | 2.00 | 2.03 |
| LLaDA | 0.45 | 0.33 | 0.50 | 0.46 | 0.57 | 0.50 | 2.21 | 0.43 |
| SDAR | 0.23 | 0.18 | 0.26 | 0.33 | 0.28 | 0.25 | 2.08 | 0.25 |

- **Method:** steps per item from Stage 0's dense probes, scaled by each arm's steps on the same probe items, times the measured time per step with 8 slots. No item is left out.
- **LongBench prompts are written to the cache once and shared by the ten arms.** If every arm writes its own: +3.1 h (SDAR) and +1.5 h (LLaDA).
- **DiffusionGemma is 62% of the total.** Its published methods stay on the old eager runner at their Stage 0 times (12.6 h). Its dense arm is 0.87x of Stage 0's time.
- **RISA is the most expensive arm** because its selector is eager PyTorch.
- **Uncertainty:** the step counts of each arm come from only 12 probe items, so single cells can be far off.

## 6. Parity and tests

| Check | Result |
|---|---|
| Kernels, SDAR and LLaDA | 79 of 79 cases: 0 mismatched tiles, log masses, scores, ranks and tables; attention and products cosine ≥ 0.99999 against FP32 |
| Kernels, DiffusionGemma | 15 of 15 cases, one of them with experts of exactly equal scores |
| GPU samplers | 0 token differences in 11,421 LLaDA and 2,287 SDAR steps |
| DiffusionGemma outputs inside a build | 132 of 132 pairs identical: all-kept = dense, new path = frozen path; 90 requests run twice gave the same output |
| DiffusionGemma, `FULL` against `PIECEWISE` | 44 of 44 pairs identical: dense, Stable-dLLM and the arm without transition. vLLM's sampler needed fixed block sizes for this (see below) |
| Held against refresh, overlapping against separate launches | same bits on SDAR and LLaDA |
| SDAR whole passes, logit cosine | 1x32K: dense 0.9999 (old path at another batch size 0.9998), fused 0.9998 (old path 0.9998); 4x16K: dense 0.9999 (old path at another batch size 0.9999), fused 0.9997 (old path 0.9997) |
| SDAR sparse passes at 95% skip against the frozen path | 1x32K: 0.9991 (frozen path at another batch size 0.9982); 4x16K: 0.9829 (frozen path at another batch size 0.9846) |
| LLaDA whole passes, logit cosine ≥ 0.999 | **missed in 7 of 7 contexts** (0.881 in one 160-token case, otherwise 0.986–0.9989) |
| GPU tests | 94 passed, 30 deselected |

**Two causes of different DiffusionGemma outputs were found late and fixed:**

- **vLLM's two builds rounded differently.** PyTorch picks the block size of small kernels by timing when it compiles them. For the softmax of the sampler the two builds got different ones, and vLLM's own dense path then gave other outputs in 3 of 11 requests (all arms: 21 of 44). Every arm now uses the same fixed sizes.
- **Our router launch had an error.** When two experts tied for a token's eighth place, timing decided which one was used. One of the 88 requests of the parity set was affected; repeated, it gave two outputs about equally often. The lower expert now always wins, and the request gave the same output in 27 of 27 runs. The kernel cases, GPU tests, replayed steps, live runs and parity runs in `FULL` were repeated with the corrected kernel. Step times changed by at most 0.4%, so the component times in section 1 were not measured again. LLaDA's router never had the error.

**LLaDA's missed bar is rounding, as far as we can tell.** The model picks 8 of 256 experts per token, often by near-ties, so tiny differences change whole vectors. We compared both paths with the same pass in FP32 on 38 states (median of 1 − cosine):

| | new path | old path | FP32 itself after 0.2% noise on its input |
|---|---|---|---|
| dense | 0.0017 | 0.0018 | 0.0008 |
| 95% skip | 0.0067 | 0.0083 | 0.0071 |
| worst state, dense / 95% skip | 0.018 / 0.062 | 0.006 / 0.031 | 0.004 / 0.060 |

**Tokens of the Stage 2 engine and the audited runner** on 12 probe items: identical outputs, and the mean share of the first 256 tokens before the first difference. They differ about as much as the engine differs from itself at another batch size.

|  | arm | engine against the audited runner | engine, 8 slots against 1 |
|---|---|---|---|
| LLaDA | Stable-dLLM 95% | 1 of 12, 0.15 | 2 of 12, 0.31 |
| LLaDA | dense | 4 of 12, 0.38 | 3 of 12, 0.35 |
| LLaDA | BLASST | 2 of 12, 0.33 | 4 of 12, 0.49 |
| LLaDA | FlashBlock | 1 of 12, 0.41 | 1 of 12, 0.26 |
| LLaDA | MAGE | 3 of 12, 0.44 | 3 of 12, 0.36 |
| LLaDA | RISA | 4 of 12, 0.49 | 3 of 12, 0.31 |
| LLaDA | Sparse-dLLM | 3 of 12, 0.41 | 2 of 12, 0.27 |
| LLaDA | Step-dLLM | 4 of 12, 0.49 | 3 of 12, 0.36 |
| SDAR | Stable-dLLM 95% | 3 of 12, 0.35 | 2 of 12, 0.30 |
| SDAR | dense | 7 of 12, 0.68 | 5 of 12, 0.49 |
| SDAR | BLASST | 6 of 12, 0.48 | 6 of 12, 0.53 |
| SDAR | FlashBlock | 4 of 12, 0.26 | 6 of 12, 0.45 |
| SDAR | MAGE | 7 of 12, 0.64 | 6 of 12, 0.51 |
| SDAR | RISA | 7 of 12, 0.67 | 7 of 12, 0.53 |
| SDAR | Sparse-dLLM | 7 of 12, 0.61 | 7 of 12, 0.61 |
| SDAR | Step-dLLM | 6 of 12, 0.38 | 6 of 12, 0.40 |

FlashBlock on SDAR (0.26 against 0.45) and LLaDA's Stable-dLLM (0.15 against 0.31) agree less than their controls. The kernel cases show no wrong tile or token for either, but with 12 items we can't rule out more than rounding.

## 7. An error in earlier gates

**The live runs of Gates 2J and 2K at batch 4 and 8 skipped about 90.6% of the tiles, not 95%.** `gate2j_live.py:198` passes the tile total of all requests where the selector expects that of one request, so twice the budget was kept.
Composed times, single-request runs and everything in this gate are not affected. The frozen files were left as they are.

## 8. What was kept and what was reverted

| Kept | Gain |
|---|---|
| One set of kernels for a whole pass, 7 launches per layer instead of 15 to 25 | backbone 1.5–2.8x |
| LLaDA's expert layer in two launches | dense 1x32K 8.43 → 4.04 ms in its first version |
| Attention with its merge step inside the launch, neighbouring SMs reading the same tiles | −10 µs per layer at batch 1; fused −14 to −18% |
| Whole tile selection in one launch | 1.1–1.25x |
| Products split over a pair of SMs, chosen by whole passes | 7–9% at batch 1 |
| Early reads for the work after each output tile | up to 17% per product |
| Kernels below 64 KB of machine code | 1–7% per pass |
| `evict_first` hint for single requests | 1–3% per pass |
| DiffusionGemma: everything behind attention in two launches, one LOCAL attention launch, one q/k/v launch | −1.9, −0.7 and −0.75 ms per step |

| Reverted | Why |
|---|---|
| Loading weights or tiles into the L2 cache ahead of time | up to 85% slower: reads are already limited by memory |
| One persistent launch for all products of a layer | passes 8–20% slower on SDAR; idle SMs cannot help |
| Two product kernels sharing an SM; clusters of four blocks | 5–10% slower; four-block clusters don't all fit on this GPU |
| Wider product tiles (256 x 192, 512 threads) | slower everywhere |
| Two pairs of warpgroups for fused attention | slower on LLaDA in every pass |
| Separate buffers for weights and inputs | slower at every size |
| `evict_first` on DiffusionGemma's expert weights | held step +0.5 ms |
| Own products for DiffusionGemma's 256 rows | cuBLAS is faster (15 against 19 µs) |
| DiffusionGemma's steps without vLLM's scheduler | 0–2% only |
| Three kinds of look-ahead between launches | at most 1% |

Not attempted: a fused LM head and sampler for DiffusionGemma (about 1.2 ms per step), a faster dense GLOBAL attention kernel for it, and a compiled runner for its published methods. All rounds are in [`exploration_log.md`](exploration_log.md).
