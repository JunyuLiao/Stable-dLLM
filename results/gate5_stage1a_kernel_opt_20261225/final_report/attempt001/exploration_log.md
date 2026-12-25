# Exploration log — Gate 5 Stage 1A

What was tried, what was kept, what was reverted, and why. All times are from the H100 locked at 1755 MHz. Entries marked
*exploratory* used 3 timing rounds and synthetic states; the final tables of `summary.md` are separate runs.

Words used below: a **pass** is one forward pass of the network for all requests of the batch. A **dense** pass reads every
key/value tile, a **held** pass reuses the tile lists of an earlier step, a **refresh** pass selects tiles again, and a
**fused** pass commits a finished block and starts the next one at once. A **tile** is 64 tokens. **HBM limit** is the time the
GPU needs just to read the data from memory at the 3.0 TB/s that is reachable in practice.

## Round 0 — before the GPU phase

* **Kept: own kernels for the whole pass.** The earlier code launched 15 to 25 PyTorch, Triton and CuTe kernels per layer.
  The new stack has 7 per layer (norm, q/k/v, attention, output projection, norm, up, down) plus one for a tile selection, all
  written with the public CUTLASS/CuTe headers and shared by the dense and the sparse arms.
* **Kept: tables in device memory.** Lengths, tile lists and the split of work over the GPU's 132 SMs are read from tables. One
  captured CUDA graph therefore serves any mix of requests, and nothing is captured or compiled while a run is timed.
* **Kept: a functional CPU emulator of all kernels** (not part of the deliverable). It runs the same source, checks every memory
  access and alignment, and lets blocks wait for each other. It found five defects before they reached the GPU, among them two
  that would have hung the device.

## Round 1 — matrix products (q/k/v, output, FFN, LM head)

These products read their weights from HBM once per pass, so the goal is to run at the HBM limit.

| us per product (exploratory) | 32 rows | 64 rows | 128 rows | 256 rows | 512 rows | HBM limit |
|---|---|---|---|---|---|---|
| q/k/v, cuBLAS / ours (ours includes rotary, norm and cache store) | 22.4 / 23.1 | 21.2 / 23.3 | 22.7 / 24.0 | 24.4 / 29.2 | 38.6 / 46.3 | 16.8 |
| output projection | 15.5 / 15.6 | 15.6 / 16.7 | 16.2 / 18.3 | 20 / 22.5 | 26.9 / 29.4 | 11.2 |
| FFN up (ours includes SwiGLU) | 71.9 / 70.5 | 72.4 / 73.6 | 76.1 / 76.5 | 83.2 / 91.6 | 142.2 / 150.6 | 67.1 |
| FFN down | 40.7 / 39.1 | 42.3 / 40.1 | 39.7 / 41.7 | 50.5 / 53.0 | 72.6 / 76.5 | 33.6 |

* **Kept: neighbouring blocks share weight tiles.** Two blocks that compute different rows with the same weights load each
  tile once and deliver it to both (cluster multicast). Without it, every row block reads the weights again from L2.
* **Kept: the q/k/v epilogue inside the product launch** (split, RMS norm, rotary embedding, cache store and FP8 store). It
  replaces a launch per layer.
* **Kept: overlapping launches.** A kernel may be placed on the GPU while the one before it finishes, and waits there. This
  hides most of the start-up time of the many short kernels.
* **Reverted: loading weights into L2 ahead of time.** TMA prefetches 4 to 16 stages ahead were slower in all 12 cases (up, 128
  rows: 79 -> 122 us), and L2 prefetch instructions from idle threads were slower as well (71 -> 80-101 us at 32 rows). The
  reads were already limited by HBM, so the extra requests only got in the way.
* **Reverted: a different order of reading per block** ("staggered"): at most 4% either way, within noise.
* **Reverted: two loader threads, and one release per warpgroup:** no change.
* **Reverted: sharing inputs between channel neighbours, and clusters of four blocks:** never the fastest choice.
* **Reverted: fewer stages in flight.** 3 stages were 40-65% slower and 4 stages 10-18% slower than 6 or more.
* Side finding: one integer division per load in the loader thread made the products 10-30% slower. The loader is the
  bottleneck as soon as it does anything but issue loads.

## Round 2 — first run of the new attention and selection kernels on the GPU

**Parity.** All 55 synthetic cases for SDAR and LLaDA pass on the GPU, and so do the 4 MoE cases and the 5 DiffusionGemma cases.
The one-launch tile selections (SDAR/LLaDA and DiffusionGemma) give the same bits as the frozen Triton chain: 0 mismatches in log
masses, scores, ranks and kept tiles.

* **Kept: attention with its merge step inside one launch.** SMs that work on parts of the same query wait for each other and
  add their partial results themselves. At batch 1 this is worth about 10 us per layer. Dense went from 69 to 62 us and held
  from 31 to 21 us, compared with a separate merge kernel.
* **Kept: the whole tile selection in one launch** (scan, normalise, rank, budget, tile lists). At batch 1 / 8 it takes 72 / 182 us
  per layer, down from 77 / 213 us with separate launches. Ranking and packing are still the slow parts (Round 3).
* **Kept: a new reduction for the LM head.** It cut the head from 549 / 620 / 836 to 433 / 509 / 723 us per pass at batch 1 / 4 / 8.
* **Fixed on the GPU:** a misaligned read in the ranking step when a request has at most one optional tile. It stopped the first
  run. The emulator now checks alignment and finds this defect when it is put back.

### Dead ends of this round

* **Merge kernel started early, on top of the running attention kernel:** about 10 us per layer slower than the plain order. The merge
  moved into the attention kernel instead.
* **Norm kernel that lets the next product start before its own wait:** 0.6% faster at batch 1, 1-7% slower at batch 8.
* **Two product kernels sharing an SM** (each with half of the shared memory): 5-10% slower. Fewer loads in flight cost more than the
  earlier start gains.
* **One persistent launch for all products of a layer** (output projection, norm, up, down, norm, next q/k/v). The idea was that memory
  would never idle between products. It gave the same bits as the separate launches, but whole passes became **8-20% slower on SDAR and
  1-5% slower on LLaDA**. A timeline showed why. Products with few output channels occupy only 64 of the 132 SMs. The other SMs load the next
  product's weights until their buffers are full and then wait, so memory throughput falls to about 1.8 TB/s. As separate launches,
  the next product already starts on the free SMs, which gives most of the hoped-for overlap at no cost. Removed.

## Round 3 — DiffusionGemma parity, mixture of experts

**DiffusionGemma inside vLLM's `FULL` graphs is now bit-exact.** The first runs showed a difference between the all-kept arm and dense
decoding. The cause was ours: the sparse path asked FlashAttention-4 for 4 key splits, but FA4's own rule gives 2 at every length above
256 tokens, and another number of splits rounds differently. With 2 splits, on one prompt cut to 16,384 and 45,056 tokens (256 new
tokens):

| output compared with | `FULL` | `PIECEWISE` |
|---|---|---|
| all-kept vs dense | identical | identical |
| `a2:carry:r4` and `fix@95` vs the frozen eager path | identical | identical |

The five kernel cases still give 0 mismatches (log masses, kept tiles, pages, lengths, FP8 keys, outputs).

**Mixture of experts: two launches per layer instead of a chain of small ones.** Whole LLaDA passes now take about half the time of
the fastest earlier code (1755 MHz, 32K tokens, ms per pass; "before" = `bench/before_llada_final.json`, "now" = 3 exploratory rounds):

| batch | dense before / now | held before / now | refresh before / now |
|---|---|---|---|
| 1 | 8.43 / 4.04 | 7.80 / 3.72 | 8.94 / 4.65 |
| 4 | 11.75 / 7.56 | 10.11 / 6.09 | 11.78 / 7.49 |
| 8 | 15.35 / 11.47 | 12.39 / 8.60 | 14.79 / 10.56 |

* **Kept: `g5_route`** scores all 256 experts, applies the 48-expert limit per block, picks the top 8 and builds the work items.
* **Kept: `g5_experts`** runs shared and routed experts in one persistent launch. SMs take work items from a shared counter, and the
  last SM that touches a row adds the results and normalises the row for the next layer. 0 expert-id mismatches at 1 to 16 blocks,
  and the same error against FP64 as vLLM's kernels.
* Found by the CPU emulator before the first GPU run: a block could read a result count before the other SM's data was visible.
* Lost about 20 minutes of GPU time to misleading component timings: the expert launch ran into its 1 s time-outs when it was timed
  without the router launch, because the router used to reset its counters. The expert launch now resets them itself.

**Tile selection, second version.** µs per layer at batch 1 / 4 / 8, still bit-identical to the frozen chain (14 cases, debug and
release build, 0 mismatches):

| | before (frozen Triton chain) | now | of which key scan |
|---|---|---|---|
| SDAR | 60.8 / 118.6 / 192.1 | 48.3 / 89.5 / 157.7 | 25.8 / 65.0 / 117.3 |
| LLaDA | 48.0 / 77.2 / 115.8 | 38.0 / 58.3 / 85.0 | 16.4 / 39.4 / 64.8 |

* **Kept:** ranks by merging sorted lists, a histogram for the budget cut, and packing by several threads per head.
* **The key scan is limited by exponentials and instruction issue, not by memory.** At SDAR 8x32K it takes 121 µs; without any loads it
  still takes 113.5 µs, and without exponentials 98 µs. The frozen numerics (one exponential per query row and key) leave little room.

**Matrix products with the norm folded in.** The norm in front of a product no longer needs its own launch: every row carries its sums
of squares, and the norm's weights are multiplied into the product's weights once at load time. The result is slightly closer to FP64
than the original BF16 path (relative error 0.0023 against 0.0029).

* **Kept:** SDAR 1x32K dense 8.25 -> 7.98 ms, held 6.84 -> 6.62 ms; 8x32K held 11.66 -> 11.45 ms.
* **Kept:** a leaner LM head, 723 -> 545 µs per pass at batch 8.
* The first version gained nothing: it read the norm factors in 8 round trips to memory, one after another. All reads are now issued
  together.
* **Reverted: a wide product tile of 256 x 192 values with 512 threads.** It was slower everywhere (FFN up 99.7 against 92.6 µs at 256
  rows, LM head 578 against 520 µs). Even without any loads its loop reached only two thirds of the tensor-core peak, for a reason we
  did not find.

**Three GPU faults, three lost leases (attempts 002, 003, 004).** Each was an out-of-range access of ours that also stopped the MPS server, so
the reservation had to be given back: a misaligned copy, a counter left over by a timing-only launch, and a work buffer that was one word
too short in a scratch script. Since then counters are masked before they are used as an index, and buffers come only from the study's
own classes.

**Attention is still slower than FlashAttention-4 in some passes.** The final `before` measurements show it for held passes at batch 4
and 8 (SDAR 53.6 against 46.1 µs and 93.5 against 83.3 µs per layer), for fused SDAR passes (516 against 420 µs at batch 8) and for dense
passes at batch 8. A timeline of the launch shows two losses: SMs with equal work finish up to 47 µs apart, and the merge step reads its partial
results one after another (about 17 µs). Round 4 rewrites both.
