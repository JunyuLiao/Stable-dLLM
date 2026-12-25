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
