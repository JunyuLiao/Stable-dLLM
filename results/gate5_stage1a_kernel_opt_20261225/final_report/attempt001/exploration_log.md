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

**GPU faults and lost leases.** A GPU fault of any client stops the MPS server, so the reservation has to be given back. This happened in
every lease so far (attempts 001 to 007), always through our own unfinished code. The causes are listed in round 4.

**Attention is still slower than FlashAttention-4 in some passes.** The final `before` measurements show it for held passes at batch 4
and 8 (SDAR 53.6 against 46.1 µs and 93.5 against 83.3 µs per layer), for fused SDAR passes (516 against 420 µs at batch 8) and for dense
passes at batch 8. A timeline of the launch shows two losses: SMs with equal work finish up to 47 µs apart, and the merge step reads its partial
results one after another (about 17 µs). Round 4 rewrites both.

## Round 4 - attention rewritten, products chosen by whole passes (2026-12-25 / 26)

Times are exploratory (3 rounds, 1755 MHz, 32K tokens, 95% synthetic maps) unless stated otherwise.

**Attention, second version.** µs per layer at batch 1 / 4 / 8:

| | round 3 | now | FlashAttention-4 path (`before`) |
|---|---|---|---|
| SDAR dense | 61.7 / 198.4 / 377.4 | 55.2 / 187.0 / 363.0 | 66.5 / 196.7 / 353.4 |
| SDAR held | 20.7 / 53.6 / 93.5 | 21.3 / 48.9 / 80.9 | 21.6 / 46.1 / 83.3 |
| SDAR fused | 82.5 / 270.5 / 516.4 | 61.2 / 213.0 / 410.0 | 72.9 / 224.6 / 419.7 |
| LLaDA dense | 36.9 / 106.6 / 199.3 | 34.8 / 99.5 / 187.3 | 49.4 / 111.9 / 195.6 |
| LLaDA held | 18.2 / 32.6 / 53.4 | 16.7 / 31.4 / 49.4 | 17.9 / 29.3 / 45.6 |
| LLaDA fused | 49.5 / 144.9 / 268.0 | 38.6 / 115.2 / 220.8 | 50.9 / 123.4 / 222.3 |

* **Kept: one query group per SM.** SMs that worked for two groups loaded their queries twice and were always the last to finish.
* **Kept: neighbouring SMs read the same tiles at the same time.** In a fused pass the committed block and the next block's first step
  read the same keys. If the two SMs that share a texture processing cluster load the same tile together, the pass is 14 to 18% faster
  than with both on arbitrary SMs. It costs nothing in the other passes.
* **Kept: keys and values are released separately, 128 keys per stage.** Alone this helped only at batch 1 (-1.4 µs dense, -2.7 µs
  fused); together with the paired SMs it also helps at batch 8 (452 -> 411 µs fused).
* **Kept: partial results in FP32, written straight from the registers, and merged by 64 shares per query group.** BF16 partial results lost
  accuracy as soon as the softmax reference was no longer the running maximum.
* **Kept: a fixed reference score instead of a running maximum** (+7% loop speed on cached data). A rare score far above the reference
  makes the warp recompute that step. Token masks (Sparse-dLLM, Step-dLLM) move the reference with every step instead.
* **Reverted: prefetching 4, 8 or 16 further tiles into the L2 cache.** Dense passes became 45 to 85% slower.
* **Reverted: a kernel with two pairs of warpgroups for fused passes and a merge with 24 loads per thread.** Slower for LLaDA in every pass
  (dense 45.4 against 37.6 µs at batch 1).
* **Not built: a shared queue of tiles between SMs.** Results would depend on which SM takes which tile, so runs would not repeat bit by bit.
* Turns between the two warpgroups of an SM gain at most 0.6% in dense passes. They stay because they cost nothing.
* Still slower than FlashAttention-4: SDAR dense at batch 8 (+2.7%), SDAR held at batch 4 (+6%), LLaDA held at batch 4 and 8 (+7%, +8%).

**Products: shapes have to be chosen by whole passes, not alone.** Splitting K over a pair of SMs, so that each output tile is finished
sooner, is only 1 to 3% faster when a product is timed alone. In whole SDAR passes at batch 1 it saves 7 to 9%:

| SDAR 1x32K, ms per pass | dense | held | refresh | fused |
|---|---|---|---|---|
| round 3 | 7.98 | 6.62 | 8.86 | 9.47 |
| new attention, old shapes | 8.13 | 6.98 | 9.78 | 9.11 |
| new attention, K split for q/k/v, output and FFN down | 7.51 | 6.33 | 9.14 | 8.22 |

* **Kept:** a table of shapes by kind of product, rows and channels (five of them with a K split).
* **Removed: tiles of 128 and more rows by 64 channels, and tiles split over four SMs in both directions.** At batch 8 they gained at most 0.6% in one pass
  and lost up to 3.7% in others.
* **Removed: three ways to look ahead between launches** (early expert loads, early release of the next launch, both together). None changed a
  pass by more than 1%; without all three LLaDA 1x32K dense takes 4.29 against 4.34 ms.
* An earlier estimate said that tall tiles would save a quarter of the FFN time by reading less from L2. It was wrong: predicted 72 to 78 µs for the
  FFN's first product at batch 8, measured 89.5 µs. Round 5 shows what had been missed: the work after each output tile.
* A measuring error on the way: products timed on all-zero activations look slower than on real ones. All later timings use real rows.

**DiffusionGemma does not run at the memory limit outside its GLOBAL layers.** Hardware counters show 16 to 23 GB read per step, about a
third of the memory rate. The earlier estimate in this log (a backbone close to the limit) is withdrawn. A profile of one step at 45K tokens:
expert kernels 7.2 ms, GLOBAL attention 6.5 ms dense or 0.6 ms held, LOCAL attention 1.3 ms, 331 norm launches 1.1 ms, everything else about 4 ms.

**What the checks caught.**

* A race that only the GPU showed: a warpgroup that skips a tile signed off the values of a round that was still open. The parity check
  "early loads change nothing" found it, the emulator did not. Skipping now waits for the round before.
* Causes of the lost leases 001 to 008: too few slots for partial results; a copy with a misaligned address (twice, the second time a TMA target that was
  aligned to 16 instead of 128 bytes); counters left over by a timing-only launch; a work buffer one word too short; a debug build whose timed-out wait
  released all others; a probe that expected fewer bytes than it loaded; and two buffers of the same name in one Python class, so that the router
  wrote past the smaller one. The emulator's run of a whole pass finds the last kind on the CPU, so it now comes before the first GPU run of a changed layer.
* `0 x NaN = NaN`: a stage with one tile instead of two multiplied leftovers of the shared memory by a weight of 0. The missing half is now filled
  with the values of the first tile.

## Round 5 — where the last 15% go: work after each tile, and cold code

**LLaDA's expert layer is one design now** (router, choice of experts, expert products and the sum over the choices; two launches). Blocks load the next expert's
weights while they still wait for results they need, and fetch work units from a counter. The expert part alone takes 101 µs per layer at batch 1,
against 98.5 µs for just reading the active experts from HBM.

| LLaDA 32K, ms per pass | dense | held | fused |
|---|---|---|---|
| batch 1: before -> now | 3.68 -> 3.54 | 3.35 -> 3.20 | 4.82 -> 4.50 |
| batch 4 | 7.34 -> 6.93 | 5.99 -> 5.59 | 9.61 -> 8.85 |
| batch 8 | 10.58 -> 10.55 | 7.87 -> 7.85 | 13.80 -> 13.07 |

**A wrong result that the CPU emulator could not see.** Since the attention runs in pairs of neighbouring SMs, half of its rows were wrong on the GPU. In a pair, the
address of a block's own shared memory carries the block's number in its upper bits, and these reached another field of the product descriptor. The GPU
parity suite found it; one mask fixes it. Timings of the attention are the same before and after (LLaDA dense 34.8 -> 34.5, 99.5 -> 99.4, 187.3 -> 187.3 µs), so the
numbers of round 4 stand. New rule: no timing of a changed kernel before its GPU parity cases have passed.

**What limits the products.** Builds that leave out one part at a time (SDAR, FFN up, batch 1 / 4 / 8, µs per layer):

| | batch 1 | batch 4 | batch 8 |
|---|---|---|---|
| everything | 69 | 77 | 92 |
| without the work after an output tile (rounding, SwiGLU, storing) | 67 | 68 | 80 |
| only the loads | 71 | 83 | 95 |
| only the multiplications | 22 | 38 | 61 |

* **Kept: all memory reads of that last step are issued at the start of the block.** Rotary values, norm weights and the residual were read row by
  row, each with its own wait of about 1 µs. SDAR batch 8: FFN up 92.3 -> 85.7, down 56.6 -> 52.3, output 25.3 -> 21.1, q/k/v 33.2 -> 31.2 µs. (SwiGLU also uses the fast
  reciprocal and exponential, whose result is rounded to BF16 anyway.)
* **Reverted: separate buffers for weights and inputs.** Slower at every size (FFN up, batch 8: 99.5 -> 107 to 237 µs). Inputs come from the L2 cache, but need 1.2 µs under
  load, so they need as many buffers as the weights.
* **Reverted (again): prefetching weights into L2 from idle threads,** 8 to 32 steps ahead: 91 -> 99 to 130 µs with loads alone.
* **Reverted: weight tiles stored contiguously** (8 KB pieces in place of 64 rows of a wide matrix): within 1 to 2%. The access pattern is not the problem.
* **Reverted: every pair of SMs starting at another part of K:** 0 to 35% slower.

**Cold code.** Two micro-benchmarks explain why phases that run once per launch take two to three times longer inside a pass than alone. When a kernel starts,
the hardware loads the first 64 KB of its machine code. Code beyond that is fetched when it is reached: 16 KB cost about 2 µs from L2 and 6 to 7 µs from HBM. (The
SM's instruction cache holds about 128 KB, and weights streaming through the 50 MB L2 cache push code out of it.) The kernels at this point are 90 KB (q/k/v), 75 to 110 KB (experts),
145 to 160 KB (attention) and 227 KB (tile selection), and their merge, ranking and packing steps lie behind the first 64 KB.

* A cache hint (`evict_first`) on all streamed weights and keys keeps code in L2. It makes passes at batch 1 3 to 6% faster, does nothing at batch 4 and costs 1% at
  batch 8. Decision after the kernels have become smaller.

## Round 6 — kernels below 64 KB

**Smaller machine code makes whole passes 1 to 7% faster, although no kernel does less work.** Steps that run once per launch became loops, and rare branches became one path.

| Kernel (KB of machine code) | before | now |
|---|---|---|
| attention: every tile / token masks / tile lists | 141 / 109 / 156 | 45 / 48 / 55 |
| q/k/v products with 64 rows per warpgroup | 86 to 89 | 33 to 34 |
| expert layer, batch 1 / 2 to 16 blocks / more | 73 / 101 / 105 | 50 / 62 / 67 |
| tile selection | 222 | 74 (its main path ends at 66) |

| ms per pass, 32K, first version of this round | dense | held | refresh | fused |
|---|---|---|---|---|
| SDAR batch 1 | 7.44 -> 7.38 | 6.26 -> 6.25 | 8.76 -> 8.43 | 8.14 -> 7.93 |
| SDAR batch 4 | 13.07 -> 12.70 | 8.21 -> 7.75 | 12.14 -> 11.36 | 15.85 -> 15.70 |
| SDAR batch 8 | 20.76 -> 20.40 | 10.91 -> 10.28 | 16.89 -> 16.16 | 27.48 -> 27.58 |
| LLaDA batch 1 | 3.55 -> 3.50 | 3.22 -> 3.15 | 4.22 -> 4.05 | 4.47 -> 4.31 |
| LLaDA batch 4 | 6.96 -> 6.70 | 5.59 -> 5.36 | 7.15 -> 6.73 | 8.83 -> 8.55 |
| LLaDA batch 8 | 10.60 -> 10.19 | 7.89 -> 7.47 | 9.96 -> 9.39 | 13.09 -> 12.86 |

A component timed alone does not show this gain (its code stays warm), and some even look slower alone. Only whole passes count here.

* **Partial results of the attention are 16-bit floats now, and pieces of one query group lie next to each other,** so a merging block fetches them with one copy per query
  group. (The final result is rounded to BF16, which keeps fewer bits.)
* **The tile selection was rewritten around shared memory:** log masses arrive by asynchronous copies while the previous step still computes, and the exact scan of the
  always-kept tiles shares the loop of the FP8 scan.
* **Bits that the compiler changes silently.** The assembler replaced `1 / 2^x` by `2^-x`, which differs in the last bit of the priorities. The kept tiles were the same, but the
  suite counted the changed priorities. The reciprocal now comes from the division instruction of the frozen chain, and the suite demands 0 mismatches there, too.
* **Reverted: pointers that may refer to shared or global memory.** They look elegant, but every access then goes through the generic path: sorting 32 tiles took 4.4 instead of 1 µs.
* **No effect: one fixed split between L1 cache and shared memory for all kernels** (to avoid reconfiguring the SMs between launches).
* **No effect: `goto`, branch hints and opaque loop flags to move rare code behind the main path.** The compiler orders code as it likes; only less code helps.
* Lease 009 was lost to a comparison with an older build: its kernels read the new work tables, whose partial-result field has another meaning, and wrote out of range. Libraries now carry
  a format number that the loader checks.

**Second version of this round** (16-bit partial results, new ranking, one loop for both scans), ms per pass, 32K, against the table above:

| | dense | held | refresh | fused |
|---|---|---|---|---|
| SDAR batch 1 / 4 / 8 | 7.28 / 12.61 / 20.31 | 6.16 / 7.67 / 10.24 | 8.31 / 11.45 / 16.35 | 7.82 / 15.59 / 27.50 |
| LLaDA batch 1 / 4 / 8 | 3.45 / 6.64 / 10.13 | 3.13 / 5.29 / 7.42 | 3.99 / 6.69 / 9.40 | 4.27 / 8.47 / 12.80 |

* **Kept: 16-bit partial results,** 0.4 to 1.6% on every pass.
* **Fixed: a branch inside the exponential sums** cost 5 to 9% of the scan. Both rows are now computed side by side, with one branch at the end.
* The new ranking wins at batch 1 and loses 3 to 6 µs per refresh layer at batch 4 and 8. Sorting the first lists takes 4 to 5 µs where 2 were expected.

## Round 7 — DiffusionGemma: the second half of every layer

**A denoising step is 1.8 to 2.0 ms faster (dense and sparse alike) when everything behind the attention's output product runs in two launches instead of about 24.** With vLLM's layers in FULL
graphs the sparse path was already bit-exact and free of the PIECEWISE tax; the rest of the step was now the larger part.

| GPU span of a held step, 45K prompt | ms |
|---|---|
| vLLM's layers | 14.68 |
| native second half, first version | 12.92 |
| + faster router launch | 12.73 |

* `g5_dg_route`: residual sum, the norms before the dense MLP, the router and the experts, the router's product and the choice of the eight experts. `g5_dg_experts`: dense MLP and experts
  side by side, the norms behind them, the layer's scale and the norm in front of the next attention. The kernels of LLaDA's expert layer were generalised for this (`experts.cuh`).
* **Accuracy.** The router chooses the same experts as a reference in 32-bit floats, and the layer's output is closer to that reference than vLLM's (relative error 0.0021 against 0.0030). Last bits
  differ from vLLM's layers, so all arms use the same set of layers, and results of the two sets are never mixed. Over 30 layers this model amplifies any rounding: both sets are equally far from a
  run with a 32-bit second half (relative distance 0.20 to 0.27 against 0.19 to 0.25).
* **Kept: a copy between the shared memories of neighbouring blocks** in place of single remote stores. The router launch alone: 17.4 -> 12.4 µs. Sending 128 experts x 32 rows took 4.5 µs with
  stores whose lanes went to different places, and choosing eight of 128 took 3 µs because of the comparisons for equal values, which are now a rare second pass.
* **Reverted: the `evict_first` hint on expert weights.** Slower (held step 12.92 -> 13.39 ms): a large expert is shared by several blocks, which then read it from HBM again.
* **No effect: smaller code of the router launch** (51 -> 22 KB) by itself.
* **Reverted: running the denoising steps of a canvas in a loop without vLLM's scheduler.** Same outputs, same number of steps, no graph captures, but only 0 to 2% faster: the scheduler already works
  ahead of the GPU. An early version seemed 5% faster per step because it also ran the canvas that vLLM starts and discards after the end of a request.

## Round 8 — DiffusionGemma: attention of the 25 LOCAL layers

**Another 0.7 ms per step, for dense and sparse alike:** one launch of 19 µs replaces FlashAttention-4's two launches of 50 µs together.

| Whole step in ms, exploratory | dense | all-kept | held | refresh |
|---|---|---|---|---|
| 16K, vLLM's layers | 17.08 | 17.05 | 15.07 | 15.94 |
| 16K, native second half | 14.55 | 14.60 | 12.44 | 13.34 |
| 16K, + native LOCAL attention | 13.85 | 13.92 | 11.78 | 12.70 |
| 45K, vLLM's layers | 21.21 | 20.96 | 15.31 | 16.85 |
| 45K, native second half | 18.58 | 18.63 | 12.99 | 14.41 |
| 45K, + native LOCAL attention | 17.86 | 17.77 | 12.23 | 13.71 |

* Within a set of layers, all-kept and dense give the same bits, and so do held and refresh.
* **Accuracy against 32-bit floats:** relative error 0.00170 (FA4: 0.00173), cosine 0.9999985.
* **Rejected on the way: clusters of four blocks.** This H100 cannot hold 32 such clusters at once because its GPCs differ in size. Two of them ran in a second wave, and the launch took 31 µs. Clusters
  of two always fit; partial results are now combined through device memory.
* **Reverted: handing out units of the dense MLP and of the experts in turns** (route + experts 8.59 -> 8.74 ms per step), also with equal weight tiles next to each other (8.57 -> 8.58, no effect).
* The expert launch follows 125 µs + 3.1 µs per active expert, which is 3.8 TB/s of weights and therefore includes hits in the L2 cache. Its remaining cost is mostly the memory's.

**Second part of this round: queries, keys and values.** Between vLLM's q/k/v product and the attention lay five small launches (three norms, rotary embedding, cache write), 22 µs with their gaps.
One launch (`g5_dg_heads`) now does all of it in 5.5 µs and lets the attention start early.

| Whole step in ms, exploratory | dense | all-kept | held | refresh |
|---|---|---|---|---|
| 16K, before / after | 13.89 / 13.14 | 13.89 / 13.12 | 11.81 / 11.07 | 12.73 / 11.98 |
| 45K, before / after | 17.86 / 17.14 | 17.82 / 17.13 | 12.22 / 11.55 | 13.57 / 12.98 |

* It rounds once instead of after every operation: relative error of queries and keys 0.0017 against 0.0023.
* **No gain: own products in place of cuBLAS for 256 rows** (q/k/v 24.9 against 23.8 µs, output 19.0 against 15.0 µs). Both cuBLAS kernels stay.
* What is left of a held step at 45K (11.35 ms on the GPU): 8.6 ms are the two launches with the experts, whose weights alone need about 6.7 ms at 3 TB/s.

## Round 9 — official kernels again, and the L2 cache at batch 1

**Official kernels, measured early to see what is left to do** (27 geometries per model, 2 rounds, exploratory). With tile maps whose overlap between the four heads of a KV head is that of real decodes, our
kernel beat MAGE's Triton kernels and SparseD's FlexAttention in 53 of 54 cases. The exception was LLaDA 8x32K at 95% skip: 45.1 against 43.3 µs.
* That harness put a single launch into each captured graph, so our launches could not overlap as they do in a pass. With eight calls in a row the same case is 39.2 against 40.8 µs. The final
  table lists both ways for every kernel.
* With four *independent* random maps per KV head MAGE stays ahead at high skip and many requests. Our kernel must read the union of the four maps: at 8x32K and 90% skip 365 MB, i.e. at least 122 µs
  at 3 TB/s, against MAGE's 124 µs in total. This is a limit of the memory, not of the kernel.
* Harness bug found this way: PyTorch compiles at most 8 versions of a function and then silently runs it eagerly. The limit is now 256.

**Kept: `evict_first` for passes of a single request.** Weights, keys and values of such a pass are read once, and with this hint they do not push the code of the kernels out of the L2 cache.

| 1 x 32K, ms | dense | held | refresh | fused | commit |
|---|---|---|---|---|---|
| LLaDA before / after | 3.446 / 3.354 | 3.125 / 3.049 | 3.990 / 3.902 | 4.267 / 4.273 | 3.056 / 2.944 |
| SDAR before / after | 7.276 / 7.189 | 6.162 / 6.081 | 8.296 / 8.152 | 7.848 / 7.852 | 6.734 / 6.611 |

* With 4 requests the hint does nothing, with 8 it costs 1 to 2% (blocks share weights then), so only launches for one request use it.
* **Looked at, not changed: the fixed cost of the held attention.** At 8x32K and 95% skip, 22 of 39 µs are memory reads; the rest is spread over the first loads, unequal shares of the blocks and the merge
  of partial results (7 µs). No single phase offers more than 1% of a pass.

## Round 10 — the final runs find an error in the engine

**The batched engine kept one tile too many in every second block. All kernels were right; the table the engine gave them was not.** The method always keeps exactly one tile, the one with the current
block (`start // 64`, asserted by every audited runner). The engine used `(start - 32) // 64`, which keeps two tiles whenever a block opens a new tile.

* **How it was found.** The tokens of the engine and of the audited runner agreed less for Stable-dLLM than for dense. Different rounding was a tempting explanation, so it got a control: the same engine with one
  request at a time, i.e. the same decisions on matrices of another shape. Share of the first 256 tokens before the first difference, 12 SDAR probe items:

| | engine against audited runner | engine against itself, other batch shape |
|---|---|---|
| dense | 0.68 | 0.50 |
| Stable-dLLM 95%, wrong rule | 0.25 | 0.54 |
| Stable-dLLM 95%, corrected | 0.35 | 0.30 |

* **Why the parity suite missed it:** both sides of the comparison took the number of tiles from the same helper. A test now compares the helper with the audited rule for every block start.
* **What it affects:** outputs of the engine for Stable-dLLM. Not affected: all kernel, pass and decode timings (their contexts end in a half-filled tile, where both rules agree, or set the tile
  count themselves), the published methods, and DiffusionGemma. The wrong run is kept as `runs/engine_*_wrong_tile_rule.json`.
* **`fix@95` commits a block in a pass of its own again,** as the frozen version does. Its first selection would otherwise read FP8 keys that the same pass is still writing.
* **LLaDA prompts of more than 1,024 tokens stopped the engine:** its prefill used 64 blocks per pass, the expert launches allow 32. The limit is now checked when the buffers are made.
* **Stage 2 hours are now steps x measured time per step.** The first version fitted the time of a pass and left out unusually slow passes, which were the selections of RISA and Sparse-dLLM.
* **New parity cases with very short prompts** for all six published methods: the same tokens as the frozen versions (0 differences), cosine above 0.999998 for FlashBlock and RISA over several blocks.

## Round 11 — is LLaDA's engine right?

**Yes. Its tokens differ from the audited runner's because the model amplifies rounding, not because a rule differs.** The question came up because on short MATH prompts the audited runner left the engine's
tokens earlier than the engine left its own (other batch shape): 3 of 5 items at the first block in which a tile is dropped.

* **Rules:** budgets, caps and kept tiles equal the frozen ones for every block start up to 4,096 tokens and every skip rate. New parity cases cover contexts of two and three tiles.
* **Whole passes:** a dense LLaDA pass on the old and the native path can differ by a logit cosine of 0.9985, once 0.88 (160 tokens, one token responsible). The old path has no rounding control here: it gives the same bits at every
  batch size. The yardstick is therefore the same pass in FP32. In that 160-token case both paths are equally far from it (cosine 0.965 old, 0.966 native), and so is the FP32 pass itself after 0.2% noise on
  its input (0.966).
* **At 95% skip,** median distance to FP32 over 18 states: native 0.0082, old 0.0107, FP32 with input noise 0.0094.
* **Cause:** LLaDA takes 8 of 256 experts per token, often by near-ties; a flipped expert changes the token's whole vector. A logit cosine of 0.99999 between two BF16 implementations is not reachable for this model.

**Other findings of the final runs**

* **The selection kernel refused SDAR 4x64K and LLaDA 4x128K.** Its size check counted the capacity, which includes the tile of the block being written; the tables hold only optional tiles. The check now allows
  the one tile more. Two parity cases fill the tables to the last entry. No kernel code changed.
* **The sparse whole pass had only been compared with my own dense pass.** It is now compared with the frozen selection and consumer. On SDAR it differs from them about as much as they differ from themselves at another batch size.
* **Earlier gates: the live runs of Gate 2J, and of 2K which reused the code, kept twice the budget at batch 4 and 8** (`gate2j_live.py:198` passes the total of all requests where the selector expects the total of one). Measured with the
  same selector: 9.4% of the optional tiles instead of 4.7%. Those live runs were therefore at about 90.6% skip, not 95%. Their composed times and all single-request runs are not affected.
* **Fused attention alone is not faster than the FlashAttention-4 path at batch 4 and 8** (0.93 to 0.98 times its speed; 1.05 to 1.36 times in the other cells). Round 4 had measured 410 µs for SDAR 8x32K, the final run 452 µs. Rerun of old
  commits: 412 µs (round 4's code), 427 µs (kernels below 64 KB), 435 µs (today), all timed with few other graphs in memory. So 15 µs come from the restructured loop, the rest varies with what else the process holds.
  Left as it is: 15 µs per layer are 2% of a fused pass, which runs once per block, i.e. about 0.3% of a decode. The whole fused pass is still 1.09 to 2.2 times as fast as before.

## Round 12 — three faults that only whole runs could show

**DiffusionGemma's native layers did not repeat: the same dense request, run twice, gave two different outputs.** The final run showed it in all 11 inputs (native dense against native all-kept) and in all 27 repeated
requests, while vLLM's own layers repeated exactly. All native DiffusionGemma results from before this fix were discarded and measured again.

* **Cause.** The LOCAL attention loads the four 16-token pages of a tile as one piece when they follow each other in memory, upwards or downwards. For a downward tile it then added the values in reverse page order. That
  is the same sum on paper but not in its last bit. vLLM places every request on other pages, so the output depended on the place, and this model amplifies any rounding.
* **Proof.** The same tokens on other pages changed 20 to 113 output values of up to 1,048,576 with the old kernel, and none with the new one. The error against exact attention is the same (0.00170).
* **Fix.** Values are added page by page in the order of the sequence, and the weights are summed so that both directions give the same bits. No extra loads and no extra launches.
* **Why no test saw it.** The kernel cases compared one placement with a reference, and the step replays ran twice on the same pages. The five LOCAL cases now also move the tokens to three other placements and ask for
  identical bits.

**Decodes of several requests did not hold the clock.** With 4 or 8 SDAR requests a continuous decode draws 700 W, and the clock fell as low as 1170 MHz, most of all for dense. The speedup of the sparse method then looks
too large (4x32K: 1.28x continuous, 1.25x at the lock).

* **Changed.** Every decode is run twice: with a rest of 0.1 s after every 15 ms of passes, which keeps the clock, and continuously. The reported time is the device time of the first plus the host time of the second
  (after a rest the host needs longer to wake up, which is not part of a real decode). The continuous numbers are listed next to it.
* **DiffusionGemma's requests run inside vLLM and cannot be paced.** They record clock and power instead, and the step replays, which do hold the clock, carry the comparison.
* **Also fixed:** the live run kept the caches of the previous geometry alive and ran out of memory at 8x32K. The live cell 4x64K of SDAR was dropped: the exposed prompts are 32K long.

**`FULL` and `PIECEWISE` gave different outputs for 18 of 66 groups, also for vLLM's own dense path.** In each build the new path matched that build's reference, so the split was between the builds.

* **Trace.** Inputs, hidden states and logits of every forward pass were recorded in both builds for three dense requests. All forward passes are bit-identical up to the split. The first difference is in the *input* of the
  next step: one or two of 256 rows of the self-conditioning embedding, which the sampler computes.
* **A first explanation was wrong.** Only the `PIECEWISE` harness installs the frozen runner's sampler observer, which makes `torch.compile` build the sampling step again, so that looked like the cause. It is not: with vLLM's
  own sampling step in both builds the same groups differ, and within `PIECEWISE` both sampling steps give the same 44 of 44 outputs. Round 14 has what was found instead.

## Round 13 — the last runs, and what was wrong with the checks themselves

* **The FP32 comparison ran its dense pass on empty work tables** (1 - cosine of about 1.0 in every state). The harness passed a tile budget for the dense pass, too, and with a budget only the tables of the sparse
  path are filled. The parity runs, the timings and the engine set up dense passes without one. Fixed and run again: over 38 states the median distance is 0.0017 (new path) against 0.0018 (old path) for dense and
  0.0067 against 0.0083 at 95% skip. The worst dense state is 0.018 for the new path and 0.006 for the old one.
* **SDAR's sparse pass at 4x16K looked worse than its control** (0.983 against 0.9996), but the control covered only the first of four requests. It now covers all of them: 0.9846 for the frozen path at another batch
  size, 0.9829 for the new path, with the same two requests (0.955 and 0.98) pulling both down.
* **The GPU tests failed twice for reasons outside the kernels.** First they ran outside the reservation ("device busy", 93 of 93). Then 19 selection cases failed because the test file did not switch on the frozen numerics of the old
  selection, which is the reference; the parity runner does. The tests now use the same settings.
* **The selection costs failed at first** because FlashInfer compiled its top-k kernel with the system's old compiler. The kernel is now built beforehand with CUDA 13.1, outside the timed run.
* **An old time limit** (7.5 h, from Gate 2K) stopped the DiffusionGemma parts. The limit of this gate is now passed on to the earlier harness code.
* **Report corrections before publication:** DiffusionGemma's L* comes from replayed steps, because time per step of whole requests depends on the number of steps; host time uses continuous runs only; the Stage 2 projection takes
  the ratio of the two methods from replayed steps.
* **Official kernels, final:** 54 of 54 cells with real tile overlap, 27 of 54 with four independent random maps (all losses to MAGE). Both are in the table.
* **Live batches gain less than composed decodes** (SDAR 8x32K: 1.22x against 1.59x per step). The composed numbers assume a full batch whose requests refresh in the same pass. Live, 58% of the passes contain a request that
  selects tiles, and only 4.9 of 8 requests are active on average (5.0 for dense). At batch 1 both numbers agree. Nothing was changed: refreshing together would change when tiles are selected.

## Round 14 — two builds with the same outputs, and a kernel that sometimes chose another expert

**`FULL` and `PIECEWISE` now give the same outputs in every request** (44 of 44 with vLLM's sampler: dense, all-kept, `a2:carry:r4` and `fix@95` at nine lengths). Before, 23 of 44 did, and vLLM's own dense path agreed in only 8 of 11.

* **Trace.** In five of five requests the first difference is the self-conditioning input that the sampling step computes from bit-identical logits. All forward passes up to there are identical, so neither our kernels nor the
  sparse state are involved.
* **Ruled out by tests:** where the tensors lie in memory (moved copies: 0 changes), and the product with the embedding table (same bits in every repeat, with atomic additions on or off).
* **Cause.** Both builds run the same generated code, but PyTorch picks the block size of small kernels by timing when it compiles them. The kernel that adds up each row's softmax got 1 row per block in `FULL` and 32 in
  `PIECEWISE`. That changes the order of the sums and, in rare rows, their last bit. This model amplifies it into other tokens.
* **Proof.** With the block sizes of `FULL`, `PIECEWISE` gave the outputs of `FULL` in 5 of 5 requests, and with its own in 0 of 5.
* **Fix.** `fix_softmax_blocks` compiles these four kernels with one fixed block size, for every arm and both builds. The values are those `FULL` had, so its outputs did not change. The `PIECEWISE` times ("before") were measured
  with the old block sizes of these kernels, which take microseconds.

**The repeat of the `FULL` run then showed one output in 88 that was not the old one,** and the repeats of the final run had not included that request (native layers, `fix@95`, 128K).

* **Trace.** The same requests ran again and again with a checksum after every step: 1 of 192 differed. For the affected request alone it was 21 of 43. Replaying the one step on unchanged inputs gave two results, so it was
  timing, not the place of the pages (2,793 random page layouts of the LOCAL attention kernel: 0 changed values). The difference began behind the attention of layer 5, in one of 256 rows.
* **Cause: an error in our router launch.** Every expert writes itself to the place given by the number of better experts. Two experts with equal scores write to the same place. The kernel looked for places left empty and
  then sorted again with a fixed order. But if the tie is for the eighth and last place, no place stays empty, and the last writer won.
* **Proof.** With the recorded inputs and the model's weights, experts 7 and 73 have exactly the same score. In 3,000 launches the old kernel took expert 7 in 1,215 and expert 73 in 1,785, and these two results are the two
  observed ones, bit for bit. The new kernel took expert 7, the lower one, in all 3,000.
* **Fix.** Each expert checks whether it still holds its place. No extra pass unless there is a tie. LLaDA's router counts ties in its first pass and never had the error.
* **Why no test saw it.** Random weights give no exact ties. A new case (`dg_ffn_ties`) gives 32 experts the scores of others and launches 200 times; the old kernel took a wrong expert in all 200.
* **Verified.** The affected request gave the same output in 27 of 27 runs (before: 22 and 21 of 43 for two outputs).
* **Consequence.** The kernel cases, the GPU tests and all of `FULL`'s parity, step and live runs of DiffusionGemma were run again with the corrected kernel. Step times changed by at most 0.4% (median 0.05%), so its component
  times were not measured again. The other kernels did not change, and neither did their results.

**Two of my own guesses were wrong on the way:** atomic additions in the product as the cause of either difference, and the page layout as the cause of the second.

**The check at 16 h** came in the middle of this. The work went on because the kernel had a known error, not to look for more speed (`protocol/amendment_convergence_check.json`).
