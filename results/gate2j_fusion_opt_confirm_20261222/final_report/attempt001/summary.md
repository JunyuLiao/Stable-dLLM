# Gate 2J (D-094): faster fused kernels, and an unseen test of the block transition on longer outputs

## Takeaway

**The block transition is accuracy-neutral against `fix@95`, and its extra speed is small.** On five unseen panels at 95%
sparsity (588 questions) the locked method differs from `fix@95` by +0.07 points, 95% CI [-0.39, +0.60]. At equal step
counts it is 2-7% faster than `fix@95` on SDAR and 3-9% faster on LLaDA. Fusing Commit with Step 0 makes that pair of
passes 1.5-1.8x faster, but it happens only once per block.

**Kernel tuning gave little more.** The fused attention was already near the hardware limit. Tuning cut total decode time by
1.3-1.9% on SDAR, 0.4-1.0% on LLaDA and about 0.1% on DiffusionGemma's GLOBAL attention.

**Keeping 5% of tiles is not safe for code on SDAR.** Both sparse arms lose about 11 points to dense on LongBench v1 code
(-10.98 [-18.94, -3.46]). The loss comes from the sparsity level, not from the transition. Summarization matches dense.

## What was compared

| Name | Meaning |
|---|---|
| `dense_std` / `dense_std_opt` | Dense attention, native sampler / the same with this gate's general kernel speedups |
| `dense_fused` | Dense attention with the fused transition |
| `allkept_fa4` | Our sparse consumer with every tile kept (kernel-path control) |
| `fix@95` | Keep 5% of tiles, rediscover them every 4 steps (cross-step reuse inherited from Yuhan's work) |
| **Locked** | `fix@95` plus the transition: `a4b:c2:r4` (SDAR, LLaDA) or `a2:carry:r4` (DiffusionGemma) |

With 32-token blocks (SDAR, LLaDA), the commit pass of block c and Step 0 of block c+1 run as one fused pass. With 256-token
blocks (DiffusionGemma), Step 0 reuses the previous block's tile map. Both start at block 2, and tiles are selected at Step 1.

## 1. Kernel work (Stage 1)

Milliseconds per pass at a verified 1755 MHz, batch 8, 32K context:

| Pass | SDAR before | SDAR after | LLaDA before | LLaDA after |
|---|---|---|---|---|
| Fused Commit + Step 0, with FP8 key copy | 31.27 | 30.23 | 18.43 | 18.13 |
| Separate Commit + Step 0 (dense) | 48.17 | 46.17 | 30.44 | 29.59 |
| Dense step | 24.35 | 23.61 | 15.35 | 15.31 |
| Held sparse step | 14.39 | 14.21 | 12.38 | 12.34 |

What each change saved on SDAR at batch 8 (fused pass, cumulative): native FA4 attention 0.36 ms, skipping unused last-layer
work 0.56 ms, one-launch K/V/FP8 store 0.57 ms plus the separate 0.35 ms FP8 pass. Each general speedup was also given to dense.

- **Native FA4 attention helps only on SDAR at batch 8.** At batch 1, and on LLaDA, the Gate 2H split kernel is up to 5x
  faster, so the kernel is chosen per geometry.
- **Merging query heads per KV head did not help** (-0.07 ms on SDAR at batch 8).
- **DiffusionGemma page-list append** saves 0.006-0.014 ms per step. It was not adopted.
- **Refresh period stays at 4 steps.** Periods 6 and 8 failed the pre-registered rule: SDAR lost 1.55 and 2.47 points on the
  development cohorts, against a limit of 0.3.

**Exactness.** Attention matches an FP32 reference (cosine >= 0.999997, max error 0.015). FP8 keys, K, V and tile maps match
the old path with 0 mismatches.

**One frozen parity bar was missed.** The full BF16 step was supposed to match separate passes to cosine 0.99999. It reaches
0.983-0.999 on SDAR and on LLaDA at batch 4. The cause is BF16 rounding, which depends on matrix size: the unfused decoder
shows exactly the same deviation when its batch is doubled. The native fused attention is bit-identical to two separate calls,
and SDAR in FP32 meets the bar. This is a deviation from the protocol (`protocol/gate2j_amendment001.json`) and needs review.

## 2. Accuracy on unseen questions (Stage 2)

Differences are in points, with paired 95% intervals.

| Panel | n | Dense | `fix@95` | Locked | Locked - `fix@95` | Locked - dense |
|---|---|---|---|---|---|---|
| SDAR LongBench v1 | 150 | 37.01 | 32.37 | 32.26 | -0.12 [-0.77, +0.53] | **-4.75 [-8.21, -1.45]** |
| LLaDA LongBench v1 | 150 | 22.23 | 26.88 | 26.29 | -0.59 [-2.15, +0.41] | +4.06 [+1.46, +7.05] |
| DiffusionGemma LongBench v1 | 80 | 39.45 | 39.25 | 39.32 | +0.08 [-0.22, +0.43] | -0.13 [-3.07, +3.04] |
| LLaDA LongBench-v2, 108 unseen | 108 | 25.00 | 26.85 | 26.85 | 0.00 (same result on every question) | +1.85 [0.00, +4.63] |
| LLaDA LongBench-v2, stratified | 100 | 34.00 | 35.00 | 36.00 | +1.00 [0.00, +3.00] | +2.00 [-2.00, +6.00] |

HumanEval, 164 problems, with less sparsity:

| Model and level | Dense | `fix` | Locked | Locked - `fix` | Locked - dense |
|---|---|---|---|---|---|
| SDAR @35 | 71.34 | 71.34 | 72.56 | +1.22 [-3.05, +5.49] | +1.22 [-4.27, +6.71] |
| SDAR @50 | 71.34 | 61.59 | 66.46 | +4.88 [0.00, +9.76] | -4.88 [-11.59, +1.83] |
| LLaDA @50 | 81.71 | 81.71 | 78.66 | -3.05 [-9.15, +3.05] | -3.05 [-7.93, +1.83] |
| DiffusionGemma @50 | 94.51 | 95.73 | 94.51 | -1.22 [-4.88, +2.44] | 0.00 [-4.27, +4.27] |

How to read these:

- **No detectable difference is not proof of equivalence.** HumanEval intervals are wide enough to hide a loss of several points.
- **Do not quote a pooled score against dense.** It is +0.61 [-0.82, +2.12] only because SDAR's loss and LLaDA's gain cancel.
- **LLaDA's code gain (+9.31) is not better code.** The official metric grades one line, and dense LLaDA gives a gradable line
  in only 12.5% of `repobench-p` answers, against about half for the sparse arms. When a line is graded, scores are close
  (35.4 dense, 32.6 locked). This check was made after seeing the scores.
- **SDAR's code loss is at least partly real.** On `lcc`, 4 of 25 sparse answers are blank and no dense answer is.
- **The 108-question LongBench-v2 panel is near chance** (four choices), so it says little about quality.
- **DiffusionGemma tests the carry on only 30 of 80 LongBench v1 questions.** In the other 50 the second block is a single
  closing step, where the carried map cannot change the answer.

The transition ran exactly as designed on all 1,589 sparse records (`analysis/transition_receipt.json`).

## 3. Decode time (Stage 3)

Composed from measured pass times and each question's recorded steps. **The like-for-like columns give both arms the same step
counts.** The "own steps" column also includes changes in output length and step count, so it is not a pure speed measure.

LongBench v1 summarization:

| Setting | Locked vs best dense, like for like | Locked vs `fix@95`, like for like | Locked vs `dense_std`, own steps |
|---|---|---|---|
| SDAR 1x32K | 1.15x | 1.07x | 1.23x |
| SDAR 4x32K | 1.36x | 1.05x | 1.46x |
| SDAR 8x32K | 1.46x | 1.04x | 1.59x |
| SDAR 4x64K | 1.55x | 1.05x | 1.65x |
| LLaDA 4x32K | 1.15x | 1.03x | 1.23x |
| LLaDA 8x32K | 1.21x | 1.03x | 1.29x |
| LLaDA 8x64K | 1.34x | 1.03x | 1.43x |
| LLaDA 4x128K | 1.36x | 1.03x | 1.46x |

- With own steps, the interval for locked against `fix@95` includes 1.0 in every row above.
- `allkept_fa4` is slower than dense everywhere (0.58x at SDAR 8x32K), so the gain comes from skipping tiles.
- On LongBench v1 code the own-steps figures reach 1.7x (SDAR) and 2.1x (LLaDA) at 8x32K. Blank and shorter answers inflate them;
  like for like they are 1.46x and 1.20x.
- Longer outputs help a little: on SDAR 8x32K the gain over `fix@95` grows from 1.04x at 2 blocks to 1.08x at 32 blocks.
- DiffusionGemma's composed figures (3-7x over dense) cover its 5 GLOBAL attention layers only, **not** the whole model.

**Live decoding on real prompts** (16K context, 8 blocks):

| Setting | Live / composed time | Locked vs `dense_std`: total | Per step | Locked vs `fix@95`: total |
|---|---|---|---|---|
| SDAR batch 1 (8 prompts) | 1.01 | 1.16x | 1.10x | 1.05x |
| SDAR batch 8 (2 batches, paced) | 1.02-1.03 | 1.07x | 1.21x | 1.16x |
| LLaDA batch 1 (8 prompts) | 1.17-1.18 | 1.11x | 1.06x | 1.00x |
| LLaDA batch 8 (2 batches, paced) | 1.14-1.15 | 1.04x | 1.11x | 0.90x |

- SDAR live time matches the composed time closely. LLaDA runs 14-18% slower than composed. The offset is similar for every arm,
  so speedup ratios agree within about 1.3%. Its cause was not isolated.
- Batch-8 totals rest on two batches and mostly reflect how many steps each run took.
- In "paced" runs, idle gaps left out of the timing keep dense at the clock lock. Without them dense dipped to 1305 MHz.

**DiffusionGemma, live, GW-90K parents** (30 of 38 questions, all three arms): 35.5 s per request, against 35.7 s for `fix@95`
(1.007x [0.994, 1.019]) and 52.5 s for dense (1.48x [1.37, 1.59]).

- Only **1.15x** of the decode gain over dense is cheaper steps. The rest is 1.34x fewer steps.
- Every answer from every arm hit the 32,768-token limit and scored 0. This panel measures speed only and says nothing about quality.

**Correction to Gate 2S-1 (SDAR 8x32K).** With the clock held at 1755 MHz, `fix@95` is 1.46x faster per step than dense, not
1.54x. The earlier dense time was inflated by clock dips. In time per block `fix@95` still ranks 7th of 27 settings; the six ahead
of it are SparseD, MAGE and FlashBlock settings, which this cost model charges no selection time.

## 4. Deviations and limits

- **The GPU sat idle for 52 minutes at the end** (18:46 to 19:38 UTC) because the worker was slow to act on the last job. The lease
  ran 9.98 h: past the 9.5 h soft cutoff, inside the 10.5 h hard limit. A queue-script bug cost about 25 more minutes earlier.
- **GW-90K stopped at 30 matched questions** at the 8.2 h limit. After 7 questions it ran timed passes only, because audit passes
  would have left no time for dense (`protocol/gate2j_amendment002.json`). Timed and audit outputs matched on all 14 pairs.
- **Loading GW-90K reads a shared manifest and answer file** that also list the sealed 45K parents questions. Those entries were
  discarded; none was run, scored or inspected. RULER 4K and AIME26 were not opened.
- **The first store check reported false FP8 mismatches** because it compared uninitialized memory. The corrected check has 0.
- The privacy scan has one listed exception: a protocol field named `reference` that describes an experiment.

## 5. Suggested wording for the paper

- Supported: "Fusing the commit pass with the next block's first step makes that pair 1.5-1.8x faster and adds 2-9% over fixed
  sparse reuse at equal step counts, with no detectable accuracy change."
- Not supported: accuracy parity with dense on SDAR code at 95% sparsity, a quality gain on LLaDA code, a measurable whole-model
  gain from the DiffusionGemma carry, or any GW-90K parents quality claim.

## Files

`stage1_kernel_opt_1755mhz.csv`, `stage2_multiblock_accuracy.csv`, `stage3_e2e_and_live_w_1755mhz.csv`,
`sota_sdar8x32k_power_headroom.csv`, `receipt.json`, `privacy_scan.json`, `gpu_release_verification.json`, `final_complete.json`.
