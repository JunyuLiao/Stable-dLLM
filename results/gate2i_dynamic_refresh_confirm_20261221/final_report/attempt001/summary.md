# Gate 2I (D-092): confirming the block-transition method, and rejecting drift-triggered refresh

## Takeaway

**The inter-block transition holds up on unseen data; drift-triggered refresh does not.** The locked method is the
inter-block transition plus the existing refresh every 4 steps (`r4`). On seven unseen panels its accuracy is not
detectably different from `fix@95` (+0.47 points, 95% CI [-1.69, +2.62]) or from dense (-0.53 [-2.83, +1.81]).

**The speed gain over `fix@95` is real but small.** It is 1-3% on SDAR (not statistically clear), 4-7% on LLaDA (clear
only at 128K), and 1.16-1.19x within DiffusionGemma's GLOBAL attention on RULER. On the one live wall-clock test,
DiffusionGemma GW-90K, the locked method was **not** faster than `fix@95` (33.6 s against 29.5 s per request).

**Drift-triggered refresh should not be a paper contribution in its current form.** It costs 3-5% more than `r4` on the
development cohorts. On unseen data the same threshold beats `r4` on LLaDA but trails it on SDAR and DiffusionGemma.

## What was compared

| Name | Meaning |
|---|---|
| `dense_std` | Dense attention, native sampler |
| `allkept_fa4` | Our sparse consumer with every tile kept (control for the kernel path) |
| `fix@95` | Keep 5% of tiles, rediscover them every 4 steps (cross-step reuse inherited from Yuhan's work) |
| **Locked method** | `fix@95` plus the inter-block transition: `a4b:c2:r4` (SDAR, LLaDA) or `a2:carry:r4` (DiffusionGemma) |
| Drift ablation | Same transition, but a KV head rescans when its masked-row queries drift past 1.35, at most every 2 steps |
| `dense_fused` | Dense attention with the same fused transition |

The transition differs by block size. With 32-token blocks (SDAR, LLaDA), the commit pass and the next block's Step 0 run
as one fused forward. With 256-token blocks (DiffusionGemma), Step 0 reuses the previous block's tile map. In both cases
discovery moves from the all-`[MASK]` Step 0 to Step 1, for blocks 2 and later. Block 1 is unchanged.

## 1. Stage 2: how the method was locked (10 exposed dev cohorts)

The rule was frozen before any Stage 2 run: lock drift only if it is not less accurate than `r4` and costs no more.

| Arm (transition plus ...) | All-10 mean | SDAR | LLaDA | DiffusionGemma | Projected cost vs `r4` |
|---|---|---|---|---|---|
| **`r4` (locked)** | 49.77 | 56.13 | 57.29 | 33.38 | 1.000 |
| drift 1.35, cooldown 2 (ablation) | 51.08 | 54.33 | 59.63 | 36.44 | 1.047 |
| drift 1.35 | 51.22 | 53.04 | 58.40 | 39.82 | 1.082 |
| drift 1.20 | 50.38 | 53.13 | 58.20 | 37.19 | 1.110 |
| drift 1.50 | 49.60 | 53.50 | 57.60 | 35.04 | 1.047 |
| no refresh | - | 51.42 | 56.87 | not run | - |
| *Reference:* `fix@95` | 49.30 | 56.42 | 56.82 | 32.15 | - |

- Drift passed the accuracy condition and failed the cost condition. Two other readings of the cost model still put it 3%
  above `r4`, and timings corrected for the power limit (Section 4) change the SDAR and LLaDA ratios by at most 0.004.
- **Why drift is not cheaper:** few heads fire, but a step in which any head fires is expensive. On SDAR 8x32K, 8% of
  heads firing already costs 48% of the extra time of a full refresh.
- **Does discovering at Step 1 stop LLaDA's wasted early triggers?** Mostly. At threshold 1.35, 14.0% of heads fired at the
  first check after a Step 0 discovery and 3.8% after a Step 1 discovery. DiffusionGemma fell from 60.6% to 46.5%. SDAR did
  not improve (5.9% to 9.8%, overlapping intervals). This compares block 1 with later blocks, so it is not a controlled
  test. `min_t=2` was not used in any arm.

## 2. Stage 3: accuracy on unseen panels

"Unseen" means held out from tuning this method. Earlier gates had already opened these panels for the baselines.
Differences are paired by item, with bootstrap 95% intervals.

| Panel | n | Dense | All kept | `fix@95` | **Locked** | Drift | Locked - `fix@95` | Locked - dense |
|---|---|---|---|---|---|---|---|---|
| SDAR LongBench-v2 <=32K | 116 | 43.97 | 44.83 | 43.97 | **44.83** | 43.10 | +0.86 [0.00, +2.59] | +0.86 [-2.59, +4.31] |
| SDAR RULER 32K | 130 | 67.22 | 67.03 | 64.67 | **65.18** | 62.38 | +0.51 [-1.82, +2.90] | -2.04 [-5.92, +1.92] |
| LLaDA RULER 32K | 130 | 89.15 | 88.10 | 89.86 | **89.97** | 90.51 | +0.12 [-0.31, +0.65] | +0.82 [-2.08, +3.95] |
| LLaDA RULER 128K | 65 | 86.67 | 88.20 | 85.18 | **84.20** | 87.74 | -0.97 [-4.51, +1.95] | -2.46 [-7.54, +2.00] |
| DiffusionGemma GW-90K BFS | 26 | 42.89 | 42.89 | 31.11 | **54.37** | 30.04 | +23.26 [+4.05, +42.89] | +11.48 [-8.99, +31.52] |
| DiffusionGemma RULER 32K | 130 | 89.83 | 89.83 | 91.54 | **91.54** | 91.15 | 0.00 (identical outputs) | +1.71 [-0.73, +4.58] |
| DiffusionGemma RULER 128K | 65 | 88.00 | 88.00 | 85.41 | **85.41** | 84.64 | 0.00 (identical outputs) | -2.59 [-7.10, +1.23] |
| DiffusionGemma LongBench-v2, dev items removed | 36 | 50.00 | 50.00 | 47.22 | **50.00** | 41.67 | +2.78 [-11.11, +16.67] | 0.00 [-13.89, +13.89] |
| *Partial:* LLaDA LongBench-v2 | 49 of 108 | 28.57 | 26.53 | 32.65 | **32.65** | 32.65 | 0.00 | +4.08 [0.00, +10.20] |

Pooled differences, each complete panel weighted equally. This pooling was added after the protocol was frozen, so it is
descriptive.

| Contrast | All 8 panels (698 items) | Without GW-90K (7 panels, 672 items) |
|---|---|---|
| Locked - `fix@95` | +3.32 [+0.33, +6.43] | +0.47 [-1.69, +2.62] |
| Locked - dense | +0.97 [-2.22, +4.20] | -0.53 [-2.83, +1.81] |
| Locked - drift | +4.28 [+0.97, +7.62] | +1.42 [-0.78, +3.62] |
| Drift - dense | -3.31 [-6.41, -0.24] | -1.95 [-4.42, +0.48] |

- **Do not headline the GW-90K gain.** It is 26 questions, and on the 15 development graph questions the same arm scored
  slightly below `fix@95` (20.00 against 20.76).
- **The two DiffusionGemma RULER panels do not test accuracy.** Every answer ends in a second block with a single call, so
  all 195 outputs equal `fix@95`. They only show that reusing the map there is free.
- **Drift is model-dependent.** Against `r4` it gains 2.04 points on the LLaDA panels [+0.42, +4.04] and loses 2.26 on the
  SDAR panels [-4.71, +0.12].
- No detectable difference is not proof of equivalence. These intervals still allow a loss of 2-3 points against dense.
- Denoising tiles skipped by the locked method: 89-91% SDAR, 85-86% LLaDA RULER, 95% of DiffusionGemma GLOBAL tiles.

## 3. Stage 4: decode time

Step costs were measured on CUDA graphs with no captures inside timed sections, then combined with each request's recorded
steps. SDAR and LLaDA cover the full model; DiffusionGemma covers **its 5 GLOBAL attention modules only**. Intervals cover
variation between requests, not timing noise. Times use the power-corrected measurements of Section 4.

| Model, batch x prompt | Dense | `dense_fused` | `fix@95` | **Locked** | Drift | **Locked vs dense** | **Locked vs `fix@95`** |
|---|---|---|---|---|---|---|---|
| SDAR 1x32K | 201.0 ms | 193.4 | 199.3 | **192.7** | 209.0 | 1.04x [0.95, 1.15] | 1.03x [0.99, 1.09] |
| SDAR 4x32K | 301.3 ms | 291.8 | 248.5 | **242.7** | 265.2 | 1.24x [1.14, 1.36] | 1.02x [0.98, 1.07] |
| SDAR 8x32K | 446.4 ms | 434.6 | 328.3 | **324.0** | 348.2 | 1.38x [1.26, 1.51] | 1.01x [0.97, 1.06] |
| SDAR 4x64K | 412.9 ms | 400.1 | 295.8 | **290.2** | 313.6 | 1.42x [1.30, 1.56] | 1.02x [0.98, 1.07] |
| LLaDA 4x32K | 101.3 ms | 93.0 | 86.0 | **82.1** | 86.5 | 1.23x [1.16, 1.31] | 1.05x [0.99, 1.10] |
| LLaDA 8x32K | 133.7 ms | 123.0 | 114.1 | **109.2** | 114.3 | 1.23x [1.15, 1.30] | 1.05x [0.98, 1.10] |
| LLaDA 8x64K | 162.9 ms | 149.7 | 123.3 | **118.6** | 126.0 | 1.37x [1.29, 1.46] | 1.04x [0.98, 1.09] |
| LLaDA 4x128K | 146.9 ms | 135.8 | 114.3 | **106.8** | 120.7 | 1.38x [1.25, 1.53] | 1.07x [1.03, 1.11] |
| DiffusionGemma 1x32K (attention) | 27.5 ms | - | 11.0 | **9.2** | 10.9 | 2.98x [2.84, 3.12] | 1.19x [1.18, 1.20] |
| DiffusionGemma 1x96K (attention) | 17,632 ms | - | 2,881 | **3,225** | 3,176 | 5.47x [3.25, 9.14] | 0.89x [0.64, 1.24] |
| DiffusionGemma 1x128K (attention) | 127.5 ms | - | 38.3 | **33.0** | 35.8 | 3.86x [3.48, 4.29] | 1.16x [1.15, 1.17] |

The 64K rows reuse the 32K panels' recorded steps, because there is no 64K accuracy panel.

**Where the speedup comes from.** Nearly all of it is the sparse attention that `fix@95` already has. The transition alone
gives dense 3-4% on SDAR and 8-9% on LLaDA (`dense_fused`), and adds the smaller gains over `fix@95` shown above.

**Live wall clock, DiffusionGemma GW-90K** (full request, batch 1, 26 requests)

| Arm | Seconds per request | ms per step | Steps per block | Speedup vs dense |
|---|---|---|---|---|
| Dense (Gate 2S-2) | 45.39 | 33.2 | 20.6 | 1.00 |
| `fix@95` | 29.48 | 29.1 | 12.9 | 1.54x [1.06, 2.13] |
| Drift ablation | 30.14 | 30.1 | 11.9 | 1.51x [1.05, 2.10] |
| **Locked method** | 33.62 | 27.7 | 15.5 | 1.35x [0.85, 2.09] |

Each locked step is the cheapest, but the method took 22% more steps than `fix@95`. Dense comes from Gate 2S-2; two bridge
arms rerun here gave identical outputs and times within 1%.

**Published methods.** None was both faster than the locked method and at least as accurate on any of the six cells with
published timings (SDAR 1x, 4x and 8x32K; LLaDA 4x and 8x32K, 4x128K). The faster ones lose accuracy: SparseD on SDAR 8x32K is 5% faster and 12.0 points
less accurate [-17.5, -6.6]; MAGE on LLaDA 4x128K is 6% faster and 3.8 points less accurate [-9.4, +2.3]. Their step costs
are Gate 2S-1 measurements rescaled to this session's dense step, compared here with the uncorrected timings of both sides.

## 4. The 1755 MHz lock was not fully held

The GPU reaches its 700 W limit in short bursts and then drops below the locked clock. This was found by sampling the clock
during a repeat of Stage 4, and then measured per operation, with and without 150 ms of idle time before each burst.

- **It favoured our method on SDAR 8x32K.** The dense step was below 1755 MHz in 15 of 15 bursts; the sparse step in 9 of
  15. With idle time, dense falls from 25.74 to 24.63 ms and the sparse step from 14.56 to 14.48 ms. The speedup over dense
  falls from 1.43x to 1.38x, and 1.38x is what this report uses.
- **Elsewhere the effect is small:** at most 0.01x on the other SDAR and LLaDA speedups over dense, and 0.07x or less on DiffusionGemma.
- **Some dips remain.** Even with idle time, dense on SDAR 8x32K averaged 1736 MHz, so its speedup could still be about 1%
  too high.
- **Earlier gates probably have the same bias** on SDAR 8x32K. Gate 2S-1 published a 25.10 ms dense step there. They were
  not re-measured.
- Live GW-90K requests have one clock reading each (all 1755 MHz), which cannot exclude short dips.

The deliverable CSV has both versions, labelled `power_headroom` (used above) and `as_run`.

## 5. Stage 1: predicated kernels

- With every head active, the new kernels match the frozen `select_principled_fast` output exactly on all three models.
- With no head firing, a drift step costs about 1.1 ms more than a held step on SDAR and 0.6 ms on LLaDA. Gate 2H measured
  1.6-1.8 ms, so the overhead shrank but did not disappear.
- The DiffusionGemma drift check costs 10.2 microseconds per layer.

## 6. Coverage and deviations

- **Complete:** all Priority 1 panels, plus DiffusionGemma RULER 32K, RULER 128K and LongBench-v2 from Priority 2.
- **Not complete:** LLaDA LongBench-v2 `unseen_108` stopped at 49 items at the 7.8 h limit and is left out of the pooled
  numbers. LLaDA `strat100` was not run.
- **Smoke checks:** `fix@95` matched the earlier records bit for bit on 2 items for every panel with an earlier record.
  GW-90K had none, so `fix@95` was run fresh there.
- **Amendment 001:** DiffusionGemma has two reproducible compiled builds across earlier gates, with different outputs. The
  dev references were switched to the matching build (Gate 2E) before the DiffusionGemma ablation ran. Its dev numbers
  cannot be paired item by item with Gate 2H.
- **Extra runs after Stage 4:** the clock checks in Section 4 were not in the protocol. Making the corrected numbers the
  headline was decided after seeing both, and it lowers our result.
- **Analysis fix:** the removal of dev items from DiffusionGemma LongBench-v2 first matched nothing, because item keys differ
  between gates. It now requires proof by identical outputs (24 of 24).
- **Gate 2H defect, left as published:** its partial-refresh arms scored heads that had not rescanned inconsistently. Gate 2I
  fixes this, so Gate 2H drift results are not directly comparable.
- **Retained failed attempts:** a DiffusionGemma parity run, an out-of-memory SDAR timing run, and DiffusionGemma Stage 2
  attempt001.

## 7. Run facts

- H100 lease 2026-12-21T20:54:47Z to 2026-12-22T05:36:40Z, **8.70 GPU-hours**, under the 9.5 h soft and 10.5 h hard limits.
- Release verified: Default mode, 0 MiB, 0% utilization, 0 apps, 0 ECC errors, all 14 clock locks reset, cache purged.
- Sealed reserves (RULER 4K, GW-45K parents, GW-90K parents, AIME26) were not opened.

## 8. Recommendation

1. Present the **inter-block transition** as a small, accuracy-neutral add-on to cross-step reuse, with the numbers above.
2. **Drop drift-triggered refresh** as a unified contribution, or report it as a negative result.
3. Before any claim about graph tasks, repeat GW-90K with more questions or seeds.
4. Re-measure earlier SDAR 8x32K dense timings with power headroom before using them in the paper.
