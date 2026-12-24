# Gate 2K (D-099): which claims survive

**Two theory results are kept, three are dropped.** The rule for when fusing two blocks saves attention time holds across every
head count and block size we tried (C1), and the measurements support capping heads at twice the average budget (C4). The threshold-asymmetry
theorem (C2), "beta = 1/2 is optimal" (C3), and the drift predictor (C5) fail their bars.

**Two findings should change the paper's wording:**

- **Our tile allocator is not measurably more accurate than an Ada-KV-style ranking** on 130 RULER-32K items per model.
- **SDAR's loss on code at a 95% skip rate shrinks from 11.0 to 1.2 points at 85%.** Our method without the block transition loses the same 11 points, which points to the skip rate.

Brackets are 95% bootstrap intervals over questions. Differences are in accuracy points. The bars were frozen before any GPU run
(`protocol/gate2k_protocol.json`). The accuracy items had all been seen in earlier gates, so these are ablations and
diagnostics, not new held-out confirmation.

## Keep-or-kill table

| Track | Claim | Verdict | Deciding numbers | Gate 4C |
|---|---|---|---|---|
| C1 | Fusing the commit pass with the next step 0 speeds up attention only while `G * b` is below a hardware limit (`G` query heads per KV head, block size `b`) | **KEEP**, with one fitted constant | Median error 0.8%; 27 of 30 cells within 20%; knee at `G * b` = 143 against 134 predicted | Include |
| C2 | Wrong acceptances are rare because the logit change stays below the threshold | **KILL** | The change exceeds the bound at 99.95% of SDAR positions, yet only 0.03% are wrongly accepted | Drop the theorem; use the per-model curves in Figure 1b |
| C3 | `beta = 1/2` is optimal, explained by two regimes of value norms | **KILL** | No two regimes in the measured norms; in the planned DiffusionGemma run, `beta = 0` scored 9.2 points higher, not lower. Over four seeds it scores 14.6 lower | Call it a cheap guard against starvation |
| C3 | FP8 selection keys cost accuracy | **No cost found** | Exact keys minus FP8: SDAR -2.8 [-5.6, -0.2], LLaDA -0.8 [-2.7, +0.8] (130 items each) | Include; closes an open point in the appendix |
| C4 | A cap above twice the average budget raises the mean head error | **KEEP** | +3.6% to +6.7% on both models, every interval above 0 | Include, with the trade-off below |
| C5 | Query movement predicts how the omitted attention mass drifts | **KILL** | Rank correlation 0.81 SDAR, 0.64 LLaDA, 0.30 DiffusionGemma (bar: 0.8 on all three) | Drop |
| C5 | A lower skip rate recovers SDAR's code accuracy | **Supported** | Against dense: -11.0 at 95%, -7.5 at 90%, -1.2 [-7.5, +4.7] at 85% | Include |
| C6 | Composed decode times match live decoding within 0.98-1.05 in every cell | **Strict bar missed** (27 of 30) | Range 0.977-1.062; the old 14-18% LLaDA gap was a benchmark bug | Include the range; replace the old text |
| C6 | Our allocator is more accurate than Ada-KV-style ranking | **Not supported** | Ada-KV minus ours: SDAR -0.4 [-4.0, +3.4], LLaDA -1.7 [-4.2, +0.4] | Do not claim it |
| C6 | MAGE loses accuracy with a sparse first step | **Not supported** | 0.0 [-3.7, +3.0] at matched skip (164 problems) | Drop the planned ablation |

## C1. When fusion pays off

A pass over a block has to read the whole prefix from memory. If the block is small, the GPU waits on memory, and a second block can
share that read almost for free. If it is large, the GPU is already busy computing and a second block costs full price. The model
says the switch depends on `x = G * b / ridge`, where `ridge` is the compute the GPU can do per byte it reads:

    speedup = 2 * max(1, x) / max(1, 2x)

- **Main sweep** (64 KV heads; `b` = 16-256; `G` = 2, 4, 8; 32K and 128K tokens): with a fitted ridge of 202 FLOP/byte, the median error is 0.8%
  and the largest 28.8%. Fitting on two values of `G` predicts the third within 2.1% (median).
- **The data-sheet ridge (283) is not good enough:** only 21 of 30 cells land within 20%. Do not call the formula parameter-free.
- **Fastest kernel for each pass** (supplementary, added after the first results): over 56 cells with 2 to 64 KV heads and both head
  sizes, 55 are within 20%, with the same ridge. SDAR and LLaDA have `G * b` = 128, where fusion gains 1.48-1.66x. DiffusionGemma has
  `G * b` = 2048, where it gains only 1.05-1.11x at 2 KV heads. That agrees with the paper's statement that one of its blocks already
  saturates the GPU.
- **Do not quote `roofline_few.csv` or `roofline_dg.csv`.** They show about 2x at 2 and 8 KV heads because the native kernel leaves
  most of the GPU idle there. Production uses a split kernel in those cases, and the gain disappears once the sweep does too.
- "Tile carry wins on the full DiffusionGemma model beyond 96K tokens" was never measured. Leave it out.

## C2. Why sparse attention adds steps

The bound itself is correct mathematics, but it does not explain the data. Four of its five checks failed:

- On SDAR the logit change is above the bound almost everywhere, so the bound cannot be why wrong acceptances are rare.
- Sparse attention does not lower SDAR's confidence (+0.018 [-0.004, +0.039]), and its entropy falls (-0.143 [-0.252, -0.039]).
- On DiffusionGemma, confidence drops because of an average shift (-0.063 of -0.069 with reused tiles at 45K tokens), not because of noise.
- DiffusionGemma's entropy does not fall at 90K tokens either (+0.056 [+0.027, +0.090]).

What holds is the measured pattern. Among tokens that dense attention accepts, this share is rejected in the same state:

| Skip rate | SDAR | LLaDA | DiffusionGemma 45K | DiffusionGemma 90K |
|---|---|---|---|---|
| all tiles kept | 0.9% | 1.2% | 0.0% | 0.0% |
| 50% | 2.3% | 2.0% | 2.3% | 1.4% |
| 75% | 3.3% | 1.6% | 3.2% | 1.8% |
| 85% | 4.3% | 2.3% | 4.1% | 2.5% |
| 90% | 5.4% | 2.9% | 4.5% | 2.9% |
| 95% | 8.9% | 2.6% | 5.5% | 3.9% |
| 97% | 15.5% | 3.5% | 6.7% | 6.6% |
| 95%, tiles reused from step 0 | 13.9% | 2.6% | 13.9% | 12.2% |

Wrong acceptances stay at or below 0.05% on SDAR, 0.07% on DiffusionGemma and 1.1% on LLaDA (upper interval end 2.4%). The replay uses 26
items for SDAR and LLaDA and 8 per DiffusionGemma length. Intervals are in `stage1/c2_multibudget_replay.csv`.

## C3. Keys, exponent and the DiffusionGemma gap

**FP8 keys.** On 130 items, exact keys changed the score of 12 SDAR answers (2 better, 10 worse) and 11 LLaDA answers (4 better, 7 worse).
Say that FP8 costs no accuracy. Do not say that it helps: this is one of several comparisons, and the SDAR interval barely excludes 0. On
DiffusionGemma (15 items, 2 seeds) the difference is unresolved, -7.9 [-20.8, +5.2].

**Exponent.** The claim "optimal" fails on both of its conditions: the norms show no two regimes, and in the one DiffusionGemma run we had
planned, `beta = 0` came out ahead. That run proved too noisy to trust, so we added seeds:

| `beta = 0` minus `beta = 1/2` (DiffusionGemma, 15 GraphWalks-45K questions) | Accuracy |
|---|---|
| seed 0 (the planned run; decides the verdict) | +9.2 [-16.5, +35.5] |
| seed 1 (added after seeing seed 0) | -38.5 [-65.7, -13.3] |
| seed 2 (declared in advance) | -7.2 [-34.0, +19.5] |
| seed 3 (declared in advance) | -22.1 [-44.6, -3.3] |
| all four seeds | -14.6 [-27.4, -2.3] |
| seeds 2 and 3 only | -14.7 [-34.5, +4.1] |

So `beta = 1/2` probably helps on DiffusionGemma, on 15 development questions. It also cuts the share of starved heads from 4.8% to 1.8%. On
SDAR and LLaDA the exponent makes no measurable difference: `beta = 0` changes accuracy by -0.1 [-2.2, +1.9] and +0.4 [0.0, +0.8].

**Value norms.** The two regimes do not appear. Only 436 of 1.46 million SDAR head-rows have a small BOS value, and DiffusionGemma has none.
LLaDA's small-value rows follow the raw omitted mass (rank correlation 0.74), not the relative one (0.25), the reverse of the prediction. On
SDAR the error peaks at an omitted mass of 0.25-0.30 and then falls, partly because the outputs themselves are smaller there.

**Why `em:2` beat `geo@90` by 20 points on 20 short LongBench-v2 questions.** No single factor explains it, and the two were not fully
budget-matched: `em:2` kept about 5 fewer tiles per head (16 against 20 at 15K tokens). At one common budget:

| Change | Effect on accuracy |
|---|---|
| Cross-head budget instead of uniform | -3.8 [-13.8, +3.8] |
| FP8 instead of exact keys | +1.3 [-11.3, +15.0] |
| BOS rule instead of none | -8.8 [-20.0, +1.3] |

The BOS rule has the largest estimate, but none is resolved. All eight combinations score 45-60%, or 9 to 12 of 20 questions.

## C4. The cap on tiles per head

All heads share one budget, so a higher cap lets a few heads take tiles from the rest. Change in mean head error against a cap of twice the
average (`2k`), 26 items per model:

| Cap | SDAR | LLaDA |
|---|---|---|
| `1k` | +0.030 [+0.023, +0.037] | +0.005 [-0.011, +0.025] |
| `3k` | +0.027 [+0.024, +0.030] | +0.028 [+0.021, +0.036] |
| `4k` | +0.041 [+0.036, +0.046] | +0.039 [+0.030, +0.049] |
| none | +0.051 [+0.044, +0.058] | +0.045 [+0.035, +0.056] |

The error at `2k` is 0.763 on SDAR and 0.711 on LLaDA. Without a cap, the share of heads with no optional tile rises from 25% to 35% on SDAR
and from 12% to 42% on LLaDA.

**State the trade-off.** On SDAR a higher cap helps the single worst head (-0.077 to -0.103, all intervals below 0). By the paper's own
worst-case objective a higher cap is never worse, so the theorem does not justify `2k`; the mean error and the load balance do.

## C5. Diagnostics

**SDAR code** (LongBench v1, 65 questions, averaged per question as in the paper):

| Arm | Tiles skipped | Against dense | Answers that stop within 2 tokens |
|---|---|---|---|
| dense | 0% | - | 15 of 65 |
| locked at 95% | 91.4% | -11.0 [-19.2, -3.3] | 24 |
| locked at 90% | 86.5% | -7.5 [-14.1, -1.5] | 21 |
| locked at 85% | 81.5% | -1.2 [-7.5, +4.7] | 18 |

The interval at 85% still allows a loss of 7 points, so write "largely recovers", not "matches dense". These questions were already used in Gate 2J.

**Which positions should choose the tiles** (RULER-32K, 26 items, against production):

| Variant | SDAR | LLaDA |
|---|---|---|
| Only undecoded positions choose | -13.0 [-19.3, -6.4] | -6.9 [-14.6, +0.8] |
| Refresh every step | -4.4 [-9.2, +0.4] | -4.2 [-9.2, +0.8] |
| Refresh every step, exact keys | -3.5 [-7.7, +0.8] | -3.5 [-8.1, +1.2] |
| Refresh every step, only undecoded positions choose | -12.4 [-19.0, -5.9] | -7.7 [-15.4, 0.0] |

Decoded positions do not crowd out useful tiles; ignoring them hurts. The method should keep pooling over all positions. Why refreshing every
step does no better than every fourth step remains open. FP8 rounding does not appear to be the reason.

**Drift.** The identity for the omitted mass is exact, but the cheap proxy built on it is not a reliable predictor.

## C6. Live timing, Ada-KV and MAGE

**The LLaDA 14-18% gap was a benchmark bug.** Step costs had been timed on blocks full of end-of-text tokens, which use fewer
experts. On ordinary text, live time over composed time is:

| Setting | dense | dense, fused | all tiles kept | `fix@95` | locked | Live speedup of locked over dense |
|---|---|---|---|---|---|---|
| SDAR 1x32K | 1.005 | 1.005 | 1.003 | 1.006 | 1.006 | 1.61x [1.19, 2.26] |
| SDAR 8x32K | 1.005 | 1.014 | 0.999* | 1.016 | 1.021 | 1.35x [1.21, 1.59] |
| LLaDA 1x16K | 1.023 | 1.026 | 1.005 | 1.019 | 1.026 | 1.21x [1.08, 1.36] |
| LLaDA 8x16K | 1.011 | 1.016 | **0.977** | 0.990 | 0.994 | 1.12x [1.07, 1.17] |
| LLaDA 1x32K | 1.017 | 1.018 | 1.015 | 1.013 | 1.013 | 1.10x [0.99, 1.21] |
| LLaDA 8x32K | 1.047 | 1.044 | 1.020 | 1.033 | **1.062** | 1.16x [1.07, 1.25] |

- `fix@95` is our method without the transition between blocks; its reuse of tiles across steps is Yuhan's earlier work.
- Bold cells miss the bar. LLaDA's 1.062 comes from its official anti-repetition sampler, which copies logits to the CPU: a separate
  diagnostic run without that time gives 0.98-1.00 in all 24 decodes.
- \* No run of this arm held 1755 MHz throughout (lowest sample 1650 MHz), so the cell also counts as a miss. The table uses only runs that held it:
  12 of 12 for dense and `fix@95`, 5 of 12 for fused dense, 3 of 12 for locked. Mean clocks stayed within 0.4% of the target.
- The speedups cover 2 to 8 prompt batches, and step counts differ between arms. Do not use them as headline numbers.

**Ada-KV-style ranking** (tiles ranked by the attention mass they add; same keys, cap, BOS rule, refresh and 94.9% skip). The -4.4 on SDAR's 26
development items shrank to -0.4 on 130. Our allocator keeps its worst-case guarantee, but the accuracy data do not separate the two rankings.

**MAGE.** A sparse and a dense first step both score 80.5% on HumanEval, at 33.1% and 34.2% skip and 3.52 and 3.49 steps per block.

## Instructions for Gate 4C

**Include**

1. `methodology.tex` 194-200: replace "The block size alone decides between the two forms" with the `G * b` rule and its fitted constant. The
   DiffusionGemma sentence before it can stay. Plot from `stage1/roofline_bg_sweep.csv` (parts `main` and `best`).
2. `background.tex` Figure 1b and lines 98-105: replace the pooled curve with the per-model table above and remove "0.7%" and "12-17%". Give wrong
   acceptances per model.
3. `appendix.tex` 324-334: replace "We have not run the final allocator with exact keys" with the 130-item result.
4. `appendix_proofs.tex`, the cap proposition: keep the load bound, add the C4 monotonicity result, and state the worst-head trade-off. Add the C4
   table to `appendix.tex` near line 572.
5. `eval.tex` 48-63: keep "removes most starvation at no measurable accuracy cost". Add the DiffusionGemma result as four-seed evidence on 15 development
   questions (-14.6 [-27.4, -2.3] without the normalization), and do not call `beta = 1/2` optimal.
6. `conclusion.tex` 15 and the limitations: add the 90% and 85% results for SDAR code.
7. `appendix.tex` 481-484: replace "LLaDA runs 14-18% slower live" with "live time is 0.98-1.06 of composed time at 16K and 32K tokens".
8. Add the Ada-KV comparison as a tie, and the "only undecoded positions" ablation as support for pooling over all positions.
9. Apply the two wording fixes at the end of `theory/propositions.md` (the `R/(1-R)` sentence and the common-threshold corollary).

**Drop**

1. The threshold-asymmetry theorem, and any claim that noise or sharper logits explain the extra steps.
2. "beta = 1/2 is optimal" and the two-regime argument.
3. The drift predictor.
4. The MAGE sparse-first-step ablation planned at `eval.tex` 38.
5. Any claim that the allocator is more accurate than Ada-KV-style ranking, or that a single factor explains `em:2`.
6. Any conclusion from one seed on the 15 DiffusionGemma questions, including older results. The same `beta` comparison ranged from +9 to -38 points across four seeds.

## What went wrong or changed during the run

- **I interrupted a groupmate's jobs.** At 20:46Z and 20:49Z on 2026-12-23, my unit tests opened the GPU, and `dyh`'s own guard stopped four of their runs
  (`par2`, `ct2`, `ph1`, `vlg1`). Tests now run with the GPU hidden. Receipt: `receipts/peer_interruption_20261223.json`.
- **Runs added after seeing results:** the fastest-kernel sweep (C1), the LLaDA sampler timing (C6), and DiffusionGemma seeds 1 to 3 (C3). None of them
  changes a frozen verdict.
- **Failed first attempts, kept in the logs:** the first launch stopped at a start-up check, and the first DiffusionGemma factorial stopped at a parity check,
  which exposed the `em:2` budget mismatch.
- **Corrected theory:** noise raises entropy only above a top probability of 0.824, not 0.73. The threshold bound says nothing for LLaDA and does not
  apply to DiffusionGemma.
- Details are in `receipts/run_notes.md`.

## Execution

- One H100 lease of **6.64 hours**, from 2026-12-24T00:04Z to 06:43Z: inside the 5-7 hour target, before the 7.5 h cutoff and the 8.5 h limit.
- Release verified: Default mode, 0 MiB, 0% use, 0 apps, 0 ECC errors, clocks reset. The first automatic check failed because four live-timing receipts lack
  a clock-reset record; the final reset ran after them and cleared the lock (`gpu_release_verification.json` keeps both results).
- Every timing used in a verdict held 1755 MHz with no graph capture inside the timed section. The one cell that could not is marked above.
- The production method was not changed. Where this gate repeated a production run, the output was bit-identical.
- AIME26, RULER-4K and the GraphWalks-45K parents were not opened. `paper/`, `Global_Supervisor/`, frozen code and earlier results were not edited by this gate.
- An older test file, `tests/test_gate2j.py`, has one failing test (21 of 22 pass), because it does not allow the supervisor's pending edits, which predate this gate.
- Verdicts: `verdicts.json`. Rebuild every table with `python3 experiments/gate2k_report.py`.
