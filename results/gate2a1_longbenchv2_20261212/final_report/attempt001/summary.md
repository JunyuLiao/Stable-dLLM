# Gate 2A-1 (D-060) summary: LongBench-v2 on the frozen Gate 3 stack

**Mechanical NO-GO.**

| criterion | status |
|---|---|
| C1 | PASS |
| C2 | PASS |
| C3 | FAIL: only seen395 completeness, 388 / 395 at the pre-registered 8.25 h stop |
| C4 | FAIL: only SDAR live B = 1 S/N, `geo@95` 1.058× `allkept_fa4` |
| C5 | PASS |

One H100 lease, 8.68 GPU-h. The protocol was frozen before any LongBench-v2 item, and every Gate 2 reserve stayed
sealed. The code is committed locally on `multi-models`; nothing was pushed.

## Accuracy

The official `pred.py` scorer was used, strict. Physical skip is weighted by eligible tiles.

| cohort | `native_dense` | `allkept_fa4` | `em:2` | `geo@90` | `geo@95` (skip) | best matched SOTA (skip) |
|---|---|---|---|---|---|---|
| SDAR unseen ≤ 32K, n = 116 | 43.97 | 44.83 | 43.97 | 44.83 | 43.97 (0.949) | `risa@match` 49.14 (0.703) |
| LLaDA unseen_108 (128K) | 25.00 | 24.07 | 26.85 | 25.93 | 26.85 (0.950) | `risa@match` 25.93 (0.826) |
| LLaDA previously_examined, 388 / 395 | 31.44 | 33.25 | 33.51 | 33.25 | 32.22 (0.950) | — |
| LLaDA full, 496 / 503 | 30.04 | 31.25 | 32.06 | 31.65 | 31.05 (0.950) | — |

Paired deltas against `allkept_fa4`, with 95 % CIs:

| cohort | `geo@90` | `geo@95` |
|---|---|---|
| SDAR | 0.00 [−3.45, +3.45] | −0.86 [−4.31, +2.59] |
| LLaDA unseen_108 | +1.85 [−1.85, +5.56] | +2.78 [0.00, +6.48] |
| LLaDA full (496) | +0.40 [−1.61, +2.42] | −0.20 [−2.42, +2.02] |

No primary comparison is significant after Holm.

Caveats:
- The intervals are wide.
- LLaDA unseen_108 is at chance for every arm, so it cannot discriminate between methods.
- On SDAR, `risa@match` is 5.17 pp more accurate than `geo@95` (CI [−11.21, +0.86]) at lower skip. That is an open
  signal, not a tie.
- BLASST skips 0 % of the physical K tiles on both models.
- The matched SOTAs are capped at their sparsest setting and stay below `geo@95`'s skip.

## Timing

All timing ran with SM clocks locked at 1755 MHz and 0 timed captures.

| level | SDAR | LLaDA |
|---|---|---|
| live B = 1, `geo@95` / `allkept_fa4` S/N | 1.058 | 0.906 |
| live B = 1, `geo@95` / `native_dense` S/N | 1.185 | 1.086 |
| live B = 1, W | ≈ 3.4 s for every arm (prefill ≈ 2.8 s) | ≈ 41.6 s for every arm (prefill ≈ 40.1 s) |
| E2E step, `primal@95` vs dense | 1.06× (1×32K) / 1.28× (4×32K) / 1.46× (8×32K) | 1.12× (1×128K) / 1.33× (4×128K) / 1.34× (8×64K, synthetic) |
| E2E step, ratio vs EM@2B | 0.994 / 0.884 / 0.791 | 0.974 / 0.865 / 0.859 |

- The E2E rows use real LongBench-v2 keep maps (8×64K uses synthetic maps) and the measured rates: SDAR f = 0.369,
  N/C = 3.69; LLaDA f = 0.318, N/C = 5.88.
- LLaDA pinned-MoE residual drift is 0.074 %.
- The batched serving gains hold on real LongBench-v2 maps.
- At live B = 1, short outputs (SDAR N ≈ 5) and prefill-dominated requests leave no measurable end-to-end gain, and
  SDAR's sparse step is slower than the dense consumers.

## Next

- A powered LLaDA comparison needs a cohort above chance. The 128K-truncated long items are not one.
- The 7 previously examined items not run (`llada_seen395`) can be completed in a later run if full_503 completeness
  matters.
- The SDAR B = 1 live path, eager with N ≈ 5, needs the graphed or batched serving path to show a gain.
- The RISA signal on SDAR is worth a held-out check before any SOTA-dominance claim.
