# Gate 1 pause at the Study 1B checkpoint

D-021 calls for supervisor review when the repaired candidate misses a locked accuracy bar.
HumanEval at 50% matched skip did not clear the bar.
RULER4K at 95% and 97% did not clear the matched QK-only bar.

## 1. H100 Pre-Flight

The 64 sealed operator timings include the dense and held sparse consumers, selector overhead
and equal-budget head skew. The dense-reference rerank did not amortize within four calls.
[Microbench summary](microbench_summary.csv) · [Gate 3 readiness](gate3_readiness.md)

## 2. Study 1A relative LOTO

| Setting | Arm | Score | Physical skip | N | C | N/C | T | Clean W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ruler4k 95% | `bvsa_loto_2b` | 67.53 | 94.97% | 1367 | 317 | 4.312 | 5632 | 2.379 s |
| ruler4k 95% | `bvsa_loto_2b_selfref` | 72.05 | 94.95% | 1348 | 317 | 4.252 | 5638 | 2.392 s |
| ruler4k 97% | `bvsa_loto_2b` | 11.15 | 96.57% | 1620 | 238 | 6.807 | 2981 | 2.504 s |
| ruler4k 97% | `bvsa_loto_2b_selfref` | 9.04 | 96.57% | 1546 | 233 | 6.635 | 2835 | 2.466 s |
| humaneval 50% | `bvsa_loto_2b` | 38.41 | 45.57% | 4897 | 1111 | 4.408 | 30202 | 4.140 s |
| humaneval 70% | `bvsa_loto_2b` | 10.37 | 56.45% | 4472 | 767 | 5.831 | 19038 | 3.588 s |

The continuation bound `bvsa_shortlist_2b_alpha3` for Study 1B.
[Selector decision](../../study1a_value/attempt002/value_selection.json) · [Paired LOTO comparisons](../../study1a_value/attempt002/paired_comparisons.json)

## 3. Study 1B coarse budgets

| Setting | Arm | Score | Physical skip | N | C | N/C | T | Clean W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ruler4k 95% | `uniform` | 74.24 | 94.99% | 1369 | 320 | 4.278 | 5842 | 2.328 s |
| ruler4k 97% | `uniform` | 54.33 | 96.58% | 2008 | 323 | 6.217 | 5848 | 2.873 s |
| humaneval 50% | `uniform` | 75.00 | 49.50% | 6493 | 1442 | 4.503 | 40930 | 5.339 s |
| humaneval 70% | `uniform` | 32.93 | 62.92% | 6741 | 1105 | 6.100 | 30070 | 5.306 s |

HumanEval work-matching retries were fitted on sanitized tile counts. The physical skip distance alone selected which run to carry into the gate. The prescribed length law was held fixed.
[Before and after work-matching attempts](../../study1b_budgets/attempt002/work_matching/humaneval50/matching_receipt.json)

- `uniform` realized 47.37% before the retry and 49.50% after it.
- `alloc_layer` realized 47.39% before the retry and 49.80% after it.
- `alloc_head_calibrated` realized 47.76% before the retry and 49.95% after it.
- `anchor_prev_even_cond` realized 47.61% before the retry and 49.23% after it.
- `anchor_sink0_cond` realized 47.65% before the retry and 49.25% after it.

| RULER4K target | QK control | Score delta | Physical skip gap | Within 0.5 pp |
| --- | --- | ---: | ---: | --- |
| 95% | `sparse_d` | -4.24 pp | +25.75 pp | No |
| 95% | `mage_sparse_s0` | -0.17 pp | +1.16 pp | No |
| 95% | `risa_plan` | -0.17 pp | +1.16 pp | No |
| 95% | `step_dllm` | +3.26 pp | +1.18 pp | No |
| 95% | `mass` | +0.04 pp | +0.01 pp | Yes |
| 95% | `blasst_cti` | -6.12 pp | +0.09 pp | Yes |
| 97% | `sparse_d` | +6.74 pp | +18.50 pp | No |
| 97% | `mage_sparse_s0` | +34.62 pp | -0.01 pp | Yes |
| 97% | `risa_plan` | +34.62 pp | -0.01 pp | Yes |
| 97% | `step_dllm` | +2.06 pp | +0.02 pp | Yes |
| 97% | `mass` | +20.46 pp | -0.46 pp | Yes |
| 97% | `blasst_cti` | +27.41 pp | -0.53 pp | No |

[Full matrix](../../study1b_budgets/attempt002/matrix.csv) · [Work and accuracy comparisons](../../study1b_budgets/attempt002/decision.json)

The pre-flight D=128, 4K microbenchmark measured 6.797 µs for uniform B and 8.828 µs for bounded head allocation at the same tile count. Its B=3 calibration does not cover the optional-zero floor used at B≤2. The allocator decision uses the native clean W in each cell to check compensation.

### Attention-Sink & Previous-Canvas Anchor Verdict

| Setting | Arm | Score | Physical skip | N | C | N/C | T | Clean W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ruler4k 95% | `anchor_sink0_uncond` | 62.46 | 94.96% | 1570 | 317 | 4.953 | 5718 | 2.504 s |
| ruler4k 95% | `anchor_prev_even` | 70.35 | 94.98% | 1462 | 319 | 4.583 | 5803 | 2.389 s |
| ruler4k 95% | `anchor_cond_gated` | 60.04 | 94.97% | 1611 | 318 | 5.066 | 5714 | 2.532 s |
| humaneval 50% | `anchor_prev_even_cond` | 68.29 | 49.23% | 6863 | 1403 | 4.892 | 39674 | 5.590 s |
| humaneval 50% | `anchor_sink0_cond` | 71.95 | 49.25% | 6545 | 1432 | 4.571 | 40678 | 5.415 s |

- `anchor_prev_even_cond` changed score by -6.71 pp at -0.27 pp skip gap and 1.086× N/C relative to the uniform selector. The paired 95% score interval was [-11.59, -1.83] pp.
- `anchor_sink0_cond` changed score by -3.05 pp at -0.25 pp skip gap and 1.015× N/C relative to the uniform selector. The paired 95% score interval was [-8.54, +2.44] pp.
- `anchor_cond_gated` changed score by -14.21 pp at -0.03 pp skip gap and 1.184× N/C relative to the uniform selector. The paired 95% score interval was [-19.01, -9.64] pp.
- `anchor_prev_even` changed score by -3.90 pp at -0.01 pp skip gap and 1.071× N/C relative to the uniform selector. The paired 95% score interval was [-8.01, -0.06] pp.
- `anchor_sink0_uncond` changed score by -11.78 pp at -0.03 pp skip gap and 1.158× N/C relative to the uniform selector. The paired 95% score interval was [-16.47, -7.24] pp.

The selected configuration drops both anchor protections.

Retention below is measured at the same dense-reference LOTO refresh states. For both controls the audit recomputes supports on those states.

| Setting | Alignment | Tile 0 Exact Mass @ B | Tile 0 ordinary shortlist | Tile 0 LOTO | Previous Exact Mass @ B | Previous ordinary shortlist | Previous LOTO |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ruler4k/0.95 | even | 88.12% | 84.17% | 90.53% | 79.51% | 79.31% | 79.36% |
| ruler4k/0.95 | odd | 89.00% | 86.59% | 91.01% | 52.23% | 51.08% | 51.17% |
| ruler4k/0.97 | even | 67.78% | 54.98% | 81.02% | 29.73% | 38.28% | 17.77% |
| ruler4k/0.97 | odd | 82.73% | 77.14% | 88.43% | 9.47% | 10.85% | 7.80% |
| humaneval/0.50 | even | 78.54% | 72.74% | 86.50% | 62.36% | 64.10% | 55.87% |
| humaneval/0.50 | odd | 88.04% | 82.98% | 91.41% | 45.96% | 47.41% | 43.03% |
| humaneval/0.70 | even | 65.35% | 55.46% | 78.87% | 41.96% | 46.19% | 30.38% |
| humaneval/0.70 | odd | 83.42% | 75.12% | 88.73% | 27.35% | 30.64% | 23.26% |

LOTO’s higher Tile 0 retention coincided with lower official scores than the ordinary shortlist on both RULER4K targets and both HumanEval targets. The forced-anchor contrasts above test the practical impact of protection on the selected ordinary shortlist.

[Anchor retention](../../study1a_value/attempt002/anchor_retention_diag.json) · [Paired anchor comparisons](../../study1b_budgets/attempt002/paired_comparisons.json)

## 4. Study 1C refresh timing

The accuracy gate paused the campaign before the refresh sweep.

## 5. Study 1D freeze and Go/No-Go scorecard

| Criterion | Status at pause |
| --- | --- |
| RULER retrieval dominance, including RULER32K | Failed the Study 1B RULER4K gate |
| HumanEval 50% score above 128/164 at matched skip | Failed the Study 1B bar |
| N/C ≤ 1.03× dense and no early-EOS collapse | Pending all-cell verification |
| Match Exact Mass @ 2B with B and amortize overhead | Pending frozen-candidate evidence |
| DiffusionGemma transfer with no per-task retuning | Pending |

The H100 lease remains held at the requested pause. The campaign has no frozen specification.
