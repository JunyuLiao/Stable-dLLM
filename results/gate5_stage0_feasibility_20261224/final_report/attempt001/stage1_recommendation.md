# Stage 1 recommendation (Gate 5 Stage 0, D-104)

**In short:** run AIME on DiffusionGemma only, use the 175-problem LiveCodeBench window without SDAR, and move dense and Stable-dLLM to the compiled runtime
before the large LLaDA runs. The recommended cut costs about 154 GPU-hours on today's runners.

## (a) AIME 24+25: yes for DiffusionGemma, no for SDAR and LLaDA

| Model | Accuracy | Median answer, AIME against MATH-500 | 10-arm cost | Decision |
|---|---|---|---|---|
| DiffusionGemma | 9/10 | 5,885 against 1,239 tokens | 1.7 h | **Yes** |
| SDAR | 0/10 | 800 against 464 | 9.9 h | **No.** At zero, a loss from sparsity cannot be seen |
| LLaDA | 2/5 | 8,192 (cap) against 511 | 39.1 h | **No.** 3 of 5 answers hit the 8K cap; a higher cap costs more |

- The frozen rule asks for AIME when under half of the thinking model's MATH answers reach 4K tokens and AIME answers are clearly longer. DiffusionGemma meets it (4%, 4.7x longer).
- **Use it as an accuracy check on long answers, not as a speed panel.** The longest AIME sequence was 14.8K tokens, and DiffusionGemma's sparse arm is not faster than dense until 60K-100K.
- Sixty items is a small set. DiffusionGemma samples at temperature 1.0, so three seeds of dense and Stable-dLLM (about 1.6 h) are worth more than more baselines.

## (b) LiveCodeBench: the 175 problems of 2025-01 to 2025-04, on LLaDA and DiffusionGemma

| Window | LLaDA + DiffusionGemma | With SDAR |
|---|---|---|
| **175 (2025-01-04 to 2025-04-06)** | **13.8 h** | 33.5 h |
| 279 (2024-08-03 to 2025-01-04) | 21.6 h | 53.1 h |
| 454 (both) | 35.4 h | 86.6 h |

- The 175 are the newest problems, so the least likely to be in training data, and the cheapest. Call them "release v6 problems added after v5", not "v6, 2024-08 to 2025-05".
- The windows do not overlap. If the 175-problem interval is too wide, add the 279 later and report 454.
- SDAR solved 1 of 15. Leave it out, or report dense only (0.8 h) to document the floor.
- Keep the official grader, including its `sys.stdin` quirk, for every arm.

## (c) Thinking-mode findings

- **SDAR has no thinking mode.** `enable_thinking=True` gives the same prompt as the default, and none of the 50 answers contains a thinking block. Its card documents none for the Chat model.
  Its few long outputs are repetition loops, all wrong, and they drive its cost interval. Cut the cap from 16,384 to 4,096 tokens for every SDAR arm: no longer answer was correct.
- **LLaDA** uses its official template without thinking tags. Hard items reach the 8K cap (2 of 25 on MATH). Its card suggests 32K, which would raise cost sharply. Keep 8K and report the cap rate.
- **DiffusionGemma** thinks as intended and closed its thinking block on 49 of 50 answers. The exception is a code answer that looped to 16K.
- **DiffusionGemma with thinking off ended its turn with no answer on 2 of 16 LongBench items.** Gate 2J saw none in 240 requests on four other tasks. Check the short-answer QA tasks before the full run.
- **No panel here supports a "long decoding speedup" claim on any model.** Use MATH, AIME and code for accuracy, and long prompts for speed.

## (d) Lease schedule

Assumes leases of at most 10 h with a checkpoint after each. Method tuning is not included.

| Order | Work | Hours | Leases |
|---|---|---|---|
| 1 | DiffusionGemma, all four benchmarks | 14.5 | 2 |
| 2 | SDAR LongBench v1: dense and Stable-dLLM on 3,750; baselines on 800 | 18.5 | 2 |
| 3 | SDAR MATH-500: dense and Stable-dLLM on 500; baselines on 100 | 14.0 | 2 |
| 4 | LLaDA LiveCodeBench 175 | 8.0 | 1 |
| 5 | LLaDA LongBench v1, same split as SDAR | 41.3 | 5 |
| 6 | LLaDA MATH-500, same split as SDAR | 57.8 | 6 |
| | **Total** | **154.2** | **18** |

- **What the cut gives up:** the baselines run on 50 LongBench items per task and 100 MATH-500 items (official level mix), so their intervals are about twice as wide as on the full set.
  Compare them with Stable-dLLM on the same items only. The full grid is 385.5 h.
- **Do first:** run dense and Stable-dLLM on the compiled runtime from Gate 2K, after an exact-token check against the audited runner on long answers. They account for 88.5 of the
  154 h. If the Gate 2K step times hold at these lengths, the total falls to roughly 75 h. That is an estimate, not a measurement.

## Decisions for the PI

1. Are baselines on a fixed subset acceptable, or must every arm cover the full official split?
2. LongBench prompt format: the official script sends five of our tasks (TREC, TriviaQA, SAMSum, LCC, RepoBench-P) without a chat template. We used the template for all 16, as in earlier gates.
   The template-free runs cost about the same. Five items per model cannot say which scores better.
3. Should category 1b, "long decoding", be renamed? The probe supports it as an accuracy category only.
