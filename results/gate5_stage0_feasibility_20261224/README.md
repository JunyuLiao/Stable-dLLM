# Gate 5 Stage 0 (D-104): feasibility probe

Dense-only probe of SDAR, LLaDA2.2-mini and DiffusionGemma on MATH-500, AIME 24+25, LiveCodeBench and LongBench v1. Start with
[`final_report/attempt001/summary.md`](final_report/attempt001/summary.md) and
[`stage1_recommendation.md`](final_report/attempt001/stage1_recommendation.md).

- `protocol/`: frozen protocol and amendment 001. `cohorts/`: probe item keys and prompt lengths.
- `probe/attempt001/dense`, `timing`: per-item numbers without text. `scoring/`: per-item scores. `receipts/`: run receipts and notes.
- `private/` is ignored by Git. Code: `experiments/gate5_stage0_*.py`, tests: `tests/test_gate5_stage0.py`.
