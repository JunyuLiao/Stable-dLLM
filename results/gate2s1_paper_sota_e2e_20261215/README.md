# Gate 2S-1 (D-064): paper-best Fair SOTA audit, real H100 SOTA E2E latency, EffKV/canvas consistency

Campaign directory for Gate 2S-1 (`Global_Supervisor/GATE2S_1_PAPER_SOTA_AND_E2E_HANDOFF.md`). It audits the frozen
in-house stack against six SOTA families on SDAR-8B-Chat-b32 and LLaDA2.2-mini, each at its paper-best published
setting:
- SparseD, FlashBlock, MAGE, Step-dLLM, RISA and BLASST;
- emulated exactly in FP32 with `gate1_15_sota.py`, unchanged;
- with paper-best settings coming only from constructors and the external `DensePrefixLayers(dense_layers=(0, 1))`
  wrapper.

The in-house stack is `geo:2:disc=fast` (Primal R1-Geo(B) + fast_lse, with the r = 4 refresh cadence inherited from
Yuhan's V31 cross-step reuse) plus Exact Mass. The gate also times every arm on one H100 with a same-FA4-backend,
generous lower-bound CUDA-graphed E2E. It then tests whether EffKV / canvas predicts the real `canvas_ms`.

| path | content |
|---|---|
| `protocol/gate2s1_protocol.json` | frozen protocol (read-only, 2026-12-15T07:13:32Z, base git `ed16352b0`): arms, constructors, BLASST c70 / c50, EffKV / schedule rules, E2E design, guards, criteria |
| `cohorts/cohort_manifest.json` | public HumanEval 164 manifest: salted item keys, prompt-length stats, shared execution-order seed |
| `stage0/parity/` | 1-item bit-exact parity receipts vs Gate 2A-2 / 2A-1 (all pass). The unit-test and smoke receipts stay local because they carry host paths; their results are embedded in the frozen protocol and in `go_no_go.json` (C1) |
| `stage1_ruler/attempt001/` | 7 paper-best arms on SDAR 32K (n = 130), LLaDA 32K (n = 130), LLaDA 128K (n = 65) |
| `stage2_longbenchv2/attempt001/` | SDAR LongBench-v2 <= 32K (n = 116, 11 arms); LLaDA stratified 100 (previously examined, 15 arms) |
| `stage3_humaneval/attempt001/` | HumanEval 164 x 16 arms per model: guard-stopped at 45 (SDAR) and 62 (LLaDA) paired items; CPU sandbox scores |
| `stage4_e2e/attempt001/` | same-FA4-backend E2E suites (RULER cells and LongBench-v2 addendum) and the official-kernel spot-check |
| `final_report/attempt001/` | public report: tables, paired statistics, E2E latency, correlation, go / no-go, receipts |
| `reservation/attempt001/` | H100 lease receipts |
| `private/`, `private_cache/` | mode 0700, local only: renders, gold, shards, logs, shallow fetches of the official SOTA repositories |

Code:
- `experiments/gate2s1_common.py`, `experiments/gate2s1_runner.py`, `experiments/gate2s1_e2e_sota.py`;
- `experiments/gate2s1_kernel_spotcheck.py`, `experiments/gate2s1_report.py`;
- tests: `tests/test_gate2s1.py`.

Public files hold only aggregates, salted item keys, counters and timings. They contain no prompts, gold answers,
token ids or completions.

For results, see `final_report/attempt001/README.md` and `summary.md`.
