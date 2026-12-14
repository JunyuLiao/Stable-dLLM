# Gate 2A-2 (D-062): unseen long-context RULER 32K / 128K, Fair SOTA Protocol, LLaDA LongBench-v2 503 / 503

Campaign directory for Gate 2A-2 (`Global_Supervisor/GATE2A_2_RULER_LONG_HANDOFF.md`). It confirms the frozen Gate 3
production stack on fresh, disjoint, never-exposed RULER cohorts. The stack is `geo:2:disc=fast`: Primal R1-Geo(B) +
fast_lse FP8 discovery + FoldLists / FoldedSparse, with the r = 4 refresh cadence inherited from Yuhan's V31
cross-step reuse. The confirmation runs on SDAR-8B-Chat-b32 and LLaDA2.2-mini under the PI-approved Fair SOTA Protocol
(21 arms, unified effective-KV accounting).

| path | content |
|---|---|
| `protocol/gate2a2_protocol.json` | frozen protocol (read-only, 02:35:22 UTC, git `e6a1f4029`): arms, NI margins, bootstrap / Holm plan, EffKV formulas, BLASST c_90 / c_95, criteria operationalization |
| `cohorts/cohort_manifest.json` | public cohort manifest: item keys (salted hashes), task order, prompt-length stats, zero-truncation proof |
| `stage0/` | generation receipt, 0-overlap proof (`disjointness_receipt.json`). The unit-test and GPU-parity receipts (`unit_tests.json`, `gputest/`) stay local because they carry host paths; their results are embedded in the frozen protocol (`stage0c`) |
| `stage0_lbv2_complete/attempt001/` | LLaDA LongBench-v2 items 388-394 x 6 in-house arms (frozen Gate 2A-1 protocol) |
| `stage1_sdar_32k/attempt001/` | SDAR RULER 32K, n = 130, 21 arms (`<arm>/records.jsonl`, `final_complete.json`) |
| `stage2_llada_32k/attempt001/` | LLaDA RULER 32K, n = 130, 21 arms |
| `stage3_llada_128k/attempt001/` | LLaDA RULER 128K, n = 65, 21 arms in tier order (`tier_guard.json`) |
| `stage4_timing/attempt001/` | locked-clock CUDA-graphed E2E suites and live B = 1 timing |
| `final_report/attempt001/` | public report: tables, paired statistics, go / no-go, receipts |
| `reservation/attempt001/` | H100 lease receipts |
| `private/`, `private_cache/` | mode 0700, gitignored: generated data, renders, gold, shards, real keep maps, logs |

Code: `experiments/gate2a2_common.py`, `experiments/gate2a2_ruler_runner.py`, `experiments/gate2a2_report.py`,
`tests/test_gate2a2_ruler.py`.

Every public file holds only aggregates, salted item keys, output hashes, counters and timings. No prompts, needles,
gold answers, token ids or completions.

See `final_report/attempt001/README.md` and `summary.md` for results.
