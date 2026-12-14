# Gate 2A-2 (D-062) final report

Public report of the unseen long-context RULER confirmation of the frozen Gate 3 production stack `geo:2:disc=fast`.
The stack is Primal R1-Geo(B) + fast_lse FP8 discovery + FoldLists / FoldedSparse, with the r = 4 refresh cadence
inherited from Yuhan's V31 cross-step reuse. The confirmation ran on SDAR-8B-Chat-b32 and LLaDA2.2-mini under the Fair
SOTA Protocol, together with the LLaDA LongBench-v2 503 / 503 completion.

Read `summary.md` first. Every number in it is generated from the files below by
`experiments/gate2a2_report.py` (`lbv2-report`, `report`, `closeout`).

| file | content |
|---|---|
| `summary.md` | conclusions, mechanical verdict, caveats |
| `summary_tables.md` | every arm x panel: accuracy, EffKV / call, EffKV / canvas, skips, N, N/C, T; paired comparisons; per-task accuracy; live and E2E timing |
| `go_no_go.json` | mechanical C1-C5 (handoff section 5) and the overall verdict |
| `paired_stats.json` | task-stratified paired bootstrap (10,000 draws), NI lower bounds, Holm (primary family of 4 NI tests plus per-panel secondary families), Pareto checks |
| `sdar_ruler32k_unseen.csv`, `llada_ruler32k_unseen.csv`, `llada_ruler128k_unseen.csv` | one row per arm |
| `per_task_breakdown.csv` | per (panel, arm, task) accuracy |
| `cohort_summaries.json` | full per-arm aggregates (the source of the CSVs) |
| `longbenchv2_llada_full503_and_fair_kv.md`, `longbenchv2_fair_kv.csv`, `longbenchv2_full503.json` | LLaDA LongBench-v2 503 / 503 table and the unified fair-EffKV re-tabulation of Gate 2A-1 |
| `clean_timing_ruler.csv`, `timing_summary.json` | Stage 4: CUDA-graphed E2E step timing (real unseen maps) and live B = 1 timing |
| `exploration_log.md` | chronological execution log, fixes, slips, disclosures |
| `privacy_scan.json`, `clock_reset.json`, `gpu_release_verification.json` | closeout receipts |
| `receipt.json`, `final_complete.json` | run receipt (git identity, lease, stage completion markers) and completion marker |

## Conventions

- **Accuracy:** official RULER scorer (`reference/RULER @ c3f5e3b4`, `string_match_all` / `string_match_part`),
  per-sample x 100, equal-task average over the 13 tasks.
- **EffKV / call** (D-062): effective KV traffic per denoising call relative to dense BF16 K + V (= 1.000).
  - `geo` = kept + 0.25 x optional tiles on refresh calls (FP8 K-scan).
  - `em` = kept + 0.50 x optional tiles on refresh calls (BF16 K-scan).
  - SOTAs = 0.5 x K rows read + 0.5 x V rows read, at native granularity.
  - Controls = 1.000.
- **EffKV / canvas** = (N / C) x EffKV / call: the headline Pareto work axis.
- `FA4 tile skip` is the KV64-tile skip of the consumer. `native V-row skip` is the method's own V-row skip.
- SOTA arms are the `gate1_15_sota` algorithmic emulations: exact FP32 softmax over each method's read set. They are
  accuracy / traffic comparisons, not kernel-speed claims.
- **Timing:** S / N from the RULER audit passes is instrumented. Clean timing is Stage 4 only: locked 1755 MHz,
  audit off, 0 timed captures.
