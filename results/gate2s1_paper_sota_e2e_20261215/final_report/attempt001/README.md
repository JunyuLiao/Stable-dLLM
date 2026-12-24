# Gate 2S-1 final report (attempt001)

Paper-Best Fair SOTA audit, real H100 same-FA4-backend E2E SOTA latency and the EffKV/canvas consistency proof for SDAR-8B-Chat-b32 and LLaDA2.2-mini (D-064). Handoff: `Global_Supervisor/GATE2S_1_PAPER_SOTA_AND_E2E_HANDOFF.md`; frozen protocol: `../../protocol/gate2s1_protocol.json`.

Start with `summary.md`, then `master_fair_sota_comparison.md`. `go_no_go.json` holds the mechanical C1–C5 evaluation; `exploration_log.md` records every deviation, fix and blocker.

Produced by `experiments/gate2s1_report.py report|closeout|privacy` from the public per-arm `records.jsonl` under `../../stage1_ruler/`, `../../stage2_longbenchv2/`, `../../stage3_humaneval/` and the Stage 4 suites under `../../stage4_e2e/`, merged read-only with the Gate 2A-2 / 2A-1 records.

Files:

- `README.md`
- `accuracy_summaries.json`
- `clock_reset.json`
- `effkv_vs_e2e_correlation.json`
- `exploration_log.md`
- `final_complete.json`
- `go_no_go.json`
- `gpu_release_verification.json`
- `humaneval_llada_fair.csv`
- `humaneval_sdar_fair.csv`
- `longbenchv2_llada_strat100_fair.csv`
- `longbenchv2_sdar_fair.csv`
- `master_fair_sota_comparison.md`
- `official_kernel_spotcheck.json`
- `paired_stats.json`
- `privacy_scan.json`
- `receipt.json`
- `ruler128k_llada_full28.csv`
- `ruler32k_llada_full28.csv`
- `ruler32k_sdar_full28.csv`
- `sota_e2e_h100_latency.csv`
- `summary.md`
- `summary_tables.md`
