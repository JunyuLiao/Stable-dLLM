# Gate 2S-3 (D-068): 3-model HumanEval 164/164 Paper-Best Fair SOTA stress suite

Label: `previously_examined_short_context_stress_test` (HumanEval was examined in Gates 0–2S-1; all prompts are
short, `L < L*`). Instrumented accuracy/accounting pass; no latency claim.

- Models: SDAR-8B-Chat-b32 (16 arms), LLaDA2.2-mini (16 arms), DiffusionGemma-26B-A4B-it (17 arms).
- Cohort: the same 164 HumanEval problems for all three models, Gate 2S-1 order seed 2026121501
  (`cohorts/cohort_manifest.json`). SDAR items 0..44 and LLaDA items 0..61 are merged read-only from Gate 2S-1
  after item-0 bit-exact parity; the remaining items were generated here.
- Protocol: `protocol/gate2s3_protocol.json` (frozen after the Stage 0C parity / smoke receipts in `stage0/`).
- Generation: `stage1_sdar/`, `stage2_llada/` (`merged164/` = the 164/164 inputs to scoring), `stage3_dg/`
  (FULL process for `dense_full_fix51994`, one PIECEWISE process for the other 16 arms); process receipts in
  `receipts/`; lease records in `reservation/`.
- Scoring: `scoring/attempt001/` (official isolated sandbox, per-item pass/fail only).
- Report: `final_report/attempt001/` — start with `summary.md`, then `master_humaneval164_3model.md`,
  `go_no_go.json`, `paired_stats.json`, `exploration_log.md`.

Public files contain only sanitized records (counts, accounting, digests, pass/fail). Prompts, gold tests, token
IDs and generated code stay in the mode-0700 `private/` directory, which is git-ignored. The per-arm
`stage1_sdar/.../final_complete.json` and `stage{1,2}_*/.../binding_*.json` markers written by the reused Gate 2S-1
runner record absolute host paths, so they are kept on disk and not committed (counted in
`final_report/attempt001/privacy_scan.json`); the publishable completion marker is
`final_report/attempt001/final_complete.json`.

Code: `experiments/gate2s3_{common,cohorts,runner,dg_runner,protocol,score,release,report}.py`,
`tests/test_gate2s3.py`.
