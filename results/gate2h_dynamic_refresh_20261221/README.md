# Gate 2H (D-090): Path A — dLLM-Native Dynamic Refresh & Commit-Coupled Block Transitions

Exploratory opening study (9.29 H100 GPU-h, 2026-12-21, exposed dev cohorts only) evaluating block-diffusion-native dynamic refresh (`A1` query-drift logit-bound, `A2` cross-block carry, `A3` candidate-pool refresh) and exact commit-coupled block transitions (`A4b` fused `[Commit(c) || Step 0(c+1)]`) across **SDAR-8B-Chat-b32**, **LLaDA2.2-mini**, and **DiffusionGemma-26B-A4B**.

## Key Files

- Frozen protocol: [`protocol/gate2h_protocol.json`](protocol/gate2h_protocol.json)
- Final report & deliverables ([`final_report/attempt001/`](final_report/attempt001/)):
  - [`summary.md`](final_report/attempt001/summary.md) — plain-English synthesis, candid negatives, and Gate 2I Contribution 3 recommendation
  - [`phase1_drift_and_microbench.csv`](final_report/attempt001/phase1_drift_and_microbench.csv) — 3-model drift audit + 1755 MHz microbenches (344 rows)
  - [`phase2_live_refresh_results.csv`](final_report/attempt001/phase2_live_refresh_results.csv) — Wave A + Wave B closed-loop live results across 10 exposed cohorts / 293 items (157 rows)
  - [`phase3_e2e_h100_1755mhz.csv`](final_report/attempt001/phase3_e2e_h100_1755mhz.csv) — locked-clock 1755 MHz CUDA-graphed E2E timing vs `dense_std`, `dense_fused`, and `fix@95` (719 rows, 0 timed captures)
  - [`gpu_release_verification.json`](final_report/attempt001/gpu_release_verification.json) — verified H100 release at 9.29 GPU-h (`Default / 0 MiB / 0% / 0 apps / 0 ECC`, all 7 timing blocks reset)
  - [`receipt.json`](final_report/attempt001/receipt.json), [`privacy_scan.json`](final_report/attempt001/privacy_scan.json) (0 findings), [`final_complete.json`](final_report/attempt001/final_complete.json) (`complete: true`)

## Run Directories

- Phase 1 microbenches & drift audit: `phase1_bench/attempt004/`, `phase1_audit/attempt003/`
- Phase 2 bit-exact `fix@95` smoke parity: `phase2_smoke/attempt001/`
- Phase 2 live Wave A & Wave B: `phase2_wavea/attempt001/`, `phase2_waveb/attempt001/`, `phase2_combined/attempt001/`
- Phase 3 locked-clock 1755 MHz E2E timing: `phase3_e2e/attempt002/`
- Raw traces & intermediate private shards stay inside mode-`0700` `private/` (untracked, excluded from Git).
