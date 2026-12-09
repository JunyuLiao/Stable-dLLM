# Gate 1.12 — parameter-free convex L2-MR, one unified method (LLaDA2.2-mini + DiffusionGemma-26B-A4B)

Decision D-043. Branch `multi-models`, base `e182b410`. Exposed development cohorts only (LLaDA RULER4K n=130,
HumanEval n=164, RULER32K n=26; DG GW-45K n=15, HumanEval n=164); Gate 2 confirmation reserves sealed; no third model.

Method: all-row native-FP8 discovery (frozen Gate 1.11 kernel `e4fdf1e8`, `dm=lse` default, `amax` tested
head-to-head) + L2 marginal-residual allocation (`select_l2mr`: global top-K of L2-MR priorities, zero floor,
cap 2B, exact bos_subtract, r = 4, zero offline epsilon, all query rows) + the inherited BOS-0-fold consumer.

| stage | directory | content |
|---|---|---|
| reservation | `reservation/attempt001` | one persistent H100 lease (EXCLUSIVE_PROCESS + private MPS), health every 15 min |
| 0 | `stage0_forensic/attempt001` | real-tensor FP8 precision + allocator forensic (`fp8_audit.json`, `allocator_audit.json`, `stage0_decision.json`); snapshots in mode-0700 `private/` dirs, deleted after use (hashes kept) |
| 1 | `stage1_kernels/attempt001` | kernel/policy tests (`kernel_tests.txt`, junit), selector bench |
| 2 | `stage2_screen/attempt001` | pre-registered `screen_plan.json`, wave decisions, live L2-MR x {lse, amax} screen |
| 3 | `stage3_full_verify/attempt001` | `frozen_verification_spec.json` (frozen before Stage 2), `frozen_winner_spec.json`, 10 cells + Sub-EM controls |
| 4 | `stage4_latency_e2e/attempt001` | own-mask latency (LLaDA / DG), 20-layer batched E2E at 95 % / 90 % skip |
| 5 | `final_report/attempt001` | release verification, hygiene, receipts, paired comparisons, `go_no_go.json`, `summary.md` |

Single-worker queue: `queue/run_queue.sh` (graceful stop via `queue/STOP`; no process is signalled). Code:
`experiments/gate1_12_*.py`, tests `tests/test_gate1_12_*.py`. Budget: target 8-10 GPU-h, worker cutoff 11.5 GPU-h,
release verified before 12.0 GPU-h.

## Status (2026-12-08): complete, **NO-GO**

- The frozen arm is `l2x:2:dm=lse`, reached by route `best_complete_no_arm_meets_all_bars`.
- D-043 criterion 1 passes. Criteria 2-5 fail:
  - Stage 3 accuracy: 4 / 10 cells pass.
  - DG GW-256 attention is above dense.
  - The 95 % 4x128K E2E is 1.244x, against a 1.25x bar.
- The H100 was released and verified at 4.431 GPU-h.
- Report: [`final_report/attempt001/summary.md`](final_report/attempt001/summary.md). Mechanical verdict:
  `go_no_go.json`. Completion marker: `final_complete.json`.
