# Gate 1.11B: single-arm verification of `f1:2:fl=q:bos=1:disc=afp8:dm=lse` (D-041)

Directive: `Global_Supervisor/GATE1_11B_F1_LSE_HANDOFF.md` (read-only). Base `HEAD` `e182b410`, branch `multi-models`.

## Method under test (pre-registered, one arm)

`f1:2:fl=q:bos=1:disc=afp8:dm=lse`:
* single-launch all-row native-FP8 e4m3 WGMMA discovery with per-tile **`lse`**;
* floored R1, floor ⌊B/4⌋, cap 2B;
* exact `bos_subtract` and the zero-copy BOS-0 fold;
* refresh r = 4;
* FoldLists + FoldedSparse;
* zero offline ε and zero query subsampling.

The code is the frozen Gate 1.11 code, imported unchanged. `experiments/gate1_11_kernels.py` sha256 is
`e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668`. It is asserted by every Gate 1.11B wrapper and
recorded in every receipt.

The matched control is the same-discovery FP8-LSE Sub-EM, `sem:1:disc=afp8:dm=lse`, run at B and at the own-mask
`B_lat` (`:n=<tiles>`).

## Wrappers (thin, Gate 1.11B only)

`experiments/gate1_11b_common.py` re-points `experiments.gate1_11_common` at this directory:
* `STUDY`, `LEASE`, `FIRST_LEASE`, `PRIVATE_CACHE` and the stage directories;
* `WORKER_CUTOFF_HOURS = 3.2` and `HARD_CAP_HOURS = 3.5`.

No Gate 0–1.11 source or result file is edited. The runners, latency, E2E, release and receipts are the Gate 1.11
modules, called through `experiments/gate1_11b_{llada_runner,dg_runner,latency,batched_e2e,release,receipts}.py`.
The verdict is `experiments/gate1_11b_report.py`. The wrappers accept only the method arm and its control, and only
on the exposed development panels:
* LLaDA2.2-mini HumanEval-50 (n = 164), RULER32K-95/97 (26) and RULER4K-95/97 (130);
* DiffusionGemma GW-45K B = 64/256 (15) and HumanEval-50 (164).

No Gate 2 reserve is opened, and no third model is used. CPU tests are in `tests/test_gate1_11b_wrappers.py`.

## Pre-registration

`stage1_verify_accuracy/attempt001/frozen_verification_spec.json` (sha256 `0b4b749c…`) was written before the
lease and before any generation. It fixes:
* the eight cells and their thresholds;
* the comparisons;
* the five D-041 criterion groups;
* their interpretation. The per-state dense bounds of criterion 2 and the E2E bars of criterion 5 are pass
  conditions. 0.88× EM@2B is a reported target.

## Execution

One persistent lease, `reservation/attempt001`, held through `scripts/gpu_reservation.py`. A single-worker queue
(`queue/run_queue.sh`) runs the jobs in the handoff's priority order:
1. Stage 0: kernel hygiene.
2. Wave A: LLaDA accuracy.
3. Wave B: LLaDA own-mask latency, batched E2E and LLaDA controls.
4. Wave C: DG accuracy, DG own-mask latency and the DG control.

The queue is stopped gracefully with `queue/STOP`. Release is verified by `experiments/gate1_11b_release.py`.

| Directory | Contents |
|---|---|
| `stage0_kernel_hygiene/attempt001/` | 94 kernel + policy tests on `e4fdf1e8` |
| `stage1_verify_accuracy/attempt001/` | f1_lse leaves and FP8-LSE Sub-EM controls |
| `stage2_latency_e2e/attempt001/` | `latency_llada/`, `latency_dg/`, `batched_e2e_lse/` |
| `final_report/attempt001/` | `summary.md`, `go_no_go.json`, `final_complete.json`, tables, release verification |
