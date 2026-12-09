# LLaDA C-gate allocation isolation — 2026-11-13

This is a prospective continuation of the reviewed LLaDA2.2-mini online-value
study. It does not alter the historical `cgate_v2_cti` result or any frozen
attempt. The immediate goal is to remove a work-allocation confound before
testing another C-gate formula.

## Evidence that motivates the arm

The historical native C-gate arm used parameter `0.009062954369008145` on
AIME and ended at 44.93097% pooled tile sparsity, while BLASST ended at
51.01541% and length-adapted V2 at 50.11772%. The C-gate was therefore much
denser at the deployed policy. Its AIME mean request sparsity was 34.0574%,
versus 48.8781% for BLASST. By prompt tercile, C-gate pooled sparsity was
45.7945%, 45.0914%, and 44.4813%, while BLASST was 52.5970%, 52.1933%, and
49.6170%. This is a work-allocation mismatch, not evidence that C-gate's
query weights caused the accuracy loss.

The already completed scalar-history ablation was independently recalibrated
and reached 49.60% AIME sparsity, but scored 21/90 versus 22/90 for the
historical native C-gate. That result does not isolate query identity because
the recurrence, threshold, and deployed work all differ. It does show that
recalibration alone is not already a demonstrated solution.

## Frozen next arm

`cgate_v2_cti_recalibrated_r1` keeps the native C-gate implementation exactly:
beta 3, tau 2.5, gamma 0.65, first/reset weight 4, prior-completed-call
observation, native structural resets, current-tile initialization, ordinary
masked FA4 consumer, four-call reuse, no carry, and unchanged LLaDA sampling.
Only the threshold is selected independently by count-only calibration for
each task. Calibration uses the existing six development IDs, seed 42, no
scores or output properties, and at most eight candidate points. The closest
pooled physical sparsity to 50% is frozen before any accuracy request.

The first native panel is the prescribed focused cohort: AIME questions
01,02,03,04,06,08,12,13,16,19,24 with seeds 42/43/44 and HumanEval
0,27,64,68,99,110 with seed 42. Controls are fresh dense Flash, all-kept FA4,
BLASST-CTI, original V2-CTI, length-V2-CTI and historical native C-gated V2
only when their source/runtime identity is replay-qualified. If the focused
arm passes semantic and allocation gates, freeze a full AIME90/HumanEval164
panel decision before generation.

## Promotion and stop rules

- Preserve the historical native C-gate result as an under-target allocation
  reference; do not overwrite or retune it.
- Require native observer AST/RNG parity, exact all-kept replay, count
  conservation, and 48–52% calibration sparsity before scoring accuracy.
- Report per-request, prompt-tercile, current-KV, phase, layer/head and
  mandatory/optional work. Equal pooled sparsity is not treated as equal
  masks or equal trajectories.
- Do not promote a second formula from a negative recalibrated arm. A later
  mean-one query modulation candidate needs a separate amendment and must
  preserve first/reset protection.
- Do not infer speedup from sparse work, or noninferiority from a
  nonsignificant paired interval.

## Current blocker

On 2026-11-13 the host `nvidia-smi` call could not communicate with the NVIDIA
driver and the pinned PyTorch environment reported `cuda_available=False` and
zero devices. No reservation, calibration, model forward, or benchmark launch
was attempted. The CPU-only evidence and analysis are in
`results/llada_cgate_recalibration_20261113/attempt001/analysis.json`.
