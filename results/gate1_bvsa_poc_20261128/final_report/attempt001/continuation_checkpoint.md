# Gate 1 continuation checkpoint

The original H100 lease is healthy. Its owner, keeper, and private MPS
server matched their recorded process identities. The continuation
retains one compute worker at a time. The holder runs its 15-minute
health checks. The latest device check reported zero aggregate corrected
and uncorrected ECC errors.
[Lease](../../reservation/attempt001/lease.json)

## Step 1

The dense-reference and shortlist-reference LOTO selectors use the exact
softmax-renormalization formula, relative to the output norm, with BF16
conditional value aggregation and FP32 scoring. The original omission
formula remains available to the original selector. The two LOTO variants
passed 24 tests on the reserved H100, including CPU formula checks and
GPU/Torch parity at D=128 and D=512. The self-reference selector calls
the existing FA4 sparse consumer over the shortlist plus mandatory tile,
then renormalizes masses over that support.
[Frozen matrix](../../study1a_value/attempt002/matrix_protocol.json) · [Pytest receipt](../../study1a_value/attempt002/pytest_receipt.json)

The first 130-prompt RULER4K LOTO cell independently rescored to 67.5254,
at 94.9697% physical skip with pooled N/C 4.3123 and mean clean W 2.3792 s.
All 130 clean replays had zero captures and compiles. At a −0.0245-point
skip gap versus the sealed ordinary shortlist with α=0.3, LOTO lost 6.72
points with paired 95% CI [−11.50, −2.00]. The six-cell selector choice
depends on the remaining runs.
[Independent LOTO checkpoint](../../study1a_value/attempt002/checkpoints/ruler4k_s95_loto/checkpoint.json)

## Attention-Sink & Previous-Canvas Anchor Verdict

In the first dense-reference LOTO cell, Tile 0 retention was 90.53% on even
and 91.01% on odd boundaries. The ordinary α=0.3 shortlist retained it on
84.17% and 86.59% of the same head-layer refresh states. Exact Mass @ B
retained it on 88.12% and 89.00%. Previous-tile retention was 79.36% on even
and 51.17% on odd boundaries for LOTO, against 79.31% and 51.08% for the
ordinary shortlist. Counts use 79,040 even and 68,160 odd head-layer
refresh units. The controls are counterfactual maps on the LOTO states.
The equal-budget native anchor counterfactuals are still pending.
[Anchor counts from the first cell](../../study1a_value/attempt002/checkpoints/ruler4k_s95_loto/checkpoint.json)

## Steps 2–5

The repaired allocation and anchor tests passed all 29 cases. Step 2 is
queued behind the complete Step 1 audit. It runs native qualification,
then count-only calibration and the repaired allocations and anchor arms.
The combined conditional anchor gives Tile 0 priority when both triggers
fire. The count-calibration criteria and physical-work gates are frozen.
The phase arm selects between two quotas in the existing native harness.
Serving-graph performance for those tiers remains unverified.
[Step 2 protocol and pytest hash](../../study1b_budgets/attempt002/continuation_protocol.json)

The refresh queue advances only after the Study 1B bars. The exposed
RULER32K input binding and paged LOTO transfer are staged for later
native qualification. The final candidate, cross-model comparisons,
Gate 1 scorecard, and device release are pending.
[Transfer binding](../../study1d_freeze/attempt001/transfer_contract.md) · [Gate 3 readiness](gate3_readiness.md)
