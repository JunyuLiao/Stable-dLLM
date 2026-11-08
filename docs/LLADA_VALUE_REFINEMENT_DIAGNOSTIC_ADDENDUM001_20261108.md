# Additional actual-policy count matching

The frozen native campaign and all thresholds remain unchanged. To answer
the user's equal-work mask question more directly, supplement its ranking
controls with `scripts/llada_refinement_count_diagnostic.py`, operating only
on the same six-question private captures. No model forward or GPU computation.

For each saved identical Q/K/V state and each layer/head, fix the target tile
count to the actual frozen BLASST-CTI mask. Evaluate actual preserve-mass V2,
retained-state V2 and full-D128-value V2 over31log-spaced thresholds1e-8..1e3,
plus native tau,zero and1e8. Choose smallest absolute count difference, then
smallest log-distance from native tau. Selection never examines output error,
correctness, parseability or generated length. Report unreachable cardinality
and exact-match coverage, then full-dimensional error/mass/overlap on matches.

Per-head diagnostic thresholds isolate allocation from mask identity; they
are not a deployable calibrated native policy. Padded rows and current support
remain fixed. The small dense-trajectory cohort and exact-match subset cannot
establish universal superiority or final task accuracy. Report both methods'
wins and losses. Inputs/tensors remain private; new sanitized records, source
hashes and completion markers go to a new diagnostic leaf. This CPU analysis
may run while the sole H100 worker continues its frozen full benchmarks.
