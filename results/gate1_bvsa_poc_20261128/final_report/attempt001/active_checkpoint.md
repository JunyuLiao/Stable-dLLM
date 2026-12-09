# Gate 1 active checkpoint

Study 1A is active at source base `e182b410` on `multi-models`.
The first four 130-request RULER4K cells are independently verified.
The audited run identifiers, scores, achieved skip, native trajectory
counts, output lengths and clean timing are in the checkpoint matrix.
[Verified cells](../../study1a_value/attempt001/checkpoints/ruler4k_s95_shortlist_alpha0/matrix.csv) · [Paired intervals](../../study1a_value/attempt001/checkpoints/ruler4k_s95_shortlist_alpha0/paired_comparisons.json)

The lease holder and matrix worker are active. The holder checks health
every 15 minutes. The CPU watcher runs `audit_matrix.py` after all 24
cell receipts appear and writes `study1a_value/attempt001/audit/`.
The continuation watcher validates the decision and then runs only the
three eligible count-only length calibration points under the same lease.
Its output is `study1b_budgets/attempt001/length_calibration/`.
[Reservation](../../reservation/attempt001/lease.json) · [Matrix protocol](../../study1a_value/attempt001/matrix_protocol.json) · [Calibration protocol](../../study1b_budgets/attempt001/count_calibration_protocol_revision002.json)

The calibration protocol uses the sealed 26-prompt RULER4K calibration
split and a 26-prompt, length-stratified LiveCodeBench code cohort disjoint
from HumanEval. The code loader read prompts, identifiers and optional
starter code. The calibration workers use counted physical work.
[Calibrating data binding](../../study1b_budgets/attempt001/calibration_input_receipt.json)

Native evaluation of the four budget axes and the refresh sweep remain
pending. The phase policy and native unmask observer have CPU fixtures.
The bounded head allocation supports Exact Mass and Value-Norm Mass.
If the Full-D shortlist wins Study 1A, its bounded variable-quota
reranker still needs paged/contiguous parity before that head arm can run.
DiffusionGemma selector integration has operator parity and still needs
native smoke qualification. The candidate freeze, cross-model scoreboard,
and H100 release verification depend on the experimental exit criteria.

The operator panel found higher held FA4 latency for both skew patterns
at equal pooled tile counts. Bounded-head penalties were 2.03–19.67 µs
for D=128 and 5.12–26.72 µs for D=512 over 4K–128K. The unbounded
128K penalties reached 230.55 µs at D=128 and 1,003.61 µs at D=512.
These distributions came from synthetic states and test support maps.
[Microbench summary](microbench_summary.csv) · [Pre-Flight receipt](../../microbench/attempt001/preflight_receipt.json)
