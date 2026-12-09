# Gate 1 Pre-Flight and launch

The H100 operator panel sealed all 64 measurements under the private MPS lease.
Pre-Flight passed 36 selector and compatibility tests, including H100 Full-D
parity for contiguous and native paged KV. The four budget laws and refresh
clock passed 11 separate CPU tests.
[Pre-Flight receipt](../../microbench/attempt001/preflight_receipt.json) · [H100 measurements](../../microbench/attempt001/bvsa_microbench.csv)

At 128K, the isolated shortlist rerank took 198.409 µs at D=128 and
3,512.687 µs at D=512. Removing the extra B tiles saved 78.023 µs and
323.612 µs per call, respectively. The implemented dense-reference rerank
needs 19.27 and 21.65 calls to amortize these costs on the synthetic 128K
operators. This measures within-layer execution, with discovery listed
separately. It leaves the effect of native trajectories on request latency
open.
[Microbench summary](microbench_summary.csv)

Study 1A runs 24 cells sequentially on the same lease. A CPU-only watcher
independently decodes, rescores and pairs complete cells. The first three
RULER4K cells used the sealed 95%-target quota parameter, which is 95.892%.
The selector budget is uniform per unit and includes a one-optional-tile
floor. This execution refreshes at call indices 0, 4, 8 and so on within
each canvas and resets support at the next canvas.
[Frozen Study 1A matrix](../../study1a_value/attempt001/matrix_protocol.json)

| Arm | Prompts | Official equal-task score | Physical skip | N | C | N/C | Clean mean W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact Mass @ B | 130 | 70.9362 | 94.9611% | 1,301 | 319 | 4.0784 | 2.2236 s |
| Exact Mass @ 2B | 130 | 80.2823 | 91.6850% | 1,160 | 317 | 3.6593 | 2.1119 s |
| Value-Norm Mass | 130 | 74.6669 | 94.9725% | 1,265 | 318 | 3.9780 | 2.3005 s |

Exact Mass @ 2B gained 9.35 points, with paired 95% CI [5.76, 13.04]
from 10,000 draws stratified by task. All 260 clean timings had zero captures
and compiles. The achieved skip gap is 3.2761 percentage points.
[Independent control audit](../../study1a_value/attempt001/checkpoints/ruler4k_s95_controls/matrix.csv) · [Paired comparison](../../study1a_value/attempt001/checkpoints/ruler4k_s95_controls/paired_comparisons.json)

Value-Norm Mass gained 3.73 points versus Exact Mass @ B, paired 95% CI
[0.74, 6.80], at a +0.0114 pp skip gap. Its mean clean W was 1.0346×
Exact Mass @ B, paired 95% CI [1.0004, 1.0679]. It scored 5.62 points
below Exact Mass @ 2B, paired 95% CI [−8.77, −2.95]. All 130 value-norm
clean replays had zero captures and compiles.
[Independent value-norm audit](../../study1a_value/attempt001/checkpoints/ruler4k_s95_value_norm/matrix.csv) · [Paired value-norm comparisons](../../study1a_value/attempt001/checkpoints/ruler4k_s95_value_norm/paired_comparisons.json)

The 97% RULER4K operating point can retain only one optional KV64 tile per
unit under the sealed quota. With the two-tile optional length floor, the
maximal skip is 95.5224% including the mandatory canvas tile. Layer and head
allocation have no redistribution capacity at the bounded B=1 quota.
[Geometry calculation](../../study1b_budgets/attempt001/ruler4k_geometry_bound.json)

The RULER32K development slice uses 26 prompts from a sealed, previously
executed 130-prompt TraDo panel. The LLaDA tokenizer renders these prompts
at 30,301–33,826 tokens. The planned memory-safe staging capacity is
34,048 tokens, or 1.30 GiB for BF16 K/V across 20 layers. The Gate 3
readiness audit verified source and package availability without a model launch.
[Development cohort binding](../../study1d_freeze/attempt001/ruler32k_exposed_cohort.json) · [KV staging capacity](../../study1d_freeze/attempt001/ruler32k_capacity_receipt.json) · [Gate 3 readiness](gate3_readiness.md)

These are Pre-Flight and launch records. Studies 1B–1D, candidate freeze,
and final H100 release depend on completion and audit of Study 1A. The
workspace exposes a read-only Git directory, so source identity is recorded
by SHA-256.
