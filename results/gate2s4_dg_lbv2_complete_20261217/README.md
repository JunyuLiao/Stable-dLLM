# gate2s4_dg_lbv2_complete_20261217

Gate 2S-4 (D-070) completes the DiffusionGemma-26B-A4B LongBench-v2 `dg_lbv2_strat60` panel across 15 arms:

- 60/60 audit for 14 arms;
- clean locked-clock 1755 MHz live B=1 `W` / `S` timing on the pre-registered first 30 items for 5 arms;
- same-FA4-backend 5-GLOBAL H100 E2E timing on real LBv2 keep maps.

The panel itself was guard-stopped in Gate 2S-2 (`results/gate2s2_dg_fair_sota_20261216`). The cohort is labeled
`previously_examined_stratified_60`: 20 short / 20 medium / 20 long items, interleaved, `enable_thinking=True`, cap
8192. Read `summary.md` first. The mechanical criteria are in `final_report/attempt001/go_no_go.json`, and the
incident log is in `final_report/attempt001/exploration_log.md`.

Layout:

- `cohorts/cohort_binding.json`: read-only binding of the Gate 2S-2 private cohort (digest, order, strata).
- `stage0/`: the Gate 2S-2 prefix verification, the item-0 parity / SOTA smoke, and the Stage 4 code preflight
  (placeholder SOTA schedules, debugging only, not reported).
- `protocol/gate2s4_protocol.json`: the frozen protocol.
- Per-request public records (no prompts, gold, token IDs or text):
  - `stage1_inhouse/`: items 41..59, 4 in-house arms;
  - `stage2_clean30/`: FULL and PIECEWISE clean passes;
  - `stage3_sota/`: 9 SOTA arms, items 0..59.
- `merged/attempt001/`: Gate 2S-2 public records (dense 0..59, in-house 0..40) plus this study's records, each
  tagged with `source_gate`.
- `stage4_e2e/attempt001/`: 5-GLOBAL E2E timing.
- `receipts/`: per-process receipts. `reservation/`: lease and release markers.
- `final_report/attempt001/`: tables, statistics and receipts.
- `private/`: mode 0700 and gitignored (output ids, scores, logs).

Code: `experiments/gate2s4_{common,cohorts,dg_runner,protocol,merge,e2e,release,report}.py` and
`tests/test_gate2s4.py`. The Gate 2S-2 live runtime and E2E bench are reused unchanged through a run-time re-bound
namespace.
