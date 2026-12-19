# Gate 2D (D-081): calibration-free dynamic sparsity allocation (exploratory, exposed dev cohorts only)

Campaign directory for the Gate 2D overnight exploration (`Global_Supervisor/GATE2D_DYNAMIC_SPARSITY_HANDOFF.md`).
It asks whether a zero-calibration rule can move the per-request / per-layer / per-call attention budget of the
frozen `Stable-dLLM` allocator (`geo:2:disc=fast`, balanced `cap = 2k` intra-layer allocator, FP8 `fast_lse`
discovery, `r = 4` refresh cadence inherited from Yuhan's V31 cross-step reuse) to a better
`(accuracy, EffKV/canvas)` frontier than the fixed skip tiers `geo@97 / @95 / @90`.

Everything here is exploratory: exposed dev cohorts only, small n, no confirmation claim. Sealed and unseen Gate 2
material (RULER 64K / 128K, `ruler32k_unseen`, SDAR LongBench-v2 `le32k / gt32k`, GW-90K, AIME26, sealed reserves)
was never touched; `gate2d_common.sealed_guard` refuses those names.

| path | content |
|---|---|
| `protocol/gate2d_protocol.json`, `protocol/addendum_00N.json` | frozen protocol (cohorts, arms, tiers, accounting) and dated addenda (arm selection and queue changes, each written before the runs it governs) |
| `phase1/attempt002/<model>_<cohort>/<arm>/records.jsonl` | Phase 1: paired dense / all-kept vs fixed tiers `geo@97/95/90/85`, with step-by-step denoising traces and per-refresh spectra kept privately |
| `phase1/attempt001/ABORTED.md` | aborted first launch (shard-namespace collision with the smoke run; 1 record; unused) |
| `phase2_waveA/attempt001/` | Wave A screen of dynamic policies (SDAR / LLaDA / DG) |
| `phase2_waveB/attempt001/` | Wave B: survivors on broadened exposed cohorts (LLaDA LBv2 items 24-47, DG LBv2 strat60 items 24-59, DG GW-45K seed replicate) |
| `final_report/attempt001/` | `summary.md`, `phase1_report.md`, CSVs, receipt, privacy scan, GPU release verification, completion marker |
| `receipts/` | per-process binding receipts (git identity, kernel path, sampler observer, read-only check) |
| `reservation/attempt001/` | sanitized H100 lease markers |
| `private/`, `private_cache/` (mode 0700, gitignored) | token ids, completions, step arrays, refresh logs; `private_cache/` is purged at release |

## Cohorts (all exposed dev)

| model | cohort | n | context |
|---|---|---|---|
| SDAR-8B-Chat-b32 | RULER-32K dev26 (Gate 1.14 render) | 26 | ~30K |
| LLaDA2.2-mini | RULER-32K dev26 (Gate 1.8 render) | 26 | ~32K |
| LLaDA2.2-mini | LongBench-v2 `llada_seen395` length-stratified slice | 24 (+24 Wave B) | 10K-131K |
| DiffusionGemma-26B-A4B | LongBench-v2 `dg_lbv2_strat60` | 24 (+36 Wave B) | short / medium / long strata |
| DiffusionGemma-26B-A4B | GraphWalks GW-45K dev15 (+ seed-43 replicate) | 15 | ~45K |

## Arms (grammar: `experiments/gate2d_control.build`)

- `allkept_fa4`: matched dense consumer control (sparse route with every tile kept); `dense_piecewise` (DG only):
  native dense PIECEWISE path, no sparse route.
- `fix@NN`: frozen `geo:2:disc=fast` at skip tier NN% (bit-identical keep maps to the frozen policy).
- `mmx:<level>[:x]`: cross-layer minimax. After call 1 of canvas 1, a greedy water-filling over the per-layer Call-0
  minimax curves `lamcap@t` picks one discrete tier per layer so that the worst layer residual is minimal while the
  summed budget stays at or below that of `fix@<level>`; applied from the next scheduled refresh (no extra discovery).
  `:x` widens the tier set to 0.99 ... 0.85.
- `d2s:<indicator>:<calm>/<alert>`: cost-neutral Direction 2 switch. The tier is re-chosen only at scheduled
  refreshes, from whether the fragility indicator fired since the last refresh (`near_any`: an unaccepted row within
  10% relative of the native acceptance boundary).
- `<arm>:canary`: refresh support-shock gate. At each scheduled within-canvas refresh only the first GLOBAL layer
  re-runs discovery; the other layers re-run discovery only if more than half of the canary's kept support turned
  over (Jaccard < 0.5); otherwise they keep their current maps. A variant of the inherited cross-step-reuse
  progress clock (initial implementation by Yuhan), not a new method family.
- `<arm>:r8`: static control for `:canary` (within-canvas refresh every 8 calls instead of 4).

## Accounting

- `EffKV/call = (kept tiles + 0.25 x tiles scanned by discovery) / eligible tiles`; dense and all-kept count 1.0.
- `EffKV/canvas = N/C x EffKV/call`: attention work per committed canvas, which charges a policy for extra denoising calls.
- Item-paired bootstrap CIs (seed 20261219) against `fix@95`, `fix@90`, `fix@97` and `allkept_fa4`.
- All timings are audit-pass timings and are not speed claims; no clean timing pass was run.
