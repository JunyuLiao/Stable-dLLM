# Gate 2A-1 (D-060): LongBench-v2 primary confirmation on the frozen Gate 3 serving stack

**Verdict: mechanical NO-GO.** C1, C2 and C5 pass. C3 and C4 fail:

- **C3** fails only on completeness. The previously examined LLaDA cohort reached 388 of 395 items before the
  pre-registered 8.25 h stop. Every other C3 component passes on the 496 items that ran.
- **C4** fails only on the SDAR live B = 1 S/N clause. `geo@95` S/N is 1.058× `allkept_fa4`. Every CUDA-graphed
  E2E cell, the LLaDA live clause, MoE hygiene and the capture checks pass.

The verdict comes from `go_no_go.json`, which is computed mechanically from the frozen protocol
`protocol/gate2a1_protocol.json`.

Method under test: `geo:2:disc=fast` = Frozen Primal `R1-Geo(B) + fast_lse` with `FoldLists / FoldedSparse`. Refresh
is r = 4, inherited from Yuhan's V31 cross-step reuse. The Gate 3 kernels `fast_lse` and `select_principled_fast` are
bitwise equal to the frozen `gate1_13` kernels. The arms are named `geo@90` / `geo@95` for target skip 0.90 / 0.95.
SOTA implementations are the faithful Gate 1.15 ports in `experiments/gate1_15_sota.py`, with an exact FP32
consumer.

## Run facts

- **Branch and commits** (`multi-models`, local only, nothing pushed):
  - Stage 0A governance docs: `7b3dda663`.
  - Code and tests: `70971f659`, then `6e555f754`. The protocol was frozen at `6e555f754`.
  - Closeout code: `b4148e6f3`.
  - Public report, plus a Stage 3 runtime-import fix: the commit that adds this file.
- **Code identity of the runs.** The runner, common module and E2E wrapper are byte-identical between `6e555f754`
  and `b4148e6f3`; Stages 1-2 ran that code. The working tree was dirty only in pre-existing, unrelated
  documentation.
  - Stage 3 live SDAR timing and both E2E suites ran at `b4148e6f3`.
  - The LLaDA live-timing rerun used the runtime-only import fix described in `exploration_log.md`.
- **Lease.** One H100 lease (MPS, exclusive process), 2026-12-12T19:47:21Z to 2026-12-13T04:28:13Z, **8.68 GPU-h**.
  That is inside the 9.5 h soft cutoff and the 10.5 h hard cap.
- **Release.** Clocks were reset and verified (`clock_reset.json`, idle samples 1980 MHz). Release was verified
  (`gpu_release_verification.json`: Default, 0 MiB, 0 compute clients, 0 uncorrected ECC).
- **Freeze order.** The protocol was frozen at 2026-12-12T20:17:44Z (lease 0.51 h). That is before the first
  LongBench-v2 binding at 20:18:25Z.
- **Pre-freeze material.** Calibration, probes and gputests used only exposed RULER dev cohorts. The cohort
  preparation before the freeze was label-free.
- **Sealed reserves.** Every Gate 2 reserve stayed sealed: RULER 32K / 128K / 4K seed 20261215, DG GW-45K parents
  n = 31 and DG GW-90K BFS n = 26.
- **Read-only paths unchanged.** `git diff` is empty for `gate1_11_kernels.py`, `gate1_13_kernels.py`,
  `gate3_kernels.py`, `gate3_dg_consumer.py`, `gate1_15_sota.py`, `Global_Supervisor/` and
  `sealed_cohort_inventory.json`.
- **Protocol.** Official LongBench-v2 0-shot template and middle truncation, with prompt ≤ window − 128 − 32.
  - That gives SDAR 32,608 and LLaDA 130,912 tokens.
  - `max_new_tokens` = 128.
  - Native greedy decoding; this deviates from `pred.py`'s temperature 0.1 and is disclosed.
  - Official `pred.py::extract_answer` scorer, strict and uncompensated.
- **Statistics.** Item-paired bootstrap with 10,000 draws (seed 20261212), exact McNemar, and Holm over the primary
  family (12 tests). Each secondary cohort is its own Holm family.

## Cohorts

| cohort | model | n run / planned | prior exposure | notes |
|---|---|---|---|---|
| `sdar_le32k` (primary) | SDAR-8B-Chat-b32 | 116 / 116 | 0 / 503 for SDAR | 0 truncated, max 31,848 prompt tokens; all `short` |
| `llada_long108` = unseen_108 (primary) | LLaDA2.2-mini | 108 / 108 | 0 overlap with the 395 of 20261104 | all middle-truncated to 130,912 |
| `llada_seen395` = previously_examined_395 | LLaDA2.2-mini | **388 / 395** | examined in 20261104 | seeded order; 7 items not run (8.25 h stop) |
| `llada_full503` | LLaDA2.2-mini | **496 / 503** | mixed | union of the two rows above, never blended into the unseen claim |
| `sdar_gt32k`, C1 slice (stretch) | — | not run | — | Stage 2C gate (< 7.5 h after 2B) not met |

## Headline accuracy and sparsity

Accuracy is in %. Skip is the eligible-tile-weighted physical skip over every denoising layer call. N is the number
of denoising calls per item. Full tables are in `summary_tables.md` and the CSVs.

**SDAR-8B-Chat-b32, unseen ≤ 32K (n = 116)**

| arm | acc | skip | N |
|---|---|---|---|
| `native_dense` | 43.97 | 0 | 5.17 |
| `allkept_fa4` | 44.83 | 0 | 5.17 |
| `em:2` | 43.97 | 0.9004 | 5.19 |
| `geo@90` | 44.83 | 0.8988 | 5.01 |
| `geo@95` | **43.97** | **0.9488** | 5.00 |
| `sota:allkept_exact` | 42.24 | 0 | 5.16 |
| `sota:blasst@cal95` | 41.38 | **0** (no K tile skipped) | 5.57 |
| `sota:risa@match` (best matched SOTA) | **49.14** | 0.7034 | 4.59 |
| `sota:mage@match` | 44.83 | 0.7562 | 6.73 |
| `sota:flashblock_sparsed@match` | 37.07 | 0.8671 | 11.63 |
| `sota:step_dllm@match` | 31.03 (24 unparsed) | 0.7293 | 6.92 |
| `sota:sparse_d@match` | 16.38 (67 unparsed) | 0.8598 | 10.42 |

- `geo@95` vs `allkept_fa4`: −0.86 pp, 95 % CI [−4.31, +2.59]. The one-sided lower bound is −4.31, so a −3 pp
  noninferiority bound is **not** established at the one-sided level. The handoff criterion uses the point estimate.
- `geo@90` vs `allkept_fa4`: 0.00 pp, CI [−3.45, +3.45].
- `geo@95` vs `sota:risa@match`: −5.17 pp, CI [−11.21, +0.86], McNemar p = 0.146, Holm p = 0.876. RISA at its
  sparsest setting is **more accurate** at lower skip (0.70). It counts as "within noise" only because the CI upper
  bound crosses 0. Treat this as an open signal, not a tie.
- Nominal-95 SOTAs are within ±2 pp of the in-house dense controls, except `step_dllm@nom95` (40.5); see
  `summary_tables.md`. Their physical skip on LongBench-v2 is only 0.49-0.70.

**LLaDA2.2-mini, unseen_108 (n = 108, 128K middle-truncated)**

Every arm is near chance: 25 % for 4-way multiple choice, with 10-22 unparsed outputs per arm. This cohort therefore
has very little power to separate methods.

| arm | acc | skip | N |
|---|---|---|---|
| `native_dense` | 25.00 | 0 | 19.96 |
| `allkept_fa4` | 24.07 | 0 | 18.05 |
| `em:2` | 26.85 | 0.8998 | 12.32 |
| `geo@90` | 25.93 | 0.8998 | 14.13 |
| `geo@95` | **26.85** | **0.9497** | 14.04 |
| `sota:blasst@cal95` | 25.93 | **0** | 16.40 |
| `sota:risa@match` / `sota:flashblock_sparsed@match` | 25.93 / 25.93 | 0.8262 / 0.9121 | 14.44 / 33.00 |
| `sota:sparse_d@match` / `mage@match` / `step_dllm@match` | 24.07 / 24.07 / 21.30 | 0.9174 / 0.8497 / 0.7044 | 34.14 / 17.09 / 7.63 |

- `geo@95` vs `allkept_fa4`: +2.78 pp, CI [0.00, +6.48]. `geo@90` vs `allkept_fa4`: +1.85 pp, CI [−1.85, +5.56].
- `geo@95` and `geo@90` Pareto-dominate every matched SOTA (accuracy and physical skip both ≥).

**LLaDA2.2-mini, previously_examined_395 (388 run) and full_503 (496 run)**

| arm | seen (388) acc | full (496) acc | full skip |
|---|---|---|---|
| `native_dense` | 31.44 | 30.04 | 0 |
| `allkept_fa4` | 33.25 | 31.25 | 0 |
| `em:2` | 33.51 | 32.06 | 0.8999 |
| `geo@90` | 33.25 | 31.65 | 0.8998 |
| `geo@95` | 32.22 | 31.05 | 0.9496 |

- On full (496), `geo@90` vs `allkept_fa4` is +0.40 pp, CI [−1.61, +2.42]. The CI lower bound is above −2.0.
- On full (496), `geo@95` vs `allkept_fa4` is −0.20 pp, CI [−2.42, +2.02]. The CI lower bound is below −2.0, but the
  pre-registered alternative clause is met: point ≥ −1.5 pp, with the unseen_108 point at +2.78 ≥ −3.0.
- The sparse arms stop earlier: cap hits are 77-91 of 496, against 130-133 for the dense arms, and N is 12.6-14.7
  against 20.4-21.0. This is a trajectory effect and is **not** counted as speed.

## Clean timing (Stage 3, SM clocks locked at 1755 MHz, audit off, 0 timed captures)

**Live B = 1 generation** (16 items: 2 warm-up + 14 timed). Timed outputs equal the audit-pass digests on 84 / 84
spans per model.

| model | `geo@95` / `allkept_fa4` S/N | `geo@95` / `native_dense` S/N | W (median, every arm) | prefill share of W |
|---|---|---|---|---|
| SDAR ≤ 32K | **1.058 (slower)** | 1.185 | 3.34-3.46 s | ~2.84 s |
| LLaDA 128K | **0.906** | 1.086 | 41.6-42.2 s | ~40.1 s |

At B = 1 with N ≈ 5 calls per request (SDAR), the eager sparse route does not beat the dense consumers. Request time
W is dominated by the shared prefill on both models.

**CUDA-graphed full-model E2E step** (frozen Gate 3 suite), using real LongBench-v2 keep maps of the first 16 cohort
items and the measured rates: SDAR f = 0.369, N/C = 3.69; LLaDA f = 0.318, N/C = 5.88. Columns are `primal@95`
(= `geo@95`) speedup vs SplitDenseFused dense, and the step ratio vs EM@2B with its 95 % CI.

| model | config | maps | speedup vs dense | ratio vs EM@2B [CI] |
|---|---|---|---|---|
| SDAR | 1×32K | real | 1.060 | 0.994 [0.994, 0.997] |
| SDAR | 4×32K | real | **1.280** | **0.884** [0.883, 0.895] |
| SDAR | 8×32K | real | **1.456** | **0.791** [0.788, 0.800] |
| LLaDA | 1×128K | real | 1.116 | 0.974 [0.969, 0.977] |
| LLaDA | 4×128K | real | **1.333** | **0.865** [0.864, 0.882] |
| LLaDA | 8×64K | synthetic Primal-budget maps | 1.337 | 0.859 [0.858, 0.870] |

The exact per-row CIs are in `clean_timing_longbenchv2.csv`. Hygiene: LLaDA pinned-MoE residual drift is 0.074 %,
within the 0.5 % limit. Native routing differs by 4.6 %, as in Gate 3, so the pinned value is the reference. The SDAR
RMSNorm pin was active everywhere, and E2E parity was bitwise for both models.

## Mechanical criteria (`go_no_go.json`)

| criterion | status | what decides it |
|---|---|---|
| C1 freeze / integrity / privacy / release | PASS | freeze before the first LongBench binding; 0 overlap; unit tests; RMSNorm pin; Gate 3 parity; 0 timed captures; read-only paths unchanged; 0 privacy findings; clocks reset; release verified |
| C2 SDAR unseen ≤ 32K | PASS | complete; `geo@90` vs `allkept_fa4` 0.00 pp ≥ −3; `geo@95` skip 0.9488 ≥ 0.90; `geo@95` within noise of `em:2` and of every matched SOTA (RISA only via a CI upper bound of +0.86) |
| C3 LLaDA unseen_108 + full_503 | **FAIL** | seen395 incomplete (388 / 395). Noninferiority on full (496), skip 0.9496 and Pareto dominance on unseen_108 all pass |
| C4 timing | **FAIL** | SDAR live B = 1 `geo@95` S/N is 1.058× `allkept_fa4`. E2E rows SDAR 4×32K / 8×32K and LLaDA 4×128K pass, LLaDA live passes (0.906), hygiene passes |
| C5 artifacts | PASS | every handoff file is present |

## Disclosures

- **Matched SOTAs are capped.** All five selecting SOTAs stay below `geo@95`'s physical skip even at their sparsest
  setting (`max_sparse_1tile`). The Stage 0C calibration was on exposed RULER-32K dev, n = 8.
  - RISA is flagged `capped_by_method_minimum_reads`; the other four are `capped_by_dense_calls`.
  - On LongBench-v2 their skip is 0.70-0.87 (SDAR) and 0.70-0.92 (LLaDA), so "@match" is not equal skip.
- **BLASST skips 0 % of K tiles.**
  - The calibrated thresholds are c = 12,448.92 for SDAR (Alg. 2 refit on exposed dev) and c = 6,589.92 for LLaDA
    (Gate 1.15).
  - At those thresholds BLASST skips 0 % of the physical K tiles on both models.
  - Its row is reported as an accuracy control, not a sparse competitor.
- **`sota:allkept_exact` is the exact FP32 consumer.** It counts every layer call as a dense call
  (dense-call fraction 1.0).
- **The SOTA routes receive `prompt_len` for both models.** Gate 1.15 passed `None` for SDAR.
- **Best matched SOTA, LLaDA tie.** On LLaDA unseen_108, `risa@match` and `flashblock_sparsed@match` tie at 25.93 %.
  The pre-registered "best matched SOTA" key breaks the tie by name and picks `risa@match`.
- **S, W and S/N in the accuracy tables are from the instrumented audit pass.** Only the Stage 3 tables are clean
  timing.
- **Discarded compiling spans in SDAR live timing.**
  - 5 timed-item spans hit a first-time compile or capture. They were discarded and replayed, a rule fixed in the
    code before the run.
  - 11 more were discarded during warm-up.
  - Every accepted timed span has 0 compile / capture deltas. LLaDA discarded 6, all during warm-up.
- **Failed attempts are retained.** These are the LLaDA live-timing attempt 1, four failed Stage 0 probe directories,
  the first SDAR gputest and the
  first execution plan; see `exploration_log.md`.

## Files

- `summary.md`: one-page digest.
- `summary_tables.md`: every arm, paired statistics and timing.
- `go_no_go.json`, `paired_stats.json`, `cohort_summaries.json`.
- CSVs: `sdar_unseen_le32k.csv`, `llada_unseen_108.csv`, `llada_seen_395.csv`, `llada_full_503.csv`,
  `clean_timing_longbenchv2.csv`.
- `sota_calibration_frozen.json`, `timing_summary.json`.
- `exploration_log.md`, `privacy_scan.json`, `clock_reset.json`, `gpu_release_verification.json`, `receipt.json`,
  `final_complete.json`.
- Per-arm sanitized records (item keys, counts, digests and accounting only): `../../stage1_sdar/attempt001/<arm>/`,
  `../../stage2_llada/attempt001/{unseen108,seen395}/<arm>/`, `../../stage3_timing/attempt001/`.
- Protocol and cohort manifest: `../../protocol/gate2a1_protocol.json`, `../../cohorts/cohort_manifest.json`.
