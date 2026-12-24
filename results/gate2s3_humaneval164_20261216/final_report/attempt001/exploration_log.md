# Gate 2S-3 exploration log (D-068)

> `previously_examined_short_context_stress_test`: chronological execution notes. No prompts, gold answers, token IDs or generated code.

## Acquisition

- The persistent H100 lease was requested at 2026-12-16T20:36:13Z but the GPU was occupied by a groupmate's
  workload (not the FastWAM workload covered by the preemption authorization), so it was protected and not touched.
  The acquisition watcher required two clean samples 60 s apart (97 busy samples) and took the
  lease at 2026-12-16T22:14:21Z. Lease hours count from acquisition only.

## Queue chronology (UTC, lease hours)

| UTC | event | step | rc | lease h |
|---|---|---|---:|---:|
| 2026-12-16T22:14:21Z | start | `s0_parity_sdar` |  | 0.001 |
| 2026-12-16T22:14:56Z | end | `s0_parity_sdar` | 0 | 0.011 |
| 2026-12-16T22:14:56Z | start | `s0_parity_llada` |  | 0.011 |
| 2026-12-16T22:16:01Z | end | `s0_parity_llada` | 0 | 0.029 |
| 2026-12-16T22:16:02Z | start | `s0_smoke_dg_piecewise` |  | 0.029 |
| 2026-12-16T22:19:15Z | end | `s0_smoke_dg_piecewise` | 0 | 0.082 |
| 2026-12-16T22:19:15Z | start | `s0_smoke_dg_full` |  | 0.082 |
| 2026-12-16T22:21:45Z | end | `s0_smoke_dg_full` | 0 | 0.124 |
| 2026-12-16T22:21:45Z | start | `s0_freeze` |  | 0.124 |
| 2026-12-16T22:21:48Z | end | `s0_freeze` | 0 | 0.125 |
| 2026-12-16T22:21:48Z | start | `s1_sdar` |  | 0.125 |
| 2026-12-17T02:05:04Z | end | `s1_sdar` | 0 | 3.846 |
| 2026-12-17T02:05:05Z | start | `s2_llada` |  | 3.846 |
| 2026-12-17T04:21:11Z | end | `s2_llada` | 0 | 6.115 |
| 2026-12-17T04:21:11Z | start | `s3a_dg_full` |  | 6.115 |
| 2026-12-17T04:26:33Z | end | `s3a_dg_full` | 0 | 6.204 |
| 2026-12-17T04:26:33Z | start | `s3b_dg_piecewise` |  | 6.204 |
| 2026-12-17T05:44:44Z | end | `s3b_dg_piecewise` | 0 | 7.507 |
| 2026-12-17T05:44:44Z | queue generation done | `` |  | 7.507 |
| 2026-12-17T05:44:44Z | start | `s4_release` |  | 7.507 |
| 2026-12-17T05:45:01Z | end | `s4_release` | 0 |  |

## Per-stage pacing and guards

- SDAR: 119 items timed, mean 112.3 s/item (16 arms, shared prefill), guard stops 0.
- LLaDA: 102 items timed, mean 79.4 s/item (16 arms, shared prefill), guard stops 0.
- DG FULL: 164 items timed, mean 1.1 s/item, guard stops 0.
- DG PIECEWISE: 164 items timed, mean 27.7 s/item, guard stops 0.

## Pre-registered deviations and notes

- **DG BLASST constant.** The handoff quoted `c50 = 9045.80`; the frozen Gate 1.15 fit gives
  `alpha·exp(0.5·beta) = 9042.07`. The frozen-formula value was used and both are recorded in the protocol.
- **DG output cap.** D-068 pins `cap = 8192`; Gate 1.13 used the native runner's 32768 (one item reached T = 8197
  there). The C4 sanity band was pre-registered as [93, 97] % for `dense_full_fix51994` and `geo@50` before freeze.
- **Reuse of Gate 2S-1 prefixes.** SDAR items 0..44 and LLaDA items 0..61 were merged read-only from Gate 2S-1 after
  item-0 bit-exact parity (Stage 0C and in-process); official re-score parity on the prefixes: SDAR
  True, LLaDA True.
- **Release before scoring.** The H100 was released by the queue immediately after Stage 3 (before any CPU sandbox
  scoring): verified at lease
  7.5081 h.
- **CPU scoring retry (tooling, not data).** The first `gate2s3_score.py score` run scored SDAR and LLaDA, then the
  DG step raised `ImportError` because `transformers.AutoTokenizer` was first resolved concurrently from the scoring
  threads (a lazy-import race). `AutoTokenizer` is now imported on the main thread before the pool; DG alone was then
  re-scored from the unchanged shards (0 token-digest mismatches). SDAR / LLaDA scores were not recomputed.
- DG dense control equality `dense_piecewise == dense_full_fix51994`: 164/
  164 items.
