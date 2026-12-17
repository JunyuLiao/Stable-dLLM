# Gate 2M (D-072) exploration log

Chronological, UTC 2026-12-17. Lease clock = hours since the H100 reservation started (21:23:21Z).

## Stage 0 (CPU, before the lease)

- Stage 0A: committed only the 3 Supervisor documents (`a205f436e`); `Global_Supervisor/` read-only afterwards.
- Stage 0B: wrote `experiments/gate2m_{common,diag,ablation,runner,dg,report}.py` and `tests/test_gate2m.py`.
  - The β = 1 (`ablate_rel_r1`) form does not exist in the frozen `gate1_13_kernels.FORMS`; `gate2m_ablation`
    carries a launch-for-launch replica of `select_principled` with an explicit β plus an FP64 reference. Both were
    checked against the frozen reference for β ∈ {0, 0.25, 0.5, 0.75}.
  - `geo_full` reuses the frozen selector call bit-for-bit (CPU test on synthetic inputs).
- Unit tests: 33 CPU + 3 CUDA tests pass. Base `python3` saw CUDA, so the 3 CUDA tests ran for about 10 s on the
  idle H100 before the lease (Default mode, 0 MiB, no peer process). Disclosed in `stage0/unit_tests.json`.
- Stage 0C: `m1_dense_seed_dilution.csv`, built from the public Gate 2S-1 / 2S-2 final CSVs only. The DG GW-90K row
  has no SOTA arms, so its SOTA dense shares are projected (labelled `projected`).
- Protocol frozen at `3c254387b` (code commit `f3226a9f3`).
- Design choice: execution is model-major (SDAR M1→M4, then LLaDA, then DG). This avoids redundant model loads and
  is documented in the protocol.

## Lease and smokes

- 21:22–21:23Z: acquisition watcher (2 idle samples, 60 s apart) → lease held, with the 15-min health monitor and
  the release watchdog (graceful request at 3.55 h, own-worker SIGTERM at 3.65 h, release + `-rgc`).
- The first detached launch exited silently, with an empty log. A foreground rerun showed that the binding receipt
  carried host paths. Fixed with `scrub_paths`, and later launches use the harness background runner.
- SDAR smoke (1 item / stage, 2 M2A steps): all stages ran. `geo_full` = `geo_frozen_ref` = M2B
  `geo:2:disc=fast@95`, with the same output sha, N 39 and C 2. The RMSNorm pin receipt is active.
- LLaDA smoke: the first attempt failed because `DenseObserver` lacked an `arm` name (Gate 1.8 install contract);
  fixed. On the rerun everything ran and parity holds (sha / N / C identical).
- Smoke findings → protocol `addendum_001.json` (the frozen protocol is unchanged):
  1. At LLaDA Call 0 the four SOTA arms are exactly dense (Rmax = 0) and agree with each other. They still differ
     from native SDPA by 2 borderline accepts near p = 0.5, so two all-kept controls (`allkept_fa4`,
     `sota:allkept_exact`) were added to M2A / M2B on all 3 models. They expose this dense-kernel numerics floor.
  2. The M3 records labelled `t` with the 1-based call. Fixed to `t = call − 1`; the selected states were already
     the protocol's.
- With the lease held, the CUDA unit tests are refused direct device access (`EXCLUSIVE_PROCESS`), as intended.
- Smoke observation: SDAR places ≈ 0 attention mass on token 0 (its tile-0 mass sits on tokens 1–63), while
  LLaDA has a token-0 sink at some layers. This is an architecture difference, quantified in the full M3 BOS
  profile (LLaDA p_bos p90 0.29 over all layers).

## Full runs

- SDAR full run, started 21:30Z: M1 5/5 (42 s), M2 13/13 for 8 arms + dense (575 s), M3 5/5 (40 s).
- SDAR M4 hit a CUDA OOM at item 22 (0.516 h): peak allocated memory grew 29.5 → 67 GB across items. Cause: route /
  probe reference cycles kept each run's policy buffers and FP8 key cache alive, and Python's generational GC rarely
  collects them. 244 records (22 items × 11 arms + 2) were appended before the crash and are kept (append-only,
  per completed arm).
- The queue had already started LLaDA (2 M1 items done). I stopped my own queue and LLaDA worker through the
  harness task stop (process-group termination; the exact signal is not recorded). The lease and MPS server stayed
  healthy (keeper + MPS server only). Added `release_gpu()` (`gc.collect()` + `empty_cache()`) after every run,
  M2A item and observer item, and requeued: SDAR M4 resume → LLaDA (resume) → DG smoke → DG full.
  This keeps the M4-DG gate after SDAR + LLaDA M4.
- After the fix, allocated memory stays at 19.8 GB after every run (peak about 21 GB).
- Item 22 `geo_full` ran in the first process and `geo_frozen_ref` in the resumed one, so this pair also checks
  parity across processes (RMSNorm pin).
- SDAR M4 resume done at 0.574 h. 11 arms × 26/26; `geo_full` ≡ `geo_frozen_ref` on 26/26 items (sha, N, C).
- LLaDA full run (M1 5/5, M2 13/13 × 9, M3 5/5, M4 11 × 26/26) done at 0.881 h; parity 26/26 bit-exact.
- First DG smoke (22:16Z) stopped on my guard `frozen sampler observer not installed`: the inherited Worker installs
  the fresh-sampler observer only for its cgate arm. Gate 2M now installs it once per process, before any arm.
  No records were written. Second smoke (22:20Z, lease 0.951 h) passed:
  - M1 had 29 states over canvases 1/2/4/8.
  - M2A forced replays reproduced the dense trajectory for all 5 arms (8 states each).
  - `allkept_fa4` matched dense exactly at every state; `sota:allkept_exact` differed by 1 borderline accept.
  - M3 and M4-DG ran on 1 item.
- All DG smoke arms scored 0 with T = 2048: with thinking enabled, the 2048 diagnostic cap is too short to reach an
  answer. The protocol gives no M4-DG cap, so M4-DG uses the native production limit of 32768
  (`MAX_OUTPUT`, as in Gate 3 / Gate 2S-2). I stopped the first full DG process (default 2048) with SIGTERM during
  its vLLM build, before any record (lease 1.05 h), and relaunched it with `--m4dg-max-tokens 32768`.
  Recorded in addendum 002.
- DG full run (22:27Z; build 129 s):
  - M1 3/3 (17 s), M2 3/3 × 8 arms + dense (414 s, every forced replay reproduces dense), M3 3/3 (23 s).
  - M4-DG started at 1.223 h, under the 2.4 h start gate, and runs item-major (5 arms per item) with the 3.15 h
    item-boundary guard.
- Report fix (CPU): the M2B closed-loop rows stored the CI as `delta_ci_lo/hi` while the table helper read
  `delta_vs_dense_ci_lo/hi`, so the CIs would have printed as "–". Renamed to `delta_vs_dense_ci_lo/hi`; the
  CPU tests still pass (33/33).
- Privacy scan pre-check: the 1 finding was the reservation tool's advisory-lock path in
  `reservation/attempt001/lease.json`, which earlier gates committed as is. That file is read by the tool while the
  lease is held, so it stays untouched until release. `gate2m_release.py` then keeps each original marker in
  `reservation/attempt001/private/` (0700) and leaves a path-scrubbed public copy.
- M4-DG: 15/15 items × 5 arms, with no guard stop. Stage time 2650 s; done at 1.959 h (rc 0). Every record has
  `max_tokens = 32768`.

## Release and Stage 5

- 23:21Z, lease 1.964 h, immediately after the DG worker exited (only the keeper and the MPS server remained):
  `gate2m_release.py release`.
  - `-rgc` returned 0 (clocks were never locked in this gate).
  - Graceful lease release: compute mode restored to Default; 0 MiB, 0%, 0 compute apps, 0 uncorrected ECC.
  - Health monitor stopped with SIGTERM; the watchdog exited on `released.json`.
  - `private_cache/` purged; no `.pt` files anywhere in the study tree.
  - `lease.json` original kept in `reservation/attempt001/private/`; its public copy is path-scrubbed.
- Stage 5 (CPU only, after the release): `gate2m_report.py final` wrote the 10 CSVs, `go_no_go.json` (C1–C5 pass,
  GO) and `privacy_scan.json` (0 findings). `summary.md` and `master_motivation_ablation.md` were assembled with
  every table generated from those CSVs.
- Total lease: 1.964 h on 1 H100, one computational worker at a time throughout.
