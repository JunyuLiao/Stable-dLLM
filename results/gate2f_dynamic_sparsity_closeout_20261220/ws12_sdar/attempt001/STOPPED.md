# ws12_sdar/attempt001 — stopped by CUDA OOM (2026-12-20T10:01Z)

The run ended with a CUDA out-of-memory error on RULER-32K item 12 (`fix@95+sh`). Cause: the per-arm route objects
hold reference cycles (instance-level wrappers), and the runner did not call `gc.collect()`, so GPU memory grew from
34 GB to 79 GB across items. Fixed in commit `2bd7d398e` (`gc.collect()` + `empty_cache()` after every arm and the
Canvas 1 Call 1 audit).

The completed records are valid and are used: RULER-8K 26/26, RULER-16K 26/26, LongBench v1 42/42, RULER-32K 12/26
(items 0-11; Canvas 1 Call 1 audit 13/26). The remaining RULER-32K items 12-25 were run in `ws12_sdar/attempt002`
with the same arms and code path. The trajectories are deterministic (all-kept / fix@95 outputs match Gate 2E bit for
bit), so the split across attempts does not change any number.
