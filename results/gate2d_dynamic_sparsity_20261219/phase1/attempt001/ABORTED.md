# Phase 1 attempt001: aborted (retained)

Stopped by the worker about 1 minute after launch, after 1 (item, arm) record (SDAR item 0, `fix@97`). The private
shard namespace was keyed by the run directory's leaf name only (`attempt001`). That collided with the smoke run's
shards, so arms already run in the smoke test would have been skipped on item 0. The fix keys shards by the run path
(`phase1_attempt002`, ...) (`gate2d_common.run_key`). Phase 1 relaunched as `phase1/attempt002`. This record is not
used in any analysis.
