# Stage 1 attempt001: aborted (retained, not used for dynamic arms)

Stopped by the worker at about 2026-12-19T23:23Z after 15 SDAR RULER-8K items. The dynamic arms (`hmmx@*`, `auto:*`) of
this attempt re-applied the per-request layer split through an equivalent skip and `prefix_budget`'s ceil, which
inflated small per-layer budgets by one tile when the geometry grew by one tile (probe at P0 vs Call 1 at P0 + 32):
H-MMX@95 spent about 1.2x the `fix@95` budget at 8K. Fixed in commit after `287d6ff44` (proportional largest-remainder
re-application, regression tests). Stage 1 was relaunched as `attempt002` with every arm on every item; the fixed-tier
records here are valid (frozen `geo:2:disc=fast` path, unaffected) and serve as a determinism cross-check.
