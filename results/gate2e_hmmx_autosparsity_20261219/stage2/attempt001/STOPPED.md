# Stage 2 attempt001: stopped by the worker (retained)

Stopped at 2026-12-20T03:09Z (SIGTERM to the queue and the SDAR worker) after SDAR RULER-8K (26 items, all 5 arms)
and 24-25 SDAR RULER-16K items. Reason: the c=3 profile arms (`hmmx@97:c3:prof`, `hmmx@95:c3:prof`) are exact
deterministic duplicates of the c=2 profile arms. Every leave-cohort-out profile has multipliers inside [0.56, 1.73],
which is within the c=2 bounds, so `profile_split(.., c=2) == profile_split(.., c=3)` for every model and cohort
(verified offline; see addendum_004.json). The completed records are valid. Stage 2 continues as attempt002 with
the Fix-2 c=3 test moved to the per-request probe solve (`hmmx@97:c3`).
