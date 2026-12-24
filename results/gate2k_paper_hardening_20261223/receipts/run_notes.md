# Gate 2K run notes (deviations and failed attempts)

- 2026-12-24T00:05Z: the first launch of queue 1 stopped at worker start-up in all six jobs, before any measurement.
  Gate 3's frozen-input check compares with the last commit, and `Global_Supervisor/` had uncommitted edits by the
  supervisor before this gate began (listed in `receipts/read_only_baseline.json`). Gate 2K now binds its own check at
  run time, as earlier gates did: any change to frozen code or an earlier result since the baseline stops the worker; a
  new edit to a supervisor or paper document (never read by a runner) is recorded instead. No frozen file was edited.
