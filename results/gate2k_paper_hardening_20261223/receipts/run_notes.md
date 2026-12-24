# Gate 2K run notes (deviations and failed attempts)

- 2026-12-24T00:05Z: the first launch of queue 1 stopped at worker start-up in all six jobs, before any measurement.
  Gate 3's frozen-input check compares with the last commit, and `Global_Supervisor/` had uncommitted edits by the
  supervisor before this gate began (listed in `receipts/read_only_baseline.json`). Gate 2K now binds its own check at
  run time, as earlier gates did: any change to frozen code or an earlier result since the baseline stops the worker; a
  new edit to a supervisor or paper document (never read by a runner) is recorded instead. No frozen file was edited.
- 2026-12-24, live decode, SDAR 8 x 32K: this cell took 1.0 h instead of 0.2 h. No idle gap up to 60 ms kept the whole
  decode at 1755 MHz: single passes of the fused and all-kept arms draw enough power for the board to lower the clock for a
  few milliseconds. The runner therefore repeated those decodes up to four times each. The dips are short (mean clock of
  every affected run 1748.8 MHz or higher, at most 0.4% below the lock), but such runs do not satisfy the frozen
  "minimum clock = 1755" rule. The table reports the runs that do (dense_std 12 of 12, fix@95 12, dense_fused 5, locked 3,
  allkept_fa4 0) and, next to them, all runs. The single-pass step costs of this cell were all measured at 1755 MHz.
