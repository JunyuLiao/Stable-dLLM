# gate2s2_dg_fair_sota_20261216

Gate 2S-2 (D-066): a fair comparison of DiffusionGemma-26B-A4B against paper-best SOTA on unseen long contexts
(RULER 32K/128K, GraphWalks BFS 90K, LBv2 strat60), plus direct live H100 E2E. Read `summary.md` first. Mechanical
criteria are in `final_report/attempt001/go_no_go.json` and the narrative incident log is in
`final_report/attempt001/exploration_log.md`.

Layout: `protocol/` holds the frozen protocol and addenda, and `cohorts/` holds the sanitized cohort manifest with
zero-overlap proofs. `stage0/` through `stage5_lbv2/` contain the per-request records for each stage. Per-process
receipts are in `receipts/` and the lease and release markers are in `reservation/`. `final_report/attempt001/`
holds the tables, statistics and receipts. `private/` is mode 0700 and gitignored.
