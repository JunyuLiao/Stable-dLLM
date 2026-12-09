# Gate 1.7 Stage 2: exploration screens (attempt001)

All screens are audit passes on exposed dev cohorts and official scorers are used. The screens are
used for selection only; Stage 3 re-verifies the frozen winners in full mode.

| Directory | Arms |
|---|---|
| `llada_ruler4k_97_screen1/` | C1 capped exact budgets: mass/A0/A1/A2 scores, ESTRA or none, mean-row aggregation; B3 Wave + rc2 (none / ESTRA) |
| `llada_ruler32k_95_screen1/` | the same arms plus cap 1.5B; real maps recorded |
| `llada_ruler4k_97_screen2/` | capped mass + rc2 (none / ESTRA) |
| `llada_ruler4k_95_screen2/` | Wave + rc2 (none), capped mass + rc2 (none) |
| `analysis_*.json` | paired comparisons vs Wave-JTC and EM@B |

Idea B1 (committed-row masking) was refuted by the drift diagnostic and never run live; see
`exploration_log.md`. Idea A's A2 dispersion score (16.18 at 97%) and C2 mean aggregation
(39.23 at 97%) were killed after one screen.
