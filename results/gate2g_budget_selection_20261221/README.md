# Gate 2G (D-087): budget selection without a benchmark — final study

Final fast-falsification study on exposed dev cohorts only (no sealed or unseen material). It tests whether a
benchmark-free rule can set the sparse attention budget well enough to beat `dense_crossover + fix@95` and a fixed
kept-token count. Read `final_report/attempt001/summary.md` first.

Handoff: `Global_Supervisor/GATE2G_BUDGET_WITHOUT_BENCHMARK_HANDOFF.md`. Advisor report:
`results/dynamic_sparsity_review_20261220/advisor_report.md`. Frozen protocol: `protocol/gate2g_protocol.json`
(frozen before any GPU generation; no addenda).

| Directory | Content |
|---|---|
| `protocol/` | Frozen protocol (falsifier bars and exit gate). |
| `reservation/attempt001` | H100 lease (UUID lock, exclusive-process, private MPS); release receipt. |
| `smoke/` | One-item capture smokes (SDAR / LLaDA / DG) and a 2-round D1 timing smoke (superseded by `d1_timing`). |
| `d1_timing/attempt001` | D1: 1755 MHz CUDA-graphed component times `F` (refresh step), `U` (held step), `A` (block commit) per static plan; SDAR / LLaDA full decode steps, DG 5-GLOBAL module + the Gate 2S-4 non-GLOBAL step. |
| `capture/attempt001` | Matched Canvas-1 Call-1 capture on the `fix@95` path, one record per item (SDAR, LLaDA, DG): union demand, permuted null, envelope support, L2 / exact output errors on a skip ladder, Excess-Signal Top-p counts, capped-minimax audit. Public records hold item keys and aggregates only. |
| `receipts/` | Per-run binding receipts (git identity, cohort counts, read-only check). |
| `final_report/attempt001` | Sanitized deliverables. |
| `private/` (mode 0700, never committed) | Per-layer capture tensors, logs, queue / monitor scripts. |

Names: `fix@NN` = frozen `geo:2:disc=fast` at NN% skip (higher = sparser). `primal_bNN` = fixed kept-tile count `NN`
per (head, query-block) unit, mandatory canvas tile(s) included (`primal_b32` = 2,048 tokens). `dense` = frozen
`SplitDenseFused` (SDAR / LLaDA) or 5-GLOBAL dense FA4 (DG). `allkept_fa4` = the sparse kernel keeping every tile.
