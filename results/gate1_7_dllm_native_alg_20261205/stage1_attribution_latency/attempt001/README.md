# Gate 1.7 Stage 1: tail attribution, B_lat and real-mask latency (attempt001)

All panels are exposed dev cohorts. Screening passes run audit only (no clean timing). Every
item is scored by the official scorer. Comparisons are paired stratified bootstraps (10,000 draws).

## Directories
| Path | Content |
|---|---|
| `llada_ruler4k_97/` | 7 arms (n=130): Wave-JTC v2, QK+BOS-0, exact-LSE, ESTRA, FlashBlock residual, EM@B, EM@2B |
| `llada_ruler4k_95/` | 4 Wave tail arms (n=130) |
| `llada_ruler4k_9{5,7}_masks/`, `llada_ruler32k_9{5,7}/` | Wave-JTC v2 runs that record real maps (scores identical to frozen) |
| `dg_graphwalks45k_64/` | 5 arms (n=15); Wave-JTC v2 / QK / exact-LSE / ESTRA / FlashBlock |
| `dg_graphwalks45k_64_blat/` | live EM@B_lat (82 tiles) |
| `latency/llada_splitkv/` | real-mask LLaDA latency vs tuned split-KV dense; `latency/dg/` DG states |
| `latency/llada_dense_split_probe.json`, `latency/llada_split_dense_probe.json` | FA4 num_splits inertness + exact split-KV fold |
| `latency/llada_sparse_fold_probe.json` | folded sparse consumer what-if (diagnostic) |
| `latency/llada/`, `latency/split_probe/`, `latency/smoke*` | superseded first-pass timings: dense_best excluded split-KV fold, kept for provenance |
| `analysis_*.json` | per-panel summaries and paired comparisons |
| `smoke_llada/`, `smoke_dg/` | 1–2 item smokes |

The narrative and tables are in `final_report/attempt001/exploration_log.md`.
Private maps, raw generations and caches are under `*/private/` (mode 0700).
