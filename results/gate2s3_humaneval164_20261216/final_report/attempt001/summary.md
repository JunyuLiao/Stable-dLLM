# Gate 2S-3 summary — 3-model HumanEval 164/164 (D-068)

> **Label:** `previously_examined_short_context_stress_test` — HumanEval n = 164 was examined in Gates 0–2S-1; all prompts are short (`L < L*`, below the serving dense-fallback crossover where production serving falls back to dense FA4). Instrumented audit pass; no timing claim. Descriptive stress test: nonsignificance is not noninferiority.

- Mechanical **GO**: C1 PASS, C2 PASS, C3 PASS, C4 PASS, C5 PASS. H100 released at lease 7.508 h (`Default`, 0 MiB, 0 compute apps, ECC 0); SM clocks reset (`-rgc`).
- **SDAR-8B-Chat-b32:** dense `native_dense` 71.34%, `allkept_fa4` 71.34%, `sota:allkept_exact` 74.39%, `geo@50` 61.59%, `geo@35` 71.34%, `em:1@50` 56.10%, `em:2@50` 70.73%; best SOTA `sota:step_dllm@paper_short` 76.83%, worst SOTA `sota:flashblock@tau2` 39.02%.
- **LLaDA2.2-mini:** dense `native_dense` 81.71%, `allkept_fa4` 84.15%, `sota:allkept_exact` 83.54%, `geo@50` 81.71%, `geo@35` 79.88%, `em:1@50` 67.68%, `em:2@50` 80.49%; best SOTA `sota:sparse_d@paper_short` 83.54%, worst SOTA `sota:flashblock_sparsed@paper_short` 76.22%.
- **DiffusionGemma-26B-A4B-it:** dense `dense_full_fix51994` 94.51%, `allkept_fa4` 94.51%, `sota:allkept_exact` 95.73%, `geo@50` 95.73%, `geo@35` 98.17%, `em:1@50` 94.51%, `em:2@50` 94.51%; best SOTA `sota:sparse_d@paper_short` 98.17%, worst SOTA `sota:risa@nom50` 94.51%.
- Details: `master_humaneval164_3model.md`, `summary_tables.md`, per-model CSVs, `paired_stats.json` (raw + DiD),
  `go_no_go.json`, `exploration_log.md`.
