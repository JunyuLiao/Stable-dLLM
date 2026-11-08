# LLaDA value-aware kernel optimization

Six previously examined questions, seed42: one AIME26, two HumanEval, one RULER128K and one each LongBench Short/Medium. Original prompts, native samplers and caps (32768/1024/128/128) are unchanged. Each arm has one full warmup plus two timed repeats. Scores below describe this pilot only.

All arms run under the same exclusive GPU reservation and private MPS configuration. Both families use the original Triton block-causal dense prefill/commit. The second family applies KV staging to its dense controls too. Reference/optimized physical-work readbacks occur after timing. Zero Triton/CuTe compilations and zero graph captures occurred during clean requests.

| Cell | Implementation | Method | Official score | N | C | N/C | T | Sparsity | Request s | EOS / cap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| aime26/aime26/01 | reference_pipeline | dense_flash | 100.0% | 204 | 37 | 5.51 | 1163 | 0.00% | 24.049 | 1/0 |
| aime26/aime26/01 | reference_pipeline | allkept_fa4 | 100.0% | 247 | 42 | 5.88 | 1296 | 0.00% | 28.496 | 1/0 |
| aime26/aime26/01 | reference_pipeline | reference_v2_cti | 100.0% | 205 | 37 | 5.54 | 1138 | 14.07% | 26.830 | 1/0 |
| aime26/aime26/01 | reference_pipeline | online_v2_cti | 100.0% | 203 | 36 | 5.64 | 1122 | 15.49% | 24.403 | 1/0 |
| aime26/aime26/01 | reference_pipeline | reference_cgate | 100.0% | 196 | 33 | 5.94 | 1035 | 9.19% | 24.868 | 1/0 |
| aime26/aime26/01 | reference_pipeline | online_cgate | 100.0% | 204 | 34 | 6.00 | 1053 | 11.53% | 24.872 | 1/0 |
| aime26/aime26/01 | optimized_io_reuse | allkept_fa4 | 100.0% | 247 | 42 | 5.88 | 1296 | 0.00% | 28.792 | 1/0 |
| aime26/aime26/01 | optimized_io_reuse | dense_flash | 100.0% | 204 | 37 | 5.51 | 1163 | 0.00% | 23.323 | 1/0 |
| aime26/aime26/01 | optimized_io_reuse | online_allkept | 100.0% | 191 | 33 | 5.79 | 1025 | 0.00% | 23.664 | 1/0 |
| aime26/aime26/01 | optimized_io_reuse | online_v2_cti | 100.0% | 203 | 36 | 5.64 | 1122 | 15.49% | 24.822 | 1/0 |
| aime26/aime26/01 | optimized_io_reuse | online_cgate | 100.0% | 204 | 34 | 6.00 | 1053 | 11.53% | 23.671 | 1/0 |
| humaneval/humaneval/0 | reference_pipeline | dense_flash | 100.0% | 25 | 7 | 3.57 | 211 | 0.00% | 3.341 | 1/0 |
| humaneval/humaneval/0 | reference_pipeline | allkept_fa4 | 100.0% | 24 | 7 | 3.43 | 210 | 0.00% | 3.152 | 1/0 |
| humaneval/humaneval/0 | reference_pipeline | reference_v2_cti | 100.0% | 17 | 6 | 2.83 | 180 | 44.53% | 2.745 | 1/0 |
| humaneval/humaneval/0 | reference_pipeline | online_v2_cti | 100.0% | 17 | 6 | 2.83 | 180 | 44.42% | 2.510 | 1/0 |
| humaneval/humaneval/0 | reference_pipeline | reference_cgate | 100.0% | 18 | 6 | 3.00 | 180 | 44.31% | 2.797 | 1/0 |
| humaneval/humaneval/0 | reference_pipeline | online_cgate | 100.0% | 18 | 6 | 3.00 | 180 | 44.32% | 2.668 | 1/0 |
| humaneval/humaneval/0 | optimized_io_reuse | allkept_fa4 | 100.0% | 24 | 7 | 3.43 | 210 | 0.00% | 3.275 | 1/0 |
| humaneval/humaneval/0 | optimized_io_reuse | dense_flash | 100.0% | 25 | 7 | 3.57 | 211 | 0.00% | 3.286 | 1/0 |
| humaneval/humaneval/0 | optimized_io_reuse | online_allkept | 100.0% | 27 | 7 | 3.86 | 210 | 0.00% | 3.750 | 1/0 |
| humaneval/humaneval/0 | optimized_io_reuse | online_v2_cti | 100.0% | 17 | 6 | 2.83 | 180 | 44.42% | 2.548 | 1/0 |
| humaneval/humaneval/0 | optimized_io_reuse | online_cgate | 100.0% | 18 | 6 | 3.00 | 180 | 44.32% | 2.543 | 1/0 |
| humaneval/humaneval/129 | reference_pipeline | dense_flash | 0.0% | 121 | 25 | 4.84 | 758 | 0.00% | 14.597 | 1/0 |
| humaneval/humaneval/129 | reference_pipeline | allkept_fa4 | 100.0% | 90 | 21 | 4.29 | 632 | 0.00% | 10.934 | 1/0 |
| humaneval/humaneval/129 | reference_pipeline | reference_v2_cti | 0.0% | 32 | 12 | 2.67 | 333 | 74.96% | 5.006 | 1/0 |
| humaneval/humaneval/129 | reference_pipeline | online_v2_cti | 0.0% | 32 | 12 | 2.67 | 337 | 75.25% | 4.575 | 1/0 |
| humaneval/humaneval/129 | reference_pipeline | reference_cgate | 0.0% | 33 | 12 | 2.75 | 333 | 75.71% | 5.017 | 1/0 |
| humaneval/humaneval/129 | reference_pipeline | online_cgate | 0.0% | 31 | 12 | 2.58 | 333 | 74.87% | 4.599 | 1/0 |
| humaneval/humaneval/129 | optimized_io_reuse | allkept_fa4 | 100.0% | 90 | 21 | 4.29 | 632 | 0.00% | 11.054 | 1/0 |
| humaneval/humaneval/129 | optimized_io_reuse | dense_flash | 0.0% | 121 | 25 | 4.84 | 758 | 0.00% | 14.689 | 1/0 |
| humaneval/humaneval/129 | optimized_io_reuse | online_allkept | 100.0% | 96 | 24 | 4.00 | 731 | 0.00% | 12.845 | 1/0 |
| humaneval/humaneval/129 | optimized_io_reuse | online_v2_cti | 0.0% | 32 | 12 | 2.67 | 337 | 75.25% | 4.673 | 1/0 |
| humaneval/humaneval/129 | optimized_io_reuse | online_cgate | 0.0% | 31 | 12 | 2.58 | 333 | 74.87% | 4.534 | 1/0 |
| ruler128k/niah_single_1/000 | reference_pipeline | dense_flash | 100.0% | 3 | 1 | 3.00 | 12 | 0.00% | 23.723 | 1/0 |
| ruler128k/niah_single_1/000 | reference_pipeline | allkept_fa4 | 100.0% | 3 | 1 | 3.00 | 12 | 0.00% | 23.714 | 1/0 |
| ruler128k/niah_single_1/000 | reference_pipeline | reference_v2_cti | 100.0% | 4 | 1 | 4.00 | 11 | 62.79% | 24.416 | 1/0 |
| ruler128k/niah_single_1/000 | reference_pipeline | online_v2_cti | 100.0% | 3 | 1 | 3.00 | 12 | 62.40% | 23.558 | 1/0 |
| ruler128k/niah_single_1/000 | reference_pipeline | reference_cgate | 100.0% | 3 | 1 | 3.00 | 12 | 59.75% | 23.694 | 1/0 |
| ruler128k/niah_single_1/000 | reference_pipeline | online_cgate | 100.0% | 4 | 1 | 4.00 | 11 | 60.05% | 24.185 | 1/0 |
| ruler128k/niah_single_1/000 | optimized_io_reuse | allkept_fa4 | 100.0% | 3 | 1 | 3.00 | 12 | 0.00% | 23.909 | 1/0 |
| ruler128k/niah_single_1/000 | optimized_io_reuse | dense_flash | 100.0% | 3 | 1 | 3.00 | 12 | 0.00% | 23.311 | 1/0 |
| ruler128k/niah_single_1/000 | optimized_io_reuse | online_allkept | 100.0% | 5 | 1 | 5.00 | 12 | 0.00% | 24.176 | 1/0 |
| ruler128k/niah_single_1/000 | optimized_io_reuse | online_v2_cti | 100.0% | 3 | 1 | 3.00 | 12 | 62.40% | 23.579 | 1/0 |
| ruler128k/niah_single_1/000 | optimized_io_reuse | online_cgate | 100.0% | 4 | 1 | 4.00 | 11 | 60.05% | 23.387 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | reference_pipeline | dense_flash | 100.0% | 2 | 1 | 2.00 | 9 | 0.00% | 8.604 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | reference_pipeline | allkept_fa4 | 100.0% | 3 | 1 | 3.00 | 9 | 0.00% | 8.716 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | reference_pipeline | reference_v2_cti | 100.0% | 2 | 1 | 2.00 | 9 | 96.90% | 8.711 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | reference_pipeline | online_v2_cti | 100.0% | 2 | 1 | 2.00 | 9 | 96.91% | 8.479 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | reference_pipeline | reference_cgate | 100.0% | 2 | 1 | 2.00 | 9 | 96.34% | 8.563 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | reference_pipeline | online_cgate | 100.0% | 2 | 1 | 2.00 | 9 | 96.31% | 8.667 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | optimized_io_reuse | allkept_fa4 | 100.0% | 3 | 1 | 3.00 | 9 | 0.00% | 8.929 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | optimized_io_reuse | dense_flash | 100.0% | 2 | 1 | 2.00 | 9 | 0.00% | 8.584 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | optimized_io_reuse | online_allkept | 100.0% | 3 | 1 | 3.00 | 9 | 0.00% | 8.836 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | optimized_io_reuse | online_v2_cti | 100.0% | 2 | 1 | 2.00 | 9 | 96.91% | 8.621 | 1/0 |
| longbench_v2/66f52567821e116aacb329bc | optimized_io_reuse | online_cgate | 100.0% | 2 | 1 | 2.00 | 9 | 96.31% | 8.574 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | reference_pipeline | dense_flash | 100.0% | 5 | 2 | 2.50 | 13 | 0.00% | 40.594 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | reference_pipeline | allkept_fa4 | 100.0% | 5 | 2 | 2.50 | 13 | 0.00% | 39.970 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | reference_pipeline | reference_v2_cti | 100.0% | 5 | 2 | 2.50 | 13 | 98.85% | 40.647 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | reference_pipeline | online_v2_cti | 100.0% | 5 | 2 | 2.50 | 13 | 98.85% | 39.712 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | reference_pipeline | reference_cgate | 100.0% | 5 | 2 | 2.50 | 13 | 98.58% | 39.756 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | reference_pipeline | online_cgate | 100.0% | 5 | 2 | 2.50 | 13 | 98.57% | 39.957 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | optimized_io_reuse | allkept_fa4 | 100.0% | 5 | 2 | 2.50 | 13 | 0.00% | 40.791 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | optimized_io_reuse | dense_flash | 100.0% | 5 | 2 | 2.50 | 13 | 0.00% | 39.955 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | optimized_io_reuse | online_allkept | 100.0% | 5 | 2 | 2.50 | 13 | 0.00% | 40.290 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | optimized_io_reuse | online_v2_cti | 100.0% | 5 | 2 | 2.50 | 13 | 98.85% | 39.842 | 1/0 |
| longbench_v2/671b99e5bb02136c067d583d | optimized_io_reuse | online_cgate | 100.0% | 5 | 2 | 2.50 | 13 | 98.57% | 39.491 | 1/0 |

Ratios above1 mean faster. Changed outputs/trajectories prevent attributing the full request difference to kernel scheduling. The reference-pipeline comparison also includes the separately measured common KV staging benefit.

| Cell | Method | Versus matched dense | Versus original value pipeline | Same reference output | Same N/C/T |
|---|---|---:|---:|---|---|
| aime26/aime26/01 | online_v2_cti | 0.940x | 1.081x | False | False |
| aime26/aime26/01 | online_cgate | 0.985x | 1.051x | False | False |
| humaneval/humaneval/0 | online_v2_cti | 1.289x | 1.077x | True | True |
| humaneval/humaneval/0 | online_cgate | 1.292x | 1.100x | True | True |
| humaneval/humaneval/129 | online_v2_cti | 3.143x | 1.071x | False | False |
| humaneval/humaneval/129 | online_cgate | 3.239x | 1.106x | True | False |
| ruler128k/niah_single_1/000 | online_v2_cti | 0.989x | 1.035x | False | False |
| ruler128k/niah_single_1/000 | online_cgate | 0.997x | 1.013x | False | False |
| longbench_v2/66f52567821e116aacb329bc | online_v2_cti | 0.996x | 1.011x | True | True |
| longbench_v2/66f52567821e116aacb329bc | online_cgate | 1.001x | 0.999x | True | True |
| longbench_v2/671b99e5bb02136c067d583d | online_v2_cti | 1.003x | 1.020x | True | True |
| longbench_v2/671b99e5bb02136c067d583d | online_cgate | 1.012x | 1.007x | True | True |

Completed dense/all-kept controls are reused only after source receipts and model/prompt/seed/cap/threshold/runtime identity checks. Their source protocols remain explicit in audit.json. The second family runtime is: same KV staging/short refresh/FA4 held/native C-gate; long refresh uses packed-GQA discovery, exact producer mass and one-lane-per-query admission.

Refresh, held and dense attention timings on identical captured tensors are in the parent operator records; GPU-event spans include launch gaps and are distinct from native request times. Exact masks passed60 native states; output relative-L2 limit0.004 was frozen before testing. C-gate history/weights passed120 bitwise cases; staging passed byte-identity and all-kept native replay. The new-consumer all-kept arm exposes floating-point reduction effects.

Failed attempts, the stopped non-MPS family and all historical results remain preserved. No full-benchmark quality, noninferiority or speedup from sparsity is claimed. Small exploratory cohorts cannot establish accuracy preservation. Prompts, gold, tokens, raw generations and activation tensors remain private. Complete numeric work and HumanEval diagnostics are in scored_records.jsonl and summary.json.
