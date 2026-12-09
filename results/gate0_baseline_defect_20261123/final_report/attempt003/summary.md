# Gate 0 Defect Discovery and Baseline Report — Attempt 003

**Status:** complete for all native Attempt 003 cells, with the external quality-rescore and two unavailable LLaDA follow-up cohorts explicitly separated.

## Scope and provenance

This report uses the canonical campaign directory `results/gate0_baseline_defect_20261123`. Attempt 001 and Attempt 002 remain intact. The H100 worker used reservation `attempt004` with NVIDIA Exclusive Process mode and a private persistent MPS owner. Final release verification reports Default mode, 0 MiB, 0 compute clients, and 0 uncorrectable ECC errors. DiffusionGemma workers bound the patched FA4 module before vLLM import with `FIX_51994=1` and `FA4_LOCAL_FIX=1`. LLaDA used the pinned HF/FA4 environment. No raw prompts, token IDs, answers, generated text, or confirmation-reserve material is published. The repository `.git` mount is read-only in this environment, so the Attempt 003 commit could not be created. The source hashes in `config.json` and `receipt.json` provide the immutable working-tree identity for review.

The frozen LLaDA development manifest contains 13 official rows, one per RULER task. The historical 130-row accuracy curves remain sealed-source context. Attempt 003 native LLaDA cells therefore report 13-row development slices and are not relabeled as 130-row results. The requested RULER32K and HumanEval/AIME trajectory inputs were not available through a pinned Gate 0 runner, so no substitute or unseen reserve was opened.

## Q1 — Locked model portfolio and H100 rooflines

DiffusionGemma-26B-A4B and LLaDA2.2-mini are the two locked Gate 1 candidates. The third dense 7B–8B feasibility screen remains deferred because no additional model was admitted in this attempt. The DiffusionGemma dense FULL+FA4_LOCAL_FIX clean runs measured 20.7598 s at 44,739 tokens and 35.2647 s at 89,624 tokens. LOCAL remained dense at about 0.058 ms/layer. The patched all-kept FA4 consumer was slower than native dense on those controls, so sparse work must be judged by matched clean timing rather than requested sparsity.

The H100 centroid GEMM microbench completed 32 CUDA-graph rows. At LLaDA D=128, projected ranks were slower than Full-D through 65,536 keys and only modestly faster at 131,072 keys for r=16/32. At DiffusionGemma D=512, projected r=16/32/64 scored about 8–15% faster than Full-D for the isolated scoring kernel. This is a scoring-kernel result, not an end-to-end speedup.

## Q2 — Reproduced external-selector defects

All four external ports ran through the shared native FA4 consumer with audit, support replay, warmup, and clean passes. DiffusionGemma covers all 15 exposed GraphWalks 45K BFS graphs at B256 and B64. LLaDA covers all 13 frozen development rows at 70%, 95%, and 97%.

| Model/cell | Achieved physical skip | N | N/C | Mean T | Mean clean W (s) | Quality status |
|---|---:|---:|---:|---:|---:|---|
| diffusiongemma26b_a4b mage B256 | 81.02% | 36334 | 25.232 | 24266.4 | 64.144 | native_complete_pending_official_rescore |
| diffusiongemma26b_a4b mage B64 | 94.63% | 34443 | 28.847 | 20051.6 | 54.275 | native_complete_pending_official_rescore |
| diffusiongemma26b_a4b risa_plan B256 | 79.18% | 17018 | 18.742 | 15123.9 | 33.012 | native_complete_pending_official_rescore |
| diffusiongemma26b_a4b risa_plan B64 | 94.51% | 16854 | 20.629 | 13588.6 | 29.598 | native_complete_pending_official_rescore |
| diffusiongemma26b_a4b sparse_d B256 | 69.45% | 18888 | 14.440 | 21984.0 | 40.005 | native_complete_pending_official_rescore |
| diffusiongemma26b_a4b sparse_d B64 | 83.90% | 22319 | 16.619 | 22590.9 | 42.415 | native_complete_pending_official_rescore |
| diffusiongemma26b_a4b step_dllm B256 | 80.54% | 67311 | 41.093 | 27662.9 | 152.190 | native_complete_pending_official_rescore |
| diffusiongemma26b_a4b step_dllm B64 | 94.71% | 56937 | 39.078 | 24584.6 | 111.521 | native_complete_pending_official_rescore |
| llada22_mini mage 70% | 69.19% | 111 | 3.364 | 45.3 | 2.113 | native_complete_dev13 |
| llada22_mini mage 95% | 93.87% | 108 | 3.273 | 44.2 | 2.119 | native_complete_dev13 |
| llada22_mini mage 97% | 96.41% | 198 | 6.828 | 34.5 | 2.786 | native_complete_dev13 |
| llada22_mini risa_plan 70% | 69.18% | 112 | 3.394 | 45.3 | 2.172 | native_complete_dev13 |
| llada22_mini risa_plan 95% | 93.94% | 137 | 4.281 | 41.3 | 2.352 | native_complete_dev13 |
| llada22_mini risa_plan 97% | 96.49% | 762 | 14.654 | 96.0 | 7.696 | native_complete_dev13 |
| llada22_mini sparse_d 70% | 49.27% | 111 | 3.364 | 45.3 | 2.136 | native_complete_dev13 |
| llada22_mini sparse_d 95% | 67.31% | 113 | 3.424 | 45.3 | 2.169 | native_complete_dev13 |
| llada22_mini sparse_d 97% | 73.04% | 121 | 4.033 | 38.5 | 2.238 | native_complete_dev13 |
| llada22_mini step_dllm 70% | 69.20% | 154 | 4.812 | 44.2 | 2.467 | native_complete_dev13 |
| llada22_mini step_dllm 95% | 93.90% | 156 | 5.778 | 26.3 | 2.450 | native_complete_dev13 |
| llada22_mini step_dllm 97% | 96.37% | 193 | 7.148 | 23.5 | 2.757 | native_complete_dev13 |

The DiffusionGemma requested B256 cells realized 69.45% SparseD, 81.02% MAGE, 79.18% RISA-plan, and 80.54% Step-dLLM physical skip. At B64 they realized 83.90%, 94.63%, 94.51%, and 94.71%. These are achieved tile-accounting values. They do not establish accuracy or speed superiority. The external exposed rows are awaiting the independent official GraphWalks scorer.

The LLaDA native development scores show trajectory distortion at high sparsity. SparseD falls from 87.69 at 70% target to 63.46 at 97%, MAGE from 87.69 to 26.92%, RISA-plan from 87.69 to 3.46%, and Step-dLLM from 78.08 to 33.97%. These 13-row scores are diagnostic development evidence, not confirmation. The selector receipts record the repaired call indexing, RISA grace window, and Step-dLLM periodic global competition.

The external defects are therefore measurable. Actual achieved work misses nominal targets on the short native trajectories, adaptive selectors can distort N/C and T, and quality collapses for the most aggressive LLaDA cells. BLASST-CTI and Exact Mass remain imported sealed controls in the baseline matrix. Their source quality and confidence fields are retained as unavailable where the sealed source did not publish a re-derived interval.

## Q3 — Full-D BF16 versus projected-V

The shared-state audit used 15 real DiffusionGemma 45K snapshots with 700+ tiles, `mass.amax(0)` worst-row max scoring, optional-only needle ranks, and an explicit disjoint Core+Value quota. It produced 46,080 sanitized rows across skip regimes 70%, 90%, 95%, and 97%.

At 95% skip, Full-D centroid needle recall was 87.45%, versus 84.61%, 85.32%, and 86.09% for r=16, 32, and 64. With a 2B bounded boundary shortlist, Full-D recall was 98.62%, versus 92.38% and 94.16% for projected r=32 and r=64. Core+Value with alpha=0.5 raised the Full-D 2B shortlist recall to 98.57%. The analogous 4B Full-D shortlist reached 99% recall. Across regimes, projected-V did not preserve the Full-D mask fidelity.

The isolated GEMM score can favor projection at large D=512 keys, but the SM90 FA4 operator microbench and the clean native roofline do not establish a net wall-clock advantage. Full-D BF16 remains the locked value representation for Gate 1. Projected-V is retained as a diagnostic ablation only.

## Q4 — Gate 1 input

Gate 1 should lock DiffusionGemma-26B-A4B and LLaDA2.2-mini, preserve native adaptive stopping, and compare native dense FULL+FA4_LOCAL_FIX, PIECEWISE, all-kept FA4, Exact Mass, BLASST-CTI, V2-CTI, SparseD, MAGE, RISA-plan, and Step-dLLM with achieved physical work reported separately from nominal budgets. Use Full-D BF16 centroids with bounded boundary shortlists. Keep Core+Value quota as a diagnostic selector branch until an equal-work native quality panel exists.

No claim of general accuracy preservation, noninferiority, or end-to-end speedup is made from Attempt 003. The GraphWalks external rows need independent rescoring before they can enter the verified quality ledger. LLaDA RULER32K and HumanEval/AIME safety slices require a separately pinned input manifest and runner.

## Artifact index

- [`baseline_matrix.csv`](../../gate0b_sota/attempt003/baseline_matrix.csv) contains numeric N, N/C, T, achieved skip, clean W, and explicit pending fields.
- [`clean_timing_probe.csv`](../../gate0b_sota/attempt003/clean_timing_probe.csv) contains fresh external clean records and imported sealed controls with capture/compile counters.
- [`projection_summary.csv`](../../gate0c_analysis/attempt003/projection_summary.csv) and [`projection_key_summary.json`](../../gate0c_analysis/attempt003/projection_key_summary.json) contain the shared-state Full-D/projected-V audit.
- [`microbench_centroid_gemm.csv`](../../gate0a_roofline/attempt006/microbench_centroid_gemm.csv) contains the 32-row H100 GEMM identity timing.
- [`gate0b_external_summary.json`](../../gate0b_sota/attempt003/gate0b_external_summary.json) records native coverage and rescore status.
