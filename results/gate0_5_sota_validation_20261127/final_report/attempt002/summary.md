# Gate 0.5 relative-retention validation · Global Supervisor handoff

D-018 is complete. V1 has two full sparse evaluations paired to the approved 83/164 dense anchor. The previously approved V2 and V3 results are carried forward below.

## V1 · LLaDA-1.5 on the frozen D-018 harness

Each arm used the same ordered HumanEval164 cohort, chat prompt, seed 42, 512 denoising steps, 512 generated tokens, 32-token generation blocks, and the unmodified SparseD sampler. SparseD used 32-token attention tiles, 50% keep and a 20% warmup setting (104 dense calls under the upstream inclusive rule). Step-dLLM used 16-token tiles, 90% nominal skip, six dense anchors 102 calls apart, and an additive one-tile floor per head. The Step-dLLM port uses separate PyTorch max-logit extraction and the same FlexAttention consumer as this SparseD run. [Frozen execution binding](../../v1_llada15/attempt002/execution_binding.json)

| Arm | Pass@1 | Paired Δ vs. dense and 95% CI (pp) | Published Δ (pp) | Local minus published Δ (pp) | Wins / losses vs. dense |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense LLaDA-1.5 | 83/164 (50.61%) | — | — | — | — |
| Official SparseD | 76/164 (46.34%) | -4.27 [-10.37, +1.83] | +0.00 | -4.27 | 9 / 16 |
| Step-dLLM | 2/164 (1.22%) | -49.39 [-57.32, -41.46] | -5.48 | -43.91 | 0 / 81 |

Intervals use 10,000 paired task bootstrap resamples. Each published delta is a descriptive reference from its own evaluation harness. The selected method settings and their realized sparsity differ. [SparseD Table 1](https://arxiv.org/pdf/2509.24014v1) · [Step-dLLM Table 1](https://arxiv.org/pdf/2611.01320v1)

| Arm | Key group | Logical skip % | Physical skip % | Physical skip on sparse steps % | Share of physical kept work % |
| --- | --- | ---: | ---: | ---: | ---: |
| Dense LLaDA-1.5 | All keys | 0.00 | 0.00 | — | 100.00 |
| Dense LLaDA-1.5 | [MASK] suffix | 0.00 | 0.00 | — | 37.51 |
| Dense LLaDA-1.5 | Prompt | 0.00 | 0.00 | — | 25.12 |
| Dense LLaDA-1.5 | Unmasked response | 0.00 | 0.00 | — | 37.37 |
| Official SparseD | All keys | 29.92 | 2.93 | 3.68 | 100.00 |
| Official SparseD | [MASK] suffix | 32.43 | 4.46 | 7.02 | 36.92 |
| Official SparseD | Prompt | 19.22 | 1.15 | 1.45 | 25.58 |
| Official SparseD | Unmasked response | 34.59 | 2.59 | 2.70 | 37.50 |
| Step-dLLM | All keys | 88.99 | 47.11 | 47.67 | 100.00 |
| Step-dLLM | [MASK] suffix | 93.26 | 64.59 | 65.36 | 25.12 |
| Step-dLLM | Prompt | 84.86 | 34.37 | 34.78 | 31.17 |
| Step-dLLM | Unmasked response | 87.48 | 38.14 | 38.59 | 43.71 |

Skip pools valid query-key pairs over all tasks, layers, heads and denoising calls. Logical skip uses the exact method support. Physical skip expands any retained support to its 128×128 FlexAttention dispatch group and weights it by the valid extent. These counts measure modeled consumer work. They provide no hardware traffic or latency comparison. A response key is assigned according to whether it was masked before the call. [Raw work totals and paired outcomes](../../v1_llada15/attempt002/retention.json)

Official SparseD supplied the masks. The independent selector matched all 227,200 query-block comparisons across the 164 tasks.

The optional 90%-skip SparseD comparator was omitted within the 2.5-hour cap.

## V2 · LLaDA2.2-mini

Skip pools physically consumed GLOBAL denoising tiles. N, C, and T are cohort totals. Clean W is the synchronized mean in seconds on the same 33 prespecified tasks per repaired cell, with token and trajectory replay and zero counted captures or compiles. Sealed control timing is unavailable.

| Cohort | Arm | Nominal skip % | Pass@1 | Achieved skip % | N | C | N/C | T | Parse failures | Stubs | Floor active on sparse layer calls | Clean W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sealed_control | native_dense | — | 141/164 (85.98%) | 0.00 | 4717 | 1405 | 3.357 | 39862 | 2 | — | — | — |
| sealed_control | allkept_fa4 | — | 138/164 (84.15%) | 0.00 | 5153 | 1439 | 3.581 | 40870 | 2 | — | — | — |
| sealed_control | exact_mass | — | 83/164 (50.61%) | 49.98 | 6029 | 1285 | 4.692 | 35900 | 36 | — | — | — |
| sealed_control | blasst_cti | — | 128/164 (78.05%) | 50.10 | 4664 | 1355 | 3.442 | 38288 | 3 | — | — | — |
| sealed_control | v2_cti | — | 119/164 (72.56%) | 55.67 | 4278 | 1275 | 3.355 | 35966 | 7 | — | — | — |
| sealed_attempt004_before | mage_sparse_s0 | 50 | 84/164 (51.22%) | 46.06 | 6411 | 1334 | 4.806 | 37487 | 43 | 2 | — | — |
| sealed_attempt004_before | mage_sparse_s0 | 70 | 16/164 (9.76%) | 60.75 | 5948 | 800 | 7.435 | 19298 | 122 | 10 | — | — |
| sealed_attempt004_before | sparse_d | 50 | 120/164 (73.17%) | 33.42 | 4846 | 1397 | 3.469 | 39576 | 18 | 0 | — | — |
| sealed_attempt004_before | sparse_d | 70 | 81/164 (49.39%) | 47.61 | 5343 | 1341 | 3.984 | 37813 | 39 | 0 | — | — |
| sealed_attempt004_before | step_dllm | 50 | 105/164 (64.02%) | 45.83 | 6836 | 1397 | 4.893 | 39508 | 21 | 2 | — | — |
| sealed_attempt004_before | step_dllm | 70 | 38/164 (23.17%) | 61.81 | 7714 | 1090 | 7.077 | 29024 | 96 | 7 | — | — |
| repaired_official | mage_sparse_s0 | 50 | 87/164 (53.05%) | 45.88 | 5665 | 1281 | 4.422 | 35669 | 41 | 3 | 1960 | 4.371 |
| repaired_official | mage_sparse_s0 | 70 | 31/164 (18.90%) | 57.35 | 5279 | 940 | 5.616 | 24214 | 90 | 13 | 17600 | 4.208 |
| repaired_official | sparse_d | 50 | 123/164 (75.00%) | 33.20 | 4804 | 1397 | 3.439 | 39523 | 15 | 1 | 1060 | 4.345 |
| repaired_official | sparse_d | 70 | 98/164 (59.76%) | 46.10 | 5022 | 1355 | 3.706 | 38269 | 30 | 2 | 7040 | 4.271 |
| repaired_official | step_dllm | 50 | 102/164 (62.20%) | 45.59 | 5805 | 1333 | 4.355 | 37455 | 19 | 2 | 1960 | 4.672 |
| repaired_official | step_dllm | 70 | 55/164 (33.54%) | 58.58 | 5580 | 1074 | 5.196 | 29382 | 49 | 14 | 17140 | 4.261 |
| repaired_official | step_dllm_dense_anchor | 50 | 127/164 (77.44%) | 30.23 | 5353 | 1415 | 3.783 | 40147 | 6 | 0 | 1180 | 4.261 |
| repaired_official | step_dllm_dense_anchor | 70 | 112/164 (68.29%) | 38.78 | 4768 | 1339 | 3.561 | 37843 | 11 | 1 | 7060 | 3.924 |

Paired deltas use 10,000 task bootstrap resamples. The historical sparse controls occupy different physical skip points from some repaired cells. The dense-anchor port uses true maxima, a local four-call schedule and the budget-preserving head floor specified for this track.

| Repaired cell | Dense | All-kept FA4 | Exact Mass | BLASST-CTI | V2-CTI | Before |
| --- | --- | --- | --- | --- | --- | --- |
| mage_sparse_s0_50 | -32.93 [-40.24, -25.00] | -31.10 [-39.02, -23.17] | +2.44 [-6.71, +10.98] | -25.00 [-33.54, -15.85] | -19.51 [-28.66, -10.37] | +1.83 [-2.44, +6.10] |
| mage_sparse_s0_70 | -67.07 [-74.39, -59.76] | -65.24 [-72.56, -57.93] | -31.71 [-40.85, -22.56] | -59.15 [-67.68, -50.61] | -53.66 [-62.20, -44.51] | +9.15 [+4.27, +14.63] |
| sparse_d_50 | -10.98 [-17.07, -5.49] | -9.15 [-15.24, -3.05] | +24.39 [+15.24, +33.54] | -3.05 [-10.37, +4.27] | +2.44 [-4.88, +9.76] | +1.83 [-0.61, +4.88] |
| sparse_d_70 | -26.22 [-33.54, -18.90] | -24.39 [-31.71, -17.07] | +9.15 [-0.61, +18.29] | -18.29 [-26.83, -9.76] | -12.80 [-21.95, -3.66] | +10.37 [+4.88, +15.85] |
| step_dllm_50 | -23.78 [-31.10, -16.46] | -21.95 [-29.27, -14.63] | +11.59 [+1.83, +21.34] | -15.85 [-23.78, -7.93] | -10.37 [-18.29, -2.44] | -1.83 [-10.37, +6.71] |
| step_dllm_70 | -52.44 [-60.37, -44.51] | -50.61 [-58.54, -42.68] | -17.07 [-26.83, -7.32] | -44.51 [-53.05, -35.98] | -39.02 [-47.56, -30.49] | +10.37 [+1.22, +19.51] |
| step_dllm_dense_anchor_50 | -8.54 [-14.02, -3.66] | -6.71 [-12.20, -1.22] | +26.83 [+18.29, +35.37] | -0.61 [-6.71, +5.49] | +4.88 [-2.44, +12.20] | — |
| step_dllm_dense_anchor_70 | -17.68 [-24.39, -11.59] | -15.85 [-22.56, -9.15] | +17.68 [+9.15, +26.22] | -9.76 [-17.07, -2.44] | -4.27 [-12.20, +3.66] | — |

RISA and sparse step-0 MAGE select identically when the optional budget is below ten. The budget permits a nonzero RISA grace window in 0/1281 canvases at nominal 50% and 0/940 canvases at nominal 70%.

The repaired cells achieved 30.23–58.58% physical skip across both targets. The nominal 70% cells reached 38.78–58.58% achieved skip. BLASST-CTI is a 50.10%-skip reference here, and the sealed V2-CTI reference achieved 55.67%.

## V3 · Length and canvas allocation

Among the 141 tasks that start with at most four KV64 tiles, sealed BLASST-CTI passed 119 versus Exact Mass's 70 and retained 1.859 versus 1.298 prefix tiles per head-layer call across those trajectories. It passed 9/23 versus 13/23 among tasks with larger initial canvases. The sealed traces support bounds on per-canvas allocation. The 45-task net score gap cannot be attributed quantitatively to density allocation versus tile ranking from these runs. [Length-stratified diagnostic](../../v3_blasst_diag/attempt001/length_stratified_diag.md)

## H100 release and provenance

The H100 was reserved for 1.96 hours and restored to Default. The fresh driver query confirmed 0 MiB in use, zero compute clients and zero corrected or uncorrected ECC errors. The receipt links the frozen sources and verifies the historical evidence. [Release verification](gpu_release_verification.json) · [Receipt](receipt.json)
