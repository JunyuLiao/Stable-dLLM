# LLaDA2.2-mini value-aware kernel optimization

The best tested implementation improves the earlier value-aware pipeline. It does **not** meet the faster-than-dense refresh target. Native request gains are mixed and sometimes include changed denoising trajectories. The implementation remains an opt-in research variant.

Implemented: exact current-first online QK/softmax/Gaussian32 PZ, conditional full-D128 PV, cached committed-prefix projections with reference FP32 CUBLAS, packed GQA discovery, producer/consumer overlap, warp-local admission, once-per-refresh compact masks, split FA4 held attention, fused native C-gate observations and byte-preserving KV staging. Four-call reuse, canvas/edit resets, thresholds, sampling and stopping are unchanged. KV staging is applied to the matched dense controls too.

Setup: model revision e4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5; numerical snapshot224f8f11; one H10080GB; all denoising layers; Q128/KV64 decisions with32 live queries,16 Q/4 KV heads,D128; no cross-canvas map carry. Native dense prefill/commit use the established Triton block-causal kernel; Dense Flash names the denoising SDPA path. All compared arms use the same private MPS reservation.

**Pilot only:** six previously examined questions, seed42: first AIME26, first/longest-prompt HumanEval, first balanced RULER128K, and median-token Short/Medium LongBench questions. Caps32768/1024/128/128. Official scorers and prompts are unchanged. Two clean timing repeats after one full-request warmup; quality repeats are deduplicated. Historical benchmark accuracy tables are not replaced.

| Benchmark | Pilot requests | Method | Official score / full credit | Sparsity | N | C | N/C | T | Request seconds, summed | EOS / cap |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AIME26 | 1 | Dense Flash | 100.0% / 1/1 | 0.00% | 204 | 37 | 5.51 | 1163 | 23.323 | 1/0 |
| AIME26 | 1 | V2-CTI optimized | 100.0% / 1/1 | 15.49% | 203 | 36 | 5.64 | 1122 | 24.822 | 1/0 |
| AIME26 | 1 | C-gate optimized | 100.0% / 1/1 | 11.53% | 204 | 34 | 6.00 | 1053 | 23.671 | 1/0 |
| HumanEval | 2 | Dense Flash | 50.0% / 1/2 | 0.00% | 146 | 32 | 4.56 | 969 | 17.974 | 2/0 |
| HumanEval | 2 | V2-CTI optimized | 50.0% / 1/2 | 69.71% | 49 | 18 | 2.72 | 517 | 7.221 | 2/0 |
| HumanEval | 2 | C-gate optimized | 50.0% / 1/2 | 68.97% | 49 | 18 | 2.72 | 513 | 7.077 | 2/0 |
| RULER128K | 1 | Dense Flash | 100.0% / 1/1 | 0.00% | 3 | 1 | 3.00 | 12 | 23.311 | 1/0 |
| RULER128K | 1 | V2-CTI optimized | 100.0% / 1/1 | 62.40% | 3 | 1 | 3.00 | 12 | 23.579 | 1/0 |
| RULER128K | 1 | C-gate optimized | 100.0% / 1/1 | 60.05% | 4 | 1 | 4.00 | 11 | 23.387 | 1/0 |
| LongBench v2 | 2 | Dense Flash | 100.0% / 2/2 | 0.00% | 7 | 3 | 2.33 | 22 | 48.539 | 2/0 |
| LongBench v2 | 2 | V2-CTI optimized | 100.0% / 2/2 | 98.68% | 7 | 3 | 2.33 | 22 | 48.462 | 2/0 |
| LongBench v2 | 2 | C-gate optimized | 100.0% / 2/2 | 98.37% | 7 | 3 | 2.33 | 22 | 48.065 | 2/0 |

N=denoising calls,C=canvases,T=output tokens, all summed over the listed pilot requests. Request seconds sum each question's median of two repeats. Full physical tile counts, discovery QK, N/request,C/request, output/parse diagnostics, source pins and per-question timings are in the linked report. The pilot sparsities are achieved values under the existing frozen thresholds; they are not recalibrated or claimed representative of the full cohorts.

The long-refresh core improved14–35% over the prior qualified window schedule on identical native states. It still took about0.63–3.33ms on the selected long contexts, versus0.063–0.241ms for dense Flash attention. Those core measurements exclude projection/list setup, so they cannot establish a full refresh win. Held attention can beat dense: the synthetic130720-key,50%-sparse FA4 split test measured137us versus236us dense (1.72x), with actual timings rather than a sparsity-derived estimate.

Correctness:60 native mask decisions matched exactly; the independent144-case suite,4 cache-lifecycle cases,6 nonfinite cases,30 native KV byte checks and120 bitwise C-gate history/weight checks passed. Full-FP32 consumer audit over60 native cases: max relative L2=0.002063, max absolute error=0.271118, worst-case p99 absolute error=0.045118. Existing FA4 on the same masks: max relative L2=0.001792, max absolute error=0.271118. All optimized cases passed the predeclared relative-L2 limit0.004. These are numerical error checks, not bitwise output equivalence. The all-kept new-consumer control changes some native trajectories; matching a few official scores does not prove general accuracy preservation.

The remaining refresh cost comes from exact serial state/mass dependencies, limited head-level parallelism, and FP32 projected-value work on every tile. A Gaussian32 PZ product uses three TF32 products; it is not simply one quarter of the hardware work of BF16 full-D128 PV. No universal impossibility or optimality claim is made.

Timing/audits:168 fresh timed requests across three immutable native families, plus a separately preserved12-request direct-CUDA control before MPS. The final report includes72 earlier pipeline requests,36 final candidate requests and24 explicitly reused matched control requests. Timed Triton/CuTe compilation and CUDA-capture counts are zero. Worker elapsed times include model load/warmup and must not be called kernel busy time. Earlier failed numerical gates, unsuccessful schedules and the rejected overlapping diagnostic timing attempt remain preserved. All13 canonical historical input hashes remain unchanged; no tracked historical result file was modified.

The H100 was held through iterative coding/run/report gaps by driver exclusive-process mode plus a private persistent MPS owner. An unrelated direct CUDA client was denied; authorized clients and idle ownership were verified. Final release and restored-mode evidence are in final_resource_receipt.json at the study root. Future tasks use the same reservation tool and the rule in AGENTS.md.

- [Full native tables and official scorer/source audits](../../report/attempt002/README.md).
- [Same-input refresh and held operator measurements](../../operator_report/attempt001/README.md).
- [Numerical audit](../../fp32_audit/attempt002/receipt.json).
- [Method/data-flow analysis](../../../llada_value_kernel_20261107/dataflow_analysis/README.md).
- [Selected native source/protocol binding](../../warp_native/attempt001/protocol.json).
- [GPU reservation instructions](../../../../docs/GPU_RESERVATION.md).
