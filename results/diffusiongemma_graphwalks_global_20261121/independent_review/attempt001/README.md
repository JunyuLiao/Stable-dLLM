# Why the 90K GraphWalks qualification stopped

**CPU review, 21 November 2026.** The external supervisor sent SIGTERM to the 90K all-kept worker after its first audit completed and before the runner published a clean timing. An ordinary long replay fits the observed timeline. The available evidence cannot establish a GPU hang, the precise replay phase at termination, or whether execution would have finished. The partial report assigned the dense trajectory to all-kept. [Partial report](../../partial_report/attempt001/README.md) · [Termination receipt](../../qualification/attempt001/allkept_paged_fa4/failure.json) · [Frozen replay sequence](../../../../experiments/diffusiongemma_graphwalks_20261121/runner.py)

## Corrected qualification results

Each length is one previously exposed BFS development graph. N is the total denoising calls and C is the number of started canvases. Audit and clean W are request wall times in seconds from separate runs.

| Length | Arm | N / C | Output tokens | Audit W | Clean W | Official set F1 |
|---|---|---:|---:|---:|---:|---|
| 45K | Corrected FULL | 682 / 51 | 12,704 | 26.77 | 26.25 | 1, parsed |
| 45K | PIECEWISE | 682 / 51 | 12,704 | 29.86 | 29.29 | 1, parsed |
| 45K | All-kept paged FA4 | 1,037 / 67 | 16,774 | 68.09 | 64.55 | 0, unparsed |
| 90K | Corrected FULL | 851 / 55 | 13,672 | 46.80 | 46.69 | 0, parsed |
| 90K | PIECEWISE | 851 / 55 | 13,672 | 50.17 | 50.12 | 0, parsed |
| 90K | All-kept paged FA4 | **3,034 / 88** | **22,171** | **272.85** | **Missing** | 0, unparsed |

I checked both dense completion manifests against their files, recomputed each of the six output lengths and hashes, decoded the saved tokens in memory and rescored each answer with the published OpenAI grading code extracted from the checksum-bound dataset card. Both all-kept generations reached a stop token while their thinking channel was still open. Both dense modes supplied a parseable final answer on each question. The dense 90K answer received zero credit. On both graphs, the all-kept and FULL returned sequences already differed at the fourth output token. At 90K both used 13 calls on the first canvas. Matching the number of calls on that canvas concealed the output difference. Neither all-kept row reached the 32,768-token output limit. [FULL 90K audit](../../qualification/attempt001/dense_full_fix51994/gw-664_audit.json) · [All-kept 90K audit](../../qualification/attempt001/allkept_paged_fa4/gw-664_audit.json) · [All-kept 45K clean](../../qualification/attempt001/allkept_paged_fa4/gw-611_clean.json) · [Grading code](../../../../experiments/diffusiongemma_graphwalks_20261121/evaluator.py)

## What the supervisor could observe

- **13:15:21.948 Hong Kong time.** The 90K audit record was written. The runner then schedules three complete generations for this question before it writes another public result: an instrumented support replay, a clean warm-up and the measured clean replay. The latter includes final parity and timing-counter checks. This code emits no per-phase or per-canvas progress marker. Audit bookkeeping also takes time outside the recorded W.
- **13:25:17.** The reservation health sample showed the worker attached, GPU utilization at 89%, 59,080 MiB in use and zero volatile uncorrected ECC errors. Some contemporaneous supervisor shell probes failed to see the driver or worker from the sandbox. Host-side observations continued to see them.
- **13:27:56.** A host-side `nvidia-smi` tool result showed 94% utilization, the same 59,080 MiB allocation and the all-kept process attached. This is an observation from the supervising worker's command transcript. It supplements the campaign's own health receipt.
- **13:28:04–09.** The supervisor issued SIGTERM. MPS recorded the client disconnect at 13:28:09, **767.3 seconds (12 min 47 s)** after the audit file write. The RPC disconnect message follows the termination request. A later release receipt records Default compute mode, zero GPU memory in use and zero utilization. [Release verification](../../partial_report/attempt001/gpu_release_verification.json)

Three repeats at the measured 90K audit duration would take about **13 min 39 s**. As another rough check, using the 45K all-kept clean/audit time ratio for the two clean passes gives **13 min 10 s** for the three requests, before additional bookkeeping. These are plausibility estimates. The true 90K clean duration was never recorded. High utilization alone cannot prove forward progress, and a stalled kernel remains possible. There is no saved stage-specific timeout, fault trace or last-completed-canvas counter that identifies one.

## What matters for the science

The 90K all-kept audit retained **782,269,760 of 782,269,760** eligible GLOBAL tiles and kept LOCAL dense. It still needed 3.57× as many denoising calls as corrected FULL. On 45K, the independently timed all-kept request was 2.46× slower than FULL. The all-kept consumer repacks queries and executes per-head selected-page attention, so retaining every tile means identical support but does not guarantee identical floating-point outputs or native trajectories. Different numerical reductions are a possible explanation. A mask, page, cache or integration error also remains possible. These two free-running outputs cannot distinguish them. [Paged consumer](../../../../experiments/diffusiongemma_longbench_20261117/kernels.py) · [45K FULL clean](../../qualification/attempt001/dense_full_fix51994/gw-611_clean.json)

The first diagnostic for a future run is to emit phase start/end records and observable canvas progress in a separate diagnostic replay, with clean timing free of instrumentation. Measure same-state all-kept versus native attention at matched 90K Q/K/V and verify valid positions, page order and lengths, KV-head mapping and partial pages before following the first token/acceptance divergence. Neither exact mass, BLASST-CTI, V2-CTI nor C-gate V2-CTI ran. Neither scientific endpoint has been measured. This review used saved evidence and acquired no GPU.
