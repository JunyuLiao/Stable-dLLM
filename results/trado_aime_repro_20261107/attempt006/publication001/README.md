# TraDo AIME26 numerical reproducibility correction

**Complete:** two corrected full controls, 180 requests, independently rescored and audited. New runtime: `trado_rmsnorm_w4_sdpa_flash_fixed_v2`. The native sampler and model weights are unchanged.

Two controlled interventions establish the causes of process-dependent replay:

1. **Publisher RMSNorm timing autotuning.** On identical prefill inputs/projections, the first differing operation is layer-0 query RMSNorm. One versus four warps changes 3 BF16 values (maximum difference 0.0009765625). The first denoising logits subsequently differ by up to 0.75 while CUDA RNG states remain identical. The autotune key does not include row count, so the first request and noisy timing can set a process-wide reduction layout. The same-input warp-only intervention reproduces the differing outputs exactly.
2. **Native SDPA changes after FA4 import.** `vllm.platforms.cuda` disables cuDNN SDPA globally. Importing the existing FA4 loader alone changes native SDPA from cuDNN to FlashAttention on identical Q/K/V: 239 BF16 output values change, maximum 0.00048828125. Within either backend, all 10 identical-input repeats are exact. This is an import side effect, not demonstrated randomness inside either backend.

The correction keeps the publisher RMSNorm implementation, fixes num_warps=4 / num_stages=3 / num_ctas=1, and explicitly holds PyTorch native SDPA on FlashAttention with no implementation override. Runtime guards reject late RMSNorm installation, source drift, different launch configurations or different SDPA flags. The four-warp choice was fixed before scoring, without accuracy-based selection. Shared environments and historical numerical snapshots were not edited.

## Validation

| Check | Result |
|---|---|
| Focused CPU guard tests | 4 passed |
| Same-input RMSNorm launch intervention / FP32 reference | All 12 width/warp cases pass; largest relative error < 0.000005 |
| Same-Q/K/V SDPA import intervention / FP32 reference | Reproduced backend change; fixed Flash relative FP32 error 0.00154004 |
| Fixed-runtime bounded cold/warm traces | 100/100 logits, sampled tokens, confidence and RNG states exact for each control arm |
| Full generation, cold versus qualified + HE-warmed reverse order | 10/10 paired trajectories exact (5 per control arm) |
| Validation cells replayed within full panels | 10/10 exact output hashes and native work counts |
| Independent official rescoring / private-public token-count joins | 180/180 pass |
| Source/model/scorer/shard/work/privacy/history audit | Pass; 972 protected historical files unchanged |

The frozen full-generation validation includes AIME01 seeds42/43/44, AIME15 seed42, AIME30 seed44 in each arm. It establishes exact replay on this bounded validation cohort; it is not a second full90-request rerun. Attempt004 (RMSNorm-only) is preserved: all-kept5/5 exact, native-dense0/5; its gate stopped before benchmark generation.

## Corrected controls

TraDo-8B-Instruct checkpoint `2d37bd3ebb743a62a3bfecc4cd27b92cf396c5a7`, numerical snapshot `8c0d14b031636ddcc708df75fa1d57aefa8b0ba4`; original 30 AIME26 problems × seeds42/43/44. Cap2000, native block4/steps4, temperature1/top_k0/top_p1/confidence0.9/EOS; dense block-causal prefill/commit; native SDPA Flash decode or all-kept full-D128 FA4 decode. Original numeric exact scorer and prompt/tokenizer cohort. These are previously examined exploratory cohorts.

| Corrected control | Official correct | Accuracy | N | C | T | N/request | C/request | N/C | Tokens/request | EOS | Cap hits | Eligible = kept tiles | Sparsity | Instrumented GPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_native | 8/90 | 8.89% | 48,422 | 23,076 | 92,019 | 538.02 | 256.40 | 2.0984 | 1022.43 | 90/90 | 0/90 | 626,291,712 | 0% | 3920.6 |
| allkept_fa4 | 7/90 | 7.78% | 49,261 | 23,500 | 93,745 | 547.34 | 261.11 | 2.0962 | 1041.61 | 88/90 | 2/90 | 646,214,400 | 0% | 4352.0 |

N denotes denoising forward calls; C denotes canvases; T denotes generated tokens. Zero skipped tiles and zero discovery QK work for both controls. Accuracy is official exact full credit. Correct counts per seed42/43/44: native4/1/3, all-kept2/3/2 (30 problems each). Instrumented generation GPU seconds total8272.56; benchmark worker ownership8276.60 seconds, excluding qualification. These are audit-instrumented measurements, not clean latency or speedup evidence.

All-kept minus native accuracy: -1.11 percentage points; paired 95% question-cluster bootstrap interval [-8.89, +6.67] points, 30 clusters with three seeds grouped per problem, 10000 resamples. Nonsignificance does not establish noninferiority.

## Historical results remain separate

| Control campaign | Native dense | All-kept FA4 | Numerical replay status |
|---|---:|---:|---|
| Historical controls | 8/90 (8.89%) | 4/90 (4.44%) | Runtime launch/backend choices not recorded sufficiently for exact replay |
| Earlier fresh controls (2026-11-06) | 9/90 (10.00%) | 6/90 (6.67%) | Same-process repeats only; not sufficient to establish process-independent replay |
| Corrected controls (this attempt) | 8/90 (8.89%) | 7/90 (7.78%) | Both numerical choices pinned; exact cross-process and full-panel validation replays |

The historical AIME01 all-kept completion was1439 tokens; an earlier native-only diagnostic produced1164 and the earlier qualified fresh control produced1325. Those original results remain intact. The corrected all-kept completion is1267 tokens, N602, C318, exactly across both process histories and the full-panel run. Matching an old accuracy point is not proof of matching old trajectories. No claim is made that the old unlogged autotune selection has been recovered. The confirmed corrections establish a new reproducible numerical identity, and old sparse-method scores must not be treated as matched to these corrected controls until they are rerun with it.

## Evidence and execution

Source `4a5e8e94`, execution binding `ec444cd5`; [frozen protocol](../protocol.json), [CUDA interventions](../operator_receipt.json), [cross-process replay](../validation/cross_process_receipt.json), [canonical scores](../analysis001/summary.json), [paired interval](../analysis001/paired.json), [independent audit](../independent_audit.json), [completion](../final_complete.json). The separate bounded diagnosis and SDPA intervention live in `results/trado_aime_repro_20261107/diagnostic_summary001.json` and `attempt005/`.

One H100 worker at a time; 11 successful automatic nvidia-smi checks at900-second intervals plus agent checks. Final live check2026-11-07 15:08 UTC: idle0MiB,38C,no compute process. Private prompts, gold, tensor snapshots and raw generations remain in ignored private paths. No DiffusionGemma work or historical campaign modification.
