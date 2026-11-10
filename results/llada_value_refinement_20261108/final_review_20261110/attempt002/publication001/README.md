# Final review: LLaDA2.2-mini value-method refinement

All authorized panels are complete: nine HumanEval arms (1,476 requests) and seven AIME26 arms (630 requests), totaling2,106requests. The worker recorded the user instruction to stop AIME after retained-support V2; BLASST×value and early-refresh C-gate were cancelled before generation on AIME. Their HumanEval panels remain complete.

**Conclusion:** Native C-gated V2-CTI is strongest among tested sparse HumanEval arms (137/164); length adaptation reaches135/164. BLASST-CTI is strongest among tested sparse AIME arms (33/90). No tested refinement demonstrates a consistent improvement across both tasks. These are previously examined exploratory cohorts, with unadjusted paired intervals and several unmatched-sparsity cells.

## AIME26:30questions×3seeds

| Method | Correct | Accuracy | Calibration → full sparsity | N/request | C/request | N/C | Tokens/request | EOS / cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Flash | 34/90 | 37.78% | 0% | 1781.88 | 204.00 | 8.735 | 6499.5 | 90/0 |
| All-kept FA4 | 29/90 | 32.22% | 0% | 1717.70 | 230.74 | 7.444 | 7356.3 | 86/4 |
| V2-CTI | 26/90 | 28.89% | 50.91% → 56.95%† | 1200.13 | 168.27 | 7.132 | 5357.4 | 87/3 |
| BLASST-CTI | 33/90 | 36.67% | 51.37% → 51.02% | 1389.59 | 154.22 | 9.010 | 4906.4 | 90/0 |
| Native C-gated V2-CTI | 22/90 | 24.44% | 48.49% → 44.93%† | 1426.18 | 164.80 | 8.654 | 5246.8 | 90/0 |
| Length-adapted V2 | 25/90 | 27.78% | 50.98% → 50.12% | 1769.06 | 196.99 | 8.980 | 6275.3 | 90/0 |
| Retained-support V2 | 28/90 | 31.11% | 50.86% → 52.44%† | 1718.46 | 194.72 | 8.825 | 6201.8 | 90/0 |

## HumanEval:164questions

| Method | Correct | Accuracy | Calibration → full sparsity | N/request | C/request | N/C | Tokens/request | EOS / cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Flash | 134/164 | 81.71% | 0% | 31.19 | 8.76 | 3.559 | 249.1 | 163/1 |
| All-kept FA4 | 138/164 | 84.15% | 0% | 31.42 | 8.77 | 3.581 | 249.2 | 163/1 |
| V2-CTI | 124/164 | 75.61% | 49.82% → 54.46%† | 26.23 | 7.93 | 3.306 | 224.6 | 164/0 |
| BLASST-CTI | 128/164 | 78.05% | 51.88% → 50.10% | 28.44 | 8.26 | 3.442 | 233.5 | 164/0 |
| Native C-gated V2-CTI | 137/164 | 83.54% | 50.22% → 49.20% | 27.82 | 8.35 | 3.333 | 236.6 | 164/0 |
| Length-adapted V2 | 135/164 | 82.32% | 50.85% → 49.71% | 29.52 | 8.42 | 3.505 | 238.9 | 164/0 |
| Retained-support V2 | 128/164 | 78.05% | 50.18% → 51.29% | 29.00 | 8.51 | 3.407 | 241.0 | 164/0 |
| BLASST × value | 130/164 | 79.27% | 49.36% → 49.00% | 29.23 | 8.35 | 3.502 | 237.2 | 164/0 |
| C-gate + early history refresh | 130/164 | 79.27% | 48.34% → 49.63% | 27.54 | 8.20 | 3.360 | 232.1 | 164/0 |

†Outside48–52% full-panel target: AIME V2 56.95%,C-gate44.93%,retained-support52.44%;HumanEval V2 54.46%. All calibrations reached48–52%; final drift is retained without retuning. These cells cannot support an exact matched-sparsity claim. N=denoising forwards,C=canvases,T=output tokens. All16panels have zero native1000-call safety-cap canvases.

## What changed and what the native results establish

- **Length adaptation:** tau(L)=theta*256/L, leaving the preserve-mass recurrence and reuse unchanged. HumanEval124→135correct, with more consumer work (54.46→49.71%sparsity). AIME26→25correct while N/request rises1200.13→1769.06(+47.4%). It makes allocation much more uniform without establishing an accuracy benefit on AIME. In AIME contexts8192–16383tokens, sparsity falls68.51→51.65%,close to BLASST53.08%; for256–511tokens it rises3.52→28.34%,close to BLASST30.86%. Comparable length allocation is therefore insufficient by itself to match BLASST accuracy.
- **Retained-support recurrence:** skipped mass no longer enters the running denominator; the projected selector state follows the retained support consumed by FA4. It changes neither EOS nor the consumer. HumanEval124→128,AIME26→28, but AIME N/request rises43.2%. The paired gains are uncertain; it does not outperform BLASST in these panels. Fixing a surrogate mismatch does not guarantee preservation of final dense output or task quality.
- **BLASST×value:** exp(maximum_gap)*(1+min(normalized_value_discrepancy,2)), with retained-support value state, current-first initialization and all-seen maximum updates. HumanEval128→130correct,9paired gains/7losses; +1.22pp CI[-3.66,+6.10]. Its implementation performs two QK discovery passes,15.05B total QK pairs versus7.15B for BLASST. AIME was cancelled, so no cross-benchmark conclusion.
- **Native C-gate:** causal confidence/acceptance/stability weights multiply row risk before Q128 aggregation. The primary first/reset weight4 and sampler remain unchanged. Recalibrated HumanEval137correct at49.20%sparsity, but AIME22correct at44.93%sparsity, despite retaining more than V2. It is not a consistently useful protection policy across these tasks.
- **Early history refresh:** add a selection at call2 after canvas/edit reset while retaining regular four-call refresh. On HumanEval it lowers the share of uniform-weight4 selection events from81.36% to46.10%, but accuracy falls137→130(5gains/12losses) and QK discovery rises6.96B→12.07B(+73.4%). This revision did not help; AIME was cancelled.

## Paired accuracy differences

| Benchmark | Comparison | Difference | 95% question-cluster interval | Gains / losses |
|---|---|---:|---:|---:|
| aime26 | BLASST-CTI − V2-CTI | +7.78pp | [-10.00,+25.56]pp | 16/9 |
| aime26 | Length-adapted V2 − V2-CTI | -1.11pp | [-18.89,+16.67]pp | 12/13 |
| aime26 | Retained-support V2 − V2-CTI | +2.22pp | [-14.44,+18.89]pp | 13/11 |
| aime26 | Native C-gated V2-CTI − BLASST-CTI | -12.22pp | [-27.78,+2.22]pp | 4/15 |
| humaneval | Native C-gated V2-CTI − V2-CTI | +7.93pp | [+2.44,+13.41]pp | 17/4 |
| humaneval | Length-adapted V2 − V2-CTI | +6.71pp | [+0.61,+12.80]pp | 18/7 |
| humaneval | Length-adapted V2 − BLASST-CTI | +4.27pp | [-1.83,+10.37]pp | 16/9 |
| humaneval | BLASST × value − BLASST-CTI | +1.22pp | [-3.66,+6.10]pp | 9/7 |
| humaneval | C-gate + early history refresh − Native C-gated V2-CTI | -4.27pp | [-9.15,+0.61]pp | 5/12 |

AIME has30independent question clusters, grouping42/43/44; request-level gains/losses are not independent trials.10,000bootstrap draws,seed738. Wide AIME intervals do not establish equivalence or noninferiority.

## HumanEval completeness

| Method | Substantive function | Syntax error | Docstring-only |
|---|---:|---:|---:|
| Dense Flash | 160/164 | 4 | 0 |
| All-kept FA4 | 162/164 | 2 | 0 |
| V2-CTI | 155/164 | 3 | 6 |
| BLASST-CTI | 160/164 | 3 | 1 |
| Native C-gated V2-CTI | 163/164 | 1 | 0 |
| Length-adapted V2 | 160/164 | 4 | 0 |
| Retained-support V2 | 161/164 | 3 | 0 |
| BLASST × value | 159/164 | 4 | 1 |
| C-gate + early history refresh | 158/164 | 4 | 2 |

## Diagnostic interpretation

Six previously examined requests, three per task;114same-Q/K/V layer states from all-kept trajectories at layers0/9/19,canvases1/4,calls1–4. Actual-policy threshold sweeps choose by tile count only; diagnostic per-head thresholds are not deployed end-to-end policies. Preserve-mass V2 versus BLASST at exactly matched per-head counts: HumanEval648/720matched cases,IoU.9869,mean output error/valueRMS.03284 versus.03195,retained mass92.85% versus93.06%;AIME1072/1104,IoU.9983,error.006393 versus.006388. BLASST has a small HumanEval error edge on this sample; near-identical masks do not establish accuracy equivalence. Early all-kept-path states underrepresent long native trajectories, and the diagnostic does not prove the causal origin of benchmark gaps.

Preserve-mass state is selector-only on both refresh and reuse; FA4 recomputes ordinary masked attention. Equal-mass tile means0(current),0(skipped),3(retained) yield surrogate/dense1but retained-only1.5: zero local skip error is insufficient after later tiles change the retained output. Retained-support V2 aligns this projected state with the consumer, but is still a local greedy rule. Gaussian32 can miss full-dimensional directions. The results do not establish that value information is useless or that BLASST is intrinsically optimal.

Use corrected diagnostic analysis/attempt003. The earlier mass-ranking CPU control mishandled padded rows; its failed result and the separate API/sandbox-start failures remain preserved. The other1,344diagnostic records are unchanged. None of these CPU corrections changed generation sources.

## Setup and audit

LLaDA2.2-mini revisione4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5; numerical snapshot224f8f11; frozen sourceefd3cee2,CPUdiagnostic-only recoverycc1c2996/binding1222dfe9. AIME30×seeds42/43/44,output cap32768;HumanEval164seed42,cap1024. Official numeric exact/isolated functional scorers. Native block32,steps32,M2T.5,T2T0,max_post_steps16,temperature0,EOS,structural edits and loop escape unchanged.

All20denoising layers,Q128/KV64,full-D128 pinnedFA4consumer,dense prefill/commit,four-call reuse,no cross-canvas carry. Early2arm adds a selection only. DenseFlash explicitly pins native SDPA Flash; it is not the old automatic-backend dense control. All arms use the same reserved exclusive-process/private-MPS configuration. Yuhan inherited map reuse and Junyu value-direction methods remain separate provenance.

Six count-only prompt-length-stratified development items per sparse cell,seed42,at most8candidates,independent thresholds; no gold/correctness/parseability/output-length tuning and no final sparsity retry. Calibration is transductive. Per-request,context-length,layer/head,phase and tile-position allocation is retained. Pooled sparsity weights large-work trajectories; it is not mean request sparsity.

Independent review passed:2,106official scores exactly reproduce the worker/partial scores;128complete shards;28source fingerprints;model-file identity stats;20CPUtests;80CUDA/mask/FP32checks;native replay gates;private output/count/prompt/seed/cap joins;calibration reconstruction;allocation totals;1462historical hashes unchanged. A full extra read-only historical replay comparison confirms164/164HumanEval and90/90AIMEall-kept output/count identities. No generation failures.

Automatic reservation health log:174checks through2026-11-10T02:33:28.424530+00:00,maximum gap900.41s;zero driver-failure strings or multiple compute clients. The execution worker checked interactively hourly, while the holder maintained the requested900sautomatic schedule.

The report corrects discovery accounting by adding the hybrid’s separately recorded second QK pass. GPUseconds are instrumented request/generation accounting, not clean GPUbusy time or end-to-end latency comparisons. Deferred telemetry and compilation are not isolated as clean timings. No speedup is inferred from sparsity, N or these timings.

All failed/historical/stopped scopes remain untouched. GPU reservation is released only after this report and audit are complete; see resource_release.json for the final receipt.

- [Full numeric table: totals, calibration, thresholds, work, GPU accounting](../results.csv)
- [Paired intervals](../paired.json)
- [Fine-grained allocation](../allocation.json)
- [Fixed prompt terciles](../prompt_terciles.json)
- [Independent audit](../audit.json)
- [Independent official score replay](../scorer_replay.json)
