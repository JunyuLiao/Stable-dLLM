# LLaDA2.2-mini online-value investigation — supervisor review

The joint online refinement and scalar gate did not establish a general gain. The independent full-information D128 method scored 32/90 AIME and 135/164 HumanEval at about 49% tile sparsity; it is not an improved online V2. Its small AIME difference from BLASST and HumanEval advantage have wide paired intervals. The causal explanation for AIME02/04 remains unresolved. Full panel accuracy is an endpoint; local attention error is a diagnostic.

This report covers 762 new full-panel requests, 117 focused requests, 102 observation traces and separately bound native continuations. These are previously examined exploratory cohorts. Historical controls/results, failed attempts, and the stopped DiffusionGemma/other-model scope remain intact.

## Native results

Accuracy is official full credit. AIME uses 30 questions × seeds42/43/44 (90 requests); HumanEval uses164 questions, seed42. Sparsity is 1−kept/eligible physical denoising tiles, pooled over actual trajectories, including mandatory tiles. N=denoising model calls, C=canvases, T=returned output tokens. Reported N/C is pooled. EOS/cap are request counts; cap is the output-token cap, not the separate1000-call safety cap.

### AIME26

| Method | Correct / requests | Accuracy | Sparsity | N/request | C/request | N/C | T/request | EOS / cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Flash | 34/90 | 37.78% | 0.00% | 1781.88 | 204.00 | 8.735 | 6499.5 | 90 / 0 |
| All-kept FA4 | 29/90 | 32.22% | 0.00% | 1717.70 | 230.74 | 7.444 | 7356.3 | 86 / 4 |
| Original V2-CTI | 26/90 | 28.89% | 56.95% | 1200.13 | 168.27 | 7.132 | 5357.4 | 87 / 3 |
| BLASST-CTI | 33/90 | 36.67% | 51.02% | 1389.59 | 154.22 | 9.010 | 4906.4 | 90 / 0 |
| Native C-gate + V2 | 22/90 | 24.44% | 44.93% | 1426.18 | 164.80 | 8.654 | 5246.8 | 90 / 0 |
| Length V2 | 25/90 | 27.78% | 50.12% | 1769.06 | 196.99 | 8.980 | 6275.3 | 90 / 0 |
| Retained-state V2 | 28/90 | 31.11% | 52.44% | 1718.46 | 194.72 | 8.825 | 6201.8 | 90 / 0 |
| Full-D128 cumulative (separate, new) | 32/90 | 35.56% | 49.52% | 1496.63 | 178.98 | 8.362 | 5700.9 | 89 / 1 |
| Joint length + retained (new) | 28/90 | 31.11% | 49.38% | 1267.14 | 171.52 | 7.388 | 5460.9 | 87 / 3 |
| Scalar-history gate (new) | 21/90 | 23.33% | 49.60% | 1467.61 | 170.91 | 8.587 | 5441.3 | 89 / 1 |

### HumanEval

| Method | Correct / requests | Accuracy | Sparsity | N/request | C/request | N/C | T/request | EOS / cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Flash | 134/164 | 81.71% | 0.00% | 31.19 | 8.76 | 3.559 | 249.1 | 163 / 1 |
| All-kept FA4 | 138/164 | 84.15% | 0.00% | 31.42 | 8.77 | 3.581 | 249.2 | 163 / 1 |
| Original V2-CTI | 124/164 | 75.61% | 54.46% | 26.23 | 7.93 | 3.306 | 224.6 | 164 / 0 |
| BLASST-CTI | 128/164 | 78.05% | 50.10% | 28.44 | 8.26 | 3.442 | 233.5 | 164 / 0 |
| Native C-gate + V2 | 137/164 | 83.54% | 49.20% | 27.82 | 8.35 | 3.333 | 236.6 | 164 / 0 |
| Length V2 | 135/164 | 82.32% | 49.71% | 29.52 | 8.42 | 3.505 | 238.9 | 164 / 0 |
| Retained-state V2 | 128/164 | 78.05% | 51.29% | 29.00 | 8.51 | 3.407 | 241.0 | 164 / 0 |
| Full-D128 cumulative (separate, new) | 135/164 | 82.32% | 48.86% | 28.95 | 8.45 | 3.426 | 240.0 | 164 / 0 |
| Joint length + retained (new) | 131/164 | 79.88% | 48.95% | 28.95 | 8.42 | 3.438 | 238.9 | 164 / 0 |
| Scalar-history gate (new) | 135/164 | 82.32% | 48.90% | 28.21 | 8.35 | 3.380 | 236.6 | 164 / 0 |

Old V2 and C-gate AIME are not work-matched controls (56.95% and44.93% sparsity); retained-only AIME also misses48–52% at52.44%. Their historical results are preserved, not retuned. Equal pooled sparsity never means equal per-request/head/layer masks or equal total work after trajectories diverge. Native Flash and all-kept FA4 are distinct numerical controls and score differently; neither is silently substituted for the other.

## What was implemented

- `v2_cti_length_retained_r4`: Gaussian32 online CTI, current tile first, then oldest prefix. Threshold is theta×256/valid-context-length. A skipped tile updates neither retained mass nor retained output; a retained tile updates both. The mandatory-current rule, row-max tile decision and four-call reuse are preserved. This combines two previously separate refinements; it does not use future query-conditioned tile values.
- `cgate_scalar_history_r4`: compute the unchanged native C-gate weights, then replace query-specific weights by their mean over valid live rows before the V2 risk maximum. Preserve beta3/tau2.5/gamma0.65, first/reset4, prior-completed-call ordering, structural reset and four-call reuse. This tests query identity versus phase/magnitude protection; it does not fix executed-token history.
- `value_full128_cumulative_bound_r4`: independently named full-information method. Compute genuine D128 tile means, full attention output and tile softmax masses. Rank optional tiles by maximum-row p_j||mu_j−o_full||/nu with stable tile-index ties. Skip only if every valid row's cumulative triangle bound stays strictly below epsilon; current tile remains mandatory. No Gaussian sketch or future-information claim of being online.

For omitted set S with mass P_S, o_kept−o_full = sum_{j in S}p_j(o_full−mu_j)/(1−P_S). The cumulative triangle bound follows from this identity. It is a refresh-state attention statement, not a logit/accuracy guarantee and not a certificate for held calls. Full-D128 discovery has real additional PV/state/memory cost; the reservation health log peaked at75,046MiB device usage without OOM. The full-D128 panels recorded33.63GiB maximum per-request PyTorch peak allocation; total device usage also includes allocator reservations and other owned CUDA memory.

Source review of `experiments/numerical_qk_reuse/llada_refinement_runtime.py` (the sparse consumer call after both refresh/held branches) and `v2_current_tile_init.py` confirms that the preserve-mass running state is a selection surrogate. There is no refresh-only corrected attention output returned to the model in this frozen adapter: it consumes the selected mask with the same FA4 path in both phases. The actual original FA4 consumer recomputes and renormalizes attention on retained support on refresh as well as held calls. Removing skipped mass from the selector state better aligns that state with the sparse consumer, but future tiles can change earlier skip errors. Equal-mass values0(current),0(skipped),3(later kept) have zero local first-skip error yet dense output1 versus sparse1.5 under either recurrence. The joint experiment therefore tests an incomplete remedy, rather than a proof that the mismatch is solved.

## Calibration and fixed setup

All new cells calibrate independently on the existing six-ID count-only manifest, seed42, at most8 log-space candidates. Choice uses closest physical tile sparsity to50%; no gold, score, extraction, parseability or output length is a selection criterion. Thresholds are frozen before focused evaluation; unchanged for the subsequent full panels. Focused misses are retained (D128 HE52.69%; scalar AIME44.91%). Full-panel choices/rationales were separately committed before full accuracy; no final accuracy-directed retuning occurred.

| New arm | Task | Parameter | Count calibration SP | Full SP | Focused correct | Focused SP |
|---|---|---:|---:|---:|---:|---:|
| Full-D128 cumulative (separate, new) | aime26 | 0.0168231544317 | 50.80% | 49.52% | 16/33 | 48.73% |
| Full-D128 cumulative (separate, new) | humaneval | 0.126844864198 | 50.68% | 48.86% | 3/6 | 52.69% |
| Joint length + retained (new) | aime26 | 0.0622238164998 | 51.31% | 49.38% | 10/33 | 48.11% |
| Joint length + retained (new) | humaneval | 0.17364593351 | 50.16% | 48.95% | 6/6 | 50.42% |
| Scalar-history gate (new) | aime26 | 0.0107617551058 | 48.05% | 49.60% | 12/33 | 44.91% |
| Scalar-history gate (new) | humaneval | 0.382647066971 | 50.06% | 48.90% | 5/6 | 51.33% |

Frozen model revision e4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5 and numerical snapshot224f8f11173bd16e5cf10054a963c74233758cf2; original BF16 QKV and full-D128 FA4 rounding. Batch1, all20 denoising layers, Q128/KV64, dense prefill/commit, four-call mask reuse, no cross-canvas carry. Native block32, steps32, M2T0.5, T2T0, max post16, temperature0, EOS, loop escape, structural edits and1000-call safety cap unchanged. AIME cap32768, HumanEval cap1024; exact historical prompts/inputs, tokenizer and official scorers. All new panels have zero1000-call safety-cap canvases. One H100 computational worker under exclusive-process/privateMPS; old controls qualified under the same numerical/runtime identity and exact replay, not merely matching scores. Inherited Yuhan map reuse and Junyu Gaussian32 value routing remain distinct provenance.

## Paired uncertainty

Unadjusted question bootstrap,10000 resamples, seed738; AIME's three seeds stay in the same problem cluster (30 clusters). HumanEval has164 clusters. Full paired results against every retained control and other new arm are in `supplement_attempt002/paired_all.json`. Intervals crossing zero neither demonstrate equivalence nor establish noninferiority.

| New arm minus reference | AIME delta pp [95% CI], gains/losses | HumanEval delta pp [95% CI], gains/losses |
|---|---|---|
| Joint length + retained (new) − BLASST-CTI | -5.56 [-21.11, +11.11], 8/13 | +1.83 [-3.66, +7.32], 12/9 |
| Joint length + retained (new) − Length V2 | +3.33 [-10.00, +16.69], 9/6 | -2.44 [-7.32, +2.44], 7/11 |
| Scalar-history gate (new) − Native C-gate + V2 | -1.11 [-14.44, +12.22], 6/7 | -1.22 [-3.66, +1.22], 1/3 |
| Full-D128 cumulative (separate, new) − BLASST-CTI | -1.11 [-16.67, +14.44], 9/10 | +4.27 [-1.22, +9.76], 14/7 |
| Full-D128 cumulative (separate, new) − Native C-gate + V2 | +11.11 [-4.44, +26.67], 15/5 | -1.22 [-5.49, +3.05], 6/8 |

## Findings and causal limits

1. **Length allocation changes real work, but is not the established cause of the AIME gap.** Fixed prompt-tercile outcomes (short/middle/long,30 requests each) are BLASST21/4/8, old length12/4/9, joint15/9/4, fullD12816/9/7 and scalar15/3/3. The joint arm redistributes gains and losses rather than consistently repairing the short-prompt failures. Prompt length was not intervened upon. Exact historical tercile assignments were reused; current-KV bins, phase, layer/head and relative KV thirds are separately reported. Post-generation length strata are descriptive.
2. **Projection is not strongly implicated at the sampled states.** At AIME >=1024-key captures, Gaussian32 length risk gives normalized output error0.00989 at56.50%SP versus fullD128 length0.00977 at56.32%; raw/centered scale differs about4–6%. These are same-state deployed-threshold associations with slightly different masks/counts, not universal exoneration. Full-dimensional online selection and centered normalization were implemented/probed but not promoted to full native arms.
3. **Dense fidelity alone cannot explain BLASST's success.** AIME02/04 are denseFlash0/3 while BLASST3/3 each. FullD128 still scores0/3 on each. AIME16 instead loses a correct dense/original-V2 result under length and C-gate; joint stays0/3, separate cumulativeD128 restores3/3. The latter changes several things, so projection is not isolated as the cause. Successful06/08 remain3/3 with joint/D128. No causal claim that prompt length itself caused these outcomes.
4. **First-divergence continuation results are limited but real.** Two immutable attempts contain55 branches each, with15 exact request-start shams each. Fixed layer9 interventions changed no AIME tiles. The prospective first-different-mask-layer amendment repaired HumanEval110 with a single length->BLASST substitution (8 changed tiles, retained24->30); count-search repair changed3 tiles but retained24->25 and matched only13/16 heads. This supports sensitivity to that decision, not a perfectly matched-budget causal advantage. No tested first-divergence single-layer change repaired AIME02/04/16. Natural and reverse branches, nulls and regressions remain in the records.
5. **C-gate's event semantics differ from actual executed stability, without an established accuracy bug.** Native LLaDA performs T2T, loop escape and edits; it is not monotone unmasking. Among gate traces, AIME has1086 T2T flags,52 loop replacements and305 rewritten rows retaining a positive legacy stable-run count, out of325920 row-calls; HumanEval has20/0/1 out of5536. Most predicted/executed disagreements are still-masked predictions, not proven stability errors. Execution-reset observation was implemented but not promoted: consequential harmful mask changes were not demonstrated. Old first/reset4 dominance (81.36%HE versus45.87%AIME refresh events) confounds query identity with phase protection.
6. **Query identity has no demonstrated consistent benchmark advantage here.** Same-state true/scalar/permuted masks/errors are close; at sampled AIME >=1024 states all three error means are0.001959 with39.398%SP. Full native scalar gating scores135HE versus137native (one gain/three losses), and21AIME versus22native (six gains/seven losses, with unequal AIME work). This does not prove identity useless. Early single-layer scalar/permutation branches changed no tiles. The later-history continuation below demonstrates a specific query-assignment effect, with unequal counts; it does not establish consistent query-identity benefit. The exact weighted-risk voting audit is separate because maximum weight is not automatically the max-risk voting row.

## Physical work and accounting

`results.csv` and `summary.json` include N/C/T totals, exact eligible/kept/skipped tile counts, mean-request and pooled sparsity, QK discovery pairs, selector dimensions, value-token counts and instrumented generation seconds. Full128 value tokens mean full-dimensional statistic/PV inputs; online value tokens mean Gaussian32 projection inputs. Neither is a measured FLOP or clean timing count. Refresh/held layer-call counters are in the candidate summaries. No hidden model forwards were added. Diagnostic QK/statistics and calibration are additional work outside primary-panel counters.

| New arm / task | Eligible | Kept | Skipped | Discovery QK pairs | Value-input tokens | Instrumented generation s |
|---|---:|---:|---:|---:|---:|---:|
| Full-D128 cumulative (separate, new) / humaneval | 9,592,960 | 4,905,446 | 4,687,514 | 7,324,631,040 | 57,223,680 | 691.33 |
| Full-D128 cumulative (separate, new) / aime26 | 2,596,498,880 | 1,310,765,811 | 1,285,733,069 | 1,733,212,897,280 | 13,540,725,760 | 16716.17 |
| Joint length + retained (new) / humaneval | 9,620,800 | 4,911,743 | 4,709,057 | 7,295,139,840 | 56,993,280 | 697.89 |
| Joint length + retained (new) / aime26 | 2,209,087,040 | 1,118,157,175 | 1,090,929,865 | 1,613,082,460,160 | 12,602,206,720 | 14338.22 |
| Scalar-history gate (new) / humaneval | 9,248,000 | 4,725,503 | 4,522,497 | 7,047,086,080 | 55,055,360 | 690.54 |
| Scalar-history gate (new) / aime26 | 2,390,526,720 | 1,204,825,177 | 1,185,701,543 | 1,598,870,323,200 | 12,491,174,400 | 16228.02 |

Full-panel mandatory/optional totals are in `supplement_attempt002/mandatory_optional.json`; mandatory work is one current tile/head/layer/call. Full-panel position accounting is relative KV thirds, **not** exact prompt/generated separation. Exact prompt-only/mixed/generated/current accounting is available only for the additional five-request replay probe; this coverage gap is explicit. Native output caps and held support can change total work substantially. Instrumented seconds include synchronization/instrumentation and are not clean GPU busy time or proof of speedup. Worker wall accounting includes loading/compilation/calibration/diagnostics separately where receipts exist; it must not be presented as disjoint CUDA-event component time.

HumanEval new arms: fullD128161 substantive entry-point functions/3syntax errors; joint160/4; scalar163/1. No extracted docstring-only or stub-only functions in these panels. Official pass counts remain135/131/135: syntax and substantive output are not correctness. The old early-EOS fix remains discarded; native EOS is untouched.

## Qualification, negative attempts and review map

-18 focused CPU tests passed;40 CPU/CUDA genuine-D128 mask/FP32 consumer cases passed with unchanged0.004 relative-L2 gate.30 native control replays exactly matched historical tokens/hashes,N/C/T andtiles; observation AST preserves native operations.102 traces replay exactly. Deterministic request-start branches replace serialized checkpoints; sham continuations include native RNG/loop behavior in end-to-end replay.
-Independent full-information math audit attempt001 failed near-unit-mass FP32 identity tolerance3e-5 (3.86e-5 constant-value case), and is preserved. Attempt002 uses independent normalized FP64 identity/bound references (40cases), without changing the FP32 selector, model activations, consumer or thresholds. Floating-point cancellation near total omission remains a limitation; an exact-arithmetic bound is not a native floating-point proof.
-`results/llada_online_v2_investigation_20261110/attempt001/final_audit/attempt001/` independently rescored879focused/full requests with zero differences, checked96shards, source/model/input/scorer/private-hash/count/calibration bindings, allocation conservation and1492unchanged historical files. It covers the original110continuations; later bounded diagnostics have their own closing audit. Private text, gold, tokens, weights and native events stay ignored; only numeric records, hashes and receipts are publishable.
-Online frozen protocol: `results/llada_online_v2_investigation_20261110/attempt001/protocol.json`; source spec `docs/LLADA_ONLINE_INVESTIGATION_20261110.md`. Separate candidate protocols and full decisions sit in each root. The scored-record/source hashes are in the independent audit and `publication_receipt.json`.
-No uniform every-call-refresh native arm, centered-normalization native arm, online-full128 native arm or execution-history-reset native arm was promoted. Their causal effects remain unresolved. Current data do not justify a single root cause for02/04/16 or a claim that lower attention error must improve answers. Target a measured harmful decision before another repair; retain scalar/history and initial protection as distinct hypotheses.

## Closing diagnostic and resource receipts

The independently frozen later-context/native-history continuations and count-matched attention-error/voting probe were running when the initial report text was assembled; they have now completed and passed the closing audit below. Resource release is recorded only after the final reviewable report. Full benchmark numbers and all thresholds above remain frozen.


### Later-context/native-history continuations (attempt003)

The separately frozen24 branches completed. Eight shams exactly reproduced their original outputs/counts; no full-panel threshold or formula changed. Four reachable AIME4K sites (length02/06 and BLASST02/04) each had sham, natural alternate-mask and count-search branches. Length02 remained wrong; length06 remained correct; BLASST02/04 remained correct after the tested reverse substitutions. Six other planned4K sites were not reached by native generation and were recorded as such. These tests changed dozens to >100tiles in some layers, yet did not explain the answer gap.

Four later nonuniform-history refresh sites tested scalar/permuted weights while leaving the later native policy unchanged. AIME06 remained correct (scalar changed1tile; permutation0); AIME16 stayed wrong (both changed1tile). HumanEval99 stayed wrong (scalar5/permutation4changes). HumanEval110 scalar changed2tiles and stayed wrong, while permutation changed2tiles and repaired0->1 at layer0, relative attention-output L2 change0.04533. The latter kept56 versus58tiles and matched only14/16head counts. This is a specific causal sensitivity to a weight-to-query assignment at a predetermined boundary; it is not an exact-budget test, proof of beneficial query identity in general, or a deployed new method. It also shows why early null interventions did not exonerate later query weighting. All branches, nulls and unreached sites are retained in continuations/attempt003.


### Exact-count attention/error and query voting probe

Five fixed native replay requests (AIME02 length; AIME06/16 and HumanEval99/110 C-gate) matched historical outputs,N/C/T and tiles exactly. Selected states span first-canvas calls, reached1K/4K/8K crossings and a nonuniform-history refresh, at layers0/9/19. The seven-point threshold search uses only counts, targets BLASST per head, and excludes unattainable and all-kept/current-only heads from the conditional comparison. These samples are selected development evidence, not an unbiased model-wide estimate. Different candidate rows below have different attainable subsets; their BLASST reference means therefore differ.

| Task / selector | Exact heads / all | Nontrivial exact | Output error / value RMS | BLASST same heads | Retained mass | BLASST mass |
|---|---:|---:|---:|---:|---:|---:|
| aime26 / length | 696/816 | 105 | 0.013988 | 0.014160 | 0.97162 | 0.97134 |
| aime26 / retained | 696/816 | 105 | 0.014298 | 0.014504 | 0.97119 | 0.97080 |
| aime26 / full128_length | 693/816 | 102 | 0.013370 | 0.013585 | 0.97233 | 0.97207 |
| humaneval / length | 343/384 | 216 | 0.031291 | 0.031459 | 0.92882 | 0.92891 |
| humaneval / retained | 352/384 | 225 | 0.032431 | 0.032253 | 0.92492 | 0.92566 |
| humaneval / full128_length | 336/384 | 209 | 0.031024 | 0.031150 | 0.92887 | 0.92904 |
| humaneval / gate_true | 340/384 | 213 | 0.031376 | 0.031470 | 0.92757 | 0.92777 |
| humaneval / gate_scalar | 344/384 | 217 | 0.031813 | 0.031994 | 0.92650 | 0.92680 |

This does not support the claim that BLASST universally selects the better approximation at equal head budgets. Mean differences are small and many masks coincide. It also does not establish that value information is useless: same-mass tile means remain relevant to attention error, while local surrogate state, shared-row maximum, future tiles, held reuse and nonlinear trajectory decisions separate that error from answer quality.

The new weighted-risk voting reconstruction exactly reproduced native C-gate masks at all57sampled head/layer states. Query weights changed the argmax-risk row in395/6480valid tile decisions (141/5088AIME;254/1392HE), with36nonuniform-weight states. These are actual weighted-risk voting rows, not the earlier max-weight proxy. Thus query identity affects the decision mechanism even though full scalar gating did not improve the panels consistently.

Count-matched held/fresh HumanEval subsets do not show uniform aging damage: length selector82attainable heads had held0.023883 versus fresh0.025295 normalized error; gate73heads had held0.023991 versus fresh0.024503. No nontrivial exact held/fresh AIME matches were attained in this small probe. This cannot establish that reuse is harmless or that global R1 would help. The native every-call-refresh causal arm remains unrun. Exact prompt/generated/current tile classifications are in matched_probe/attempt002/positions.jsonl for these five requests only; full-panel position evidence remains KV thirds.

### Final audits and reviewer decisions

The original independent full-panel audit plus `attempt001/closing_audit/attempt001/` verify879focused/full scores,134continuation scores,38exact shams,102original traces and5extra replay requests;1492historical files remain unchanged. Closing privacy inspection checked632public JSON files and verified private inputs/generations are not tracked. Original worker brief sections1–12 are byte-for-byte unchanged. Public numeric/scored records and protocols retain source/scorer/model/input bindings; pending private review does not require a new GPU run.

Primary-panel instrumented generation sums49,362.18seconds; separate count-only calibration sums11,022.32seconds. Later24continuation worker wall time2,384.47seconds and five-request probe464.34seconds include loading/instrumentation. These categories are not clean GPU busy time and must not be added to overlapping worker accounting as a speed metric. `resource_accounting_partial.json` intentionally labels missing qualification/loading component breakdown; the closing receipt completes the later-stage counters. Health logging remained automatic at900seconds (112checks by closing audit, maxgap900.44s), with hourly interactive checks; no driver error or peer workload was disturbed.

Recommended supervisor interpretation: do not promote joint length-retained or scalar gating as a generally improved online method from this panel. Keep fullD128 cumulative as a separate, costly attention-bound direction. Before another online revision, target a particular later harmful decision and require matched-count native repair; the single HE110 permutation repair is a useful case, not a validated formula. AIME02/04 benefits are still unexplained; AIME16 restoration by the multi-change full-information arm does not isolate a cause. No formula or sampler changes were made after seeing full results, and no speedup/noninferiority/superiority conclusion is claimed.


### Resource release and supervisor hand-back

Reservation released through the tested tool on2026-11-11 at10:27UTC after generation, official scoring, independent audits and the reviewable report. Fresh nvidia-smi verified DEFAULT compute mode,0MiB,0%utilization and no compute clients; owned keeper/MPS exited. `resource_release.json` binds the release receipt. No further model work is scheduled. Main-agent independent scientific review remains pending; this report is worker evidence, not a claim that a supervisor has approved it.
