# Fresh DiffusionGemma sparse attention: completed exploratory evaluation

All 2,286 primary generations are complete and officially scored, with independent rescoring and mixed-provenance/source/fairness/shard/privacy/historical-integrity audits. The study implements six fresh GLOBAL selectors, uniform four-call reuse, and three fresh dense/all-kept controls. These are previously examined exploratory cohorts; calibration uses benchmark-derived prompts for tile counts only.

Length-adapted V2 has the highest observed AIME score (54/90), followed by cumulative D512 (53/90), against corrected dense 47/90. V2 and BLASST each score 48/90. HumanEval scores are 157/164 for V2, 158/164 for BLASST/dense, and 159/164 for length-V2/C-gate/cumulative. These small quality differences and unmatched full-panel work do not establish universal method superiority or noninferiority.

## Setup and controls

`DiffusionGemma-26B-A4B-it` revision `f7f5b7f5fa82ffc52addd066915886d497f5517b`, BF16, batch 1, one H100. GLOBAL layers 5/11/17/23/29 have 16 query heads, 2 KV heads, D512; only GLOBAL denoising is sparse. The other 25 LOCAL layers, prefill and commit remain native dense. Decisions are per-query-head Q128/KV64; the rows 32 consumer physically skips retained-list QK/PV tiles. All four or five KV64 tiles overlapping the 256-token current canvas are mandatory. Refresh calls 1/5/9/... use current Q/K/V; hold three calls; reset at each canvas/request. No sticky retention, cross-canvas carry, extra model forward or sampler/EOS/stopping change.

AIME26:30 problems × panel seeds 42/43/44 (90 requests), official numeric final-response scoring. HumanEval:164 problems × seed 42, official sandboxed functional tests on extracted complete functions. Both retain thinking and 8192 new-token caps, native 48-call canvas limit, and native proposal/acceptance/re-noising/confidence/stability/entropy/temperature rules. Exact prompt, tokenizer, checkpoint, scorer and SHA-derived per-question RNG identities are frozen. Returned token length includes thinking.

Numerical runtime is explicitly amended: mode 3/backend=eager/native custom_ops=all with actual FULL or PIECEWISE CUDA graphs and native FA4,6 GiB KV cache, max context 12288, private MPS. This is not enforce_eager. Default Inductor failed pre-sampling cross-process native-logit reproducibility; its precise offending operation remains unresolved. No old Inductor timing or accuracy is pooled. All compared arms share the qualified runtime, and eight full-request replays verified exact outputs/N/C/T/work after reservation reacquisition.

FULL and PIECEWISE native controls have identical output hashes and N/C/T for 254/254 requests. All-kept uses the fresh D512 consumer and changes output hashes for 254/254, despite operator qualification; its accuracy is 50/90 AIME and 157/164 HumanEval. It remains a separate matched-consumer control, rather than being treated as numerically identical to native dense.

## Accuracy, trajectory and actual tile sparsity

## aime26

| Method | Correct | Accuracy | N/req | C/req | N/C | T/req | GLOBAL sparsity | EOS / cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL dense | 47/90 | 52.22% | 278.28 | 21.86 | 12.73 | 5257.9 | 0.00% | 55 / 35 |
| PIECEWISE dense | 47/90 | 52.22% | 278.28 | 21.86 | 12.73 | 5257.9 | 0.00% | 55 / 35 |
| All-kept | 50/90 | 55.56% | 301.87 | 23.10 | 13.07 | 5580.6 | 0.00% | 54 / 36 |
| Mass ranking | 47/90 | 52.22% | 206.51 | 12.00 | 17.21 | 2716.8 | 48.93% | 78 / 12 |
| V2-CTI | 48/90 | 53.33% | 302.78 | 23.36 | 12.96 | 5647.5 | 48.81% | 53 / 37 |
| BLASST-CTI | 48/90 | 53.33% | 288.80 | 22.48 | 12.85 | 5427.5 | 45.05% | 53 / 37 |
| Length V2-CTI | 54/90 | 60.00% | 293.19 | 23.23 | 12.62 | 5621.7 | 45.08% | 56 / 34 |
| C-gated V2-CTI | 48/90 | 53.33% | 286.14 | 22.46 | 12.74 | 5419.1 | 49.52% | 55 / 35 |
| Cumulative D512 | 53/90 | 58.89% | 285.72 | 22.67 | 12.61 | 5467.5 | 49.82% | 56 / 34 |

N counts actual denoising calls; C counts started canvases including native lookahead; T counts returned tokens. N/C is pooled. Sparsity counts physical GLOBAL Q128/KV64 denoising tiles, including mandatory support. LOCAL/prefill/commit stay dense.

## humaneval

| Method | Correct | Accuracy | N/req | C/req | N/C | T/req | GLOBAL sparsity | EOS / cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL dense | 158/164 | 96.34% | 47.10 | 6.20 | 7.59 | 1198.3 | 0.00% | 164 / 0 |
| PIECEWISE dense | 158/164 | 96.34% | 47.10 | 6.20 | 7.59 | 1198.3 | 0.00% | 164 / 0 |
| All-kept | 157/164 | 95.73% | 48.08 | 6.18 | 7.78 | 1195.8 | 0.00% | 164 / 0 |
| Mass ranking | 149/164 | 90.85% | 39.67 | 2.54 | 15.64 | 281.8 | 39.53% | 164 / 0 |
| V2-CTI | 157/164 | 95.73% | 51.29 | 6.48 | 7.92 | 1267.9 | 58.73% | 163 / 1 |
| BLASST-CTI | 158/164 | 96.34% | 52.10 | 6.18 | 8.43 | 1193.0 | 52.36% | 164 / 0 |
| Length V2-CTI | 159/164 | 96.95% | 51.09 | 6.26 | 8.16 | 1214.7 | 54.22% | 164 / 0 |
| C-gated V2-CTI | 159/164 | 96.95% | 53.63 | 6.55 | 8.18 | 1297.9 | 67.84% | 162 / 2 |
| Cumulative D512 | 159/164 | 96.95% | 51.35 | 6.26 | 8.21 | 1205.0 | 58.91% | 163 / 1 |

N counts actual denoising calls; C counts started canvases including native lookahead; T counts returned tokens. N/C is pooled. Sparsity counts physical GLOBAL Q128/KV64 denoising tiles, including mandatory support. LOCAL/prefill/commit stay dense.


EOS/stop means the native finish-reason category. N counts every actual denoising call; C counts started canvases including native lookahead before completion. Committed canvases are reported separately in the machine-readable table. Pooled N/C does not by itself measure convergence quality. Mass ranking uses fewer calls and returns much shorter output, while requiring more calls per canvas: AIME17.21 versus dense 12.73, and HumanEval 15.64 versus 7.59. Its fewer calls therefore do not show faster canvas convergence. This trajectory observation does not establish the specific attention perturbation causing any answer failure.

Tile sparsity is actual GLOBAL denoising Q128/KV64 physical consumer work including mandatory tiles, not model FLOPs, KV-read savings or speedup. LOCAL work is a mapped legal Q128/KV64 denominator, not a measurement of native packed CTAs. Approximately 50% GLOBAL tile sparsity corresponds to roughly 17–19% of the combined mapped denoising-tile denominator on AIME, and about 7–17% on HumanEval across these arms. See `accuracy_denoising_work.csv` for totalN/C/T, committedC, cap hits, eligible/kept/skipped tiles, token-pair counts and overall mapped denominators.

## Calibration and fairness

| Task | Method | Threshold | Calibration sparsity | Full sparsity | Candidates |
|---|---|---:|---:|---:|---:|
| aime26 | V2-CTI | 0.028463208 | 51.76% | 48.81% | 10 |
| aime26 | BLASST-CTI | 7.25 | 46.82% | 45.05% | 10 |
| aime26 | Length V2-CTI | 0.46927896 | 48.38% | 45.08% | 10 |
| aime26 | C-gated V2-CTI | 0.094877358 | 53.01% | 49.52% | 10 |
| aime26 | Cumulative D512 | 0.17451715 | 51.08% | 49.82% | 10 |
| humaneval | V2-CTI | 0.16379445 | 50.13% | 58.73% | 3 |
| humaneval | BLASST-CTI | 8 | 50.35% | 52.36% | 2 |
| humaneval | Length V2-CTI | 0.99346356 | 48.15% | 54.22% | 10 |
| humaneval | C-gated V2-CTI | 0.90017131 | 53.60% | 67.84% | 10 |
| humaneval | Cumulative D512 | 0.6091247 | 51.07% | 58.91% | 9 |

Thresholds are independently calibrated per method/task on six fixed prompt-length-stratified prompts, seed 42, at most ten candidates. Selection minimizes distance of pooled actual GLOBAL tile sparsity to 50%; no gold, correctness, parseability or output length is used. C-gate tau, length-V2 theta, cumulative epsilon and BLASST log_kappa are distinct parameters. Dynamic lambda/theta ranges appear in `calibration.json`. Full-panel misses are retained without retuning. HumanEval mass ranking reaches 39.53%, C-gate 67.84%; these are not comparisons at matched 50%. AIME BLASST and length-V2 reach about 45%, unlike V2/C-gate/cumulative near 49–50%.

For fixed mass ranking, half-budget includes mandatory support. The first canvas leaves no optional half-budget tile in 162/164 HumanEval prompts and 30/30 AIME prompts; mandatory floor exceeds rounded half for 138/164 and 28/30 respectively. Native captures and mandatory counters agree. Aggregate equality cannot establish equal per-request/head/layer/step allocation.

The old one-sided count search missed an intermediate V2 point before any accuracy scoring. The separately preserved extra HumanEval panel scores 147/164 at 69.58% full sparsity, with meanT324.0; its calibration point was 34.72%. The prospective two-sided search found 50.13% calibration, yielding the primary V2 result 157/164 at 58.73% full sparsity. This extra 164 request panel is disclosed separately; per-attempt full_retry=false does not mean no superseded panel existed. The amendment was decided from counts before benchmark scoring.

The pause retained 2166 requests. Continuation generated only 120 missing primary requests after exact 8 request replay gates under a new MPS owner. Original record/root hashes remain unchanged; C-gate is an explicit byte-identical 60+30 assembly with source provenance. No failed or partial attempts are overwritten.

## Paired quality uncertainty

Unadjusted 10,000 draw percentile bootstrap intervals cluster AIME’s three seeds by question (30 clusters); HumanEval uses 164 question clusters. Deltas are percentage points against corrected FULL dense. These exploratory intervals do not establish equivalence or noninferiority.

| Task | Method | Delta vs dense | Paired95% interval | Gains / losses |
|---|---|---:|---:|---:|
| aime26 | V2-CTI | +1.11 | [-10.00, +12.22] | 11 / 10 |
| aime26 | BLASST-CTI | +1.11 | [-8.89, +10.00] | 9 / 8 |
| aime26 | Length V2-CTI | +7.78 | [+0.00, +16.67] | 15 / 8 |
| aime26 | C-gated V2-CTI | +1.11 | [-7.78, +10.00] | 11 / 10 |
| aime26 | Cumulative D512 | +6.67 | [-1.11, +15.56] | 12 / 6 |
| humaneval | V2-CTI | -0.61 | [-3.66, +2.44] | 3 / 4 |
| humaneval | BLASST-CTI | +0.00 | [-3.05, +3.66] | 4 / 4 |
| humaneval | Length V2-CTI | +0.61 | [-2.44, +3.66] | 4 / 3 |
| humaneval | C-gated V2-CTI | +0.61 | [-3.05, +4.27] | 5 / 4 |
| humaneval | Cumulative D512 | +0.61 | [-2.44, +3.66] | 4 / 3 |

## HumanEval validity and local mask evidence

All extracted entry functions have substantive bodies; no docstring-only/stub-only extracted functions occur. FULL extracts 160 functions with 3 syntax failures and 1 missing-final response; V2 extracts 160 with 2 syntax failures and 2 missing-final responses; BLASST extracts 162 with 2 syntax failures; length-V2 extracts 161 with 3 syntax failures; C-gate extracts 160 with 2 syntax failures/2 missing-final; cumulative extracts 160 with 4 syntax failures. Mass ranking has 158 extracted functions and 6 missing-entry failures, alongside much shorter returned output. Counts describe failure modes; they do not prove the attention perturbation causing an individual failure.

The common-state diagnostic covers 97 native states from GLOBAL layer 5 on fixed first-request trajectories, with no extra model forward or accuracy-based state selection. It measures ordinary retained-support full-D512 attention error normalized by value RMS and retained mass. Seven diagnostic threshold factors attempt per-head/Q128 count matching against mass ranking. Nontrivial exact-match coverage is conditional and differs by method; only compare each method with its mass reference on those same units. The matched errors are close and not uniformly improved by value information. No conclusion about final accuracy follows from these local errors, and pre-refresh old-mask statistics are not the newly consumed refresh mask. `matched_mask.json` reports coverage and comparable-unit errors.

Native C-gate observation and reset accounting pass. First/reset weight remains 4; observed minimum weights approach 1. AIME has 10105 uniform-four refresh-layer calls and 26085 history refresh-layer calls; HumanEval has 5375 and 7945. Per-request native accepted/re-noised totals and actual max-risk voting rows are recorded. The primary result changes both routing threshold/work allocation and weighting; it is not a matched-mask causal ablation of query protection. In particular, HumanEval 67.84% full sparsity must accompany its 159/164 accuracy.

## Measured efficiency

| Task | Method | Fixed-request median wall(s) | N | C | T |
|---|---|---:|---:|---:|---:|
| humaneval | FULL dense | 1.0132 | 45 | 7 | 1385 |
| humaneval | PIECEWISE dense | 1.2586 | 45 | 7 | 1385 |
| humaneval | All-kept | 1.4383 | 50 | 8 | 1591 |
| humaneval | Mass ranking | 0.6687 | 23 | 2 | 219 |
| humaneval | V2-CTI | 1.1341 | 39 | 6 | 1255 |
| humaneval | BLASST-CTI | 1.3226 | 46 | 7 | 1416 |
| humaneval | Length V2-CTI | 1.3841 | 49 | 7 | 1433 |
| humaneval | C-gated V2-CTI | 1.4414 | 50 | 8 | 1621 |
| humaneval | Cumulative D512 | 1.4249 | 48 | 7 | 1332 |
| aime26 | FULL dense | 9.4129 | 460 | 33 | 8192 |
| aime26 | PIECEWISE dense | 11.8571 | 460 | 33 | 8192 |
| aime26 | All-kept | 13.7250 | 508 | 33 | 8192 |
| aime26 | Mass ranking | 17.3632 | 641 | 33 | 8192 |
| aime26 | V2-CTI | 13.9496 | 511 | 33 | 8192 |
| aime26 | BLASST-CTI | 11.1839 | 399 | 33 | 8192 |
| aime26 | Length V2-CTI | 13.9230 | 502 | 33 | 8192 |
| aime26 | C-gated V2-CTI | 13.0843 | 471 | 33 | 8192 |
| aime26 | Cumulative D512 | 15.0026 | 489 | 33 | 8192 |

These are three warmed repeats of one prespecified request per task/arm (HumanEval 127 and AIME29), not a clean full-panel latency study. Every repeat matches saved benchmark outputs/N/C/T and physical tile counts; timed repeats have zero new CUDA captures/JIT events. Observer-statistic reductions and audit weight/voter stores are removed, but fused kernel auxiliary outputs and lightweight routing bookkeeping remain measured. CUDA request-event spans include host scheduling gaps and are not GPU busytime. Isolated denoising S and complete native attention-module latency were not separately measured, so no W/N per-forward price is claimed.

The isolated GLOBAL adapter measures gather+discovery+list construction+consumer on common captured tensors, excluding native QKV projections/cache update/other layers. Its refresh versus held results and native-state component profiles are supplemental, not request speedup estimates. Rows 32 reduced median consumer time from.11299 to.09430 ms on 30 qualified native states with bitwise parity; cached lists avoid held-call compaction. The adapter still gathers all visible KV every call. Refresh adds full QK plus Gaussian projection/projected PV or full D512 PV; mass/BLASST also incur an unused shared V RMS reduction in this frozen implementation. FullD512 memory pressure logged recovered allocator retries during calibration and timing warm-up. These costs prevent inferring end-to-end gain from sparsity.

## Resource accounting

The 2,286 primary audited requests accumulated 8,892.17 request-wall seconds; CUDA request-event spans total 8,892.07 seconds. Recorded generation-worker elapsed time totals 15,264.49 seconds, including model loading, warm-up and calibration. Postprocessing-worker elapsed time totals 3,903.39 seconds and includes CPU scoring. These overlapping totals must not be added. Exact total GPU busy seconds are unavailable; two interrupted historical workers lack complete wall-time receipts. H100 reservation intervals include coding/idle gaps and the briefly released second preflight; the final release receipt provides their endpoint. See `resource_accounting.json` for scope and limitations.

## Reproducibility, failures and evidence

Fresh sources were derived from the mathematical brief; no previous project sparse implementations were read/copied/imported during the campaign. Native model/runtime, upstream primitives, prompts/scorers and reservation infrastructure were reused. This is not a formal personnel clean-room claim. Yuhan’s mass/reuse lineage and Junyu’s value/query protection remain attributed separately. The requested attention-mass method is named V3 in the user request and V31 in the handoff; the implemented port is `mass_top_half_r4`, with its exact budget law frozen.

Operator qualification passed 53 checks and 42 adversarial cases, plus repeated cross-process native method/control gates. The upstream D512 sparse-list integration failed a partial-mask test and was not used; the fresh common-softmax D512 consumer passed the unchanged tolerance. Default Inductor replay failure, allocator retry, failed/superseded attempts and auxiliary parent malloc-on-exit incidents remain preserved. No sampler, EOS, output cap, value rank or threshold was silently changed to repair them.

Official scoring decodes immutable token IDs with the checkpoint tokenizer while retaining thought/final special tokens. vLLM display text strips these delimiters and was not fed to the frozen final-channel extractor. All 1476 HumanEval decodes matched native HF decoding; the issue was caught before any benchmark score. Independent rescoring reproduces 2286 primary+164 superseded correctness values exactly; source/model/scorer/input identities, 144 primary logical shards, privacy and historical checks are separate receipts. Private inputs, gold, generated text, token IDs and tensors remain outside Git.

The resource release receipt and final worker handoff are separate finalization evidence. A supervisor’s independent scientific review remains pending; the worker’s independent rescore/audit is not represented as that external review.
