# Why the AIME rankings differ: completed-evidence analysis

2026-11-10. Read-only analysis of the completed, independently rescored study,
plus CPU replay of its saved private Q/K/V states using the actual deployed
thresholds. No model forwards, GPU work, parameter fitting or method changes.
Source: `scripts/llada_aime_failure_analysis.py`; numeric evidence in
`native_statistics.json`, `old_diagnostic_coverage.json`, and
`saved_state_summary.json`. Historical results and failed attempts remain intact.

**The evidence supports three conclusions.** Length-adapted V2 and BLASST have
similar AIME sparsity by prompt/context length, but not identical masks or
layer allocation. The earlier high-IoU diagnostic did not measure their actual
benchmark masks. C-gate's AIME deficit is not explained by too little total
attention or the previous short-code/EOS collapse. Exact causal attribution to
a particular selection/weighting error is not available from the saved records.

## Length allocation and fairness

Input cohorts, seeds, model, runtime, sampler, caps and scorer are identical.
Each group below contains ten fixed questions and their three seeds. Prompt
length is pre-generation; it is distinct from the growing KV length during
generation. Pooled sparsity includes all actual denoising tiles in each group.

| AIME prompt tokens | Requests | BLASST correct | Length-V2 correct | BLASST sparsity | Length-V2 sparsity |
|---|---:|---:|---:|---:|---:|
| 72–125 | 30 | 21 | 12 | 52.60% | 52.24% |
| 126–173 | 30 | 4 | 4 | 52.19% | 51.14% |
| 177–376 | 30 | 8 | 9 | 49.62% | 48.76% |
| All | 90 | 33 | 25 | 51.02% | 50.12% |

The smallest-prompt group accounts for nine net losses; the largest contributes
one net gain. This is not the HumanEval pattern, where longer prompts were a
major allocation problem. Three questions,02/04/16, account for nine BLASST-only
successes: all three seeds correct for BLASST and none for length-V2. Overall
there are11BLASST-only successes and3length-V2-only successes. These are30
problem clusters, not90independent observations. Difference length−BLASST:
−8.89percentage points,95%question-cluster interval[−22.22,+2.22].

| Current valid KV tokens | BLASST sparsity | Length-V2 sparsity | C-gate sparsity |
|---|---:|---:|---:|
| <256 | 14.66% | 12.63% | 0.15% |
| 256–511 | 30.86% | 28.34% | 2.47% |
| 512–1023 | 40.40% | 37.69% | 9.17% |
| 1024–2047 | 46.65% | 44.91% | 21.10% |
| 2048–4095 | 50.63% | 48.99% | 36.02% |
| 4096–8191 | 52.08% | 50.86% | 49.90% |
| 8192–16383 | 53.08% | 51.65% | 60.09% |

Length-V2 is consistently slightly denser in shared context bins. First,
later-refresh and held sparsities are53.31/46.86/50.28%, versus BLASST
54.96/47.47/51.11%. So the accuracy deficit cannot be attributed simply to
less work in long contexts or the wrong refresh phase.

This is a fair native comparison at approximately matched work fractions,
not an exact matched-state/count causal experiment. Across the same90requests,
mean absolute request-sparsity difference is2.94points;41/90are within2points,
79/90within5points. Layer allocation still differs: layer1length-V2 prunes
40.4% versus BLASST32.2%;layer5prunes60.3% versus72.2%. These are separate
native trajectories, so those layer totals cannot establish a harmful layer.
Actual total retained work is1.693Btiles forlength-V2 versus1.073BforBLASST,
because length-V2 generates longer outputs and uses more calls.

## Correct interpretation of the high mask similarity

The earlier AIMEIoU0.9983 was plain preserve-mass V2, with a separately chosen
threshold per head to reproduce BLASST's tile count. It was not length-adapted
V2's deployed mask. It covered three questions07/12/19 on all-kept trajectories,
layers0/9/19,canvases1/4,calls1–4,only128–320valid keys. Of1072matched head
cases,635kept every tile and70kept only the mandatory tile. Only four matched
cases had different masks. Even the nontrivial subset has highIoU0.9951;
that remains evidence only about these short states and retuned head budgets.

In the full AIME runs,96.96% of BLASST's eligible tile work and97.95% of
length-V2's occurs at contexts>=1024tokens. None of those long states is
covered by that mask diagnostic. The stored114layer states cannot reconstruct
full-trajectory masks or answer where the first harmful logit change occurred.

New CPU replay uses the actual independently calibrated benchmark thresholds
on the69saved AIME states, without per-head count matching or tuning:

| Selector | Sparsity on saved states | Mean mask IoU with BLASST | Retained mass | Mean output error / value RMS |
|---|---:|---:|---:|---:|
| BLASST | 19.93% | 1.000 | 98.727% | .006700 |
| Length-V2 | 19.42% | .940 | 98.679% | .005514 |
| Plain V2 | 1.44% | .825 | 99.993% | .0000430 |
| C-gate V2 | 0.79% | .820 | 99.998% | .0000126 |

These are fresh selectors on common all-kept states; C-gate uses all-kept
prior history, not its diverged native history. Their masks differ more than
the old count-matched headline suggests. Length-V2 has lower mean output
error than BLASST on this early sample, yet worse native accuracy. Thus this
diagnostic does not identify the benchmark root cause, and lower mean early
attention error does not establish better native reasoning.

Value discrepancy against an online projected running state is not the
final full-D128 output omission error. Preserve-mass state includes rejected
mass while the actual FA4 consumer normalizes retained tiles. Later retained
tiles, projected cancellation and held-mask reuse can invalidate a local
zero-error skip. These are source-proven limitations and plausible mechanisms;
their contribution to the eight-request AIME gap remains unmeasured. The
retained-support arm's28/90does not establish that the denominator mismatch
explains the gap either; it changes both support and native trajectory.

## C-gate's AIME behavior

C-gate scores22/90at44.93%sparsity, versus BLASST33/90at51.02%. It spends
more total consumer work,1.266B versus1.073Bkept tiles. Its request sparsity
differs from BLASST by15.46points on average. In the15BLASST-only successes,
mean request sparsity is28.24% forC-gate versus49.43% forBLASST;C-gate emits
3709.6tokens versus4778.3. All15C-gate outputs have a numeric answer extracted;
11use the last boxed answer,4the scorer's last-number fallback. All90C-gate
requests end via EOS, none hits a cap. This is not the original truncated-code
or universally unparseable-output failure. C-gate has two unparseable numeric
outputs elsewhere, too few to explain the11-request deficit against BLASST.

Against plain V2 it gains7and loses11requests, a net−4; its losses involve
questions12/16/19/24, and its gains03/06/08. Average C-gate loss-group output
3667.8tokens versus plainV2's3421.0: even the gate-specific losses are not
uniformly shorter. Accuracy difference−4.44points,CI[−20.00,+11.11]; the cohort
does not establish a general negative effect for all AIME-like problems.

| Native C-gate measurement | HumanEval | AIME26 |
|---|---:|---:|
| Calls/canvas | 3.33 | 8.65 |
| Canvases/request | 8.35 | 164.80 |
| Uniform first/reset weight4 share of selection events | 81.36% | 45.87% |
| Mean selection-row weight | 3.802 | 3.425 |
| Accepted-position observations | 86.13% | 66.61% |
| Top1-flip observations | 6.75% | 11.80% |
| Selected threshold | .382647 | .00906295 |

The accepted/flip fractions count native per-position observations, not
fractional accuracy or causal sensitivity. In these monotone native samplers,
the implemented renoising EMA mostly tracks still-unaccepted positions.
Stable high-confidence can be confidently wrong. There is no measurement
that those states correctly rank attention sensitivity on mathematical tokens.

At fixed threshold, first/reset weight4 lowers the effective V2 risk threshold
to tau/4; an accepted stable confident position can approach weight1 and
thresholdtau. With AIME's calibrated values that is.002266..009063, compared
with plainV2's.003692. Thus first/reset is39%more conservative in risk cutoff,
while a stable row can face2.45times the plain cutoff. This is redistribution,
not uniform extra protection. InHumanEval the corresponding first cutoff is
.095662versus plain.178438,46%lower, and81%ofselection events are first/reset.
The same policy therefore acts mostly as initial protection on short code
canvases and much more as history-dependent redistribution on AIME.

Observable allocation supports a workload/lifecycle difference: C-gate is
nearly dense at shortAIMEcontexts but reaches60.09%sparsity at8K–16K, versus
BLASST53.08%. That does not prove late underprotection caused wrong answers.
No per-token weight/retained-mass/logit trace across those failed native
trajectories was saved. Row risk is reduced by a shared Q128maximum, and an
early changed keep decision changes the later running value state, so neither
more average weight nor more total tiles implies a superset of useful support.

Same-state C-gate error on the saved early AIME frames is dramatically smaller
than BLASST's because C-gate keeps almost everything. A claim that C-gate
fails by corrupting those early attention outputs is contradicted by this
limited sample. Root-cause candidates that remain are later token-specific
allocation/objective/reuse and trajectory sensitivity; exact causality is
unresolved. The failed early2HumanEval refinement(137→130correct while adding
73.4%discoveryQK) also rules out assuming that more frequent reaction fixes it.

## Why BLASST outputs are shorter

BLASST is shorter in overall mean, but not uniformly or statistically shorter
than every other method. Its median5011tokens exceeds plainV2's4325and
C-gate's4466. Paired question-cluster mean token differences(other−BLASST):
length-V2+1368.9,CI[451.2,2361.2];C-gate+340.4,CI[−492.1,1179.9];plainV2
+451.0,CI[−1077.7,2914.7]. The latter two do not establish a length difference.

| Paired outcome: length-V2 versus BLASST | Requests | Length-V2 tokens | BLASST tokens |
|---|---:|---:|---:|
| Both correct | 22 | 3304.3 | 3303.3 |
| Both wrong | 54 | 7816.5 | 5613.1 |
| BLASST only correct | 11 | 3829.6 | 4399.7 |
| Length-V2 only correct | 3 | 9287.0 | 5798.3 |

Both-wrong requests contribute118982of123200netextra length-V2 tokens(96.6%).
On shared successes the lengths are effectively equal. When BLASST uniquely
succeeds, it actually generates570more tokens on average. This rejects a
simple explanation that shorter output is always how BLASST gains accuracy.
All90requests of both methods end with nativeEOS,zerooutput/safetycaps.
BLASST has154.22canvases/request versus196.99forlength-V2,while calls/canvas
are essentially the same(9.010versus8.980). Shorter outputs correspond to
fewer generated canvases, not faster convergence inside a canvas.

The final saved outputs show a shorter tail of incorrect solutions, not why
the sampler reached EOS earlier. Repeated16-token-window fraction averages
12.45%forBLASST and12.37%forlength-V2; broad claims that length-V2's extra
tokens are simply repetitive loops are unsupported. This metric measures
surface repetition only. No change to native stopping/EOS was introduced.

## Limits and next causal measurement

Existing evidence narrows the question: approximately matched length budgets
do not reproduce BLASST's masks/accuracy; high early count-matchedIoU was not
an estimate of deployed trajectory agreement; C-gate spends more attention
but can redistribute it away from particular stable rows; and mean output
differences mostly concern failed solutions. It does not establish a specific
harmful layer,tile,gate weight or first divergent native decision.

The decisive future diagnostic would freeze common native states on the
repeated failures02/04/16(and paired successes), spanning early and1K/4K/8K
contexts, then compare actual calibrated selectors at matched physical counts,
held versus fresh support, full-D128 error, and native logits/acceptance/EOS.
ForC-gate, compare uniform weights against actual causal weights at the same
budget. Follow any promising local explanation with native continuation/official
scores. This is a proposed bounded causal study, not a completed experiment.
