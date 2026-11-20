# LLaDA2.2-mini RULER4K high-sparsity sweep

Find a shared operating point where exact mass ranking and BLASST-CTI
both lose accuracy. Reuse the frozen LLaDA cohort of 130 prompts (10 per
task), native sampler, seed 42, 20 denoising layers, KV64, four-call support
reuse, refresh after edits and dense prefill/commit. Use the completed
same-path all-kept sparse FA4 arm as the primary accuracy reference.
Also report each arm against its previous 70% setting and Flash SDPA.
The accuracy-only sweep retains work counts and trajectories.
Use a single privately reserved H100 with the previous MPS runtime.

For mass, set the optional grid by nominal percent skipped. Per head,
keep ceil((100 − target) × eligible / 100) including mandatory support.
Mandatory-only is the upper endpoint. Complete mass on all 130 prompts
and freeze its actual pooled skipped fraction. Calibrate BLASST's log
offset by work counts on only the 26 disjoint calibration prompts.
Use the closest measured candidate, breaking ties in search order.
The calibration tolerance is 0.5 percentage points, with up to nine
new candidates per operating point. For comparing the two methods, aim
for no more than a 1.0-point gap in their measured final physical sparsity.
Report the exact rates and any mismatch. Never use benchmark scores to
choose a threshold.

Begin at nominal 95%. If both methods lose at this point, test 85%.
Otherwise test 98%, followed by mandatory-only if necessary. Test up
to two midpoint settings between the closest evaluated pass and fail,
ending at a nominal interval of 2.5 points or less when feasible. If
85% passes, bracket against the completed near-70% result. For this
exploratory search, a clear drop requires an official decrease of at
least 2.0 RULER points relative to the same-path all-kept control and
a paired task-stratified bootstrap 95% interval wholly below zero, for
each method. Use 10,000 draws and seed 42. Report all tested settings,
including failures. Bootstrap intervals are pointwise. Reusing the
same cohort to select the operating point makes the sweep exploratory.

Qualify parity on disjoint development prompts before primary generation.
Verify input/model/runtime identity, per-head mass quotas, BLASST support
parity, measured counts and official scorer replay. Keep raw generations
and per-request traces local. Publish compact sanitized reports and source
identities. Prior result and calibration artifacts stay unchanged.
