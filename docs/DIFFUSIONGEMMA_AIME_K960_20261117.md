# AIME26 fixed-prefix mass ranking, K960

Authorized follow-up to completed27d4969f and source79aeffe1. Preserve all
completed campaigns, failed attempts, private originals and stopped scopes.
New namespace experiments/diffusiongemma_prefix_k960_20261117 and result root
results/diffusiongemma_mass_k960_20261117/attempt001. Arm:
mass_prefix_k960_dense_refresh_r4. Only prefix quota changes from30to15KV64
tiles (K1920to960); all mandatory current/boundary tiles are additional.

The count-only estimate on two existing90-request AIME trajectories predicts
49.99–50.04% and49.89–49.98% pooled GLOBAL sparsity. Its immutable source and
count-only inputs are in diffusiongemma_aime_fixed_budget_estimate_20261117/
attempt002. This predicts existing-trajectory work, not actual new generation
or accuracy. FreezeK960 now; retain achieved sparsity without accuracy retuning.

AIME30problems x seeds42/43/44,90requests. Reuse exact frozen tokens, templates,
seedlaw, checkpoint/tokenizer revision f7f5b7f5fa82ffc52addd066915886d497f5517b,
BF16,batch1,H100,thinkingON,8192output cap,12288context,6GiBKV cache,
graph-preserving eager compiler backend/custom_opsall, native FA4 and same MPS
configuration. Native canvas256/max48, proposal/acceptance/re-noising/
self-conditioning/temperatures/EOS/stopping are unchanged. Five GLOBAL layers
5/11/17/23/29, fullD512,Q128/KV64; LOCAL,prefill,commit remain dense.

Same full-softmax tile mass score, max over valid Q128 rows and stable tile-ID
tie breaking. Retain min(15,available) wholly-prefix tiles plus mandatory overlap;
mixed boundary tiles never consume quota. Invalid-statistics full-support
fallback unchanged and explicitly counted. No first-prefix protection, value,
C-gate, sticky/carry or sampler changes. Refresh1/5/9 and geometry invalidation
save budgeted masks but return full support through the unchanged fresh D512
Triton consumer; next3calls consume currentQKV with saved mask. Reset every
canvas/request. No hidden model forwards or consumer numerical changes.

Before generation: commit spec/source, freeze identities/attempt/reservation,
CPUquota/lifecycle tests (K128/960/1920), independent CPU/CUDA masks including
ties/padding/invalid/short/unaligned/boundaries/fallback, FP32masked consumer,
dense-refresh parity with unchanged all-kept consumer, full-refresh/3held and
geometry/reset checks. Replay first AIME ID seed42 on FULL/PIECEWISE/all-kept,
three repeats each, exactly matching original fresh output/counts. No native
versus all-kept bitwise identity requirement. Preserve any failed attempt and
diagnose before new frozen launch. New run directories after interruption.

One computational worker under persistent UUID/exclusive/private-MPS H100
reservation; nvidia-smi health900s through reporting/audits. Eight immutable
shards. Score canonically from private immutable tokens using original official
numeric scorer, independently rescore all90 in another process. Compare old
fresh dense/all-kept/half-mass/V2 families and completedK1920 only after exact
identities/provenance verification. No full HumanEval rerun.

Report correct/N, perseed, N/C/T totals and rates, started and committed C,
pooledN/C, EOS/outputcap/48cap; GLOBALe/k/skip refresh/held/pooled, first/later
canvas, mandatory/optional, selected/consumed refresh, actualvalidkeys/QKpairs,
discoveryQK and denseLOCAL/prefill/commit scope. Question-clustered paired
95%bootstrap intervals (three seeds byproblem), exploratory unadjusted. Clean
AIME29seed42 timing, warm2timed3, exactly matching benchmark output/N/C/T/work
and zero timedcapture/JIT; current-MPS FULL/all-kept/half-mass/K1920/K960 cells
separately recorded, no full-cohort latency inference. Capture instrumented
request spans/resourceallocation without equating them to GPUbusy seconds.

Source/model/scorer/input/coverage/shard/budget/privacy/fairness/history audits
before reporting; rawinputs/gold/tokenIDs/text stay private. Preserve old
analysis-helper failures. New completed handoff/report/release receipt required;
restore prior GPUsettings after final validation. No speedup inferred from
sparsity, no noninferiority from nonsignificance. K960 versusK1920 changes only
budget; comparisons to original half-mass also change refresh support. Previously
examined exploratory cohorts; no held-out confirmation claim.
