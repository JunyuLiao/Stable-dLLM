# Follow-up protocol: BLASST, BLASST-CTI, native C-gated V2-CTI

Previously examined exploratory cohorts. Authorized 2026-11-05; no GPU-hour
ceiling. New immutable attempts only. Completed evidence, failed attempts and
the explicit stopped DiffusionGemma scope remain unchanged.

## Order and panels

1. Original aggressive preceding-seen-maximum BLASST, without CTI: LongBench
   v2 LLaDA Short+Medium (395) then TraDo Short (180), seed42, cap128.
2. Distinct aggressive BLASST-CTI: LLaDA then TraDo, each AIME26 (30x3 seeds
   42/43/44), HumanEval (164,seed42), RULER (130,seed42), LongBench v2 above.
3. Native C-gated V2-CTI, same model/benchmark order and cohorts as phase2.

18 model/benchmark/variant cells; 3261 full benchmark requests. Reuse the exact
prepared inputs from `multimodel_longbench_v2_20261104/attempt002` and
`current_tile_multimodel_20261103/attempt001`, including existing 13-task
RULER development samples. No regenerated/truncated input for the older tasks.
LongBench uses its existing official prompt, chat wrapper, model-token middle
truncation, output reserve and official scorer revision. LLaDA RULER128K;
TraDo RULER32K. Prompt/seed/cap/scorer/runtime joins gate baseline reuse.

## Fixed execution

Same model checkpoint revisions, numerical snapshots, adapters, samplers,
prompt cohorts, scorers and output caps as the completed campaigns. Numerical
sources: LLaDA `224f8f11173bd16e5cf10054a963c74233758cf2`, TraDo
`8c0d14b031636ddcc708df75fa1d57aefa8b0ba4`. One H100 worker at a time,
900-second health monitor, fresh successful device/process check before launch.
Q128/KV64, all denoising layers, full-D128 FA4 sparse consumer, dense
prefill/commit, four-call map reuse, no cross-canvas carry. No clean latency or
speedup claim from this instrumented accounting pass.

LLaDA native settings: block32,steps32, M2T threshold.5,T2T threshold0,
max_post_steps16,temperature0,native EOS stop; caps AIME32768,HumanEval1024,
RULER/LongBench128. TraDo block4,steps4,temperature1,top_k0,top_p1,
dynamic confidence.9,native EOS stop; caps AIME/HumanEval2000,RULER/LongBench128.
Proposal, acceptance, re-noising, structural editing, loop escape and stopping
are unchanged. Record native model safety caps separately from output caps.

## Selectors

Original BLASST uses `lambda(L)=exp(log_kappa)/L`. Prefix scan oldest to newest;
each valid tile updates seen maximum even if skipped. Strict skip when every
valid supported row has `tile_max-seen_max < log(lambda)`. Ties and a row's first
support retained; current tiles mandatory. No value projection.

BLASST-CTI is an order-dependent variant, not original BLASST: first compute
and retain all mandatory current tile(s), initialize each valid row's seen-max
from them, then scan remaining eligible prefix tiles oldest to newest. A row
with no valid current support retains its first valid prefix tile. Every valid
tile updates seen-max even if skipped; retain ties. Invalid numerics fail closed.

Native C-gated V2-CTI preserves Gaussian32 preserve-mass recurrence and current
tile initialization. Multiply the per-query V2 risk by its C-gate weight before
Q128 maximum aggregation. beta3,tau2.5,gamma_q.65 fixed. q starts1,r starts0;
for the prior completed call, q=.65q+.35*renoised, r resets on top1 flip else
(r+1)*accepted; u=sqrt(1-p_top1); weight=1+3*(1-(1-exp(-r/2.5))*(1-q)*(1-u)).
First call uses maximum weight4. Reset on canvas boundaries and after LLaDA
structural edits. Do not neutralize first-call protection.

Both native samplers are monotone M2T with retained previously accepted tokens;
LLaDA additionally performs native T2T and structural edits. Observe exact native
M2T/transfer masks: accepted=(previously unmasked OR native transfer), renoised
is its complement; do not reconstruct transfer masks from later token identities.
Observe LLaDA native greedy probability p0 and top1 x0; TraDo native full sampling
distribution supplies p_top1/top1 (temperature1,unfiltered). Observational AST
callbacks add no RNG draws or token writes; stripping callbacks must exactly
recover native AST. LLaDA structural edits invalidate position history afterward.
These models do not otherwise introduce a Gemma-style re-noising stage.

## Count-only calibration

Every cell independent. Targets48-52% for AIME/HumanEval/RULER,97.5-98.5% for
LongBench. No threshold transfer from V2, original BLASST or other CTI cells.
Use existing six prompt-length strata for AIME/HumanEval, 13 RULER dev prompts
(seed142), existing six strata per official LongBench group (seed42). Transductive
cohorts explicitly labeled. Exclude gold/correctness/parseability/output-length
from selection. Up to10 count-only candidates, choose nearest target pooled
actual eligible/kept work; early stop in target band. BLASST log_kappa initial0,
bracket[-20,30]. C-gate V2 threshold initial.01, bracket[1e-8,64], log interpolation.
No full-panel retry to chase sparsity. Retain misses, closest calibration point,
and actual full-panel work; no matched-sparsity claim outside target.

## Gates, evidence and reporting

Freeze spec/source/input/model/scorer identities and bind before generation.
Focused CPU tests; independent CPU/CUDA masks for both BLASST orders (ties,
padding, invalid rows, mandatory/current support, lambda above/below1); weighted
V2-CTI recurrence; FP32 masked attention consumer; native callback AST/RNG parity;
exact historical all-kept output/count replay for the cell before launch.
Record qualification and variant/layer/budget/threshold/kernel-path receipts.

Private inputs/tokens/gold/raw generations stay ignored. Sanitized per-request
counts and hashes, complete immutable shards, protocol/source hashes and protected
historical-file inventory underpin official scoring. Report accuracy, full-credit,
N,C,T,N/request,C/request,N/C,EOS/output-cap/native-cap rates, eligible/kept/skipped
tiles and achieved sparsity, calibration/threshold/log_kappa/lambda range, discovery
QK and projection work, GPU seconds. HumanEval adds parse/syntax/substantive-function
diagnostics. Pair question-level intervals, clustering three AIME seeds by problem.
Audit source,scorer,shards,privacy,fairness and all protected historical files.
Nonsignificance is not noninferiority; sparsity is not speedup.
