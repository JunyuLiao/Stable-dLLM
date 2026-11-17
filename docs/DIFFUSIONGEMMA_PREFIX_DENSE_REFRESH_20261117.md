# Fixed prefix mass ranking with dense refresh

Prospective follow-up to completion d752f667 and protocol cec143c7, reviewed in
results/diffusiongemma_supervisor_review_20261117/attempt001. Previously examined
exploratory cohorts. No October sparse implementation is used. The inherited
cross-step reuse lineage originated with Yuhan; this separate variant changes
the fresh study's budget allocation and refresh output support jointly.

Exactly two method changes: select 30 optional KV64 prefix tiles on AIME26
(K1920), or two on HumanEval (K128), plus every eligible current-canvas tile;
and consume full support on refresh through the unchanged fresh D512 Triton
consumer. Optional tiles end at or before current_start. Mixed boundary tiles
are mandatory and do not consume quota. Scores remain full-softmax tile mass,
maximum over valid Q128 rows, stable tile-index ties. Fewer available optional
tiles are all kept. Existing invalid-statistics fallback remains separately
counted; it may exceed the normal quota. No threshold calibration or tuning.

Calls 1/5/9/... refresh, as do existing geometry invalidations. The budgeted
mask is saved separately from consumed full support. Next three calls use
current QKV and the saved mask. Canvas/request resets, no sticky/carry. There
is exactly one returned attention output per layer/call, no extra model forward.

Checkpoint/tokenizer revision f7f5b7f5fa82ffc52addd066915886d497f5517b, BF16,
batch1, GLOBAL layers5/11/17/23/29 only, fullD512/Q128/KV64. Native LOCAL,
prefill and commit dense; unchanged native canvas256/max48, proposal,
acceptance/re-noising/self-conditioning, temperatures, EOS and stopping.
Thinking enabled, output8192, context12288, cache6GiB, qualified graph-preserving
compiler backend=eager/custom_ops=all, pinned vLLM/FA4 and MPS. All consumer
launch/list machinery is imported unchanged from fresh_20261113. Unused fresh
mass-arm V-norm work is preserved. Native FULL corrected mask and PIECEWISE
remain native FA4 controls; all-kept is a distinct numerical path.

Scope: AIME30 x seeds42/43/44 and HumanEval164 seed42. Exact frozen input IDs,
prompt tokens, prompt rendering and dg_fresh per-question seed law reused.
Official numeric/functional scoring canonically decodes immutable tokens with
special channel markers preserved. Private inputs and generations stay private.

Before generation: commit spec, freeze source/model/input/scorer/runtime and
reservation identities; CPU quota/lifecycle tests; independent CPU/CUDA masks
(ties, padding/invalid rows, short and unaligned contexts, fallback); direct
FP32 masked consumer checks, refresh/all-kept bit parity; exact historical
matched-path output/count replays on first ID seed42 in each task for FULL,
PIECEWISE and all-kept. Three repeats per replay cell. Any gate failure is
preserved and diagnosed before launch; a source change needs a new attempt.

Eight immutable shards per panel, one worker on the persistently reserved
H100, automatic nvidia-smi every900s. No completed campaign or source is edited.
New implementation experiments/diffusiongemma_prefix_20261117; result root
results/diffusiongemma_prefix_dense_refresh_20261117, fresh attempt001.

Accounting explicitly separates selected-on-refresh from full-support consumed
refresh, held and pooled consumer work, first/subsequent canvases, mandatory
and optional support, actual valid keys and QK pairs. Count full discovery QK
separately. Tile sparsity is not total FLOPs or speedup. C is native started
canvas count including lookahead; committed C is commit forwards, not ceil(T/256).
Report total/per-request N/C/T, N/C, EOS/cap and48-call-cap canvases. Audit
HumanEval extraction/syntax/entry/substantive bodies and paired question-level
95% bootstrap intervals, AIME seed clusters by problem. Compare inherited fresh
controls/mass/V2 variants only after source and provenance verification. Clean
synchronized timing on predetermined AIME29/HE127 seed42, two warmups then three
repeats, zero timed captures/JIT; distinguish instrumented cohort request spans
from clean limited-request latency and resource reservation duration.

Audit source/model/scorer/input/coverage/shard joins/budgets/privacy/fairness and
protected historical hashes before final reporting. Release reservation only
after reporting/audits, verify restored prior mode and no computational clients.
No causal isolation of budget versus refresh; no superiority/noninferiority or
speedup claim from nonsignificance, sparsity or shortened trajectories.
