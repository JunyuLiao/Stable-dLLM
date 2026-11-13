# Fresh DiffusionGemma methods: implementation and qualified scope

This is a source/qualification record, not a benchmark-results report. Final
generation and scoring status belongs to `WORKER_HANDOFF.md` and completion
markers under `attempt002/`.

## Common definition

Checkpoint `f7f5b7f5fa82ffc52addd066915886d497f5517b`; BF16; GLOBAL layers
5/11/17/23/29 have 16 query heads, 2 KV heads and D512. The other 25 LOCAL
layers use the native window. Only GLOBAL denoising is sparse. Prefill, commit
and LOCAL attention remain native dense. Native GLOBAL scale is 1, without
attention softcap. Parameter tying of K/V does not make post-RoPE K equal to V;
the new selectors read actual native V.

Each query head/Q128 group chooses KV64 tiles independently. All tiles
overlapping the 256-token current canvas are mandatory, including an unaligned
boundary tile: four or five tiles, not merely the final tile. Mandatory tiles
are reduced in ascending order, then optional prefix tiles are scanned oldest
to newest. Masks refresh at calls 1/5/9/... and are held for three intervening
calls using current Q/K/V. Canvas/request boundaries reset masks and gate
history. There is no sticky retention, carry or hidden model forward.

| Arm | Selection rule |
|---|---|
| `mass_top_half_r4` | Rank optional tiles by their largest valid-row full-support attention mass. Keep mandatory support plus the highest ranks until `min(E,max(M,floor(E/2+0.5)))`; tile-ID ties. This is the requested attention-mass method, called V31 in the mathematical handoff and V3 in the user request. |
| `v2_cti_r4` | Gaussian32 tile means; initialize from all current tiles. With running mass Z, tile mass Zj and state o, risk is `eta*norm(mu-o)/nu`, `eta=Zj/(Z+Zj)`. Keep at the Q128 maximum risk >= tau or missing support. Every valid tile advances mass, even when skipped; only retained tiles update normalized o. |
| `blasst_cti_r4` | Initialize seen row maxima from all current tiles. Retain optional tiles unless every valid supported row satisfies `tile_max-seen_max < log_kappa-log(L)`. Update seen maxima for skipped tiles too. Lambda is `exp(log_kappa)/L`, may exceed one; ties are retained. |
| `v2_cti_length_r4` | The same V2 recurrence, with independently calibrated `tau(L)=theta*256/L`. |
| `v2_cti_cgate_r4` | Multiply V2 row risk by causal native C-gate weights before Q128 aggregation. Independent constant routing threshold. First/reset weight is four; later weights use the prior completed native call. |
| `cumulative_d512_r4` | Full D512 tile means and full-support reference. Rank optional tiles by maximum normalized omission contribution; greedily omit only when every valid row's cumulative triangle bound divided by retained mass remains strictly below epsilon. Continue after a rejection; mandatory support and a safe positive retained mass remain. |

For V2, Gaussian banks are independent CPU-generator draws with seed1729+layer,
shape `[2,512,32]`, scaled by `1/sqrt(32)` and source-bound hashes. They do not
consume sampler RNG. `nu=sqrt(mean_valid_key ||V||^2)` per KV head is broadcast
to its eight query heads. Invalid numerics trigger safe retention. Cumulative
selection uses D512 throughout; no sketch substitutes for its full values.

C-gate starts q=1, r=0. After a completed native call, q is the .65 EMA of
re-noising, r resets on a top-1 flip and otherwise counts accepted stability,
and u=sqrt(1-p_top1). The next weight is
`1+3*(1-(1-exp(-r/2.5))*(1-q)*(1-u))`. Native entropy-bound decisions and the
processed native distribution are observed through extra return values; an AST
check proves the original sampler return and math remain unchanged. No
proposal, acceptance, re-noising, EOS or stopping rule is replaced.

All six return an ordinary retained-support attention output on both refresh
and held calls. V2's preserve-mass recurrence is a routing surrogate, not a
refresh-only output correction. The cumulative bound describes current-state
full-dimensional attention in exact arithmetic; it does not certify held
steps, logits, final task quality or floating-point execution.

## Fresh kernel path and qualifications

All project sparse selectors/kernels/adapters in
`experiments/diffusiongemma_fresh_20261113/` were written from the mathematical
handoff and independent CPU references. Earlier project sparse implementations
were not opened/copied/imported during this campaign. Native model/runtime,
upstream primitives, prompts/scorers and reservation infrastructure are reused.
This is not a formal personnel clean-room claim. Mass/reuse lineage is inherited
from Yuhan; value/query protection comes from Junyu's prior method family; these
ports and changes have separate arm identities.

Fresh Triton stages gather paged KV, compute tile QK/log masses/means, perform
ordered selection or ranking, compact retained indices and consume only those
KV64 tiles. The D512 consumer uses a common softmax across all dimensions and
per-query-head Q128 masks. Upstream D512 sparse-list integration passed
all-kept but failed a partial-mask check (relative L2 .058145 versus fixed
.004 gate); that attempt is preserved and is not used. A fresh list-driven
consumer passed the unchanged gate. All-kept/native numerical differences
remain observable through a separate control.

The qualified final source passed 53 operator checks and 42 adversarial checks,
including independent CPU/CUDA masks, ties, padding, invalid rows, missing
current support, aggressive lambda, D512 masked attention and safe retained
mass. New-runtime native gates cover 36 method/control requests across fresh
processes and 18 final-source replays with exact output/N/C/T/work agreement.
FULL dense also passes the persistent int32 causal-flag graph check.

Thirty native GLOBAL states span 477–8413 keys. Rows32 versus rows16 consumer
outputs matched bitwise; new-runtime median consumer times were .09430 versus
.11299 ms. Rows32, compact-list reuse on held calls and dynamic scalar
length/threshold specialization were selected before final calibration. Failed
compiles, numerical gates, superseded runtime attempts and partial diagnostics
are retained. These kernel measurements do not establish request speedup.

The adapter still gathers all visible KV on every call; physical sparse QK/PV
does not imply proportional KV-read savings. Discovery computes an extra QK
pass on refresh, plus Gaussian projection/projected PV or full D512 PV where
specified. Sequential scan/ranking, allocations and launch gaps remain costs.
The shared adapter also executes the V RMS reduction on mass-ranking and
BLASST refreshes although those selectors do not use its result. They perform
no Gaussian projection/value-mean PV, and their mathematical selection is
value-free; that unnecessary shared reduction is still implementation overhead
and is included in adapter/request measurements. It is not hidden in projected
PV or full-PV counters. No optimization is applied after the final source freeze.
No unmeasured TMA/WGMMA, prefix-projection cache or fusion benefit is claimed.

## Numerical runtime amendment

Default Inductor native-only runs failed cross-process repeatability before
sampling despite identical initial canvas/RNG and matching measured parameter
fingerprints and layer0 attention. The earliest measured difference was in
layer1 Q. Native eager FFN/logit traces matched on the completed diagnostic
request. The exact offending Inductor operation remains unresolved.

Final controls and methods therefore all use a prospectively selected,
requalified numerical runtime: vLLM compile mode3, backend `eager`, native
custom ops `all`, actual FULL/PIECEWISE CUDA graphs and native FA4. This is
not `enforce_eager`. All arms share a 6-GiB KV cache, max model length12288,
batch1 and the held private MPS owner. No old Inductor results/timings are pooled.
The native denoising algorithm and sampling settings are unchanged. The runtime
amendment and unresolved native compiler cause must accompany final results.

## Evaluation/accounting contract

AIME26 is30 questions x panel seeds42/43/44; HumanEval is164 x seed42.
Thinking remains on and both output caps are8192. RNG seeds use the frozen
SHA256 law, identically across arms. Prompt/tokenizer/gold/model/source/scorer
identities are bound before generation. These are previously examined,
exploratory cohorts. Five threshold methods each calibrate independently on
six fixed prompt-length quantile prompts, seed42, cap8192, at most10 candidates,
using only pooled actual GLOBAL tile counts. Target48–52%; retain full-panel
drift and closest-point misses without accuracy-directed retuning.

The first one-sided count search missed an intermediate V2 operating point:
it chose34.72% on the six HE prompts while a prospectively amended two-sided
search found50.13%. No correctness had been scored. The completed164-request
old V2 panel is retained separately; four unchanged fixed/control HE panels
are explicitly inherited by the new frozen root. This is an extra superseded
panel, despite per-attempt `full_retry=false`; it must not be hidden as if no
full panel had been repeated across the calibration-source amendment.

Scoring uses the checkpoint tokenizer's canonical decoding of saved output
IDs with special tokens preserved. vLLM's saved display text strips channel
delimiters and cannot serve as raw input to the frozen final-channel extractor.
This representation issue was caught before any official benchmark score.
All1476 HE outputs exactly match native HF decoding with special tokens kept;
all saved display strings exactly match decoding with them stripped. Original
display text, IDs, hashes and generation evidence remain immutable. Separate
source-bound scoring wrappers change only the scorer's text argument and
corresponding code diagnostics, preserving the official extraction/scoring
policy. No model generation, threshold or native stopping is changed.

Fresh corrected FULL, PIECEWISE and all-kept controls are all retained.
N counts actual denoising calls, C counts started canvases including native
lookahead, and T counts returned output tokens; committed canvases are separate.
GLOBAL tile counts represent physical per-query-head Q128/KV64 consumer work,
including mandatory support. LOCAL counts map legal Q128/KV64 opportunities;
they are not native packed-CTA counts. Tile counts alone do not measure FLOPs,
bytes or speed. Prefill/commit denominators are separate.

Primary request times contain auditing/capture work. Separate strict clean
timing must reproduce saved output hashes and N/C/T/physical counts and show
zero new CUDA captures/JIT events. Clean measurements cover fixed requests,
not a clean full-cohort latency study. CUDA request event spans include
scheduling gaps; they are not GPU busy time. Isolated denoising S is unavailable,
so request wall/N must not be called a per-forward price. Common-state mask
diagnostics and conditional count matching do not imply final benchmark gains.
The separate request pass removes observer-statistic reductions and audit-only
Python weight/voter stores and assertions. Qualified kernels still produce
their fused auxiliary outputs, and lightweight routing bookkeeping remains.
Those costs are included; this is not a claim that every diagnostic instruction
has been removed or that a wholly uninstrumented inference latency is known.
