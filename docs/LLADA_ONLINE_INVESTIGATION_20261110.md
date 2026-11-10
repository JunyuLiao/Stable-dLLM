# Online V2 investigation: frozen first stage

Execution brief: results/llada_online_v2_investigation_20261110/WORKER_HANDOFF.md,
initial SHA4774a2bb. New root attempt001. Reserve H100 across work gaps;900s
automatic health, hourly interactive checks unless a failure needs action.
One computational worker, batch1, no sampler edits; numerical snapshot224f8f11,
model e4f77d25, original FA4 consumer, explicit Flash SDPA native dense.
All20layers,Q128/KV64,current-first,oldest-prefix scan,reuse4,no carry.
Native caps AIME32768/HE1024, original prompts/scorers/seeds unchanged.

First stage: semantic CPU/CUDA masks and FP32 consumer checks, AST-observer
native state/RNG parity, then no-op full native replay on AIME02/04/16 seed42
and HE0/99 for denseFlash/allkept/plainV2/lengthV2/Cgate/BLASST. Historical
fixed thresholds are reproduction values, not new calibration. Sparse controls
must reproduce tokens,N/C/T and tiles; observer adds no sampling writes/RNG.

Trace the11AIME and6HE brief IDs initially seed42 across all six controls.
Every completed call records private masks,prediction/confidence/M2T/T2T/
loop/final/edit events and stable-run discrepancies, plus sanitized numeric
counts/hashes. Capture first proposal divergence and 1K/4K/8K crossings with
refresh/held ages on failed and successful paths. Save at most four selected
forwards/request and all20layers, processing online metrics serially; avoid
unbounded QKV storage. Common-state comparisons include Gaussian32/full128,
preserve/retained,raw/centered norm,held/fresh, gate true/scalar/cyclic identity,
actual thresholds and count-only matching; exact-budget controls named honestly.

Deterministic request-start replay is the checkpoint mechanism. No serialized
sampler continuation unless a sham exactness test passes. Intervention rules
freeze before scoring: first differing proposal forward and the first4K
crossing if reached; replace one layer9mask only, continue original policy;
include sham and reverse controls. No gold used to choose sites or thresholds.

Implement genuine128-wide stats/state for O1 and the independent full128
cumulative-bound method, with native BF16 QKV and FP32 stats. Full-information
ranking is increasing max-row p_j||mu_j-o||/nu, stable tile-ID ties. Skip only
if every valid row's cumulative bound remains strictly below epsilon; current
mandatory, unsupported/invalid fail closed, no last-support removal. Measure
signed omission identity and bound slack. It is not online V2 or V3a.

After stageA/B diagnostics, write a new decision amendment selecting at most
two online/gate candidates. Each receives independent six-ID count-only native
calibration,max8trials,target48–52%,no accuracy/length/parseability criterion,
no full-panel retuning. Use the existing calibration manifest verbatim.
Complete focused AIME33+HE6, then freeze full-panel choice before AIME90+HE164.
Independent full128 cumulative-bound arm gets its own root and calibration,
focused/full panels even if online findings are negative, provided gates pass.
Do not infer final accuracy from operator error or speed from sparsity.

Publish official scores,N/C/T,work,phase/head/layer/context/prompt-generated
allocation,gate event semantics,causal limitations,private/source/scorer/shard
and historical audits. Update mutable worker handoff with all outcomes and
pending work. Freeze source/protocol before each new generation stage; retain
failed attempts. No remote push. Release only on complete audit/report or
explicitly hand over unfinished reservation with its durable monitor.
