# TraDo AIME follow-up controls after historical replay drift

User approved fresh matched native-dense/all-kept controls on 2026-11-06.
Preserve all historical results, failed attempts and stopped DiffusionGemma.
This is an execution amendment to the frozen follow-up protocol, not a change
to its samplers, selector rules, targets or cohort.

The two repeated native all-kept AIME01 seed42 diagnostic trajectories match
exactly (1164tokens,N469,C292), but differ from the old all-kept trajectory
(1439tokens,N563,C361). Historical HumanEval0 still matches exactly. The
diagnostic installed neither new selector. AIME drift is observed; its cause
is unresolved. Do not label the historical AIME replay gate as passed.

After the seven independent C-gate cells complete, run fresh native dense
and all-kept FA4: the same30AIME questions x seeds42/43/44,90requests per arm.
Original TraDo model revision/numerical snapshot, runtime, prompts, native
block4/steps4 sampler, temperature1/top_k0/top_p1/confidence.9/EOS, output
cap2000, official scorer. No environment upgrades or peer-worktree writes.
One H100 worker;900second nvidia-smi checks; wait for idle before each worker.

Before fresh controls: independent CUDA/operator checks, exact historical
HumanEval all-kept replay and two exact fresh AIME all-kept repeats. Freeze
input/model/source/scorer identities before generation. Controls write eight
immutable shards each with private generation hashes and public work counts.

Then BLASST-CTI and native C-gated V2-CTI AIME,90requests each. Each replays
the new all-kept AIME01 record exactly before calibration. Independently
count-calibrate each variant on its six frozen prompt-length strata,48–52%
target, up to10candidates, no gold/correctness/parseability/output-length
selection and no target-driven full-panel retries. First-call C-gate4 and
all original native settings remain fixed. Use same source-bound recovery
adapter; no modifications to frozen original sources or old evidence.

360new requests:180controls+180variants. Compare new variants against fresh
controls; keep old dense/all-kept/V31/V3a/V2 AIME results clearly marked as
historical exploratory references with unresolved AIME replay limitation.
Do not claim an exact numerical trajectory match to those old results.
Official scoring, question-cluster paired intervals (three seeds/problem),
N/C/T,EOS/output-cap/native-cap work,calibration/physical tiles/discovery/GPU
accounting,source/scorer/shard/privacy/fairness and historical-integrity audit
remain required. No speedup/noninferiority inference.
