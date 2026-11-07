# TraDo AIME numerical reproducibility correction

The 2026-11-07 diagnosis found process-dependent timing autotuning in the
publisher's Triton RMSNorm. The first differing operation is prefill layer-0
query normalization: identical projection outputs, but num_warps=4 versus1
produce three different BF16 values. The library autotune key excludes row
count; the first prompt and noisy timing can determine a process-wide choice.
CUDA RNG states agree, so RNG reseeding cannot fix this numerical divergence.

This is a new numerical runtime, `trado_rmsnorm_w4_fixed_v1`. Preserve the
publisher RMSNorm kernel and wrapper, but allow exactly one launch config:
num_warps4, num_stages3, num_ctas1 for every RMSNorm width. Install before the
first forward, reject late installation, fingerprint the kernel source, and
verify the pin before/after every request. Do not modify shared environments,
checkpoints, old executable snapshots, or completed campaigns. Four warps is
a fixed implementation choice made before scoring, not selected by accuracy
or similarity to an old completion. No sampler or attention algorithm changes.

Before new benchmark generation, commit this spec/source, freeze all source,
input, model and scorer identities, and bind a new attempt under
`results/trado_aime_repro_20261107/`. Run focused CPU fail-closed tests, an
identical-input CUDA RMSNorm intervention for all six historical warp options
and an FP32 reference, and full native trajectories in two fresh processes:
cold/forward order versus synthetic-qualified + HumanEval-warmed/reverse
order. The fixed validation cohort is AIME items1/15/30, seeds42/43/44 for
item1, seed42 for item15 and seed44 for item30; both native dense and all-kept
FA4. Compare complete token hashes, exact native work counts, EOS and caps;
retain raw tokens privately. Benchmark launch requires all ten pairs exact.
Earlier bounded first100-call cold/warm comparisons are diagnostic evidence,
not benchmark completion evidence.

Then run fresh corrected controls only: native dense and all-kept FA4, all30
AIME26 problems x seeds42/43/44,90requests per arm, cap2000. Use the original
TraDo checkpoint revision2d37bd3ebb743a62a3bfecc4cd27b92cf396c5a7,
snapshot8c0d14b031636ddcc708df75fa1d57aefa8b0ba4, adapter, prompts/tokenizer,
native block4/steps4, temperature1/top_k0/top_p1/confidence.9/EOS, dense
prefill/commit, original FA4 consumer and official numeric scorer. No threshold
calibration is needed for controls. Replay every validation cell encountered
in the full panel exactly. Count-only sparse calibration and sparse campaigns
are outside this correction; old sparse scores cannot be compared as matched
to the corrected controls until rerun with this numerical pin.

One H100 worker at a time, fresh idle/health check before each worker and
nvidia-smi every900seconds. Failed attempts and all historical results remain
immutable. Stop on nonzero worker exit, source/input/model drift, CUDA failure,
configuration drift or trajectory mismatch; a relaunch gets a new attempt.
No DiffusionGemma generation. Native dense and all-kept need not match each
other: the reproducibility check compares each arm with itself across process
histories. These are previously examined exploratory cohorts.

Report both full90-request controls: official accuracy/full-credit counts,
per-seed scores, N/C/T and normalized values, EOS/cap rates, actual physical
tiles/sparsity, instrumented GPU seconds and paired question-cluster intervals.
Keep old historical and earlier fresh scores separate. Do not retroactively
rename their replay gates as passing or claim recovery of an unrecorded old
autotune configuration. Complete source/scorer/private-public joins/privacy/
historical-integrity audits before publishing. No speedup or noninferiority
claim follows from this correction.
