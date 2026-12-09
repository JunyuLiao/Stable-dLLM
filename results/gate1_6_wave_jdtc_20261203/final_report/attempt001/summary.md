# Gate 1.6 Wave-JDTC closeout

**Partial campaign. No-Go for unseen Gate 2 confirmation.** Stage 1 met the numerical speed gate on all three synthetic geometries. Stage 2 finished two of six required scalar fits. The universal-ε transfers and every Stage 3 and 4 cell remain unrun. Gate 2 reserves remained sealed.

The H100 was verified in Default mode at 06:32:25 UTC on December 4, with 0 MiB used, zero compute clients, and zero volatile or aggregate ECC errors. The 14.5-hour hard cap was missed by 28 minutes 2 seconds. Reservation wall time was 14.967 hours, including idle time after the last recorded model worker. The release request found an orphaned private MPS server. Closeout verified its original process identity and absence of clients, stopped it through its private control channel, and restored the original mode. [Release verification](gpu_release_verification.json) · [Recovery receipt](../../reservation/attempt001/released.json)

## Stage 1

The benchmark used 24 randomized interleaved rounds, eight replays per sample, and 10,000 paired round bootstrap draws. The denominator is the faster of dense FA4 and Exact Mass @ 2B in each bootstrap draw. Each sparse candidate uses the same discovery implementation as its Exact Mass @ 2B comparator. Gate counters recorded zero timed captures and compiles. The full cycle includes refresh discovery, selection and packing, plus four attention calls and any tail work.

| Geometry | Arm | Discovery | Optional min / mean / max | Discovery µs | Select / pack / tail µs | Four calls µs | Ratio to faster control | 95% CI | Upper 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLaDA 128K | dense_fa4 | none | 2047 / 2047 / 2047 | — | — | 5310.3 | 5.276 | [5.272, 5.283] | 5.282 |
| LLaDA 128K | exact_mass_b | legacy | 102 / 102 / 102 | 178.3 | 130.1 | 677.5 | 0.673 | [0.672, 0.674] | 0.674 |
| LLaDA 128K | exact_mass_2b | legacy | 204 / 204 / 204 | 178.4 | 140.3 | 1006.5 | 1.000 | [1.000, 1.000] | 1.000 |
| LLaDA 128K | wave_qk_prune | legacy | 0 / 102 / 112 | 178.5 | 94.3 | 661.8 | 0.658 | [0.655, 0.659] | 0.659 |
| LLaDA 128K | wave_jdtc | legacy | 0 / 102 / 112 | 178.4 | 116.9 | 707.8 | 0.703 | [0.703, 0.705] | 0.704 |
| LLaDA 128K | wave_static_bos0 | legacy | 0 / 102 / 112 | 178.5 | 110.8 | 700.4 | 0.696 | [0.695, 0.697] | 0.697 |
| LLaDA 128K | wave_jdtc_cap4b_operator | legacy | 0 / 102 / 112 | 178.5 | 118.9 | 710.2 | 0.706 | [0.705, 0.707] | 0.706 |
| DG 46K | dense_fa4 | none | 716 / 716 / 716 | — | — | 5016.6 | 1.917 | [1.911, 1.927] | 1.926 |
| DG 46K | exact_mass_b | legacy | 64 / 64 / 64 | 2340.0 | 110.0 | 3566.2 | 0.816 | [0.811, 0.819] | 0.818 |
| DG 46K | exact_mass_2b | legacy | 128 / 128 / 128 | 2342.7 | 111.7 | 4372.2 | 1.000 | [1.000, 1.000] | 1.000 |
| DG 46K | wave_qk_prune | legacy | 0 / 64 / 128 | 2339.9 | 43.0 | 3895.2 | 0.891 | [0.886, 0.895] | 0.894 |
| DG 46K | wave_jdtc | legacy | 0 / 64 / 128 | 2342.3 | 93.5 | 4020.7 | 0.920 | [0.913, 0.923] | 0.923 |
| DG 46K | wave_static_bos0 | legacy | 0 / 64 / 128 | 2341.8 | 86.2 | 3983.0 | 0.911 | [0.907, 0.915] | 0.914 |
| DG 46K | exact_mass_b | gqa | 64 / 64 / 64 | 558.5 | 107.8 | 1796.8 | 0.687 | [0.684, 0.690] | 0.689 |
| DG 46K | exact_mass_2b | gqa | 128 / 128 / 128 | 558.7 | 109.8 | 2616.4 | 1.000 | [1.000, 1.000] | 1.000 |
| DG 46K | wave_qk_prune | gqa | 0 / 64 / 128 | 559.5 | 43.1 | 2133.1 | 0.815 | [0.812, 0.819] | 0.819 |
| DG 46K | wave_jdtc | gqa | 0 / 64 / 128 | 558.9 | 93.9 | 2232.4 | 0.853 | [0.850, 0.858] | 0.858 |
| DG 46K | wave_static_bos0 | gqa | 0 / 64 / 128 | 558.7 | 86.1 | 2214.5 | 0.846 | [0.842, 0.850] | 0.850 |
| DG 46K | wave_jdtc_cap4b_operator | gqa | 0 / 64 / 128 | 559.0 | 122.9 | 2259.5 | 0.864 | [0.862, 0.869] | 0.868 |
| DG 128K | dense_fa4 | none | 2044 / 2044 / 2044 | — | — | 14259.5 | 3.006 | [2.971, 3.036] | 3.027 |
| DG 128K | exact_mass_b | legacy | 102 / 102 / 102 | 6662.3 | 197.5 | 8457.0 | 0.863 | [0.859, 0.867] | 0.867 |
| DG 128K | exact_mass_2b | legacy | 204 / 204 / 204 | 6659.6 | 218.6 | 9803.8 | 1.000 | [1.000, 1.000] | 1.000 |
| DG 128K | wave_qk_prune | legacy | 0 / 102 / 204 | 6652.1 | 99.6 | 9164.4 | 0.935 | [0.932, 0.939] | 0.939 |
| DG 128K | wave_jdtc | legacy | 0 / 102 / 204 | 6645.5 | 197.5 | 9297.2 | 0.948 | [0.946, 0.955] | 0.954 |
| DG 128K | wave_static_bos0 | legacy | 0 / 102 / 204 | 6659.7 | 183.9 | 9301.7 | 0.949 | [0.945, 0.953] | 0.952 |
| DG 128K | exact_mass_b | gqa | 102 / 102 / 102 | 1559.8 | 199.4 | 3407.9 | 0.718 | [0.717, 0.722] | 0.721 |
| DG 128K | exact_mass_2b | gqa | 204 / 204 / 204 | 1560.1 | 217.1 | 4743.2 | 1.000 | [1.000, 1.000] | 1.000 |
| DG 128K | wave_qk_prune | gqa | 0 / 102 / 204 | 1561.0 | 100.1 | 4101.8 | 0.865 | [0.863, 0.870] | 0.869 |
| DG 128K | wave_jdtc | gqa | 0 / 102 / 204 | 1559.8 | 196.8 | 4243.0 | 0.895 | [0.893, 0.899] | 0.899 |
| DG 128K | wave_static_bos0 | gqa | 0 / 102 / 204 | 1558.3 | 183.9 | 4216.7 | 0.889 | [0.887, 0.894] | 0.893 |
| DG 128K | wave_jdtc_cap4b_operator | gqa | 0 / 102 / 218 | 1558.6 | 198.3 | 4335.4 | 0.914 | [0.911, 0.920] | 0.919 |

The primary Wave-JDTC upper bounds were **0.704** for LLaDA 128K, **0.858** for DG 46K, and **0.899** for DG 128K. The synthetic queries use a fixed head/Q128 concentration sweep and a mandatory-aligned local unit. Bisection used support counts and achieved mean B exactly. The LLaDA 2B mask peaked at 112 optional tiles with a cap of 204. The 4B references peaked at 112, 128, and 218 optional tiles, respectively. They therefore leave the worst-case 2B LLaDA and 4B wave skew unmeasured. The 4B operator rows are outside the native Stage 4 Pareto study. [Raw samples](../../stage1_kernels_r4/attempt001/stage1_r4_samples.csv) · [Source and runtime receipt](../../stage1_kernels_r4/attempt001/benchmark_receipt.json)

The final benchmark worker wrote both CSVs and its timing and gate receipts, then exited with code 134 and `malloc(): invalid size (unsorted)`. The closeout independently recomputed every timing ratio interval from the saved rounds and verified the recorded source hashes. The cause of the allocator error remains unresolved. An earlier replay's JSON serialization failure and a tuning configuration that exceeded H100 shared memory are retained in the private logs.

### Exact grouped D512 discovery

| KV length | Legacy µs | Grouped µs | Speedup |
| --- | --- | --- | --- |
| 4,096 | 183.9 | 44.9 | 4.10× |
| 46,080 | 2510.5 | 580.5 | 4.32× |
| 131,072 | 7133.3 | 1645.3 | 4.34× |

The selected kernel uses 32 query rows per head per subblock, 64 channels per D tile, two pipeline stages, and eight warps. Across six permuted paged cases, including partial query and KV tiles, maximum absolute log-mass error was **1.43e-5** versus FP32 and **9.54e-7** versus legacy discovery. Padding agreed in all six cases. CPU pytest passed 9 tests. The pinned H100 run passed all 45 tests, including five selector workspace allocation checks under graph capture. [GQA binding](../../stage1_kernels_r4/attempt001/gqa_binding.json) · [Test receipt](pytest_receipt.json)

## Stage 2

Each RULER4K trial covered twelve previously exposed prompts, one per selected task, disjoint from the 130-prompt matrix by ID and prompt hash. The four complete trials contain 48 native requests. Only pooled physical GLOBAL skip controlled the ε search. The two frozen reference budget inputs were the archived RULER4K nominal skip settings `0.95892` and `0.9805`, used to derive the uniform per-canvas `B_ref` and the specified cap. The measured target tolerance was ±0.5 percentage points.

| Target | ε | Eligible tiles | Kept tiles | Pooled GLOBAL skip | Error pp | Trials |
| --- | --- | --- | --- | --- | --- | --- |
| 95% | 0.5 | 1,661,440 | 82,389 | 95.0411% | 0.041 | 1 |
| 97% | 0.875 | 2,807,360 | 83,031 | 97.0424% | 0.042 | 3 |

The GW-45K runner was prepared and its exposed calibration source was checked for graph overlap, with no trial launched. The request for sixteen HumanEval calibration tasks disjoint from the full 164-task panel remains unresolved. The transfer checks did not execute. No campaign-wide calibration spec was frozen. [Calibration audit](stage2_calibration.json)

## Stages 3 and 4

None of the 24 planned native development cells ran. No archive-control smoke, official full-cohort score, native paired interval, matched clean request latency, BOS-0 ablation, native cap sweep, or end-to-end profile was produced. The status CSVs retain the requested cells and leave unavailable measurements empty. [Development matrix](stage3_dev_matrix.csv) · [Ablation status](stage4_ablations.csv)

The operator harness inherits Yuhan’s V31 cross-step reuse and FA4 port. The static normalizer ablation follows FlashBlock-style reuse. Wave-JDTC selection and grouped exact discovery are current-study changes. All three Stage 1 timed geometries used the Gate 1.5B JDTC kernels.

A follow-up requires a fresh authorized lease and attempt, a host-side deadline that releases the lease across an agent interruption, and a decision on the disjoint HumanEval calibration cohort before freezing the native matrix. The allocator exit and the realized benchmark skew should be resolved before publishing the full operator proof.
