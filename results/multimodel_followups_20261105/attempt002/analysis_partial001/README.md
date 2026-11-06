# Partial follow-up results: six completed panels

Campaign is incomplete: 6/18 panels; TraDo AIME all-kept replay gate failed before sparse generation. Remaining work awaits a bounded replay diagnostic and H100 availability. Previously examined exploratory cohorts.

| Variant | Model | Benchmark | Official score | Full credit | N | C | T | N/request | C/request | N/C | Sparsity | EOS / output caps |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| blasst | llada22 | longbench_v2 | 31.90% | 126/395 | 3722 | 715 | 9240 | 9.42 | 1.81 | 5.206 | 98.1562% | 361 / 34 |
| blasst | trado | longbench_v2 | 44.44% | 80/180 | 2079 | 858 | 2907 | 11.55 | 4.77 | 2.423 | 97.8809% | 173 / 7 |
| blasst_cti | llada22 | aime26 | 36.67% | 33/90 | 125063 | 13880 | 441573 | 1389.59 | 154.22 | 9.010 | 51.0154% | 90 / 0 |
| blasst_cti | llada22 | humaneval | 78.05% | 128/164 | 4664 | 1355 | 38288 | 28.44 | 8.26 | 3.442 | 50.0977% | 164 / 0 |
| blasst_cti | llada22 | ruler128k | 85.06% | 99/130 | 1021 | 237 | 3668 | 7.85 | 1.82 | 4.308 | 49.4357% | 130 / 0 |
| blasst_cti | llada22 | longbench_v2 | 35.44% | 140/395 | 3568 | 718 | 9202 | 9.03 | 1.82 | 4.969 | 98.4596% | 357 / 38 |

RULER uses fractional official credit. All completed sparsities meet their frozen bands. Count-only thresholds and paired question bootstrap intervals are in summary.json and paired.json. HumanEval syntax/substantive diagnostics are in summary.json. These partial scores did not choose calibration thresholds.

Frozen source50db5f67; CTI prefill-delegation correction79b15510. All complete shards/private output hashes, native replay gates, all-layer tile accounting, scorer identities and769 protected historical files pass. The full18-cell source/scorer/privacy/fairness/publication audit is pending. No speedup or noninferiority claim.
