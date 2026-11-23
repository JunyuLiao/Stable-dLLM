# DiffusionGemma GraphWalks 45K BFS sweep

The official grader independently reproduced 800 scores from 560 new sparse generations and 240 imported development scores. Six control generations qualified the fresh H100 lease. The 50-question cohort combines 15 development, four prior count-only calibration and 31 previously untouched graphs. All 16 configurations use the same graph identities and seeds. LOCAL, prefill and commit stay dense.

| Method | B | Full F1 | Full GLOBAL skip | Untouched F1 | Untouched GLOBAL skip | Full mean calls | Full parse failures | Full caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact mass | 512 | 0.5098 | 42.74% | 0.5074 | 43.65% | 960.6 | 16 | 13 |
| Exact mass | 256 | 0.4796 | 71.61% | 0.4809 | 71.19% | 1044.7 | 16 | 12 |
| Exact mass | 128 | 0.4743 | 85.15% | 0.4998 | 85.09% | 854.6 | 13 | 11 |
| Exact mass | 64 | 0.4011 | 92.42% | 0.5049 | 92.19% | 886.5 | 19 | 17 |
| BLASST-CTI | 512 | 0.4724 | 46.93% | 0.4655 | 47.21% | 699.3 | 12 | 3 |
| BLASST-CTI | 256 | 0.4824 | 72.68% | 0.5164 | 73.29% | 786.5 | 13 | 4 |
| BLASST-CTI | 128 | 0.4131 | 88.12% | 0.4151 | 88.34% | 1066.5 | 24 | 16 |
| BLASST-CTI | 64 | 0.2723 | 93.24% | 0.3254 | 93.06% | 1106.8 | 30 | 22 |
| V2-CTI | 512 | 0.5270 | 42.03% | 0.5112 | 42.65% | 936.8 | 14 | 9 |
| V2-CTI | 256 | 0.4380 | 75.12% | 0.4695 | 76.45% | 1031.1 | 11 | 8 |
| V2-CTI | 128 | 0.3749 | 88.08% | 0.4162 | 88.80% | 1168.1 | 17 | 7 |
| V2-CTI | 64 | 0.4064 | 92.88% | 0.4024 | 93.39% | 1272.4 | 20 | 15 |
| C-gate V2-CTI | 512 | 0.4328 | 49.50% | 0.4578 | 51.85% | 1023.1 | 20 | 10 |
| C-gate V2-CTI | 256 | 0.5213 | 75.23% | 0.5677 | 74.34% | 1033.0 | 17 | 11 |
| C-gate V2-CTI | 128 | 0.4423 | 86.33% | 0.4948 | 87.28% | 919.6 | 17 | 8 |
| C-gate V2-CTI | 64 | 0.3796 | 93.36% | 0.3454 | 93.94% | 991.1 | 15 | 11 |

Same-budget paired intervals resample graphs within each cohort. A pooled achieved GLOBAL sparsity gap above 0.5 percentage points makes the comparison unmatched. Intervals are pointwise 95% percentile intervals.

## Full cohort

6 of 24 paired comparisons met the sparsity tolerance.

| Method vs reference | B | F1 gap | Paired 95% interval | GLOBAL gap |
|---|---:|---:|---:|---:|
| C-gate V2-CTI vs V2-CTI | 256 | +0.0833 | [-0.0628, +0.2318] | +0.115 pp |
| V2-CTI vs BLASST-CTI | 128 | -0.0382 | [-0.1616, +0.0876] | -0.037 pp |
| V2-CTI vs Exact mass | 64 | +0.0054 | [-0.1353, +0.1538] | +0.452 pp |
| V2-CTI vs BLASST-CTI | 64 | +0.1342 | [+0.0032, +0.2693] | -0.365 pp |
| C-gate V2-CTI vs BLASST-CTI | 64 | +0.1073 | [-0.0207, +0.2377] | +0.118 pp |
| C-gate V2-CTI vs V2-CTI | 64 | -0.0268 | [-0.1419, +0.0903] | +0.483 pp |

## Previously untouched cohort

2 of 24 paired comparisons met the sparsity tolerance.

| Method vs reference | B | F1 gap | Paired 95% interval | GLOBAL gap |
|---|---:|---:|---:|---:|
| V2-CTI vs BLASST-CTI | 128 | +0.0011 | [-0.1665, +0.1636] | +0.458 pp |
| V2-CTI vs BLASST-CTI | 64 | +0.0770 | [-0.0985, +0.2567] | +0.328 pp |

[Curve CSV](curve_points.csv) · [PNG figure](bfs_f1_vs_global_sparsity.png) · [PDF figure](bfs_f1_vs_global_sparsity.pdf) · [All paired comparisons](paired_f1.csv) · [Independent rescore](rescore.json) · [Cross-lease control parity](../../cross_lease.json)
