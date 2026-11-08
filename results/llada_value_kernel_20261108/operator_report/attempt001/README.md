# Same-input operator results

CUDA graph replay times are microseconds; capture/warmup is excluded. Reference refresh below is eager, so it is shown separately from graph replay and must not be divided directly to claim a kernel speedup. First-call native Q/K/V states are identical within each row. Thresholds are historical and unchanged.

| Native cell | Method | Achieved sparsity | Dense Flash, graph | Prior refresh core, graph | Warp refresh core, graph | Full cached prior refresh, graph | Original refresh, eager |
|---|---|---:|---:|---:|---:|---:|---:|
| aime26 / 192 keys | V2-CTI | 0.00% | 11.4 | 20.3 | 22.4 | 46.9 | 1303.5 |
| aime26 / 192 keys | C-gate | 0.00% | 11.0 | 20.5 | 22.7 | 47.0 | 1238.4 |
| humaneval / 192 keys | V2-CTI | 62.50% | 11.1 | 19.9 | 22.1 | 43.7 | 1120.8 |
| humaneval / 192 keys | C-gate | 62.50% | 11.3 | 20.3 | 22.4 | 44.4 | 1220.3 |
| ruler128k / 130720 keys | V2-CTI | 47.43% | 239.9 | 3864.2 | 3325.8 | 3894.0 | 13108.7 |
| ruler128k / 130720 keys | C-gate | 45.62% | 240.6 | 4313.4 | 3118.5 | 4367.0 | 13554.8 |
| longbench_v2 / 28800 keys | V2-CTI | 95.53% | 63.3 | 713.2 | 662.1 | 740.5 | 2879.1 |
| longbench_v2 / 28800 keys | C-gate | 94.40% | 63.0 | 828.0 | 627.3 | 858.7 | 3211.5 |
| longbench_v2 / 121824 keys | V2-CTI | 98.27% | 223.3 | 2907.7 | 2359.1 | 2931.8 | 10931.0 |
| longbench_v2 / 121824 keys | C-gate | 97.88% | 224.0 | 3354.4 | 2190.2 | 3393.2 | 11396.7 |

Warp refresh core excludes projection and once-per-refresh map/list setup. Full cached refresh includes them. The core alone remains slower than dense, so adding setup cannot establish a dense refresh win. Short native contexts retain the earlier fused streaming refresh in the selected runtime; the warp short-context rows above are diagnostic.

| Synthetic keys | Achieved sparsity | FA4 held splits | Held, graph us | Dense, graph us | Measured ratio |
|---|---:|---:|---:|---:|---:|
| 4096 | 52.15% | 16 | 20.4 | 18.8 | 0.92x |
| 4096 | 96.09% | 16 | 16.2 | 19.0 | 1.17x |
| 32768 | 49.82% | 16 | 54.7 | 74.8 | 1.37x |
| 32768 | 97.75% | 16 | 19.2 | 74.8 | 3.89x |
| 130720 | 49.98% | 16 | 137.4 | 236.1 | 1.72x |
| 130720 | 98.02% | 16 | 23.4 | 237.3 | 10.13x |

The serial register-prefetch sweep retained exact masks/state/mass in all15 configurations. Best core time was3869.0us versus3925.5us baseline; that small gain was not integrated. The first overlapping timing attempt is explicitly rejected and preserved. Warp admission passed60 native-state cases with exact masks/log-masses and the independent144-case finite suite,4 cache cases and6 nonfinite cases.

The remaining cost combines mandatory QK/FP32 Gaussian32 PZ on all tiles, the exact serial mass/state dependencies, and limited head-level occupancy. FP32 PZ uses three TF32 products rather than a single BF16 product; a rank32 sketch is not simply one-quarter of the hardware work of D128 PV. Static instruction-shape analysis is not a latency lower bound.

Preserved negative probes include fully serial fused scanning, several window sizes/layouts, scaled mass (rejected for a native threshold flip), CUDA warp/cluster/shared scans, causal norm certificates, separate producer mass, register prefetch and warp-local admission. Only independently qualified paths remain opt-in; no historical result is overwritten.
