# AIME fixed prefix budget for approximately 50% consumed sparsity

**Recommend K=960 prefix tokens (15 optional KV64 tiles), plus all mandatory current-canvas/boundary tiles.** Four-call reuse and full-support refresh remain unchanged.

CPU-only count analysis of two completed90-request AIME trajectories: the new K1920/dense-refresh arm and the matched fresh all-kept control. No new model generation, CUDA use, accuracy/gold access, threshold tuning or frozen-source edits. Input records are bound by SHA256 in binding.json and reverified after analysis.

| Fixed K, prefix tokens | Optional prefix tiles | Predicted pooled sparsity, K1920 trajectory | Predicted pooled sparsity, all-kept trajectory |
|---:|---:|---:|---:|
| 768 | 12 | 53.035–53.049% | 52.952–52.994% |
| 832 | 13 | 52.009–52.028% | 51.920–51.970% |
| 896 | 14 | 50.993–51.023% | 50.897–50.960% |
| 960 | 15 | 49.994–50.044% | 49.889–49.980% |
| 1024 | 16 | 49.001–49.079% | 48.887–49.015% |
| 1088 | 17 | 48.012–48.117% | 47.889–48.051% |
| 1152 | 18 | 47.038–47.163% | 46.905–47.096% |
| 1280 | 20 | 45.163–45.292% | 45.013–45.220% |
| 1920 | 30 | 36.511–36.511% | 36.241–36.452% |

The K1920 trajectory contains27061 denoising calls over2095 native started canvases (N/request300.68,C/request23.28,pooledN/C12.92). Refresh consumes74945920 of267793760 eligible GLOBAL tiles:27.986%, rather than a nominal25%, because each canvas starts a new four-call cycle and many end partway through it. Held calls therefore need69.431% sparsity to reach50% pooled. The all-kept trajectory independently gives27.965% refresh work and69.411% required held sparsity.

For each canvas c, P_c is floor(current_start/64) eligible optional prefix tiles, M_c is4 or5 mandatory overlapping tiles, n_c is its denoising calls, and h_c=n_c-ceil(n_c/4). With B=K/64, skipped tiles per head/Q128 unit are h_c*max(P_c-B,0), while eligible tiles are n_c*(P_c+M_c). Sum these across all requests/canvases; all five GLOBAL layers and32 head/Q128 units per layer multiply numerator and denominator equally. This exactly counts full refresh, short-prefix saturation, tile boundaries and native lookahead canvases. It is consumer tile accounting, not total FLOPs: discovery QK/LOCAL/prefill/commit remain separate.

Saved records retain canvas-call histograms and aggregates but not ordered per-canvas call lists. The analysis represents all permutations of the saved call-count histogram across their known canvas positions, constrained by per-request N/C, eligible work, refresh/held calls and work, context-length buckets, and (for K1920) actual selected/consumed prefix quotas and first-canvas work. Min/max linear programs relax permutation variables, so the ranges conservatively enclose all consistent integer orderings. They are fixed-trajectory accounting bounds, not confidence intervals or fresh benchmark measurements. At K1920 the method reproduces actual36.511321% sparsity exactly. At K960 it bounds the main trajectory to49.993954–50.044333%, and all-kept to49.889036–49.980169%.

At K960 retain15 optional wholly-prefix tiles plus4/5 mandatory canvas tiles:19/20 physical tiles when enough prefix exists. Boundary prefix keys are additional; do not assume all physical tiles contain64 valid keys. Preserve short-prefix saturation and report actual work on any future run. Use the same pooled consumed GLOBAL denominator for comparisons; individual-request sparsity allocation remains different.

Changing K can change attention and native generation, so actual end-to-end sparsity must be measured in a new frozen run. K960 is a count-only prospective operating point, not a guarantee of50% on its new trajectory, and does not predict accuracy.

The auxiliary first attempt is preserved: it incorrectly interpreted historical phase/first as the first canvas, whereas it means call1 across all canvases. Attempt002 corrects only that all-kept constraint, and leaves original scientific source/records unchanged. Both primary and auxiliary analyses are CPU-only. See attempt001/failure.json and source diff; no generation or scoring rerun occurred.
