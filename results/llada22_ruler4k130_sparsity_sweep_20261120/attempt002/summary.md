# LLaDA2.2-mini RULER4K baseline sparsity sweep

130 prompts at seed 42, with exact mass ranking and BLASST-CTI. The shared accuracy reference is the previous all-kept run on the same sparse FA4 path. Scores use the official equal-task RULER macro. Clear loss requires at least 5.0 points down for both methods. Intervals are pointwise and the search reuses the same prompts. This is exploratory.

| Historical reference | RULER / 100 | Denoising sparsity |
|---|---:|---:|
| all-kept FA4 | 81.63 | 0.00% |
| dense Flash SDPA | 81.24 | 0.00% |
| mass 70% | 82.53 | 69.09% |
| BLASST 70% | 81.40 | 68.13% |

| Nominal target | Method | Actual sparsity | Overall sparsity | Score | Δ vs all-kept [95% CI] | Δ vs own 70% setting | Joint drop at matched rate |
|---:|---|---:|---:|---:|---:|---:|---|
| 95% | Mass ranking | 93.83% | 32.79% | 77.45 | -4.18 [-6.65, -1.68] | -5.08 | no |
| 95% | BLASST-CTI | 93.77% | 34.10% | 80.31 | -1.32 [-4.41, +1.91] | -1.09 | no |
| 96.5% | Mass ranking | 95.50% | 37.34% | 66.71 | -14.92 [-19.74, -10.24] | -15.82 | no |
| 96.5% | BLASST-CTI | 95.59% | 33.31% | 79.64 | -1.99 [-5.26, +1.37] | -1.76 | no |
| 98% | Mass ranking | 96.66% | 42.59% | 45.60 | -36.03 [-41.45, -30.59] | -36.92 | yes |
| 98% | BLASST-CTI | 97.11% | 36.25% | 26.92 | -54.71 [-60.15, -49.24] | -54.47 | yes |

Nominal 100% retains the mandatory tile. Joint points require no more than a 1.0-point gap in measured sparsity. Each arm’s task scores, observed work counts, paired differences and trajectory statistics are in the summary JSON.
