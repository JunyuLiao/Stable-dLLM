# LLaDA2.2-mini accuracy versus measured tile sparsity

36 verified method–target cells. 31 generated for this sweep and 5 carried forward from prior verified measurements. 130 prompts and seed 42 per point.

[Figure (PNG)](accuracy_vs_sparsity.png) · [Vector figure (PDF)](accuracy_vs_sparsity.pdf) · [Plot data (CSV)](curve_points.csv)

| Target | Method | Achieved | RULER score |
|---:|---|---:|---:|
| 90% | Mass ranking | 89.932% | 81.03 |
| 90% | BLASST-CTI | 89.989% | 80.90 |
| 90% | V2-CTI | 90.039% | 81.96 |
| 90% | Cumulative D128 | 89.514% | 82.41 |
| 90% | C-gate V2-CTI | 89.850% | 83.13 |
| 90% | Temporal T | 90.080% | 82.50 |
| 93% | Mass ranking | 93.133% | 78.26 |
| 93% | BLASST-CTI | 92.777% | 81.47 |
| 93% | V2-CTI | 93.147% | 81.28 |
| 93% | Cumulative D128 | 92.888% | 79.56 |
| 93% | C-gate V2-CTI | 93.178% | 82.13 |
| 93% | Temporal T | 92.964% | 82.56 |
| 95% | Mass ranking | 94.985% | 74.21 |
| 95% | BLASST-CTI | 94.900% | 80.36 |
| 95% | V2-CTI | 94.984% | 81.59 |
| 95% | Cumulative D128 | 94.747% | 80.35 |
| 95% | C-gate V2-CTI | 95.017% | 82.44 |
| 95% | Temporal T | 95.073% | 80.76 |
| 95.5% | Mass ranking | 95.496% | 66.71 |
| 95.5% | BLASST-CTI | 95.587% | 79.64 |
| 95.5% | V2-CTI | 95.461% | 79.55 |
| 95.5% | Cumulative D128 | 95.329% | 77.32 |
| 95.5% | C-gate V2-CTI | 95.566% | 79.78 |
| 95.5% | Temporal T | 95.426% | 78.92 |
| 96% | Mass ranking | 96.138% | 51.12 |
| 96% | BLASST-CTI | 96.102% | 71.03 |
| 96% | V2-CTI | 95.897% | 76.28 |
| 96% | Cumulative D128 | 96.127% | 68.44 |
| 96% | C-gate V2-CTI | 96.098% | 74.74 |
| 96% | Temporal T | 96.051% | 73.50 |
| 97% | Mass ranking | 97.046% | 33.87 |
| 97% | BLASST-CTI | 97.107% | 26.92 |
| 97% | V2-CTI | 96.871% | 52.77 |
| 97% | Cumulative D128 | 97.068% | 58.00 |
| 97% | C-gate V2-CTI | 97.004% | 50.19 |
| 97% | Temporal T | 97.038% | 36.74 |

Target grid marks are joined in target order. Every point's x coordinate is the observed rate. Temporal T is the historical argmax-flip EMA on the same Gaussian32 V2-CTI receiver. The same previously examined prompts are used at every point.
