## aime26

| Method | Correct | Accuracy | N/req | C/req | N/C | T/req | GLOBAL sparsity | EOS / cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL dense | 47/90 | 52.22% | 278.28 | 21.86 | 12.73 | 5257.9 | 0.00% | 55 / 35 |
| PIECEWISE dense | 47/90 | 52.22% | 278.28 | 21.86 | 12.73 | 5257.9 | 0.00% | 55 / 35 |
| All-kept | 50/90 | 55.56% | 301.87 | 23.10 | 13.07 | 5580.6 | 0.00% | 54 / 36 |
| Mass ranking | 47/90 | 52.22% | 206.51 | 12.00 | 17.21 | 2716.8 | 48.93% | 78 / 12 |
| V2-CTI | 48/90 | 53.33% | 302.78 | 23.36 | 12.96 | 5647.5 | 48.81% | 53 / 37 |
| BLASST-CTI | 48/90 | 53.33% | 288.80 | 22.48 | 12.85 | 5427.5 | 45.05% | 53 / 37 |
| Length V2-CTI | 54/90 | 60.00% | 293.19 | 23.23 | 12.62 | 5621.7 | 45.08% | 56 / 34 |
| C-gated V2-CTI | 48/90 | 53.33% | 286.14 | 22.46 | 12.74 | 5419.1 | 49.52% | 55 / 35 |
| Cumulative D512 | 53/90 | 58.89% | 285.72 | 22.67 | 12.61 | 5467.5 | 49.82% | 56 / 34 |

N counts actual denoising calls; C counts started canvases including native lookahead; T counts returned tokens. N/C is pooled. Sparsity counts physical GLOBAL Q128/KV64 denoising tiles, including mandatory support. LOCAL/prefill/commit stay dense.

## humaneval

| Method | Correct | Accuracy | N/req | C/req | N/C | T/req | GLOBAL sparsity | EOS / cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL dense | 158/164 | 96.34% | 47.10 | 6.20 | 7.59 | 1198.3 | 0.00% | 164 / 0 |
| PIECEWISE dense | 158/164 | 96.34% | 47.10 | 6.20 | 7.59 | 1198.3 | 0.00% | 164 / 0 |
| All-kept | 157/164 | 95.73% | 48.08 | 6.18 | 7.78 | 1195.8 | 0.00% | 164 / 0 |
| Mass ranking | 149/164 | 90.85% | 39.67 | 2.54 | 15.64 | 281.8 | 39.53% | 164 / 0 |
| V2-CTI | 157/164 | 95.73% | 51.29 | 6.48 | 7.92 | 1267.9 | 58.73% | 163 / 1 |
| BLASST-CTI | 158/164 | 96.34% | 52.10 | 6.18 | 8.43 | 1193.0 | 52.36% | 164 / 0 |
| Length V2-CTI | 159/164 | 96.95% | 51.09 | 6.26 | 8.16 | 1214.7 | 54.22% | 164 / 0 |
| C-gated V2-CTI | 159/164 | 96.95% | 53.63 | 6.55 | 8.18 | 1297.9 | 67.84% | 162 / 2 |
| Cumulative D512 | 159/164 | 96.95% | 51.35 | 6.26 | 8.21 | 1205.0 | 58.91% | 163 / 1 |

N counts actual denoising calls; C counts started canvases including native lookahead; T counts returned tokens. N/C is pooled. Sparsity counts physical GLOBAL Q128/KV64 denoising tiles, including mandatory support. LOCAL/prefill/commit stay dense.
