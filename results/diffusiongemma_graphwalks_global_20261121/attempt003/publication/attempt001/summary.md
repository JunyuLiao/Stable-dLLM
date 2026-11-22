# DiffusionGemma GraphWalks 45K development sweep

The pinned official grader independently reproduced 570 scores. The run used 506 new scored generations, 64 reused rows and 160 new count-only generations. The 62 untouched 45K graphs remain reserved for confirmation.

Controls agreed on output tokens, native trajectory and official F1 on 30/30 graphs. Each row keeps all LOCAL attention dense.

| Arm | B | Macro F1 | BFS F1 | Parents F1 | GLOBAL sparsity | Mean calls | Parse failures | Caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Corrected FULL | — | 0.265 | 0.530 | 0.000 | 0.00% | 1156.8 | 21 | 20 |
| PIECEWISE | — | 0.265 | 0.530 | 0.000 | 0.00% | 1156.8 | 21 | 20 |
| All-kept FA4 | — | 0.265 | 0.530 | 0.000 | 0.00% | 1156.8 | 21 | 20 |
| Exact mass | 512 | 0.237 | 0.475 | 0.000 | 44.20% | 926.9 | 19 | 19 |
| Exact mass | 256 | 0.241 | 0.483 | 0.000 | 72.39% | 1123.6 | 20 | 19 |
| Exact mass | 128 | 0.241 | 0.481 | 0.000 | 85.67% | 826.7 | 18 | 18 |
| Exact mass | 64 | 0.066 | 0.131 | 0.000 | 92.78% | 1101.9 | 24 | 24 |
| BLASST-CTI | 512 | 0.228 | 0.455 | 0.000 | 43.68% | 833.8 | 20 | 17 |
| BLASST-CTI | 256 | 0.203 | 0.406 | 0.000 | 68.71% | 856.4 | 20 | 17 |
| BLASST-CTI | 128 | 0.177 | 0.354 | 0.000 | 86.31% | 1086.5 | 23 | 19 |
| BLASST-CTI | 64 | 0.084 | 0.168 | 0.000 | 93.08% | 1133.8 | 26 | 22 |
| V2-CTI | 512 | 0.264 | 0.529 | 0.000 | 39.21% | 983.1 | 19 | 18 |
| V2-CTI | 256 | 0.183 | 0.366 | 0.000 | 72.58% | 945.0 | 20 | 18 |
| V2-CTI | 128 | 0.163 | 0.269 | 0.057 | 87.37% | 1129.5 | 21 | 16 |
| V2-CTI | 64 | 0.201 | 0.401 | 0.000 | 92.28% | 1160.9 | 21 | 19 |
| C-gate V2-CTI | 512 | 0.198 | 0.397 | 0.000 | 42.47% | 873.8 | 20 | 19 |
| C-gate V2-CTI | 256 | 0.229 | 0.458 | 0.000 | 72.83% | 1154.2 | 22 | 21 |
| C-gate V2-CTI | 128 | 0.199 | 0.398 | 0.000 | 84.68% | 857.7 | 21 | 20 |
| C-gate V2-CTI | 64 | 0.217 | 0.434 | 0.000 | 92.52% | 973.3 | 19 | 19 |

The macro weights BFS and parent-finding equally. Task scores and parse failures show where floor or ceiling effects limit the development curve.

- Exact mass first crossed at B=64. B=128 to B=64 bracketed the crossing.
- BLASST-CTI first crossed at B=256. B=512 to B=256 bracketed the crossing.

The paired deterioration contrast is positive when value-aware F1 falls less. Its bootstrap intervals are 98.75% per contrast across four comparisons. Matching requires absolute achieved GLOBAL sparsity gaps of at most 0.5 percentage points at both endpoints.

- V2-CTI vs Exact mass at B=128 to 64 is unmatched. Contrast +0.212 [-0.033, +0.478]. Stressed F1 0.201 vs 0.066. Achieved sparsity gaps +1.70 and -0.50 pp.
- C-gate V2-CTI vs Exact mass at B=128 to 64 is unmatched. Contrast +0.193 [-0.002, +0.363]. Stressed F1 0.217 vs 0.066. Achieved sparsity gaps -0.99 and -0.26 pp.
- V2-CTI vs BLASST-CTI at B=512 to 256 is unmatched. Contrast -0.057 [-0.203, +0.090]. Stressed F1 0.183 vs 0.203. Achieved sparsity gaps -4.47 and +3.87 pp.
- C-gate V2-CTI vs BLASST-CTI at B=512 to 256 is unmatched. Contrast +0.055 [-0.182, +0.328]. Stressed F1 0.229 vs 0.203. Achieved sparsity gaps -1.21 and +4.13 pp.

[Curve and work table](curve_points.csv) · [Curve figure](f1_curve.png) · [Per-budget paired F1](paired_f1.csv) · [Deterioration](deterioration.csv) · [Independent rescore](rescore.json) · [Generation plan](../../generation_plan.json)
