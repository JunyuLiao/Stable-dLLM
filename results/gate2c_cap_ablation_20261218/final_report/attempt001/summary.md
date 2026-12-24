# Gate 2C — per-head budget cap sensitivity (`cap ∈ {1B, 2B, 3B, 4B, ∞}`), RULER 32K unseen (n = 130)

Post-hoc sensitivity ablation of the pre-frozen `cap = 2B` design (D-078); not hyperparameter re-tuning. Every arm runs the frozen `geo:2:disc=fast@95` stack; only the per-head cap `c_h` changes. Same layer budget `K = U · quota` in every arm.

**Verdict.** No cap setting beats the frozen `cap = 2B` on either model. On SDAR, `2B` has the best accuracy (64.67%). Every other cap scores 1.9–3.3 pp lower, but none of these gaps is significant on its own (all 95% CIs include 0). On LLaDA, all five caps land within ±1.2 pp of each other (88.7–90.3%), which is too close to separate. So the data support keeping `2B` (no alternative is better), but they do not prove it is optimal. A non-significant gap does not show that two settings are equivalent.

- **Same work in every arm.** Realized FA4 tile skip is 0.9488 (±0.00003) in all 10 runs. EffKV/call varies by under 0.7% within each model (SDAR 0.1227–0.1232, LLaDA 0.1368–0.1377). Every refresh met the exact layer budget `sum_h k_h = U · quota` and `max_h k_h ≤ c_h` (0 violations). `N/C` does not drift with the cap (SDAR 9.55–10.35, LLaDA 3.87–4.09).
- **What the cap changes is how the budget is split across heads.** Relaxing the cap concentrates tiles in fewer heads. The share of head refreshes that hit the cap falls from 1.00 (`1B`) to 0.23 / 0.31 (`2B`, SDAR / LLaDA), then 0.09 / 0.14 (`3B`), 0.04 / 0.07 (`4B`) and 0 (`∞`). The Gini of per-head tile counts rises from 0 to 0.39 / 0.44 at `2B` and 0.53 / 0.65 at `∞`. With no cap, the busiest head takes 4.5–4.8× the mean on average (95th percentile 6.8–7.9×). Heads left with zero optional tiles grow from 0.3% / 0.7% (`2B`) to 0.5% / 2.4% (`∞`).
- **Where `2B` sits.** `2B` is the smallest cap that lets the budget move between heads, and the cap still binds in about a quarter to a third of head refreshes. Above `2B`, SDAR accuracy drops by about 3 pp. That drop comes mostly from the aggregation tasks (`cwe` 15 → 1–4%, `vt`, `fwe`). It also makes the gap to the dense controls significant: `cap_3b`, `cap_4b` and `cap_inf` are 5.2–5.8 pp below `allkept_fa4` / `native_dense`, with CIs entirely below 0. `cap_2b` (−2.4 / −2.6 pp) and `cap_1b` are not significantly below dense. This is consistent with a starvation knee at `2B`, but the knee is supported by direction and by the comparisons against dense, not by a significant `cap_2b`-versus-alternative difference.

## SDAR-8B-Chat-b32

| arm | acc % | Δ vs cap_2b [95% CI] | N/C | T | skip | EffKV/call | mean c_h | cap-hit | zero-head | max/mean (mean, p95) | Gini |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cap_1b` | 62.82 | -1.85 [-6.17, +2.56] | 9.553 | 26.6 | 0.9488 | 0.1232 | 24.2 | 1.000 | 0.000 | 1.00, 1.00 | 0.000 |
| `cap_2b` | 64.67 | ref | 10.207 | 28.8 | 0.9488 | 0.1227 | 48.4 | 0.229 | 0.003 | 2.00, 2.00 | 0.394 |
| `cap_3b` | 61.41 | -3.26 [-6.91, +0.27] | 10.353 | 27.8 | 0.9488 | 0.1228 | 72.6 | 0.086 | 0.004 | 2.95, 3.00 | 0.483 |
| `cap_4b` | 61.60 | -3.06 [-7.05, +0.90] | 10.069 | 27.4 | 0.9488 | 0.1227 | 96.7 | 0.035 | 0.005 | 3.70, 4.00 | 0.514 |
| `cap_inf` | 61.87 | -2.79 [-6.94, +1.35] | 10.154 | 28.2 | 0.9488 | 0.1229 | 490.7 | 0.000 | 0.005 | 4.47, 6.83 | 0.531 |

Read-only Gate 2A-2 controls (same 130 items, not re-run):

| arm | acc % | N/C | EffKV/call |
|---|---|---|---|
| `native_dense` | 67.22 | 10.009 | 1.0000 |
| `allkept_fa4` | 67.03 | 9.825 | 1.0000 |
| `em:1` | 64.69 | 9.772 | 0.1949 |
| `em:2` | 65.76 | 9.805 | 0.2447 |
| `geo:2:disc=fast@95` | 64.67 | 10.207 | 0.1227 |

Paired deltas vs `cap_1b` and the Gate 2A-2 controls (task-stratified, 10,000 draws):

| arm | vs cap_1b | vs allkept_fa4 | vs native_dense |
|---|---|---|---|
| `cap_1b` | ref | -4.21 [-8.42, +0.04] | -4.40 [-8.96, +0.19] |
| `cap_2b` | +1.85 [-2.56, +6.17] | -2.36 [-5.78, +1.08] | -2.55 [-6.56, +1.38] |
| `cap_3b` | -1.41 [-6.08, +3.12] | -5.62 [-10.04, -1.35] | -5.81 [-10.54, -1.17] |
| `cap_4b` | -1.22 [-5.58, +3.08] | -5.42 [-9.55, -1.38] | -5.62 [-10.05, -1.17] |
| `cap_inf` | -0.95 [-5.09, +3.21] | -5.15 [-9.15, -1.23] | -5.35 [-9.69, -1.04] |

## LLaDA2.2-mini

| arm | acc % | Δ vs cap_2b [95% CI] | N/C | T | skip | EffKV/call | mean c_h | cap-hit | zero-head | max/mean (mean, p95) | Gini |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cap_1b` | 88.74 | -1.12 [-3.08, +0.45] | 4.075 | 29.2 | 0.9488 | 0.1368 | 24.4 | 1.000 | 0.000 | 1.00, 1.00 | 0.000 |
| `cap_2b` | 89.86 | ref | 3.920 | 28.7 | 0.9488 | 0.1377 | 48.9 | 0.307 | 0.007 | 2.00, 2.00 | 0.440 |
| `cap_3b` | 90.33 | +0.47 [-1.78, +2.77] | 3.908 | 28.9 | 0.9488 | 0.1377 | 73.3 | 0.137 | 0.015 | 2.97, 3.00 | 0.565 |
| `cap_4b` | 89.83 | -0.03 [-2.33, +2.31] | 4.088 | 29.3 | 0.9487 | 0.1372 | 97.7 | 0.065 | 0.019 | 3.74, 4.00 | 0.612 |
| `cap_inf` | 88.71 | -1.15 [-3.67, +1.03] | 3.866 | 29.1 | 0.9488 | 0.1374 | 494.8 | 0.000 | 0.024 | 4.82, 7.92 | 0.647 |

Read-only Gate 2A-2 controls (same 130 items, not re-run):

| arm | acc % | N/C | EffKV/call |
|---|---|---|---|
| `native_dense` | 89.15 | 4.174 | 1.0000 |
| `allkept_fa4` | 88.10 | 4.046 | 1.0000 |
| `em:1` | 88.10 | 4.051 | 0.2202 |
| `em:2` | 90.21 | 3.844 | 0.2741 |
| `geo:2:disc=fast@95` | 89.86 | 3.920 | 0.1377 |

Paired deltas vs `cap_1b` and the Gate 2A-2 controls (task-stratified, 10,000 draws):

| arm | vs cap_1b | vs allkept_fa4 | vs native_dense |
|---|---|---|---|
| `cap_1b` | ref | +0.64 [-2.18, +3.56] | -0.41 [-2.95, +2.17] |
| `cap_2b` | +1.12 [-0.45, +3.08] | +1.76 [-1.41, +5.03] | +0.71 [-2.24, +3.85] |
| `cap_3b` | +1.59 [-0.08, +3.64] | +2.23 [-0.17, +5.10] | +1.18 [-0.91, +3.73] |
| `cap_4b` | +1.09 [-0.54, +3.14] | +1.73 [-1.47, +5.09] | +0.68 [-2.32, +3.86] |
| `cap_inf` | -0.04 [-2.04, +1.56] | +0.60 [-2.10, +3.40] | -0.45 [-2.83, +1.91] |

## Checks

- `cap_2b` bit-exact vs Gate 2A-2 `geo:2:disc=fast@95` (tokens SHA-256, N, C, T, eos, kept / discovery tiles, score): SDAR 130/130, LLaDA 130/130.
- Frozen paths unchanged (`git diff` / `git status`): True (14 paths).
- GPU release verified: True at lease 1.1185 h (Default / 0 MiB / 0% / 0 apps / 0 ECC).
- Privacy scan: see `privacy_scan.json`; raw generations stay in mode-0700 `private/`.

## Definitions

- `c_h`: per-head cap on optional prefix tiles; `B = prefix_budget(tiles, 1, 0.95)`; `quota = ceil(B)`; layer total `K = U · quota` (U = 32 SDAR heads, 16 LLaDA heads).
- cap-hit: share of (layer, head) refreshes with `k_h = c_h`; zero-head: share with `k_h = 0`; max/mean: `max_h k_h / mean_h k_h` per refresh (mean and 95th percentile over refreshes); Gini of `k_h`.
- Accuracy: official RULER equal-task average over 13 tasks × 10 items. Audit pass; no latency timing.
