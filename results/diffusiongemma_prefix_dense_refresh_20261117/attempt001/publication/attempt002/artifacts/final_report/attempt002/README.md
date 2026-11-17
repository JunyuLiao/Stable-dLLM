# Fixed prefix budgets with dense refresh

Previously examined exploratory cohorts. This jointly changes prefix allocation and refresh output support; neither effect is isolated.

Native model, sampler, prompts, seeds, 8192-token thinking-enabled caps, D512 consumer, graph-preserving eager compiler backend and MPS configuration match the completed fresh campaign. Refresh consumes full GLOBAL support; held calls use the saved mask. No thresholds or calibration.

## aime26

| Arm | Correct | Accuracy | GLOBAL sparsity | N/req | Started C/req | Committed C/req | N/C | T/req | Stop / cap | 48-cap canvases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL dense | 47/90 | 52.22% | 0.00% | 278.28 | 21.86 | 20.86 | 12.73 | 5257.9 | 55 / 35 | 3 |
| PIECEWISE dense | 47/90 | 52.22% | 0.00% | 278.28 | 21.86 | 20.86 | 12.73 | 5257.9 | 55 / 35 | 3 |
| All-kept | 50/90 | 55.56% | 0.00% | 301.87 | 23.10 | 22.10 | 13.07 | 5580.6 | 54 / 36 | 9 |
| Mass ranking | 47/90 | 52.22% | 48.93% | 206.51 | 12.00 | 11.00 | 17.21 | 2716.8 | 78 / 12 | 29 |
| V2-CTI | 48/90 | 53.33% | 48.81% | 302.78 | 23.36 | 22.36 | 12.96 | 5647.5 | 53 / 37 | 4 |
| BLASST-CTI | 48/90 | 53.33% | 45.05% | 288.80 | 22.48 | 21.48 | 12.85 | 5427.5 | 53 / 37 | 0 |
| Length V2-CTI | 54/90 | 60.00% | 45.08% | 293.19 | 23.23 | 22.23 | 12.62 | 5621.7 | 56 / 34 | 2 |
| C-gated V2-CTI | 48/90 | 53.33% | 49.52% | 286.14 | 22.46 | 21.46 | 12.74 | 5419.1 | 55 / 35 | 0 |
| Cumulative D512 | 53/90 | 58.89% | 49.82% | 285.72 | 22.67 | 21.67 | 12.61 | 5467.5 | 56 / 34 | 4 |
| Prefix K1920 + dense refresh | 47/90 | 52.22% | 36.51% | 300.68 | 23.28 | 22.28 | 12.92 | 5628.9 | 52 / 38 | 1 |

| New-arm consumer support | Eligible tiles | Kept tiles | Skipped tiles | Sparsity | Kept valid keys | Kept QK pairs |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 267793760 | 170018720 | 97775040 | 36.51% | 10746620480 | 1375567421440 |
| held | 192847840 | 95072800 | 97775040 | 50.70% | 5987774240 | 766435102720 |
| first_canvas | 1080160 | 1080160 | 0 | 0.00% | 64488160 | 8254484480 |
| held/first_canvas | 765120 | 765120 | 0 | 0.00% | 45674880 | 5846384640 |
| refresh | 74945920 | 74945920 | 0 | 0.00% | 4758846240 | 609132318720 |
| refresh/first_canvas | 315040 | 315040 | 0 | 0.00% | 18813280 | 2408099840 |
| subsequent_canvases | 266713600 | 168938560 | 97775040 | 36.66% | 10682132320 | 1367312936960 |
| held/subsequent_canvases | 192082720 | 94307680 | 97775040 | 50.90% | 5942099360 | 760588718080 |
| refresh/subsequent_canvases | 74630880 | 74630880 | 0 | 0.00% | 4740032960 | 606724218880 |
| selected_on_refresh | 74945920 | 36940640 | 38005280 | 50.71% | 2326508320 | 297793064960 |

| Support accounting | Mandatory kept tiles | Optional prefix kept tiles | Mandatory valid keys | Optional valid keys | Prefix keys inside mandatory boundary |
|---|---:|---:|---:|---:|---:|
| selected_on_refresh | 6044800 | 30895840 | 349174560 | 1977333760 | 38697760 |
| refresh | 6044800 | 68901120 | 349174560 | 4409671680 | 38697760 |
| held | 15539840 | 79532960 | 897664800 | 5090109440 | 99723040 |
| pooled | 21584640 | 148434080 | 1246839360 | 9499781120 | 138420800 |

Selected-on-refresh describes the saved budget mask; refresh consumer work is dense. Valid keys sum keys per head/Q128 unit; QK pairs also weight valid query rows. Mandatory boundary support is additional to the optional quota.

| Paired reference | Accuracy delta (pp) | Question-clustered 95% interval | Wins / losses |
|---|---:|---:|---:|
| FULL dense | +0.00 | [-8.89, +8.89] | 10 / 10 |
| All-kept | -3.33 | [-10.00, +1.11] | 2 / 5 |
| Mass ranking | +0.00 | [-11.11, +11.11] | 11 / 11 |
| V2-CTI | -1.11 | [-11.11, +7.78] | 10 / 11 |
| Length V2-CTI | -7.78 | [-14.44, -1.11] | 4 / 11 |

## humaneval

| Arm | Correct | Accuracy | GLOBAL sparsity | N/req | Started C/req | Committed C/req | N/C | T/req | Stop / cap | 48-cap canvases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL dense | 158/164 | 96.34% | 0.00% | 47.10 | 6.20 | 5.20 | 7.59 | 1198.3 | 164 / 0 | 0 |
| PIECEWISE dense | 158/164 | 96.34% | 0.00% | 47.10 | 6.20 | 5.20 | 7.59 | 1198.3 | 164 / 0 | 0 |
| All-kept | 157/164 | 95.73% | 0.00% | 48.08 | 6.18 | 5.18 | 7.78 | 1195.8 | 164 / 0 | 0 |
| Mass ranking | 149/164 | 90.85% | 39.53% | 39.67 | 2.54 | 1.54 | 15.64 | 281.8 | 164 / 0 | 43 |
| V2-CTI | 157/164 | 95.73% | 58.73% | 51.29 | 6.48 | 5.48 | 7.92 | 1267.9 | 163 / 1 | 0 |
| BLASST-CTI | 158/164 | 96.34% | 52.36% | 52.10 | 6.18 | 5.18 | 8.43 | 1193.0 | 164 / 0 | 0 |
| Length V2-CTI | 159/164 | 96.95% | 54.22% | 51.09 | 6.26 | 5.26 | 8.16 | 1214.7 | 164 / 0 | 1 |
| C-gated V2-CTI | 159/164 | 96.95% | 67.84% | 53.63 | 6.55 | 5.55 | 8.18 | 1297.9 | 162 / 2 | 0 |
| Cumulative D512 | 159/164 | 96.95% | 58.91% | 51.35 | 6.26 | 5.26 | 8.21 | 1205.0 | 163 / 1 | 0 |
| Prefix K128 + dense refresh | 158/164 | 96.34% | 49.80% | 56.16 | 6.33 | 5.33 | 8.87 | 1238.7 | 163 / 1 | 1 |

| New-arm consumer support | Eligible tiles | Kept tiles | Skipped tiles | Sparsity | Kept valid keys | Kept QK pairs |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 35410400 | 17776960 | 17633440 | 49.80% | 1087393280 | 139186339840 |
| held | 24840160 | 7206720 | 17633440 | 70.99% | 425833440 | 54506680320 |
| first_canvas | 2078560 | 1943040 | 135520 | 6.52% | 114943840 | 14712811520 |
| held/first_canvas | 1494080 | 1358560 | 135520 | 9.07% | 80191680 | 10264535040 |
| refresh | 10570240 | 10570240 | 0 | 0.00% | 661559840 | 84679659520 |
| refresh/first_canvas | 584480 | 584480 | 0 | 0.00% | 34752160 | 4448276480 |
| subsequent_canvases | 33331840 | 15833920 | 17497920 | 52.50% | 972449440 | 124473528320 |
| held/subsequent_canvases | 23346080 | 5848160 | 17497920 | 74.95% | 345641760 | 44242145280 |
| refresh/subsequent_canvases | 9985760 | 9985760 | 0 | 0.00% | 626807680 | 80231383040 |
| selected_on_refresh | 10570240 | 3051040 | 7519200 | 71.14% | 180331040 | 23082373120 |

| Support accounting | Mandatory kept tiles | Optional prefix kept tiles | Mandatory valid keys | Optional valid keys | Prefix keys inside mandatory boundary |
|---|---:|---:|---:|---:|---:|
| selected_on_refresh | 2186880 | 864160 | 125024800 | 55306240 | 12835360 |
| refresh | 2186880 | 8383360 | 125024800 | 536535040 | 12835360 |
| held | 5167040 | 2039680 | 295293920 | 130539520 | 30241760 |
| pooled | 7353920 | 10423040 | 420318720 | 667074560 | 43077120 |

Selected-on-refresh describes the saved budget mask; refresh consumer work is dense. Valid keys sum keys per head/Q128 unit; QK pairs also weight valid query rows. Mandatory boundary support is additional to the optional quota.

| Paired reference | Accuracy delta (pp) | Question-clustered 95% interval | Wins / losses |
|---|---:|---:|---:|
| FULL dense | +0.00 | [-3.05, +3.06] | 4 / 4 |
| All-kept | +0.61 | [-2.44, +3.66] | 4 / 3 |
| Mass ranking | +5.49 | [+1.22, +10.37] | 13 / 4 |
| V2-CTI | +0.61 | [-2.44, +3.66] | 4 / 3 |
| Length V2-CTI | -0.61 | [-3.66, +2.44] | 3 / 4 |

| HumanEval extraction | Extracted/parsed | Syntax failure | Missing entry | Substantive |
|---|---:|---:|---:|---:|
| FULL dense | 160 | 3 | 0 | 160 |
| PIECEWISE dense | 160 | 3 | 0 | 160 |
| All-kept | 159 | 4 | 0 | 159 |
| Mass ranking | 158 | 0 | 6 | 158 |
| V2-CTI | 160 | 2 | 0 | 160 |
| BLASST-CTI | 162 | 2 | 0 | 162 |
| Length V2-CTI | 161 | 3 | 0 | 161 |
| C-gated V2-CTI | 160 | 2 | 0 | 160 |
| Cumulative D512 | 160 | 4 | 0 | 160 |
| Prefix K128 + dense refresh | 160 | 3 | 0 | 160 |

## Timing and limits

C is actual started native canvases including lookahead; committed C is native commit forwards. N/C is pooled, never ceil(T/256). Stop means native stop/EOS finish reason. LOCAL, prefill and commit remain dense.

Tile sparsity excludes full discovery QK and dense layers. Discovery pairs/passes, physical GLOBAL/LOCAL/prefill/commit work, audit request spans and peak allocation are in summary.json and the CSV. Instrumented request and CUDA-event spans are not clean latency or GPU busy time.

Clean timing is a separate fixed-request check (AIME29 and HumanEval127 seed42, two warmups and three timed repeats), not cohort-average latency. Each timed trajectory must match saved output/N/C/T/work and capture/JIT counters must be zero. Clean timing receipts and reservation/health/release accounting are linked in the handoff.

Paired bootstrap: 10000 draws, seed738; AIME seeds cluster by question. Intervals are exploratory and unadjusted. Neither nonsignificance nor local masks establish noninferiority, superiority or speedup. Native FA4 and fresh all-kept are distinct numerical paths. The qualified eager compiler backend is required; historical default-Inductor drift remains unresolved. October results are separate and are not reproduced by this lifecycle.

| Current-reservation clean fixed-request latency | Arm | Median W (s) | N | Started C | T | Captures / JIT |
|---|---|---:|---:|---:|---:|---:|
| aime26 (29, seed42) | All-kept | 13.681552 | 508 | 33 | 8192 | 0 / 0 |
| aime26 (29, seed42) | FULL dense | 9.411743 | 460 | 33 | 8192 | 0 / 0 |
| aime26 (29, seed42) | Prefix K1920 + dense refresh | 14.119060 | 515 | 33 | 8192 | 0 / 0 |
| aime26 (29, seed42) | Mass ranking | 17.279516 | 641 | 33 | 8192 | 0 / 0 |
| humaneval (127, seed42) | All-kept | 1.436692 | 50 | 8 | 1591 | 0 / 0 |
| humaneval (127, seed42) | FULL dense | 1.012034 | 45 | 7 | 1385 | 0 / 0 |
| humaneval (127, seed42) | Prefix K128 + dense refresh | 1.723130 | 60 | 8 | 1659 | 0 / 0 |
| humaneval (127, seed42) | Mass ranking | 0.655099 | 23 | 2 | 219 | 0 / 0 |

These are newly measured under the follow-up reservation, not pooled with prior-owner timings. Different output lengths and denoising trajectories limit latency comparisons; W includes prefill/commit and scheduling. Isolated attention-module and denoising-only S are unavailable.
