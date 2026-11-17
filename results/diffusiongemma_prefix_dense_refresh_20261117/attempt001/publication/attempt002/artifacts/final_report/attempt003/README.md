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

## Complete trajectory totals and physical work

These additional tables join the original sanitized records; completed campaigns are unchanged. Native FULL/PIECEWISE have no sparse selector refresh/held lifecycle. Other historical arms consume their selected support on both refresh and held calls; their physical split is reconstructed exactly from saved phase allocations. First/subsequent-canvas work and valid-key support are newly recorded for the two follow-up arms and are not imputed for historical records.

### aime26

| Arm | Total N | Started C | Committed C | Total T | Stop rate | Output-cap rate | Per-seed correct |
|---|---:|---:|---:|---:|---:|---:|---|
| FULL dense | 25045 | 1967 | 1877 | 473211 | 61.11% | 38.89% | 42: 15, 43: 15, 44: 17 |
| PIECEWISE dense | 25045 | 1967 | 1877 | 473211 | 61.11% | 38.89% | 42: 15, 43: 15, 44: 17 |
| All-kept | 27168 | 2079 | 1989 | 502256 | 60.00% | 40.00% | 42: 16, 43: 17, 44: 17 |
| Mass ranking | 18586 | 1080 | 990 | 244514 | 86.67% | 13.33% | 42: 18, 43: 15, 44: 14 |
| V2-CTI | 27250 | 2102 | 2012 | 508272 | 58.89% | 41.11% | 42: 15, 43: 14, 44: 19 |
| BLASST-CTI | 25992 | 2023 | 1933 | 488473 | 58.89% | 41.11% | 42: 17, 43: 15, 44: 16 |
| Length V2-CTI | 26387 | 2091 | 2001 | 505954 | 62.22% | 37.78% | 42: 19, 43: 18, 44: 17 |
| C-gated V2-CTI | 25753 | 2021 | 1931 | 487722 | 61.11% | 38.89% | 42: 19, 43: 16, 44: 13 |
| Cumulative D512 | 25715 | 2040 | 1950 | 492077 | 62.22% | 37.78% | 42: 19, 43: 17, 44: 17 |
| Prefix K1920 + dense refresh | 27061 | 2095 | 2005 | 506600 | 57.78% | 42.22% | 42: 16, 43: 16, 44: 15 |

| Arm | Consumer phase | Eligible GLOBAL tiles | Kept | Skipped | Sparsity |
|---|---|---:|---:|---:|---:|
| FULL dense | pooled | 239529440 | 239529440 | 0 | 0.00% |
| PIECEWISE dense | pooled | 239529440 | 239529440 | 0 | 0.00% |
| All-kept | pooled | 267570080 | 267570080 | 0 | 0.00% |
| All-kept | refresh | 74826720 | 74826720 | 0 | 0.00% |
| All-kept | held | 192743360 | 192743360 | 0 | 0.00% |
| Mass ranking | pooled | 134721440 | 68806880 | 65914560 | 48.93% |
| Mass ranking | refresh | 37000960 | 18884320 | 18116640 | 48.96% |
| Mass ranking | held | 97720480 | 49922560 | 47797920 | 48.91% |
| V2-CTI | pooled | 271088160 | 138783553 | 132304607 | 48.81% |
| V2-CTI | refresh | 76087200 | 38807062 | 37280138 | 49.00% |
| V2-CTI | held | 195000960 | 99976491 | 95024469 | 48.73% |
| BLASST-CTI | pooled | 250909600 | 137872631 | 113036969 | 45.05% |
| BLASST-CTI | refresh | 70479200 | 38380312 | 32098888 | 45.54% |
| BLASST-CTI | held | 180430400 | 99492319 | 80938081 | 44.86% |
| Length V2-CTI | pooled | 256893760 | 141098114 | 115795646 | 45.08% |
| Length V2-CTI | refresh | 72239680 | 39520625 | 32719055 | 45.29% |
| Length V2-CTI | held | 184654080 | 101577489 | 83076591 | 44.99% |
| C-gated V2-CTI | pooled | 250570400 | 126492721 | 124077679 | 49.52% |
| C-gated V2-CTI | refresh | 70418240 | 34790288 | 35627952 | 50.59% |
| C-gated V2-CTI | held | 180152160 | 91702433 | 88449727 | 49.10% |
| Cumulative D512 | pooled | 245855680 | 123370765 | 122484915 | 49.82% |
| Cumulative D512 | refresh | 69111200 | 34644487 | 34466713 | 49.87% |
| Cumulative D512 | held | 176744480 | 88726278 | 88018202 | 49.80% |
| Prefix K1920 + dense refresh | pooled | 267793760 | 170018720 | 97775040 | 36.51% |
| Prefix K1920 + dense refresh | held | 192847840 | 95072800 | 97775040 | 50.70% |
| Prefix K1920 + dense refresh | refresh | 74945920 | 74945920 | 0 | 0.00% |

| Arm | Discovery QK pairs | Discovery passes | Instrumented cohort W (s) | CUDA request spans (s) | Peak allocation GiB | Full-panel graph captures |
|---|---:|---:|---:|---:|---:|---:|
| FULL dense | 0 | 0 | 519.374 | 519.373 | 55.885 | 0 |
| PIECEWISE dense | 0 | 0 | 654.423 | 654.421 | 55.885 | 0 |
| All-kept | 0 | 0 | 762.304 | 762.299 | 55.900 | 0 |
| Mass ranking | 299880099840 | 25355 | 506.420 | 506.415 | 55.897 | 0 |
| V2-CTI | 618367344640 | 38280 | 1034.303 | 1034.298 | 55.897 | 0 |
| BLASST-CTI | 572730531840 | 36475 | 727.507 | 727.502 | 55.896 | 0 |
| Length V2-CTI | 586998722560 | 37035 | 764.723 | 764.718 | 55.897 | 0 |
| C-gated V2-CTI | 572200038400 | 36190 | 741.235 | 741.230 | 55.905 | 0 |
| Cumulative D512 | 561474007040 | 36120 | 798.606 | 798.601 | 57.258 | 0 |
| Prefix K1920 + dense refresh | 609132318720 | 37900 | 756.818 | 756.813 | 55.898 | 0 |

Instrumented W includes audit, bookkeeping and the declared diagnostic captures. CUDA request spans include scheduling gaps and are not GPU busy seconds. Clean timing above is a separate limited-request measurement under the current MPS owner; prior-campaign timing numbers are not silently pooled. LOCAL, prefill and commit are dense; exact eligible/kept counts remain in the complete source table.

### humaneval

| Arm | Total N | Started C | Committed C | Total T | Stop rate | Output-cap rate | Per-seed correct |
|---|---:|---:|---:|---:|---:|---:|---|
| FULL dense | 7724 | 1017 | 853 | 196525 | 100.00% | 0.00% | 42: 158 |
| PIECEWISE dense | 7724 | 1017 | 853 | 196525 | 100.00% | 0.00% | 42: 158 |
| All-kept | 7885 | 1013 | 849 | 196119 | 100.00% | 0.00% | 42: 157 |
| Mass ranking | 6506 | 416 | 252 | 46216 | 100.00% | 0.00% | 42: 149 |
| V2-CTI | 8411 | 1062 | 898 | 207936 | 99.39% | 0.61% | 42: 157 |
| BLASST-CTI | 8545 | 1014 | 850 | 195647 | 100.00% | 0.00% | 42: 158 |
| Length V2-CTI | 8378 | 1027 | 863 | 199217 | 100.00% | 0.00% | 42: 159 |
| C-gated V2-CTI | 8796 | 1075 | 911 | 212855 | 98.78% | 1.22% | 42: 159 |
| Cumulative D512 | 8421 | 1026 | 862 | 197617 | 99.39% | 0.61% | 42: 159 |
| Prefix K128 + dense refresh | 9210 | 1038 | 874 | 203152 | 99.39% | 0.61% | 42: 158 |

| Arm | Consumer phase | Eligible GLOBAL tiles | Kept | Skipped | Sparsity |
|---|---|---:|---:|---:|---:|
| FULL dense | pooled | 24189600 | 24189600 | 0 | 0.00% |
| PIECEWISE dense | pooled | 24189600 | 24189600 | 0 | 0.00% |
| All-kept | pooled | 26929760 | 26929760 | 0 | 0.00% |
| All-kept | refresh | 8267520 | 8267520 | 0 | 0.00% |
| All-kept | held | 18662240 | 18662240 | 0 | 0.00% |
| Mass ranking | pooled | 10065760 | 6086880 | 3978880 | 39.53% |
| Mass ranking | refresh | 2936480 | 1747040 | 1189440 | 40.51% |
| Mass ranking | held | 7129280 | 4339840 | 2789440 | 39.13% |
| V2-CTI | pooled | 30743520 | 12688295 | 18055225 | 58.73% |
| V2-CTI | refresh | 9487040 | 3865813 | 5621227 | 59.25% |
| V2-CTI | held | 21256480 | 8822482 | 12433998 | 58.50% |
| BLASST-CTI | pooled | 28734720 | 13689182 | 15045538 | 52.36% |
| BLASST-CTI | refresh | 8840320 | 4119356 | 4720964 | 53.40% |
| BLASST-CTI | held | 19894400 | 9569826 | 10324574 | 51.90% |
| Length V2-CTI | pooled | 28596160 | 13091102 | 15505058 | 54.22% |
| Length V2-CTI | refresh | 8779360 | 3964722 | 4814638 | 54.84% |
| Length V2-CTI | held | 19816800 | 9126380 | 10690420 | 53.95% |
| C-gated V2-CTI | pooled | 35163840 | 11307450 | 23856390 | 67.84% |
| C-gated V2-CTI | refresh | 10665920 | 3386179 | 7279741 | 68.25% |
| C-gated V2-CTI | held | 24497920 | 7921271 | 16576649 | 67.67% |
| Cumulative D512 | pooled | 29529920 | 12134600 | 17395320 | 58.91% |
| Cumulative D512 | refresh | 9081440 | 3685732 | 5395708 | 59.41% |
| Cumulative D512 | held | 20448480 | 8448868 | 11999612 | 58.68% |
| Prefix K128 + dense refresh | pooled | 35410400 | 17776960 | 17633440 | 49.80% |
| Prefix K128 + dense refresh | held | 24840160 | 7206720 | 17633440 | 70.99% |
| Prefix K128 + dense refresh | refresh | 10570240 | 10570240 | 0 | 0.00% |

| Arm | Discovery QK pairs | Discovery passes | Instrumented cohort W (s) | CUDA request spans (s) | Peak allocation GiB | Full-panel graph captures |
|---|---:|---:|---:|---:|---:|---:|
| FULL dense | 0 | 0 | 170.058 | 170.056 | 55.885 | 0 |
| PIECEWISE dense | 0 | 0 | 215.365 | 215.363 | 55.885 | 0 |
| All-kept | 0 | 0 | 236.632 | 236.622 | 55.894 | 0 |
| Mass ranking | 22707384320 | 9105 | 179.398 | 179.388 | 55.886 | 0 |
| V2-CTI | 75901644800 | 12855 | 527.566 | 527.557 | 55.895 | 0 |
| BLASST-CTI | 70608322560 | 13010 | 246.327 | 246.319 | 55.892 | 0 |
| Length V2-CTI | 70130708480 | 12720 | 270.646 | 270.638 | 55.891 | 0 |
| C-gated V2-CTI | 85432401920 | 13320 | 281.499 | 281.491 | 55.900 | 0 |
| Cumulative D512 | 72607027200 | 12795 | 255.785 | 255.776 | 57.208 | 0 |
| Prefix K128 + dense refresh | 84679659520 | 13695 | 262.108 | 262.100 | 55.896 | 0 |

Instrumented W includes audit, bookkeeping and the declared diagnostic captures. CUDA request spans include scheduling gaps and are not GPU busy seconds. Clean timing above is a separate limited-request measurement under the current MPS owner; prior-campaign timing numbers are not silently pooled. LOCAL, prefill and commit are dense; exact eligible/kept counts remain in the complete source table.


## Qualification, provenance and remaining limitations

Ten focused CPU tests and48 independent CPU/CUDA/consumer cases passed before generation. Eighteen predetermined control replays across both tasks and all three control paths match historical output/counts exactly. New masks obey their optional quota plus mandatory overlap; invalid-statistics fallback is counted separately. Full refresh always has zero consumer sparsity. No thresholds, count-target tuning, or accuracy-directed choices were used.

Official canonical scoring and a fresh-process official rescore agree on all254 new requests. Sixteen new immutable shards are complete. Full source/model/input/scorer/runtime identities, joins, coverage, quotas, privacy and protected historical hashes are audited. Raw inputs, gold, token IDs and text remain private. Resource reservation and health/release receipts are linked in the worker handoff. This is a joint intervention and previously examined exploratory evaluation, with no claim to isolate either change, demonstrate general superiority/noninferiority, or infer speedup from sparsity.

The overall denoising tile denominator is eligible GLOBAL plus mapped native LOCAL Q128/KV64 tiles; only GLOBAL tiles are skipped. GLOBAL values are D512 and LOCAL values D256, so this tile fraction is not a FLOP fraction. Dense prefill/commit GLOBAL/LOCAL tile counts and mandatory/optional GLOBAL accounting for every arm are in dense_and_overall_scope.csv. No skipped work is claimed for LOCAL, prefill or commit.
