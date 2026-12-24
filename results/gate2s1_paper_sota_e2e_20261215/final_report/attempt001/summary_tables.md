# Gate 2S-1 summary tables

Gate 2S-1 (D-064) · protocol frozen 2026-12-15T07:13:32.046937+00:00 · code base commit ed16352b0 (dirty) · lease released 9.15 h

## LLaDA2.2 HumanEval 164 (previously examined short-context stress test)

| arm | setting | source | n | accuracy | effkv_per_call | effkv_per_canvas | effkv_accounting | N_over_C | T | native_v_row_skip | fa4_tile64_skip | sched_f_call_dense | sched_p_sparse_opt | eos | at_cap | S_over_N_ms_audit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | gate2s1 | 62 | 90.323 | 1.000 | 3.383 | control = 1.000 | 3.383 | 250.613 | 0.000 | 0.000 | — | — | 62 | 0 | 135.351 |
| em:1@50 | in_house | gate2s1 | 62 | 75.806 | 0.690 | 2.695 | exact discovery counters | 3.904 | 241.532 | 0.457 | 0.457 | — | — | 62 | 0 | 139.502 |
| em:2@50 | in_house | gate2s1 | 62 | 88.710 | 1.074 | 3.774 | exact discovery counters | 3.513 | 250.952 | 0.077 | 0.077 | — | — | 62 | 0 | 141.913 |
| geo:2:disc=fast@35 | in_house | gate2s1 | 62 | 85.484 | 0.796 | 2.575 | exact discovery counters | 3.235 | 244.452 | 0.281 | 0.281 | — | — | 62 | 0 | 143.945 |
| geo:2:disc=fast@50 | in_house | gate2s1 | 62 | 88.710 | 0.623 | 2.067 | exact discovery counters | 3.317 | 238.355 | 0.454 | 0.454 | — | — | 62 | 0 | 144.713 |
| native_dense | control | gate2s1 | 62 | 88.710 | 1.000 | 3.357 | control = 1.000 | 3.357 | 247.532 | 0.000 | 0.000 | — | — | 62 | 0 | 132.579 |
| sota:allkept_exact | control | gate2s1 | 62 | 88.710 | 1.000 | 3.429 | control = 1.000 | 3.429 | 250.742 | 0.000 | 0.000 | — | — | 62 | 0 | 155.843 |
| sota:blasst@paper_cal50 | paper_best | gate2s1 | 62 | 83.871 | 0.910 | 3.137 | exact native rows | 3.445 | 250.339 | 0.179 | 0.000 | 0.000 | 0.805 | 62 | 0 | 175.548 |
| sota:flashblock@tau2 | paper_best | gate2s1 | 62 | 85.484 | 0.827 | 2.952 | exact native rows | 3.570 | 246.823 | 0.173 | 0.159 | 0.820 | 0.000 | 62 | 0 | 188.770 |
| sota:flashblock_sparsed@paper_short | paper_best | gate2s1 | 62 | 80.645 | 0.671 | 2.358 | exact native rows | 3.514 | 251.065 | 0.329 | 0.174 | 0.285 | 0.499 | 62 | 0 | 183.195 |
| sota:mage@nom50_d2 | matched_budget | gate2s1 | 62 | 87.097 | 0.667 | 2.308 | exact native rows | 3.460 | 259.484 | 0.333 | 0.002 | 0.289 | 0.438 | 61 | 1 | 167.907 |
| sota:mage@paper_k512_d2 | paper_best | gate2s1 | 62 | 88.710 | 0.956 | 3.284 | exact native rows | 3.437 | 250.597 | 0.044 | 0.000 | 0.291 | 0.925 | 62 | 0 | 168.245 |
| sota:risa@nom50 | matched_budget | gate2s1 | 62 | 87.097 | 0.961 | 3.277 | exact native rows | 3.410 | 248.597 | 0.039 | 0.004 | 0.000 | 0.957 | 62 | 0 | 184.971 |
| sota:risa@paper_def | paper_best | gate2s1 | 62 | 88.710 | 0.975 | 3.341 | exact native rows | 3.426 | 250.710 | 0.025 | 0.003 | 0.834 | 0.914 | 62 | 0 | 168.113 |
| sota:sparse_d@paper_short | paper_best | gate2s1 | 62 | 87.097 | 0.680 | 2.255 | exact native rows | 3.316 | 244.984 | 0.320 | 0.169 | 0.302 | 0.501 | 62 | 0 | 174.617 |
| sota:step_dllm@paper_short | paper_best | gate2s1 | 62 | 83.871 | 0.751 | 2.600 | exact native rows | 3.460 | 246.339 | 0.249 | 0.136 | 0.372 | 0.571 | 62 | 0 | 175.589 |

## LLaDA2.2 LongBench-v2 stratified 100 (previously examined)

| arm | setting | source | n | accuracy | effkv_per_call | effkv_per_canvas | effkv_accounting | N_over_C | T | native_v_row_skip | fa4_tile64_skip | sched_f_call_dense | sched_p_sparse_opt | eos | at_cap | S_over_N_ms_audit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | prior gate (read-only) | 100 | 34.000 | 1.000 | 8.353 | control = 1.000 | 8.353 | 52.980 | 0.000 | 0.000 | — | — | 68 | 32 | 132.760 |
| em:1 | in_house | prior gate (read-only) | 100 | 37.000 | 0.199 | 1.316 | exact | 6.608 | 37.930 | 0.950 | 0.950 | — | — | 79 | 21 | 132.529 |
| em:2 | in_house | prior gate (read-only) | 100 | 36.000 | 0.246 | 1.630 | exact | 6.626 | 37.700 | 0.900 | 0.900 | — | — | 79 | 21 | 128.516 |
| geo:2:disc=fast@90 | in_house | prior gate (read-only) | 100 | 37.000 | 0.173 | 1.273 | exact | 7.355 | 40.470 | 0.900 | 0.900 | — | — | 76 | 24 | 128.197 |
| geo:2:disc=fast@95 | in_house | prior gate (read-only) | 100 | 35.000 | 0.126 | 0.736 | exact | 5.833 | 35.460 | 0.950 | 0.950 | — | — | 81 | 19 | 136.050 |
| native_dense | control | prior gate (read-only) | 100 | 34.000 | 1.000 | 8.450 | control = 1.000 | 8.450 | 52.280 | 0.000 | 0.000 | — | — | 68 | 32 | 115.218 |
| sota:allkept_exact | control | gate2s1 | 100 | 34.000 | 1.000 | 8.565 | control = 1.000 | 8.565 | 53.050 | 0.000 | 0.000 | — | — | 67 | 33 | 164.265 |
| sota:blasst@cal95 | matched_budget | gate2s1 | 100 | 35.000 | 0.544 | 3.977 | exact native rows | 7.308 | 39.720 | 0.912 | 0.000 | 0.000 | 0.088 | 77 | 23 | 205.370 |
| sota:blasst@paper_cal70 | paper_best | gate2s1 | 100 | 34.000 | 0.635 | 4.872 | exact native rows | 7.676 | 43.890 | 0.731 | 0.000 | 0.000 | 0.269 | 74 | 26 | 203.545 |
| sota:flashblock@tau2 | paper_best | gate2s1 | 100 | 32.000 | 0.422 | 4.752 | exact native rows | 11.269 | 54.230 | 0.578 | 0.578 | 0.442 | 0.000 | 66 | 34 | 198.787 |
| sota:flashblock_sparsed@nom95 | matched_budget | gate2s1 | 100 | 36.000 | 0.143 | 1.375 | exact native rows | 9.599 | 53.120 | 0.857 | 0.857 | 0.104 | 0.050 | 67 | 33 | 187.047 |
| sota:flashblock_sparsed@paper_r30 | paper_best | gate2s1 | 100 | 35.000 | 0.377 | 3.181 | exact native rows | 8.448 | 52.320 | 0.623 | 0.623 | 0.118 | 0.300 | 68 | 32 | 190.534 |
| sota:mage@nom95 | matched_budget | gate2s1 | 100 | 36.000 | 0.153 | 1.225 | exact native rows | 8.017 | 44.040 | 0.847 | 0.494 | 0.125 | 0.050 | 73 | 27 | 183.909 |
| sota:mage@paper_k1024_d2 | paper_best | gate2s1 | 100 | 35.000 | 0.208 | 1.671 | exact native rows | 8.044 | 46.970 | 0.792 | 0.658 | 0.124 | 0.011 | 73 | 27 | 180.983 |
| sota:mage@paper_k512_d2 | paper_best | gate2s1 | 100 | 36.000 | 0.197 | 1.682 | exact native rows | 8.547 | 46.250 | 0.803 | 0.729 | 0.117 | 0.005 | 73 | 27 | 181.075 |
| sota:risa@nom95 | matched_budget | gate2s1 | 100 | 33.000 | 0.159 | 1.226 | exact native rows | 7.716 | 44.870 | 0.841 | 0.785 | 0.000 | 0.159 | 72 | 28 | 192.647 |
| sota:risa@paper_def | paper_best | gate2s1 | 100 | 33.000 | 0.184 | 1.545 | exact native rows | 8.415 | 48.370 | 0.816 | 0.740 | 0.000 | 0.183 | 70 | 30 | 189.511 |
| sota:sparse_d@nom95 | matched_budget | gate2s1 | 100 | 34.000 | 0.163 | 1.217 | exact native rows | 7.487 | 43.620 | 0.837 | 0.837 | 0.134 | 0.050 | 75 | 25 | 187.371 |
| sota:sparse_d@paper_r30 | paper_best | gate2s1 | 100 | 35.000 | 0.375 | 3.143 | exact native rows | 8.384 | 49.710 | 0.625 | 0.625 | 0.119 | 0.300 | 71 | 29 | 184.367 |
| sota:step_dllm@nom95 | matched_budget | gate2s1 | 100 | 32.000 | 0.263 | 2.419 | exact native rows | 9.186 | 42.820 | 0.737 | 0.684 | 0.219 | 0.068 | 76 | 24 | 192.636 |
| sota:step_dllm@paper_d4 | paper_best | gate2s1 | 100 | 37.000 | 0.376 | 3.273 | exact native rows | 8.705 | 45.180 | 0.624 | 0.554 | 0.290 | 0.130 | 74 | 26 | 193.205 |

## LLaDA2.2 RULER 128K (unseen, n=65)

| arm | setting | source | n | accuracy | effkv_per_call | effkv_per_canvas | effkv_accounting | N_over_C | T | native_v_row_skip | fa4_tile64_skip | sched_f_call_dense | sched_p_sparse_opt | eos | at_cap | S_over_N_ms_audit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | prior gate (read-only) | 65 | 88.205 | 1.000 | 4.322 | control = 1.000 | 4.322 | 28.262 | 0.000 | 0.000 | — | — | 65 | 0 | 162.808 |
| em:1 | in_house | prior gate (read-only) | 65 | 86.103 | 0.216 | 0.937 | exact discovery counters | 4.339 | 28.231 | 0.950 | 0.950 | — | — | 65 | 0 | 147.084 |
| em:2 | in_house | prior gate (read-only) | 65 | 89.385 | 0.270 | 1.162 | exact discovery counters | 4.300 | 28.631 | 0.900 | 0.900 | — | — | 65 | 0 | 143.589 |
| geo:2:disc=fast@90 | in_house | prior gate (read-only) | 65 | 86.359 | 0.183 | 0.793 | exact discovery counters | 4.336 | 28.015 | 0.900 | 0.900 | — | — | 65 | 0 | 145.238 |
| geo:2:disc=fast@95 | in_house | prior gate (read-only) | 65 | 85.179 | 0.137 | 0.574 | exact discovery counters | 4.197 | 27.738 | 0.950 | 0.950 | — | — | 65 | 0 | 147.002 |
| native_dense | control | prior gate (read-only) | 65 | 86.667 | 1.000 | 4.385 | control = 1.000 | 4.385 | 27.862 | 0.000 | 0.000 | — | — | 65 | 0 | 134.032 |
| sota:allkept_exact | control | prior gate (read-only) | 65 | 86.718 | 1.000 | 4.347 | control = 1.000 | 4.347 | 28.185 | 0.000 | 0.000 | — | — | 65 | 0 | 188.744 |
| sota:blasst@cal90 | matched_budget | prior gate (read-only) | 65 | 85.077 | 0.555 | 2.443 | exact native rows | 4.398 | 28.123 | 0.889 | 0.000 | 0.000 | 0.111 | 65 | 0 | 229.437 |
| sota:blasst@cal95 | matched_budget | prior gate (read-only) | 65 | 85.077 | 0.543 | 2.374 | exact native rows | 4.371 | 27.785 | 0.914 | 0.000 | 0.000 | 0.086 | 65 | 0 | 229.534 |
| sota:blasst@paper_cal70 | paper_best | gate2s1 | 65 | 85.897 | 0.626 | 2.786 | exact native rows | 4.453 | 27.708 | 0.749 | 0.000 | 0.000 | 0.251 | 65 | 0 | 224.457 |
| sota:flashblock@tau2 | paper_best | gate2s1 | 65 | 83.333 | 0.648 | 3.214 | exact native rows | 4.959 | 29.354 | 0.352 | 0.352 | 0.650 | 0.000 | 64 | 1 | 239.704 |
| sota:flashblock_sparsed@nom90 | matched_budget | prior gate (read-only) | 65 | 81.692 | 0.299 | 1.351 | exact native rows | 4.517 | 28.431 | 0.701 | 0.701 | 0.221 | 0.100 | 64 | 1 | 230.107 |
| sota:flashblock_sparsed@nom95 | matched_budget | prior gate (read-only) | 65 | 83.333 | 0.255 | 1.184 | exact native rows | 4.650 | 28.892 | 0.745 | 0.745 | 0.215 | 0.050 | 64 | 1 | 228.976 |
| sota:flashblock_sparsed@paper_r30 | paper_best | gate2s1 | 65 | 84.462 | 0.461 | 2.010 | exact native rows | 4.364 | 28.215 | 0.539 | 0.539 | 0.229 | 0.300 | 65 | 0 | 227.319 |
| sota:mage@nom90 | matched_budget | prior gate (read-only) | 65 | 86.410 | 0.303 | 1.343 | exact native rows | 4.433 | 28.662 | 0.697 | 0.305 | 0.226 | 0.100 | 65 | 0 | 208.435 |
| sota:mage@nom95 | matched_budget | prior gate (read-only) | 65 | 87.333 | 0.263 | 1.172 | exact native rows | 4.454 | 28.277 | 0.737 | 0.408 | 0.225 | 0.050 | 65 | 0 | 208.691 |
| sota:mage@paper_k1024_d2 | paper_best | gate2s1 | 65 | 83.436 | 0.299 | 1.392 | exact native rows | 4.653 | 28.800 | 0.701 | 0.577 | 0.215 | 0.008 | 65 | 0 | 200.819 |
| sota:mage@paper_k512 | paper_best | prior gate (read-only) | 65 | 80.410 | 0.228 | 1.014 | exact native rows | 4.449 | 27.985 | 0.772 | 0.700 | 0.225 | 0.004 | 65 | 0 | 208.251 |
| sota:mage@paper_k512_d2 | paper_best | gate2s1 | 65 | 84.308 | 0.294 | 1.384 | exact native rows | 4.711 | 28.692 | 0.706 | 0.635 | 0.212 | 0.004 | 65 | 0 | 200.246 |
| sota:risa@nom90 | matched_budget | prior gate (read-only) | 65 | 85.436 | 0.298 | 1.361 | exact native rows | 4.563 | 28.477 | 0.702 | 0.617 | 0.000 | 0.298 | 65 | 0 | 219.342 |
| sota:risa@nom95 | matched_budget | prior gate (read-only) | 65 | 82.051 | 0.267 | 1.175 | exact native rows | 4.408 | 28.585 | 0.733 | 0.679 | 0.000 | 0.266 | 65 | 0 | 220.517 |
| sota:risa@paper_def | paper_best | prior gate (read-only) | 65 | 85.231 | 0.286 | 1.211 | exact native rows | 4.239 | 27.923 | 0.714 | 0.651 | 0.000 | 0.286 | 65 | 0 | 222.395 |
| sota:sparse_d@nom90 | matched_budget | prior gate (read-only) | 65 | 87.641 | 0.310 | 1.328 | exact native rows | 4.288 | 28.277 | 0.690 | 0.690 | 0.233 | 0.100 | 65 | 0 | 216.715 |
| sota:sparse_d@nom95 | matched_budget | prior gate (read-only) | 65 | 83.000 | 0.271 | 1.164 | exact native rows | 4.294 | 28.169 | 0.729 | 0.729 | 0.233 | 0.050 | 65 | 0 | 217.199 |
| sota:sparse_d@paper_r30 | paper_best | gate2s1 | 65 | 86.256 | 0.459 | 2.021 | exact native rows | 4.398 | 28.262 | 0.541 | 0.540 | 0.227 | 0.300 | 65 | 0 | 211.156 |
| sota:step_dllm@nom90 | matched_budget | prior gate (read-only) | 65 | 78.154 | 0.365 | 1.853 | exact native rows | 5.078 | 27.000 | 0.635 | 0.562 | 0.269 | 0.131 | 65 | 0 | 213.157 |
| sota:step_dllm@nom95 | matched_budget | prior gate (read-only) | 65 | 76.256 | 0.310 | 1.641 | exact native rows | 5.299 | 27.800 | 0.690 | 0.638 | 0.258 | 0.069 | 65 | 0 | 211.423 |
| sota:step_dllm@paper_d4 | paper_best | gate2s1 | 65 | 82.308 | 0.415 | 2.036 | exact native rows | 4.907 | 27.908 | 0.585 | 0.518 | 0.326 | 0.131 | 65 | 0 | 210.450 |

## LLaDA2.2 RULER 32K (unseen, n=130)

| arm | setting | source | n | accuracy | effkv_per_call | effkv_per_canvas | effkv_accounting | N_over_C | T | native_v_row_skip | fa4_tile64_skip | sched_f_call_dense | sched_p_sparse_opt | eos | at_cap | S_over_N_ms_audit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | prior gate (read-only) | 130 | 88.103 | 1.000 | 4.046 | control = 1.000 | 4.046 | 28.885 | 0.000 | 0.000 | — | — | 130 | 0 | 132.614 |
| em:1 | in_house | prior gate (read-only) | 130 | 88.103 | 0.220 | 0.892 | exact discovery counters | 4.051 | 28.777 | 0.949 | 0.949 | — | — | 130 | 0 | 139.228 |
| em:2 | in_house | prior gate (read-only) | 130 | 90.205 | 0.274 | 1.054 | exact discovery counters | 3.844 | 29.015 | 0.900 | 0.900 | — | — | 130 | 0 | 139.305 |
| geo:2:disc=fast@90 | in_house | prior gate (read-only) | 130 | 90.051 | 0.185 | 0.750 | exact discovery counters | 4.050 | 29.054 | 0.899 | 0.899 | — | — | 130 | 0 | 138.904 |
| geo:2:disc=fast@95 | in_house | prior gate (read-only) | 130 | 89.859 | 0.138 | 0.540 | exact discovery counters | 3.920 | 28.715 | 0.949 | 0.949 | — | — | 130 | 0 | 139.810 |
| native_dense | control | prior gate (read-only) | 130 | 89.154 | 1.000 | 4.174 | control = 1.000 | 4.174 | 29.038 | 0.000 | 0.000 | — | — | 130 | 0 | 126.747 |
| sota:allkept_exact | control | prior gate (read-only) | 130 | 88.923 | 1.000 | 4.087 | control = 1.000 | 4.087 | 28.954 | 0.000 | 0.000 | — | — | 130 | 0 | 152.052 |
| sota:blasst@cal90 | matched_budget | prior gate (read-only) | 130 | 85.974 | 0.557 | 2.393 | exact native rows | 4.300 | 28.915 | 0.887 | 0.000 | 0.000 | 0.112 | 130 | 0 | 170.726 |
| sota:blasst@cal95 | matched_budget | prior gate (read-only) | 130 | 88.846 | 0.543 | 2.276 | exact native rows | 4.194 | 28.869 | 0.915 | 0.000 | 0.000 | 0.084 | 130 | 0 | 171.596 |
| sota:blasst@paper_cal70 | paper_best | gate2s1 | 130 | 87.795 | 0.630 | 2.534 | exact native rows | 4.025 | 28.831 | 0.741 | 0.000 | 0.000 | 0.258 | 130 | 0 | 168.464 |
| sota:flashblock@tau2 | paper_best | gate2s1 | 130 | 88.359 | 0.733 | 3.209 | exact native rows | 4.380 | 29.408 | 0.267 | 0.267 | 0.732 | 0.000 | 130 | 0 | 178.423 |
| sota:flashblock_sparsed@nom90 | matched_budget | prior gate (read-only) | 130 | 87.718 | 0.319 | 1.316 | exact native rows | 4.119 | 29.469 | 0.681 | 0.680 | 0.243 | 0.100 | 129 | 1 | 177.017 |
| sota:flashblock_sparsed@nom95 | matched_budget | prior gate (read-only) | 130 | 85.128 | 0.260 | 1.179 | exact native rows | 4.533 | 29.954 | 0.740 | 0.740 | 0.221 | 0.050 | 127 | 3 | 174.526 |
| sota:flashblock_sparsed@paper_r30 | paper_best | gate2s1 | 130 | 87.487 | 0.466 | 1.981 | exact native rows | 4.252 | 29.154 | 0.534 | 0.534 | 0.235 | 0.301 | 129 | 1 | 171.638 |
| sota:mage@nom90 | matched_budget | prior gate (read-only) | 130 | 87.949 | 0.314 | 1.321 | exact native rows | 4.204 | 29.154 | 0.686 | 0.225 | 0.238 | 0.099 | 130 | 0 | 165.309 |
| sota:mage@nom95 | matched_budget | prior gate (read-only) | 130 | 86.449 | 0.271 | 1.167 | exact native rows | 4.310 | 29.277 | 0.729 | 0.347 | 0.232 | 0.049 | 130 | 0 | 164.872 |
| sota:mage@paper_k1024_d2 | paper_best | gate2s1 | 130 | 86.128 | 0.339 | 1.412 | exact native rows | 4.165 | 29.377 | 0.661 | 0.364 | 0.240 | 0.032 | 128 | 2 | 161.037 |
| sota:mage@paper_k512 | paper_best | prior gate (read-only) | 130 | 85.590 | 0.244 | 1.058 | exact native rows | 4.340 | 29.169 | 0.756 | 0.545 | 0.230 | 0.016 | 130 | 0 | 164.252 |
| sota:mage@paper_k512_d2 | paper_best | gate2s1 | 130 | 85.385 | 0.323 | 1.378 | exact native rows | 4.264 | 29.146 | 0.677 | 0.479 | 0.234 | 0.016 | 130 | 0 | 159.788 |
| sota:risa@nom90 | matched_budget | prior gate (read-only) | 130 | 88.667 | 0.334 | 1.316 | exact native rows | 3.946 | 29.254 | 0.666 | 0.573 | 0.000 | 0.333 | 130 | 0 | 181.605 |
| sota:risa@nom95 | matched_budget | prior gate (read-only) | 130 | 86.128 | 0.288 | 1.177 | exact native rows | 4.083 | 29.131 | 0.712 | 0.655 | 0.000 | 0.288 | 130 | 0 | 179.933 |
| sota:risa@paper_def | paper_best | prior gate (read-only) | 130 | 88.282 | 0.445 | 1.824 | exact native rows | 4.095 | 29.177 | 0.555 | 0.396 | 0.000 | 0.445 | 130 | 0 | 180.043 |
| sota:sparse_d@nom90 | matched_budget | prior gate (read-only) | 130 | 90.359 | 0.325 | 1.306 | exact native rows | 4.025 | 29.246 | 0.675 | 0.675 | 0.248 | 0.100 | 130 | 0 | 167.761 |
| sota:sparse_d@nom95 | matched_budget | prior gate (read-only) | 130 | 86.462 | 0.276 | 1.163 | exact native rows | 4.221 | 29.000 | 0.724 | 0.724 | 0.237 | 0.050 | 130 | 0 | 166.149 |
| sota:sparse_d@paper_r30 | paper_best | gate2s1 | 130 | 89.205 | 0.479 | 1.886 | exact native rows | 3.933 | 28.977 | 0.521 | 0.520 | 0.254 | 0.301 | 130 | 0 | 164.553 |
| sota:step_dllm@nom90 | matched_budget | prior gate (read-only) | 130 | 84.744 | 0.373 | 1.589 | exact native rows | 4.258 | 28.385 | 0.627 | 0.547 | 0.280 | 0.129 | 130 | 0 | 171.255 |
| sota:step_dllm@nom95 | matched_budget | prior gate (read-only) | 130 | 83.436 | 0.325 | 1.443 | exact native rows | 4.435 | 28.585 | 0.675 | 0.621 | 0.276 | 0.067 | 130 | 0 | 170.501 |
| sota:step_dllm@paper_d4 | paper_best | gate2s1 | 130 | 85.128 | 0.425 | 1.781 | exact native rows | 4.195 | 28.362 | 0.575 | 0.502 | 0.338 | 0.129 | 130 | 0 | 168.326 |

## SDAR-8B HumanEval 164 (previously examined short-context stress test)

| arm | setting | source | n | accuracy | effkv_per_call | effkv_per_canvas | effkv_accounting | N_over_C | T | native_v_row_skip | fa4_tile64_skip | sched_f_call_dense | sched_p_sparse_opt | eos | at_cap | S_over_N_ms_audit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | gate2s1 | 45 | 75.556 | 1.000 | 7.750 | control = 1.000 | 7.750 | 102.044 | 0.000 | 0.000 | — | — | 45 | 0 | 97.127 |
| em:1@50 | in_house | gate2s1 | 45 | 66.667 | 0.680 | 6.595 | exact discovery counters | 9.693 | 130.133 | 0.429 | 0.429 | — | — | 45 | 0 | 99.355 |
| em:2@50 | in_house | gate2s1 | 45 | 73.333 | 1.013 | 7.787 | exact discovery counters | 7.689 | 99.356 | 0.097 | 0.097 | — | — | 45 | 0 | 102.337 |
| geo:2:disc=fast@35 | in_house | gate2s1 | 45 | 77.778 | 0.788 | 6.302 | exact discovery counters | 7.996 | 144.222 | 0.271 | 0.271 | — | — | 44 | 1 | 103.498 |
| geo:2:disc=fast@50 | in_house | gate2s1 | 45 | 68.889 | 0.626 | 6.122 | exact discovery counters | 9.772 | 133.444 | 0.429 | 0.429 | — | — | 45 | 0 | 101.120 |
| native_dense | control | gate2s1 | 45 | 75.556 | 1.000 | 7.794 | control = 1.000 | 7.794 | 105.089 | 0.000 | 0.000 | — | — | 45 | 0 | 84.889 |
| sota:allkept_exact | control | gate2s1 | 45 | 80.000 | 1.000 | 7.732 | control = 1.000 | 7.732 | 105.956 | 0.000 | 0.000 | — | — | 45 | 0 | 184.719 |
| sota:blasst@paper_cal50 | paper_best | gate2s1 | 45 | 80.000 | 0.879 | 7.085 | exact native rows | 8.058 | 105.111 | 0.241 | 0.000 | 0.000 | 0.742 | 45 | 0 | 249.027 |
| sota:flashblock@tau2 | paper_best | gate2s1 | 45 | 37.778 | 0.541 | 5.304 | exact native rows | 9.813 | 166.422 | 0.459 | 0.403 | 0.337 | 0.000 | 41 | 4 | 254.809 |
| sota:flashblock_sparsed@paper_short | paper_best | gate2s1 | 45 | 82.222 | 0.674 | 5.475 | exact native rows | 8.119 | 94.467 | 0.326 | 0.119 | 0.123 | 0.564 | 45 | 0 | 245.216 |
| sota:mage@nom50_d2 | matched_budget | gate2s1 | 45 | 86.667 | 0.580 | 4.874 | exact native rows | 8.397 | 96.356 | 0.420 | 0.001 | 0.119 | 0.412 | 45 | 0 | 215.574 |
| sota:mage@paper_k512_d2 | paper_best | gate2s1 | 45 | 80.000 | 1.000 | 7.732 | exact native rows | 7.732 | 105.956 | 0.000 | 0.000 | 0.129 | 1.000 | 45 | 0 | 216.470 |
| sota:risa@nom50 | matched_budget | gate2s1 | 45 | 80.000 | 1.000 | 7.732 | exact native rows | 7.732 | 105.956 | 0.000 | 0.000 | 0.000 | 1.000 | 45 | 0 | 239.811 |
| sota:risa@paper_def | paper_best | gate2s1 | 45 | 80.000 | 1.000 | 7.732 | exact native rows | 7.732 | 105.956 | 0.000 | 0.000 | 1.000 | 1.000 | 45 | 0 | 189.331 |
| sota:sparse_d@paper_short | paper_best | gate2s1 | 45 | 80.000 | 0.676 | 5.321 | exact native rows | 7.866 | 98.356 | 0.324 | 0.116 | 0.127 | 0.565 | 45 | 0 | 231.051 |
| sota:step_dllm@paper_short | paper_best | gate2s1 | 45 | 86.667 | 0.748 | 5.524 | exact native rows | 7.385 | 110.889 | 0.252 | 0.090 | 0.300 | 0.584 | 45 | 0 | 234.801 |

## SDAR-8B LongBench-v2 <= 32K (unseen, n=116)

| arm | setting | source | n | accuracy | effkv_per_call | effkv_per_canvas | effkv_accounting | N_over_C | T | native_v_row_skip | fa4_tile64_skip | sched_f_call_dense | sched_p_sparse_opt | eos | at_cap | S_over_N_ms_audit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | prior gate (read-only) | 116 | 44.828 | 1.000 | 3.822 | control = 1.000 | 3.822 | 11.060 | 0.000 | 0.000 | — | — | 116 | 0 | 114.407 |
| em:1 | in_house | prior gate (read-only) | 116 | 43.103 | 0.229 | 0.876 | exact | 3.819 | 10.371 | 0.949 | 0.949 | — | — | 116 | 0 | 123.179 |
| em:2 | in_house | prior gate (read-only) | 116 | 43.966 | 0.282 | 1.080 | exact | 3.834 | 10.793 | 0.900 | 0.900 | — | — | 116 | 0 | 120.087 |
| geo:2:disc=fast@90 | in_house | prior gate (read-only) | 116 | 44.828 | 0.193 | 0.714 | exact | 3.701 | 10.957 | 0.899 | 0.899 | — | — | 116 | 0 | 126.298 |
| geo:2:disc=fast@95 | in_house | prior gate (read-only) | 116 | 43.966 | 0.143 | 0.529 | exact | 3.694 | 10.638 | 0.949 | 0.949 | — | — | 116 | 0 | 132.569 |
| native_dense | control | prior gate (read-only) | 116 | 43.966 | 1.000 | 3.822 | control = 1.000 | 3.822 | 11.069 | 0.000 | 0.000 | — | — | 116 | 0 | 99.062 |
| sota:allkept_exact | control | prior gate (read-only) | 116 | 42.241 | 1.000 | 3.791 | control = 1.000 | 3.791 | 11.216 | 0.000 | 0.000 | — | — | 116 | 0 | 206.569 |
| sota:blasst@cal95 | matched_budget | prior gate (read-only) | 116 | 41.379 | 0.528 | 2.214 | exact (BLASST skips V at KV64-tile granularity; K fully read) | 4.195 | 9.922 | 0.945 | 0.000 | 0.000 | 1.000 | 115 | 1 | 277.306 |
| sota:blasst@paper_cal70 | paper_best | gate2s1 | 116 | 43.966 | 0.620 | 2.310 | exact native rows | 3.724 | 10.328 | 0.760 | 0.000 | 0.000 | 0.239 | 116 | 0 | 265.634 |
| sota:flashblock@tau2 | paper_best | gate2s1 | 116 | 43.103 | 0.520 | 2.897 | exact native rows | 5.574 | 10.922 | 0.480 | 0.480 | 0.529 | 0.000 | 115 | 1 | 288.761 |
| sota:flashblock_sparsed@nom95 | matched_budget | prior gate (read-only) | 116 | 44.828 | 0.302 | 1.139 | near-exact (128-row blocks = 2 KV64 tiles) | 3.773 | 9.819 | 0.698 | 0.698 | 0.265 | 0.047 | 116 | 0 | 292.014 |
| sota:flashblock_sparsed@paper_r30 | paper_best | gate2s1 | 116 | 43.966 | 0.488 | 1.826 | exact native rows | 3.742 | 10.440 | 0.512 | 0.512 | 0.267 | 0.301 | 116 | 0 | 280.424 |
| sota:mage@nom95 | matched_budget | gate2s1 | 116 | 45.690 | 0.208 | 1.144 | exact native rows | 5.500 | 11.948 | 0.792 | 0.488 | 0.182 | 0.048 | 114 | 2 | 232.290 |
| sota:mage@paper_k1024_d2 | paper_best | gate2s1 | 116 | 45.690 | 0.312 | 1.296 | exact native rows | 4.152 | 10.974 | 0.688 | 0.419 | 0.241 | 0.045 | 116 | 0 | 235.765 |
| sota:mage@paper_k512_d2 | paper_best | gate2s1 | 116 | 43.966 | 0.251 | 1.234 | exact native rows | 4.925 | 11.690 | 0.749 | 0.569 | 0.203 | 0.021 | 115 | 1 | 232.413 |
| sota:risa@nom95 | matched_budget | gate2s1 | 116 | 43.966 | 0.314 | 1.155 | exact native rows | 3.673 | 9.897 | 0.686 | 0.634 | 0.000 | 0.313 | 116 | 0 | 291.648 |
| sota:risa@paper_def | paper_best | gate2s1 | 116 | 43.966 | 0.545 | 2.068 | exact native rows | 3.792 | 10.190 | 0.455 | 0.312 | 0.000 | 0.545 | 116 | 0 | 290.028 |
| sota:sparse_d@nom95 | matched_budget | prior gate (read-only) | 116 | 44.828 | 0.310 | 1.133 | near-exact (128-row blocks = 2 KV64 tiles) | 3.654 | 9.810 | 0.690 | 0.690 | 0.274 | 0.047 | 116 | 0 | 260.398 |
| sota:sparse_d@paper_r30 | paper_best | gate2s1 | 116 | 43.103 | 0.482 | 1.849 | exact native rows | 3.834 | 10.905 | 0.518 | 0.517 | 0.261 | 0.301 | 116 | 0 | 244.316 |
| sota:step_dllm@nom95 | matched_budget | gate2s1 | 116 | 40.517 | 0.309 | 1.433 | exact native rows | 4.644 | 11.793 | 0.691 | 0.645 | 0.260 | 0.068 | 115 | 1 | 243.419 |
| sota:step_dllm@paper_d4 | paper_best | gate2s1 | 116 | 42.241 | 0.414 | 2.020 | exact native rows | 4.882 | 11.741 | 0.586 | 0.526 | 0.330 | 0.130 | 114 | 2 | 244.774 |

## SDAR-8B RULER 32K (unseen, n=130)

| arm | setting | source | n | accuracy | effkv_per_call | effkv_per_canvas | effkv_accounting | N_over_C | T | native_v_row_skip | fa4_tile64_skip | sched_f_call_dense | sched_p_sparse_opt | eos | at_cap | S_over_N_ms_audit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| allkept_fa4 | control | prior gate (read-only) | 130 | 67.026 | 1.000 | 9.825 | control = 1.000 | 9.825 | 26.692 | 0.000 | 0.000 | — | — | 128 | 2 | 95.108 |
| em:1 | in_house | prior gate (read-only) | 130 | 64.692 | 0.195 | 1.904 | exact discovery counters | 9.772 | 26.408 | 0.949 | 0.949 | — | — | 127 | 3 | 99.706 |
| em:2 | in_house | prior gate (read-only) | 130 | 65.756 | 0.245 | 2.399 | exact discovery counters | 9.805 | 26.223 | 0.900 | 0.900 | — | — | 128 | 2 | 100.225 |
| geo:2:disc=fast@90 | in_house | prior gate (read-only) | 130 | 65.385 | 0.173 | 1.697 | exact discovery counters | 9.799 | 30.600 | 0.899 | 0.899 | — | — | 122 | 8 | 102.730 |
| geo:2:disc=fast@95 | in_house | prior gate (read-only) | 130 | 64.667 | 0.123 | 1.252 | exact discovery counters | 10.207 | 28.823 | 0.949 | 0.949 | — | — | 124 | 6 | 102.611 |
| native_dense | control | prior gate (read-only) | 130 | 67.218 | 1.000 | 10.009 | control = 1.000 | 10.009 | 26.423 | 0.000 | 0.000 | — | — | 129 | 1 | 81.268 |
| sota:allkept_exact | control | prior gate (read-only) | 130 | 66.179 | 1.000 | 10.108 | control = 1.000 | 10.108 | 27.408 | 0.000 | 0.000 | — | — | 128 | 2 | 187.631 |
| sota:blasst@cal90 | matched_budget | prior gate (read-only) | 130 | 64.167 | 0.550 | 5.640 | exact native rows | 10.251 | 27.685 | 0.900 | 0.000 | 0.000 | 0.100 | 126 | 4 | 258.992 |
| sota:blasst@cal95 | matched_budget | prior gate (read-only) | 130 | 64.154 | 0.534 | 5.516 | exact native rows | 10.322 | 28.462 | 0.931 | 0.000 | 0.000 | 0.068 | 124 | 6 | 258.752 |
| sota:blasst@paper_cal70 | paper_best | gate2s1 | 130 | 68.231 | 0.642 | 6.268 | exact native rows | 9.769 | 26.462 | 0.717 | 0.000 | 0.000 | 0.283 | 127 | 3 | 254.313 |
| sota:flashblock@tau2 | paper_best | gate2s1 | 130 | 33.013 | 0.231 | 3.144 | exact native rows | 13.581 | 38.754 | 0.769 | 0.768 | 0.230 | 0.000 | 108 | 22 | 251.839 |
| sota:flashblock_sparsed@nom90 | matched_budget | prior gate (read-only) | 130 | 54.474 | 0.187 | 1.950 | exact native rows | 10.419 | 30.746 | 0.813 | 0.812 | 0.096 | 0.100 | 122 | 8 | 248.994 |
| sota:flashblock_sparsed@nom95 | matched_budget | prior gate (read-only) | 130 | 50.910 | 0.142 | 1.480 | exact native rows | 10.406 | 32.023 | 0.858 | 0.857 | 0.096 | 0.050 | 120 | 10 | 248.589 |
| sota:flashblock_sparsed@paper_r30 | paper_best | gate2s1 | 130 | 60.654 | 0.366 | 3.944 | exact native rows | 10.781 | 29.385 | 0.634 | 0.634 | 0.093 | 0.300 | 126 | 4 | 243.336 |
| sota:mage@nom90 | matched_budget | prior gate (read-only) | 130 | 49.782 | 0.184 | 1.970 | exact native rows | 10.702 | 32.015 | 0.816 | 0.358 | 0.093 | 0.099 | 121 | 9 | 227.721 |
| sota:mage@nom95 | matched_budget | prior gate (read-only) | 130 | 46.282 | 0.138 | 1.492 | exact native rows | 10.810 | 32.262 | 0.862 | 0.497 | 0.093 | 0.049 | 120 | 10 | 226.843 |
| sota:mage@paper_k1024_d2 | paper_best | gate2s1 | 130 | 45.333 | 0.172 | 1.855 | exact native rows | 10.794 | 32.269 | 0.828 | 0.537 | 0.093 | 0.033 | 119 | 11 | 221.653 |
| sota:mage@paper_k512 | paper_best | prior gate (read-only) | 130 | 39.628 | 0.104 | 1.177 | exact native rows | 11.282 | 31.831 | 0.896 | 0.692 | 0.089 | 0.016 | 119 | 11 | 226.639 |
| sota:mage@paper_k512_d2 | paper_best | gate2s1 | 130 | 41.744 | 0.155 | 1.728 | exact native rows | 11.135 | 33.254 | 0.845 | 0.648 | 0.090 | 0.016 | 117 | 13 | 221.217 |
| sota:risa@nom90 | matched_budget | prior gate (read-only) | 130 | 48.397 | 0.190 | 2.045 | exact native rows | 10.791 | 30.685 | 0.810 | 0.712 | 0.000 | 0.189 | 121 | 9 | 253.953 |
| sota:risa@nom95 | matched_budget | prior gate (read-only) | 130 | 41.154 | 0.146 | 1.543 | exact native rows | 10.560 | 31.323 | 0.854 | 0.791 | 0.000 | 0.145 | 120 | 10 | 254.433 |
| sota:risa@paper_def | paper_best | prior gate (read-only) | 130 | 57.833 | 0.337 | 3.571 | exact native rows | 10.604 | 30.977 | 0.663 | 0.510 | 0.000 | 0.336 | 123 | 7 | 253.959 |
| sota:sparse_d@nom90 | matched_budget | prior gate (read-only) | 130 | 57.179 | 0.189 | 1.927 | exact native rows | 10.192 | 30.777 | 0.811 | 0.810 | 0.098 | 0.100 | 121 | 9 | 230.723 |
| sota:sparse_d@nom95 | matched_budget | prior gate (read-only) | 130 | 53.192 | 0.145 | 1.464 | exact native rows | 10.087 | 29.454 | 0.855 | 0.854 | 0.099 | 0.050 | 121 | 9 | 233.028 |
| sota:sparse_d@paper_r30 | paper_best | gate2s1 | 130 | 61.218 | 0.368 | 3.844 | exact native rows | 10.450 | 28.054 | 0.632 | 0.632 | 0.096 | 0.300 | 127 | 3 | 225.762 |
| sota:step_dllm@nom90 | matched_budget | prior gate (read-only) | 130 | 56.487 | 0.309 | 3.531 | exact native rows | 11.420 | 30.292 | 0.691 | 0.622 | 0.204 | 0.131 | 122 | 8 | 239.149 |
| sota:step_dllm@nom95 | matched_budget | prior gate (read-only) | 130 | 52.103 | 0.260 | 3.029 | exact native rows | 11.643 | 30.723 | 0.740 | 0.691 | 0.205 | 0.069 | 121 | 9 | 239.653 |
| sota:step_dllm@paper_d4 | paper_best | gate2s1 | 130 | 57.462 | 0.378 | 4.337 | exact native rows | 11.461 | 29.846 | 0.622 | 0.559 | 0.284 | 0.131 | 122 | 8 | 236.059 |

## Same-FA4-backend E2E rows

| model | cell | arm | step_amortized_ms | canvas_ms | N/C | EffKV/canvas | ratio vs geo@95 | dense fallback |
|---|---|---|---|---|---|---|---|---|
| sdar | 1x32768 | native_dense | 10.565 | 105.74 | 10.01 | 10.009 | 1.07 | — |
| sdar | 1x32768 | allkept_fa4 | 12.454 | 122.35 | 9.82 | 9.825 | 1.23 | — |
| sdar | 1x32768 | em:1 | 9.594 | 93.75 | 9.77 | 1.904 | 0.95 | — |
| sdar | 1x32768 | em:2 | 9.837 | 96.45 | 9.81 | 2.399 | 0.97 | — |
| sdar | 1x32768 | geo:2:disc=fast@90 | 10.196 | 99.91 | 9.80 | 1.697 | 1.01 | — |
| sdar | 1x32768 | geo:2:disc=fast@95 | 9.718 | 99.19 | 10.21 | 1.252 | 1.00 | — |
| sdar | 1x32768 | sota:sparse_d@nom95 | 9.093 | 91.73 | 10.09 | 1.464 | 0.92 | no |
| sdar | 1x32768 | sota:flashblock_sparsed@nom95 | 9.089 | 94.58 | 10.41 | 1.480 | 0.95 | no |
| sdar | 1x32768 | sota:mage@nom95 | 9.083 | 98.18 | 10.81 | 1.492 | 0.99 | no |
| sdar | 1x32768 | sota:step_dllm@nom95 | 9.341 | 108.75 | 11.64 | 3.029 | 1.10 | no |
| sdar | 1x32768 | sota:risa@nom95 | 9.398 | 99.25 | 10.56 | 1.543 | 1.00 | no |
| sdar | 1x32768 | sota:blasst@cal95 | 10.565 | 109.05 | 10.32 | 5.516 | 1.10 | yes |
| sdar | 1x32768 | sota:mage@paper_k512 | 8.822 | 99.53 | 11.28 | 1.177 | 1.00 | no |
| sdar | 1x32768 | sota:risa@paper_def | 10.040 | 106.47 | 10.60 | 3.571 | 1.07 | no |
| sdar | 1x32768 | sota:sparse_d@nom90 | 9.314 | 94.93 | 10.19 | 1.927 | 0.96 | no |
| sdar | 1x32768 | sota:flashblock_sparsed@nom90 | 9.311 | 97.01 | 10.42 | 1.950 | 0.98 | no |
| sdar | 1x32768 | sota:mage@nom90 | 9.308 | 99.61 | 10.70 | 1.970 | 1.00 | no |
| sdar | 1x32768 | sota:step_dllm@nom90 | 9.563 | 109.21 | 11.42 | 3.531 | 1.10 | no |
| sdar | 1x32768 | sota:risa@nom90 | 9.534 | 102.88 | 10.79 | 2.045 | 1.04 | no |
| sdar | 1x32768 | sota:blasst@cal90 | 10.565 | 108.30 | 10.25 | 5.640 | 1.09 | yes |
| sdar | 1x32768 | sota:mage@paper_k1024_d2 | 9.066 | 97.86 | 10.79 | 1.855 | 0.99 | no |
| sdar | 1x32768 | sota:mage@paper_k512_d2 | 8.932 | 99.46 | 11.13 | 1.728 | 1.00 | no |
| sdar | 1x32768 | sota:sparse_d@paper_r30 | 9.996 | 104.46 | 10.45 | 3.844 | 1.05 | no |
| sdar | 1x32768 | sota:flashblock_sparsed@paper_r30 | 9.994 | 107.74 | 10.78 | 3.944 | 1.09 | no |
| sdar | 1x32768 | sota:flashblock@tau2 | 8.988 | 122.06 | 13.58 | 3.144 | 1.23 | no |
| sdar | 1x32768 | sota:step_dllm@paper_d4 | 9.664 | 110.75 | 11.46 | 4.337 | 1.12 | no |
| sdar | 1x32768 | sota:blasst@paper_cal70 | 10.565 | 103.21 | 9.77 | 6.268 | 1.04 | yes |
| sdar | 4x32768 | native_dense | 15.966 | 159.80 | 10.01 | 10.009 | 1.30 | — |
| sdar | 4x32768 | allkept_fa4 | 24.492 | 240.63 | 9.82 | 9.825 | 1.96 | — |
| sdar | 4x32768 | em:1 | 12.468 | 121.84 | 9.77 | 1.904 | 0.99 | — |
| sdar | 4x32768 | em:2 | 13.309 | 130.50 | 9.81 | 2.399 | 1.06 | — |
| sdar | 4x32768 | geo:2:disc=fast@90 | 13.375 | 131.06 | 9.80 | 1.697 | 1.07 | — |
| sdar | 4x32768 | geo:2:disc=fast@95 | 12.024 | 122.73 | 10.21 | 1.252 | 1.00 | — |
| sdar | 4x32768 | sota:sparse_d@nom95 | 11.001 | 110.97 | 10.09 | 1.464 | 0.90 | no |
| sdar | 4x32768 | sota:flashblock_sparsed@nom95 | 10.984 | 114.31 | 10.41 | 1.480 | 0.93 | no |
| sdar | 4x32768 | sota:mage@nom95 | 10.965 | 118.52 | 10.81 | 1.492 | 0.97 | no |
| sdar | 4x32768 | sota:step_dllm@nom95 | 11.909 | 138.65 | 11.64 | 3.029 | 1.13 | no |
| sdar | 4x32768 | sota:risa@nom95 | 12.295 | 129.85 | 10.56 | 1.543 | 1.06 | no |
| sdar | 4x32768 | sota:blasst@cal95 | 15.966 | 164.80 | 10.32 | 5.516 | 1.34 | yes |
| sdar | 4x32768 | sota:mage@paper_k512 | 10.208 | 115.17 | 11.28 | 1.177 | 0.94 | no |
| sdar | 4x32768 | sota:risa@paper_def | 15.137 | 160.51 | 10.60 | 3.571 | 1.31 | no |
| sdar | 4x32768 | sota:sparse_d@nom90 | 11.892 | 121.21 | 10.19 | 1.927 | 0.99 | no |
| sdar | 4x32768 | sota:flashblock_sparsed@nom90 | 11.883 | 123.80 | 10.42 | 1.950 | 1.01 | no |
| sdar | 4x32768 | sota:mage@nom90 | 11.871 | 127.05 | 10.70 | 1.970 | 1.04 | no |
| sdar | 4x32768 | sota:step_dllm@nom90 | 12.862 | 146.88 | 11.42 | 3.531 | 1.20 | no |
| sdar | 4x32768 | sota:risa@nom90 | 12.982 | 140.08 | 10.79 | 2.045 | 1.14 | no |
| sdar | 4x32768 | sota:blasst@cal90 | 15.966 | 163.67 | 10.25 | 5.640 | 1.33 | yes |
| sdar | 4x32768 | sota:mage@paper_k1024_d2 | 10.926 | 117.93 | 10.79 | 1.855 | 0.96 | no |
| sdar | 4x32768 | sota:mage@paper_k512_d2 | 10.530 | 117.25 | 11.13 | 1.728 | 0.96 | no |
| sdar | 4x32768 | sota:sparse_d@paper_r30 | 14.693 | 153.54 | 10.45 | 3.844 | 1.25 | no |
| sdar | 4x32768 | sota:flashblock_sparsed@paper_r30 | 14.689 | 158.35 | 10.78 | 3.944 | 1.29 | no |
| sdar | 4x32768 | sota:flashblock@tau2 | 10.757 | 146.09 | 13.58 | 3.144 | 1.19 | no |
| sdar | 4x32768 | sota:step_dllm@paper_d4 | 13.173 | 150.97 | 11.46 | 4.337 | 1.23 | no |
| sdar | 4x32768 | sota:blasst@paper_cal70 | 15.966 | 155.97 | 9.77 | 6.268 | 1.27 | yes |
| sdar | 8x32768 | native_dense | 25.102 | 251.24 | 10.01 | 10.009 | 1.51 | — |
| sdar | 8x32768 | allkept_fa4 | 45.381 | 445.85 | 9.82 | 9.825 | 2.69 | — |
| sdar | 8x32768 | em:1 | 17.896 | 174.87 | 9.77 | 1.904 | 1.05 | — |
| sdar | 8x32768 | em:2 | 19.823 | 194.37 | 9.81 | 2.399 | 1.17 | — |
| sdar | 8x32768 | geo:2:disc=fast@90 | 18.686 | 183.11 | 9.80 | 1.697 | 1.10 | — |
| sdar | 8x32768 | geo:2:disc=fast@95 | 16.263 | 165.99 | 10.21 | 1.252 | 1.00 | — |
| sdar | 8x32768 | sota:sparse_d@nom95 | 15.091 | 152.23 | 10.09 | 1.464 | 0.92 | no |
| sdar | 8x32768 | sota:flashblock_sparsed@nom95 | 15.058 | 156.70 | 10.41 | 1.480 | 0.94 | no |
| sdar | 8x32768 | sota:mage@nom95 | 15.018 | 162.34 | 10.81 | 1.492 | 0.98 | no |
| sdar | 8x32768 | sota:step_dllm@nom95 | 16.937 | 197.19 | 11.64 | 3.029 | 1.19 | no |
| sdar | 8x32768 | sota:risa@nom95 | 17.758 | 187.53 | 10.56 | 1.543 | 1.13 | no |
| sdar | 8x32768 | sota:blasst@cal95 | 25.102 | 259.10 | 10.32 | 5.516 | 1.56 | yes |
| sdar | 8x32768 | sota:mage@paper_k512 | 13.532 | 152.66 | 11.28 | 1.177 | 0.92 | no |
| sdar | 8x32768 | sota:risa@paper_def | 24.168 | 256.28 | 10.60 | 3.571 | 1.54 | no |
| sdar | 8x32768 | sota:sparse_d@nom90 | 16.894 | 172.18 | 10.19 | 1.927 | 1.04 | no |
| sdar | 8x32768 | sota:flashblock_sparsed@nom90 | 16.874 | 175.81 | 10.42 | 1.950 | 1.06 | no |
| sdar | 8x32768 | sota:mage@nom90 | 16.851 | 180.35 | 10.70 | 1.970 | 1.09 | no |
| sdar | 8x32768 | sota:step_dllm@nom90 | 18.838 | 215.13 | 11.42 | 3.531 | 1.30 | no |
| sdar | 8x32768 | sota:risa@nom90 | 19.278 | 208.03 | 10.79 | 2.045 | 1.25 | no |
| sdar | 8x32768 | sota:blasst@cal90 | 25.102 | 257.32 | 10.25 | 5.640 | 1.55 | yes |
| sdar | 8x32768 | sota:mage@paper_k1024_d2 | 14.835 | 160.12 | 10.79 | 1.855 | 0.96 | no |
| sdar | 8x32768 | sota:mage@paper_k512_d2 | 14.131 | 157.35 | 11.13 | 1.728 | 0.95 | no |
| sdar | 8x32768 | sota:sparse_d@paper_r30 | 23.211 | 242.56 | 10.45 | 3.844 | 1.46 | no |
| sdar | 8x32768 | sota:flashblock_sparsed@paper_r30 | 23.205 | 250.16 | 10.78 | 3.944 | 1.51 | no |
| sdar | 8x32768 | sota:flashblock@tau2 | 14.670 | 199.24 | 13.58 | 3.144 | 1.20 | no |
| sdar | 8x32768 | sota:step_dllm@paper_d4 | 19.467 | 223.10 | 11.46 | 4.337 | 1.34 | no |
| sdar | 8x32768 | sota:blasst@paper_cal70 | 25.102 | 245.21 | 9.77 | 6.268 | 1.48 | yes |
| llada | 4x32768 | native_dense | 10.127 | 42.27 | 4.17 | 4.174 | 1.18 | — |
| llada | 4x32768 | allkept_fa4 | 12.310 | 49.81 | 4.05 | 4.046 | 1.39 | — |
| llada | 4x32768 | em:1 | 9.146 | 37.05 | 4.05 | 0.892 | 1.04 | — |
| llada | 4x32768 | em:2 | 9.413 | 36.18 | 3.84 | 1.054 | 1.01 | — |
| llada | 4x32768 | geo:2:disc=fast@90 | 9.469 | 38.35 | 4.05 | 0.750 | 1.07 | — |
| llada | 4x32768 | geo:2:disc=fast@95 | 9.112 | 35.72 | 3.92 | 0.540 | 1.00 | — |
| llada | 4x32768 | sota:sparse_d@nom95 | 8.800 | 37.14 | 4.22 | 1.163 | 1.04 | no |
| llada | 4x32768 | sota:flashblock_sparsed@nom95 | 8.772 | 39.76 | 4.53 | 1.179 | 1.11 | no |
| llada | 4x32768 | sota:mage@nom95 | 8.792 | 37.89 | 4.31 | 1.167 | 1.06 | no |
| llada | 4x32768 | sota:step_dllm@nom95 | 8.954 | 39.71 | 4.43 | 1.443 | 1.11 | no |
| llada | 4x32768 | sota:risa@nom95 | 9.497 | 38.78 | 4.08 | 1.177 | 1.09 | no |
| llada | 4x32768 | sota:blasst@cal95 | 10.127 | 42.47 | 4.19 | 2.276 | 1.19 | yes |
| llada | 4x32768 | sota:mage@paper_k512 | 8.604 | 37.35 | 4.34 | 1.058 | 1.05 | no |
| llada | 4x32768 | sota:risa@paper_def | 10.113 | 41.42 | 4.10 | 1.824 | 1.16 | no |
| llada | 4x32768 | sota:sparse_d@nom90 | 9.042 | 36.39 | 4.02 | 1.306 | 1.02 | no |
| llada | 4x32768 | sota:flashblock_sparsed@nom90 | 9.034 | 37.21 | 4.12 | 1.316 | 1.04 | no |
| llada | 4x32768 | sota:mage@nom90 | 9.027 | 37.95 | 4.20 | 1.321 | 1.06 | no |
| llada | 4x32768 | sota:step_dllm@nom90 | 9.194 | 39.15 | 4.26 | 1.589 | 1.10 | no |
| llada | 4x32768 | sota:risa@nom90 | 9.670 | 38.16 | 3.95 | 1.316 | 1.07 | no |
| llada | 4x32768 | sota:blasst@cal90 | 10.127 | 43.54 | 4.30 | 2.393 | 1.22 | yes |
| llada | 4x32768 | sota:mage@paper_k1024_d2 | 8.863 | 36.92 | 4.17 | 1.412 | 1.03 | no |
| llada | 4x32768 | sota:mage@paper_k512_d2 | 8.761 | 37.36 | 4.26 | 1.378 | 1.05 | no |
| llada | 4x32768 | sota:sparse_d@paper_r30 | 9.699 | 38.15 | 3.93 | 1.886 | 1.07 | no |
| llada | 4x32768 | sota:flashblock_sparsed@paper_r30 | 9.688 | 41.19 | 4.25 | 1.981 | 1.15 | no |
| llada | 4x32768 | sota:flashblock@tau2 | 9.554 | 41.85 | 4.38 | 3.209 | 1.17 | no |
| llada | 4x32768 | sota:step_dllm@paper_d4 | 9.270 | 38.89 | 4.19 | 1.781 | 1.09 | no |
| llada | 4x32768 | sota:blasst@paper_cal70 | 10.127 | 40.76 | 4.03 | 2.534 | 1.14 | yes |
| llada | 8x32768 | native_dense | 13.665 | 57.04 | 4.17 | 4.174 | 1.24 | — |
| llada | 8x32768 | allkept_fa4 | 18.415 | 74.51 | 4.05 | 4.046 | 1.62 | — |
| llada | 8x32768 | em:1 | 12.025 | 48.71 | 4.05 | 0.892 | 1.06 | — |
| llada | 8x32768 | em:2 | 12.550 | 48.24 | 3.84 | 1.054 | 1.05 | — |
| llada | 8x32768 | geo:2:disc=fast@90 | 12.357 | 50.05 | 4.05 | 0.750 | 1.09 | — |
| llada | 8x32768 | geo:2:disc=fast@95 | 11.705 | 45.88 | 3.92 | 0.540 | 1.00 | — |
| llada | 8x32768 | sota:sparse_d@nom95 | 11.397 | 48.10 | 4.22 | 1.163 | 1.05 | no |
| llada | 8x32768 | sota:flashblock_sparsed@nom95 | 11.348 | 51.44 | 4.53 | 1.179 | 1.12 | no |
| llada | 8x32768 | sota:mage@nom95 | 11.382 | 49.06 | 4.31 | 1.167 | 1.07 | no |
| llada | 8x32768 | sota:step_dllm@nom95 | 11.665 | 51.73 | 4.43 | 1.443 | 1.13 | no |
| llada | 8x32768 | sota:risa@nom95 | 12.870 | 52.55 | 4.08 | 1.177 | 1.15 | no |
| llada | 8x32768 | sota:blasst@cal95 | 13.665 | 57.31 | 4.19 | 2.276 | 1.25 | yes |
| llada | 8x32768 | sota:mage@paper_k512 | 11.023 | 47.84 | 4.34 | 1.058 | 1.04 | no |
| llada | 8x32768 | sota:risa@paper_def | 13.665 | 55.96 | 4.10 | 1.824 | 1.22 | yes |
| llada | 8x32768 | sota:sparse_d@nom90 | 11.842 | 47.66 | 4.02 | 1.306 | 1.04 | no |
| llada | 8x32768 | sota:flashblock_sparsed@nom90 | 11.828 | 48.72 | 4.12 | 1.316 | 1.06 | no |
| llada | 8x32768 | sota:mage@nom90 | 11.816 | 49.68 | 4.20 | 1.321 | 1.08 | no |
| llada | 8x32768 | sota:step_dllm@nom90 | 12.136 | 51.68 | 4.26 | 1.589 | 1.13 | no |
| llada | 8x32768 | sota:risa@nom90 | 13.211 | 52.13 | 3.95 | 1.316 | 1.14 | no |
| llada | 8x32768 | sota:blasst@cal90 | 13.665 | 58.76 | 4.30 | 2.393 | 1.28 | yes |
| llada | 8x32768 | sota:mage@paper_k1024_d2 | 11.479 | 47.81 | 4.17 | 1.412 | 1.04 | no |
| llada | 8x32768 | sota:mage@paper_k512_d2 | 11.291 | 48.15 | 4.26 | 1.378 | 1.05 | no |
| llada | 8x32768 | sota:sparse_d@paper_r30 | 13.131 | 51.65 | 3.93 | 1.886 | 1.13 | no |
| llada | 8x32768 | sota:flashblock_sparsed@paper_r30 | 13.118 | 55.78 | 4.25 | 1.981 | 1.22 | no |
| llada | 8x32768 | sota:flashblock@tau2 | 12.669 | 55.49 | 4.38 | 3.209 | 1.21 | no |
| llada | 8x32768 | sota:step_dllm@paper_d4 | 12.261 | 51.43 | 4.19 | 1.781 | 1.12 | no |
| llada | 8x32768 | sota:blasst@paper_cal70 | 13.665 | 55.00 | 4.03 | 2.534 | 1.20 | yes |
| llada | 1x131072 | native_dense | 8.182 | 35.87 | 4.38 | 4.385 | 1.13 | — |
| llada | 1x131072 | allkept_fa4 | 10.391 | 44.91 | 4.32 | 4.322 | 1.42 | — |
| llada | 1x131072 | em:1 | 7.454 | 32.34 | 4.34 | 0.937 | 1.02 | — |
| llada | 1x131072 | em:2 | 7.721 | 33.20 | 4.30 | 1.162 | 1.05 | — |
| llada | 1x131072 | geo:2:disc=fast@90 | 8.131 | 35.26 | 4.34 | 0.793 | 1.12 | — |
| llada | 1x131072 | geo:2:disc=fast@95 | 7.533 | 31.61 | 4.20 | 0.574 | 1.00 | — |
| llada | 1x131072 | sota:sparse_d@nom95 | 6.813 | 29.26 | 4.29 | 1.164 | 0.93 | no |
| llada | 1x131072 | sota:flashblock_sparsed@nom95 | 6.782 | 31.54 | 4.65 | 1.184 | 1.00 | no |
| llada | 1x131072 | sota:mage@nom95 | 6.799 | 30.28 | 4.45 | 1.172 | 0.96 | no |
| llada | 1x131072 | sota:step_dllm@nom95 | 6.947 | 36.81 | 5.30 | 1.641 | 1.16 | no |
| llada | 1x131072 | sota:risa@nom95 | 7.418 | 32.70 | 4.41 | 1.175 | 1.03 | no |
| llada | 1x131072 | sota:blasst@cal95 | 8.182 | 35.76 | 4.37 | 2.374 | 1.13 | yes |
| llada | 1x131072 | sota:mage@paper_k512 | 6.488 | 28.87 | 4.45 | 1.014 | 0.91 | no |
| llada | 1x131072 | sota:risa@paper_def | 7.485 | 31.73 | 4.24 | 1.211 | 1.00 | no |
| llada | 1x131072 | sota:sparse_d@nom90 | 7.037 | 30.17 | 4.29 | 1.328 | 0.95 | no |
| llada | 1x131072 | sota:flashblock_sparsed@nom90 | 7.019 | 31.70 | 4.52 | 1.351 | 1.00 | no |
| llada | 1x131072 | sota:mage@nom90 | 7.025 | 31.15 | 4.43 | 1.343 | 0.99 | no |
| llada | 1x131072 | sota:step_dllm@nom90 | 7.209 | 36.61 | 5.08 | 1.853 | 1.16 | no |
| llada | 1x131072 | sota:risa@nom90 | 7.553 | 34.46 | 4.56 | 1.361 | 1.09 | no |
| llada | 1x131072 | sota:blasst@cal90 | 8.182 | 35.99 | 4.40 | 2.443 | 1.14 | yes |
| llada | 1x131072 | sota:mage@paper_k1024_d2 | 6.668 | 31.03 | 4.65 | 1.392 | 0.98 | no |
| llada | 1x131072 | sota:mage@paper_k512_d2 | 6.633 | 31.24 | 4.71 | 1.384 | 0.99 | no |
| llada | 1x131072 | sota:sparse_d@paper_r30 | 7.691 | 33.83 | 4.40 | 2.021 | 1.07 | no |
| llada | 1x131072 | sota:flashblock_sparsed@paper_r30 | 7.693 | 33.57 | 4.36 | 2.010 | 1.06 | no |
| llada | 1x131072 | sota:flashblock@tau2 | 7.383 | 36.61 | 4.96 | 3.214 | 1.16 | no |
| llada | 1x131072 | sota:step_dllm@paper_d4 | 7.285 | 35.74 | 4.91 | 2.036 | 1.13 | no |
| llada | 1x131072 | sota:blasst@paper_cal70 | 8.182 | 36.43 | 4.45 | 2.786 | 1.15 | yes |
| llada | 4x131072 | native_dense | 15.253 | 66.88 | 4.38 | 4.385 | 1.38 | — |
| llada | 4x131072 | allkept_fa4 | 24.944 | 107.81 | 4.32 | 4.322 | 2.23 | — |
| llada | 4x131072 | em:1 | 12.147 | 52.71 | 4.34 | 0.937 | 1.09 | — |
| llada | 4x131072 | em:2 | 13.166 | 56.61 | 4.30 | 1.162 | 1.17 | — |
| llada | 4x131072 | geo:2:disc=fast@90 | 13.094 | 56.78 | 4.34 | 0.793 | 1.18 | — |
| llada | 4x131072 | geo:2:disc=fast@95 | 11.507 | 48.29 | 4.20 | 0.574 | 1.00 | — |
| llada | 4x131072 | sota:sparse_d@nom95 | 10.738 | 46.11 | 4.29 | 1.164 | 0.95 | no |
| llada | 4x131072 | sota:flashblock_sparsed@nom95 | 10.644 | 49.49 | 4.65 | 1.184 | 1.02 | no |
| llada | 4x131072 | sota:mage@nom95 | 10.689 | 47.61 | 4.45 | 1.172 | 0.99 | no |
| llada | 4x131072 | sota:step_dllm@nom95 | 11.228 | 59.50 | 5.30 | 1.641 | 1.23 | no |
| llada | 4x131072 | sota:risa@nom95 | 13.381 | 58.99 | 4.41 | 1.175 | 1.22 | no |
| llada | 4x131072 | sota:blasst@cal95 | 15.253 | 66.67 | 4.37 | 2.374 | 1.38 | yes |
| llada | 4x131072 | sota:mage@paper_k512 | 9.721 | 43.25 | 4.45 | 1.014 | 0.90 | no |
| llada | 4x131072 | sota:risa@paper_def | 13.673 | 57.96 | 4.24 | 1.211 | 1.20 | no |
| llada | 4x131072 | sota:sparse_d@nom90 | 11.585 | 49.68 | 4.29 | 1.328 | 1.03 | no |
| llada | 4x131072 | sota:flashblock_sparsed@nom90 | 11.528 | 52.07 | 4.52 | 1.351 | 1.08 | no |
| llada | 4x131072 | sota:mage@nom90 | 11.548 | 51.20 | 4.43 | 1.343 | 1.06 | no |
| llada | 4x131072 | sota:step_dllm@nom90 | 12.221 | 62.06 | 5.08 | 1.853 | 1.29 | no |
| llada | 4x131072 | sota:risa@nom90 | 13.855 | 63.22 | 4.56 | 1.361 | 1.31 | no |
| llada | 4x131072 | sota:blasst@cal90 | 15.253 | 67.09 | 4.40 | 2.443 | 1.39 | yes |
| llada | 4x131072 | sota:mage@paper_k1024_d2 | 10.305 | 47.95 | 4.65 | 1.392 | 0.99 | no |
| llada | 4x131072 | sota:mage@paper_k512_d2 | 10.192 | 48.01 | 4.71 | 1.384 | 0.99 | no |
| llada | 4x131072 | sota:sparse_d@paper_r30 | 14.187 | 62.40 | 4.40 | 2.021 | 1.29 | no |
| llada | 4x131072 | sota:flashblock_sparsed@paper_r30 | 14.189 | 61.93 | 4.36 | 2.010 | 1.28 | no |
| llada | 4x131072 | sota:flashblock@tau2 | 12.698 | 62.97 | 4.96 | 3.214 | 1.30 | no |
| llada | 4x131072 | sota:step_dllm@paper_d4 | 12.463 | 61.15 | 4.91 | 2.036 | 1.27 | no |
| llada | 4x131072 | sota:blasst@paper_cal70 | 15.253 | 67.92 | 4.45 | 2.786 | 1.41 | yes |
