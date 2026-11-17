# AIME26 mass ranking: K960 prefix budget with dense refresh

Previously examined exploratory cohort:30questions x seeds42/43/44,90requests. K960 was fixed from count-only prior trajectory analysis. No new threshold calibration or accuracy-directed adjustment. Native sampler/model/prompts/caps/runtime/consumer remain unchanged.

| Arm | Correct /90 | Accuracy | GLOBAL sparsity | N/request | Started C/request | Committed C/request | N/C | T/request | Stop / output cap | 48-cap canvases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL dense | 47 | 52.22% | 0.00% | 278.28 | 21.86 | 20.86 | 12.73 | 5257.9 | 55 / 35 | 3 |
| PIECEWISE dense | 47 | 52.22% | 0.00% | 278.28 | 21.86 | 20.86 | 12.73 | 5257.9 | 55 / 35 | 3 |
| All-kept | 50 | 55.56% | 0.00% | 301.87 | 23.10 | 22.10 | 13.07 | 5580.6 | 54 / 36 | 9 |
| Mass ranking | 47 | 52.22% | 48.93% | 206.51 | 12.00 | 11.00 | 17.21 | 2716.8 | 78 / 12 | 29 |
| V2-CTI | 48 | 53.33% | 48.81% | 302.78 | 23.36 | 22.36 | 12.96 | 5647.5 | 53 / 37 | 4 |
| BLASST-CTI | 48 | 53.33% | 45.05% | 288.80 | 22.48 | 21.48 | 12.85 | 5427.5 | 53 / 37 | 0 |
| Length V2-CTI | 54 | 60.00% | 45.08% | 293.19 | 23.23 | 22.23 | 12.62 | 5621.7 | 56 / 34 | 2 |
| C-gated V2-CTI | 48 | 53.33% | 49.52% | 286.14 | 22.46 | 21.46 | 12.74 | 5419.1 | 55 / 35 | 0 |
| Cumulative D512 | 53 | 58.89% | 49.82% | 285.72 | 22.67 | 21.67 | 12.61 | 5467.5 | 56 / 34 | 4 |
| Prefix K1920 + dense refresh | 47 | 52.22% | 36.51% | 300.68 | 23.28 | 22.28 | 12.92 | 5628.9 | 52 / 38 | 1 |
| Prefix K960 + dense refresh | 45 | 50.00% | 49.96% | 296.78 | 23.13 | 22.13 | 12.83 | 5591.8 | 51 / 39 | 3 |

C counts native started canvases including lookahead; committed C counts commit forwards. N/C is pooled. GLOBAL tile sparsity includes mandatory support and dense refresh, while LOCAL/prefill/commit remain dense.

| New K960 work scope | Eligible tiles | Kept | Skipped | Sparsity | Mandatory kept | Optional kept | Kept valid keys | Kept QK pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled | 264089920 | 132160640 | 131929280 | 49.96% | 21318560 | 110842080 | 8325083360 | 1065610670080 |
| held | 189977120 | 58047840 | 131929280 | 69.44% | 15336480 | 42711360 | 3619332320 | 463274536960 |
| first_canvas | 1080160 | 1080160 | 0 | 0.00% | 764000 | 316160 | 64488160 | 8254484480 |
| held/first_canvas | 765120 | 765120 | 0 | 0.00% | 541280 | 223840 | 45674880 | 5846384640 |
| refresh | 74112800 | 74112800 | 0 | 0.00% | 5982080 | 68130720 | 4705751040 | 602336133120 |
| refresh/first_canvas | 315040 | 315040 | 0 | 0.00% | 222720 | 92320 | 18813280 | 2408099840 |
| subsequent_canvases | 263009760 | 131080480 | 131929280 | 50.16% | 20554560 | 110525920 | 8260595200 | 1057356185600 |
| held/subsequent_canvases | 189212000 | 57282720 | 131929280 | 69.73% | 14795200 | 42487520 | 3573657440 | 457428152320 |
| refresh/subsequent_canvases | 73797760 | 73797760 | 0 | 0.00% | 5759360 | 68038400 | 4686937760 | 599928033280 |
| selected_on_refresh | 74112800 | 22629600 | 51483200 | 69.47% | 5982080 | 16647520 | 1410826240 | 180585758720 |

The selected-on-refresh budget mask is saved for later held calls; it is never charged as refresh consumer work. Refresh actually consumes full support through the unchanged fresh D512 Triton consumer. K960 means15optional wholly-prefix tiles plus4/5mandatory canvas/boundary tiles when available, with short-prefix saturation. Discovery QK is counted separately; tile sparsity does not represent total FLOPs or speedup.

| Paired reference | Accuracy delta pp | Question-clustered95% interval pp | Gains / losses |
|---|---:|---:|---:|
| FULL dense | -2.22 | [-12.22, +6.67] | 11 / 13 |
| PIECEWISE dense | -2.22 | [-12.22, +6.67] | 11 / 13 |
| All-kept | -5.56 | [-13.33, +2.22] | 4 / 9 |
| Mass ranking | -2.22 | [-12.22, +8.89] | 12 / 14 |
| V2-CTI | -3.33 | [-11.11, +3.33] | 8 / 11 |
| BLASST-CTI | -3.33 | [-14.44, +6.67] | 8 / 11 |
| Length V2-CTI | -10.00 | [-16.67, -4.44] | 2 / 11 |
| C-gated V2-CTI | -3.33 | [-11.11, +4.44] | 8 / 11 |
| Cumulative D512 | -8.89 | [-20.00, +1.11] | 6 / 14 |
| Prefix K1920 + dense refresh | -2.22 | [-8.89, +4.44] | 4 / 6 |

Intervals use10000bootstrap draws,seed738,three seeds clustered byquestion, exploratory/unadjusted. Neither nonsignificance nor a matching pooled tile percentage establishes noninferiority or equal per-request allocation. K960 versusK1920 changes only budget; versus original half-mass also changes refresh support.

| Clean AIME29 seed42 timing | Median request W seconds | N | Started C | T |
|---|---:|---:|---:|---:|
| All-kept | 13.715948 | 508 | 33 | 8192 |
| FULL dense | 9.418015 | 460 | 33 | 8192 |
| Prefix K1920 + dense refresh | 14.106740 | 515 | 33 | 8192 |
| Prefix K960 + dense refresh | 13.515614 | 483 | 33 | 8192 |
| Mass ranking | 17.465837 | 641 | 33 | 8192 |

All five timing cells are measured under the new task MPS owner with two warmups and three timed repeats, exact benchmark output/N/C/T/physical-work replay, and zero timed captures/JIT. These are one predetermined request per arm, not clean full-cohort latency; trajectories differ. W includes prefill/commit and host scheduling. Isolated denoising S, attention-module timing and actualGPUbusy seconds are unavailable.

The exact pinned setup is DiffusionGemma-26B-A4B-it revisionf7f5b7f5fa82ffc52addd066915886d497f5517b,BF16,batch1,H100,MPS; graph-preserving eager compilerbackend/custom_opsall, vLLM0.30,context12288,cache6GiB; thinkingON/output8192; nativecanvas256,max48. Only GLOBAL layers5/11/17/23/29,Q128/KV64,D512. Ranking remains full-softmax tile mass max over valid Q128rows, deterministic tile-ID ties; dense refresh1/5/9 and3heldcalls, resetcanvas/request,no sticky/carry. Native FA4 dense and all-kept consumer are separate numerical paths. Historical default-Inductor drift remains unresolved. No October selector implementation is used.

Full totals, per-seed correctness, GLOBAL/LOCAL/prefill/commit counts, mandatory/optional and actual-key/pair work, discovery counts, instrumented request/CUDA spans and peak allocation are in summary.json and CSV. Instrumented spans include audits and diagnostics; CUDA spans include scheduling gaps, notGPUbusy seconds. Source/model/input/scorer/coverage/shard/budget/privacy/fairness/history audits and independent official rescore must pass before final completion.
