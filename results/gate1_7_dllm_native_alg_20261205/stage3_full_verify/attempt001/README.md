# Gate 1.7 Stage 3: full verification of the frozen winners (attempt001)

The winners were frozen in `frozen_winner_spec.json` (read-only, sha256
`08346a73e058929692d25196d01c5bd84efaec6244216cd09fac61e4703d675f`, frozen 2026-12-05T16:04:44Z).
The first Stage 3 job started at 16:27:59Z.

- **W1 `wave_qk_bos0_rc2`** (`wave:frozen:2:none:rc2`): Gate 1.6 Wave selection, no tail, exact
  BOS-0 fold, r=4 plus a commit-synchronized refresh at canvas call 2.
- **W2 `capmass2b_estra_rc2`** (`budget:mass:2:estra_var:rc2`): zero-calibration capped exact
  budget, ESTRA variance tail, BOS-0, rc2.

All runs used full mode. Each request got an instrumented audit pass, then a synchronized clean
timing replay under `Gate()`. Every clean leaf records 0 timed Triton compiles, 0 CuTe compiles
and 0 CUDA graph captures (see `timed_captures` in `../../final_report/attempt001/stage3_matrix.csv`).
Official scorers: RULER equal-task, GraphWalks official F1 (independent decoding agrees), HumanEval
sandboxed pass@1. All cohorts are exposed development cohorts; no Gate 2 reserve was accessed.
DiffusionGemma ran with FA4_LOCAL_FIX=1 and FIX_51994=1, bound in each `runtime_receipt.json`.

| Directory | Cell | n |
|---|---|---|
| `llada_ruler4k_97/`, `llada_ruler4k_95/` | LLaDA2.2-mini RULER4K at 97% / 95% | 130 |
| `llada_humaneval_50/` | LLaDA HumanEval at 50% | 164 |
| `llada_ruler32k_95/`, `llada_ruler32k_97/` | LLaDA RULER32K at 95% / 97% | 26 |
| `dg_graphwalks45k_64_retry001/` | DiffusionGemma GW-45K B=64 | 15 |
| `dg_graphwalks45k_256/` | DiffusionGemma GW-45K B=256 | 15 |
| `dg_humaneval_50/` | DiffusionGemma HumanEval at 50% | 164 |
| `latency_pareto/` | winner latency on real recorded maps vs split-KV dense | — |

## Failed attempts (retained)

- **`dg_graphwalks45k_64/`, failed.** The inherited GraphWalks worker asserts the plain r=4 refresh
  count (5·Σ⌈n/4⌉), which is stale for rc2.
  - Fix: `experiments/gate1_7_dg_runner.patch_refresh_accounting` substitutes exactly that line with
    the arm's schedule. Test: `tests/test_gate1_7_dg_refresh_patch.py`.
  - Relaunched as `dg_graphwalks45k_64_retry001/`.
  - Method sources are unchanged from the freeze: `gate1_7_policy.py`, `gate1_7_dllm_kernels.py`
    and `gate1_7_llada_runner.py` match the spec's hashes. `gate1_7_dg_runner.py` and the
    measurement harness `gate1_7_latency.py` do not.
- **`latency_pareto/llada/` and `latency_pareto/dg/`, empty.** Job 104b found no recorded maps:
  Stage 3 RULER leaves were not run with `--record-masks`.
- **`latency_pareto/llada_v2/` and `latency_pareto/dg_v2/`, partial, no completion marker.** Each
  process crashed at its W2 state. The frozen `budget_select` ends with `chosen[idx] = True`, which
  cannot be captured in a CUDA graph.
  - The harness installs `gate1_7_latency.capture_safe_budget_select` (one line changed to
    `index_fill_`), verified bit-identical to the frozen selector before each bench
    (`budget_select_patch.json`, `tests/test_gate1_7_latency_selector.py`).
  - Everything was re-timed in job 108 into `llada_final/`, `llada_w2/`, `dg_final/` and `dg_w2/`,
    each with `receipt.json`. The report uses only these.

## Latency method

Selection does not depend on the tail, so the first-event maps are identical across tail variants.
W1 is therefore timed on the Stage 1 `wave_static_bos0_v2` maps of the same items. On DG it is also
timed on its own recorded maps (`v2_w1own_dg_gw45k_b64`): 0.421× vs 0.402× dense cycle. W2 is timed
on its own capped-mass maps.

Per state and arm, the harness reports:
- the r=4 cycle (4 held calls + 1 refresh, CUDA graphs, randomized interleaved rounds, 0 timed
  captures);
- the held-call time and the refresh cost (cycle − 4·held).

The amortized per-call cost is held + f·refresh, where f is the arm's own measured refresh
fraction, including rc2. Dense is the best of FA4 native `num_splits` and the exact split-KV fold
(LLaDA), or FA4 paged splits (DG). EM rows have the nominal r=4 cycle only.

Plans:
- `plan_v2.json`: Wave states.
- `plan_v3.json`: W2 and A0 states, plus `v3n_*` no-tail fallbacks. The fallbacks were not needed
  and did not run.

Results: `../../final_report/attempt001/real_mask_latency_pareto.csv`. Accuracy tables and paired
comparisons are in `stage3_matrix.csv` and `paired_comparisons.json` in the same directory.
