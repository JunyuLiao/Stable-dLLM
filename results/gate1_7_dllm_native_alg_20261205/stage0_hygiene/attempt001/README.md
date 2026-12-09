# Gate 1.7 Stage 0: kernel hygiene (attempt001)

Kernel module: `experiments/gate1_7_dllm_kernels.py`, policy `experiments/gate1_7_policy.py`.
Sources are listed with SHA-256 in `receipt.json`.

## Checks
| Check | Evidence | Result |
|---|---|---|
| `drift=False` default, no drift state, `anchor`/`mean_k` removed | `test_static_workspace_has_no_drift_state` | pass |
| Runtime shapes not constexpr (`do_not_specialize`) | `test_dynamic_geometry_is_not_constexpr` | pass |
| Zero recompiles across unseen lengths on CUDA | `test_cuda_zero_recompile_across_unseen_lengths` | pass |
| `v_norm`/`v_std`/`v_rad` produced in the commit-time metadata pass, zero extra reads | metadata CPU/CUDA tests | pass |
| v2 vs frozen Gate 1.5B kernels in the live DG and LLaDA layouts | `test_cuda_static_tail_matches_frozen_runtime_layout[*]`, `dg_parity/parity.json` | pass (see note) |
| Exit 134 at interpreter teardown | `exit_probe/exit_codes.jsonl`: 4/4 exit 0 | not reproduced |
| Full test run under the lease | `pytest_gate1_7_cuda.log`: 45 passed (32 kernel tests, 13 policy tests) | pass |

## Live identity
- LLaDA: v2 Wave-JTC reproduces the frozen Gate 1.6 trajectories on 130/130 RULER4K-97 items.
- RULER32K: v2 reproduces the frozen scores (95: 87.95, 97: 88.72).
- DG GW-45K B=64 (gw-611):
  - `exact_mass_b_r4` reproduces the archived output hash.
  - `wave_static_bos0_v2` diverges from the frozen trajectory. Tile metadata, logits and
    selection are bit-identical. Tail/merge are bit-identical at 3 of 4 tested lengths and
    1 bf16 ulp apart at one length (46080). A DG trajectory of thousands of denoising calls is
    chaotic under 1-ulp perturbations.
  - All Gate 1.7 DG arms use the v2 kernels, so within-panel comparisons are
    implementation-matched.

Private artifacts: `private/` (0700, Triton cache only).
