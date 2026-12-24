# Gate 2E (D-083): H-MMX and calibration-free automatic sparsity on a mixed 4K-128K exposed/dev suite

Exploratory exposed/dev study (no confirmation claim). The protocol and its addenda are in `protocol/`. Results are in
`final_report/attempt001/` (`summary.md` first).

## Layout

| Path | Content |
|---|---|
| `protocol/gate2e_protocol.json`, `addendum_00N.json`, `layer_profiles_001.json` | Frozen protocol. The addenda were written before the runs they govern. The per-model layer profiles have no accuracy labels. |
| `cohorts/` | Public generation and render receipts for the new 4K-16K dev cohorts: RULER 8K/16K with fresh seed `20261220`, disjoint from `20261215`; LongBench v1 with 6 items per task. Prompts, gold and token IDs stay in `private/`. |
| `smoke/attempt001`, `smoke/attempt002` | Harness smokes. `attempt002` smokes the Stage 3 harness. |
| `stage1/attempt001` | **Aborted** (see `ABORTED.md`): a dynamic-arm budget-mapping bug. Retained, unused. |
| `stage1/attempt002` | Stage 1: fixed tiers `allkept_fa4`, `fix@97..80` on 4K-16K, plus Track A/B wave 1 on every cohort. |
| `stage2/attempt001` | **Stopped** (see `STOPPED.md`): the c=3 profile arms duplicated c=2. Its records (SDAR RULER 8K/16K) are valid and pooled; all repeats are bit-identical. |
| `stage2/attempt002` | Stage 2 wave 2 (addendum 004): profile-activated H-MMX (`:prof`), probe H-MMX with c=3 (`hmmx@97:c3`), Track B `auto:r2:uni:call1`, on all cohorts. |
| `stage2_wave3/attempt001` | Stage 2 wave 3 (addendum 005): shuffled-split placebo (`:shuf`) and Call-5 activation at 97% on SDAR/LLaDA. |
| `stage3_maps/attempt001` | Map-recording run for Stage 3. Its keep maps are in mode-0700 `private/`. |
| `stage3_e2e/attempt001` | Locked-clock (1755 MHz) CUDA-graphed E2E decode steps for SDAR/LLaDA and the DG 5-GLOBAL module. |
| `reservation/attempt001` | H100 lease markers. They are path-scrubbed after release. |
| `final_report/attempt001` | Sanitized CSV/JSON tables, `summary.md`, receipts, privacy scan, release verification and completion marker. |

## Arm names

- `fix@NN`: the frozen Stable-dLLM allocator (`geo:2:disc=fast`) at uniform skip `0.NN`. It refreshes every 4 calls within a canvas. That cross-step reuse is inherited from Yuhan's baseline.
- `allkept_fa4`: all tiles kept on the sparse consumer. This is the accuracy reference.
- `hmmx@NN:cC:<act>`: Hierarchical Cross-Layer Minimax.
  - It splits the fixed tier's total budget across layers to minimize the worst layer's residual.
  - Each layer gets between `1/C` and `C` times the nominal budget.
  - The split is budget-neutral at every geometry.
  - `<act>` selects how the split is activated:
    - `probe`: solved from the shared prefill's last prompt block, active from Call 1.
    - `call1`: solved from canvas-1 Call 1, active from Call 5.
    - `prof`: a per-model layer profile, active from Call 1, with no probe. The profile is the leave-cohort-out mean of the Call-1-solved splits.
  - `:shuf` (placebo): the solved per-layer budgets dealt to the layers in a random order, seeded by the split itself. The total and the spread of budgets are unchanged.
- `auto:<rule>:<split>[:cC][:<act>]`: zero-calibration request-level budget.
  - `<rule>` is one of `r2` (Rényi-2 effective support), `sh`, `k90`, `k80`, `knee` or `lknee` (knee of the equalized network curve).
  - `<split>` is one of `mmx`, `uni` or `flat`.
- In Stage 3, the suite's `primal_*` names map to these policies (`addendum_003.json`, extended by `addendum_006.json`): `primal@95` = `fix@95`, `primal@97` = `fix@97`, `primal_hmmx95` = `hmmx@95:c2:prof`, `primal_hmmx97` = `hmmx@97:c2:prof`, `primal_hmmx97probe` = `hmmx@97:c2`, `primal_auto` = `auto:r2:uni:call1`.

## Provenance

The code is `experiments/gate2e_*.py` and the tests are `tests/test_gate2e.py`. Each run records its git commit. Fixed
tiers of the inherited 32K+ cells come from Gate 2D Phase 1 (`results/gate2d_dynamic_sparsity_20261219`, read-only).
They are joined by cohort index only into cells where the Gate 2E `fix@95` re-run matches Gate 2D on at least 90%
of items (SDAR/LLaDA RULER 32K 26/26, LLaDA LongBench-v2 24/24). DG does not reproduce across runs (GW-45K 0/15,
LongBench-v2 1/24), so its Gate 2D tiers are not joined. The Stage 3
harness re-points the frozen Gate 3 suite (`experiments/gate3_e2e_suite.py`, `gate3_dg_e2e.py`) at runtime; no file
is modified.
