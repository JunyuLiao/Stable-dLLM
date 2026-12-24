# gate2m_motivation_ablation_20261217

Gate 2M (D-072) runs the compact motivation diagnostics M1–M3 and the unified single-axis component ablation M4
for the frozen zero-parameter allocator `geo:2:disc=fast@95`. It covers SDAR, LLaDA and DiffusionGemma (DG) on
exposed development cohorts only: RULER 32K dev26 for SDAR / LLaDA and GW-45K dev15 for DG. No sealed reserve or
unseen Gate 2 cohort was opened. All results are descriptive, on previously examined prompts.

Read `final_report/attempt001/summary.md` first, then `master_motivation_ablation.md`. The mechanical criteria are
in `final_report/attempt001/go_no_go.json`, and the incident log is in `final_report/attempt001/exploration_log.md`.

Layout:

- `protocol/gate2m_protocol.json`: the frozen protocol.
- `protocol/addendum_001.json`, `addendum_002.json`: disclosed changes made after the freeze (all-kept M2 controls,
  bug fixes, GPU memory release, DG sampler-observer install, the M4-DG output limit, the Rmax bins).
- `stage0/`:
  - `m1_dense_seed_dilution.csv`, compiled from public Gate 2S-1 / 2S-2 CSVs;
  - CPU unit-test receipt.
- Per-model public records (no prompts, gold, token IDs or text):
  - `stage1_m1/attempt001/<model>/`: M1 mid-canvas drift;
  - `stage2_m2/attempt001/<model>/`: M2A forced-replay single-step causal steps and M2B closed loop;
  - `stage3_m3/attempt001/<model>/`: M3 online-tensor diagnostics;
  - `stage4_m4/attempt001/<model>/`: M4, 10 arms plus the frozen parity reference; `dg/` holds the optional
    M4-DG stretch.
- `smoke/`: pre-launch smoke runs of every stage on one item per model. Debugging only, not reported.
- `receipts/`: per-process binding receipts (runtime pins, RMSNorm determinism pin, gate counters).
- `reservation/attempt001/`: lease and release markers, with host paths scrubbed.
- `final_report/attempt001/`: the 10 CSVs, the narrative reports and the receipts.
- `private/` (also each stage's `private/`): mode 0700 and gitignored. Holds per-item tensors, logs and queue
  scripts.

Code:

- `experiments/gate2m_common.py`, `gate2m_diag.py`, `gate2m_ablation.py`, `gate2m_runner.py` (SDAR / LLaDA),
  `gate2m_dg.py` (DG, vLLM PIECEWISE);
- `experiments/gate2m_report.py`, `gate2m_release.py`;
- tests: `tests/test_gate2m.py`.
