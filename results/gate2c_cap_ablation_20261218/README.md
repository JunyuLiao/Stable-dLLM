# Gate 2C — per-head budget cap sensitivity ablation (D-078)

This is a post-hoc sensitivity check of the frozen per-head cap `c_h = 2B` in `Stable-dLLM` (`geo:2:disc=fast@95`). It was run on the Gate 2A-2 unseen RULER 32K cohort (130 items = 13 tasks × 10) for SDAR-8B-Chat-b32 and LLaDA2.2-mini. The five arms `cap_1b`, `cap_2b`, `cap_3b`, `cap_4b` and `cap_inf` differ only in `c_h`. Discovery, selector, refresh cadence, BOS-0 handling and the exact layer budget `K = U · quota` are the same in every arm.

**Result:** see `final_report/attempt001/summary.md`. In short, no cap beats `2B` on either model. SDAR is best at `2B`, and the other caps are 1.9–3.3 pp lower (no single gap is significant). LLaDA is flat within ±1.2 pp. Relaxing the cap concentrates tiles in fewer heads and leaves more heads with no optional tiles.

## Layout

- `protocol/gate2c_protocol.json`: frozen before generation (arms, cap rules, fixed components, metrics).
- `receipts/unit_tests.json`: 86/86 tests of `tests/test_gate2c_cap_ablation.py` (46 CPU, 40 CUDA under the lease).
- `runs/smoke_attempt001/{sdar,llada}/`: item-0 smoke of all 5 caps (cap_2b parity gate passed on both models).
- `runs/attempt001/{sdar,llada}/<arm>/records.jsonl`: sanitized per-item audit records (no scores; written during generation, before any reference output was read). Also `binding_*.json` and `run_complete.json`.
- `final_report/attempt001/`: `summary.md`, `cap_ablation_summary.csv` (10 cap rows + read-only Gate 2A-2 reference rows flagged `source = gate2a2_reference`), `cap_ablation_per_task.csv`, `paired_stats.json`, `records/<model>/<arm>.jsonl` (scored sanitized records), `receipt.json`, `privacy_scan.json`, `gpu_release_verification.json`, `final_complete.json`.
- `private/` (mode 0700, untracked): raw generation shards, logs, harness work directories. `private_cache/` was purged at release.

## Reproduce

```bash
python experiments/gate2c_cap_ablation.py protocol                       # CPU, freeze
python scripts/gpu_reservation.py hold results/gate2c_cap_ablation_20261218/reservation/attempt001
PYTHONPATH=<v31 overlay>:. <pinned python> experiments/gate2c_cap_ablation.py run --model sdar
PYTHONPATH=<v31 overlay>:. <pinned python> experiments/gate2c_cap_ablation.py run --model llada
<pinned python> experiments/gate2c_cap_ablation.py release               # immediately after generation
python experiments/gate2c_cap_ablation.py report --verdict <verdict.md>  # CPU scoring, stats, parity, privacy
```

## Notes

- The cohort, the Gate 2A-2 control records and the Gate 2A-2 `geo:2:disc=fast@95` parity reference are read-only inputs from `results/gate2a2_ruler_long_20261214/`.
- All runs are instrumented audit passes; no latency was timed (out of scope for D-078).
- The `dirty_tracked_files` lists in the receipts come from the shared `gate2a1_common.git_identity` helper, which drops the first character of the first path (for example `GENTS.md` stands for `AGENTS.md`). The dirty files are the user's local documentation edits and are not code paths used by this gate.
