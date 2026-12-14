# Gate 2A-2 (D-062) exploration log

Chronological worker log for the unseen RULER 32K / 128K confirmation, the Fair SOTA Protocol and the LLaDA
LongBench-v2 503 / 503 completion. Times are UTC on 2026-12-14. "Lease h" is hours since the H100 lease started.
Everything here is public-safe: no prompts, needles, gold answers, token ids or completions.

## Stage 0A: Supervisor files

- Committed only the four Supervisor files locally (commit `7e6141641`). No byte inside `Global_Supervisor/` was edited
  afterwards. No `git add -A`, no push.

## Stage 0B: cohort generation, rendering and the 0-overlap proof (CPU, before the lease)

- Generated the cohorts with the official generator at `reference/RULER @ c3f5e3b4` (`scripts/data/prepare.py`,
  synthetic, base template, LLaDA2.2 HF tokenizer, validation subset), with official caps (niah 128, vt 30, cwe 120,
  fwe 50, qa 32):
  - RULER 32K: 13 tasks x 10, seeds 20261215 + 1000 ti, max_seq_length 32256;
  - RULER 128K: 13 tasks x 5, seeds 20311215 + 1000 ti, max_seq_length 130560.
  - Raw generator output stays in the mode-0700 `private/ruler_generated/`.
- **Fix 1 (privacy writer):** the first generation receipt named a field `context`. That is a forbidden public key in
  the Gate 2A-1 privacy list, so the public writer refused it. Renamed it `context_tokens` and rewrote only the
  receipt; the generated data did not change.
- Rendered both models' chat-templated prompts (label-free). Reference outputs go to a separate private gold file
  that is read only after the freeze.
  - The pre-registered item order is round-robin over the 13 tasks, so the first 16 items (the real-map items) cover
    every task.
  - Max prompt + cap: SDAR 32K 32,268 (+ block 32,448 <= 32,768); LLaDA 32K 32,226 (32,320); LLaDA 128K 130,528
    (130,624 <= 131,072). Zero truncation on every row.
- **Fix 2 (privacy writer):** the per-prior-cohort overlap counts used keys `prompt` / `ids`, which the writer also
  refused. Renamed them `prompt_hash_overlap` / `ids_hash_overlap`.
- 0-overlap proof (`stage0/disjointness_receipt.json`): `all_zero = true`.
  - Checked against 173 prior exposed RULER sources, all available: Gate 1.18 dev / cal cohorts, Gate 1.14 SDAR
    renders, the V19 4K manifests, the historical LLaDA2.2 128K / calibration sets, the DG / TraDo current-tile
    cohorts, and every `ruler_generated/**/validation.jsonl` outside this study.
  - 32K vs 128K: 0 prompt, 0 token-id and 0 generator-seed overlap.
  - 0 hits against the 30 sealed-inventory commitments.
- **Disclosure:** the sealed RULER 4K reserve uses the same seed family (20261215). It was never generated, and the
  sealed guard refuses every 4K / GW-45K-parents / GW-90K-BFS name. Because the context lengths differ, the rendered
  prompts cannot coincide. Whether an RNG-drawn needle value could coincide with a future 4K item is untestable
  without generating the reserve, which stays sealed.

## Stage 0C: code, tests, GPU parity and the freeze

- Code: `experiments/gate2a2_common.py`, `experiments/gate2a2_ruler_runner.py`, `experiments/gate2a2_report.py`,
  `tests/test_gate2a2_ruler.py` (commit `e6a1f4029`).
  - The runner re-points the inherited Gate 2A-1 harness classes (item-major shared prefill, Gate 3 kernels, SDAR
    `pin_rmsnorm()`, RoPE restore) at this study.
  - It adds exact `optional_tiles` / `refresh_opt_tiles` counters for the in-house arms, and SOTA native row counters
    from `gate1_15_sota.SotaRoute.summary()`.
- CPU unit tests: 32 passed (`stage0/unit_tests.json`).
- **BLASST c_90 disclosure:** the handoff quotes `c_90 = alpha * exp(beta * 0.90)` as approximately 6846.84 (SDAR) and
  3530.44 (LLaDA). The contract is the formula on the frozen full-precision fit, which gives 6859.81 (+0.19 %) and
  3531.38 (+0.03 %). The frozen protocol uses the formula values and records the quoted approximations next to them.
  The unit test accepts both within 0.3 %.
- **Read-only check:** Gate 2A-1 committed only its protocol, cohort manifest and final report. Its stage records
  (7,784 files) are untracked, so a plain `git status` of that directory is never empty.
  - The frozen-file check therefore uses `git diff HEAD` plus `git status --untracked-files=no` on every read-only
    path.
  - It also stores a lightweight tree snapshot (file count, bytes, newest mtime) of the Gate 2A-1 directory in the
    protocol. Closeout compares that snapshot again.
- H100 lease acquired at 02:28:56 (`scripts/gpu_reservation.py hold`, MPS + EXCLUSIVE_PROCESS; the GPU was idle,
  Default, 0 MiB, lock free).
- GPU parity on exposed RULER-32K dev (label-free), `stage0/gputest/{sdar,llada}_gputest.json`, both `passed`:
  - shared- vs fresh-prefill tokens identical; SDAR prefix K bitwise equal;
  - 3/3 repeated runs identical;
  - Gate 3 `fast_lse` lse max |diff| = 0.0, 0 keep-mismatched tiles over 144 (SDAR) / 220 (LLaDA) refresh events,
    tokens identical to the frozen Policy113;
  - all 21 arms ran with finite outputs and non-degenerate EffKV (controls exactly 1.000).
- Protocol frozen at 02:35:22 (lease 0.107 h; git `e6a1f4029`), before any unseen RULER item ran.

## Stage 0D: LLaDA LongBench-v2 503 / 503

- Ran the 7 unrun previously_examined items (cohort indices 388-394) x 6 in-house arms under the frozen Gate 2A-1
  protocol, into `stage0_lbv2_complete/attempt001/`. Done at lease 0.19 h. Gate 2A-1 files were read only.
- **Fix 3:** the inherited `public_record` scores with the bound study's judge. The LongBench gold is therefore
  withheld from it and scored with the Gate 2A-1 `pred.py` judge. The progress log prints only correctness, never
  the parsed letter.
- **Fix 4:** the first `lbv2-report` read the Stage 0D records from the stage root instead of `attempt001/`, giving
  n = 496. After fixing the path: 503 / 503 for every arm.
- Fair-EffKV re-tabulation caveat:
  - Gate 2A-1 kept only KV64-tile counts for its SOTA arms. Their EffKV is exact for BLASST and near-exact for SparseD /
    FlashBlock.
  - For MAGE / RISA / Step-dLLM it is a tile-granularity upper bound, and is labelled as such in the table.
  - The Gate 2A-2 RULER tables use native row counts.

## Stage 1: SDAR RULER 32K

- Launched at lease 0.30 h: 21 arms, item-major, record_items 16. About 40-110 s per item for all 21 arms.
- Completed at lease 3.43 h: 21 / 21 arms x 130 / 130 items (`final_complete.json` for every arm). Real keep maps of
  the first 16 items for `geo@90`, `geo@95` and `em:2` are in `private/real_maps/sdar_32k/`.
- Throughput was about 0.30 h per 13-item round (cwe / fwe items with long outputs dominate), slower than the 2.4 h
  planning estimate (3.1 h actual). No arm or item was dropped.
- Interim aggregates were checked only for health (non-degenerate scores and EffKV). Nothing was changed, since the
  protocol is frozen.

## Stage 2: LLaDA RULER 32K

- Launched at lease 3.43 h: 21 arms, item-major, record_items 16.
- Completed at lease 4.70 h: 21 / 21 arms x 130 / 130 items, about 0.12-0.145 h per 13-item round. Real maps are in
  `private/real_maps/llada_32k/`.
- **Operational slip (no data effect):** the background shell that was to chain-launch Stage 3 used
  `pgrep -f "run llada_ruler32k"` as its exit test. That pattern matched the waiter's own command line, so it never
  fired.
  - Detected at lease 4.92 h. The two waiter shells (mine) were stopped; no model process was touched.
  - Stage 3 was launched by hand at lease 4.93 h.
  - Cost: about 0.22 h of idle lease. All later waits test for the runner's Python process explicitly.

## Stage 3: LLaDA RULER 128K

- Launched at lease 4.93 h: 21 arms in tier order, record_items 16, with the pre-registered Tier 4 guard (limit
  8.75 h, seeds c_123 = 75 s, c_4 = 16 s). Initial projection: 4.93 + 65 x 91 s / 3600 = 6.57 h, so Tier 4 runs.
- Stage 1 / 2 primary outcomes (bootstrap, pre-registered):
  - SDAR 32K: `geo@90` -1.64 pp vs `allkept_fa4` (LB -5.01), `geo@95` -2.36 pp (LB -5.35). Non-inferiority at -2.0
    pp is not shown. `geo@95` is undominated on (accuracy, EffKV / canvas).
  - LLaDA 32K: `geo@90` +1.95 pp (LB +0.18), `geo@95` +1.76 pp (LB -0.87). Both are non-inferior; `geo@95` is
    undominated.
- Completed at lease 6.22 h: 21 / 21 arms x 65 / 65 items (Tier 4 included). The Tier 4 guard never fired: the
  running means settled near c_123 = 57 s and c_4 = 9 s, and the largest projected Stage 3 end was about 6.6 h
  against 8.75 h. Real maps are in `private/real_maps/llada_128k/`.
- Outcome: `geo@90` -1.85 pp vs `allkept_fa4` (N/C 4.34 vs 4.32); `geo@95` -3.03 pp (N/C 4.20). `geo@95` is
  undominated.

## Stage 4: clean timing

- Sequential chain (`private/stage4_chain.sh`), one GPU worker at a time, started at 08:42:03 UTC (lease 6.22 h).
  Order:
  1. Gate 3 E2E suite, SDAR {1, 4, 8} x 32K (real unseen maps, measured f / N/C);
  2. Gate 3 E2E suite, LLaDA {1, 4, 8} x 32K and {1, 4} x 128K, plus parity and native / pinned-MoE hygiene;
  3. live B = 1 timing for each of the three panels (16 items: 2 warm-up + 14 timed; the 6 in-house arms;
     audit = False; 1755 MHz lock).
- Stage 4 finished at 09:07:56 UTC (lease 6.65 h). Every step exited rc 0.
  - E2E suites: SDAR parity bitwise (logits and maps); LLaDA parity bitwise; hygiene native drift 4.5 %, pinned
    0.068 %. All configs complete.
  - Live timing: 14 / 14 timed outputs match the audit pass for every arm and panel.
- **Logging quirk (no data effect):** the chain's `STEP` markers went into each step's own log instead of the chain
  log, because of the redirection on the `step` call.

## Stage 5: closeout

- `-rgc` clock reset passed: rc 0, max SM 1980 MHz, idle samples no longer pinned at 1755 MHz.
- Released the H100 at 09:08:25 UTC: 6.658 GPU-h, Default compute mode, 0 MiB, 0 apps, 0 ECC.
- `go_no_go.json` (mechanical): C1 PASS, C2 FAIL, C3 PASS, C4 PASS, C5 PASS, overall NO-GO.
  - C2 fails only on the SDAR non-inferiority lower bound. SDAR completeness and the `geo@95` Pareto check both pass.
- Read-only check at closeout: `git diff HEAD` empty for every frozen path, and the Gate 2A-1 tree snapshot is identical
  to the freeze-time snapshot.
