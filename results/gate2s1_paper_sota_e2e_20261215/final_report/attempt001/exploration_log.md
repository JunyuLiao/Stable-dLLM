# Gate 2S-1 exploration log (D-064)

Chronological record of every deviation, fix, blocker and judgement call. Times are UTC on 2026-12-15; lease hours
are counted from the lease start (07:01:10Z).

## Before the lease (CPU)

- **Budget.** Measured per-arm costs from Gates 2A-2 (RULER), 2A-1 (LongBench-v2) and 1.14 / 1.16 (HumanEval) sum to
  about 14 GPU-h for the full handoff scope, while the target is 6.5–8.5 GPU-h and the hard cap 10.5 h. The protocol
  therefore pre-registers a priority order (RULER Stage 1 → Stage 4A → 4B → LongBench-v2 → HumanEval) and monotone
  item guards (LLaDA LongBench-v2 stratified 100 until 7.25 h; HumanEval SDAR to the midpoint of the remaining window,
  LLaDA to 9.10 h). An incomplete panel fails C2 and is reported as such.
- **External wrapper.** `gate1_15_sota.py` stays read-only. `DensePrefixLayers(method, dense_layers=(0, 1))` in
  `gate2s1_common.py` returns `dense_result(ctx, "dense_layer")` for layers 0..1, so `Stats` counts every K / V row of
  those layer calls and increments `dense_layer_calls`. `CountedSotaRoute` subclasses `SotaRoute` and records the
  eligible rows of every dense layer call on the host, so the sparse-call-only native V-row keep fraction is exact.
- **HumanEval renders.** SDAR: the Gate 1.14 private render (digest asserted against the Gate 1.14 prompt-length
  audit). LLaDA: the official LLaDA2.2 chat template over the multi-model HumanEval prompts. The 164 problems are
  identical across models (asserted). One seeded execution order (2026121501) is shared by both models.

## Stage 0C (lease 0.00–0.21 h)

- **LLaDA smoke, attempt 1 failed** (`ImportError: cannot import name 'gate2a2_ruler_runner' from 'experiments'`):
  the inherited LLaDA harness swaps the `experiments` package, so a lazy import inside `make_route` failed after the
  harness was built. Fix: `bind()` pre-imports every lazily used module before the harness (the E2E suite does the
  same before the engine). The failed log is retained privately; the relaunch passed.
- **Smoke check too strict.** The receipt's `short_effkv_in_0_1` required EffKV <= 1 for every HumanEval arm.
  On LLaDA `em:2@50` measured 1.025 on the short HumanEval item: at short context the 2B budget keeps every tile and
  the charged discovery work (0.5 x refresh optional tiles) pushes the cost above dense. That is honest accounting,
  not an error (only SOTA EffKV = 0.5 K + 0.5 V row fractions is bounded by 1). The receipts are unchanged; the frozen
  protocol records both the receipt checks and the corrected rule (`stage0c.smoke`), and C1 uses the corrected rule.
- **Short-context dense equivalence seen at smoke.** On the HumanEval smoke item `mage@paper_k512_d2`,
  `risa@paper_def` and `risa@nom50` read (almost) every row (EffKV 0.997–1.000), as expected (k = 512 tokens and
  RISA's dense_below = 512 / protected sink + recent pages exceed the context).
- **Official kernels (4B) test** on 1x32K before the freeze: SparseD's flex-attention path and MAGE's Triton sparse
  forward run standalone from the shallow fetch; MAGE matches exact attention over its top-k + block keys to 5e-4
  (bf16). `flex_attention` without a block mask took 62 ms (it rebuilds a full mask each call), so the dense flex
  reference uses a precomputed all-blocks mask instead. FlashBlock's pinned repository (ae473916) contains only a
  FastAPI web demo and project page: no kernel to measure.
- **Public-writer refusals.** The public JSON writer refused the keys `outputs`, `completion` and `code` (forbidden
  privacy keys); they were renamed (`reported`, `coverage`, `source_files`) before any file was published.
- Protocol frozen 07:13:32Z (lease 0.20 h), before the first run binding.

## Stage 1 (RULER paper-best arms; lease 0.21–)

- Parity: bit-exact (`native_dense`, `sota:allkept_exact` vs Gate 2A-2 item 0) on sdar_ruler32k, llada_ruler32k and
  llada_ruler128k.
- sdar_ruler32k: 7 arms x 130 items in 1.42 h (07:13:41Z–08:38:46Z), against the 1.0–1.2 h estimate (harder items
  run to N = 41 calls). llada_ruler32k: 7 x 130 in 0.62 h.
- FlashBlock tau2 (the paper's cache-refresh threshold) re-computes dense on 23 % of SDAR and 73 % of LLaDA calls;
  its sparse calls read no optional prefix tile (p_sparse_opt = 0, timed as the mandatory-tile-only FoldedSparse step).
- Pre-flight check of the untested Stage 4A module (CPU only, while the GPU ran Stage 1): every `gate2s1_common`
  attribute resolves, every real-map directory holds 16 first-refresh events, all 27 timed arms resolve inputs on the
  three RULER panels, 28–31 step graphs per cell. k = 0 (one kept tile per unit) leaves FoldedSparse splits empty;
  that path was exercised on the GPU by the Gate 3 L* sweep (T = 16–64) and by the fold-pack unit test.
- llada_ruler128k: 7 x 65 in 0.90 h (09:15:53Z–10:09:48Z). All three RULER panels complete (28 arms each after the
  merge with Gate 2A-2's 21).

## Stage 4A (same-FA4-backend E2E, RULER cells; lease 3.14–3.34 h)

- SDAR 1/4/8 x 32K in 0.095 h and LLaDA 4/8 x 32K + 1/4 x 128K in 0.098 h: every cell complete, 27 timed arms per
  cell, 0 timed captures (Gate snapshot asserted equal around every timing loop), locked 1755 MHz then reset (rc 0),
  SDAR RMSNorm pin active, LLaDA MoE routing pinned (19 MoE layers) from an eager dense pass of the same inputs.
  p10–p90 spread of every step graph < 0.2 %.
- C3a (Spearman >= 0.85 on the 4 headline batched cells): SDAR 4x32K 0.910, 8x32K 0.925 pass; LLaDA 8x32K 0.775,
  4x128K 0.769 fail. On LLaDA the in-house arms' measured selection / refresh cost (geo@95 refresh step 14.9 ms vs
  dense 15.25 ms at 4x128K, f = 0.346) is real time that EffKV prices at 0.25 / 0.5 per optional tile, while the
  SOTA lower bounds are charged zero selection overhead: the EffKV ranking of in-house vs SOTA arms does not carry
  over one-to-one.
- C3b (geo@95 undominated on (accuracy, canvas_ms)): pass on every SDAR 32K and LLaDA 32K cell; fail at LLaDA
  4x128K (dominated by sota:mage@nom95: 87.33 vs 85.18 accuracy, 47.61 vs 48.29 ms canvas, 1.4 %) and at the
  non-headline 1x128K (mage@nom95, mage@nom90, sparse_d@nom90). The MAGE margin is far outside the timing noise.
  Its mechanism: MAGE anchors dense on 22.5 % of calls and its balanced-map sparse step (9.37 ms) is cheaper than
  Primal's real ragged held step (9.64 ms), while geo@95 refreshes on 34.6 % of calls at near-dense cost.
- Report-code fixes found by dry runs on partial data before any public write: `write_summary` and `evaluate`
  unpacked the `_missing` list as an (n, planned) pair; fixed.

## Stage 4B (official kernels; lease 3.34–3.35 h)

- 84 ops (6 geometries x 14 ops), 0 errors, locked 1755 MHz; MAGE's released Triton kernel matches exact attention
  over its key set to <= 5.6e-4 everywhere.
- SparseD's official flex path is 1.3–12.7x slower than our FoldedSparse at the same keep fraction and batch-flat up
  to B x NH <= 128 (one CTA per (batch, head) over the whole KV range for a 32-row query; no split-KV).
- MAGE's official kernel is 1.1–2.1x slower than ours at B <= 4 / 32K, but faster at B = 8 (0.91x @0.95 32K) and
  at 128K B >= 4 (0.91x @0.95, 0.95x @0.9 at 4x128K; 0.85x at 8x128K): there the same-backend canvas_ms is not a
  lower bound for MAGE's attention kernel. Post-hoc labelled sensitivity (sparse-call attention re-priced per
  layer): 4x128K mage@nom95 47.61 -> 47.14 ms (still dominates geo@95); 1x128K mage@nom90 no longer dominates
  (MAGE's kernel is slower at B = 1); no LLaDA 32K change (no MAGE arm reaches geo@95's 89.86 accuracy there).
- FlashBlock's pinned repository (ae473916) holds only a FastAPI web demo: no kernel to measure.

## Stage 2 (LongBench-v2; lease 3.35–6.37 h)

- sdar_lbv2: `native_dense` parity bit-exact vs Gate 2A-1; 11 arms x 116 in 0.65 h. The re-recorded
  `mage@nom95` reproduces Gate 2A-1's accuracy exactly (45.69) and now carries native-row accounting (EffKV / call
  0.208).
- llada_lbv2_strat100 (label `previously_examined_stratified_100`): `native_dense` parity bit-exact; 15 arms x 100
  in 2.37 h (no guard stop; the 7.25 h guard was not reached).
- LongBench-v2 E2E addendum ran (lease 6.37 h < 7.55 h): SDAR 4 / 8 x 32K and LLaDA 4 x 128K, 11 rounds, complete.

## Stage 3 (HumanEval; lease 6.43–)

- Item-major order (every arm on the same item before the next item), so a guard stop leaves a paired subset.
- The public `scores.jsonl` writer was changed (before any scoring ran) to drop the private cohort index `idx`;
  public HumanEval scores carry only the hashed item key, like every other public record.
- sdar_humaneval: pre-registered half-window guard (6.43 h start -> stop at 7.77 h) stopped before item 45: 16 arms x
  45 / 164 paired items (1.31 h). llada_humaneval: guard 9.10 h stopped before item 62: 16 arms x 62 / 164 paired
  items (1.37 h). Both panels are incomplete, so C2 fails as pre-registered; they are reported on the paired subset
  with that label.
- Scored on CPU after generation with the `scripts/v27_humaneval` sandbox (via `gate0_llada_suite_runner`).
- SDAR: the FP32 exact consumer alone moves pass@1 from 75.56 (`allkept_fa4`) to 80.00 (`sota:allkept_exact`)
  on the same 45 items, so raw in-house-vs-SOTA deltas mix consumer numerics with selection. A labelled secondary
  analysis was added to the report before the final run: each arm vs its consumer-matched all-kept control, and the
  paired difference-in-differences (SOTA - sota:allkept_exact) - (geo - allkept_fa4). It is not a criterion.

## Release (lease 9.11–9.15 h)

- Queue done at 9.109 h (16:07:43Z). LLaDA HumanEval scoring (CPU) started; with no further GPU work possible the
  H100 was released at once rather than after the CPU closeout: graceful `gpu_reservation.py release`, keeper
  exited after its MPS clients were gone, compute mode DEFAULT restored, released 16:10:14Z = 9.151 GPU-h
  (< 10.5 h hard cap; the 9.95 h watchdog never fired and exited on `released.json`).
- `-rgc` recorded (rc 0, max SM 1980 MHz, idle clocks unlocked); release verified: Default, 0 MiB, 0 compute apps,
  0 uncorrected ECC. No MPS client was ever SIGKILLed. The private health logger (one record per 15 min) was stopped
  by PID after the release.
