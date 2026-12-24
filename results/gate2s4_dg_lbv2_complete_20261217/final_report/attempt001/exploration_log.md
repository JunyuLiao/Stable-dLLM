# Gate 2S-4 exploration and incident log

Lease times are hours since acquisition at 2026-12-17T07:58:09Z. GPU: one H100, UUID-locked, EXCLUSIVE_PROCESS with a
private MPS server. Health monitor every 900 s; watchdog at 10.2 h.

| lease h | event |
|---|---|
| 0.00 | Lease acquired on an idle GPU (two idle samples). No groupmate job was present. |
| 0.00–0.07 | Stage 0C smoke. Item 0 bit-exact vs Gate 2S-2 Stage 5A for `allkept_fa4` and `geo@95` (N 153, C 9, T 1887). `flashblock@tau2` (`qblock=R` class) and `mage@paper_k1024_d5` (`DensePrefixLayers(5,)`) ran with 0 OOM and 0 nonfinite. |
| 0.07 | Protocol frozen: `protocol/gate2s4_protocol.json`. |
| 0.07–0.09 | Stage 4 code preflight, non-fatal, with placeholder SOTA schedules. Not reported. |
| 0.09–0.47 | Stage 1: items 41..59 for 4 in-house arms. 76/76 requests, 0 nonfinite, 0 retries. |
| 0.47–0.64 | Stage 2A FULL clean dense: 30/30 bit-exact vs Gate 2S-2. 1 discarded replay. |
| 0.64–1.17 | Stage 2B PIECEWISE clean, counterbalanced: 30/30 parity for each of 4 arms. 11 discarded replays. |
| 1.17–9.17 | Stage 3: SOTA9, item-major. Guard stop at item 57; items 0..56 complete. |
| 9.17 | Merge. |
| 9.17–9.18 | Stage 4: 5-GLOBAL E2E, 15 arms × 3 cells, 15 rounds × 10 repeats, 0 timed captures. |
| 9.18 | Clocks reset (`-rgc`), MPS clients exited gracefully, lease released and verified, health monitor stopped, private cache purged. |

## Decisions and incidents

- **Stage 3 guard stop (C2 fail).** The Stage 3 time estimate was made before launch from Gate 2S-2 per-arm timings.
  It projected ≈ 0.86 h per SOTA arm, about 7.75 h in total, which is above the handoff's 3.8–5.5 h range. The
  measured mean was ≈ 470–515 s per item across all 9 arms. Medium items that ran to the 8192 cap took up to
  1,340 s. At 9.166 h, item 57 was projected to end at 9.306 h, past 9.25 h, so the guard refused to start it.
  - Because the cohort is interleaved short / medium / long, the 57-item prefix is exactly 19 / 19 / 19.
  - The headline SOTA comparisons use these 57 common items. The dense and in-house arms are also reported on 60/60.
  - Items 57..59 were never generated for SOTA. No item was dropped after generation.
- **Discarded clean replays (12).** These happened on the first request of an arm at a new length regime: a Triton
  re-specialization or the `fused_moe_kernel` JIT fired inside the timed window. Per the frozen protocol, each request
  was discarded and replayed (at most 2 replays). Accepted records have 0 captures, 0 compiles and 0 retries, and every
  replay is bit-identical to its audit trajectory. Counts per arm are in `summary_tables.md`.
- **SOTA caching-allocator retries.** The untimed audit had 547 `num_alloc_retries` across 513 requests, under memory
  pressure from the FP32 emulation at long context. `empty_cache()` ran after each SOTA request. Peak allocation was
  ≈ 59.5 GB. There was no OOM and no nonfinite call, and the numerics are unaffected.
- **BLASST c70.** The value is alpha·exp(0.70·beta) = 48147.546 from the frozen Gate 1.15 DG constants, the same
  value Gate 2S-2 used. The handoff text quotes 48148.94; we kept the frozen value and recorded the discrepancy in
  the protocol.
- **Cap hits (T = 8192) on items 0..56.** Each SOTA arm had between 2 and 17 (`flashblock_sparsed` 17,
  `sparse_d` 9). The in-house Stage 1 items 41..59 had 0–3. These are native `length` stops and are scored as-is.
- **Stage 4 inputs.**
  - In-house arms use the Gate 2S-2 real first-refresh keep maps (16 per arm, items 0..15).
  - SOTA arms replay their measured Stage 3 schedules.
  - N/C and EffKV/canvas come from the merged records: 60 items for dense and in-house arms, 57 for SOTA arms.
- **Environment note.** `tests/test_gate2s4.py` passes (29/29) with the base interpreter. It fails to import torch
  when the vLLM overlay `PYTHONPATH` is exported into that interpreter, a Python 3.12 / 3.13 mismatch that does not
  affect the code.
