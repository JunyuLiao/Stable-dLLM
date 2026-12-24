# Gate 2S-2 (D-066) exploration log

Chronological, including negative results, deviations, failures, retries and guard stops. Times are UTC on
2026-12-16. Lease hours are counted from the persistent H100 reservation start (10:10:01 UTC).

## Stage 0 (CPU + smoke)

- **Stage 0A.** Committed only the three Supervisor documents as `7247f31cb`. Pre-existing dirty files were left
  untouched.
- **Stage 0B, DG RULER 32K.** Rendering the Gate 2A-2 32K prompts with the Gemma tokenizer gives 27,899–32,972
  prompt tokens (median 32,228). These are RULER-nominal 32K prompts that the LLaDA tokenizer sized; they are served
  at `max_model_len` 131072. Zero SHA-256 overlap across 186 historical RULER sources (only the panel's own 13
  source files are excluded).
- **Stage 0B, DG RULER 128K. First attempt failed.** Under the Gemma tokenizer the Gate 2A-2 128K prompts exceed
  `131072 - cap - 512` (assertion). Per the handoff fallback, a DG-tokenized split `ruler128k_unseen_dg` was generated
  with RULER `prepare.py` (DG tokenizer, `max_seq_length` 129024, seeds `20261215 + 50000 + 1000 ti`, 5 samples per
  task, 13 tasks). It has 116,922–129,001 prompt tokens, a maximum prompt + cap + 512 of 129,549, and zero SHA-256
  overlap across 199 historical sources. Caveat: it reuses the Gate 2A-2 128K seeds, so needle values may coincide
  with items already exposed to LLaDA/SDAR. The prompts themselves differ, and DiffusionGemma has seen neither.
- **Stage 0B, GW-90K.** The attempt003 `gold.json` lacks the reserve rows, so the first read raised `KeyError`. The
  26 reserve token files actually come from preparation attempt002, so gold is now read from each token file's own
  preparation directory. ID commitment `f84fc6b6…` matches. Zero overlap with dev15/pilot12. Prompts are
  89,224–89,794 tokens.
- **Stage 0B, LongBench-v2 strat60.** 20/20/20 items, excluding the 6 calibration IDs, seeded `2026121601`,
  interleaved s/m/l. The clean-timing subset is the first 30 items (10/10/10). 28 items are middle-truncated.
- **Stage 0C.** Lease acquired at 10:10:01 (EXCLUSIVE_PROCESS + private MPS). The health monitor runs every 15 min.
- **Smoke (exposed gw-639 + a synthetic 129,001-token prompt).** All 16 cases passed.
  - In-house ResidentPagedFA4 arms: 0 nonfinite and 0 retries. Live resident-vs-legacy parity was 70/70 bitwise
    equal.
  - 128K SOTA VRAM: peak 59.6 GB, 0 OOM and 0 emulation retries on `allkept_exact`, `sparse_d@nom95`,
    `flashblock_sparsed@nom95`, `step_dllm@paper_d4`, `risa@paper_def`, `mage@paper_k1024_d5` and `blasst@cal95`.
  - `dense_layers=(5,)`: `dense_layer_calls` = 57 = N (49) + 4 × C (2), as expected.
  - Incident: the in-process public receipt writer refused the field name `input` after all cases had finished. The
    receipt was rebuilt from the numeric per-case log lines, and the field was renamed.
- **Budget finding before the freeze.** One 128K request costs about 7.7 s of native prefill (no prefix caching).
  On this host S1–S5 need about 19 GPU-h, against the handoff estimate of about 8 h and the 10.5 h hard release.
  The frozen protocol keeps strict priority order and pre-registers monotone item-boundary guards: Stage 2 at
  6.5 h, Stage 3 at 8.9 h, and Stage 5 only if Stage 4 finishes before 8.4 h. C2 is expected to FAIL.
- **Protocol frozen** at lease hour 0.198, committed as `ab484363e` before any unseen generation.

## Generation

- **P1 (FULL `dense_full_fix51994`)**, lease hours 0.20–1.10, complete. RULER 32K 130/130 (about 1.2 s per
  request, N 3–10). RULER 128K 65/65 (about 8.1 s per request, prefill-dominated). GW-90K 26/26 audit plus 26/26
  clean at 1755 MHz (14–181 s per request, including runaway items at T = 32768). Dense RULER 32K accuracy
  sanity check: 89.83 (equal-task average).
- **Synthetic Stage 4 debug run** (planted-stress maps, no records), 58 s: 0 timed captures/compiles, locked at
  1755 MHz, FA4 binding on.
- **P2 crash (failure retained).** At lease hour 1.163, on `dg_ruler32k` item 0, `sota:flashblock@tau2` hit a CUDA
  device-side assert (ScatterGather index out of bounds). The 17 arms that ran before it had finished item 0.
  - Reproduced twice on exposed/synthetic input: gw-639 tokens tiled to 32,000, run with `CUDA_LAUNCH_BLOCKING=1`.
    Those debug runs crashed before writing public receipts; only private logs remain.
  - Root cause: the frozen `gate1_15_sota.FlashBlock.call` passes its shared `[H, 1, L]` internal/external masks to
    `exact_attention` with the default `qblock = 128`. `expand_rows` then indexes row-block 1 of a 1-block mask
    whenever R > 128. The DiffusionGemma canvas has R = 256, while LLaDA/SDAR (R = 32) never hit this, so the bug was
    latent in Gate 1.15/2S-1.
  - Remedy: a shape-only external wrapper, `gate2s2_common.flashblock_dg_class` (`qblock = R`), with identical read
    sets, reuse rule, merge and accounting. A unit test shows it is bit-identical to the frozen class at R = 32 and
    equal to dense on call 1 at R = 256. Recorded in protocol addendum 001 and commit `f829a38a6`.
    `gate1_15_sota.py` is untouched.
  - The crashed process's 17 item-0 records are retained under
    `stage1_ruler32k/attempt001/failed_p2_piecewise_crash/` (crash receipt: `receipts/p2_piecewise/`).
  - P2 was relaunched as `p2b_piecewise` at lease hour 1.31 (build 133 s), with the same frozen jobs and guards.
    FlashBlock ran item 0 and item 1 without error.
- **Stage 1 complete** at lease hour 2.50: 22 arms × 130 items (`p2b_piecewise`: 2,730 requests over 1.14 h).
  `dense_piecewise == dense_full_fix51994` on 130/130. 0 nonfinite calls, 0 SOTA emulation allocation retries.
  - Observation: `sota:blasst@cal95` and `sota:blasst@paper_cal70` are identical at 32K. With L ≈ 33K, both
    `c95` and `c70` (48,148) exceed L, so λ = min(1, c/L) = 1 for both. They differ only at 128K, where
    λ70 ≈ 0.37.
  - Observation: `sota:flashblock@tau2` EffKV/call = 1.000 at 32K. RULER trajectories are short (N/C ≈ 2.4), and
    the cached prefix is reused only when fewer than τ = 2 canvas tokens changed, so it effectively never reuses.
- **Stage 2 started** at lease hour 2.50, about 173 s per item across 21 arms (128K prefill ≈ 7.7 s per request).
- **Stage 2 complete** at lease hour 5.95: 22 arms × 65 items (1,365 requests over 3.45 h). The pre-registered
  6.5 h guard did not trigger. `dense_piecewise == dense_full_fix51994` on 65/65. 0 nonfinite, 0 emulation retries.
- **Stage 3 started** at lease hour 5.95. Under the 1755 MHz lock, four clean warm-ups ran on exposed gw-639
  (1,024 tokens, discarded). Each item then runs 4 audit arms followed by 4 clean arms in counterbalanced order.
  - Early observation: at 90K the GLOBAL share of a full-model step is small. Audit S/N on item 0 was 35.0 ms
    (dense), 34.1 ms (`primal_b64`) and 32.7 ms (`primal_b128`). Sparse arms also change the trajectory length;
    for example, `primal_b64` ran away to T = 32768 where dense stopped at T = 14175.
- **Stage 3 complete** at lease hour 8.38 (`p2b_piecewise` exited rc 0 at 18:31:55Z). 26/26 items for every arm
  (4 audit + 4 clean), 0 discarded clean replays, 0 timed captures/compiles/retries. The 8.9 h guard did not
  trigger. Clean trajectories are identical to audit on 26/26 for all five clean arms, and
  `dense_piecewise` clean is identical to `dense_full` audit on 26/26.
  - Observation (direct live E2E): `primal_b64` has the lowest clean W/S, but mostly because its trajectories differ.
    N/C is 12.4 versus 20.6 for dense, so it makes fewer denoising calls per canvas. S/N is 30.7 ms versus 33.2 ms
    (FULL dense) and 38.7 ms (PIECEWISE dense).
- **Stage 4 complete** (`s4_e2e`, 56 s, lease hour 8.38): 1755 MHz lock, real maps from Stages 1, 3A and 2, 69 rows.
- **Stage 5 gate:** Stage 4 finished at 8.38 h, before the pre-registered 8.4 h limit, so Stage 5 started.
  - The frozen plan had no item guard on the Stage 5A jobs. Protocol addendum 002 adds the task's 9.5 h soft cutoff
    as an item-boundary guard to the two queued Stage 5A PIECEWISE jobs. The running Stage 5A FULL process is
    unchanged, and 5B keeps its frozen 9.15 h guard.
  - Stage 5A FULL was built in 145 s and runs at about 11 s per LBv2 request.
- **Stage 5A FULL complete** (`p4_full`, lease hours 8.39–8.80): `dense_full_fix51994` LBv2 audit 60/60. The
  clean30 pass under the 1755 MHz lock is identical to the audit on 30/30.
- **Stage 5A PIECEWISE guard-stopped** (`p4_piecewise`, built 8.85 h). The audit of allkept_fa4 / em:2 / geo@90 /
  geo@95 completed 41/60 items (164 requests); the 9.5 h item-boundary guard (addendum 002) fired at item 41
  (9.524 h).
  - The worker's soft cutoff then stopped the process before the 5A clean30 job and before Stage 5B (9 SOTA arms,
    9.15 h guard). Neither ran.
  - The LBv2 panel is therefore a partial, item-balanced 41/60 prefix with no in-house live timing. It is
    `previously_examined_stratified_60`, not a held-out confirmation.
  - One Triton JIT compile (`_select_tail`) occurred during this audit pass. It is an audit (untimed) pass; no clean
    pass compiled.
- **Release:** the queue emptied at 19:41:27Z.
  - `gpu_reservation.py release` at 19:41:53Z (lease hour 9.531). Holder restored Default compute mode;
    0 MiB, 0 compute apps, 0 uncorrected ECC (`gpu_release_verification.json`). Clocks reset with `-rgc`
    (rc 0; `clock_reset.json`).
  - Incident: the first `clock_reset` receipt write was refused by the public-key filter (a `raw` field). The
    reset itself had already run. The field was renamed `nvidia_smi_query` and the reset was re-run.
  - The release came 0.03 h past the 9.5 h soft cutoff, because the guard fired at the next item boundary, and
    0.97 h before the 10.5 h hard release. The lease held the H100 for 9.53 h, above the 6.5–8.5 GPU-h target.
- **Closeout:** `private_cache/` purged (1,005 files, 77 MB). Privacy scan: 0 findings in 112 public files.
  Frozen-path guard: `git diff` empty; only pre-existing untracked directories, none modified after the freeze.
  - Report fix: C1's FA4-binding check now covers the receipts whose records feed the panels. The crashed P2
    receipt, written by hand after the crash, carries no binding field; its records are retained but unused.
  - Mechanical result: C1 PASS, C2 FAIL (LBv2 41/60, Stage 5B not run), C3 FAIL (geo@95 is non-inferior only at
    32K), C4 FAIL (`primal_b128` live W/S CI crosses 1), C5 PASS.
