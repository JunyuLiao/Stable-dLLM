# Gate 2S-2 (D-066) — DiffusionGemma-26B-A4B unseen long-context paper-best fair-SOTA audit and live H100 E2E

Status: **complete with guard stops**. Mechanical go/no-go: **C1 PASS, C2 FAIL, C3 FAIL, C4 FAIL, C5 PASS**
(`final_report/attempt001/go_no_go.json`).

Run identity:

- Branch: `multi-models`.
- Protocol: `protocol/gate2s2_protocol.json`, frozen at lease hour 0.198 from commit `7247f31cb`. Two addenda:
  - `addendum_001_flashblock_dg.json`: FlashBlock DG shape fix.
  - `addendum_002_stage5_soft_cutoff.json`: 9.5 h guard on the Stage 5A jobs.
- Code: `ab484363e` and `f829a38a6`, plus the closeout commit.
- Hardware: one H100, `GPU-1ef41b0c…`, under the UUID lease plus EXCLUSIVE_PROCESS/MPS.
- Lease: 9.53 h (10:10:01Z–19:41:53Z). Release verified: Default mode, 0 MiB, 0 compute apps, 0 uncorrected ECC.
  Clocks reset.

## Scope and setup

- GLOBAL scope only: 5 GLOBAL layers (5, 11, 17, 23, 29), H = 16, H_kv = 2, D = 512.
- Native DG sampler is unchanged: canvas 256, 48 steps.
- Runtime: vLLM 0.30.0 overlay with `FA4_LOCAL_FIX=1` and `FIX_51994=1`.
- Dense headline reference: `dense_full_fix51994` (FULL CUDA graphs). Every other arm runs in one PIECEWISE process.
- Matched controls: `dense_piecewise`, `allkept_fa4` and `sota:allkept_exact`.
- SOTA methods are emulated with the frozen `gate1_15_sota` constructors in `CountedSotaRoute`.
  - `gate1_15_sota.py` is untouched.
  - FlashBlock runs through a shape-only DG wrapper (`qblock = R`; see "Incidents").

| panel | cohort | items | arms | status |
|---|---|---|---|---|
| `dg_ruler32k` | unseen RULER 32K | 130 / 130 | 22 | complete |
| `dg_ruler128k` | unseen RULER 128K | 65 / 65 | 22 | complete |
| `dg_gw90k` | unseen GraphWalks BFS 90K | 26 / 26 | 5 audit + 5 clean (1755 MHz) | complete |
| `dg_lbv2_strat60` | **previously examined** LBv2 strat60 | 41 / 60 | 5 | **guard-stopped**; no 5A clean of in-house arms; no 5B |

## Accuracy (paired vs `allkept_fa4`; RULER task-stratified bootstrap, 10,000 draws)

- **geo@95** (`geo:2:disc=fast@95`):
  - 32K: 91.54 vs 89.83, +1.71 pp [−0.69, +4.58]. **Non-inferior** at the −2 pp margin (Holm p 0.0016).
  - 128K: 85.41 vs 88.00, −2.59 pp [−7.15, +1.23]. **Not non-inferior** (Holm p 0.594).
- **geo@90**: −0.82 pp at 32K and +0.41 pp at 128K. Neither is non-inferior (Holm p 0.32; CIs cross −2 pp).
  Therefore **C3 FAILS** (it requires all 4 tests).
- **em:2**: +1.18 pp (32K), +1.41 pp (128K), not significant.
- **SOTA arms**, judged on the consumer-matched DiD vs geo@95:
  - At 32K, no SOTA arm is significantly better than geo@95. Significantly worse: `sparse_d@nom95`,
    `flashblock_sparsed@nom95`, `risa@nom95`, `mage@paper_k1024_d5`, `mage@paper_k512_d5` and
    `flashblock_sparsed@paper_r30`.
  - At 128K, `blasst@paper_cal70` has DiD +4.28 pp [−1.90, +11.21] and `mage@paper_k1024_d5` +2.97 pp
    [−2.15, +8.15]. Neither is significant. `risa@nom95`, `risa@paper_def` and `flashblock_sparsed@nom95` are
    significantly worse.
  - `sota:allkept_exact` (the exact SOTA consumer) is itself −1.6 pp vs `allkept_fa4` at both lengths, not
    significant.
- **GW-90K official set-F1** (n = 26; all CIs are wide):
  - dense 42.89
  - `primal_b64` 47.98 (+5.09 [−11.5, +21.4])
  - `primal_b128` 37.98 (−4.91)
  - `em2b_b128` 31.85 (−11.04)
- **LBv2** (partial 41/60, previously examined):
  - dense 46.34
  - em:2 53.66 (+7.32)
  - geo@90 36.59 (**−9.76 [−19.51, −2.44]**, a significant loss)
  - geo@95 39.02 (−7.32 [−19.5, +4.9])

## Efficiency

**EffKV/canvas, measured.** geo@95 is the lowest of all 22 arms at both RULER lengths: 0.41 at 32K and 0.46 at
128K, against 2.43 and 3.02 for dense. It is Pareto-undominated on EffKV and on Stage 4 ms. The best SOTA arms are
about 1.0–1.1 (MAGE, SparseD@nom95).

**Stage 4 same-FA4-backend 5-GLOBAL composition.** These numbers are composed from kernel timings at 1755 MHz,
using real first-refresh maps; they are not live measurements.

| cell | dense 5G ms/canvas | geo@95 5G ms/canvas | full-model ms/canvas, dense → geo@95 | best SOTA, full-model ms/canvas |
|---|---|---|---|---|
| 32K | 11.6 | 3.6 (3.20×) | 61.7 → 53.5 (1.15×) | blasst@cal95: 54.7 (1.13×) |
| 90K | 261.3 | 32.1 (8.14×) | 685.8 → 287.6 (2.38×) | n/a (in-house stand-ins only) |
| 128K | 54.0 | 11.6 (4.66×) | 116.0 → 70.1 (1.65×) | mage@paper_k1024: 79.3 (1.46×) |

- At 90K the geo@95 row uses `primal_b64` maps and GW N/C (12.4 vs 20.6 dense), so that speedup includes a
  trajectory (N/C) effect.
- EffKV vs composed 5G ms: Spearman 0.985 (32K) and 0.993 (128K). Against full-model ms it falls to 0.58 and 0.78,
  because the GLOBAL share of a step is small.

**Direct live GW-90K at B = 1, clean, 1755 MHz** (26 items; clean trajectories identical to audit on 26/26 for
every arm):

| arm | W mean (s) | S mean (s) | S/N (ms) | T mean |
|---|---|---|---|---|
| `dense_full_fix51994` | 45.39 | 41.04 | 33.23 | 14,962 |
| `dense_piecewise` | 52.19 | 47.83 | 38.73 | 14,962 |
| `primal_b64` | 31.37 | 27.01 | 30.74 | 17,765 |
| `primal_b128` | 33.41 | 29.05 | 30.29 | 16,065 |
| `em2b_b128` | 38.50 | 34.14 | 27.95 | 18,844 |

- `primal_b64` / dense_full W ratio: **0.691 [0.499, 0.959]**. `primal_b128` / dense_full W ratio: 0.736
  [0.507, 1.062]. Because the `primal_b128` CI crosses 1, **C4 FAILS**.
- Most of the live gain comes from **fewer denoising calls per canvas** (N/C 12.4 / 15.0 vs 20.6), not from cheaper
  steps. S/N against the FULL dense reference is only 0.91–0.93×. The PIECEWISE substrate itself costs +16.5% S/N
  versus FULL.

## Incidents and deviations (all retained)

1. **P2 crash, Stage 1 item 0.** `sota:flashblock@tau2` hit a CUDA device-side assert.
   - Cause: the frozen `FlashBlock.call` passes `[H,1,L]` masks with the default `qblock=128`, which indexes out of
     bounds at the DG canvas R = 256. LLaDA/SDAR use R = 32, so this was latent there.
   - Fix: a shape-only wrapper (addendum 001), bit-identical to the frozen class at R = 32 (unit test).
   - P2 was relaunched as `p2b_piecewise`. The crashed process's 17 item-0 records are retained under
     `stage1_ruler32k/attempt001/failed_p2_piecewise_crash/`.
2. **Stage 5 had no item guard.** The frozen Stage 5A jobs had none. Stage 5 started because Stage 4 finished at
   8.38 h, just under the 8.4 h start rule. Addendum 002 imposed the 9.5 h soft cutoff, which stopped 5A at item 41.
   5A clean (in-house arms) and 5B (9 SOTA arms) did not run, so **C2 FAILS**.
3. **Two RULER observations.**
   - `sota:flashblock@tau2` never reuses on DG RULER (EffKV/call = 1.000).
   - `blasst@cal95` and `blasst@paper_cal70` are identical at 32K, because λ = 1 for both when L < c.
4. **Budget.** The lease held 9.53 h. That is above the 6.5–8.5 GPU-h target and 0.03 h past the 9.5 h soft cutoff
   (the guard fired at an item boundary). It is 0.97 h before the hard release.

## Files

- `final_report/attempt001/`: master table (`master_dg_fair_sota_comparison.md`), `summary_tables.md`, per-panel
  CSVs, `paired_stats.json`, `effkv_vs_e2e_correlation.json`, `go_no_go.json`, release/clock/privacy/purge
  receipts, `exploration_log.md`.
- `stage*/attempt001/`: sanitized per-request records (no prompts, gold answers, token IDs or completions).
- `stage4_e2e/attempt001/dg_e2e.json`: Stage 4 data.
- `receipts/<process>/receipt.json`: per-process receipts.
- Private shards, scores, maps and logs stay in mode-0700 `private/` (gitignored).
