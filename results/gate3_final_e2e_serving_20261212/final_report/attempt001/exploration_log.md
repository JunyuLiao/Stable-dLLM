# Gate 3 exploration log (`results/gate3_final_e2e_serving_20261212/`)

The log is chronological and in UTC on 2026-12-12. Debug and diagnostic directories are labelled as such and none of
them feed a headline number.

## Stage 0: provenance (CPU)

- Privacy scan of the Gate 1.18 code, tests, public report and governance docs gave 0 findings (official
  `gate1_16_common.scan_tree` rules). The host-path pattern in `AGENTS.md` was already in `HEAD` before Gate 3 and is
  not matched by the official scanner.
- Two local commits were made on `multi-models` and none was pushed:
  - `31d1e8e33` holds the Gate 1.18 code and tests (19 files).
  - `d3c12c23a` holds `AGENTS.md`, the `Global_Supervisor/` docs and the public Gate 1.18 report (25 files).
- The pre-existing dirty tracked docs (`HANDOFF.md`, `README.md`, `docs/DECISIONS.md`, `docs/RESULTS_LEDGER.md` and
  three results worker handoffs) and every unrelated untracked root file were left unstaged. `CLAUDE.md` is local-only
  and was not staged.
- `config.json` records `git rev-parse HEAD` = `d3c12c23a0cf59a555d20ff86f86df7828cee92a` once.
- Known non-defect: `tests/test_gate1_18_*::test_queue_budget_guard` fails after Stage 0. It snapshots the
  `Global_Supervisor/` text that the PI governance update changed after the Gate 1.18 Stage 0A snapshot. The Gate 1.18
  code is unchanged; the failure comes from the snapshot, not from a code regression.

## Lease and clocks

- One persistent MPS lease is held under `reservation/attempt001/` via `scripts/gpu_reservation.py`. It started at
  06:07:33Z with original compute mode DEFAULT. `private/` and `private_cache/` are mode 0700.
- Every timed block runs inside `gate3_stage1.locked_clocks`, which locks the SM clock with
  `sudo -n nvidia-smi -lgc 1755,1755` and always resets it with `-rgc` on exit. Each run's lock and reset receipts sit
  next to its result JSON.

## Stage 1: kernels (`experiments/gate3_kernels.py`, `experiments/gate3_stage1.py`)

- **fast_lse launch rows.** These are pure launch configurations of the frozen `_llada_fast_lse` kernel, with numerics
  frozen at split=0, deg=3.
  - The first pass used coarse tile bins. Some rows were not adopted, because one bin mixed lengths where the best
    configuration differs. That pass is kept under `stage1_kernels/attempt001/lse_pass1_coarse_bins/` as a diagnostic.
  - The second pass re-cut the bins per benched length (`lse/`).
  - A row is adopted only if, on every length of its bin, its output is bitwise equal (int32 view) to the frozen
    launch and its median ratio is below 0.98.
  - Unseen lengths are also bitwise equal, with 0 recompiles and 0 spills.
- **Fast selector commit.**
  - The first attempt was a broadcast commit. It was correct but slower than the frozen sort, so it was dropped.
  - Two bitwise-exact replacements were then built for the frozen sort/top-k commit of `select_principled`: a radix
    digit commit and a binary-search commit.
  - Adoption runs per (per-request units, bc, batch) and requires bitwise equality plus round-bootstrap CI hi < 1.0 on
    every benched instance. Otherwise the frozen `select_principled` is dispatched.
  - Parity: 1044 synthetic cases with 0 mismatches. In situ (real recorded RULER-32K selector inputs): SDAR 1728 and
    LLaDA 1600 calls with 0 keep-map mismatches.
  - A path bug in the in-situ lookup was found and fixed: the JSON counted the wrong directory once and was patched
    from the recorded in-situ files, then the code was corrected.
- **Crossover table.** 4K-128K for LLaDA and 4K-64K for SDAR at B = 1, 4, 8, at the locked clock and with each arm's
  observed refresh fraction f.

## Stage 2: DiffusionGemma (`experiments/gate3_dg_consumer.py`, `experiments/gate3_dg_e2e.py`)

- **ResidentPagedFA4.** The consumer uses static per-layer buffers, a fused Q pack, a resident page-list builder (one
  Triton program per unit) and a fused output / BOS-0 fold. During FA4 calls, a `PartialPool` shim makes the pinned FA4
  `_flash_attn_fwd` `torch.empty` calls hit pooled buffers.
- **Single-launch finding.** The LBNHC cache is non-combined (page 32, 32 sub-pages), so the inherited
  `consume_paged_fa4` issues one FA4 launch per KV group.
  - An `as_strided` alias that addresses both KV groups as one page table lets a single FA4 launch consume both groups.
    Out and LSE are bitwise identical to the grouped launch.
  - At 45K real, the grouped launch takes 397 µs and the single launch 237 µs.
  - More splits (s4 / s8, ~189 µs) are not bitwise (1 BF16 ulp), so the native split count was kept.
- **Debug runs** (not evidence):
  - `stage2_dg/attempt001/debug_bench_r1` failed at the rate lookup (a `str` arm was passed in place of the parsed arm).
  - `debug_bench_r2` predates the single-launch view, at a held speedup of about 1.04×.
- **Tier 1 (vLLM FULL for the sparse arms).** Investigated from 06:27 to 06:44Z, about 17 min of the 45-min budget.
  Four structural blockers were found in the pinned V2 model runner:
  - B1: FULL replays bypass the Python `FlashAttentionImpl.forward` hook. The FULL dense process's live counters show
    0 denoise-phase hook calls, against 110-220 prefill calls per request.
  - B2: `dispatch_cg_and_sync_dp` picks the graph before `prepare_inputs`. The DG commit-vs-denoise phase is a device
    tensor (`is_encoder_phase`) set inside `DiffusionGemmaModelState.prepare_inputs`, and commit and denoise are both
    256-token batches, so the dispatcher cannot tell held calls from refresh and commit calls.
  - B3: FA4 `num_splits` / `max_seqlen_k` are baked in at capture, while the native split count changes with context
    length inside a request.
  - B4: refresh runs the Python policy (discovery, selection, page build), which needs per-call mode switching inside
    one captured graph.
  - These are runner-architecture changes, not bugs fixable within the budget. **Decision: Tier 2.** The sparse arms
    and `dense_piecewise` / `allkept_fa4` run under `cudagraph_mode=PIECEWISE`, and `dense_full_fix51994` runs under
    FULL in its own process.
  - The FULL-vs-PIECEWISE step gap is reported transparently from `dense_full_fix51994` vs `dense_piecewise` S/N.
- **Synthetic parity (`bench/dg_parity_synthetic.json`).** 420 of 420 resident-vs-legacy cases are bitwise equal
  (max|diff| 0.0, min cosine 0.99999982), covering tile 0 dropped/kept, partial canvases and `L % 64 != 0`.
  - Held dynamic allocations per 10 calls: resident 0, EM@2B on the resident consumer 0, legacy 120.
- **Bench (`stage2_dg/attempt001/bench/`, locked 1755 MHz).**
  - Resident held vs legacy `consume_paged_fa4` held: 1.69-1.91× over every state (real GW-45K B=64: 1.795×).
  - 128K amortized 5-GLOBAL attention: 0.157× dense and 0.743× EM@2B at B=64; 0.198× dense and 0.729× EM@2B at
    B=128.

### Live serving (Tier 2)

- **Processes.** `serve_full` (06:44-07:00) ran `dense_full_fix51994` under FULL. `serve_piecewise` (07:02-07:44) ran
  every other arm under PIECEWISE.
- **Pass structure.** Each item ran its audit passes (`audit=True`, instrumentation) in random order, then the clean
  passes (`audit=False`, timing) in a fresh random order. A clean pass that compiled or captured was discarded and
  re-run: 1 in FULL (gw-605) and 1 in PIECEWISE (em2b_b256 at 90K). Kept clean passes have 0 captures and 0 compiles.
- **Live parity.** The legacy-vs-resident check ran on 2580 GLOBAL calls of the audit passes: 2580 bitwise equal,
  1644 with tile 0 dropped.
- **Trajectory replays (output hashes).**
  - Live Primal B=64 on GW-45K equals the Gate 1.13 full-verify outputs on 5 of 5 items (legacy consumer + frozen
    selector).
  - dense FULL == dense PIECEWISE == all-kept on 5 of 5 GW-45K items.
  - GW-90K dense FULL replays the exposed pilot on 3 of 3.
  - Every audited arm's audit pass and clean pass produce the same output (GW-45K em2b_b128, primal_b64 and
    primal_b128; GW-90K primal_b64 and primal_b128).
- **FULL-vs-PIECEWISE step gap.** On the same trajectories, dense PIECEWISE S/N is 30.82 ms and dense FULL is 25.59 ms
  (+20 %). This overhead applies to every sparse arm here (blockers B1-B4). On GW-45K, Primal's S/N equals dense
  PIECEWISE / all-kept (0.986×) but is 1.19× dense FULL.
- **Trajectory dependence of W.**
  - The sparse arms take far fewer denoising calls per canvas (Primal N/C ≈ 10 vs dense 17.5-25). On GW-45K, gw-630
    runs 36 calls dense but more than 900 calls (to the 32768-token cap) for every sparse arm, and gw-608 is the
    reverse.
  - Pooled W ratios are therefore driven mostly by N, and their item-bootstrap CIs at n=5 span 1.
  - S/N is an amortized per-step cost (AGENTS.md). It includes the per-canvas commit passes, so arms with lower N/C
    carry more commit cost per denoising call.
  - Accuracy was not re-scored in Gate 3. The Primal B=64 trajectories are bitwise replays of the scored Gate 1.13
    runs.

## Stage 3: SDAR / LLaDA (`experiments/gate3_e2e_suite.py`)

- **First SDAR smoke (`stage3_e2e/debug_smoke_sdar`, 2 rounds x 2, debug).** Parity and ragged passed. The 1x32K
  serving config failed with "no complete 36-layer first refresh events": the Gate 1.16 screen leaf recorded only 20
  map entries per request.
- **Fix.** The suite now reads the Gate 1.17 E2E frontier's leaves (`gate1_17_cond_topp_20261210/stage2_screen` and
  `stage2_matrix`). These are exposed RULER-32K maps with full 36-layer first events, and they are the source of
  Gate 1.17's SDAR 1x32K 1.024× EM@2B gap. Their f and N/C are identical to the Gate 1.16 leaves.
- **Second smoke (`debug_smoke_sdar2`, debug).** The 1x32K config completed.
- **Two fixes made before the first GPU run, by review:**
  - The serving-table refresh graphs re-pack the recorded or synthetic held map after the in-graph selection (the
    Gate 1.16 convention), so refresh replays never change what the held graphs read.
  - The parity consumers use the BOS phantom (`bos=True`) exactly as Primal does.
- **Full suites.**
  - `stage3_e2e/attempt001/suite_sdar.json` ran 07:46-07:51 and `suite_llada.json` ran 07:51-07:57. Both are complete
    with 0 failed configs, 21 rounds x 10 replays at 1755 MHz.
  - `time_ops` asserts 0 captures and 0 compiles in every timed block.
  - The LLaDA serving graphs use MoE routing pinned from an eager dense pass of the same inputs.
  - SDAR carries the RMSNorm pin, with a receipt.
- **Hygiene (8x32K synthetic).**
  - LLaDA pinned: maximum non-attention residual drift 0.032 % (limit 0.5 %).
  - LLaDA native: 4.6 %, logged; the sparse arms move tokens between experts, as in Gate 1.18.
  - SDAR native: 2.45 %, logged; it is not a C1 item and matches Gate 1.18's unexplained SDAR -1.4 to -2.1 %.
- **SDAR 128K crossover extension (`stage1_kernels/attempt001/crossover_sdar128k`, 07:57-07:58).** It completes the
  4K-128K table for SDAR, with the same method and the same Stage 1 adoption files read in place.
- **Ragged baseline.** The genuinely ragged dense baseline is the faster of per-length-group `SplitDenseFused` and
  one FA4 varlen call. The per-group SplitDenseFused won every time; FA4 varlen at D=128 / 32 query rows was 1.1-4.9×
  slower. No slot fell below the crossover L* (SDAR L* <= 4096; LLaDA 4401-7074), so the dense fallback was never used.

## Stage 4: closeout

- At 07:58:56Z, `-rgc` returned 0 and was verified: supported range 345..1980 MHz, max 1980, and 20 idle samples at
  1980 MHz, so the clock is no longer pinned to 1755.
- The lease was released at 07:58:57Z and verified: Default compute mode, 0 MiB, 0 clients, 0 ECC, original mode
  DEFAULT restored, 1.857 GPU-h (target 4.0-5.5, hard cap 7.5).
- Sealing audit (`gate3_common.sealed_untouched`): the public inventory is unchanged in Git; the GW-90K IDs served
  (gw-654 / gw-678 / gw-693) are exposed pilot rows with 0 overlap against the 26 untouched rows; no Gate 3 path
  carries a sealed marker; no Gate 3 source names the reserve manifest. No reserve file was opened.
- `git diff` shows no change to `experiments/gate1_11_kernels.py`, `experiments/gate1_13_kernels.py`,
  `Global_Supervisor/` or the sealed inventory.
