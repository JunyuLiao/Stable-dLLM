## 2026-12-30 — Gate 5 Stage 2, Lease 3B (D-120): LiveCodeBench has all nine DiffusionGemma arms, and Stage 2 is complete

Commit on `mpk/gate5-stage2-lease3b`, local and not pushed: the commit that adds this entry. It starts from `a3db3660a`; the runs used `d72227efb`.

Run facts:
- Host `mpk`, **3.63 GPU-h** (15.00 h with Lease 3; soft limit 5.0, hard limit 6.0). Release verified, privacy scan 0 findings, frozen files unchanged, sealed reserves not opened (derived from the records of all 71 processes of both leases). No subsampling, no timing.
- **Both hosts give the same answers:** before the first arm, `mpk` repeated 10 dense and 2 SparseD requests of host 126, and all 12 matched exactly.

Conclusion:
- **LiveCodeBench v6 (175) does not separate the methods.** None of the 14 comparisons is resolved. RISA and BLASST solve 65.71%, FlashBlock 64.57%, dense and our 50% arm 63.43%, SparseD and Step-dLLM 62.86%, our 75% arm 62.29%, MAGE 59.43%.
- **No accuracy lead for Stable-dLLM here, but fewer reads.** Reads per canvas in dense steps: 4.80 (our 75% arm, the least of all nine) and 8.19 (50%), RISA 9.04, dense 14.79.
- **Rounding alone moves this panel.** FlashBlock never reused a result, so it computes dense attention with other rounding, and still changes the outcome of 24 of 175 problems.
- **Stage 2 has 148 of 148 accuracy cells and all timing cells.** The planning documents say 155, but their own numbers per lease (92, 19, 37) add up to 148.

Done: `results/gate5_stage2_official_eval_20261228/final_report/lease3b_attempt001/` (`summary.md`, tables, audits, `stage2_master_index.json`, which lists every Stage 2 report folder and the 1755 MHz timing files).

Running: nothing. GPU released.

Next (for the PI):
1. Merge this branch, and correct 155 to 148 in the planning documents.
2. Start Gate 4C from `stage2_master_index.json`.
3. In the paper, show reads next to accuracy for LiveCodeBench, and say that RISA and BLASST score higher and that no difference is resolved.

---

## 2026-12-29 — Gate 5 Stage 2, Lease 3 (D-117): DiffusionGemma's RULER panels and the timing suite are complete; four published LiveCodeBench arms are missing

Commit on `multi-models`, local and not pushed: the commit that adds this entry. It starts from `4235a31f7`.

Run facts:
- Host 126, **11.37 GPU-h** (soft limit 11.5, hard limit 12.5). Release verified, privacy scan 0 findings, frozen files unchanged, sealed reserves not opened (derived from the records of all processes). No subsampling.

Conclusion:
- **DiffusionGemma, RULER-32K / 128K:** the 95% arm scores 90.77 / 90.27, dense 89.83 / 90.31, best published arm 90.17 / 90.50 (FlashBlock, which saves nothing here). Time per canvas, replayed steps with vLLM's layers: 1.25x / 1.80x faster than dense; the fastest published arm, BLASST, reaches 1.15x / 1.49x.
- **LiveCodeBench v6 (175):** dense 63.43, Stable-dLLM 63.43 (50%) and 62.29 (75%), SparseD 62.86, MAGE 59.43; nothing is resolved. Our arms read less, but did not run faster than dense in the accuracy runs.
- **Live speedup of the 95% arm at equal steps:** SDAR 1.32x at 8x32K and 1.45x at 4x64K; LLaDA 1.17x at 8x32K, 1.39x at 8x64K and 1.37x at 4x128K; DiffusionGemma 1.16x at 32K and 1.52x at 128K.
- **Failed check:** `k_min = 1536` does not stay above 1.00x at 8K in live decodes (SDAR 0.97x, LLaDA 0.96x). Stage 1B's 1.037x and 1.003x were replayed times.
- **ERR-001 closed:** the 95% arms really skip 94.9% to 95.0% live from 32K on.

Done: `results/gate5_stage2_official_eval_20261228/final_report/lease3_attempt001/` (`summary.md`, tables, audits, `final_complete.json`).

Running: nothing from this lease. GPU released.

Next (for the PI):
1. Decide whether to run Step-dLLM, FlashBlock, RISA and BLASST on DiffusionGemma LiveCodeBench: about 0.8 to 1.0 GPU-h each, going by SparseD and MAGE. `resume_state.json` in the study folder lists them; finished arms are skipped.
2. Decide what to do below 16K: a dense fallback for short prompts would avoid the 3% to 4% loss at 8K.
3. Use this lease's live numbers wherever the paper still has Gate 2J or 2K live numbers.

---

## 2026-12-29 — Gate 5 Stage 2, Lease 2 complete (D-114, accepted in D-118): DiffusionGemma on MATH-500 and LongBench-v1

Commit `7b9997df6` on `mpk/gate5-stage2-lease2`, merged into `multi-models` as `a3db3660a`. This entry was added with Lease 3B, because the merge came after the last ledger update.

Run facts:
- Host `mpk`, **13.27 GPU-h**. 19 arms, 45,250 scored answers, no subsampling. Release verified, privacy scan 0 findings. No timing was measured.

Conclusion:
- **LongBench-v1 (3,750 items, 16 tasks):** the 95%, 90% and 85% arms score 48.43, 48.53 and 48.52, dense 47.78. All three differences to dense are resolved (+0.66 to +0.75 pp).
- **The gain comes from the two code tasks**, where our arms start less often with a chat preamble that the metric scores 0 (repobench-p: 21.6% to 23.4% zero scores, dense 35.2%). On the other 14 tasks the 95% arm equals dense (48.24 against 48.27). It is no evidence of better coding.
- **Against the published arms:** 15 of 18 comparisons are resolved for Stable-dLLM, none against it. The three open ones are all against BLASST (48.35), which reads 2.1 to 2.5 times as much per canvas.
- **MATH-500 (500):** dense 95.20, our 50% arm 95.00; nothing is resolved. SparseD and FlashBlock score 95.80, and MAGE (94.60) reads less per canvas (4.34 against 5.71).

Done: `results/gate5_stage2_official_eval_20261228/final_report/lease2_attempt001/`.

---

## 2026-12-28 — Gate 5 Stage 2, Lease 1 complete (D-112): SDAR-8B and LLaDA2.2-mini on eight official panels; three clean leads, five flagged

Commit `4235a31f7` on `multi-models`, local and not pushed.

Run facts:
- Host 126, **7.68 GPU-h**. Release verified, privacy scan 0 findings. All eight panels complete, no subsampling. No timing was measured.

Conclusion:
- **LongBench-v1 (3,750 items), the most precise test:** the 95% arm differs from dense by +0.28 pp on LLaDA (95% interval -0.21 to +0.78) and by -0.48 pp on SDAR (-1.00 to +0.04), at 0.29 and 0.28 of dense decoding's reads per step. Its realized skip is 0.78 to 0.79, because the 1,536-token minimum keeps more on short prompts.
- **LLaDA RULER-32K / 128K:** best Stable-dLLM arm 91.09 / 89.10, dense 89.91 / 87.18, best published arm 89.81 / 87.38.
- **SDAR RULER-32K:** the 90% and 95% arms are 3.9 and 3.7 pp below dense, over the 2 pp limit set in advance (not resolved with 130 items).
- **MATH-500 and LiveCodeBench:** Stable-dLLM at 50% is on par with dense at best; some published arms score higher or read less.
- 52 of 147 paired comparisons are resolved for Stable-dLLM after Holm, none against it. The three Stable-dLLM arms are close relatives, so these are not 52 independent findings.

Done: `results/gate5_stage2_official_eval_20261228/final_report/lease1_attempt001/`.

---

## 2026-12-27 — Gate 5 Stage 1B complete (D-108, D-110): the Stage 2 settings are frozen

Commit `bbee47571` on `multi-models`, local and not pushed. Development splits only; none of its numbers is an official result.

Run facts:
- Host `mpk`, **2.55 GPU-h**, next to an idle resident container, all compared arms in the same mode. Clean release, 0 frozen files changed, privacy scan 0 findings.

Conclusion:
- **The Stage 1A engine keeps accuracy.** SDAR at batch 8 is 0.47 pp below the one-request path on average over the arms. DiffusionGemma `FULL` and `PIECEWISE` with vLLM's layers gave the same 40 of 40 outputs.
- **Minimum of 1,536 kept tokens (`k_min`) on long-context panels, 0 on math and code.** It costs nothing from 32K on, stays above 1.00x at 8K in replayed times (not in live decodes, see Lease 3), and cuts SDAR's LongBench loss at 95% from 3.49 to 1.47 pp.
- **Prompt formats:** DiffusionGemma `chat_no_prefill`, LLaDA `official_lb`, SDAR `all_chat`.
- **Unchanged after a test:** BOS folding stays unconditional; every request refreshes on its own schedule (synchronizing a batch gained at most 6.1% on SDAR and cost 2.7 pp there).

Done: `results/gate5_stage1b_dev_freeze_20261227/final_report/attempt001/` (`summary.md`, `stage2_frozen_spec.json`).

---

## 2026-12-26 — Gate 5 Stage 1A complete (D-106): every pass of all three models is faster, Stable-dLLM gains more over dense, and Stage 2 falls from 386 to 28.4 GPU-h

Commits on `multi-models`, local and not pushed: `31b0609b0` through the commit that adds this entry.

Run facts:
- H100: **16.47 GPU-h** in eleven leases, below the cap of 18; the first nine ended early after faults of our own unfinished kernels, the tenth after a fault of a diagnosis script. Release verified (Default, 0 MiB, 0%, 0 apps, 0 ECC, clocks reset). Privacy scan 0 findings; frozen code unchanged; AIME26, RULER-4K and the GW-45K parents not opened.
- Nothing was scored or tuned. Tests: 30 passed, 94 deselected on CPU; 94 passed, 30 deselected on the GPU.

Conclusion:
- **Dense passes:** SDAR 1.2–1.5x, LLaDA 1.4–2.5x, DiffusionGemma 1.1–1.3x faster than the fastest earlier code; the same kernels serve Stable-dLLM.
- **Stable-dLLM over dense at equal steps, 8x32K:** SDAR 1.38x → 1.59x, LLaDA 1.15x → 1.22x. At batch 1 it stays near 1 (1.07x and 1.01x).
- **Live, SDAR 8x32K gains only 1.22x**, because the requests of a batch refresh in different passes and end at different times. LLaDA reaches 1.18x live.
- **DiffusionGemma** runs in vLLM's `FULL` graphs with the same outputs as in `PIECEWISE`, also for vLLM's own dense path; L* = 3,046 cached tokens, 1.45x at 45K, 2.15x at 128K per step.
- **Official kernels:** ours is faster than MAGE and SparseD in 54 of 54 cells with real tile overlap, but only in 27 of 54 with fully independent maps.
- **Not reached:** the memory limit in the refresh scan (at most 64%), 2.0 separate passes for the fused pass (1.44–1.77), and LLaDA's logit cosine of 0.999 against the old path.
- **Correction:** the live runs of Gates 2J and 2K at batch 4 and 8 skipped about 90.6%, not 95%.

Done: `results/gate5_stage1a_kernel_opt_20261225/final_report/attempt001/` (`summary.md`, `exploration_log.md`, five CSV tables, `parity_verification.json`, `stage2_cost_projection.json`, `receipt.json`, `final_complete.json`).

Running: nothing from this gate. GPU released.

Next (for the PI):
1. Freeze this stack, then Stage 1B. If a timing run crashes, stop its clock recorder by hand: it comes from the frozen `gate2i_clockcheck.py` and keeps running. The first use rebuilds the native library (nvcc 13.1), because `private_cache/` was deleted.
2. Decide whether the requests of a batch should refresh together. It could bring live batches closer to the composed speedups, but it changes when tiles are selected.
3. Decide whether DiffusionGemma's published methods need a compiled runner: they are 12.6 of the 28.4 projected hours.
4. Correct the 95% label of the batch 4 and 8 live runs wherever the paper uses Gate 2J or 2K live numbers.

---

## 2026-12-24 — Gate 5 Stage 0 complete (D-104): datasets and scorers work; answers are too short for a long-decoding speedup; the full Stage 1 grid costs about 386 GPU-h

Commits on `multi-models`, local and not pushed: `1d989edf6`, `338da7518`, and the commit that adds this entry.

Run facts:
- H100 lease 21:16Z to 22:49Z, **1.54 GPU-h**. Release verified (Default, 0 MiB, 0%, 0 apps, 0 ECC). Privacy scan 0 findings; frozen files unchanged; AIME26, RULER-4K and the GW-45K parents not opened.
- Dense only, nothing tuned. 25 MATH-500, 15 LiveCodeBench, 10 AIME (5 on LLaDA) and 16 LongBench v1 items per model: floor checks, not results.

Conclusion:
- **Dense accuracy (MATH / AIME / LiveCodeBench):** SDAR 64 / 0 / 7%, LLaDA 80 / 40 / 33%, DiffusionGemma 92 / 90 / 67%.
- **SDAR has no thinking mode.** Median answers on MATH-500 are 464 (SDAR), 511 (LLaDA) and 1,239 (DiffusionGemma) tokens, so these panels measure accuracy, not speed.
- **LiveCodeBench counts:** 454 problems from 2024-08 to 2025-04, as 279 (up to 2025-01-04) plus 175. The handoff called the 175 the whole window.
- **Stage 1 cost:** 385.5 GPU-h for 10 arms on every item with today's runners; 154.2 with baselines on subsets. LLaDA is two thirds.

Done: `results/gate5_stage0_feasibility_20261224/final_report/attempt001/` (`summary.md`, `stage1_recommendation.md`, `cost_projection.json`, `receipt.json`, `final_complete.json`).

Running: nothing from this gate. GPU released.

Next (PI Checkpoint 0): accept or reject baselines on subsets; AIME on DiffusionGemma only; LiveCodeBench 175 without SDAR; the LongBench prompt format for five tasks. Recommended first step in Stage 1: dense and
Stable-dLLM on the compiled runtime.

---

## 2026-12-24 — Gate 2K complete (D-099): fusion rule and head cap kept; threshold theorem, "beta = 1/2 optimal" and drift predictor dropped

Commits on `multi-models`, all local and not pushed: `6678ff0df` through the commit that adds this entry.

Run facts:
- H100 lease 2026-12-24T00:04Z to 06:43Z, **6.64 GPU-h**. Release verified (Default, 0 MiB, 0%, 0 apps, 0 ECC, clocks reset). Privacy scan 0 findings; frozen code unchanged;
  AIME26, RULER-4K and the GW-45K parents not opened. Production method unchanged.
- **Incident:** on 2026-12-23 my unit tests opened the GPU and `dyh`'s guard stopped four of their runs. Receipt in `receipts/peer_interruption_20261223.json`.

Conclusion:
- **Keep C1:** fusion speeds up attention only while query heads per KV head times block size is below a fitted limit (27 of 30 cells within 20%).
- **Keep C4:** a cap above twice the average budget raises the mean head error by 3.6-6.7%. It lowers the worst single-head error on SDAR; say so.
- **Kill C2, C3, C5 drift:** the measurements do not support them. Use per-model rejection curves for Figure 1b.
- **Ada-KV-style ranking is a tie on accuracy** (130 items: SDAR -0.4 [-4.0, +3.4], LLaDA -1.7 [-4.2, +0.4] against ours). Do not claim an advantage.
- **FP8 keys cost no accuracy** against exact keys with the final allocator (130 items per model).
- **SDAR code:** the loss against dense is 11.0 points at 95% skip, 7.5 at 90% and 1.2 [-4.7, +7.5] at 85%.
- **Live timing:** the old LLaDA 14-18% gap was a benchmark bug; live time is now 0.98-1.06 of composed time (27 of 30 cells inside the strict bar).

Done: `results/gate2k_paper_hardening_20261223/final_report/attempt001/` (`summary.md` with include/drop instructions, `verdicts.json`, `receipt.json`, `final_complete.json`).

Running: nothing. GPU released.

Next (Supervisor decision): audit the verdicts, then Gate 4C edits the paper. Open choices: whether SDAR code is reported at 85% skip, and how prominent the Ada-KV tie is.

---

## 2026-12-22 — Gate 2J complete (D-094): the block transition is accuracy-neutral against `fix@95` on longer outputs; kernel tuning adds little; 95% sparsity hurts SDAR code

Commits on `multi-models`, all local and not pushed: Supervisor docs `551762a57`; protocol `09e80d5ed`; Stage 1 lock `02c4eaa94`; Stage 2 `4e13e376c`; final report and this entry in the commit that adds this entry.

Run facts:
- H100 lease `2026-12-22T09:39:40Z` to `19:38Z`, **9.98 GPU-h**: past the 9.5 h soft cutoff, inside the 10.5 h hard limit. The GPU sat idle for the last 52 minutes because the worker was slow to act on the final job. Release verified (Default, 0 MiB, 0%, 0 apps, 0 ECC), clocks reset, `private_cache/` purged.
- 22/22 unit tests pass; frozen files unchanged. RULER 4K and AIME26 were not opened. GW-45K parents were not run; their entries sit in the shared files that the GW-90K loader reads, and were discarded.

Conclusion:
- **Locked method (unchanged):** `a4b:c2:r4` on SDAR / LLaDA, `a2:carry:r4` on DiffusionGemma. Refresh periods 6 and 8 failed the pre-registered rule.
- **Unseen accuracy against `fix@95`:** +0.07 [-0.39, +0.60] over 5 panels at 95% sparsity (588 questions). HumanEval at 50%: +0.20 [-2.64, +3.05] over 3 models. No detectable difference, not proof of equivalence.
- **Against dense, SDAR loses on LongBench v1:** -4.75 [-8.21, -1.45], all of it on code (-10.98 [-18.94, -3.46]). `fix@95` loses the same amount, so the cause is the sparsity level. LLaDA's +9.31 on code is mostly an answer-format effect; do not claim it.
- **Speed at equal step counts:** 1.02-1.07x over `fix@95` on SDAR and 1.03-1.09x on LLaDA. Over the best dense arm on summarization: up to 1.55x (SDAR 4x64K) and 1.36x (LLaDA 4x128K). The fused pass is 1.5-1.8x faster than separate Commit + Step 0.
- **Kernel tuning:** 1.3-1.9% of decode time on SDAR, 0.4-1.0% on LLaDA, about 0.1% on DiffusionGemma GLOBAL attention.
- **Live GW-90K parents (30 matched questions):** 1.48x [1.37, 1.59] over dense, of which only 1.15x is cheaper steps; 1.007x [0.994, 1.019] over `fix@95`. Every arm scored 0, so this is a speed result only.
- **Correction to Gate 2S-1 (SDAR 8x32K):** `fix@95` is 1.46x per step over dense, not 1.54x, once the clock is held at 1755 MHz.

Needs Supervisor review: the frozen BF16 full-step parity bar was missed (`protocol/gate2j_amendment001.json`; the cause is matrix-size rounding, shown by a control), and GW-90K switched to timed passes only after 7 questions (`gate2j_amendment002.json`).

Done: `results/gate2j_fusion_opt_confirm_20261222/final_report/attempt001/` (`summary.md`, four CSVs, `receipt.json`, `privacy_scan.json`, `gpu_release_verification.json`, `final_complete.json`).

Running: nothing. GPU released.

Next (Supervisor decision): how the paper treats SDAR code at 95% sparsity (a lower sparsity level or a stated limit), and whether the transition stays a small contribution given its 2-9% gain.

---

## 2026-12-22 — Gate 2I closed (D-092): inter-block transition confirmed as a small, accuracy-neutral add-on; drift-triggered refresh rejected

Commits on `multi-models`, all local and not pushed: code and analysis through `379e81a01`; results and this entry in the commit that adds this entry.

Run facts:
- H100 lease `2026-12-21T20:54:47Z` to `2026-12-22T05:36:40Z`, **8.70 GPU-h**. Release verified (Default, 0 MiB, 0%, 0 apps, 0 ECC), all 14 clock locks reset, `private_cache/` purged. 23/23 unit tests pass; privacy scan 0 findings; frozen files unchanged; sealed reserves not opened.

Conclusion:
- **Locked method:** inter-block transition + refresh every 4 steps (`a4b:c2:r4` on SDAR / LLaDA, `a2:carry:r4` on DiffusionGemma). The pre-registered rule rejected drift refresh on cost (4.7% above `r4`, limit 1%).
- **Unseen accuracy:** against `fix@95`, +0.47 [-1.69, +2.62] over 7 panels without GW-90K; against dense, -0.53 [-2.83, +1.81]. No detectable difference, not proof of equivalence. GW-90K alone is +23.26 [+4.05, +42.89] on 26 items; do not headline it.
- **Decode speed against `fix@95`:** SDAR 1.01-1.03x (intervals include 1), LLaDA 1.04-1.07x (clear only at 4x128K), DiffusionGemma GLOBAL attention 1.16-1.19x on RULER. Against dense: up to 1.42x SDAR and 1.38x LLaDA (full model).
- **Live GW-90K wall clock:** 33.6 s per request against 29.5 s for `fix@95` and 45.4 s for dense (1.35x [0.85, 2.09]). Not faster than `fix@95`.
- **Drift refresh:** beats `r4` on the LLaDA panels (+2.04 [+0.42, +4.04]), trails it on SDAR (-2.26 [-4.71, +0.12]) and DiffusionGemma. No single threshold suits all three.
- **Timing caveat for every gate:** the 700 W limit pulls the GPU below the 1755 MHz lock in short bursts. On SDAR 8x32K this inflated dense, and the speedup, by about 4%. Gate 2I reports corrected numbers; earlier SDAR 8x32K numbers probably have the same bias and were not re-measured.

Incomplete: LLaDA LongBench-v2 `unseen_108` (49 of 108 items, excluded from pooling); LLaDA `strat100` not run (7.8 h limit).

Done: `results/gate2i_dynamic_refresh_confirm_20261221/final_report/attempt001/` (`summary.md`, four stage CSVs, `receipt.json`, `privacy_scan.json`, `gpu_release_verification.json`, `final_complete.json`).

Running: nothing. GPU released.

Next (supervisor decision): whether to keep the transition as a minor contribution, repeat GW-90K with more questions or seeds, and re-measure earlier SDAR 8x32K dense timings.

---

## 2026-12-21 — Gate 2H closed: Path A dynamic refresh & commit-coupled block transitions (D-090) — two strong Contribution 3 building blocks (`A4b:c2` + `A1-mmean`) ready for Gate 2I

Commits on `multi-models`, all local and not pushed:
- Supervisor docs (D-088 Gate 2G closeout, D-089 Path A proposal, D-090 Gate 2H handoff): `d8b137f18`.
- Runners, kernels, policies, tests, frozen protocol, sanitized public records, final report, and this entry: the commit that adds this entry.

Run facts:
- One persistent H100 MPS lease, `2026-12-21T08:28:00Z` to `17:45:24Z`, **9.29 GPU-h** (inside `8.0–9.5 h` target, well below `10.5 h` hard cap). Release verified (`Default`, `0 MiB`, `0%`, `0` compute apps, `0` ECC); all 7 locked-clock `1755 MHz` timing blocks reset via `-rgc` rc 0; `private_cache/` purged.
- Exposed dev cohorts ONLY (10 cohorts, 293 items: SDAR LongBench-v1/RULER-16K/32K, LLaDA LongBench-v1/v2/RULER-16K/32K, DG LongBench-v1/v2/GraphWalks-45K). Sealed inventory and unseen Gate 2 confirmation splits never opened.
- Bit-exact `fix@95` smoke parity vs Gate 2E (`stage1/attempt002`) verified on all 3 models (SDAR RMSNorm pin active; DG `FIX_51994=1`). 10/10 CPU unit tests pass. Privacy scan: **0 findings**. Frozen kernels, prior `results/gate2*`, and `Global_Supervisor/` unchanged after `d8b137f18`.

Conclusion (exploratory exposed-dev study; no unseen confirmation claim):
- **Phase 1 (mechanistic audit + 1755 MHz microbenches):**
  - Zero-KV-read diagonal query-drift logit bound (`dz_std`, `O(D)` state, `< 14 µs/layer`) beats V31 `unmasked_frac` across all 3 models (AUROC `0.77 / 0.76–0.82 / 0.99` vs `0.60 / 0.65 / 0.78`) and matches full key covariance `dz_cov` within `0.001` `dRmax`.
  - Hopper-wave-aware chunk sizing (`predicated_lse_launch`) breaks the flat SM-under-occupancy wall and scales `fast_lse_predicated` `3.1–3.2×` faster at 25% active KV heads (`46.7 / 44.7 µs` vs `145.4 / 144.7 µs` frozen on SDAR `8×32K` / LLaDA `4×128K`). Parallel multi-CTA DG drift cut overhead from `192 -> 12 µs/layer`.
  - Exact fused `[Commit(c) || Step 0(c+1)]` (`A4b`, `cos > 0.9999`) saves **9.8–16.1 ms/block** on SDAR and **12.5–13.9 ms/block** on LLaDA; on DG (`b=256, D=512`), 5 GLOBAL attention layers are already compute-bound at 256 rows (`1.00–1.04×` of `2×256`).
  - **Pruned:** `A4a` (commit-pass masks) ties/trails free `A2` `carry_first` on all 3 models while requiring invasive FA4 edits.
- **Phase 2 (Wave A + creative Wave B live closed-loop, 293 items):**
  - **Still-masked-row per-KV-head logit-drift (`a1:std:mmean:1.35:min_t=2:cool=2`):** `#1` accuracy on LLaDA (`58.27`, `+1.45` vs `fix@95`; LongBench-v1 `36.93`, `+4.63` CI `[+0.36, +10.98]`), recovers multi-needle SDAR RULER-32K (`62.37` vs `fix@95 63.14`, beating `r=8` by `+6.54`) at `26%` fewer discovery reads; clean negative ablation (`layer=1`) drops `-5.77 / -6.54` on SDAR 16K/32K, proving per-KV-head granularity is essential.
  - **DG `a2:carry + a1_mmean`:** lifts DG average to `39.24` (`+3.90` vs `fix@95`), reaching **`40.64`** on GraphWalks-45K (`+14.59` vs `fix@95`, `+0.75` vs `allkept`) with `18%` fewer denoising steps (`N = 816` vs `996`).
  - **Pure inter-block exact fusion (`a4b:c2:p20_r4`):** `#1` Path A on SDAR (`55.91`, `-0.51`), strong on LLaDA (`57.82`, `+0.99`), eliminating `a4b:all`'s Block-1 (`C=1`) variance (`SDAR lbv1 33.41 -> 38.94`, `LLaDA ruler32k 83.33 -> 89.87`).
  - **Nuanced `A3` (`a3:p20:from0:r4`):** highest ALL-10 mean (`50.47`, `+0.22` vs `fix@95`, `f_eff -31%`), winning/tying 8/10 cohorts, but misses late needles on `SDAR ruler32k` (`-8.46`) and `DG lbv2` (`-8.33`) — motivating full-prefix `A1-mmean` over a static Step-0 pool.
- **Phase 3 (locked-clock 1755 MHz H100 E2E, 0 timed captures, exact-`N` accounting):**
  - `a4b:c2:p20_r4` beats **both** `dense_std` and `dense_fused` plus `fix@95` on SDAR & LLaDA: SDAR `8×32K ruler32k` **`1.643×` vs `dense_std` / `1.554×` vs `dense_fused` / `1.112×` vs `fix@95`** per block (`W 1.081×` vs `fix@95`); LLaDA `8×32K ruler32k` **`1.276× / 1.063× / 1.194×`** per block (flipping `fix@95`'s `0.890×` deficit vs `dense_fused` into a clean win!); LLaDA `4×128K lbv1` **`1.407× / 1.341× / 1.121×`** per block.
  - On DG `1×128K gw45k` (5 GLOBAL layers), `a2:carry + a1_mmean` reaches **`1.099×` faster `W` than `fix@95` (`4.886×` vs `dense_std`)**.
  - **Actionable systems bottleneck for `A1`:** un-predicated frozen `select_principled_fast` + `pack` adds `~1.6–1.8 ms/step`; adding a 2-line `ReqActive` early exit unlocks `1.00–1.06×` vs `fix@95` from `A1-mmean` alone before stacking `a4b:c2`.

Done: `results/gate2h_dynamic_refresh_20261221/final_report/attempt001/` (`summary.md`, `phase1_drift_and_microbench.csv`, `phase2_live_refresh_results.csv`, `phase3_e2e_h100_1755mhz.csv`, `receipt.json`, `privacy_scan.json`, `gpu_release_verification.json`, `final_complete.json`).

Running: nothing. GPU released.

Next: Gate 2I — wire the 2-line `ReqActive` early exit into `select_principled_fast` + `_fold_pack_pred`, combine **`A4b:c2 + A1-mmean` (`b=32`) / `A2-carry + A1-mmean` (`b=256`)**, and run pre-registered unseen confirmation against `dense_std`, `dense_fused`, and `fix@95`.

## 2026-12-21 — Gate 2G closed: benchmark-free budget selection (D-087) fails Stage 1; dynamic sparsity closed, pivot to Path A

Commits on `multi-models`, all local and not pushed:
- Supervisor docs (D-086 Gate 2F closeout, D-087 dispatch, advisor report): `1610f1e0f`.
- Runners, analysis, tests, frozen protocol, final report and this entry: the commit that adds this entry.

Run facts:
- One H100 MPS lease, 2026-12-21T00:30Z to 01:31Z, 1.01 GPU-h (target 6–8, hard cap 9.0). The rest went unused
  because no rule survived Stage 1 and the dispatch requires immediate release. Release verified (Default, 0 MiB,
  0%, 0 apps, 0 ECC); all 4 timing blocks were locked at 1755 MHz and reset.
- Exposed dev cohorts only (SDAR / LLaDA RULER 8K/16K/32K, LongBench-v1, HumanEval dev slice of 26; LLaDA
  LongBench-v2; DG LongBench-v1/v2, GraphWalks-45K, HumanEval). Sealed inventory and unseen splits never opened.
- 17 CPU unit tests pass. Privacy scan: 0 findings. Frozen kernels, prior `results/gate2*` and `Global_Supervisor/`
  unchanged after the Stage 0A commit.
- Matched Canvas-1 Call-1 capture on the fix@95 path for 423 items; the capture's selector matched the live fix@95
  keep map on every item and layer.

Conclusion (frozen falsifiers, `protocol/gate2g_protocol.json`):
- **D1 (fullest plan within `1 + delta` of the fastest, exact three-vertex worst case): rejected.** DG fails on
  timing (dense at 8K needs `delta` ≥ 0.038, which admits @90 at 64K, 1.022x @95). SDAR / LLaDA pass the timing
  conditions in a narrow window but fail accuracy: dense at 8K scores below fix@95 (SDAR RULER-8K −1.5, LLaDA
  LongBench-v1 −3.7 to −4.4).
- **D2 (upgrade items with high union demand): stop.** Pooled real − random −0.45 [−1.76, +0.90]; no model beats
  both the permuted null and random.
- **D3 (L2 tolerance): rejected.** The L2 prediction carries real signal beyond dropped mass (partial rho 0.13 /
  0.42 / 0.55 on SDAR / LLaDA / DG), but no single tolerance spans HumanEval to 128K (best: 10 of 16 targets; DG
  59–64% skip, 7x fix@95's KV). **Excess-Signal Top-p: rejected** (SDAR partial rho −0.35; best 9 of 16 targets).
- **`lam_at` cap term: confirmed and material.** The old curve ignored the cap in 80–93% of SDAR / LLaDA
  long-context observations (Gate 2D recount 2,072 / 2,131); the corrected curve changes the H-MMX split in 95–100%
  of those requests. Historical H-MMX / Λ*(K) allocations (Gates 2D–2F) were not the capped minimax. No corrected
  H-MMX was run live.
- **Exit gate: PIVOT.** No Stage 1 survivor, so no Stage 2. Dynamic sparsity is closed permanently; keep `fix@95`
  as the frozen sparse default and move to Path A (cheaper fresh refresh information).

Done: `results/gate2g_budget_selection_20261221/final_report/attempt001/` (summary, four Stage 1 CSVs, verdict,
receipt, privacy scan, GPU release verification, completion marker).

Running: nothing. GPU released.

Next: Path A (dynamic refresh). If H-MMX is ever revisited, rebuild it on the corrected capped curve first.

## 2026-12-20 — Gate 2F closed: dynamic-sparsity closing study (D-085), ABANDON in high confidence; pivot to dynamic refresh (Path A)

Commits on `multi-models`, all local and not pushed:
- Supervisor docs: `48508fe9a`.
- Runners, fused probe, frozen protocol: `efce04f99`; memory fix, analysis, report, release: `2bd7d398e`.
- Addenda 001 / 002 / 003 (each frozen before the runs it governs): `0b01adf61`, `b3c7f4ab5`, `389590f13`.
- Final public report, sanitized run records and this entry: the commit that adds this entry.

Run facts:
- One H100 MPS lease, 2026-12-20T09:17Z to 14:26Z, 5.14 GPU-h (target 6.5–8.0, soft cutoff 8.0, hard cap 9.0).
  The watchdog never fired. Release verified (Default, 0 MiB, 0%, 0 apps, 0 ECC). All 5 timing blocks were locked at
  1755 MHz and reset.
- Gate 2E's exposed dev cohorts only (SDAR / LLaDA RULER 8K/16K/32K + LongBench-v1, LLaDA LongBench-v2, DG
  LongBench-v1/v2). The sealed inventory and unseen Gate 2 cohorts were never touched.
- 26 CPU unit tests pass. Privacy scan: 0 findings. Frozen kernels, prior `results/gate2*` and
  `Global_Supervisor/` unchanged.
- Every Gate 2F re-run of a Gate 2E arm is byte-identical (SDAR fix@95 with the dense shadow 120/120, LLaDA
  all-kept and fix@95 120/120 each, `hmmx@97:c2` 222/222).
- Two stopped attempts are retained:
  - `ws12_*/attempt001` stopped on a CPU-side memory leak (route objects held in reference cycles; fixed with
    `gc.collect()` per arm).
  - `ws3_e2e/attempt001`'s decode-step suites failed before timing: no recorded Gate 2E maps for plain
    `hmmx@95:c2`, fixed in addendum 003. Its probe bench is valid.

Conclusion:
- **Why sparse runs fail (WS1).**
  - SDAR (exact dense shadow at every step): fix@95 makes a different decision than dense at some step on 95% of
    items, yet only 22% of scores change.
  - Same-size harmless noise changes 12.5–16.7% of SDAR items (8.3% LLaDA), with no net loss.
  - fix@95's changed items overlap more with other sparse tiers (phi 0.51–0.79) than with noise (0.25–0.35).
  - So about half of the damage is fragile items flipping, and the rest is information loss that recurs under
    every budget.
  - A decision's flip is predicted by the confidence margin (step AUROC 0.71 SDAR, 0.82 LLaDA), not by the
    attention error (0.48–0.59). The coupled signal adds nothing, and the frozen live-trigger gate fails.
- **The two-budget self-check (WS2) fails.** Item AUROC for damage is 0.37–0.61, except 0.71 on LLaDA for one
  signal, so the frozen Stage 2B rule fails. Exact offline routing gains nothing over random routing on SDAR,
  although perfect hindsight would gain +5.9.
- **Upgraded H-MMX (WS3).**
  - The fused probe is exactly equivalent to Gate 2E's (curve difference 0.0, identical allocations, 264 items) and
    6–20x faster (5–23 ms per request). It meets < 5 ms in one case only.
  - Robust need and live r = 4 re-solving do not help. Pooled vs fix@95: `hmmx@97:c2` −0.8 (SDAR −4.8, LLaDA
    +2.5), `:rob` −1.1, `:live` −1.7, `hmmx@95:c2:rob` −0.4.
  - DG live re-solve at 97% loses on LongBench-v1 (−1.7) and v2 (−8.3).
  - Real H100 request time with the probe paid: `hmmx@97:c2` beats fix@95 in 0 of 11 configs, 0 even with the
    probe charged once per batch, and only 3 of 11 with no probe at all.
- Frozen promote bar: every route fails. **Verdict: ABANDON dynamic sparsity in high confidence.**

Next steps:
- Pivot to Path A (dynamic refresh). Keep `fix@95` (geo@95, r = 4 cross-step reuse inherited from Yuhan) as the
  frozen sparse default.
- Do not reopen per-layer split, attention-error triggers or two-budget self-checks without a new mechanism. The
  damage is decided by close decisions at the model's own margin, which a cheaper attention approximation cannot
  see.

Sources: `results/gate2f_dynamic_sparsity_closeout_20261220/final_report/attempt001/` (`summary.md`,
`ws1_failure_autopsy.csv`, `ws1_coupled_signal_audit.csv`, `ws2_counterfactual_audit.csv`, `ws3_hmmx_refined.csv`,
`ws3_fused_probe_e2e_1755mhz.csv`, `receipt.json`, `final_complete.json`).

## 2026-12-20 — Gate 2E closed: H-MMX and calibration-free auto-sparsity on a mixed 4K-128K suite (D-083), exploratory; no strong Contribution 3

Commits on `multi-models`, all local and not pushed:
- Supervisor docs: `fa1e47fae`.
- Harness, analysis, placebo arm, Stage 3 harness and fixes: `8d09b30f6` through `64d22e850`.
- Final code, public report and this entry: the commit that adds this entry.

Run facts:
- One H100 MPS lease, 2026-12-19T23:07:58Z to 2026-12-20T07:06Z, 7.967 GPU-h, under the 11.0 h soft cutoff and
  12.0 h hard cap. The watchdog never fired. Release verified (Default, 0 MiB, 0%, 0 apps, 0 ECC; clocks reset).
- Exposed dev cohorts only (new LongBench v1 dev and RULER 8K/16K seed 20261220; inherited RULER 32K dev26,
  LongBench-v2 slices, DG GW-45K dev15). Sealed and unseen Gate 2 material untouched. 26 CPU unit tests pass,
  privacy scan 0 findings, and the frozen kernels, prior `results/gate2*` and `Global_Supervisor/` are unchanged.
- Every arm choice was frozen in a protocol addendum (`protocol/addendum_001`-`006`) before its runs.
- `final_complete.json` records commit `64d22e850` with the last two report/release script fixes still
  uncommitted; they are in the commit that adds this entry.

Conclusion:
- At 97% sparsity, a per-request, budget-neutral layer split from a prefill probe (`hmmx@97:c2`) beats `fix@97`
  by +3.0 [+0.9, +5.5] points (SDAR + LLaDA, 9 cells, 8/1 positive) at the same per-call work.
  - A shuffled-split placebo (same budgets, random layers) loses that gain: -4.3 [-6.9, -1.8] vs the solved
    split and -1.4 [-3.6, +0.7] vs `fix@97`. Pre-registered rule met on both models.
  - Activating at Call 5 instead of Call 1 loses -2.9 [-5.4, -0.6]. A static per-model profile gives nothing
    (-0.04). Wider bounds (`c = 3`) do not help.
  - At 95% none of this matters (placebo -0.35, H-MMX@95 -0.8 vs `fix@95`).
- On a real H100 (1755 MHz, CUDA graphs, real maps, 0 timed captures) the re-split costs nothing per decode step
  (0.99-1.02x `fix@97`), but the probe as implemented costs 71-191 ms per request, more than the decode time
  sparse attention saves over dense. No E2E win yet.
- Track B (no user sparsity level) is negative: `auto:r2` matches `fix@95` on SDAR/LLaDA and overspends 2.3x on
  DG; attention-statistic rules do not track the per-cell accuracy-safe skip (rank agreement <= 0.30).
- DG: no probe on the vLLM path; profile / Call-1 arms within noise; DG does not reproduce across runs (0/15
  GW-45K, 1/24 LongBench-v2 vs Gate 2D), so Gate 2D tiers were not joined there.

Next steps:
- If Contribution 3 is pursued: pre-register `hmmx@97:c2` vs `fix@97` plus the placebo on a fresh, larger split
  with several seeds.
- Build a fused / vectorized probe (one sort per layer instead of a per-budget top-k loop) and re-time it; the
  discovery pass alone is about 1 ms.
- Look for a probe objective better aligned with accuracy than the minimax residual (item-level correlation about 0).

Sources: `results/gate2e_hmmx_autosparsity_20261219/final_report/attempt001/` (`summary.md`,
`stage2_pooled_contrasts.csv`, `stage3_e2e_h100_1755mhz.csv`, `receipt.json`, `final_complete.json`).

## 2026-12-19 — Gate 2D closed: calibration-free dynamic sparsity exploration (D-081), exploratory; no strong Contribution 3

Commits on `multi-models`, all local and not pushed:
- Supervisor docs: `62e97dd63`.
- Harness: `831a79624`. Mechanisms and analysis: `4a25b8ca2`.
- Final code, public report and this entry: the commit that adds this entry.

Run facts:
- One H100 MPS lease, 2026-12-19T08:27:53Z to 16:44Z, 8.276 GPU-h, under the 9.5 h soft cutoff and the 10.5 h
  hard cap. The watchdog never fired. Release verified (Default, 0 MiB, 0%, 0 apps, 0 ECC).
- Exposed dev cohorts only; sealed and unseen Gate 2 material untouched. 30 CPU unit tests pass, privacy scan 0
  findings, and the frozen kernels, prior `results/gate2*` and `Global_Supervisor/` are unchanged.
- Every arm choice was frozen in a dated protocol addendum (`protocol/addendum_001`-`009`) before its runs.

Conclusion:
- No zero-calibration dynamic policy clearly beats fixed `geo@95` across SDAR, LLaDA2.2 and DiffusionGemma.
- Cross-layer minimax `mmx:95` (same total budget, re-split across layers once per request by Theorem 3.3
  water-filling over discrete tiers) is cost-neutral:
  - +1.4 [+0.1, +3.7] points pooled over the 100 deterministic items, but only 4 discordant items (4 / 0,
    p = 0.125).
  - +1.0 [-3.3, +5.2] over all 175 item clusters.
  - Its worst-layer-residual mechanism holds out of sample on SDAR and LLaDA, not on DG.
- The refresh support-shock gate `:canary` cuts EffKV/canvas by 10.5% for -3.9 [-12.1, +3.9] points, about the
  same trade as `geo@97`.
- Falsified or no better than fixed tiers:
  - per-request Call-0 rules (layer variance dominates request variance);
  - sampler-side step alarms (normal dense unevenness looks the same);
  - per-canvas re-solve, extended tiers, a mass-weighted objective, `mmx` + canary, static half-rate refresh;
  - a repetition rescue for DG GraphWalks runaways (they are not loops).

Disclosures:
- DG trajectories do not reproduce Gate 2S-4 / Gate 2M records (cause not found). All Gate 2D DG arms share one
  runtime, and dense PIECEWISE = all-kept on 24/24 items.
- All pooling is post hoc.
- Single-seed DG GW-45K swings by 15+ points.

Next steps:
- If Contribution 3 is pursued, pre-register `mmx:95` vs `geo@95` on a fresh, larger deterministic split; it
  needs many more discordant items.
- Test an on-device (predicated) canary under clean timing.
- Use at least 3 seeds per arm for any DG GW accuracy claim.

Sources: `results/gate2d_dynamic_sparsity_20261219/final_report/attempt001/` (`summary.md`, `phase1_report.md`,
`phase2_closed_loop.csv`, `phase2_pooled.csv`, `receipt.json`, `final_complete.json`).

## 2026-12-15 — Gate 2S-1 closed: paper-best Fair SOTA audit + real H100 SOTA E2E (D-064), mechanical NO-GO (C2, C3 fail; C1, C4, C5 pass)

Commits on `multi-models`, all local and not pushed:
- Stage 0A Supervisor files: `ed16352b0`.
- Code and tests: `623167dd8`. The protocol was frozen against `ed16352b0` with this code still untracked; the
  protocol records the tree as dirty.
- Public report, report fixes and these docs: the commit that adds this entry.

Run facts:
- One H100 MPS lease, 2026-12-15T07:01:10Z to 16:10:14Z, 9.151 GPU-h, under the 10.5 h hard cap. The 9.95 h
  watchdog never fired. Clocks were reset with `-rgc`, and the release was verified (Default, 0 MiB, 0 apps, 0 ECC).
- The protocol was frozen (07:13:32Z) before the first run binding. 24 CPU unit tests pass.
- 1-item parity is bit-exact on all five panels: `native_dense` and `sota:allkept_exact` vs Gate 2A-2, and
  `native_dense` vs Gate 2A-1.
- Unchanged:
  - `Global_Supervisor/`, the frozen kernels, `gate1_15_sota.py` and the sealed inventory (git diff);
  - the Gate 2A-1 / 2A-2 results (tree snapshots).
- RULER 4K, DG GW-45K parents and DG GW-90K BFS stayed sealed. Every SDAR binding carried the RMSNorm pin.
- Paper-best SOTA settings come only from constructors and the external `DensePrefixLayers(dense_layers=(0, 1))`
  wrapper. Exact counters give native-row EffKV for every new SOTA record.

**Verdict: NO-GO.**
- **C2 fails on HumanEval completeness only.** The pre-registered guards stopped SDAR at 45 / 164 and LLaDA at
  62 / 164 paired items (16 arms each). All five long-context panels are complete:
  - 28 arms on each RULER panel;
  - SDAR LongBench-v2: 11 new arms × 116;
  - LLaDA stratified 100: 15 new arms × 100.
- **C3 fails on LLaDA.**
  - (a) Spearman(EffKV / canvas, real `canvas_ms`) is 0.910 / 0.925 at SDAR 4 / 8×32K, but 0.775 / 0.769 at LLaDA
    8×32K / 4×128K, against a 0.85 threshold.
  - (b) `geo@95` is undominated on (accuracy, `canvas_ms`) in every SDAR and LLaDA 32K cell. At LLaDA 4×128K,
    `sota:mage@nom95` dominates it: 87.33 vs 85.18 accuracy, 47.61 vs 48.29 ms (1.4 %, far outside the < 0.2 %
    p10–p90 timing spread). At 1×128K, `mage@nom95`, `mage@nom90` and `sparse_d@nom90` dominate it.
- C1, C4 and C5 pass.

Key findings:
- **Paper-best SOTA vs `geo@95`.** Accuracy, with EffKV / canvas in parentheses:
  - SDAR RULER 32K: best `blasst@paper_cal70` 68.23 (6.27) vs 64.67 (1.25). 16 of 21 SOTA arms are significantly
    worse than `geo@95`.
  - LLaDA RULER 32K: best `sparse_d@paper_r30` 89.21 (1.89) vs 89.86 (0.54).
  - LLaDA RULER 128K: best `sparse_d@paper_r30` 86.26 (2.02) vs 85.18 (0.57).
  - SDAR LongBench-v2: best `mage@paper_k1024_d2` 45.69 (1.30) vs 43.97 (0.53).
  - LLaDA stratified 100: best `step_dllm@paper_d4` 37.0 (3.27) vs 35.0 (0.74).
  - On EffKV / canvas, `geo@95` is Pareto-undominated on all five long-context panels. No SOTA arm is significantly
    more accurate on any of them.
- **HumanEval** (previously examined, below L\*, accuracy stress test only):
  - LLaDA (n = 62): `geo@50` 88.71 = `native_dense`.
  - SDAR (n = 45): `geo@50` 68.89 vs `allkept_fa4` 75.56. Three SOTA arms are significantly better on raw paired
    CIs (up to 86.67).
  - The SOTA arms' FP32 consumer alone scores 80.00 there (`sota:allkept_exact`).
  - MAGE k = 512 and RISA cap = 512 revert to dense at this length.
- **Consumer confound** (secondary, labelled). The paired difference-in-differences
  (SOTA − `sota:allkept_exact`) − (`geo` − `allkept_fa4`) shows the SOTA selection losing more than ours on SDAR
  RULER 32K (16 / 21 arms, CI < 0) and LLaDA RULER 32K (12 / 21). Elsewhere it is mostly within noise. On SDAR
  HumanEval every DiD CI includes 0, two only at their lower bound of exactly 0.0, apart from FlashBlock tau2.
- **E2E** (locked 1755 MHz, 0 timed captures, generous lower bound; SOTA selection overhead charged as 0).
  - `geo@95` vs dense: SDAR 4 / 8×32K 1.302 / 1.514×; LLaDA 8×32K 1.243×; LLaDA 4×128K 1.385×.
  - The fastest SOTA lower bound on SDAR is `sparse_d@nom95` (110.97 / 152.23 ms vs 122.73 / 165.99), at −11.5 pp
    accuracy.
  - LongBench-v2 addendum (not a criterion): `geo@95` 1.94× dense at LLaDA 4×128K, undominated there.
    `sparse_d@nom95` dominates it at SDAR 4 / 8×32K (44.83 vs 43.97; 60.74 vs 61.01 ms at 8×32K).
- **Why C3 fails on LLaDA.** `geo@95`'s refresh step is near-dense (14.9 vs 15.25 ms at 4×128K) on 34.6 % of
  calls. EffKV prices that discovery at only 0.25 per optional tile, while the SOTA lower bounds pay no selection
  cost. So EffKV ranks the in-house arms better than their real latency.
- **Official kernels** (Stage 4B, attention only, LLaDA geometry):
  - SparseD's flex path is 1.28–12.68× our FoldedSparse: it has no split-KV for a 32-row query.
  - FlashBlock's repository has no kernel.
  - MAGE's released Triton kernel is 0.85–2.14× ours. It is faster at B >= 8 / 32K and B >= 4 / 128K at high
    sparsity, so the same-backend `canvas_ms` is not a lower bound for MAGE's attention kernel there.
  - A labelled sensitivity changes dominance only at 1×128K `mage@nom90`.

Next steps (Supervisor decision):
- The LLaDA C3 failure is driven by refresh cost. Cheaper refresh, or a slower cadence at 128K, is the lever.
  Alternatively, give EffKV a measured-latency term for in-house discovery if it is to serve as a latency proxy.
- Completing HumanEval needs about 3.5 (SDAR) + 2.3 (LLaDA) more GPU-h, as a new attempt on the same frozen
  protocol.
- MAGE's kernel beating FoldedSparse at high batch × sparsity shows headroom in the in-house consumer.

Sources: `results/gate2s1_paper_sota_e2e_20261215/final_report/attempt001/` (`summary.md`,
`master_fair_sota_comparison.md`, `go_no_go.json`, `exploration_log.md`, `receipt.json`, `final_complete.json`).

## 2026-12-14 — Gate 2A-2 closed: unseen RULER 32K / 128K + Fair SOTA Protocol (D-062), mechanical NO-GO (C2 fails; C1, C3, C4, C5 pass)

Commits on `multi-models`, all local and not pushed:
- Stage 0A Supervisor files: `7e6141641`.
- Code and tests (the protocol-freeze commit): `e6a1f4029`.
- Public report, closeout code and these docs: the commit that adds this entry.

Run facts:
- One H100 MPS lease, 2026-12-14T02:28:56Z to 09:08:25Z, 6.658 GPU-h. Clocks were reset with `-rgc`, and the
  release was verified (Default, 0 MiB, 0 apps, 0 ECC).
- The protocol was frozen (02:35:22Z) before the first unseen RULER binding (02:46:52Z).
- 0 SHA-256 overlap against 173 prior exposed RULER sources and the sealed inventory.
- 32 CPU unit tests pass. Gate 3 kernel parity: lse 0.0, 0 keep mismatches, tokens identical, on both models.
- `Global_Supervisor/`, the frozen kernels, `gate1_15_sota.py`, the sealed inventory and the Gate 2A-1 results are
  unchanged.
- RULER 4K, DG GW-45K parents and DG GW-90K BFS were never generated.

**Verdict:**
- **C2 fails (SDAR RULER 32K, n = 130), on non-inferiority only.**
  - `geo@90` is −1.64 pp vs `allkept_fa4` (LB −5.01); `geo@95` is −2.36 pp (LB −5.35), against a −2.0 pp margin.
  - All 21 arms are complete, and `geo@95` is Pareto-undominated at EffKV / canvas 1.25.
  - The deficit sits in cwe, vt, niah_multiquery and niah_multikey_2.
- **C3 passes.**
  - LLaDA 32K: `geo@90` +1.95 pp (LB +0.18), `geo@95` +1.76 pp (LB −0.87); `geo@95` undominated at EffKV /
    canvas 0.54.
  - LLaDA 128K, all 21 arms 65 / 65: `geo@90` −1.85 pp with N/C 1.003×; `geo@95` −3.03 pp.
- **C4 passes.** With real unseen RULER maps, CUDA-graphed `primal@95` vs SplitDenseFused (and the em@2B CI upper
  bound):
  - SDAR 1 / 4 / 8×32K: 1.087 / 1.324 / 1.547× (em@2B CI hi 0.991 / 0.908 / 0.818).
  - LLaDA 4 / 8×32K: 1.109 / 1.175×.
  - LLaDA 1 / 4×128K: 1.083 / 1.323×.
  - Pinned-MoE drift is 0.068 %.
  - Live B = 1 is reported only: `geo@95` S/N is 1.077 / 1.064 / 0.908× `allkept_fa4`.
- **C1 and C5 pass.** LLaDA LongBench-v2 is now 503 / 503: `geo@90` 31.61 %, `geo@95` 30.82 %, `allkept_fa4`
  31.01 %.
- Fair SOTA Protocol: no faithful SOTA (@nom90, @nom95, paper defaults) dominates `geo@95` on any panel. On SDAR,
  10 / 14 lose by 7-25 pp (Holm p < 0.01).

**Next:**
- The supervisor decides on D-062 follow-up. SDAR NI at −2.0 pp needs a larger SDAR cohort, or an analysis of the
  cwe / vt / multiquery deficit, before any SDAR accuracy claim.
- Watch the LLaDA 128K `geo@95` vs `em:2` signal: −4.21 pp, CI [−8.31, −0.82], Holm-adjusted secondary p 0.23.
- RULER 4K and the GW reserves remain sealed.

Sources: `results/gate2a2_ruler_long_20261214/final_report/attempt001/` (`summary.md`, `go_no_go.json`,
`exploration_log.md`, `receipt.json`, `final_complete.json`).

## 2026-12-13 — Gate 2A-1 closed: LongBench-v2 primary confirmation (D-060), mechanical NO-GO (C3, C4 fail; C1, C2, C5 pass)

Commits on `multi-models`, all local and not pushed:
- Stage 0A governance docs: `7b3dda663`.
- Code and tests: `70971f659` and `6e555f754` (protocol freeze commit); closeout code `b4148e6f3`.
- Public report, Stage 3 import fix and these docs: the commit that adds this entry.

Run facts:
- One H100 MPS lease, 2026-12-12T19:47:21Z to 2026-12-13T04:28:13Z, 8.68 GPU-h. Clocks were reset and verified;
  the release was verified (Default, 0 MiB, 0 clients, 0 ECC).
- The protocol was frozen (20:17:44Z) before the first LongBench-v2 binding (20:18:25Z).
- `Global_Supervisor/`, the frozen kernels, `gate1_15_sota.py` and the sealed inventory are unchanged.
- Every Gate 2 reserve stayed sealed: RULER 32K / 128K / 4K seed 20261215, DG GW-45K parents, DG GW-90K BFS.

**Verdict:**
- **C2 SDAR unseen ≤ 32K (n = 116) passes.**
  - `geo@95` 43.97 % at physical skip 0.9488; `geo@90` 44.83 %; `allkept_fa4` 44.83 %; `native_dense` 43.97 %.
  - `geo@95` vs `allkept_fa4`: −0.86 pp, CI [−4.31, +2.59]. The one-sided lower bound is −4.31.
  - `sota:risa@match` reaches 49.14 % at skip 0.70. It is "within noise" only by its CI upper bound (+0.86): an
    open signal, not a tie.
- **C3 LLaDA fails, on completeness only.**
  - previously_examined_395 reached 388 / 395 at the pre-registered 8.25 h stop.
  - unseen_108 (128K) is at chance for every arm (21-28 % across all 18 arms). `geo@95` is 26.85 % at 0.9497 and Pareto-dominates
    every matched SOTA.
  - On full (496), `geo@90` vs `allkept_fa4` is +0.40 pp [−1.61, +2.42]; `geo@95` is −0.20 pp [−2.42, +2.02].
- **C4 fails, on SDAR live B = 1 only.** `geo@95` S/N is 1.058× `allkept_fa4` and 1.185× `native_dense`. Real
  LongBench-v2 map E2E steps pass:
  - SDAR 1.28× / 1.46× dense at 4 / 8×32K (0.884 / 0.791× EM@2B).
  - LLaDA 1.33× at 4×128K (0.865× EM@2B).
  - LLaDA live S/N is 0.906× `allkept_fa4`; pinned-MoE drift is 0.074 %.
- **C1 and C5 pass.** BLASST skips 0 % of the physical K tiles. Every @match SOTA is capped at its sparsest setting
  below `geo@95`'s skip.

**Next:**
- A powered LLaDA LongBench-v2 comparison needs a cohort where LLaDA is above chance.
- Optionally complete the 7 remaining previously examined items.
- Show the SDAR gain on the batched / graphed serving path rather than eager B = 1.
- Check the SDAR RISA signal on held-out data before any SOTA-dominance claim.
- The other Gate 2 reserves remain sealed for the supervisor's decision.

Sources: `results/gate2a1_longbenchv2_20261212/final_report/attempt001/` (`README.md`, `summary.md`,
`go_no_go.json`, `exploration_log.md`, `receipt.json`, `final_complete.json`) and
`results/gate2a1_longbenchv2_20261212/protocol/gate2a1_protocol.json`.

## 2026-12-12 — Gate 3 closed: final E2E serving (D-058), mechanical NO-GO (C2 fails; C1, C3, C4, C5 pass), Gate 2 still sealed

Commits on `multi-models`, all local and not pushed:
- Stage 0: Gate 1.18 code `31d1e8e33`; governance docs and Gate 1.18 report `d3c12c23a`. The run commit is
  `d3c12c23a`.
- Gate 3 code and tests: `7205e9ac4`.
- Public report: the commit that adds this entry.

Run facts:
- One H100 MPS lease, 06:07:33Z to 07:58:57Z, 1.857 GPU-h. Clocks were reset and verified; the release was verified
  (Default, 0 MiB, 0 clients, 0 ECC).
- `Global_Supervisor/`, the frozen `gate1_11` / `gate1_13` kernels and the sealed inventory are unchanged.
- Only exposed cohorts were used (GW-45K dev15 n=5, GW-90K pilot n=3, the recorded RULER-32K maps, synthetic
  geometries). No reserve was opened.

**Verdict:**
- **C3 SDAR passes.** Primal@95 vs SplitDenseFused is 1.320× at 4×32K, 1.536× at 8×32K and 1.567× at 4×64K. It beats
  EM@2B at B=1, 4 and 8 (CI hi 0.991 / 0.908 / 0.827). The Gate 3 kernels close the 1×32K 1.024× gap; the frozen
  kernels still give 1.025× here.
- **C4 LLaDA passes.** 1.316× at 8×64K and 1.329× at 4×128K, both beating EM@2B. Ragged batches reach 0.40-0.62× the
  genuinely ragged dense baseline. The crossover table covers 4K-128K.
- **C1 passes.** Every new path is bitwise; LLaDA pinned drift is 0.032 %.
- **C2 DiffusionGemma fails.**
  - What passes: ResidentPagedFA4 reaches ≥ 1.69× the held speed of legacy `consume_paged_fa4` with 0 allocations
    (a single FA4 launch over both KV groups), and 128K attention is 0.16-0.20× dense, beating EM@2B.
  - Tier 1 (FULL graphs for the sparse arms) is blocked by the V2 runner: FULL replays skip the Python hook, dispatch
    happens before the phase is known, FA4 splits are baked in at capture, and refresh needs the policy. The sparse
    arms therefore ran under PIECEWISE, which costs +20 % S/N on identical trajectories.
  - Live S/N: Primal ties PIECEWISE dense but is 1.19× dense FULL at GW-45K, and 1.02× / 1.18× EM@2B at GW-90K.
  - The W wins (0.43-0.53× dense FULL) come from 2-2.5× fewer denoising calls. That is a trajectory effect, not a
    faster step.

**Next:**
- A real DiffusionGemma C2 needs a Tier 1 runner change:
  - phase- and call-aware FULL graph dispatch (held / refresh / commit variants);
  - split bucketing by length;
  - the resident held consumer captured inside the FULL graph (it is already static and allocation-free).
- Score the Gate 3 DG trajectories, or larger exposed panels, before treating W as a gain.
- The Gate 2 reserves remain sealed for the supervisor's decision.

Sources: `results/gate3_final_e2e_serving_20261212/final_report/attempt001/` (`summary.md`, `go_no_go.json`,
`exploration_log.md`, `receipt.json`, `final_complete.json`).

## 2026-12-11 — Gate 1.18 closed: RCE selector + BalancedSparse co-design (D-056) FAST-FAIL at Stage 0, NO-GO, Gate 2 still sealed

Source base `570da11c0` on `multi-models`. Stage 0A committed the Gate 1.17 code (`b1db24e7f`) and the governance docs,
public Gate 1.17 report and Gate 1.18 reviews (`570da11c0`). Nothing was pushed, and nothing was committed after
Stage 0A. The Gate 1.18 code is uncommitted: `experiments/gate1_18_*.py` and `tests/test_gate1_18_*.py`.

- The frozen kernels `e4fdf1e8…` / `146f1750…` were asserted in every stage.
- `Global_Supervisor/`, the Gate 1.17 sources, the Gate 1.18 reviews and the SDAR / LLaDA2.2 weights match the
  Stage 0A snapshot.
- Only exposed development cohorts were used (`ruler32k_cal`); every Gate 2 reserve stayed sealed.
- Every SDAR model run carried the Gate 1.16 RMSNorm pin, with a receipt.
- Directive: D-056.

**Verdict: NO-GO** (C5 passes; C1–C4 fail). No RCE variant cleared G0.1–G0.5, so the pre-registered FAST-FAIL rule
applied:
- Stage 2 and Stage 3 were skipped.
- The Stage 1 consumer proof ran on Primal and Gate 1.17 maps.
- The H100 was released at 1.106 GPU-h (Default, 0 MiB, 0 clients, 0 ECC, clocks reset).

The Partial-Win clause is **not met**: BalancedSparse loses to FoldedSparse on the C2 cells.

**Key findings:**
* **At equal kept tiles, RCE ranking raises the true projected error relative to Primal.** The G0.3 ratio is
  ‖W_O(ô − o)‖ / σ RMS divided by Primal's:
  - rce_head 1.21–1.58, rce_gqa 1.32–2.34, rce_layer 0.88–1.04, with 0 of 6 cells at ≤ 0.85.
  - Even the exact centered oracle scores 1.24–1.84.
  - The additive per-tile bound is valid (ρ 0.98, violations ≈ 0) but loose: 4.4–4.9× per head and 14–20× per layer.
    Ranking by bound contribution is therefore not error-optimal.
  - G0.4 also fails for every variant: the CV ratio is never ≤ 0.50× Primal's, and SDAR adaptation is < 2×.
  - G0.1's synthetic half is degenerate under λ transfer; this is disclosed and not decision-relevant.
* **E2E hygiene.**
  - LLaDA passes at ≤ 0.22 % with pinned MoE routing. Native routing differs by 4.6 % across arms, because the sparse
    arms move tokens between experts.
  - SDAR fails at −1.4 to −2.1 %; the cause was not isolated.
  - Root cause of the earlier noise: boost clocks under the power cap plus a fixed arm order. Use a locked 1755 MHz SM
    clock and a shuffled order per round.
* **BalancedSparse (Triton, persistent fixed-C, semaphore merge) is exact, batch-invariant and skew-robust, but it is
  not faster.**
  - G1.1 passes. G1.2 passes for the consumer (the fused RCE selector spills and recompiles).
  - G1.3 fails. GQA-mode growth is 1–4.5 % at B = 8 but 35–41 % at B = 1, and bandwidth is ≤ 40 % of copy.
    FoldedSparse grows 159–295 %.
  - Held, on the same map, BalancedSparse ÷ FoldedSparse on capped Primal@95: LLaDA 8× 1.107; SDAR 1× / 4× / 8×
    1.082 / 1.097 / 1.264.
  - It wins only where FoldedSparse is skew-bound: LLaDA 4× 0.93; uncapped Primal 0.80–0.97; Gate 1.17 Cond maps on
    LLaDA 0.81–0.98.
  - Amortized with the torch pack, it is 1.30–1.73× FoldedSparse.
* **Bugs fixed during Stage 1 (logged):**
  - The selector loop-variable compile error.
  - A partial-last-tile over-read in the consumer when `lens` was omitted.
  - The recompile-audit warm set.
  - Empty-unit output.
  - A CUDA test device bug.
  - Post-fix GPU re-verification is in `stage1_kernels/attempt001/rerun_emptyunit_fix/`.

**Next:**
- Gate 2 stays sealed.
- Primal `geo:2:disc=fast` + FoldedSparse remains the selector/consumer headline.
- If the consumer is revisited, it needs:
  - a cheaper (non-torch) pack;
  - a faster D128 inner loop (Triton `tl.dot` loses to FA4 on capped maps);
  - a parallel merge for highly skewed units.
- An error-optimal selector must model set-level cancellation, not per-tile additive bounds.

Report: `results/gate1_18_rce_balanced_20261211/final_report/attempt001/` (`summary.md`, `go_no_go.json`,
`exploration_log.md`, `final_complete.json`).

## 2026-12-11 — Gate 1.17 closed: conditional post-sink top-p frontier (D-054) NO-GO, Gate 2 still sealed

Source base `daaeabc0d` on `multi-models`. Stage 0 committed the Gate 1.16 code (`0e84055cb`) and the governance docs
and public Gate 1.16 report (`daaeabc0d`); nothing was pushed. The Gate 1.17 code is uncommitted:
`experiments/gate1_17_*.py` and `tests/test_gate1_17_*.py`.

- The frozen kernels `e4fdf1e8…` (Gate 1.11) and `146f1750…` (Gate 1.13) were asserted in every stage and are
  unchanged.
- `Global_Supervisor/`, the `gate1_16_*` code, prior `results/`, and the SDAR and LLaDA2.2 weights are untouched (the
  weights manifest matches the start). Every Gate 2 reserve stayed sealed; only exposed development cohorts were used.
- Every SDAR arm ran under the Gate 1.16 flash-attn RMSNorm `num_warps` pin, with a receipt.
- Directive: D-054.

**Verdict: NO-GO** (2/4: C1, C4 pass; C2, C3 fail).

| D-054 criterion | Result |
|---|---|
| C1. Provenance, determinism, kernels | **pass**: Gate 1.16 commits landed, CUDA 5/5, CPU 57 + interpreter 21 passed, 0 unseen recompiles, one-graph capture on 3 models, E2E graph parity bitwise (LLaDA 20 / SDAR 36 layers), 0 spills; selector ÷ `select_principled` 0.717 (LLaDA 128K B=1), 0.448 (SDAR 32K B=1) |
| C2. Accuracy–latency frontier vs Primal / EM@2B | **FAIL**: DG passes. LLaDA E2E step ÷ Primal@95 is 1.010 (8×32K) and 1.017 (8×64K); λ 0.65 ÷ Primal@97 is 1.015 / 1.044. SDAR 32K 59.74 vs Primal@95 63.14, −3.40 [−6.60, −0.19]; 1×32K ÷ EM@2B 1.011; 4×64K 1.492× dense (< 1.5); ÷ Primal@95 1.003 / 1.014 / 1.025 at B ≥ 4 |
| C3. Zero per-benchmark tuning | **FAIL**: LLaDA HE 78.66 < 81.0, SDAR 32K 59.74 < 61.5, SDAR 4K 84.73 < 85.0. Five cells pass: LLaDA 32K 88.72, LLaDA 4K 81.90, SDAR HE 72.56, DG HE 96.95, DG GW-45K 46.03 (4/15 runaways) |
| C4. Hygiene + sealing | **pass**: 3.364 GPU-h, release verified (Default, 0 MiB, 0 clients, 0 ECC), 0 privacy findings, all `private/` 0700, purge receipts, 0 timed captures / compiles |

**Key findings:**
* **The frozen winner is `cond:damp:0.50:c128`, with λ_dg = 0.80.** `rel_damp` won the pre-registered Wave 2A score
  74.55 vs `rel_topp` 73.26. The cap stays c128, because sq4 did not help rel_topp: 82.02 vs 84.10.
* **rel_damp beats rel_topp on every LLaDA 32K point:** 88.72 / 88.72 / 85.06 vs 86.41 / 87.37 / 80.83 at
  λ 0.40 / 0.50 / 0.65. The dead-head check shows the mechanism. At a 99.5 % sink, rel_topp keeps the full 128-tile cap
  on dead heads while rel_damp keeps 0; needle recall is 1.0 for both.
* **One shared λ_r32 = 0.50 is lossless on LLaDA RULER, but not on SDAR or LLaDA code.**
  - LLaDA 32K: −0.38 [−2.31, +1.54] vs Primal@95. LLaDA 4K: 81.90, which is +0.27 over all-kept and +6.0 over
    Primal 4K-95.
  - SDAR 32K: −3.40 vs Primal@95. SDAR 4K: −2.26 [−4.83, −0.14] vs all-kept. LLaDA HE: −5.49 [−10.98, 0.00] vs all-kept.
  - The freeze's linear estimate for SDAR 32K at 0.50 was 61.06; the measured value is 59.74.
* **DiffusionGemma at λ_dg = 0.80 passes every DG check.**
  - GW-45K: 46.03 with 4/15 runaways (Primal B=64: 43.02).
  - HumanEval: 96.95 (Primal@0.50: 95.73).
  - Attention: 0.429× dense and 0.821× EM@2B at 45K real; 0.222× / 0.652× at 128K stress.
* **Speed:** rel_damp beats EM@2B end to end on LLaDA at every config (CI_hi < 1) and on SDAR at B ≥ 4. Its dense
  speedups are LLaDA 1.214× (8×64K) / 1.404× (4×128K) and SDAR 1.497× (8×32K). It beats Primal@95 at LLaDA 4×128K
  (step 0.933×).
* **Where it loses to Primal:** it is 1–2.5 % slower per step at LLaDA 8×32K / 8×64K and SDAR B ≥ 4.
  - Its refresh is cheaper, but its held FoldedSparse pass is slower.
  - c128 lets a few concentrated units keep up to 128 tiles, while Primal's balanced cap at 32K is 52. This lengthens
    the consumer's critical path even though rel_damp keeps fewer optional tiles per unit on average (17 vs 26).

**Disclosed deviations:**
- The Stage 3 SDAR E2E harness smoke failed: the RMSNorm `pin_receipt()` was read before any forward. It was fixed and
  re-checked in `stage3_smoke/attempt002`; the failed `attempt001` is retained.
- Report code was edited after pre-registration, limited to Stage 3 plan generation and Stage 4. The `dgrule` /
  `freeze` decision code is unchanged since `wave2a_plan.json`.
- EM@2B accuracy was not re-measured; EM@2B is a latency reference only.
- A narrative-only correction to summary.md was made by rerunning `final`. The mechanical decision is identical, and the
  first computation is retained in `final_report/attempt001/superseded_r1/`.

**Next:**
* Supervisor / PI decision on D-054's NO-GO. Primal `geo:2:disc=fast` remains the frozen method, and Gate 2 stays
  sealed.
* The conditional rule's two blockers are separable:
  - Cross-task accuracy at one λ: SDAR RULER and LLaDA HE.
  - Held-consumer load imbalance from the c128 per-unit cap.
* Any balanced-cap or load-aware split variant is a new named arm.

[Report](results/gate1_17_cond_topp_20261210/final_report/attempt001/summary.md) ·
[GO/NO-GO](results/gate1_17_cond_topp_20261210/final_report/attempt001/go_no_go.json) ·
[Exploration log](results/gate1_17_cond_topp_20261210/final_report/attempt001/exploration_log.md)

## 2026-12-10 — Gate 1.16 closed: Dual top-p R1-Geo(λ, cap) (D-052) NO-GO, Gate 2 still sealed

Source base `fdeb2205c` on `multi-models` (no new commits). The Gate 1.16 code is uncommitted:
`experiments/gate1_16_*.py` and `tests/test_gate1_16_*.py`.

- The frozen kernels `e4fdf1e8…` (Gate 1.11) and `146f1750…` (Gate 1.13) were asserted in every stage and are
  unchanged.
- `Global_Supervisor/`, the SDAR and LLaDA2.2 weights, and every Gate 2 reserve are untouched (exposed dev only).
- Directive: D-052.

**Verdict: NO-GO** (3/5).

| D-052 criterion | Result |
|---|---|
| C1. Kernels | **pass**: SDAR determinism fixed, CPU / interpreter / CUDA parity, 0 unseen recompiles, 1-graph capture on 3 models, 0 spills; Dual selector ÷ `select_principled` 0.44 (SDAR 32K B=1) and 0.74 (LLaDA 128K B=1) |
| C2. Matched-skip Pareto | **FAIL**: LLaDA 32K stress pair λ 0.54 (97.6 %) vs Primal@0.97 (96.9 %) is −8.46 [−16.15, −0.77]. It does improve 4K-95 (+0.35) and beats naive_topp on LLaDA / SDAR 32K |
| C3. One universal (λ_u, cap) | **FAIL**: LLaDA 32K 85.64 < 89.0; DG GW-45K 27.6 with 5/15 runaways. The per-block-size λ_dg = 0.10 also has 5/15 runaways. The other 6 cells pass |
| C4. Real-mask speed | **pass**: LLaDA E2E 8×64K 1.228×, 4×128K 1.355× (EM@2B CI_hi < 1); SDAR only at matched-95 λ 0.54 (λ_u 1×32K / EM@2B is 1.006); DG 45K 0.439× dense, stress 0.426×, 128K 0.270× |
| C5. Hygiene + release | **pass**: 4.114 GPU-h, release verified, 0 privacy findings, purge receipts, 0 timed captures / compiles |

**Key findings:**
* **The frozen winner is `dual:geo:0.37:sq4`.** It won the pre-registered Wave 2A rule with mean 76.88 over the common
  cells; georen scored 76.37.
* **The Dual is not a free lunch at high skip on LLaDA 32K.** Its Pareto is 89.10 @ 90.8 %, 85.64 @ 95.6 % and
  78.72 @ 97.6 %, while Primal is flat at 89.49 / 89.10 / 87.18 at 89.9 / 94.9 / 96.9 %.
* **The Dual is at least as good as Primal elsewhere at λ_u:**
  - SDAR 32K: 63.33 vs 63.14.
  - SDAR 4K: 86.17 vs all-kept 86.99.
  - SDAR HE: 73.17 vs all-kept 71.34.
  - LLaDA 4K: 81.67 @ 90.1 % vs all-kept 81.63.
  - LLaDA HE: 81.10, N/C 0.95× all-kept.
  - DG HE: 96.34 vs Primal 95.73.
* **DG GW-45K is not resolved by λ.**
  - λ_u 27.6 (5/15), stress λ 0.73 48.5 (3/15), λ_dg 0.10 45.4 (5/15); Primal B=64 is 43.0 (4/15).
  - Neighbouring λ swing accuracy by ~20 pp on 15 runaway-dominated items.
  - At sq4 the cap binds for ~90 % of DG units.
* **SDAR determinism is fixed.**
  - Root cause: the publisher's flash-attn Triton RMSNorm autotunes `num_warps` per process.
  - Gate 1.16 pins it to the legacy heuristic.
  - Result: cross-session SDAR outputs are identical 26/26 for λ_u and Primal.
* **Speed:**
  - The Dual beats EM@2B end-to-end at every LLaDA config.
  - It beats Primal at LLaDA 128K: module 0.836–0.850×, E2E step 0.953× at 4×128K.
  - On SDAR at λ_u (93.0 % skip vs Primal 94.9 %) it is 1.02–1.10× Primal's module time at B ≥ 4.

**Disclosed deviations:**
- The Stage 0C mechanical decision was degenerate; the disclosed amendment chose cap sq4 and the promoted λ values.
- AIME26 was not run (optional).
- λ_dg came from a rule declared before its run (coverage-max sweep λ).
- Stage 3 had two failed workers (planted-map batch double-count; DG no-BOS consumer). Both were fixed and rerun into
  new directories, with the failed logs retained.
- The first `final` computation (C1 / C5 false from a 0775 reservation `private/` dir and a CPU harness that ran the
  frozen Gate 1.13 discovery kernel in the Triton interpreter) is retained in `final_report/attempt001/superseded_r1/`.

**Next:**
* Supervisor / PI decision on D-052's NO-GO. The Dual's high-skip LLaDA 32K loss and the DG GW-45K runaway
  sensitivity are the blockers. Primal `geo:2:disc=fast` remains the frozen method. Gate 2 stays sealed.

[Report](results/gate1_16_dual_topp_20261210/final_report/attempt001/summary.md) ·
[GO/NO-GO](results/gate1_16_dual_topp_20261210/final_report/attempt001/go_no_go.json) ·
[Exploration log](results/gate1_16_dual_topp_20261210/final_report/attempt001/exploration_log.md)

## 2026-12-10 — Gate 1.15 closed: protocol & faithful-SOTA audit (D-049) GO, Gate 2 still sealed

Source base `6e961444` on `multi-models` (no new commits). The Gate 1.15 code is uncommitted:
`experiments/gate1_15_*.py` and `tests/test_gate1_15_*.py`.

- The frozen kernels `e4fdf1e8…` (Gate 1.11) and `146f1750…` (Gate 1.13) were asserted in every stage and are
  unchanged.
- `Global_Supervisor/`, historical `results/gate0_*`–`gate1_14_*`, the `gate1_5b`–`gate1_14` code and the SDAR weights
  are untouched.
- Directive: D-049.

**Verdict: GO** (5/5).

| D-049 criterion | Result |
|---|---|
| 1. Official audit | **pass**: 43 parameter statuses, 0 unresolved; AIME26 cap unified to 32000 (seeds 1001–1003) |
| 2. Tests | **pass**: CPU 34/34, H100 59/59 (the first H100 attempt failed on TF32 p·V; fixed and retained) |
| 3. Exposed-dev clean | **pass**: LLaDA 4K-97 / 32K-95, SDAR 32K-95, DG GW-45K B=64. 0 NaN layer calls, 0 timed captures or compiles (screen / audit only). The nonzero DG steps were superseded by relaunches in new directories (below). |
| 4. Inventory + Gate 2 protocol | **pass**: metadata-only sealed inventory with 0-overlap proofs; candidate protocol with power, Dual-Regime points and a 78.8 GPU-h estimate |
| 5. Hygiene + release | **pass**: 0 privacy findings, all `private/` 0700, `private_cache/` and `sota_refs/` purged, released at 3.360 GPU-h |

**Key findings:**
* **Nominal budget ≠ physical work.**
  - At the same nominal budget, the faithful SOTAs mostly skip far fewer eligible KV64 tiles: RULER 27–87 % vs geo
    95–97 %; DG 10–91 % vs 91–92 %. This is because dense first, anchor and seed calls count as 0 %.
  - BLASST reads all K, so its physical skip is 0; its PV skip is 91–93 %, and vanilla BLASST saturates at λ = 1.
  - The Gate 2 candidate adds a matched-physical-skip rule.
* **Per-model results (exposed dev, not claims):**
  - **SDAR 32K-95:** geo scores above every selecting SOTA, and 7/9 paired CIs exclude 0.
  - **LLaDA 32K-95:** MAGE and FlashBlock + SparseD tie geo at 34 % / 74 % skip.
  - **LLaDA 4K-97 (stress):** geo is 9.8 pp below `allkept_fa4`. Step-dLLM and BLASST score higher at far lower
    physical skip.
  - **DG GW-45K B = 64 (stress, n = 5):** geo F1 20.0 vs 60.0 for the exact all-kept control.
* **Reproducibility.** LLaDA geo outputs are bit-identical to Gate 1.13 (130/130, 26/26).
  - The SDAR in-house sparse path is not bit-reproducible: geo matched Gate 1.14 on only 18/26 items, and two
    same-session geo runs scored 65.26 vs 62.24. SDAR all-kept reproduces 26/26.
  - Gate 2 must average over or pin SDAR run-to-run variation.
* **Sealing.**
  - The GW-45K BFS reserve was exposed by the 2026-11-23 sweep. Gate 2 uses the GW-45K parents (31) and GW-90K BFS
    (26) strata.
  - No unseen RULER split exists, so fresh generation is needed (seed 20261215).
  - AIME26 and the DG/LLaDA LongBench-v2 runs are previously examined.

**Disclosed deviations:**
- DG ran as four attempts, all retained:
  1. A pre-flight refusal: the archived GW protocol requires `HEAD == source_commit`. Replaced by an ancestry check
     plus all 43 file SHA-256, which are identical.
  2. geo completed, then a CUDA allocator retry hit the inherited timing guard.
  3. `allkept_exact` and RISA completed at n = 5. The worker was then stopped with one identity-verified **graceful
     SIGINT** at an arm boundary, so that a long request could not cross the 3.5 h cutoff. No SIGKILL.
  4. The remaining five SOTAs ran on gw-639 (n = 1 smoke).
- LLaDA Exact Mass controls ran as `fsem:1` / `fsem:2`.
- The in-house controls ran on LLaDA 4K-97 and SDAR 32K-95 only.

**Observed, not ours.** The root `README.md` was rewritten at 2026-12-10 03:37Z by another process during this
session. This gate did not touch it.

**Next:**
* Supervisor / PI sign-off on `final_report/attempt001/gate2_candidate_protocol.json`, then freeze it. Calibrate the
  matched-physical-skip SOTA operating points on exposed dev before any reserve is opened.
* Commit the Gate 1.15 code and report locally after review if wanted; do not push.
* Gate 2 stays sealed.

The H100 was released at **3.360 GPU-h**: Default, 0 MiB, 0 clients, 0 ECC.
[Final report](results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/summary.md)

## 2026-12-09 — Gate 1.14 closed: SDAR-8B-Chat-b32 third-model onboarding (D-047) NO-GO on E2E, Gate 2 still sealed

Source base `6e961444` on `multi-models`.

- Stage 0 made two local, zero-finding commits, `82257b90` and `6e961444`, of the verified Gate 0–1.13 code, tests,
  governance specs, ledgers and public reports. Nothing was pushed.
- The Gate 1.14 code is uncommitted: `experiments/gate1_14_*.py` and `tests/test_gate1_14_*.py`.
- The frozen kernels `e4fdf1e8…` (Gate 1.11) and `146f1750…` (Gate 1.13) are unchanged and asserted in every stage.
- `Global_Supervisor/` is unmodified. Directive: D-047.

**Model.** `JetLM/SDAR-8B-Chat-b32` (rev `76fd4333…`), qualified as primary; DreamReasoner was not needed.

- Weights stay in mode-0700 `private/models/sdar_8b_chat_b32/` for Gate 2/3. They are symlinked to the user-owned
  secondary volume because the root filesystem had 12 GB free.
- The publisher's block-diffusion sampler is used: block 32, `low_confidence_dynamic` 0.9, greedy, one commit forward
  per canvas.

**Verdict: NO-GO.** Criteria 1, 2, 3 and 5 pass; criterion 4 fails.

| D-047 criterion | Result |
|---|---|
| 1. Provenance + kernels | **pass**: 0 privacy findings, 89/89 H100 tests, fast lse 1.79–2.63x exact on 32K–128K |
| 2. Qualification + HF parity | **pass**: RULER32K 60.96, HE 73.78 (native) / 71.95 (allkept); parity cosine 0.99985, argmax 1.0 |
| 3. Accuracy transfer (`geo:2:disc=fast`, zero changes) | **pass**: 32K-90 62.76 vs allkept 60.96, 32K-95 61.67; 4K-97 +16.44 [+8.86, +24.08] vs em:1 and +15.28 [+7.74, +22.82] vs fsem:1; HE-50 60.98 vs em:1 56.10, N/C 1.065x |
| 4. Batched E2E at 95 % skip | **fail**: 1.281x at 4x32K (bar 1.40), 1.444x at 8x32K (bar 1.75); beats EM@2B 0.933 / 0.854 (CI_hi 0.945 / 0.871) |
| 5. Hygiene + release | **pass**: 0 timed captures, 0 privacy findings, reserves sealed, 2.587 GPU-h |

**Key findings:**
* **The E2E miss is Amdahl-bound, not a method regression.** At 32K, SDAR's attention is 43 % (B = 4) and 57 % (B = 8)
  of the 36-layer step.
  - Even infinitely fast attention caps the step at 1.77x / 2.33x.
  - The bars would need about 2.9x / 4.0x attention speedups. The method's attention path gives 1.95x / 2.36x
    (1.29x / 1.54x over EM@2B).
  - Best scaling cell: 4x64K at 1.51x.
* **Transformers 5.12 loads SDAR's RoPE `inv_freq` as all zeros**, silently disabling RoPE, including in the official
  HF forward.
  - It was caught by a post-load assertion and restored to the 4.x formula (`stage1_model_pin/attempt001/loader_compat.json`).
  - Any SDAR work under Transformers 5.x must use `gate1_14_sdar_runtime.load_model`.
* **4K-97 (98 % skip) is a ranking stress test only.**
  - geo is 45.5 pp below allkept and 24.9 pp below em:2, and N/C inflates 1.85x.
  - HE-50 geo is 11 pp below allkept, with 38 % longer outputs.
* **No end-to-end gain in the single-request eager harness.** Sparse S/N is 89–94 ms vs 86–90 ms for allkept, because
  that path is launch-bound.

**Disclosed deviations:**
- The final report is `final_report/attempt002`, and the Stage 0 receipt is `stage0_git_commit/attempt002`.
  - The `attempt001` directories held an earlier session's blocked Stage 0 closeout.
  - Three of its files were overwritten before the conflict was noticed. Each `attempt001/overwritten_files.json`
    records which ones.
- Stage 4 ran as `attempt002`. `attempt001` failed before any measurement (relative path) and is retained.
- The handoff's RULER 32K path does not exist. The cohort came from `gate1_bvsa_poc_20261128/study1d_freeze/attempt001`.

**Next:**
* Supervisor decision. SDAR passes accuracy transfer, but under the D-047 bars it is not an E2E GO.
  - An attention-share-aware E2E bar or longer-context serving cells would be a new pre-registration, not a
    re-reading of this run.
* Commit the Gate 1.14 code and report locally after review if wanted; do not push.
* Gate 2 stays sealed.

The H100 was released at **2.587 GPU-h**: Default, 0 MiB, 0 clients, 0 ECC. The queue was drained with `queue/STOP`
and `private_cache/` was purged.
[Report](results/gate1_14_model3_sdar_onboard_20261209/final_report/attempt002/summary.md)

## 2026-12-08 — Gate 1.13 closed: principled zero-floor allocator + fast lse (D-045) NO-GO, Gate 2 still sealed

Source base `e182b410`. The Gate 1.13 code is uncommitted: `experiments/gate1_13_*.py` (kernels with
`select_principled` and the fast-lse discovery, policy, runners, Stage 0 forensic, Stage 1 bench, screen, latency,
E2E routing, report, receipts, release) and `tests/test_gate1_13_*.py` (309 H100 tests incl. 173 CUDA, plus 34
interpreter tests on CPU). Prior gate code and `Global_Supervisor/` are imported read-only. The frozen Gate 1.11
kernel `e4fdf1e8…` is unchanged and asserted. Directive: D-045.

**Arm frozen:** `geo:2:disc=fast`.
- R1-Geo: score max_i R / R0^{1/2} on the Gate 1.9 residual; rank-monotone, prefix-closed, no cummin.
- Zero floor, cap 2B, exact BOS fix, ε = 0; all-row FP8 discovery with the adopted fast lse.
- Unified across LLaDA2.2-mini and DG-26B-A4B.
- Route `no_arm_meets_all_bars`: it passed 4K-97, 32K-95 and HE-50 in Stage 2 and failed GW-256. The Renorm-L1 / L2
  arms and the `gf` probe failed 32K-95. No refinement: the miss was not narrow.

**Verdict: NO-GO.**

| D-045 criterion | Result |
|---|---|
| 1. Unified first-principles arm, clean kernels, selector ≤ 1.05x, discovery ≥ 1.5x | **fail**: everything passes (100 % tests, 0 recompiles, one-graph chains, 0 timed captures, 0 privacy findings, discovery 1.64–2.61x) except the selector: 1.063x `select_floored_r1` at LLaDA 128K-95 B = 4 |
| 2. Regime A accuracy | **fail**: passes 32K90 89.49, 32K95 89.10, HE50 81.71 (+6.71 vs Sub-EM@B), DG HE 95.73; fails 4K95 75.90 (78.0), HE35 79.88 (82.0), GW-256 33.07 with 5 / 15 runaways (44.0, ≤ 2) |
| 3. Regime B accuracy | **fail**: passes 4K97 71.79 (+21.41 vs Sub-EM@B), GW-64 43.02; fails 32K97 87.18 (87.5) |
| 4. Attention vs dense and EM@2B | **pass**: 0.604–0.855x EM@2B, CI_hi < 1 on every criterion state |
| 5. Batched E2E | **pass**: 95 % 8x64K 1.225x, 4x128K 1.291x, beats EM@2B; 90 % positive at both |

**Key findings:**
* **Fast lse is a free, exactly lossless 1.12x discovery speedup.** `lg2.approx.ftz` agrees bitwise with
  libdevice log2 on real data, with 130 / 130 identical outputs. The FMA-polynomial `exp2` is slower than the SFU on
  H100. It can be adopted independently of the allocator.
* **A zero floor fails on DG GW-256 again.** `geo` runs to the token cap on items `f1_lse` solves in under 3K
  tokens (5 / 15 vs 1 / 15), as L2-MR did in Gate 1.12.
* **R1-Geo vs prior arms.** It is +3.97 [+0.21, +7.97] over L2-MR on 4K-97, but −4.35 [−7.69, −1.26] vs `f1_amax`
  on 4K-95, and misses 32K-97 by 0.32.
* **Static Stage 0 allocator metrics favoured Renorm**, which then lost 2.3–2.7 pp on live 32K-95. Do not select
  arms with snapshot proxies.
* **Pre-result amendment.** The selector bound was applied to Stage 0 candidates before any Stage 0 result. It removed
  `r1_geo_unit`, the worst-row Renorm forms and R1-Rel.

**Next:**
* Keep fast lse. Do not lock a zero-floor allocator for DG; a DG floor or a model-scoped hybrid needs a new
  pre-registration.
* Put a GW runaway pre-screen before the LLaDA-only waves.
* Gate 2 stays sealed.

The H100 was released at **4.568 GPU-h**: Default, 0 MiB, 0 clients, 0 ECC. The queue ran 44 jobs (45 runs; the one
failure, an infeasible test launch config, is retained). It was drained with `queue/STOP`.
[Report](results/gate1_13_principled_alloc_fast_lse_20261208/final_report/attempt001/summary.md)

## 2026-12-08 — Gate 1.12 closed: unified convex L2-MR (D-043) NO-GO, Gate 2 still sealed

Source base `e182b410`. The Gate 1.12 code is uncommitted: `experiments/gate1_12_*.py` (selector, policy, runners,
Stage 0 forensic, screen, latency, E2E routing, report, receipts, release) and `tests/test_gate1_12_*.py` (62 CPU +
103 CUDA tests). Prior gate code is imported read-only. The frozen Gate 1.11 kernel `e4fdf1e8…` is unchanged and
asserted. Directive: D-043.

**Arm frozen:** `l2x:2:dm=lse`.
- Parameter-free convex L2-MR: minimize Σ_u R_u², `l2_rowmax` marginal, cap 2B, zero floor.
- Exact `bos_subtract`, r = 4, ε = 0, FP8-lse all-row discovery.
- Unified across LLaDA2.2-mini and DG-26B-A4B.
- Route `best_complete_no_arm_meets_all_bars`: no Stage 2 arm met all four bars, and the one `fl=1` refinement
  scored 89.49 against a 32K-95 bar of 89.5.

**Verdict: NO-GO.**

| D-043 criterion | Result |
|---|---|
| 1. Unified, clean kernels, discovery ≥ 1.4x exact | **pass**: 171 / 171 tests (103 CUDA, 0 recompiles on 5 unseen lengths, one-graph chains); selector ≤ 1.021x `select_floored_r1` |
| 2. Lossless headline accuracy | **fail**: passes 32K95 89.87, HE50 80.49 (threshold only), DG HE 96.95; fails 32K90 88.33 (89.5), 4K95 76.44 (79.5), HE35 81.71 (82.5), GW-256 39.52 (44.0) |
| 3. Extreme sparsity | **fail**: passes 32K97 87.95; fails 4K97 67.82 (71.5), GW-64 36.91 (42.0) |
| 4. Attention vs dense and EM@2B | **fail**: DG GW-256 is 1.266x dense; EM@2B target 0.88 missed on DG 128K (0.914) and GW-64 (0.887) |
| 5. Batched E2E | **fail**: 95 % 8x64K 1.214x (pass), 4x128K 1.244x (bar 1.25) |

**Key findings:**
* **Stage 0: FP8 scale refinements do not help.** BOS-excluded scales + exact tile 0 cut RMSE by about 1.5 %
  (bar 20 %). Per-tile scales worsen LLaDA by 15 %. FP32 accumulation changes nothing. The frozen discovery is kept.
* **L2-MR vs `f1_lse`.**
  - Gains on LLaDA 32K: +5.77 at 32K95, +4.23 at 32K97.
  - Significant loss on 4K97: −4.74 [−9.22, −0.41], at identical budget geometry.
  - On DG GW-256 both L2 arms run away to the 32,768-token cap on items f1 solves in under 3K tokens (5 / 15 vs
    1 / 15).
* **The Stage 0 E2 / needle-recall proxy predicted 4K97 gains that did not materialize.** Do not use it as a
  selection proxy.
* The labeled DG HumanEval Stage 0 capture failed at the inherited verifier (partial snapshots used). The
  privacy-scan false positive on the `stage0_decision.json` rule text is handled by a mechanical reviewed exception.

**Next:**
* Do not lock L2-MR. Keep Gate 2 sealed.
* A regime- or model-scoped f1 / L2 hybrid would be a new pre-registered arm, suggested only by exposed cells.
* Add the GW runaway rate (T at the cap) as a cheap pre-screen.

The H100 was released at **4.431 GPU-h**: Default, 0 MiB, 0 clients, 0 ECC. The queue ran 39 jobs: 38 succeeded and
1 failed (labeled). It was drained gracefully with `queue/STOP`.
[Report](results/gate1_12_l2mr_lossless_20261208/final_report/attempt001/summary.md)

## 2026-12-08 — Gate 1.11B closed: `f1_lse` single-arm verification NO-GO, Gate 2 still sealed

Source base `e182b410`. The Gate 1.11B code is uncommitted: thin wrappers `experiments/gate1_11b_*.py` that import
the frozen Gate 1.11 code unchanged (`gate1_11_kernels.py` sha256 `e4fdf1e8…`, asserted everywhere), with tests in
`tests/test_gate1_11b_wrappers.py` (20 CPU tests). Directive: D-041 (`Global_Supervisor/GATE1_11B_F1_LSE_HANDOFF.md`).

**Arm under test:** `f1:2:fl=q:bos=1:disc=afp8:dm=lse`, Gate 1.11's frozen method with per-tile `lse` instead of
`amax`. Matched control: same-discovery FP8-LSE Sub-EM (`sem:1:disc=afp8:dm=lse`, at B and at the own-mask B_lat).
Cells, thresholds and criterion interpretation were frozen before the lease
(`stage1_verify_accuracy/attempt001/frozen_verification_spec.json`).

**Verdict: NO-GO.**

| D-041 criterion | Result |
|---|---|
| 1. 94/94 kernel tests on `e4fdf1e8`, `lse` discovery ≥ 1.4× exact | **pass** (incl. 0 recompiles on 5 unseen lengths; this closes the Gate 1.11 caveat) |
| 2. Attention ≤ per-state dense bound and < EM@2B | **fail**: LLaDA 32K B = 4 is 0.619 (bound 0.60); 128K B = 4 is 0.518 (bound 0.50) |
| 3. Accuracy thresholds | **fail**: LLaDA HE 79.27 (79.5), 32K95 84.10 (89.0), 32K97 83.72 (87.5), 4K95 76.41 (77.5). Passes: 4K97 72.56, DG HE 97.56, GW-256 46.38, GW-64 43.09 |
| 4. Same-discovery FP8-LSE Sub-EM | **fail**: HE +4.27 [−2.44, +10.98]; 4K95 +4.41 [−0.13, +9.06]; 32K95 −5.77 vs Sub-EM@65 |
| 5. Batched E2E ≥ 1.15× / ≥ 1.25× and < EM@2B | **pass**: 1.231× (8×64K) and 1.292× (4×128K); method / EM@2B 0.909 and 0.907 |

**Key findings:**
* `lse` is not the LLaDA fix. Against Gate 1.11 `f1_amax` it scores +2.99 on 4K97 (the cell that selected it) and
  +0.61 on HE. It loses −5.00 on 32K95, −3.83 on 4K95 and −1.92 [−3.08, −0.77] on 32K97, the last significant.
  On LLaDA, `f1_lse` is below Gate 1.9 exact R1 on all 5 cells.
* On DG, `lse` passes every threshold: HE +2.44, GW-256 +7.02 and GW-64 −2.83 vs `amax`, all CIs including 0.
  The floor removes starvation collapse: GW-256 is +26.67 [+6.56, +53.16] vs no-floor R1.
* `lse` discovery is about 30% slower than `amax` (1.78× vs 2.54× exact at LLaDA 32K B = 4). That is what pushes
  LLaDA B = 4 attention above the D-041 bounds.
* **Correction to the Gate 1.11 variance caveat.** The same arm rerun gives item-for-item identical RULER4K-97
  results (paired diff exactly 0). The LLaDA pipeline is deterministic for a fixed kernel, so Gate 1.11's 2.58-point
  qp32-vs-afp8 gap came from numerically different discoveries, not stochastic trajectory noise.

**Next:**
* Do not lock `f1_lse`. Keep Gate 2 sealed.
* A model-scoped discovery mode (`amax` on LLaDA, `lse` on DG) would be a new, separately pre-registered arm; the
  split is suggested only by exposed panels.
* Alternatively, investigate the remaining FP8-vs-exact gap on LLaDA directly.

The H100 was released at **2.576 GPU-h**: Default, 0 MiB, 0 clients, 0 ECC. 17 queue jobs, 0 failed, graceful
`queue/STOP`.
[Report](results/gate1_11b_verify_f1_lse_20261208/final_report/attempt001/summary.md)

## 2026-12-07 — Gate 1.11 closed: NO-GO, Gate 2 still sealed

Source base `e182b410`. The Gate 1.11 code is uncommitted, in `experiments/gate1_11_*.py` with tests in
`tests/test_gate1_11_*.py`; SHA-256 hashes are in the stage receipts and the frozen spec.

**Frozen method:** `f1:2:fl=q:bos=1:disc=afp8:dm=amax`.
* Single-launch all-row native-FP8 e4m3 WGMMA discovery: every query row, per-tile amax, exact BF16 mandatory
  tiles.
* Floored R1: floor ⌊B/4⌋, cap 2B, r4.
* Exact bos_subtract, the zero-copy BOS-0 fold, FoldLists + FoldedSparse, zero offline ε.
* The pre-registered rule plus addendum001 chose amax, then f1. The summed margin was f1 −7.40 vs fm −15.87.

**Status:** D-039 criteria 1, 2 and 4 pass; both criterion-3 groups fail.

| Cell | Score | Target | Pass |
|---|---|---|---|
| RULER32K95 | 89.10 | 89.0 | yes; ≥ FP8 Sub-EM@B_lat, +1.92 |
| RULER4K95 | 80.24 | 77.5 | yes |
| DG HE | 95.12 | 94.5 | yes |
| DG GW-64 | 45.92 | 42 | yes; ≥ Sub-EM@B_lat, +23.3 |
| LLaDA HE | 78.66 | 79.5 | no; +6.10 vs FP8 Sub-EM@B, CI [−0.61, +12.80] |
| 32K97 | 85.64 | 87.5 | no |
| 4K97 | 69.58 | 71.5 | no |
| DG GW-256 | 39.37 | 44 | no |

Every LLaDA miss is within the paired CI of Gate 1.9's exact-discovery R1 (−2.4 to −4.0), but all point the same
way.

**Latency** (own real masks vs fused SplitDense / paged FA4; all strictly below dense and EM@2B):

| State | Discovery vs exact | B = 1 | B = 4 | B = 8 |
|---|---|---|---|---|
| LLaDA 32K | 1.95–2.66× | 0.757 | 0.550 | 0.478 |
| LLaDA 128K | 2.83–3.50× | 0.702 | 0.445 | 0.419 |
| DG 45K | 2.21× | 0.441 | — | — |
| DG 128K | 2.59× | 0.272 | — | — |

DG 45K misses its ≤ 0.44 target by 0.001.

**Key finding:** the Gate 1.6–1.10 Triton discovery kernels never pipelined, because `do_not_specialize` on tensor
strides blocks Triton's divisible-by-16 specialization and therefore cp.async. Letting the strides specialize
(they are length-independent) made all-row FP8 discovery 2–3.5× faster than exact.

**Stage 3.5:**
* Full 20-layer CUDA-graphed batched decode: method 1.247× at 8×64K and 1.315× at 4×128K, vs EM@2B 1.123× and
  1.177×.
* Parity on real prompts: cosine 0.9963, argmax 1.0. The random-token gap comes from MoE router near-ties.
* Gate 1.10's E2E passed `U × quota` per request, so its batched numbers were measured at about 2B. Its published
  files are left unchanged.

**Next:**
* Keep this exact rule.
* Pre-register a powered accuracy check (repeated trajectories on 4K97, 32K97 and HE; a larger DG GraphWalks
  cohort) to separate a ~2-point FP8 effect from trajectory noise. The item bootstrap understates run-to-run
  variance: two arithmetically equivalent runs differ by 2.58 on 4K97 with a CI that excludes 0.
* If the effect is real, try a budget-only change at 97% skip.

**Caveat:** the kernel tests ran before the final launch-table retune; production clean replays recorded 0
compiles. `results/<gate>/private_cache/` (Triton caches, mode 0700) is not gitignored.

The H100 was released at **4.186 GPU-h**: Default, 0 MiB, 0 clients, 0 ECC.
[Report](results/gate1_11_finalize_fp8_allrow_20261207/final_report/attempt001/summary.md)

## 2026-12-07 — Gate 1.10 closed: NO-GO, Gate 2 still sealed

Source base `e182b410`. The Gate 1.10 code is uncommitted, in `experiments/gate1_10_*.py` with tests in
`tests/test_gate1_10_*.py`; SHA-256 hashes are in the stage receipts.

**Frozen method:** `f1:2:fl=q:bos=1:disc=fp8:dm=amax`.
* Floored R1: floor ⌊B/4⌋, cap 2B, r4.
* Exact bos_subtract and the BOS-0 fold.
* One-stage native-FP8 Q_probe discovery with per-tile amax: 8 rows per head on LLaDA, 32 rows per Q128 block
  on DG.
* The pre-registered rule chose amax, because lse cost +3.19% (limit +3%).

**Status:** all six D-037 groups fail.

| Cell | Score | Target | Pass |
|---|---|---|---|
| RULER32K95 | 89.10 | 89.0 | yes; matches FP8 Sub-EM@B_lat, +0.38 |
| DG HE | 95.12 | 94.5 | yes |
| DG GW-256 | 46.24 | 44 | yes |
| 4K95 | 76.14 | 79 | no |
| 4K97 | 53.36 | 72 | no |
| LLaDA HE | 46.95 | 80 | no; −23.78 vs FP8 Sub-EM@B |
| 32K97 | 84.74 | 87.5 | no |
| DG GW-64 | 34.86 | 42 | no |

**Latency** (own real masks vs fused SplitDense / paged FA4):

| State | B = 1 | B = 4 | B = 8 |
|---|---|---|---|
| LLaDA 32K95 | 0.79 | 0.66 | 0.57 |
| LLaDA 32K97 | 0.68 | 0.55 | 0.47 |
| LLaDA 128K | 0.81 | 0.58 | 0.53 |
| LLaDA 4K95 | 0.97 | — | — |
| DG 45K | 0.49 | — | — |
| DG 128K | 0.31 | — | — |

FP8 discovery is only 1.3–1.6× cheaper than exact discovery, because the per-tile epilogue bounds it.

**Stage 3.5:**
* A full-model CUDA-graphed LLaDA2.2-mini decode-step engine is in `experiments/gate1_10_batched_e2e.py`. HF
  parity: cosine 0.9917, argmax 29/32.
* Batched decode-step speedup: 1.04–1.21×, vs 1.04–1.17× for EM@2B. Dense attention is 12–42% of the step;
  MoE dominates. The ≥ 1.30× E2E target is infeasible for attention-only methods at these shapes.
* SGLang 0.5.16 serves LLaDA2 natively but has no sparse hook.

**Key diagnostic:** the LLaDA collapses come from Q_probe row subsampling, not FP8.
* With all 32 rows as FP8 probes: 4K97 scores 72.15 and HE 79.88, both within noise of exact discovery.
* But qp32 costs 1.10–1.26× dense on this kernel.

**Next:**
* Do not chase E2E with attention alone on LLaDA2.2-mini.
* An R1 successor needs cheap all-row FP8 scoring, or a ranking selector that tolerates probes.
* The floored marginal `fm` is the leading DG GW-256 candidate: 47.96 on exact discovery. Pre-register it with a
  powered LLaDA check.

The H100 was released at **4.378 GPU-h**: compute mode Default, 0 MiB, 0 clients, 0 ECC.
[Report](results/gate1_10_fp8_floored_r1_20261207/final_report/attempt001/summary.md)

## 2026-12-06 — Gate 1.9 closed: NO-GO, Gate 2 still sealed

Source base `e182b410`. The Gate 1.9 code is uncommitted, in `experiments/gate1_9_*.py` with tests in
`tests/test_gate1_9_*.py`; SHA-256 hashes are in the stage receipts.

**Stage 1 found no sub-linear discovery that pays off.** The A1-FP8 coarse pool keeps R1 retained mass and
needle coverage. But its read plus top-M costs as much as the exp2 exact discovery, so the A5 refresh chain is
1.07–1.94x dense. The dense-with-summary alternative (Direction B) is 1.97–3.06x. The branch decision was
"none".

**Stage 2 froze `r1:2:bos=1`, one rule for both models.** The rule is R1 residual mass with an exact
per-layer budget, cap 2B, bos_subtract, r4 and zero offline ε. bos_subtract wins every screen. R2, rc2, cap
4B and A5 lose or tie.

**Stage 3 reproduced the screens output for output** at 4K97 73.53, 4K95 77.83, 32K95 89.49, HE50 81.10
(46.1% skip) and DG GW64 44.03. The new cells are DG HE50 95.73, 32K97 89.10 and DG GW256 **19.72** (a collapse: EM@B scores 48.29 at the same skip; this cell was not screened).

All six GO criterion groups fail. Accuracy thresholds pass except RULER4K95, which scores 77.83 against 80.

**Latency vs fused SplitDense (real masks):**

| State | Batch 1 | Batch 4 | Batch 8 |
|---|---|---|---|
| LLaDA 4K97 | 0.93 | — | — |
| LLaDA 4K95 | 0.98 | — | — |
| LLaDA 32K95 | 0.90 | 0.75 | 0.67 |
| LLaDA 128K | 1.05 | 0.75 | 0.69 |
| DG 45K | 0.52 | — | — |
| DG 128K | 0.36 | — | — |

R1 beats Exact Mass at the same budget: +28.88 at 4K97, +13.41 vs Sub-EM@B on HE50, and +30.90 on DG GW64.
Against canonical EM@B on DG GW256 it scores −28.58. It loses at the same cost: −3.83 [−7.74, −0.15] at 4K97 and −4.55 [−7.60, −1.60] at 4K95 vs the
same-discovery Sub-EM@B_lat. The reason is that the R1 refresh costs 34 µs more than Gate 1.8's fused EM
selector at 32K.

The agent session was killed at 09:30Z. The lease then idled from 10:54 to 15:45Z (4.9 GPU-h), so Stage 3
was reduced and Stage 3.5 was skipped.

The H100 was released at 10.443 GPU-h: compute mode Default, 0 MiB, 0 compute clients, 0 ECC errors.

Next:
* Do not pursue sub-linear discovery or dense summaries on this consumer.
* A successor must make R1 selection nearly free, by validating the built parallel fast path or fusing R1
  into discovery, and re-measure B_lat.
* Alternatively, R1 may only be worth it where attention dominates (DG) or at batch ≥ 4.

[Final report](results/gate1_9_sublinear_rmass_20261206/final_report/attempt001/summary.md) ·
[GO/NO-GO](results/gate1_9_sublinear_rmass_20261206/final_report/attempt001/go_no_go.json) ·
[H100 verification](results/gate1_9_sublinear_rmass_20261206/final_report/attempt001/gpu_release_verification.json)

## 2026-12-06 — Gate 1.8 closed: NO-GO, Gate 2 still sealed

Source base `e182b410` (uncommitted Gate 1.8 code in `experiments/gate1_8_*.py`, tests in
`tests/test_gate1_8_*.py`). Stage 1 built:
- a 4:1 GQA exact discovery with an exp2 variant (0 recompiles);
- a one-launch split/BOS-0 merge, which also serves as the fused SplitDense baseline;
- pool discovery;
- a fused Wave selector, bit-identical to `wave_select_v2`, whose fixed-count mode is the
  same-kernel Exact Mass selector.

No Stage 2B commit-sync variant (rc2-pool, carry-c2, cap 1.5B) passed the pre-registered rule.
W1's rule was frozen on the new kernels.

Stage 3 reproduces Gate 1.7 W1 output for output on all frozen-ε cells (RULER4K 97/95 73.14/80.36,
RULER32K 95/97 89.87/86.41, DG GW-45K 64/256 39.64/46.18, DG HumanEval 94.51). Non-transductive
LLaDA HumanEval fails: ε transfers to 66% skip, 57.32. W1 stays at 0.80–0.92× fused SplitDense at
LLaDA B=1 (1.19× at 128K) and 0.84–1.01× batched. Same-kernel Exact Mass is cheaper even at 3B. At
its B_lat it ties or leads W1 at 4K (W1 −3.69 at 4K97, −0.47 at 4K95) with fewer calls. DG W1 is
0.49×/0.38×.

A harness defect that penalized EM packing was found and fixed before any conclusion (050).

The H100 was released at 3.757 GPU-h: Default, 0 MiB, 0 clients, 0 ECC.

Next: do not pursue rc2 refreshes for latency. Any successor must beat EM@3B on the r4 schedule and
replace transferred ε with a pre-registered per-request budget rule.

[Final report](results/gate1_8_commit_sync_fast_20261205/final_report/attempt001/summary.md) ·
[GO/NO-GO](results/gate1_8_commit_sync_fast_20261205/final_report/attempt001/go_no_go.json) ·
[H100 verification](results/gate1_8_commit_sync_fast_20261205/final_report/attempt001/gpu_release_verification.json)

## 2026-12-05 — Gate 1.7 closed: REDESIGN, Gate 2 still sealed

Source base `e182b410` (uncommitted Gate 1.7 code in `experiments/gate1_7_*.py`, tests in
`tests/test_gate1_7_*.py`). Two winners were frozen before Stage 3:
- W1 `wave_qk_bos0_rc2`: Wave selection, no tail, BOS-0, plus a commit-synchronized refresh at
  call 2.
- W2 `capmass2b_estra_rc2`: zero-calibration capped exact budget, ESTRA tail, rc2.

Both were verified in full mode on 8 exposed cells. Neither beats Exact Mass @2B. At LLaDA RULER4K
97% both gain about 6 pp over Wave-JTC but stay 8 pp below all-kept. W2 collapses on DG GW-45K
B=256 (19.78).

Against a tuned exact split-KV dense, the LLaDA sparse path is at parity at 4K and slower at ≥32K.
W2 is 2.8–3.3× dense. The Gate 1.6B "7.58× vs dense" claim is withdrawn: FA4 `num_splits` is
inert for the LLaDA GQA layout. LLaDA attention is only 0.2–0.3% of S/N. DG W1 runs at 0.50×
dense attention, but n=15 GraphWalks cannot rank methods (±20 pp implementation-noise floor).

The H100 was released at 11.50 GPU-h: Default, 0 MiB, 0 clients, 0 ECC.

Next: redesign around a cheap commit-time refresh and a split, fused sparse consumer. Drop tail
compensation from the claim. Pre-register Gate 2 before opening any reserve.

[Final report](results/gate1_7_dllm_native_alg_20261205/final_report/attempt001/summary.md) ·
[H100 verification](results/gate1_7_dllm_native_alg_20261205/final_report/attempt001/gpu_release_verification.json)

## 2026-12-04 — Gate 1.6 Wave-JDTC closed with partial calibration

Source base `e182b410`. The H100 operator samples and source hashes were
verified, including 10,000-draw ratio intervals. The numerical speed gate
passed on the three synthetic geometries. The benchmark process aborted
after writing its timing receipts. The LLaDA RULER4K disjoint calibration
fit ε = 0.5 and 0.875 for the 95% and 97% targets. The rest of Stage 2,
the native development matrix, and the mechanistic ablations are pending.
Keep Gate 2 sealed.

The H100 was restored to Default mode at 06:32 UTC, with 0 MiB use, zero
compute clients, and zero ECC errors. Reservation wall time was 14.967
hours, 28 minutes past the cap. The original holder had exited and its
private MPS server required ownership-verified cleanup. A further GPU
attempt requires a new reservation window, a host-side deadline, and a
resolution of the disjoint HumanEval calibration cohort.

[Partial closeout](results/gate1_6_wave_jdtc_20261203/final_report/attempt001/summary.md) ·
[H100 verification](results/gate1_6_wave_jdtc_20261203/final_report/attempt001/gpu_release_verification.json)

## 2026-11-23 — GraphWalks pinned runtime recovered

Attempts 005–007 reached no model launches. The original package overlay
on `PYTHONPATH` supplies vLLM 0.30.0, Torch 2.13.0+cu130 and Triton 3.7.1
to the pinned interpreter. The full runtime identity matched the sealed
45K execution at `6247172d`. Both vLLM extensions and the native model
and FA4 modules imported on the H100 host, with one CUDA device visible.
Use the documented launch environment and qualify the controls on a
fresh lease in the next unused follow-up attempt. No model was launched
during recovery.
[Worker instructions](results/diffusiongemma_graphwalks_global_20261121/FOLLOWUP_WORKER_HANDOFF.md#bind-the-recovered-runtime-before-reserving-the-gpu) · [Host preflight](results/diffusiongemma_graphwalks_global_20261121/independent_review/attempt008/runtime_preflight.json)

## 2026-11-23 — Worker handoff for GraphWalks selector replay and 90K pilot

The approved follow-up starts from 45K source `6247172d` and results
`b5c2d608`. Replay a small set of exposed 45K BFS questions on identical
native states, then run a single count-calibrated 90K BFS point near 74%
GLOBAL skip with LOCAL dense. The pilot has 12 graphs and five arms,
or 60 scored requests plus calibration and qualification. Reserve the
other 26 graphs for conditional confirmation. The handoff specifies
paired clean timing against exact mass and corrected FULL for a viable
candidate. No follow-up runs have started.
[Worker instructions](results/diffusiongemma_graphwalks_global_20261121/FOLLOWUP_WORKER_HANDOFF.md)

## 2026-11-23 — GraphWalks 45K selector diagnosis

Execution source `6247172d`. Re-decoded and rescored all 800 BFS rows.
At B512, C-gate skipped 7.47 pp more GLOBAL tiles than V2 and most of
its −.0942 F1 gap came from missing final responses. At B256 and B128
V2's point F1 trailed BLASST mainly on jointly parsed outputs, where
both precision and recall were lower. The B128 pooled work match masked
substantial per-layer reallocation and longer V2 denoising. A small
shared-state, equal-count replay and a one-point 90K BFS pilot near 74%
GLOBAL skip are proposed. The diagnosis was CPU-only.
[Selector diagnosis and follow-up](results/diffusiongemma_graphwalks_global_20261121/independent_review/attempt007/README.md)

## 2026-11-23 — Independent review of the completed GraphWalks 45K sweeps

I independently rescored 1,130 distinct saved outputs covering all 1,370
published entries in the 30-graph development and 50-graph BFS sweeps.
The reported F1, work totals and paired intervals reproduce. The strongest
V2 comparison was against BLASST at B=64. The F1 gap was +0.1342 on the
mixed 50 BFS graphs and +0.0770 on the 31 previously untouched BFS graphs,
where the pointwise interval includes zero. On those 31, V2 used 30% more
GLOBAL consumer tiles and 31% more denoising calls than BLASST. Exact mass
had the highest observed F1 and fewest consumed GLOBAL tiles at B=64.
C-gate B=256 remains a candidate versus mass for higher F1 with less
consumer work. Its interval includes zero and achieved sparsity differs.
The remaining 45K reserve consists of 31 parent-finding graphs. Historical
GPU release is verified by the sealed receipts. Both panels were accuracy only.
[Independent review](results/diffusiongemma_graphwalks_global_20261121/independent_review/attempt006/README.md).

## 2026-11-23 — DiffusionGemma GraphWalks 45K BFS sweep complete

Source `6247172d`. The 50-question BFS panel independently rescored all 800 rows across four methods and four budgets. It used 560 new scored generations, 240 imported development scores and six fresh control qualification generations. LOCAL, prefill and commit remained dense.
The full cohort had 6 of 24 sparsity-matched pairs, and the 31 previously untouched questions had 2 of 24.
V2-CTI had the highest F1 point estimate on the full cohort at B=512, with 0.5270 F1 and 42.03% achieved GLOBAL sparsity.
C-gate V2-CTI had the highest F1 point estimate on the previously untouched subset at B=256, with 0.5677 F1 and 74.34% achieved GLOBAL sparsity.
The H100 returned to Default with zero compute clients, memory use and uncorrected ECC errors.
At B=64 on all 50 graphs, V2-CTI beat BLASST-CTI by 0.1342 F1 at a 0.365 percentage-point sparsity gap. The pointwise paired 95% interval was [0.0032, 0.2693]. On the 31 previously untouched graphs the matched gap was 0.0770 with interval [-0.0985, 0.2567].

[Verified BFS report](results/diffusiongemma_graphwalks_global_20261121/attempt004/publication/attempt001/summary.md) · [Independent verification](results/diffusiongemma_graphwalks_global_20261121/independent_review/attempt005/final_audit.json) · [Completion](results/diffusiongemma_graphwalks_global_20261121/attempt004/final_complete.json)

## 2026-11-22 18:18 UTC — GraphWalks 45K BFS sweep running

Execution source `6247172d` extends the sealed `4f73e316` panel from
results commit `45d71345`. The 50 original BFS questions are frozen in
attempt004. All six native qualification requests matched their prior-lease
controls. The coordinator independently decoded the 240 imported scores
and began the 560 missing generations. One worker uses the fresh H100
reservation attempt004. The coordinator will independently rescore and
publish each cohort, then restore the original GPU mode.

[Protocol](results/diffusiongemma_graphwalks_global_20261121/BFS_45K_PROTOCOL.md) ·
[Cross-lease controls](results/diffusiongemma_graphwalks_global_20261121/attempt004/cross_lease.json) ·
[Generation plan](results/diffusiongemma_graphwalks_global_20261121/attempt004/generation_plan.json) ·
[Stage log](results/diffusiongemma_graphwalks_global_20261121/attempt004/events.jsonl)

## 2026-11-22 — DiffusionGemma GraphWalks 45K development sweep complete

Source `4f73e316`. The 30 paired development graphs yielded 570 independently
rescored rows, with 506 new scored requests, 64 reused rows
and 160 new count-only requests. LOCAL remained dense.
Corrected FULL, PIECEWISE and all-kept matched exact trajectories on 30/30 graphs.
All-kept macro F1 was 0.2652. BLASST-CTI first crossed the 0.05 F1-loss
threshold at B=256 with F1 0.2030 and 68.71% GLOBAL sparsity. Exact mass
first crossed at B=64 with F1 0.0656 and 92.78% sparsity. Neither baseline
crossed the 20% mean-call inflation threshold. Both value methods had
higher point F1 than exact mass at B=64 within 0.5 percentage points
of achieved sparsity. Both paired 95% intervals include zero, and
all four deterioration contrasts had a sparsity mismatch at an endpoint.
The H100 returned to Default with zero compute clients, memory use and uncorrected ECC errors.
The 62 unexposed 45K graphs remain in the confirmation reserve.

[Verified report](results/diffusiongemma_graphwalks_global_20261121/attempt003/publication/attempt001/summary.md) · [Completion](results/diffusiongemma_graphwalks_global_20261121/attempt003/final_complete.json) · [Release verification](results/diffusiongemma_graphwalks_global_20261121/attempt003/gpu_release_verification.json)

## 2026-11-22 05:52 UTC — GraphWalks 45K accuracy sweep cut over

Accuracy attempt003 is active on multi-models at `4f73e316`, with the existing
H100 reservation attempt003. The prior scheduler and its watchers stopped
after the final 45K B=512 BLASST count worker sealed. The coordinator verified
80 candidate scored imports, four mass targets and the sealed BLASST counts.
The new BLASST fits determine final scored-row compatibility. Separate
count-only calibration is running.

The frozen matrix has 570 scored rows across 30 development graphs. There are
15 BFS and 15 parent-finding graphs. The 62 remaining untouched 45K graphs are
reserved for later confirmation. This panel uses one instrumented pass per
missing row, preserves dense LOCAL work, and independently rescores saved
outputs before releasing the GPU.

[Protocol](results/diffusiongemma_graphwalks_global_20261121/ACCURACY_45K_PROTOCOL.md) ·
[Cutover receipt](results/diffusiongemma_graphwalks_global_20261121/attempt003/cutover.json) ·
[Preparation receipt](results/diffusiongemma_graphwalks_global_20261121/preparation/attempt003/rendered/receipt.json) ·
[Stage log](results/diffusiongemma_graphwalks_global_20261121/attempt003/events.jsonl)

## 2026-11-22 13:31 HKT — GraphWalks 45K accuracy-only worker assignment

The next panel uses 30 paired 45K graphs, with 15 BFS and 15 parent-finding
problems. Four sparse selectors run at B=512, 256, 128 and 64. The three
controls run once per graph. The matrix has 570 scored generations. At the
handoff checkpoint, 80 compatible rows would leave 490 new scored
generations. Changing all three previously scored BLASST thresholds would
raise that to 514. Count-only calibration is additional.

The original coordinator was active at `89b5d1b6` under reservation
attempt003, running 45K B=512 BLASST count calibration. The worker will
preserve the completed trials and cut over to a fresh 45K attempt. The new
panel is for development. Its 62 remaining untouched 45K graphs stay
reserved for a later held-out comparison.
[Worker handoff](results/diffusiongemma_graphwalks_global_20261121/WORKER_HANDOFF.md) ·
[Existing stage log](results/diffusiongemma_graphwalks_global_20261121/attempt002/events.jsonl)

## 2026-11-22 03:53 UTC — GraphWalks baseline discovery reached the B=512 extension

The live attempt002 coordinator at `89b5d1b6` and reservation attempt003
were verified from the host. Both value-aware refresh comparisons passed
native parity. Page-native discovery increased median clean W by 0.05%
and 0.51% for V2-CTI at 45K and 90K, and 0.31% and 0.48% for C-gate.
All four sparse arms retained the reference refresh path.

The 16 exposed development graphs had all-kept mean F1 0.250 and 1,334.375
calls per request, weighting the four strata equally. BLASST-CTI crossed the
0.05 F1-loss threshold at B=256 with a 0.125 loss. Exact mass first crossed
at B=128 with a 0.0625 loss. Every initial budget had fewer macro-average
calls than all-kept. The planned B=512 extension is running and the final
mild/stressed pair is pending. The six completed BLASST calibrations missed
the 0.5 percentage point matching tolerance by absolute gaps of 0.81–3.37
percentage points. Confirmatory work matching will be checked on the
untouched cohort. Independent CPU verification will audit the completed
transition and rerun the official scorer over sealed confirmation tokens.

[Refresh and calibration audit](results/diffusiongemma_graphwalks_global_20261121/independent_review/attempt003/baseline_checkpoint.json) ·
[Initial development strata](results/diffusiongemma_graphwalks_global_20261121/independent_review/attempt003/initial_development/development_strata.csv) ·
[Live coordinator](results/diffusiongemma_graphwalks_global_20261121/attempt002/events.jsonl).

## 2026-11-21 17:44 HKT — GraphWalks worker takeover

Campaign attempt002 is active at execution commit `89b5d1b6` under
reservation attempt003. Repaired dense and all-kept controls, sparse
qualification and sampled dense attention profiling passed. Mass and
BLASST-CTI retained the reference refresh implementation after separately
timed candidate comparisons. V2-CTI refresh qualification is running.
The count-calibration split and held-out reserve are still sealed. The worker
handoff defines the baseline stress crossing, matched-work validation,
independent F1 and deployment criteria, and same-lease recovery.
[Worker handoff](results/diffusiongemma_graphwalks_global_20261121/WORKER_HANDOFF.md) ·
[Monitor and recover](results/diffusiongemma_graphwalks_global_20261121/DOWNSTREAM_RESTART.md)

## 2026-11-21 09:01 UTC — GraphWalks sparse qualification passed on the recovered H100

Independent CPU verification reproduced all 14 native qualification scores from
the saved output tokens. Repaired all-kept matched corrected FULL and PIECEWISE
on both development graphs. Exact mass and BLASST-CTI passed page-native
refresh parity under reservation 002. Both candidates increased median clean W
in both length bins.

The reservation 002 holder and keeper exited during BLASST. Its compute worker
sealed both results, then the next V2 worker failed before model initialization.
The orphaned private MPS service was shut down and the device restored to
Default before acquiring reservation 003. All three controls passed fresh
replay in qualification attempt003. Tokens, ordered canvas calls, and work
matched the previous reservation on both graphs. Campaign attempt002 started
at `89b5d1b6` and passed the sparse operator gate under a persistent host user
service. All four sparse methods passed native qualification and independent
rescoring. Dense attention profiling is running before refresh comparisons
and calibration. The confirmation reserve remains sealed and both scientific
endpoints remain pending.

[Recovery](results/diffusiongemma_graphwalks_global_20261121/coordinator/attempt003/README.md) ·
[Cross-reservation parity](results/diffusiongemma_graphwalks_global_20261121/coordinator/attempt003/cross_reservation_parity.json) ·
[Native qualification](results/diffusiongemma_graphwalks_global_20261121/attempt002/qualification_complete.json) ·
[Active campaign](results/diffusiongemma_graphwalks_global_20261121/attempt002/events.jsonl) ·
[Independent qualification audit](results/diffusiongemma_graphwalks_global_20261121/independent_review/attempt002/README.md).

## 2026-11-21 06:32 UTC — GraphWalks all-kept repair qualified and sparse campaign running

The shared GraphWalks sparse consumer at `937e6ea8` now uses the pinned
native FA4 dynamic bidirectional path and the split count resolved from
native geometry. On 30 live GLOBAL states at 45K and 90K, the old consumer
differed from the native output in 3,290,982 BF16 elements. The repaired path
matched all 62,914,560 elements while consuming the selected page tables.
Four heterogeneous selected-page tests passed against independent FP64.

Both repaired all-kept requests reproduced the earlier corrected FULL
output hashes and complete canvas trajectories, with independent official
F1 of 1.0 and 0.0 at 45K and 90K. The fresh three-arm qualification sealed
exact parity for both graphs. Clean 45K and 90K request times were 26.25 and
46.80 s for corrected FULL, 29.63 and 51.20 s for PIECEWISE, and 34.44 and
60.60 s for all-kept. [Consumer parity](results/diffusiongemma_graphwalks_global_20261121/qualification/consumer_parity/attempt002/README.md) ·
[Three-arm receipt](results/diffusiongemma_graphwalks_global_20261121/qualification/attempt002/controls_complete.json)

Campaign attempt001 is running under the same H100 reservation at
`89b5d1b6`. The sparse operator check passed, including thin heterogeneous
support, a one-query long-prefix input and a held map reading changed live
values. The serial coordinator proceeds through native sparse qualification,
refresh profiling, calibration, development, held-out evaluation, independent
verification and release. Both scientific endpoints are pending.
[Sparse operator receipt](results/diffusiongemma_graphwalks_global_20261121/attempt001/qualification_sparse_operator/final_complete.json) ·
[Progress](results/diffusiongemma_graphwalks_global_20261121/attempt001/events.jsonl) ·
[Recovery](results/diffusiongemma_graphwalks_global_20261121/DOWNSTREAM_RESTART.md)

## 2026-11-21 05:31 UTC — GraphWalks study stopped at verified partial status

The pinned evaluator, source preparation, sampler parity, corrected FULL,
PIECEWISE, and 45K all-kept records are complete. The 90K all-kept audit
completed, but its clean replay became unresponsive and the owned worker was
terminated after identity verification. Value-aware, BLASST-CTI and exact-mass
arms were not launched. No claim about F1 deterioration or latency is
supported. The H100 reservation was released in DEFAULT mode with zero memory
and zero utilization. A fresh immutable continuation is required.

[Partial report](results/diffusiongemma_graphwalks_global_20261121/partial_report/attempt001/README.md) ·
[Release receipt](results/diffusiongemma_graphwalks_global_20261121/partial_report/attempt001/gpu_release_verification.json)

On `multi-models`, the GraphWalks evaluator and initial native qualification
are pinned to `2a314d61`, from worker handoff `3b141e16`. OpenAI's
`be6cc6ec` shorter release passed 12 evaluator cases against the official
grader. The fresh rendered inputs contain 200 distinct graphs across the
45K and 90K BFS and parents strata. The historical source rows were
checksum-verified. The frozen split has 16 development graphs, 16
calibration graphs and 152 confirmation graphs outside the historical pool.

Corrected FULL and PIECEWISE agreed on both native qualification outputs
and their denoising trajectories. All four separate clean timings matched
the corresponding audit records. Independent CPU token decoding and the
official grader agreed. The sampler observer passed 30 native state and RNG
checks across five real canvas sizes. All-kept and sparse qualification
are in progress under the campaign-owned H100 MPS reservation. Both
scientific endpoints remain open.
[Worker handoff](results/diffusiongemma_graphwalks_global_20261121/WORKER_HANDOFF.md) ·
[Preparation receipt](results/diffusiongemma_graphwalks_global_20261121/preparation/attempt002/rendered/receipt.json) ·
[Sampler gate](results/diffusiongemma_graphwalks_global_20261121/qualification/sampler/attempt001/final_complete.json).

## 2026-11-20 17:54 UTC — LLaDA RULER4K130 accuracy curves complete

Frozen source `a46df4eb` and continuation `9d70ad67`. All 36 cells passed
independent verification, covering 4,680 generations on the same 130 prompts.
The grid uses targets 90, 93, 95, 95.5, 96 and 97%. The plot and CSV give
achieved denoising tile sparsity. Temporal T ports the historical top-1
flip EMA to Gaussian32 V2-CTI with unit initial weight.

At the 96% target V2-CTI scored 76.28 at 95.90% achieved. At the 97%
target cumulative D128 scored 58.00 at 97.07% achieved. The first worker
exited during 97% mass generation. Its six sealed 95.5% cells and 97%
mass calibration carried into attempt002. The GPU reservation was released
in Default mode with zero compute clients and 0 MiB used. No active worker.
[Figure and data](results/llada22_ruler4k130_accuracy_curves_20261120/attempt002/publication/attempt001/README.md) ·
[Protocol](results/llada22_ruler4k130_accuracy_curves_20261120/attempt002/protocol.json) ·
[Study](results/llada22_ruler4k130_accuracy_curves_20261120/README.md).

## 2026-11-20 13:59 UTC — LLaDA RULER4K130 value-aware panel complete

Frozen execution source `3dde0f92`. Verified 1,040 scored requests and 1,040
clean replays. Fresh dense, all-kept, mass and BLASST controls replayed
historical outputs, calls and work. V2-CTI at 95.15% scored 81.45 and ran
at 2.204 s. It gained 14.74 points over mass with a mean W ratio of 0.908.
Against BLASST-CTI the gain was 1.81 points with paired 95% interval
[-0.69, +4.64]. C-gate and confidence variants scored 79.78 and 79.37 at
95.57% and 95.67%, respectively. Both score intervals against BLASST
include zero. Cumulative D128 scored 77.32 at 95.33%. No active worker.
H100 released in Default mode with zero clients, memory use and ECC errors.
[Report](results/llada22_ruler4k130_value_s96_20261120/attempt001/publication/attempt001/README.md) ·
[Protocol](results/llada22_ruler4k130_value_s96_20261120/attempt001/protocol.json).

## 2026-11-20 10:49 UTC — LLaDA2.2-mini high-sparsity baseline sweep complete

Execution source `9a5015a5`. The user selected a five-point accuracy loss
relative to all-kept FA4 (81.63). Both baselines met it at nominal 98%.
Mass scored 45.60 at 96.66% measured denoising sparsity. BLASST-CTI scored
26.92 at 97.11%. At nominal 96.5%, mass scored 66.71 at 95.50% and
BLASST-CTI scored 79.64 at 95.59%. The five-point threshold for both
methods lies between the latter two tested settings if loss is monotone.

Verification rescored all 780 native requests and checked quota and
calibration receipts. The first setting carries forward the sealed
measurement from the original stopping-rule attempt. The comparison used
the previous 130 prompts; latency was outside the sweep. The private H100
reservation was released in Default mode with zero clients and 0 MiB used.
[Report](results/llada22_ruler4k130_sparsity_sweep_20261120/attempt002/summary.md) ·
[Verification](results/llada22_ruler4k130_sparsity_sweep_20261120/attempt002/verification/attempt001/verification.json).

## 2026-11-20 09:33 UTC — LLaDA2.2-mini RULER4K130 complete

Verified execution commit `edd2be14`. The same 130 archived prompts as the
DiffusionGemma panel were retokenized for LLaDA with official task caps and
seed 42. All 20 denoising layers were eligible. Prefill and commit were dense.

All 910 audit and 910 clean requests passed verification. Official score /
mean clean seconds: dense Flash SDPA 81.24 / 2.114, dense FA4 80.74 / 2.132,
all-kept FA4 81.63 / 2.145, mass 82.53 / 2.143, BLASST-CTI 81.40 / 2.143,
V2-CTI 81.40 / 2.170, cumulative D128 81.53 / 2.193. The sparse arms skipped
68.13–69.15% of denoising tiles and 23.33–23.81% of overall mapped tiles.
Accuracy intervals include zero for both value-aware methods versus mass
and BLASST-CTI. GPU restored to Default with zero clients, 0 MiB and zero
uncorrected ECC errors. No active worker or follow-up launch.
[Report](results/llada22_ruler4k130_s70_20261120/attempt001/publication/attempt001/README.md) ·
[Protocol](results/llada22_ruler4k130_s70_20261120/attempt001/protocol.json) ·
[Qualification](results/llada22_ruler4k130_s70_20261120/qualification/attempt003/final_complete.json).

## 2026-11-20 (Hong Kong) — RULER4K130 GLOBAL-only completed

Verified execution commit `3374d8a2`. Seven arms completed all 910 primary
requests and 910 clean replays at seed 42. Official score / mean clean request
latency in ms: corrected FULL 90.00 / 217.52, PIECEWISE 90.00 / 244.83,
all-kept 88.97 / 259.39, mass ranking 89.67 / 263.70, BLASST-CTI 88.90 /
263.24, V2-CTI 88.64 / 262.93, cumulative D512 88.21 / 280.71.
The four sparse arms skipped 68.83–69.66% of GLOBAL consumer tiles.
V2 used fewer denoising calls than the sparse baselines. Neither value-aware
arm showed higher score than exact mass ranking or BLASST-CTI.

Done: independent token rescoring, full source/threshold/work/clean audit,
synthetic overhead probes and 13-prompt native V2 copy-reduction replay.
Native buffer reuse moved mean request-median latency from 245.85 to 245.89
ms with exact support/output/trajectory parity. GPU released in DEFAULT
mode with zero clients, 0 MiB and zero uncorrected ECC errors. Running: none.
Use the report for paired intervals, workload limits and phase accounting.
[Completed record](results/diffusiongemma_ruler4k130_global70_20261120/attempt001/final_report_attempt001/README.md).

## 2026-11-18 15:44 UTC — STOPPED AT USER REQUEST; GPU released

The computational worker and all automatic coordinators/monitors stopped. Owned
reservation 002 was released at 15:43:35 UTC. Verified DEFAULT mode, 0 MiB used,
no compute processes, no uncorrected ECC errors, and an available UUID lock;
the holder, private MPS server and keeper exited. Nothing will auto-resume.

All 2,012 Stage A audit requests completed and were independently rescored:
FULL 253/503, PIECEWISE 253/503, all-kept 250/503, mass ranking 251/503.
Actual mass GLOBAL sparsity is 91.1558457162%, including mandatory support and all
calls. Clean timing saved FULL 63 (one complete shard) and PIECEWISE 10 (partial
shard); the other arms have none. All 73 saved clean records match audit outputs
and trajectories, with zero timed capture/JIT/retry events. The interrupted
request and KeyboardInterrupt evidence are preserved without a fabricated record.

Stage A remains incomplete; the calibration target is unfrozen and no adaptive
calibration or evaluation has started. There is no clean full-cohort latency or
speedup claim. Any continuation requires explicit user instruction, a fresh lease
and new immutable continuation leaves. Frozen evidence and failed attempts remain
intact. Stop/setup checkpoint:
results/diffusiongemma_longbench503_k8192_20261117/stop_20261118/attempt001/README.md.

## 2026-11-18 15:10UTC — LongBench StageA generation complete; timing ongoing

Verified08c3a962;executionf0b48064/sourcefreezea255497c unchanged. Full503
FULL/PIECEWISE/allkept/mass auditgenerationcomplete (2012requests/32shards).
SupplementalCPUintegrity andindependentofficialrescoreagreeall2012:FULL253,
PIECEWISE253,allkept250,mass251correct/503. FULL/PIECEWISEhashes503/503agree.
MassactualGLOBALconsumer91.1558457162%(eligible26075244800,kept2306134880),
mandatory+allcalls included. reference_worktargetunfrozenpendingStageAfull
clean/scoring/audits;noadaptivecalibration. CleanFULLshard001running. Ownlease
002held,oneGPUworker,900shealth/ECC0. Reportleaf:
results/diffusiongemma_longbench503_k8192_20261117/attempt002/supplemental_stage_a_review/attempt001/README.md.
All remainingclean+StageB+finalaudits/report/releasepending;nospeedupclaim.

## 2026-11-17 13:38UTC — LongBench finalprotocol frozen; StageA launched

Sourcefreezea255497c,executionf0b48064. Finalprimaryattempt002 under
results/diffusiongemma_longbench503_k8192_20261117; immutableprivate/execution.
NewMPSlease002 all9path audit-clean/cross-process gates pass,originalthree
controls exactlyreplayed,66CPUcasespass. Qualification sealed in
attempt001/final_qualification/attempt002; explicitoriginal-sharedFP32
Cgatethresholdboundary retained,nostrictFP64identityclaim. Priorfailedold
D512/MPSlease001evidence andnormalrelease preserved.
StageAcorrectedFULLshard001running;firstprimaryrecordpending. Noadaptive
calibration/accuracy ormassreferenceworktargetyet. Coordinatorawaitsfull2012
references+score+clean/audit beforeStageB. Ownlease002held,oneworker,900shealth.
TaskWORKER_HANDOFF/attempt002README containexactpaths.

## 2026-11-17 12:28UTC — LongBench MPS recovery; no primary generation

Checkpointe74941d6. All9final native/control/selector audit-clean andcross-process
replays passed, then original fullD512 standalone122617-key profile failed
illegaladdress andfaulted ownedMPS(error807). Oldsources/evidence unchanged;
sourceint32offsetoverflow consistent,not sanitizerproved. Ownedlease001
normallyreleasedDEFAULT0MiB0processesECC0;freshlease002held with900shealth.
NewMPS allpath replay queuequalification_recovery/attempt001 active from
execution_revision010;freshcoordinatorattempt002 waits before finalfreeze.
Safe32Koriginal/boundedD512profilepasses:8.039/.09375GiBextra,21.039/15.885ms,
identicalmasks,modelabsent. Originalfull128Kdidnotpass. Primary0,calibration0,
massreferenceunfrozen. TaskWORKER_HANDOFF/worker_handoff contain exactpaths.

## 2026-11-17 11:18 UTC — LongBench final qualification active; primary0

Checkpoint80136103; task root diffusiongemma_longbench503_k8192_20261117/attempt001.
64CPU checks and18six-method integrated audit/clean smoke requests pass with
zero allocation retries. All503prompts prepared;230middle-truncated. Partial
native sampler and90native cache-content checks pass. One strictFP64 C-gate
mask difference is explicitly adjudicated as an original-sharedFP32 threshold
boundary; failed gate/diagnostic preserved, no threshold oraccuracy tuning.
Final native/control/method audit-clean and cross-process qualification runs
sequentially from immutable snapshots. OwnGPUreservation remains held with
900shealth. No primary panel or calibration, no frozenmassworktarget yet.
See task WORKER_HANDOFF and numerical_contract_amendment.json for exact limits.

## 2026-11-17 — LongBench503 revision002 picked up; development gates in progress

Verified development commit c80694a4, original pickup a66f9785. New task root
results/diffusiongemma_longbench503_k8192_20261117/attempt001; source namespace
experiments/diffusiongemma_longbench_20261117. Prior tasks released; own private
MPS reservation/attempt001 now held with automatic900s health, one worker.
Real-row gate fix/128 optional-prefix quota CPU checks pass; all503 prompts
prepared (230 middle-truncated). Operator paged/D512 gates and common128K FULL
initialization/repeats pass within their documented scope. New FA4 native cache
integration/all-method full-model/cross-process qualification remain pending.
No primary panels or adaptive calibration started; no frozen mass target yet.
See task WORKER_HANDOFF.md and attempt001/README.md for exact partial status,
failed development attempts and remaining work. Historical results preserved.

## 2026-11-17 — AIME K960 mass ranking COMPLETE; H100 released

Source9fc261e7,protocol942aa35c,new immutable root
results/diffusiongemma_mass_k960_20261117/attempt001. K960 retains15optional
KV64prefix tiles plus all mandatory current/boundary tiles. Only quota changes
from completedK1920; dense refresh/fullD512/r4/native/runtime settings unchanged.
All historical/failed/stopped scopes and separate LongBench assignment preserved.

Official45/90(50.00%) at49.9562%actual pooledGLOBALconsumer sparsity; seeds42/
43/44correct16/17/12. NativeFULL47/90,all-kept50/90,half-mass47/90,V2-CTI48/90,
K192047/90. VersusK1920,-2.22pp,question-cluster95%[-8.89,+4.44],4wins/6losses.
Previously examined exploratory cohorts; matched pooledwork does not establish
matched requestallocation or noninferiority. No threshold calibration/Kretuning.
Refresh0%sparse,held69.4448%,selected-refresh-mask69.4660% counted separately.
N/request296.78,startedC23.13,committedC22.13,N/C12.83,T5591.8;stop/cap51/39,
threecanvases reach48calls. Full totals/support/discovery work in reportCSV/JSON.

All90 independent official rescores agree;8shards,10CPU/72CPU-CUDA cases,
9historical control replays,5clean timing cells pass,zero timedcapture/JIT.
Source/model/input/scorer/shard/budget/privacy/fairness/history audits pass;
5326protected files,17checkpoint hashes unchanged;no failed new workers.
AIME29seed42 cleanmedianK96013.515614s versusFULL9.418015,all-kept13.715948,
half-mass17.465837,K192014.106740;distinct native trajectories,no cohort speedup.

Report: results/diffusiongemma_mass_k960_20261117/attempt001/final_report/attempt001/README.md.
Portable evidence:publication/attempt002/manifest.json,105sanitizedfiles,
independentpublication_audit/attempt002. Exactpaths/hashes:worker_handoff.json,
final_complete.json. H100 releaseverified DEFAULT,0MiB,0processes,ECC0,lockfree,
ownedMPS/keeperexited;3151.352s exclusive allocation(.8754h),notGPUbusy seconds.
No remaining own worker orGPUwork;final scientific review mayread frozenfiles.

## 2026-11-17 — Fixed-prefix mass + dense refresh COMPLETE; H100 released

Verified generation source79aeffe1; analysis/recovery sources throughf1ad0ee4.
New source experiments/diffusiongemma_prefix_20261117; protocol597f6052 in
results/diffusiongemma_prefix_dense_refresh_20261117/attempt001. Completed fresh
d752f667 and supervisor review unchanged. Exactly two changes: fixed optional
prefix30/2 KV64 tiles plus mandatory canvas, and dense refresh through the
unchanged fresh D512 consumer with three held calls. No calibration/K tuning,
sampler/runtime/LOCAL changes or October sparse implementation.

AIME47/90 (52.22%),36.51% actual GLOBAL sparsity; HE158/164 (96.34%),49.80%.
Fresh half-mass47/90 and149/164; nativeFULL47/90 and158/164; all-kept50/90
and157/164. HE paired+5.49pp,[+1.22,+10.37],13wins/4losses; AIME0pp,
[-11.11,+11.11],three seeds clustered byquestion. Previously examined exploratory
joint intervention; no isolated-change, noninferiority or cohort speedup claim.

All254requests/16shards,10CPU/48GPU checks,18exact historical replay requests,
independent official rescore0differences and8clean timing cells pass; zero timed
capture/JIT. Source/model/scorer/input/shard/privacy/fairness,4693protected
files and17full checkpoint hashes pass. Refresh sparsity0;held50.70/70.99%;
selected masks counted separately. Two analysis-helper failures preserved and
recovered in new leaves; no generation/scoring reruns due to those errors.

Report: results/diffusiongemma_prefix_dense_refresh_20261117/attempt001/final_report/attempt003/README.md.
Portable evidence: publication/attempt002 (182sanitizedfiles), independent
publication_audit/attempt002 under that attempt. Exact paths/hashes/limitations:
worker_handoff.json, report_selection.json, analysis_failures.json. H100 release
verified DEFAULT,0MiB,0processes,ECC0,lock available,MPS/keeper exited;4729.298s
exclusive allocation. No own worker or pending GPU work. No automatic resume.
Separate LongBench preparation/peer notes below remain preserved unchanged.

## 2026-11-17 — Full503 LongBench worker assignment prepared, revision002

User authorizes all503 LongBench v2 items on fresh DiffusionGemma, six selectors
plus native FULL/PIECEWISE/all-kept, with kernel optimization before final panels.
Explicit clarified budget:128 optional prefix KV64 tiles (K8192) PLUS all
mandatory current/boundary tiles. Stage A completes full503 controls/mass results
and binds actual pooled mass sparsity; only then Stage B independently count-
calibrates threshold methods to that measured target and runs full503 panels.
No fixed50/85/98% target, no full-panel calibration trials or accuracy tuning.
Uniformr4 selected-support refresh/held semantics remain; this does not import
the other task's dense-refresh behavior. ThinkingON/8192 output and common128K
with disclosed middle truncation; clean full-cohort timing required against FULL.

Worker handoff: results/diffusiongemma_longbench503_k8192_20261117/WORKER_HANDOFF.md.
Contract: docs/DIFFUSIONGEMMA_LONGBENCH503_K8192_20261117.md.
Dispatch message: MESSAGE_TO_WORKER.md beside handoff; assignment.json and
preparation_receipt.json bind revision002. Superseded initial preparation is
archived. No worker spawned or new LongBench implementation/generation launched.
The separate prefix/dense-refresh AIME/HumanEval task retains its reservation;
new worker may prepare CPU files but must wait for verified release/handover.
All running/completed experiments and frozen sources remain untouched.

## 2026-11-17 — LongBench v2 readiness audit: fresh Gemma needs adaptation

CPU/source-only audit; no new generation, reservation or sparse-source edits.
All frozen project/upstream hashes still match; 12 existing CPU tests pass.
The launcher remains AIME/HumanEval-only, max_model_len=12288. Pinned text
config supports 262144 positions; a new experiment limit needs GPU qualification.
Found a partial-canvas C-gate integration issue: native observer returns 256
padded rows while Gate.weights asserts history length equals actual query rows.
CPU reproduction passes 256 and raises for 128/255. Fix valid-row observation
and accounting or guarantee full-canvas headroom, without changing native math.
This boundary was avoided by completed short-prompt panels.
Cumulative D512 materializes 16 GiB tile means at 128K plus same-size temporaries;
streaming/chunking and new length/memory/operator gates are required before launch.
Freeze explicit cohort, token limit, thinking/output policy, scorer and sparsity:
fresh Gemma's thinking-on/8192/~50% differs from old LongBench128/K512/~98%.
Prompt construction must explicitly set thinking and canonical final-channel
scoring; do not import old sparse selectors or silently reuse benchmark thresholds.
Evidence: results/diffusiongemma_longbench_readiness_20261117/attempt001/README.md.
No new benchmark was launched; historical evidence remains unchanged.

## 2026-11-17 — Independent supervisor review of fresh DiffusionGemma complete

Reviewed completion commit `d752f667` on `multi-models`; no new model generation
or CUDA evaluation. Independently reproduced all 2,286 primary and 164
superseded official correctness values. Seven focused CPU tests pass. Verified
full checkpoint/source/input/scorer/shard identities, 878 published artifacts,
816 historical and 492 preserved files, and byte-identical C-gate 60+30 joins.
Primary worker reports and completed campaigns remain unchanged.

Length-adapted V2 leads observed AIME accuracy (54/90 versus BLASST 48/90)
at 45.08% versus 45.05% GLOBAL sparsity. Independently checked prompt-length
tertiles also match within 0.20 percentage points; gains are +1/+3/+2 correct.
Individual-request sparsity still differs (mean absolute 2.90 points), and the
paired question-clustered interval is [-4.44,+17.78] accuracy points. No
superiority claim. Cumulative D512 is promising; C-gate's HumanEval 159/164
at 67.84% sparsity is a distinct operating point, not a matched-50% result.
The qualified eager compiler backend and separate all-kept consumer control
remain essential qualifications; default Inductor drift is unresolved.

Independent report: `results/diffusiongemma_supervisor_review_20261117/attempt001/README.md`.
Machine-readable audits, paired contrasts, allocation and validity checks are
alongside it. Full tables remain in diffusiongemma_result_tables_20261117.
No clean full-cohort speedup demonstrated. H100 read-only check: DEFAULT,
0 MiB, no compute processes; no reservation acquired. No experiment running
or new launch authorized by this review. Supervisor scientific review complete.

## 2026-11-16 18:04 UTC — Fresh DiffusionGemma study COMPLETE; H100 released

All18panels/2286primaryrequests complete; independent canonical official
rescore haszero differences. Source/model/scorer/input/shard/privacy/fairness/
historical-integrity audits pass. Original sources remain unchanged;16panels
and60partialCgaterecords inherited explicitly with original hashes,120missing
requests continued after8exactnew-owner replays. SupersededV2HE164results
also preserved and rescored separately. All18fixedrequesttimingcells pass
output/N/C/T/physicalwork andzero timedcapture/JIT.

AIMEFULL47/90;allkept50;mass47;V248;BLASST48;length-V254;Cgate48;
cumulative53. HEFULL158/164;allkept157;mass149;V2157;BLASST158;
length/Cgate/cumulative159. Fullsparsitymisses reported; noaccuracyretuning,
no superiority/noninferiority orfullcohortspeedup claim fromtheseexploratory
previouslyexaminedcohorts. NativeInductor numericcause unresolved; allresults
useexplicitlyqualified graph-preserving eager compilerbackend/FA4/MPS.

Report: results/diffusiongemma_fresh_methods_20261113/attempt004/final_report/attempt003/README.md
Evidence: attempt004/publication/attempt002/manifest.json;878sanitizedfiles
Final handoff/marker: attempt004/worker_handoff.json and final_complete.json
Resource release verified: reservationattempt003 released18:02:11UTC; DEFAULT,
0MiB,noGPUprocesses,zeroECC,lockavailable. No further execution pending.
Supervisor independent scientific review remains pending. Verified source/
report baseline c99f0cfd; completioncommit recorded inGitlog.

## 2026-11-16 — Fresh Gemma explicitly resumed in attempt004

User requested continuation after the second pause. New immutable generation
root results/diffusiongemma_fresh_methods_20261113/attempt004 (protocolcec143c7),
new reservation/attempt003 held, one worker and automatic900shealth. Sources
5ba6a779/2bf78471 preserve qualified selectors/native/runtime. Oldpause remains
immutable. Exact8request replay gate precedes missing30CgateAIME at frozen
tau.09487735836 and cumulativeAIME calibration+90. Sixteen completed panels
are explicitly inherited; original recordprotocol hashes stay intact. Current
identity: attempt004/private/active_worker.json. Coordinator847897; waiting
postprocessor848824 (verifyliveidentities). Canonical markup-preserving
scoring remains mandatory; no benchmarkaccuracy scored before generation.
Finalscoring/diagnostics/timing/audits/report/release remain required.

## 2026-11-13 16:27 UTC — USER PAUSED; H100 FREED

User requested stop/free resource and will explicitly request continuation.
All fresh Gemma workers/coordinators stopped. Reservation released16:25:20UTC;
DEFAULT compute mode,0MiB,noGPUprocesses,UUID lock available. Do not relaunch.

Saved2166/2286primaryrequests: all9HumanEval+7AIMEpanels complete; C-gateAIME
60/90partial (frozen tau.0948773584); cumulativeAIME unstarted.120requests
remain. Superseded V2 HE164panel preserved separately. No official benchmark
accuracy scored yet; canonical token-preserving scoring qualification passed.
Source/protocol, public/private record joins and816historical+492preserved
filehashes verified. Resume snapshot has646byte-identical sanitized copies.

Authoritative resume: `results/diffusiongemma_fresh_methods_20261113/RESUME.md`.
Exact missing cells/calibrations/hashes: attempt003/pause/attempt001/. New
reservation/immutable continuation/replay gates required; old released lease
and partial attempts must not be overwritten. Main-agent review/report and
all remaining generation/postprocessing await explicit continuation.

## 2026-11-13 15:12 UTC — Fresh Gemma running; canonical scoring is mandatory

Current generation root `results/diffusiongemma_fresh_methods_20261113/attempt003/`
(protocol5b2a34bd). All9 HumanEval generation panels and AIME controls/mass
complete; AIME V2-CTI active, followed by BLASST/length-V2/Cgate/cumulative.
No official benchmark accuracy has been scored. Persistent H100 reservation
held, one worker, automatic900shealth. Verify live identities before action.

Critical scoring correction: vLLM display text strips special channel markers.
Use `dg_fresh_score_canonical.py` / `dg_fresh_independent_audit_canonical.py`;
they decode immutable IDs with the bound checkpoint tokenizer, preserving
markers, then apply unchanged official extraction/scoring. All1476 HE outputs
exactly match native HF canonical decode; all original displays/IDs preserved.
Postprocessor is `attempt003/postprocessing/attempt002`, waiting coordinator
PID1029736/start85082297 (verify). Old post001 stopped before scoring. No
generation/sampler/mask/threshold changes accompany this representation fix.
Worker handoff and IMPLEMENTATION.md contain all amendments and limits.
Final scoring/diagnostics/timing/audits/report/release remain active work.

## 2026-11-13 13:07 UTC — Fresh Gemma count-search amendment running

Current frozen generation root is `results/diffusiongemma_fresh_methods_20261113/attempt003/`
(protocol5b2a34bd, binding57205004). Original attempt002 preserved: four reusable
HE controls/mass plus one superseded V2 panel. No benchmark accuracy scored or
used. One-sided bisection missed nonmonotonic count response; new two-sided
log-grid/refinement changes proposal logic only, same six count-only prompts
and ten-candidate limit. All selector/native/runtime sources unchanged;
threshold misses and final drift retained without accuracy retuning. Persistent
reservation held, one H100worker,900shealth. Full progress in worker handoff.
All generation/scoring/audits/report/release remain active work.

## 2026-11-13 — Fresh Gemma campaign qualified and running

Final frozen root `results/diffusiongemma_fresh_methods_20261113/attempt002/`,
protocol a97908fd; bound at58a65ea7. Fresh six selectors/customkernels from
mathematicalbrief, uniformr4/no sticky/carry;GLOBAL5/11/17/23/29only,D512,
all current/boundarytiles mandatory,LOCAL/prefill/commit native dense.
Ninearms inclfreshFULL/PIECEWISE/allkept, AIME90+HE164=2286finalrequests,
thinkingON8192caps. Serialcoordinator startedHumanEvaldenseFULL; no results
orcalibrationaccuracy claimed yet. Worker mutable progress:
`results/diffusiongemma_fresh_methods_20261113/WORKER_HANDOFF.md` section12.

Materialruntimeamendment before finals: defaultnativeInductorfailed cross-
process reproducibility despite sameRNG/canvas/weightfingerprints/layer0
attention. NativeeagerFFN/logitsmatch; selectedmode3 backend=eager/customops
all retainsactualFULL/PIECEWISEgraphs andFA4. Four native crossprocess traces,
36method/controlrequests+18finalsourcereplays exact;newFULLsameoutput/N14as
PIECEWISE andzero warmcaptures. Do notpoololdInductoraccuracy/timings.
Native sampler/acceptance/re-noising/EOS/stoppingunchanged. D512upstream
sparse-listbinding failedpartialmaskgate; newindependentTritonconsumer
passes53operator+42adversarialchecks(.004gate), rows32/cachedheldlists
profile-selected;allfailed/partialattemptspreserved. No previousproject
sparse implementations read/copied/imported during this freshcampaign.

Persistentreservation results/diffusiongemma_fresh_methods_20261113/reservation/
attempt001 held, exclusive/privateMPS,automatic900shealth. Native private
logitcapturefilledrootdisk duringdiagnosis;checksum-verifiedsecondaryvolume
relocationpreservesoriginalprivatepaths; nohistoricalevidence removed.
Prepared194taskprompts re-encodeexactwiththinking;gold/template/source/model
bindings frozen. Next: all18panels withindependent6prompt countcalibrations,
o final retuning; clean timing/commonstateoperator/scorer/source/shard/
privacy/fairness/historyaudits,report,thenverifiedrelease. Othermodels and
historicalGemma stopguardsremainunchanged; no remotepush.

## 2026-11-13 — Fresh DiffusionGemma comparison assigned by handoff

User reopens DiffusionGemma for a new AIME26/HumanEval comparison of V31,
V2-CTI, BLASST-CTI, length-V2-CTI, native C-gated V2-CTI and full-dimensional
cumulative-bound selection. Worker brief:
`results/diffusiongemma_fresh_methods_20261113/WORKER_HANDOFF.md`.
Verified starting HEAD 7e254312. No new sparse implementation, worker, model
generation or GPU reservation launched by the preparing agent.

User explicitly chose fresh sparse code without reading/copying earlier sparse
implementations; validated native runtime, upstream FA4 primitives, prompts,
scorers and reservation infrastructure may be reused. Also explicitly chose
uniform four-call reuse, no sticky retention and no cross-canvas carry for all
six methods. Old stopped/failed Gemma attempts and guards remain immutable;
this is new scope, not resuming their coordinators.

Cached checkpoint config verified: revision f7f5b7f5fa82ffc52addd066915886d497f5517b,
GLOBAL layers 5/11/17/23/29, D512 with 16 Q/2 KV heads; LOCAL dense, D256,
16 Q/8 KV heads; canvas256. Full-dimensional means D512 here, and CTI covers
every current-canvas/boundary tile. Default study settings retain thinking ON,
8192 output cap on both tasks, AIME30x42/43/44 and HumanEval164x42. Target is
50% GLOBAL physical denoising tiles including mandatory support, not overall
attention. Fresh corrected FULL dense, matched PIECEWISE dense and all-kept
controls plus six sparse arms: 2286 final requests. Optimize/qualify kernels
before final calibration and full generation. Worker must check live GPU state,
freeze identities and maintain reservation/900-second health monitoring.

## 2026-11-11 — Weekly group-meeting report prepared

Six main slides plus one denoising/setup backup and brief speaker notes:
`results/weekly_group_meeting_20261111/attempt001/slides.md`.
Narrative: online value/query motivation, task-dependent failure, diagnostic
findings, three tested refinements, full results, interpretation and next step.
Counts verified against the completed publication and supervisor review;
source fingerprints in receipt.json. No new experiments or historical edits.

## 2026-11-11 — Main-agent review of the online-value investigation complete

Reviewed worker commit 7e254312. Independent CPU-only review at
`results/llada_online_v2_investigation_20261110/supervisor_review_20261111/attempt001/`
contains report, review script, aggregates, per-question outcomes and audit.
Official rescoring reproduced 879 focused/full plus 134 continuation scores
with zero differences; 96 shards, 38 shams, source/input/model-stat/scorer
bindings, calibration/allocation/N/C/T/publication/paired joins and 1492
historical hashes pass. No new native generation. Fresh host check confirms
H100 DEFAULT mode, 0 MiB and no clients.

Report accepts the numerical results with scientific limits. Joint length+
retained is 28 AIME/131 HE, scalar 21/135, separate cumulative D128 32/135;
all six new full sparsities are 48–52%. No consistent online improvement.
The actual adapter uses ordinary masked FA4 on refresh and held calls;
preserve-mass is selector state only, not refresh-only corrected output.
Exact-budget selected-state errors do not show universal BLASST fidelity
superiority. Query identity sometimes changes consequential masks, but scalar
results do not establish a general gate improvement. D128 repairs 16 (3/3),
fails 02/04; joint partially repairs 04 (1/3). No unique AIME cause identified.
Broad diagnostic questions remain open: no online D128/centered/execution-reset/
R1 full arm, limited seed-42 causal coverage, exact prompt positions in five
probes only. Worker results remain immutable; no additional GPU work scheduled.

## 2026-11-11 — Online-value investigation: completed panels and bounded diagnostics

Worker source through641029e0; frozen protocol and fullpanel choices committed
before generation, original numerical snapshot224f8f11/model e4f77d25;
batch1/native sampler/originalFA4/MPS/reuse4unchanged. Report and supervisor
hand-back: `results/llada_online_v2_investigation_20261110/publication/attempt001/README.md`
and `results/llada_online_v2_investigation_20261110/WORKER_HANDOFF.md` section13.

All chosen full HE164/AIME90 panels complete: jointlength+retained131/28,
scalarhistory135/21, separatefullD128cumulative135/32, all sixfullSP48–52%.
BLASST historical128/33; nativeCgate137/22. No general online gain established;
fullD128 is a separate costly full-information direction, not improved onlineV2.
Exact countmatchedselectedheads have similar/slightlylowerlengthV2attention
error thanBLASST; no universal mask-fidelity deficit proved. Finalaccuracy
and lower attention error remain distinct. D128 restoresAIME16all3seeds,
but02/04stay0/3; causal explanationunresolved.

134nativecontinuations/38exactshams include later4K andnonuniformhistorysites.
HE110queryweightpermutationrepairswith2tilechanges(58->56kept,14/16exacthead
counts);naturalcountcausalsensitivity,notperfectbudgetproofornewmethod.
Actualweightedriskvoterparity57states,395/6480voteschangeidentity. Scalar
fullresults donotshowconsistentimprovement. Eventhistorysemanticdistinction
measured,notprovenaccuracybug; nativeLLaDAT2T/loop/editsarenotmonotoneunmasking.

Independent879focused/fullrescoresand134continuationrescoresmatch,96shards,
102traces+5extrareplays,1492historicalfilesunchanged;private/source/count/
scorer/privacychecks pass. Fullpanel exactprompt/generatedallocation unavailable
(relativeKVthirds retained;fiveprobe requests exact), and no nativecentered/
onlineD128/executionreset/everycallrefresh candidate promoted. Failures/nulls
preserved. Previouslyexaminedexploratorycohorts; pairedquestionbootstrap,
no speedup/noninferiorityclaim. Resource release receipt will close this entry.

## 2026-11-10 — Online V2 investigation handed off for worker execution

User prioritizes online V2-CTI (with possible length adaptation) and query
protection, while authorizing the full-information method as a separate
direction using full-D128 values. Detailed worker brief and mutable hand-back:
`results/llada_online_v2_investigation_20261110/WORKER_HANDOFF.md`.
Prepared against verified HEAD ccf1027d. No new implementation, generation,
calibration, worker or GPU reservation launched by the preparing agent.

Worker should perform source/runtime/replay gates, focused causal/native
comparisons on AIME failures and successes plus HumanEval controls, then
promote minimal online/gate refinements and evaluate the independent D128
method. The handoff specifies full panels, calibration, qualification, resource
locking, audits, metrics and the worker's required completion update for
main-agent review. The older proposal's projected full-information suggestion
is superseded; keep its historical document unchanged.

Additional source finding: LLaDA uses T2T rewrites, loop escape and structural
edits, not monotone unmasking only. The gate observes greedy x0/p0 before some
native operations and uses (~mask_index)|mt2_index as accepted. Audit whether
this differs consequentially from executed stability; no causal bug claim yet.
Proposed online changes are evidence-gated: full-D value ablation, retained
state plus length adaptation, centered scale if implicated, and minimal
execution-consistent stability history. First/reset gate protection remains4.

## 2026-11-10 — Causal follow-up proposal awaiting user review

User requests a concrete proposal before implementation/evaluation. Read-only
aggregation and source review completed at verified HEAD ccf1027d; no new
model requests, GPU work or reservation. Proposal and reproducible sanitized
evidence: `results/llada_value_causal_proposal_20261110/attempt001/`.

New distinction: on AIME02/04 BLASST is3/3 each while dense Flash is0/3;
all-kept is0/3 and1/3. On16 both dense controls and original V2 are3/3,
while length-V2/Cgate are0/3. Short prompts06/08 succeed for both refinements.
Thus dense-preservation failure and BLASST's beneficial departures must be
separated. Length adaptation versus original V2 has6wins/6losses in the
shortest tercile and1/5 in the middle: shortest-only deficit is relative to
BLASST, not the treatment effect of length adaptation. HumanEval Cgate's
15wins over BLASST include12all-kept successes; its15AIME losses include
only4all-kept successes. Completed-review artifact hashes verified unchanged.

Proposal: restore common native states on selected failures and successes,
isolate allocation/mask/held-age/query-weight effects with native continuations
and official scores; then test a distinct global-reference cumulative omission
error selector if supported. It is not streaming V2 or singleton V3a. Keep
native Cgate first/reset4 and compare true row identity against scalar/permuted
weights at matched work before promoting a gated candidate. Full AIME90 and
HumanEval164 remain proposed, not launched. No claim of identified root cause
or guaranteed accuracy improvement. Prior studies/stopped scopes unchanged.

## 2026-11-10 — AIME allocation, diagnostic-coverage and length analysis

User asked why lengthV2/Cgate lose toBLASST and whyBLASST is shorter. New
offline analysis only, no nativeforward/CUDA/reservation:
`results/llada_aime_failure_analysis_20261110/attempt001/README.md`.
Script `scripts/llada_aime_failure_analysis.py`, source based on57272a80;
dependency/publication/1462historical hashes and privacy pass. Existing private
outputs used only for numeric extraction/repetition counts; no text published.

LengthV2 andBLASST prompt-tercile sparsities match within.35–1.06pp; all net
accuracy deficit in shortestprompt group12vs21, threeproblems02/04/16give9
BLASST-onlyseed successes. MeanrequestSPdifference2.94pp,79/90within5pp.
EarlierIoU.998is plainV2,per-headcountretuned,128–320key all-keptstates;
635/1072allkept,70mandatory-only. It never measured deployedlengthV2 masks.
Actualthreshold CPUreplay: AIME lengthV2/BLASSTIoU.940,SP19.42/19.93%,
error/valueRMS.005514/.006700. Earlyerror does not explain lowernativeaccuracy;
97%ofeligiblefullAIMEwork at>=1024keys is outside that capture coverage.

Cgate AIME44.93%SP22/90 vsBLASST51.02%33/90. On15BLASST-onlysuccesses,
Cgate is muchdenser(28.24vs49.43%meanrequestSP),all15numericanswersparsed,
zerooutput/safetycaps. Gate uniform4selectionshare81.36%HEvs45.87%AIME;
native weight/lifecycle andallocation differ, but exactcausalharmunidentified.
BLASST meanTshorter chiefly onboth-wrong requests. WithlengthV2,22shared
successes3303/3304tokens;54sharedfailures5613/7817explain96.6%netextraT.
N/C9.010vs8.980,so fewer canvases,notfastercanvasconvergence. BLASSTmedian
5011exceedsplainV2/Cgate4325/4466; no significantpairedmeanTgap against those.
Do not claim fulltrajectorymasksimilarity, earlyEOSrootcause, or universal
BLASSTsuperiority. Report specifies the missinglate-statecausaldiagnostic.

## 2026-11-10 — LLaDA refinement final review complete

Completed authorized scope: nine HumanEval arms1476requests and seven AIME
arms630requests,total2106. Worker handoff/execution_scope_change records user
instruction to stop AIME after retained-support V2; later hybrid/early2arms
were cancelled before generation. All nine HumanEval arms remain complete.
Generation sourcecc1c2996/binding1222dfe9, original variants/spec efd3cee2.
Final review/report:
`results/llada_value_refinement_20261108/final_review_20261110/attempt002/`
with publication001/README.md,results.csv,paired.json,allocation.json,
calibration.json,summary.json,scored_records.jsonl,audit.json.

Independent official rescoring reproduces all2106scores.128shards,28source
hashes,19model-file stats,private output/prompt/count/seed/cap joins,calibration
selection/allocation totals,1462historical hashes pass. All-kept historical
replay exact on all254requests. Qualification20CPUtests/80CUDAFP32cases and
native replay gates retained. Failed generation-attempt001CPUdiagnostic and
failed final-reviewattempt001zero-counter assumption remain immutable.

AIME correct/90:denseFlash34,allkept29,V2 26,BLASST33,Cgate22,length25,
retained28. HumanEval correct/164:134,138,124,128,137,135,128,hybrid130,
early2Cgate130. Length adaptation stabilizes allocation but AIME N grows47.4%
with one fewer correct than V2. Cgate strongHE but weakAIME. Retained-state
and hybrid do not establish consistent gains; early2HEregresses while adding
73.4%discoveryQK. Four final sparsity misses retained (AIMEV2/Cgate/retained,
HEV2), no accuracy-directed retuning. PairedAIMEintervals cluster3seeds/problem.
Correct hybrid accounting includes its secondQKpass. No clean speedup claim.

No generation workers/coordinator remain. Report/privacy/numeric audits done;
publication commit96c7c2b4. Reservation released and DEFAULT restored at
2026-11-10 02:42UTC,H1000MiB/37C/0%,no compute processes. See
publication001/resource_release.json and final_complete.json for verified
closure. Automatic900shealth continued;
174checks through02:33UTC,maxgap900.41s,no driverfailures/multiplecomputeclients.
Historical/failed/stoppedDiffusionGemma scope preserved. STATE.json legacy.

## 2026-11-08 09:52 UTC — HumanEval refinements scored; AIME active

Active root remains `results/llada_value_refinement_20261108/attempt002/`,
sourcecc1c2996/binding1222dfe9; coordinator319637. All nine HumanEval panels
complete1476requests, official CPU scoring at `partial_humaneval/attempt001/`
(scorer sourceae3aa413). Correct/164: denseFlash134,allkept138,V2-CTI124,
BLASST-CTI128,nativeCgate137,lengthV2 135,retainedV2 128,BLASST×value130,
early2Cgate130. Achieved sparsity respectively0/0/54.463/50.098/49.203/
49.714/51.288/49.004/49.628%. Retain V2 target drift; no full-panel retuning.
All new candidates and original sparse arms independently count calibrated.
HumanEval scores are partial campaign evidence, not final AIME conclusions.

AIME denseFlash worker326538 at4/90 on09:51UTC; H10042C/32.7GiB,exclusive
reservation HELD.900shealthmonitor continues; do not release between arms.
Full nine AIME panels remain. Native dense explicitly Flash differs from old
automatic-SDPA controls; fresh controls are intentional. Existing allkept
HumanEval reproduces138/164. No change to native sampler/EOS/caps.

Diagnostics:114common native layer states, actual-policy count matching5472
head cases complete. Dense-only early canvases are a limited mask diagnostic,
not final-accuracy evidence. Corrected general diagnostic is
`diagnostic/analysis/attempt003/`: its mass-ranking control excludes padded
rowNaNs;1344unaffected records are exact versusattempt001. Preserve incorrect
CPUcontrol and sandbox-start failure with their separate bindings. Native
sources were never changed for these fixes. Supplemental count-only matching
at `diagnostic/matched_counts/attempt001/` unaffected. Before reporting final
discovery work, sum hybrid `discovery_qk_pairs` plus its explicitly recorded
`additional_maximum_discovery_qk_pairs`; the latter is a second QK pass.

## 2026-11-08 07:42 UTC — Refinement recovery after CPU diagnostic API failure

Attempt001 passed80CUDA/FP32cases, four historical/repeated native controls,
and six native capture requests114layer states. CPU diagnostic then failed
on positional argsort dim under installed Torch; zero full benchmark requests.
Preserve it. Correction is keyword dim only, sourcecc1c2996/binding1222dfe9;
new `results/llada_value_refinement_20261108/attempt002/` reuses completed
qualification/captures with their original source/receipt checks. Recovery
coordinator319637; CPU diagnostic319643 currently producing records. Supplemental
actual-policy per-head count matching is frozen in90ac50d5 and starts afterward
on CPU; its thresholds use counts only and do not modify native experiments.

Same reservation remains HELD,07:41UTC H100Exclusive_Process587MiB/40C/0%
during CPU analysis.900sautomatic health checks continue. No new GPU worker
overlap. Read attempt002 private status/logs; then full HumanEval and AIME
arms run serially. Do not release until all evaluations/audits/reporting finish.

## 2026-11-08 07:29 UTC — LLaDA method refinement study running

User authorized same-state diagnostics plus actual full HumanEval/AIME
evaluation of allocation, retained-state recurrence, BLASST×value and C-gate
refinements. Source `efd3cee2`, binding `ca416ca7`; frozen spec
`docs/LLADA_VALUE_REFINEMENT_20261108.md`. Root
`results/llada_value_refinement_20261108/attempt001/`;20focused CPU tests pass.
Nine arms×two tasks,2286benchmark requests: denseFlash,allkeptFA4,plainV2-CTI,
BLASST-CTI,nativeCgate, length-V2, retained-state-V2, boundedBLASST×value,
and Cgate with extra first history-bearing refresh. Independent six-prompt
count calibration per sparse cell; no final-accuracy tuning or full90calibration.
All20layers,Q128/KV64,originalFA4consumer, native caps/samplers retained.
Fresh controls under reserved MPS; do not use the newer rounded consumer.

Persistent reservation `results/llada_value_refinement_20261108/reservation/attempt001/`
is HELD: holder316505,private MPS316557,keeper316515 (verify live start times;
not a kill list). Driver exclusive-process; unrelated direct CUDA denied,
authorized client succeeded;900shealthchecks in reservation/private/health.jsonl.
Keep held during coding/reporting gaps; release only after whole task completion.
Coordinator318154,qualification worker318159 at07:29UTC. Private active/progress
and log files are authoritative; one computational worker. Semantic CUDA mask/
FP32 consumer checks precede model replay gates, then six-request private state
capture, CPU mask analysis, all HumanEval arms, all AIME arms and scoring/audit.
Check fresh state after continuation.1462historical hashes protected.

Current diagnostics alone cannot establish final accuracy. Report allocation
by request,prompt tercile,context length,layer,head,phase and tile-position;
paired official accuracy and native N/C/T remain primary endpoints. Preserve
all earlier attempts/stopped models. Existing unrelated dirty HANDOFF/DECISIONS
entries remain intact; STATE.json is legacy. Do not modify frozen sources while
the queue runs; new source/attempt binding is required for any failure recovery.

## 2026-11-08 — LLaDA kernel optimization and exclusive GPU reservation

Completed pilot evidence committed51b3ea77; selected warp schedule source
6801042e, binding9cf83d03. Final report:
`results/llada_value_kernel_20261108/publication/attempt001/README.md`.
Three immutable native families completed168clean timing requests on six
previously examined seed42questions; this is not a full benchmark rerun.
Matched dense/all-kept controls, a new-consumer all-kept arm, official scoring,
zero timed compilations/captures, source/private joins and privacy audits pass.

Best tested long-refresh core is14–35% faster than the prior qualified
schedule but remains slower than dense Flash. Native request gains are mixed
and include trajectory changes; no general accuracy preservation, dense
refresh win or noninferiority claim.60native masks/log-masses match; full
FP32 audit max relativeL2.002064 versus.004limit, native C-gate120bitwise
histories and stagedKV30byte checks pass. All-kept consumer rounding changes
some N/C/T, so native bitwise equivalence is explicitly not claimed.

User requested task-wide resource locking. Implemented/tested UUID flock plus
NVIDIA EXCLUSIVE_PROCESS and private persistent MPS owner, including idle
coding gaps. An unrelated direct CUDA client was denied and authorized clients
worked. Policy is in AGENTS.md and docs/GPU_RESERVATION.md. Reservation stays
held through final audits/reporting; final_resource_receipt.json records its
release and restored DEFAULT compute mode. No peer processes were interrupted.

All historical/failure/stopped model evidence remains intact;13canonical
historical hashes and tracked historical-file integrity pass. Original
unrelated dirty documentation edits are preserved. No GPU campaign remains
scheduled after final release. Offline verification without CUDA:
`python scripts/llada_value_offline_audit.py results/llada_value_kernel_20261108`.
STATE.json remains legacy; experimental optimized paths are opt-in.

## 2026-11-07 20:28 UTC — LLaDA kernel optimization queued for GPU validation

User authorized LLaDA2.2-mini V2-CTI/native C-gate optimization, preserving
online selection, arithmetic, sampler, thresholds and four-call reuse. Work
is on multi-models; inspected commit fc81c935. Historical panels are unchanged.
New scope: results/llada_value_kernel_20261107/ and
`docs/LLADA_VALUE_KERNEL_OPTIMIZATION_20261107.md`.

Two native validation attempts stopped before clean timing: attempt001's
scaled normalizer changed one near-threshold128K C-gate tile; attempt002's
TF32x3 projection missed the elementwise tolerance on2 of16.7million values.
Both failures and private captures are preserved. The selected candidate
keeps the original FP32 log-mass recurrence and reference FP32 CUBLAS
projection, caches committed projected values, saves softmax work for
conditional full-D128 PV, overlaps bounded windows, and compacts retained
indices once for held calls. No dense refresh or end-to-end win is claimed.

Native attempt003 is frozen at source b893281c/binding ef902685 and queued
behind a protected unrelated GPU campaign. Its coordinator and automatic
900-second health checks remain running; private status is authoritative.
As of20:25UTC no own CUDA worker had launched. Do not edit its pinned sources.
One worker per H100; do not terminate the unrelated campaign. The user has a
pending optional scheduling question about waiting versus arranging access.

After idle: qualification006, exact native-state masks/cache checks, six-arm
six-case clean native pilot, then same-input operator timings. Shared
prefill/commit use the established Triton block-causal consumer; Dense Flash
means denoising Flash SDPA. Full native caps/prompts/seeds/scorers are fixed.
Fresh matched all-kept controls must replay captured output hashes/counts.

Independent next-stage prototypes are unpromoted: exact producer-only mass
versus admission with row-major means; native C-gate observation fusion;
isolated FA4 virtual-KV-batch reuse; and byte-preserving KV staging. CPU
semantic/schedule/cache tests and offline SM90 compilation have passed, but
these new probes still need CUDA/native validation. KV staging must be shared
with fresh matched dense controls. Expose new-consumer rounding with an
all-kept control; do not attribute trajectory/output changes to kernel speed.

The original unrelated dirty analysis entries below and in DECISIONS remain
preserved. STATE.json remains legacy; no completed-panel ledger entry exists
for this task. Detailed continuation state is in the task's AGENT_PROGRESS.md.

## 2026-11-07 — LLaDA V2/BLASST/C-gate analysis only

User requested analysis before method revisions or evaluation. Reviewed source
at verified commit `cba7199e` and completed LLaDA panels; no GPU generation,
new scoring, selector execution or method changes. New report:
`results/llada22_value_blasst_analysis_20261107/attempt001/README.md`.
Reproducible CPU aggregation reconstructs published scores/counts, paired
outcomes, length strata and C-gate telemetry. Nine relevant source hashes
match the frozen protocol;1461historical evidence files remain unchanged.

Findings: V2 preserve-mass state is selector-only; both refresh and held calls
execute ordinary FA4 masked attention. An algebraic zero-local-error example
shows why the surrogate does not guarantee zero final consumer error. LLaDA
HumanEval BLASST-CTI retains49.90% versus44.33% for V2; its net9correct gains
concentrate in the longest-prompt third, so equal-work superiority is unproven.
Only18.5% of HumanEval C-gate selection events can use nonuniform history;
81.5% use first/reset weight4, nearly cancelled by independent calibration.
Full current-CTI matched-state masks/output errors were not recorded, so no
causal mask-quality winner is claimed. TraDo historical numerical confounds
remain; LLaDA native-dense backend audit remains outstanding.

Report proposes common-state/per-head matched-count diagnostics on LLaDA
AIME/HumanEval, length-only and consumer-consistent value objectives, and a
monotone BLASST/value hybrid. The exponent-gap-times-value proposal has the
wrong protection direction for negative gaps. These are proposals, not tested
improvements. No new evaluations or reruns scheduled; all historical/stopped
scope preserved. STATE.json remains legacy. Most recent GPU health is the
prior completed-control check; this analysis did not require a GPU check.

## 2026-11-07 15:08 UTC — TraDo AIME numerical correction complete

User requested root cause/fix for historical versus fresh TraDo AIME controls.
Two confirmed causes: publisher RMSNorm timing autotuning changes warp/reduction
layout; FA4 loading imports vLLM's CUDA platform, which globally disables cuDNN
SDPA and changes native dense to FlashAttention. Same-input CUDA interventions
reproduce both. The sampler and checkpoint are unchanged. Bounded100-call
cold/warm traces match exactly after both numerical settings are pinned.

Publication commit `997aabcd`; source `4a5e8e94`, binding `ec444cd5`. Protocol and amendment:
`docs/TRADO_AIME_REPRODUCIBILITY_20261107.md`,
`docs/TRADO_AIME_REPRODUCIBILITY_AMENDMENT001_20261107.md`.
Completed correction root `results/trado_aime_repro_20261107/attempt006/`.
Four CPU tests, identical-input RMSNorm/SDPA CUDA interventions/FP32 checks,
and all10full native cross-process replay pairs pass. Native SDPA explicitly
FlashAttention, publisher RMSNorm num_warps4/num_stages3/num_ctas1. This is
a distinct numerical runtime; old controls and sparse results remain immutable
and cannot be assumed matched to corrected controls.

No running coordinator or worker. Both full AIME controls complete,90requests
each, cap2000, original30questions/seeds42/43/44/scorer/sampler/checkpoint.
Corrected native8/90,N48422,C23076,T92019; all-kept7/90,N49261,C23500,T93745.
Both0%sparsity; EOS90/88,cap0/2. Ten validation trajectories match across
fresh cold/warmed-reverse processes and again within full panels. Canonical
scores `analysis001/summary.json`, question-cluster intervals `paired.json`,
readable report andCSV `publication001/`. Final/independent audits pass:
180private token/count/source/scorer joins,12complete shards,972protected
files unchanged. Eleven900sGPUhealthchecks; no driver/worker failures.
Final live H100 idle0MiB,38C,no compute process at15:08UTC. GPU seconds
8272.56 instrumented generation /8276.60 benchmark worker ownership, not
clean timing. No speedup or noninferiority inference.

Attempt004 is a preserved failed RMSNorm-only gate: all-kept5/5 exact,
dense0/5,zero full benchmark requests. Attempt005 has bounded SDPA diagnosis.
Preserve every attempt and stopped DiffusionGemma. Historical runtime choices
were not fully recorded, so do not claim exact recovery of the old trajectory.
Old sparse scores remain separate; comparison to these corrected controls
requires a future source-bound sparse rerun with the same numerical pins.
No sparse-method or other-benchmark reruns scheduled here. STATE.json is
legacy and remains untouched.

## 2026-11-07 08:02 UTC — All follow-up experiments scored and audited

Running: none. All18variant panels3261requests plus180fresh TraDo AIME
controls complete. Final aggregation binding `6f82fd8c`; original source
`50db5f67`,CTI prefill correction `79b15510`,approved fresh-control source
`dcfb86bd`/binding`ac273fff`. Final results root:
`results/multimodel_followups_20261105/final_20261107/attempt001/`.
Readable comprehensive report `publication001/README.md`;60-row methodCSV,
18-cell calibration/workCSV,16-rowHEdiagnosticsCSV,94paired intervals and
setupCSV. Canonical `analysis001`, fresh-controls scores, historical TraDo
AIME references, completion, independent publication and final audits pass.

BLASST-CTI LLaDA AIME33/90,HE128/164,RULER85.0642%,LB140/395;
TraDo AIME4/90,HE124/164,RULER62.6411%,LB83/180. C-gatedV2-CTI LLaDA
22/90,123/164,86.5514%,138/395;TraDo8/90,126/164,64.1795%,77/180.
New non-CTI BLASST LB:LLaDA126/395,TraDo80/180. Fresh TraDo AIME controls
native9/90,all-kept6/90; old AIME controls/V31/V3a/V2 stay separate because
old native all-kept trajectory could not replay; no claim its cause is fixed.

Five C-gate full-panel sparsity misses retained:LLaDAAIME44.9310%,
HE59.2070%,RULER47.9751%;TraDoAIME56.0828%,HE56.6286%. LLaDAAIME
calibrationclosest46.1416% missed; other misses drift after calibration.
Remaining13newvariant cells meet frozen bands. No full-panel retuning.
LLaDA LB V31/V3a99.44% vs newonline~98% is approximate, not exact-work match.

23focused CPU tests, native observation AST/RNG replay, CPU/CUDA masks/FP32
consumer, exact per-cell all-kept replay (authorized fresh TraDo AIME),
complete shards/private output hashes, calibration reconstruction/layer work,
scorer/privacy/fairness and769protected historical hashes pass. Failed
attempts/complete evidence immutable; stopped DiffusionGemma preserved.
900shealth checks,zero recorded driver failures/overlapping generation
workers. Final live H100 idle0MiB/0%,37C,no compute processes. Previous
cohorts exploratory; no clean speedup/noninferiority claim. STATE.json is
legacy Octoberv27 state and remains untouched. No remaining authorized work.

## 2026-11-05 — BLASST/CTI/native C-gate follow-ups authorized

Prior verified completed source/result commit `9f506821`. Follow-up source
`50db5f67`, frozen binding `272b3910`. New spec:
`docs/MULTIMODEL_BLASST_CTI_CGATE_FOLLOWUP_20261105.md`; runner/report:
`scripts/multimodel_followups.py`, `scripts/multimodel_followups_report.py`.
Planned root `results/multimodel_followups_20261105/attempt001/`.

Ordered scope: two non-CTI BLASST LongBench panels, eight BLASST-CTI panels,
eight native C-gated V2-CTI panels; 3261 benchmark requests. Targets48–52%
except LongBench97.5–98.5%; each cell independently count-calibrated, no
accuracy-directed retuning or full-panel target retries. Native first-call
C-gate weight4, native transfer/confidence observation only; exact native
sampler AST/RNG CPU replay. Current-tile initialization/order is a separate
BLASST variant. Preserve model/runtime/input/cap/scorer pins, all completed
and failed attempts, and the explicit DiffusionGemma stop guard.

22 focused CPU tests pass in the historical Python3.12 interpreter. All37
checkpoint files match original hashes;769 historical files protected.
Host device access succeeds; prelaunch H100/process check passed. Coordinator
attempt001 completed both non-CTI LongBench panels: LLaDA395,98.1562%;
TraDo180,97.8809% sparsity. Original coordinator then exited on CTI prefill
delegation (`super(): __class__ cell not found`), zero CTI benchmark items.
Original root and failed cell remain immutable.

Recovery root `results/multimodel_followups_20261105/attempt002/`, source
`79b15510`, binding `7134521a`, amendment001 explicitly delegates CTI
prefill/commit to pinned base runtime; denoise selector unchanged. Regression
and native observer tests11pass. Reuses completed two panels by local links,
original protocol bytes/source hashes identical; remaining16cells fresh.
Recovery coordinator exited at TraDo BLASST-CTI AIME exact all-kept replay:
prompt/seed/cap match, historical output/counts mismatch, zero new TraDo-CTI
benchmark records. Six panels complete1354requests; partial official scoring
and integrity audit `attempt002/analysis_partial001/`. BLASST LongBench:
LLaDA126/395=31.90%,98.1562%;TraDo80/180=44.44%,97.8809%. LLaDA BLASST-CTI:
AIME33/90,51.0154%;HE128/164,50.0977%;RULER85.0642%,49.4357%;
LongBench140/395,98.4596%. All six calibration/full targets met. Partial
campaign evidence, not final18-cell completion. Do not modify these panels.

Waiting bounded TraDo native all-kept replay diagnostic:
`results/multimodel_followups_20261105/replay_diagnosis_20261106/attempt001/`.
Wait supervisor PID166647, private `wait_launch.py`/log/PID;900s health polls
then three native all-kept calls (AIME01 seed42 twice,HE0 seed42) only when
H100 idle. Separate SGLang fanregime workload PIDs165892/166073 occupies H100;
not covered by FastWAM preemption authorization. Do not signal it. Campaign
generation must wait for successful replay diagnosis and fresh idle GPU.
One worker,900smonitor,noGPUceiling. Continue remaining12cells/scoring/audits;
independent final audit `scripts/multimodel_followups_audit.py`.

2026-11-06 continuation: replay diagnostic complete; AIME01 seed42 repeated
exactly twice1164tokens,N469,C292 vs historical1439,N563,C361; HE0 exact.
User approved fresh matched native dense/all-kept AIME controls, preserving
old results separately. New source `dcfb86bd`, binding `ac273fff`,
`attempt005/execution_amendment001.json`;360requests180controls+180variants,
queued coordinator PID191567 waits for attempt004 independent C-gate marker,
then idle GPU. No concurrent GPU worker. New variants replay fresh AIME control;
historical AIME methods remain separate exploratory references. Spec
`docs/TRADO_AIME_FRESH_CONTROLS_20261106.md`.

Attempt003 completed three independent TraDo BLASST-CTI cells; nine total
panels now complete1828requests. TraDoHE124/164,RULER62.6411%,LB83/180;
official nine-panel partial scores in `attempt004/analysis_partial001/`.
Attempt004 source649c8ecd,binding200df206 runs seven independent C-gate cells;
coordinator188289,worker188297,LLaDAAIME count calibration candidate4.
CUDA/AST observers/exact historical all-kept replay pass; first-call native
weight4 retained. Last health12:26UTC one worker36.35GiB,42C,no error.
No other GPU process; monitor900s. Read private active/progress and fresh
health before claims. All old attempts remain immutable.

## 2026-11-05 13:20 UTC — LongBench and aggressive BLASST complete

Running: none. Fresh host nvidia-smi: H100 idle 0 MiB / 0%, 37°C; campaign
processes exited. LongBench 2875 requests complete, committed/pushed `95f5d8a5`.
BLASST 768 requests complete at
`results/multimodel_aggressive_blasst_20261105/attempt003/`.
Readable report `publication001/README.md`, canonical `analysis001/` scores,
paired intervals/full 36-row comparison and receipt, root completion and
publication audit. Source `01dc2ccf`, binding `c820d573`; no source changes
during generation. Two failed integration attempts remain preserved.

BLASST results (AIME / HumanEval / RULER): LLaDA 0/90, 2/164, 84.0129%;
TraDo 9/90, 122/164, 63.7949%. Full sparsity: LLaDA 41.1231%, 46.2863%,
48.1980%; TraDo 50.6863%, 51.9555%, 48.0313%. LLaDA AIME/HumanEval calibration
missed 48–52% (42.4354% / 40.9836%); accepted inside frozen final 40–60%,
not exact-50% comparisons. `calibration_saturation_audit.json` confirms higher
tested thresholds retain exactly two tiles/head/layer/forward on those short
native trajectories; no claim about untested intermediate parameters.
Mean outputs 32.3 / 32.5 tokens, every request EOS, zero caps on those cells.
No accuracy-directed retuning. All other calibrations reach 48–52%.

11 CPU tests, 120 independent CUDA mask/FP32-consumer cases, 18 CPU comparisons
against original BLASST core, six exact historical all-kept replays, 24 complete
shards, 768 private token/config/source joins and 244 protected files pass.
No clean latency or universal quality claim. Final task: publish sanitized
completion docs/evidence; no new experiment scheduled.

## 2026-11-05 08:05 UTC — LongBench complete; aggressive BLASST active

LongBench root `results/multimodel_longbench_v2_20261104/attempt002/` has all
10 panels / 2875 requests, official `analysis001/README.md`, source-bound
`final_complete.json` and `publication_audit.json`. All 80 shard receipts,
private token/input hashes, actual budgets, aggregate counts and 382 protected
historical files pass. Native/all-kept/V31/V3a/V2-CTI scores:
LLaDA 31.6456/32.9114/36.7089/34.9367/33.9241%; TraDo
38.8889/40.5556/42.2222/44.4444/43.8889%.
V2 tau .01/.03 yields 98.5039/98.3508% sparsity; fixed V31/V3a sparsity
LLaDA 99.4431/99.4407%, TraDo 97.9884/97.9710%. Exact matching is not claimed.
LLaDA has 395 short+medium (99 truncated), TraDo 180 short (64 truncated),
128 output cap. Per-group/difficulty/truncation slices and paired intervals
are retained. Long-context allocator retries recovered; no failed benchmark cells.

BLASST follow-up now active at
`results/multimodel_aggressive_blasst_20261105/attempt003/`.
Source corrections `efdbc41f` / `01dc2ccf`, frozen binding `c820d573`, coordinator PID file
`private/coordinator.pid`, log `private/coordinator.log`. Historical Python
3.12 / torch 2.13cu130 / Triton 3.7.1, per-model compat, one H100 worker.
Attempt001 passed 20 CUDA mask/consumer checks and exact all-kept replay but
stopped before calibration: old LLaDA harness lacks optional heartbeat callback.
Attempt002 also exposed missing kept-count cache in the legacy runtime; the
variant now owns and invalidates that cache, with a legacy-interface test.
Both failures have zero completed calibration/benchmark requests. Eleven CPU
tests pass. Current LLaDA HumanEval attempt001 is
qualifying/calibrating. Continue 900-second GPU health checks through six
panels / 768 requests and official scoring/audit. Other methods unchanged.

## 2026-11-05 — aggressive BLASST follow-up queued after LongBench v2

User adds aggressive BLASST on the same two models and AIME26/HumanEval/RULER
setups, at approximately 50% sparsity. New spec:
`docs/MULTIMODEL_AGGRESSIVE_BLASST_20261105.md`. Follow-up root planned:
`results/multimodel_aggressive_blasst_20261105/attempt001/`.
The dependency is the current LongBench campaign's complete scored/audited
`final_complete.json`; no BLASST GPU work may start before that marker.
LongBench queue/source remains unchanged; new follow-up marker is
`FOLLOWUP_AGGRESSIVE_BLASST_20261105.json` under its root.

Port the existing preceding-seen-maximum rule (including skipped tiles),
lambda(L)=exp(log_kappa)/L with lambda>1 permitted, first/current protection,
Q128/KV64, four-call reuse, full-D128 FA4 output. Fresh small count-only
calibration per model/task; no V2 threshold transfer. Keep original dense and
V31/V3a/V2-CTI results unchanged. Native sampler/caps/seeds match current setup;
six panels / 768 new benchmark requests. CPU implementation and tests prepared;
independent CUDA qualification and exact all-kept replay gate generation.

LongBench remains active: both models' dense/V31/V3a panels are complete;
LLaDA V2-CTI is generating at frozen tau .01 (12-prompt calibration 98.195%).
Fixed sparsity: LLaDA V31/V3a 99.4431/99.4407%; TraDo 97.9884/97.9710%.
Continue 900-second health checks until LongBench and the queued baseline finish.

## 2026-11-04 — new two-model LongBench v2 campaign authorized

User requests seed 42: native dense, all-kept FA4, V31/V3a K512 tokens and
V2 current-tile initialization. Use all 395 official short+medium items for
LLaDA2.2 and all 180 short items for TraDo. Model token limits include a
128-token output reserve; official middle truncation is disclosed per item.
Spec: `docs/MULTIMODEL_LONGBENCH_V2_20261104.md`. Runner/report:
`scripts/longbench_multimodel.py`, `scripts/longbench_multimodel_report.py`.
New root: `results/multimodel_longbench_v2_20261104/attempt002/`.
Attempt001 stopped during CPU tokenizer preparation: Transformers captured
the historical read-only module cache before the task-local override was set.
Set the cache before import; preserve attempt001, with zero GPU generations.

K512 = eight KV64 tiles including current mandatory support; four-call reuse,
all denoising layers, dense prefill/commit. Finish all four dense/fixed-budget
arms for both models, measure actual sparsity, then count-only V2 calibration
on 6 length strata/group. Accept approximate matching at >=95%; only one
new full-panel attempt allowed if achieved V2 sparsity is below 95%.
11 focused CPU tests pass, including a repeat in the historical Python 3.12
environment. Frozen input/source commit `3b40b9bc`, binding `a616396e`,
interpreter correction `c1c5c267`. Root `execution_amendment001.json` records
the original Python 3.12.13 / torch 2.13.0+cu130 / Triton 3.7.1 runtime;
initial default-Python qualification lacked FA4 and generated zero benchmark
requests. Both failed pre-generation attempts remain preserved.

Active: LLaDA fixed-panel attempt002, native dense generation. Twelve
independent CPU/CUDA mask and FP32 consumer cases (up to 131068 keys) pass,
and historical all-kept output/count replay matches exactly. Coordinator
private PID file `coordinator_attempt002.pid`, log `coordinator_attempt002.log`;
live progress `private/progress.json`. Inputs: LLaDA 99/395 truncated (2 short,
97 medium); TraDo 64/180 short truncated. Actual prompt limits verified, with
every generation encoding hash checked. One worker, 900-second nvidia-smi
monitor, no GPU-hour limit. Keep monitoring until all panels and official
scoring/audits finish.
This new authorization does not resume historical Gemma/LongBench campaigns.

## 2026-11-04 — branch README publication update

Verified result/source commit `67304234`. The root README now summarizes
LLaDA2.2-mini and TraDo-8B-Instruct across AIME26, HumanEval and RULER,
including the completed TraDo RULER32K dense/V31/V3a supplement. It distinguishes
original V2 from current-tile initialization, records achieved sparsity and
native decoding settings, and discloses calibration/replay limitations.
All numerical tables come from completed, preserved result artifacts.
Documentation-only change; no experiment or stopped campaign is resumed.
Publication targets: `JunyuLiao/dlm:multi-models` and
`coconight01/dlm_test:ljy/value-aware-multi-models`.

## 2026-11-04 16:12UTC — TraDo RULER32K baseline completion done

520 new requests (4 arms × 130) complete; no V2 generation. Root:
`results/trado_ruler32k_baselines_20261104/attempt002/`; source `292eb125`,
binding `c972b07f`. Readable report and combined accuracy table are in
`publication001/`; canonical scores, task/work statistics, paired intervals,
receipt and the 35-row combined supplement are in `analysis002/`.
Root `final_complete.json` identifies 650 comparison records, including
130 unchanged V2 completions re-scored on CPU.

Scores: native dense 64.6411%, all-kept 64.8462%, V31 63.4872%, V3a 64.9616%,
existing V2 64.7180%. Sparsity: V31 49.9672%, V3a 49.9679%, V2 49.4524%.
In that method order: full credit 70/71/68/71/71; N 2836/2804/2669/2643/2767;
C 1124/1122/1076/1079/1113; T 4083/4068/3886/3899/4030;
N/C 2.523/2.499/2.480/2.449/2.486. No clear sparse accuracy advantage:
V3a − V31 +1.47 pp, problem CI [−0.32, 3.78]; existing V2 − V31 +1.23 pp
[−1.77, 4.42]. Task-cluster intervals are also reported.

Five CPU tests, 8 independent CUDA selector/FP32 consumer cases, exact historical
all-kept replay, 16 complete new shards, 520 private hash/config/source joins,
and per-selection half-budget assertions pass. Attempt001 pre-generation oracle
failed due to padded-row NaNs; corrected independent oracle,zero benchmark
records. Analysis001 formatting missed a comparison key; analysis002 retained
fresh score/audit; no GPU rerun. Both failed attempts remain preserved.
H100 idle: 0 MiB / 0%, 37°C. Running: none. DiffusionGemma stays stopped.

## 2026-11-04 — TraDo RULER32K baseline completion authorized

User requests native dense,all-kept FA4,V31/V3a at50%;no V2 generation.
Same existing130problems(10/taskx13),seed42,128output cap. Spec:
`docs/TRADO_RULER32K_BASELINES_20261104.md`;runner
`scripts/trado_ruler32k_baselines.py`. Original8c0d14b0 TraDo runtime and
native sampler,all36denoisinglayers,Q128/KV64,four-call reuse. Top-k uses
round(J/2)including mandatory tiles. Exact per-selection budget audit;
independent CPU/CUDA selector and FP32 consumer checks plus historical all-kept
replay before launch. Reuse completed V2 evidence unchanged. New root
`results/trado_ruler32k_baselines_20261104/attempt001/`;900smonitor,noGPUceiling.
Next:freeze,qualify,generate520requests,official RULERscore/paired audit.
DiffusionGemma remains stopped.

## 2026-11-04 13:18UTC — retained six-panel campaign complete; Gemma stopped

User stopped DiffusionGemma and requested final results. Explicit guard:
`results/current_tile_multimodel_20261103/attempt001/USER_SCOPE_CHANGE_20261104.json`.
Original nine-panel coordinator now refuses relaunch. Gemma attempt001 failed
at private execution-link setup before GPU load/generation; no new Gemma score.
H100 idle0MiB/0%,37C,no campaign processes. Do not resume Gemma without user.

Retained6panels/768requests officially scored and audited. Report:
`results/current_tile_multimodel_20261103/attempt001/publication001/README.md`;
31-row full comparison `comparison_metrics.json`; canonical `analysis001/` and
root `final_complete.json` cover retained scope only. All138 protected old files
unchanged. Accepted new V2 results:
LLaDA AIME27/90,51.9455%;HE119/164,55.6663%;RULER128K85.2052%,49.6305%.
TraDo AIME8/90,50.5113%;HE122/164,53.3138%;RULER32K64.718%,49.4524%.
All full sparsities in40–60%,no target-driven second full run required.

LLaDAHE meanT219.305,N/C3.355 vs original62.909,4.634;syntax98->7,
substantive functions28->150. New-original+66.46pp[59.15,73.17],new-V31
+21.95pp[12.80,31.10]. Initialization-plus-recalibration,not fixed-threshold
or exact50% comparison. Other tasks show no universal gain; TraDoHE122vs125.
TraDo historical V2 replay limitation disclosed; all-kept exact, fresh V2 repeats
match. RULER32K has no old matched baseline. Maintenance-recovered LLaDARULER
attempt002 retains66 completed prior cells and64fresh,excluding21partial.
11CPU/96CUDA before and after maintenance,24complete shard references,
official scorer/identity/private-token-hash audits pass. No latency claim.
Running:none. Next: report final results; no experiment scheduled.

## 2026-11-04 — maintenance recovery of nine-panel campaign

User confirms maintenance stopped jobs; fresh03:18UTC H100 check idle, no
campaign processes. Root unchanged:`results/current_tile_multimodel_20261103/attempt001/`.
Three complete accepted panels: LLaDAHE119/164,55.666%; TraDoHE122/164,53.314%;
TraDoRULER32K64.718%fractional,49.452%. Their original evidence stays intact.
LLaDARULER128K attempt001 interrupted at87records:two complete33-cell shards,
21partial records. New attempt002 reuses only complete66 with original receipts
via verified links; partial shard reruns and old21records stay preserved.
Reuse frozen tau0.000022116536235334544(cal49.620%),no recalibration on restart.
`maintenance_recovery_20261104.json` binds provenance; source
`scripts/current_tile_multimodel_recovery.py` validates numerical identity,
calibration hashes, complete-shard hashes/coverage and private token hashes.
Repeat96CUDA gate and control replays after reboot, then continue original order
and900s monitoring. Remaining model/task scope and40–60% retry policy unchanged.

## 2026-11-03 14:45UTC — nine-panel campaign active; first accepted panel scored

Root: `results/current_tile_multimodel_20261103/attempt001/`; protocol source
fcd89912,binding7c6952ab, Gemma/report additionafaecc64, control amendmentd95e5d9e.
Coordinator continuation: `scripts/current_tile_campaign.py run <root>`;
log `private/coordinator_attempt002.log`, active state `private/active_worker.json`.
One GPU worker, internal900s nvidia-smi monitor, no GPU-hour ceiling.

Completed LLaDA HumanEval attempt001:119/164=72.56%,55.6663% tile sparsity,
threshold0.21327096650454075; Tmean219.305,N/C3.35529. Independent official
scoring in its `official_summary.json`; source-bound generation marker and
four complete shards present. Six prompt-length strata calibration gives
50.6491%,four candidates. Within40–60%,do not recalibrate this panel.

TraDo HumanEval attempt001 stopped before calibration: source-pinned original
V2 differs from historical saved output, two repeats reproduce each other;
all-kept control exactly matches historical hashes/counts. Private probe and
`execution_amendment001.json` retain disclosure. Qualified worker continuation
`current_tile_multimodel_worker_qualified.py` requires exact all-kept plus
historical-or-repeat V2 parity and records all mismatches. No historical
baseline overwritten. Attempt002 is calibrating; no new TraDo benchmark yet.

Data generation complete:130x13tasks balance10/task and13development samples
each for new TraDo32K/Gemma128K. LLaDA original130 retained. Actual prompt
ranges:TraDo29798–32472,Gemma114716–130776,LLaDA115092–130776; reserve outputs
and no truncation. Gemma old RULER104 is a different cohort.96 CUDA recurrence
cases and11 CPU tests pass.138 historical files hash-protected. Remaining:
TraDoHE,RULER32K,LLaDARULER128K,TraDoAIME,LLaDAAIME,GemmaHE/AIME/RULER128K,
then combined official score/source/privacy audit. Keep monitoring to completion.

## 2026-11-03 — nine-panel current-tile campaign authorized

User requests LLaDA2.2-mini,TraDo-8B-Instruct and DiffusionGemma on AIME30x3,
HumanEval164 and balanced RULER130 (128K/32K/128K respectively). Preserve other
methods. Superseding sparsity policy: calibrate near50%; accept full40–60%,
otherwise recalibrate and rerun in a new attempt. Spec:
`docs/CURRENT_TILE_MULTIMODEL_20261103.md`. Eleven focused CPU tests pass.
Source-pinned HF runner and serial coordinator implemented; separate multi-tile
current-canvas selector port for Gemma preserves GLOBAL-only scope and native
reuse/carry/progress/sticky lifecycle. Existing LLaDA HumanEval61.35% remains
historical and is to be rerun. New TraDo32K/Gemma130 RULER cohorts require
private official generation and have no matched full historical baseline.
Next: freeze root/per-panel protocols,CUDA gate,launch and900s health checks.

## 2026-11-03 — current-tile-initialized V2 HumanEval complete

Verified execution source1ca4e9d2. Report:
`results/llada22_current_tile_init_20261103/publication001/README.md`;
full table/audit: `attempt001/analysis001/`. Current-tile initialization plus
six-prompt recalibration scores102/164 (62.20%), original V210/164, V3183/164,
V3a103/164, dense141/164, all-kept138/164. Every original V2 pass is preserved,
92 additional passes. Output62.9->214.2 mean tokens, syntax errors98->10,
substantive function bodies28->144. EOS/native acceptance/editing unchanged.

Threshold0.29084308668979075 confirms50.9271% on six development prompts
(four candidates, seed142). Full164 seed42 achieves61.3512% sparsity; disclose
drift without further calibration/rerun. This is not a matched-50% comparison
or a fixed-threshold initialization ablation. Paired new-minus-V31+11.59pp
[1.83,21.95], new-minus-original+56.10pp[48.17,64.02]; exploratory examined
cohort. N4534,C1250,T35129,N/C3.6272; meanN27.65,C7.62,T214.20. Total calls
increase with recovered output; no clean latency claim. All164 EOS,0 caps.

Nine CPU tests,30 independent CPU/CUDA/consumer cases,12 exact historical
control replays and four41-cell source-bound official-scored shards pass.
Completion/summary hashes independently checked. Generation finished before
second900s monitor sample; post-run H100idle0MiB/0%,38C. Running:none.
Next: report completed results; no further experiment scheduled.

## 2026-11-03 — current-tile initialization implementation and evaluation authorized

User requests current mandatory KV64 tile initialization, followed by a scan
from tile0, recalibration and full164 LLaDA2.2-mini HumanEval evaluation.
Spec: `docs/LLADA22_CURRENT_TILE_INIT_20261103.md`. New variant and runner:
`v2_current_tile_init.py`, `scripts/llada22_current_tile_eval.py`; report:
`scripts/llada22_current_tile_report.py`. Nine focused CPU tests pass. Original
selector, native sampler/EOS/editing and frozen historical evidence stay intact.
Next: freeze source-bound attempt001,30 CUDA recurrence/consumer checks and12
exact control replays, six-prompt count-only calibration, then164 requests once.
Check GPU every900seconds; report achieved benchmark drift without recalibration.

## 2026-11-03 — HumanEval sparsity recount corrects optional-budget interpretation

CPU-only audit of all820 original LLaDA HumanEval requests across five methods
passes20 shard hashes/completions and reproduces published E/K and sparsity
exactly. Report: `results/llada22_humaneval_sparsity_audit_20261103/attempt001/README.md`.
V3149.9780%, V249.2165%, V3a49.9902% are pooled geometric denoising tile
sparsities including mandatory tiles, excluding discovery/prefill/commit.

Withdraw the implication that V31 keeps more optional tiles at the same short
state. Only the current KV64 tile is common-mandatory; V2's forced first tile
is optional under that mask. With3–5 KV tiles, V31 also keeps just one optional
tile. At all four EOS-state comparisons, V2 keeps2.034–2.075 total/head versus
V312.000, so V2 is slightly denser. The full-run optional averages differ
(V21.067, V311.829) because their available context/call distributions differ
(4.070 versus5.655 tiles/head/call). Native V31/V3a per-J budgets and all16
observed eligible counters reconstruct exactly from the saved traces.

Supported mechanism is harmful support identity/first-tile bias, not a uniquely
smaller V2 local tile budget. Exact per-head-count mass controls retain their
causal logit and attention-error evidence. Partial final tiles explain why
valid-token-pair sparsity differs from tile sparsity; published denominator is
honestly tile work, not whole-model FLOPs. No GPU run or new generation.

## 2026-11-03 — direct native EOS/support diagnostic complete

Execution source freeze `1115e28d`; canonical report:
`results/llada22_v2_humaneval_diagnosis_20261103/analysis001/README.md`.
Four previously examined HumanEval items, seed42, V2/V31/V3a/all-kept FA4:
all16 observed outputs and counts match historical records and both clean
bookends (48 native replays). EOS is first written on a fresh first call in
each terminating block; all29 selected EOS positions remain EOS under fresh V2,
but all-kept removes29 and ordinary V31 removes25. Same-count mass routing or
one forced-first-tile swap/head removes17 argmaxes and24/28 high-confidence EOS
predictions with exactly identical tile count in every layer/head.

At EOS states,95.23% of1280 head/layer cases retain only first+mandatory tiles.
Same-count mass support raises retained probability58.06->67.05% and lowers
value-RMS-normalized attention error0.18254->0.12957. All160 independent CPU
statistics/recurrence masks match CUDA; FA4 consumer max relative L2 error is
0.001821. Gaussian32/full-V map IoU0.99163: projection rank is not the main
problem in these states. Native mask filling/forced progress and token editing
reinforce the poor support's EOS state; no EOS handling was changed.

The old52.18-token AIME interpretation was wrong: completed matched AIME V2
emits422632/90=4695.9 tokens/request. HumanEval is therefore not explained by
output length alone. Different calibrated thresholds/geometries matter; the
HumanEval threshold0.89443 collapses to compulsory support on short contexts.
Native SDPA showed process-history drift despite clean/observer parity; retain
failed attempts and use exact all-kept FA4 as matched mechanism control.
EOS mask remains retired. No recalibration, new benchmark score or repaired
accuracy claim. Nine focused tests and final hash/accounting audit pass. H100
released,0MiB/0%,37C. Next: address V2 support allocation at fixed per-head work
with native sampler/EOS rules; no further experiment is scheduled.

## 2026-11-02 — LLaDA2.2 V2 HumanEval diagnosis

V2 HumanEval's10/164 score is a real early-EOS/short-code failure, not reaching the1024-token cap or an extraction mismatch. All164 V2 requests end EOS, none cap; T mean/median/max62.91/58/155 versus dense243.06/224/783 and V31 218.90/193/788. Official scoring classifies98 syntax errors; among61 parseable entry points21 are docstring-only and12 pass/ellipsis stubs. Calibration was count-only on six handwritten coding prompts, output mean69.8 tokens; full-panel sparsity49.22% is on target. Same pinned replay reproduces the saved110-token failing output exactly. One observed layer10 map matches the CUDA route and independent CPU V2 recurrence with zero mismatches. This supports task-format sensitivity to HumanEval's long complete-function output, while not proving the exact same-state EOS cause. The planned EOS-logit counterfactual did not launch because host execution approval timed out before command execution, including retry. Report: `results/llada22_v2_humaneval_diagnosis_20261102/attempt001/summary.md`.

The EOS-confidence ablation is retired as a negative result. It raises V2 from10->27 HumanEval passes but changes the objective by increasing denoising work per canvas from4.634->10.322 and moves realized sparsity49.22->61.53%; it is not an active fix. Preserve its audited evidence under `results/llada22_v2_eos_conf0_humaneval_20261102/attempt003/`. The current root-cause analysis is `results/llada22_v2_humaneval_root_cause_20261103/summary.md`: original V2 has nearly V31's N/C but only3.07 versus7.84 canvases/request, while V2 works on LLaDA AIME/RULER and on TraDo HumanEval. Next: observation-only LLaDA trajectory and matched-snapshot attention-error/mass diagnostics; no EOS intervention.

## 2026-11-02 15:50UTC — retained multi-model evaluation complete

Verified source checkpoint `0425a03c33a52682b577fe0176d2e9cb32ba9133` on `multi-models`; final report and audit are `results/multi_model_value_report_20261102/attempt002/README.md`, `receipt.json`, and `final_complete.json`. Complete user-retained scope:30panels/4010requests, with180fresh AIME V2 replacements. All sparse panels realize48–52% eligible denoising-consumer sparsity. LLaDA AIME V2:28/90,51.7157%,N122995,C13290,T422632; TraDo:6/90,49.7800%,N48514,C23887,T95292. Each used two six-question count-only calibration candidates; no post-benchmark recalibration or repeat. Calibration is transductive.

Strongest leads: TraDo V2 HumanEval125/164 versus V3170/164 (+33.54pp,95%problem CI[25.00,42.07]); LLaDA V3a103/164 versus83/164 (+12.20pp [3.05,21.34]). Neither establishes a universal value benefit; LLaDA V2 HumanEval10/164 remains a clear negative. AIME/RULER accuracy gains are uncertain. Dense/all-kept remain separate controls. No clean latency or causal K/V-tying claim.

Execution deviation: original pinned worker imported newer shared runtime/attention modules due to a missing top-level package initializer in snapshots. Preserve failed report attempt001. A subsequent source/216-case synthetic H100 audit verifies identical LLaDA/TraDo generation AST, unchanged numerical dependencies, bitwise output/maps and exact work counts. Actual module hashes are disclosed; these are not exact-source reruns. Independent original audits pass30panels/4010requests, final audit passes180fresh records;11focused CPU tests pass.

Ultra AIME/RULER cancelled in calibration; no full benchmark estimate. Three Ultra RULER development examples all reach128forwards/2canvases, no EOS, and all score full retrieval credit; fixed schedule does not imply adaptive convergence failure. Ultra HumanEval dense/all-kept2/164, sparse0/164, every request1024forwards/16canvases without EOS. TraDo128Kunsupported. Optional observer reuse diagnostic was not run after scope narrowing; no causal reuse benefit claimed.

Done: scoring, source/accounting/fairness/privacy checks, final report, completion markers and ledger. Running:none. H100idle0MiB/0%/37C; verified campaign CPU monitor retired with receipt. STATE.json is historical and unused. Next:no further experiment scheduled; report results to user. The original40-panel protocol is not declared complete.

## 2026-11-02 11:42UTC — disclose final sparsity drift; no further recalibration

User now explicitly requests that final AIME benchmark target misses be documented, then proceed to the next experiment without recalibrating or rerunning. LLaDA attempt003 remains running unchanged. Supplemental completion policy: `results/multi_model_aime_v2_completion_20261102/attempt001/protocol.json`; use `scripts/multi_model_aime_finish.py` only after the original coordinator exits. It verifies complete 90-request coverage and proceeds to TraDo if needed. The frozen numerical coordinator is unchanged; its old target-miss failure is informational under this user instruction. Final reporting must disclose actual sparsity and avoid a matched-50% claim for any missed cell.

## 2026-11-02 08:55UTC — six-question AIME calibration correction

User rejected full90 calibration candidates. Host-verified worker3882648/coordinator3882644 were sentSIGTERM; preserve attempt002. Frozen follow-up attempt003 uses6fixedquestions seed42 per candidate,8candidates maximum, and full90only for final V2benchmark. Source imported from original numerical pins; no accuracy/gold calibration access. Full90candidate001(.03) finished at65.6096%; candidate002(.0001732) stopped at12requests. Scope30/4010original panels already score-complete and pass independent audits. AIME rematches still pending; no final completion claim.

## 2026-11-02 UTC — Ultra long panels cancelled; AIME V2 rematching

User cancelled Ultra AIME and Ultra RULER during calibration. Preserve their cap evidence; neither is a completed benchmark. Remaining original coverage30panels/4010requests is complete. LLaDA2.2 and TraDo AIME V2 missed48–52% physical sparsity. Identical development recalibration reproduced the original LLaDA threshold and cannot repair this. Follow-up `results/multi_model_aime_v2_matched_20261102/attempt001/` freezes transductive full90 count-only calibration and a distinct fresh90 rerun per model. No final result or completion claim yet. See `docs/MULTI_MODEL_AIME_REMATCH_20261102.md`. The old40-panel finalizer must be retired; its waiting status cannot establish completion for the changed scope. Source checkpoint before this change:c4d80e6e.

## 2026-10-30 UTC — LLaDA2.2 short panels complete; TraDo HumanEval active

Branch `multi-models`. User approved LLaDA2.2-mini, UltraLLaDA and TraDo with
no GPU-hour restriction and 15-minute GPU checks until the full experiment is
complete. Frozen specification: `docs/MULTI_MODEL_VALUE_EVALUATION_20261030.md`.
Campaign: `results/multi_model_value_20261030/attempt001/`. Planned primary
coverage is40panels/5110requests. Root `final_complete.json` is absent.

Current numerical worker source is `224f8f11` for LLaDA2.2. Queue004 uses
coordinator `8c0d14b0`; its LLaDA AIME worker has completed normally. Stage001
now runs TraDo HumanEval under queue005. All three model checkpoints, runtimes and private
inputs are pinned. Publisher runtime compatibility is isolated; shared
installations are unchanged. Private RULER130 inputs per supported tokenizer
are complete, with thirteen tasks and no truncation. TraDo128K is unsupported.

LLaDA2.2 HumanEval is complete:820primaryrequests,164perarm. Official correct
counts native/all-kept/V31/V2/V3a are141/138/83/10/103. Sparse N6029/2331/6941,
C1285/503/1422,T35900/10317/40227; consumer sparsity49.978/49.216/49.990%.
V3a exceeds V31 accuracy here with more calls and remains well below dense.
V2 shorter outputs/calls accompany quality loss. Paired intervals and corrected
scoring: `analysis_humaneval_llada22_complete002/`; verification passes820cells.
Scorer correction1300acfc removes an invented channel name before plain-function
extraction. All five correct counts are unchanged; older analysis is preserved.

All five AIME arms are complete,90requests each: native/all-kept/V31/V2/V3a
score36/29/21/9/25. N138512/154593/119064/38202/125912;
C19813/20767/13271/3950/14869;T631678/662063/422252/123666/473315. Native has85EOS
finishes,all-kept86,all sparse arms90. V31 consumer sparsity50.0002%,V3a49.9967%; V2 reaches75.2079%
despite independent calibration confirmation51.0154% at threshold
0.17782794100389226. Preserve that drift and frozen threshold: its matched50%
comparison is invalid. Receipts: `v2_aime_complete_arm001.json` and
`v2_aime_sparsity_drift_interim001.json`. `analysis_partial006/` predates V2
completion. Complete two-benchmark analysis: `analysis_llada22_short_complete001/`;
audit `verification/llada22_short_complete002/` passes1270requests/10panels.
V3a AIME accuracy lead over V31 is4.44pp,95%problem CI[-8.89,17.78]; no reliable
AIME lead or faster-convergence result is established. All sparse arms remain
below native dense point accuracy. No cross-model conclusion is available.

HumanEval V2 calibration attempt003 confirms48.4928% at0.8944271909999159.
Two earlier attempts are preserved because short development inputs could not
reach the target under mandatory tile protections. New independently written
nonbenchmark specifications have median169tokens versus HumanEval161; no test
score guided the correction. All calibration/source bindings are preserved.
One CPU boundary race produced a redundant41-request mass shard003 attempt002;
canonical first complete attempt001 is retained. All41outputs and work counts
match the repeat; exclude it from primary coverage. See the boundary-race and
`verification/redundant_repeat001/` receipts. No GPU worker was signaled.

D128 consumer/kernel qualification attempt004 passes independent V2/V3a mask
oracles and dense-consumer references. Attempt005 passes bitwise mask/output
parity for statistics groups1versus8. Only Ultra uses groups8. Native/all-kept
controls remain separate because their numerical consumers change trajectories.
Times are instrumented accounting, not clean latency or speedup evidence.

Before Ultra's first calibration/benchmark, review found native-selection edge
cases: unresolved MASK predictions in earlier blocks remain eligible, and
full confidence-vector coordinates preserve torch.topk ties. The corrected
adapter keeps both while omitting only ineligible row logits. There are zero
Ultra benchmark records. Six focused CPU tests pass; independent pinned-
publisher toy comparisons match final outputs and all128pre-forward states for
leftover masks and tied confidences. Receipt:
`qualification/ultra_cpu_sampler/attempt001/receipt.json`.

Corrected uncached Ultra fallback `e9672e29` has attention bytes identical to
8c0d14b0. Candidate `3504a4aa` shares its corrected sampler and adds cached
held-map tile accounting plus a gated statistics memory option. Scheduler
PID3734648, CPU source `3504a4aa`, is active in
`scheduling/priority_attempt005/`. It requested only a coordinator stop while
last V3a shard004 ran; that GPU worker completed normally. Gate006 passes all26
cases including two-block publisher-model parity and cached counter/output
parity. Cached tile accounting is enabled for Ultra. Optional larger-memory
gate007 failed strict V3a consumer-output parity; keep the original configured
512MiBstatistics budget. No larger memory budget is enabled. The negative
attempt is preserved, not relaxed or silently retried. Source binding007 records
the passing and rejected gates and the selected actual worker sources.
The corrected native sampler function is byte-identical to the CPU-oracle
version. Handoff: `priority_schedule_handoff005.json`. Current order: TraDo/UltraHumanEval,
TraDoAIME,LLaDA2.2RULER,UltraAIME/RULER. The union remains40panels/5110requests.
LLaDA2.2 and TraDo numerical sources remain224f8f11and8c0d14b0respectively.

Finalizer PID3732878, source `4dd4a2fd`, attempt003 waits for full primary
coverage and an idle GPU, audits fairness, runs six development observer-on/off
pairs per model, scores officially, audits again, then writes the root marker.
It imports each model's actual bound numerical source for diagnostics and
requires identical native outputs/forward counts. Structural edits reset held
support. Reports include scorer fingerprints, N/C/T, cap status, problem-
clustered intervals, seed-output duplication, achieved-target validity and
all13RULER task scores. It never signals or relaunches primary workers.
See `cpu_supervision_handoff004.json`; prior waiting attempts remain preserved.

Monitor PID3730597, CPU source `f5a5760f`, records nvidia-smi every900seconds
and tolerates transient worker-state writes. Only one model worker occupies the
H100. At22:02UTC the sole TraDo calibration worker is healthy,about17GB,42C.
TraDo HumanEval calibration confirms50.2730% at threshold0.17782794100389226;
native dense benchmark shard001 is complete41requests and shard002 is active.
Health receipts and direct checks pass; inspect `health/gpu_health.jsonl`
and `private/active_worker.json` for live identities. Continue until all planned
panels, diagnostics, scoring and audits complete, then report final results.
Historical paused/negative DiffusionGemma campaigns remain untouched.

## 2026-10-29 UTC — User-authorized repository publication preparation

Prepared the pending code, documentation and numeric-result updates from verified
parent `21a4a1453ca1063181a4c72377f81fba10f27565` for publication on
`denoising_trajectory_research` at `origin`. The requested next local branch is
`multi-models`. The inventory and privacy receipt are in
`results/git_publication_20261029/attempt001/`.

Private machine paths are redacted in separately published copies; original
result bytes, local symlinks and downloaded literature/runtime caches remain
local. This operation launches no experiment and changes no scientific gate,
completion status or historical conclusion.

## 2026-10-26 UTC — Controlled support reuse complete; no policy advances

Verified evidence checkpoint `3c03a9bffee6e855c02634ab572cf85b8371ca8c`. Read
[the review handoff](results/native_support_reuse_20261026/REVIEW_HANDOFF.md),
[method decisions](results/native_support_reuse_20261026/method_decisions.json)
and [identities](results/native_support_reuse_20261026/identities.json).
Native source `8d8e0bf6`, protocol `7267a4ba`; pre-outcome choices `d6761435`;
strict full-off qualification `423db8c4`, protocol `9b00cc93`.

All 528 frozen development treatments finish and score officially on six
questions, seeds 42/43. Nine of 12 initial seed cells have feasible banks;
others retain A. AA/SA/AS/held/refreshed 2/4/matched-change are complete.
All 32 reuse and selector gates fail. Reserved confirmation, clean-online/V31
panel and kernels remain unlaunched for scientific reasons, not resources.

Holding CE10% for four calls improves local/refresh to 0.91494, but local/A is
0.98574 and complete geometric N/A is 1.04443. Response10% held4 has local/refresh
0.92840 and full N/A 1.01969. Smaller attention motion is not a favorable-mediator
certificate. Preserve the five complete-behavior leads: mass10% held2 has
N/A 0.92680, C/A 0.92446, paired N/C 1.00254, observed quality 10/12 like A;
FULL/PW score 9/12. This is fewer canvases, not faster per-canvas convergence.
Six LongBench branches lose correct A answers; no A-wrong answer is rescued.

18 focused tests plus bank parity pass. All 657 official rescores, 1258 applied
operator checks and 57 realized-alias repeat groups pass. 657 native requests;
114207 exact request forwards +1044 outside-execute forwards +30 initialization
dispatches =115281 accounted calls, with startup-classification limits explicit.
5500.413 GPU-worker seconds (1.527893h), five serial workers, zero GPU failures.
H100 idle. One verified waiting CPU supervisor stopped before any model child;
no GPU worker was signaled. No ceiling, unrelated resume or push.

Next: independent review of the mass/margin fewer-canvas cases, CE/sham controls
and all regressions. Do not relax failed gates or launch broader/kernel work.
Validity remains shadow-only. Historical Yuhan reuse, Gaussian32, C-gate, V31/V2
and legacy failures remain distinct; the new reuse investigation was explicitly
authorized without retroactively passing those old gates.

## 2026-10-26 UTC — Native support discovery complete; readout rule does not advance

Verified results checkpoint `ed6730cf5ca83f18f9b3124976c2305fbb00c644`; generation source `c3f3fcdf`, protocol
`10398a912c355dabf3d6511475a7bdf0fb3c3434c0e7055e439a724fd5bc0d70`.
Read [the complete handoff](results/native_support_discovery_20261026/summary.md)
and [method decisions](results/native_support_discovery_20261026/method_decisions.json).

The new authorized study completed the 368-control census, 216 fresh baseline
profiles on 36 questions, and all 202 frozen single-pulse branches on six
independent development questions with seeds 42/43. Local calls: 52 fewer,
102 unchanged, 48 more. Of 131 executed equal-work/error/mass-matched pairs,
66 differ in remaining calls. This supports propagation effects, not a useful
selection rule or reuse mechanism. Every target canvas stops adaptively.

Readout scores 10/12 in every configuration, matching all-kept/current-error;
FULL/PW score 9/12. One sham support regresses a correct LongBench answer to a
wrong capped answer. No readout configuration passes repeated opportunity and
identifying prediction gates. No strict lead over both CE/sham repeats on both
seeds for any question. Confidence/instability and budget failures stay recorded.

All 31 focused CPU cases pass; source/model/runtime/scorer checks pass. All 202
prefix/state/current-QKV/support and immediate RNG checks pass; no extra
in-request model forwards. Counts include 523 complete native requests,
117,399 model forwards and 1.903 allocated GPU-worker hours, including failures.
The final H100 is idle; no worker remains running. No resource ceiling, paused
campaign resume, production kernel work or push. Nine over-limit identities
remain blocked. Six confirmation questions remain unexposed to sparse treatment.

Next: independent review of matched contrasts and weak readout forecasts. Do
not launch confirmation, Stage B/C, an exhaustive MarginGuard oracle or kernel
optimization. Reuse remains parked. Historical mixed/negative reports are intact.

## 2026-10-26 UTC — Commit-boundary and actual online single-pulse study complete

Read [the bounded handoff](results/commit_boundary_single_pulse_20261026/summary.md)
and [verified decisions](results/commit_boundary_single_pulse_20261026/closeout001/method_decisions.json).
Branch denoising_trajectory_research; start748e22b3. Verified generation sources:
B85d2f11d, C723d4cb0; final baseline-only cohort checkpointb52335e8.
CPU corrections preserve old negative conclusions and all frozen inputs.

B qualifies3common states and10distinct historical pulses in24fresh requests.
Committed active K/V agrees numerically across30layers; emitted prefixes and
numerical reset SC agree. Five earlier stops change next RNG/random canvas and
complete output; five unchanged stops reproduce them. This supports measured
RNG-position coupling, not exclusive mediation or expected quality harm.

C completes12questions (4/task), seeds42/43,7arms:21engineering and168panel
exact audit/clean pairs, all168timings qualified. FULL/PW match24/24. Official
quality FULL/PW2/8AIME,6/8HE,4/8LB; all-kept and every pulse5/8,6/8,4/8.
The AIME difference already exists without deletion.8anchor seed cells on5
questions;7direction pairs; only1correct-reference exposed seed cell. No pulse
policy reduces complete N on AIME/LB; HE total N increases13CE,1sham,8high,12low.
Clean W is2.5–9.4%higher than matched all-kept, depending on task/policy.
All stage decisions are no-go for policy advancement. Local gains do not imply
complete utility; no AA/SA/AS/SS, reuse, noninferiority or kernel-promotion claim.

23CPUtests pass;596/601source pins,16model/config files,7runtime files and
scorer reverify.466complete requests,252435explicit model calls,6.286606allocated
GPU-worker hours. One pre-model import failure has0forwards; CPU reader failures
and superseded attempts are preserved. All native workers exited; H100idle.
No resource ceiling, paused campaign, StageB/C, production kernel work or push.
Next: independent review; improve correct-reference opportunity coverage before
another authorized selector study. Original9over-limit LB items remain blocked.

The following pre-existing handoff content and edits remain preserved.

## 2026-10-26 HKT — Response replication and stopping-headroom studies complete

Read the [study handoff](results/response_behavior_and_stopping_headroom_20261025/summary.md)
and [verification receipt](results/response_behavior_and_stopping_headroom_20261025/closeout001/verification.json).
Branch: `denoising_trajectory_research`. Starting HEAD: `3a1e6e9c`.
Verified generation checkpoints: R `5ebd3e66`, H `2480aa68`;
R readout commit: `e2f5d47d`.

Track R completed 700 audit/clean cells: 30 AIME and 40 HumanEval questions,
two seeds, five arms. The 24-cell frozen legacy gate and all 200 supplemental
legacy checks pass. On questions new to Response, AIME is 21/40 versus FULL
21/40, current-error 22/40 and sham 21/40; HumanEval is 56/60 versus FULL
58/60. No primary quality/work gate passes. Paired clean latency versus FULL
is 4.059× on AIME and 2.590× on HumanEval. Legacy behavior reproduces exactly;
the earlier AIME advantage does not generalize to confirmation.

Track H qualified all eight fresh-control cells, three directional banks and
ten deleting requests. Forty deleting GQA checks pass. Remaining native calls
can decrease, but neither directional rule beats current-error/sham in replicated
development. No confirmation pulse ran. One local improvement from 15 to 12/13
calls accompanies a complete-request increase from 767 to 2,963/2,945 calls.
All deleting requests score wrong and reach the output cap. No accuracy
preservation, useful global acceleration or clean speedup is established.

All 31 focused CPU tests pass. The studies used 1,520 complete requests,
326,053 explicit model forwards and 5.2836 allocated GPU-worker hours, including
startup, qualification, warmups and cleanup. No GPU process failed. One relay
preflight error and one derived CPU-reporting error were preserved and repaired
without GPU reruns. The H100 is idle. No paused campaign, Stage B/C, production
kernel campaign or push. Next: independent review of saved native pulse/commit/RNG
evidence before designing another selector.

The following pre-existing handoff content and edits remain preserved.

## Complete Stage A1 mechanism study — 2026-10-25 UTC

Generation source81aae497 (start7f04e2be), branch denoising_trajectory_research.
Protocol62616624c118846e750027659e642beb5c941745c7e68604c4b06b8de3f76bf2.
Review:results/denoising_mechanism_stage_a_20261025/attempt002/summary.md;
root final_complete.json identifies a COMPLETE A1 diagnostic leaf, not A2/B/C.
12questions×42/43 (4 per task;2development/2confirmation), all24fresh-request
qualification cells pass. 19CPUtests;600GQA/current-operator checks,maxerror0.0042722.
Output/N/C/T/RNG/forwards and first-canvas state/QKV routes unchanged by observer.
No restored-output qualification or exact compiled acceptance claim.

576routing-unit states,10608candidates,8232feasible;208states have>=4choices.
24865error/mass-matched pairs, ZERO25%-separated full-response pairs for Q-only
or full-QKV. Residual pairs2337/1956 are separate. No score/location identifies
a development question or qualifies to A2. Even evaluation-only best support
cannot gain10%next-motion vs current-error in any selectable unit(max2.95%).
Q-only improves some absolute forecasts; full-QKV forecast slightly loses to
bias-carry throughout. Residual forecasts lose to carrying current bias.
NO native AA/SA/AS/SS, sparse finalist quality, clean speed or StageB/C result.

Native FULL/PIECEWISE agree per cell: AIME2/8,HE8/8,LB2/8. Common all-kept at
layers5/17/29 in canvas1 gives3/8,8/8,2/8;these are consumer effects,not sparse
score gains. Native commits/tails,caps,missing-final responses,paired intervals
and all negatives are retained. Original9over-limitLB IDs stay blocked.
Prior450-cell CPUaddendum corrects299stale raw work fields without changing
published aggregates;14646oldfirst-bank matched pairs still0full-separated.
Priorresponse AIME15/20 vsCE9/sham10,HEregression and adverseLB remain intact.

127requests,64007counted forwards;worker durations3653.36s,launch accounting
upper bound3686.62s. No campaign ceiling. Actual model GLOBAL/LOCAL skipped0;
QK/PV diagnostic work separate. H100idle,0MiB,0computeclients at closeout.
No GPUworkerfailed;unlaunched001,CPUpreparationerror and lost launcher parent
are preserved/disclosed. Frozen code intact;no paused campaign resumed,no push.
Next:independent bank/forecast review before any new protocol. All6score/location
tracks no-go toA2;Margin oracle and norm-only ValidityReuse parked. Do not launch
StageB/C or optimize these diagnostic scores. See AUDIT_NOTES for averaging
ambiguity and private-vector storage limits. Preserve unrelated worktree edits.

## Complete: expanded native end-to-end selector screen — 2026-10-25 UTC

Branch denoising_trajectory_research. Starting5f95bab0; generation checkpoint
4ac2b53f; V31 execution binding21a3a507/1429aaf3; non-V31 long binding
018ab5f9/1636acaa. Completion-controller source3ee9ab1f. Protocol
88e46d4088a094968ebbeaed05b0ce4b9cf6e824a643675eba257ac9920d35dd.
Read results/denoising_e2e_research_20261024/attempt003/review002/summary.md
first, then summary.md, final_complete.json, closeout001/verification.json and
binding_review001/verification.json. Exact commands and450 per-cell metrics are
in review002/COMMANDS.md and review002/per_cell_metrics.csv.

User-requested10AIME26/10HumanEval/5eligible original long-band LongBench-v2
questions, each seeds42/43,9arms:450 official scores and exact full audit/clean
output/N/C/T pairs. All19 closeout checks pass;0invalid clean timings;559 source
pins and7live runtime sources match.32 pre-generation CPU tests and36 final CPU
tests pass. No native sampler/stopping/RNG/cap change or extra selector forward.
Current Q/K/V only.9original over-limit LongBench IDs remain blocked. The five
eligible long questions cover2domains; exposed small clusters are descriptive.

Official correct counts(AIME/20,HE/20,LB/10): FULL+fix51994=12/20/2,
PIECEWISE=12/20/2,all-kept=11/19/2,V31=6/19/4,current-error=9/19/3,
query-direction response=15/19/2,margin-weighted=10/18/3,certified reuse=12/19/2,
sham=10/19/4. New selectors affect layer29 only; inherited V31 affects5GLOBAL
layers withK128/K8192, so its actual work differs. LOCAL stays dense.

No general accuracy-preserving acceleration or speedup is established. Response
AIME quality leads descriptively, but N/C versus sham ratio0.998[0.946,1.040]
and output length accounts for much of fewer total calls. HE loses1dense-correct
case. Long response needs16031calls versus dense12128/sham11781/V316833;
paired N/C versus dense1.138[0.973,1.330]. Mean clean W(AIME/HE/LB seconds):
dense4.991/.739/63.764,response16.682/2.070/287.100,V317.242/.949/28.857.
0response-identifying matched pairs; AIME first banks have0units with4feasible
alternatives. Distinct selected masks do not establish a contraction mechanism.
Certified reuse refreshes15550times and holds5calls;park this bound. Margin
surrogate is not an exact downstream influence oracle. No production promotion.

Complete panel allocated49117.370worker seconds/405458counted forwards. Earlier
qualification/preflight/failures remain separate with accounting gaps disclosed
in review002/resources.json. Campaign ceilings removed by user; no watchdog,
other-workload preemption or paused-campaign resume. All GPU workers finished;
H100 idle0MiB/0% at02:18:47UTC. No queued experiments or automatic expansion.

Next bounded proposal: improve within-unit equal-work/error/mass bank separation
before fresh-from-prompt AA/SA/AS/SS propagation/hold tests. Full restored output
assembly is still unqualified; do not repurpose first-canvas replay certificates.
Exact MarginGuard, fullQ/K/V predictive response, independent confirmation and
kernels remain deferred. Preserve all earlier negatives and Yuhan/Gaussian32/
C-gate/V31/V2 provenance. Private inputs/generations/logs remain ignored. No push.

## Partial native pulse/hold diagnostic — 2026-10-24 UTC

Branch denoising_trajectory_research; start7febadb6, source checkpoints17b8e7ba
(unlaunched001) andc3dd9855 (executed002). Report:
results/denoising_native_causal_pulsehold_20261024/attempt002/summary.md.
Protocol e0223250d0c7b225e7650e43f64fc7ec8ca4c002d65c819e4d2fbd23709ef9e3.
The four-anchor development stage is PARTIAL; the partial handoff is complete.

AIME26/18 seed42 anchors after5/9 qualify exact native/all-kept first-canvas
replay, live metadata/bytes, new-measurement parity and post-perturbation controls.
Each snapshot covers235 storage spans,276 tensor views,13 alias groups. Actual
native-winner equality passes48 saved repeated-control calls, including33 tied
position occurrences. Acceptance is device reconstructed, not native-buffer exact.
Native PIECEWISE versus all-kept remains a systematic consumer difference.

Both banks enumerate8 single-prefix-rectangle deletions but only2 are feasible,
with0 matched pairs,0 response-identifying pairs,0 distinct selected supports.
Native/all-kept remaining calls are6/6 and2/2. No selected SA/AS/SS branches ran;
factorial effects are unavailable. Four first-pulse current-state records do not
establish propagation, useful selection, stopping acceleration or task quality.

Worker stopped on HumanEval/124 after4 full-request equality failure. Individual
compared fields were not persisted; no HumanEval or complete-request certificate
is issued. Inspect closeout001/qualification_failure.json and frozen worker.py:192.
Anchor6 was not reached. Sources/attempts are preserved; no gate relaxation/retry.
Unrestored work counters include pre-anchor calls; use restored-control counts.
First-pulse/stress-control physical receipts are incomplete. No clean timing.

24 focused CPU tests pass before GPU and at closeout; independent CPU derivative
check10/10 passes. One H100 worker used1795.510313 allocated seconds and640
counted forwards including startup/profile and failed qualification; exit1.
H100 idle/no compute processes at closeout. No other campaign resumed/preempted.
Long/confirmation/scored finalists were deferred before generation. Nine original
over-limit LongBench identities remain blocked without input changes. No ledger
entry for this partial stage; no production, kernel, accuracy or speed promotion.

ResponseGuard and exhaustive MarginGuard: no-go; norm-only ValidityReuse parked.
Review first, then consider a qualification-only HE124 after4 replay that saves
each full comparison field and first divergent call. Before another support run,
freeze a bank with at least4 feasible matched within-unit alternatives. This
handoff does not launch that work. Yuhan reuse/Gaussian32/C-gate/V31/V2 provenance
and all earlier negatives remain intact. Existing review edits are preserved.

## Independent review of native causal diagnostics — October24 evidence

Reviewed results commit 7febadb6 and pre-generation spec af0a4a5f on
denoising_trajectory_research; no GPU work or production selector changes.
Review: results/denoising_native_causal_review_20261024/review001/REVIEW.md.
Proposed follow-up: same directory, NEXT_PROTOCOL.md (not executed/frozen).
Pinned sources and analysis hashes match; independently rerun 19 CPU tests pass
with CUDA disabled. Existing unrelated document/worktree edits are preserved.

Bounded execution evidence is credible, but the two-call SS-versus-AA comparison
mixes state propagation and a second direct sparse intervention. Exact reported
argmax/acceptance counts need qualification: worker topk tie-breaking can differ
from native argmax, and acceptance is reconstructed on CPU. Existing correction
labels count reference evolution even for an identical all-kept branch. Fixed-K
LongBench response/error correlations are .4/.4 at K1450 (no feasible masks) and
.8/1.0 at K2610 (four feasible masks), not evidence of response selection benefit.

Next recommendation: qualify middle/late first-canvas restoration and native
measurement, then a diverse equal-work AA/SA/AS/SS pulse/hold diagnostic with
position-wise decision scores, current-error and guard-matched sham controls.
Do not immediately build an exhaustive MarginGuard oracle. Park the loose norm
ValidityReuse bound; keep response as a competing hypothesis. No task accuracy,
trajectory acceleration, long-context generalization or speed claim is promoted.
Nine original over-limit LongBench identities remain blocked. Proposed next
ceiling: two allocated H100-hours and 10000 counted forwards, only after a new
spec/source freeze and authorization to execute. This review launches nothing.

## Native causal trajectory diagnostics — 2026-10-24 UTC

Verified pre-generation checkpoint af0a4a5f on denoising_trajectory_research.
Report: results/denoising_native_causal_20261024/attempt006/summary.md.
Restore protocol fb915b0d; corrected support protocol1474ac6e.
The bounded diagnostic stage is complete; the broader acceleration plan is partial.

Attempt004 qualifies first-canvas in-place restoration on HumanEval/53:
reference and two restored full continuations match logits, native active state,
output275 tokens, RNG, ten remaining model/engine calls and two committed canvases.
All235 storage spans match immediately after each restoration. Arbitrary later
canvas restoration remains unqualified. Setter failures001/003 and attempt005
output-shape/source-freeze failure remain preserved;002 is CPU-only.

Attempt006 completes smoke plus four short items and one185546-token LongBench
item. Six anchors,23 supports,18 deleting supports; all same-support restores,
explicit-forward/RNG/physical-mask gates pass.3779 observed native executions,
zero measured request captures, one FA4 JIT event per process; no clean timing.
Only GLOBAL layer29/head0/queryblock0 prefix tiles may be pruned; current QKV
is used on retained support; no cached outputs or stale values are substituted.

Feasible mass masks with zero current argmax/acceptance differences change
41/38/22 next-call argmax positions on AIME18/HE70/heldoutHE42, with3/3/12
next-call acceptance differences. All-kept consumer itself changes1–6 current
and4–45 next-call positions against native dense, requiring matched all-kept.
Heldout LongBench response/error correlations with next native logit motion are
0.500/0.524. Response/current-error choose identical supports in all3 heldout
budget groups. K1450/2899 long prefix tiles: all4 candidates fail guards;
K2610/2899: all4 pass. No candidate changes early native stop flags. No sparse
full trajectory, official task score, N/C improvement or speed claim exists.

Decision: no ResponseGuard proxy or benchmark; MarginGuard has only mixed
exploratory first-call influence readouts, no proxy promotion. Prior1481 weak
partial-support validity bounds remain a negative practical result. Next justified
implementation is a diagnostic MarginGuard tile-influence oracle at middle/late
dense states after qualifying restoration there, with independent confirmation.
Do not force a production selector or resume any paused benchmark.

19 focused CPU tests pass twice; frozen sources and analysis identity match.
Attempt006 worker reservation1547.987s; all new causal attempts2660.187s including
startup, warmup, failed attempts, diagnostics and cleanup, not active GPU seconds
or clean W. H100 final check0MiB/0%, no compute clients. No jobs remain.
Nine over-limit LongBench items remain blocked without truncation/replacement.
Original21-item dense census and prior results/provenance are unchanged.
Exact commands, files, source hashes and checks: attempt006/closeout001/.

## Denoising trajectory diagnostics — 2026-10-23 UTC

Verified checkpoint `22c7ba43` on `denoising_trajectory_research`. Current report:
`results/denoising_dynamics_census_20261022/attempt001/execution004/report003/`.
Production protocol `b89d910d`; corrected operator protocol `14eaf14a`.
The broader native acceleration objective remains incomplete.

Completed: dense observer qualification, all21 context-eligible native dense
requests, official scoring, bounded preserved-state response/reuse diagnostics,
22 focused CPU tests,26 integrity checks and all16 checkpoint file hashes.
The observer passes output, prompt, active sampler-state, RNG and forward-count
checks in the tested scope. Census receipts contain12320 observer RNG checks,
zero native stopping reconstruction mismatches, zero request captures/JIT events
and zero LOCAL skips. This does not certify full KV/page/layout state restoration.

Dense results: AIME6/10, N2700/C208=12.981; HumanEval10/10,362/46=7.870;
LongBench0/1,2780/64=43.438. The long item reaches the16384-token output cap,
with21/64 cap canvases and2631/2780 confidence-limited calls. Every request
contains one trailing uncommitted denoising call; use emitted C, not C_observed.
Nine original LongBench prompts exceed262144 tokens and remain blocked by
explicit user instruction, without truncation or replacement. Full30 is partial.

Corrected FP64 operator audit:653 state/budget records,635 distinct physical
supports across84 groups; all finite-difference gates pass. Inputs are inherited
V31 trajectories, one layer, two heads and four sampled rows, not dense native
forks. Held-out response/error correlations are AIME0.906/0.917 and
LongBench0.869/0.919. Response selection versus current-error selection gives
0 lower/22 equal/2 higher future attention-bias-motion groups on AIME, and
5/15/4 on LongBench. These correlated diagnostic groups are not task outcomes.
All1481 partial-support norm certificates fall below0.5, with no bound violations;
all-kept certificates are exactly1. Original FP32 and duplicate-support results
remain preserved. Candidate readout reproduces exactly.

Decision: no cheap ResponseGuard proxy or native benchmark; MarginGuard remains
untested; this norm-bound ValidityReuse is too conservative. Full native state
snapshot/restore and same-support continuation are the next engineering gate,
followed by exact downstream influence diagnostics. No accuracy preservation,
native trajectory acceleration, novelty or speedup is established. Clean S/SN/W
and matched PIECEWISE/all-kept/V31 native controls were not run in this stage.

Running: none. H100 closeout0MiB/0%, no compute clients. Conservative launched
worker reservation1284.865s includes startup, warmup, failures and shutdown; it
is not active GPU time or clean latency. Exact commands and integrity receipt
are in the report. Failed executions001/002/003 remain intact; no paused
campaign resumed. Legacy STATE.json and RESULTS_LEDGER remain unchanged.

Replay addendum (spec checkpoint `15bc18d3`): native_replay001 passes logical
KV/input/logit/sampler/RNG equality across all 30 layers at 12 sampler boundaries
on HumanEval/53. Five measured requests agree at 275 tokens, 12 sampler calls
and 13 model executions; zero extra forwards or request captures/JIT events.
Physical page assignments differ. Two additional CPU tests pass. This is
separate complete native request replay, not in-place restoration; causal
support interventions remain gated. Additional worker reservation 179.500 s;
combined conservative reservation 1464.365 s. No new selector is promoted.
The existing suffix oracle is unsuitable for this study because it performs
extra forwards and includes cached-output interventions.

## Authorized three-panel follow-up complete — 2026-10-23 UTC

Verified source checkpoint `33823ef4` plus exact frozen dependency-fix hashes.
Report: `results/v2_execution_results_20261023/attempt001/`; execution:
`results/v2_execution_followup_20261023/attempt002/`. AIME26 V31 K1920
scores54/90, MATH500 V31 K384441/500. Preserved V2 results remain50/90 and
438/500. HumanEval159/160/161 V2/V31/FULL is unchanged.
RULER128K V2 threshold0.0018561553006146874 reaches48.7459% all-step GLOBAL
sparsity on13 calibration questions,51.8603% on full104; official87.4519/100.
Held sparsity61.9938%, first-canvas49.9422%, overall including LOCAL49.4392%.
The calibration target passed but full-panel GLOBAL work drifted1.86pp above50%.
V31 K8192 historical86.7788/100,47.3315% whole GLOBAL,93.4871% held; actual
kept work98,057,592 V2 versus99,165,600 V31, despite different phase mix/N.
New clean mean W: AIME V315.9013s, MATH V311.5221s, RULER V26.6401s.
Controls and short V2 timings are historical references with explicit hashes;
these cross-date timings do not establish a matched execution speedup.

All new native audit/clean output/N pairs agree; no selector budget errors,
extra forwards, LOCAL skips, timed captures/JIT events. RULER qualification
also matches previous execution output/trajectories. Prefix cache receipts:
520 full projections,400 current-canvas updates,103,979,370 reused prefix rows.
Refresh still averages6.293ms versus historical V313.432ms; held1.633ms versus
0.222ms with very different kept fractions. No dense performance claim.
35CUDA operator tests, native projection parity/reset and protocol/report tests
pass. Negative shared-router and direct-paged attempts remain preserved.

LongBench-v2 was cancelled by the user and never launched a worker. Its guard
stopped the original coordinator after all three active panels completed; exit1
is expected cancellation, not a failed active panel. Original four-panel protocol
and attempts remain partial/scope-superseded, no root final_complete marker.
AUTHORIZED_SCOPE_COMPLETE.json and the report marker close only authorized scope.
Managed session3983 ended; H100 verified idle,0MiB/0% at closeout. No jobs remain.
No further experiments are scheduled. Paired uncertainty and phase work are in
the report. Git publication excludes private inputs/generations and unrelated work.

## User cancels only queued LongBench-v2 — 2026-10-23 UTC

The active attempt002 keeps completed AIMEK1920, running MATHK384 and queued
RULER128K V2 all-step40-50% calibration/evaluation. LongBench-v2 has not started
and is explicitly cancelled. Its PAUSED_USER_REQUEST.json guard rejects every
worker before launch; prepared protocol/source/pools remain intact. The original
frozen four-panel protocol is unchanged; USER_SCOPE_CHANGE_20261023.json records
the three-panel authorized scope. The original coordinator will stop at the
LongBench boundary after the other panels finish; never claim original four-panel
completion. No new LongBench worker or generation is authorized.

## Output-preserving V2 execution follow-up — 2026-10-23 UTC

Base checkpoint5ff5cd06, new source hashes in results/v2_execution_20261023/source_manifest.json.
Selected candidate uses immutable-prefix Gaussian32 projection/packing reuse within
a canvas plus CTA ordering, same online mask/output arithmetic. At128K/~49%
synthetic sparsity complete refresh6517.22->6071.61us;8K424.59->408.84us.
These are synthetic results, not native speedups. Direct-paged TMA/projection
passes6bitwise graph cases but is slower; shared routing queues remain negative.
35CUDA regressions,1cached native integration parity/reset and3policy tests pass.
Native qualification/full panels run in results/v2_execution_followup_20261023/attempt002.
AIMEK1920 native audit/clean qualification passes; full90 audit active at10:39UTC.
Attempt001 failed before generation due missing frozen driver dependency, preserved.
Attempt002 includes dependency fix by exact hashes; its Git staging approval timed
out twice. Source/runtime/model pins verified. Managed session3983.
Existing completed panel unchanged.

New user scope: AIME26 V31K1920 30xseeds42/43/44; MATH500 V31K384 all500x42;
only RULER128K V2 recalibrates to40-50% all-step GLOBAL physical sparsity on
same104subset; LongBench503x42 V31K8192 andV2tau0.021 without dense panels.
Preserve prior HumanEval/AIME/MATH V2 results and old LongBench partial pause.
New LongBench panel is explicitly authorized, never a resume of old attempts.
Native sampler/LOCAL/prefill/commits remain fixed. Use scripts/v2_execution_followup.py
and docs/V2_EXECUTION_FOLLOWUP_20261023.md. Inspect state every15minutes.

## Optimized online refresh and resident execution panel complete — 2026-10-23 UTC

Verified reporting checkpoint`e2d2755c`; complete consolidated report:
`results/optimized_refresh_results_20261023/attempt003/`. Its completion marker,
source/runtime/model hashes, official scores, paired uncertainty and audit/clean
receipts agree. All requested jobs and scorers finished; final service exits0,
H100 has no compute clients. Status was checked at15-minute intervals.
LongBench-v2 never generated after the user's stop instruction; original attempt009
remains partial with completed HumanEval/AIME/MATH suites. No old result replaced.

| Panel | V2 | V31 | FULL dense | PIECEWISE | all-kept |
|---|---:|---:|---:|---:|---:|
| HumanEval164 |159|160|161|161|161|
| AIME30x3,K128 |50|40|51|51|49|
| AIME30x3,K256 |50|42|51|51|49|
| MATH500,V2tau0.2 |438|433|449|449|450|
| RULER128K104,official/100 |86.346|86.779|86.683|86.683|87.115|

MATHtau0.2 attains47.6038% whole GLOBAL and49.3625% held sparsity; oldtau3.2
392/500 at77.58% remains supplementary. AIMEK256 gains2/90 overK128, paired
95% accuracy interval[-4.44,+8.89]pp. V2 minus V31: AIMEK128+11.11pp
[+4.44,+18.89], AIMEK256+8.89[+1.11,+17.78], MATH+1.00[-1.20,+3.20],
HumanEval-0.61[-3.05,+1.83], RULER-0.43[-3.56,+2.45]. Not noninferiority.

V2 clean mean request time vs FULL is1.233x HumanEval,1.239x AIME,
1.180x MATH and1.004x RULER; no dense speedup established. V2 beats V31 mean
request time on short workloads but trajectories differ; no kernel-only inference.
RULER V2/V31 held sparsity94.64/93.49%, whole79.94/47.33%; approximate held
matching only, total work explicitly mismatched. Native sampler/LOCAL/prefill
preserved, zero timed captures/JIT, zero audited LOCAL skips and no extra sparse
forwards. All new native output/N audit-clean pairs agree. Source-selected V2
remains true online; synthetic8K427.90us still slower than dense363.58/paged287.47.

Detailed N,N/C,T,S/N,S,W, per-phase latency, physical phase/first-canvas/whole
counts, uncertainty and exact source identities are in the report. Calibration is
transductive and computation-only; RULER uses original thinking-off prefilled
104 balanced prompts. No jobs remain running. Next research requires a new
named protocol; all negative designs and partial attempts remain intact.

## Current MATH complete; stopped before LongBench — 2026-10-22 UTC

Attempt009 has complete official scored HumanEval164, AIME26 30x3seeds and
MATH500500 panels across five arms. MATH all40 audit/clean worker shards pass;
audit/clean trajectories agree. No LongBench run directory or generation exists.
The boundary controller set the user pause during the final MATH clean worker;
the coordinator scored MATH then exited through its expected explicit-pause
exception. Whole four-suite campaign remains partial, no final_complete marker.
Completed suite results are preserved, not relabeled as whole-campaign completion.

MATH high-sparsity V2 at3.2 scores392/500 with77.5753% whole GLOBAL and79.4255%
held sparsity; V31K128433/500, dense FULL/PIECEWISE449/500, all-kept450/500.
Retain as supplementary and recalibrate V2 downward on32 examined full-request
work strata to40-50% held/whole. New follow-up attempt002 prepares MATH lower
V2, AIMEK256 and balanced RULER128K104; source80e7fa0c freezes protocol/driver
and ten CPU tests pass. Preserve source-identical reference arms through explicit
immutable paths/hashes. Prior HumanEval/AIME results remain. Monitor every
15minutes; final follow-up results require full coverage, native qualification,
threshold gates, official scores and completion markers.

## User changes follow-up order; finish MATH then pause LongBench — 2026-10-22 UTC

The active attempt009 continues its current MATH500 panel. A dedicated boundary
controller is armed to set PAUSED_USER_REQUEST only after the final all-kept
clean shard004 worker passes launch gating, allowing it and official MATH scoring
to finish. The next LongBench job will be rejected before launch. Preserve
completed HumanEval/AIME results and label the original campaign partial.

Source checkpoint for the next follow-up is in the Git log, with spec
`docs/OPTIMIZED_REFRESH_FOLLOWUP_20261022.md` and driver
`scripts/optimized_refresh_followup.py`. Recalibrate MATH V2 downward on32
full-request work strata (four short calibration prompts were unrepresentative)
to40-50% held AND whole GLOBAL sparsity, then run V2 over500 while retaining
source-identical controls. Test AIME V31K256 on30xseeds42/43/44 and pair against
preserved K128. Add the same balanced104 RULER128K prompts,13tasks x8,
seed42, V31K8192 and physically work-matched V2 threshold. RULER's original
thinking-off/prefilled inputs and output budgets stay intact. Ten CPU tests
pass, including fractional RULER scoring/cluster handling and physical gates.
No new GPU follow-up starts before current MATH completion/pause. Monitor
process status every15minutes; all older partial attempts stay immutable.

## Full panel with disclosed MATH500 calibration ceiling — 2026-10-22 UTC

At checkpoint `7bd6128e`, freeze attempt009 using all passing native gates,
source-identical qualification evidence, and measured thresholds. HumanEval
0.5600716206066294 and LongBench0.021 are fixed by user. AIME26 uses
0.059460355750136064 (45.6943% held GLOBAL calibration sparsity). MATH500
uses3.2 with an explicitly disclosed target miss:38.8122%, below40-50%.

Thresholds3.2/6.4/12.8 produced identical MATH calibration output hashes,
calls and physical work. All70880 kept held tiles among115840 eligible equal
the mandatory current-canvas/boundary plus first-tile floor on those measured
trajectories. Frozen per-canvas proof is in attempt008/diagnostics. Further
threshold increases cannot remove work on those trajectories; do not extrapolate
this ceiling to the full500 cohort. Seven policy tests pass, including rejection
of a claimed ceiling when nonmandatory tiles remain. Attempt008 stays partial;
no earlier attempt launched a full panel.

Proceed with fresh complete audit/clean generation and official scoring under
native decoding. Every older attempt and the2026-10-21 campaign remains
preserved. Kernel/library/runtime identities are unchanged. Monitor every
15minutes and report completed results only after final_complete.json, full
coverage, scoring and trajectory/receipt gates agree.

## MATH500 calibration extension, native gates passed — 2026-10-22 UTC

Source checkpoint `3db64cea` freezes attempt008 after attempt007 passed native
qualification across all four workload profiles and five arms. HumanEval is
fixed at0.5600716206066294 and LongBench at0.021, without new calibration.
AIME26 threshold0.059460355750136064 achieved45.6943% actual held GLOBAL
physical sparsity on four full-native calibration requests. MATH500 reached
32.0452% at0.8, so the gate stopped before full benchmark generation.

Attempt008 preserves original qualification record/config/receipt/completion
hashes and AIME/MATH computation-only candidates. Only MATH500 expands to
1.6/3.2/6.4/12.8 before the same bounded refinements. Five CPU policy tests
pass, including no calibration forwards for fixed/in-range workloads and
rejection of changed worker evidence. Attention/runtime sources, selected
kernels, model, sampler and input identities are unchanged. All older attempts
remain partial. Once MATH passes, run the complete fresh audit/clean panel
and official scorers. Status checks stay at15minutes; no completion claim
without final_complete.json and matched full coverage.

## Fixed-threshold native benchmark protocol — 2026-10-22 UTC

At source checkpoint `c31224ae`, the user changes only threshold policy:
HumanEval reuses saved K128 work-matched threshold `0.5600716206066294`;
LongBench-v2 uses `0.021`, both without new calibration. Only AIME26 and MATH500
calibrate to 40-50% actual held GLOBAL physical sparsity. Attempt007 freezes
these choices and reports observed work/mismatch for every workload. Three CPU
policy tests pass, including no calibration launches for fixed workloads and
rejection of qualification evidence after a worker source change.

Attempt006 is preserved partial after 29 completed qualification jobs. Its
current worker was allowed to finish before the verified coordinator was stopped;
no calibration or full panel launched. New attempt007 may reference only
completed audit/clean qualification pairs with identical worker/runtime sources,
model, kernel, inputs, budgets and threshold. Changed-threshold V2 pairs and all
full benchmark generations run fresh. The selected V2/FA4 attention kernels and
bounded V31 selector are unchanged. Continue 15-minute status checks; require
final_complete.json before reporting completed results.

## Native benchmark relaunch after V31 warm-up memory fix — 2026-10-22 UTC

At verified source checkpoint `f7318fa3`, V31 selector tests pass 9/9 on H100
(33.31 seconds), including exact long-context budgets, invalid rows and stable
ties at 2204 prefix tiles. Above 512 KV64 tiles, bounded row normalizers and
tile-score kernels feed the same top-k/list rule. Repair scans retain at most
128 tiles at once. The selected FA4 observer, V2 library, and resident consumer
remain unchanged. Every additional selector launch/allocation is charged.

Attempt005 is preserved partial after 32 passing native qualification jobs.
LongBench V31 failed during untimed selector warm-up with CUDA out of memory;
no workload calibration or full panel launched. Warm-up had synthesized a
prefix beyond the configured limit. New attempt006 freezes the corrected
selector and context bounds before repeating qualification, full-request held
calibration, full audit/clean coverage, and official scoring. Only a matching
`final_complete.json` establishes completion. The 2026-10-21 campaign remains
paused/partial. Status checks are every 15 minutes as requested by the user.

## Active optimized multi-benchmark campaign — 2026-10-22, 03:14 UTC

Current attempt is `results/optimized_refresh_benchmarks_20261022/attempt005/`,
source checkpoint `6ecdfbf6`, durable unit
`dlm-optimized-refresh-20261022-a005.service`. It is at native qualification;
no final score or completion marker exists. The service continues through
full-request held-tile calibration, full audit/clean panels and official scoring
only if gates pass. K128 for AIME/MATH/HumanEval; K8192 for LongBench503.
Native resident all-kept HumanEval pair passes with exact full physical work
133120/133120, 280 GLOBAL calls, zero LOCAL skips/copies/JIT/captures and matching
audit/clean trajectory. Universal counters cover every arm. Source/kernel/model
and input fingerprints are frozen; raw records remain private.

Attempt004 stopped at its resident all-kept audit because top-level GLOBAL
totals were omitted while phase totals were present. Fix6ecdfbf6 derives
totals from actual geometry, with exact-count tests passing at 641 and 8192 keys.
No calibration or scored panel launched in attempt004. Its artifacts and
failed service are preserved. All old attempts remain partial; the old
2026-10-21 attempt004 remains explicitly paused. New shards contain at most 128
requests to amortize engine loading; same seed/input/native warmup and timing
rules apply. See attempt005/README.md, service_receipt.json, state.json and
coordinator.log. Require final_complete.json before final-result claims.

## Training-free denoising-dynamics study plan — 2026-10-22, 14:00 HKT

At verified HEAD `d58818b4`, documented the next research direction without
implementing or launching GPU work:
`results/denoising_dynamics_study_plan_20261022/`. The plan incorporates the
prior trajectory/value reviews, native DiffusionGemma analysis, corrected
HumanEval evidence, and the latest refresh/resident execution findings. Existing
uncommitted work and other campaigns remain untouched; no queue was inspected,
resumed, or modified.

The first three named tracks are `ResponseGuard`, `MarginGuard`, and
`ValidityReuse`. ResponseGuard selects fixed-budget support using value/key and
current-state response with mass, output-bias, and canvas-renormalization
guards. MarginGuard protects downstream decision directions, first as an exact
diagnostic oracle and only later through a validated cheap proxy. ValidityReuse
uses a within-canvas retained-mass bound to control mask lifetime and resets the
certificate at canvas transitions. The plan keeps expensive diagnostics even if
their first implementation is slow; later Hopper fusion/resident execution may
hide that cost, but no future kernel is assumed to make a negative result
positive.

The diagnostic protocol records stable/confident position fractions and dwell,
retrospective terminal attribution, effective-block confidence curves,
removable-perturbation headroom, current-canvas renormalization, value/key
response, correction/break transitions, stopping bottlenecks, and exact native
state forks. The validation protocol fixes 10-item LongBench-v2, AIME26, and
HumanEval screening subsets plus independent confirmation subsets. It requires
matched dense/PIECEWISE/all-kept/V31 controls, native stopping and RNG, physical
tile accounting, clean selector overhead, and calls per canvas rather than total
calls alone.

No native observer/selector implementation, protocol freeze, score, trajectory
result, latency claim, or GPU reservation follows from this plan. Pure NumPy
reference identities and seven CPU tests were added as low-risk scaffolding;
native implementation begins only in a new study attempt after the CPU/state-
reference gates described in the documents.

## Further refresh optimization — 2026-10-21 UTC

User requests completion in order: finish V2 refresh, qualify combined execution,
then workload calibration and a fresh full panel. New synthetic attempt002 retains
all preceding attempts. Q32 unique warp-MMA is correct on tested operators but
8K complete refresh2968.6us, a clear negative. Previously unmeasured dual retained
queue602.7us. Q64 single-WG/two-channel register-P459.98us, shared-P677.46us and
hardware-cluster-barrier521.33us also fail to improve the449us complete best.
Aligned-query/key specialization improves full8K refresh to433.11us, versus
359.32us plain dense and288.48us native paged dense in the same screen; still
fails dense parity. Combined40H100regressions pass with that library1cc9e55f.
Generic masked fallback remains. Low unrolling507.47us and combined hoisted
descriptors434.10us lose or tie. Unique cooperative global queue539.65us and
non-spilling PV/next-QK overlap515.70us remain negatives, each passes80changing-
input graph replays with exact masks and relativeL2<0.003. Interior/tail library
200354cb improves8K complete refresh to429.32us, cached-prefix414.12us; matched
plain dense365.77us, native paged288.75us. Its16kernel tests pass, including
irregular1025key/Q256graph coverage. Full12-cell synthetic matrix attempt018
passes:50% at1K/4K/8K/16K complete80.58/222.77/427.90/860.36us; matched plain
dense46.95/180.42/363.58/717.77us and native paged137.16/199.65/287.47/471.89us.
All43combined current regressions pass,0failure/skip,41.45s. Actual timed captures0.
Unique/interleaved QK queues, split-key, lookahead, wide-QK
bundles, early-copy handshakes and compact descriptors remain slower; preserve
attempt003-017builds/receipts. Static-address descriptor attempt012 failed output
launch qualification and is abandoned. No inferred/nominal work speedup claim.
No native source promotion, workload calibration or benchmark relaunch has
occurred. Generic unpacked wrapper now rejects malformed held maps before
launch. See attempt002/README.md and frozen builds/screens. Documentation and
kernel staging succeeded in small batches; local commit5a5611e2f3f51c81466a64c5548fb69d502fba0b
now preserves the pending150source/test/doc/sanitized-summary files. Follow-up
sources receive another checkpoint; unrelated concurrent planning edits remain.

## Sparse execution first — 2026-10-21 UTC (campaign paused by explicit user instruction)

Stop benchmark campaign before optimization. Unit dlm-optimized-refresh-
20261021-a004 is inactive/dead, MainPID0, GPU clients empty after SIGTERM via
systemctl stop. Preserve results/optimized_refresh_benchmarks_20261021/attempt004
with PAUSED_USER_REQUEST.json and pause_receipt_20261021.json:85 completed job
markers,1698 saved records. Full campaign is diagnostic/partial, not completed;
no further benchmark work or resume in this attempt. State.json predates pause,
so PAUSED_USER_REQUEST is authoritative. New short budgets all K128: AIME26
30x42/43/44, MATH500 full500 seed42, HumanEval164 seed42; LongBench K8192.
Old K1728 AIME/MATH remain supplementary only. New V2 per-workload target is
40-50% actual held GLOBAL physical sparsity, not old work-match threshold.

New design/spec docs/SPARSE_EXECUTION_20261021.md; results/sparse_execution_
20261021/attempt001. Implemented resident compact/split maps and persistent
page/used/out buffers in resident_sparse.py, independent FlexConsumer prototype,
and native resident_execution_runtime.py to bypass original held-step copying
and per-call page metadata. Refresh/initial lifecycle and current-QKV remain.
Native held path uses paged FA4; mask metadata built at refresh, carry map at
canvas transition. No selector or list build on held calls. Six changing-input
mask/page/KV CUDA-graph tests pass including stable device addresses.

Initial 50% synthetic screen001: resident best25.55/70.32/113.39/196.03us at
1024/4096/8192/16384 keys vs plain dense46.60/168.19/361.51/722.89us. Captured
synthetic only, no native speed claim. Flex screen002 correct but slower:
107.01us at1024,777.82us8192, vs native resident~26/115us. Preserve as negative.
Completed required synthetic held/refresh12-cell matrices under attempt001:
screen005/receipt.json and refresh001/receipt.json, plus summary.md. Charged
host held-bucket medians at50% physical sparsity33.62/101.35/128.41/208.20us,
vs plain dense62.74/175.12/365.39/726.83us and native paged dense141.90/206.70/
294.96/480.37us. Buckets prime graph compilation outside timing, read current
paged K/V, charge Q staging/output delivery, and do not rebuild held metadata.
2 padded-bucket changing-length/mask/page/KV graph tests pass;10 direct-output
and fused Gaussian projection/pack cases pass. Flex is slower at every shape.

native001 bounded resident fixed-split qualification completed: exact audit/
clean hash/204calls/16canvas intervals, zero captures/errors,695held calls with
no KV copy/selector/list build. native002 static graph-bucket audit/clean match
49sampler calls/5canvases/hash/intervals,0captures, but timing withheld due JIT
warnings. native004 adds bounded selector specialization prewarm and an actual
per-request Triton compile counter: audit/clean hash/calls/intervals match with
0captures/0Triton compilations. No clean request speedup claim without matched
controls. Split arithmetic changes trajectories; do not compare N/S across these
variants as an execution-speedup estimate. Native005 long examined HumanEval145 qualifies direct paged refresh:170such
refreshes,2000held calls, audit/clean hash/529sampler calls/32canvas intervals
match with0timed captures/Triton compilations. Native006 V2 tau0.05 qualifies
45.338% physical held GLOBAL sparsity on that examined diagnostic; hash/563calls/
32canvas intervals match,0timed JIT events/captures/extra forwards/LOCAL skips.
Whole-request GLOBAL sparsity45.087%; first canvas near dense. This is not a
per-workload calibration, native speedup or scored benchmark result.

V31 direct native paged observation with rare paged underflow repair passes
2 changing-cache/page/extreme-logit cases;8K302.55us vs native dense288.34us,
16K492.32us vs470.09us (refresh004). Static dispatch stays contiguous through4K
and paged above4K. Full synthetic held/refresh matrices pass;40combined current
regressions pass. Current experimental source snapshot qualified_source/attempt001
records explicit file hashes; native attempts pin their own prior exact variants.

V2 unique packed router, two-channel router, retained-only event queue, register-
source queue and full-output Triton prototype are preserved negatives. The
retained-only queue lowers8K unique-producer refresh517.5->480.4us but still
loses to selected459.3us. 3D-TMA single-transaction variant passes13cases and
gives modest8K449.0us vs~458us (refresh008), still slower than dense. Hoisted
QK descriptors pass13cases but no material gain. Within-canvas unchanged-prefix
Gaussian32 projection cache passes7operand/output cases and modestly improves
refresh; it is not installed in the native worker. All V2 paths remain true
online conditional PV; no two-pass replacement or hidden dense output.

Nsight Compute2025.4.1 hardware counters denied ERR_NVGPUCTRPERM; no driver
permissions changed. Separate clock64 stage diagnostic passes bitwise output/
mask checks on12cells. At50%, instrumented QK/softmax/staging~64-66% CTA cycles;
projectedPV~12%,risk~9%,conditionalPV+Vwait~10%,nextKwait~4%. These are perturbed
stage intervals, not clean-time fractions/hardware stall counters/FLOP shares.

Old campaign mutable controller now rejects PAUSED_USER_REQUEST and disables
legacy prepare/full-run first-canvas calibration paths (2guard tests pass). Frozen
old files unchanged. No full benchmark relaunch or result ledger entry. Per-
workload40-50% V2 held calibration, source-matched native controls and V2 dense
refresh parity remain outstanding. See attempt001/summary.md for evidence.
Final diagnostics idle; no worker/service or foreign GPU client remains.
Local commit not created: automatic permission review timed out twice on git add
(initial + permitted retry); no Git mutation executed. Verified HEAD remains
755b528c7c4b2932069f729d50133275949bfba3. Explicit source snapshot hashes and
commit_status.json preserve the reviewable current implementation.

After kernel/synthetic/native gates pass, relaunch full benchmark in a new
source/runtime/data-frozen attempt; never revive old attempt004. Preserve
sampler, dense LOCAL/prefill/commit and original method attribution. No subagents.

## Historical optimized refresh campaign — superseded and paused 2026-10-21 UTC

User explicitly requested current optimized V2/V31/dense evaluation on AIME26,
MATH500, HumanEval and LongBench-v2; this supersedes the prior dense-parity gate.
New frozen root results/optimized_refresh_benchmarks_20261021/attempt004.
Verified HEAD755b528c plus explicit frozen uncommitted source; protocol.json
pins source/input/kernel/runtime. Unit dlm-optimized-refresh-20261021-a004 runs
one H100 worker at a time; state.json and coordinator.log are authoritative.
Do not resume any old paused campaign. First service launch approval review
timed out without creating a unit; a single retry was accepted.

Scope: all30 AIME26 x42/43/44; MATH500 all500 seed42; HumanEval164 seed42;
LongBench-v2 full503 seed42, all thinking-on. V31 prefix budgets1728/1728/128/8192.
Arms: online optimized V2, optimized V31, corrected FULL51994 dense, PIECEWISE
dense, all-kept FA4. Current V2 binary7300f103369c804d schedule2 returns sparse
refresh output, fixed threshold; inherited held/carry consumer unchanged.
V31 exponentiated-score FA4 observer/fused topk/list, no overlap. Native sampler
unchanged, deterministic Inductor policy inherited. Fresh controls required.

Preflight21 H100 tests pass plus2 phase-timing adapter tests. HumanEval isolated
scorer preflight passes. Native V31 and V2 smoke each passed zero capture,
finite/budget/scope checks; these are not scored benchmark results. Earlier
attempt001/002 retained and superseded after smoke/harness additions. V2 smoke
receipt confirms online output and sparse refresh physical accounting.

Attempt004 completed the V31 four-item HumanEval first-canvas control and
V2 prior-threshold candidate; the prior missed tolerance and bounded calibration
is running additional thresholds. No scored full-benchmark records yet.
First-canvas work-only calibration runs first (existing HumanEval K128 threshold
0.5600716206066294, .021 prior for others). Bound candidates/refinements and
freeze by absolute GLOBAL kept-PV tile work; do not use accuracy/latency.
Audit/clean native paired-hash qualification gates each suite; full coverage
uses resumable <=32-cell shards, separate synchronized boundary clean timing,
official scorers and paired/item-clustered intervals. No completed benchmark
claim until final_complete.json. GLOBAL PV-kept match is not total FLOP match:
selected V2 repeats QK/routing four times; all costs charged.

Monitor live process/GPU/saved records at least every30 minutes; do not rely
only on heartbeat. Failed worker stops the coordinator with state/receipt;
fixes need a new frozen attempt. Model inputs/gold/generations stay private.
No new native result-ledger entry yet. STATE.json remains historical.

Relaunch correction: attempt003 completed four calibration control records,
then integrity checking rejected generated Python bytecode in the source
manifest. Python/CUDA sources were unchanged. Attempt004 excludes __pycache__
and *.pyc and disables bytecode writes; attempt003 remains immutable/failed.

## V2 scheduling/warp-specialization continuation — 2026-10-21 UTC (synthetic complete, dense parity unmet)

Verified HEAD `755b528c`; no commit change. New experimental sources are frozen
under `results/v2_online_warpspec_20261021/frozen/attempt003` before final timing,
with the last wider-group negative recorded in `frozen/attempt004`. Exact tested
CUDA, headers, libraries and compiler receipts: `qualified_source/attempt002`.
Report: `report/attempt001/summary.md`; diagnostic completion marker explicitly
sets objective_achieved=false. Preserve Yuhan inherited reuse, Junyu Gaussian32
and NVIDIA BLASST/CUTLASS attribution.

The selected online Q128/two-WG kernel uses four128-channel output groups,
register-source BF16 PZ/PV, packed Gaussian32 high/residual values, one-barrier
risk voting, WG-local waits, next-K/early-V overlap, SFU base2 exponentials and
folded unnormalized projected-risk arithmetic. BF16x3 and explicit fast math
are named numerical choices. Schedule2 uses233 registers and zero spills;
it prefetches all V but skips rejected full PV online. Schedule3 also skips
V loading for rejected tiles and is separately measured. Fresh current-V
projection/RMS, packing and fast list compaction are fully charged.

Final clean complete-refresh medians at1024/4096/8192/16384 keys are
84.10/239.20/460.20/892.71us versus plain dense46.72/173.13/361.68/710.40us.
The corrected previous online kernel with the same fast lists takes
104.31/327.51/635.47/1236.88us:19–28% improvement, still no dense parity.
At8192, all-kept FA4 is338.49us and dynamic dense295.07us, both faster.
Q256/H16/Hkv2/D512 random BF16 QKV, approximately50% physical GLOBAL sparsity;
512 has37.5% due mandatory support. These are synthetic per-geometry scalar
thresholds, not HumanEval first-canvas work matching. Core timing includes
packing. Native LOCAL/prefill, sampler and held/carry paths are not exercised.

Independent diagnostic and production each pass9 cases; all13 H100 regressions
pass with zero failures/skips. Final timing masks exact, same-mask FA4 output
relativeL2<=0.00307, projected-state error<=1.23e-6, logmass<=9.54e-7.
Actual timed capture counter0,9 rotated rounds of30 replays, before/after no
foreign clients. Frozen hashes and exact binary copies verified. These operator
checks do not establish native denoising accuracy or trajectory equivalence.

Correction to the preceding handoff: review found the old channel-router builder
missed initial epoch initialization/rendezvous due an output-array text mismatch.
Keep old frozen artifacts unchanged and treat their passing race evidence as
provisional. The generic anchor now validates exactly once; the corrected
previous control was rebuilt, qualified and remeasured in the final comparison.

Single-router/PV-CTA DSM, vectorized handoff, staged QK, router/PV-WG queue,
QK lookahead, two-scorebank overlap and FP16-PZ are retained negatives.
A final two-group256-channel design removes spills with unroll4, halves QK
duplication and passes qualification but costs509.38us at8192. The selected
four-group design repeats QK/routing four times for SM coverage; it therefore
does not realize the ideal single-QK plus half-PV flop count. At8192, custom
all-kept core451.74us versus sparse core427.63us shows only5.3% savings.
No hardware-counter attribution or theoretical impossibility claim follows.

Running: none; final H100 idle,0MiB/no compute client. No foreign signal was
needed. Our stalled lookahead/queued-worker termination receipt is retained.
Completed-screen worker reservation638.12s excludes tests/qualification/probes,
builds and failed/stalled workers; it is not active or total campaign GPU time.
No native HumanEval/AIME26/LongBench503 run, old paused study or installed
runtime was changed. Next: efficient unique-QK probability handoff with useful
parallelism and less serialization. Require a new frozen attempt, full refresh
dense parity, native qualification and first-canvas work matching before task
claims or conditional expansion. STATE remains historical; no native ledger
entry is created for this synthetic diagnostic.

## V2 TMA/channel-router continuation — 2026-10-21 UTC (synthetic complete, objective partial)

Verified HEAD `755b528c`; uncommitted experimental source is frozen in
`results/v2_online_pipeline_20261021/frozen/attempt004`. Exact compiled CUDA,
headers, binaries and compiler receipts: `qualified_source/attempt002`.
Final report: `report/attempt004/summary.md`; clean timing: `screen/attempt025`.
Yuhan reuse and Junyu Gaussian32/Hopper provenance remain explicit.

The selected true-online variant partitions QK over two WGs, splits output
channels into two CTA groups for better SM coverage, and computes full Gaussian32
PZ/risk in WG0. It uses TMA Q/K and retained-only V, next-K overlap, leader
acquire/release votes, retained-mass output normalization and fused FA4-list
compaction. Build uses explicit approximate division, not global fast math.
Schedule3 compiles with214 registers and zero spills. The winner was frozen
before timing in attempt003; attempt004 records the final builder extension and
byte-identical regenerated winning CUDA source. QK/routing duplication
across output-channel groups is charged; each full-PV output channel executes
once on retained blocks. The Gaussian projection/RMS still reads full current V.

Complete online API at keys1024/4096/8192 is102.46/322.18/629.52us versus previous
online184.63/589.47/1147.74us (44–45% time reduction), previous given the same fast
lists165.04/569.15/1134.71us, and two-pass185.38/609.74/1156.42us. Plain dense
46.23/166.18/358.58us remains faster; at8192 dynamic dense291.24us is stronger.
At16384, online1236.06us versus plain707.13/dynamic479.72us also fails the target.
GLOBAL physical gate-tile sparsity is~50%; short512 has37.5% mandatory-support
limit. These are synthetic per-geometry calibrations, not first-canvas native
work matching. Current LOCAL/prefill and native sampler were not exercised.

Final diagnostic and production binaries each pass6 independent mask/output
cases; nine H100 regressions pass with zero failures/errors/skips, including
changing-support graph replay, extreme logits, partial tiles, list equivalence
and fresh current-V recomputation. Final masks match; same-mask output relative
L2~0.003 is not native equivalence. Actual timed capture count0. Source snapshot
hashes agree. Final GPU readback is idle. Screen004/005/008/009 are excluded for
foreign clients. The user extended preemption authorization to the identified
GR00T sprof_1020 campaign, but no matching live client was seen after approval
and no signal was needed. Failed source/qualification/report attempts remain.

Running: none. Native HumanEval K128 thinking-on, AIME26 seeds42/43/44 and
LongBench-v2 full503 seed42 remain unlaunched for this output variant because
the dense-performance gate fails. No old paused study or installed environment
changed. Prior native replay approval-review status is preserved in the older
handoff below; the GR00T response authorizes resource preemption specifically.
Next: a deeper FA4-style QK/softmax/PV software pipeline with fewer serial gate
waits; preserve ordered full-softmax/projected-PV semantics and charge duplicated
work. Existing overlap/wavefront/channel negatives bound the simple alternatives.
Final reduced-unroll overlap screens remove spills but still lose; the compiler
reports WGMMA serialization in the channel-router overlap control.
Require new source-frozen native qualification and first-canvas work matching
before task-level or end-to-end claims. STATE.json remains a historical ledger,
and no native result-ledger entry is added for these synthetic diagnostics.

## V31 refresh optimization and real online V2 — 2026-10-21 UTC (objective partial)

Verified HEAD `755b528c`; experimental source is uncommitted and frozen at
`results/refresh_kernel_optimization_20261021/frozen/attempt004`.
Report: `report/attempt001/summary.md`; final clean timing: `screen/attempt013`.
Inherited Yuhan reuse and Junyu Gaussian32/Hopper attribution are retained.

V31 now observes FA4's existing exponentiated scores, removes unused tail QK,
and fuses normalization/top-k/list construction. Rare underflow repair is tested
and included. Six H100 regression tests pass, zero failures/skips; overlap remains
disabled. Complete static-dispatch refresh at keys1024/4096/8192 is
56.07/191.83/366.37us versus inherited299.94/372.00/468.48us and plain dense
46.90/172.94/358.71us. At8192, matched dynamic dispatch gives dense294.21us and
V31306.52us; distinguish dispatch savings from observation overhead.

V2 is genuinely online: one ascending QK/PZ traversal, fixed scalar gate, Q128
vote, retained-only full PV/output normalizer. Fresh full-current-V projection/
RMS is charged. Lean routing, BF16x3 PZ and double-buffered cluster votes are
best. Nine qualification cases and final timing shapes have zero mask errors;
custom PV relativeL2 is about0.003 versus same-mask FA4. No native equivalence
follows. At~50% GLOBAL sparsity complete refresh187.55/601.06/1158.78us is tied
or1–3% ahead of measured two-pass references, but3.2–4.0x slower than plain FA4.
The dense speed objective remains unmet. Compiler reports spills; hardware
profiling returnedERR_NVGPUCTRPERM, so no measured stall attribution is claimed.

Done: source/hash verification; clean interleaved graph replay with measured
captures0; TF32/BF16x3, roles/layout/TMA and deferred-staging negatives preserved.
Authorized FastWAM reclamation receipt exists. Screen007 is contaminated;
screen006 is conservatively excluded. Final GPU readback has no compute clients.
Running: none. Native HumanEval and conditional AIME26/LongBench503 expansion
remain unlaunched for these variants because the online performance gate fails.
No old paused study, native sampler, installed FA4 or main held consumer changed.
Next: reduce routing/PV register pressure and integrate with the FA4 pipeline;
require fresh native qualification/calibration before any task-result claim.

## V2 sparse refresh kernel diagnostics — 2026-10-20 UTC (partial)

Verified repository HEAD `755b528c`; new kernel/source/spec are uncommitted.
User requests V2 sparse refresh optimization, HumanEval164 K128 thinking-on,
then conditional AIME26 seeds42/43/44 and LongBench-v2 full503 seed42 with prior
budgets and first-canvas work calibration. New independent study:
`results/v2_sparse_refresh_kernel_20261020/`; report at
`report/attempt001/summary.md`, qualified source at `qualified_source/attempt001`.

Source inspection: published V2 returns dense observing FA4 output on initial/
progress refresh, then reuses its value-selected map on later calls. New
`v2_sparse_refresh` candidates return current masked full-dimensional output
on refresh, so they are separate variants. Native held/carry consumer and
sampler are untouched. Inherited Yuhan reuse and Junyu Gaussian32 attribution
are retained. No installed environment, peer source or old campaign changed.

Done: fused Q128 QK/PZ/ordered scan plus sparse FA4; max/scaled-sum and squared
risk optimization; faster parallel-summary scan; duplicate Q128 routing with
Q64 conditional full-PV output; D64 streaming and warp-layout screens.14 H100
operator tests pass with zero failures/skips. Synthetic16Q/2KV/D512/Q256 final
benchmark at about50% sparsity has zero mask disagreements for reported
normalized/conditional-PV variants and0.00273–0.00301 relative L2 versus FA4 on
the same mask for custom PV. Timed graph captures0. Failed shared-memory and
multi-CTA planner attempts are retained. Final source/receipts/hash checks pass.

Synthetic complete-refresh GPU medians: keys1024/4096/8192 V31
299.73/367.61/461.00us; best sparse160.17/490.42/998.86us; plain dense
47.22/169.28/361.44us. Short-context complete-refresh lead only; no general
kernel gain, HumanEval accuracy, trajectory or request-latency claim.

Blocked action: automatic approval review rejected both persisted native QKV
capture and GPU-only HumanEval attention replay as requiring explicit private-
input replay authorization. Neither worker launched. User approval question is
pending for HumanEval K128 thinking-on, current GPU tensors, numeric-only saved
results, discarded generations. Commit was also rejected; review permitted an
immutable source snapshot, used here. No Git index/history change occurred.

Running: none; H100 verified idle after synthetic timing. Next: user approval,
fresh source-frozen live replay attempt, native performance/operator gates,
variant-specific first-canvas calibration and full HumanEval scoring/controls
only if warranted. AIME K1728 and LongBench K8192 remain conditional; neither
new generation nor any older paused study was launched. No result-ledger entry
or native-completion marker is created for this partial synthetic diagnostic.

## HumanEval reproducibility documentation — 2026-10-20 update

Reviewed completed publications at `09877bcb`; scientific deploy remains
`435511e4`, K256/K128 protocols `55370024`/`187719fc`. README now links a
detailed account of compiler-reduction drift, observing-FA4 overlap variation,
the two corrections, full-panel verification and limits on LongBench attribution.
`results/humaneval_documentation_20261020/attempt001/` presents all methods,
budgets and thinking modes with uncertainty, calibration, work and tail counts.
Documentation only: no runtime, frozen result or experiment state changes.
Other uncommitted research and AGENTS changes remain separately owned.

## Corrected HumanEval K256 and K128 complete — 2026-10-20, 15:24 HKT

Verified scientific deploy435511e4, protocols55370024/187719fc. Both budgets
complete all164 tasks, seed42, thinking on/off. All22 full audit/clean comparisons
per budget pass, including private outputs, native intervals,N,C,T and bookends.
Independent primary-prefix replication passes. Independent official rescores
agree on5904 main/432 qualification records per panel, no mismatches/timeouts.
Shared dense controls are the same source-matched runs, not extra trials.

Combined source-bound publication and paper tables/methods:
`results/humaneval_corrected_k256_k128_20261020/attempt001/`.
Independent readback/source verification:
`results/humaneval_corrected_validation_20261020/attempt001/receipt.json`:
11808 logical public records (including duplicated shared references),5904
logical audit/clean item pairs,36 cells including technical bookends; metric/
score mismatches0, measured captures0. Source/schedule hashes pass.32 NVML
snapshots, maximum interval901s, maximum observed compute workers1. Service
exits0/inactive and H100 is idle. No further worker or monitoring job remains.

K128 V2 versus V31 correct on/off158/160 vs157/156; calls53.323/10.439 vs
57.415/11.488; request1.22407/0.25270s vs1.29796/0.27420s. Mean speedups1.060x/
1.085x have question-bootstrap intervals including1. K256 V2 improves counts
162/158 vs159/157 but raises N and W slightly. Full swaps/residual do not achieve
the joint accuracy/latency objective. No seed-robust superiority is established.

K128 non-thinking V2 retained the predeclared closest threshold: first-canvas
sparsity+0.53116pp exceeds0.25pp target (absolute kept ratio0.93680). Disclose
this unmatched arm; first-canvas calibration never certifies whole-work equality.
Whole GLOBAL kept ratios for V2/V31 are1.478/1.143 atK256 on/off and1.075/0.890
atK128. K128 thinking-on V2 has3 output caps versus V31's1; preserve tails.

Evaluation ledger charge23967.119s/36000s,
including1800s conservative interruption charge; completed-leaf measured
reservations22167.119s. Original interruption,
completed calibration, controls, old protocols and older pauses are preserved.
Result ledger/decisions updated. Other uncommitted research/AGENTS edits remain
owned separately and must not be absorbed into the results commit.

## Corrected HumanEval K256 complete; K128 running — 2026-10-20, 12:35 HKT

K256 protocol55370024/deploy435511e4 completes all164/seed42 in both modes.
All22 full audit/clean comparisons pass, including private completions and
native intervals,N,C,T; independent primary-prefix replication passes. Official
independent rescoring5904 main/432 qualification records has zero mismatches or
timeouts. Root final_complete and owner verification/rescoring certificates exist.
Sanitized publication: K256 attempt001/publication/attempt001. Ledger updated.

K256 correct on/off: V31 159/157,V2 162/158,V3a159/157,swaps155/156,residual158/156,
native FULL161/156,PIECEWISE161/156,all-kept164/156. V2 raises N and W slightly;
full swaps/residual fail the joint objective. Whole-trajectory work is not
matched by first-canvas calibration. Technical V31 bookend W ratios are within
0.08%; full data/paired intervals/overhead are in the publication.

The durable service and queue protocol92802550 continue. K128 command01 starts
at12:31:55 HKT, fresh GRID calibration; shared dense reference links are installed.
Inspect service/state before action, keep15-minute agent checks, and do not start
a duplicate. Frozen K128 protocol187719fc retains the exact source/runtime,
budget128, native settings and source-matched references. Final user report is
pending both budgets; do not end at this K256 checkpoint. Earlier pauses remain.

## Training-free value/dynamics follow-up — 2026-10-20, 14:36 HKT

Research-only review at verified HEAD `9c0a90bf`, incorporating the attached
stopping-criterion analysis and additional primary literature:
`results/denoising_value_dynamics_research_20261020/`. No implementation,
experiment, GPU work, queue inspection/action, or automation was performed.
The operational entry above remains separately owned; this review does not
assert fresh queue liveness. Historical results and paused campaigns are intact.

The narrowed scope fixes the model and native sampler, and excludes fitting a
selector. The strongest proposed mechanism is to preserve needed evidence while
reducing harmful response to evolving queries and current-canvas K/V. Same
mass/current output can hide different key-value covariance and future response.
Correct-token retention, useful correction, prefix-renormalization effects and
the actual entropy/stability predicates must be assessed together. Covariance,
query-driven reuse and confidence control already have close prior art.

Proposed analytical candidates are response-aware same-K support with bias/mass
guards, and a within-canvas query-change bound for support lifetime. Exact
decision-direction gradients are diagnostic oracles, not free production scores.
Neither candidate is validated. The corrected complete HumanEval K256 result
strengthens the negative evidence for unconditional existing value objectives;
historical one-canvas RULER remains a limited positive lead for long context.

Any later study should first establish native same-state effects and sham
reproducibility, compare matched-budget/mass supports and lifetimes, and score
ordinary visited predictions. Forced continuation, hybrid sampler pathways and
changed RNG generation are outside the primary protocol. No new study is
implemented, frozen or launched by this research recommendation.

## Denoising-trajectory literature and evidence review — 2026-10-20 UTC

Reviewed repository HEAD `0b86cdd4`; research note and source receipt:
`results/denoising_trajectory_research_20261020/`. This request was investigation
and design only. No implementation, GPU experiment, or campaign resumption ran.
The independent HumanEval queue was not inspected or changed; its most recent
recorded operational status remains below and is not a fresh liveness assertion.

DiffusionGemma's uniform re-noising, entropy-bounded acceptance, soft
self-conditioning and stable/confident stopping make attention support capable
of changing native stopping time without changing sampler rules. Correctness
does not follow from entropy reduction. The literature already covers sparse
support reuse/refresh, confidence-based trajectory acceleration, and denoiser
distillation; the report's SD·RL is a direct precedent for fewer native calls.

Existing RULER128K one-canvas results are a suggestive positive lead. LongBench
total-call savings often include shorter output and consumer effects; original
fixed-canvas evidence primarily reduced sparse step inflation. Value-method
clean64 results were negative, and the refresh factorial is provisional under
its numerical limits. The review does not promote historical results to the
corrected observing source or claim completion of a corrected full164 panel.

Recommended discussion: quality-constrained prediction of support value and
lifetime, with fixed-K mask alternatives and an explicit observation-cost test;
alternatively, on-policy denoiser adaptation with the native sampler unchanged.
First establish predictable, corrected-source trajectory headroom before any
new implementation. Proposed diagnostics are not launched or frozen protocols.
Historical results, paused campaigns and STATE.json remain unchanged.

## Corrected HumanEval resumed with service ownership — 2026-10-20, 08:40 HKT

Current controller source `f6047e96`. User explicitly authorized termination of
borrowed GPU workloads with their owner's agreement and requested K256/K128
resumption plus agent monitoring every15minutes. The ten identified GPU/MPS
workers and supervisors all exited after SIGTERM; verified H100 idle afterward.
No unrelated parent agent/proxy was killed. GPU reclaim and reservation evidence:
`results/humaneval_resume_20261020/attempt001/`.

The prior calibration_grid attempt001 remains intact, marked interrupted. Its
open1800s reservation is now closed at the full reserved duration, explicitly a
conservative upper bound rather than measured GPU time. Evaluation usage before
resume2015.138868s/36000s, including215.138868s completed calibration. No allocation
or frozen scientific source/protocol was changed. Completed calibration hashes
were verified; resumed coordinator skips it and creates a fresh leaf attempt.

Active queue: `results/humaneval_no_overlap_queue_20261020/attempt001/`, protocol
`92802550`; service `dllm-humaneval-corrected-20261020-attempt001.service`.
The lingering user service owns both coordinators and all workers with
KillMode=control-group; it does not attach to an interactive coordinator.
A CPU-only service survived its launcher and completed successfully. Seven queue
CPU tests pass. Process and GPU snapshots now run every900s, with saved request
counts. K256 continues first, then independent verification/rescoring gates K128.
Inspect actual service/state/logs before action; do not start a duplicate.
Both original scientific protocols55370024/187719fc and deploy435511e4 remain.
No corrected full164 result is claimed until full gates/scoring complete. Agent
must monitor and report final accuracy, trajectories, clean latency and physical
sparsity once complete; older paused campaigns remain preserved.

## Corrected HumanEval continuation stopped; neither panel complete — 2026-10-20, 08:31 HKT

Verified HEAD `caeee16b`; live status check:
`results/humaneval_progress_20261020/attempt001/` (status check only, no result panel).
K256 completed calibration_previous (52 requests,48 measured,215.138868s), then
coordinator/worker exited during calibration_grid CUDA graph warmup, with zero
saved request rows for that job. Exact exit status/cause was not recorded.
Queue attempt001 stopped at06:02:40 HKT for missing K256 final_complete.json.
Its old state.json and the panel's active_attempt are stale; neither process
is alive. K128 has not started. There are no primary questions or completed
full audit/clean method qualifications for either budget; no corrected accuracy,
clean latency or effective-sparsity table exists. Earlier72-case bounded native
qualification still passes and is not full164 audit/clean proof.

The H100 is occupied by another workload; this check launched/interrupted no
GPU job. An evaluation reservation for the interrupted calibration_grid remains
open and must be reconciled conservatively with explicit interruption evidence
before continuation. Preserve old attempts. Fix durable coordinator ownership
before relaunching; attaching a detached monitor to an interactive coordinator
did not keep that coordinator alive. No other paused campaign is authorized by
this progress check. Previous running/automatic-continuation statements below
are historical and superseded by this verified status.

## HumanEval native correction qualified; corrected K256/K128 panels frozen — 2026-10-19 UTC

Verified deploy HEAD `435511e4`. Native diagnostic attempt015, source `d62691b2`,
protocol `5163cde0`, is complete: two independent 152-request engines, 872.172s
and 872.200s. All 72 complete sampler/cache traces match across processes;
observed/pure native outputs, denoising counts, canvases, lengths and emission
intervals match, with zero changed warmups. Strict certificate:
`results/humaneval_mixed_repro_20261019/attempt015/qualification/attempt001/`.
Scope remains six examined questions, seeds42/43, thinking on, K256. The native
certificate alone does not establish full164 audit/clean equivalence or latency.

Sequential continuation is running under
`results/humaneval_no_overlap_queue_20261019/attempt001/`, controller source
`8576cb1f`, queue protocol `6390c044`. It attaches to the existing K256
coordinator, requires qualified completion and independent owner certificates,
then runs K128 without another manual launch. Source-bound controller/protocol,
30-minute GPU/progress snapshots, stage logs and immutable failure markers are
in that directory. Do not launch a duplicate coordinator. Four focused CPU
queue checks pass0.07s. A failed scientific gate stops continuation; preserve
and investigate it rather than bypassing the gate.

Both corrected studies are frozen from identical executable source fingerprints:
`results/humaneval_value_observe_no_overlap_k256_20261019/attempt001/`
(protocol `55370024`) and `humaneval_value_observe_no_overlap_k128_20261019/attempt001/`
(protocol `187719fc`). K256 is running work-only calibration; inspect its state,
worker and budget before launching anything. Run K256 to completion, independently
verify/rescore, then run K128. Only source-matched dense FULL/PIECEWISE/all-kept
references are shared with K128; all selector arms run freshly at each budget.
One 164-question primary shard per family preserves the qualification prefix.
Audit/clean qualification and primary-prefix replication gates remain strict.
Matrix orchestration preflight002 passes 20 CPU checks (8 GPU checks deselected,
not rerun); policy and receipt preflights separately pass 4 and 2 CPU checks.

Allocation003 explicitly revises the self-imposed estimate, preserving every
prior charge and original protocol. Closed pre-evaluation usage is 29829.941s;
retired diagnosis/K256/K128 caps are 10478/19353/0s. The already-requested two
corrected panels share a bounded 36000s evaluation allowance on the existing
H100, combined ceiling 65831s including prior usage. See
`docs/HUMANEVAL_EVALUATION_ALLOCATION_20261019.md` and the immutable hash-linked
addendum. Do not resume retired or older paused campaigns. Report actual clean
latency including the observing correction; do not infer speedup from N or tiles.
Original unqualified HumanEval rankings remain historical, with no new accuracy
or method-superiority claim until the full gates and official scoring complete.

## HumanEval observing-FA4 failure isolated; native correction qualifying — 2026-10-19 UTC

Verified HEADd62691b2. Complete operator screen sourcec7e7c67e, protocol906d41b7,
replays8192 calls across two independent processes with reversed factor order.
On the captured K3532 input, automatic16-split mass-observing FA4 overlap=True
changes4/510 nontrivial comparisons; single-split observing changes4/510. All
2048 observing overlap=False calls are stable (2040 comparisons); all4096 plain
calls are stable. All4096 observing mass auxiliary outputs match captured native
bytes. Q/K/V preserved, no CUDA captures, zero model/sampler calls. First auto
change2322 BF16 elements in one head/query64 tile, maximum0.0625. The exact
instruction/register/shared-memory hazard is not proved. Do not claim all native
discrepancies repaired before qualification.

Report/publication under humaneval_fa4_overlap_screen_20261019/attempt001/.
Minimal new policy forces intra_wg_overlap=False only for mass-observing calls,
bound after the native mask fix; plain FA4 arguments, selectors, thresholds,
budgets and sampler remain. Four CPU checks pass4.606s. Shared-dispatch receipts
are preserved at the class-method capture point. No installed package edits.

Current native attempt015 source d62691b2 freezes two152-request engines,1000s
each:80 observed-prefix rows (8 warmups),72 pure repeats. All six methods/control
bookends, six diagnostic questions,seeds42/43,thinking on,K256. Both full matrices
remain held. Inspect process/receipts before action. Use the residual comparer
then observe_native_qualify to seal only the bounded native qualification.

Attempt014 stopped after one warmup160.381s because the harness read adapter
fields at top level instead of receipts.adapter. Actual row confirms110 corrected
observation calls. Preserve failed run; it is not a numerical counterexample.
Two source-bound receipt regression tests pass0.382s, covering real nesting and
missing/invalid counters; normal repository tests also pass. Replay launcher001
likewise never started a worker and has conservative55.141s charge; corrected
replay002 completes21.870s and first finds a single-split positive.

Closed phase charges before015: diagnosis10477.365s,k25617608.205s,k1280.
Remaining k2562191.795s under allocation002,43200s total unchanged. No older
campaign resumed. Native qualification alone does not establish audit/clean
equivalence for the corrected full164 campaign or qualify latency. After passing,
freeze the corrected K256/K128 evaluation with matched controls, work-only V2
calibration and official scoring; retain all older unqualified rankings.

## HumanEval layer29 localization and targeted operand capture — 2026-10-19 UTC

Current native attempt013, source666f54a2, has four targeted layer29 probes:
q129/42 swaps and residual in original full-observer and later layer-only
contexts, followed by pure repeats. Engine1 completes84 requests610.873s;
engine2 is running (inspect current receipts). Engine1 full/layer native metrics
match. The pure swaps repeat changes N156/187,C13/16,T3307/3981 and output;
residual pure repeat matches. Both previously evidenced calls100/154 are dense
observing FA4 anchors (automatic num_splits=0), and their complete captured
full/layer tensors match in engine1. This localizes the earlier observed changes
to an observation consumer, not a demonstrated swap/correction failure.

First analysis is diagnostic-only under013/analysis/attempt001. Physical page
table/padding differences must be separated from logical used KV; the final
analyzer refinement does this and requires its updated CPU preflight. Operand
restoration passed four CPU tests with alias/stride/alignment checks. Prepared
next plan: HUMANEVAL_OBSERVE_OPERAND_REPLAY_PLAN_20261019.md, at most240s after
both engines close. Replay complete captured contiguous operands16 times across
automatic/single-split observing/plain kernels and freed-scratch poison factors.
These are diagnostic factors, not promoted repairs. Do not release full matrices.

Preparation011 failed before GPU by including warmup duplicates. Frozen012 was
superseded before GPU to capture both original and layer-only target operands.
Both are preserved with explicit zero-GPU markers; never launch them.

Verified HEAD3f0c2745 and frozen native source822b771c. Attempt010 expired at
132/158 rows after1503.675s. Partial analysis verifies52 completed full/light
contrasts, with two raw-logit changes: full_swap8 q129/42 at100 and residual
q129/42 at154. First differing recorded boundary is the BF16[256,16,512]
attention output before wrapper30, identifying layer29; earlier recorded
boundaries match. Swaps retains N156/C13/T3307 and final output. Residual changes
N153/159,T3168/3182 and output. This is not equal-input operator proof.

Next source-bound plan: HUMANEVAL_LAST_GLOBAL_CAPTURE_PLAN_20261019.md. Two
84-request engines,750s each: original80-request observed prefix, two independent
layer29-only probe requests, two pure repeats. Capture actual paged FA4 inputs,
partial outputs/LSE, alias2 merge, moments, cache and correction. Private raw
operands at evidenced calls permit replay. Require four exact-source CPU tests
and reuse only the already tested checksum/batched-drain utilities. No native
operator is repeated/replaced and no full matrix is released by this stage.

Closed charges now: diagnosis10477.365s,k25616042.956s,k1280. No open GPU
reservation. Remaining k2563757.044s under allocation002; total ceiling43200s
unchanged. Both corrected full matrices and historical campaigns stay held.

## HumanEval optimized graph localization attempt010 — 2026-10-19 UTC

Verified native source822b771c. Current attempt010 freezes two158-request engines,
1500s each, with the same80 full/72 light/6 pure schedule. Runtime-length integer
checksums and one batched request-finished CPU drain replace009's expensive
observation implementation. Source-bound combined preflight attempt003 passes
all12 CPU/H100 checks13.898s, no skips; one dynamic words/one fold variant on the
tested sizes. Exact files match the native snapshot. This is an observation
optimization, not a repaired model or a method speed result. Inspect current
process/receipt state before launching anything else.

Attempt009 expires1403.290s at113/158 public rows. Its33 completed seed42
full/light contrasts all match raw logits and native output/N/C/T/intervals.
Pure bookends, seed43 light cases, second engine and exit compiler inventory
are missing. Partial analysis lives under attempt009/analysis/attempt001 and
explicitly refuses qualification/full accuracy. Preserve the partial attempt.

The original phase split was self-imposed. Hashed allocation_addendum002.json
reassigns3600s from unused K128 to remaining execution diagnosis/K256 work,
retaining total43200s: diagnosis10800,k25619800,k12812600. Prior allocations and
all charges remain. Frozen older limits stay bounded by their original caps.
Closed charges before010: diagnosis10477.365s,k25614539.281s,k1280. No total
budget expansion, scientific gate relaxation, K128 cancellation or old-campaign
resume. K128 and both full matrices remain held pending genuine qualification.

## HumanEval lightweight graph localization attempt009 — 2026-10-19 UTC

Verified sourcebc2ff03d. Attempt008 failed165.015s on a scalar BF16 diagnostic
argument; retain it. No complete request/accuracy evidence came from that worker.
Only diagnostic views are fixed: flatten scalars and zero-pad copied bytes to a
word extent for the unchanged tested integer fingerprint kernel. Six CPU tests
pass10.939s, source-bound under humaneval_graph_preflight_20261019/attempt004.
New native attempt009 freezes the same158-request full/light/pure schedule and
two1400s ceilings; inspect live receipts/process/budget before taking any action.
Both full accuracy matrices stay gated and K128 has done no GPU work.

Prepared only (not deployed or H100-tested):90fb720c adds separate runtime-length
integer-checksum kernels and four independent NumPy/static-kernel oracle tests.
The existing checksum specializes N at compile time, so broad graph tracing can
JIT many tensor sizes. Do not substitute this new kernel before its own bounded
GPU preflight and a new frozen attempt. Attempt009 still uses its tested static
checksum unchanged; its source/protocol are immutable.

Observer interpretation is corrected in
docs/HUMANEVAL_OBSERVER_SEMANTICS_20261019.md. Full sampler snapshots are cloned
on GPU each step and copied/hashed on CPU at request completion. Residual cache
tracing additionally uses CPU copies during residual forwards. The light observer
avoids the full snapshots and RNG-state reads; it still changes GPU work and
allocation/lifetime. Do not claim a proved synchronization or allocator cause.

## HumanEval guarded runtime rejected; asynchronous localization next — 2026-10-19 UTC

Verified source7208c88c; native attempt007 source0ae97265. Both engines complete
997.189/897.178s with guard=True, fill=False,32MiB cuBLAS and deterministic42/42
recorded kernels. All72 fully observed independent trajectories match, but
unobserved repeats fail1/72 and3/72. First engine: V2 q129 seed43 N158/159,
T3583/3574. Second: V31-before q129/43 and q116/43, residual q116/43. This guard
is not a qualified repair. Its compatibility adapter works but does not solve
the native evaluation discrepancy. Complete analysis remains explicitly unresolved.

Next source-bound plan: docs/HUMANEVAL_GRAPH_BOUNDARY_PLAN_20261019.md. Two
158-request engines:80 full sampler-observed requests,72 asynchronous graph/logit
fingerprint-only repeats,6 pure native bookends. Preserve native graph dispatch
and return objects, no bypass/extra model forward. Compare full/light/pure
observation and independent engines, then require real tensor capture/replay for
any operator claim. The lighter mode performs no per-step CPU tensor copies or
RNG-state digests. Original explicit compiler policy10341ab2 applies; rejected
global guard/workspace/adapter factors are not promoted. Five CPU binding tests
pass in10.893s under results/humaneval_graph_preflight_20261019/attempt003.

Closed charges before the next diagnostic: diagnosis10477.365s,k25612947.123s,
k1280; no open reservation. At most two1400s reservations remain within existing
phasek256/total caps. K128 and full accuracy remain held; historical pauses stay.
The adapter's original per-function source field followed functools.wraps to the
original fallback; authoritative frozen full-file SHA bindings remain intact.
Current source fixes that metadata only, checked on CPU, without rewriting the
old run or claiming another GPU qualification. No reliable method ranking yet.

## HumanEval guarded-runtime compatibility stage — 2026-10-19 UTC

Verified source8018d92f/22ae91c6. Mixed-method reproducibility remains unresolved.
Fixed-BLAS attempt005 completed872.066/867.061s with the effective32MiB cuBLAS
workspace, yet V2 question145,seed42 changes first raw logits at call529 and
N586/591. Preserve this negative. The initial argmax-only difference on a later
control has identical logits/trajectory and is overwritten before denoising use;
it is a separate inactive-state observation, not another causal model failure.

Guarded operator preflight attempt003 passes all4 checks under Torch guard=True,
fill=False. Native guard attempt006 fails during warmup after95.009s, before
question records: the pinned Inductor deterministic index_put fallback omits
the normal lowering's BF16-to-FP32 destination conversion for native
self-conditioning assignment. Generated code and pinned lowering source agree.
This compatibility defect does not explain the earlier intermittent drift.

Next: bounded180s operator regression under
results/humaneval_index_put_fallback_20261019/attempt001. Require the unpatched
compiled assignment to fail and a narrow process-local compiler adapter to match
explicit cast/copy. No installed package edits or native sampler Python changes.
Only after passing may a fresh-cache guarded native pair be frozen. Both full
matrices remain gated, K128 has launched no GPU work, historical pauses persist,
and the shared43200s/phase caps are unchanged. Read the live budget ledger.

## HumanEval mixed-method reproducibility remains unresolved — 2026-10-20 (Hong Kong)

Verified diagnostic sourceb13808d4; native selector source20e6c0be and model/helper
compiler policy10341ab2 remain. Current run:
results/humaneval_mixed_repro_20261019/attempt005, fixed BLAS workspace as one
diagnostic factor, two1000s full-cohort engines. Inspect its receipts before any
conclusion; require actual33554432-byte cuBLAS configuration, not only an env var.
No candidate numerical fix or selector improvement has been promoted here.

Corrected K256 attempt001 is held with QUALIFICATION_FAILED.json; K128 followup
is explicitly held and has done no GPU work. No corrected full164 accuracy or
clean-performance matrix is available. Older LongBench pauses remain intact.
Do not resume any of these merely because a diagnostic pair agrees.

Completed diagnostics: attempt002 captures first raw-logit differences upstream
of sampler updates on V3a116/42 and V31-control-after116/43; initial/default RNG
and prior sampler/logit records agree. Its observation checks fail on some
cases. Attention attempt003 has full30-layer coverage and matching targeted
traces, but the fault does not recur. Crossover attempt004 changes first versus
final unobserved V3a: N274/C20/T5089 to N272/C19/T4787; all four observed cases
match the final unobserved case. This does not establish tracing as the cause.

Operator screen results/humaneval_selector_definedness_20261019/attempt002
passes4 checks in22.915s, including native observer NaN-prefill/reference parity
and H16/HK2/D512 scratch poisoning, canaries and growth/reuse. Its failed
attempt001 started no worker;36.299s is conservatively charged as a wall upper
bound, explicitly not measured active GPU work. Closed phase charges before
attempt005: diagnosis10477.365s, k2569192.128s, k1280. Caps10800/16200/16200 and
total43200s remain. Read the mutable ledger for current reservations.

Next: compare every attempt005 state/repeat and effective BLAS setting. Matching
outputs alone does not identify a causal operator. Preserve all negative and
inconclusive evidence; require a qualified final numerical/runtime protocol
before full accuracy, fresh work-only K128 calibration, official rescores and
paper claims. Legacy STATE.json does not own this diagnostic controller.

## HumanEval baseline reproducibility qualified — 2026-10-19 (Hong Kong)

Native selector/model source20e6c0be; qualified numerical-policy source10341ab2,
frozen private/source_addenda/attempt027/worker.py. Canonical investigation:
results/humaneval_reproducibility_20261019/attempt001. Its authoritative marker
is qualification/attempt001/baseline_runtime_qualified.json. Original K256 and
older paused LongBench campaigns remain unchanged. No full corrected panel yet.

The supported correction explicitly binds deterministic Inductor options to the
model and the three unchanged native helper Python callables; disable unsupported
combo benchmarking. Horizontal combo fusion is disabled in this qualified policy;
native FULL/PIECEWISE graphs and FA4 consumers remain. Report its cost honestly,
with matched controls, rather than claiming the original optimizing defaults.
Actual53/53 recorded kernels are deterministic. An environment flag alone was
ineffective; model-only configuration still left sampler kernels nondeterministic.
Both failed policy stages are retained. No sampler formula/stopping change.

Evidence: same-input R0_BLOCK512/1024 replay reproduces the recorded normalization
rounding differences. After correction, two unobserved independent clean engines
match all12 output/N/C/T pairs (six questions twice). Eleven further engines
qualify dense/V31, thinking on/off, independent same-mode and audit/clean: all
recorded pre/post sampler states, valid stability history, emissions and CPU/CUDA
RNG fingerprints agree; all native bookends match and measured captures are zero.
This is a complete baseline diagnostic, not a164-question accuracy result.
Verified sanitized diagnostic export:
results/humaneval_reproducibility_20261019/attempt001/publication/attempt001/.
Its exporter rechecks native completion/file bindings and publishes numeric/hash
evidence only; no prompts, completions, activation arrays or RNG bytes.

Diagnosis closes at10477.365/10800s. Shared total ceiling43200s remains unchanged;
K256 and K128 each have16200s. The H100 preflight completed122 checks with zero
failures/errors/skips, charging31.295s to phasek256, under
results/humaneval_cfgdet_preflight_20261019/attempt001. Relevant original96 tests,
full-V512 K2/long-prefix cases and numerical/trajectory safeguards are included.
Two additional CPU reporting-gate tests pass. Read gpu_budget.json for actual
open/closed charges; only one GPU worker.

Corrected-panel plan93639f9d: docs/HUMANEVAL_CFGDET_K256_K128_PLAN_20261019.md.
New harness: v31_humaneval_cfgdet_worker.py, cfgdet_base_worker.py and cfgdet_study.py.
Native/base derives from frozen20e with CPU-only output-metadata interval counts;
no new device operation/synchronization. K128/K256 selector budgets are explicit;
qualification reference oracles are bounded to first two anchors per request.
Work-only threshold calibration freezes final tau before the eight-method panel.
Two82-question primary shards begin with the same seed42 six-question prefix as
qualification, giving independent same-order engine replication without extra cold
launches; the seed43 six-question check follows only in qualification. Main
supervisor fails early if that prefix differs. Preserve source/method identities.

Corrected K256 execution10a222c6, protocol0faecb13, is now held after a method
qualification failure under results/humaneval_value_cfgdet_k256_20261019/attempt001.
Canonical scorer gate passes328/328. Thinking-on work-only tau0.094485192673943
matches all164 first-canvas work within the declared tolerances. Every thinking-on
method except direction-guarded residual matches audit/clean output/N/C/T/intervals
on all12 qualification cases. Residual question129,seed43 differs: N167/171 and
T3295/3302, final interval6/10. Other11 cases agree. Full matrices remain gated.
No method-accuracy interpretation is released.

The active thinking-off full-work job finished naturally; all332 requests are
preserved and its reservation closed before stopping the controller. The K128
followup queue is held explicitly because qualification failed, not by a new
user-requested pause. No K128 GPU work has launched. Next bounded diagnostic:
docs/HUMANEVAL_RESIDUAL_REPRO_PLAN_20261019.md, two750s reservations charged to
existing phasek256. Preserve the pass-specific request prefix and qualified
numerical policy; observe only duplicate residual requests, with native
bookends. Compare production caches, held corrections and sampler trajectories
before proposing another correction. Baseline qualification remains complete.
Those two diagnostic engines completed at370.783/360.297s; their residual
bookends, all184 sampler calls and production-cache fingerprints agree across
passes. Both match the earlier clean result. Independent unobserved prefix
comparisons also change a measured V31 and V3a case, plus a full-swap warmup;
the remaining issue is not established as residual-specific. Evidence:
results/humaneval_residual_repro_20261019/attempt001/analysis/attempt001/summary.json.
Next bounded stage: docs/HUMANEVAL_MIXED_REPRO_PLAN_20261019.md, two identical
clean engines, repeated six-arm groups, qualified full sampler trace augmented
with all-logit integer fingerprints. Three H100 fingerprint/oracle tests pass.
The matrices stay held; actual deterministic Inductor metadata alone is not a
universal reproducibility guarantee. No new correction has been promoted.
The next mixed-prefix pair (f43143f4) also completes:400.400/400.395s. All
per-arm bookends and926 observed sampler calls, including all-logit fingerprints,
agree; the original measured prefix is identical in both processes. Only a
full-swap warmup differs from the original clean engine. CPU cache comparison
finds no changed common native artifacts; do not spend a cache-factor GPU pair.
Latest completed evidence: results/humaneval_mixed_repro_20261019/attempt001/analysis/attempt001/.
Next stage: docs/HUMANEVAL_FULL_TRACE_PLAN_20261019.md. Trace every original
qualification case in two identical clean engines and append unobserved repeats,
covering the previously unobserved V3a question116. Two1000s reservations stay
within phasek256; closed charge5851.700s before this stage. This observation check
is two-way, not a three-way bookend. All full evaluation remains held.
Attempt002 completes877.086/867.093s and captures two unequal observed process
trajectories out of72: V3a116/seed42 first raw logits differ at sampler call229,
V31 control-after116/seed43 at call128 (zero-based). Earlier sampler fields and
logit fingerprints, plus initial/default RNG state, match. Both jobs also fail
some two-way observed/unobserved comparisons. No native causal operator or
repair is established by those instrumented traces. New targeted plan:
docs/HUMANEVAL_ATTENTION_TRACE_PLAN_20261019.md, attempt003, two750s jobs; track
all attention layers, actual GLOBAL cache/maps and progress state on those two
cases. Raw capture is initially disabled. Closed phasek256 charge7595.879s.
Attempt003 completes525.730/500.678s. Both two-way observation checks pass and
all targeted sampler/logit/attention traces match. Layer coverage is30/30,
8760/15300 events on the two cases. The fault did not recur; no causal operator
is localized. Next: docs/HUMANEVAL_TRACE_CROSSOVER_PLAN_20261019.md, attempt004,
one900s engine with identical six-arm groups and controlled V3a observation
modes. Post-only mode adds no fingerprint before/inside a native forward.
Closed phasek256 charge8622.288s; both full matrices stay held.

Next: freeze work-only thresholds, qualify every method, run the authorized
matrices and independent official rescores, then publish complete qualified
results. Full corrected method performance is unmeasured.
New numerical-policy/CPU-telemetry costs and all consumer differences stay visible.
No selector improvement or clean speedup is established. Legacy STATE.json unused.

## V31 budget failure map complete — 2026-10-19 (Hong Kong)

Verified native source5dcade2c; analysis source7cff0c2f. Protocol SHA256
0ca7a002319049af7f0a7b379647ddca576af676909aa702ea78c0d9c31cb7e4.
Authoritative result: results/v31_failure_map_20261019/attempt003/summary.md
and verified_complete.json; sanitized export publication/attempt002.

All six qualification families and320 screen requests completed. Independent
verification checked376 records and340/340 measured official rescores. No
same-type case passes both screening seeds at K8192/4096/2048, so confirmation
and same-budget repair were gated out. No selector or training experiment ran.
This is a completed negative diagnostic under the frozen criterion, not a
noninferiority or universal-preservation result.

Pooled V31 accuracy/N/C: K8192 62.50%/20.79, K4096 60.94%/20.25,
K2048 56.25%/21.83. FULL50.00%/23.09, PIECEWISE56.25%/22.84,
all-kept59.38%/19.36. All-kept meanN203.31 already differs sharply from
FULL332.66; V31K8192 meanN201.41. Consumer path and output length confound a
claim that sparsity itself improves denoising calls.

K2048 versus all-kept is an exploratory pressure signal: accuracy−3.125pp
(CI−21.875,+12.5), N/C+12.74% (ratioCI0.9858,1.2905), N+17.10%
(ratioCI0.8047,1.7313). Question462 at K4096 fails convergence on seed1 and
accuracy on seed42; the frozen same-type gate excludes this mixed case.
Five of96 V31 bookends change output/N; one changes score. K2048 question53,
seed42 changesN1081→2140 and reaches the output cap in one bookend.

Every screen engine has one measured fused-MoE JIT warning, so raw W/S are
retained but no warm speedup is claimed. No recorded CUDA captures. Qualification
checks59,360 fixed-budget units with zero K/tail violations or LOCAL skips.
Four dense qualification records lack a finite-output metric; this is explicitly
unmeasured. Physical work is denoising-only and remains separate from clean
trajectories. Plots retain both FULL/all-kept references and within-seed failures.

Reservation5355.761s=89.263/240min, including cold startup,650.094s recovery and
1.001s zero-record path failure. All charges closed; H100 idleness verified.
Done: plan, complete screen, independent scoring/coverage/accounting, figures,
sanitized publication and research interpretation. Running/queued: none.
Next: independently confirm the K2048 aggregate signal and exploratory mixed
case with a predeclared endpoint and additional seeds/questions before a new
selector. Any new method must retain optimized K4096 and fixed16 controls.
Older full503/refresh studies remain paused. Legacy STATE.json is unchanged.

## V31 failure map running — 2026-10-19 (Hong Kong)

Verified native execution source5dcade2c; source remains frozen across all
continuations. All six qualification families passed: K8192/4096/2048, corrected
FULL dense, PIECEWISE dense, all-kept FA4. Native qualification checked59,360
selected head/query-block units with zero fixed-K/tail errors, LOCAL skips, or
recorded CUDA captures. Qualification is instrumentation-only, not clean quality.
K4096/K2048 each had one of two qualification bookends change output/calls with
unchanged official score; K8192 bookends matched. Clean repeatability is pending.

Active attempt: results/v31_failure_map_20261019/attempt003. The original900s
qualification allocation stopped after774.110s; the committed recovery addendum
used650.094s of its900s reserve to finish dense qualification in attempt002.
A relative-path screening launch then failed before model import with zero
records and1.001s charged. Commit77956613 documents the absolute-path correction;
attempt003 references all verified completed qualifications and retains both
parents. No native source, protocol, question, seed, gate or total-budget change.

Screen interim: FULL32 and K8192's96 measured requests are complete. V31
bookends each score20/32 versus FULL16/32; mean N200.72/202.09 versus332.66,
pooled N/C20.79 versus23.09. One of32 V31 pairs changes output/N/C but no score.
The paired accuracy difference is+12.5pp, question-cluster95%CI[-3.125,28.125].
These are incomplete-screen descriptive results, not a claim or promotion.
A fused-MoE JIT warning occurs after warmup in K8192 (before record index393,
seed1, control_before finishes); request timings are not fully warm-qualified.
The independent verifier will retain this warning; do not claim clean speedup.

Running: remaining screen families, then gated independent confirmation/repair.
Hard cap remains14,400s, with screen5400/confirmation3600/repair3600 allocations.
Source/spec/protocol and shared gpu_budget.json live under the campaign root.
CPU verification source40b9f612 checks official scoring, coverage, physical work,
post-warmup JIT warnings and whether original failures remain visible in audit.
No result promotion until completion markers and independent checks pass.
Older full503/refresh studies remain paused. No production selector change.

Sanitized publication snapshot: results/v31_failure_map_20261019/publication/attempt001.
Its six completed qualification engines cover20 measured requests and59,360
fixed-budget units including warmups; original markers and artifact hashes were
checked before export. It explicitly preserves the incomplete-campaign and
repeatability limitations. CPU regression checks:25 passed,4 CUDA-only skipped.
The user authorized committing and pushing this update and completed results;
active screen records and private artifacts remain local.

## V31 budget failure map authorized — 2026-10-19 (Hong Kong)

Starting checkpoint f4d3f349. The new three-stage contract is documented in
`docs/V31_FAILURE_MAP_PLAN_20261019.md`: establish reproducible native failures,
confirm them independently and diagnose same-K output versus support repair,
then conditionally design a new algorithm. No new production selector yet.
Canonical attempt: results/v31_failure_map_20261019/attempt001.

Hard cap14,400 H100 reservation seconds: qualification900, screen5400,
confirmation3600, repair3600, recovery900; startup/warmups/partials count.
Screen16 metadata-selected development LongBench questions, seeds1/42,
K8192/4096/2048, V31 bookends, fixed16 atK8192, and FULL-fix/PIECEWISE/all-kept.
Replicate selected cases with seeds43/44 in two engine processes before repair.
Only qualified common-prefix/sham-parity cases can support a repair mechanism.
Native sampler and output budgets remain unchanged; audit and clean stay separate.

Done: plan, new isolated wrappers, CPU gates and mask checks. Next: freeze,
GPU qualification, screen and gated confirmation/repair; report all reversals.
Older full503 and refresh studies remain paused. No push requested.

## HumanEval164 K256 complete — 2026-10-19 (Hong Kong)

Verified native source20e6c0be; protocol7b81c845fdce07743d3ed5dd91c4b6b4a54640e071b594ef7f690d6f400bd4d5.
Read results/humaneval_value_k256_20261018/attempt001/analysis/attempt001/summary.md
and verified_complete.json. All164 questions, seed42, thinking on/off, separate
audit/clean passes, all requested methods and three dense controls are complete.
There are58 completed engines, no failed jobs, 5,904 selected scored records,
96 passed H100 tests, 328 canonical checks, and 5,904 independent official-test
rescoring agreements. Native configuration/output8192 and K4 prefix selection
are fixed; LOCAL stays dense. GPU reservation15,032.143 seconds; H100 released.

Clean thinking-on correct counts V31/V2/V3a/swaps/guard/dense FULL are
159/155/160/160/159/158; mean N51.79/56.54/49.77/50.23/52.79/48.10;
mean W1.170/1.324/1.150/1.837/1.317/0.954 seconds. Without thinking they are
155/154/154/154/154/157, N10.28/10.68/9.34/10.07/10.05/10.34,
W0.250/0.256/0.235/0.309/0.258/0.221 seconds. V3a is the closest clean point
candidate; its paired accuracy and latency intervals include no improvement.
Every requested sparse method is slower than dense FULL in these clean runs.

Important limit: audit and clean outputs differ substantially even in dense
controls. Audit thinking-on V31/V2/V3a/swaps/guard/dense FULL score
162/158/161/158/159/156; non-thinking156/159/158/156/157/153. Do not pool passes
or attach audit work to clean outputs as if trajectories matched. First-canvas
audit calibration selects tau0.119043883153 (thinking) and0.144224957031
(non-thinking), within0.085/0.115 percentage points of V31 GLOBAL sparsity.
This matching has not been verified on clean trajectories. The cross-pass
divergence cause remains unlocalized; technical V31 bookends have no score drift.

Done: native matrix, official scoring, source/input/coverage verification,
CPU reporting with separate populations and public sanitized per-item evidence.
Running/queued: none. Older LongBench full503 and refresh campaigns remain
paused; this HumanEval authorization did not resume them. Any future claimed
accuracy/speed gain needs replication and a qualified audit/clean relationship.

## Numerical replay and refresh attribution completed — 2026-10-18

Verified execution checkpoint 9d864986; native source 6aab8632, capture/trace
wrappers 62ae618b, bootstrap correction eaf69a67, CPU-analysis recovery 9d864986.
Read results/v31_refresh_repeatability_20261018/analysis/attempt001/summary.md.
All six snapshots and 192 replacement operator replays completed; output, z,
active FP32 partial outputs and partial LSE match captures and both processes
exactly. Layout/input/RNG/configuration checks pass. These are three unique
first-refresh states, and they do not reproduce the old failing engine history.
The old full-engine control drift remains unlocalized.

Clean and NVTX runs each reproduce all eight original measured requests exactly.
Request boundaries and all attention phase counts qualify; an independent parent-
interval analyzer reproduces all 165 grouped CPU/GPU sums. Dynamic V31 progress
refresh has only a 2.4–3.0% generous fixed-trajectory deletion screen. All dense
GLOBAL decode phases give about 8%; including nonoverlapping held/carried buffer
upkeep gives 10.04% at 41K and 9.13% at 112K, before any replacement cost. No-go
for another cheap-refresh selector targeting >=10% improvement on these requests.
Qualify a better runtime opportunity first; repeated sparse-path host execution
and feasible long-output/concurrency regimes deserve measurement before a selector.

Charged reservation 1334.421052 seconds (22.24/45 minutes), including the preserved
238.743-second partial replay. Its CPU comparison recovery uses the existing
reserve explicitly. All workers finished and GPU idle is verified. Capture index
329 is 36K, distinct from runtime index339 at 41K; the description correction is
preserved alongside the frozen protocol. No selector trial or further GPU work
is queued. Older full503 stays paused at 17/128; older refresh coverage is unchanged.

## Bounded numerical repeatability and runtime attribution — 2026-10-18

User authorized the follow-up in docs/REFRESH_REPEATABILITY_PLAN_20261018.md.
Verified starting checkpoint 8ac2e3cb. Freeze new wrappers/tests before preparing
results/v31_refresh_repeatability_20261018/attempt001. Native source remains the
original 6aab8632 snapshot; production selectors and installed packages stay
unchanged. The new 2700-second cap allocates capture 900, isolated replay 600,
attribution 900 and recovery 300, counting startup, warmups and failures.

Planned: six first-refresh snapshots (three inputs, two repeats), two isolated
layout-preserving operator processes, then the original clean schedule and an
NVTX/CUDA trace. Go requires operator repeatability and complete, clean-parity
phase attribution; a selector trial additionally needs plausible >=10% request
benefit after replacement cost at matched quality. Unknowns do not pass. Both
older campaigns remain preserved; full503 stays paused. No selector trial or
batch/model expansion belongs to this protocol. CPU diagnostics: 26 tests pass.

## Bounded refresh diagnostics finished — 2026-10-18

Verified repository checkpoint 2f5687d4; native sources 6aab8632/db755c43 and
external runner 2f5687d4 remain frozen. The consolidated report is
results/v31_refresh_diagnostic_20261018/analysis/attempt001/summary.md.
All 288 factorial measurements, 20 clean headroom measurements and the single
external trace have finished. The trace reproduces all eight measured clean
requests exactly; independent request-window attribution passes. GPU idle was
verified after completion. Charged reservation is 5423.862923 seconds (90.40 min)
within the 7200-second cap, including failures, warmups and external processing.
All reservations are closed; no further GPU work is queued.

Future support has the stronger provisional mechanism signal, particularly with
sparse current output. Dense-output necessity is not established. Two V31 A/A
bookends and one same-arm engine repeat vary in trajectory without score changes;
causal promotion remains unresolved. A fresh mask does not imply a deployable
cheap selector: all four diagnostic arms pay for dense observation. External
tracing resolves output parity and request windows, but does not identify
refresh-specific removable critical-path cost. The >=10% incremental request
benefit gate is not established. Next: qualify numerical repeatability and
phase-specific runtime headroom before investing in support-maintenance methods.

Attempt003 remains budget_limited_partial solely because the all-kept profile
was skipped unstarted under its phase cap; its factorial subpanel is complete.
No global final_complete.json is asserted. The older full503 campaign remains
paused at 17/128 engine jobs. Preserve all failed attempts and frozen reports.
The consolidated analysis marker describes report completion only.

## Refresh factorial complete; external trace running — 2026-10-18, 08:38 UTC

Execution source db755c43; all four factorial engines finished288 measured
requests/48 paired groups with all-six recorded prefixes matched and intended
factor separation. Native scope, fixedK, RNG, sampler-call and graph-capture
receipts pass. Report: attempt003/factorial_analysis/attempt001/mechanism_review.md.
The whole attempt remains budget_limited_partial because headroom engine008 was
skipped under its phase cap; no campaign final_complete.json is asserted.

LongBench technical repeats reproduce all answer scores. DF/DH/SF/SH means are
50/56.25/62.5/50% on eight exploratory questions x two seeds x two engines.
Two V31 bookends differ in output/N (maximum9 calls), and one sparse/fresh
technical repeat differs by33 calls; no score changes result from these drifts.
Current-output effects are seed/tail sensitive. Future support has the stronger
provisional signal, especially when current output is sparse, but clean causal
promotion remains unresolved under the frozen A/A rule. More calls can accompany
better answers; no N-only method or latency claim is promoted.

Qualification/headroom/factorial charged5097.580 seconds (84.96min). A single
external Nsight trace is running in session24282 under runner source2f5687d4,
using the original6aab8632 clean worker and copied cache. It has a600-second
reserve and original7200-second campaign cap. After it terminates, inspect its
parity, segmentation and receipt before final headroom interpretation. Preserve
the old full503 pause. No additional GPU experiment is queued by this checkpoint.

## Refresh factorial running; headroom attribution limited — 2026-10-18, 07:56 UTC

Verified execution source db755c43, active attempt003. The qualification and all
20 clean runtime measurements are complete. Shared and FULL profiles finished;
the all-kept profile was skipped unstarted because less than180 seconds remained
in the headroom phase. Charged reservation before factorial:2165.707 seconds.
The global campaign is consequently partial even if all factorial engines finish.

All six profiled requests differ from their matched clean trajectories. Shared
attention scopes are complete, but FULL replayed decode scopes are unobserved.
The descriptive progress-refresh spans are about1.5% of profiled request time;
these cannot establish a removable clean-latency bound. Read attempt003/
headroom_analysis/attempt001/trajectory_and_scope_review.md for provenance and
the nonadditive scope accounting. Do not promote fixed16 from its faster but
wrong 41K clean answer or pool these two inputs into a benchmark claim.

The factorial coordinator is running in session6165 (engine009 at this
checkpoint), with its unchanged3900-second phase cap. Early groups have matching
prefixes and exact dense/fresh versus both V31 controls. Wait for official
scoring, repeat coverage and tail analysis before interpreting treatment effects.
One standalone external Nsight check is being prepared under
docs/REFRESH_EXTERNAL_PROFILE_20261018.md, using at most the remaining600-second
reserve after factorial reaches a terminal state. It must run the original clean
worker without Python hooks and preserve old artifacts/caches. No older campaign
is resumed; the total7200-second reservation cap remains unchanged.

## Refresh profiling recovery running — 2026-10-18

Verified successor source db755c43. Attempt003 is frozen under
results/v31_refresh_diagnostic_20261018/attempt003, protocol SHA256
6f77c44a6a361f54ea6e124ff7bf5afb746738c3e51d2dab99b098776f4eb693.
All 67 CPU tests pass. Its five explicit references validate attempt001's
completed qualification and clean controls without changing their source labels.
Native and factorial execution source matches the original qualified snapshot.

Headroom engines006–008 are running in coordinator session46741 with an intact
phase stop before factorial. The shared ledger leaves 749.968 seconds for
headroom and 3,900 seconds for factorial; the total campaign cap is unchanged.
Analyze profiles and native trajectory parity against referenced clean results
before the factorial continuation. Failed attempts001/002 remain preserved.

## Refresh profiling recovery preparation history — 2026-10-18

Recovery source 35e2e9bc passed 65 CPU tests, but attempt002 preparation caught
a coordinator variable-shadowing bug before protocol freeze or GPU launch.
That preparation is preserved with preparation_failed.json (zero GPU charge).
The parameter is corrected and a full preparation integration test covers both
ordinary and successor preparation. The next fresh successor is attempt003,
still referencing attempt001; budgets and all scientific schedules are unchanged.

The bounded diagnostic's attempt001 is preserved as failed. Source 6aab8632
completed qualification and all 20 clean headroom measurements (engines001–005).
Engine006 failed before its first request because a profiling hook read an
uninitialized phase during model startup. It used 70.189 GPU-reservation seconds;
the campaign has charged 1,521.995 seconds in total. No factorial engine ran.

The profiler now bypasses inactive hooks, with startup regression coverage.
An immutable successor will reference the five completed engines under their
original source/protocol hashes and rerun only missing work. Read
docs/REFRESH_DIAGNOSTIC_RECOVERY_20261018.md: 300 seconds of the existing reserve
are explicitly assigned to headroom (1,800 seconds total); factorial remains
3,900 seconds and the campaign cap remains 7,200 seconds. Native worker,
sampler, selectors and factorial instrumentation are unchanged. No older
full503 campaign is resumed. Do not resume the failed attempt in place.

The clean headroom inputs show material trajectory/consumer sensitivity:
at 41K, V31/FULL/PIECEWISE are correct but fixed16/all-kept are wrong; at 112K
all are wrong. Every clean repetition is stable with zero measured graph
captures and no measured JIT. These are two selected inputs, not accuracy or
latency confirmation. Next: freeze and validate successor, collect profiles,
then run the bounded factorial under its original coverage/interpretation gates.

## Refresh diagnostic qualified; runtime headroom underway — 2026-10-18

Verified source6aab8632. User authorized the bounded study in
docs/REFRESH_DIAGNOSTIC_PLAN_20261018.md, under
results/v31_refresh_diagnostic_20261018/attempt001. The7200s campaign GPU cap
includes startup, warmups and failures. Older full503/value campaigns stay paused.

All46 CPU tests pass. Native qualification is complete: one metadata-selected
LongBench question422/seed42, four excluded treatment warmups, six measured
requests. All six prefix fingerprints match, the current-output/future-support
factors separate correctly, and dense_fresh matches both original V31 controls
exactly (correct,515 calls,6035 output tokens). The other three interventions
are wrong on this item; this is qualification only, not aggregate evidence.
All structural/RNG/graph-capture checks pass. Reservation471.963s. Read
qualification/summary.md and the engine's qualification.json/attempt_complete.json.

Headroom continuation has been launched with --stop-after headroom, coordinator
session85682: clean V31/fixed16/FULLfix/PIECEWISE/all-kept, then separate audit
profiles. This phase has1500s of GPU reservation. Inspect completed receipts and
measured JIT/capture behavior before accepting latency. Next: analyze headroom,
then apply the preregistered research-triage criteria to the remaining factorial
panel (up to288 measured requests,3900s phase cap). No full503 resume is authorized.

## Bounded pause investigation complete; full503 stays paused — 2026-10-17

Verified investigation source c8feb508; independent receipt at10:50 UTC.
Read results/v31_value_investigation_20261017/attempt001/summary.md and its
final_complete.json. This marker completes the bounded investigation only.
The parent full503 remains incomplete and paused at17/128 engine jobs, with64
matched questions per pass and one extra32-question audit PIECEWISE shard.
No GPU worker remains. Do not resume without new explicit user authorization;
the exact guarded procedure remains in the parent's PAUSE_AND_RESUME.md.

Decision: no-go for full503 continuation of either current value method.
Official clean64 seed42: V31 30/64,240.31 calls,8.914s/request; swaps29/64,
277.83 calls,14.242s; directional residual30/64,290.91 calls,11.420s.
Accuracy intervals include zero; both methods lose latency in both shards.
Historical gains and current losses are tail-sensitive, with real seed/method
interaction on the two predeclared crossed inputs; no single cause explains
the reversal. Reference/device swaps agree in16/16 pairs. Two intermittent
audit residual mismatches remain unlocalized; the final trace agrees exactly.

The residual trace shows output/logit/self-conditioning divergence at call2,
before token/acceptance divergence at6, support divergence at8, and RNG
divergence at19 after different commit timing. V31 is correct in218 calls;
both residual implementations are wrong in321. This is one exploratory case.
The fixed-shape graph prototype passes64 saved units and reduces selection
time, but no production implementation is promoted; expensive moment and
pair work remain. Four tests and independent scoring/receipt checks pass.
100 new measured diagnostic requests; conservative GPU reservation2732.85s
(45.55min), including failed profile allowances, below the60-minute target.

Next: retain pause. Swaps merit only a bounded engineering feasibility gate
(complete observation near/below70ms, an optimistic cross-study allowance)
before any new native panel. Residual needs an objective tied to native
decisions before more accuracy work. No follow-up is queued or authorized
by this recommendation. Earlier running checkpoints below are historical.

## Bounded pause investigation underway — 2026-10-17, 10:24 UTC

Full503 remains paused at17 complete engines,64 matched questions per pass.
CPU official rescoring and trajectory/tail analysis are complete under
results/v31_value_investigation_20261017/attempt001/cpu_analysis/attempt001/;
CPU_FINDINGS.md reproduces the negative clean accuracy/latency comparison.
The saved-state cost profile attempt003 passes64 units of graph-selector
mask/swap/pair-score/budget parity; attempts001–002 are preserved failures.
The graph is diagnostic only; production value methods are unchanged.

Bounded native cross is running in native_cross/attempt001, coordinator PTY15508:
96 measured requests on questions0/49, seeds1/42, reference/device in one engine,
four engines audit/clean/clean/audit. First two engines completed; do not infer
final cross results yet. First audit engine has one guard backend discrepancy
(question0 seed1); second clean engine matches backends but has a141-call V31
bookend difference on question0 seed42. All valid outcomes are retained.

If needed, one four-arm post-hoc trace localizes question0 seed1 residual
reference/device mismatch; read TRACE_GATE_ADDENDUM.md. Total diagnostics target
<=60 GPU minutes; no full503 launch. Frozen cross source dcae0ca0; latest trace
source128c28c5. Finish the bounded cross/necessary trace, write the final go/no-go
report, verify idle GPU, and retain explicit authorization requirement for resume.

## FULL503 PAUSED BY USER — 2026-10-17, 17:49 Hong Kong

Do not resume full503 without new explicit user authorization. Active queue
PTY25199/coordinator2023384 was stopped, its already-running shard003 audit
PIECEWISE worker2062543 finished with exit0, and the frozen validation/export
rules finalized that attempt. The stopped coordinator was killed without
releasing its queue. There are17 complete engine jobs,64 questions with all-arm
coverage in both passes, plus the additional32-question audit PIECEWISE shard.
All frozen protocols, sources, generations and attempts are preserved.

Read results/v31_value_e2e_longbench503_20261017/native_attempt001/
PAUSE_AND_RESUME.md and PAUSED_USER_REQUEST.json. Resume only through
scripts/v31_value_e2e_resume.py after explicit authorization; the old frozen
coordinator does not itself read the pause marker. Current source ec87d397 is
unchanged. Pause finalizer and investigation plan are committed at45fd9464.

The new task is a bounded investigation of the accuracy/latency reversal,
trajectory mechanism and actual observation overhead. Detailed staged plan:
results/v31_value_investigation_20261017/attempt001/PLAN.md. CPU analyses first;
saved-state profiling <=10 GPU minutes; a predeclared small crossed diagnostic
only if needed. Target <=60 diagnostic GPU minutes. Full503 stays paused even
if a diagnostic kernel improves. Finish with an evidence-based go/no-go report.

## Full503 progress checkpoint — 2026-10-17, 17:38 Hong Kong

Active coordinator PTY25199; frozen source ec87d397; independent reporting
verifier source9fd00e0a. In results/v31_value_e2e_longbench503_20261017/
native_attempt001, shards001–002 are complete for all methods and both passes:
16/128 full-panel engine jobs,64/503 questions with complete comparison coverage.
All completed jobs pass structural receipts. Shard003 audit/dense_piecewise is
running. Qualification (eight engines plus official scoring) passed earlier.
Full-panel official accuracy/latency reports are still pending. No gain claimed.

Completed clean jobs have no measured JIT warnings or CUDA captures. Value-kernel
JIT occurs in excluded warmups. A few allocator OOM warnings recover and requests
finish; retained unchanged and independently counted from logs. Timing includes
production allocation work. Monitor every30 minutes; do not resume other studies.
The immutable frozen coordinator verifies and reuses completed engine attempts.

## Full503 native qualification passed — 2026-10-17, 14:09 Hong Kong

Frozen native source ec87d397, campaign
results/v31_value_e2e_longbench503_20261017/native_attempt001. PTY25199 is
running full503 after all eight clean/audit qualification engines and official
smoke scoring passed. Current job: audit/shared/shard001. Source-bound actual
observation masks and correction caches match the reference. No fixed-budget
violations or measured graph captures. The clean and instrumented trajectories
can differ; they are scored separately and clean quality is paired with latency.
No full-panel accuracy or speedup claim yet. Follow state.json and immutable
engine completion markers; monitor about every30 minutes. Other campaigns stay
paused. Resume uses the frozen coordinator, retaining every failed attempt.

## Full503 value performance campaign — 2026-10-17, 13:09 Hong Kong

New user authorization enables clean end-to-end timing on LongBench-v2 all503,
seed42, for full-value swaps and direction-guarded residual against V31 and dense.
The earlier all-workload promotion failure is preserved; this is an explicit new
campaign, not promotion under that screen. Other paused campaigns stay paused.
Verified source ec87d397; optimized runtime caedf9da. Plan in
`docs/V31_VALUE_E2E_LONGBENCH503_PLAN_20261017.md`; new root
`results/v31_value_e2e_longbench503_20261017/`. Native attempt001 is frozen and coordinator PTY25199 is running qualification,
then automatically proceeds to full503 if qualification passes.

86 H100 tests pass. Eight saved layer29 selection states/256 units have zero
exact-backend mask, swap count, budget, moment or dense-reduction mismatches.
Selection removes26 scalar reads and10 nonzero calls/unit, reducing isolated
host medians by about19%. Factored objective rejected (slower, one mask change).
No end-to-end gain is established yet. Reference profiler attempt001 failed;
attempt002 and both replay attempts are preserved with their actual status.

Native attempt001 freezes16 shards, separate officially scored clean/audit
passes, common-engine V31 bookends and rotated candidates, plus FULL dense,
PIECEWISE dense and all-kept references. Native same-state oracle qualification
precedes full generation. Clean timing synchronizes only at request/prefill
boundaries; every production selector/correction cost remains included.

Inputs retain237 previously truncated contexts. The inherited schedule uses
seed1; this new schedule explicitly uses panel seed42 and derived RNG seeds.
Do not relabel old results as seed42. Next: finish source/model binding, native
qualification, then complete clean/audit full503 and paired official analysis.

## October 17 documentation publication — 2026-10-17 (Hong Kong)

Publication09cae368 is committed and pushed to origin/value-aware_cross-step-reuse_v2.
Verified study commit6d7b71d3. New docs/research_update_20261017/01_METHODS_AND_SETUP.md,
02_RESULTS_AND_STATISTICS.md and03_INTEGRATION_AND_REPRODUCTION.md catalogue
all current evaluated methods, stages, setup, results, limits and reproduction.
README.md has the dated2026-10-17 entry before the preserved October15 references.
Public-only export results/research_update_20261017/attempt001 reproduces12 tables
from committed numeric records and checks5370 trial scores/coverage/N-C-T/work.
Three CPU integrity tests pass; no CUDA/generation/timing job was launched.

All pending public historical evidence was committed with original
complete/held/failed/paused status. Publication inventory accounts for files and
SHA256s, plus explicitly ignored compiler/write probes, runtime locks, absolute
local control links and six independent reference/worktree checkouts. Private
prompts/gold/completions/snapshots/caches/logs remain ignored. External checkout
sources/data and frozen result files are preserved. Timing remains paused.

## Three-direction value study complete — 2026-10-17, 01:58 UTC

Verified implementation/report commit7b3ed5d8; frozen native coordinator/source
b485866c, protocol config09e19e21, unchanged method source79c994ca. The
replicated native study completed all four workloads and official scoring:
358 input/seed cells,5,370 trials. Coordinator PTY98458 exited0. GPU compute
process list is empty. Old held attempts remain preserved; no queue is running.
Clean timing stays paused; no full503 candidate passes the frozen joint screen.

Read results/v31_value_decision_reuse_20261015/conclusions_20261017.md and
synthesis_20261017/attempt001/{summary.md,results.csv,comparisons.csv,
accuracy_calls.png}. The native final_complete.json binds all four reports.
Independent score/coverage/N-C-T/work checks pass. Final integrity audit002
checks1,099 frozen files,225 attempts,1,710 bound files and5,370 measured
records; zero graph captures,LOCAL skips or reported fixed-budget errors.
The first integrity check used a nonexistent LOCAL field with a default zero;
audit002 requires native_local_skipped_tiles on every record and supersedes it.
No generation or reported metric changed.

Full-value swaps are strongest: AIME52.222%/301.672 calls vs V3151.111%/295.300;
LongBench46.875%/192.023 vs45.703%/251.039; MATH95%/60.590 vs95%/61.468;
RULER87.308/5.231 vs86.250/5.240. No robust across-workload accuracy/call
improvement is established. AIME N rises for all four candidates. LongBench
swap N falls23.51%, but five cells explain89.69% of net savings; one always-
wrong capped cell explains58.56%. RULER's+1.058 points comes from three changed
cells, has task CI[0,3.077], and essentially unchanged N. All RULER repetitions
match exactly. Guard/raw/combined correction does not improve the joint tradeoff.

The three directions are fully documented with rejected and refined hypotheses.
Previous-query tangent,C_gate and omitted moments stopped at diagnostics.
Native scope is GLOBAL layer29 only, fixed per-query-tile K. Future work should
focus on decision-aware admission/lifetime of bounded swaps and an independently
frozen AIME regression check; this predictor is not solved here. No new campaign
is launched. Native GPU reservation74,655.1s plus qualification4,830.6s, not
clean timing. Historical progress notes below are not current launch instructions.

## Replicated MATH100 complete — 2026-10-16, 19:18 UTC

Verified source b485866c / protocol config09e19e21; analysis HEAD2f5d17f6.
The current replicated study has completed AIME, LongBench and MATH, all with
independent official coverage/hash/arithmetic/work checks. RULER128K is running
on PTY98458; its first pair of eight-cell engines has completed. No other GPU
worker is authorized to resume. Timing stays paused.

MATH: V3195.0%/61.468 calls, full swaps95.0%/60.590, direction guard95.5%/60.970,
raw residual94.5%/61.145, combined95.0%/60.725. Combined N delta-0.7425 has
problem CI[-1.5775,-0.0575] and engine-block CI[-1.4325,-0.1500]; aggregate
score unchanged. Guard's+0.5-point gain is one extra correct candidate trial
out of200, not robust accuracy evidence. Full swaps change sign in score and
N across engine repetitions. Only46/200 candidate trials have a sparse anchor;
45 run correction where applicable. This limited exposure constrains inference.
Correction counts mean executed paths, not proof of nonzero correction per row.

One of200 control bookends differs in output hash, none in correctness.
Across engines100/100 first-control hashes differ; average control correctness
changes-2 points. These structurally valid outcomes are retained. Full503
remains ineligible for all four variants because AIME mean N increased.
Complete RULER and synthesize the predeclared study without retuning.

## Replicated LongBench complete — 2026-10-16, 15:48 UTC

Native_replicated_20261016_attempt001 now completes AIME and LongBench with
independent official coverage/arithmetic/tile verification. MATH is running,
then RULER; coordinator PTY98458. Method code and the frozen plan are unchanged.

LongBench64: V3145.703%/251.039 calls; full swaps46.875%/192.023;
direction guard43.750%/249.516; raw residual43.750%/327.094;
combined47.656%/299.438. Full swaps pass the local exploratory screen:
score+1.172 points (problem CI[-6.250,8.594]), N-59.016 (CI[-143.250,-3.988]).
Engine-block N interval[-119.172,-14.945]. Both repeats have positive score
point changes and lower N, but no reliable accuracy gain is established.
N falls23.51% and GLOBAL consumer kept tiles18.87%; extra discovery remains
0.923M QK and0.923M PV rectangles/trial, so these are not clean speedup claims.

The N reduction is concentrated:41/64 cells have fewer calls,22 more,1 tie;
median paired delta-10.875. Five largest reductions explain89.69% of the net
saving; excluding them leaves-6.602 calls/cell (sensitivity only). Algebraic
N decomposition: -25.376 from fewer canvases and-33.640 from fewer calls/canvas.
This is descriptive, not a causal explanation. One always-wrong capped case
accounts for58.56% of net savings (2549→337 calls,16384→3026 output tokens).
The26 always-correct cells also save38.231 calls on average; this outcome-
conditioned subset is descriptive, not a replacement estimand. Control bookends have6 output
hash differences/128, one official-score disagreement; seven groups have
some control metric drift. Across engines, first-control hashes differ4/64.

Read reports/longbench_v2/{summary.json,summary.md,final_complete.json,
independent_verification.json,trajectory_diagnostic.json}. All four methods
still fail the all-workload promotion rule because AIME N increased. Complete
MATH/RULER without retuning or selecting favorable cases. Timing stays paused.

## Value decision/reuse refinement — 2026-10-16, AIME complete

At 09:38 UTC the replicated AIME workload completed and official scoring
passed all15 labels x90 cells (1,350 scored trials). Independent verification
checks hashes, coverage, repeat arithmetic, mean N and GLOBAL tile totals.
V31 averages51.111%/295.300 calls; full swaps52.222%/301.672;
direction guard51.111%/296.911; raw residual50.556%/296.861;
combined51.111%/298.611. All four fail the joint AIME promotion screen.
The full-swap score delta is+1.111 points, problem-cluster CI[-2.778,5.000],
and changes sign between engine repetitions (+3.333,-1.111). Every candidate
has higher mean N. No reliable accuracy or call reduction is established.

Control bookends differ in output hash13/180 times but never in official
correctness. First controls differ across engines on73/90 hashes. Mean
after-minus-before control N is+2.467, with problem-cluster CI[0.194,5.878].
This confirms the need to retain execution variability in interpretation.
Fresh dense FULL55.556%/298.422, PIECEWISE58.889%/281.800 and
all-kept58.889%/284.222 are separate engine references, not numerically
matched incremental contrasts. Timing remains paused.

LongBench accuracy is running, followed by MATH and RULER under the unchanged
frozen plan. Use native_replicated_20261016_attempt001/state.json and its
reports/aime26/{summary.json,summary.md,final_complete.json,
independent_verification.json}. Coordinator PTY98458 remains active.
No full503 expansion can be promoted by the existing joint screen for these
four variants, because all four already fail AIME. Complete the remaining
predeclared workloads; do not retune candidates from this partial study.

## Replicated design and qualification history

At 02:07 UTC the four-job ABBA warmup factor is complete. Control warmups have
4/18 drifting bookends; all-method warmups have2/18. Every drift is on long
AIME item10. Neither policy restores exact repeatability; this small factor
is not evidence of an accuracy gain or a causal warmup benefit. The unchanged
V31-only history also drifted (395 to393 calls on one of six long repeats),
so value intervention is not necessary. All failed and completed attempts remain.

New native_replicated_20261016_attempt001 is frozen from b485866c, with the
qualified parent execution28714b4a/base79c994ca and an explicit coordinator/test
overlay. All15 comparison/analysis CPU checks pass; unchanged methods retain
71 H100 checks. The all-method warmup policy was selected before factor results.
Two engines per cell, reversed candidate order, both control bookends averaged,
all structurally valid outcomes retained; separate problem/task and engine-pair
intervals. This explicitly replaces exact parity as an efficacy inclusion rule
in a new study; old exact-parity and independent-process panels stay held.

Plan: docs/V31_REPLICATED_NATIVE_PLAN_20261016.md. Four two-engine workload
smokes with official scoring precede accuracy. Cohorts remain AIME90,
LongBench64, MATH100, RULER104, with fresh dense FULL/PIECEWISE/all-kept refs.
K, layer29 scope, native sampler, source/runtime and scorer gates are unchanged.
Follow the new study state.json and completion markers. Other coordinators
stay paused, including PID1799129. Clean timing stays paused. No native
method gain is established yet. Monitor long jobs about every30 minutes.

At 03:38 UTC all four replicated workload qualifications passed with official
scoring and source/fixed-K/scope/capture checks. AIME accuracy generation is
starting under the frozen coordinator (PTY98458). Monitor its state.json;
shared engine completion markers precede per-workload official reports.
The CPU report integration also passed on qualified AIME schema (receipt
replicated_report_dry_run/attempt002), including repetition arithmetic and
identical resume. Harness attempt001 omitted a temporary protocol file; it
is preserved as a harness failure and did not affect any generation.

## Prior process-matched attempt — repeatability hold

At01:05 UTC native_process_matched_attempt001 stopped automatically on its
first accuracy shard. All four workload qualifications had passed (72 audit
requests including control bookends). The first AIME shard completed54 requests
with returncode0, but1/9 control bookends differed: item10/seed42 used426 vs446
calls, both32 canvases/8192 tokens. Decoded outputs share8212 initial characters.
The other8 pairs match exactly. No arm exports or full-panel score claims are
valid for this failed shard. See repeatability_failure/attempt001, the immutable
failed receipt, expansion_hold.json and mutable held_repeatability_audit state.
There are zero successful accuracy shards in this replacement campaign.

The drifting group is the first long group and first active value computation
in that engine; the preceding item0/seed42 had zero swaps/corrections in every
candidate. Initialization is a hypothesis, not an established cause. Next:
control-only history audit in two original V31 engines, using indices0,10,20
seed42, six consecutive repeats each in that order (same initial input history,
no value intervention). Do not silently drop the drifting case or rerun the
accuracy shard until one happens to pass. An all-method warmup is a candidate
factor to test only against this independent control-noise evidence.

Frozen replacement source28714b4a/base79c994ca, protocol26683cda. Preserve it.
Its per-cell control bookends, rotated candidate order and source recipes are
in its README. Counts/shards: AIME90/10, LongBench64/8, MATH100/10, RULER104/13.
All71 prior H100 method tests and eight focused comparison tests passed; the
one-cell interleaved diagnostic also passed (engine1 all54-call inactive arms;
engine2 all101-call controls around active candidates). Those smaller checks
did not predict the new long-case drift. Clean timing remains paused.

Old independent-process native_development_attempt002 and its coordinator
1799129 remain held; its720 AIME trials are excluded from method conclusions.
Other campaigns remain paused. No native accuracy gain has been established.

Original V31 within-process repeats are exact, but separate processes differ.
A fixed PYTHONHASHSEED and fixed CUBLAS_WORKSPACE_CONFIG=:4096:8 both fail to
remove the discrepancy. Fixed-workspace attempt006 uses88 vs81 denoise calls;
first-call RNG/canvas agree but95/256 logit argmax rows differ. Attempt007
uses86 vs101 calls and54 first-call argmax disagreements. Both qualified their
observers using exact observed/unobserved repeats. Attempt007 captured no
per-operation Python boundaries because the model uses CUDA graph replay.
Its20 Python-visible autotuner objects match, but do not cover cached model
kernels; see trace_scope_note.json. No root cause or runtime repair established.

Completed attempt005 localizes the first observed difference: layer0 Q/K/V
and attention output match exactly for both prefill and decode, while tiny
differences appear by layer1 inputs and amplify through later layers. All30
selected parameter/buffer fingerprints match (embedding, layer0 and self-
conditioning only; not a whole-model weight audit). Attempt004 failed before
measured generation on scalar hashing and is preserved;005 fixed that observer.
The diagnostic does not identify a particular projection, norm, MoE kernel,
or compiler defect. All source-matched same-state eager evidence remains
separately qualified.

All24 original AIME shards (720 trials) are complete. Coordinator1799129
remains SIGSTOP-held, with no LongBench panel launched; state records
held_repeatability_audit. Official AIME scores are under workload_checkpoints/
aime26/attempt001 with an interpretation hold. The initial native smoke gate
checked activation/configuration/scoring but omitted process repeatability.
No method gains should be claimed from that held panel. Other campaigns and
clean timing remain paused.

User authorization: design, implement and evaluate the three value directions,
starting with same-state diagnostics. Fixed per-query-tile budgets and clean
timing paused. Study:`results/v31_value_decision_reuse_20261015/`; detailed
plan:`docs/V31_VALUE_DECISION_REUSE_PLAN_20261015.md`. Native study is frozen
from79c994ca (71 H100 tests), with protocol committed infc85f24a. Initial
decision sourcebb2789ca and coverage sourcea6f339fe are both complete. Other
paused campaigns remain paused. All32 original native qualification jobs
passed by19:55 UTC; the additional repeatability gate above is unresolved.

Completed independent operator work: full-dimensional moment, bounded-swap,
causal derivative and reconstruction operators; 670 verified saved inputs,
620 frames (570 usable), all five GLOBAL layers, then all16 heads and both
Q128 tiles with signed errors through the real O projection. K=128 on long
workloads; K=27 on short-workload replay is counterfactual on sourceK128 states.
The previous-query tangent worsens age1 prediction on100/100 screened units;
it is rejected. Bounded swaps yield modest held-error gains. Cached correction
has larger gains but harmful tails. Causal residual-direction trust improves
those tails; its conditional surrogate-regret bound is documented separately,
not claimed as a current-dense or task-accuracy guarantee.

Completed exact eager instrumentation qualification: six runs on one item
reproduce native outputs/N/C/T; failed constructor/compiler/observer attempts
remain immutable and excluded. The subsequent four-workload batch completes
all35 paired items (70 native trajectories), preserving output hashes,N,C,T
and suffix parity. These eager states are not compiled production states.
`decision_batch_complete.json` binds the reports;
`decision_analysis/summary.md` gives request-clustered comparisons.

Sparse frames: LongBench99/eight items, AIME35/five, RULER14/five, MATHzero.
LongBench mass/direction-guard/moment top1 disagreements are1068/792/573 and
acceptance disagreements134/125/105. RULER corresponding top1 counts24/12/9
and acceptance4/8/4 expose a decision tradeoff. Raw residual delays one dense
reference stop on LongBench; moments one on RULER. C_gate does not clearly
beat shuffled row weights. None of these offline metrics is task accuracy.
The initial MATH job qualifies invariance only, not a sparse-method benefit.

Completed: `coverage_protocol.json`, with eight unseen MATH
indices having at least12 canvases in prior compiled V31 controls, and all14
remaining RULER vt/cwe items. Selection excludes correctness and is explicitly
purposive exploratory coverage. All22 pairs pass invariance and suffix parity.
Seven MATH items contribute75 sparse frames,14 RULER items42. MATH mass/guard
top1 counts107/98 and acceptance20/21; additional RULER27/20 and52/34. Moment
reconstruction worsens MATH acceptance to31, despite lower KL. See
`coverage_complete.json`, `coverage_analysis.json` and `native_inclusion.md`.

All71 expanded H100 tests pass with zero skips; exact-source receipt:
`receipts/h100_qualification/attempt002/receipt.json`. Tested optimizations:
full-V ordered online traversal, device-side disjoint pair ranking, selected-
only LSE/moment merging, and cached-adjoint directional correction. No clean
latency or speedup is established. The online swap remains a hybrid proposal
with full-information admission, not the historical Gaussian32 V2 selector.

Held expansion: `native_development_attempt002/`, controlled by its frozen private
execution source and `native_coordinator_attempt001.log` in the study root.
Follow its `state.json` and `expansion_hold.json`. The ordinary resume command
must not bypass the unresolved parity gate. Native changes are restricted to layer29, the only layer
qualified by suffix intervention. Included modes:full_swap8,direction-guarded
residual,raw residual as a mechanistic cache baseline,and full swaps+guard.
All64 smoke problem-trials passed actual sparse activation, fixed budgets,
compiled dispatch and official scoring/binding checks. See
`qualification/protocol_qualification_summary.json`; these are pipeline checks,
not method-accuracy conclusions. Development uses64 LongBench,90 AIME,
100 MATH and104 RULER cells with fresh V31,FULL-fix51994,
PIECEWISE and all-kept controls, official scoring and fixed prefix budgets.
Before panels, smokes must exercise sparse anchors/held correction, verify
actual compiled dispatch, and pass official scorer/binding checks. Report N,
N/C,C,T,paired intervals and separate correction/physical work. Full503 is
reserved for development survivors under a separate frozen protocol. Timing
remains paused throughout.

Preparation001 is preserved and superseded before any generation: inherited
metadata reversed confidence/entropy labels and incorrectly made thinking
global. Preparation002 reads the pinned model config directly: confidence
threshold0.005,entropy bound0.1,48 steps,stability1,temperature0.8→0.4. Actual
sampler behavior is unchanged; RULER thinking remains bound to its input.

## RULER128K seed42 rerun complete — 2026-10-15

The user subsequently authorized a fresh V31 versus V2 tau=0.021 run on the
same 104 prompts. It is complete under
`results/v31_v2_ruler128k_seed42_tau021_20261015/`, with official scoring,
eight complete shards, `final_complete.json` and independent verification.
Freeze/spec commit: `5859d086`; identical 886-file execution source snapshot
`ab05d324` for both methods. Native panel seed42; base31 and Gaussian32
rank32/seed1729 fixed. The old seed-1 tau=0.027 generations are not reused.

Official RULER fractional scores are V31 86.250 and V2 85.769; both have the
same 81/104 full-credit set. V2-minus-V31 is -0.481 points; 13-task-cluster
100k-draw bootstrap 95% CI [-1.442,0.000]. The net task-average loss is in
common-word extraction (70.00 to 63.75). No accuracy gain is established.

V2 uses 586 versus 545 denoising calls (+7.52%), or 5.635 versus 5.240 per
problem. Both commit one canvas/problem; output tokens are 2,694 versus 2,700.
The call increase is concentrated in variable tracking (106 versus 61);
paired calls rise on 11, fall on eight and tie on 85. Median calls are four
for both methods. GLOBAL kept work is 95,030,781 versus 96,039,360 (-1.05%);
GLOBAL sparsity 50.33% versus 46.00%, overall 47.98% versus 43.85%.
Full-support phases dominate retained work. The larger sparsity percentage
does not imply a material total-work reduction or throughput gain.

Verified all 208 score cells/bindings, source/input hashes, native seed,
phase/physical sums, unchanged FA4 output, GLOBAL-only routing and four
qualification repeats. Zero invalid rows, request captures or LOCAL skips.
Selector discovery/evaluation are 57,019,520 each, separate from consumer
work; audit wall time is not clean latency. H100 is idle. No other threshold,
dense arm, timing run or paused campaign was resumed. Reports: `summary.md`,
`interpretation.md`, `metrics.csv`, `task_scores.csv`, `task_trajectory.csv`,
`phase_accounting.csv`, `trajectory_distributions.json`, `cost_separation.json`,
`receipts/independent_verification.json`. Await the user's next experiment.

## Historical RULER128K report — 2026-10-15, no new generation

The user explicitly chose the existing 104-item panel (8 samples x 13 tasks),
not a fresh V2 tau=0.021 run. The verified CPU report is
`results/ruler128k_historical_report_20261015/summary.md`, with metrics/phase/
selector-cost CSVs and a scoped reporting completion marker. All 20 original
shards and 104 scorer bindings per arm were checked; original artifacts remain
unchanged. V1/V2 use tau=0.027. Scores are V31 86.394, V1 86.154, V2 85.673,
V3a 86.298 and batch8 81.490 (official partial-credit score, not binary accuracy).
V2 uses 5.885 versus 5.548 calls/problem, one visible canvas/problem, and
96.831M versus 99.179M retained GLOBAL tiles.

Historical provenance limit: one value-kernel source hash differs between V31
and value arms; there is no completed dense/all-kept arm for this subset.
Report these as historical observations, not a strict new source-matched study.
A tau=0.021 RULER result is not present. No GPU work or paused campaign resumed;
other thresholds and clean timing remain paused. The completed LongBench arm
below is unchanged.

## V2 tau=0.021 LongBench complete — 2026-10-15

The user authorized only the complete 503-item seed-1 V2 0.021 arm. It is done
under `results/v31_v2_tau021_longbench_20261015/`, with `final_complete.json`,
official scoring and independent verification. Other thresholds, finer sweeps,
clean timing and the separate full503 refresh study remain paused. H100 is idle.

Generation source is the original byte-frozen `ab05d324773c7a38d60b5c83a2d62e6f575b1cce`;
coordinator/spec freeze `910504b8`. All 886 source files and 24 inputs match the
2026-10-14 threshold campaign. All four controls were repeated on two cells
each, with zero output/N/T/C differences, before reusing their completed 503
records. Original control artifacts and pause/report markers remain unchanged.

V2 scores 254/503 (50.50%), inherited Yuhan V31 268/503 (53.28%), FULL fix51994
and PIECEWISE dense each 247/503 (49.11%), and all-kept FA4 252/503 (50.10%).
V2-minus-V31 is -2.783 pp, paired 20k-draw bootstrap CI [-6.362, +0.795], exact
McNemar p=0.1654. V2-minus-FULL is +1.392 pp, CI [-2.584, +5.368], p=0.5584.
This is no demonstrated accuracy gain or preservation versus V31.

V2 uses 124,538 denoising forwards / 247.59 per problem, compared with V31
140,936 / 280.19 (-11.635%). Canvases are 6,504 versus 6,833; N/C 19.148
versus 20.626; tokens 1,598,393 versus 1,684,180. Calls fall on 253 problems,
rise on 247, and tie on three; median paired delta is -1 call. The mean
trajectory reduction is not uniform. Correctness overlap: 217 both correct,
37 V2-only, 51 V31-only, 198 both wrong.

GLOBAL kept work is 5,243,209,214 versus 5,833,185,760 (-10.114%). Eligible
work is 30,032,440,160 versus 34,713,640,000. GLOBAL sparsity is 82.54% versus
83.20%; lower native work changes the denominator. This is not equal total
retained work. Through canvas 8, kept-work ratio is 0.99703 on 263 paired
native survivor items; through canvas 20 it is 1.00936 on only 42. Per-item
differences are retained; these changing cohorts are not the full panel.

Done: four immutable V2 shards; exact selector-only/FA4 and GLOBAL-only
receipts; complete scorer coverage; all 2,515 candidate/reference cells
independently reaggregated; source/binding/phase/work checks; zero invalid
rows, missing scores, request captures or LOCAL skips. Selector discovery
and evaluation each count 2,881,671,520 rectangles, separate from FA4 work.
Recorded audit times are not clean latency or throughput evidence.

Reports: `summary.md`, `interpretation.md`, `metrics.csv`,
`paired_comparisons.json`, `native_trajectory_comparison.json`,
`cumulative_canvas_work.{json,csv}`, `phase_accounting.csv`,
`cost_separation.json`, `receipts/independent_verification.json`.
Running: none. Future user-authorized sweep continuation should reference this
completed 0.021 arm with its existing hashes instead of regenerating it.

## Full503 refresh study — 2026-10-15 paused after shard02

The latest user instruction is to pause after shard02 and wait for their resume
choice. This overrides the older run-to-completion instruction below. At
03:54:07 UTC all 26 shards completed cleanly: 13 arms x 252 matched seed-1
LongBench-v2 problems = 3,276 native cells. Shard03 never launched. The queue
controller was suspended while FULL shard02 finished naturally, then terminated;
no native worker was killed. H100 was verified idle (0 MiB / 0%) at 03:54 UTC.
No study worker remains. Resume only on explicit user instruction.

Study: `results/v31_full503_refresh_20261014/`; generation source `98a37a14`,
all 1,171 frozen executable files and inputs unchanged. Verified analysis freeze
commit: `12dbfc8d`. Scoped completion, official scoring, paired intervals and
fairness receipts are under `reports_shards01_02_attempt001/`; see summary.md,
interpretation.md, native_results.json and partial_complete.json. The full study
has no final_complete.json: another 251 problems per arm / 26 shards remain.
PAUSED_USER_REQUEST.json and queue_state.json preserve the boundary and hashes.

Observed results: fresh every-step 134/252 versus inherited Yuhan V31 130/252,
mean N 269.02 versus 291.66 (-7.76%). Its accuracy delta interval spans -3.57 to
+6.75 pp; N increases on 129/252 problems, so this is not an established or
uniform per-problem gain. No cheap arm beats V31's observed score. Best cheap
accuracy is stable no-progress s2, 127/252 with mean N -4.15%, but output length
is -8.16%, mean N/C +1.10%, and p95 N 811.65 versus V31 727.15. Stability's
accuracy effect at s2 is -6 with progress and +2 without, with sign reversals
between shards. All accuracy-contrast intervals include zero. This is partial,
previously examined benchmark evidence; do not promote it to a 503-cell claim.

All source/receipt/fairness, physical budget, LOCAL-dense and request-capture
checks pass. The CPU-only full-report filename amendment is source-recorded in
qualification/cpu_reporting_amendment.json; future authorized runs use the
separately hashed root reporter. It changes no frozen generation source, worker,
selector or sampler. No further generation is authorized by this amendment.
Clean timing and the separate V2 threshold campaign remain paused.

## Full503 refresh comparison — 2026-10-14 native run resumed

The user approved seven raw/stable/progress/frequency arms, both existing
held controls, and a new every-step V31 mass-selection baseline that returns
the newly selected sparse FA4 output on the same attention call. Retain FULL
fix51994, PIECEWISE and all-kept controls. Total: 13 x 503 = 6,539 native cells,
seed 1. Study: `results/v31_full503_refresh_20261014/`; source freeze `98a37a14`.

The every-step baseline removes map reuse, carry, previous-map sticky bonus,
and cached statistics. Each GLOBAL call uses current full-support selection;
the dense observer output is discarded and native sparse FA4 is the returned
output. Full observer QK/PV and duplicate tail-QK work are separate receipt
fields. Native sampler/model forwards, protected tail, K=128 and LOCAL/prefill/
commit routing remain fixed. Existing no-progress hold keeps per-canvas
initialization/carry and disables mid-canvas refresh; it is not a single mask
for the entire problem. Yuhan's inherited V31 baseline remains attributed.

Done: 74 frozen CPU/CUDA/FA4 tests; 20 real current-Q/K/V checks across both
workloads and all five GLOBAL layers, with independent CPU-map agreement,
bitwise sparse-output agreement and zero captures; repeated native controls
and observation-only runs have zero output/N/T/C mismatches on two cells;
every-step native receipts pass. Immutable 1,171-file execution copy, all model
hashes, full503 bindings and specs are frozen before target generation.
Preserved diagnostic pause: FULL shard01 completed 126 records; PIECEWISE stopped after
18 records because all 18 matched output hashes differ from FULL. Both used
memory utilization 0.80. The PIECEWISE first cell matches the earlier valid
0.85 controls; the FULL first cell differs. Both attempts are preserved in
`DIAGNOSTIC_PAUSE_20261014.json`. FULL 0.85 repeats reproduced both current
FULL qualification cells, so memory utilization does not explain the mode
difference. The baseline notes already document valid free-running FULL/
PIECEWISE differences; cross-mode output equality is not a frozen requirement.

Runtime qualification completed at 13:34 UTC in causal-alias attempt006:
28,410 metadata checks, four capture and 943 runtime preparation calls, zero
dtype/alias errors, and two exact output/N/T/C repeats against ordinary FULL.
See `qualification/dense_mode_resolution.json`. Attempts004/005 failed memory
profiling with no native records and remain intact; attempt006 passed with
exclusive device access. No selector or sampler source was changed.

Running: qualified-resume session 84731 / coordinator_attempt002 monitors
every 15 minutes. The user reconfirmed H100 availability; after the external
evaluator exited and 60 seconds of sustained idleness, the coordinator reused
the validated 126-cell FULL shard and launched PIECEWISE shard01 in attempt002.
The admission guard checks CUDA processes and the external CPU-side evaluator
before every worker. Generation source remains `98a37a14`; verified operational
checkpoint before this update is `a6ac8607`. Failed/killed leaves are immutable.
At 20:03 UTC all 13 first-round shards passed validation (1,638 target cells),
and PIECEWISE shard02 was running in the rotated second round. Independent
`qualification/first_round_fairness.json` confirms matching cells, sampler,
source/runtime/model/input identities and completed-artifact hashes across all
13 arms, with zero receipt, budget, LOCAL-routing or request-capture errors.
This is a generation checkpoint; official accuracy is not scored yet. The
completed causal-qualification checkpoint is commit `4d8c59e5`.
Next: finish 52 source-matched shards / 6,539 target cells, official scoring,
paired factor/trajectory analysis and final receipt checks. No final accuracy
result exists yet. Clean timing stays paused.
The separate V2 threshold campaign below remains user-paused and untouched.

## V2 local threshold campaign — 2026-10-14 controls complete; campaign paused

User scope amendment: finish the LongBench dense/all-kept controls, then stop.
The coordinator paused at 2026-10-14 08:23:59 UTC after complete official
all-kept scoring. The H100 is idle. No full LongBench V2 threshold arm or
finer threshold arm was launched. Resume only on explicit user instruction.

Campaign: `results/v31_v2_local_threshold_sweep_20261014_attempt002/`.
Verified generation source commit: `ab05d324773c7a38d60b5c83a2d62e6f575b1cce`;
orchestration HEAD at verification: `adaf3f7a`. All 886 frozen execution files
and 24 inputs retain their hashes. Independent aggregation and scorer binding
checks passed on 22 completed reports / 3,722 scored cells, with zero invalid
rows, missing scorer cells, unexpected request graph captures, or LOCAL skips.

LongBench-v2 seed 1 controls (503 each): inherited Yuhan V31 268/503 (53.28%),
FULL fix51994 dense 247/503 (49.11%), PIECEWISE dense 247/503 (49.11%), and
all-kept FA4 252/503 (50.10%). FULL/PIECEWISE output hashes, token counts,
denoising calls, and canvases match for every item. V31 uses 280.19 calls/problem
and 5,833,185,760 retained GLOBAL rectangles; FULL/PIECEWISE use 324.74 and
41,562,284,640; all-kept uses 292.76 and 36,334,866,240.

The five initial thresholds (0.018, 0.0195, 0.021, 0.0225, 0.024) are complete
on all 30 AIME26 problems at seeds 42/43/44 and the fixed 100-item MATH500
subset, with fresh V31/FULL/PIECEWISE/all-kept controls. V2 0.021 scores 60/90
versus V31 53/90 on AIME, with 278.68 versus 287.51 calls/problem, but 1.4284x
retained GLOBAL work. Its paired 30-problem bootstrap interval for accuracy
delta is [-2.22, +17.78] pp. On MATH500, V2 0.021 and 0.0225 both score 95/100,
matching V31; 0.0225 uses 59.79 versus 62.02 calls/problem and 0.9803x work.
These are exploratory evaluated-panel results, not held-out confirmation.

Sanitized tables: campaign `summary.md`, `curve.csv`, `phase_accounting.csv`,
`paired_comparisons.csv`, and `cost_separation.json`. Scope and verification:
`scope_amendment_controls_only_20261014.json`, `controls_complete.json`,
`PAUSED_USER_REQUEST.json`, `receipts/controls_only_verification.json`.
The original protocol, completed shards, and private generations remain intact.
Clean timing remains paused; audit wall time is not clean latency.

Done: the authorized controls-only scope and initial short-workload grid.
Running: none. Pending: five initial LongBench V2 thresholds, then the two
finer thresholds across all three workloads. No shared optimal threshold is
selected, and no whole-campaign `final_complete.json` is present.

## Independent GLOBAL value selectors — 2026-10-09 audit result and timing pause

The user stopped clean timing after 419 of 4,024 clean records. The partial
`longbench/target_no_exact/attempt002` attempt is preserved; completed shards
remain reusable and the active `current_v31_control/shard01/attempt001` has no
completion marker, so a resume creates a new leaf attempt instead of reusing
partial rows. The stop is recorded in
`longbench/target_no_exact/attempt002/timing_stop_20261009.json`. No clean
latency or end-to-end conclusion is reported.

The eight-arm instrumented audit is complete and officially scored on all 503
LongBench-v2 seed-1 cells per arm. Current V31 control scored 268/503 (53.3%).
V2 scored 266/503 (52.9%), V3a 253/503 (50.3%), V1 247/503 (49.1%), and batch8
242/503 (48.1%). Native FULL and PIECEWISE each scored 247/503; all-kept FA4
scored 252/503. No value-aware arm exceeded the control. Audit GLOBAL sparsity
was 80.04% (V1), 84.11% (V2), 83.08% (V3a), and84.97% (batch8); LOCAL sparsity
was zero. Cluster intervals are descriptive and do not establish
noninferiority. The sanitized report is
`results/v31_value_selectors_20261008/reports/audit_scoring_no_exact_attempt002/`.

Exact greedy remains excluded from future generation; its completed 128-cell
diagnostic is retained. RULER and HumanEval remain blocked on their frozen
manifests and schedules. No whole-study completion marker is created.

## Independent GLOBAL value selectors — 2026-10-08

Coordinator correction: a JSON-list versus Python-tuple comparison prevented
same-stage coordinator restarts. The corrected entrypoint is
`scripts/v31_value_longbench_scope_continue_attempt002.py`;10 focused CPU
tests pass, including preservation of existing config bytes across restarts.
Execution attempt005 freezes this metadata-only correction and references
both completed predecessor audit families. Attempt002 starts after the current
V2 shard03 worker finishes; the old queue is held, without stopping that worker.
All17 generation sources and the eight-arm policy remain unchanged. Completed
shards are validated and referenced in place; no completed generation repeats.

Confirmed user scope amendment: drop future exact-greedy generation and fresh
full-context exact-greedy offline recomputation. Retain its completed128-cell
audit and small mathematical reference/tests as diagnostics. Eight remaining
arms continue under `protocol_execution_attempt004_no_exact_20261008.json`
and `scope_amendment_no_exact_attempt001.json`. The original nine-arm family
is preserved as an incomplete predecessor. All17 generation source hashes,
thresholds, sampler, reuse, consumer and native-order schedules are unchanged.
Thirteen completed nonexact audit shards (1,664 cells) passed identity validation
for reuse; remaining work is2,360 audit and4,024 clean cells. New families are
`longbench/audit_no_exact/attempt001` and `longbench/target_no_exact/attempt001`.
Nine continuation tests pass. Verified generation commit `44674c3a`; the scope
commit adds orchestration/reporting only. No exact-greedy shard02 was launched.

User amendment, 2026-10-08: accept V1 trial004 at threshold
`0.027000000000000003` and80.250158% GLOBAL sparsity for the first
effectiveness experiment. Exact sparsity matching is no longer required.
The completed original64-cell control measures83.459100%. The finer search
was stopped during trial006 (26/64 cells); every prior attempt is retained.
V2 completed its one64-cell development audit at the same threshold,
achieving84.529368% GLOBAL sparsity with zero timed captures/validation errors.
There is no further threshold search. Target scope, controls, native decoding,
budgets and separate full503-cell audit/clean passes remain unchanged.
The new execution freeze is `protocol_execution_attempt003_20261008.json`,
with the user instruction recorded in
`longbench/first_experiment/attempt001/protocol_amendment.json`.
Report realized sparsity differences; do not call this a matched-sparsity
comparison. Selector, runner and consumer source hashes are unchanged.

Verified source `01f37fe33d4ad8a4f11ef4a4d5066360c96c49ab`, branch
`value-aware_cross-step-reuse_v2`, study `results/v31_value_selectors_20261008/`.
V1/V2, singleton deletion, exact cumulative greedy and separately named batch8
were derived independently from the requested formulas. Yuhan's inherited
reuse lifecycle and later FA4 consumer are preserved. Junyu's prior Gaussian32
and C_gate families remain distinct from these new integrations.

Done: 63 focused H100 tests (42 CPU passes with21 CUDA skips), including
online mass semantics, direct masked-attention oracles, row support, GQA,
bounded RMS above128K, scratch nonaliasing, inherited clocks, and bitwise paged
consumer parity with GPU counters enabled/disabled. All nine arms passed the
one-cell original-S1 model gate at source `d63d8b1e`, official scoring binding,
zero timed CUDA captures, and receipt validation. These are qualification
receipts, not target accuracy or clean latency results. Exact greedy is costly.
The failed V2 whole-sequence-RMS warm-up and preliminary attempts are retained.

The updated source separates clean timing from complete target audits, records
actual denoising graph modes, and counts native dense/LOCAL geometry without
changing their consumers. All three final instrumentation model gates passed at `01f37fe3`: every native
decode call used FULL, every control call used PIECEWISE, and clean all-kept
removed GPU counters. All three match their earlier outputs and trajectories
exactly. Done: original64-cell control and both accepted online development audits.
Next/running: separate503-cell clean and audit passes for every arm.
Four native-order shards use identical first-cell warm-ups and a frozen rotated
arm order; completed shards survive restart, failed workers receive new attempts.
The preceding exact-match execution freeze (attempt002) is retained and
superseded by the user-authorized first-experiment amendment above.

The exact original S1 schedule is32 development items at seeds1,2; its historical
SHA matches. The15-item preliminary control (76.45235% GLOBAL sparsity) is
excluded from calibration because11 items belong to the original holdout.
`protocol_original_s1_20261008.json` and the supersession receipt preserve that
mistake. Target evaluation retains all503 official seed-1 items, with the
original160/343 split and332-item sensitivity subset. This historically examined
pool does not provide a fresh-confirmation claim. Online thresholds are frozen
by the first-experiment amendment; completed development results and source
identity proof are in `longbench/first_experiment/attempt001/`.
Exact RULER v33 and HumanEval manifests/cell schedules remain unavailable; no
replacement prompts or seeds are generated. No complete target panel, accuracy
improvement, end-to-end gain, or study completion marker exists.

## V31 GLOBAL + LOCAL AIME26 run — 2026-10-06

The complete 30-problem × seeds 42/43/44 panel is under
`results/v31_20261006_aime_global_local/summary.md`. Dense and MAGE + LOCAL
records are complete (90 cells per arm), scored 51/90 for both arms. The
1728-token GLOBAL budget realizes 45.90% physical GLOBAL sparsity. The
512-token LOCAL budget realizes 25.33% over all LOCAL calls (32.81% on
sparse-only LOCAL calls), and 33.41% combined attention-work sparsity.
End-to-end mean is 5.9326 s dense vs 7.1250 s sparse (0.833x speedup);
decode-only is 5.9127 s vs 7.1055 s (0.832x).

The clean 50-sample H100 qualification found dense local FA4 at 0.0531 ms
and best tested sparse local FA4 at 0.0701 ms at prefix 8192 (0.757x), so
LOCAL sparse has no actual kernel speedup at the requested budget. Do not
headline a local speed gain. The installed FlashInfer alternative could not
JIT-build because its nvcc command uses unsupported `--compress-mode=size`.
The full result is a verified negative for this local kernel path.

Source and runner changes are on the current branch; CPU qualification is
21 passed. The raw attempt directory is private and ignored by Git.

## LOCAL compact consumer qualification — 2026-10-06

The named `local_compact_triton_q64` consumer is implemented in
`experiments/numerical_qk_reuse/v31_local_kernel.py` and selected by
`LOCAL_KERNEL=compact_triton` (the default when LOCAL routing is enabled).
It packs the existing Q128 selector map into Q64 tile lists and runs the
short `(1023, 1023)` window directly over native paged K/V. `LOCAL_KERNEL=fa4`
retains the previous direct FA4 path.

The final-source qualification is under
`results/v31_20261006_local_kernel_opt/attempt002/`. With a 512-token budget,
the compact consumer is 1.30x, 1.10x, and 1.25x the dense FA4 call at prefixes
187, 3500, and 8192, respectively. Its maximum absolute difference from the
old FA4 sparse consumer is 0.001953125. These are clean held-map kernel
measurements, not end-to-end or accuracy results. The AIME26 panel above is
unchanged; a fresh panel is needed to establish total attention and request
time after this integration. Verified commit: `121535d9`.

## V31 status (2026-10-03 23:20 UTC−5) — read this first

- **Machines:** dllm (149.165.159.64) is retired and can be shut down by the user; it is idle.
  - Its unique data is backed up to dlm2:`/home/exouser/dyh/backup_dllm_20261004/` (four `.tar.zst` archives,
    every entry and byte count verified; the README has the sha256 values and the list of skipped rebuildable items:
    models, envs, caches, HF text).
  - Private RULER gold, the pool and the v31 records are also at local `E:/dlm/v31_private/backup_dllm/`.
  - RULER scoring now runs on mpk (`/media/volume/dllm-1/dyh/ruler_scoring`, ljy_dlm env, read only). It reproduces
    dllm's panel t scores exactly.
- **Accounting fix (78644966f):** the method's legacy `kept_prefix_fraction` counted its bootstrap dense call as
  kept. Use `sparse_kept_prefix_fraction` and `global_prefix_work_fraction` (exact from 2026-10-04 on; older
  records are reconstructed by `scripts/v31_ruler_compare.py`).
- **RULER at matched compute** (v31 pool, 174 cells; doc section "Correction: realized-sparsity accounting"):
  - m2c k12 mass reaches 138/174 at 0.43 of dense GLOBAL work. Dense scores 140; MAGE k=6144 at the same work
    scores 130 (8 / 0 discordant, p = 0.008).
  - MAGE needs 0.58–0.84 of dense work for 136–141.
  - This is exploratory (adaptive reuse of cells). It is being confirmed on a held-out pool.
- **Panel w (pre-registered, held-out RULER v32, 390 cells): primary NOT confirmed.**
  - m2c k12 mass 310 vs MAGE k=6144 308 at matched work 0.44 (p = 0.83). The exploratory 8 / 0 was a winner's curse.
  - Dense FULL = dense PIECEWISE on every cell, so RULER correctness has no trajectory noise.
  - All sparse arms lose to dense only through cwe (aggregation); without cwe they are within 6 / 360 of dense.
- **Exploratory queue (mpk + dlm2, code 44dd964df after a second audit):**
  - x: selection-granularity ladder (`MAGE_GRAN`, `MAGE_FRAC`) plus accuracy–compute curve points;
  - y: pooled residual (`RESIDUAL=centroid`) on both arms;
  - z: dropped-mass guard (`DROP_GUARD`) on both arms, plus the B (adapter overhead) and E (query drift)
    diagnostics on LongBench 64K;
  - l128: LongBench-v2 128K scaling (new pool `lb_long_v31_128k`, 24 natural-length items, seeds 1–3).
- Winners need a fresh pre-registered confirmation (RULER v33 plus LongBench seeds).

## V31 update (2026-10-03 17:05 UTC−5; branch `research/vllm-paired-20261003`) — read this first

- **Dense baseline:** vLLM 0.30.0 default (FULL) + the exact upstream fix of
  [PR #51994](https://github.com/vllm-project/vllm/pull/51994) (`FIX_51994=1`), seed-paired. The unfixed FULL default
  froze DiffusionGemma's causal / bidirectional mask (19–28% more forwards). Details:
  `docs/V31_BASELINE_ROOT_CAUSE_20261003.md`.
- **Efficiency switches** (opt-in, formulas unchanged, all unit-tested on GPU):
  - `LOGIT_STATS=fused`: C-gate hook, −4–5% per forward;
  - `DP_BUILD=chunked`: dense-prefix build 4–7× faster;
  - `OBSERVE=fa4`: FA4 in-kernel tile log-mass, observation at dense cost for compact mu;
  - `KV_COPY=triton` / `MERGE=triton`;
  - `MAGE_SELECT=fa4`: fair MAGE selection.
  - Overlay7 is the deployed set. Kernel bench: `results/v31_20261003/kernels/`.
- **Scored frontier** (`results/v31_20261003/panels/frontier_all_arms_vs_fixed_default.md`, 48 cells per length):
  - Accuracy is kept everywhere except MAGE k=1024 at 32K.
  - Best per forward: MAGE k=4096 0.84, m2c 0.88, main 0.91 at 64K. No W ratio is significant.
  - The C gate keeps N/C at 0.99–1.03; MAGE is at 1.09–1.30.
  - 96K: m2c S/N 0.83 but N/C 1.19; exact-mu arms OOM at MEM 0.92.
- **Honest status:** with the same efficient execution, the fair MAGE port is at least as good as the method per forward
  and end to end. Panel k (running, ~23:00 UTC) tests selection quality at a fixed budget:
  - keep 12% / 5%;
  - risk vs mass ranking;
  - with and without the C gate.
- **Prior art to cite:** SparseD (ICLR 2026, fixed steps), MAGE, LoSA, PulseCol, SeerAttention (in-kernel block stats).
- **LLaDA2.1-mini:**
  - Subagent branch `research/llada21-sparse-port-20261003`. CPU side is done; 18 tests pass.
  - The S1 GPU step failed because SGLang's breakable CUDA graph rejects `LogitsProcessorOutput`. The subagent is
    moving S1 to eager, gated on panel k.
  - Stray `~/.cache/sglang` on dlm2 (jit log and empty dirs from 10:45 UTC) is reported to the user for removal.

## Paused by user after short-suite completion — 2026-10-03 04:40 (UTC-5)

AIME32/32 and HumanEval32/32 completed generation, unscored. LongBench11/32
complete; b2_native interrupted in warm-up (0 timed rows), 20 workers unstarted.
All 75 closed workers succeeded. Three GPUs confirmed idle; all six local
follow-up/scoring coordinators stopped. NO automatic resume. Older queue
armed/active fields are preserved historical snapshots, not current liveness.

Published 6,857 sanitized request rows, per-worker accounting, effective_method
and numeric counters; 0 timed CUDA captures. Private originals and completion
files backed up locally and retained remotely. Evidence/resume instructions:
results/v30_20261003/pause_after_short001. Closed GPU seconds46574.813729;
interrupted-worker age643.62s recorded separately as approximate reservation.
Three exporter privacy/format tests passed. No new score or speed conclusion.

On explicit resume, verify pins and reuse completed workers; rerun interrupted
and unstarted workers in new directories, form a new complete family, then
strictly score. Do not simply restart original supervisors/frozen queues.

## Independent Junyu vLLM adapter checkpoint — 2026-10-03 04:13 (UTC-5)

User-facing concise status: [V30_WORKING_STATUS_20261003.md](docs/V30_WORKING_STATUS_20261003.md).
Added separate no-M3 GLOBAL adapter source: bare peer dense, projected all-kept,
fresh value-only, previous-confidence and previous-temporal variants. Official
FA4 remains the external dense reference; the peer consumer is explicitly named.
Ten CPU tests passed, no skips/CUDA initialization, 0 GPU seconds. Per-case
evidence/source hashes: results/v30_20261003/standalone_cpu002. Real peer CUDA,
paged-KV numerical qualification, finite policy binding and E2E runner remain
pending; this adapter is NOT armed. Do not mistake earlier M3 sensitivity or
original peer kernel queues for its execution. Current peer SHA remains b890ff494;
uniform attained policy JSON absent, README zero is a placeholder. Public old
RULER8K policies may only be separately labeled transfer candidates.

Read-only 04:09 formal snapshot: LB10/32, AIME28/32, HumanEval29/32; 67 closed,
0 failed, 41710.304596 closed GPU seconds. Earlier frozen queues unchanged.

## V30 follow-up queue armed — 2026-10-03 03:38 (UTC-5)

The new continuation is actually armed on94134a91b, phase waiting_prior_queues,
0newGPU seconds. All three own-host campaign003 CPU preparations passed, with
nine full-inventory sensitivity bindings and eight dense diagnostic bindings;
CUDA uninitialized. Source CPU tests33passed; private queue/payload guards6;
remote sensitivity/config/adapter regressions26. Earlier source freezes and
running worker deployments are unchanged. Receipt:
results/v30_20261003/campaign_queue001/status.json.

After original formal strict scores, original component/dense/engineering work,
and peer29-case qualification finish, run32fresh-engine dense diagnostics,
then60sensitivity pipeline qualification workers and nine complete strict CPU
scores. No automatic formal launch or quality/speed claim. Full eight-seed
specs exist for59LongBench,30AIME,164HumanEval questions per mode. Raw first
logits/canvas/RNG traces and hashes stay private; sanitized phase/count/graph
traces and boolean comparisons are retained. The first sampled state only
locates an initial difference; it cannot rule out a later divergence.

Original formal snapshot: longbench 8/32, aime 25/32, humaneval 25/32;
zero closed-worker failures. GPU resource seconds per suite remain in the
receipt; active worker spans are not yet included. Diagnosis is pending.

Operational continuation: private campaign_queue001.py/PID file, inputs in
prepare_*_003, scorer campaign_score001.py. Do not edit these now-pinned helper
files; a correction requires a new queue/run. Inspect status, preserve failures,
then review first-divergence comparisons and all nine strict qualifications
before choosing the matched engineering baseline for full confirmation.

## V30 configuration qualification and final shape guard — 2026-10-03 03:33 (UTC-5)

All three hosts successfully CPU-froze three sensitivity bindings each and dllm
also froze eight diagnostic bindings at26f3f03b6; CUDA stayed uninitialized.
No GPU execution. These unused campaign002 bindings are retained and superseded
by the next source freeze adding a pre-routing confidence geometry check.
A within-canvas Q-size change now fails before sparse selection; a new canvas
may change Q normally. Updated CPU regression26/26passed, no skips,78stages
CUDA-uninitialized,0GPU seconds. Per-case receipts and source pins:
results/v30_20261003/sensitivity_cpu002. New immutable deployment follows.

The prepared private continuation has32dense diagnostic workers and60pipeline
qualification workers (three modes x four arms x five datasets), then nine
complete strict CPU scores. Full eight-seed specs are committed; qualification
is one longest input/dataset, one warm+one timed and is NOT a quality/speed claim.
It waits for original formal strict scores, earlier component/dense/engineering
queues, and the29-case peer kernel qualification. It has six local guard/payload
tests but is NOT armed at this commit. No frozen prior queue is modified.

## V30 source-freeze guard correction — 2026-10-03 03:21 (UTC-5)

First CPU-only preparation on dlm2 stopped before GPU: the original parent
provenance also pins v21.py, so a byte-identical parent rebind correctly rejected
the reviewed wrapper change. Preserve failed campaign001. New config migration
now verifies every old pin, explicitly allows only reviewed v21.py/adapter.py
changes at any nesting, keeps all other dependencies byte-identical, and asserts
all mathematical fields unchanged except the named sensitivity. Two CPU tests
cover nested fingerprints, old-byte drift, unreviewed kernels and basename
spoofing. New immutable preparation is pending; no GPU was started.

## Dense divergence and M3 query-weight ports — 2026-10-03 03:16 (UTC-5)

Root reviewed installed vLLM sampling and adapter code. Native-hook prepare
performs a GPU-to-CPU metadata stack.tolist() each forward; no-hook dense does
not. The official compiled sampler draws from CUDA RNG without a request-local
generator argument. These facts do NOT prove the cause of divergent steps.
The new independent sync-only arm isolates the metadata read. Separate invasive
first-sample protocols retain initial RNG/canvas and first-sample input/output
privately; traces change synchronization and cannot establish timing gains.
Four arms, two engine seeds and two fresh-engine repeats per protocol (32
engines across sync-only/trace protocols); original V29 queues remain pinned.
New diagnostics have CPU tests, but are NOT deployed/armed in this commit.

Two named query-weight variants now have vLLM code: unit_v30 and confidence_v30
(previous completed call's processed p_top, 1+3*sqrt(1-p_top); first call fully
protected). This ports the confidence prior, NOT Junyu's C_gate or fresh
value-aware router. Preserve M3 DP/R6/A64/Q128/carry0 and torch copy/merge.
C_gate remains rejected in vLLM because the actual accepted mask is unavailable.
All three modes have new full-inventory eight-seed specs for LongBench (59),
AIME (30), HumanEval (164). Qualification/freeze/deploy/launch remains pending;
no variant GPU or E2E performance result exists. Short-task accuracy is required.

Remote CPU regression: 25 passed, no skips, CUDA uninitialized, 0 GPU seconds.
Per-case evidence: results/v30_20261003/sensitivity_cpu001. Local diagnostic,
privacy-comparator and spec/receipt tests: 12 passed. Existing adapter guard,
lifecycle and merge tests also passed. Last direct GPU check found one active
original worker on each of dllm/dlm2/mpk; no new GPU launch. Verified parent:
ed711c8b4afd5bf93a457f03bfc5714a5b36dcb9. Do not mislabel the new source/config freeze as a byte-identical rebind.

## Peer kernel GPU qualification armed — 2026-10-03 02:43 (UTC-5)

The29-case peer C ABI acceptance queue is armed on sourcee2ec0ae4b, currently
waiting for all original formal strict scores. Prepared source/kernel bytes
and pinned SM90 were checked remotely; no GPU was started. It then requires two
idle checks and an exclusive own worker lock on dlm2. Launch is single-attempt;
unknown transport outcomes are preserved, never automatically relaunched.
Every frozen case must pass; skips/duplicates/wrong parameter counts fail.
Per-test receipts and outer reservation seconds are retained. No automatic
ATen/model/E2E rollout or public performance claim follows a passing kernel test.
See results/v30_20261003/peer_gpu_queue001/status.json. Original dllm component,
dense-equivalence and engineering queues retain their existing order and pins.
Formal snapshot:LongBench6/32,AIME18/32,HumanEval18/32,zero closed-worker failures;
these counts are operational progress, not partial scientific results.

## Peer build and bounded regroup screen — 2026-10-03 02:37 (UTC-5)

Root implemented the isolated build, ABI guard fix and GLOBAL selector wrapper.
Junyu b890ff494 CUDA source compiled successfully with own nvcc13.0.88 and
NVIDIA TensorRT-LLM headers796584295. Peer default flags all remain false;
fast-SFU/inline variants are not silently substituted. C++/CUDA source unchanged.
Only the Python debug buffer check now accepts both ABI3 and ABI4, preserving
shape/dtype/device/contiguity checks. Complete chosen header trees are privately
hashed; public receipt, source hashes and29.6KB compiler log are in
results/v30_20261003/junyu_build002. Preparation001 failed before compilation
on the archive root directory entry; it is retained, with0GPU seconds.
Compiler warnings include WGMMA serialization and register spills; they do not
establish a measured bottleneck. The built kernel has NOT run on GPU yet.

GLOBAL-only scope is implemented in peer_global_scope.py using a narrowed
adapter module selector, leaving LOCAL untagged and native call eligibility
unchanged. Four CPU tests cover exact module identities, pass-through arguments,
result identity, scope rejection and cleanup. ABI/build guards add three tests.
This is an HF peer-reproduction component, not a vLLM port or model parity proof.
Twenty-nine original peer kernel acceptance cases collected successfully with
CUDA hidden. Their new frozen spec rejects skips and changed parameter counts;
three queue-contract tests pass. GPU execution will follow the original formal
strict scoring barrier on idle dlm2; it is not armed in this source-freeze commit.
A matched ATen bridge and complete model/scale/scope qualification remain pending.

New independent regroup_key6 CPU prototype samples six fixed support bits,
stably groups inside each head/Q128, rebuilds exact unions, and accepts only
blocks with non-worsening total/max alias2 tile work. Five tests cover coverage,
bijection, ties, nonnested equal-count supports and adversarial/random supports.
Executed all144existing held-inventory snapshots:603/4608blocks accepted,
12.1179%rows moved, aggregate tile ratio0.997058, load-proxy sum ratio0.996582.
CPU construction median1.774874ms (range1.045137–3.961188), excluding loading.
These are prefix-only development proxies, NOT GPU/request gains. Improvement
is too small to justify claiming that row movement/build costs are covered.
Preserve raw anonymous per-snapshot values in results/v30_20261003/regroup_key_cpu001.
Haowei document snapshot pins6f7279c16 and is explicitly attributed.

## V30 cooperative campaign active — 2026-10-03 02:17 (UTC-5)

Branch `research/cooperative-sparsity-20261003` starts from verified V29
`035b70c3f`. User authorizes attributed peer-document snapshots and isolated
execution; root owns algorithm/fairness review. Peer branches stay read-only.
See docs/V30_COOPERATIVE_CAMPAIGN_20261003.md.

Correction: profiled singleton32K cannot establish that main is slower at64K/96K.
Closed V28 preview main/native S/N ratios are0.902307 and0.864398; N ratios
1.197263 and0.955624; W ratios1.084097 and0.849983. Each bin has only two
questions, so these are preview point estimates. V18 controls have different
warm/request inventories; its four repeats are two seeds times two repeats.
Full accounting, numeric tables and five CPU tests are committed under
results/v30_20261003/closed_length_accounting001. Physical density was not
recorded in these requests; high HF sparsity is not evidence for their density.

Junyu b890ff494 docs copied with attribution and redaction. Original peer CPU
formula tests actually executed:31passed, no CUDA initialization, GPU seconds0;
per-test receipt in results/v30_20261003/junyu_cpu001. Kernel/E2E remains pending.
ABI4 debug guard defect needs an isolated patch before affected qualification.
Peer reproduction design is explicitly a draft, not launched or frozen.

Formal workers continue on their original sources and eight seeds. The previous
completion monitor failed on a read-only SSH timeout, not a GPU worker failure.
New completion002 retries only read-only transient transport errors. Components003,
dense003 and engineering003 are armed after strict formal scoring in that order;
new directories preserve failed originals. No scientific settings or deployments
were changed. Snapshot and source pins:results/v30_20261003/queue_recovery003/status.json.
Successor CPU checks passed28/26/23/35. Counts at snapshot are operational status,
not partial performance results. Three GPUs remain reserved for formal workers.

Next: isolate peer ABI/toolchain fixes and GLOBAL-only routing tests; compile
without touching shared environments; execute numerical qualification only on
an idle GPU. Await frozen dense12-engine diagnostic before attributing the large
dense trajectory discrepancy. New regroup candidates must include construction,
movement and restoration costs against the same optimized natural-order consumer.


## Additional peer kernel and timing boundaries

The peer kernel advances through KV tiles sequentially with per-tile cluster
votes (value_direction.cu:306–316,404–416,571–578). Its split variant separates
router/PV roles across CTAs (:623–666); this is not independent KV-range
splitting followed by an LSE merge. validate.py:63–83 measures graph replay,
excluding ordinary Python dispatch and the host-side TMA descriptor construction
in value_direction.cu:754–758. Cached-sketch component timing is not dynamic
request latency. All locations refer to the audited b890ff494 peer ref.

A cooperation candidate is register-fed rank32 computation and on-chip running
state (value_direction.cu:359–401): investigate whether our observation/DP
boundary can avoid some intermediate-summary materialization. Our all-dense-prefix
risk dependencies differ from the peer retained-state router. Preserve our
mathematics and independently qualify any experiment; no equivalence, port,
new variant or measured gain is claimed. Running queues remain unchanged.

## Junyu newly published implementation audited (2026-10-03 01:39 (UTC-5))

Read-only peer pin b890ff49488474c5d476df44019597dc045a5969 supersedes the
previous859c0c8fc publication boundary. All15 missing linked implementation/test
targets and the named report test are now present;118 changed Python files
parse, with no peer code import/test/build/GPU execution. New diff has127files
and no results changes. No peer branch merge, source absorption or modification.
See docs/JUNYU_VALUE_AWARE_CODE_REVIEW_20261003.md and the numeric publication
receipt results/v29_20261002/junyu_publication_update001/audit.json.

Confirmed static defect: ABI4 kernel is rejected by the ABI3-only debug_scores
guard used in same-logit qualification/tests. Ordinary no-debug calls are not
implicated by that check. Historical dense cache reuse has incomplete protocol
identity validation; this is a code risk, not proof that prior outcomes are wrong.
Peer kernel physically skips full PV but still computes current QK/rank32 risk;
its SDPA native adapter is not our vLLM/FA4 baseline. New C_gate agrees with our
P17 port mathematically at matched parameters, while complete routing systems
differ. P17 remains configuration-specific; current vLLM adapter still rejects
C_gate pending accepted-mask lifecycle support. Treat integration as a cited
cooperation candidate requiring separate qualification/calibration, not a speed
or accuracy result. Current formal deployments and follow-up queues unchanged.

## Dense diagnostic and performance follow-ups rearmed (2026-10-03 01:26 (UTC-5))

The first component coordinator failed during a local Windows atomic status
replacement (PermissionError), before deployment or GPU launch. Engineering
stopped at its dependency gate; the first dense coordinator failed check-only.
All original scripts, plans, statuses and failed evidence are preserved.
Successor002 coordinators use new local/remote directories and bounded retry
for transient status-file replacement contention, with retry/exhaustion tests.
All three successor queues are armed and waiting; no new GPU evidence exists.
See results/v29_20261002/queue_recovery002/status.json for sanitized receipts.

Order remains original formal generation and strict CPU scores, then two
component jobs, then12 fresh-engine dense diagnostic workers, then only the
engineering fusion qualification and its strict scores. Component/engineering
science stays at1342ec0b1; dense diagnostic source isbdd59ee97. No current formal
deployment or scientific protocol changed. Public diagnostic CPU tests:21;
private successor tests: components26, dense23, engineering35.
Only source/status evidence is committed here, not hypothetical GPU results.

## Dense reproducibility diagnostic frozen; engineering queue armed (2026-10-03 01:16 (UTC-5))

New public worker/specs: scripts/v29_dense_reference_diag.py and three
v29_dense_reference_diag_* specs. Same original32K index0, two engine seeds
28001/28002, two fresh engines per seed/condition,12workers. Conditions are
default dense, PIECEWISE no-hook dense and PIECEWISE native-hook. Preserve the
original sampler; read only default-device CUDA-generator state at existing
request boundaries, retain fingerprints privately, publish only comparisons.
Record actual graph modes per execution phase, warm and timed N/C/P/output
length, and original counts/JIT receipts. No new per-step synchronization or
profiler is added; boundary instrumentation is diagnostic, never formal W.
Twenty-one public CPU tests pass. Read-only actual cost003 spec comparison
confirms exact equality with all three public protocols after make_spec; old
input, method and deployment are unchanged. The private12worker coordinator
passes20CPU toys and honors the frozen block/repeat/variant launch order.
It is not armed yet in this source-freeze commit. GPU validation remains pending.
See docs/V29_DENSE_REFERENCE_DIAG_20261003.md.

Engineering fusion qualification is now armed after30private CPU tests. It
waits three closed predecessors: original formal generation+strict scoring,
two component jobs, then the complete12worker dense diagnostic. It will run
only40warm+40timed qualification requests and strict score all six families;
no full variant panel or automatic public claims. Its source remains1342ec0b1.
Component source also remains1342ec0b1. No current formal deployment changes.

New telemetry note distinguishes sparse-path execution from unknown per-tile
keep fractions, and documents observation storage: exact32K prefix geometry
needs268MiB summary storage per GLOBAL layer (FP32z/mu32+int8flags),1340MiB for
five layers, excluding DP/output/allocator costs. This is capacity arithmetic,
not measured traffic or causal latency. Original003 summary_peak_bytes is
1569751040. QK sharing does not make statistics storage/DP/full output free.
See results/v29_20261002/dense_native_accounting001/TELEMETRY_LIMITATION.md.

## Dense/native accounting correction and component queue (2026-10-03 00:57 (UTC-5))
Source-audit supplement: docs/V29_DENSE_NATIVE_AUDIT_20261003.md documents the
actual installed vLLM sampler and runtime dispatcher. Native forwards the original
attention arguments and sampler result unchanged; six CPU wrapper-contract tests
pass. This does not rule out GPU execution, graph, hook or RNG bugs.002/003 inputs
and core source bytes match, while profiler instrumentation differs. Official
sampling uses global GPU random draws without a supplied request generator; no
saved RNG boundary state identifies the first divergence. Default initialization
FULL_AND_PIECEWISE is not evidence of each forward's actual graph mode. A separate
three-condition graph/RNG diagnostic is being implemented; no new GPU validation.


The public raw002/003 records were re-tabulated by
scripts/v29_compare_dense_diagnostics.py into
results/v29_20261002/dense_native_accounting001/ (8request rows,27event scopes).
These are original profiled singleton durations, explicitly excluded from formal
performance claims.003 includes PIECEWISE dense without adapter hooks: N374,
output4761,profiled S/N30.029ms. Same-mode native-hook has N99,output2107,
S/N32.657ms; main has N115,output2006,S/N33.248ms. Thus003 alone has slower
main amortized S/N, despite its lower GLOBAL span/N. Different trajectory and
instrumentation prevent causal kernel/request claims. The intermediate no-hook
control is missing from the formal panel, not from all previous diagnostics.

The native374-to99 change between002/003 remains unexplained. Do not dismiss it
as seed noise or assume PIECEWISE explains a same-PIECEWISE discrepancy. Warm
request N/output length and sampling RNG state were not published, so the new
table marks them unknown. Equivalent dense math with identical random inputs
and deterministic execution should reproduce; current engine-seed labels alone
do not establish those conditions. Investigate graph dispatch, hooks, sampling
state and first numerical divergence in a separately frozen diagnostic.

Correct a small old narrative transcription error without altering original
artifacts: raw native LOCAL639.6247041076422ms/99=6.460856ms/N, not6.461866.
All nested/side-stream leaf spans remain non-additive; no fake wall breakdown.

The two frozen component jobs are now armed on source1342ec0b193a929295f08964c132aee96c28c5a1,
waiting for all current formal generation and strict serial CPU scores before
any remote deployment/GPU launch.21 private queue tests passed; own-directory,
registered GPU/idleness, source, full numerical-oracle, every raw timed sample,
zero JIT/capture and failure/resource preservation gates are enforced. No new
component GPU result exists yet. The real-model fusion queue is still being
prepared; no source/binding/run of the current formal campaign is changed.

## Performance follow-ups and Junyu source audit (2026-10-03 00:44 (UTC-5))

The new same-state cost benchmark, raw component timing helper and sparse-cycle
Q movement prototype are CPU-qualified, not GPU-qualified.47 focused public CPU
tests pass (15 cycle,12 homogeneous,5 timing,15 engineering specs). Frozen public
protocols and six legacy/fused real-model qualification specs are committed with
the source. No new model/request gain is claimed. Component samples retain every
arm/repetition/order and host/event duration; no Chrome timeline is fabricated.
The official JIT monitor must activate before FA4/consumer imports, numerical
oracles precede warm timing, and all monitored timed JIT/capture deltas must be0.
See docs/V29_PERFORMANCE_NEXT_20261003.md and the new public specs.

Junyu ljy/value_aware was reviewed read-only at859c0c8fc2a4509a148a3270915f79961e565dee.
Its latest three commits only change READMEs; the newer Hopper/C_gate sources and
tests linked there are absent from that ref. Historical current-QK retained-state
routing is distinct from our dense-prefix surrogate and temporal reuse. Its old
quality/budget/backend results do not establish performance against vLLM/FA4.
The documented C_gate is a cooperation candidate, not a verified port or new
contribution of this branch. See docs/JUNYU_VALUE_AWARE_REVIEW_20261003.md.

The user's dense/native equivalence challenge requires a separate audit. Native
hooks currently call original FlashAttentionImpl.forward, but graph mode/hook and
RNG-trajectory equivalence are not proved by that fact. V18b warmed59 questions
for dense/main and only12 for the control subset, without per-request reseeding;
matched labels were not matched random states. Preserve its measurements but do
not causally attribute default/native W or N differences to PIECEWISE, sparse
quality, or seed noise alone. V29 already uses identical full warm inventories
for all arms; more seeds still do not establish graph/hook equivalence.

Current formal panels remain immutable and running. Closed workers at this
snapshot: LB1/32,AIME3/32,HE4/32; no reported failures.
Their outer closed-worker GPU seconds are recorded in STATE.current; active
unclosed time is excluded and inner worker times are not added. One-shot strict
completion/scoring is armed (17 CPU tests passed), waits all32/32/32 workers,
then scores HE/LB/AIME serially and exports detailed sanitized evidence for
review. New component and engineering queues are still being qualified; not yet
armed in this commit and no new GPU work overlaps the formal campaign.

## Detailed evidence index and receipt correction (2026-10-03 00:20, UTC-5)

Public evidence navigation: results/v29_20261002/EVIDENCE_INDEX.md, with executed
source commits, saved artifact links and interpretation limits. Both old diagnostic
campaigns saved measurement aggregates/records, not individual Chrome timelines.
Do not reconstruct event timing from their aggregates. The44GPU tests comprise
40BF16 independent FP32-oracle cases and4original TF32x3 STORE/LOAD comparisons.

AIME now also publishes path_execution_receipts.jsonl with actual adapter,
effective-method, KV-layout and method counters. The separate correction explains
the earlier README error: only dense has null receipts; native/allkept/method do
have them. Previously published per-row availability flags were already correct.
Old files and original generation are preserved; strict validation had checked
the real receipts all along. This is an export/documentation correction, not a
method change or new accuracy/speed evidence.

All three formal panels remain in their first full-question worker,0closed and
0failed at00:19 snapshot; active GPU time is not yet closed. Completion/scoring
helper is being CPU-tested before arming; current source/bindings remain frozen.

## Three formal panels launched (2026-10-03 00:12, UTC-5)

All three complete qualifications passed strict scoring and the actual frozen
formal-launch guard. LongBench12/12 and AIME4/4 detailed measurements, per-request
receipts and worker accounting are published under longbench_qualification001/
and aime_qualification002/. HumanEval4/4 detailed evidence was already published.
Wrong, unparsed and capped outputs remain failures; qualification is only pipeline
validation. In particular all four AIME qualification outputs capped/unparsed.
No accuracy or speed conclusion follows from these singleton qualifications.

The three formal panels now run: LongBench59 questions on dllm, AIME30 on dlm2,
HumanEval164 on mpk; each has8 engine seeds29001-29008 and4 arms,32 workers per
suite,8096 timed plus8096 warm requests total. LB/HE source54163f4e7, AIME1931db5a6.
Main stays frozen Q128/alias2 with legacy torch copy/merge and no2K route gate.
All qualification proofs/source pins, GPU identity/idleness and CPU scorer idle
checks passed. Private coordinator17CPU tests pass. mpk launched last; a shared
CPU-scoring barrier remains active until all three strict32/32 inventories close.
No existing source, binding or run directory was changed. Any failed worker stops
its supervisor and requires a new run directory; retain failed-attempt evidence.

Closed qualification reserved GPU seconds: HE672.373426352, LB2413.676399794
(including original interrupted001 outer244.358443453), AIME780.407498523
(including reused dense001239.994346702 exactly once). Together3866.457324669s.
With prior V29 components/diagnostics2262.065190672s, pre-formal closed total is
6128.522515341s. Formal workers are active; their unclosed time is excluded.
Use outer supervisor spans; inner worker times are not additional consumption.

Current new-model status clarified: LLaDA2.1-mini and I-DLM-8B official dense toy
GPU executions have completed. Sparse main/variant adapters on these models are
NOT implemented; CPU event-prototype tests do not qualify GPU integration.
See docs/NEW_MODEL_PORT_AUDIT_V28_20261002.md. Older pending-smoke notes are history.

Next: preserve all formal records, complete strict full-family scoring after the
three-suite barrier, export anonymous per-request numbers/receipts plus paired
geometric means and question-cluster95% intervals. Completion/scoring automation
is being prepared; no automatic interpretation or noninferiority claim.

## HumanEval qualified; trace exporter frozen (2026-10-02 23:51, UTC-5)

HumanEval's full four-arm qualification passes strict54163f4e7 scoring, original
bwrap sandbox, public correct/wrong toys and the actual formal-launch guard.
All four single-question outputs pass official tests; this is pipeline evidence
only, not accuracy noninferiority or speed. Publish detailed numeric requests,
receipts, workers and aggregate tables under humaneval_qualification001/.
Reserved outer GPU time672.373426352s; inner worker663.996s is not additive.
Dlm2 CPU scoring stopped on unavailable OS sandbox; mpk CPU scoring uses the
unchanged isolation after an authorized pinned-gold copy. An independent exporter
integer-key bug was repaired without changing the strict proof or GPU generation.
Formal launch is held until all three suite qualifications/scoring are ready, to
avoid heavy mpk CPU scoring contention during HumanEval formal timing.

LongBench qualification002 has11/12 workers closed without failure, final96K
method running,1992.535591133 closed-worker GPU seconds. Resource correction:
qualification001 outer reserved time is244.358443453s; earlier241.732s is its
inner worker terminal span. Preserve earlier records and use the complete outer
value in current accounting, never add both. A read-only original-source-ID audit
confirms59 distinct questions (24/24/11), with zero overlap between length groups.
Eight seeds remain repeats within question clusters; these are previously used
questions, not a newly held-out question pool. Audit receipt is published.

AIME qualification001 completed dense,239.994346702 outer GPU seconds, then its
launcher stopped at transient post-exit NVML activity. Dense artifact stays valid;
new002 runs only the remaining3arms at the same1931db5a6/input002 binding and merges
the preserved dense by exact byte pins. Four launcher CPU toys cover bounded
stable-idle wait, occupied GPU rejection, timeout and worker failure. Formal pending.

The independent trace wrapper and9 new CPU tests plus16 unchanged-profiler tests
pass. Both wrapper and original profiler must be source-pinned; spec/CLI flags and
ordinal agree; output is a separate wholly new private directory with no overwrite.
Trace export is off by default and occurs after the original request boundary.
No existing GPU deployment is changed, no GPU trace run has occurred, and no trace
is automatically published. See docs/V29_TRACE_EXPORT_20261002.md.

## Detailed evidence published and qualification progress (2026-10-02 23:34, UTC-5)

Publish the actual per-arm profiler outputs, sanitized request measurements and
terminal receipts from both closed diagnostics, not just their conclusions:
results/v29_20261002/cost32k_002/raw/ and cost32k_events003/raw/.
There are24measurement files,80,316uncompressed bytes and28,647bytes of gzip
copies, plus manifests/README. Root independently verified all24 gzip roundtrips,
public artifact digests and private-field/path scans. Full numeric measurements,
counts, method/allocator/layout receipts remain; private identities and data are
removed. No timeline was originally exported, so none is reconstructed. Resource
accounting uses each supervisor's complete reserved span, not inner terminal
clock values. These profiled requests remain excluded from formal speed/quality.

AIME CPU setup passed actual v21 validation and all42Linux tests on both original
mpk and destination dlm2; public preparation receipts and test inventory retained.
Destination frozen1931db5a6 now has a verified AIME001 input binding. An initial
minimal-input transfer stopped at strict byte verification due to Windows CRLF
versus Linux LF serialization (0GPU). New002 transfers original bytes, validates
both the byte pin and parsed30rows, and passes freeze/read_frozen; original001
is preserved. No gold contents were transferred. AIME GPU qualification pending.

HumanEval qualification generation closed4/4 with no failure; strict CPU scoring
and formal proof remain pending. LongBench qualification002 has closed5/12 with
no failures and is running64K native; frozen54163f4e7 unchanged. Its closed-worker
reserved time currently944.897625s; active-worker time remains unclosed. No formal
panel has launched. Preserve the separate previous241.732s idle-guard attempt.


User also requests timely commit/push and reasonably sized traces/measurement
records, not only conclusions. Full diagnostic trace privacy/size audit is
in progress; publish sanitized compressed traces and detailed numerical receipts
where suitable, retaining private originals unchanged.

AIME002 fallback CPU preparation did run on mpk before the latest switch: strict
rebind, actual v21 validation and all42Linux tests passed without CUDA initialization.
No binding, generation input/gold transfer or GPU launch was performed there.
This preserved CPU check does not qualify a full model request.

## User clarified private host transfers (2026-10-02 23:20, UTC-5)

The user explicitly authorizes transfers needed for research between their own
three machines. Private data/configuration/artifacts still must not enter Git
or public outputs. Writes stay inside the user's own dyh directories; chw/ljy
and all other collaborators' files are read-only and must not be deleted or
overwritten. Prior auto-review rejections remain recorded with zero execution;
new attempts must use normal approval review with this updated authorization.

Resume original AIME001 on dlm2 at frozen1931db5a6, with exact-source provenance
mirrors, original byte checks, actual v21 validation and Linux42 tests before
GPU qualification. AIME002 same-machine fallback is retained but not launched.
Gold can remain on its existing scoring host; generation/scorer artifact mirrors
are now explicitly authorized. HumanEval/LongBench qualification continues at
frozen54163f4e7. Formal launch still requires complete scored qualification proof.

## Completed event diagnosis and current qualifications (2026-10-02 23:17, UTC-5)

Diagnostic003 closed all four PIECEWISE arms at source54163f4e7, captures0 and
adapter ordering errors0; reserved1092.569460863946GPU seconds. Complete scope
counts match actual N/C/prefill. Matched native/all-kept/main denoise GLOBAL
span/N is4.494699/4.894036/4.329062ms and LOCAL6.461866/6.618996/6.611120ms.
These instrumented, different-trajectory observations are not paired speed gains.
No-hook dense phase attribution remains unknown. Main's40 fused observations
sum99.534944ms (19.99% of inclusive GLOBAL span), including normal dense output:
this is not incremental observation overhead. DP build40 and route105 match
receipts; side-stream overlap and nested consumer/selector ranges prohibit
adding these scopes as wall time. Full source/caveats:
results/v29_20261002/cost32k_events003/. No new task-quality result.

HumanEval four-arm qualification remains active on mpk. LongBench qualification
001 passed host CPU tests and one dense worker, then stopped at the next idle
check during transient NVML activity; preserve its241.732GPU seconds. New002
qualification on dllm reruns all12 workers at unchanged54163f4e7/source/binding,
with bounded stable-idle checks; any foreign compute process stops the launcher.
No formal panel has launched. Score full qualification before formal work.

Automatic approval review rejected AIME cross-host input transfer, then its
private config/provenance-only subset; both stopped before SSH/transfer,0GPU.
Do not retry those transfers. Prepare same-machine AIME using existing mpk
inputs/config/pins. New immutablev29_aime_confirmation002 spec changes only
name/protocol_id and all8block hosts from dlm2 to mpk; original001 retained.
Seeds/questions/method/arm order/budget/scoring are unchanged. CPU bind and GPU
qualification remain pending. Queue behind current mpk worker, never overlap.

## Expanded qualification and provenance freeze (2026-10-02 23:14, UTC-5)

HumanEval four-arm qualification is running on mpk from frozen54163f4e7,
following33CPU checks, real correct/wrong scorer and bwrap toys, private-cache
and single-idle-GPU checks. LongBench qualification is queued on dllm behind
independent diagnostic003; no formal panel has launched. The four diagnostic
workers closed successfully; complete anonymous event aggregation is pending.
Existing generation sources and bindings remain unchanged.

Explicit external provenance rebinding is CPU-qualified:42tests run,41passed
and1Windows symlink-permission skip. Default behavior is unchanged. Optional
complete mappings require unchanged original bytes in a new own deployment's
.external_sources; method/runtime fields stay fixed. This prepares AIME CPU
deployment without moving gold or executing inherited historical binaries.
Actual v21 validation and all42Linux checks are required before GPU qualification.
See docs/V29_EXTERNAL_PROVENANCE_REBIND_20261002.md. No new speed/quality result.

## GPU correctness passed; event diagnostic active (2026-10-02 22:51, UTC-5)

Fused observation44GPU tests pass on H100, source54163f4e7:40BF16 FP32-oracle
cases plus4original STORE/LOAD tests. Includes actual scale1.0, full V output,
GQA, splits1/2 and boundary tails. Fixed tolerances unchanged; synthetic numeric
qualification, not task accuracy, bit-exactness or speed. Reserved32.737210GPU
seconds. First missing-pytest attempt stopped on CPU (0GPU); second used isolated
runner pytest directory, leaving the qualified vLLM environment unchanged.
Source `results/v29_20261002/fused_observe_bf16_001/`.

Corrected four-PIECEWISE-arm event diagnostic003 is active on dllm, frozen
54163f4e7,16CPU checks passed, idle gate passed. It includes native dense with
no hooks and GLOBAL/LOCAL plus fused observation/DP leaf event spans. Profiler
overhead remains excluded from formal evidence; no breakdown result yet.

LongBench59x8x4 source/binding frozen on dllm, no GPU qualification launched.
First CPU preparation missed an archived provenance spec and stopped (0GPU);
new002directory includes the committed E14 source, all parent input/source
hashes pass, strict rebind passes and full1888timed/1888warm inventory verifies.
Generation-host CPU checks and scorer qualification remain pending. AIME and
HumanEval CPU deployment preparation proceeds on their assigned hosts; no formal
panel launched. No existing run or frozen binding was edited.

## New diagnostic and expanded-panel freeze (2026-10-02 22:45, UTC-5)

Expanded runner/scorer CPU validation passes33tests, including canonical model
snapshot paths, complete scorer-only artifact mirrors, original byte pins,
implicit Q128 defaults, native task contracts and same-host qualification proof.
Committed specs select engine seeds29001-29008, all59LongBench/all30AIME/all164
HumanEval questions and all4arms (8096timed plus8096warm total); suites assigned
dllm/dlm2/mpk respectively. No formal or qualification GPU worker is launched
yet; full qualification and real scorer toys remain required. Main stays Q128,
legacy canvas, torch copy/merge, no2K gate. New code never silently changes it.

Corrected independent profiler has16CPU checks: actual model.layers naming,
copy API wait caveat, optional same-stream event spans and fused-observe/DP-build/
DP-route leaf scopes. New four-engine PIECEWISE diagnostic (dense-nohook/native/
allkept/main) is prepared, not yet launched. Default FULL result remains unknown
for layer breakdown. Timings are diagnostic only, never formal panel evidence.

BF16 observation correctness protocol now covers actual scale1.0 and the prior
scale512**-.5:40BF16 cases plus4original=44. First CPU preflight found no pytest
and stopped before GPU work (0s). A separate own runner dependency directory
now supplies pytest; qualified vLLM environment unchanged. New attempt002 GPU
correctness awaits this source freeze. No tolerance was changed.

V28 complete preview was repaired/scored/pushed on its own branch91db65396.
See `docs/V29_V28_PREVIEW_INTERPRETATION_20261002.md`: Q64 request ratio.94245
against matchedQ128, but S/N1.00516 and seed/length signs vary; six questions
only. Canvas release W1.01228[.99035,1.03470], no supported gain. Main/allkept
W.99576[.91015,1.08942], no demonstrated increment. Keep matched native whose
preview accuracy is43/48 versus main40/48 and Q6441/48. No noninferiority claim.

## Latest audit and diagnostic status (2026-10-02 22:35, UTC-5)

First independent32K diagnostic closed four arms successfully, reserved1081.689752
GPU seconds. Source39e08c521; result `results/v29_20261002/cost32k_002/`.
GLOBAL/LOCAL name classification and partial GPU associations prevent a valid
GPU cost breakdown. Preserve the original diagnostic; fix/test the profiler and
add separately qualified event scopes before repeating. No profile speed claim.

Source audit confirms main fused observation shares one QK pass between complete
V output and rank32 summaries; observation itself is custom Triton, while the
sparse output consumer and native dense use FA4 through different dispatches.
See `docs/V29_BASELINE_CODE_AUDIT_20261002.md`. Main has no2K length gate; short
prompt panels cannot inherit the HF AIME gated-method conclusion. New BF16-mode
oracle protocol adds20cases to4existing CUDA tests, source core unchanged;
GPU correctness execution pending, see `docs/V29_FUSED_OBSERVATION_AUDIT_20261002.md`.

Expanded panel infrastructure remains under CPU review and is not launched.
Separately, V28 generation closed24workers; its CPU scoring stopped on a
snapshot-symlink comparison bug, fixed on that branch7c8c608ed with18CPU tests.
Original generation/bindings are unchanged; repaired CPU rescoring is pending.

## Running diagnostic (2026-10-02 22:14 (UTC-5))

Four-arm32K independent profile active on dllm, frozen39e08c521.
Expanded formal dataset panels still preparing, none launched. dlm2 own vLLM
environment CPU-qualified and patched; GPU qualification pending.

## Latest V29 stage (2026-10-02 22:05 (UTC-5))

Fused regroup writeback is approximately tied (.99818 vs equally fused natural);
standard merge fusion reduces component span7.4-9.7%, real-model qualification
pending. Copy component exact; both standard optimizations opt-in with torch
default. Expanded dataset preparation continues. No V29 formal panel launched.

# V29 active handoff (2026-10-02 21:48, UTC-5)

Branch `research/vllm-confirmation-20261002`, from V28 `e5e1ffcc8`.
Preparing expanded four-arm LongBench59/AIME30/HumanEval164 panels with8
engine seeds and1 timed repeat; qualification/scoring must pass before launch.
No new panel is running yet. Existing V28 preview remains on its original branch.
32K overhead attribution is pending independent profiling. Opt-in fused paged
KV copy is implemented with42 CPU tests across copy and adapter lifecycle guards;
GPU component001 passed10 exact cases; long tail event-span ratio about.556;
real-model and W/accuracy qualification pending. Reserved3.867908GPU seconds. Regroup output-scatter/LSE fusion
CPU prototype and11 tests pass, against identically fused natural Q64.
Independent32K profiler and10 CPU tests also ready; no GPU diagnostic yet. No new speed claim.
Read `docs/CONFIRMATION_CAMPAIGN_V29_20261002.md` for predeclared component protocol.

## Inherited V28 snapshot (historical)

# V28 active handoff (2026-10-02 21:02 (UTC-5))

- Branch `research/vllm-variants-20261002`, parent base `9b027df8f`; generation deploy `dcfdb8730` frozen.
- Qualification004 closed all five request workers successfully: Q128/Q64 legacy canvas, Q128/Q64 release, allkept release. Timed monitored JIT events and allocator retries zero; no performance/accuracy inference from one item.
- Four engine seeds x two sequential repeats x six questions are frozen for six variants (48 timed/variant). Family spec committed before launch. seed4_preview001 now running on mpk:24engines,288timed+144warm. Repeats are not independent seeds.
- Component evidence: Q64/Q128 0.94575; held-regroup/natural Q64 total 1.02753 (negative). Full144 alias4/2 mean0.98836 with32K slower; retain alias2.
- Parent V18b completed and pushed at `e1d2f89c29b6a713ffd3419cf7149d1a34abbd50`:568 timed requests,59 questions,2 engine seeds. Main/default-dense W ratios .7814/.7439/.8070, but matched native W 1.1377/1.0065/1.0446; no general incremental or noninferiority claim. See `docs/V18B_INTERPRETATION_V28_20261002.md`. Parent result files stay on their own branch.
- LLaDA official dense environment smoke passed. I-DLM diagnostic003 naturally stops in all3toy calls at868/549/1200 tokens; general task quality remains unqualified. Neither model has our sparse variants implemented. See new-model adaptation audit.
- New-model attempts total916.2097GPU seconds; dlm2 idle after diagnostic003. mpk qualification004 total867.9727GPU seconds (includes alias sweep and startup/teardown).
- Next: close six-arm seed4 preview and run strict scoring, then only supported refinements. Completion pipeline CPU-qualified; arm against this documentation commit after push, then verify private waiting status. It only finishes the existing campaign and publishes validated aggregates; no new GPU job. Question coverage must expand before request-level or noninferiority claims.
- Update HANDOFF/docs/STATE.current with every result or status change and push. Private prompts, generated text, gold, token arrays and private paths stay outside Git.

## Inherited parent handoff (historical; current V28 overlay above takes precedence)

# HANDOFF — current frontier (2026-10-02, local UTC−5)

Read `AGENTS.md` first. Stable context: `docs/RESEARCH_CONTEXT.md`. History and negatives: `docs/DECISIONS.md`.
Verified numbers: `docs/RESULTS_LEDGER.md`. The previous handoff (v27c, 2026-09-29) is archived at
`docs/handoff_archive/HANDOFF_v27c_20260929.md`.

- **Branch:** The current working branch is `research/humaneval-v27-20261001`. A GPT session created it from the v27
  checkpoint `research/m3-output-numerics-20260927` (`add23afa9`) on 2026-10-01 23:59; all work since then
  (HumanEval, step statistics, regrouping, docs) is on it. The old branch stays at `add23afa9` as the v27
  checkpoint; fast-forwarding it is the user's call.
- **Method code:** `9d8ae5e` (named keep k5) on top of `efea33024` (k12), `c36b1f933` (V-term ablation variants)
  and `56de98fe2` (`carry_first`). Docs and decks are newer commits; trust `git log` over this line.
- **Docs:** committed and pushed. Keep them current with every change; this is a user instruction.
- **Intake review (2026-10-01, 22:45 UTC−5):** audited base `6b13fe178`, confirmed as the live remote head.
  See `docs/INTAKE_AUDIT_20261001.md`. Follow-up panels may select the stronger relevant arms instead of repeating
  plain M1/M2/M3 each time (user update). Same-host paired cells and matched optimized references remain mandatory.
  Classmates' A/B branches are pending; their exact refs are unknown, so no merge has been attempted.
- **Group-context review (2026-10-01, 23:10 UTC−5):** user-authorized read-only search of the specified four-person
  research group completed on base `073d87ece`. See `docs/GROUP_CONTEXT_20261001.md`; peer claims remain separate
  from frozen v27 evidence. No HumanEval result or exact A/B refs was found in that search. GPU seconds = 0.
- **Two local checkouts.**
  - `E:/dlm/m3_output_numerics_20260927` is the working checkout used for all v27 work.
  - `E:/dlm/dlm_state_adaptive_router_20260828` is the same branch at an older commit (`3d48ebcdd`); pull before
    using it.

## V18 live status

2026-10-02 17:54 (UTC-5): All four longest-96K V18b qualification arms pass execution/config/count/graph guards and unchanged NeMo scoring. All four outputs parse and all four are incorrect on this one item; this is scorer qualification only, not accuracy evidence. Qualification 005 reserved 640.802 s; total closed V18 work 2154.955 GPU seconds. Formal V18b panel_001 launched from the identical 8704cd072 deploy/binding: 24/24/11 items at 32K/64K/96K, four repeats, dense/main plus matched controls, 568 timed requests. Expected 2-4 hours; mpk CPU scorer ready, both other GPUs idle.

## Variant/fairness audit (2026-10-02 18:19 (UTC-5))

See `docs/VARIANT_FAIRNESS_AUDIT_20261002.md` for the superseding interpretation of historical claims.
No new blocker was found for frozen V18b. Added constructor rejection for unsupported C/density gates
for future deployments only. Historical HF accuracy is descriptive, not proven noninferiority;
cell-level repeated-seed p values are exploratory. HF W excluded method setup/cleanup, and its
`new_graphs` tracked Dynamo compilation rather than CUDA capture. Mass-only removes V from prefix
ranking only. R17 92K main discordance is +0/-0 (91/91 unchanged). CHW/PPT/Slack reviewed read-only.

## New peer PDF evidence (2026-10-02 18:33 (UTC-5))

User-supplied 10-page source fills the missing C-gate formulas. HF state updates match
Eq. (1)-(7); three existing CPU tests pass. P17 is still not a full replication: R6 holds
old maps and carry_first does not reapply first-call s=4 protection. The paper reports
stronger V-direction evidence at severe RULER sparsity, but substantial dense-relative
quality loss and no end-to-end speed measurement. Keep our V negative scoped to our
settings. Table 1 versus Table 11 seed-42 dense differs (17/30 versus 14/30), requiring
protocol provenance before pooling. See `docs/PEER_PDF_UPDATE_20261002.md`.
The remote V18b campaign is unchanged. Its local waiting finalizer is being re-armed
against this reviewed documentation commit; no GPU worker was stopped.

## Completion pipeline (2026-10-02 18:25 (UTC-5))

The private coordinator now has a single-campaign finalizer for `v27_vllm_v18_panel_001`.
It waits for all eight workers, then runs strict scoring and publishes only aggregate results.
It checks that local/remote branch heads have not moved since it was armed; a changed head,
failed worker, missing pair or nonzero graph counter stops publication for review. It does
not launch another GPU experiment or infer a positive research conclusion. The configured
helper is `vllm_v18_finalize.py` in the private coordination directory; consult its private
status before manually scoring or publishing the same campaign. It will be armed against
this documentation commit after push. Frozen inference remains `8704cd072`.

## Intake and panel preparation (2026-10-02, US Central UTC-5)

- Reviewed remote branch explicitly with `git fetch origin research/humaneval-v27-20261001`:
  remote and local are both `b9e0700d8`. Default fetch only tracks an older branch; use the explicit ref.
- All three H100s verified idle by SSH during intake (0 MiB, no compute processes).
- V18 spec and worker/phase tracker/scorer passed 112 CPU tests and were pushed in `c89472cfb`.
  First 96K qualification failed closed after dense warm-up: external/internal request ID mismatch.
  No qualified record; 241.607 GPU reserved seconds. Fixed with internal ID returned by add_request;
  Attempt 002 exposed an async-counting boundary: scheduler retired 349 denoising forwards,
  but native actually executed 350 (1750 GLOBAL calls, no order errors). The new execution hook
  reads existing vLLM CPU snapshots after boundary sync; no new GPU operation or scheduling change.
  151 CPU tests pass. All GPUs idle; fresh 96K requalification is next. Closed GPU seconds: 755.639.
  See `docs/VLLM_PANEL_V18_20261002.md`. Status changes are recorded here and in STATE.current.
- Fixed stale fastest-dense and blocked-port labels. Historical panel numbers are preserved.

## Situation at handoff (2026-10-02 16:40 UTC−5)

**Running (2026-10-02 16:20 UTC−5):** nothing; all GPUs idle.
- **R17 finished** (`ruler_long_panel_r17/receipts.md`, L1p).
  - Main keeps RULER accuracy at 32K / 64K / 92K (110 / 98 / 91 vs dense 110 / 97 / 91).
  - Fixed 88% / 95% lose only at 32K (`cwe`).
  - Prefix-ranking V ablations are closed as a negative (95% / 32K: mass-only 107 vs rank32 101, p 0.031).
    This does not remove V from tail selection or observation costs; see the audit above.
- **The method now runs inside vLLM** (`experiments/numerical_qk_reuse/vllm_adapter.py`; notes in
  `docs/VLLM_PORT_NOTES_20261002.md`). It runs the unchanged core with the frozen main config; receipts match the panels.
  - Smoke results against vLLM's own default dense serving, per step: **0.96× at 32K, 0.85× at 64K**.
  - The adapter's all-kept arm equals dense.
- **Dense-baseline correction (important).** vLLM's dense GLOBAL call uses FA4's dynamic-causal path with an
  effective 2-way split-KV and is about 1.65× faster than the FA4 configuration our HF panels used as `D_fa4_allkept`.
  - The HF-substrate speed ratios (E4–E15, the result block below) therefore overstate the gain against the
    strongest official dense.
  - Their accuracy results stand. Speed claims for the paper must come from vLLM.
- P16 / P17 finished earlier: the 64K accuracy gap is selection noise; the C gate is not adopted.

**Do the vLLM results agree with our own (HF-substrate) panels?** The direction agrees; the size of the speed gain
is smaller; accuracy, end-to-end time and 96K are not yet measured in vLLM.

| | HF substrate, E13–E15 (18 seeds) | vLLM 0.30.0, smoke (1 item × 2 runs per arm) |
|---|---|---|
| dense reference | FA4, num_splits=1 (`D_fa4_allkept`) | vLLM's own serving (FA4 dynamic-causal, split-KV; ~1.65× faster GLOBAL call) |
| per step, 32K | 0.921 | 0.96 |
| per step, 64K | 0.814 | 0.85 |
| per step, 96K | 0.745 | not run (memory check pending) |
| end-to-end W | 0.950 / 0.867 / 0.818 | not measured; 64K estimate ≈ 0.90 if step counts were equal |
| accuracy | 267/274, 228/238, 93/76; noninferiority unproven | not measured yet (completions saved privately) |

- The same mechanism shows in both: per-step saving grows with context length.
- In vLLM each skipped GLOBAL tile saves less, because vLLM's dense call is faster. The rest of vLLM's step is also
  faster, so GLOBAL attention is a bigger share of a step. The two effects partly offset; the net ratio is a few
  points weaker than on the HF substrate.
- Do not quote the HF speed ratios as the paper's speed result; their dense was not the strongest. The HF accuracy
  results stand.
- The vLLM panel (next step 1) must confirm the vLLM numbers with many items, accuracy and 96K.

**HF-substrate result (18 seeds, E13 + E14 + E15; L1m; dense = FA4 num_splits=1, see the correction above).** M3 R6 DP −ln2 + `carry_first` vs that dense:
- HF generation-call W (prefill included, method setup/cleanup excluded) **0.950 [0.920, 0.980] (32K), 0.867 [0.841, 0.892] (64K), 0.818 [0.731, 0.898] (96K)**;
- generation-only S 0.937 / 0.787 / 0.728, per step 0.921 / 0.814 / 0.745;
- accuracy: 267/274, 228/238, 93/76. Old cell-level p=0.012 at 96K is exploratory;
  11-question exact sign-flip p=0.125. Question-cluster CIs still allow declines at 32K/64K.
  Neither noninferiority nor a robust 96K advantage is established.
- AIME (E15): W 0.951, from fewer steps; accuracy 100 vs 94.

**The most important open issue: the dense baseline is not the fastest official serving system.**
- vLLM 0.30.0's native DiffusionGemma (official, FA4 attention) was run on the same E14 cells and host
  (`vllm_dense_check_1002/README.md`). It is faster than our dense control (`D_fa4_allkept` on the HF-based
  piecewise_v5 substrate):
  - per step 0.76× at 32K, 0.90× at 64K, 0.98× at 96K;
  - prefill 0.44–0.57×.
- The attention kernel is the same, so the gap is MoE kernels, CUDA graphs, sampler and prefill.
- All speed ratios so far hold against our substrate, not against vLLM. Paper-grade claims need the method inside
  vLLM, measured against vLLM dense.

**Historical port blocker (resolved; preserved for context).** `vllm_port_probe_1002/README.md`:
- vLLM's FA4 runs dense attention over the paged cache correctly (page size 64).
- But block-sparse lists over a paged cache read the wrong pages: error about 22 vs the masked reference, while
  contiguous K/V is exact to 5e-4.
- Page size 16 does not run at all.
- Options, in order:
  1. pass a contiguous view when the request's pages are contiguous;
  2. fix the paged block-sparse path in FA4 (translate sparse n-blocks through the page table) and report upstream;
  3. FlashInfer BSR over paged KV (hd 512 speed unverified);
  4. gather kept tiles.

**Expansion setup is ready** (`docs/EXPANSION_PLAN_20261002.md`). On dllm under `/home/exouser/dyh/dlm_models_20261002`:
- SGLang 0.5.21 env (LLaDA2.1-mini official path), the I-DLM bundled SGLang env and the vLLM 0.30.0 env;
- LLaDA2.1-mini and I-DLM-8B weights;
- LongBench Pro data.
- Every item has its HF revision and pip freeze recorded.
- UltraLLaDA is dropped (user rule: old or impractical on one H100).

## Current conclusion

- **Best configuration now: M3 R6 DP −ln2 + `carry_first`.** The pooled 12-seed numbers are in the situation section
  above. The E5 numbers on its 288 cells: 64K W 0.853 [0.802, 0.895], S 0.775; 32K W 0.907 [0.858, 0.952], S 0.878.
- **All speed ratios are against our HF-based dense substrate.** vLLM's official serving is faster; see above.
  - Accuracy 76 vs 75 and 92 vs 86. Versus M3 without carry: 0.971 / 0.963.
  - The `stable1` gate is rejected.
  - 96K (E6 + E6b pooled, 11 fitting items × 6 seeds = 66 cells): W **0.822 [0.703, 0.944]**, S 0.727, per-step
    −25%, accuracy 30 vs 25 (`docs/RESULTS_LEDGER.md` L1c2).
- **Long context: significant end-to-end gain, no accuracy loss.** E4 has 6 never-used seeds, 144 cells per arm per
  bin, on piecewise_v5, against FA4 all-kept dense.
  - **64K:** M3 R6 DP −ln2 request W **0.879 [0.820, 0.926]**; generation-only S 0.807.
  - **32K:** W **0.940 [0.897, 0.980]**; S 0.921.
  - Accuracy is equal or higher (64K 77 vs 75, 32K 86 vs 86). B is similar (0.876 / 0.941).
  - Prefill is not optimized by any arm (P ≈ 1.00).
- **Step count: no significant change, best estimate +1–2% (corrected 2026-10-01 evening).** Per-seed step ratios
  (M3 / dense, 32K, same 24 items and substrate) range 0.85–1.24. The old 3-seed set (101/202/303) sits high and the
  6 new seeds sit low; 13 of 84 random 3/6 splits give a gap at least as large, so both are draws from one
  distribution. Pooled 9 seeds: 32K N 1.024 [0.973, 1.076], 64K 1.015 [0.948, 1.085] (64K pools v4 + v5). E4's
  request W may therefore be about 2% optimistic; per-step costs (S/N) are stable across all batches.
- **Held-out items only** (never used to choose −ln2): 64K M3 0.85 [0.73, 0.96] significant; 32K M3 0.96 n.s.,
  obs2 0.95 [0.91, 0.98].
- **Fan plain M1/M2c/M3 are slower than dense** at every length (1.06–1.34× in E4): the selector and observation cost
  exceeds the skipped attention.
- **AIME has no speed room** (E7, 180 cells per arm, `docs/RESULTS_LEDGER.md` L1d). The best low-overhead variant,
  M3 + `carry_first` + 2K gate, is W 1.005 [0.967, 1.042] with accuracy 99 vs 99. Fan plain M1/M2c/M3 are 7–12%
  slower. No accuracy difference is significant. AIME is an accuracy check only.
- **Novelty is weak.** B ≈ SparseD (no significant speed difference at 64K). **E8 (AIME, fixed 70% sparsity,
  180 cells per arm) finds no evidence that looking at V helps:** no V term beats attention mass alone (all p ≥ 0.30
  vs rank 32), and projected V at rank 32/16/8 scores lowest (86–87 vs dense 99). **E9 (64K, M3 + c0, fixed 88%
  sparsity) and E11 (95%, preview) agree:** mass-only ranking is as accurate (54 vs 51) and as fast (W 0.845) as any V term. The V term is
  not a contribution in these settings and can be dropped (L1e, L1f).
  This conclusion is limited to the tested AIME/LongBench settings. The user relayed a classmate's hypothesis that
  RULER needs V dimensional information; HumanEval is unknown. Actual attention already uses full V. The question
  concerns selector inputs and should be tested on RULER, not generalized from the LongBench negatives.
- **M2 vs M3 under the same optimizations: tie** (E10, L1g): M2c / M3 32K 0.987 [0.914, 1.063], 64K 0.983
  [0.940, 1.024]; accuracy n.s.
- **Skip ratio is not set; it emerges from one fixed threshold.** All GLOBAL layers, heads and lengths share the log
  threshold −3.874 (frozen base −3.180, shifted −ln2). Skipped tiles in sparse calls (diagnostic fidelity_v6, 2
  requests each): AIME about 4%, 32K about 79%, 64K about 88%. Fixed ratios are used only in E8/E9/E11.
- **Within a canvas** (code facts, `docs/RESEARCH_CONTEXT.md` §3): call 1 observes and builds the prefix risk table;
  call 2 decides (map for calls 2–7), call 8 re-decides, and so on. A re-decision reuses the prefix risk table but
  applies the current per-position query sensitivity T = clamp(1 + 3·EMA(argmax flips), 1, 4), which is active in every
  run (corrected 2026-10-02; an earlier note wrongly said T = 1). Measured: re-decisions change 44–71% of the first
  decision's kept tiles (Jaccard 0.59–0.70), so the earlier "≈ select once per canvas" inference was wrong.
- **Per-step time on v5** (one real dense call each, `docs/RESULTS_LEDGER.md` time breakdown): GLOBAL attention 2% /
  19% / 32% of a step at AIME / 32K / 64K; LOCAL 2–3%; MoE experts 27–39%; sampler 10–16%. Single decoder forward
  in one request, dense → best variant: AIME 1.00, 32K 0.85, 64K 0.72.
- **The ceiling at batch 1 is low.** GLOBAL attention is about 21% of a 64K request and 16% at 32K; a step is
  dominated by reading about 46 GB of MoE weights. With `carry_first` the 64K gain (about 15%) is roughly 70% of that
  ceiling.
- **Model.** `google/diffusiongemma-26B-A4B-it` belongs to the Gemma 4 family (Gemma4Processor, gemma4_vision in its
  config); its text model is `diffusion_gemma_text`. Say "DiffusionGemma-26B-A4B", not "DiffusionGemma4".
- **Batching does not raise the attention share at 64K** (B=1→4: 26/22/25% of a forward; keep-0.12 saving about
  20%). See `batch_scaling/README.md`.

## Done (this session, 2026-09-30 to 10-01)

- Substrates piecewise_v4 (static LOCAL shape; fixes the AIME recompile fallback) and v5 (compiled encoder-append
  tail).
- Panels, all scored and in `docs/RESULTS_LEDGER.md`:
  - traj_t1, E1 (cross-canvas carry: rejected), E2 (AIME carry/gates), E3 (32K single-change variants): L11–L14;
  - E4 large-seed confirmation (L1), E5 `carry_first` (L1b), E6 + E6b 96K pooled (L1c, L1c2), E7 AIME (L1d);
  - E8 / E9 / E11 V-term ablations (L1e, L1f, L1h), E10 M2 vs M3 under the same optimizations (L1g);
  - step-count check over 9 seeds (correction: +1–2%, n.s.) and the v5 per-step time breakdown.
- New named variants: `observe_step`, `protect_output` (7786b0ef9); `stable1` (adc2056d7); `carry_first` (56de98fe2);
  `proj_rank`, `risk_value='mass'` (c36b1f933); named keeps k12 (efea33024) and k5 (9d8ae5e), each with unit tests
  (v27 subset passes on dlm2; the stale min_route_keys=4096 test was fixed).
- Agent docs: `AGENTS.md`, `CLAUDE.md`, `docs/RESEARCH_CONTEXT.md`, `docs/DECISIONS.md`, `docs/RESULTS_LEDGER.md`,
  this file, and the `current` block of `STATE.json`.
- Group-meeting deck (2026-10-01): `scripts/v27_build_deck_1001_compact.py` reads the pushed `summary.csv` files and
  the time-breakdown JSONL and writes both `ppt_sample/dlm_sparse_attention_20261001_compact_v6.pptx` (latest) and
  the markdown source `weekly_slides_20261001_compact.md`. `--md-only` refreshes only the markdown (use it when the
  pptx is open in PowerPoint). The older 9-page deck and its source (`weekly_slides_20261001.md`) are superseded.
- Read-only review of group work: Junyu's position protections and value-aware family (branch `ljy/value_aware`);
  their "vector_mean" result files are not committed anywhere we can read.
- Literature check of step and length inflation (SparseD, PulseCol, Focus-dLLM, Lil, LessIsMore, JoT, Prophet).

## Finished on 2026-10-02 (details in `docs/RESULTS_LEDGER.md`, decisions in `docs/DECISIONS.md`)

- E12 HumanEval (L1i): no accuracy loss in any arm; no speed gain (short context).
- E13 q64 (L1j) and E14 (L1k), 12 seeds.
  - q64 (64-row FA4 maps) gives −0.4 to −0.7% per step, significant at 64K, with no end-to-end effect; it stays an
    optional named variant.
  - q64c (64-row carried call-0 map) adds nothing per step over q64 and shows more steps at 96K; not adopted.
- Regrouping is closed as a clean negative:
  - kernel bench (`q64_bench_1002/`): q64r and FA4 split-KV are slower;
  - offline on real need matrices (`regroup_offline_1002/`): no grouping beats natural 64-row tiles by more than
    about 5%. This covers within-block sort, chw's set key, cross-head (GQA) grouping and greedy clustering.
- Call-1 split (`observe_split_1002/`): c01 saves 0.45–1.7 ms per GLOBAL layer per canvas, about 0.5–1% per step at
  kernel level. Our Triton observation-only kernel is slower than FA4 full dense attention, so a faster observation
  kernel is the remaining lever there.
- P15 (`c01_preview_p15/`): the c01 accuracy-first preview passed. c01 / q64c per step is 0.91 on AIME and 0.949 at 64K
  (small n); 64K steps per canvas are 1.107. E15 checks both with many seeds.
- P16 (L1n): the 64K accuracy gap is mostly selection noise; output protection and −2ln2 are not adopted.
- P17 (L1o): the C gate (collaboration) is not adopted; it costs per-step speed and shows no accuracy gain.
- R16 RULER 32K/64K (L1l): accuracy preserved by every arm, including a fixed 88% sparsity; the V term equals
  mass-only (33 vs 33).
- vLLM dense check and paged block-sparse probe: see the situation section.

## Running

- dllm: v27_vllm_v18_panel_001 (formal V18b, 59 items x 4 repeats, 568 timed requests including controls)

## Blockers

- None. The paged block-sparse path is fixed and the method runs inside vLLM.

## Immediate next steps (in order)

1. **vLLM panel (the paper's speed evidence).** Runner: `scripts/v27_vllm_bench_host.sh` (the exact command is in its
   header). The panel plan is in the last section of `docs/VLLM_PORT_NOTES_20261002.md`.
   - LongBench-v2 32K / 64K / 96K, many items × repeats. vLLM cannot fix per-request seeds, so use items × repeats
     and report per-step and request distributions.
   - Arms: vLLM dense (default cudagraphs) vs method (PIECEWISE). All-kept on a subset as the adapter-cost control.
   - Accuracy: score the private completions with the same LongBench scorer as the panels. This needs a small
     scoring script.
   - 96K: memory 0.92; check that the method's score cache fits next to vLLM's full-length KV.
2. **Upstream FA4 reports (waiting for the user's go-ahead and GitHub account).** There are three SM90 issues:
   - paged block-sparse reads logical pages (fixed locally, `patches/`);
   - varlen block-sparse offsets use tile_n 128 (one-line fix, cause confirmed);
   - block-sparse and non-causal split-KV redo the whole range in every split.
3. **New models.** The FlashInfer JIT is fixed (CUDA 13.0 nvcc shim). Next:
   - run the LLaDA2.1-mini SGLang smoke on a GPU;
   - run the I-DLM-8B smoke;
   - time the baseline candidates;
   - write thin adapters (the vLLM adapter shows the pattern: stub hooks around the unchanged core).
4. **Optional HF-substrate rerun.** Make the HF dense control the dynamic-causal split path, and give the HF sparse
   consumer the alias split, if the HF panels are still to be quoted for speed.
5. **Short-prompt positioning and an AIME long-output preview** (unchanged; see DECISIONS).
6. **Datasets:**
   - LongBench Pro official evaluation code and subsets;
   - RULER 8K manifests for the new models.

## Intake audit (2026-10-01, 22:45 UTC−5)

- Three GPUs checked idle by SSH; this review launched no GPU worker, GPU seconds = 0.
- The independent FA4 timing join previously allowed later duplicate records to overwrite first outputs and did
  not recheck scorer/run identity. Added rejection of duplicates, omitted scored executions, mixed host/GPU,
  substrate/protocol/model/source, and unqualified scores. Unknown graph counters are excluded from Wc.
- Audited E4/E5/E6/E6b/E7/E8/E9/E10/E11: 8,826 first runs, same-host cells throughout, no duplicate first outputs,
  no point-estimate or correct-count changes. E7/E8 each retain 3 timed Dynamo new-graph events (use historical Wc);
  these counters do not independently establish CUDA capture counts.
- Final regression: 17 CPU tests pass on the registered dlm2 interpreter; all nine panels pass the final guards.
- Full LongBench-v2 length inventory: 503 inputs, median 107,706, max 5,174,028 rendered tokens. 224 inputs ≤95,074;
  400 fit the configured 262,144-token context with 8,192 output tokens reserved. Chunked prefill can address
  memory, not the 101 inputs whose prompt alone exceeds the context limit. No full-panel run has started.
- HumanEval: 164 Python tasks, 984 generations/arm with six seeds. Not yet a v27 dataset/scorer; proposed as a
  coding quality check. Read-only review of the shared `megakernel` deck was limited to retrievable slide text.
- Slack context: the user subsequently authorized the specified four-person group conversation. Read-only research
  search completed; no one-to-one DM was read. The peer RULER note supports V direction but not a full-rank necessity.
  Aggressive-sparsity step inflation is a collaboration clue, not a new v27 result. A/B refs remain pending.

## Operational notes (still relevant)

- **Cache hygiene (dyh-only):** for SGLang/vLLM runs set `SGLANG_CACHE_DIR`, `SGLANG_JIT_CACHE_DIR`, `TVM_FFI_CACHE_DIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`,
  `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, `FLASHINFER_WORKSPACE_BASE`, `VLLM_CACHE_ROOT`, `HF_HOME` and `TMPDIR`
  under dyh. SGLang ignores `XDG_CACHE_HOME` and needs `SGLANG_CACHE_DIR`.
- **Hosts** (H100 80GB, user-authorized, write only under `dyh`):
  - dllm `149.165.159.64`;
  - mpk `149.165.151.254` (writes go to `/media/volume/dllm-1/dyh`);
  - dlm2 `149.165.168.28`.

  Interpreters and env are in `E:/dlm/v20_private/hosts.json` plus `E:/dlm/v27_lbfa4_env.json` (torch 2.12 FA4
  overlay; caches pinned inside `dyh`).
- **Panel pipeline.** Coordinator scripts in `E:/dlm`, not in the repo:
  1. Commit the spec in `results/…/specs/`.
  2. Freeze: `python -m scripts.v21_freeze_panel freeze --mode v27_panel --spec … --out-dir E:/dlm/v23_private/<name>_frozen`.
  3. Deploy: `python E:/dlm/v21_deploy_qualify.py --sha <HEAD> --tag v27_<x>_<sha7> --host <alias>`.
  4. Bind: `python E:/dlm/v23_transport.py --action bind --run-dir … --frozen-dir …`.
  5. Launch: `TAG=… RUN=… FROZEN=… STAGES=… bash E:/dlm/v27_lbfa4_host.sh <alias> <ip>` (waits for an idle GPU).
  6. Score: `python E:/dlm/v27_score_lb.py --tag … --run-dir … --label …`.
  7. Summarize: `python -m scripts.v27_fa4_panel_summary …`.

  Scored outputs land in `E:/dlm/v27_private/lb_scoring/<label>/`.
- A killed worker leaves no terminal receipt. Relaunch in a **new** run dir and merge at scoring.
- On Windows, stopping a task can orphan the bash chain. Kill leftover `bash` processes with `v27_` in the command line.
- Diagnostics that must match a frozen config's source hashes run with cwd = that deploy dir.
- Time breakdown of one real decoder call: `scripts/v27_time_breakdown.py --run-dir <bound run dir> --host <ip>
  --gpu-uuid <uuid> --stage <stage> --dataset <dataset> --index 0 --call <k> --arm <dense> --arm <method>`, run in
  that panel's deploy dir with the host env; outputs in `results/…/time_breakdown_v5/`.
- Unit tests on a host: in a deploy dir, `PYTHONPATH=<fa4 overlay>:.:src <python> -m pytest -q -p no:cacheprovider
  tests/test_v27_*.py` (CPU-only tests can run while a GPU job is active).

D2H metadata audit: existing CPU scheduler/sample-count fields cannot replace
the full exact phase/step/sequence-length tuple. CPU length is an upper bound;
next commit state and actual/retired execution identity differ. Async copy plus
a wait at prepare would merely relocate synchronization. No routing optimization
or shadow trace implemented; frozen preview unchanged. See
`docs/V28_CPU_METADATA_AUDIT_20261002.md`.

## Regroup permutation-backend follow-up specified — 2026-10-02 20:37 (UTC-5)

The existing held Torch result remains negative. A separately named Triton
permutation backend is worth testing because generic gather/scatter consumes
more than the consumer saving. Spec: `results/v28_20261002/specs/v28_regroup_triton.json`.
First test exact same-host Torch/Triton permutation; then full gather/FA4/scatter
on one host. No adding timings from different hosts. CPU and GPU equality are
prerequisites; no new performance result yet. Existing request preview untouched.

Triton permutation implementation prepared:10newCPU tests plus8existing held
tests pass. Pure mode100repeats/warm8, full held32/warm8; eachcall output
allocation in both backends. GPU equality/combined timing remain pending.

Triton permutation negative1.62649x Torch with exact GPU equality. Reserved40.2940GPU seconds; full held GPU follow-up gated out before launch. See V28 permutation report.

## V31 AIME26 GLOBAL budget sweep — 2026-10-06

The complete 30-problem × seeds 42/43/44 sweep is complete under
`results/v31_20261006_aime_global_budget_sweep/` at source commit
`1081bf41`. It contains the dense FULL PR #51994 reference and MAGE + LOCAL
arms with GLOBAL budgets 1024, 2048, and 4096 and LOCAL budget 512 using the
compact Triton consumer. All four arms have 90/90 records and official scores.

Pooled exact match is dense 47/90 (52.22%), then 52/90 (57.78%), 47/90
(52.22%), and 50/90 (55.56%) for GLOBAL 1024/2048/4096. Count-weighted
overall GLOBAL+LOCAL tile sparsity is 37.82%, 31.99%, and 22.30%; all-call
LOCAL sparsity is about 25.4% (32.7–32.9% on sparse-only LOCAL calls).
Mean end-to-end dense time is 5.9738 s. The sparse arms are 7.6265 s,
7.8193 s, and 7.3819 s (0.783x, 0.764x, and 0.809x dense speedup); decode-only
speedups are 0.783x, 0.763x, and 0.809x. These are negative end-to-end speed
results despite physical tile skipping.

The pinned native sampler is unchanged, thinking is enabled, and timing uses
the recorded wall time including prefill and decode. `receipt.json`,
`score.summary.json`, `summary.md`, and `final_complete.json` are the source
of truth. Public records are sanitized; completions and logs remain private.
The v31 unit suite passed 73 tests with 25 CUDA-dependent skips.

## V31 AIME26 GLOBAL budget sweep with dense LOCAL — 2026-10-06

The follow-up dense-LOCAL panel is complete at source commit `5fb28bda` under
`results/v31_20261006_aime_global_dense_local_budget_sweep/`. It reruns the same
30 problems at seeds 42/43/44 with one dense FULL PR #51994 reference and MAGE
GLOBAL budgets 1024, 2048, and 4096. Thinking and native adaptive stopping are
unchanged. All 25 LOCAL layers stayed on native dense vLLM attention by leaving
`LOCAL_KV_BUDGET` unset; no LOCAL router or custom LOCAL kernel was installed.

Pooled exact match is 56.67% dense, then 56.67%, 58.89%, and 60.00% for GLOBAL
1024/2048/4096. Denoising forwards are 26,163, 26,081, 25,593, and 25,836;
forwards/canvas are 13.549, 13.368, 13.414, and 13.393. GLOBAL physical
sparsity is 58.05%, 41.33%, and 17.81%; LOCAL is exactly 0%. Geometry-derived
overall GLOBAL+LOCAL sparsity is 22.40%, 15.89%, and 6.86%.

Arithmetic mean end-to-end time is 5.7553 s dense versus 6.2557 s, 6.1797 s,
and 6.2762 s; dense/arm speedups are 0.920x, 0.931x, and 0.917x. Decode-only
speedups are 0.920x, 0.931x, and 0.917x. This confirms no end-to-end benefit
from GLOBAL sparsity when LOCAL layers remain dense. The official scorer,
paired comparison, receipts, and completion marker are in the result directory;
public records are sanitized and raw completions remain private.

## V31 value-selector accuracy diagnosis — 2026-10-09

Verified on branch `value-aware_cross-step-reuse_v2` at commit
`7cdfadc3620f805990a6524ace439d911dae844c` (working tree contains the
uncommitted continuation artifacts). The eight-arm official LongBench audit is
complete at 503/503 items per arm. The current V31 control scores 268/503
(53.3%); V1 scores 247, V2 266, V3a 253, and batch8 242. No value-aware arm
exceeds the control. Clean timing remains paused with a resumable marker at
`results/v31_value_selectors_20261008/longbench/target_no_exact/attempt002/timing_stop_20261009.json`.

The accuracy analysis is published at
`results/v31_value_selectors_20261008/reports/accuracy_analysis_no_exact_20261009/summary.md`.
The leading explanation is protocol-level: projected V chooses a map only at
initial/refresh, while most GLOBAL calls consume a held or carried map; the
rank-32 PV proxy is not the downstream denoising/logit objective; and each map
changes native acceptance, re-noising, and stopping. Offline sampled snapshots
show large early support movement for V1/V2/batch8 and do not establish a
causal task-accuracy metric.

Done: official audit scoring, trajectory diagnostics, offline sampled attention
analysis, accuracy report, and timing pause/resume receipt. Running: no timing
worker. Next: matched-snapshot mass-anchor hybrid and fresh-versus-held value
ablation; do not resume clean timing or broaden selector sweeps until one of
these shows a same-trajectory or matched-snapshot accuracy benefit.

## V2 online refinement panel — 2026-10-10

The timing stage remains paused and resumable. At source commit `fce50a8b`, a
fresh 15-item seed-1 development panel was run with the official LongBench
scorer under `results/v31_value_v2_refinement_20261010/`. V2 preserve-mass scored
6/15 because one answer was unparsed; the current control scored 7/15. A
32-tile native-mass anchor scored 7/15 but raised mean denoising forwards from
146.9 to 159.7 and reduced GLOBAL sparsity to 81.61%. Settledness/J-C-gate row
protection scored 7/15, reduced mean forwards to 122.9, and reduced GLOBAL
sparsity to 71.68%. The combined 16-anchor/J-C-gate arm scored 7/15 and raised
mean forwards to 180.3, so it is rejected.

A six-snapshot streaming full-dimensional-V diagnostic found projected/full-V
mask IoU 0.858, while full-V/control IoU was 0.156. At threshold 0.027 full-V
error was 0.3298 versus 0.2467 for the mass control; lowering the threshold to
match the control's work on one initial snapshot still left error 0.2622.
Full-dimensional V alone does not justify a fused kernel yet. Done: anchor and
J-C-gate selector plumbing, focused CPU/H100 qualification (48 passed),
resumable development arms, official scoring, and full-V diagnostics. Running:
no worker. Next: if accuracy work resumes, keep V2+J-C-gate as the only live
refinement and calibrate its sparsity before considering clean timing.

## V2 online refinement audit result — 2026-10-10

The complete 503-item official audit of value_v2_online_jcgate is complete
under results/v31_value_v2_refinement_20261010/ at source commit fce50a8b.
The V31 attention-mass control scores 268/503 (53.3%); jcgate scores 256/503
(50.9%), a -2.39 percentage-point paired change. Discordant pairs are 44
control-only and 32 jcgate-only; exact paired McNemar p=0.207. Easy falls
58.3%→52.1% and Long 42.6%→37.0%; unparsed/capped coverage is not the cause.

Jcgate uses 122,023 denoising forwards (242.59/item) versus control 140,693
(279.71/item), but its GLOBAL sparsity is only 78.07% versus 83.16%. The
multiplicative settledness weight protects extra rows and changes the work
budget; it does not recover accuracy. This refinement is rejected before
timing. Done: official scoring and paired trajectory/accounting analysis.
Running: no worker. Next: only a fixed-budget mass-gated value selector is
justified, using native mass to define a control-sized support envelope and
value residuals to choose swaps within that envelope. Full-dimensional V
remains gated by the matched-work operator diagnostic.

## V3 full-row selector diagnosis — 2026-10-10

The focused report is at
`results/v31_value_selectors_20261008/reports/v3_accuracy_diagnosis_20261010/summary.md`.
V3a's high fresh-mask IoU does not imply semantic equivalence: the singleton
score is a per-tile projected-output error, not a joint deletion objective.
With equal budgets, IoU 0.703 still replaces about 22/128 tiles; held age-7
max-row error is 0.661 versus 0.638 for the control. V3b is a batch-8 greedy
approximation, not exact greedy; its non-submodular residual objective suffers
from irreversible batch choices, and max-row error worsens on most age-1/age-7
snapshots. Exact greedy's retained 128-cell diagnostic also did not beat the
control, so batch approximation is not the entire issue. The additional
full-dimensional-V diagnostic shows projected/full-V IoU 0.858 but full-V/
mass-control IoU 0.156 and error 0.330 versus 0.247, supporting a value-objective
support mismatch rather than rank32 alone. No timing worker is running. Next:
matched-snapshot full-dimensional/logit checks and a fixed-budget mass-anchor
value-swap arm.
## Value-selector AIME26/RULER128K performance panel — 2026-10-10 preparation

The new frozen panel is `results/v31_value_performance_20261010/`. Its AIME
schedule is all 30 AIME26 problems at seeds 42/43/44. The prior completed
1,728-token fixed-budget control diagnostic gives pooled 53.8036% kept GLOBAL
work (46.1964% physical GLOBAL sparsity); that is the online-threshold matching
target. Its RULER input is a new deterministic 104-cell 128K subset, eight
samples per each of the 13 pinned RULER tasks, generated with seed 6464. The
RULER fixed budget is 8,192 tokens / 128 KV blocks.

The frozen arm list excludes exact greedy and contains dense FULL/PIECEWISE,
all-kept FA4, the current fixed-budget control, V1, V2, V3a, and approximate
batch-8. Uniform online thresholds remain to be calibrated from development
trajectories before target scoring. Both pools and the pinned RULER checkout
passed CPU validation; the shard launcher and pool builder are independently
hash-bound and resumable.

**Blocked:** this container has no CUDA device (`nvidia-smi` fails and
`torch.cuda.device_count()` is zero), and no authenticated remote H100 runner
is available. No performance or accuracy result exists for this panel. Resume
from the frozen `spec/config.json` and `preflight.json` on an authenticated H100;
do not change the pool hashes or budgets.

## Value-selector AIME26/RULER128K performance panel — 2026-10-10 result

The frozen panel was executed on the idle H100 host `megakernel` with the
pinned `v31_env_20261005` interpreter. The official audit scoring is complete
for all 90 AIME cells (30 problems × seeds 42/43/44) and all 104 RULER cells
(eight samples from each of 13 tasks). Timing remains stopped and resumable;
these are instrumented audit runs only.

The AIME official exact-match scores are: dense FULL 52/90 (57.78%), dense
PIECEWISE 46/90 (51.11%), all-kept FA4 52/90 (57.78%), current V31 control
53/90 (58.89%), V1 50/90 (55.56%), V2 49/90 (54.44%), V3a 53/90 (58.89%), and
V3b 52/90 (57.78%). The paired cluster changes versus control are V1 -3.33
points, V2 -4.44, V3a 0.00, and V3b -1.11; none is a value-aware gain.

The RULER official scores are control 86.39, V1 86.15, V2 85.67, V3a 86.30,
and V3b 81.49 on the frozen 104-cell subset. V1, V2, and V3a are close to the
control within the task-cluster intervals, while V3b is materially worse and
also realizes higher sparsity and more denoising calls. V3b therefore is not a
matched-sparsity accuracy comparison despite using the frozen 8,192-token
budget. The complete machine-readable summaries are
`results/v31_value_performance_20261010/aime26/scoring/audit/summary.json` and
`results/v31_value_performance_20261010/ruler128k/scoring/audit/summary.json`.

The first long-prefix V1 attempt failed before producing records; it is
retained as a failed attempt. The online selector was then changed to carry
the exact log-mass/output/support recurrence across 128-tile Triton chunks.
Unit tests passed (28 passed, 20 skipped), and every final AIME/RULER shard has
a clean receipt with zero validation errors.

Done: frozen AIME/RULER audit, calibration, resumable shards, and official
scoring. Running: no worker. Next: use the accuracy diagnosis to design a
matched-work mass-anchored value-swap experiment before resuming any timing.

## V31 fixed-budget value-aware next iteration — 2026-10-11

The accuracy-only next iteration is complete under
`results/v31_value_next_iteration_20261011/`; clean timing remains paused and
resumable. The new fixed-budget selector path passed 34 unit tests (28 CUDA
skips in the normal test process), direct H100 CPU/CUDA parity, and a real
adapter smoke. It keeps exactly the native V31 mass budget per query block and
performs bounded on-device value swaps. C_gate is a fixed-K ranking weight.

The frozen 15-item official development scores were control 7/15, online
swap8 9/15, online swap16 8/15, phase swap16 8/15, C_gate 6/15, projected
full swap16 7/15, and both V31∩V2 arms 7/15. Six-snapshot full-dimensional
operator checks favored online swaps slightly (error 0.1949/0.1927 at 8/16
swaps versus mass control 0.1977), but the true full-V score was not better and
the intersection kept only about 30–39 of 128 tiles.

The only promoted arm, online swap8, completed a four-shard 503-item official
audit with clean receipts. It scored 264/503 (52.5%) versus current V31 control
268/503 (53.3%), paired delta −0.795 percentage points, exact McNemar p=0.741,
and bootstrap CI [−4.97,+3.38] pp. Mean denoising forwards fell from 279.71 to
249.86, while GLOBAL sparsity was 83.16% versus 82.50%; no timing or speed
claim follows. The shorter trajectory is concentrated in candidate-only
correct items, so it is not a demonstrated quality-preserving speedup.

Done: implementation, H100 qualification, development scoring, full official
audit, and sanitized report. Running: no worker. Next: only a
mass-anchored, confidence-gated online swap with an age/drift no-swap fallback
is justified. Require a paired accuracy gate before any timing resumption.

## Follow-up sparsity panel — 2026-10-11

The follow-up root is `results/v31_value_followup_20261011/`. Timing remains
paused. Complete audit cells currently include all three requested AIME s50
arms and the swap8 s75 arm, plus swap8 on all 104 RULER cells at s50. Official
AIME scores are V2+jcgate 51/90 (56.67%), mass-gated swap8 46/90 (51.11%),
C_gate swap16 48/90 (53.33%) at s50, and mass-gated swap8 47/90 (52.22%) at
s75. RULER swap8 s50 is 86.88. These are audit scores, not clean timing.

The trajectory summaries show AIME s50 mean denoising forwards of 278.11,
284.74, and 287.29 for V2+jcgate, swap8, and C_gate swap16, respectively;
mean canvases are 21.53, 21.57, and 21.66. The fixed arms realize about
46.3% GLOBAL tile sparsity; V2+jcgate at threshold 0.074 realizes only 30.4%,
so it is under-target and must be threshold-calibrated before a matched claim.
At s75, swap8 realizes 62.4% GLOBAL tile sparsity, not an exact 75% target.
RULER s50 swap8 realizes 47.7% GLOBAL tile sparsity, 5.59 denoising forwards,
and one canvas per problem.

The private quick pool contains 20 items each for HumanEval, MBPP, GSM8K
4-shot, MATH500, and five LongBench-v1 tasks. The completed s50 swap8 short
pool scores GSM8K 85%, MATH500 80%, MBPP 5%, and HumanEval 0% under the
sanitized quick scorer; LongBench-v1 averages 17.04 F1 points over 100 items
(HotPotQA 5.60, TriviaQA 71.76, NarrativeQA 1.55, Qasper 2.64,
MultiFieldQA 3.62). The quick auxiliary run currently has dense physical
accounting on short/long prompts and is therefore diagnostic, not a matched
sparsity result.

Done: resumable manifests, fixed-budget width guard for short prompts, AIME
s50/s75 audits, RULER s50 swap8, quick auxiliary pool, and LongBench-v1
audit. Running: no worker. Next: calibrate online thresholds to 50% and 75%
realized GLOBAL sparsity, then repeat the requested arms under those matched
thresholds before any timing experiment.

## Full two-regime method matrix — 2026-10-11

The requested full matrix is frozen under `results/v31_value_matrix_20261011/`.
It contains eight methods, two provisional sparsity regimes, the 90-cell AIME
panel, the 104-cell RULER panel, 100 samples each for HumanEval/MBPP/GSM8K/
MATH500, and 20 samples per LongBench-v1 task (100 total). The queue has 144
independently resumable audit jobs. Thresholds are provisional; completed
receipts must be checked for realized physical sparsity before publication.

The sequential H100 queue is running from `queue.jsonl`; progress is persisted
in `queue_state.json`. The first three AIME s50 control shards and the first
AIME s50 V1 shards completed with zero validation errors. One V1 shard wrote
records but lost its receipt when the prior worker exited; it is retained as
`attempt001` and has been relaunched as `attempt002`. A local 15-minute
monitor appends snapshots to `monitor.log`. Timing remains paused.

The worker was restarted after AIME s75 control shard002 hit a transient
GPU-occupied preflight while the preceding shard's CUDA context was being
released. That failed state had no attempt directory or records; it was reset
to pending, and the queue runner now retries preflight-only failures for up to
five minutes while preserving any real attempt failure. The restarted shard
and subsequent s75 control shards completed with clean receipts; the queue is
currently advancing through s75 V1.

The provisional queue was then stopped after an audit found that its AIME
online jobs had received `threshold_long` values from the builder. Those runs
remain under the original root as diagnostics. A corrected root,
`results/v31_value_matrix_matched_20261011/`, uses AIME short-threshold
routing and is paused on the user's request pending a new threshold/calibration
strategy; its partial control shard remains in `attempt001` and the H100 is
idle.

## V2 threshold sweep and equal-absolute-work audit — 2026-10-12

The completed campaign is `results/v31_value_v2_equal_work_20261011/`, frozen
against source commit `fce50a8b110f29c47b01cd5d2dd42d3986df328a`. Timing remains
paused. The 64-cell development sweep covered all eleven requested thresholds
with complete official-scorer coverage and showed a strongly non-monotonic
realized work/trajectory curve; online reuse and native stopping prevent a
monotone threshold-to-work mapping.

Absolute GLOBAL kept tiles selected `tau_total=0.015` on development (within
0.9% of the fresh V31 control), while `tau_early=0.021` minimized the C=20
early-work mismatch. No single natural threshold met both development
tolerances. On the official 503-cell audit, current V31 scored 256/503 (50.9%),
with 134,521 denoising forwards and 5,691,974,080 kept GLOBAL tiles. The
`v2_work_match_total` arm scored 263/503 (52.3%), 124,671 forwards, and
5,879,477,757 kept tiles (1.0329x V31; paired +1.392 pp, bootstrap
[-2.187,+4.970] pp, McNemar p=0.5203). Its C=20 early work was 13.29% above
V31, so its development total match did not transfer to the early trajectory.

The `v2_work_match_early` arm scored 274/503 (54.5%), 131,786 forwards, and
5,248,339,635 kept tiles (0.9221x V31; paired +3.579 pp, bootstrap
[0.000,+7.157] pp, McNemar p=0.0630). Its C=20 kept work was within 1.19% of
V31, but total work was 7.79% lower. These are two distinct matched-work
questions; neither establishes equal native stopping or throughput. Selector
QK discovery/evaluation and audit wall time are reported separately from FA4
consumer work, and no clean latency claim follows.

All selected shards have source/protocol-matched receipts, zero validation
errors, zero unexpected graph captures, unchanged FA4 output, GLOBAL-only
routing, and 503/503 scorer coverage. The interrupted shard-4 attempt is
retained and the resumed attempt is the completed record family. The natural
threshold is therefore not a reliable equal-work control across trajectories;
next investigate a fixed-budget, mass-anchored online V2 variant with an early
work guard before any timing run.

Done: threshold sweep, work-target selection, fresh matched V31 control, both
explicit official V2 arms, receipts, scorer audit, phase/canvas accounting,
and sanitized reports. Running: no worker. Next: accuracy-first fixed-budget
or early-work-constrained selector refinement; clean timing remains paused.
## V31 cached-statistics partial refresh — 2026-10-12

The full native queue is now active under `results/v31_cached_refresh_20261012/attempt010/`.
`dense_full_fix51994` completed 154/154 and was officially scored; the
`dense_piecewise` worker is in progress.  A CPU-only scorer watcher is running
alongside the queue and writes per-arm official summaries after each completed
leaf.  The queue includes the four controls plus valid mass, decay, phase,
C-gate, and frequency arms.  Full-information tie and strict/filled
intersection cases remain operator diagnostics until their native maps are
wired; they are excluded from production-arm promotion.

The selector-only implementation and frozen study root are under
`results/v31_cached_refresh_20261012/`.  `v31_cached_refresh.py` now provides
complete-support hybrid normalization, stable global top-K, total-frontier
bounded swaps, age/decay, value-tie hooks, strict/filled intersections, full
information omission diagnostics, and drift fallback.  The native adapter
installs a changed map only for the next FA4 call; LOCAL and all output paths
remain native dense/sparse as before.  The bounded-swap CUDA path is
tensorized after the first smoke exposed excessive Python-loop overhead.

Done: synthetic replay and receipts, 65 focused CPU tests (34 CUDA skips in
the local process), direct H100 fixed-budget/swap-cap qualification, frozen
64-cell LongBench seed-1 and 90-cell AIME manifests, and one validated H100
one-cell smoke (`attempt004`).  The smoke had 178 denoising forwards, 890
GLOBAL calls, dense LOCAL accounting, zero timed CUDA captures, and no
validation errors.  `attempt001`–`003` are preserved failed setup/resource
attempts.  A launch refusal is recorded at `attempt006` because a user-owned
AIME worker occupied the H100.  The follow-up `attempt007` passed with the
tensorized path; its audited selector time was 4.55 s for the one-cell smoke,
down from 47.36 s in the pre-tensorized receipt.  The first full primary arm
completed in `attempt009`: 154/154 cells, official LongBench subset overall
46.9%, AIME avg@k 54.44% (49/90), 57,597 denoising forwards, 117,805 cheap
refreshes, 8,975,180 swaps, mean IoU 0.94679, zero forced-dense fallbacks,
and zero timed CUDA graph captures.  It is single-arm evidence; matched
controls and other variants remain pending.  The worker log contains two
recoverable allocator OOM warnings during long-context requests, but all 154
records completed and the official scorer coverage is 154/154; investigate
memory headroom before expanding the arm matrix.

No target accuracy, denoising-call comparison, or clean latency claim exists.
Clean timing remains paused.  Do not create `final_complete.json` until every
native arm has complete records, official scoring, receipts, and source
identity agreement.  The current worktree is dirty; source identity is frozen
by hashes in the study root rather than by a new commit.

## V31 cached-statistics partial refresh — native panel complete — 2026-10-12

The runnable native scope is complete under
`results/v31_cached_refresh_20261012/`: the primary bounded `M=256` arm is
`attempt009`, and the 15-arm matched matrix is `attempt010`. All 16 runnable
arms have 154/154 records, complete receipts, official LongBench-v2-subset and
AIME26 summaries, zero receipt validation errors, zero unexpected LOCAL skips,
zero non-finite attention calls, zero order errors, and zero timed CUDA graph
captures. The frozen source hashes match the current source files.

The current V31 control scored 53.1% on the 64-cell LongBench-v2 subset and
54.44% AIME avg@k. Cached global-top-K arms scored 51.6% LongBench and
54.44–56.67% AIME with mean denoising counts near V31, but each still had
some cells above V31's per-problem call count. Bounded-swap arms scored
45.3–50.0% LongBench and 53.3–55.6% AIME and had 103–120 cells above V31's
call count. No arm passes the promotion gate; the panel is 154 cells rather
than the 503-cell audit. Clean timing remains paused.

Four frozen-spec variants remain diagnostic-only because native map wiring was
not available: separate online-value-only tie-break, full-information/full-V
tie-break, strict intersection, and filled intersection. Synthetic/reference
replay covers them; they are not claimed as native production results.

Done: native queue, official scoring, source-identity audit, fairness audit,
operator tables, completion marker, and sanitized report. Running: no worker.
Next: use the negative trajectory/accuracy evidence to decide whether to wire
the four diagnostic variants or abandon this selector before any timing run.

## Stable cheap refresh — preparation and predecessor correction — 2026-10-13

The governing user task starts a separate study at
`results/v31_cached_refresh_stable_20261013/`. HEAD remains `fce50a8b` on
`value-aware_cross-step-reuse_v2`; predecessor source bytes were independently
hash-validated and preserved privately before changes. The first cached-refresh
panel remains immutable. Its scores are measurements of executed code, but a
row/tile layout bug, CUDA no-op budget bug, mutable dense anchor, end-state dense
count and mixed clocks prevent clean intended-policy interpretation. Prior IoU
is consecutive-map IoU; C_gate was candidate-constant and unqualified. Per-item
N increases alone do not reject a method; the new gate is workload-separated
aggregate N/tail/cap behavior. A 154-cell panel can complete without a 503-cell
expansion. See the new specs/source_audit.json.

The new opt-in stable path uses correct layout, immutable dense anchors,
independent periodic clocks, explicit progress-dense disabling, request-lifetime
reason counters, hysteresis, persistence, event/cumulative caps and a full sparse
support row-mass guard. The CPU gate is 43 passed/3 CUDA skips. GPU and real
trajectory qualification remain pending; a collaborator's H100 worker is active
and must not be disturbed. Clean timing remains paused.

Stable-study preparation checkpoint: verified source commit `148e15f7` on
`value-aware_cross-step-reuse_v2`. The current CPU gate is 44 passed/3 CUDA
skips; all 16 pinned model-file hashes were independently verified. The
coordinator is waiting for the other H100 worker and has not started GPU
qualification or generation. It will run the GPU/FA4 gate, real trajectory
replay, repeated native observation-only qualification, then the 13-arm
154-cell development panel in four rotated resumable shards. Exact K, rejection
reasons, actual observations versus all-kept shortcuts, lifetime dense reasons
and selector/probe rectangles have explicit checks/counters. Clean timing stays
paused. No new accuracy result or completion marker exists.

Stable-study GPU gate passed 37/37 tests on the H100, including native FA4
retained-statistics parity and bitwise held-output/RNG invariance. Trajectory
`attempt001` then failed during model initialization with zero records when a
collaborator's next AIME worker acquired memory after the idle check; the failed
leaf and log are preserved. Commit `4d19b886` changes only resource waiting:
require the known external runner to exit and two minutes of sustained idleness.
All nine tested source files still match the completed GPU gate. The resumed
coordinator is waiting for the H100 and will use trajectory `attempt002`;
no new accuracy scoring has begun. Private monitoring checks every 30 minutes.


Stable-study diagnostic checkpoint — 2026-10-13: source `9e6346c3` passed
38/38 pinned H100 tests. Trajectory `attempt002` completed four requests,
620 snapshots and all five GLOBAL layers in both workloads. Retained-QK
statistics matched the dense observer within 1.91e-6. The first native
observation-only qualification matched three control output hashes and N
exactly, with zero mask updates. The second qualification is pending because
another H100 runner became active. Operator `attempt002` selected zero
hysteresis, persistence 2, event cap 2, cumulative cap 8 and removal guard
0.025 using only the frozen Q/K/V screen. An additional reporting-only replay
will supply pooled row-error quantiles and maxima, reversals, and observation
work before native development generation. Prior replay attempts remain
immutable. No development accuracy is scored; clean timing stays paused.


Stable-study native launch checkpoint — 2026-10-13: verified source commit
`8d87db1e`; generator bytes match both qualification rounds. H100 is available.
The gate passed 38/38 CUDA/FA4 tests; real operator attempt004 covers all five
GLOBAL layers in both workloads and matches the frozen production parameters
for every frequency. All 670 private Q/K/V files are fingerprinted. Both
three-cell repetitions have zero output-hash, N or T differences, including
updates-disabled observations. Frozen choice: hysteresis 0, persistence 2,
event cap 2, cumulative cap 8, removal guard 0.025, no probes. The 13-arm,
154-cell-per-arm development panel is starting in four rotated resumable
shards. No official development accuracy is scored yet. One H100 worker;
monitor every 30 minutes. Clean timing remains paused; 503 expansion is later.


## Stable cheap refresh completed — 2026-10-13

Verified reporting commit `875f01d5` on `value-aware_cross-step-reuse_v2`;
native generation bytes are frozen in the study execution identity, with all
native leaves recorded at `7ba92755`. The study at
`results/v31_cached_refresh_stable_20261013/` completed 13 arms x 154 cells
(2,002 cells), all 52 shards, official scoring, paired problem-clustered
analysis, and source/fairness checks. `final_complete.json` is present. Failed
trajectory/scoring attempts remain preserved. No GPU worker is running; H100
host verification shows 0 MiB / 0% utilization.

Conclusion: retain V31 and do not promote a cheap-refresh arm to 503 cells.
The fresh control scores 34/64 LongBench and 49/90 AIME, with workload mean N
240.27 / 275.50. The highest-accuracy candidate, stable no-progress s8, scores
35/64 / 55/90 but raises N by 22.29% / 3.04%, missing the frozen 2% trajectory
criterion. Stable progress s2 scores 31/64 / 49/90 with LongBench N +13.15%,
despite much lower churn and high consecutive-mask IoU. All no-progress cheap
arms have the same AIME correctness vector as the no-cheap hold baseline;
AIME GLOBAL sparsity is below 0.004% at this K, so it does not establish cheap
repair benefits. Accuracy intervals remain broad and do not establish
noninferiority. Clean timing remains paused and no speedup is claimed.

Done: independent corrected selector/cache/lifecycle; 38 CUDA/FA4 tests; 620
real snapshots with all 670 Q/K/V files fingerprinted; production-matched
operator replay; two native reproducibility/observation-only rounds with zero
hash/N/T differences; three additional legacy-lifecycle parity tests; native
matrix; official scorers and final receipts. Operator-only parameters are
hysteresis 0, persistence 2, event cap 2, cumulative cap 8, removal guard 0.025,
no probes. Sparse native outputs remain FA4; LOCAL, prefill and commits remain
dense; graph captures, budget errors and unexpected LOCAL skips are zero.

The report is `reports/final_report.md`; detailed workload results and paired
intervals are in `reports/native_workload_results.json`. Native source and
runtime differ from the older panel (GPU memory utilization 0.80 vs 0.85), so
historical N totals are not matched controls. The new control preserves the
inherited V31 selection/lifecycle rules. Legacy STATE.json paused campaigns
are unrelated and remain untouched. Running: none. Next: retain this negative
study; any outside-verification/value-safety refinement needs a new frozen
protocol. No timing or 503-cell audit is launched by this iteration.


## Refresh factor isolation completed — 2026-10-14

Verified freeze commit `be9e23dc` on `value-aware_cross-step-reuse_v2`.
The user requested analysis of existing native evidence and a complete
operator factorial before choosing 503-problem arms; no native expansion is
launched in this step. The previous 64-problem promotion veto is a historical
development-screen decision, not a general rejection of the method family.
New study: `results/v31_refresh_factor_isolation_20261014/`.

Done: source/receipt/publication validation of the completed native study;
38 paired native contrast records; 26 new factor/schedule/NumPy-oracle tests;
38 pinned CUDA/FA4 tests; raw/stable x progress on/off x interval 1/2/4/8
operator replay plus both held references. All 670 Q/K/V files were checked;
620 snapshots give 570 matched post-anchor frames per arm and 480 common
non-selection frames. All 2,550 cheap events match independent CPU maps;
maximum QK and score differences are 1.91e-6 and 1.64e-6. Budget errors,
stable cap errors and actual CUDA graph captures are zero. Completion,
artifact hashes, final report and integrity receipt are present. H100 released
and verified at 0 MiB / 0%. Existing native generation/source modules and
frozen result leaves remain unchanged; the inherited V31 baseline retains
Yuhan's cross-step-reuse provenance.

Conclusion: the native panel has 8/16 factor settings and cannot isolate
progress with cheap refresh. Stability has conditional native effects:
progress s2 -2 correct relative to raw; no-progress s1/s4/s8 +4/0/+8.
Those subset results are exploratory. Progress improves conditional operator
error at every matched setting, while stable lowers churn but has slightly
higher error than raw. Stable progress s8 has zero swaps because each
nonempty anchor epoch has only one cheap event, below persistence 2.

Running: none. Next: user selects 503 arms. Proposal: four crossed raw/stable
and progress on/off arms at s2, plus stable no-progress s1/s4/s8, both held
references and matched dense FULL/PIECEWISE/all-kept controls. This is a
conditional factor design, not the full native interaction factorial. Keep
output length and N/C with N, and use fresh source/runtime-matched controls.
Clean timing stays paused. No old frozen study, private source, or legacy
STATE.json pause is changed.
## Current-best optimized native panel — 2026-10-22 UTC

At verified source checkpoint `06ee4806`, user explicitly requests using the
current best kernels and proceeding to final multi-benchmark evaluation.
Kernel tuning stops for this campaign; synthetic V2 refresh dense parity is
still negative and is not claimed. Freeze
`results/optimized_refresh_benchmarks_20261022/attempt004/`; service
`dlm-optimized-refresh-20261022-a004.service` is active (launch receipt records
protocol/model/library/source hashes). It runs native qualification, then
independent full-request held-tile calibration per workload, then full audit and
clean benchmark shards, then official scoring. No final results yet.

Exact library `200354cb919fb6b8` uses fused current-V projection/packing in native
V2, with resident direct-paged held/carry execution. V31 uses direct paged
refresh above 4096 keys, contiguous below; all-kept now uses the same resident
consumer with full support. New universal JIT counters cover every arm.
Every measured input has an explicit untimed same-input warm request; all
warmup cost remains in resource receipts. Full model file hashes verified.
K128 on all short benchmarks; AIME 30x42/43/44, MATH500 500x42, HumanEval164x42;
LongBench-v2 full503x42 with K8192. Native decoding settings remain fixed.

This turn's operator qualification: 22 selected online/resident CUDA tests
passed; 9 fused-refresh/projection tests passed; 2 resident all-kept current-KV
and metadata tests passed after fixing a test receipt accessor. New attempts
001/002/003 are preserved as failed preparation/partial qualification
diagnostics. Attempt003 is sealed at 27 saved rows; it exposed audit-only
receipt assumptions and a first-canvas calibration limitation. No full panel
was generated there. Old 2026-10-21 attempt004 remains paused and immutable.
See `docs/OPTIMIZED_REFRESH_NATIVE_20261022.md` and the attempt README. Trust
`state.json`, service status, markers, and exact receipts over this launch
snapshot. Require `final_complete.json` before final multi-benchmark claims.

2026-11-11 10:28UTC resource closure for online-value investigation: tested
reservation release verified DEFAULT/0MiB/noGPUclients; publication/attempt001/
resource_release.json. Main-agent CPU scientific review pending.

## 2026-11-13 — C-gate allocation isolation prepared

Continued from the reviewed `v2/C_gate_refinement` investigation. CPU-only
analysis of the independently reviewed numeric records is in
`results/llada_cgate_recalibration_20261113/attempt001/`; the prospective
protocol is `docs/LLADA_CGATE_RECALIBRATION_20261113.md`. Historical native
C-gate AIME sparsity is 44.931% pooled (34.057% mean request) versus BLASST
51.015% (48.878% mean request), with a 5.14–7.10 percentage-point deficit in
each prompt tercile. The next arm therefore keeps native C-gate/sampler/
consumer/reuse unchanged and independently count-calibrates only its threshold
before any formula change. No native request was launched.

Done: read-only numeric allocation audit, privacy/link checks, 20 relevant
CPU tests, and CUDA preflight. Running: none. Blocker: `nvidia-smi` cannot
communicate with the driver and the pinned PyTorch environment reports no CUDA
devices. The new spec and analysis are uncommitted because the repository's
`.git` index is read-only; no existing files were staged or reset. Next: after
a fresh successful driver/process check, commit the frozen spec, acquire the
authorized persistent reservation, run count-only calibration, then the
focused native panel with a fresh runtime-matched control.

## 2026-11-23 — GraphWalks follow-up blocked at runtime preflight

The follow-up was bound to source `b5c2d608` and the first 12 unexposed 90K BFS graphs in immutable attempt007. Attempts 005 and 006 retain failed reservation and manifest-preflight evidence. Attempt007 stopped before model launch because the pinned `ljy_dlm` interpreter has no `vllm` module. The only discoverable fallback is vLLM 0.26.0 with Torch 2.11 and Triton 3.6, which fails the sealed vLLM 0.30/Torch 2.13/Triton 3.7 identity. No replay, calibration, pilot, official rescore, timing, or confirmation evidence was generated. The H100 reservation was released and returned to Default with no compute clients.
[Attempt007 preflight](results/diffusiongemma_graphwalks_global_20261121/attempt007/preflight.json) · [Status summary](results/diffusiongemma_graphwalks_global_20261121/attempt007/summary.md)

## 2026-11-23 — GraphWalks 90K pilot completed with unmatched adaptive points

Attempt012 used the recovered PYTHONPATH overlay and a fresh lease. Corrected FULL, PIECEWISE and repaired all-kept matched the archived control outputs, trajectories, support sequences, counts and scores on both qualification inputs. The five-arm 12-graph 90K BFS pilot completed and was independently rescored with the pinned official grader. Exact mass at budget 384 achieved 76.30% GLOBAL skip with F1 0.3214. BLASST-CTI at parameter 9.5 achieved 76.12% with F1 0.3117. V2 at 0.0115 achieved 95.38% with F1 0.1704, and C-gate at 0.03 achieved 90.24% with F1 0.2653. The adaptive points are unmatched to the planned 74% target. The pilot point estimates favor exact mass and BLASST over corrected FULL, while V2 is negative and C-gate is inconclusive. The 45K native-state replay and clean timing were not completed, and no 26-graph confirmation was opened.
[Attempt012 pilot summary](results/diffusiongemma_graphwalks_global_20261121/attempt012/pilot_summary.md) · [Cross-lease controls](results/diffusiongemma_graphwalks_global_20261121/attempt012/cross_lease.json)

## 2026-11-23 — GraphWalks replay completed; pilot remains unmatched for adaptive arms

Attempt013 completed the limited native-state replay on one archived BFS development row at 45K and one at 90K for exact mass, BLASST-CTI, V2-CTI and C-gate V2-CTI. All arms reached call 1 and call 5, matched contiguous and paged discovery summaries exactly, and preserved native support and trajectory parity. Refresh candidate/reference clean ratios were 1.0127/1.0097 for mass, 1.0134/1.0196 for BLASST, 1.0041/1.0113 for V2, and 1.0036/0.9976 for C-gate. None was promoted. This is a limited replay diagnostic, not the full six-question replay stratum. Attempt012’s 60-request pilot remains the primary fresh quality result. Clean timing and 26-graph confirmation were not run.
[Replay summary](results/diffusiongemma_graphwalks_global_20261121/attempt013/summary.md) · [Replay completion](results/diffusiongemma_graphwalks_global_20261121/attempt013/final_complete.json)

## 2026-11-24 — Gate 0 host execution and partial closeout

Gate 0 campaign `results/gate0_baseline_defect_20261123/` ran on the host-level H100 lease in reservation attempt002 after sandbox attempt001 was preserved with its `no new privileges` failure. Gate 0A completed corrected DiffusionGemma FULL, PIECEWISE and repaired all-kept controls on an exposed 45K BFS item with `FIX_51994=1` and the campaign-local `FA4_LOCAL_FIX`. The clean FULL request was 26.179 s for 682 denoising forwards and 51 canvases. The all-kept wrapper was 34.036 s with identical trajectory counts. The CUDA-graph microbench recorded 112 measured rows across D=128 and D=512. LLaDA2.2-mini loaded and completed a short 32-token native smoke. Its 120K smoke was retained as an OOM probe. The optional third model was deferred because no local DreamReasoner or Fast-dLLM v2 checkpoint was available.

Gate 0B sealed control reuse and verified the selector-plugin contract for SparseD, MAGE, RISA-read-plan, Step-dLLM, Exact Mass, BLASST-CTI, V2-CTI and Cumulative Full-D. Native generation for the four newly named external plugins was not connected to the pinned production adapter in this attempt. Gate 0C completed a 22-snapshot shared-state projection audit with 3,520 aggregate rows. The H100 lease was released and verified in Default mode with 1 MiB driver baseline memory, zero compute clients and zero uncorrected ECC errors.

The final report is `results/gate0_baseline_defect_20261123/final_report/attempt001/summary.md`. This is a partial Gate 0 closeout pending native external-plugin generations.

## 2026-11-24 — Gate 0 Attempt 002 corrected H100 artifacts

Attempt 002 preserved Attempt 001 and used reservation attempt003 on the host. The corrected FA4 wrapper injected the campaign-local `flash_fwd_sm90.py` before vLLM import and asserted `FIX_51994=1` and `FA4_LOCAL_FIX=1`. FULL, PIECEWISE and all-kept controls completed on exposed `gw-611` and `gw-664`. The full-layer SM90 microbench produced 416 rows. The shared-state audit covered 30 snapshots, all requested scales, live rows, skip levels, shortlists and Core+Value sweeps. A native LLaDA SparseD one-item smoke and a native DiffusionGemma SparseD audit-only smoke reached the real FA4 consumers. Full external RULER and GraphWalks coverage for SparseD, MAGE, RISA-read-plan and Step-dLLM remains pending. Attempt 002 is therefore a verified partial closeout, not a complete Gate 0 sign-off. The H100 was released and verified Default, 1 MiB, zero clients and zero uncorrected ECC errors.

[Attempt 002 report](results/gate0_baseline_defect_20261123/final_report/attempt002/summary.md) · [GPU release verification](results/gate0_baseline_defect_20261123/final_report/attempt002/gpu_release_verification.json)

## 2026-11-25 — Gate 0 Attempt 003 native external cells complete

Attempt 003 completed the native external selector cells on the host H100 reservation `attempt004`. SparseD, MAGE, RISA-plan and Step-dLLM each completed 15 exposed GraphWalks 45K BFS requests at B256 and B64 with audit/support replay/warmup/clean markers. LLaDA2.2-mini completed all four selectors at 70%, 95% and 97% on the 13-row frozen development manifest. The LLaDA 130-row curve source remains sealed and the native cells are labeled dev13.

Gate 0C captured 15 real 45K DiffusionGemma Q/K/V snapshots with at least 700 tiles and produced 46,080 sanitized Full-D/projected-V rows. Full-D BF16 retained more value-selected needles than projected ranks in every audited regime. The corrected GEMM identity microbench has 32 H100 rows. Full-D remains the Gate 1 value representation.

Done: native selector runs, selector unit tests, projection audit, matrix, clean timing probe, report and release verification. Running: none. Follow-up: independent GraphWalks rescoring and a separately pinned RULER32K/HumanEval/AIME runner are still required before those cells can enter the verified quality ledger. H100 release is verified Default, 0 MiB, 0 clients and 0 uncorrectable ECC errors. The final report is `results/gate0_baseline_defect_20261123/final_report/attempt003/summary.md`.

## 2026-11-27 — Gate 0 Option B Attempt 004 complete

Branch `multi-models`, base commit `e182b410`. Verified 44 immutable
generation shards and 4,904 scored requests. Released H100 reservation
`attempt006` before CPU scoring. Fresh driver checks showed Default mode,
0 MiB, zero compute clients and zero uncorrected ECC errors. All eight pinned
selector tests passed. The closeout receipt records source hashes because
Git metadata is mounted read-only.

The final matrix covers 36 external cells, 33 sealed control rows and 204
paired contrasts. B1 reproduces official equal-task RULER scores and verifies
zero captures on all 1,560 clean replays. B2 corrects the inline HumanEval
extractor failure and scores all 1,312 outputs from saved tokens. B3 verifies
independent decode and functional score parity for all 1,312 outputs. B4
scores 720 outputs with exact 30-problem by three-seed coverage per cell.

The B2 replay timer lacks clean timing qualification. B3 and B4 collected
audit timing only and use a different output cap and RNG derivation from the
sealed DiffusionGemma controls. B2 Step-dLLM used log-mass ranking. These
comparability limits carry forward to the supervisor synthesis. No Option B
generation or scoring tasks remain active.

[Attempt 004 closeout](results/gate0_baseline_defect_20261123/final_report/attempt004/summary.md) ·
[Completion marker](results/gate0_baseline_defect_20261123/final_report/attempt004/final_complete.json) ·
[Receipt](results/gate0_baseline_defect_20261123/final_report/attempt004/receipt.json) ·
[GPU release verification](results/gate0_baseline_defect_20261123/final_report/attempt004/gpu_release_verification.json)

## 2026-12-02 — Gate 1.5 Stage 0 complete, GPU execution blocked

The Gate 1.5 tail-compensation implementation and 12 CPU tests are present at
`experiments/gate1_5_tail_comp.py` and `tests/test_gate1_5_tail_comp.py`. Stage 0
verified exact merge, BOS alias splitting, query-drift convexity and synthetic
Hoeffding cases. The pinned vLLM overlay imported, but the pinned Torch probe
reported zero CUDA devices and `nvidia-smi -L` could not communicate with the
driver. No reservation was acquired, no exposed data or Gate 2 reserve was
touched, and Filters 1–2 did not run. The canonical blocked-attempt report is
`results/gate1_5_tail_diag_20261202/final_report/attempt001/summary.md`.

Done: read-only handoff and review audit, CPU implementation, 12 tests,
static FA4 source audit, privacy-safe blocked closeout and receipt. Running:
none. Blocker: CUDA device visibility and driver communication on the execution
host. Next: restore the intended H100 runtime, rerun Stage 0 numeric FA4 LSE
parity, acquire the prescribed reservation, then start Filter 1.

## 2026-12-02 — Gate 1.5 attempt002 host Stage 0 and control closeout

The host H100 was verified and held under reservation attempt002. Stage 0 FA4
numeric parity passed for LLaDA D128 and DiffusionGemma D512 with maximum
natural-log LSE error 1.91e-6 and confirmed scale absorption. Fresh operator
controls completed with zero timed captures and compiles, including native
DiffusionGemma GW-45K shape L=46080 at B64 and L=131072 at B102. The exact
prescribed 10 RULER4K plus 3 GW-45K same-state tensor captures were unavailable
in the sealed workspace, so Filter 1 was not run and no substitute cohort was
used. No tail estimator was nominated or timed. The H100 was released and
verified Default, 0 MiB, zero compute clients and zero uncorrected ECC errors.

Report: `results/gate1_5_tail_diag_20261202/final_report/attempt002/summary.md`.
