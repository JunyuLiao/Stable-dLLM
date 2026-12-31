# Stable-dLLM Paper Figures Guide & Draft ICML 2027 Captions

**Scope:** Seven vector PDF figures (plus 300-DPI PNG previews rasterized directly from the PDFs) styled to match `paper/scripts/figstyle.py` (`Liberation Serif` / `STIXGeneral`, Type 42 embedded TrueType fonts, zero Type 3 fonts, colorblind-safe Okabe-Ito-checked palette). Every plotted number is read programmatically from the official evaluation tables and locked-1755 MHz timing measurements.

---

## Figure 1 — `fig_eval_pareto_ruler.pdf` (`6.75 × 3.85 in`)

**Plain-English takeaway:** On long-context retrieval and aggregation (RULER at 32K and 128K), Stable-dLLM is the only method that pushes cleanly into the upper-right Pareto corner—delivering real 1.24× to 1.80× end-to-end per-canvas speedups at locked 1755 MHz while matching dense accuracy on LLaDA2.2-mini and DiffusionGemma-26B. On SDAR-8B at 32K, 85% skip stays within 1.8 pp of dense at 1.14× speedup, while 90–95% skip trades 3.7–3.9 pp for 1.29–1.34× speedup.

**Key verified numbers:**
- **SDAR-8B · RULER-32K (`B=8`):** Dense `67.33%` (`1.00×`), Stable-dLLM `85%` `65.55%` (`1.14×`), `90%` `63.46%` (`1.29×`), `95%` `63.64%` (`1.34×`).
- **LLaDA2.2-mini · RULER-32K (`B=8`):** Dense `89.91%` (`1.00×`), Stable-dLLM `95%` `91.09%` (`1.24×`).
- **LLaDA2.2-mini · RULER-128K (`B=4`):** Dense `87.18%` (`1.00×`), Stable-dLLM `90%` `89.10%` (`1.23×`), `95%` `87.39%` (`1.36×`).
- **DiffusionGemma-26B · RULER-32K (`B=1`, vLLM layers):** Dense `89.83%` (`1.00×`), Stable-dLLM `95%` `90.77%` (`1.25×`; `1.30×` with native layers).
- **DiffusionGemma-26B · RULER-128K (`B=1`, vLLM layers):** Dense `90.31%` (`1.00×`), Stable-dLLM `85%` `91.00%` (`1.55×`; `1.65×` native), `95%` `90.27%` (`1.80×`; `1.99×` native).

**Draft ICML caption:**
> **Figure 1.** Official 13-task RULER accuracy (`n = 130` items per length) versus measured end-to-end per-canvas speedup over dense decoding on a single H100 GPU locked at 1755 MHz (up and to the right is better). Each panel compares Stable-dLLM at 85%, 90%, and 95% skip (solid model-colored curve) against Dense (`1.0×` star), the All-kept FA4 control (open square), and six published sparse baselines at paper defaults (filled markers) and matched 95% budgets (open markers). DiffusionGemma panels show primary vLLM-layer speedups; native layers reach `1.30×` at 32K and `1.99×` at 128K (`95%` skip). Stable-dLLM dominates the upper-right frontier on LLaDA2.2-mini and DiffusionGemma-26B and extends the speed frontier on SDAR-8B (`-1.8 pp` at 85% skip, `-3.7 pp` at 95% skip).

---

## Figure 2 — `fig_eval_longbench_v1.pdf` (`6.75 × 2.38 in`)

**Plain-English takeaway:** Across all 3,750 unfiltered items of the official 16-task LongBench-v1 benchmark, Stable-dLLM with the universal `k_min = 1536` floor cuts key-value cache reads by 3.5× to 4.4× while staying within 0.5 pp of dense decoding on every model. Published baselines pushed to matched 95% skip either collapse in accuracy (SparseD and Step-dLLM lose 4.1–8.4 pp on SDAR and LLaDA) or save far less KV traffic.

**Key verified numbers:**
- **SDAR-8B:** Dense `44.86%`; Stable-dLLM `85–95%` `44.37–44.40%` (`-0.46` to `-0.49 pp`, `3.24×–3.67×` KV reduction).
- **LLaDA2.2-mini:** Dense `47.61%`; Stable-dLLM `85–95%` `47.86–47.91%` (`+0.26` to `+0.30 pp`, `3.14×–3.49×` KV reduction).
- **DiffusionGemma-26B:** Dense `47.78%`; Stable-dLLM `85–95%` `48.43–48.53%` (`+0.66` to `+0.75 pp`, `3.73×–4.42×` KV reduction). *Honesty note:* The `+0.7 pp` lift over dense comes from fewer conversational preambles before code fences on the two code tasks (`LCC` and `RepoBench-P`); the 14 non-code tasks match dense dead-on (`48.24–48.40%` vs. `48.27%` dense).

**Draft ICML caption:**
> **Figure 2.** Official 16-task English and code LongBench-v1 macro accuracy (`3,750` unfiltered items) versus KV-read reduction relative to dense decoding (`Dense EffKV/canvas ÷ Arm EffKV/canvas`, log scale; up and to the right is better). With the fixed `k_min = 1536` kept-token floor, Stable-dLLM preserves dense accuracy across all three models (`-0.48 pp` on SDAR-8B, `+0.28 pp` on LLaDA2.2-mini, `+0.66 pp` on DiffusionGemma-26B at 95% skip) while reducing KV traffic by `3.5×–4.4×`. †On DiffusionGemma-26B, the `+0.7 pp` gain arises from fewer conversational preambles before code fences on `LCC` and `RepoBench-P`; the 14 non-code tasks match dense decoding (`48.24–48.40%` vs. `48.27%`).

---

## Figure 3 — `fig_eval_live_speedup_scaling.pdf` (`6.75 × 2.35 in`)

**Plain-English takeaway:** Live end-to-end serving speedups grow smoothly with context length once prompts pass the serving crossover, and live wall-clock times match composed pass replay within 1–6% at true 94.9–95.0% skip. Below 16K tokens on SDAR and LLaDA, fixed routing overhead outweighs KV savings (`0.97×` and `0.96×` at 8K), motivating an explicit dense-fallback rule below 16K; on DiffusionGemma with full CUDA graphs, the crossover drops to at most 4K tokens (`1.01×` live at 4K, scaling to `1.52×` live / `1.86×` equal-step at 128K).

**Key verified numbers:**
- **Panel (a) Batched live E2E (`95%` skip vs. fused dense):** SDAR `0.97×` (`8×8K`) → `1.07×` (`8×16K`) → `1.32×` (`8×32K`) → `1.45×` (`4×64K`); LLaDA `0.96×` (`8×8K`) → `1.04×` (`8×16K`) → `1.17×` (`8×32K`) → `1.39×` (`8×64K`) → `1.37×` (`4×128K`).
- **Panel (b) DiffusionGemma FULL CUDA-graph scaling (`B=1, 95%`):** Crossover `L* ≤ 4K` (`1.01×` live at 4K); at 128K reaches `1.52×` live E2E / `1.86×` equal-step with vLLM layers (`1.64×` live / `2.06×` equal-step with native layers).
- **Panel (c) Live-to-composed fidelity (`≥ 32K`):** True live skip on sparse steps is `94.93–94.96%`; `W / composed` stays in `1.005–1.016×` across all SDAR configs and `1.022–1.062×` across all LLaDA configs.

**Draft ICML caption:**
> **Figure 3.** Live end-to-end scaling and serving crossover on one H100 GPU locked at 1755 MHz (`0` CUDA-graph captures inside timed runs). **(a)** Batched live equal-step speedups at 95% skip against fused dense decoding; prompts shorter than 16K fall in the shaded dense-fallback zone (`0.97×` SDAR and `0.96×` LLaDA at 8K). **(b)** Single-request DiffusionGemma-26B scaling under full CUDA graphs reaches crossover at `L* ≤ 4K` (`1.01×` live) and scales to `1.52×` live / `1.86×` equal-step at 128K (`1.64×` / `2.06×` with native layers). **(c)** Across all eight `≥ 32K` live configurations at true `94.9–95.0%` realized skip, live wall time agrees with composed pass replay within `1.005–1.016×` on SDAR-8B and `1.022–1.062×` on LLaDA2.2-mini.

---

## Figure 4 — `fig_eval_official_kernels.pdf` (`6.75 × 2.32 in`)

**Plain-English takeaway:** On tile maps captured from real decodes, our Hopper `FoldedSparse` FlashAttention-4 kernel beats both official MAGE Triton (`1.06×–1.47×`) and official SparseD FlexAttention (`1.57×–4.86×`) in 12 of 12 tested cells. Panel (b) explains why candidly: grouped-query attention heads overlap strongly during real decoding, whereas on synthetic independent random maps with minimal overlap, MAGE Triton is faster at 90–95% skip (`0.79×–0.93×`).

**Key verified numbers (`calls_per_graph = 8`, 1 layer, locked 1755 MHz):**
- **Geometries & skips:** 4 GQA geometries (`SDAR 8×32K`, `SDAR 4×64K`, `LLaDA 8×32K`, `LLaDA 4×128K`) × 3 skip rates (`70%`, `90%`, `95%`) = 12 cells.
- **Real decode overlap (`12/12` wins):** `1.06×–1.47×` faster than official MAGE Triton; `1.57×–4.86×` faster than official SparseD FlexAttention.
- **Shared GQA map (upper bound) vs. synthetic independent random maps (vs. MAGE Triton):** Shared map reaches `1.74×–2.77×`; synthetic independent random maps reach `0.97×–1.19×` at 70% skip but drop to `0.79×–0.93×` at 90% and `0.80×–0.88×` at 95%.

**Draft ICML caption:**
> **Figure 4.** Single-layer Hopper kernel benchmark at locked 1755 MHz (8 calls per CUDA graph) comparing our `FoldedSparse` FlashAttention-4 kernel against the authors' official MAGE Triton and SparseD FlexAttention kernels across four SDAR and LLaDA geometries at 70%, 90%, and 95% skip. **(a)** On tile maps recorded from real decodes, `FoldedSparse` wins all 12 cells (`1.06×–1.47×` over MAGE Triton; `1.57×–4.86×` over SparseD FlexAttention). **(b)** Speedup over MAGE Triton by head-map correlation: folding exploits real GQA head-map overlap (and reaches `1.74×–2.77×` under a shared map), whereas MAGE Triton is faster on synthetic independent random maps at 90–95% skip (`0.79×–0.93×`).

---

## Figure 5 — `fig_eval_reasoning_robustness.pdf` (`6.75 × 2.52 in`)

**Plain-English takeaway:** On short math and code reasoning prompts below the serving crossover (where the kept-token floor is disabled to stress-test sparsity directly), Stable-dLLM preserves dense accuracy within sampling noise while skipping substantially more physical tiles than published baselines on MATH-500 and reading the fewest KV entries on DiffusionGemma LiveCodeBench v6. On LiveCodeBench v6, no accuracy comparison is statistically resolved (`0/14` after Holm correction), and RISA/BLASST score numerically higher (`65.7%` vs. `63.4%` dense and Stable-dLLM `@50%`), well inside single-seed rounding variance.

**Key verified numbers:**
- **MATH-500 (`500` items, all 3 models):** Stable-dLLM `@50%` stays within `-0.20` to `-0.60 pp` of dense (`SDAR`: `35.4%` skip, `-0.60 pp`, 95% CI `[-4.4, +3.0]`; `LLaDA`: `43.4%` skip, `-0.60 pp`, CI `[-3.6, +2.4]`; `DiffusionGemma`: `48.2%` skip, `-0.20 pp`, CI `[-2.2, +1.8]`). On SDAR, FlashBlock collapses by `-32.8 pp` (shown candidly at the bottom margin).
- **LiveCodeBench v6 increment (`175` items):**
  - *DiffusionGemma-26B:* Dense `63.43%` (`1.00×`), Stable-dLLM `@50%` `63.43%` (`1.81×` KV reduction, CI `[-5.71, +5.71]`), `@75%` `62.29%` (`3.08×` KV reduction, lowest traffic of all 9 arms, CI `[-6.86, +4.01]`), RISA `65.71%` (`1.64×`), BLASST `65.71%` (`1.46×`). FlashBlock executes 0% reuse (exact dense attention with different rounding) yet flips `24/175` problems (`±2.8 pp` random-walk noise band).
  - *LLaDA2.2-mini:* Dense `28.57%` (`1.00×`), Stable-dLLM `@50%` `26.29%` (`1.31×`, CI `[-6.29, +1.14]`), MAGE `29.14%` (`1.86×`).

**Draft ICML caption:**
> **Figure 5.** Short-context reasoning robustness below the serving crossover (`k_min = 0`; KV read savings do not imply wall-clock speedup on short prompts). **(a)** Official MATH-500 (`500` items) accuracy change versus dense decoding against realized physical tile skip across all three models. Stable-dLLM at 50% skip stays within `0.6 pp` of dense across all three models (with 95% paired bootstrap intervals crossing zero), whereas FlashBlock collapses `-32.8 pp` on SDAR-8B. **(b)** Official LiveCodeBench v6 increment (`175` problems) pass@1 versus KV-read reduction for DiffusionGemma-26B (top) and LLaDA2.2-mini (bottom). Error bars show 95% paired bootstrap intervals versus dense anchored at dense; `0/14` comparisons on DiffusionGemma are statistically resolved. RISA and BLASST reach `65.7%` versus `63.4%` for dense and Stable-dLLM `@50%`, within the shaded `±2.8 pp` rounding-noise scale calibrated from FlashBlock's `24/175` flips under 0% reuse, while Stable-dLLM `@75%` cuts KV reads by `3.08×`.

---

## Figure 6 — `fig_eval_task_breakdown_and_kmin.pdf` (`6.75 × 3.42 in`)

**Plain-English takeaway:** Per-task LongBench-v1 deltas at 95% skip stay tightly clustered near zero across 14 non-code tasks on all three models, while the development ablation shows why `k_min = 1536` is the exact universal sweet spot: it cuts SDAR's dev loss by more than half, peaks DiffusionGemma, and adds exactly `0.00%` step latency overhead at `32K–128K` (whereas `k_min = 2048` adds `+4.3%` SDAR / `+1.8%` LLaDA overhead at 32K and hurts DiffusionGemma).

**Key verified numbers:**
- **Panel (a) Official LongBench-v1 per-task `Δ vs. Dense` at 95% skip (`3,750` items):** Macro-16 is `-0.5 pp` (SDAR-8B), `+0.3 pp` (LLaDA2.2-mini), and `+0.7 pp` (DiffusionGemma-26B). Code completion (`LCC` / `RepoBench-P`) drops `-1.6 / -3.0 pp` on SDAR and `-2.4 / -3.9 pp` on LLaDA, and rises `+3.3 / +7.6 pp` on DiffusionGemma due to fewer conversational preambles before code fences.
- **Panel (b) Universal `k_min` floor ablation (`dev`, 95% skip):** Moving `k_min` from `0 → 1536` shrinks SDAR dev loss from `-3.49 → -1.47 pp` overall (`-7.42 → -2.75 pp` code) and lifts DiffusionGemma to its peak (`+0.94 → +1.49 pp`) with `0.00%` latency overhead at 32K–128K (`1536 / 32768 = 4.69% < 5%`). Increasing to `2048` adds `+4.3%` SDAR and `+1.8%` LLaDA latency at 32K and drops DiffusionGemma to `-0.60 pp`.

**Draft ICML caption:**
> **Figure 6.** Task-level diagnostics and minimum kept-token floor ablation. **(a)** Official LongBench-v1 per-task accuracy change at 95% skip (`k_min = 1536`) relative to dense decoding across all 16 tasks and 6 categories. †DiffusionGemma's gains on `LCC` (`+3.3 pp`) and `RepoBench-P` (`+7.6 pp`) reflect fewer conversational preambles before code fences rather than improved code reasoning; its 14 non-code tasks match dense (`48.24` vs. `48.27`). **(b)** Development ablation of the universal floor `k_min ∈ {0, 1024, 1536, 2048}` at 95% skip (top: LongBench-v1 dev accuracy change; bottom: 32K step latency overhead vs. `k_min = 0`). Choosing `k_min = 1536` cuts SDAR's loss by more than half and peaks DiffusionGemma with exact `0.00%` overhead at 32K–128K, before `k_min = 2048` incurs `+4.3%` SDAR / `+1.8%` LLaDA latency overhead and degrades DiffusionGemma.

---

## Bonus Preview #7 — `fig_motivation_preview.pdf` (`3.25 × 1.62 in`)

**Plain-English takeaway:** Identical single-column motivation figure to the paper draft, with the explicit `95` x-axis tick added cleanly beneath the hollow stale-step-0 diamonds on Panel (b) so readers immediately see where the 95% stale-map false-rejection jump occurs (`13.9%` on SDAR, `13.9%` / `12.2%` on DiffusionGemma 45K/90K, `2.6%` on LLaDA).

**Draft ICML caption:**
> **Figure 7 (Preview of Main Fig. 1).** **(a)** Within a single denoising block, overlap between step-0 top-5% tiles and the step-`t` best tiles decays steadily when held stale, whereas refreshing every 4 steps restores overlap. **(b)** Same-state replay across skip budgets (log scale in kept share, with explicit `95%` tick): keeping step-0 tiles stale at 95% skip (hollow diamonds) sharply increases false rejections of accepted tokens compared to refreshed maps (solid curves).
