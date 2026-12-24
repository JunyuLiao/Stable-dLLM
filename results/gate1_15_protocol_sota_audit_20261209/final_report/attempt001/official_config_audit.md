# Gate 1.15 Stage 0: Official Model & Benchmark Configuration Audit (D-049)

Date 2026-12-10. CPU-only audit; no GPU lease was held. Machine-readable version:
[official_config_matrix.json](official_config_matrix.json). Sealed-cohort metadata:
[sealed_cohort_inventory.json](sealed_cohort_inventory.json) (metadata only; ID sets as SHA-256 commitments).

Sources were read from the pinned local publisher snapshots and the official repositories fetched read-only
into `private/sota_refs/` (`JetAstra/SDAR @ 4c2749ba`), plus `reference/RULER @ c3f5e3b4`,
`reference/LongBench @ 2e00731f`, `reference/NeMo-Skills @ bcf059af` and `scripts/v27_humaneval.py`.

## Verdict

- **No material sampler difference on any model.** Every runner either matches the publisher default or uses one of
  the publisher's documented settings. The optional official-config dense check (Stage 2 item 2) is therefore not
  required and was not run.
- **The handoff's LLaDA expectation is refuted.** The pinned `modeling_llada2_moe.py` has no `threshold=0.95` or
  `temperature=1.0` default. Its `generate()` defaults are threshold 0.5, editing 0.0, temperature 0.0.
- **Four benchmark-level discrepancies, each resolved by a Gate 2 lock** (PI sign-off with the protocol):
  1. AIME26 output cap: DG sealed controls used 8192, the Gate 0 B4 external cells used 32768. Lock 32000 for every
     model and arm. This is the largest cap that fits SDAR's 32,768-token context.
  2. AIME26 / DG seed law: two different RNG derivations. Lock one law with fresh seeds.
  3. RULER 32K output caps: the exposed 32K cohorts used 128 for every task. Official RULER per-task caps are
     niah 128, vt 30, cwe 120, fwe 50, qa 32. Lock the official per-task caps at 4K/32K/128K.
  4. LongBench-v2 temperature: official `pred.py` uses temperature 0.1. Native decoding is fixed in this study.
     This is disclosed, not changed.
- **Three sealing findings change the Gate 2 plan** (section "Sealed cohorts" below):
  - AIME26 and LongBench-v2 are previously examined, not unseen.
  - No unseen RULER split exists on disk.
  - The only untouched GW-45K stratum with n = 31 is the parent-finding task, not BFS.

## Model audit

### LLaDA2.2-mini (`inclusionAI/LLaDA2.2-mini`; local snapshot under `results/multi_model_value_20261030/attempt001/private/models/llada22`)

| Parameter | Official publisher default | Current repo runner | Gate 2 lock | Source | Status |
|---|---|---|---|---|---|
| block_length | 32 | 32 | 32 | `generate()` default; README best practice | match |
| steps / block | 32 | 32 | 32 | `generate()` default | match |
| threshold | 0.5 | 0.5 | 0.5 | `generate()` default; README example; SGLang JointThresholdInDel | match |
| editing_threshold | 0.0 | 0.0 | 0.0 | `generate()` default | match |
| max_post_steps | 16 | 16 | 16 | `generate()` default | match |
| temperature / top_p / top_k | 0.0 / None / None | 0.0 / None / None | same | README best practice | match |
| eos_early_stop | `generate()` False; README example True | True | True | README example | documented choice |
| EOS / mask IDs | 156892 / 156895 | 156892 / 156895 | same | `generate()` defaults; config eos [156892, 156900] | match |
| chat template | `chat_template.jinja` (sha 17fbfd9f), add_generation_prompt | same | same | `scripts/ruler/llada4k.py` | match |
| context | 131072, rope θ 3e6, partial rotary 0.5 | 4K/32K/128K panels | same | `config.json` | match |
| output length | README suggests 32768 for open generation | per-benchmark caps | official benchmark caps | README | documented choice |
| attention | HF SDPA | dense SDPA FLASH; sparse FA4 FoldedSparse; SOTA arms use the shared exact consumer | same | Gate 1.8 / 1.14 runners | match |

### SDAR-8B-Chat-b32 (`JetLM/SDAR-8B-Chat-b32`; local, untouched: `results/gate1_14_model3_sdar_onboard_20261209/private/models/sdar_8b_chat_b32`)

| Parameter | Official publisher default | Current repo runner | Gate 2 lock | Source | Status |
|---|---|---|---|---|---|
| block_length | 32 (b32 checkpoint); `generate.py` CLI default 4 is for b4 checkpoints | 32 | 32 | model name; `generate.py` | match |
| denoising_steps | = block_length | 32 | 32 | `evaluation/opencompass/configs/eval_sdar_hf.py`, `eval_sdar_lmdeploy.py` | match |
| remasking | `low_confidence_dynamic` (`generate.py`); `low_confidence` (OpenCompass HF) | low_confidence_dynamic | same | `generate.py` L28 | documented choice |
| confidence threshold | 0.85 (`generate.py`), **0.9 (README dynamic example)**, 0.95/1.0 (OpenCompass tables) | 0.9 | 0.9 | README L113 | documented choice |
| sampling | greedy (README L160/L182; OpenCompass top_k=1). `generation_config.json` (do_sample, 0.6/20/0.95) is the inherited Qwen3 AR setting (README L222) | greedy | greedy | README | match |
| mask / stop IDs | 151669 / 151645, 151643 | same | same | OpenCompass generation_kwargs; config | match |
| context / RoPE | 32768, θ 1e6 | same; Transformers 5.12 RoPE restore in `gate1_14_sdar_runtime.load_model` | same | `config.json`; Gate 1.14 | match |
| gen_length | 4096 (OpenCompass) | RULER32K 128 uniform; RULER4K official per task; HumanEval 1024 | official per-task RULER; HumanEval 1024; AIME26 32000 | `eval_sdar_hf.py` | discrepancy resolved |

### DiffusionGemma-26B-A4B-it (`google/diffusiongemma-26B-A4B-it @ f7f5b7f5`)

| Parameter | Official publisher default | Current repo runner | Gate 2 lock | Source | Status |
|---|---|---|---|---|---|
| canvas_length | 256 | 256 | 256 | `config.json`; `native.py` diffusion_config | match |
| max_denoising_steps | 48 | 48 | 48 | `generation_config.json` | match |
| confidence / stability | 0.005 / 1 | native | native | `generation_config.json` | match |
| temperature schedule | t_max 0.8 → t_min 0.4; EntropyBound 0.1 | native (vLLM `SamplingParams(temperature=1.0)` pass-through) | native | `generation_config.json` | match |
| EOS | [1, 106, 50] | native | native | `generation_config.json` | match |
| thinking | template switch | ON (GW / AIME / HumanEval) | ON | GW `prepare.py` | match |
| context | 262144 | 131072 | 131072 | `config.json`; `native.py` | match |
| kernel pins | — | FA4_LOCAL_FIX=1, FIX_51994=1 asserted | same, asserted per worker | `gate1_8_dg_runner.py` | match |
| **AIME26 cap** | — | **8192 (sealed controls) vs 32768 (Gate 0 B4 external)** | **32000, all arms** | Gate 0 final report attempt004 B4; fresh-methods attempt004 `protocol.json` | **discrepancy resolved** |
| **seed law** | — | `seed\|suite\|key` (Gate 0) vs `dg_fresh\|suite\|id\|seed` (controls) | one law, `gate2\|suite\|id\|seed`, seeds 1001/1002/1003 | `gate0_attempt004_report.py` L377 | **discrepancy resolved** |

The B4 controls ending at the 8192 cap on 35/90 requests while the SOTA cells reached 0–12% caps explains part of
the Gate 0 B4 SOTA "advantage" (+5.6 to +20 pp). Those contrasts are not interpretable. Gate 2 must re-run every
AIME arm, dense included, under the single lock.

## Benchmark audit

| Benchmark | Template | max_new_tokens (official → lock) | Scorer | Notes |
|---|---|---|---|---|
| RULER 4K/32K/128K | official task templates; answer prefix in the user turn; model chat template | niah 128, vt 30, cwe 120, fwe 50, qa 32 (32K dev used 128 uniformly) → official per task | string_match_all / string_match_part; equal-task mean ×100 (`reference/RULER` metrics, sha 6740467c) | 13 tasks, balanced |
| LongBench-v2 | `prompts/0shot.txt`, middle truncation to max_len | 128 (0-shot), 1024 (CoT) → 128 (non-thinking), DG final channel under native cap | regex "The correct answer is (X)", exact match; easy/hard/short/medium/long | official temperature 0.1 vs fixed native decoding: disclosed |
| AIME26 | NeMo-Skills `generic/math` | 8192 / 32768 → **32000** | NeMo-Skills math verifier (boxed answer, symbolic equivalence) | 30 problems × 3 fresh seeds |
| HumanEval | official prompt (completion) | LLaDA / SDAR 1024; DG 32768 (thinking) | official `check_program`, sandboxed, first output pass@1 (`scripts/v27_humaneval.py`, dataset rev 6d43fb98) | 164 |
| GraphWalks 45K / 90K | `prompt_format=openai` | 32768 (thinking) | official last-line extractor + set F1 (BFS / parents) | windows 40–56K, 76–98.3K tokens |

**Power** (Reviewer 2 §4.4; numbers are CI half-widths, so roughly double them for 80% power):
- RULER4K-97: about 810 items for ±2 pp, or 129 for ±5 pp. RULER4K-95: 221 for ±2 pp.
- RULER32K-95: 34 for ±2 pp.
- HumanEval: n = 164 gives about ±5.5 pp.
- GW-45K B=64: 421 items for ±5 pp, so GW-45K n = 31 and GW-90K n = 26 are **secondary / stress only**.

Primary powered endpoints:
- RULER 4K at n = 260 (±3.5 pp at 97%, ±1.9 pp at 95%).
- RULER 32K at n = 130 per model.

Everything else is secondary. Use a Holm correction over the primary family.

## Sealed cohorts (metadata only; full detail in `sealed_cohort_inventory.json`)

Exposure is mechanical. An item ID that appears in any result-artifact filename outside the input-preparation
directories was run by some arm.

| Cohort | n on disk | Exposed | Untouched | 0-overlap vs dev | Gate 2 status |
|---|---|---|---|---|---|
| GW-45K BFS reserve | 31 | 31 (BFS sweep, ledger 2026-11-23) | 0 | 0 vs dev15 | **previously examined: not a reserve** |
| GW-45K parents reserve | 31 | 0 | 31 (44,494–44,769 tok) | 0 by id / input / prompt / graph hash | **sealed reserve (n = 31)**; task differs from BFS dev15 |
| GW-90K BFS reserve | 38 | 12 (pilot) | 26 (89,224–89,794 tok) | 0 | **sealed reserve (n = 26)** |
| GW-90K parents | 38 | 0 | 38 | 0 | available, unused |
| RULER 4K / 32K / 128K unseen | none on disk | all RULER cohorts on disk were run | — | — | **fresh generation required** |
| AIME26 | 30 | 30 (Gate 0 B4: DG × seeds 42/43/44; LLaDA 30 × 1) | 0 | — | **previously examined**: stress endpoint with fresh seeds only |
| LongBench-v2 | 503 | DG 503/503; LLaDA 395/503; SDAR 0/503 | items: 0 | — | **previously examined items**; SDAR ≤32K bucket = 116 items never run on SDAR |
| HumanEval | 164 | exposed (DG HE-50, LLaDA) | — | — | open benchmark; secondary |

Official 0-shot LongBench-v2 prompt-length buckets (tokenizer-exact, no truncation):

| Model | ≤32K | 32K–128K | >128K |
|---|---|---|---|
| SDAR | 116 | 188 | 199 |
| LLaDA2.2 | 108 | 188 | 207 |
| DG | 110 | 184 | 209 |

Fresh generation (Gate 2 preparation, CPU, before any model sees it):
- RULER 4K/32K/128K from `reference/RULER @ c3f5e3b4` with pre-registered seed 20261215, 13 tasks balanced:
  - 4K: n = 260 (20 per task).
  - 32K: n = 130 (10 per task).
  - 128K: n = 65 (5 per task).
- Store the output at mode 0700 under the Gate 2 `private/` directory and do not open it.
- Before freezing, mechanically assert 0 prompt-hash overlap with every exposed RULER manifest. The commitments are
  in the inventory: v19 4K dev/cal/final, LLaDA 4K final130, LLaDA and SDAR 32K.
