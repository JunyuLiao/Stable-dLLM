# Stable-dLLM (`dlm`)

Inference, evaluation, and training-free block-sparse attention codebase for diffusion LLMs (dLLMs), implementing **Stable-dLLM** for adaptive block-diffusion models on NVIDIA Hopper (SM90) GPUs.

This repository has two main parts:

1. **`src/dllm` (`dllm-inference`)** — a model-independent inference and evaluation package with model adapters, attention backends, and official RULER evaluation CLIs.
2. **`experiments/`** — the **Stable-dLLM** Triton/FlashAttention-4 block-sparse attention kernel stack, evaluation runners, SOTA comparison harnesses, and unit tests for `SDAR-8B-Chat-b32`, `LLaDA2.2-mini`, and `DiffusionGemma-26B-A4B`.

Every model's native adaptive denoising loop — proposal, acceptance, remasking/editing, stopping criterion, and temperature schedule — is preserved untouched.

---

## 1. Stable-dLLM Method Overview

Block-diffusion models run multiple iterative denoising calls over an active block of $b$ tokens against a committed immutable KV prefix divided into physical `KV64` tiles. **Stable-dLLM** applies sparsity only to optional committed prefix tiles (keeping active-block tiles and logical BOS token `0` exact) through four components:

1. **Per-block FP8 key discovery (`fast_lse`):** Committed prefix keys are quantized once per block into per-channel-scaled FP8 `e4m3fn` (`FP8Keys` / fused `kv_store`). On refresh steps, a single Triton WGMMA kernel scores all optional `KV64` prefix tiles in FP8 with fast `lg2.approx.ftz.f32` log-sum-exp reduction and exact BF16 on mandatory active-block tiles, costing no accuracy relative to exact BF16 keys.
2. **Normalized cross-head budget allocation (`select_principled_fast`):** Logical BOS-0 is subtracted from Tile `0` before ranking. Optional tiles within each head/Q-block unit $u$ are sorted by worst-row attention mass up to a per-head cap of $2B$ (where $B$ is the mean optional tile budget per unit), and the shared layer budget is allocated by normalized remaining mass $\max_i (R_{i,r} / \sqrt{\max(R_{i,0}, 10^{-6})})$ via bitwise-exact radix/search commit. The $2B$ cap limits Hopper SM load skew and lowers mean head error relative to uncapped allocation.
3. **Sparse FlashAttention-4 consumer with zero-copy BOS-0 fold:**
   - **SDAR & LLaDA (contiguous KV):** `FoldedSparse` deals each unit's kept tiles round-robin across split-KV FA4 batch copies and folds exact current-query BOS-0 during the single-launch LSE merge whenever Tile `0` is skipped.
   - **DiffusionGemma (vLLM paged KV):** `ResidentPagedFA4` packs queries, runs one zero-allocation paged FA4 launch across both KV groups on the 5 GLOBAL layers, and folds BOS-0 directly into vLLM's output buffer.
4. **Inter-block transition and periodic refresh (`r = 4`):**
   - **Memory-bound small blocks (`a4b:c2:r4`, SDAR & LLaDA, `b = 32`, `G·b = 128`):** Starting at block 2, fuse the previous block's commit pass with the next block's Step 0 (`FusedCommitStep0Attn` / `NativeFused` + single-launch `kv_store`), defer tile selection to Step 1 (after the Step-0 unmasking burst), and refresh every 4 steps.
   - **Compute-bound large blocks (`a2:carry:r4`, DiffusionGemma, `b = 256`, `G·b = 2048`):** Carry the previous block's tile map into Step 0 and refresh starting at Step 1 every 4 steps.

Earlier research lines preserved in this repository include value-direction-aware routing (`experiments/value_direction_hopper/`) and prior cross-step reuse harnesses (`experiments/numerical_qk_reuse/`).

---

## 2. Verified Results Snapshot (1× NVIDIA H100 80 GB)

Results below are from the latest completed studies ([Gate 3](results/gate3_final_e2e_serving_20261212/final_report/attempt001/summary.md), [Gate 2S-1](results/gate2s1_paper_sota_e2e_20261215/final_report/attempt001/summary.md), [Gate 2S-4](results/gate2s4_dg_lbv2_complete_20261217/final_report/attempt001/summary.md), [Gate 2J](results/gate2j_fusion_opt_confirm_20261222/final_report/attempt001/summary.md), and [Gate 2K](results/gate2k_paper_hardening_20261223/final_report/attempt001/summary.md)), timed at a locked 1755 MHz SM clock with 0 timed CUDA-graph captures or Triton compiles. Differences are in points with paired 95% bootstrap intervals.

### 2.1 Accuracy (Stable-dLLM vs. Dense and `fix@95`)

| Model | Benchmark (`n`) | Skip | Dense | `fix@95` / `fix` | **Stable-dLLM** (`a4b:c2:r4` / `a2:carry:r4`) | Stable-dLLM − Dense `[95% CI]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`SDAR-8B-Chat-b32`** | LongBench v1 unseen (`150`) | `95%` | `37.01` | `32.37` | `32.26` | `-4.75 [-8.21, -1.45]`* |
| **`SDAR-8B-Chat-b32`** | LongBench v1 code (`65`, Gate 2K) | `85%` | `ref` | — | `81.5%` tiles skipped | `-1.2 [-7.5, +4.7]` |
| **`SDAR-8B-Chat-b32`** | HumanEval (`164`) | `35%` | `71.34` | `71.34` | `72.56` | `+1.22 [-4.27, +6.71]` |
| **`LLaDA2.2-mini`** | LongBench v1 unseen (`150`) | `95%` | `22.23` | `26.88` | `26.29` | `+4.06 [+1.46, +7.05]` |
| **`LLaDA2.2-mini`** | LongBench-v2 stratified (`100`) | `95%` | `34.00` | `35.00` | `36.00` | `+2.00 [-2.00, +6.00]` |
| **`LLaDA2.2-mini`** | HumanEval (`164`) | `50%` | `81.71` | `81.71` | `78.66` | `-3.05 [-7.93, +1.83]` |
| **`DiffusionGemma-26B`** | LongBench v1 unseen (`80`) | `95%` | `39.45` | `39.25` | `39.32` | `-0.13 [-3.07, +3.04]` |
| **`DiffusionGemma-26B`** | HumanEval (`164`) | `50%` | `94.51` | `95.73` | `94.51` | `0.00 [-4.27, +4.27]` |

*\*On SDAR LongBench v1 at 95% skip, the drop comes from code tasks (`-10.98 [-18.94, -3.46]`) under both `fix@95` and Stable-dLLM; lowering the skip target to 85% largely recovers code accuracy (`-1.2 [-7.5, +4.7]`, Gate 2K).*

### 2.2 Full-Model Decode Speedup (Locked-Clock 1755 MHz, 95% Skip)

Measured pass times composed over LongBench v1 summarization step counts (Gate 2J); Gate 2K confirmed that live multi-block decode wall-clock time matches composed step timing within `0.98–1.06×` across 16K and 32K contexts once mid-decode token snapshots are used.

| Model & Geometry | Stable-dLLM vs. Best Dense (equal steps) | Stable-dLLM vs. `fix@95` (equal steps) | Stable-dLLM vs. `dense_std` (own steps) |
| :--- | :---: | :---: | :---: |
| **`SDAR-8B-Chat-b32`** `1×32K` / `4×32K` / `8×32K` | `1.15×` / `1.36×` / `1.46×` | `1.07×` / `1.05×` / `1.04×` | `1.23×` / `1.46×` / `1.59×` |
| **`SDAR-8B-Chat-b32`** `4×64K` | `1.55×` | `1.05×` | `1.65×` |
| **`LLaDA2.2-mini`** `4×32K` / `8×32K` | `1.15×` / `1.21×` | `1.03×` / `1.03×` | `1.23×` / `1.29×` |
| **`LLaDA2.2-mini`** `8×64K` / `4×128K` | `1.34×` / `1.36×` | `1.03×` / `1.03×` | `1.43×` / `1.46×` |

- **Fused `[Commit || Step 0]` pass:** `1.5–1.8×` faster than separate Commit + Step 0 on SDAR and LLaDA (`G·b = 128`), occurring once per block (`2–9%` net decode gain over `fix@95`).
- **DiffusionGemma-26B-A4B:** 5 GLOBAL attention layers achieve `3–5.7×` step speedup at 71K–122K contexts; on live `GW-90K` (`30` matched questions), whole-request decode reaches `1.48× [1.37, 1.59]` over dense (`1.15×` from cheaper steps, `1.34×` from fewer steps; speed-only panel).
- **SOTA comparisons (Gates 2S-1 to 2S-4):** Full matched-backend and official-kernel comparisons against SparseD, Step-dLLM, MAGE, RISA, FlashBlock, and BLASST are archived under `results/gate2s*/final_report/`.

---

## 3. Repository Layout

| Path | Description |
| :--- | :--- |
| [`src/dllm/`](src/dllm/) | Installable `dllm` Python package: model registry/adapters (`diffusion_gemma`, `llada21`, `fast_dllm_v1`, `fast_dllm_v2`), dense/BLASST attention backends, and `dllm-prepare-ruler` / `dllm-eval-ruler` CLIs. |
| [`experiments/gate3_kernels.py`](experiments/gate3_kernels.py) | Production `fast_lse` FP8 discovery wrapper and bitwise-exact `select_principled_fast` radix/search allocator. |
| [`experiments/gate3_dg_consumer.py`](experiments/gate3_dg_consumer.py) | Zero-copy resident paged FA4 consumer (`ResidentPagedFA4`) for DiffusionGemma GLOBAL layers in vLLM. |
| [`experiments/gate1_8_kernels.py`](experiments/gate1_8_kernels.py), [`experiments/gate1_10_kernels.py`](experiments/gate1_10_kernels.py), [`experiments/gate1_13_kernels.py`](experiments/gate1_13_kernels.py) | Core Triton/FA4 primitives: `FoldedSparse`, `SplitDenseFused`, `FP8Keys`, `FloorWorkspace`, and `select_principled`. |
| [`experiments/gate2h_kernels.py`](experiments/gate2h_kernels.py), [`experiments/gate2j_kernels.py`](experiments/gate2j_kernels.py) | Inter-block fusion kernels (`FusedCommitStep0Attn`, `NativeFused`, `NativeDense`, fused `kv_store`). |
| [`experiments/gate2i_policy.py`](experiments/gate2i_policy.py), [`experiments/gate2j_policy.py`](experiments/gate2j_policy.py) | Locked schedule and arm grammar (`fix@95`, `a4b:c2:r4`, `a2:carry:r4`, and skip-level overrides). |
| [`experiments/gate2j_runner.py`](experiments/gate2j_runner.py), [`experiments/gate2j_dg_runner.py`](experiments/gate2j_dg_runner.py), [`experiments/gate2j_e2e.py`](experiments/gate2j_e2e.py) | Unseen accuracy runners and CUDA-graphed kernel parity / ablation benchmarks. |
| [`experiments/gate2k_live.py`](experiments/gate2k_live.py), [`experiments/gate2k_roofline.py`](experiments/gate2k_roofline.py), [`experiments/gate2k_closed.py`](experiments/gate2k_closed.py) | Live multi-block decode timing (16K/32K), `G·b` fusion roofline sweep, and Gate 2K ablations (FP8 keys, Ada-KV ranking, cap sensitivity, SDAR code skip sweep). |
| [`experiments/gate2s1_runner.py`](experiments/gate2s1_runner.py) – [`experiments/gate2s4_dg_runner.py`](experiments/gate2s4_dg_runner.py) | Paper-best SOTA comparison runners on RULER, LongBench-v2, and HumanEval. |
| [`patches/vllm_0.30.0_fa4_sm90_paged_block_sparse_tma.patch`](patches/vllm_0.30.0_fa4_sm90_paged_block_sparse_tma.patch) | SM90 TMA page-table translation fix for vLLM 0.30.0 paged block-sparse FlashAttention-4 (required for DiffusionGemma). |
| [`tests/`](tests/) | CPU reference/guard unit tests and H100 CUDA parity, zero-recompile, and single-graph capture tests. |
| [`results/`](results/) | Sanitized public final reports, CSVs, adoption receipts, and frozen protocols for all verified gates. |
| `fast_dllm_v1/`, `fast_dllm_v2/`, `fast_ddrive/`, `fast_dvlm/`, `benchmarks/`, `scripts/` | Companion model implementations, benchmark utilities, and standalone diagnostic scripts. |

---

## 4. Installation & Prerequisites

- **Hardware:** 1× NVIDIA H100 80 GB (SM90 Hopper; required for native FP8 `e4m3fn` WGMMA and FlashAttention-4 SM90).
- **Software:**
  - Python `>= 3.10` (`3.12` tested), PyTorch `>= 2.4` with CUDA `12.8+`, Triton `3.x`, `transformers`, `safetensors`.
  - For **DiffusionGemma-26B-A4B**, vLLM with SM90 FlashAttention-4, `FA4_LOCAL_FIX=1`, `FIX_51994=1`, and [`patches/vllm_0.30.0_fa4_sm90_paged_block_sparse_tma.patch`](patches/vllm_0.30.0_fa4_sm90_paged_block_sparse_tma.patch) applied (see [`patches/README.md`](patches/README.md)).
  - For **SDAR-8B-Chat-b32** on `transformers >= 5.12`, see [`experiments/gate1_14_sdar_runtime.py`](experiments/gate1_14_sdar_runtime.py) for the post-load `RotaryEmbedding.inv_freq` restoration fix.
- **Model Checkpoints (stored locally; never tracked in Git):**
  - `JetLM/SDAR-8B-Chat-b32`
  - `inclusionAI/LLaDA2.2-mini`
  - `google/diffusiongemma-26B-A4B-it`

Install the core package and evaluation/test extras in editable mode:

```bash
pip install -e ".[eval,test]"
```

---

## 5. Integration Guide

### 5.1 Integrating Stable-dLLM into a Block-Diffusion Decode Loop

For a contiguous-KV block-diffusion layer (batch `B`, query heads `H`, KV heads `KV`, group size `G = H // KV`, block length `R = 32`, head dim `D = 128`, total `KV64` tiles `T`, optional prefix tiles `m0 = T - 1`), wire the four stages into your decode loop as follows:

```python
import torch
from experiments.gate1_8_kernels import FoldedSparse
from experiments.gate1_10_kernels import FP8Keys
from experiments.gate2h_kernels import FusedCommitStep0Attn
from experiments.gate2j_kernels import kv_store
from experiments.gate3_kernels import fast_lse, select_principled_fast

U = B * H
scale = D ** -0.5

# 1. Per-layer persistent buffers (allocated once per request/batch)
fp8_keys = FP8Keys(kv=B * KV, capacity=max_length, dim=D, device="cuda")
consumer = FoldedSparse(units=U, tiles=T, splits=4, scale=scale, device="cuda", rows=R, dim=D, bos=True)
fused_attn = FusedCommitStep0Attn(units=U, kv=B * KV, length=cur_len + R, splits=4, scale=scale, device="cuda")

# 2. On block commit (or fused into [Commit || Step 0]):
#    Write new K/V and quantize committed prefix keys once into FP8
fp8_keys.extend(K, upto=64 * m0)
#    Or fuse K/V write + FP8 quantization in one launch:
#    kv_store(k_new, v_new, K, V, p0=commit_pos, f8=fp8_keys, commit_rows=R)

# 3. On inter-block transition (block >= 1, memory-bound small blocks b = 32):
#    Run Commit(block - 1) and Step 0(block) together in one pass:
#    y_fused = fused_attn(q_commit_and_step0, K, V)   # q shape: [U, 64, D]

# 4. On refresh steps (Step 1 of each fused block, then every r = 4 steps):
log_mass = fast_lse(q, K, fp8_keys.buf, fp8_keys.chan, scale, m0=m0, length=cur_len)
keep = select_principled_fast(
    log_mass,
    mandatory_cols=slice(m0, T),
    cap=min(m0, max(3, 2 * budget_per_head)),
    total=H * budget_per_head,
    form="r1_geo_row",
    tiles=T,
    mandatory_tiles=slice(m0, T),
    batch=B,
    bos=True,
    q=q,
    k=K,
    scale=scale,
    units_per_kv=G,
)
consumer.pack(keep)

# 5. On every sparse denoising step (refresh and held steps):
out = consumer(q, K, V)  # q: [U, R, D], K/V: [B * KV, cur_len, D] -> out: [R, U, D]
```

- For **vLLM paged-KV models (DiffusionGemma GLOBAL layers)**, replace `FoldedSparse` with `ResidentPagedFA4` in [`experiments/gate3_dg_consumer.py`](experiments/gate3_dg_consumer.py), which consumes the same `keep` map on static buffers with zero per-step allocations.
- To load the pre-tuned Hopper `fast_lse` adoption table before running, call `install_fast_lse_adoption(...)` in [`experiments/gate3_kernels.py`](experiments/gate3_kernels.py) with [`results/gate3_final_e2e_serving_20261212/final_report/attempt001/gate3_fast_lse_adoption.json`](results/gate3_final_e2e_serving_20261212/final_report/attempt001/gate3_fast_lse_adoption.json).

### 5.2 Using the General `dllm` Evaluation CLI

For model-independent RULER dataset preparation and dense/BLASST evaluation via `src/dllm`:

```bash
dllm-prepare-ruler --help
dllm-eval-ruler \
  --model-adapter llada21 \
  --model-path /path/to/model \
  --manifest /path/to/ruler_manifest.json \
  --ruler-root /path/to/ruler_data \
  --context-length 32768 \
  --num-samples 130 \
  --attention-backend dense \
  --output-dir /tmp/ruler_eval_out
```

---

## 6. Reproduction Guide

### 6.1 Unit Tests (CPU & CUDA)

Run CPU-only reference, policy, and guard tests without opening a GPU context:

```bash
CUDA_VISIBLE_DEVICES="" pytest -q tests/test_gate2j.py tests/test_gate2k.py tests/test_gate1_13_policy.py
```

Run H100 CUDA kernel parity, zero-recompile, and single-CUDA-graph capture tests:

```bash
pytest -q tests/test_gate3_kernels.py tests/test_gate3_dg.py tests/test_gate1_13_kernels.py tests/test_gate1_14_sdar_kernels.py
```

### 6.2 Kernel Parity, Fused-Transition Microbench & Roofline Sweep (H100)

```bash
# Exactness parity and kernel ablation for fused [Commit || Step 0] + kv_store (Gate 2J)
python experiments/gate2j_e2e.py parity --model sdar --geoms 8x32768 --tag verify
python experiments/gate2j_e2e.py ablate --model sdar --geoms 8x32768 --tag repro
python experiments/gate2j_e2e.py ablate --model llada --geoms 8x32768 4x131072 --tag repro

# Dual-roofline fusion crossover sweep across (G, b, kv_heads) (Gate 2K C1)
python experiments/gate2k_roofline.py best
```

### 6.3 End-to-End Batched & Live Multi-Block Decode Benchmarks (H100)

```bash
# Full-model CUDA-graphed batched E2E decode suite (Gate 3)
python experiments/gate3_e2e_suite.py suite sdar /tmp/gate3_sdar
python experiments/gate3_e2e_suite.py suite llada /tmp/gate3_llada

# Live multi-block decode at 16K and 32K with mid-decode MoE snapshot timing (Gate 2K C6)
python experiments/gate2k_live.py prepare
python experiments/gate2k_live.py run --model sdar --batches 1 8 --length 32768 --tag repro
python experiments/gate2k_live.py run --model llada --batches 1 8 --length 32768 --tag repro
```

### 6.4 Accuracy, SOTA Comparisons, and Ablations

```bash
# Stable-dLLM vs. dense and fix@95 on unseen LongBench v1 / v2 and HumanEval (Gate 2J)
python experiments/gate2j_runner.py unseen --model sdar --panels sdar_lbv1_unseen \
  --arms native_dense fix@95 a4b:c2:r4
python experiments/gate2j_runner.py unseen --model llada --panels llada_lbv1_unseen \
  --arms native_dense fix@95 a4b:c2:r4
python experiments/gate2j_dg_runner.py unseen --mode PIECEWISE --panels dg_lbv1_unseen \
  --arms fix@95 a2:carry:r4

# Paper-best SOTA comparisons (SparseD, Step-dLLM, MAGE, RISA, FlashBlock, BLASST; Gate 2S)
python experiments/gate2s1_runner.py run sdar_ruler32k /tmp/sota_sdar_ruler32k
python experiments/gate2s1_runner.py run llada_ruler32k /tmp/sota_llada_ruler32k

# Gate 2K ablations: FP8 vs. BF16 keys, Ada-KV ranking, head cap, SDAR code skip sweep (85/90/95%)
python experiments/gate2k_closed.py ruler --model sdar --cohort n130 --out stage1/repro_ruler
python experiments/gate2k_closed.py code --model sdar --out stage1/repro_code
```

**Data and privacy note:** Experiment runners expect local model checkpoints and locally prepared benchmark JSONs configured via the path constants in `experiments/gate1_13_common.py`, `experiments/gate1_14_common.py`, `experiments/gate2j_common.py`, and `experiments/gate2k_common.py`. Raw prompts, gold answers, token IDs, and generated text are never committed to this repository; only sanitized metrics, receipts, and protocols are stored under `results/`.

---

## 7. Reports & License

- **Gate 3 (production fused kernels & E2E serving):** [`results/gate3_final_e2e_serving_20261212/final_report/attempt001/summary.md`](results/gate3_final_e2e_serving_20261212/final_report/attempt001/summary.md)
- **Gate 2S (paper-best SOTA comparisons):** [`results/gate2s1_paper_sota_e2e_20261215/final_report/attempt001/summary.md`](results/gate2s1_paper_sota_e2e_20261215/final_report/attempt001/summary.md), [`results/gate2s4_dg_lbv2_complete_20261217/final_report/attempt001/summary.md`](results/gate2s4_dg_lbv2_complete_20261217/final_report/attempt001/summary.md)
- **Gate 2J (inter-block fusion & unseen confirmation):** [`results/gate2j_fusion_opt_confirm_20261222/final_report/attempt001/summary.md`](results/gate2j_fusion_opt_confirm_20261222/final_report/attempt001/summary.md)
- **Gate 2K (roofline, cap, FP8, Ada-KV, live decode checks):** [`results/gate2k_paper_hardening_20261223/final_report/attempt001/summary.md`](results/gate2k_paper_hardening_20261223/final_report/attempt001/summary.md)
- **License:** [Apache-2.0](LICENSE)
