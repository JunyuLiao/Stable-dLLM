<div align="center">

# Stable-dLLM

### Trajectory-Preserving Block-Sparse Attention for Diffusion LLMs

**Read 5% of the KV cache, keep the decoding path.**<br>
Training-free sparse attention for long-context diffusion LLMs:<br>
up to 5.5× faster global attention and 1.48× faster live requests.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Triton](https://img.shields.io/badge/Triton-kernels-6f42c1)](https://github.com/triton-lang/triton)
[![FlashAttention-4](https://img.shields.io/badge/FlashAttention--4-Hopper-76B900?logo=nvidia&logoColor=white)](https://github.com/Dao-AILab/flash-attention)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

[Overview](#overview) · [Results](#results) · [Installation](#installation) · [Quick Start](#quick-start) · [Reproduction](#reproduction)

</div>

## Overview

Block-diffusion LLMs decode a block of tokens over many denoising steps, and every step reads the whole prompt. At 32K tokens and beyond, that gets expensive. Skipping most of the KV cache looks like an easy win, but these models decide *when to stop* from their own confidence. A crude sparse mask lowers that confidence, tokens get rejected, and the extra steps eat the savings.

Three observations make sparsity work:

- **Demand differs between heads.** Some heads need a single tile, others need many. A fixed budget per head starves some and wastes tiles on others.
- **Demand differs between positions.** Averaging over a block hides the one position that needs a rare tile.
- **The first step is a bad guide.** At step 0 the block is all `[MASK]`. Tiles chosen there go stale as soon as the first tokens appear.

<p align="center"><img src="assets/fig_overview.png" width="100%" alt="Stable-dLLM: transition between blocks, and the three stages of a selection step"></p>

**Stable-dLLM** turns them into four pieces:

1. **Cheap discovery.** An FP8 copy of the keys scores every 64-token tile for every head and position. Values are never read.
2. **One budget, shared by all heads.** Tiles go first to the head and position with the most unread attention mass, normalized so that quiet heads are heard. The BOS token is always read exactly, at no extra memory cost.
3. **Smooth block transitions.** Short blocks commit and start the next block in a single exact pass, which costs 1.5–1.8× less than two passes. Long blocks carry their tiles over. Selection waits until step 1, when real tokens are visible, and refreshes every 4 steps.
4. **Kernels built for the hardware.** Each head's tiles are split evenly over parallel FlashAttention-4 partitions and merged in one Triton launch, so small blocks still fill the GPU. Paged KV caches are read in place.

Selection uses approximate scores. **The attention itself is always exact** on the selected tiles, with current queries, keys and values. The model's sampler is untouched, and there is nothing to train or calibrate.

## Results

<p align="center"><img src="assets/fig_pareto_results.png" width="100%" alt="RULER-32K accuracy against speedup over dense attention for three models and six sparse-attention baselines"></p>

At 95% of tiles skipped on RULER-32K, against 21 settings of six published methods on SDAR and LLaDA2 and 14 on DiffusionGemma:

- **DiffusionGemma-26B: first in accuracy and in speed.** 91.5% accuracy with 3.2× faster global attention in denoising steps. The best baseline reaches 90.2% accuracy, and the fastest reaches 2.2×.
- **LLaDA2.2-mini: the fastest method, at dense accuracy.** 1.23× faster decoding with 90.0% accuracy (dense: 89.2%). It beats 20 of the 21 baseline settings on both axes.
- **SDAR-8B: speed without the accuracy collapse.** 1.38× faster decoding at 65.2%. The only faster baselines score 12 to 26 points lower, and no baseline that gains more than 3% speed comes within 7 points.

| Model | Workload | Dense | **Stable-dLLM** | Speedup |
|:--|:--|--:|--:|:--|
| **SDAR-8B-Chat** | RULER-32K, 8 requests | 67.2 | **65.2** | **1.38×** decode [1.26, 1.51] |
| | LongBench summarization | 27.08 | **27.10** | **1.46×** at 8×32K, **1.55×** at 4×64K † |
| | LongBench-v2, up to 32K | 44.0 | **44.8** | |
| **LLaDA2.2-mini** | RULER-32K, 8 requests | 89.2 | **90.0** | **1.23×** decode [1.15, 1.30] |
| | RULER-128K, 4 requests | 86.7 | **84.2** | **1.38×** decode [1.25, 1.53] |
| | LongBench summarization | 28.42 | **28.47** | **1.36×** at 4×128K † |
| | LongBench-v2 | 25.0 | **26.9** | |
| **DiffusionGemma-26B-A4B** | RULER-32K | 89.8 | **91.5** | **3.0×** global attention [2.84, 3.12] |
| | RULER-128K, 90% skipped | 88.0 | **88.4** | **3.0×** global attention |
| | LongBench summarization | 26.84 | **27.07** | |
| | GraphWalks-96K | | | **5.5×** global attention [3.25, 9.14] |
| | GraphWalks-90K, live requests in vLLM | 52.5 s | **35.5 s** | **1.48×** request time [1.37, 1.59] |

<sub>One H100 at a locked 1755 MHz clock, 95% of tiles skipped unless noted, 95% confidence intervals in brackets. *Decode* is full-model GPU time: measured pass times multiplied by the denoising steps each method takes. † At equal denoising steps. *Global attention* covers DiffusionGemma's five global-attention layers, commit pass included; the figure counts denoising steps only. The dense baseline is the fastest dense FlashAttention-4 configuration for each shape. The live GraphWalks row compares request time, which reflects fewer denoising steps as well as cheaper attention.</sub>

## Repository structure

```text
stable_dllm/
├── config.py              skip rate, refresh period, transition mode, dense crossover
├── allocator.py           shares one tile budget across heads (Triton and FP64 reference)
├── fp8_discovery.py       FP8 key copy and tile scoring, for contiguous and paged caches
├── sparse_attention.py    exact split-KV attention over selected tiles, with BOS folding
├── fused_transition.py    commit + step 0 in one pass, tile carry, dense kernels
├── schedule.py            which pass runs at each step
├── fa4_backend.py         FlashAttention-4 loader and exact PyTorch reference
└── models/
    ├── block32_engine.py        batched engine for SDAR and LLaDA2
    └── vllm_diffusiongemma.py   vLLM integration for DiffusionGemma
scripts/                   accuracy and speed reproduction, figures, run_all.sh
examples/quickstart.py     the whole method in 35 lines
tests/                     CPU exactness tests and GPU kernel tests
```

## Installation

```bash
git clone https://github.com/JunyuLiao/dlm.git stable-dllm && cd stable-dllm
conda create -n stable-dllm python=3.12 -y && conda activate stable-dllm

pip install -e ".[test]"             # CPU: reference path, unit tests, quickstart
pip install -e ".[gpu,eval,test]"    # GPU: vLLM 0.30.0 with FlashAttention-4, benchmarks
```

| | Requirement |
|:--|:--|
| **GPU** | NVIDIA Hopper (H100, SM90), for FlashAttention-4 and FP8 tensor cores |
| **CPU** | Any machine. Every kernel has a PyTorch reference that CPU tensors use automatically |
| **SDAR** | Also needs the Python files of `flash-attn`, which the published model code imports for its RMSNorm |

## Quick start

```bash
python examples/quickstart.py        # runs on CPU or GPU
```

The core API is four calls. Tensors on the CPU use the reference path, tensors on a Hopper GPU use the kernels.

```python
import torch
import stable_dllm as sd

device = "cuda" if sd.is_available() else "cpu"
heads, kv_heads, block, prompt, dim = 32, 8, 32, 8192, 128
length, scale = prompt + block, dim ** -0.5
q = torch.randn(heads, block, dim, device=device, dtype=torch.bfloat16)
k, v = (torch.randn(kv_heads, length, dim, device=device, dtype=torch.bfloat16) for _ in range(2))

budget = sd.StableDLLMConfig(skip_rate=0.95).budget(length, prompt)

keys8 = sd.FP8KeyStore(kv_heads, length, dim, device).extend(k, prompt)                          # once per prompt
mass = sd.discover_tiles(q, k, keys8, scale, budget.prefix_tiles, length)                        # score every tile
keep = sd.allocate_tiles(mass, first_mandatory=budget.prefix_tiles, per_head=budget.per_head,    # share the budget
                         cap=budget.cap, bos=sd.BosInputs(q, k, scale))

attention = sd.SparseAttention(heads, budget.tiles, scale, device)
attention.update(keep)
output = attention(q, k, v)         # exact on the kept tiles; call again while the tiles are reused
```

### Integration guide

**Short blocks (SDAR, LLaDA2).** `Block32Engine` handles prefill, native sampling, fused transitions and CUDA graphs:

```python
from stable_dllm import StableDLLMConfig
from stable_dllm.models import Block32Engine, load_sdar

model, tokenizer = load_sdar("JetLM/SDAR-8B-Chat-b32")
engine = Block32Engine(model, StableDLLMConfig.for_model("sdar"), batch=1, capacity=33792)
prompt = tokenizer.apply_chat_template([{"role": "user", "content": "..."}], add_generation_prompt=True,
                                       return_dict=True)["input_ids"]
print(tokenizer.decode(engine.generate([prompt], max_new_tokens=256).tokens[0]))
```

To add a model, implement the `BlockModel` protocol: embeddings, projections, feed-forward layers, LM head and sampling rule.

**Paged KV caches (DiffusionGemma in vLLM).** `build_llm` returns a regular `vllm.LLM`. Global layers read selected pages in place; prefill, commits and sampling stay vLLM's own:

```python
from stable_dllm import StableDLLMConfig
from stable_dllm.models import build_llm

llm, router = build_llm(StableDLLMConfig.for_model("diffusiongemma"))
print(llm.chat([{"role": "user", "content": "..."}])[0].outputs[0].text)
```

`build_llm(None)` gives the dense baseline on vLLM's full CUDA graphs. Both versions keep the local layers inside their attention window, so those layers stay cheap at long contexts.

**Choosing the transition.** `transition_mode="auto"` fuses when one block leaves the GPU underused (`queries per KV head × block size` below ~202 on an H100) and carries tiles otherwise. That gives `"fuse"` for 32-token blocks and `"carry"` for 256-token blocks.

| Setting | Default | Meaning |
|:--|:--|:--|
| `skip_rate` | `0.95` | Share of KV tiles skipped |
| `refresh_period` | `4` | Steps between two selections |
| `head_cap_factor` | `2.0` | Largest share of one head, relative to the average |
| `transition_mode` | `"auto"` | `"fuse"`, `"carry"` or `"none"` |
| `crossover_length` | per model | Below this length, dense attention is faster and runs instead |

## Reproduction

**Tests**

```bash
CUDA_VISIBLE_DEVICES="" pytest -q tests/     # exactness on CPU
pytest -q -m cuda tests/                     # Triton and FlashAttention-4 kernels on an H100
```

**Everything for one model:** data preparation, speed, then dense and sparse accuracy

```bash
scripts/run_all.sh sdar path/to/SDAR-8B-Chat-b32
LIMIT=20 scripts/run_all.sh diffusiongemma    # a quick pass over 20 samples per benchmark
```

**Single experiments**

```bash
# accuracy: ruler, longbench, longbench-v2, graphwalks, humaneval
python scripts/reproduce_accuracy.py --model llada2 --checkpoint path/to/LLaDA2.2-mini --benchmark longbench-v2

# speed: per-pass GPU time and live multi-block decoding
sudo nvidia-smi -lgc 1755,1755
python scripts/reproduce_speed.py --model sdar --checkpoint path/to/SDAR-8B-Chat-b32 --prompt-tokens 32768 --batch 8

# figures
python scripts/generate_readme_figures.py
```

Accuracy uses each benchmark's official metrics. Speed runs keep the GPU at its locked clock with idle gaps between short bursts, repeat any burst that drops below it, and time every pass on varied token ids.

## License and acknowledgments

Released under the [Apache License 2.0](LICENSE).

Stable-dLLM builds on [FlashAttention-4](https://github.com/Dao-AILab/flash-attention), [vLLM](https://github.com/vllm-project/vllm) and [Triton](https://github.com/triton-lang/triton), and serves [SDAR](https://github.com/JetAstra/SDAR), [LLaDA2](https://github.com/inclusionAI/LLaDA2.X) and DiffusionGemma. We thank all of these teams.
