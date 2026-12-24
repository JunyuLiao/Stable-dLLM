"""Stable-dLLM inside vLLM for DiffusionGemma-26B-A4B.

:func:`build_llm` returns a normal ``vllm.LLM``. During denoising, the five global-attention layers read only selected tiles
of vLLM's paged KV cache; prefill, commits, local layers and the sampler are vLLM's own.

DiffusionGemma denoises 256 tokens at once with 8 query heads per KV head, so one pass already saturates the GPU and fusing
two would save nothing. Blocks are therefore connected by carrying tiles: step 0 of a new block reuses the previous block's
selection, and the first selection happens at step 1.
"""
from __future__ import annotations

import math
import os
import re
from typing import Any, Callable

import torch

from .. import fa4_backend
from ..allocator import AllocatorWorkspace, allocate_tiles
from ..config import KV_TILE, StableDLLMConfig
from ..fp8_discovery import FP8KeyStore, discover_tiles_paged, split_off_bos
from ..fused_transition import carry_tiles
from ..schedule import Action, RefreshSchedule
from ..sparse_attention import PagedSparseAttention

GLOBAL_LAYERS = (5, 11, 17, 23, 29)
MODEL_ID = "google/diffusiongemma-26B-A4B-it"


class PagedRouter:
    """Selects and serves tiles for the global layers of one running sequence.

    Call :meth:`begin_pass` before every model pass and :meth:`attention` from the attention layer. The router resets itself
    when a new prompt starts.
    """

    def __init__(self, config: StableDLLMConfig, *, heads: int = 16, kv_heads: int = 2, dim: int = 512, block: int = 256,
                 max_tokens: int = 131072, device="cuda", dtype=torch.bfloat16):
        self.config, self.heads, self.kv_heads, self.dim = config, heads, kv_heads, dim
        self.max_tokens, self.device = max_tokens, device
        self.schedule = RefreshSchedule(config, config.resolve_transition(block, heads // kv_heads))
        if self.schedule.transition == "fuse":
            raise ValueError("vLLM commits blocks in a separate pass; use transition_mode 'auto', 'carry' or 'none'")
        self.sparse = PagedSparseAttention(heads, dim, max_rows=block, max_tokens=max_tokens, device=device, dtype=dtype)
        units = heads * -(-block // 128)
        self._log_mass = torch.empty(units * (max_tokens // KV_TILE + 1) * 128, device=device)
        self._keys8: dict[int, FP8KeyStore] = {}
        self.enabled = True
        self.reset()

    def reset(self) -> None:
        """Forget the current sequence."""
        self.phase, self.block, self.step, self.length, self.start = None, 0, -1, 0, 0
        self.keep: dict[int, tuple[torch.Tensor, int]] = {}
        self.previous: dict[int, tuple[torch.Tensor, int]] = {}
        self._work: dict = {}
        for keys8 in self._keys8.values():
            keys8.reset()

    def begin_pass(self, phase: str, length: int, start: int) -> None:
        """Announce a pass: ``phase`` is ``"prefill"``, ``"denoise"`` or ``"commit"``; the pass covers tokens
        ``[start, length)``."""
        if phase == "prefill" and start == 0:
            self.reset()
        if phase == "denoise":
            if self.phase != "denoise":
                self.block, self.step = self.block + 1, 0
                self.previous, self.keep, self._work = (self.keep or self.previous), {}, {}
            else:
                self.step += 1
        self.phase, self.length, self.start = phase, length, start

    def action(self, layer: int, units: int) -> Action:
        """The scheduled action, or a selection when there is nothing to carry or reuse."""
        action = self.schedule.action(self.block, self.step, self.length)
        if action == Action.CARRY and (layer not in self.previous or self.previous[layer][0].shape[0] != units):
            return Action.SELECT
        if action == Action.REUSE and layer not in self.keep:
            return Action.SELECT
        return action

    def attention(self, layer: int, query: torch.Tensor, cache: torch.Tensor, table: torch.Tensor, output: torch.Tensor,
                  *, n: int, splits: Callable[[], int] = lambda: 1) -> bool:
        """Serve one global layer. Returns ``False`` if the caller should run its native dense attention.

        ``query`` and ``output`` are ``[>= n, heads, D]`` (``output`` may be flattened), ``cache`` is
        ``[pages, kv_heads, page_size, 2 * D]`` and already holds the active block, ``table`` lists the sequence's pages.
        ``splits`` returns FA4's own split-KV count and is only evaluated when the tiles change.
        """
        prefix = self.start // KV_TILE
        if not self.enabled or self.phase != "denoise" or prefix == 0:
            return False
        units = self.heads * -(-n // 128)
        action = self.action(layer, units)
        if action == Action.DENSE:
            return False
        if action != Action.REUSE:
            if action == Action.CARRY:
                budget = self.config.budget(self.length, self.start)
                keep = carry_tiles(*self.previous[layer], prefix, budget.tiles)
            else:
                keep = self._select(layer, query[:n].transpose(0, 1), cache, table, units)
            self.sparse.update(layer, keep, cache, table, self.length, n, splits())
            self.keep[layer] = (keep, prefix)
        self.sparse(layer, query, cache, table, output)
        return True

    def _select(self, layer, q, cache, table, units):
        b, n = self.config.budget(self.length, self.start), q.shape[1]
        if layer not in self._keys8:
            self._keys8[layer] = FP8KeyStore(self.kv_heads, self.max_tokens, self.dim, self.device)
        keys8 = self._keys8[layer].extend(cache, KV_TILE * b.prefix_tiles, table)
        mass = self._log_mass[:units * (b.tiles + 1) * 128].view(units, b.tiles + 1, 128)
        discover_tiles_paged(q, cache, table, keys8, b.prefix_tiles, self.length, out=mass)
        k0 = cache.index_select(0, table[:1].long())[0, :, 0, :self.dim].float()
        bos = torch.full((self.heads, units // self.heads * 128), -math.inf, device=q.device)
        bos[:, :n] = torch.einsum("hrd,hd->hr", q.float(), k0.repeat_interleave(self.heads // self.kv_heads, 0))
        split_off_bos(mass, b.tiles, bos.view(units, 128))
        shape = (units, b.tiles, b.cap)
        if shape not in self._work:
            self._work[shape] = AllocatorWorkspace(units, b.tiles + 1, 128, b.cap, b.tiles, q.device)
        return allocate_tiles(mass, first_mandatory=b.prefix_tiles, per_head=b.per_head, cap=b.cap, tiles=b.tiles,
                              workspace=self._work[shape]).clone()


def _native_splits(impl, query, metadata) -> int:
    """The split-KV count FA4 would choose for the native dense call."""
    config = fa4_backend.load().interface._get_fwd_config(
        arch=90, head_dim=impl.head_size, head_dim_v=impl.head_size, max_seqlen_q=metadata.max_query_len,
        max_seqlen_k=metadata.max_seq_len, num_head_kv=impl.num_kv_heads,
        qhead_per_kvhead=impl.num_heads // impl.num_kv_heads, pack_gqa=True,
        batch_size=metadata.query_start_loc.numel() - 1, causal=True, local=False, window_size_left=None,
        window_size_right=None, num_splits=metadata.max_num_splits, device=query.device)
    return max(1, config.num_splits)


def install(config: StableDLLMConfig | None, *, max_tokens: int = 131072) -> PagedRouter | None:
    """Patch vLLM in this process. Call it before creating the engine.

    ``config=None`` applies only the two fixes that dense decoding needs too: correct causal masks inside captured graphs,
    and local layers that skip the context outside their window.

    The router starts disabled so that vLLM's warm-up and graph capture run natively. Set ``router.enabled = True`` once the
    engine exists. One sequence may run at a time (``max_num_seqs=1``) and prefix caching must be off.
    """
    fa4_backend.skip_blocks_outside_window()
    from vllm.model_executor.models import diffusion_gemma as dg
    state_cls = dg.DiffusionGemmaModelState
    native_init = state_cls.__init__

    def init(self, *args, **kwargs):
        native_init(self, *args, **kwargs)
        # FA4 reads per-request causal flags as int32. A persistent int32 buffer keeps captured graphs correct.
        if self._causal_buf.dtype != torch.int32:
            self._causal_buf = torch.zeros_like(self._causal_buf, dtype=torch.int32)
    state_cls.__init__ = init
    if config is None:
        return None

    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    router = PagedRouter(config, max_tokens=max_tokens)
    router.enabled = False
    native_inputs, native_forward = state_cls.prepare_inputs, FlashAttentionImpl.forward

    def prepare_inputs(self, batch, request):
        phase = "prefill"
        if batch.num_draft_tokens > 0:
            slot = int(batch.idx_mapping_np[0])
            phase = "commit" if bool(self.diffusion_states.is_encoder_phase[slot]) else "denoise"
        result = native_inputs(self, batch, request)
        if router.enabled:
            router.begin_pass(phase, int(batch.seq_lens[0]), int(batch.positions[0]))
        return result

    def forward(self, layer, query, key, value, kv_cache, metadata, output, *args, **kwargs):
        if router.enabled and router.phase == "denoise" and metadata is not None:
            index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
            if index in GLOBAL_LAYERS and router.attention(index, query, kv_cache, metadata.block_table[0], output,
                                                           n=metadata.num_actual_tokens,
                                                           splits=lambda: _native_splits(self, query, metadata)):
                return output
        return native_forward(self, layer, query, key, value, kv_cache, metadata, output, *args, **kwargs)
    state_cls.prepare_inputs, FlashAttentionImpl.forward = prepare_inputs, forward
    return router


def build_llm(config: StableDLLMConfig | None, model: str = MODEL_ID, *, max_tokens: int = 131072,
              **overrides: Any) -> tuple[Any, PagedRouter | None]:
    """Create ``(llm, router)``. ``config=None`` gives the dense baseline on vLLM's full CUDA graphs.

    Keyword arguments override the ``vllm.LLM`` settings.
    """
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")          # the patches must live in the engine's process
    from vllm import LLM
    router = install(config, max_tokens=max_tokens)
    settings = dict(
        model=model, dtype="bfloat16", max_model_len=max_tokens, max_num_seqs=1, max_num_batched_tokens=2048,
        gpu_memory_utilization=0.90, kv_cache_memory_bytes=6 * 1024 ** 3, enable_prefix_caching=False, seed=42,
        compilation_config={"mode": 3, "cudagraph_mode": "FULL" if config is None else "PIECEWISE",
                            "cudagraph_capture_sizes": [256], "backend": "eager", "custom_ops": ["all"]},
        attention_config={"backend": "FLASH_ATTN", "flash_attn_version": 4},
        diffusion_config={"canvas_length": 256, "max_denoising_steps": 48})
    settings.update(overrides)
    llm = LLM(**settings)
    if router is not None:
        router.enabled = True
    return llm, router
