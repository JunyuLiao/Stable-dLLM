"""Batched decoding engine for block-diffusion models with short blocks (SDAR, LLaDA2).

The engine owns a static KV cache and runs a model's own sampler; only attention changes. Each denoising step runs one
:class:`~stable_dllm.schedule.Action`. :meth:`Block32Engine.compile` captures every pass of a fixed geometry as a CUDA graph.

To support another model, implement :class:`BlockModel`: embeddings, projections, feed-forward layers, LM head and the
sampling rule. Everything else is shared.
"""
from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import sys
import types
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import torch
import torch.nn.functional as F

from .. import fa4_backend
from ..allocator import AllocatorWorkspace, BosInputs, allocate_tiles
from ..config import StableDLLMConfig
from ..fp8_discovery import FP8KeyStore, discover_tiles
from ..fused_transition import carry_tiles, make_dense, make_fused, store_keys_values
from ..schedule import Action, RefreshSchedule
from ..sparse_attention import SparseAttention

COMMIT = "commit"


class BlockSampler(Protocol):
    """Turns one step's predictions into the next state of a block."""

    current: list[int]
    done: bool

    def update(self, tokens: Sequence[int], confidence: Sequence[float], row_logits) -> None:
        """Apply one step. ``row_logits(i)`` returns the FP32 logits of row ``i`` on the CPU."""


class BlockModel(Protocol):
    """What the engine needs from a model. Hidden states are ``[batch, rows, hidden]``."""

    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    block: int
    mask_id: int
    stop_ids: tuple[int, ...]
    device: Any
    dtype: torch.dtype

    def embed(self, ids: torch.Tensor) -> torch.Tensor: ...
    def rotary(self, start: int, rows: int) -> Any: ...
    def norm(self, layer: int, x: torch.Tensor) -> torch.Tensor: ...
    def qkv(self, layer: int, h: torch.Tensor, rotary: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
    def keys_values(self, layer: int, h: torch.Tensor, rotary: Any) -> tuple[torch.Tensor, torch.Tensor]: ...
    def queries(self, layer: int, h: torch.Tensor, rotary: Any) -> torch.Tensor: ...
    def finish(self, layer: int, x: torch.Tensor, attention: torch.Tensor) -> torch.Tensor: ...
    def logits(self, x: torch.Tensor) -> torch.Tensor: ...
    def sampler(self, tokens: Sequence[int]) -> BlockSampler: ...


@dataclass
class Generation:
    """Output of :meth:`Block32Engine.generate`."""

    tokens: list[list[int]]
    """Generated tokens per request, up to and including the first stop token."""
    steps_per_block: list[int] = field(default_factory=list)
    passes: Counter = field(default_factory=Counter)
    """Model passes by action, plus separate commits."""


class _BlockState:
    """Everything that depends on the position of the active block ``[start, end)``.

    It owns every buffer a pass of this block uses. CUDA graphs store raw addresses, so these buffers must live as long as
    the graphs do.
    """

    def __init__(self, engine: "Block32Engine", start: int):
        m, self.start, self.end = engine.model, start, start + engine.model.block
        self.engine, self.budget = engine, engine.config.budget(self.end, start)
        self.units = engine.batch * m.heads
        self.sparse: list[SparseAttention] | None = None
        self._dense = self._fused = None

    @property
    def dense(self):
        if self._dense is None:
            e = self.engine
            self._dense = make_dense(e.batch, e.model.heads, e.model.kv_heads, self.end, e.scale, e.device,
                                     dim=e.model.head_dim, block=e.model.block, pool=e.pool, dtype=e.model.dtype)
        return self._dense

    @property
    def fused(self):
        if self._fused is None:
            e = self.engine
            self._fused = make_fused(e.batch, e.model.heads, e.model.kv_heads, self.end, e.scale, e.device,
                                     dim=e.model.head_dim, block=e.model.block, pool=e.pool, dtype=e.model.dtype)
        return self._fused

    def prepare_sparse(self):
        """Allocate per-layer keep maps and tile lists once."""
        if self.sparse is not None:
            return
        e, b, units = self.engine, self.budget, self.units
        self.sparse = [SparseAttention(units, b.tiles, e.scale, e.device, rows=e.model.block, dim=e.model.head_dim,
                                       dtype=e.model.dtype) for _ in range(e.model.layers)]
        self.keep = [torch.ones((units, b.tiles), dtype=torch.bool, device=e.device) for _ in range(e.model.layers)]
        self.log_mass = torch.empty((units, b.tiles, e.model.block), device=e.device)
        self.work = AllocatorWorkspace(units, b.tiles, e.model.block, b.cap, b.tiles, e.device)

    def _heads(self, q):
        batch, rows, heads, dim = q.shape
        return q.permute(0, 2, 1, 3).reshape(batch * heads, rows, dim)

    def _read(self, layer, q, k, v):
        out = self.sparse[layer](q, k, v)                                                      # [rows, units, D]
        e = self.engine
        return out.reshape(e.model.block, e.batch, e.model.heads, e.model.head_dim).transpose(0, 1)

    def reuse(self, layer, q, k, v):
        return self._read(layer, self._heads(q), k[:, :self.end], v[:, :self.end])

    def carry(self, layer, q, k, v):
        previous, b = self.engine.state(self.start - self.engine.model.block), self.budget
        if previous.sparse is None:                                  # the previous block ran dense: nothing to carry
            return self.select(layer, q, k, v)
        self.keep[layer].copy_(carry_tiles(previous.keep[layer], previous.budget.prefix_tiles, b.prefix_tiles, b.tiles))
        self.sparse[layer].update(self.keep[layer])
        return self.reuse(layer, q, k, v)

    def select(self, layer, q, k, v):
        e, b = self.engine, self.budget
        q, k, v = self._heads(q), k[:, :self.end], v[:, :self.end]
        if b.prefix_tiles:
            mass = discover_tiles(q, k, e.keys8[layer], e.scale, b.prefix_tiles, self.end, out=self.log_mass)
            keep = allocate_tiles(mass, first_mandatory=b.prefix_tiles, per_head=b.per_head, cap=b.cap, batch=e.batch,
                                  bos=BosInputs(q, k, e.scale), workspace=self.work)
            self.keep[layer].copy_(keep)
        self.sparse[layer].update(self.keep[layer])
        return self._read(layer, q, k, v)


class Block32Engine:
    """Block-diffusion decoding with Stable-dLLM attention.

    Args:
        model: A :class:`BlockModel`, e.g. from :func:`load_sdar` or :func:`load_llada2`.
        config: Stable-dLLM settings. ``skip_rate=0`` decodes with dense attention.
        batch: Requests decoded in lockstep; their prompts must have equal length.
        capacity: Longest prompt plus output, in tokens.
    """

    def __init__(self, model: BlockModel, config: StableDLLMConfig, *, batch: int = 1, capacity: int = 33792):
        self.model, self.config, self.batch = model, config, batch
        self.device, self.scale = torch.device(model.device), model.head_dim ** -0.5
        self.schedule = RefreshSchedule(config, config.resolve_transition(model.block, model.heads // model.kv_heads))
        self.capacity = capacity + 2 * model.block
        self.on_gpu = self.device.type == "cuda"
        self.pool = fa4_backend.BufferPool() if self.on_gpu else None
        shape = (batch * model.kv_heads, self.capacity, model.head_dim)
        self.k = [torch.zeros(shape, device=self.device, dtype=model.dtype) for _ in range(model.layers)]
        self.v = [torch.zeros(shape, device=self.device, dtype=model.dtype) for _ in range(model.layers)]
        self.keys8 = [FP8KeyStore(*shape, self.device) for _ in range(model.layers)] if config.skip_rate else []
        self.ids = {n: torch.zeros((batch, n), dtype=torch.long, device=self.device)
                    for n in (model.block, 2 * model.block)}
        self._staging = {n: torch.zeros((batch, n), dtype=torch.long, pin_memory=self.on_gpu) for n in self.ids}
        self._uploaded = {n: torch.cuda.Event() for n in self.ids} if self.on_gpu else {}
        self.readout = torch.zeros((2, batch, model.block), device=self.device)
        self._host = torch.zeros((2, batch, model.block), pin_memory=self.on_gpu)
        self._states: dict[int, _BlockState] = {}
        self.graphs: dict = {}
        """``(action, start) -> (CUDA graph, logits)`` after :meth:`compile`."""
        self._retain_states = False

    def dense_baseline(self) -> "Block32Engine":
        """Dense decoding with separate commits, on the same model and KV cache. Compile and time it next to this engine."""
        view = copy.copy(self)
        view.config = self.config.replace(skip_rate=0.0, transition_mode="none")
        view.schedule = RefreshSchedule(view.config, "none")
        view.keys8, view.graphs, view._states, view._retain_states = [], {}, {}, False
        return view

    # ------------------------------------------------------------------------------------------------- model passes
    def state(self, start: int) -> _BlockState:
        """Geometry-dependent buffers of the block that starts at token ``start``."""
        if start not in self._states:
            if not self._retain_states:                               # eager decoding only needs the last two blocks
                for old in [s for s in self._states if s < start - self.model.block]:
                    del self._states[old]
            self._states[start] = _BlockState(self, start)
        return self._states[start]

    def _forward(self, rows, start, attention, last_attention=None, *, commit_rows=0, quantize=False):
        """One model pass over ``rows`` tokens at ``[start, start + rows)``.

        The first ``commit_rows`` rows are final tokens. After the last layer nobody reads their hidden states, so that layer
        only stores their keys and values. Returns logits of the remaining rows, or ``None`` for a pure commit.
        """
        m, ids = self.model, self.ids[rows]
        rotary = m.rotary(start, rows)
        x = m.embed(ids)
        for l in range(m.layers):
            h = m.norm(l, x)
            pruned = commit_rows > 0 and l == m.layers - 1
            if pruned:
                k, v = m.keys_values(l, h, rotary)
            else:
                q, k, v = m.qkv(l, h, rotary)
            store_keys_values(k, v, self.k[l], self.v[l], start, self.keys8[l] if quantize else None, commit_rows)
            if pruned:
                if commit_rows == rows:
                    return None
                x = x[:, commit_rows:]
                q = m.queries(l, h[:, commit_rows:], m.rotary(start + commit_rows, rows - commit_rows))
            out = (last_attention if pruned else attention)(l, q, self.k[l], self.v[l])
            x = m.finish(l, x, out.reshape(*q.shape[:2], m.heads * m.head_dim))
        return m.logits(x)

    def program(self, action, start: int, *, quantize: bool = True):
        """Closure for one pass of the block at ``start``; denoising passes also fill ``self.readout``."""
        block, state = self.model.block, self.state(start)
        quantize = quantize and bool(self.keys8)

        def dense(l, q, k, v):
            return state.dense(q, k, v)
        if action == COMMIT:
            return lambda: self._forward(block, start, dense, commit_rows=block, quantize=quantize)
        if action == Action.FUSED:
            state.fused, state.dense                                                        # allocate before capture

            def run():
                return self._forward(2 * block, start - block, lambda l, q, k, v: state.fused(q, k, v), dense,
                                     commit_rows=block, quantize=quantize)
        else:
            if action != Action.DENSE:
                state.prepare_sparse()
            attention = {Action.DENSE: dense, Action.SELECT: state.select, Action.REUSE: state.reuse,
                         Action.CARRY: state.carry}[action]

            def run():
                return self._forward(block, start, attention)

        def denoise():
            logits = run()
            confidence, token = logits.float().softmax(-1).max(-1)
            self.readout[0].copy_(token)
            self.readout[1].copy_(confidence)
            return logits
        return denoise

    def upload(self, tokens: Sequence[Sequence[int]]) -> None:
        """Copy token ids to the device through preallocated pinned memory."""
        n = len(tokens[0])
        if self.on_gpu:
            self._uploaded[n].synchronize()                                       # the previous copy must have finished
        self._staging[n].copy_(torch.tensor(tokens))
        self.ids[n].copy_(self._staging[n], non_blocking=True)
        if self.on_gpu:
            self._uploaded[n].record()

    def run(self, action, start: int, tokens: Sequence[Sequence[int]], *, quantize: bool = True):
        """Execute one pass. Returns ``(tokens, confidences, logits)``, or ``None`` for a commit."""
        self.upload(tokens)
        if (action, start) in self.graphs:
            graph, logits = self.graphs[action, start]
            graph.replay()
        else:
            logits = self.program(action, start, quantize=quantize)()
        if action == COMMIT:
            return None
        self._host.copy_(self.readout, non_blocking=True)
        if self.on_gpu:
            torch.cuda.synchronize()
        return self._host[0].long().tolist(), self._host[1].tolist(), logits

    # ----------------------------------------------------------------------------------------------------- decoding
    @torch.inference_mode()
    def prefill(self, prompts: Sequence[Sequence[int]]) -> int:
        """Fill the KV cache with all complete prompt blocks (exact block-causal attention). Returns their length."""
        block = self.model.block
        upto = len(prompts[0]) // block * block
        for start in range(0, upto, block):
            self.upload([p[start:start + block] for p in prompts])
            m = self.model
            attention = make_dense(self.batch, m.heads, m.kv_heads, start + block, self.scale, self.device,
                                   dim=m.head_dim, block=block, pool=self.pool, dtype=m.dtype)
            self._forward(block, start, lambda l, q, k, v: attention(q, k, v), commit_rows=block)
        for layer, keys8 in enumerate(self.keys8):
            keys8.reset()
            keys8.extend(self.k[layer], upto)
        return upto

    def _committed(self, start: int, quantized: bool) -> None:
        """Advance the FP8 copy after tokens ``[start, start + block)`` became final."""
        for layer, keys8 in enumerate(self.keys8):
            if quantized:
                keys8.filled = start + self.model.block
            else:
                keys8.extend(self.k[layer], start + self.model.block)

    @torch.inference_mode()
    def compile(self, prompt_tokens: int, blocks: int) -> "Block32Engine":
        """Capture every pass of ``blocks`` generated blocks after a prompt of ``prompt_tokens`` as CUDA graphs."""
        if not self.on_gpu:
            raise RuntimeError("CUDA graphs need a GPU")
        block = self.model.block
        first = prompt_tokens // block * block
        if first == 0:
            raise ValueError("compile() needs a prompt of at least one block")
        for layer, keys8 in enumerate(self.keys8):
            if keys8.filled < first:
                keys8.extend(self.k[layer], self.capacity)
        filled = [keys8.filled for keys8 in self.keys8]
        for keys8 in self.keys8:                       # capture reads the static buffers; contents do not matter here
            keys8.filled = self.capacity
        self._retain_states = True
        handle, period = torch.cuda.graph_pool_handle(), self.config.refresh_period
        programs = {}
        for index in range(1, blocks + 1):
            start = first + (index - 1) * block
            actions = {self.schedule.action(index, step, start + block) for step in range(period + 2)}
            for action in sorted(actions, key=lambda a: list(Action).index(a)):
                programs[action, start] = self.program(action, start)
            if self.schedule.commits_separately(index) and index < blocks:
                programs[COMMIT, start] = self.program(COMMIT, start)
        for key, program in programs.items():
            program()
            program()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=handle):
                result = program()
            self.graphs[key] = (graph, result)
        torch.cuda.synchronize()
        for keys8, n in zip(self.keys8, filled):
            keys8.filled = n
        return self

    @torch.inference_mode()
    def generate(self, prompts: Sequence[Sequence[int]], max_new_tokens: int, *, prefilled: bool = False,
                 ignore_eos: bool = False) -> Generation:
        """Decode a batch of equal-length prompts with the model's own sampler (temperature 0).

        ``prefilled=True`` skips :meth:`prefill` when the cache already holds these prompts, for repeated timing.
        """
        m, block, length = self.model, self.model.block, len(prompts[0])
        if len(prompts) != self.batch or any(len(p) != length for p in prompts):
            raise ValueError("generate() needs exactly `batch` prompts of equal length")
        if length + max_new_tokens > self.capacity - 2 * block:
            raise ValueError("the request exceeds the engine's capacity")
        first = length // block * block if prefilled else self.prefill(prompts)
        if prefilled:
            for keys8 in self.keys8:
                keys8.filled = first
        out = Generation([[] for _ in prompts])
        ended, previous = [False] * self.batch, None
        last_block = -(-(length + max_new_tokens) // block)
        for index, start in enumerate(range(first, last_block * block, block), 1):
            tail = [list(p[start:]) if index == 1 else [] for p in prompts]
            samplers = [m.sampler(t + [m.mask_id] * (block - len(t))) for t in tail]
            ready = bool(self.keys8) and self.keys8[0].filled > 0
            step = 0
            while not all(s.done for s in samplers):
                action = self.schedule.action(index, step, start + block)
                current = [s.current for s in samplers]
                if action == Action.FUSED:
                    current = [p + c for p, c in zip(previous, current)]
                tokens, confidence, logits = self.run(action, start, current, quantize=ready)
                if action == Action.FUSED:
                    self._committed(start - block, ready)
                out.passes[action.value] += 1
                for r, s in enumerate(samplers):
                    if not s.done:
                        s.update(tokens[r], confidence[r], lambda i, r=r: logits[r, i].float().cpu())
                step += 1
            out.steps_per_block.append(step)
            previous = [s.current for s in samplers]
            for r in range(self.batch):
                new = previous[r][len(tail[r]):]
                out.tokens[r] += new
                ended[r] = ended[r] or (not ignore_eos and any(t in m.stop_ids for t in new))
            if all(ended) or start + block >= last_block * block:
                break
            if self.schedule.commits_separately(index):
                self.run(COMMIT, start, previous, quantize=ready)
                self._committed(start, ready)
                out.passes[COMMIT] += 1
        for r, tokens in enumerate(out.tokens):
            tokens = tokens[:max_new_tokens]
            stop = next((i for i, t in enumerate(tokens) if t in m.stop_ids), None)
            out.tokens[r] = tokens if stop is None or ignore_eos else tokens[:stop + 1]
        return out


# ----------------------------------------------------------------------------------------------------------- samplers
class ThresholdSampler:
    """SDAR's low-confidence-dynamic rule: accept every masked position above the threshold, at least one per step."""

    def __init__(self, tokens: Sequence[int], mask_id: int, threshold: float = 0.9):
        self.current, self.mask_id, self.threshold = list(tokens), mask_id, threshold
        self.done = mask_id not in self.current

    def update(self, tokens, confidence, row_logits=None) -> None:
        masked = [i for i, t in enumerate(self.current) if t == self.mask_id]
        accept = [i for i in masked if confidence[i] > self.threshold] or [max(masked, key=lambda i: confidence[i])]
        for i in accept:
            self.current[i] = tokens[i]
        self.done = self.mask_id not in self.current


class EditSampler:
    """LLaDA2's joint decode-and-edit rule at temperature 0.

    Masked positions are filled once their confidence passes the threshold, decoded tokens may be rewritten, and DELETE and
    SPLIT tokens change the content length of the block. After the last original mask is gone, up to ``post_steps`` more
    steps refine the block.
    """

    def __init__(self, tokens: Sequence[int], mask_id: int, delete_id: int, split_id: int, *, steps: int = 32,
                 threshold: float = 0.5, edit_threshold: float = 0.0, post_steps: int = 16, max_steps: int = 1000):
        self.current, self.mask_id, self.delete_id, self.split_id = list(tokens), mask_id, delete_id, split_id
        self.threshold, self.edit_threshold = threshold, edit_threshold
        self.post_steps, self.max_steps = post_steps, max_steps
        self.size = len(self.current)
        self.fixed = [t != mask_id for t in self.current]                                   # prompt tokens never change
        self.original = [not f for f in self.fixed]
        masks = sum(self.original)
        self.quota = [masks // steps + (s < masks % steps) for s in range(steps)]
        self.seen: set = set()
        self.post = self.step = 0
        self.done = masks == 0
        if not self.done:
            self._enter()

    def _enter(self) -> None:
        self.masked = [t == self.mask_id and not f for t, f in zip(self.current, self.fixed)]
        original = sum(o and m for o, m in zip(self.original, self.masked))
        self.inserted = sum(self.masked) - original
        self.post = self.post + 1 if original == 0 else 0
        if (not any(self.masked) and self.post > self.post_steps) or self.step >= self.max_steps:
            self.done = True

    def update(self, tokens, confidence, row_logits) -> None:
        tokens, old, masked = list(tokens), list(self.current), self.masked
        fill: set[int] = set()
        if any(masked):
            open_rows = [i for i in range(self.size) if masked[i]]
            if self.step < len(self.quota):
                need = self.quota[self.step] + self.inserted
                confident = [i for i in open_rows if confidence[i] > self.threshold]
                fill = set(confident if len(confident) >= need else
                           sorted(open_rows, key=lambda i: -confidence[i])[:need])
            else:
                fill = set(open_rows)
        rewrite = {i for i in range(self.size) if not masked[i] and not self.fixed[i]
                   and confidence[i] > self.edit_threshold and old[i] != tokens[i]}
        final = self.post >= self.post_steps
        if final:                                                      # the last round must leave a clean block
            fill = {i for i in range(self.size) if masked[i]}
            for i in fill | rewrite:
                if tokens[i] in (self.split_id, self.delete_id):
                    row = row_logits(i).clone()
                    row[self.split_id] = row[self.delete_id] = -float("inf")
                    tokens[i] = int(row.argmax())
        new = list(old)
        for i in fill | rewrite:
            new[i] = tokens[i]
        if (fill or rewrite) and not final and tuple(new) in self.seen:
            self._escape_loop(new, old, row_logits)
        self.seen.add(tuple(new))
        self._apply_edits(new, old)
        self.step += 1
        if self.current == old and self.mask_id not in self.current:
            self.done = True
        else:
            self._enter()

    def _escape_loop(self, new, old, row_logits) -> None:
        """Resample one changed position at a time until the block state is new."""
        for _ in range(5):
            changed = [i for i in range(self.size) if new[i] != old[i]]
            if not changed:
                return
            i = changed[int(torch.randint(len(changed), (1,)))]
            row = row_logits(i).clone()
            row[new[i]] = -float("inf")
            new[i] = int(row.argmax())
            if tuple(new) not in self.seen:
                return

    def _apply_edits(self, new, old) -> None:
        """Consume DELETE (drop the position) and SPLIT (insert a mask) at fixed block length."""
        tokens, original = [], []
        for token, before, was_original in zip(new, old, self.original):
            if token == self.delete_id:
                continue
            if token == self.split_id:
                tokens += [self.mask_id, before]
                original += [False, was_original]
            else:
                tokens.append(token)
                original.append(was_original)
        pad = max(0, self.size - len(tokens))
        self.current = (tokens + [self.mask_id] * pad)[:self.size]
        self.original = (original + [False] * pad)[:self.size]


# --------------------------------------------------------------------------------------------------------------- SDAR
def _prepare_sdar_imports() -> None:
    """Let the publisher's SDAR code import: use its Triton RMSNorm without the FlashAttention-2 extension, and restore two
    helpers that newer Transformers releases removed."""
    sys.modules["kernels"] = None
    import transformers.modeling_rope_utils as rope_utils
    import transformers.utils as hf_utils
    import transformers.utils.import_utils as hf_imports
    hf_imports._kernels_available = False
    spec = importlib.util.find_spec("flash_attn")
    if spec is None:
        raise ImportError("SDAR's modeling code needs the Python files of the flash-attn package (Triton RMSNorm)")
    package = types.ModuleType("flash_attn")
    package.__path__, package.__spec__ = list(spec.submodule_search_locations), spec

    def unused(*args, **kwargs):
        raise RuntimeError("attention runs through stable_dllm, not through the model's own FlashAttention-2 path")
    package.flash_attn_func = package.flash_attn_varlen_func = unused
    sys.modules["flash_attn"] = package
    if not hasattr(hf_utils, "LossKwargs"):
        from typing import TypedDict
        hf_utils.LossKwargs = TypedDict("LossKwargs", {}, total=False)
    rope_utils.ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope)


def _default_rope(config, device=None, seq_len=None, **kwargs):
    base = getattr(config, "rope_theta", None) or config.rope_parameters["rope_theta"]
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(dim * getattr(config, "partial_rotary_factor", 1.0))
    exponent = torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim
    return 1.0 / (base ** exponent), 1.0


def _pin_rmsnorm() -> None:
    """Fix the RMSNorm kernel's launch configuration. Its autotuner times candidates in every process, and different picks
    reduce in a different order, so results would vary between runs."""
    import triton
    kernel = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel

    def prune(configs, named_args, **kwargs):
        n = int(named_args["N"] if "N" in named_args else kwargs["N"])
        warps = min(max(triton.next_power_of_2(n) // 256, 1), 8)
        return [c for c in configs if c.num_warps == warps]
    kernel.early_config_prune = prune


class SdarModel:
    """:class:`BlockModel` over the publisher's SDAR-8B modules."""

    block, mask_id, stop_ids = 32, 151669, (151645, 151643)

    def __init__(self, hf_model):
        config, self.hf, self.core = hf_model.config, hf_model, hf_model.model
        self.blocks = list(self.core.layers)
        self.layers, self.heads = len(self.blocks), config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.heads
        self.device, self.dtype = next(hf_model.parameters()).device, torch.bfloat16
        self.rotate_half = inspect.getmodule(type(self.blocks[0].self_attn)).rotate_half

    def embed(self, ids):
        return self.core.embed_tokens(ids)

    def rotary(self, start, rows):
        rope = self.core.rotary_emb
        position = torch.arange(start, start + rows, device=self.device, dtype=torch.float32)
        angle = torch.outer(position, rope.inv_freq.to(self.device).float())
        angle = torch.cat((angle, angle), -1)
        s = rope.attention_scaling
        return tuple((f * s).to(self.dtype)[None, :, None] for f in (angle.cos(), angle.sin()))

    def _rotate(self, x, rotary):
        cos, sin = rotary
        return x * cos + self.rotate_half(x) * sin

    def norm(self, layer, x):
        return self.blocks[layer].input_layernorm(x)

    def keys_values(self, layer, h, rotary):
        a, shape = self.blocks[layer].self_attn, (*h.shape[:2], self.kv_heads, self.head_dim)
        return self._rotate(a.k_norm(a.k_proj(h).view(shape)), rotary), a.v_proj(h).view(shape)

    def queries(self, layer, h, rotary):
        a = self.blocks[layer].self_attn
        return self._rotate(a.q_norm(a.q_proj(h).view(*h.shape[:2], self.heads, self.head_dim)), rotary)

    def qkv(self, layer, h, rotary):
        return self.queries(layer, h, rotary), *self.keys_values(layer, h, rotary)

    def finish(self, layer, x, attention):
        b = self.blocks[layer]
        x = x + b.self_attn.o_proj(attention)
        return x + b.mlp(b.post_attention_layernorm(x))

    def logits(self, x):
        return self.hf.lm_head(self.core.norm(x))

    def sampler(self, tokens):
        return ThresholdSampler(tokens, self.mask_id)


def load_sdar(path: str, device: str = "cuda") -> tuple[SdarModel, Any]:
    """Load an SDAR checkpoint with 32-token blocks (e.g. ``JetLM/SDAR-8B-Chat-b32``). Returns ``(model, tokenizer)``."""
    _prepare_sdar_imports()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if not hasattr(config, "pad_token_id"):
        config.pad_token_id = None
    model = AutoModelForCausalLM.from_pretrained(path, config=config, trust_remote_code=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", device_map=device).eval()
    rope = model.model.rotary_emb                          # some Transformers versions load this buffer as zeros
    inv_freq, rope.attention_scaling = _default_rope(config, "cpu")
    rope.inv_freq = rope.original_inv_freq = inv_freq.to(device)
    _pin_rmsnorm()
    return SdarModel(model), AutoTokenizer.from_pretrained(path, trust_remote_code=True)


# ------------------------------------------------------------------------------------------------------------- LLaDA2
class Llada2Model:
    """:class:`BlockModel` for LLaDA2 mini: 20 layers, a mixture of 256 experts with block-level routing from layer 1."""

    layers, heads, kv_heads, head_dim, hidden = 20, 16, 4, 128, 2048
    experts, experts_per_token, experts_per_block = 256, 8, 48
    block, mask_id, stop_ids = 32, 156895, (156892,)
    delete_id, split_id, rope_dim, rope_theta = 156930, 156931, 64, 3000000.0
    dtype = torch.bfloat16

    def __init__(self, path: str, device: str = "cuda"):
        from safetensors import safe_open
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        self.device, self.fused_experts, root = device, fused_experts, Path(path)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.p: list[dict[str, torch.Tensor]] = [{} for _ in range(self.layers)]
        shape = (self.experts, 1024, self.hidden), (self.experts, self.hidden, 512)
        self.up = [None] + [torch.empty(shape[0], device=device, dtype=self.dtype) for _ in range(self.layers - 1)]
        self.down = [None] + [torch.empty(shape[1], device=device, dtype=self.dtype) for _ in range(self.layers - 1)]
        top = {"model.word_embeddings.weight": "embedding", "model.norm.weight": "final_norm", "lm_head.weight": "head"}
        for name in sorted(set(index.values())):
            with safe_open(str(root / name), framework="pt", device="cpu") as weights:
                for key in weights.keys():
                    tensor = weights.get_tensor(key)
                    if key in top:
                        setattr(self, top[key], tensor.to(device))
                        continue
                    parts = key.split(".")
                    layer, rest = int(parts[2]), ".".join(parts[3:])
                    if not rest.startswith("mlp.experts."):
                        self.p[layer][rest] = tensor.to(device)
                    elif parts[6] == "down_proj":
                        self.down[layer][int(parts[5])].copy_(tensor)
                    else:
                        half = slice(0, 512) if parts[6] == "gate_proj" else slice(512, 1024)
                        self.up[layer][int(parts[5]), half].copy_(tensor)
        for layer, p in enumerate(self.p):
            prefix = "mlp." if layer == 0 else "mlp.shared_experts."
            p["up"] = torch.cat((p.pop(prefix + "gate_proj.weight"), p.pop(prefix + "up_proj.weight"))).contiguous()
            p["down"] = p.pop(prefix + "down_proj.weight")
            if layer:
                p["gate"], p["bias"] = p.pop("mlp.gate.weight").float(), p.pop("mlp.gate.expert_bias").float()
        exponent = torch.arange(0, self.rope_dim, 2, dtype=torch.int64).float() / self.rope_dim
        self.inv_freq = (1.0 / self.rope_theta ** exponent).to(device)

    @staticmethod
    def _rms(x, weight, eps=1e-6):
        y = x.float()
        return weight * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)

    def embed(self, ids):
        return self.embedding[ids]

    def rotary(self, start, rows):
        angle = torch.arange(start, start + rows, device=self.device, dtype=torch.float32)[:, None] * self.inv_freq
        angle = torch.cat((angle, angle), -1)
        return angle.cos().to(self.dtype)[:, None], angle.sin().to(self.dtype)[:, None]

    def _rotate(self, x, rotary):
        (cos, sin), n = rotary, self.rope_dim
        head, tail = x[..., :n], x[..., n:]
        turned = torch.cat((-head[..., n // 2:], head[..., :n // 2]), -1)
        return torch.cat((head * cos + turned * sin, tail), -1)

    def norm(self, layer, x):
        return self._rms(x, self.p[layer]["input_layernorm.weight"])

    def _project(self, layer, h, rows_of_weight):
        w = self.p[layer]["attention.query_key_value.weight"][rows_of_weight]
        batch, rows = h.shape[:2]
        return (h.reshape(-1, self.hidden) @ w.T).view(batch, rows, -1, self.head_dim)

    def qkv(self, layer, h, rotary):
        p, nh, nkv = self.p[layer], self.heads, self.kv_heads
        x = self._project(layer, h, slice(None))
        q = self._rotate(self._rms(x[:, :, :nh], p["attention.query_layernorm.weight"]), rotary)
        k = self._rotate(self._rms(x[:, :, nh:nh + nkv], p["attention.key_layernorm.weight"]), rotary)
        return q, k, x[:, :, nh + nkv:]

    def keys_values(self, layer, h, rotary):
        x = self._project(layer, h, slice(self.heads * self.head_dim, None))
        k = self._rms(x[:, :, :self.kv_heads], self.p[layer]["attention.key_layernorm.weight"])
        return self._rotate(k, rotary), x[:, :, self.kv_heads:]

    def queries(self, layer, h, rotary):
        x = self._project(layer, h, slice(0, self.heads * self.head_dim))
        return self._rotate(self._rms(x, self.p[layer]["attention.query_layernorm.weight"]), rotary)

    def finish(self, layer, x, attention):
        p, shape = self.p[layer], x.shape
        attention = attention.reshape(-1, self.heads * self.head_dim)
        x = x.reshape(-1, self.hidden) + attention @ p["attention.dense.weight"].T
        return (x + self._feed_forward(layer, self._rms(x, p["post_attention_layernorm.weight"]))).view(shape)

    def _feed_forward(self, layer, h):
        p = self.p[layer]
        gate, up = (h @ p["up"].T).chunk(2, -1)
        shared = (F.silu(gate) * up) @ p["down"].T
        if layer == 0:
            return shared
        n, blocks = h.shape[0], h.shape[0] // self.block
        scores = torch.sigmoid(F.linear(h.float(), p["gate"]))
        ranked = scores + p["bias"]
        # every 32-token block may use 48 experts; each token picks its top 8 among them
        _, allowed = ranked.view(blocks, self.block, self.experts).amax(1).topk(self.experts_per_block, dim=-1)
        mask = torch.zeros((blocks, self.experts), dtype=torch.bool, device=h.device).scatter_(1, allowed, True)
        mask = mask[:, None, :].expand(blocks, self.block, self.experts).reshape(n, self.experts)
        _, chosen = ranked.masked_fill(~mask, -float("inf")).topk(self.experts_per_token, dim=-1)
        weight = scores.gather(1, chosen)
        weight = weight / (weight.sum(-1, keepdim=True) + 1e-20) * 2.5
        return self.fused_experts(h, self.up[layer], self.down[layer], weight.float(), chosen.to(torch.int32)) + shared

    def logits(self, x):
        return self._rms(x, self.final_norm) @ self.head.T

    def sampler(self, tokens):
        return EditSampler(tokens, self.mask_id, self.delete_id, self.split_id)


def load_llada2(path: str, device: str = "cuda") -> tuple[Llada2Model, Any]:
    """Load a local LLaDA2 mini checkpoint directory. Returns ``(model, tokenizer)``."""
    from transformers import AutoTokenizer
    return Llada2Model(path, device), AutoTokenizer.from_pretrained(path, trust_remote_code=True)
