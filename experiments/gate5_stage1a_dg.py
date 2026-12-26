"""Gate 5 Stage 1A (D-106): DiffusionGemma-26B-A4B sparse GLOBAL attention inside vLLM's ``FULL`` CUDA graphs.

Until now every sparse arm needed vLLM's PIECEWISE mode, which runs the attention layers one by one from Python; that costs
about 5 ms per step. Only the refresh chain needed it: its launches had the sequence length baked in. Here everything that
changes between steps (length, canvas position, tile budget, page lists) lives in device memory, so two extra graphs of the
256-token canvas are captured next to vLLM's own graph and serve every length:

* ``held``     lays out the queries, reads the kept pages with the pinned FlashAttention-4 kernel, folds token 0;
* ``refresh``  the same after selecting the tiles again (one launch, bit-identical to the frozen chain).

Carrying a map to the next canvas is a ``held`` step: the tiles committed since the last refresh belong to the always-kept
tail that every sparse step appends (``base`` in the table row), so it adds no launch. ``allkept`` is ``held`` with ``base = 0``.

vLLM itself is not modified on disk. The same code runs eagerly in a PIECEWISE build, which gives the bit-exact control.
"""
from __future__ import annotations

import re
import time

import numpy as np

from experiments.gate5_stage1a_backbone import head_cap, tile_budget, tiles_of

GLOBAL = (5, 11, 17, 23, 29)
UNITS, HEADS, KV, CANVAS, DIM = 32, 16, 2, 256, 512
LOCAL_DIM, WINDOW = 256, 1023                                     # head width and window of the other layers
MAX_TOKENS, TCAP = 131072, 2048
SPLITS = 2                          # FA4's own rule for this geometry at every length above 256 tokens; another value rounds differently
TOP_BLOCKS = 66                     # blocks per KV head that look for the largest keys
SCALE2 = float(np.float32(1.4426950408889634))
ALLKEPT = "allkept_fa4"
# Block sizes and warps of the four softmax sums in vLLM's sampling step. PyTorch picks them by timing whenever it compiles that step, and they decide the
# last bits of some sums and, through the next step's input, a request's tokens. Fixed here for every arm in both builds, to what the ``FULL`` build had.
SOFTMAX = {"triton_red_fused__log_softmax": (dict(XBLOCK=1, R0_BLOCK=2048), 16), "triton_per_fused__log_softmax": (dict(XBLOCK=1), 2),
           "triton_red_fused__log_softmax_exp_mul_sum": (dict(XBLOCK=1, R0_BLOCK=2048), 16), "triton_per_fused__log_softmax_exp_mul_neg_sum": (dict(XBLOCK=32), 2)}


def fix_softmax_blocks(cls):
    """Compile the kernels in ``SOFTMAX`` with those sizes only. ``cls``: PyTorch's ``CachingAutotuner``. Returns the names it was done for, as they come."""
    prepare, done = cls.precompile, []

    def precompile(self, warm_cache_only=False, *a, **kw):
        prepare(self, warm_cache_only, *a, **kw)
        name = re.sub(r"_\d+$", "", self.inductor_meta.get("kernel_name", ""))
        if warm_cache_only or name not in SOFTMAX:
            return
        kwargs, warps = SOFTMAX[name]
        old = self.launchers[0].config
        if len(self.launchers) > 1 or (dict(old.kwargs), old.num_warps, old.num_stages) != (kwargs, warps, 1):
            self._ensure_kernel_loaded()
            self.compile_results = [self._precompile_config(type(old)(dict(kwargs), num_warps=warps, num_stages=1))]
            self.launchers, self._cached_launcher = [], None
            self._make_launchers()
        done.append(name)
    cls.precompile = precompile
    return done


def step_row(length, start, *, skip=.95, k_min=0, base=None, filled=0):
    """Device table row of one step. ``base``: first always-kept tile of the live map (``None``: refresh now)."""
    m0 = start // 64
    b = tile_budget(length, m0, skip, k_min)
    return [0, start, length, 0, m0, UNITS * b, head_cap(b, m0), 0, 0, m0 if base is None else base, filled, 0]


class Schedule:
    """When to refresh: the frozen Gate 2I schedule (``gate2i_policy.action``) of one request."""

    def __init__(self, arm, skip=None, k_min=0):
        self.arm, self.k_min = arm, k_min
        if arm == ALLKEPT:
            self.spec, self.skip = None, 0.
        else:
            from experiments.gate2i_policy import parse
            self.spec = parse(arm)
            assert not self.spec.use_a1_after
            self.skip = self.spec.skip if skip is None else skip
        self.reset()

    def reset(self):
        self.base, self.filled = None, 0

    def step(self, canvas, call, length, start):
        """``(kind, table row)`` for call ``call`` of canvas ``canvas`` (both from 1)."""
        if self.spec is None:
            return "held", step_row(length, start, base=0)
        from experiments.gate2i_policy import action
        act = action(self.spec, canvas, call)
        if act == "full" or self.base is None:
            row = step_row(length, start, skip=self.skip, k_min=self.k_min, filled=self.filled)
            self.base, self.filled = row[4], 64 * row[4]
            return "refresh", row
        assert act in ("held", "carry"), act
        return "held", step_row(length, start, skip=self.skip, k_min=self.k_min, base=self.base, filled=self.filled)


class SparseGlobal:
    """Device state of the five GLOBAL layers, the attention replacement, and the extra FULL graphs."""

    def __init__(self, *, ranks=256, cap8=MAX_TOKENS):
        import torch
        from experiments import gate5_stage1a_kernels as kernels
        from experiments.gate3_dg_consumer import ResidentPagedFA4
        assert ranks % 16 == 0 and ranks <= 1024
        self.call, self.ranks, self.cap8 = kernels.call, ranks, cap8
        self.fa4 = ResidentPagedFA4()
        new = lambda *s, dtype=torch.float32: torch.zeros(s, dtype=dtype, device="cuda")
        i32, n = torch.int32, len(GLOBAL)
        self.st = new(1, 12, dtype=i32)
        self.lm, self.row, self.pmax = new(UNITS, TCAP, 128), new(UNITS, 3, 128), new(UNITS, 4, TCAP)
        self.work = new(68, dtype=i32)                            # error flag and progress inside a selection launch
        self.score, self.tile = new(UNITS, ranks), new(UNITS, ranks, dtype=i32)
        self.k8 = [torch.zeros((KV, cap8, DIM), dtype=torch.float8_e4m3fn, device="cuda") for _ in range(n)]
        self.chan, self.top = [torch.ones((KV, DIM), device="cuda") for _ in range(n)], new(KV, DIM)
        self.keep = [new(UNITS, TCAP, dtype=torch.uint8) for _ in range(n)]
        self.count = [new(UNITS, 2, dtype=i32) for _ in range(n)]
        self.cache, self.table = [None] * n, None                 # bound at the first call of each layer
        self.capturing, self.planned = None, None                 # step kind during capture / for the current step
        self.schedule, self.rt, self.fresh = None, None, False
        self.causal, self.last = None, None                       # vLLM's per-request flag (1 commit pass, 0 denoising step); last pass
        self.log, self.audit = [], False
        self.staging = torch.zeros((64, 1, 12), dtype=i32).pin_memory()
        self.turn = 0
        self.runner = None                                        # vLLM's model runner
        self.capture_fn, self.backbone = None, None               # vLLM's closure for one more capture; ``Backbone`` or ``None``: vLLM's layers
        self.layers = None                                        # the ``Backbone`` that is being captured

    # -------------------------------------------------------------------------------------------- one layer
    def attention(self, kind, l, query, cache, table, output):
        """Sparse attention of GLOBAL layer ``l``; launches only, no host synchronization."""
        import torch
        q = query[:CANVAS]
        self.cache[l] = cache
        if self.table is None or self.table.data_ptr() != table.data_ptr():
            self.table = table
        st = self.fa4.layer(GLOBAL[l], 32)
        if kind == "refresh":
            self.select(l, q, cache, table)
        else:
            self.call("g5_dg_qpack", q, q.stride(0), q.stride(1), table, self.st, self.count[l], st.q_packed, st.pages, st.lengths, st.bosk,
                      st.pages.shape[1])
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
        b = self.fa4.bind(cache)
        assert b["single"] and b["subps"] == 32
        (k, v), = b["kv"]
        with self.fa4.pool:
            _flash_attn_fwd(st.q_packed, k, v, cu_seqlens_q=st.cuq, seqused_k=st.lengths, max_seqlen_q=128, max_seqlen_k=MAX_TOKENS,
                            page_table=st.pages, softmax_scale=1., causal=True, dynamic_causal=st.flags, return_lse=True, pack_gqa=False,
                            num_splits=SPLITS, out=st.out_packed, lse=st.lse.view(1, -1))
        from experiments.gate3_dg_consumer import _dg_out_bos_fold
        o = output if output.dim() == 3 else output.view(output.shape[0], HEADS, DIM)
        _dg_out_bos_fold[(HEADS, CANVAS)](q, cache, b["value"], table, st.bosk, st.out_packed, st.lse, o, CANVAS, CANVAS, q.stride(1),
                                          q.stride(0), b["kp"], b["kh"], o.stride(0), o.stride(1), 1., HEADS // KV, DIM, True, num_warps=4)
        return output

    def select(self, l, q, cache, table, steps=3):
        """New tile lists, and the queries and pages of the consumer. ``steps``: 1 FP8 copy of new keys and log-mass scan + 2 the rest."""
        import torch
        from experiments.gate5_stage1a_backbone import SMS
        # logits of token 0: the same PyTorch operations as the frozen ``dg_anchor``
        k0 = cache.index_select(0, table[:1].long())[0, :, 0, :DIM].float()
        bos = torch.einsum("hrd,hd->hr", q.transpose(0, 1).float(), k0.repeat_interleave(HEADS // KV, 0)).contiguous()
        st = self.fa4.layer(GLOBAL[l], 32)
        self.call("g5_dg_select", steps, q, q.stride(0), q.stride(1), cache, cache.stride(0), cache.stride(1), cache.stride(2), table, self.k8[l],
                  self.cap8, self.chan[l], bos, self.st, self.lm, self.work, self.row, self.pmax, self.score, self.tile, self.keep[l], st.q_packed,
                  st.pages, self.count[l], st.lengths, st.bosk, SMS, TCAP, self.ranks, st.pages.shape[1], SCALE2)

    def check(self):
        """Raise if a selection launch waited for its own blocks in vain since this object was built."""
        if int(self.work[0]):
            raise RuntimeError("incomplete selection launch: the results of this run are not valid")

    # -------------------------------------------------------------------------------------------- one step
    def begin(self, schedule, audit):
        """New request: ``schedule`` = ``Schedule`` or ``None`` (native dense)."""
        self.schedule, self.audit, self.log, self.fresh, self.planned = schedule, audit, [], True, None
        if schedule is not None:
            schedule.reset()
            if schedule.spec is None:
                for x in self.count:
                    x.zero_()

    def write_row(self, row):
        h = self.staging[self.turn % 64]
        self.turn += 1
        h.numpy()[0] = row
        self.st.copy_(h, non_blocking=True)

    def plan(self, phase, length, start, n, canvas, call):
        """Host decision for the coming forward pass; ``None`` = native attention."""
        self.planned = None
        if self.schedule is None or phase != "denoise" or n != CANVAS or start < 64:
            return None
        kind, row = self.schedule.step(canvas, call, length, start)
        assert kind == "held" or row[6] <= self.ranks, "more ranks per unit than captured"
        self.write_row(row)
        self.planned = kind
        if self.audit:
            self.log.append(dict(canvas=canvas, call=call, kind=kind, length=length, start=start, base=row[9], m0=row[4]))
        return kind

    def scales(self, l):
        """Channel scales of the FP8 keys of layer ``l``, once per request before its first refresh (``amax / 448``)."""
        cache = self.cache[l]
        self.top.zero_()
        self.call("g5_dg_top", cache, cache.stride(0), cache.stride(1), cache.stride(2), self.table, self.st, self.top, TOP_BLOCKS)
        self.chan[l].copy_((self.top / 448.).clamp_min(1e-8))
        self.fresh = self.fresh and l + 1 < len(GLOBAL)

    def before_forward(self):
        if self.planned == "refresh" and self.fresh:
            for l in range(len(GLOBAL)):
                self.scales(l)

    def after_forward(self):
        """Audit only: tiles kept by this step, per layer (device tensors, read at the end of the request)."""
        if self.audit and self.planned:
            import torch
            self.log[-1]["optional"] = torch.stack([c[:, 0].sum() for c in self.count])
            if self.planned == "refresh":
                t = tiles_of(self.log[-1]["length"])
                self.log[-1]["keep"] = [k[:, :t].clone() for k in self.keep]

    # -------------------------------------------------------------------------------------------- hooks into vLLM
    def install(self):
        """Patch the attention backend, the FULL graph manager and the sampler's block sizes (call before the engine is built)."""
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        from vllm.v1.worker.gpu import cudagraph_utils as cu
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        native_forward, native_capture, native_run = FlashAttentionImpl.forward, cu.CudaGraphManager.capture, cu.CudaGraphManager.run_fullgraph
        native_sample = GPUModelRunner.sample_tokens
        me = self

        def forward(impl, layer, query, key, value, cache, md, output, *a, **kw):
            kind = me.capturing or (me.planned if me.eager else None)
            if kind in ("held", "refresh") and md is not None and impl.head_size == DIM:
                me.causal = md.causal
                l = GLOBAL.index(int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1)))
                assert impl.num_heads == HEADS and impl.num_kv_heads == KV and impl.scale == 1. and impl.logits_soft_cap in (None, 0.)
                if not me.eager:
                    return me.attention(kind, l, query, cache, md.block_table[0], output)
                me.cache[l], me.table = cache, md.block_table[0]
                if kind == "refresh" and me.fresh:
                    me.scales(l)
                me.attention(kind, l, query, cache, md.block_table[0], output)
                if l == len(GLOBAL) - 1:
                    me.after_forward()
                return output
            if me.layers is not None and md is not None and impl.head_size == LOCAL_DIM:
                assert impl.sliding_window == (WINDOW, 0) and impl.scale == 1. and impl.logits_soft_cap in (None, 0.)
                return me.layers.local(query, cache, md, output)
            return native_forward(impl, layer, query, key, value, cache, md, output, *a, **kw)

        def capture(mgr, create_forward_fn, *a, **kw):
            native_capture(mgr, create_forward_fn, *a, **kw)
            full = [d for d in mgr.graphs if d.num_tokens == CANVAS and d.num_ubatches == 1]
            if type(mgr) is cu.ModelCudaGraphManager and full:
                me.manager, me.capture_fn, me.descs = mgr, create_forward_fn, full
                me.graphs = me.capture_extra(("held", "refresh"))

        def run_fullgraph(mgr, desc):
            graphs = me.backbone.graphs if me.backbone else me.graphs
            graph = graphs.get((desc, me.planned or "dense")) if mgr is me.manager else None
            if graph is None:
                assert me.planned is None, "no sparse graph for this batch"
                return native_run(mgr, desc)
            cu.get_offloader().sync_prev_onload()
            me.before_forward()
            graph.replay()
            me.after_forward()

        def sample_tokens(runner, grammar_output):
            out = native_sample(runner, grammar_output)
            me.runner = runner
            return out

        FlashAttentionImpl.forward, cu.CudaGraphManager.capture, cu.CudaGraphManager.run_fullgraph = forward, capture, run_fullgraph
        GPUModelRunner.sample_tokens = sample_tokens
        self.softmax = fix_softmax_blocks(CachingAutotuner)
        self.eager = False
        return self

    def capture_extra(self, kinds):
        """Graphs of the 256-token canvas like vLLM's own, one per kind of step."""
        import torch
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu import cudagraph_utils as cu
        mgr, graphs = self.manager, {}
        # a harmless dummy geometry while capturing: 4096 visible tokens, everything after tile 60 kept
        self.write_row([0, 3840, 4096, 0, 60, UNITS * 4, 8, 0, 0, 60, 0, 0])
        with torch.inference_mode(), cu.graph_capture(device=mgr.device):
            for desc in self.descs:
                for kind in kinds:
                    self.capturing = kind
                    try:
                        self.capture_fn(desc, warmup=True)(CUDAGraphMode.NONE)
                        fn = self.capture_fn(desc, warmup=False)
                        graph = torch.cuda.CUDAGraph()
                        cu.get_offloader().sync_prev_onload()
                        cu.set_graph_pool_id(mgr.pool)
                        with torch.cuda.graph(graph, mgr.pool, stream=mgr._capture_stream(desc)):
                            fn(CUDAGraphMode.NONE)
                            cu.get_offloader().join_after_forward()
                    finally:
                        self.capturing = None
                    graphs[desc, kind] = graph
        return graphs

    def capture_backbone(self):
        """``Backbone`` graphs next to vLLM's own, after a first request (``self.backbone`` selects between them)."""
        return Backbone(self, self.runner.model)

    def bind(self, rt, eager):
        """Follow the runtime's phase clock (``rt.before`` runs on the host before every forward pass)."""
        self.rt, self.eager = rt, eager
        inner = rt.before

        def before(phase, length, start, n):
            inner(phase, length, start, n)
            self.last = phase, length, start, n
            self.plan(phase, length, start, n, rt.canvas, rt.call)
        rt.before = before
        return self


class Backbone:
    """The layers of the 256-token canvas with native launches, for every arm alike.

    vLLM's modules still do the products in front of and behind the attention, and the GLOBAL layers keep their FlashAttention-4 kernels. ``g5_dg_heads``
    does what lies between the q/k/v product and the attention (norms, rotary embedding, cache write; vLLM: five launches). ``g5_dg_local`` is the attention of
    the LOCAL layers. What follows the attention takes two launches instead of about 24: ``g5_dg_route``
    (residual sums, the norms before the dense MLP, the router and the experts, the choice of the experts) and ``g5_dg_experts`` (dense MLP
    and experts side by side, the norms behind them, and the norm in front of the next attention). The weights are vLLM's own tensors.
    """

    def __init__(self, sparse, model):
        import torch
        from experiments import gate5_stage1a_kernels as kernels
        self.sparse, self.call = sparse, kernels.call
        new = lambda *s, dtype=torch.bfloat16: torch.zeros(s, dtype=dtype, device="cuda")
        R, H, E, N, W, f32, i32 = CANVAS, 2816, 128, 704, 2112, torch.float32, torch.int32
        self.items = E + 9 * R // 64
        self.h, self.x, self.y1, self.y2 = (new(R, H) for _ in range(4))
        self.tid, self.weight, self.use = new(R, 8, dtype=i32), new(R, 8, dtype=f32), new(E, 16 * ((R // 32 + 1) // 2), dtype=torch.uint8)
        self.state, self.done, self.act, self.wact, self.out = new(5, dtype=i32), new(self.items, dtype=i32), new(self.items * 64, N), new(R, W), new(R, 9, H)
        self.part, self.work = new(512 * 16512, dtype=torch.uint8), new(33, dtype=i32)       # partial results and counters of the LOCAL attention
        self.q = new(R, HEADS * DIM)
        inner = model.model
        self.blocks, norms = list(inner.layers), [b.input_layernorm.weight for b in inner.layers] + [inner.norm.weight]
        self.weights = []
        for l, b in enumerate(self.blocks):
            (up,), (down,) = ([p for p in b.moe.parameters() if p.dim() == 3 and tuple(p.shape) == s] for s in ((E, 2 * N, H), (E, H, N)))
            route = (b.post_attention_layernorm.weight, b.pre_feedforward_layernorm.weight, b.pre_feedforward_layernorm_2.weight, b.router.scale.to(torch.bfloat16),
                     b.router.proj.weight, b.moe.per_expert_scale.to(f32))
            after = (b.post_feedforward_layernorm_1.weight, b.post_feedforward_layernorm_2.weight, b.post_feedforward_layernorm.weight, norms[l + 1])
            mlp = b.mlp.gate_up_proj.weight, b.mlp.down_proj.weight
            assert all(w.dtype == torch.bfloat16 and w.is_contiguous() for w in (*route[:5], *after, *mlp, up, down))
            assert mlp[0].shape == (2 * W, H) and mlp[1].shape == (H, W) and route[4].shape == (E, H)
            self.weights.append((route, float(b.router.root_size.to(torch.bfloat16)), (up, down, *mlp, *after, float(b.layer_scalar.to(torch.bfloat16)))))
        self.graphs = self.capture(type(model))

    def capture(self, cls):
        """The three graphs, captured by vLLM's own closure with this forward pass in place of the model's."""
        forward = cls.forward
        cls.forward = lambda model, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kw: self.forward(positions, inputs_embeds)
        self.sparse.layers = self
        try:
            return self.sparse.capture_extra(("dense", "held", "refresh"))
        finally:
            cls.forward, self.sparse.layers = forward, None

    def attention(self, l, positions, x):
        """The attention module of layer ``l`` on normalized rows ``x``: output product of the attention."""
        import torch
        from vllm.model_executor.layers.attention.attention import get_attention_context
        block = self.blocks[l].self_attn
        attn, D, kv = block.attn, block.head_dim, block.num_kv_heads
        md, _, cache, slots = get_attention_context(attn.layer_name)
        qkv, _ = block.qkv_proj(x)
        q = self.q.view(-1)[:CANVAS * HEADS * D].view(CANVAS, HEADS, D)
        table = block.rotary_emb._match_cos_sin_cache_dtype(q)
        # vLLM's cache [page][KV head][tokens of a page][K | V], in memory [page][token][KV head][K | V]
        page = cache.shape[2]
        assert cache.shape[1:] == (kv, page, 2 * D) and cache.stride() == (page * kv * 2 * D, 2 * D, kv * 2 * D, 1) and block.rotary_emb.rotary_dim == D
        assert table.shape[1:] == (D,) and table.is_contiguous() and positions.dtype == slots.dtype == torch.int64 and min(len(positions), len(slots)) >= CANVAS
        self.call("g5_dg_heads", qkv, block.q_norm.weight, block.k_norm.weight, table, table.shape[0], positions, slots, q, cache, cache.shape[0] * page, CANVAS, kv, D)
        out = torch.empty(CANVAS, HEADS, D, dtype=q.dtype, device=q.device)
        attn.impl.forward(attn, q, None, None, cache, md, output=out)
        return block.o_proj(out.view(CANVAS, HEADS * D))[0]

    def local(self, q, cache, md, output):
        """Attention of a LOCAL layer over vLLM's cache ``[page][KV head][16 tokens][K | V]``."""
        pages, D = cache.shape[0], LOCAL_DIM
        assert cache.shape[1:] == (8, 16, 2 * D) and cache.stride() == (16 * 16 * D, 2 * D, 16 * D, 1) and q.shape == (CANVAS, HEADS, D) and q.is_contiguous()
        o = output.view(CANVAS, HEADS, D)
        assert o.is_contiguous() and md.causal is not None
        self.call("g5_dg_local", q, cache, pages, md.block_table[0], md.block_table.shape[1], md.seq_lens, md.query_start_loc, md.causal, o, self.part, self.work)
        return output

    def check(self):
        """Raise if a launch waited for its own blocks in vain since this object was built."""
        if int(self.work[0]) or int(self.state[4]):
            raise RuntimeError("incomplete launch: the results of this run are not valid")

    def feed_forward(self, l, o):
        """Everything behind the output product ``o`` of layer ``l``: residual rows ``h`` in place, normalized rows for the next layer in ``x``."""
        route, root, layer = self.weights[l]
        self.call("g5_dg_route", o, self.h, self.y1, self.y2, *route, self.tid, self.weight, self.use, root, CANVAS)
        self.call("g5_dg_experts", self.y1, self.y2, self.h, self.x, *layer, self.use, self.state, self.done, self.act, self.wact, self.out, self.tid,
                  self.weight, CANVAS, 64, self.items, 132)

    def forward(self, positions, embeds):
        self.h.copy_(embeds)
        x = self.blocks[0].input_layernorm(self.h)
        for l in range(len(self.blocks)):
            self.feed_forward(l, self.attention(l, positions, x))
            x = self.x
        return x


# ------------------------------------------------------------------------------------------------ requests
def build(mode, *, ranks=256):
    """One vLLM engine (``FULL`` or ``PIECEWISE``) with the sparse GLOBAL path installed. ``r`` = the Gate 2S-2 runner module
    after ``setup()``. Returns ``(worker, SparseGlobal)``."""
    from experiments import gate2d_dg as d2
    from experiments import gate2s2_dg_runner as r
    sparse = SparseGlobal(ranks=ranks).install()
    worker = r.build_worker("FULL")[0] if mode == "FULL" else d2.build_worker()[0]
    return worker, sparse.bind(worker.rt, eager=mode != "FULL")


def request(worker, sparse, tokens, *, arm, seed, max_tokens, skip=None, k_min=0, audit=False):
    """One native request. ``arm``: ``None`` = the build's own dense attention, ``allkept_fa4`` or a Gate 2I arm name."""
    import random
    import torch
    from torch._dynamo.utils import counters
    from vllm import SamplingParams
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    from experiments.diffusiongemma_graphwalks_20261121.runner import DisabledStore
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rt = worker.rt
    rt.sota_route = rt.policy = rt.budget_rule = rt.epsilon = None
    rt.audit = False
    rt.reset(len(tokens))
    rt.timing_spans = []
    sparse.begin(None if arm is None else Schedule(arm, skip, k_min), audit)
    worker.native.STATE.update(active=True, calls=DisabledStore())
    stat = lambda: (worker.capture_count, worker.jit_count, sum(counters["stats"].values()), torch.cuda.memory_stats()["num_alloc_retries"])
    before = stat()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        out = worker.model.generate([{"prompt_token_ids": tokens}],
                                    SamplingParams(max_tokens=max_tokens, temperature=1.0, skip_special_tokens=False), use_tqdm=False)[0].outputs[0]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    finally:
        worker.native.STATE["active"] = False
        sparse.planned = sparse.schedule = None
    sparse.check()
    if sparse.backbone is not None:
        sparse.backbone.check()
    after = stat()
    ids = list(out.token_ids)
    counts = rt.finish()["counts"]
    S = t1 - rt.denoise_begin
    rec = dict(arm=arm or "dense", prompt_tokens=len(tokens), T=len(ids), N=counts["N"], C=counts["C"], N_over_C=counts["N"] / max(1, counts["C"]),
               finish_reason=out.finish_reason, W_seconds=t1 - t0, S_seconds=S, prefill_seconds=t1 - t0 - S, S_over_N_ms=1e3 * S / counts["N"],
               output_sha256=digest(json_bytes(ids)), captures_inside=after[0] - before[0], compiles_inside=after[1] - before[1],
               dynamo_stat_delta=after[2] - before[2], allocation_retries=after[3] - before[3])
    if audit and sparse.log:
        rec.update(tile_counts(sparse.log))
    return rec, ids


def tile_counts(log):
    """Physical tiles of the GLOBAL layers over a request: eligible, kept, and the share skipped."""
    eligible = kept = 0
    kinds = dict(refresh=0, held=0)
    for e in log:
        t = tiles_of(e["length"])
        eligible += len(GLOBAL) * UNITS * t
        kept += int(e["optional"].sum()) + len(GLOBAL) * UNITS * (t - e["base"])
        kinds[e["kind"]] += 1
    return dict(global_eligible_tiles=eligible, global_kept_tiles=kept, global_skip=1 - kept / eligible, steps=kinds)
