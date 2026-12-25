"""Gate 5 Stage 1A (D-106): the shared native decode backbone of SDAR-8B-Chat-b32 and LLaDA2.2-mini.

One ``Stack`` runs every pass of a block-diffusion decoder with the kernels of ``gate5_stage1a_kernels``. Dense decoding
and Stable-dLLM use the same embedding, norms, projections, MLP / MoE, KV store and LM head; only the attention work table
differs. That is the fairness rule of this study: an optimization of the shared parts reaches both arms by construction.

A pass works on *row blocks* (32 tokens of one request): first the ``steps`` live blocks that need logits, then the
``commits`` clean blocks whose keys and values enter the cache. Both kinds share one forward pass, because every layer
stores all new keys and values before its attention runs. Clean rows stop after the last layer's keys and values. So

* ``run(S)`` is a dense denoising step, ``run(0, C)`` a separate Commit pass and ``run(S, C)`` the fused transition
  ``[Commit(c) || Step 0(c + 1)]``; a prompt is prefilled by Commit passes over many blocks at once;
* ``run(S, mode=1, select=True)`` is a refresh step, ``run(S, mode=1)`` a held step of Stable-dLLM.

Everything that changes between passes, i.e. token ids, positions, visible lengths, tile budgets and tile lists, lives in
device tables, so one captured CUDA graph per pass shape serves all requests and lengths.

The module level imports only NumPy, so the work-table code is testable without a GPU.
"""
from __future__ import annotations

import math

import numpy as np

from experiments.gate5_stage1a_common import BLOCK, D, SHAPE

TILE, G = 64, 4                                   # tokens per KV tile, query heads per KV head
STORE8, SELECT, BOS, DENSE, MASK, COMMIT, PART, LIST, ANCHOR, PAIR = (1 << i for i in range(10))      # RowBlock.flags (g5.cuh)
ROW_WORDS, SEG_WORDS, SPAN_WORDS, STRIDE, SMS = 12, 9, 3, 16, 132
SCALE = D ** -0.5
SCALE2 = float(np.float32(SCALE * 1.4426950408889634))


# ------------------------------------------------------------------------------------------------ host work tables
def tiles_of(length):
    return -(-length // TILE)


def optional_tiles(start):
    """Tiles ``[0, m0)`` may be skipped: they were committed at least one block before the current one."""
    return max(0, (start - BLOCK) // TILE)


def tile_budget(length, m0, skip, k_min_tokens=0):
    """Optional tiles per query head. ``k_min_tokens`` keeps at least that many tokens: ``keep = max(1 - s, k_min / L)``.
    With ``k_min_tokens = 0`` this is the frozen ``prefix_budget`` rule."""
    t = tiles_of(length)
    keep = min(1., max(1 - skip, k_min_tokens / length))
    return min(m0, max(1, math.ceil(t * keep - 1e-9) - (t - m0)))


def head_cap(budget, m0):
    """Most optional tiles one head may take (frozen ``geo:2`` plan: twice the average budget, at least 3)."""
    return min(m0, max(3, 2 * budget))


def row_block(slot, start, *, flags=0, budget=0, heads=0, c0=0, nc=0):
    """One table row; ``budget`` = optional tiles per head, spent jointly by all heads of the request."""
    m0 = optional_tiles(start)
    return [slot, start, start + BLOCK, flags, m0, budget * heads, head_cap(budget, m0), c0, nc, 0, 0, 0]


def share_blocks(n, blocks=SMS, first=0):
    """Attention blocks ``(c0, nc)`` of request ``i`` of ``n`` (equal shares)."""
    return [(first + blocks * i // n, blocks * (i + 1) // n - blocks * i // n) for i in range(n)]


def dense_segments(lanes, nkv, groups, blocks=SMS, stride=STRIDE):
    """Work table of an all-tiles attention pass: ``(segs [blocks, stride, 9], span [groups, 3])``.

    ``lanes`` = lists of ``(row block index, cache slot, visible tokens)``. Every lane gets the same share of the blocks and
    deals the tiles of its query groups to them in equal contiguous shares. A row ``(live, slot, visible, clean, visible)``
    is a pair of row blocks of one request that is served by one load of its keys and values (wide segments)."""
    segs, span = np.zeros((blocks, stride, SEG_WORDS), np.int32), np.zeros((groups, SPAN_WORDS), np.int32)
    used, slot = np.zeros(blocks, np.int64), 0
    for i, rows in enumerate(lanes):
        b0, b1 = blocks * i // len(lanes), blocks * (i + 1) // len(lanes)
        total = nkv * sum(tiles_of(r[2]) for r in rows)
        n = min(b1 - b0, total)                   # pieces of a query group sit in consecutive blocks
        at, j = 0, 0
        for rb, kv_slot, length, *clean in rows:
            t = tiles_of(length)
            for h in range(nkv):
                pieces = []
                begin = 0
                while begin < t:
                    while total * (j + 1) // n <= at + begin:
                        j += 1
                    end = min(t, total * (j + 1) // n - at)
                    pieces.append((b0 + j, begin, end))
                    begin = end
                m = len(pieces) if len(pieces) > 1 else 0
                groups_of = [rb * nkv + h] + [x * nkv + h for x in clean[:1]]
                for k, g in enumerate(groups_of):
                    span[g] = (slot + k * m, m, m)
                for k, (block, begin, end) in enumerate(pieces):
                    first = slot + k if m else -1
                    more = (first + m if m else -1, clean[1], groups_of[1]) if clean else (-1, 0, -1)
                    segs[block, used[block]] = (groups_of[0], kv_slot * nkv + h, begin, end, first, length, *more)
                    used[block] += 1
                slot += m * len(groups_of)
                at += t
    for block in np.flatnonzero(used < stride):
        segs[block, used[block], 0] = -1
    return segs, span


def rotary_table(positions, pairs, theta):
    """BF16 ``[positions, 2, pairs]`` cos and sin of the rotary embedding (FP32 angles, as both model codes compute)."""
    import torch
    inv = 1.0 / (theta ** (torch.arange(0, 2 * pairs, 2, dtype=torch.int64).float() / (2 * pairs)))
    f = torch.arange(positions, dtype=torch.float32)[:, None] * inv[None]
    return torch.stack((f.cos(), f.sin()), 1).to(torch.bfloat16)


# ------------------------------------------------------------------------------------------------ weights
class Layer:
    """Views of one layer's weights; ``moe`` layers use ``w1, w2, sw13, sw2, gate3, bias``, dense layers ``w13, w2``."""
    __slots__ = ("n1", "qkv", "nq", "nk", "o", "n2", "w13", "w2", "w1", "sw13", "sw2", "gate3", "bias", "moe")


class Weights:
    def __init__(self, model, embed, layers, norm, head):
        self.model, self.embed, self.layers, self.norm, self.head = model, embed, layers, norm, head


def split_gate(w):
    """FP32 ``w`` as three BF16 terms whose exact sum is ``w`` up to 24 significant bits: the router then runs on tensor
    cores without losing the FP32 router weights."""
    import torch
    a = w.to(torch.bfloat16)
    b = (w - a.float()).to(torch.bfloat16)
    c = (w - a.float() - b.float()).to(torch.bfloat16)
    return torch.stack((a, b, c)).contiguous()


def sdar_weights(model):
    """Native layout of the loaded Hugging Face model. The model's own parameters become views of the joined tensors, so
    its eager prefill keeps working and no weight is stored twice."""
    import torch
    out = []
    for m in model.model.layers:
        a, f, y = m.self_attn, m.mlp, Layer()
        y.moe = False
        y.qkv = torch.cat((a.q_proj.weight.data, a.k_proj.weight.data, a.v_proj.weight.data)).contiguous()
        y.w13 = torch.cat((f.gate_proj.weight.data, f.up_proj.weight.data)).contiguous()
        n = a.q_proj.weight.shape[0]
        nk = a.k_proj.weight.shape[0]
        a.q_proj.weight.data, a.k_proj.weight.data, a.v_proj.weight.data = y.qkv[:n], y.qkv[n:n + nk], y.qkv[n + nk:]
        n = f.gate_proj.weight.shape[0]
        f.gate_proj.weight.data, f.up_proj.weight.data = y.w13[:n], y.w13[n:]
        y.o, y.w2 = a.o_proj.weight.data, f.down_proj.weight.data
        y.n1, y.n2 = m.input_layernorm.weight.data, m.post_attention_layernorm.weight.data
        y.nq, y.nk = a.q_norm.weight.data, a.k_norm.weight.data
        out.append(y)
    return Weights("sdar", model.model.embed_tokens.weight.data, out, model.model.norm.weight.data, model.lm_head.weight.data)


def llada_weights(eng):
    """Native layout of ``gate1_10_batched_e2e.Engine`` (its tensors are used in place)."""
    out = []
    for l, p in enumerate(eng.L):
        y = Layer()
        y.moe = l > 0
        y.n1, y.n2 = p["input_layernorm.weight"], p["post_attention_layernorm.weight"]
        y.qkv, y.o = p["attention.query_key_value.weight"], p["attention.dense.weight"]
        y.nq, y.nk = p["attention.query_layernorm.weight"], p["attention.key_layernorm.weight"]
        if y.moe:
            y.w1, y.w2, y.sw13, y.sw2 = eng.w1[l], eng.w2[l], p["sw13"], p["sw2"]
            y.gate3, y.bias = split_gate(p["gate"]), p["bias"]
        else:
            y.w13, y.w2 = p["w13"], p["w2"]
        out.append(y)
    return Weights("llada", eng.embed, out, eng.norm, eng.lm)


# ------------------------------------------------------------------------------------------------ passes
class Stack:
    """Native passes over ``slots`` cached requests of up to ``cap`` tokens (``K[l], V[l]: [slots * NKV, cap, 128]``).

    ``steps`` / ``commits``: most live / clean row blocks of one pass. ``sparse``: buffers of the tile selection (``keep`` =
    largest kept fraction that will be asked for, 1 = any). ``masks``: buffers of token-masked attention, which only the
    evaluation of other methods needs; ``record``: keep every layer's queries after the pass."""

    def __init__(self, weights, slots, cap, K=None, V=None, *, steps=None, commits=None, sparse=True, masks=False, record=False, keep=1.0,
                 layers=None, stride=STRIDE):
        import torch
        from experiments import gate5_stage1a_kernels as kernels
        self.call, self.w, self.slots, self.cap, self.seg_stride = kernels.call, weights, slots, cap, stride
        s = SHAPE[weights.model]
        self.NH, self.NKV, self.H, self.L = s["NH"], s["NKV"], s["H"], layers or s["L"]
        self.PAIRS, self.VOCAB = s["PAIRS"], s["VOCAB"]
        self.steps = slots if steps is None else steps
        self.nb = nb = self.steps + (slots if commits is None else commits)
        R, S, self.groups = nb * BLOCK, self.steps * BLOCK, nb * self.NKV
        bf, f32, i32 = torch.bfloat16, torch.float32, torch.int32

        def new(*shape, dtype=bf):
            return torch.zeros(shape, dtype=dtype, device="cuda")
        self.K = K if K is not None else [new(slots * self.NKV, cap, D) for _ in range(self.L)]
        self.V = V if V is not None else [new(slots * self.NKV, cap, D) for _ in range(self.L)]
        self.cs = rotary_table(cap, self.PAIRS, s["THETA"]).cuda()
        # tables of the pass
        self.ids = torch.zeros(R, dtype=torch.long, device="cuda")
        self.rb = new(nb, ROW_WORDS, dtype=i32)
        table = lambda: (new(SMS, stride, SEG_WORDS, dtype=i32), new(self.groups, SPAN_WORDS, dtype=i32))
        self.table_all, self.table_last, self.table_of = table(), table(), []
        # states
        ffn = max(y.w2.shape[-1] for y in weights.layers[:self.L] if not y.moe)
        self.x, self.h = new(R, self.H), new(R, self.H)
        self.o, self.act = new(R, self.NH * D), new(R, ffn)
        q = new(self.groups, 128, D)
        self.q = [new(self.groups, 128, D) for _ in range(self.L)] if record else [q] * self.L
        self.bank = SMS + self.groups                          # partial results: live and unpaired rows, then paired clean rows
        self.part, self.lse = new(2 * self.bank, 128, D, dtype=f32), new(2 * self.bank, 128, dtype=f32)
        self.work = new(1 + self.groups, dtype=i32)           # error flag, progress of each query group inside an attention launch
        self.slices = new(self.VOCAB // 128, S, 8, dtype=f32) if S else None
        self.top, self.conf = new(S, 3, dtype=i32), new(S, dtype=f32)
        self.fused = False                                    # the current pass has live and clean rows
        self.logits = None                                    # set to a ``[rows, VOCAB]`` buffer to get full logits instead
        self.fixed = None                                     # recorded expert routes per layer (timing only)
        if any(y.moe for y in weights.layers[:self.L]):
            n = (nb + 3) // 4
            self.max_items = min(48 * nb, 256 * n) + n
            self.route = new(nb, 4, BLOCK, 256, dtype=f32)
            self.tid, self.tw = new(R, 8, dtype=i32), new(R, 8, dtype=f32)
            self.pos, self.used = new(nb, 257, BLOCK, dtype=torch.uint8), new(nb, 8, dtype=i32)
            self.items, self.state = new(self.max_items, 8, dtype=i32), new(4, dtype=i32)
            self.moe_act, self.moe_out = new(self.max_items * 4 * BLOCK, 512), new(R, 9, self.H)
        self.k8 = self.chan = self.bits = self.ready = None
        self.tcap = tiles_of(cap)
        if sparse:
            self.k8 = [torch.zeros((slots * self.NKV, cap, D), dtype=torch.float8_e4m3fn, device="cuda") for _ in range(self.L)]
            self.chan = [torch.ones((slots * self.NKV, D), device="cuda") for _ in range(self.L)]
            self.stride = min(self.tcap, max(8, math.ceil(2 * keep * self.tcap) + 2))  # ranks scored per head
            self.lm = new(self.groups * G, self.tcap, BLOCK, dtype=f32)
            self.ready = new(1 + self.groups + nb, dtype=i32)  # error flag and progress inside a selection launch
            self.score, self.tile = new(self.groups * G, self.stride, dtype=f32), new(self.groups * G, self.stride, dtype=i32)
        if masks:
            self.bits = [new(self.groups, self.tcap, 8, dtype=torch.int64) for _ in range(self.L)]
        if sparse or masks:
            self.lists = [new(self.groups, self.tcap, dtype=i32) for _ in range(self.L)]
            self.count = [new(self.groups, 2, dtype=i32) for _ in range(self.L)]
            self.table_of = [table() for _ in range(self.L)]
        self.clear_tables()

    # -------------------------------------------------------------------------------------------- tables
    def clear_tables(self):
        """End marks in all work tables: no attention work until a table is written."""
        for segs, _ in (self.table_all, self.table_last, *self.table_of):
            segs[:, 0, 0] = -1

    def set_rows(self, steps=(), commits=(), *, budget=None, bos=True, fp8=True):
        """Tables of a pass whose live blocks start at ``steps[i]`` (cache slot ``i``) and whose clean blocks start at
        ``commits[i]``: dense if ``budget`` is None, else sparse with ``budget`` (one or one per request) optional tiles
        per head. ``fp8``: clean rows also store the FP8 keys that later tile selections scan."""
        import torch
        n, S = len(steps) + len(commits), len(steps)
        rows = []
        for i, (s, (c0, nc)) in enumerate(zip(steps, share_blocks(max(1, S)))):
            b = budget[i] if isinstance(budget, (list, tuple)) else budget
            if b is None:
                rows.append(row_block(i, s, flags=DENSE, c0=c0, nc=nc))
            else:
                assert head_cap(b, optional_tiles(s)) <= self.stride, "the stack was built with a smaller ``keep``"
                rows.append(row_block(i, s, flags=SELECT | (BOS if bos else 0), budget=b, heads=self.NH, c0=c0, nc=nc))
        rows += [row_block(i, s, flags=COMMIT | (STORE8 if fp8 else 0)) for i, s in enumerate(commits)]
        self.rb[:n].copy_(torch.from_numpy(np.asarray(rows, np.int32)))
        if budget is None:
            view = [(i, r[0], r[2]) for i, r in enumerate(rows)]
            if self.paired(S, len(commits)):
                assert all(s == c + BLOCK for s, c in zip(steps, commits)), "a fused pass commits the block before the live one"
                self.put_table(self.table_all, [[a + (b[0], b[2]) for a, b in zip(view[:S], view[S:])]])
            else:
                self.put_table(self.table_all, [x for x in (view[:S], view[S:]) if x])
            self.put_table(self.table_last, [view[:S]] if S else [])
        return self

    @staticmethod
    def paired(steps, commits):
        """Every request commits one block while it starts the next one: both row blocks share their loads."""
        return steps == commits > 0

    def put_table(self, table, lanes):
        import torch
        segs, span = dense_segments(lanes, self.NKV, self.groups, stride=self.seg_stride)
        table[0].copy_(torch.from_numpy(segs))
        table[1].copy_(torch.from_numpy(span))

    def key_copy(self, l, slot, scale_upto, upto):
        """FP8 copy of the first ``upto`` keys of one request in layer ``l``, with channel scales from the first
        ``scale_upto`` keys (once per request, before its first tile selection)."""
        import torch
        a = slice(slot * self.NKV, (slot + 1) * self.NKV)
        keys = self.K[l][a, :upto]
        self.chan[l][a] = (keys[:, :scale_upto].abs().amax(1).float() / 448.).clamp_min(1e-8)
        for i in range(0, upto, 8192):
            j = min(upto, i + 8192)
            self.k8[l][a, i:j] = (keys[:, i:j].float() / self.chan[l][a, None]).clamp_(-448., 448.).to(torch.float8_e4m3fn)

    # -------------------------------------------------------------------------------------------- components
    def gemm(self, mode, x, w, y, m, n, res=None):
        self.call("g5_gemm", mode, x, w, y, res, m, n, w.shape[-1], x.shape[-1], y.shape[-1] if mode != 3 else 0,
                  res.shape[-1] if res is not None else 0, SMS, 0)

    def norm(self, w, rows):
        self.call("g5_rms", self.x, w, self.h, rows, self.H, self.H, self.H)

    def project(self, l, nb, only=0):
        """Queries, keys and values of all rows in one launch: K, V (and the FP8 keys of clean rows) go straight to the
        cache. ``only`` = 2: keys and values."""
        y = self.w.layers[l]
        self.call("g5_qkv", self.h, y.qkv, y.nq, y.nk, self.cs, self.q[l], self.K[l], self.V[l], self.k8[l] if self.k8 else None,
                  self.chan[l] if self.chan else None, self.rb, nb, self.H, self.cap, self.cap, self.NH, self.NKV, self.PAIRS, only, SMS, 0)

    def attend(self, l, nb, table, mode=0, *, early=False, part=None, lse=None, total=None):
        """``mode`` 0: every tile, 1: tile lists with token 0 folded in, 2: token masks. In a pass with live and clean rows the
        table may hold pairs. ``early``: the table is older than the launch before this one, so tiles may be loaded while that
        launch still runs."""
        pairs = 4 if self.fused and l < self.L - 1 else 0
        self.call("g5_attn", mode + pairs, self.q[l], nb * self.NKV, self.K[l], self.V[l], self.slots * self.NKV, self.cap, *table, self.work,
                  self.seg_stride, SMS, self.lists[l] if mode else None, self.bits[l] if mode == 2 else None, self.tcap, self.o,
                  self.part if part is None else part, self.lse if lse is None else lse, total, self.NKV, SCALE2, int(early))

    def select(self, l, nb, steps=7):
        """Tile selection from this pass's queries in one launch; ``steps``: 1 FP8 log-mass scan + 2 ranking + 4 budget commit
        and list packing."""
        self.call("g5_select", steps, self.q[l], self.K[l], self.slots * self.NKV, self.cap, self.k8[l], self.cap, self.chan[l], self.rb, nb,
                  self.lm, self.ready, self.score, self.tile, self.lists[l], self.count[l], *self.table_of[l], SMS, self.NKV, self.tcap, self.stride,
                  self.seg_stride, SCALE, SCALE2)

    def check(self):
        """Raise if the blocks of an attention or selection launch waited for each other in vain since the stack was built."""
        lost = [n for n, x in (("attention", self.work), ("selection", self.ready)) if x is not None and int(x[0])]
        if lost:
            raise RuntimeError(f"incomplete {' and '.join(lost)} launch: the results of this run are not valid")

    def build_table(self, table, nb, last, l=None):
        """Work table from the row-block flags; layer ``l`` supplies tile lists and token masks."""
        bits, lists, count = (None, None, None) if l is None else (self.bits[l] if self.bits else None, self.lists[l], self.count[l])
        self.call("g5_table", self.rb, bits, lists, count, *table, nb, self.NKV, self.tcap, self.seg_stride, int(last), self.bank)

    def mlp(self, l, nb):
        """``x += MLP(h)``; a MoE layer also leaves the next sublayer's normalized input in ``h`` (returns True)."""
        y, R, x, h = self.w.layers[l], nb * BLOCK, self.x, self.h
        if not y.moe:
            n = y.w2.shape[-1]
            act = self.act.view(-1)[:R * n].view(R, n)
            self.gemm(2, h, y.w13, act, R, n)
            self.gemm(1, act, y.w2, x, R, self.H, res=x)
            return False
        nxt = self.w.layers[l + 1].n1 if l + 1 < self.L else self.w.norm
        self.call("g5_route", h, y.gate3, self.route, nb)
        self.call("g5_assign", self.route, y.bias, self.tid, self.tw, self.pos, self.used, self.items, self.state,
                  self.fixed[l] if self.fixed else None, nb)
        self.call("g5_experts", 0, h, R, y.w1, y.sw13, self.items, self.state, self.moe_act, self.pos, self.tw, SMS)
        self.call("g5_experts", 1, self.moe_act, self.moe_act.shape[0], y.w2, y.sw2, self.items, self.state, self.moe_out, self.pos,
                  self.tw, SMS)
        self.call("g5_reduce", self.moe_out, nxt, x, h, R)
        return True

    def head(self, rows):
        if self.logits is not None:
            self.gemm(0, self.h, self.w.head, self.logits, rows, self.VOCAB)
            return
        self.call("g5_gemm", 3, self.h, self.w.head, self.slices, None, rows, self.VOCAB, self.H, self.H, 0, 0, SMS, 0)
        self.call("g5_head", self.slices, self.VOCAB // 128, rows, self.top, self.conf)

    # -------------------------------------------------------------------------------------------- passes
    def run(self, steps, commits=0, *, mode=0, select=False, mixed=False, attention=None, early=True):
        """Launch one pass on the current stream (inside ``torch.cuda.graph`` for decoding). Results of the live rows:
        ``top [rows, 3]`` = best three tokens, ``conf [rows]`` = probability of the best.

        ``mixed``: requests are at different stages, so every layer's work table is rebuilt from the row-block flags.
        ``attention(l, nb)``: replaces the attention of the pass (evaluation of other methods).
        ``early``: no row reads keys of more than one block that this pass writes (false only for a prefill)."""
        import torch
        nb, self.fused = steps + commits, steps > 0 and commits > 0
        torch.index_select(self.w.embed, 0, self.ids[:nb * BLOCK], out=self.x[:nb * BLOCK])
        if mixed and not mode:
            self.build_table(self.table_all, nb, False)
            self.build_table(self.table_last, nb, True)
        normed = False
        for l in range(self.L):
            y, last = self.w.layers[l], l == self.L - 1
            if mixed and mode and not select and attention is None:
                self.build_table(self.table_of[l], nb, last, l)
            if not normed:
                self.norm(y.n1, nb * BLOCK)
            if last and not steps:                            # nothing reads the clean rows any more
                self.project(l, nb, only=2)
                return
            self.project(l, nb)
            if attention is not None:
                attention(l, nb)
            else:
                if select:
                    self.select(l, nb)
                    if mixed and mode:
                        self.build_table(self.table_of[l], nb, last, l)
                self.attend(l, nb, self.table_of[l] if mode else self.table_last if last else self.table_all, mode, early=early and not select)
            if last:
                nb = steps
            self.gemm(1, self.o, y.o, self.x, nb * BLOCK, self.H, res=self.x)
            self.norm(y.n2, nb * BLOCK)
            normed = self.mlp(l, nb)
        if not normed:
            self.norm(self.w.norm, nb * BLOCK)
        self.head(nb * BLOCK)

    def prefill(self, slot, tokens):
        """Write K and V of ``tokens`` (whole blocks) into ``slot`` by Commit passes over up to ``nb`` blocks at a time."""
        import torch
        n = len(tokens) // BLOCK
        assert n * BLOCK == len(tokens) <= self.cap and self.k8 is None, "use a stack without FP8 keys"
        ids = torch.as_tensor(tokens, dtype=torch.long).cuda()
        for b in range(0, n, self.nb):
            m = min(self.nb, n - b)
            rows = [row_block(slot, 32 * (b + i), flags=COMMIT) for i in range(m)]
            self.rb[:m].copy_(torch.from_numpy(np.asarray(rows, np.int32)))
            self.put_table(self.table_all, [[(i, slot, r[2]) for i, r in enumerate(rows)]])
            self.ids[:m * BLOCK].copy_(ids[b * BLOCK:(b + m) * BLOCK])
            self.run(0, m, early=False)

    def capture(self, *a, warm=True, **kw):
        """CUDA graph of ``run(*a, **kw)``."""
        import torch
        if warm:
            self.run(*a, **kw)
            torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.run(*a, **kw)
        return g
