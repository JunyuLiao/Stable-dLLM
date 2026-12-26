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
STORE8, SELECT, BOS, DENSE, MASK, COMMIT, PART, LIST, ANCHOR = (1 << i for i in range(9))            # RowBlock.flags (g5.cuh)
ROW_WORDS, SEG_WORDS, SPAN_WORDS, STRIDE, SMS = 12, 8, 3, 16, 132
PART_ROWS = 72                                    # memory of a partial attention result, in rows of FP32: 64 shares of 576 bytes, see attn.cu
SCALE = D ** -0.5
SCALE2 = float(np.float32(SCALE * 1.4426950408889634))


# ------------------------------------------------------------------------------------------------ host work tables
def tiles_of(length):
    return -(-length // TILE)


def optional_tiles(start):
    """Tiles ``[0, m0)`` may be skipped: all those that are complete when the block at ``start`` begins. Exactly one tile, the one with
    the block itself, is always kept (the rule of all audited runners: ``range(block_start // 64, tiles)``)."""
    return start // TILE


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


def deal(counts, blocks):
    """Shares ``[(block, begin, end), ...]`` of every query group in the work of ``blocks`` attention blocks; ``counts``: entries per
    group. One group per block if the largest share stays close to the even one, else equal contiguous shares (see ``table.cuh``)."""
    total, at, out = sum(counts), 0, []
    nc = min(blocks, total)
    if not total:
        return [[] for _ in counts]
    even = (-(-total // nc) + 1) & ~1                    # tiles go in pairs
    sizes = (m for m in range(even, even + 64, 2) if 16 * m * nc <= 17 * total + 64 * nc and sum(-(-n // m) for n in counts) <= nc)
    if size := next(sizes, 0):
        for n in counts:
            k, pairs = -(-n // size), (n + 1) // 2
            out.append([(at + i, 2 * (pairs * i // k), min(n, 2 * (pairs * (i + 1) // k))) for i in range(k)])
            at += k
        return out
    for n in counts:
        first, last = ((at + 1) * nc - 1) // total, ((at + n) * nc - 1) // total
        out.append([(j, max(0, total * j // nc - at), min(n, total * (j + 1) // nc - at)) for j in range(first, last + 1)] if n else [])
        at += n
    return out


def place(slot, k, pieces):
    """``Seg.part`` of piece ``k`` of a query group whose partial results start at ``slot`` (-1: the group is in one piece)."""
    assert slot + k < 4096 and pieces < 256
    return slot + k | k << 12 | pieces << 20 if pieces else -1


def dense_segments(lanes, nkv, groups, blocks=SMS, stride=STRIDE):
    """Work table of an all-tiles attention pass: ``(segs [blocks, stride, 8], span [groups, 3])``.

    ``lanes`` = lists of ``(row block index, cache slot, visible tokens)`` with equal shares of the blocks. Two lanes over the same
    requests go through the same keys in neighbouring blocks, so the L2 cache serves one of them."""
    segs, span = np.zeros((blocks, stride, SEG_WORDS), np.int32), np.zeros((groups, SPAN_WORDS), np.int32)
    used, slot, n = np.zeros(blocks, np.int64), 0, len(lanes)
    for i, rows in enumerate(lanes):
        work = [(rb * nkv + h, kv_slot * nkv + h, length) for rb, kv_slot, length in rows for h in range(nkv)]
        for (qg, kv, length), pieces in zip(work, deal([tiles_of(x[2]) for x in work], blocks // n)):
            m = len(pieces) if len(pieces) > 1 else 0
            span[qg] = (slot, m, m)
            for k, (j, begin, end) in enumerate(pieces):
                block = i + n * j
                segs[block, used[block]] = (qg, kv, begin, end, place(slot, k, m), length, -1, 0)
                used[block] += 1
            slot += m
    for block in np.flatnonzero(used < stride):
        segs[block, used[block], 0] = -1
    return segs, span


MOE_ROWS = 32                                      # most row blocks of a pass with MoE layers


def item_rows(nb):
    """Rows per work item of an expert in a pass of ``nb`` row blocks."""
    return 32 if nb == 1 else 64


def most_items(nb):
    """Bound on the work items: one per active expert (48 per row block) and per ``item_rows`` further rows of the eight experts
    of each token, and the shared expert."""
    return min(48 * nb, 256) + 9 * BLOCK * nb // item_rows(nb)


def rank_slots(cap):
    """Priorities stored per head for ``cap`` ranks (``g5_select`` reads four at a time)."""
    return -(-max(8, cap) // 4) * 4


def select_words(nb, nkv):
    """Length of the ``work`` table of ``g5_select``: error flag, progress counters, row maxima and priority histograms."""
    return -(-(1 + nb * (nkv + 1)) // 4) * 4 + nb * (nkv * 128 + 2048)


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


def sdar_weights(model, copy=False):
    """Native layout of the loaded Hugging Face model, with the weights of each RMS norm multiplied into the product after it.
    To store no weight twice, the model's own parameters become views of these tensors and its norm weights become ones: it still
    computes the same function. ``copy``: leave the model as it is (comparisons with the original code; 10 GB more)."""
    import torch
    out = []
    for m in model.model.layers:
        a, f, y = m.self_attn, m.mlp, Layer()
        y.moe = False
        y.qkv = torch.cat((a.q_proj.weight.data, a.k_proj.weight.data, a.v_proj.weight.data)).mul_(m.input_layernorm.weight.data)
        y.w13 = torch.cat((f.gate_proj.weight.data, f.up_proj.weight.data)).mul_(m.post_attention_layernorm.weight.data)
        if not copy:
            n, nk = a.q_proj.weight.shape[0], a.k_proj.weight.shape[0]
            a.q_proj.weight.data, a.k_proj.weight.data, a.v_proj.weight.data = y.qkv[:n], y.qkv[n:n + nk], y.qkv[n + nk:]
            n = f.gate_proj.weight.shape[0]
            f.gate_proj.weight.data, f.up_proj.weight.data = y.w13[:n], y.w13[n:]
            m.input_layernorm.weight.data, m.post_attention_layernorm.weight.data = (torch.ones_like(y.w13[0]) for _ in range(2))
        y.o, y.w2 = a.o_proj.weight.data, f.down_proj.weight.data
        y.nq, y.nk = a.q_norm.weight.data, a.k_norm.weight.data
        out.append(y)
    norm, head, embed = model.model.norm.weight.data, model.lm_head.weight.data, model.model.embed_tokens.weight.data
    assert head.data_ptr() != embed.data_ptr()
    if copy:
        head = head * norm
    else:
        head.mul_(norm)
        model.model.norm.weight.data = torch.ones_like(norm)
    return Weights("sdar", embed, out, None, head)


def llada_weights(eng):
    """Native layout of ``gate1_10_batched_e2e.Engine``. Its tensors are used in place, except where a norm's weights are multiplied
    into the product after it: up to the q / k / v product of the first MoE layer. From there on the MoE kernels leave normalized rows."""
    out = []
    for l, p in enumerate(eng.L):
        y = Layer()
        y.moe = l > 0
        y.n1, y.n2 = p["input_layernorm.weight"], p["post_attention_layernorm.weight"]
        y.qkv, y.o = p["attention.query_key_value.weight"], p["attention.dense.weight"]
        if l < 2:
            y.qkv = y.qkv * y.n1
        y.nq, y.nk = p["attention.query_layernorm.weight"], p["attention.key_layernorm.weight"]
        if y.moe:
            y.w1, y.w2, y.sw13, y.sw2 = eng.w1[l], eng.w2[l], p["sw13"], p["sw2"]
            y.gate3, y.bias = split_gate(p["gate"]), p["bias"]
        else:
            y.w13, y.w2 = p["w13"] * y.n2, p["w2"]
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
        self.x, self.sq = new(R, self.H), new(R, self.H // 64, dtype=f32)     # rows; their sums of squares over 64 channels
        self.o, self.act = new(R, self.NH * D), new(R, ffn)
        q = new(self.groups, 128, D)
        self.q = [new(self.groups, 128, D) for _ in range(self.L)] if record else [q] * self.L
        self.part = new(SMS + self.groups, PART_ROWS, D, dtype=f32)   # partial attention results
        self.work = new(1 + self.groups, dtype=i32)           # error flag, progress of each query group inside an attention launch
        self.slices = new(self.VOCAB // 128, S, 8, dtype=f32) if S else None
        self.top, self.conf = new(S, 3, dtype=i32), new(S, dtype=f32)
        self.live = True                                      # the current pass has live rows
        self.logits = None                                    # set to a ``[rows, VOCAB]`` buffer to get full logits instead
        self.fixed = None                                     # recorded expert routes per layer (timing only)
        self.state = None                                     # counters of the MoE launches
        if any(y.moe for y in weights.layers[:self.L]):
            assert nb <= MOE_ROWS, "too many row blocks for the MoE launches"
            n, m = (max(f(i) for i in range(1, nb + 1)) for f in (most_items, lambda i: most_items(i) * item_rows(i)))
            self.h = new(R, self.H)                            # normalized rows
            self.gate, self.best, self.use = new(R, 256, dtype=f32), new(R // 4, 256, dtype=f32), new(256, 16 * ((nb + 1) // 2), dtype=torch.uint8)
            self.tid, self.tw = new(R, 8, dtype=i32), new(R, 8, dtype=f32)
            self.done, self.state = new(n, dtype=i32), new(5, dtype=i32)
            self.moe_act, self.moe_out = new(m, 512), new(R, 9, self.H)
        self.k8 = self.chan = self.bits = self.ready = None
        self.tcap = tiles_of(cap)
        if sparse:
            self.k8 = [torch.zeros((slots * self.NKV, cap, D), dtype=torch.float8_e4m3fn, device="cuda") for _ in range(self.L)]
            self.chan = [torch.ones((slots * self.NKV, D), device="cuda") for _ in range(self.L)]
            self.stride = rank_slots(min(self.tcap, math.ceil(2 * keep * self.tcap) + 2))  # ranks scored per head
            self.lm = new(self.groups * G, self.tcap, BLOCK, dtype=f32)
            self.ready = new(select_words(nb, self.NKV), dtype=i32)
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
            self.put_table(self.table_all, [x for x in (view[:S], view[S:]) if x])
            self.put_table(self.table_last, [view[:S]] if S else [])
        return self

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
    def gemm(self, mode, x, w, y, m, n, sum=None, res=None, sq=None):
        self.call("g5_gemm", mode, x, sum, w, y, res, sq, m, n, w.shape[-1], x.shape[-1], y.shape[-1] if mode != 3 else 0,
                  res.shape[-1] if res is not None else 0, SMS, 0)

    def normed(self, l):
        """Input of the sublayer that starts layer ``l`` (or of the LM head, ``l`` = L), and its sums of squares: a MoE layer leaves
        normalized rows; otherwise the product normalizes the rows itself and holds the norm's weights."""
        return (self.h, None) if l and self.w.layers[l - 1].moe else (self.x, self.sq)

    def project(self, l, nb, only=0):
        """Norm, queries, keys and values of all rows in one launch: K, V (and the FP8 keys of clean rows) go straight to the
        cache. ``only`` = 2: keys and values."""
        y = self.w.layers[l]
        self.call("g5_qkv", *self.normed(l), y.qkv, y.nq, y.nk, self.cs, self.q[l], self.K[l], self.V[l], self.k8[l] if self.k8 else None,
                  self.chan[l] if self.chan else None, self.rb, nb, self.H, self.cap, self.cap, self.NH, self.NKV, self.PAIRS, only, SMS, 0)

    def output(self, l, nb):
        """``x += attention output``, and the sums of squares of the result."""
        self.gemm(1, self.o, self.w.layers[l].o, self.x, nb * BLOCK, self.H, res=self.x, sq=self.sq)

    def attend(self, l, nb, table, mode=0, *, early=False, part=None, total=None):
        """``mode`` 0: every tile, 1: tile lists with token 0 folded in, 2: token masks. ``early``: the table is older than the two
        launches before this one, so tiles may be loaded while these still run."""
        part = self.part if part is None else part
        self.call("g5_attn", mode, self.q[l], nb * self.NKV, self.K[l], self.V[l], self.slots * self.NKV, self.cap, *table, self.work,
                  self.seg_stride, SMS, self.lists[l] if mode else None, self.bits[l] if mode == 2 else None, self.tcap, self.o,
                  part, part.shape[0], total, self.NKV, SCALE2, int(early))

    def select(self, l, nb, scan_only=False):
        """Tile selection from this pass's queries in one launch: FP8 log-mass scan, ranking, budget commit and list packing.
        ``scan_only``: the scan alone, for timing; no later launch uses its result."""
        self.call("g5_select", scan_only, self.q[l], self.K[l], self.slots * self.NKV, self.cap, self.k8[l], self.cap, self.chan[l], self.rb, nb,
                  self.lm, self.ready, self.score, self.tile, self.lists[l], self.count[l], *self.table_of[l], SMS, self.NKV, self.tcap, self.stride,
                  self.seg_stride, SCALE, SCALE2)

    def check(self):
        """Raise if the blocks of a launch waited for each other in vain since the stack was built."""
        lost = [n for n, x, i in (("attention", self.work, 0), ("selection", self.ready, 0), ("expert", self.state, 4)) if x is not None and int(x[i])]
        if lost:
            raise RuntimeError(f"incomplete {' and '.join(lost)} launch: the results of this run are not valid")

    def build_tables(self, tables, nb, last, layers=None):
        """Work tables from the row-block flags, in one launch. ``last``: clean rows read nothing in the tables from this one on.
        ``layers``: those that supply the tile lists and token masks of the tables."""
        bits, lists, count = (None, None, None) if layers is None else ([self.bits[l] for l in layers] if self.bits else None,
                                                                        [self.lists[l] for l in layers], [self.count[l] for l in layers])
        self.call("g5_table", self.rb, bits, lists, count, [t[0] for t in tables], [t[1] for t in tables], len(tables), nb, self.NKV, self.tcap,
                  self.seg_stride, last)

    def build_table(self, l, nb):
        """The table of layer ``l`` alone, from token masks that this pass has made."""
        self.build_tables([self.table_of[l]], nb, int(l < self.L - 1), [l])

    def mlp(self, l, nb):
        """The feed-forward sublayer with its norm: ``x += MLP(norm(x))``. A MoE layer also leaves the next sublayer's normalized
        input in ``h``; a dense one the sums of squares of ``x``."""
        y, R, x = self.w.layers[l], nb * BLOCK, self.x
        if not y.moe:
            n = y.w2.shape[-1]
            act = self.act.view(-1)[:R * n].view(R, n)
            self.gemm(2, x, y.w13, act, R, n, sum=self.sq)
            self.gemm(1, act, y.w2, x, R, self.H, res=x, sq=self.sq)
            return
        h, nxt = self.h, self.w.layers[l + 1].n1 if l + 1 < self.L else self.w.norm
        cap = item_rows(nb)
        self.call("g5_route", x, y.n2, self.sq, h, y.gate3, y.bias, self.gate, self.best, nb)
        self.call("g5_experts", h, x, nxt, y.w1, y.sw13, y.w2, y.sw2, self.gate, self.best, y.bias, self.fixed[l] if self.fixed else None, self.use,
                  self.state, self.done, self.moe_act, self.moe_out, self.tid, self.tw, nb, cap, self.moe_act.shape[0] // cap, SMS)

    def head(self, rows):
        x, sum = self.normed(self.L)
        if self.logits is not None:
            self.gemm(0, x, self.w.head, self.logits, rows, self.VOCAB, sum=sum)
            return
        self.gemm(3, x, self.w.head, self.slices, rows, self.VOCAB, sum=sum)
        self.call("g5_head", self.slices, self.VOCAB // 128, rows, self.top, self.conf)

    # -------------------------------------------------------------------------------------------- passes
    def run(self, steps, commits=0, *, mode=0, select=False, mixed=False, attention=None, early=True):
        """Launch one pass on the current stream (inside ``torch.cuda.graph`` for decoding). Results of the live rows:
        ``top [rows, 3]`` = best three tokens, ``conf [rows]`` = probability of the best.

        ``mixed``: requests are at different stages, so the work tables of all layers are rebuilt from the row-block flags.
        ``attention(l, nb)``: replaces the attention of the pass (evaluation of other methods).
        ``early``: no row reads keys of more than one block that this pass writes (false only for a prefill)."""
        import torch
        nb, self.live = steps + commits, steps > 0
        if mixed and attention is None:                       # (rows that select in this pass get theirs from the selection)
            if mode:
                self.build_tables(self.table_of, nb, self.L - 1, range(self.L))
            else:
                self.build_tables([self.table_all, self.table_last], nb, 1)
        self.call("g5_embed", self.ids, self.w.embed, self.x, self.sq, nb * BLOCK, self.H)
        for l in range(self.L):
            last = l == self.L - 1
            table = self.table_of[l] if mode else self.table_last if last else self.table_all
            if last and not steps:                            # nothing reads the clean rows any more
                self.project(l, nb, only=2)
                return
            self.project(l, nb)
            if attention is not None:
                attention(l, nb)
            else:
                if select:
                    self.select(l, nb)
                self.attend(l, nb, table, mode, early=early and not select)
            if last:
                nb = steps
            self.output(l, nb)
            self.mlp(l, nb)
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
