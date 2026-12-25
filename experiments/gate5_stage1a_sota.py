"""Gate 5 Stage 1A (D-106): the six published sparse-attention baselines as arms of the compiled engine.

Each arm reads exactly the tokens its frozen callback in ``gate1_15_sota`` reads (that file stays the reference and is not
changed); only the implementation differs. A method's scan over the keys is one native Hopper kernel (``g5_scan``: exact
BF16 scores, each key read once), its decision a few batched operations, and the reduced read set goes through the same
native attention kernel as every other arm. So the baselines run on the same backbone, sampler and engine as dense decoding
and Stable-dLLM, and the timing harness charges them a selection cost that is as well optimized as ours.

    MAGE        first call of a block dense; per KV head the 1024 (512) prefix tokens with the largest softmax mass
    SparseD     first call dense; per head the largest 30% (50%) of the 128 (32) token blocks, generated part on its own
    Step-dLLM   every fourth call dense; 16 x 16 token blocks by largest score with a joint budget over all heads
    FlashBlock  the prefix part of attention is reused while fewer than 2 tokens of the block change
    BLASST      every call: skip a tile whose largest scores are far below the running maximum
    RISA        hot / cold token pages from accumulated attention mass, re-planned at the first call of every block
"""
from __future__ import annotations

import math
import struct

import numpy as np

from experiments.gate5_stage1a_backbone import ANCHOR, DENSE, G, MASK, PART, SCALE2, SEG_WORDS, SMS, SPAN_WORDS, TILE, share_blocks, tiles_of
from experiments.gate5_stage1a_common import BLOCK
from experiments.gate5_stage1a_engine import Dense

LN2 = math.log(2.)


class Masked(Dense):
    """Methods that reduce the read set to token masks: ``bits[layer] [query group, tile, (head, 16 rows)]``."""
    mode, own_graphs = 2, True
    prefix = 1                                             # the scan covers the keys before the live block (0: all visible keys)

    def bind(self, engine):
        import torch
        if self.e is not engine:
            self.e, self.st = engine, engine.stack
            self.S, self.groups = engine.slots, engine.slots * self.st.NKV
            self.splits = max(1, 128 // self.groups)
            self.scan_out = torch.zeros(self.scan_shape(), device="cuda")
        self.setup()

    def setup(self):
        """Buffers and initial values, each time the arm is selected."""

    def graphs(self):
        return [(2, a, True) for a in (False, True)]       # with and without a selection

    def variant(self, rows, mixed):
        return 2, any(x and x[0] & ANCHOR for x in rows), True

    def work(self, r, flags, budget):
        t = tiles_of(r.start + BLOCK)
        return t if flags & DENSE else max(1, round(self.density * t))

    # ---- pieces used inside the graph
    def scan(self, l, mode, out, *, lse=None, prefix=None, flag=ANCHOR):
        st = self.st
        st.call("g5_scan", mode, st.q[l], self.groups, st.K[l], st.slots * st.NKV, st.cap, st.rb, lse, out, st.NKV, self.splits, st.tcap,
                flag, self.prefix if prefix is None else prefix, SCALE2)
        return out

    def row_word(self, word, per):
        """Row-table column ``word`` of the live rows, repeated for ``per`` KV or query heads."""
        return self.st.rb[:self.S, word].repeat_interleave(per)

    def commit_bits(self, l, words):
        """Store ``words [group, tile, 8]`` (or broadcastable) plus the live block for the rows that select in this pass."""
        import torch
        st, start = self.st, self.row_word(1, self.st.NKV).long()
        live = torch.where(start % TILE == 0, (1 << 32) - 1, -(1 << 32))               # the block's half of its tile, as signed words
        words = words.expand(-1, -1, 8).contiguous()
        words[torch.arange(self.groups, device="cuda"), start // TILE] |= live[:, None]
        on = (self.row_word(3, st.NKV) & ANCHOR) != 0
        st.bits[l][:self.groups] = torch.where(on[:, None, None], words, st.bits[l][:self.groups])

    def attention(self, mode, select, mixed):
        st = self.st

        def layer(l, nb):
            if select:
                self.select(l)
            st.build_table(st.table_of[l], nb, l == st.L - 1, l)
            st.attend(l, nb, st.table_of[l], 2)
        return layer


WORDS = {}                                             # device constants: made in the eager warm-up launch, used inside graphs


def block_words(keep):
    """Token masks from ``keep [..., tiles, n]``: ``n`` equal token blocks per tile -> 64-bit words ``[..., tiles]``."""
    import torch
    n = keep.shape[-1]
    if (n, keep.device) not in WORDS:
        ones = (1 << (TILE // n)) - 1
        word = [ones << (TILE // n * i) for i in range(n)]
        WORDS[n, keep.device] = torch.tensor([w - (1 << 64) if w >> 63 else w for w in word], dtype=torch.long, device=keep.device)
    return (keep.long() * WORDS[n, keep.device]).sum(-1)


def top_mask(score, k):
    """Boolean mask of the ``k`` (tensor, one per row) largest entries of every row; ties go to the lower index."""
    import torch
    order = torch.argsort(score, dim=-1, descending=True, stable=True)
    ranks = torch.arange(score.shape[-1], device=score.device).expand_as(order)
    return torch.zeros_like(score, dtype=torch.bool).scatter_(-1, order, ranks < k[..., None])


class Mage(Masked):
    name = "mage"

    def __init__(self, k_tokens=1024, dense_layers=(0, 1)):
        self.k, self.dense_layers, self.density = k_tokens, dense_layers, .3

    def scan_shape(self):
        return self.groups * G, 2 * self.st.tcap, BLOCK

    def setup(self):
        import torch
        if not hasattr(self, "imp"):
            self.imp = torch.zeros(self.groups, TILE * self.st.tcap, device="cuda")
        for l in self.dense_layers:
            self.st.bits[l].fill_(-1)

    def row(self, i, r):
        return (DENSE | ANCHOR if r.call == 1 else MASK), 0, ()

    def select(self, l):
        """Eq. 5: softmax over the prefix only, mass summed over the 128 rows of a KV head, the ``k`` largest tokens."""
        import torch
        if l in self.dense_layers:
            return
        mass = self.scan(l, 1, self.scan_out)
        lse = torch.logsumexp(mass * LN2, 1).div_(LN2).view(self.groups, 128)
        imp = self.scan(l, 3, self.imp, lse=lse.contiguous())
        idx = torch.topk(imp, min(self.k, imp.shape[1]), dim=-1, sorted=False).indices
        ok = idx < self.row_word(1, self.st.NKV)[:, None]
        bit = torch.where(ok, torch.bitwise_left_shift(torch.ones_like(idx), idx % TILE), 0)
        words = torch.zeros((self.groups, self.st.tcap), dtype=torch.long, device="cuda").scatter_add_(1, idx // TILE, bit)
        self.commit_bits(l, words[..., None])


class SparseD(Masked):
    name, prefix = "sparse_d", 0

    def __init__(self, rho=.3, block=128):
        self.rho, self.block, self.density = rho, block, rho + .05

    def scan_shape(self):
        return self.groups * G, 2 * self.st.tcap, BLOCK

    def row(self, i, r):
        if r.call > 1:
            return MASK, 0, ()
        b, length = self.block, r.start + BLOCK
        gen = -(-len(r.req.prompt) // b)                   # first key block at or after the prompt end
        quota = lambda n: min(n, max(1, int(n * self.rho) + 1)) if n else 0
        return DENSE | ANCHOR, 0, (quota(-(-length // b)), quota(max(0, -(-(length - gen * b) // b))), gen)

    def select(self, l):
        """Block-averaged softmax probabilities: the best blocks of the whole context, except that blocks after the prompt
        are ranked among themselves with their own softmax."""
        import torch
        st, H, per = self.st, self.groups * G, self.block // 32
        mass = self.scan(l, 1, self.scan_out) * LN2                                   # [head, 32-key blocks, rows]
        blocks = mass.shape[1] // per
        k1, k2, gen = (self.row_word(w, st.NH) for w in (9, 10, 11))
        late = torch.arange(blocks, device="cuda") >= gen[:, None]                    # [head, block]

        def pick(m, k, allowed):
            p = torch.exp(m - torch.logsumexp(m, 1, keepdim=True)).nan_to_num_(0.).sum(-1)
            return top_mask(p.view(H, blocks, per).sum(-1).masked_fill(~allowed, -1.), k) & allowed
        first = pick(mass, k1, torch.ones_like(late)) & ~late
        second = pick(mass.masked_fill(~late.repeat_interleave(per, 1)[..., None], -math.inf), k2, late)
        keep = (first | second).repeat_interleave(per, 1).view(H, st.tcap, 2)
        words = block_words(keep).view(self.groups, G, st.tcap).transpose(1, 2)
        self.commit_bits(l, words.repeat_interleave(2, -1))


class StepDLLM(Masked):
    name = "step_dllm"

    def __init__(self, rho=.9, delta=4):
        self.rho, self.delta, self.density = rho, delta, .5

    def scan_shape(self):
        return self.groups * G, 2, 4 * self.st.tcap

    def row(self, i, r):
        if (r.call - 1) % self.delta:
            return MASK, 0, ()
        n = -(-r.start // 16)                              # prefix blocks of 16 keys
        return DENSE | ANCHOR, 0, (self.st.NH * math.floor((1 - self.rho) * n),)

    def select(self, l):
        """Eq. 3 - 5: largest score of every 16 x 16 block; the ``K`` best blocks over all heads, at least one per head."""
        import torch
        st = self.st
        best = self.scan(l, 2, self.scan_out)
        n = best.shape[-1]
        flat = best.view(self.S, st.NH, 2, n).transpose(1, 2).reshape(self.S, 2, st.NH * n)
        keep = top_mask(flat, st.rb[:self.S, 9, None].expand(-1, 2)).view(self.S, 2, st.NH, n).transpose(1, 2).reshape(-1, 2, n)
        keep |= top_mask(best, torch.ones(best.shape[:2], dtype=torch.long, device="cuda"))
        keep &= best > -math.inf
        words = block_words(keep.view(-1, 2, st.tcap, 4)).view(self.groups, 2 * G, st.tcap).transpose(1, 2)
        self.commit_bits(l, words)


class Blasst(Masked):
    name, prefix = "blasst", 0

    def __init__(self, c, target=.7):
        self.c, self.density = c, 1.2 * (1 - target)

    def scan_shape(self):
        return self.groups * G, self.st.tcap, BLOCK

    def graphs(self):
        return [(2, True, True)]

    def variant(self, rows, mixed):
        return 2, True, True

    def row(self, i, r):
        limit = min(0., math.log(self.c / (r.start + BLOCK))) / LN2
        return MASK, 0, (struct.unpack("i", struct.pack("f", limit))[0],)

    def attention(self, mode, select, mixed):
        st = self.st

        def layer(l, nb):
            self.scan(l, 0, self.scan_out, flag=MASK)
            st.call("g5_skip", self.scan_out, st.rb, st.bits[l], self.groups, st.NKV, st.tcap)
            st.build_table(st.table_of[l], nb, l == st.L - 1, l)
            st.attend(l, nb, st.table_of[l], 1)                                       # whole tiles per head, nothing to fold
        return layer


class FlashBlock(Masked):
    """Partial results of the prefix stay in per-layer buffers. A step that reuses them attends to its own block only; the
    merge step adds both parts. The tables depend on lengths alone, so one host-built table serves all layers."""
    name = "flashblock"

    def __init__(self, tau=2):
        self.tau, self.density = tau, .02

    def scan_shape(self):
        return 0,

    def setup(self):
        import torch
        st, n = self.st, self.S
        if not hasattr(self, "part"):
            self.own = SMS + 2 * n * st.NKV                # partial results of the live rows; clean rows use the rest
            slots = self.own + SMS + (st.nb - n) * st.NKV
            self.part = [torch.zeros((slots, 128, 128), device="cuda") for _ in range(st.L)]
            self.lse = [torch.zeros((slots, 128), device="cuda") for _ in range(st.L)]
            self.host = [[torch.zeros(t.shape, dtype=torch.int32).pin_memory() for t in table] for table in (st.table_all, st.table_last)]
        self.upload([], [])

    def graphs(self):
        return [(2, False, True)]

    def begin(self):
        for host, table in zip(self.host, (self.st.table_all, self.st.table_last)):
            for a, b in zip(host, table):
                b.copy_(a, non_blocking=True)

    def row(self, i, r):
        return DENSE, 0, (int(r.call == 1 or r.changed >= self.tau),)

    def work(self, r, flags, budget):
        return 1                                           # the tables below do not use the engine's shares

    def variant(self, rows, mixed):
        t = self.e.table
        self.upload([(i, int(t[i, 1]), bool(x[2][0])) for i, x in enumerate(rows) if x],
                    [(j, int(t[j, 0]), int(t[j, 2])) for j in range(self.S, self.S + self.e.used)])
        return 2, False, True

    def upload(self, live, clean):
        for host, rows in zip(self.host, (clean, [])):
            for a, b in zip(host, self.tables(live, rows)):
                a.numpy()[:] = b

    def tables(self, live, clean):
        """``live``: ``(row = cache slot, start, recompute the prefix)``; ``clean``: ``(row, cache slot, visible tokens)``.
        The prefix pieces of a live row always have the same places, so partial results of an earlier step stay valid."""
        st, N = self.st, self.st.NKV
        segs, used, span = np.zeros((SMS, st.seg_stride, SEG_WORDS), np.int32), np.zeros(SMS, int), np.zeros((st.groups, SPAN_WORDS), np.int32)

        def put(block, *seg):
            segs[block, used[block]] = seg
            used[block] += 1
        shares = share_blocks(self.S)
        for i, start, full in live:
            (c0, nc), t = shares[i], tiles_of(start)
            slot = c0 + 2 * N * i
            for h, pieces in enumerate(deal(N, t, nc)):
                for j, a, b in pieces if full else ():
                    put(c0 + j, i * N + h, i * N + h, a, b, slot + j - pieces[0][0], start, -1, 0, -1)
                n = len(pieces)
                put(c0 + h % nc, i * N + h, i * N + h, start // TILE, tiles_of(start + BLOCK), slot + n, start + BLOCK, -1, start, -1)
                span[i * N + h] = (slot, n + 1, n + 1 if full else 1)      # the prefix pieces may be older
                slot += n + 1
        slot = self.own
        for (row, kv, length), (c0, nc) in zip(clean, share_blocks(max(1, len(clean)))):
            for h, pieces in enumerate(deal(N, tiles_of(length), nc)):
                split = len(pieces) > 1
                for k, (j, a, b) in enumerate(pieces):
                    put(c0 + j, row * N + h, kv * N + h, a, b, slot + k if split else -1, length, -1, 0, -1)
                span[row * N + h] = (slot, *[len(pieces) if split else 0] * 2)
                slot += len(pieces) if split else 0
        for block in np.flatnonzero(used < st.seg_stride):
            segs[block, used[block], 0] = -1
        return segs, span

    def attention(self, mode, select, mixed):
        st = self.st
        return lambda l, nb: st.attend(l, nb, st.table_last if l == st.L - 1 else st.table_all, 2, part=self.part[l], lse=self.lse[l])


def deal(heads, tiles, blocks):
    """Deals ``heads * tiles`` tiles to ``blocks`` in equal contiguous shares: per head ``[(block, first tile, end tile)]``."""
    total = heads * tiles
    n = min(blocks, total)
    out = [[] for _ in range(heads)]
    for j in range(n):
        lo, hi = total * j // n, total * (j + 1) // n
        while lo < hi:
            h = lo // tiles
            end = min(hi, (h + 1) * tiles)
            out[h].append((j, lo - h * tiles, end - h * tiles))
            lo = end
    return out


class Ring(dict):
    """``RISA``'s per-block attention masses, read from the engine's device buffer (positions modulo 256)."""

    def __init__(self, mass):
        self.mass = mass                                   # [KV head, 256]

    def pop(self, block, default=None):
        return self.mass[:, block % 256:block % 256 + BLOCK].clone()


class Risa(Masked):
    """The page selection at the first call of a block is the frozen callback itself (one eager pass per block); all other
    steps, including the accumulation of attention mass per token, run in the captured graph."""
    name = "risa"
    WINDOW = 256                                           # 8 blocks whose tokens are still being observed

    def __init__(self, rho, cap_pages=512, cold_pages=128):
        self.rho, self.cap_pages, self.cold_pages, self.density = rho, cap_pages, cold_pages, .6

    def scan_shape(self):
        return self.groups, TILE * self.st.tcap

    def setup(self):
        import torch
        from experiments import gate1_15_sota as frozen
        self.frozen = frozen
        self.methods = [frozen.Risa(rho=self.rho, block=BLOCK, cap_pages=self.cap_pages, cold_pages=self.cold_pages) for _ in range(self.S)]
        if not hasattr(self, "mass"):
            self.mass = [torch.zeros((self.groups, self.WINDOW), device="cuda") for _ in range(self.st.L)]
            self.total = torch.zeros((self.st.groups, 128), device="cuda")

    def graphs(self):
        return [(2, False, True)]                          # steps that plan (variant ``select``) run without a graph

    def variant(self, rows, mixed):
        return 2, any(x and x[2][1] for x in rows), True

    def begin_block(self, i, r):
        m = self.methods[i]
        if r.block == 1:
            m.new_request(prompt_len=len(r.req.prompt))
        m.new_canvas(r.start, r.start + BLOCK)

    def row(self, i, r):
        m, first = self.methods[i], r.call == 1
        window = m._window(first)
        dense = r.start < m.dense_below
        return (DENSE if dense else MASK) | PART | ANCHOR, 0, (window[0] if window else r.start, int(first), 0)

    def attention(self, mode, select, mixed):
        st = self.st

        def layer(l, nb):
            plans = [i for i in self.e.ran if self.e.live[i].call == 1] if select else []
            ctx = {i: self.context(l, i) for i in plans}
            for i in plans:
                m, c = self.methods[i], ctx[i]
                state = m._state(c)
                state.w = Ring(self.mass[l][i * st.NKV:(i + 1) * st.NKV])
                if c.start >= m.dense_below:
                    for g in range(st.NKV):
                        state.new_hot[g] = state.new_hot[g][:0]
                    self.set_mask(l, i, m._support(c, state, seed=True))
            st.build_table(st.table_of[l], nb, l == st.L - 1, l)
            st.attend(l, nb, st.table_of[l], 2, total=self.total)
            self.observe(l)
            for i in plans:
                m, c = self.methods[i], ctx[i]
                state = m._state(c)
                m._age(state, c)
                if c.start >= m.dense_below:
                    self.set_mask(l, i, m._support(c, state, seed=False))
        return layer

    def context(self, l, i):
        st, r = self.st, self.e.live[i]
        a = slice(i * st.NKV, (i + 1) * st.NKV)
        end = r.start + BLOCK
        return self.frozen.Ctx(layer=l, call=r.call, start=r.start, q=st.q[l][a].reshape(st.NH, BLOCK, -1), k=st.K[l][a, :end], v=st.V[l][a, :end],
                               scale=128 ** -.5, budget_tiles=1, changed=r.changed, gen_start=len(r.req.prompt) // BLOCK * BLOCK,
                               prompt_len=len(r.req.prompt))

    def set_mask(self, l, i, mask):
        import torch
        st = self.st
        pad = torch.zeros((st.NKV, TILE * st.tcap), dtype=torch.bool, device="cuda")
        pad[:, :mask.shape[1]] = mask
        words = (pad.view(st.NKV, st.tcap, TILE).long() << torch.arange(TILE, device="cuda")).sum(-1)
        st.bits[l][i * st.NKV:(i + 1) * st.NKV] = words[..., None]

    def observe(self, l):
        """Add this step's attention mass on the last blocks' tokens (positions ``[word 9, start)``) to their counters."""
        import torch
        got = self.scan(l, 3, self.scan_out, lse=self.total, prefix=2)
        lo, start = (self.row_word(w, self.st.NKV).long()[:, None] for w in (9, 1))
        on, first = ((self.row_word(3, self.st.NKV) & ANCHOR) != 0)[:, None], self.row_word(10, self.st.NKV)[:, None] != 0
        at = lo + torch.arange(self.WINDOW, device="cuda")
        value = torch.where((at < start) & on, got.gather(1, at.clamp_max(got.shape[1] - 1)), 0.)
        fresh = torch.zeros_like(on).expand(-1, self.WINDOW).scatter(1, at % self.WINDOW, (at >= start - BLOCK) & first & on)
        mass = self.mass[l]
        mass.masked_fill_(fresh, 0.)
        mass.scatter_add_(1, at % self.WINDOW, value)


# ------------------------------------------------------------------------------------------------ arms of the study
def build(name, model):
    """Arm object for a Stage 0 arm name (``sota:<method>@<setting>``); settings are the frozen ones of Gate 2S-1."""
    method, setting = name.split(":", 1)[1].split("@")
    from experiments.gate2s1_common import Arm, make_method
    ref = make_method(Arm(name, model))
    if method == "mage":
        arm = Mage(ref.inner.k_tokens, ref.dense_layers)
    elif method == "sparse_d":
        arm = SparseD(ref.rho, ref.block)
    elif method == "step_dllm":
        assert (ref.block, ref.k_min) == (16, 1)
        arm = StepDLLM(ref.rho, ref.delta)
    elif method == "flashblock":
        arm = FlashBlock(ref.tau)
    elif method == "blasst":
        arm = Blasst(ref.c)
    else:
        assert (method, ref.block, ref.dense_below) == ("risa", BLOCK, 512)
        arm = Risa(ref.rho, ref.cap_pages, ref.cold_pages)
    arm.name = name
    return arm
