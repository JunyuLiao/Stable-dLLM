"""Gate 5 Stage 1A (D-106): compiled, batched block-diffusion decoding of SDAR-8B-Chat-b32 and LLaDA2.2-mini.

An ``Engine`` keeps up to ``slots`` requests on one GPU. Every pass advances each of them by one denoising step, and each
request is at its own block and step. A request that finished a block commits it in the next pass, next to its first step on
the following block (the fused transition); prompts enter the same way, as clean blocks. Work tables, the forward pass and
the model's own sampler run inside one captured CUDA graph. Between passes the host only reads a 64-word record per request
and writes the row table of the next pass, all in pinned memory.

An *arm* decides how the live rows read the cache (dense, Stable-dLLM, or another published method, see
``gate5_stage1a_sota``). Everything else is common code, so arms differ in nothing but attention.
"""
from __future__ import annotations

import time

import numpy as np

from experiments.gate5_stage1a_backbone import (
    BOS, COMMIT, DENSE, LIST, MASK, MOE_ROWS, ROW_WORDS, SELECT, SMS, STORE8, Stack, head_cap, optional_tiles, row_block, share_blocks, tile_budget,
    tiles_of)
from experiments.gate5_stage1a_common import BLOCK

HIST, SLOT_WORDS, REC_WORDS = 1024, 112, 64
TWIN_WORK = .56                                                        # attention work of twins (see ``share``) relative to a dense row alone
CUR, ORIG, PROMPT = slice(16, 48), slice(48, 80), slice(80, 112)      # parts of a request record (``Slot`` in engine.cu)
SAMPLER = {"sdar": dict(rule=1, mask=151669, stop=(151645, 151643), delete=-1, split=-1),
           "llada": dict(rule=2, mask=156895, stop=(156892,), delete=156930, split=156931)}


def share(work, twins=(), blocks=SMS):
    """Attention blocks of rows with the given amounts of work, as the two words of ``RowBlock``: ``c0`` and ``nc`` in the low
    halves, ``shift`` and ``gap`` in the high ones. The shares are proportional, at least one block each. ``twins``: pairs of rows that
    read the same keys. They get equally many blocks, every second one of a common range, so that neighbours read the same tiles."""
    work, twins = np.asarray(work, float), dict(twins)
    rows = sorted((i for i in range(len(work)) if i not in twins.values()), key=lambda i: i not in twins)      # twins start at even blocks
    step = np.array([2 if i in twins else 1 for i in rows])                     # a pair of twins counts as one row that grows by two
    w = np.array([work[i] + (work[twins[i]] if i in twins else 0) for i in rows])
    n = step * np.maximum(1, np.floor(w / w.sum() * blocks / step)).astype(int)
    while n.sum() != blocks:
        left = blocks - n.sum()
        if left > 0:
            i = np.argmax(np.where(step <= left, w / n, -1))
            n[i] += step[i]
        else:
            i = np.argmin(np.where((n > step) & (step <= 1 - left), w / n, np.inf))
            n[i] -= step[i]
    c0, count, at = np.zeros(len(work), int), np.zeros(len(work), int), 0
    for i, k in zip(rows, n):
        c0[i], count[i] = at, k
        if i in twins:
            c0[twins[i]], count[i] = at + 1, k // 2
            count[twins[i]] = k // 2
        at += k
    pair = [i in twins or i in twins.values() for i in range(len(work))]
    slot = np.concatenate(([0], np.cumsum(count)[:-1]))                         # partial results: disjoint ranges in the order of the rows
    return [(int(a + ((s - a) << 16)), int(b + (int(p) << 16))) for a, b, s, p in zip(c0, count, slot, pair)]


class Request:
    """``prompt`` token ids, at most ``cap`` new tokens. Results: ``tokens`` (through the first stop id), ``finished`` and
    ``calls`` = denoising steps of every block."""
    __slots__ = ("key", "prompt", "cap", "seed", "tokens", "finished", "calls", "log")

    def __init__(self, key, prompt, cap, seed=42):
        self.key, self.prompt, self.cap, self.seed = key, list(prompt), cap, seed
        self.reset()

    def reset(self):
        self.tokens, self.finished, self.calls, self.log = [], False, [], []
        return self


class Live:
    """Host state of a request that occupies a cache slot."""
    __slots__ = ("req", "start", "block", "call", "cur", "clean", "load", "changed", "dealt")

    def __init__(self, req, prefilled):
        p = len(req.prompt)
        self.req, self.start, self.block, self.call = req, p // BLOCK * BLOCK, 1, 1
        self.cur = None                                    # tokens of the live block after the last step
        self.clean = [] if prefilled else [(s, req.prompt[s:s + BLOCK]) for s in range(0, self.start, BLOCK)]
        self.load, self.changed, self.dealt = 1, BLOCK, None


# ------------------------------------------------------------------------------------------------ arms
class Dense:
    """Every live row reads every tile."""
    name, mode, fp8, own_graphs, e = "native_dense", 0, False, False, None

    def bind(self, engine):
        self.e = engine

    def begin(self):
        """Launched at the start of every pass."""

    def begin_block(self, i, r):
        """Request ``r`` starts a block in slot ``i``."""

    def graphs(self):
        """Graph variants besides the number of clean rows: ``(mode, select, mixed)``."""
        return [(0, False, True)]

    def row(self, i, r):
        """``(flags, optional tiles per head, extra words)`` of the next step of request ``r`` in slot ``i``."""
        return DENSE, 0, ()

    def waits(self, r):
        """The next step of ``r`` must not share a pass with the commit of its last block (or of its prompt)."""
        return self.fp8 and r.block == 1                   # the key scales need the whole prompt in the cache

    def work(self, r, flags, budget):
        """Tiles one KV head reads (for the split of the attention blocks; an estimate is enough)."""
        t = tiles_of(r.start + BLOCK)
        if flags & DENSE:
            return t
        m0 = optional_tiles(r.start)
        return t - m0 + min(m0, 3 * budget)

    def variant(self, rows, mixed):
        """Graph variant of a pass whose live rows have these ``(flags, budget, extra)`` (None = no request)."""
        if self.mode == 0 or all(x is None or x[0] & DENSE for x in rows):
            return 0, False, True
        return 1, any(x and x[0] & SELECT for x in rows), mixed

    def attention(self, mode, select, mixed):
        return None                                        # the backbone's own attention


class Stable(Dense):
    """Stable-dLLM: ``a4b:c2:r4`` (Step 0 of a later block is dense and fused into the previous block's commit, tiles are
    selected at the next step and every fourth step after it) or ``fix@95`` (selection at every fourth step from Step 0).
    ``k_min``: keep at least that many tokens per head, ``keep = max(1 - skip, k_min / L)``."""
    mode, fp8 = 1, True

    def __init__(self, spec="a4b:c2:r4", skip=.95, k_min=0):
        from experiments import gate2i_policy as pol
        self.spec, self.skip, self.k_min, self.action = pol.parse(spec), skip, k_min, pol.action
        self.name = f"{spec}@{round(100 * skip)}" + (f":k{k_min}" if k_min else "")

    def graphs(self):
        return [(0, False, True)] + [(1, s, m) for s in (False, True) for m in (False, True)]

    def waits(self, r):
        """A selection reads the FP8 keys of all complete tiles, and its launch may start before the commit's has ended."""
        return r.block == 1 or self.action(self.spec, r.block, 1) == "full"

    def budget(self, r):
        return tile_budget(r.start + BLOCK, optional_tiles(r.start), self.skip, self.k_min)

    def row(self, i, r):
        if optional_tiles(r.start) < 1:
            return DENSE, 0, ()
        kind = self.action(self.spec, r.block, r.call)
        if kind == "dense":
            return DENSE, 0, ()
        b = self.budget(r)
        if kind == "held":
            return BOS, b, ()
        self.e.key_copy(i, r)
        return SELECT | BOS, b, ()


# ------------------------------------------------------------------------------------------------ engine
class Engine:
    COMMITS = (0, 1, 2, 4, 8)                              # clean rows of the captured graphs

    def __init__(self, weights, slots=8, cap=32768, *, fill=64, masks=False, keep=1.0, layers=None):
        import torch
        from experiments.gate5_stage1a_kernels import call
        self.call, self.model, self.slots = call, weights.model, slots
        self.cap = -(-cap // 128) * 128
        size = self.cap + 128                              # the last block is scratch space for rows without a request
        self.commits = [c for c in self.COMMITS if c <= slots]
        self.nb = slots + max(self.commits)
        self.stack = st = Stack(weights, slots, size, steps=slots, commits=max(self.commits), masks=masks, keep=keep, layers=layers)
        fill = min(fill, MOE_ROWS) if any(y.moe for y in weights.layers) else fill             # row blocks per prefill pass
        self.filler = Stack(weights, slots, size, st.K, st.V, steps=0, commits=fill, sparse=False, layers=layers, stride=128) if fill else None
        self.idle = size - BLOCK
        self.s = SAMPLER[self.model]
        self.state = torch.zeros((slots, SLOT_WORDS), dtype=torch.int32, device="cuda")
        self.hist = torch.zeros((slots, HIST, BLOCK), dtype=torch.int32, device="cuda")
        self.hash = torch.zeros((slots, HIST), dtype=torch.int64, device="cuda")
        self.pinned = [torch.zeros(s, dtype=torch.int32).pin_memory() for s in
                       ((slots, SLOT_WORDS), (max(self.commits), BLOCK), (self.nb, ROW_WORDS), (slots, REC_WORDS))]
        self.cmd, self.clean, self.table, self.rec = [t.numpy() for t in self.pinned]
        self.live, self.holding, self.fp8 = [None] * slots, [None] * slots, [False] * slots
        self.arm, self.arms, self.cache, self.ran, self.used = None, {}, {}, [], 0
        self.trace, self.fills = [], []                    # ``(live rows, clean rows, seconds, cached tokens the live rows read)`` of every
                                                           # pass; ``(prompt tokens, seconds)`` of every prompt written
        self.pool = torch.cuda.graph_pool_handle()

    # -------------------------------------------------------------------------------------------- graphs
    def use(self, arm):
        """Select an arm and capture its graphs (once per arm object)."""
        import torch
        assert not any(self.live), "requests are still running"
        self.arm = arm = self.arms.setdefault(arm.name, arm)
        arm.bind(self)
        self.cmd[:, 9] = 0
        for i in range(self.slots):
            self.rows_idle(i)
        for j in range(self.slots, self.nb):               # the launches below must not touch any cached prompt
            self.table[j] = [0, self.idle, BLOCK, COMMIT, 0, 0, 0, 0, 0, 0, 0, 0]
        for variant in arm.graphs():
            for c in self.commits:
                key = self.graph_key(variant, c)
                self.table[:self.slots + c, 7:9] = share_blocks(self.slots + c)     # every attention block has an owner
                if key not in self.cache and (variant[2] or not c):         # a pass with clean rows is always mixed
                    self.stack.clear_tables()
                    self.launch(*variant, c)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self.pool):
                        self.launch(*variant, c)
                    self.cache[key] = g
        return self

    def launch(self, mode, select, mixed, c):
        """One pass: tables and request records in, forward pass, one sampler step."""
        st, n = self.stack, self.slots
        cmd, clean, table, rec = self.pinned
        self.call("g5_begin", cmd, clean, table, self.state, st.ids, st.rb, n, c)
        self.arm.begin()
        st.run(n, c, mode=mode, select=select, mixed=mixed, attention=self.arm.attention(mode, select, mixed))
        self.call("g5_sample", st.top, st.conf, self.state, self.hist, self.hash, rec, n, self.s["mask"], self.s["delete"], self.s["split"])

    def rows_idle(self, i):
        self.table[i] = [i, self.idle, BLOCK, DENSE, 0, 0, 0, i, 1, 0, 0, 0]

    # -------------------------------------------------------------------------------------------- requests
    def admit(self, i, req):
        """Put ``req`` into slot ``i``. Prompts longer than a few blocks are written by the wide prefill pass."""
        req.reset()
        n = len(req.prompt) // BLOCK
        have = self.holding[i] == req.key
        assert len(req.prompt) + req.cap <= self.cap, "request exceeds the cache"
        if not have:
            self.fp8[i] = False
            if self.filler is not None and n > 2 * max(self.commits):
                import torch
                t = time.perf_counter()
                self.filler.prefill(i, req.prompt[:n * BLOCK])
                torch.cuda.synchronize()
                self.fills.append((n * BLOCK, time.perf_counter() - t))
                have = True
        self.holding[i] = req.key
        self.live[i] = Live(req, have)

    def key_copy(self, i, r):
        """FP8 keys of everything committed so far, once per request, right before its first tile selection."""
        if not self.fp8[i]:
            for l in range(self.stack.L):
                self.stack.key_copy(l, i, 64 * optional_tiles(r.start), r.start)
            self.fp8[i] = True

    def load(self, i, r):
        """Request record of a block that starts: prompt tokens first, then masks."""
        x, c = r.req.prompt[r.start:], self.cmd[i]
        c[:] = 0
        c[0], c[9] = self.s["rule"], r.load
        c[6], c[7] = r.req.seed & 0xffffffff, r.req.seed >> 32
        c[8] = BLOCK - len(x)
        c[CUR] = self.s["mask"]
        c[CUR][:len(x)] = x
        c[ORIG][len(x):] = 1
        c[PROMPT][:len(x)] = 1
        r.cur, r.changed, r.call = c[CUR].copy(), BLOCK, 1

    # -------------------------------------------------------------------------------------------- one pass
    def plan(self):
        """Fill the pinned tables of the next pass; returns its graph variant and the number of clean rows."""
        n, arm, room = self.slots, self.arm, max(self.commits)
        clean, rows, work = [], [None] * n, [1e-3] * n
        self.cmd[:, 9] = 0
        # blocks that finished a moment ago go first, then prompt blocks
        order = sorted((i for i in range(n) if self.live[i]), key=lambda i: len(self.live[i].clean))
        for i in order:
            r = self.live[i]
            waits = r.clean and arm.waits(r)
            take = min(len(r.clean), room - len(clean))
            clean += [(i, *x) for x in r.clean[:take]]
            r.clean = r.clean[take:]
            if r.clean or waits:
                continue
            if r.load:
                self.load(i, r)
                arm.begin_block(i, r)
                r.load = 0
            flags, budget, extra = arm.row(i, r)
            rows[i] = (flags, budget, extra)
            work[i] = arm.work(r, flags, budget)
        c, self.used = next(x for x in self.commits if x >= len(clean)), len(clean)
        # a block that is committed next to its request's first, dense step on the following block reads the same tiles as that step
        twins = {i: n + j for j, (i, s, _) in enumerate(clean) if rows[i] and rows[i][0] & DENSE and self.live[i].start == s + BLOCK}
        parts = share([w * (TWIN_WORK if i in twins else 1) for i, w in enumerate(work)] +
                      [tiles_of(s + BLOCK) * (TWIN_WORK if twins.get(i) == n + j else 1) for j, (i, s, _) in enumerate(clean)] +
                      [1e-3] * (c - len(clean)), twins)
        self.ran = [i for i, x in enumerate(rows) if x]
        # tile lists stay on the attention blocks they were dealt to, unless this pass needs another split
        mixed = c > 0 or any(x is None or x[0] & DENSE or (not x[0] & SELECT and self.live[i].dealt != parts[i]) for i, x in enumerate(rows))
        for i, x in enumerate(rows):
            if x is None:
                self.rows_idle(i)
                self.table[i, 7:9] = parts[i]
                continue
            r, (flags, budget, extra) = self.live[i], x
            assert not flags & SELECT or head_cap(budget, optional_tiles(r.start)) <= self.stack.stride and all(j != i for j, *_ in clean)
            if mixed and not flags & (DENSE | SELECT | MASK):
                flags |= LIST
            row = row_block(i, r.start, flags=flags, budget=budget, heads=self.stack.NH, c0=parts[i][0], nc=parts[i][1])
            row[9:9 + len(extra)] = extra
            self.table[i], r.dealt = row, parts[i]
        for j in range(c):
            if j < len(clean):
                i, s, x = clean[j]
                self.clean[j] = x
                row = row_block(i, s, flags=COMMIT | (STORE8 if arm.fp8 else 0))
            else:
                row = [0, self.idle, BLOCK, COMMIT, 0, 0, 0, 0, 0, 0, 0, 0]
            row[7:9] = parts[n + j]
            self.table[n + j] = row
        return arm.variant(rows, mixed), c

    def graph_key(self, variant, c):
        """Graphs of the two in-house attention modes serve every arm; other methods have their own."""
        return self.arm.name if self.arm.own_graphs else "", *variant, c

    def advance(self):
        """Read the sampler records after a pass and move every request on; returns the finished requests."""
        out = []
        for i in self.ran:
            r = self.live[i]
            now, r.call = self.rec[i, :BLOCK].copy(), r.call + 1
            r.changed = int((now != r.cur).sum())
            r.cur = now
            if not self.rec[i, BLOCK]:
                continue
            q, p = r.req, len(r.req.prompt)
            q.calls.append(int(self.rec[i, BLOCK + 1]))
            new = now[max(0, p - r.start):].tolist()
            q.tokens += new
            stop = [k for k, t in enumerate(q.tokens[-len(new):]) if t in self.s["stop"]]
            end = r.start + BLOCK
            if stop or end >= p + q.cap:
                q.tokens = q.tokens[:q.cap]
                hit = next((k for k, t in enumerate(q.tokens) if t in self.s["stop"]), None)
                q.finished = hit is not None
                if q.finished:
                    q.tokens = q.tokens[:hit + 1]
                out.append(q)
                self.live[i] = None
                continue
            r.clean, r.start, r.block, r.load = [(r.start, now)], end, r.block + 1, 2
        return out

    def execute(self, variant, c):
        """Run one planned pass and wait for its records."""
        import torch
        graph = self.cache.get(self.graph_key(variant, c))
        graph.replay() if graph else self.launch(*variant, c)
        torch.cuda.synchronize()

    def step(self):
        t = time.perf_counter()
        self.execute(*self.plan())
        tokens = sum(self.live[i].start for i in self.ran)
        out = self.advance()
        self.trace.append((len(self.ran), self.used, time.perf_counter() - t, tokens))
        return out

    def run(self, requests, arm=None):
        """Decode all requests; a free slot takes the next one. Requests whose prompt a slot still holds go to that slot.
        Returns the wall time, the part of it spent on prompts, and the number of passes (``trace`` has one entry per pass)."""
        if arm is not None:
            self.use(arm)
        t, todo = time.perf_counter(), list(requests)
        self.trace, self.fills = [], []
        for i, key in enumerate(self.holding):
            hit = next((q for q in todo if q.key == key), None)
            if hit is not None and self.live[i] is None:
                todo.remove(hit)
                self.admit(i, hit)
        while todo or any(self.live):
            for i in range(self.slots):
                if self.live[i] is None and todo:
                    self.admit(i, todo.pop(0))
            self.step()
        self.stack.check()
        return dict(seconds=time.perf_counter() - t, prefill_seconds=sum(t for _, t in self.fills), passes=len(self.trace))
