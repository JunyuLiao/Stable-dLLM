"""Gate 5 Stage 2 (D-112): the frozen arms on the Stage 1A engine, with a record of what every request read.

The arms are the unchanged classes of ``gate5_stage1a_engine`` / ``gate5_stage1a_sota``. The subclasses here only count. After
every pass the engine asks its arm which part of the cache each live request read, and the arm adds it to ``Request.log``.
Arms whose read set depends on the data (MAGE, SparseD, Step-dLLM, BLASST, RISA) count the bits of the token masks that the
attention kernel really used.

Unit of all counts: one layer x one query head x one denoising step (Gates 2A-2 / 2S-1). A 64-token tile counts as kept if the
head reads any key or value in it. EffKV (D-062), the share of dense decoding's key / value reads:
    controls      1
    Stable-dLLM   (kept tiles + 0.25 x tiles scanned by a refresh) / all tiles          (the scan reads FP8 keys only)
    published     (0.5 x key rows + 0.5 x value rows) / all rows
"""
from __future__ import annotations

import numpy as np

from experiments.gate5_stage1a_backbone import ANCHOR, DENSE, G, SELECT, TILE, optional_tiles, tiles_of
from experiments.gate5_stage1a_common import BLOCK
from experiments.gate5_stage1a_engine import Dense, Engine, Stable
from experiments.gate5_stage1a_sota import Blasst, FlashBlock, Mage, Risa, SparseD, StepDLLM
from experiments.gate5_stage2_common import TALLY, kind_of

# ------------------------------------------------------------------------------------------------ counting
def popcount(x):
    """Set bits of every int64 word."""
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0f
    return (x * 0x0101010101010101) >> 56


def visible_words(length, tiles):
    """Token masks ``[row, tile]`` of the first ``length [row]`` tokens (a multiple of 32) in 64-token tiles."""
    import torch
    t = torch.arange(tiles, device=length.device)
    whole, half = t < (length // TILE)[:, None], (t == (length // TILE)[:, None]) & (length % TILE != 0)[:, None]
    return torch.where(whole, -1, torch.where(half, (1 << 32) - 1, 0))


def mask_reads(bits, length, slots):
    """``[slot, (token rows, tiles)]`` that the token masks ``bits [slot * KV head, tile, (query head, half block)]`` let through, summed
    over the query heads. The two halves of a 32-row block belong to one unit, so a token counts once if either half reads it."""
    import torch
    w = (bits[..., 0::2] | bits[..., 1::2]) & visible_words(length, bits.shape[1])[..., None]
    return torch.stack((popcount(w).sum((1, 2)), (w != 0).sum((1, 2))), -1).view(slots, -1, 2).sum(1)


class Counting:
    """Mixed into an arm: ``after_pass`` runs when a pass has finished and before the requests move on."""

    def after_pass(self, variant):
        self.collect(variant)
        e, st = self.e, self.e.stack
        for i in e.ran:
            r = e.live[i]
            length, heads = r.start + BLOCK, st.L * st.NH
            tiles = tiles_of(length)
            kept, k_rows, v_rows, scan, step = self.reads(i, r, e.table[i], tiles, length)
            if not r.req.log:
                r.req.log = [0] * len(TALLY)
            for j, x in enumerate((heads * tiles, kept, heads * length, k_rows, v_rows, scan, step == "dense", step == "select", step == "sparse")):
                r.req.log[j] += int(x)

    def collect(self, variant):
        """Bring counters of this pass to the host."""

    def everything(self, tiles, length, step="dense"):
        n = self.e.stack.L * self.e.stack.NH
        return n * tiles, n * length, n * length, 0, step


class CountedDense(Counting, Dense):
    def reads(self, i, r, row, tiles, length):
        return self.everything(tiles, length)


class CountedStable(Counting, Stable):
    """``a4b:c2:r4`` with the Option A floor ``k_min``. The budget is spent exactly, so the row table says how many tiles were kept."""

    def __init__(self, name, skip, k_min):
        super().__init__("a4b:c2:r4", skip=skip, k_min=k_min)
        self.name = name

    def reads(self, i, r, row, tiles, length):
        if row[3] & DENSE:
            return self.everything(tiles, length)
        st, m0, scan = self.e.stack, optional_tiles(r.start), row[3] & SELECT
        kept = st.L * (st.NH * (tiles - m0) + int(row[5]))      # tiles from the live block on are always read
        rows = TILE * kept - st.L * st.NH * (TILE * tiles - length)
        return kept, rows, rows, st.L * st.NH * m0 if scan else 0, "select" if scan else "sparse"


class CountedMasks(Counting):
    """Arms that read through token masks. ``seen [layer, slot, 2]``: rows and tiles of the masks, written inside the captured graph."""
    every_pass = False                                          # the masks change in every pass, not only when a request selects

    def bind(self, engine):
        import torch
        if self.e is not engine:
            self.seen = torch.zeros((engine.stack.L, engine.slots, 2), dtype=torch.long, device="cuda")
            self.now = np.zeros((engine.slots, 2), dtype=np.int64)
        super().bind(engine)

    def count(self, l):
        self.seen[l].copy_(mask_reads(self.st.bits[l][:self.groups], self.row_word(1, self.st.NKV).long() + BLOCK, self.S))

    def commit_bits(self, l, words):
        super().commit_bits(l, words)
        self.count(l)

    def collect(self, variant):
        if self.every_pass or variant[1]:
            got = self.seen.sum(0).cpu().numpy()
            for i in self.e.ran:
                if self.every_pass or self.e.table[i, 3] & ANCHOR:
                    self.now[i] = got[i]

    def reads(self, i, r, row, tiles, length):
        if row[3] & DENSE:
            return self.everything(tiles, length, "select" if row[3] & ANCHOR else "dense")
        rows, kept = self.now[i]
        return kept, rows, rows, 0, "sparse"


class CountedMage(CountedMasks, Mage):
    def reads(self, i, r, row, tiles, length):
        out = super().reads(i, r, row, tiles, length)
        if out[-1] != "sparse":
            return out
        n = len(self.dense_layers) * self.st.NH                 # the first two layers read everything and have no counter
        return out[0] + n * tiles, out[1] + n * length, out[2] + n * length, 0, "sparse"


class CountedSparseD(CountedMasks, SparseD):
    pass


class CountedStepDLLM(CountedMasks, StepDLLM):
    pass


class CountedBlasst(CountedMasks, Blasst):
    """Computes the scores of every key, so it reads all key rows and skips values only."""
    every_pass = True

    def attention(self, mode, select, mixed):
        base = super().attention(mode, select, mixed)

        def layer(l, nb):
            base(l, nb)
            self.count(l)
        return layer

    def reads(self, i, r, row, tiles, length):
        n = self.st.L * self.st.NH
        return n * tiles, n * length, self.now[i][0], 0, "sparse"


class CountedFlashBlock(Counting, FlashBlock):
    def reads(self, i, r, row, tiles, length):
        if row[9]:                                              # the prefix part was computed again
            return self.everything(tiles, length)
        n = self.st.L * self.st.NH
        return n, n * BLOCK, n * BLOCK, 0, "sparse"


class CountedRisa(Counting, Risa):
    """The first step of a block reads its seed set, the later ones the plan; both are made in the same eager pass."""

    def bind(self, engine):
        if self.e is not engine:
            self.now, self.seed, self.made = {}, {}, {}
        super().bind(engine)

    def set_mask(self, l, i, mask):
        import torch
        super().set_mask(l, i, mask)
        tiles = torch.nn.functional.pad(mask, (0, -mask.shape[1] % TILE)).view(mask.shape[0], -1, TILE).any(-1)
        seed, plan = self.made.setdefault(i, ([], []))          # every layer first makes its seed set, then its plan
        (seed if len(seed) == len(plan) else plan).append(torch.stack((mask.sum(), tiles.sum())) * G)

    def collect(self, variant):
        import torch
        for i, sets in self.made.items():
            assert all(len(x) == self.st.L for x in sets)
            self.seed[i], self.now[i] = (torch.stack(x).sum(0).cpu().numpy() for x in sets)
        self.made = {}

    def reads(self, i, r, row, tiles, length):
        if row[3] & DENSE:                                      # prefixes below 512 tokens
            return self.everything(tiles, length)
        rows, kept = (self.seed if r.call == 1 else self.now)[i]
        return kept, rows, rows, 0, "select" if r.call == 1 else "sparse"


# ------------------------------------------------------------------------------------------------ arms of the study
SOTA_CLASS = {"mage": CountedMage, "sparse_d": CountedSparseD, "step_dllm": CountedStepDLLM, "flashblock": CountedFlashBlock, "risa": CountedRisa,
              "blasst": CountedBlasst}


def build(name, model, k_min):
    """Arm object of a frozen arm name. ``k_min``: Option A floor of the panel's track (1536 or 0 tokens)."""
    if name == "native_dense":
        return CountedDense()
    if name == "allkept_fa4":                                   # Stable-dLLM's own path and schedule with every tile kept
        return CountedStable(name, 0., 0)
    if not name.startswith("sota:"):
        spec, skip = name.split("@")
        assert spec == "a4b:c2:r4" and skip in ("50", "85", "90", "95") and k_min in (0, 1536)
        return CountedStable(name, int(skip) / 100, k_min)
    from experiments.gate5_stage1a_sota import build as frozen
    ref = frozen(name, model)                                   # settings come from the frozen constructor
    cls = SOTA_CLASS[name.split(":")[1].split("@")[0]]
    arm = cls.__new__(cls)
    arm.__dict__.update(ref.__dict__)
    return arm


def describe(arm):
    """Settings of an arm object as plain values, for the receipts."""
    d = dict(name=arm.name, kind=kind_of(arm.name), frozen_class=type(arm).__bases__[-1].__name__)
    for x in ("skip", "k_min", "k", "dense_layers", "rho", "block", "delta", "tau", "c", "cap_pages", "cold_pages"):
        if x in arm.__dict__:
            v = arm.__dict__[x]
            d[x] = list(v) if isinstance(v, tuple) else v
    if isinstance(arm, Stable):
        d.update(schedule="a4b:c2:r4", bos_fold="unconditional", budget="keep = max(1 - skip, k_min / length), spent jointly over the heads of a layer")
    return d


# ------------------------------------------------------------------------------------------------ engine
class CountingEngine(Engine):
    """Stage 1A's engine with two hooks: the arm counts after every pass, and a finished request is handed out at once."""
    on_done = on_pass = None

    def __init__(self, *a, **kw):
        self.began = {}
        super().__init__(*a, **kw)

    def execute(self, variant, c):
        super().execute(variant, c)
        self.arm.after_pass(variant)

    def step(self):
        import time
        now = time.perf_counter()
        for r in self.live:
            if r is not None:
                self.began.setdefault(r.req.key, now)
        out = super().step()
        for q in out:
            wall = time.perf_counter() - self.began.pop(q.key)
            if self.on_done:
                self.on_done(q, wall)
        if self.on_pass:
            self.on_pass()
        return out
