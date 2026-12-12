"""Gate 1.18 BalancedSparse-SM90 consumer and its same-map controls.

``BalancedSparse`` (Triton, Hopper): exact block-sparse attention for LLaDA / SDAR layout units (``q [B H, 32, D]``,
``k / v [B KV, L, D]``, keep ``[B H, T]`` per query head, BOS token 0 always included exactly). Work is cut into
chunks of a FIXED ``C`` kept tiles per unit (``C`` per (L, B) bucket, never sized from the global work), dealt over a
static persistent grid of ``P`` CTAs (CTA ``p`` runs items ``p, p + P, ...`` of the unit-major item list: per-CTA skew
<= 1 chunk). A unit with one chunk writes ``Y`` directly with the inline BOS-0 fold; otherwise every chunk writes its
FP32 partial (m, l, acc) to a fixed slot and increments the unit's semaphore (acq_rel); the CTA that observes the
last arrival merges the unit's partials in chunk order 0, 1, ... (fixed order, independent of arrival order), folds
BOS and writes ``Y`` (single launch, no second merge kernel), then resets the semaphore. Request A's output depends
only on its own map and ``C``: bitwise invariant to the other requests' maps.

Modes: ``gqa`` (unit = KV head x GROUP query heads, BLOCK_M = GROUP x 32 = 128 rows on one Hopper wgmma tile; the
unit's list is the union of its heads' maps and every row masks the union tiles its own head does not keep, so the
per-head semantics are exact) and ``head`` (unit = query head, BLOCK_M = 32). Gate 1.18 picks ``gqa`` when the
measured sibling union inflation ``phi <= 2.5`` (D-056).

Controls on the same maps: ``FoldedSparse`` (Gate 1.8, FA4 round-robin over splits), ``ChunkPackFA4`` (the same FA4
consumer with contiguous ``rank // ceil(k_u / S)`` chunks instead of round-robin dealing) and ``FlashInferUnion``
(FlashInfer ``VariableBlockSparseAttentionWrapper`` with per-KV-head masks; exact only for shared per-group maps).
"""
from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
LOG2E = 1.4426950408889634


def sparse_attention_reference(q, k, v, keep, scale, lens=None, heads=None):
    """FP32 reference: per query head, exact softmax over the keys of its kept 64-token tiles plus token 0.
    ``q [U_h, R, D]``, ``k / v [U_kv, L, D]``, ``keep [U_h, T]``; ``lens [B]`` per-request lengths (``heads`` query
    heads per request). Returns ``[R, U_h, D]``."""
    uh, rows, dim = q.shape
    ukv, L, _ = k.shape
    g = uh // ukv
    heads = heads or uh
    out = torch.empty(rows, uh, dim, dtype=torch.float32, device=q.device)
    for h in range(uh):
        n = L if lens is None else int(lens[h // heads])
        keys = keep[h].repeat_interleave(64)[:L].clone()
        keys[0] = True
        keys[n:] = False
        s = (q[h].float() @ k[h // g].float().T) * scale
        s = s.masked_fill(~keys[None, :], -math.inf)
        out[:, h] = torch.softmax(s, -1) @ v[h // g].float()
    return out


@triton.jit
def _online(qv, kb, vb, KT, VT, tile, n, rmask, m, l, acc, SCALE2, D: tl.constexpr):
    """One 64-key tile of online softmax (BOS token 0 excluded; ``rmask [RU]`` rows that keep the tile)."""
    keys = tile * 64 + tl.arange(0, 64)
    dim = tl.arange(0, D)
    valid = (keys < n) & (keys > 0)
    kt = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
    vt = tl.load(vb + keys.to(tl.int64)[:, None] * VT + dim[None, :], valid[:, None], 0.)
    s = tl.dot(qv, tl.trans(kt)) * SCALE2
    s = tl.where(valid[None, :] & rmask[:, None], s, -float("inf"))
    mn = tl.maximum(m, tl.max(s, 1))
    ms = tl.where(mn == -float("inf"), 0., mn)
    alpha = tl.exp2(m - ms)
    p = tl.exp2(s - ms[:, None])
    l = l * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
    return mn, l, acc


@triton.jit
def _bos_fold_store(Q, K, V, Y, hrow, row, kvh, m, l, acc, QH, QR, KH, VH, YR, YH, SCALE2, D: tl.constexpr):
    dim = tl.arange(0, D)
    qv = tl.load(Q + hrow.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :]).to(tl.float32)
    k0 = tl.load(K + kvh.to(tl.int64) * KH + dim).to(tl.float32)
    v0 = tl.load(V + kvh.to(tl.int64) * VH + dim).to(tl.float32)
    s0 = tl.sum(qv * k0[None, :], 1) * SCALE2
    mn = tl.maximum(m, s0)
    a = tl.exp2(m - mn)
    b = tl.exp2(s0 - mn)
    y = (acc * a[:, None] + b[:, None] * v0[None, :]) / (l * a + b)[:, None]
    tl.store(Y + row.to(tl.int64)[:, None] * YR + hrow.to(tl.int64)[:, None] * YH + dim[None, :],
             y.to(Y.dtype.element_ty))


@triton.jit(do_not_specialize=["P", "CMAX", "T"])
def _balanced(Q, K, V, Y, KEEPH, LIST, CNT, OFF, ITEMS, WTOT, LENS, SEM, WM, WL, WA, P, CMAX, T, SCALE2,
              QH, QR, KH, KT, VH, VT, YR, YH, KPH, LH,
              GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, C: tl.constexpr, RU: tl.constexpr,
              GQA: tl.constexpr, MASKED: tl.constexpr, HEADS: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, RU)
    row = rows % R
    dim = tl.arange(0, D)
    wtot = tl.load(WTOT)
    for w in range(pid, wtot, P):
        item = tl.load(ITEMS + w)
        u = item // CMAX
        c = item % CMAX
        if GQA:
            hrow = u * GROUP + rows // R
            kvh = u
        else:
            hrow = u + rows * 0
            kvh = u // GROUP
        n = tl.load(LENS + (u * (GROUP if GQA else 1)) // HEADS)
        cnt = tl.load(CNT + u)
        nu = tl.maximum((cnt + C - 1) // C, 1)          # an empty unit (k_u = 0) still writes its BOS-only row
        qv = tl.load(Q + hrow.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
        kb = K + kvh.to(tl.int64) * KH
        vb = V + kvh.to(tl.int64) * VH
        m = tl.full([RU], -float("inf"), tl.float32)
        l = tl.zeros([RU], tl.float32)
        acc = tl.zeros([RU, D], tl.float32)
        lo = c * C
        hi = tl.minimum(lo + C, cnt)
        for j in range(lo, hi):
            tile = tl.load(LIST + u.to(tl.int64) * LH + j)
            if MASKED:
                rmask = tl.load(KEEPH + hrow.to(tl.int64) * KPH + tile) != 0
            else:
                rmask = rows >= 0
            m, l, acc = _online(qv, kb, vb, KT, VT, tile, n, rmask, m, l, acc, SCALE2, D)
        if nu == 1:
            _bos_fold_store(Q, K, V, Y, hrow, row, kvh, m, l, acc, QH, QR, KH, VH, YR, YH, SCALE2, D)
        else:
            slot = (tl.load(OFF + u) + c).to(tl.int64)
            tl.store(WM + slot * RU + rows, m)
            tl.store(WL + slot * RU + rows, l)
            tl.store(WA + slot * (RU * D) + rows[:, None] * D + dim[None, :], acc)
            old = tl.atomic_add(SEM + u, 1, sem="acq_rel", scope="gpu")
            if old == nu - 1:
                base = tl.load(OFF + u).to(tl.int64)
                m = tl.full([RU], -float("inf"), tl.float32)
                l = tl.zeros([RU], tl.float32)
                acc = tl.zeros([RU, D], tl.float32)
                for cc in range(0, nu):
                    s2 = base + cc
                    mc = tl.load(WM + s2 * RU + rows, volatile=True)
                    lc = tl.load(WL + s2 * RU + rows, volatile=True)
                    ac = tl.load(WA + s2 * (RU * D) + rows[:, None] * D + dim[None, :], volatile=True)
                    mn = tl.maximum(m, mc)
                    ms = tl.where(mn == -float("inf"), 0., mn)
                    a = tl.exp2(m - ms)
                    b = tl.exp2(mc - ms)
                    l = l * a + lc * b
                    acc = acc * a[:, None] + ac * b[:, None]
                    m = mn
                _bos_fold_store(Q, K, V, Y, hrow, row, kvh, m, l, acc, QH, QR, KH, VH, YR, YH, SCALE2, D)
                tl.atomic_xchg(SEM + u, 0, sem="relaxed", scope="gpu")


class BalancedSparse:
    """Persistent fixed-``C`` balanced block-sparse consumer (see the module docstring). ``units`` query heads in
    total (``batch * heads``), ``tiles`` per request, ``mode`` ``gqa`` | ``head``, ``chunk`` C, ``grid`` P (default:
    2 CTAs per SM), ``masked`` (gqa only): per-row head masks (False when every head of a group shares its map)."""

    def __init__(self, units, tiles, scale, device, *, heads, group=4, mode="gqa", chunk=16, grid=None,
                 masked=True, rows=32, dim=128, dtype=torch.bfloat16, warps=None, stages=2):
        self.uh, self.tiles, self.scale, self.heads, self.group = units, tiles, scale, heads, group
        self.mode, self.C, self.rows, self.dim = mode, int(chunk), rows, dim
        self.gqa = mode == "gqa"
        self.masked = bool(masked and self.gqa)
        self.units = units // group if self.gqa else units
        self.ru = group * rows if self.gqa else rows
        self.cmax = triton.cdiv(tiles, self.C)
        self.wmax = self.units * self.cmax
        if grid is None:
            sms = torch.cuda.get_device_properties(device).multi_processor_count if torch.cuda.is_available() else 8
            grid = 2 * sms
        self.P = int(grid)
        self.warps = warps or (8 if self.ru >= 128 else 4)
        self.stages = stages
        i32 = dict(device=device, dtype=torch.int32)
        self.list = torch.zeros((self.units, tiles), **i32)
        self.cnt = torch.zeros((self.units,), **i32)
        self.off = torch.zeros((self.units,), **i32)
        self.items = torch.zeros((self.wmax + 1,), **i32)
        self.wtot = torch.zeros((1,), **i32)
        self.sem = torch.zeros((self.units,), **i32)
        self.lens = torch.zeros((max(units // heads, 1),), **i32)
        self.wm = torch.empty((self.wmax, self.ru), device=device, dtype=torch.float32)
        self.wl = torch.empty((self.wmax, self.ru), device=device, dtype=torch.float32)
        self.wa = torch.empty((self.wmax, self.ru, dim), device=device, dtype=torch.float32)
        self.y = torch.empty((rows, units, dim), device=device, dtype=dtype)
        self.keep = None
        self._ar = torch.arange(tiles, device=device, dtype=torch.int32)
        self._c = torch.arange(self.cmax, device=device, dtype=torch.int32)

    def share_workspace(self, other):
        """Reuse ``other``'s merge workspace / semaphores / output (same configuration; layers run sequentially in
        one stream, so one buffer set serves every layer of a step)."""
        if (other.wmax, other.ru, other.dim, other.units, other.rows, other.uh) != (self.wmax, self.ru, self.dim,
                                                                                   self.units, self.rows, self.uh):
            raise ValueError("incompatible BalancedSparse workspaces")
        self.wm, self.wl, self.wa, self.sem, self.y = other.wm, other.wl, other.wa, other.sem, other.y
        return self

    def pack(self, keep, lens=None):
        """keep ``[units, tiles]`` -> lists, counts, chunk offsets and the unit-major item list (torch ops only; graph
        capturable, static shapes). ``lens`` ``[B]`` per-request lengths (default: all ``tiles * 64``)."""
        if keep.shape != (self.uh, self.tiles):
            raise ValueError("keep map does not match the consumer")
        self.keep = keep.contiguous()
        ku = keep.reshape(self.units, self.group, self.tiles).any(1) if self.gqa else keep
        key = torch.where(ku, self._ar, self._ar + self.tiles)
        self.list.copy_(torch.sort(key, dim=1).values.clamp_max(self.tiles - 1))
        cnt = ku.sum(1, dtype=torch.int32)
        self.cnt.copy_(cnt)
        nu = ((cnt + self.C - 1) // self.C).clamp_min(1)    # k_u = 0: one item, BOS-only output (no NaN / stale)
        off = torch.cumsum(nu, 0, dtype=torch.int32) - nu
        self.off.copy_(off)
        valid = self._c[None, :] < nu[:, None]
        slot = torch.where(valid, off[:, None] + self._c[None, :], self.wmax)
        ids = torch.arange(self.units, device=keep.device, dtype=torch.int32)[:, None] * self.cmax + self._c[None, :]
        self.items.scatter_(0, slot.reshape(-1).long(), ids.reshape(-1))
        self.wtot.copy_(nu.sum(dtype=torch.int32).reshape(1))
        if lens is None:                        # every request spans the K/V length seen at call time
            self.lens.fill_(self.tiles * 64)
            self._deflens, self._lenL = True, None
        else:
            self.lens.copy_(lens)
            self._deflens = False
        return self

    def __call__(self, q, k, v):
        if not q.is_cuda and not INTERPRET:
            lens = self.lens.tolist()
            return sparse_attention_reference(q, k, v, self.keep, self.scale, lens, self.heads).to(q.dtype)
        y = self.y
        L = k.shape[1]
        if getattr(self, "_deflens", False) and self._lenL != L:
            self.lens.fill_(min(L, self.tiles * 64))     # partial last tile: never read past the K/V length
            self._lenL = L
        _balanced[(self.P,)](q, k, v, y, self.keep, self.list, self.cnt, self.off, self.items, self.wtot,
                             torch.minimum(self.lens, torch.full_like(self.lens, L)) if INTERPRET else self.lens,
                             self.sem, self.wm, self.wl, self.wa, self.P, self.cmax, self.tiles,
                             float(self.scale) * LOG2E, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                             v.stride(0), v.stride(1), y.stride(0), y.stride(1), self.keep.stride(0),
                             self.list.stride(0), self.group, self.rows, self.dim, self.C, self.ru, self.gqa,
                             self.masked, self.heads, num_warps=self.warps, num_stages=self.stages)
        return y


def union_inflation(keep, group=4):
    """phi = |union_h K_h| / mean_h |K_h| per KV group (mean over groups with kept tiles)."""
    u, t = keep.shape
    g = keep.reshape(u // group, group, t)
    union = g.any(1).sum(-1).double()
    mean = g.sum(-1).double().mean(-1)
    ok = mean > 0
    return float((union[ok] / mean[ok]).mean()) if bool(ok.any()) else float("nan")


class ChunkPackFA4:
    """Same FA4 consumer as ``FoldedSparse`` (Gate 1.8) with contiguous chunk dealing: copy ``s`` gets the kept
    tiles of rank ``[s ceil(k_u / S), (s + 1) ceil(k_u / S))`` instead of ranks ``s, s + S, ...``; same fused merge
    and exact BOS-0 fold."""

    def __init__(self, units, tiles, splits, scale, device, **kw):
        from experiments import gate1_8_kernels as k8
        self.inner = k8.FoldedSparse(units, tiles, splits, scale, device, **kw)
        self.splits, self.tiles = splits, tiles
        self._ar = torch.arange(tiles, device=device, dtype=torch.int32)

    def pack(self, keep):
        inner = self.inner
        inner.keep = keep
        lists = inner.lists
        cnt = keep.sum(1, dtype=torch.int32)
        per = (cnt + self.splits - 1) // self.splits
        key = torch.where(keep, self._ar, self._ar + self.tiles)
        srt = torch.sort(key, dim=1).values                                  # kept ids first, ascending
        width = lists.width
        for s in range(self.splits):
            lo = per * s
            n = (cnt - lo).clamp(min=0)
            n = torch.minimum(n, per)
            lists.cnt[s, :, 0] = n
            idx = torch.gather(srt, 1, (lo[:, None] + self._ar[None, :width].long()).clamp_max(self.tiles - 1)
                               .to(torch.int64))
            lists.idx[s, :, 0, :] = torch.where(self._ar[None, :width] < n[:, None], idx, 0).clamp_max(
                self.tiles - 1)
        return lists.lists

    def __call__(self, q, k, v):
        return self.inner(q, k, v)


class FlashInferUnion:
    """FlashInfer ``VariableBlockSparseAttentionWrapper`` control (per-KV-head block masks, 32-row query blocks,
    64-key column blocks; the batch is folded into heads). Exact only for maps shared within a KV group (rce_gqa,
    union maps); BOS is folded by keeping tile 0 (documented control semantics). ``plan`` runs on the host and is
    excluded from timing."""

    def __init__(self, units, kv_units, tiles, scale, device, *, rows=32, dim=128):
        import flashinfer
        self.ws = torch.empty(128 << 20, dtype=torch.uint8, device=device)
        self.w = flashinfer.VariableBlockSparseAttentionWrapper(self.ws, backend="auto")
        self.units, self.kv, self.tiles, self.scale, self.rows, self.dim = units, kv_units, tiles, scale, rows, dim

    def pack(self, keep, length):
        g = self.units // self.kv
        km = keep.reshape(self.kv, g, self.tiles).any(1).clone()
        km[:, 0] = True
        mask = km[:, None, :]                                                  # [KV, 1 row block, T col blocks]
        rsz = torch.full((self.kv, 1), self.rows, dtype=torch.int32)
        csz = torch.full((self.kv, self.tiles), 64, dtype=torch.int32)
        csz[:, -1] = length - 64 * (self.tiles - 1)
        self.w.plan(mask.cpu(), rsz, csz, self.units, self.kv, self.dim, q_data_type=torch.bfloat16,
                    sm_scale=self.scale)
        return self

    def __call__(self, q, k, v):
        # q [U_h, R, D] -> [U_h, R, D] (HND); k / v [KV, L, D] (HND)
        o = self.w.run(q, k, v)
        return o.transpose(0, 1)
