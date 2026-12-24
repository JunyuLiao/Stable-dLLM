"""Cross-head tile allocation.

Every head ranks its prefix tiles by the largest probability any row of the block puts on them. A layer-wide budget is
then handed out one tile at a time to the head with the largest *normalized residual*: the prefix mass its worst row
still misses, divided by the square root of the prefix mass that row started with,

    S(r) = max_i  R[i, r] / sqrt(max(R[i, 0], 1e-6)),      R[i, r] = R[i, 0] - (mass of the first r tiles).

``S`` never increases with ``r``, so the greedy hand-out equals taking the global top-K of all ``(head, rank)``
priorities, and it minimizes the largest normalized residual over all splits of the budget under the per-head cap.

:func:`allocate_tiles` runs four Triton stages on the GPU and :func:`allocate_tiles_reference` (FP64) on the CPU. Both
use the same tie rules (lower rank, then lower head; within a head, lower tile), so they are directly comparable.
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

RESIDUAL_FLOOR = 1e-6
"""Lower bound on a row's prefix mass in the normalization."""


def next_pow2(x: int) -> int:
    """Smallest power of two that is at least ``x``."""
    return triton.next_power_of_2(max(int(x), 1))


@dataclass(frozen=True)
class BosInputs:
    """Queries, keys and scale from which the allocator computes token 0's exact probability."""

    q: torch.Tensor
    """``[units, rows, D]``."""
    k: torch.Tensor
    """``[units / queries_per_kv_head, length, D]``."""
    scale: float


class AllocatorWorkspace:
    """Preallocated buffers of :func:`allocate_tiles` for one geometry (required inside CUDA graphs).

    Args:
        units: Heads times 128-row query blocks times batch size.
        columns: Columns of the log-mass tensor (tiles, plus one if BOS has its own column).
        rows: Query rows per unit.
        cap: Per-unit tile cap.
        tiles: Tiles in the returned keep map.
    """

    def __init__(self, units: int, columns: int, rows: int, cap: int, tiles: int, device):
        self.units, self.columns, self.rows, self.cap, self.tiles = units, columns, rows, cap, tiles
        self.sort_width, self.rank_width = next_pow2(columns), next_pow2(max(cap, 1))
        self.sorted = torch.empty((units, self.sort_width), dtype=torch.int64, device=device)
        self.priority = torch.empty((units, self.rank_width), dtype=torch.float32, device=device)
        self.ids = torch.empty((units, self.rank_width), dtype=torch.int32, device=device)
        self.keep = torch.empty((units, tiles), dtype=torch.bool, device=device)
        self.total = torch.empty((units, rows), dtype=torch.float32, device=device)
        self.mandatory = torch.empty((units, rows), dtype=torch.float32, device=device)
        self.bos = torch.zeros((units, rows), dtype=torch.float32, device=device)
        self.scores = torch.empty((units, columns), dtype=torch.int64, device=device)


# ---------------------------------------------------------------------------------------------------------- ranking
@triton.jit(do_not_specialize=["T", "R", "M0", "M1"])
def _normalize_rows(LM, Total, Mandatory, T, R, M0, M1, BT: tl.constexpr, BR: tl.constexpr):
    """Per row: log normalizer over all tiles and the probability of the mandatory columns."""
    unit = tl.program_id(0)
    tile = tl.arange(0, BT)
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    lm = tl.load(LM + (unit * T + tile[:, None]).to(tl.int64) * R + row[None, :],
                 (tile[:, None] < T) & (row[None, :] < R), -float("inf"))
    maximum = tl.max(lm, 0)
    shift = tl.where(maximum == -float("inf"), 0., maximum)
    w = tl.exp(lm - shift[None, :])
    total = tl.sum(w, 0)
    mandatory = tl.sum(tl.where((tile[:, None] >= M0) & (tile[:, None] < M1), w, 0.), 0)
    tl.store(Total + unit * R + row, shift + tl.log(total), row < R)
    tl.store(Mandatory + unit * R + row, tl.where(total > 0, mandatory / total, 1.), row < R)


@triton.jit(do_not_specialize=["T", "R", "M0", "M1"])
def _rank_tiles(LM, Total, Scores, T, R, M0, M1, BT: tl.constexpr, BR: tl.constexpr):
    """Per tile: sort key from the largest row probability; the low bits prefer the lower tile on ties."""
    unit = tl.program_id(0)
    tile = tl.program_id(1) * BT + tl.arange(0, BT)
    row = tl.arange(0, BR)
    total = tl.load(Total + unit * R + row, row < R, -float("inf"))
    shift = tl.where(total == -float("inf"), 0., total)
    lm = tl.load(LM + (unit * T + tile[:, None]).to(tl.int64) * R + row[None, :],
                 (tile[:, None] < T) & (row[None, :] < R), -float("inf"))
    score = tl.max(tl.exp(lm - shift[None, :]), 1)
    order = (score.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (T - 1 - tile).to(tl.int64)
    tl.store(Scores + unit * T + tile, tl.where((tile >= M0) & (tile < M1), -1, order), tile < T)


@triton.jit(do_not_specialize=["T", "R", "M0", "QH", "QR", "KH", "UPK", "SCALE"])
def _move_bos_mass(LM, Total, Mandatory, Scores, Pbos, Q, K, T, R, M0, QH, QR, KH, UPK, SCALE,
             BR: tl.constexpr, D: tl.constexpr):
    """Move token 0's exact probability from tile 0 to the mandatory mass of every row and re-rank tile 0."""
    u = tl.program_id(0)
    rows = tl.arange(0, BR)
    rlive = rows < R
    total = tl.load(Total + u * R + rows, rlive, -float("inf"))
    live = rlive & (total > -float("inf"))
    shift = tl.where(live, total, 0.)
    dim = tl.arange(0, D)
    q = tl.load(Q + u.to(tl.int64) * QH + rows[:, None] * QR + dim[None, :], rlive[:, None], 0.)
    k0 = tl.load(K + (u // UPK).to(tl.int64) * KH + dim)
    l0 = SCALE * tl.sum(q.to(tl.float32) * k0.to(tl.float32)[None, :], 1)
    pbos = tl.where(live, tl.exp(l0 - shift), 0.)
    tl.store(Pbos + u * R + rows, pbos, rlive)
    mand = tl.load(Mandatory + u * R + rows, rlive, 1.)
    tl.store(Mandatory + u * R + rows, mand + pbos, rlive)
    lm0 = tl.load(LM + (u * T).to(tl.int64) * R + rows, rlive, -float("inf"))
    p0 = tl.where(live, tl.maximum(tl.exp(lm0 - shift) - pbos, 0.), 0.)
    key = tl.max(p0, 0)
    order = (key.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (T - 1).to(tl.int64)
    if M0 > 0:
        tl.store(Scores + u * T, order)


@triton.jit(do_not_specialize=["T", "R", "CAP"])
def _prioritize(LM, Total, Mandatory, Scores, Pbos, Sorted, Rmat, Ids, T, R, CAP,
                BT: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr, RB: tl.constexpr, BOS: tl.constexpr):
    """Per unit: sort the tile keys and write the normalized residual before each of the first ``CAP`` ranks (-1 marks
    an invalid rank). No scan is needed because the residuals are already non-increasing."""
    u = tl.program_id(0)
    every = tl.arange(0, BT)
    keys = tl.sort(tl.load(Scores + u.to(tl.int64) * T + every, every < T, -2), descending=True)
    tl.store(Sorted + u.to(tl.int64) * BT + every, keys)
    tl.debug_barrier()
    rank = tl.arange(0, BC)
    top = tl.load(Sorted + u.to(tl.int64) * BT + rank, (rank < CAP) & (rank < BT), -2)
    ok = (rank < CAP) & (top >= 0)
    col = tl.where(ok, T - 1 - (top & 0xFFFFFFFF).to(tl.int32), 0)
    best = tl.full((BC,), -float("inf"), tl.float32)
    for r0 in range(0, R, RB):
        rr = r0 + tl.arange(0, RB)
        rmask = rr < R
        tot = tl.load(Total + u * R + rr, rmask, -float("inf"))
        lv = rmask & (tot > -float("inf"))
        md = tl.load(Mandatory + u * R + rr, rmask, 1.)
        lm = tl.load(LM + (u * T + col[:, None]).to(tl.int64) * R + rr[None, :], ok[:, None] & rmask[None, :],
                     -float("inf"))
        p = tl.where(lv[None, :], tl.exp(lm - tl.where(lv, tot, 0.)[None, :]), 0.)
        if BOS:
            pb = tl.load(Pbos + u * R + rr, rmask, 0.)
            p = tl.where((col == 0)[:, None], tl.maximum(p - pb[None, :], 0.), p)
        before = tl.cumsum(p, 0) - p
        res = tl.where(lv[None, :], 1. - md[None, :] - before, -float("inf"))
        rz = 1. - md
        den = tl.exp2(0.5 * tl.log2(tl.maximum(rz, 1e-6)))
        best = tl.maximum(best, tl.max(res / den[None, :], 1))
    score = tl.maximum(best, 0.)
    tl.store(Rmat + u.to(tl.int64) * BC + rank, tl.where(ok, score, -1.))
    tl.store(Ids + u.to(tl.int64) * BC + rank, col)


# ------------------------------------------------------------------------------------------- global top-K per request
@triton.jit(do_not_specialize=["UB", "CAP", "KTOT", "T", "M0", "M1"])
def _commit_threshold(Rmat, Ids, Keep, UB, CAP, KTOT, T, M0, M1,
                      BC: tl.constexpr, BU: tl.constexpr, BT: tl.constexpr, SORT: tl.constexpr):
    """Keep the ``KTOT`` largest priorities of one request, finding the threshold by a register sort (``SORT``) or a
    31-step search over the float bits."""
    b = tl.program_id(0)
    uu = tl.arange(0, BU)
    rr = tl.arange(0, BC)
    ul = uu < UB
    unit = b * UB + uu
    inb = ul[:, None] & (rr[None, :] < CAP)
    res = tl.load(Rmat + unit.to(tl.int64)[:, None] * BC + rr[None, :], inb, -1.)
    valid = inb & (res >= 0.)
    bits = tl.where(valid, res, 0.).to(tl.int32, bitcast=True)
    hi = tl.where(valid, bits, -1)
    n_valid = tl.sum(tl.sum(valid.to(tl.int32), 1), 0)
    need = tl.minimum(KTOT, n_valid)
    if SORT:
        tie = (BC - 1 - rr[None, :]) * BU + (BU - 1 - uu[:, None])
        key = tl.where(valid, (hi.to(tl.int64) << 32) | tie.to(tl.int64), -1)
        top = tl.sort(tl.reshape(key, [BU * BC]), descending=True)
        pos = tl.arange(0, BU * BC)
        thr = tl.max(tl.where(pos == need - 1, top, -1), 0)
        chosen = valid & (key >= thr) & (need > 0)
    else:
        flat = tl.reshape(hi, [BU * BC])
        lo = tl.zeros([1], tl.int32)
        up = tl.full([1], 0x7F800000, tl.int32)
        for _ in range(31):                                # largest v with count(hi >= v) >= need
            mid = lo + (up - lo + 1) // 2
            take = tl.sum((flat[:, None] >= mid[None, :]).to(tl.int32), 0) >= need
            lo = tl.where(take, mid, lo)
            up = tl.where(take, up, mid - 1)
        v = tl.max(lo, 0)
        gt = valid & (hi > v)
        extra = need - tl.sum(tl.sum(gt.to(tl.int32), 1), 0)
        eq = valid & (hi == v)
        # ties at the threshold: lower rank first, then lower unit (rank-major cumsum)
        eqt = tl.reshape(tl.trans(eq.to(tl.int32)), [BC * BU])
        order = tl.reshape(tl.trans(tl.reshape(tl.cumsum(eqt, 0), [BC, BU])), [BU, BC])
        chosen = (gt | (eq & (order <= extra))) & (need > 0)
    for t0 in range(0, T, BT):
        t = t0 + tl.arange(0, BT)
        tl.store(Keep + unit.to(tl.int64)[:, None] * T + t[None, :], (t[None, :] >= M0) & (t[None, :] < M1),
                 ul[:, None] & (t[None, :] < T))
    tl.debug_barrier()
    tile = tl.load(Ids + unit.to(tl.int64)[:, None] * BC + rr[None, :], chosen, 0)
    tl.store(Keep + unit.to(tl.int64)[:, None] * T + tile, chosen, chosen)


@triton.jit
def _radix_digit(w, cand, remaining, SHIFT: tl.constexpr, BITS: tl.constexpr, N: tl.constexpr):
    """One radix pass: the digit of the ``remaining``-th largest candidate, how many candidates have a larger
    digit, and the candidates that share it."""
    digit = (w >> SHIFT) & ((1 << BITS) - 1)
    hist = tl.histogram(digit, 1 << BITS, mask=cand)
    bins = tl.arange(0, 1 << BITS)
    suffix = tl.sum(hist, 0) - tl.cumsum(hist, 0) + hist             # count(digit >= d)
    d = tl.sum((suffix >= remaining).to(tl.int32), 0) - 1
    above = tl.sum(tl.where(bins > d, hist, 0), 0)
    return d, above, cand & (digit == d)


@triton.jit(do_not_specialize=["UB", "CAP", "KTOT", "T", "M0", "M1"])
def _commit_radix(Rmat, Ids, Keep, UB, CAP, KTOT, T, M0, M1, BC: tl.constexpr, BU: tl.constexpr, BT: tl.constexpr):
    """``_commit_threshold`` with the threshold found by a four-pass radix select (8 / 8 / 8 / 7 bits)."""
    b = tl.program_id(0)
    uu = tl.arange(0, BU)
    rr = tl.arange(0, BC)
    ul = uu < UB
    unit = b * UB + uu
    inb = ul[:, None] & (rr[None, :] < CAP)
    res = tl.load(Rmat + unit.to(tl.int64)[:, None] * BC + rr[None, :], inb, -1.)
    valid = inb & (res >= 0.)
    bits = tl.where(valid, res, 0.).to(tl.int32, bitcast=True)
    hi = tl.where(valid, bits, -1)
    n_valid = tl.sum(tl.sum(valid.to(tl.int32), 1), 0)
    need = tl.minimum(KTOT, n_valid)
    flat = tl.reshape(hi, [BU * BC])
    w = tl.minimum(flat, 0x7F800000)
    cand = flat >= 0
    rem = need
    d3, a3, cand = _radix_digit(w, cand, rem, 23, 8, BU * BC)
    ok = d3 >= 0
    rem = rem - a3
    d2, a2, cand = _radix_digit(w, cand, rem, 15, 8, BU * BC)
    rem = rem - a2
    left = tl.sum(cand.to(tl.int32), 0)
    if left == rem:      # every remaining candidate is needed: the threshold is their minimum
        v = tl.min(tl.where(cand, w, 0x7FFFFFFF), 0)
    else:
        d1, a1, cand = _radix_digit(w, cand, rem, 7, 8, BU * BC)
        rem = rem - a1
        d0, a0, cand = _radix_digit(w, cand, rem, 0, 7, BU * BC)
        v = (d3 << 23) | (d2 << 15) | (d1 << 7) | d0
    v = tl.where(ok & (need > 0), v, 0)
    gt = valid & (hi > v)
    extra = need - tl.sum(tl.sum(gt.to(tl.int32), 1), 0)
    eq = valid & (hi == v)
    # ties at the threshold: lower rank first, then lower unit
    eqi = eq.to(tl.int32)
    col = tl.sum(eqi, 0)
    order = (tl.cumsum(col, 0) - col)[None, :] + tl.cumsum(eqi, 0)
    chosen = (gt | (eq & (order <= extra))) & (need > 0)
    for t0 in range(0, T, BT):
        t = t0 + tl.arange(0, BT)
        tl.store(Keep + unit.to(tl.int64)[:, None] * T + t[None, :], (t[None, :] >= M0) & (t[None, :] < M1),
                 ul[:, None] & (t[None, :] < T))
    tl.debug_barrier()
    tile = tl.load(Ids + unit.to(tl.int64)[:, None] * BC + rr[None, :], chosen, 0)
    tl.store(Keep + unit.to(tl.int64)[:, None] * T + tile, chosen, chosen)


def _commit_topk(work: AllocatorWorkspace, per: int, batch: int, cap: int, total: int, first: int) -> torch.Tensor:
    """The same commit with ``torch.topk``, for geometries beyond the register-sort limit (no host sync)."""
    device, keep = work.keep.device, work.keep
    keep.zero_()
    keep[:, first:] = True
    if cap <= 0:
        return keep
    value = work.priority[:, :cap]
    chosen = _top_keys(value, value >= 0, per, batch, total, work.rank_width)
    ids = work.ids[:, :cap].long()
    keep.scatter_(1, torch.where(chosen, ids, torch.full_like(ids, first)), True)
    return keep


def _top_keys(value, valid, per, batch, total, rank_width):
    """Boolean ``[units, cap]``: the ``total`` largest ``(priority, lower rank, lower unit)`` keys of each request."""
    units, cap = value.shape
    device, bu = value.device, next_pow2(per)
    rank = torch.arange(cap, device=device)[None, :]
    unit = (torch.arange(units, device=device) % per)[:, None]
    bits = value.clamp_min(0).contiguous().view(torch.int32).to(torch.int64)
    key = (bits << 32) | ((rank_width - 1 - rank) * bu + (bu - 1 - unit))
    key = torch.where(valid, key, torch.full_like(key, -(1 << 62))).view(batch, per * cap)
    chosen = torch.zeros((batch, per * cap), dtype=torch.bool, device=device)
    n = min(int(total), per * cap)
    if n > 0:
        chosen.scatter_(1, key.topk(n, dim=1).indices, True)
    return chosen.view(units, cap) & valid


# Fastest commit by (units per request, cap rounded up to a power of two), measured on H100. Every commit selects the same
# set; other shapes use the sort up to 2048 keys, the search up to 4096 keys, and ``torch.topk`` beyond.
_COMMIT = {(16, 64): "radix", (16, 128): "search", (16, 512): "radix",
           (32, 32): "radix", (32, 64): "search", (32, 256): "radix"}
_HAS_RADIX = "mask" in inspect.signature(tl.histogram).parameters           # needs a recent Triton release


def _commit(work, per, batch, cap, total, first, method=None):
    keys = next_pow2(per) * work.rank_width
    if method is None:
        fallback = "sort" if keys <= 2048 else "search" if keys <= 4096 else "topk"
        method = _COMMIT.get((per, work.rank_width), fallback)
        if method == "radix" and not _HAS_RADIX:
            method = fallback
    shape = (work.rank_width, next_pow2(per), min(256, next_pow2(work.tiles)))
    if method == "topk":
        return _commit_topk(work, per, batch, cap, total, first)
    if method == "radix":
        _commit_radix[(batch,)](work.priority, work.ids, work.keep, per, cap, int(total), work.tiles, first, work.tiles,
                                *shape, num_warps=4 if keys <= 2048 else 8 if keys <= 4096 else 16)
    else:
        _commit_threshold[(batch,)](work.priority, work.ids, work.keep, per, cap, int(total), work.tiles, first,
                                    work.tiles, *shape, method == "sort", num_warps=4 if keys <= 1024 else 8)
    return work.keep


# ------------------------------------------------------------------------------------------------------- public entry
def allocate_tiles(log_mass: torch.Tensor, *, first_mandatory: int, per_head: int, cap: int, tiles: int | None = None,
                   batch: int = 1, bos: BosInputs | None = None, workspace: AllocatorWorkspace | None = None,
                   commit: str | None = None) -> torch.Tensor:
    """Select the tiles each head reads.

    Args:
        log_mass: ``[units, columns, rows]`` FP32 log-sum-exp of every row's scores over every tile, natural log.
        first_mandatory: Columns ``>= first_mandatory`` touch the active block and are always kept.
        per_head: Average prefix tiles per unit; each request keeps exactly ``units / batch * per_head`` of them.
        cap: Most prefix tiles one unit may receive.
        tiles: Tiles of the returned map; smaller than ``columns`` when BOS occupies an extra last column.
        batch: Requests, laid out as consecutive groups of units. Each request has its own budget.
        bos: If given, token 0's exact probability is moved from tile 0 to the mandatory mass, so the BOS sink cannot
            make tile 0 look important. The sparse attention adds BOS back exactly.
        workspace: Preallocated buffers; created on the fly if omitted.
        commit: Force one commit path (``"sort"``, ``"search"``, ``"radix"``, ``"topk"``); all give the same map.

    Returns:
        Boolean keep map ``[units, tiles]``.
    """
    units, columns, rows = log_mass.shape
    tiles = columns if tiles is None else tiles
    if log_mass.dtype != torch.float32 or not log_mass.is_contiguous():
        raise ValueError("log_mass must be contiguous FP32")
    if units % batch or columns > 4096 or not 0 <= first_mandatory < tiles <= columns:
        raise ValueError("unsupported allocator geometry")
    cap = max(0, min(cap, first_mandatory))
    total = units // batch * per_head
    if not log_mass.is_cuda:
        return allocate_tiles_reference(log_mass, first_mandatory=first_mandatory, per_head=per_head, cap=cap,
                                        tiles=tiles, batch=batch, bos=bos)
    if first_mandatory == 0:
        return torch.ones((units, tiles), dtype=torch.bool, device=log_mass.device)
    work = workspace or AllocatorWorkspace(units, columns, rows, cap, tiles, log_mass.device)
    _normalize_rows[(units, triton.cdiv(rows, 4))](log_mass, work.total, work.mandatory, columns, rows, first_mandatory,
                                                   columns, next_pow2(columns), 4)
    _rank_tiles[(units, triton.cdiv(columns, 16))](log_mass, work.total, work.scores, columns, rows, first_mandatory,
                                                   columns, 16, next_pow2(rows))
    if bos is not None:
        q, k = bos.q, bos.k
        _move_bos_mass[(units,)](log_mass, work.total, work.mandatory, work.scores, work.bos, q, k, columns, rows,
                                 first_mandatory, q.stride(0), q.stride(1), k.stride(0), units // k.shape[0],
                                 float(bos.scale), next_pow2(rows), q.shape[-1], num_warps=4)
    _prioritize[(units,)](log_mass, work.total, work.mandatory, work.scores, work.bos, work.sorted, work.priority,
                          work.ids, columns, rows, cap, work.sort_width, work.rank_width, next_pow2(rows),
                          4 if rows <= 32 else 8, bos is not None, num_warps=4 if columns <= 256 else 8)
    return _commit(work, units // batch, batch, cap, total, first_mandatory, commit)


# ---------------------------------------------------------------------------------------------------- FP64 reference
def priorities_reference(log_mass: torch.Tensor, first_mandatory: int, cap: int,
                         bos: BosInputs | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Ranked tiles ``[units, cap]`` and their normalized-residual priorities ``[units, cap]`` (FP64 math)."""
    units, columns, rows = log_mass.shape
    if cap <= 0:
        return torch.zeros((units, 0), dtype=torch.int64), log_mass.new_zeros((units, 0))
    lm = log_mass.double()
    total = lm.logsumexp(1, keepdim=True)
    live = total.isfinite()
    p = torch.where(live, (lm - total.masked_fill(~live, 0)).exp(), torch.zeros_like(lm))
    mandatory = p[:, first_mandatory:].sum(1)
    if bos is not None:
        k0 = bos.k[:, 0].float().repeat_interleave(units // bos.k.shape[0], 0)
        logit = bos.scale * (bos.q.float() * k0[:, None, :]).sum(-1)
        p_bos = torch.where(live[:, 0], (logit.double() - total[:, 0].masked_fill(~live[:, 0], 0)).exp(),
                            torch.zeros_like(mandatory))
        mandatory = mandatory + p_bos
        p[:, 0] = (p[:, 0] - p_bos).clamp_min(0)
    order = p.float().amax(-1).contiguous().view(torch.int32).to(torch.int64) << 32
    order = order | torch.arange(columns - 1, -1, -1, device=log_mass.device)           # ties: lower tile
    order[:, first_mandatory:] = -1
    ids = order.topk(cap, dim=1).indices
    ranked = p.gather(1, ids[..., None].expand(-1, -1, rows))
    start = (1 - mandatory)[:, None, :]
    residual = (start - (ranked.cumsum(1) - ranked)).masked_fill(~live, -math.inf)
    score = (residual / start.clamp_min(RESIDUAL_FLOOR).sqrt()).amax(-1)
    return ids, torch.nan_to_num(score, nan=0.).clamp_min(0).float()


def allocate_tiles_reference(log_mass: torch.Tensor, *, first_mandatory: int, per_head: int, cap: int,
                             tiles: int | None = None, batch: int = 1, bos: BosInputs | None = None) -> torch.Tensor:
    """CPU/FP64 reference of :func:`allocate_tiles` with the same keys and tie rules."""
    units, columns, _ = log_mass.shape
    tiles = columns if tiles is None else tiles
    cap, per = max(0, min(cap, first_mandatory)), units // batch
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=log_mass.device)
    keep[:, first_mandatory:] = True
    if cap == 0:
        return keep
    ids, score = priorities_reference(log_mass, first_mandatory, cap, bos)
    chosen = _top_keys(score, torch.ones_like(score, dtype=torch.bool), per, batch, per * per_head, next_pow2(cap))
    keep.scatter_(1, ids, chosen | keep.gather(1, ids))
    return keep
