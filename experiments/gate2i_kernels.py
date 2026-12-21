"""Gate 2I (D-092) kernels: a fully device-driven query-drift refresh (zero CPU-GPU syncs, CUDA-graph capturable).

One refresh check of one layer is the static launch sequence

``kv_drift_masked`` (which KV heads moved?) -> ``fast_lse_predicated`` (rescan only those heads' FP8 keys) ->
``select_principled_predicated`` (re-rank only requests with a moved head) -> ``fold_pack_predicated`` /
``dg_page_lists_predicated`` (rebuild only those requests' FA4 lists) -> the unchanged sparse FA4 consumer.

Every program of an inactive KV head or request returns after one flag load, so its cached log masses, reference
queries, keep map and FA4 lists stay valid in place. A request is active when any of its KV heads is
(``ReqActive[b] = any(Active[b * NKV : (b + 1) * NKV])``, evaluated inside each launch, so no reset launch or atomic is
needed). The selection launches call the frozen kernels themselves (``g7._normalize_v2``, ``g7._rank_v2``,
``k9._bos_fix``, ``k13._principled_tail``, ``k3._radix_commit`` / ``k10._floor_commit``, ``k8._fold_pack``,
``gate3_dg_consumer._dg_page_lists_resident``) behind that early return, so active requests are bitwise identical to
``k3.select_principled_fast`` + pack by construction (checked on the GPU in Stage 1).

Reference-query consistency (corrects Gate 2H). Cached log masses of a KV head are only comparable with a BOS term
computed at the SAME query, i.e. the head's reference query ``q_ref`` (its query at its last rescan). Gate 2H instead
(a) re-applied the BOS phantom subtraction to already-corrected cached rows of inactive heads on DiffusionGemma and
(b) used the current query for the BOS term of inactive heads on SDAR / LLaDA. Here selection always reads ``q_ref``
(equal to the current query for the heads just rescanned) and ``dg_bos_phantom_predicated`` touches active heads only.

All frozen kernels are imported read-only. Every operator has a plain-torch CPU path used by ``tests/test_gate2i.py``.
"""
from __future__ import annotations

import copy
import math

import torch
import triton
import triton.language as tl

from experiments import gate1_7_dllm_kernels as g7
from experiments import gate1_8_kernels as k8
from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10
from experiments import gate1_13_kernels as k13
from experiments import gate2h_kernels as kh
from experiments import gate3_kernels as k3
from experiments.gate3_dg_consumer import _dg_page_lists_resident

_pow2 = k13._pow2


# ================================================================================================ masked query drift
def drift_masked_reference(q, q_ref, key_std, scale, row_mask=None, kv_heads=None):
    """Plain-torch per-KV-head drift ``[KV]`` in nats: the mean over query heads and still-masked rows of
    ``scale * ||(q - q_ref) * key_std||_2``. ``row_mask`` ``[B, R]`` (or ``[R]``) bool; a request whose mask is empty
    uses all of its rows (the Gate 2H rule)."""
    units, rows, dim = q.shape
    kv = key_std.shape[0] if kv_heads is None else kv_heads
    group = units // kv
    d = (q.float() - q_ref.float().reshape(units, rows, dim)).view(kv, group, rows, dim)
    per_row = ((d * key_std.float()[:, None, None, :]).pow(2).sum(-1).sqrt() * float(scale))      # [KV, G, R]
    if row_mask is None:
        return per_row.mean((1, 2))
    m = row_mask.bool().view(-1, rows)
    m = torch.where(m.any(1, keepdim=True), m, torch.ones_like(m)).repeat_interleave(kv // m.shape[0], 0)
    w = m.float()[:, None, :]
    return (per_row * w).sum((1, 2)) / (group * w.sum((1, 2)))


@triton.jit(do_not_specialize=["SCALE", "QH", "QR", "RH", "RR", "CS", "NR", "COOL", "RM"])
def _kv_drift_masked(Q, QRef, KeyStd, RowMask, TauKV, Since, Active, DriftOut, SCALE, QH, QR, RH, RR, CS, NR, COOL, RM,
                     NKV: tl.constexpr, GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
                     UPDATE_REF: tl.constexpr):
    """One program per KV head (32-row blocks): masked-row mean drift, predicate, cooldown counter and, for a head
    that fires, the in-place reference-query update."""
    kvh = tl.program_id(0)
    req = kvh // NKV
    rows = tl.arange(0, R)
    dim = tl.arange(0, D)
    live = rows < NR
    m = live & (tl.load(RowMask + req * RM + rows, live, 0) != 0)
    n = tl.sum(m.to(tl.int32), 0)
    m = tl.where(n > 0, m, live)
    n = tl.where(n > 0, n, tl.sum(live.to(tl.int32), 0))
    ks = tl.load(KeyStd + kvh * CS + dim)[None, :]
    total = 0.0
    for g in range(0, GROUP):
        head = (kvh * GROUP + g).to(tl.int64)
        q = tl.load(Q + head * QH + rows[:, None] * QR + dim[None, :], live[:, None], 0.).to(tl.float32)
        r = tl.load(QRef + head * RH + rows[:, None] * RR + dim[None, :], live[:, None], 0.).to(tl.float32)
        v = (q - r) * ks
        total += tl.sum(tl.where(m, tl.sqrt(tl.sum(v * v, 1)), 0.), 0)
    drift = total * SCALE / (GROUP * n)
    since = tl.load(Since + kvh) + 1
    act = (drift > tl.load(TauKV + kvh)) & (since >= COOL)
    tl.store(DriftOut + kvh, drift)
    tl.store(Active + kvh, act.to(tl.int8))
    tl.store(Since + kvh, tl.where(act, 0, since))
    if UPDATE_REF:
        if act:
            for g in range(0, GROUP):
                head = (kvh * GROUP + g).to(tl.int64)
                q = tl.load(Q + head * QH + rows[:, None] * QR + dim[None, :], live[:, None], 0.)
                tl.store(QRef + head * RH + rows[:, None] * RR + dim[None, :], q, live[:, None])


@triton.jit(do_not_specialize=["SCALE", "QH", "QR", "RH", "RR", "CS", "NR"])
def _kv_drift_blocks(Q, QRef, KeyStd, RowMask, Partial, SCALE, QH, QR, RH, RR, CS, NR, NB,
                     GROUP: tl.constexpr, BR: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    """DiffusionGemma (2 KV heads, 8 x 256 rows, D = 512): masked and all-row drift sums of one (KV head, query head,
    row block). Each program stores its own slot (no atomics), so the finalize sum order is fixed."""
    kvh, blk = tl.program_id(0), tl.program_id(1)
    g, rb = blk // NB, blk % NB
    head = (kvh * GROUP + g).to(tl.int64)
    rows = rb * BR + tl.arange(0, BR)
    live = rows < NR
    m = live & (tl.load(RowMask + rows, live, 0) != 0)
    acc = tl.zeros((BR,), tl.float32)
    for c in tl.static_range(D // BD):
        dim = c * BD + tl.arange(0, BD)
        q = tl.load(Q + head * QH + rows[:, None] * QR + dim[None, :], live[:, None], 0.).to(tl.float32)
        r = tl.load(QRef + head * RH + rows[:, None] * RR + dim[None, :], live[:, None], 0.).to(tl.float32)
        v = (q - r) * tl.load(KeyStd + kvh * CS + dim)[None, :]
        acc += tl.sum(v * v, 1)
    d = tl.sqrt(acc) * SCALE
    slot = (kvh * tl.num_programs(1) + blk) * 2
    tl.store(Partial + slot, tl.sum(tl.where(m, d, 0.), 0))
    tl.store(Partial + slot + 1, tl.sum(tl.where(live, d, 0.), 0))


@triton.jit(do_not_specialize=["NR", "COOL"])
def _kv_drift_finalize(Partial, RowMask, TauKV, Since, Active, DriftOut, NR, COOL,
                       GROUP: tl.constexpr, NBLK: tl.constexpr, R: tl.constexpr):
    kvh = tl.program_id(0)
    rows = tl.arange(0, R)
    live = rows < NR
    n = tl.sum((live & (tl.load(RowMask + rows, live, 0) != 0)).to(tl.int32), 0)
    slot = kvh * NBLK + tl.arange(0, NBLK)
    sm = tl.sum(tl.load(Partial + slot * 2), 0)
    sa = tl.sum(tl.load(Partial + slot * 2 + 1), 0)
    drift = tl.where(n > 0, sm / (GROUP * tl.maximum(n, 1)), sa / (GROUP * tl.maximum(NR, 1)))
    since = tl.load(Since + kvh) + 1
    act = (drift > tl.load(TauKV + kvh)) & (since >= COOL)
    tl.store(DriftOut + kvh, drift)
    tl.store(Active + kvh, act.to(tl.int8))
    tl.store(Since + kvh, tl.where(act, 0, since))


@triton.jit(do_not_specialize=["QH", "QR", "RH", "RR", "NR", "NB"])
def _qref_update(Q, QRef, Active, QH, QR, RH, RR, NR, NB, GROUP: tl.constexpr, BR: tl.constexpr, D: tl.constexpr):
    kvh, blk = tl.program_id(0), tl.program_id(1)
    if tl.load(Active + kvh) == 0:
        return
    head = (kvh * GROUP + blk // NB).to(tl.int64)
    rows = (blk % NB) * BR + tl.arange(0, BR)
    live = rows < NR
    dim = tl.arange(0, D)
    q = tl.load(Q + head * QH + rows[:, None] * QR + dim[None, :], live[:, None], 0.)
    tl.store(QRef + head * RH + rows[:, None] * RR + dim[None, :], q, live[:, None])


class DriftState:
    """Per-layer device state of the drift predicate: ``tau`` (one universal value per KV head slot; a device tensor so
    a recorded activity trace can be replayed inside a static CUDA graph), the calls since each head's last rescan,
    activity flags and drift read-out."""

    def __init__(self, kv, tau, device):
        self.tau = torch.full((kv,), float(tau), dtype=torch.float32, device=device)
        self.since = torch.zeros((kv,), dtype=torch.int32, device=device)
        self.active = torch.zeros((kv,), dtype=torch.int8, device=device)
        self.drift = torch.zeros((kv,), dtype=torch.float32, device=device)
        self.partial = torch.zeros((kv, 256, 2), dtype=torch.float32, device=device)

    def anchor(self):
        """A full rescan of every head happened at this call."""
        self.since.zero_()
        return self


def kv_drift_masked(q, q_ref, key_std, row_mask, scale, state, *, nkv_per_req, cool=1, update_ref=True):
    """Drift check of one layer. ``q`` / ``q_ref`` ``[U, R, D]`` (any row / head strides), ``key_std`` ``[KV, D]``,
    ``row_mask`` ``[B, R]`` int8 / uint8 / bool (1 = still masked). Writes ``state.drift / active / since``; heads that
    fire get ``q_ref <- q`` when ``update_ref``. Zero prefix KV reads."""
    units, rows, dim = q.shape
    kv = key_std.shape[0]
    group = units // kv
    batch = kv // nkv_per_req
    assert units == kv * group and kv == batch * nkv_per_req and row_mask.numel() == batch * rows
    if not q.is_cuda:
        d = drift_masked_reference(q, q_ref, key_std, scale, row_mask.view(batch, rows))
        state.drift.copy_(d)
        since = state.since + 1
        act = (d > state.tau) & (since >= int(cool))
        state.active.copy_(act.to(torch.int8))
        state.since.copy_(torch.where(act, torch.zeros_like(since), since))
        if update_ref:
            h = act.repeat_interleave(group)
            q_ref[h] = q[h].to(q_ref.dtype)
        return state
    rm = row_mask.view(batch, rows)
    if rm.dtype == torch.bool:
        rm = rm.view(torch.uint8)
    if rows <= 32 and dim <= 128:
        _kv_drift_masked[(kv,)](q, q_ref, key_std, rm, state.tau, state.since, state.active, state.drift, float(scale),
                                q.stride(0), q.stride(1), q_ref.stride(0), q_ref.stride(1), key_std.stride(0), rows,
                                int(cool), rm.stride(0), nkv_per_req, group, _pow2(rows), dim, bool(update_ref),
                                num_warps=4)
        return state
    assert batch == 1 and rows <= 256
    br = 16
    nb = triton.cdiv(rows, br)
    nblk = group * nb
    assert nblk <= 256
    _kv_drift_blocks[(kv, nblk)](q, q_ref, key_std, rm, state.partial, float(scale), q.stride(0), q.stride(1),
                                 q_ref.stride(0), q_ref.stride(1), key_std.stride(0), rows, nb, group, br, dim,
                                 128, num_warps=4)
    if nblk == _pow2(nblk):
        _kv_drift_finalize[(kv,)](state.partial, rm, state.tau, state.since, state.active, state.drift, rows,
                                  int(cool), group, nblk, 256, num_warps=1)
    else:                                                          # partial canvas: torch finalize (same sums)
        p = state.partial.view(-1)[:kv * nblk * 2].view(kv, nblk, 2).sum(1)
        n = (rm != 0).sum()
        d = torch.where(n > 0, p[:, 0] / (group * n.clamp_min(1)), p[:, 1] / (group * rows))
        since = state.since + 1
        act = (d > state.tau) & (since >= int(cool))
        state.drift.copy_(d)
        state.active.copy_(act.to(torch.int8))
        state.since.copy_(torch.where(act, 0, since))
    if update_ref:
        _qref_update[(kv, nblk)](q, q_ref, state.active, q.stride(0), q.stride(1), q_ref.stride(0), q_ref.stride(1),
                                 rows, nb, group, br, dim, num_warps=4)
    return state


# ================================================================================================ key statistics
@triton.jit(do_not_specialize=["START", "STOP", "N1", "KP", "KH", "KT"])
def _key_std_extend(K, Table, SumK, SumK2, Std, START, STOP, N1, KP, KH, KT, D: tl.constexpr, BK: tl.constexpr,
                    PS: tl.constexpr, PAGED: tl.constexpr):
    kvh = tl.program_id(0)
    dim = tl.program_id(1) * 128 + tl.arange(0, 128)
    s1 = tl.load(SumK + kvh * D + dim)
    s2 = tl.load(SumK2 + kvh * D + dim)
    for t0 in range(START, STOP, BK):
        t = t0 + tl.arange(0, BK)
        ok = t < STOP
        if PAGED:
            off = tl.load(Table + t // PS, ok, 0).to(tl.int64) * KP + kvh * KH + (t % PS).to(tl.int64) * KT
        else:
            off = kvh.to(tl.int64) * KH + t.to(tl.int64) * KT
        x = tl.load(K + off[:, None] + dim[None, :], ok[:, None], 0.).to(tl.float64)
        s1 += tl.sum(x, 0)
        s2 += tl.sum(x * x, 0)
    tl.store(SumK + kvh * D + dim, s1)
    tl.store(SumK2 + kvh * D + dim, s2)
    mean = s1 / N1
    var = (s2 / N1 - mean * mean).to(tl.float32)
    tl.store(Std + kvh * D + dim, tl.sqrt(tl.maximum(var, 0.)))


class KeyStd:
    """Running per-channel standard deviation of a layer's committed prefix keys (``O(D)`` state, updated once per
    commit in one launch; the FP64 sums of ``gate2h_kernels.PrefixKeyStats``)."""

    def __init__(self, kv, dim, device):
        self.kv, self.dim, self.n = kv, dim, 0
        self.sum_k = torch.zeros((kv, dim), dtype=torch.float64, device=device)
        self.sum_k2 = torch.zeros((kv, dim), dtype=torch.float64, device=device)
        self.std = torch.ones((kv, dim), dtype=torch.float32, device=device)

    def extend(self, k, start, stop, *, table=None, count=True):
        """Add keys ``[start, stop)``. ``k`` ``[KV, L, D]`` (strided) or the paged cache ``[P, KV, PS, *]``."""
        if stop <= start:
            return self
        n1 = self.n + stop - start
        if not self.std.is_cuda:
            assert table is None
            x = k[:, start:stop].double()
            self.sum_k += x.sum(1)
            self.sum_k2 += (x * x).sum(1)
            mean = self.sum_k / n1
            self.std.copy_((self.sum_k2 / n1 - mean * mean).clamp_min(0).sqrt().float())
        else:
            paged = table is not None
            kp, kh, kt = (k.stride(0), k.stride(1), k.stride(2)) if paged else (0, k.stride(0), k.stride(1))
            _key_std_extend[(self.kv, self.dim // 128)](
                k, table if paged else self.sum_k, self.sum_k, self.sum_k2, self.std, start, stop, n1, kp, kh, kt,
                self.dim, 32, k.shape[2] if paged else 1, paged, num_warps=4)
        if count:
            self.n = n1
        return self


# ================================================================================================ predicated selection
@triton.jit
def _any_active(Active, req, NKV: tl.constexpr):
    return tl.max(tl.load(Active + req * NKV + tl.arange(0, NKV)), 0) != 0


@triton.jit(do_not_specialize=["T", "R", "M0", "M1", "PER"])
def _normalize_act(LM, Total, Mandatory, Active, T, R, M0, M1, PER, NKV: tl.constexpr, BT: tl.constexpr,
                   BR: tl.constexpr):
    if _any_active(Active, tl.program_id(0) // PER, NKV):
        g7._normalize_v2(LM, Total, Mandatory, T, R, M0, M1, BT, BR)


@triton.jit(do_not_specialize=["T", "R", "M0", "M1", "PER"])
def _rank_act(LM, Total, Scores, Active, T, R, M0, M1, PER, NKV: tl.constexpr, BT: tl.constexpr, BR: tl.constexpr):
    if _any_active(Active, tl.program_id(0) // PER, NKV):
        g7._rank_v2(LM, Total, Scores, T, R, M0, M1, BT, BR)


@triton.jit(do_not_specialize=["T", "R", "M0", "QH", "QR", "KH", "UPK", "SCALE", "PER"])
def _bos_fix_act(LM, Total, Mandatory, Scores, Pbos, Q, K, Active, T, R, M0, QH, QR, KH, UPK, SCALE, PER,
                 NKV: tl.constexpr, BR: tl.constexpr, D: tl.constexpr):
    if _any_active(Active, tl.program_id(0) // PER, NKV):
        k9._bos_fix(LM, Total, Mandatory, Scores, Pbos, Q, K, T, R, M0, QH, QR, KH, UPK, SCALE, BR, D)


@triton.jit(do_not_specialize=["T", "R", "CAP", "FLOOR", "BETA", "CREL", "TAU", "PER"])
def _tail_act(LM, Total, Mandatory, Scores, Pbos, Sorted, Rmat, Ids, Active, T, R, CAP, FLOOR, BETA, CREL, TAU, PER,
              NKV: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr, RB: tl.constexpr,
              BOS: tl.constexpr, MODE: tl.constexpr, QC: tl.constexpr):
    if _any_active(Active, tl.program_id(0) // PER, NKV):
        k13._principled_tail(LM, Total, Mandatory, Scores, Pbos, Sorted, Rmat, Ids, T, R, CAP, FLOOR, BETA, CREL, TAU,
                             BT, BC, BR, RB, BOS, MODE, QC)


@triton.jit(do_not_specialize=["UB", "CAP", "KTOT", "T", "M0", "M1"])
def _radix_commit_act(Rmat, Ids, Keep, Active, UB, CAP, KTOT, T, M0, M1, NKV: tl.constexpr, BC: tl.constexpr,
                      BU: tl.constexpr, BT: tl.constexpr):
    if _any_active(Active, tl.program_id(0), NKV):
        k3._radix_commit(Rmat, Ids, Keep, UB, CAP, KTOT, T, M0, M1, BC, BU, BT)


@triton.jit(do_not_specialize=["UB", "CAP", "KTOT", "T", "M0", "M1", "SB"])
def _floor_commit_act(Rmat, Ids, Sorted, Keep, Active, UB, CAP, KTOT, T, M0, M1, SB, NKV: tl.constexpr,
                      BC: tl.constexpr, BU: tl.constexpr, BT: tl.constexpr, SORT: tl.constexpr):
    if _any_active(Active, tl.program_id(0), NKV):
        k10._floor_commit(Rmat, Ids, Sorted, Keep, UB, CAP, KTOT, T, M0, M1, -1, 0, SB, BC, BU, BT, SORT, False)


def with_keep(work, keep):
    """A view of the scratch ``FloorWorkspace`` whose keep map is the layer's own persistent buffer."""
    w = copy.copy(work)
    w.keep = keep
    return w


def select_principled_predicated(log_mass, mandatory_cols, cap, total, *, active, nkv_per_req, tiles, mandatory_tiles,
                                 workspace, form="r1_geo_row", batch=1, bos=False, q=None, k=None, scale=1.,
                                 units_per_kv=4, floor=0, rank_block=64):
    """``k3.select_principled_fast`` with a device-side request early exit. ``active`` ``[batch * nkv_per_req]`` int8;
    requests without an active KV head keep their rows of ``workspace.keep`` (and their scratch) untouched, active
    requests get the frozen keep map bit for bit (same commit path the frozen dispatch picks for the geometry).

    ``q`` must hold the query every row of ``log_mass`` was computed with (``q_ref`` under a partial refresh)."""
    units, width, rows = log_mass.shape
    if form != "r1_geo_row" or int(floor) != 0:
        raise ValueError("Gate 2I predicates the adopted r1_geo_row zero-floor allocator only")
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if units % batch or mandatory_cols.stop != width or width > 4096 or active.numel() != batch * nkv_per_req:
        raise ValueError("Unsupported principled geometry")
    per = units // batch
    cap = max(0, min(cap, width - len(mandatory_cols)))
    work = workspace
    assert work.keep.shape == (units, tiles)
    if not log_mass.is_cuda:
        ref = k3.select_principled_fast(log_mass, mandatory_cols, cap, total, form=form, tiles=tiles,
                                        mandatory_tiles=mandatory_tiles, batch=batch, bos=bos, q=q, k=k, scale=scale,
                                        units_per_kv=units_per_kv, floor=floor)
        a = active.view(batch, nkv_per_req).ne(0).any(1).repeat_interleave(per)
        work.keep[a] = ref[a]
        return work.keep
    assert work.bc == _pow2(max(cap, 1))
    m0, m1 = mandatory_cols.start, mandatory_cols.stop
    act = active
    _normalize_act[(units, triton.cdiv(rows, 4))](log_mass, work.total, work.mand, act, width, rows, m0, m1, per,
                                                  nkv_per_req, _pow2(width), 4)
    _rank_act[(units, triton.cdiv(width, rank_block))](log_mass, work.total, work.scores, act, width, rows, m0, m1,
                                                       per, nkv_per_req, rank_block, _pow2(rows))
    if bos:
        _bos_fix_act[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, q, k, act, width, rows, m0,
                               q.stride(0), q.stride(1), k.stride(0), units_per_kv, float(scale), per, nkv_per_req,
                               _pow2(rows), q.shape[-1], num_warps=4)
    mode, qc, beta, crel, tau = k13._tail_args(form)
    _tail_act[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, work.sorted, work.rmat, work.ids, act,
                        width, rows, cap, 0, beta, crel, tau, per, nkv_per_req, work.bw, work.bc, _pow2(rows),
                        4 if rows <= 32 else 8, bos, mode, qc, num_warps=4 if width <= 256 else 8)
    n = _pow2(per) * work.bc
    commit = k3.dispatch(per, work.bc, batch, form, floor)
    if commit == "radix" or n > 4096:                    # > 4096: the frozen torch top-k path; radix = the same set
        warps = k3.FAST_CFG.get((per, work.bc, batch), {}).get("warps") or (4 if n <= 2048 else 8 if n <= 4096 else 16)
        _radix_commit_act[(batch,)](work.rmat, work.ids, work.keep, act, per, cap, int(total), tiles,
                                    mandatory_tiles.start, mandatory_tiles.stop, nkv_per_req, work.bc, _pow2(per),
                                    min(256, _pow2(tiles)), num_warps=warps)
        return work.keep
    sort = False if commit == "search" else n <= k10.SORT_LIMIT
    _floor_commit_act[(batch,)](work.rmat, work.ids, work.sorted, work.keep, act, per, cap, int(total), tiles,
                                mandatory_tiles.start, mandatory_tiles.stop, work.bw, nkv_per_req, work.bc, _pow2(per),
                                min(256, _pow2(tiles)), bool(sort), num_warps=4 if n <= 1024 else 8)
    return work.keep


# ================================================================================================ predicated packs
@triton.jit(do_not_specialize=["T", "S", "H", "W", "PER"])
def _fold_pack_act(Keep, Cnt, Idx, Active, T, S, H, W, PER, NKV: tl.constexpr, BT: tl.constexpr):
    if _any_active(Active, tl.program_id(0) // PER, NKV):
        k8._fold_pack(Keep, Cnt, Idx, T, S, H, W, BT)


def fold_pack_predicated(lists, keep, active, nkv_per_req, units_per_req):
    """``FoldLists.pack`` for the requests with an active KV head only; other requests keep their FA4 lists."""
    units, tiles = keep.shape
    if units != lists.batch * lists.heads or tiles != lists.tiles or not keep.is_contiguous():
        raise ValueError("Keep map does not match the preallocated fold lists")
    if not keep.is_cuda:
        a = active.view(-1, nkv_per_req).ne(0).any(1)
        for u in range(units):
            if not bool(a[u // units_per_req]):
                continue
            b, h = divmod(u, lists.heads)
            kept = torch.nonzero(keep[u]).flatten().to(torch.int32)
            for s in range(lists.splits):
                part = kept[s::lists.splits]
                lists.cnt.view(-1, lists.heads)[b * lists.splits + s, h] = part.numel()
                lists.idx.view(-1, lists.heads, lists.width)[b * lists.splits + s, h, :part.numel()] = part
        return lists.lists
    _fold_pack_act[(units,)](keep, lists.cnt, lists.idx, active, tiles, lists.splits, lists.heads, lists.width,
                             units_per_req, nkv_per_req, min(1024, _pow2(tiles)), num_warps=4)
    return lists.lists


@triton.jit(do_not_specialize=["KS", "TILES", "L", "WIDTH"])
def _dg_page_lists_act(KEEP, KS, TABLE, PAGES, LENS, BOSK, Active, TILES, L, WIDTH, H: tl.constexpr, QB: tl.constexpr,
                       HK: tl.constexpr, PS: tl.constexpr, SUBPS: tl.constexpr, COMBINED: tl.constexpr,
                       SINGLE: tl.constexpr, BT: tl.constexpr):
    if _any_active(Active, 0, HK):
        _dg_page_lists_resident(KEEP, KS, TABLE, PAGES, LENS, BOSK, TILES, L, WIDTH, H, QB, HK, PS, SUBPS, COMBINED,
                                SINGLE, BT)


def dg_page_lists_predicated(resident, index, keep, active, cache, table, length, n, splits, fold=True):
    """``ResidentPagedFA4.refresh`` when a KV head is active; otherwise the resident page lists stay as they are."""
    b = resident.bind(cache)
    st = resident.layer(index, b["subps"])
    units, tiles = keep.shape
    qb = -(-n // 128)
    assert units == 16 * qb and tiles == -(-length // 64) and keep.is_contiguous()
    _dg_page_lists_act[(units,)](keep, keep.stride(0), table, st.pages, st.lengths, st.bosk, active, tiles, length,
                                 st.pages.shape[1], 16, qb, cache.shape[1], b["ps"], b["subps"], b["combined"],
                                 b["single"], 1024, num_warps=4)
    st.geometry = (n, qb, length, int(splits), bool(fold))
    return st


# ================================================================================================ DG BOS phantom
@triton.jit(do_not_specialize=["N", "W", "QH", "QR", "KP", "KH", "SCALE"])
def _dg_bos_phantom_act(Ext, Q, K, Table, Active, N, W, QH, QR, KP, KH, SCALE, QB, GROUP: tl.constexpr,
                        D: tl.constexpr):
    """Unit ``u = head * QB + qtile``: move token 0's exact mass from column 0 into the phantom column ``W``."""
    u = tl.program_id(0)
    head, qt = u // QB, u % QB
    kvh = head // GROUP
    if tl.load(Active + kvh) == 0:
        return
    rows = tl.arange(0, 128)
    tok = qt * 128 + rows
    live = tok < N
    page = tl.load(Table).to(tl.int64)
    bos = tl.zeros((128,), tl.float32)
    for c in tl.static_range(D // 128):
        dim = c * 128 + tl.arange(0, 128)
        q = tl.load(Q + head.to(tl.int64) * QH + tok.to(tl.int64)[:, None] * QR + dim[None, :], live[:, None], 0.)
        k0 = tl.load(K + page * KP + kvh * KH + dim)
        bos += tl.sum(q.to(tl.float32) * k0.to(tl.float32)[None, :], 1)
    bos = tl.where(live, bos * SCALE, -float("inf"))
    e0 = Ext + u.to(tl.int64) * (W + 1) * 128 + rows
    a = tl.load(e0)
    ok = a > -float("inf")
    b = tl.minimum(bos, a)
    ratio = tl.where(ok, tl.exp(b - tl.where(ok, a, 0.)), 0.)
    tl.store(e0 + W * 128, tl.where(ok, b, a))
    tl.store(e0, tl.where(ok, a + tl.log(1. - tl.minimum(ratio, 1. - 9.5367431640625e-07)), a))


def dg_bos_phantom_predicated(ext, tiles, q, k0, active, *, cache=None, table=None, scale=1.):
    """``k11.bos_phantom_inplace`` for the units of active KV heads only. ``ext`` ``[16 * qb, tiles + 1, 128]`` whose
    active rows were just rewritten by ``dg_fast_lse_predicated`` (raw), inactive rows already carry the correction."""
    from experiments import gate1_11_kernels as k11
    heads, n, dim = q.shape
    qb = (n + 127) // 128
    kv = active.numel()
    if not ext.is_cuda:
        bos = torch.full((heads, qb * 128), -float("inf"), device=q.device)
        bos[:, :n] = torch.einsum("hrd,hd->hr", q.float(), k0.float().repeat_interleave(heads // kv, 0)) * scale
        new = k11.bos_phantom_inplace(ext.clone(), tiles, bos.view(heads * qb, 128))
        u = active.ne(0).repeat_interleave(heads // kv * qb)
        ext[u] = new[u]
        return ext
    _dg_bos_phantom_act[(heads * qb,)](ext, q, cache, table, active, n, tiles, q.stride(0), q.stride(1),
                                       cache.stride(0), cache.stride(1), float(scale), qb, heads // kv, dim,
                                       num_warps=4)
    return ext


# ================================================================================================ assembled layer steps
class DriftRefresh32:
    """Static state and launch chain of the drift refresh for a ``b = 32`` geometry (SDAR / LLaDA, any batch).

    ``anchor(l, ...)`` = full discovery of every request (the frozen kernels, first sparse step of a block);
    ``step(l, ...)`` = the predicated chain. Both end with the layer's FA4 lists valid for ``consumer(l)``."""

    def __init__(self, layers, batch, heads, kv_heads, tiles, m0, plan, scale, tau, *, cool=1, device="cuda",
                 rows=32, dim=128, dtype=torch.bfloat16):
        self.batch, self.heads, self.nkv, self.tiles, self.m0 = batch, heads, kv_heads, tiles, m0
        self.units, self.kv = batch * heads, batch * kv_heads
        self.arm, self.quota, self.cap, self.floor = plan
        self.total, self.scale, self.cool, self.must = heads * self.quota, scale, cool, range(m0, tiles)
        self.lm = [torch.zeros((self.units, tiles, rows), dtype=torch.float32, device=device) for _ in range(layers)]
        self.q_ref = [torch.zeros((self.units, rows, dim), dtype=dtype, device=device) for _ in range(layers)]
        self.keep = [torch.ones((self.units, tiles), dtype=torch.bool, device=device) for _ in range(layers)]
        self.state = [DriftState(self.kv, tau, device) for _ in range(layers)]
        self.work = k10.FloorWorkspace(self.units, tiles, rows, self.cap, tiles, device)
        self.fine = kh.predicated_lse_launch(self.kv, tiles) if device != "cpu" else None
        self.sel = dict(form=self.arm.rank, tiles=tiles, mandatory_tiles=self.must, batch=batch, bos=self.arm.bos,
                        scale=scale, units_per_kv=heads // kv_heads, floor=self.floor)

    def anchor(self, l, q, k, f8, length, lists=None, hold=None):
        k3.fast_lse(q, k, f8.buf, f8.chan, self.scale, self.m0, length, out=self.lm[l])
        self.q_ref[l].copy_(q)
        k3.select_principled_fast(self.lm[l], self.must, self.cap, self.total, q=self.q_ref[l], k=k,
                                  workspace=with_keep(self.work, self.keep[l]), **self.sel)
        self.state[l].anchor()
        if lists is not None:
            lists.pack(self.keep[l] if hold is None else hold)
        return self.keep[l]

    def step(self, l, q, k, f8, key_std, row_mask, length, lists=None, hold=None):
        """``hold``: a fixed keep map packed instead of the selected one (timing arms share one consumer load)."""
        st = self.state[l]
        kv_drift_masked(q, self.q_ref[l], key_std, row_mask, self.scale, st, nkv_per_req=self.nkv, cool=self.cool)
        kh.fast_lse_predicated(q, k, f8.buf, f8.chan, st.active, self.scale, self.m0, length, out=self.lm[l],
                               cfg=self.fine)
        select_principled_predicated(self.lm[l], self.must, self.cap, self.total, active=st.active,
                                     nkv_per_req=self.nkv, q=self.q_ref[l], k=k,
                                     workspace=with_keep(self.work, self.keep[l]), **self.sel)
        if lists is not None:
            fold_pack_predicated(lists, self.keep[l] if hold is None else hold, st.active, self.nkv, self.heads)
        return self.keep[l]


def dg_drift_step(q, cache, table, f8, key_std, row_mask, m0, length, plan, st, lm, q_ref, keep, work, *, cool=1):
    """The predicated chain of one DiffusionGemma GLOBAL layer (selection only; pack with
    ``dg_page_lists_predicated``). ``lm`` ``[16 * qb, tiles + 1, 128]``."""
    arm, quota, cap, floor = plan
    tiles = keep.shape[1]
    kv_drift_masked(q, q_ref, key_std, row_mask, 1., st, nkv_per_req=2, cool=cool)
    kh.dg_fast_lse_predicated(q, cache, table, f8.buf, f8.chan, st.active, m0, length, out=lm, qh=q.stride(0),
                              qr=q.stride(1))
    dg_bos_phantom_predicated(lm, tiles, q, None, st.active, cache=cache, table=table)
    return select_principled_predicated(lm, range(m0, tiles + 1), cap, lm.shape[0] * quota, active=st.active,
                                        nkv_per_req=2, form=arm.rank, tiles=tiles, mandatory_tiles=range(m0, tiles),
                                        workspace=with_keep(work, keep), floor=floor)


def replay_tau(active_bits, device="cuda"):
    """``tau`` values that force a recorded activity pattern (``-inf`` fires, ``+inf`` never fires)."""
    a = torch.as_tensor(active_bits, dtype=torch.bool)
    return torch.where(a, torch.tensor(-math.inf), torch.tensor(math.inf)).to(device)
