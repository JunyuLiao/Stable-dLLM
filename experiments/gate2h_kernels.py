"""Gate 2H (D-090) Path A kernels: zero-KV-read query-drift logit bounds, predicated KV-head early-exit FP8
``fast_lse`` discovery, candidate-pool FP8 ``fast_lse`` discovery, and exact block-causal fused
``[Commit(Block c) || Step 0(Block c+1)]`` Hopper FA4 attention.

All frozen production kernels (``gate1_11_kernels``, ``gate1_13_kernels``, ``gate3_kernels``, ``gate3_dg_consumer``)
are imported read-only and never modified. Every new operator has a plain-torch FP32 reference verified by
``tests/test_gate2h.py``.
"""
from __future__ import annotations

import math
import torch
import triton
import triton.language as tl

from experiments import gate1_10_kernels as k10
from experiments import gate1_11_kernels as k11
from experiments import gate1_13_kernels as k13
from experiments.gate1_13_kernels import _lg2, _tile_sum2
from experiments import gate3_kernels as k3

LOG2E = k13.LOG2E
LN2 = k13.LN2
FP8_MAX = k10.FP8_MAX


# ================================================================================================ Key statistics
class PrefixKeyStats:
    """Zero-KV-read prefix key statistics updated incrementally once per block commit:

    * ``chan_max [KV, D]``: max_j |K_{j,c}| (= 448 * FP8Keys.chan when already stored)
    * ``sum_k [KV, D]`` / ``sum_k2 [KV, D]``: running sums for exact per-channel mean and variance
    * ``rms [KV, D]``: sqrt(E_j[K_{j,c}^2])
    * ``std [KV, D]``: sqrt(Var_j(K_{j,c}))  (mean-centered: cancels softmax-invariant DC shift!)
    * ``cov [KV, D, D]`` (optional): exact empirical centered covariance Cov_j(K_j) so
      ``scale * sqrt(dq^T Cov dq)`` equals the EXACT empirical std of attention-logit shift across ALL prefix keys!
    """

    def __init__(self, kv, dim, device, *, with_cov=False):
        self.kv, self.dim, self.device = kv, dim, device
        self.with_cov = with_cov
        self.n = 0
        self.chan_max = torch.zeros((kv, dim), dtype=torch.float32, device=device)
        self.sum_k = torch.zeros((kv, dim), dtype=torch.float64, device=device)
        self.sum_k2 = torch.zeros((kv, dim), dtype=torch.float64, device=device)
        self.sum_kk = torch.zeros((kv, dim, dim), dtype=torch.float64, device=device) if with_cov else None
        self.rms = torch.ones((kv, dim), dtype=torch.float32, device=device)
        self.std = torch.ones((kv, dim), dtype=torch.float32, device=device)
        self.cov = torch.zeros((kv, dim, dim), dtype=torch.float32, device=device) if with_cov else None

    def extend(self, k_new):
        """Update running stats with newly committed keys ``k_new [KV, M, D]`` (any float dtype)."""
        m = int(k_new.shape[1])
        if m <= 0:
            return self
        kf = k_new.float()
        self.chan_max = torch.maximum(self.chan_max, kf.abs().amax(dim=1))
        kd = kf.double()
        self.sum_k += kd.sum(dim=1)
        self.sum_k2 += (kd * kd).sum(dim=1)
        if self.with_cov:
            self.sum_kk += torch.einsum("gnd,gne->gde", kd, kd)
        self.n += m
        inv_n = 1.0 / max(self.n, 1)
        mean = self.sum_k * inv_n
        ex2 = self.sum_k2 * inv_n
        self.rms = ex2.clamp_min(0.0).sqrt().float()
        self.std = (ex2 - mean * mean).clamp_min(0.0).sqrt().float()
        if self.with_cov:
            cov = self.sum_kk * inv_n - mean[:, :, None] * mean[:, None, :]
            self.cov = (0.5 * (cov + cov.transpose(-1, -2))).float()
        return self


def compute_drift_metrics_ref(q, q_ref, scale, *, chan_max=None, key_rms=None, key_std=None, key_cov=None,
                              row_mask=None):
    """Plain-torch reference computing all candidate zero-KV-read per-(query head, row) drift metrics between
    ``q`` and ``q_ref`` ``[H, R, D]`` (with ``KV = chan_max.shape[0]``, ``G = H // KV``).

    Returns dict of ``[H, R]`` FP32 tensors (and ``row_mask``-aware per-KV-head summaries via ``aggregate_kv_drift``):
      * ``dz_max``: scale * <|dq|, chan_max>          (exact Holder worst-case logit bound; 0 extra state over f8.chan)
      * ``dz_rms``: scale * sqrt(sum_c dq_c^2 rms_c^2)
      * ``dz_std``: scale * sqrt(sum_c dq_c^2 std_c^2) (mean-centered: cancels softmax-invariant DC shift)
      * ``dz_cov``: scale * sqrt(dq^T Cov dq)          (EXACT empirical std of logit shift over all frozen prefix keys)
      * ``cos``:    1 - cos(q, q_ref)
      * ``rel_l2``: ||dq||_2 / max(||q_ref||_2, 1e-6)
    """
    qf = q.float()
    rf = q_ref.float()
    dq = qf - rf
    H, R, D = qf.shape
    out = {}
    q_norm = qf.norm(dim=-1).clamp_min(1e-6)
    r_norm = rf.norm(dim=-1).clamp_min(1e-6)
    out["cos"] = (1.0 - (qf * rf).sum(dim=-1) / (q_norm * r_norm)).clamp(0.0, 2.0)
    out["rel_l2"] = dq.norm(dim=-1) / r_norm

    def expand_kv(stat):
        kv = stat.shape[0]
        g = H // kv
        return stat.float().repeat_interleave(g, dim=0)

    if chan_max is not None:
        cm = expand_kv(chan_max)[:, None, :]
        out["dz_max"] = float(scale) * (dq.abs() * cm).sum(dim=-1)
    if key_rms is not None:
        kr = expand_kv(key_rms)[:, None, :]
        out["dz_rms"] = float(scale) * (dq * kr).pow(2).sum(dim=-1).clamp_min(0.0).sqrt()
    if key_std is not None:
        ks = expand_kv(key_std)[:, None, :]
        out["dz_std"] = float(scale) * (dq * ks).pow(2).sum(dim=-1).clamp_min(0.0).sqrt()
    if key_cov is not None:
        kv = key_cov.shape[0]
        g = H // kv
        dq_g = dq.reshape(kv, g * R, D)
        # quadratic form dq @ cov @ dq^T diagonal = sum_d (dq @ cov)_d * dq_d
        q_cov = torch.bmm(dq_g, key_cov.float())
        quad = (q_cov * dq_g).sum(dim=-1).clamp_min(0.0).sqrt().reshape(H, R)
        out["dz_cov"] = float(scale) * quad
    if row_mask is not None:
        # row_mask [R] bool: caller can slice or mask externally; keep full [H, R] here
        out["_row_mask"] = row_mask.bool()
    return out


def aggregate_kv_drift(per_hr, kv_heads, *, mode="mean", row_mask=None):
    """Aggregate ``[H, R]`` drift scores to ``[KV]`` per KV head: ``mode`` in ``mean | max | p90 | head_max_row_mean``."""
    H, R = per_hr.shape
    g = H // kv_heads
    x = per_hr
    if row_mask is not None and bool(row_mask.any()):
        x = x[:, row_mask.bool()]
    xg = x.reshape(kv_heads, g, -1)
    if mode == "mean":
        return xg.mean(dim=(1, 2))
    if mode == "max":
        return xg.amax(dim=(1, 2))
    if mode == "p90":
        return torch.quantile(xg.reshape(kv_heads, -1), 0.90, dim=1)
    if mode == "head_max_row_mean":
        return xg.mean(dim=2).amax(dim=1)
    raise ValueError(f"Unknown aggregation mode {mode!r}")


# ================================================================================================ Zero-sync drift kernel
@triton.jit(do_not_specialize=["TAU", "SCALE", "QH", "QR", "CS", "NR"])
def _kv_drift_predicate(Q, QRef, KeyStat, Active, ReqActive, DriftOut, TAU, SCALE, QH, QR, CS, NR,
                        NKV_PER_REQ: tl.constexpr, GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
                        BR: tl.constexpr, BD: tl.constexpr, METRIC: tl.constexpr, AGG: tl.constexpr,
                        UPDATE_REF: tl.constexpr):
    """Fused zero-KV-read drift + predicate + in-place ``QRef`` update kernel (1 CTA per KV head).

    Works for SDAR / LLaDA (``GROUP=4, R=32, D=128``) AND DiffusionGemma (``GROUP=8, R=256, D=512``) by tiling
    over rows (``BR``) and head dim (``BD``) with zero register spill.
    * ``METRIC``: 0 = ``dz_std``/``dz_rms`` (L2 weighted by ``KeyStat``), 1 = ``dz_max`` (L1 weighted by ``KeyStat``)
    * ``AGG``: 0 = mean over (GROUP * NR), 1 = max over (GROUP * NR), 2 = max over GROUP of row-mean
    """
    kvh = tl.program_id(0)
    total_rows = GROUP * NR
    acc_sum = 0.0
    acc_max = 0.0
    hmax_rowmean = 0.0
    for h_local in range(0, GROUP):
        head = kvh * GROUP + h_local
        h_sum = 0.0
        for r0 in range(0, R, BR):
            rr = r0 + tl.arange(0, BR)
            rlive = rr < NR
            row_acc = tl.zeros((BR,), dtype=tl.float32)
            for c in tl.static_range(D // BD):
                dim = c * BD + tl.arange(0, BD)
                q_off = head.to(tl.int64) * QH + rr.to(tl.int64)[:, None] * QR + dim[None, :]
                ref_off = (head.to(tl.int64) * R + rr.to(tl.int64))[:, None] * D + dim[None, :]
                q = tl.load(Q + q_off, rlive[:, None], 0.0).to(tl.float32)
                qref = tl.load(QRef + ref_off, rlive[:, None], 0.0).to(tl.float32)
                ks = tl.load(KeyStat + kvh * CS + dim)
                dq = q - qref
                if METRIC == 0:
                    v = dq * ks[None, :]
                    row_acc += tl.sum(v * v, axis=1)
                else:
                    row_acc += tl.sum(tl.abs(dq) * ks[None, :], axis=1)
            if METRIC == 0:
                per_row = tl.sqrt(row_acc) * SCALE
            else:
                per_row = row_acc * SCALE
            per_row_live = tl.where(rlive, per_row, 0.0)
            h_sum += tl.sum(per_row_live, axis=0)
            acc_max = tl.maximum(acc_max, tl.max(per_row_live, axis=0))
        acc_sum += h_sum
        hmax_rowmean = tl.maximum(hmax_rowmean, h_sum / tl.maximum(NR, 1))
    if AGG == 0:
        drift = acc_sum / tl.maximum(total_rows, 1)
    elif AGG == 1:
        drift = acc_max
    else:
        drift = hmax_rowmean
    is_active = drift > TAU
    tl.store(DriftOut + kvh, drift)
    tl.store(Active + kvh, is_active.to(tl.int8))
    if is_active:
        tl.atomic_max(ReqActive + (kvh // NKV_PER_REQ), 1)
        if UPDATE_REF:
            for h_local in range(0, GROUP):
                head = kvh * GROUP + h_local
                for r0 in range(0, R, BR):
                    rr = r0 + tl.arange(0, BR)
                    rlive = rr < NR
                    for c in tl.static_range(D // BD):
                        dim = c * BD + tl.arange(0, BD)
                        q_off = head.to(tl.int64) * QH + rr.to(tl.int64)[:, None] * QR + dim[None, :]
                        ref_off = (head.to(tl.int64) * R + rr.to(tl.int64))[:, None] * D + dim[None, :]
                        q = tl.load(Q + q_off, rlive[:, None], 0.0)
                        tl.store(QRef + ref_off, q.to(QRef.dtype.element_ty), rlive[:, None])


@triton.jit(do_not_specialize=["SCALE", "QH", "QR", "CS", "NR"])
def _kv_drift_partial_mean(Q, QRef, KeyStat, Partial, SCALE, QH, QR, CS, NR,
                           GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
                           BR: tl.constexpr, BD: tl.constexpr, METRIC: tl.constexpr):
    """Parallel partial sum over (kv_head, q_head, row_block) for low-KV geometries like DG (KV=2, GROUP=8, R=256)."""
    kvh = tl.program_id(0)
    blk = tl.program_id(1)
    n_rb = R // BR
    h_local = blk // n_rb
    rb = blk % n_rb
    head = kvh * GROUP + h_local
    rr = rb * BR + tl.arange(0, BR)
    rlive = rr < NR
    row_acc = tl.zeros([BR], dtype=tl.float32)
    for c in tl.static_range(D // BD):
        dim = c * BD + tl.arange(0, BD)
        q_off = head.to(tl.int64) * QH + rr.to(tl.int64)[:, None] * QR + dim[None, :]
        ref_off = (head.to(tl.int64) * R + rr.to(tl.int64))[:, None] * D + dim[None, :]
        q = tl.load(Q + q_off, rlive[:, None], 0.0).to(tl.float32)
        qref = tl.load(QRef + ref_off, rlive[:, None], 0.0).to(tl.float32)
        ks = tl.load(KeyStat + kvh * CS + dim)
        dq = q - qref
        if METRIC == 0:
            v = dq * ks[None, :]
            row_acc += tl.sum(v * v, axis=1)
        else:
            row_acc += tl.sum(tl.abs(dq) * ks[None, :], axis=1)
    per_row = tl.sqrt(row_acc) * SCALE if METRIC == 0 else row_acc * SCALE
    s = tl.sum(tl.where(rlive, per_row, 0.0), axis=0)
    tl.atomic_add(Partial + kvh, s)


@triton.jit(do_not_specialize=["TAU", "NR"])
def _kv_drift_finalize_mean(Partial, Active, ReqActive, DriftOut, TAU, NR,
                            NKV_PER_REQ: tl.constexpr, GROUP: tl.constexpr):
    kvh = tl.program_id(0)
    drift = tl.load(Partial + kvh) / tl.maximum(GROUP * NR, 1)
    is_active = drift > TAU
    tl.store(DriftOut + kvh, drift)
    tl.store(Active + kvh, is_active.to(tl.int8))
    if is_active:
        tl.atomic_max(ReqActive + (kvh // NKV_PER_REQ), 1)


def kv_drift_predicate(q, q_ref, key_stat, scale, tau, *, nkv_per_req, metric="rms", agg="mean",
                       update_ref=True, active=None, req_active=None, drift_out=None, n_rows=None):
    """Zero-CPU-sync device-side KV-head drift check (one launch, <10 us across SDAR, LLaDA, and DG).

    ``q`` ``[U, R_cap, D]`` (``U = KV * GROUP``), ``q_ref`` ``[U, R_cap, D]`` contiguous,
    ``key_stat`` ``[KV, D]`` FP32 (e.g. ``std``, ``rms``, or ``448 * f8.chan``).
    Returns ``(active [KV] int8, req_active [B] int32, drift_out [KV] fp32)``.
    """
    if q.dim() == 4:
        q = q.flatten(0, 1)
    units, rows_cap, dim = q.shape
    nr = int(rows_cap if n_rows is None else n_rows)
    kv = key_stat.shape[0]
    group = units // kv
    batch = kv // nkv_per_req
    assert units == kv * group and kv == batch * nkv_per_req
    if active is None:
        active = torch.empty((kv,), dtype=torch.int8, device=q.device)
    if req_active is None:
        req_active = torch.zeros((batch,), dtype=torch.int32, device=q.device)
    else:
        req_active.zero_()
    if drift_out is None:
        drift_out = torch.empty((kv,), dtype=torch.float32, device=q.device)
    if not q.is_cuda:
        m = compute_drift_metrics_ref(q[:, :nr], q_ref.view(units, rows_cap, dim)[:, :nr], scale,
                                      chan_max=key_stat if metric == "max" else None,
                                      key_rms=key_stat if metric != "max" else None)
        per_hr = m["dz_max"] if metric == "max" else m["dz_rms"]
        d_kv = aggregate_kv_drift(per_hr, kv, mode=agg)
        drift_out.copy_(d_kv)
        act = (d_kv > tau)
        active.copy_(act.to(torch.int8))
        req_active.copy_(act.view(batch, nkv_per_req).any(dim=1).to(torch.int32))
        if update_ref:
            qrv = q_ref.reshape(kv, group, rows_cap, dim)
            qv = q.reshape(kv, group, rows_cap, dim)
            qrv[act, :, :nr] = qv[act, :, :nr].to(qrv.dtype)
        return active, req_active, drift_out
    m_code = 1 if metric == "max" else 0
    a_code = {"mean": 0, "max": 1, "head_max_row_mean": 2}[agg]
    br = min(32, triton.next_power_of_2(rows_cap))
    bd = min(128, dim)
    r_const = triton.next_power_of_2(rows_cap)
    if kv < 16 and a_code == 0 and not update_ref and r_const >= br:
        drift_out.zero_()
        n_blks = group * (r_const // br)
        _kv_drift_partial_mean[(kv, n_blks)](
            q, q_ref.reshape(-1, dim), key_stat, drift_out, float(scale),
            q.stride(0), q.stride(1), key_stat.stride(0), nr, group, r_const, dim, br, bd, m_code, num_warps=4,
        )
        _kv_drift_finalize_mean[(kv,)](
            drift_out, active, req_active, drift_out, float(tau), nr, nkv_per_req, group, num_warps=1,
        )
        return active, req_active, drift_out
    _kv_drift_predicate[(kv,)](
        q, q_ref.reshape(-1, dim), key_stat, active, req_active, drift_out, float(tau), float(scale),
        q.stride(0), q.stride(1), key_stat.stride(0), nr, nkv_per_req, group, r_const, dim, br, bd,
        m_code, a_code, bool(update_ref), num_warps=4,
    )
    return active, req_active, drift_out


# ================================================================================================ Predicated fast_lse
@triton.jit(do_not_specialize=["L", "M0", "T", "TPP", "NCH", "SCALE2"])
def _llada_fast_lse_predicated(Q, K, K8, Chan, Active, Out, Scr, L, M0, T, TPP, NCH, QH, QR, KH, KT, K8H, K8T, CS,
                               OH, SCALE2, GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, TPI: tl.constexpr,
                               SPLIT: tl.constexpr, DEG: tl.constexpr, ASM: tl.constexpr,
                               ALWAYS_MAND: tl.constexpr):
    """Exact ``k13._llada_fast_lse`` with 1-line device-side KV-head early exit (zero CPU-GPU sync).

    When ``Active[kvh] == 0``, optional-tile CTAs exit immediately (<1 us), skipping ALL HBM FP8 key reads and
    leaving ``Out`` untouched (reusing cached log-masses for that KV head). When ``Active[kvh] == 1``, output is
    bitwise identical to frozen ``k13._llada_fast_lse``.
    """
    kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    if (not ALWAYS_MAND) or (chunk != NCH):
        if tl.load(Active + kvh) == 0:
            return
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    obase = head.to(tl.int64) * OH + row
    if chunk == NCH:
        kb = K + kvh.to(tl.int64) * KH
        for t in tl.range(M0, T, num_stages=1):
            keys = t * 64 + tl.arange(0, 64)
            valid = keys < L
            k = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
            d = tl.where(valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
            m = tl.max(d, 1)
            ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
            v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
            tl.store(Out + obase + t * R, v * 0.6931471805599453)
    else:
        qs = q.to(tl.float32) * tl.load(Chan + kvh * CS + dim)[None, :]
        s = tl.maximum(tl.max(tl.abs(qs), 1), 1e-30) / 448.
        sp = Scr + kvh.to(tl.int64) * (GROUP * R * D) + rows[:, None] * D + dim[None, :]
        tl.store(sp, tl.minimum(tl.maximum(tl.math.div_rn(qs, s[:, None]), -448.), 448.).to(K8.dtype.element_ty))
        tl.debug_barrier()
        q8 = tl.load(sp)
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            k8 = tl.load(k8b + keys.to(tl.int64)[:, None] * K8T + dim[None, :], (keys < stop * 64)[:, None], 0.)
            sc = tl.reshape(tl.dot(q8, tl.trans(k8)), [GROUP * R, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]
            x = sc * rsc[:, None, None] - m[:, :, None]
            v = m + _lg2(_tile_sum2(x, GROUP * R, TPI, SPLIT, DEG), ASM)
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * R, v * 0.6931471805599453, (tid < stop)[None, :])


def predicated_lse_launch(kv: int, n_tiles: int, target_active_frac: float = 0.25, sm_count: int = 132):
    """Hopper-wave-aware launch config for predicated ``fast_lse``.

    Standard ``fast_lse_launch`` picks a large ``tpp`` (64–128) assuming every KV head is active.
    Under per-KV-head predication (e.g. 25% active), a large ``tpp`` under-occupies Hopper's
    132 SMs in a single long wave. Shrinking ``tpp`` so that even ``target_active_frac`` of KV
    heads fills at least one full SM wave gives near-linear latency scaling with active fraction.
    """
    from experiments import gate3_kernels as k3
    base = dict(k3.fast_lse_launch(kv, n_tiles))
    tpi = min(int(base["tpi"]), 4)
    raw = max(tpi, int(target_active_frac * kv * n_tiles / max(sm_count, 1)))
    tpp = tpi
    while tpp * 2 <= min(int(base["tpp"]), raw):
        tpp *= 2
    return dict(tpp=tpp, tpi=tpi, warps=base["warps"], stages=base["stages"])


def fast_lse_predicated(q, k, k8, chan, active, scale, m0, length, *, out, always_mand=False, cfg=None, numerics=None):
    """Predicated ``fast_lse`` (SDAR / LLaDA geometry): only KV heads with ``active[kvh] != 0`` execute and overwrite
    their rows in ``out [H, T, 32]``; inactive KV heads keep their cached entries in ``out``."""
    if q.dim() == 4:
        q = q[0] if q.shape[0] == 1 else q.flatten(0, 1)
    if k.dim() == 4:
        k = k[0] if k.shape[0] == 1 else k.flatten(0, 1)
    heads, rows, dim = q.shape
    kv = k.shape[0]
    assert heads == 4 * kv and rows == 32 and dim == 128
    assert active.shape == (kv,) and out.shape == (heads, k10.tile_count(length), rows)
    num = dict(k13.FAST_NUMERICS, **(numerics or {}))
    tiles = k10.tile_count(length)
    if not q.is_cuda:
        ref = k13.llada_fast_lse_reference(q, k, k8, chan, scale, m0, length, numerics=num)
        act_h = (active != 0).repeat_interleave(4)
        out[act_h] = ref[act_h]
        if always_mand:
            out[:, m0:tiles] = ref[:, m0:tiles]
        return out
    cfg = dict(k3.fast_lse_launch(kv, tiles), **(cfg or {}))
    tpp, tpi = int(cfg["tpp"]), int(cfg["tpi"])
    nch = triton.cdiv(m0, tpp) if m0 > 0 else 0
    scr = k11._scratch(q.device, kv * 128 * 128)
    _llada_fast_lse_predicated[(kv, nch + 1)](
        q, k, k8, chan, active, out, scr, length, m0, tiles, tpp, nch, q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k8.stride(0), k8.stride(1), chan.stride(0), out.stride(0),
        float(scale) * LOG2E, 4, 32, 128, tpi, int(num["split"]), int(num["deg"]), not k13.INTERPRET,
        bool(always_mand), num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]),
    )
    return out


@triton.jit(do_not_specialize=["N", "L", "M0", "T", "TPP", "NCH", "QB", "SCALE2"])
def _dg_fast_lse_predicated(Q, K, Table, K8, Chan, Active, Out, Scr, N, L, M0, T, TPP, NCH, QB, QH, QR,
                            KS0, KS1, KS2, PS, K8H, K8T, CS, OU, OT, SCALE2, GROUP: tl.constexpr, R: tl.constexpr,
                            TPI: tl.constexpr, SPLIT: tl.constexpr, DEG: tl.constexpr, ASM: tl.constexpr,
                            ALWAYS_MAND: tl.constexpr):
    """Exact ``k13._dg_fast_lse`` with 1-line device-side KV-head early exit (DG D=512 paged cache)."""
    rb = tl.program_id(0)
    kvh = tl.program_id(1)
    chunk = tl.program_id(2)
    if (not ALWAYS_MAND) or (chunk != NCH):
        if tl.load(Active + kvh) == 0:
            return
    HB: tl.constexpr = 128 // R
    SUB: tl.constexpr = 128 // R
    hg = rb // (QB * SUB)
    rem = rb % (QB * SUB)
    qtile = rem // SUB
    sub = rem % SUB
    g = tl.arange(0, 128)
    row = sub * R + g % R
    tok = qtile * 128 + row
    head = kvh * GROUP + hg * HB + g // R
    rlive = tok < N
    qoff = head.to(tl.int64) * QH + tok.to(tl.int64) * QR
    obase = (head * QB + qtile).to(tl.int64) * OU + row
    c0 = tl.arange(0, 128)
    if chunk == NCH:
        for t in tl.range(M0, T, num_stages=1):
            keys = t * 64 + tl.arange(0, 64)
            kv = keys < L
            page = tl.load(Table + keys // PS, kv, 0)
            koff = page.to(tl.int64) * KS0 + kvh * KS1 + (keys % PS).to(tl.int64) * KS2
            acc = tl.zeros((128, 64), tl.float32)
            for c in tl.static_range(4):
                dc = c * 128 + c0
                qb = tl.load(Q + qoff[:, None] + dc[None, :], rlive[:, None], 0.)
                kb = tl.load(K + koff[:, None] + dc[None, :], kv[:, None], 0.)
                acc = tl.dot(qb, tl.trans(kb), acc)
            d = tl.where(kv[None, :] & rlive[:, None], acc, -float("inf"))
            m = tl.max(d, 1)
            ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
            v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
            tl.store(Out + obase + t * OT, v * 0.6931471805599453)
    else:
        cb = Chan + kvh * CS
        amax = tl.zeros((128,), tl.float32)
        for c in tl.static_range(4):
            x = tl.load(Q + qoff[:, None] + (c * 128 + c0)[None, :], rlive[:, None], 0.).to(tl.float32) \
                * tl.load(cb + c * 128 + c0)[None, :]
            amax = tl.maximum(amax, tl.max(tl.abs(x), 1))
        s = tl.maximum(amax, 1e-30) / 448.
        sp = Scr + (kvh * tl.num_programs(0) + rb).to(tl.int64) * (128 * 512) + g[:, None] * 512 + c0[None, :]
        for c in tl.static_range(4):
            x = tl.load(Q + qoff[:, None] + (c * 128 + c0)[None, :], rlive[:, None], 0.).to(tl.float32) \
                * tl.load(cb + c * 128 + c0)[None, :]
            tl.store(sp + c * 128,
                     tl.minimum(tl.maximum(tl.math.div_rn(x, s[:, None]), -448.), 448.).to(K8.dtype.element_ty))
        tl.debug_barrier()
        c512 = tl.arange(0, 512)
        q8 = tl.load(Scr + (kvh * tl.num_programs(0) + rb).to(tl.int64) * (128 * 512) + g[:, None] * 512 + c512[None, :])
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            live = (keys < stop * 64)[:, None]
            kp = k8b + keys.to(tl.int64)[:, None] * K8T + c512[None, :]
            sc = tl.dot(q8, tl.trans(tl.load(kp, live, 0.)))
            sc = tl.reshape(sc, [128, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]
            xt = sc * rsc[:, None, None] - m[:, :, None]
            v = m + _lg2(_tile_sum2(xt, 128, TPI, SPLIT, DEG), ASM)
            v = tl.where(rlive[:, None], v, -float("inf"))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * OT, v * 0.6931471805599453, (tid < stop)[None, :])


def dg_fast_lse_predicated(q, cache, table, k8, chan, active, m0, length, *, out, scale=1., always_mand=False,
                           cfg=None, qh=None, qr=None, numerics=None):
    """Predicated DG ``fast_lse`` (D=512, 2 KV heads, 16 Q heads): skips inactive KV-head CTAs in <1 us."""
    heads, n, dim = q.shape
    kv = cache.shape[1]
    assert dim == 512 and heads == 8 * kv and active.shape == (kv,)
    num = dict(k13.FAST_NUMERICS, **(numerics or {}))
    qb = (n + 127) // 128
    tiles = k10.tile_count(length)
    qh = q.stride(0) if qh is None else qh
    qr = q.stride(1) if qr is None else qr
    if not q.is_cuda:
        ref = k13.dg_fast_lse_reference(q, cache, table, k8, chan, m0, length, scale=scale, numerics=num)
        act_u = (active != 0).repeat_interleave(8 * qb)
        out[act_u, :tiles] = ref[act_u, :tiles]
        if always_mand:
            out[:, m0:tiles] = ref[:, m0:tiles]
        return out
    cfg = dict(k13.dg_fast_launch(tiles), **(cfg or {}))
    tpp, tpi, r = int(cfg["tpp"]), int(cfg["tpi"]), int(cfg["rows"])
    nch = triton.cdiv(m0, tpp) if m0 > 0 else 0
    blocks = (8 // (128 // r)) * qb * (128 // r)
    scr = k11._scratch(q.device, kv * blocks * 128 * 512)
    _dg_fast_lse_predicated[(blocks, kv, nch + 1)](
        q, cache, table, k8, chan, active, out, scr, n, length, m0, tiles, tpp, nch, qb, qh, qr,
        cache.stride(0), cache.stride(1), cache.stride(2), cache.shape[2], k8.stride(0), k8.stride(1),
        chan.stride(0), out.stride(0), out.stride(1), float(scale) * LOG2E, 8, r, tpi, int(num["split"]),
        int(num["deg"]), not k13.INTERPRET, bool(always_mand),
        num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]),
    )
    return out


# ================================================================================================ Candidate-pool FP8 fast_lse (A3)
@triton.jit(do_not_specialize=["L", "M0", "T", "MPOOL", "TPP", "NCH", "SCALE2"])
def _llada_fp8_pool_lse(Q, K, K8, Chan, PoolIdx, Active, Out, Scr, L, M0, T, MPOOL, TPP, NCH, QH, QR, KH, KT,
                        K8H, K8T, CS, OH, SCALE2, GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
                        TPI: tl.constexpr, SPLIT: tl.constexpr, DEG: tl.constexpr, ASM: tl.constexpr,
                        PRED: tl.constexpr):
    """Candidate-pool FP8 ``fast_lse`` (Proposal A3) with ``TPI`` tiles/MMA: rescans ONLY ``MPOOL`` tile indices
    ``PoolIdx[kvh, slot]`` and writes into their native tile slots in ``Out [H, T, R]``."""
    kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    if PRED:
        if tl.load(Active + kvh) == 0:
            return
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    obase = head.to(tl.int64) * OH + row
    if chunk == NCH:
        kb = K + kvh.to(tl.int64) * KH
        for t in tl.range(M0, T, num_stages=1):
            keys = t * 64 + tl.arange(0, 64)
            valid = keys < L
            k = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
            d = tl.where(valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
            m = tl.max(d, 1)
            ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
            v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
            tl.store(Out + obase + t * R, v * 0.6931471805599453)
    else:
        qs = q.to(tl.float32) * tl.load(Chan + kvh * CS + dim)[None, :]
        s = tl.maximum(tl.max(tl.abs(qs), 1), 1e-30) / 448.
        sp = Scr + kvh.to(tl.int64) * (GROUP * R * D) + rows[:, None] * D + dim[None, :]
        tl.store(sp, tl.minimum(tl.maximum(tl.math.div_rn(qs, s[:, None]), -448.), 448.).to(K8.dtype.element_ty))
        tl.debug_barrier()
        q8 = tl.load(sp)
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        t_lane = tl.arange(0, TPI)
        col = tl.arange(0, 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, MPOOL)
        for slot0 in range(start, stop, TPI):
            slots = slot0 + t_lane
            slive = slots < stop
            tids = tl.load(PoolIdx + kvh * MPOOL + slots, slive, 0)
            valid_t = slive & (tids >= 0) & (tids < M0)
            keys = tl.reshape(tids[:, None] * 64 + col[None, :], [TPI * 64])
            klive = tl.reshape(valid_t[:, None] & (col[None, :] >= 0), [TPI * 64])
            k8 = tl.load(k8b + keys.to(tl.int64)[:, None] * K8T + dim[None, :], klive[:, None], 0.)
            sc = tl.reshape(tl.dot(q8, tl.trans(k8)), [GROUP * R, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]
            x = sc * rsc[:, None, None] - m[:, :, None]
            v = m + _lg2(_tile_sum2(x, GROUP * R, TPI, SPLIT, DEG), ASM)
            tl.store(Out + obase[:, None] + tids.to(tl.int64)[None, :] * R, v * 0.6931471805599453, valid_t[None, :])


def fast_lse_pool(q, k, k8, chan, pool_idx, scale, m0, length, *, out, active=None, cfg=None, numerics=None):
    """Candidate-pool FP8 ``fast_lse`` (SDAR / LLaDA): writes ONLY tiles listed in ``pool_idx [KV, MPOOL]`` plus
    mandatory tiles ``[m0, T)`` into ``out [H, T, 32]``. Caller initializes non-pool slots (e.g. ``-inf`` or cached)."""
    if q.dim() == 4:
        q = q[0] if q.shape[0] == 1 else q.flatten(0, 1)
    if k.dim() == 4:
        k = k[0] if k.shape[0] == 1 else k.flatten(0, 1)
    heads, rows, dim = q.shape
    kv = k.shape[0]
    mpool = int(pool_idx.shape[1])
    tiles = k10.tile_count(length)
    assert heads == 4 * kv and rows == 32 and dim == 128 and pool_idx.shape == (kv, mpool)
    assert pool_idx.dtype == torch.int32 and pool_idx.is_contiguous()
    num = dict(k13.FAST_NUMERICS, **(numerics or {}))
    if not q.is_cuda:
        ref = k13.llada_fast_lse_reference(q, k, k8, chan, scale, m0, length, numerics=num)
        for g in range(kv):
            if active is not None and int(active[g]) == 0:
                continue
            pidx = pool_idx[g].long()
            valid = (pidx >= 0) & (pidx < m0)
            pidx = pidx[valid]
            out[g * 4:(g + 1) * 4, pidx] = ref[g * 4:(g + 1) * 4, pidx]
            out[g * 4:(g + 1) * 4, m0:tiles] = ref[g * 4:(g + 1) * 4, m0:tiles]
        return out
    base = k3.fast_lse_launch(kv, max(mpool, 64))
    tpi = min(int(base["tpi"]), 2 if mpool >= 8 else 1)
    tpp_def = max(tpi, min(int(base["tpp"]), triton.next_power_of_2(max(tpi, mpool // 4))))
    tpp_def = (tpp_def // tpi) * tpi
    cfg = dict(tpp=tpp_def, tpi=tpi, warps=base["warps"], stages=base["stages"], **(cfg or {}))
    tpp, tpi = int(cfg["tpp"]), int(cfg["tpi"])
    nch = triton.cdiv(mpool, tpp) if mpool > 0 else 0
    scr = k11._scratch(q.device, kv * 128 * 128)
    pred = active is not None
    act_ptr = active if pred else pool_idx
    _llada_fp8_pool_lse[(kv, nch + 1)](
        q, k, k8, chan, pool_idx, act_ptr, out, scr, length, m0, tiles, mpool, tpp, nch, q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k8.stride(0), k8.stride(1), chan.stride(0), out.stride(0),
        float(scale) * LOG2E, 4, 32, 128, tpi, int(num["split"]), int(num["deg"]), not k13.INTERPRET, pred,
        num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]),
    )
    return out


# ================================================================================================ Predicated pack & select helpers
@triton.jit(do_not_specialize=["T", "S", "H", "W"])
def _fold_pack_pred(Keep, ReqActive, Cnt, Idx, T, S, H, W, NH_PER_REQ: tl.constexpr, BT: tl.constexpr):
    """Predicated ``gate1_8_kernels._fold_pack``: exits in <1 us when ``ReqActive[unit // NH_PER_REQ] == 0``."""
    unit = tl.program_id(0)
    if tl.load(ReqActive + (unit // NH_PER_REQ)) == 0:
        return
    b = unit // H
    h = unit % H
    base = 0
    for t0 in range(0, T, BT):
        tile = t0 + tl.arange(0, BT)
        kept = tl.load(Keep + unit.to(tl.int64) * T + tile, tile < T, 0).to(tl.int32)
        rank = base + tl.cumsum(kept, 0) - kept
        split = rank % S
        tl.store(Idx + (((b * S + split) * H + h).to(tl.int64) * W + rank // S), tile, kept > 0)
        base += tl.sum(kept, 0)
    for s in range(S):
        tl.store(Cnt + (b * S + s) * H + h, tl.maximum(base - s + S - 1, 0) // S)


def fold_pack_predicated(fold_lists, keep, req_active, nh_per_req):
    """In-place predicated pack into a ``FoldLists`` (only requests with ``req_active[b] != 0`` repack)."""
    units, tiles = keep.shape
    assert keep.is_contiguous() and units == fold_lists.batch * fold_lists.heads and tiles == fold_lists.tiles
    _fold_pack_pred[(units,)](
        keep, req_active, fold_lists.cnt, fold_lists.idx, tiles, fold_lists.splits, fold_lists.heads,
        fold_lists.width, nh_per_req, min(1024, k13._pow2(tiles)), num_warps=4,
    )
    return fold_lists.lists


# ================================================================================================ Proposal A4b: Exact Fused [Commit(c) || Step 0(c+1)]
@triton.jit(do_not_specialize=["S", "H", "OP", "OR", "OH", "LP", "LH", "LR",
                               "QH", "QR", "KH", "KT", "VH", "VT", "YB", "YR", "YH", "SCALE"])
def _split_merge_fused_commit_step0(Out, Lse, Q, KSelf, VSelf, Y, S, H, OP, OR, OH, LP, LH, LR,
                                    QH, QR, KH, KT, VH, VT, YB, YR, YH, SCALE,
                                    GROUP: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr, BR: tl.constexpr):
    """Merge ``S`` prefix split-KV partitions for ``2 * BLK`` rows (``0..BLK-1`` = Commit(c), ``BLK..2*BLK-1`` =
    Step 0(c+1)) AND fuse exact self-block attention of Step 0(c+1) over ``KSelf, VSelf [KV, BLK, D]`` in one launch!

    * Rows ``0..BLK-1`` attend strictly to prefix ``[0, L_c)`` (block-causal: zero leakage from Step 0(c+1)).
    * Rows ``BLK..2*BLK-1`` attend to prefix ``[0, L_c)`` PLUS their own ``BLK`` keys ``KSelf, VSelf``.
    """
    unit = tl.program_id(0)
    row_blk = tl.program_id(1)
    row = row_blk * BR + tl.arange(0, BR)
    is_step0 = row_blk * BR >= BLK
    dim = tl.arange(0, D)
    m = tl.full((BR,), -float("inf"), tl.float32)
    for s in range(S):
        piece = s.to(tl.int64)
        m = tl.maximum(m, tl.load(Lse + piece * LP + unit * LH + row * LR))
    shift = tl.where(m == -float("inf"), 0., m)
    acc = tl.zeros((BR, D), tl.float32)
    total = tl.zeros((BR,), tl.float32)
    for s in range(S):
        piece = s.to(tl.int64)
        w = tl.exp(tl.load(Lse + piece * LP + unit * LH + row * LR) - shift)
        o = tl.load(Out + piece * OP + row[:, None] * OR + unit * OH + dim[None, :])
        acc += tl.where(w[:, None] > 0., w[:, None] * o.to(tl.float32), 0.)
        total += w
    if is_step0:
        hk = (unit // GROUP).to(tl.int64)
        q_row = tl.load(Q + unit.to(tl.int64) * QH + row[:, None] * QR + dim[None, :])
        kk = tl.arange(0, BLK)
        k_self = tl.load(KSelf + hk * KH + kk[:, None] * KT + dim[None, :])
        v_self = tl.load(VSelf + hk * VH + kk[:, None] * VT + dim[None, :])
        logits = tl.dot(q_row, tl.trans(k_self)) * SCALE
        m_self = tl.max(logits, axis=1)
        m_new = tl.maximum(shift, m_self)
        # rescale prefix accumulators to m_new
        scale_pre = tl.exp(shift - m_new)
        acc = acc * scale_pre[:, None]
        total = total * scale_pre
        w_self = tl.exp(logits - m_new[:, None])
        acc += tl.dot(w_self.to(v_self.dtype), v_self)
        total += tl.sum(w_self, axis=1)
    value = acc / tl.where(total > 0., total, 1.)[:, None]
    tl.store(Y + row[:, None] * YR + unit * YH + dim[None, :], value)


def fused_commit_step0_reference(q, k, v, scale, block=32):
    """Exact FP32 reference for block-causal fused ``[Commit(c) || Step 0(c+1)]``.

    ``q``: ``[U, 2*block, D]``; ``k, v``: ``[KV, L_c + block, D]`` where ``[0, L_c)`` is prefix + committed Block c
    and ``[L_c, L_c + block)`` is Step 0(c+1).
    Top ``block`` rows attend to ``[0, L_c)``; bottom ``block`` rows attend to ``[0, L_c + block)``.
    Returns ``[2*block, U, D]`` FP32.
    """
    units, rows, dim = q.shape
    kv, total_len, _ = k.shape
    assert rows == 2 * block and total_len >= 2 * block
    l_c = total_len - block
    g = units // kv
    kf = k.float().repeat_interleave(g, 0)
    vf = v.float().repeat_interleave(g, 0)
    qf = q.float()
    s = torch.einsum("urd,uld->url", qf, kf) * float(scale)
    s[:, :block, l_c:] = -math.inf
    p = torch.softmax(s, dim=-1)
    out = torch.einsum("url,uld->urd", p, vf)
    return out.transpose(0, 1).contiguous()


class FusedCommitStep0Attn:
    """Exact Hopper FA4 block-causal attention for fused ``[Commit(c) || Step 0(c+1)]`` (Proposal A4b).

    Runs ONE FA4 pass with ``2 * block`` query rows (``64`` rows on SDAR / LLaDA, filling Hopper FA4's native
    ``Q = 64`` WGMMA tile!) over prefix + Commit(c) ``[0, L_c)`` (zero masking, single KV cache read!), then merges
    split-KV pieces and exact ``block x block`` self-attention of Step 0(c+1) in ONE fused Triton launch.
    100% CUDA-graph capturable, zero allocations inside ``__call__``.
    """

    def __init__(self, units, kv_units, length_total, splits, scale, device, *, block=32, dim=128,
                 dtype=torch.bfloat16):
        from experiments.numerical_qk_reuse import v27_fa4
        self.fwd = v27_fa4.load()
        self.units, self.kv_units, self.group = units, kv_units, units // kv_units
        self.block, self.rows, self.dim, self.scale = block, 2 * block, dim, scale
        self.length_total = length_total
        self.length_c = length_total - block
        chunk = -(-self.length_c // splits)
        chunk = -(-chunk // 128) * 128
        bounds = [min(i * chunk, self.length_c) for i in range(splits + 1)]
        self.pieces = sum(1 for i in range(splits) if bounds[i + 1] > bounds[i])
        self.cuk = torch.tensor(bounds[:self.pieces + 1], device=device, dtype=torch.int32)
        self.cuq = torch.arange(self.pieces + 1, device=device, dtype=torch.int32) * self.rows
        self.max_k = max(bounds[i + 1] - bounds[i] for i in range(self.pieces))
        self.qrep = torch.empty((self.pieces, self.rows, units, dim), device=device, dtype=dtype)
        self.y = torch.empty((self.rows, units, dim), device=device, dtype=dtype)

    def __call__(self, q, k, v):
        """``q [U, 2*block, D]``, ``k/v [KV, L_c + block, D]`` -> ``[2*block, U, D]``."""
        qs = q.transpose(0, 1)                                              # [2*block, U, D]
        kc, vc = k[:, :self.length_c], v[:, :self.length_c]
        kself, vself = k[:, self.length_c:self.length_total], v[:, self.length_c:self.length_total]
        ks, vs = kc.transpose(0, 1), vc.transpose(0, 1)                     # [L_c, KV, D]
        if self.pieces == 1:
            out, lse, *_ = self.fwd(qs[None], ks[None], vs[None], softmax_scale=self.scale, causal=False,
                                    return_lse=True)
            # out [1, 2*block, U, D], lse [1, U, 2*block]
            op, or_, oh = out.stride(0), out.stride(1), out.stride(2)
            lp, lh, lr = lse.stride(0), lse.stride(1), lse.stride(2)
        else:
            self.qrep.copy_(qs.expand(self.pieces, -1, -1, -1))
            out, lse, *_ = self.fwd(self.qrep.view(-1, self.units, self.dim), ks, vs, cu_seqlens_q=self.cuq,
                                    cu_seqlens_k=self.cuk, max_seqlen_q=self.rows, max_seqlen_k=self.max_k,
                                    softmax_scale=self.scale, causal=False, return_lse=True, num_splits=1)
            # out [pieces * 2*block, U, D]; lse [U, pieces * 2*block]
            op, or_, oh = self.rows * out.stride(0), out.stride(0), out.stride(1)
            lp, lh, lr = self.rows * lse.stride(1), lse.stride(0), lse.stride(1)
        br = 16
        _split_merge_fused_commit_step0[(self.units, self.rows // br)](
            out, lse, q, kself, vself, self.y, self.pieces, self.units, op, or_, oh, lp, lh, lr,
            q.stride(0), q.stride(1), kself.stride(0), kself.stride(1), vself.stride(0), vself.stride(1),
            0, self.y.stride(0), self.y.stride(1), float(self.scale),
            self.group, self.dim, self.block, br, num_warps=4,
        )
        return self.y
