"""Gate 1.16 kernels: zero-``_floor_commit`` threshold-direct Dual-Mode ``R1-Geo(lambda, cap)`` selection.

``select_threshold`` replaces the frozen Primal's global per-request top-``K`` commit (``k10._floor_commit`` /
``k10._floor_commit_torch`` behind ``gate1_13_kernels.select_principled``) with an explicit error threshold
``lambda`` and a per-unit hardware wave cap::

    k_u = min(cap_u, min{k >= 0 : S(u, k) <= lambda}),     Keep[u] = mandatory  U  {pi_u(r) : r < k_u}.

Every unit commits independently in one Triton program (``_threshold_tail``), so the selector is embarrassingly
parallel across units, layers and batched requests: there is **no** cross-unit sort / search, no ``floor``, no
``cummin``. The per-unit ranking and exact BOS-0 accounting are the frozen ones, imported read-only and launched
exactly as ``gate1_13_kernels.select_principled`` launches them (Gate 1.7 ``_normalize_v2`` / ``_rank_v2``, Gate 1.9
``_bos_fix``); the tail uses the same descending sort of the unit key ``p_{u,(r)} = max_i p_{i,pi(r)}`` and the same
row residuals ``R_{i,r} = 1 - p_mand,i - p_bos,i - sum_{m<r} p_{i,pi(m)}`` (``R_{i,0}`` = the row's optional mass).

Score families ``MODES`` (all monotone non-increasing in ``r``: pointwise max / power means over live rows of per-row
non-increasing sequences, with ``x_{i,r} = max(R_{i,r}, 0) / sqrt(max(R_{i,0}, 1e-6))``):

* ``geo_thr``     ``max_i x_{i,r}``                                       (pure Dual of the frozen ``R1-Geo``)
* ``georen_thr``  ``max_i R_{i,r} / ((1 - R_{i,r} + 0.01) sqrt(max(R_{i,0}, 1e-6)))``  (``R/(1-R)`` output error)
* ``geo_l4_thr``  ``(mean_i x_{i,r}^4)^{1/4}``                            (block-size-invariant L4 row mean)
* ``geo_rms_thr`` ``(mean_i x_{i,r}^2)^{1/2}``                            (canvas-mean chi^2 RMS)
* ``naive_topp``  ``max_i R_{i,r}``                                       (beta = 0 sink-collapse control)
* ``rel_topp``    ``max_i R_{i,r} / max(R_{i,0}, 1e-6)``                  (beta = 1 dead-head-bloat control)

``k_u`` is the first rank whose score is ``<= lambda`` (or the number of valid ranks ``<= cap``), which equals the
number of ranks with score ``> lambda`` whenever the FP32 scores are monotone; the first-crossing form keeps the
kept set a contiguous prefix even under 1-ulp FP32 non-monotonicity. Cap laws ``CAP_LAWS``: ``c64`` ``min(m0, 64)``,
``c128`` ``min(m0, 128)``, ``sq4`` ``min(m0, max(16, ceil(4 sqrt(m0))))``, ``f15`` ``min(m0, max(16, ceil(0.15 m0)))``.

Runtime geometry (``T, R, CAP, TK, MK0, MK1, LAM``) is ``do_not_specialize`` (0 recompiles on unseen lengths); the
whole chain is host-sync-free and preallocated (``ThresholdWorkspace``), so it captures into one CUDA graph.
Plain-torch FP64 references (``threshold_reference``, ``threshold_scores``) are what the tests compare against.
"""
import math

import torch
import triton
import triton.language as tl

from experiments import gate1_7_dllm_kernels as g7
from experiments import gate1_9_kernels as k9
from experiments import gate1_12_kernels as k12
from experiments import gate1_13_kernels as k13

KV_TILE = 64
R0_FLOOR = 1e-6
EPS_RENORM = 1e-2
INTERPRET = k9.INTERPRET
MODES = {"geo_thr": 0, "georen_thr": 1, "geo_l4_thr": 2, "geo_rms_thr": 3, "naive_topp": 4, "rel_topp": 5}
SHORT = {"geo": "geo_thr", "georen": "georen_thr", "l4": "geo_l4_thr", "rms": "geo_rms_thr", "naive": "naive_topp",
         "rel": "rel_topp"}
CAP_LAWS = ("c64", "c128", "sq4", "f15")


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 1))


def cap_of(law, m0):
    """Per-unit hardware wave cap of ``law`` at ``m0`` optional tiles (budget-free)."""
    m0 = int(m0)
    if law == "c64":
        c = 64
    elif law == "c128":
        c = 128
    elif law == "sq4":
        c = max(16, math.ceil(4 * math.sqrt(m0)))
    elif law == "f15":
        c = max(16, math.ceil(0.15 * m0))
    elif isinstance(law, str) and law.startswith("c") and law[1:].isdigit():
        c = int(law[1:])
    else:
        raise ValueError(f"Unknown cap law {law}")
    return max(0, min(m0, c))


# --------------------------------------------------------------------------
# Threshold-direct tail (one program per unit; replaces _principled_tail + _floor_commit)
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["T", "R", "CAP", "TK", "MK0", "MK1", "LAM"])
def _threshold_tail(LM, Total, Mandatory, Scores, Pbos, Sorted, Keep, T, R, CAP, TK, MK0, MK1, LAM,
                    BT: tl.constexpr, BC: tl.constexpr, RB: tl.constexpr, BK: tl.constexpr, BOS: tl.constexpr,
                    MODE: tl.constexpr):
    """Per unit after the parallel normalise / rank (/ bos fix): descending sort of the tile keys, the exact row
    residuals of the top-``CAP`` ranks, the ``MODE`` score per rank, ``k_u`` = first rank with score ``<= LAM``, and
    the unit's keep row written directly (mandatory ``[MK0, MK1)`` plus the first ``k_u`` ranked columns)."""
    u = tl.program_id(0)
    every = tl.arange(0, BT)
    keys = tl.sort(tl.load(Scores + u.to(tl.int64) * T + every, every < T, -2), descending=True)
    tl.store(Sorted + u.to(tl.int64) * BT + every, keys)
    tl.debug_barrier()
    rank = tl.arange(0, BC)
    top = tl.load(Sorted + u.to(tl.int64) * BT + rank, (rank < CAP) & (rank < BT), -2)
    ok = (rank < CAP) & (top >= 0)
    col = tl.where(ok, T - 1 - (top & 0xFFFFFFFF).to(tl.int32), 0)
    best = tl.zeros((BC,), tl.float32)
    acc = tl.zeros((BC,), tl.float32)
    nlive = tl.sum(tl.zeros((RB,), tl.float32), 0)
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
        res = tl.where(lv[None, :], tl.maximum(1. - md[None, :] - before, 0.), 0.)
        rz = tl.where(lv, 1. - md, 1.)
        if MODE == 4:
            best = tl.maximum(best, tl.max(res, 1))
        elif MODE == 5:
            best = tl.maximum(best, tl.max(res / tl.maximum(rz, 1e-6)[None, :], 1))
        else:
            den = tl.sqrt(tl.maximum(rz, 1e-6))
            if MODE == 0:
                best = tl.maximum(best, tl.max(res / den[None, :], 1))
            elif MODE == 1:
                best = tl.maximum(best, tl.max(res / ((1. - res + 0.01) * den[None, :]), 1))
            else:
                x = res / den[None, :]
                x2 = x * x
                if MODE == 2:
                    acc += tl.sum(tl.where(lv[None, :], x2 * x2, 0.), 1)
                else:
                    acc += tl.sum(tl.where(lv[None, :], x2, 0.), 1)
                nlive += tl.sum(lv.to(tl.float32), 0)
    if MODE == 2:
        score = tl.sqrt(tl.sqrt(acc / tl.maximum(nlive, 1.)))
    elif MODE == 3:
        score = tl.sqrt(acc / tl.maximum(nlive, 1.))
    else:
        score = best
    nok = tl.sum(ok.to(tl.int32), 0)
    k = tl.min(tl.where(ok & (score <= LAM), rank, nok), 0)
    chosen = ok & (rank < k)
    for t0 in range(0, TK, BK):
        t = t0 + tl.arange(0, BK)
        tl.store(Keep + u.to(tl.int64) * TK + t, (t >= MK0) & (t < MK1), t < TK)
    tl.debug_barrier()
    tl.store(Keep + u.to(tl.int64) * TK + col, chosen, chosen)


class ThresholdWorkspace:
    """Preallocated buffers of ``select_threshold`` (capture-safe: no allocation inside the chain)."""

    def __init__(self, units, width, rows, tiles, device):
        self.units, self.width, self.rows, self.tiles = units, width, rows, tiles
        self.bw = _pow2(width)
        self.sorted = torch.empty((units, self.bw), dtype=torch.int64, device=device)
        self.keep = torch.empty((units, tiles), dtype=torch.bool, device=device)
        self.total = torch.empty((units, rows), dtype=torch.float32, device=device)
        self.mand = torch.empty((units, rows), dtype=torch.float32, device=device)
        self.pbos = torch.zeros((units, rows), dtype=torch.float32, device=device)
        self.scores = torch.empty((units, width), dtype=torch.int64, device=device)

    def fits(self, units, width, rows, tiles):
        return (self.units, self.width, self.rows, self.tiles) == (units, width, rows, tiles)


def select_threshold(log_mass, mandatory_cols, cap, lam, *, mode="geo_thr", tiles, mandatory_tiles, bos=False,
                     q=None, k=None, scale=1., units_per_kv=4, workspace=None, warps=None):
    """Keep map ``[U, tiles]`` of the Dual rule ``mode`` (``MODES``) at threshold ``lam`` and per-unit cap ``cap``.

    Same arguments as ``gate1_13_kernels.select_principled`` minus the budget: identity columns with the mandatory
    columns last (``mandatory_cols.stop == width``; DiffusionGemma passes the bos-phantom column as mandatory, so
    ``width = tiles + 1``); ``bos`` (LLaDA / SDAR layout) moves token 0's exact probability from tile 0 into the
    mandatory mass (``q [U, R, D]`` any strides, ``k [U / units_per_kv, L, D]``). Four launches, no host sync."""
    if mode not in MODES:
        raise ValueError(f"Unknown threshold mode {mode}")
    units, width, rows = log_mass.shape
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if mandatory_cols.stop != width or width > 4096 or mandatory_tiles.stop != tiles:
        raise ValueError("Unsupported threshold geometry")
    cap = max(0, min(int(cap), width - len(mandatory_cols)))
    if not log_mass.is_cuda and not INTERPRET:
        return threshold_reference(log_mass, mandatory_cols, cap, lam, mode=mode, tiles=tiles,
                                   mandatory_tiles=mandatory_tiles, bos=bos, q=q, k=k, scale=scale,
                                   units_per_kv=units_per_kv)
    work = workspace if workspace is not None else ThresholdWorkspace(units, width, rows, tiles, log_mass.device)
    if not work.fits(units, width, rows, tiles):
        raise ValueError("Threshold workspace does not match the geometry")
    m0, m1 = mandatory_cols.start, mandatory_cols.stop
    g7._normalize_v2[(units, triton.cdiv(rows, 4))](log_mass, work.total, work.mand, width, rows, m0, m1,
                                                     _pow2(width), 4)
    g7._rank_v2[(units, triton.cdiv(width, 16))](log_mass, work.total, work.scores, width, rows, m0, m1, 16,
                                                 _pow2(rows))
    if bos:
        k9._bos_fix[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, q, k, width, rows, m0,
                              q.stride(0), q.stride(1), k.stride(0), units_per_kv, float(scale), _pow2(rows),
                              q.shape[-1], num_warps=4)
    if warps is None:
        warps = 4 if width <= 256 else 8
    _threshold_tail[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, work.sorted, work.keep,
                              width, rows, cap, tiles, mandatory_tiles.start, mandatory_tiles.stop, float(lam),
                              work.bw, _pow2(cap), 4 if rows <= 32 else 8, min(1024, _pow2(tiles)), bool(bos),
                              MODES[mode], num_warps=warps)
    return work.keep


def compiled_binaries(fn=None):
    """Compiled binaries of a Triton JIT function (Triton 3.7: ``device_caches[dev][0]``; older: ``cache[dev]``)."""
    fn = _threshold_tail if fn is None else fn
    if hasattr(fn, "device_caches"):
        return [k for dc in list(fn.device_caches.values()) for k in dc[0].values()]
    return [k for c in getattr(fn, "cache", {}).values() for k in c.values()]


# ----------------------------------------------------------------------------- FP64 references

def threshold_scores(inter, mode):
    """FP64 scores ``[U, cap]`` of ``mode`` from ``gate1_13_kernels.principled_intermediates`` (no cummin)."""
    res, r0, liv = inter["res"], inter["r0"], inter["liv"]                 # [U, C, R], [U, 1, R], [U, 1, R]
    rz = res.clamp_min(0).masked_fill(~liv, 0.)
    if mode == "naive_topp":
        s = rz.amax(-1)
    elif mode == "rel_topp":
        s = (rz / r0.clamp_min(R0_FLOOR)).amax(-1)
    else:
        den = r0.clamp_min(R0_FLOOR).sqrt()
        if mode == "geo_thr":
            s = (rz / den).amax(-1)
        elif mode == "georen_thr":
            s = (rz / ((1 - rz + EPS_RENORM) * den)).amax(-1)
        else:
            x = (rz / den).masked_fill(~liv, 0.)
            n = liv.sum(-1).clamp_min(1).double()                            # [U, 1]
            if mode == "geo_l4_thr":
                s = ((x ** 4).sum(-1) / n) ** 0.25
            elif mode == "geo_rms_thr":
                s = ((x ** 2).sum(-1) / n) ** 0.5
            else:
                raise ValueError(mode)
    return torch.nan_to_num(s, nan=0.).clamp_min(0)


def first_crossing(scores, lam, caps):
    """``k_u = min(cap_u, first r with scores[u, r] <= lam)`` (``scores [U, C]`` non-increasing, ``caps [U]``)."""
    units, c = scores.shape
    r = torch.arange(c, device=scores.device)[None, :].expand(units, -1)
    caps = torch.as_tensor(caps, device=scores.device).expand(units)
    hit = torch.where((scores <= lam) & (r < caps[:, None]), r, torch.full_like(r, c))
    return torch.minimum(hit.amin(1), caps.to(r.dtype)) if c else torch.zeros(units, dtype=torch.long)


def threshold_reference(log_mass, mandatory_cols, cap, lam, *, mode="geo_thr", tiles, mandatory_tiles, bos=False,
                        q=None, k=None, scale=1., units_per_kv=4, return_k=False):
    """CPU/FP64 reference of ``select_threshold`` (same sort keys, first-crossing ``k_u``)."""
    units = log_mass.shape[0]
    cap = max(0, min(int(cap), log_mass.shape[1] - len(mandatory_cols)))
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=log_mass.device)
    keep[:, mandatory_tiles.start:mandatory_tiles.stop] = True
    if cap <= 0:
        return (keep, torch.zeros(units, dtype=torch.long)) if return_k else keep
    bos_logit = k12.bos_logit_reference(q, k, scale, units_per_kv) if bos else None
    inter = k13.principled_intermediates(log_mass, mandatory_cols, cap, bos_logit=bos_logit)
    s = threshold_scores(inter, mode)
    ku = first_crossing(s, float(lam), torch.full((units,), cap, device=log_mass.device))
    chosen = torch.arange(cap, device=log_mass.device)[None, :] < ku[:, None]
    keep.scatter_(1, inter["ids"], chosen | keep.gather(1, inter["ids"]))
    return (keep, ku) if return_k else keep
