"""Gate 1.17 kernels: Conditional Post-Sink Top-p threshold selection (``rel_topp`` / ``rel_damp``), zero
``_floor_commit``.

For every unit ``u`` (one query head x one query block) the selector keeps the mandatory tiles plus the first ``k_u``
optional tiles in the unit's descending order of worst-row tile mass, where::

    k_u = min(cap_u, min{k >= 0 : S(u, k) <= lambda}),
    rel_topp  S(u, r) = max_{i live} R_{i,r} / max(R_{i,0}, 1e-6)       (conditional post-sink omitted mass),
    rel_damp  S(u, r) = max_{i live} R_{i,r} / (R_{i,0} + 0.01)          (Laplace-damped, fixed delta = 0.01),

with the frozen exact ``bos_subtract`` row residuals ``R_{i,r} = 1 - p_mand,i - p_bos,i - sum_{m<r} p_{i,pi(m)}``
(``R_{i,0}`` = the row's optional prefix mass after moving BOS-0 into the mandatory mass). Both scores are pointwise
maxima over live rows of per-row non-increasing sequences divided by an ``r``-independent positive constant, so they
are monotone non-increasing in ``r`` (0 ``cummin``) and the first-crossing ``k_u`` is a contiguous prefix even under
1-ulp FP32 non-monotonicity. ``rel_topp`` is exactly ``max_i R_{i,r}/R_{i,0} <= lambda  <=>  conditional coverage
>= 1 - lambda``; ``rel_damp`` adds ONE FP32 add per row and shuts a unit off (``k_u = 0``) iff every live row has
``R_{i,0} <= lambda / (1 - lambda) * 0.01`` (dead >= 96-99 % BOS/local heads), with 0 ``log2`` / ``exp2`` / ``floor``.

The per-unit ranking and exact BOS-0 accounting are the frozen ones, launched exactly as Gate 1.16
``select_threshold`` launches them (Gate 1.7 ``_normalize_v2`` / ``_rank_v2``, Gate 1.9 ``_bos_fix``), imported
read-only; only the tail (``_cond_tail``, one Triton program per unit, the Gate 1.16 ``_threshold_tail`` structure
with the two conditional scores) is new. ``rel_topp`` here is bit-identical to Gate 1.16 ``MODES['rel_topp']``.
Runtime geometry (``T, R, CAP, TK, MK0, MK1, LAM``) is ``do_not_specialize`` (0 recompiles on unseen lengths inside
power-of-two ``BT / BC / BK`` buckets); the chain is host-sync-free with the preallocated Gate 1.16
``ThresholdWorkspace`` and captures into one CUDA graph. FP64 references: ``cond_scores``, ``cond_reference``.
"""
import torch
import triton
import triton.language as tl

from experiments import gate1_7_dllm_kernels as g7
from experiments import gate1_9_kernels as k9
from experiments import gate1_12_kernels as k12
from experiments import gate1_13_kernels as k13
from experiments import gate1_16_kernels as k16

KV_TILE = 64
R0_FLOOR = 1e-6
DELTA = 0.01
INTERPRET = k9.INTERPRET
COND_MODES = {"rel_topp": 0, "rel_damp": 1}
SHORT = {"rel": "rel_topp", "damp": "rel_damp"}
CAP_LAWS = k16.CAP_LAWS
cap_of = k16.cap_of
ThresholdWorkspace = k16.ThresholdWorkspace
_pow2 = k16._pow2


def zero_tile_cutoff(lam, delta=DELTA):
    """``rel_damp``: a unit gets 0 optional tiles iff every live row has ``R_{i,0} <= lam / (1 - lam) * delta``."""
    return float("inf") if lam >= 1 else lam / (1 - lam) * delta


@triton.jit(do_not_specialize=["T", "R", "CAP", "TK", "MK0", "MK1", "LAM"])
def _cond_tail(LM, Total, Mandatory, Scores, Pbos, Sorted, Keep, T, R, CAP, TK, MK0, MK1, LAM,
               BT: tl.constexpr, BC: tl.constexpr, RB: tl.constexpr, BK: tl.constexpr, BOS: tl.constexpr,
               MODE: tl.constexpr):
    """Per unit after the parallel normalise / rank (/ bos fix): descending sort of the tile keys, exact row residuals
    of the top-``CAP`` ranks, the conditional score per rank (``MODE`` 0 ``rel_topp``, 1 ``rel_damp``), ``k_u`` =
    first rank with score ``<= LAM`` and the unit's keep row written directly (mandatory ``[MK0, MK1)`` + first
    ``k_u`` ranked columns)."""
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
        if MODE == 0:
            best = tl.maximum(best, tl.max(res / tl.maximum(rz, 1e-6)[None, :], 1))
        else:
            best = tl.maximum(best, tl.max(res / (rz + 0.01)[None, :], 1))
    nok = tl.sum(ok.to(tl.int32), 0)
    k = tl.min(tl.where(ok & (best <= LAM), rank, nok), 0)
    chosen = ok & (rank < k)
    for t0 in range(0, TK, BK):
        t = t0 + tl.arange(0, BK)
        tl.store(Keep + u.to(tl.int64) * TK + t, (t >= MK0) & (t < MK1), t < TK)
    tl.debug_barrier()
    tl.store(Keep + u.to(tl.int64) * TK + col, chosen, chosen)


def select_threshold(log_mass, mandatory_cols, cap, lam, *, mode="rel_topp", tiles, mandatory_tiles, bos=False,
                     q=None, k=None, scale=1., units_per_kv=4, workspace=None, warps=None):
    """Keep map ``[U, tiles]`` of the conditional rule ``mode`` (``rel_topp`` / ``rel_damp``) at threshold ``lam``
    and per-unit cap ``cap``; any other Gate 1.16 mode is delegated to ``gate1_16_kernels.select_threshold``.

    Same arguments as Gate 1.16 ``select_threshold``: identity columns with the mandatory columns last
    (``mandatory_cols.stop == width``; DiffusionGemma passes the bos-phantom column as mandatory, ``width = tiles +
    1``); ``bos`` (LLaDA / SDAR) moves token 0's exact probability from tile 0 into the mandatory mass. Four launches,
    no host sync, no allocation with a workspace."""
    if mode not in COND_MODES:
        return k16.select_threshold(log_mass, mandatory_cols, cap, lam, mode=mode, tiles=tiles,
                                    mandatory_tiles=mandatory_tiles, bos=bos, q=q, k=k, scale=scale,
                                    units_per_kv=units_per_kv, workspace=workspace, warps=warps)
    units, width, rows = log_mass.shape
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if mandatory_cols.stop != width or width > 4096 or mandatory_tiles.stop != tiles:
        raise ValueError("Unsupported threshold geometry")
    cap = max(0, min(int(cap), width - len(mandatory_cols)))
    if not log_mass.is_cuda and not INTERPRET:
        return cond_reference(log_mass, mandatory_cols, cap, lam, mode=mode, tiles=tiles,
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
    _cond_tail[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, work.sorted, work.keep,
                         width, rows, cap, tiles, mandatory_tiles.start, mandatory_tiles.stop, float(lam),
                         work.bw, _pow2(cap), 4 if rows <= 32 else 8, min(1024, _pow2(tiles)), bool(bos),
                         COND_MODES[mode], num_warps=warps)
    return work.keep


def compiled_binaries(fn=None):
    """Compiled binaries of ``_cond_tail`` (or ``fn``), Triton 3.7 ``device_caches`` aware."""
    return k16.compiled_binaries(_cond_tail if fn is None else fn)


# ----------------------------------------------------------------------------- FP64 references

def cond_scores(inter, mode):
    """FP64 scores ``[U, cap]`` of ``mode`` from ``gate1_13_kernels.principled_intermediates`` (no cummin)."""
    res, r0, liv = inter["res"], inter["r0"], inter["liv"]                 # [U, C, R], [U, 1, R], [U, 1, R]
    rz = res.clamp_min(0).masked_fill(~liv, 0.)
    if mode == "rel_topp":
        s = (rz / r0.clamp_min(R0_FLOOR)).amax(-1)
    elif mode == "rel_damp":
        s = (rz / (r0 + DELTA)).amax(-1)
    else:
        return k16.threshold_scores(inter, mode)
    return torch.nan_to_num(s, nan=0.).clamp_min(0)


def cond_reference(log_mass, mandatory_cols, cap, lam, *, mode="rel_topp", tiles, mandatory_tiles, bos=False,
                   q=None, k=None, scale=1., units_per_kv=4, return_k=False):
    """CPU/FP64 reference of ``select_threshold`` for ``rel_topp`` / ``rel_damp`` (same sort keys, first crossing)."""
    units = log_mass.shape[0]
    cap = max(0, min(int(cap), log_mass.shape[1] - len(mandatory_cols)))
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=log_mass.device)
    keep[:, mandatory_tiles.start:mandatory_tiles.stop] = True
    if cap <= 0:
        return (keep, torch.zeros(units, dtype=torch.long)) if return_k else keep
    bos_logit = k12.bos_logit_reference(q, k, scale, units_per_kv) if bos else None
    inter = k13.principled_intermediates(log_mass, mandatory_cols, cap, bos_logit=bos_logit)
    s = cond_scores(inter, mode)
    ku = k16.first_crossing(s, float(lam), torch.full((units,), cap, device=log_mass.device))
    chosen = torch.arange(cap, device=log_mass.device)[None, :] < ku[:, None]
    keep.scatter_(1, inter["ids"], chosen | keep.gather(1, inter["ids"]))
    return (keep, ku) if return_k else keep


def deadhead_problem(units, width, rows, *, sink_mass, active_units, gen, active_sink=0.5, needle_mass=0.3):
    """Synthetic log masses ``[U, width, R]`` (mandatory column last, ``m0 = width - 1`` optional tiles) for the
    Stage 1 dead-head check. The mandatory column carries the exact mandatory + BOS-0 sink mass ``M_i`` (what
    ``bos_subtract`` moves out of the optional prefix), so ``R_{i,0} = 1 - M_i``:

    * dead units ``[active_units, U)``: ``M_i = sink_mass`` (e.g. 0.995 = a 99.5 %-BOS head) and the optional
      ``1 - sink_mass`` spread diffusely (log-normal tile weights) over all ``m0`` tiles;
    * active units ``[0, active_units)``: ``M_i = active_sink``, one needle tile holding ``needle_mass`` and the rest
      diffuse (a retrieval head whose needle must be kept)."""
    import math
    opt = width - 1
    w = torch.randn(units, opt, rows, generator=gen) * 0.5
    w = torch.softmax(w, 1)                                                  # diffuse optional distribution
    lm = torch.empty(units, width, rows)
    dead_opt = max(1 - sink_mass, 1e-12)
    lm[:, :opt] = torch.log(w * dead_opt)
    lm[:, opt] = math.log(sink_mass)
    hot = torch.randint(0, opt, (max(active_units, 1),), generator=gen)
    for u in range(active_units):
        rest = 1 - active_sink - needle_mass
        wu = w[u].clone()
        wu[hot[u]] = 0.
        wu = wu / wu.sum(0, keepdim=True)
        lm[u, :opt] = torch.log(wu * rest)
        lm[u, hot[u]] = math.log(needle_mass)
        lm[u, opt] = math.log(active_sink)
    return lm.contiguous(), range(opt, width), hot[:active_units]
