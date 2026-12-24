"""Gate 3 pure-systems serving kernels (D-058; ZERO algorithmic change to ``Primal R1-Geo(B) + fast_lse``).

The frozen ``experiments/gate1_13_kernels.py`` (``select_principled``, ``llada_fp8_fast_lse_discovery``) and
``experiments/gate1_11_kernels.py`` are imported read-only; nothing here changes their numerics.

* ``fast_lse_launch`` / ``fast_lse``: the adopted Gate 1.13 ``lse`` launch table (``fast_lse_adoption.json``) extended
  with SDAR KV-head counts (``kv = 8`` = SDAR B=1, ``kv = 64`` = SDAR B=8; ``kv = 32`` = SDAR B=4 / LLaDA B=8 keeps
  its row unless the Stage 1A sweep adopts a faster one). Only ``(tpp, tpi, warps, stages)`` change: every program
  writes each optional tile's ``lse`` independently, the frozen numerics (``split = 0``, ``deg = 3``, inline PTX
  ``lg2.approx.ftz.f32``) are untouched, and the Stage 1A sweep adopts a row only when its output is bitwise equal
  (max |diff| = 0.0) to the frozen launch on every benched and unseen length.
* ``select_principled_fast``: bitwise-identical keep maps to ``k13.select_principled`` (``form = "r1_geo_row"``,
  ``floor = 0``). The per-unit ranking path (Gate 1.7 ``_normalize_v2`` / ``_rank_v2``, Gate 1.9 ``_bos_fix``,
  Gate 1.13 ``_principled_tail``) is launched unchanged into the same ``FloorWorkspace``; only the global top-``K``
  commit changes. The frozen commit runs ONE CTA per request and finds the ``need``-th largest priority by a
  2048-key 64-bit register sort (``per * bc <= 2048``), a 31-step int32 binary search (``<= 4096``) or the
  multi-launch torch ``topk`` fallback (``> 4096``). The fast commit ``_radix_commit`` keeps the one-CTA layout and
  every line after the threshold (strict winners, rank-major tie order ``(lower rank, lower unit)``, keep-row
  writes) and finds the same threshold by a 4-pass radix select (``tl.histogram``, 8 / 8 / 8 / 7 bits). For every
  reachable priority (``_principled_tail`` stores ``max(best, 0) >= +0.0`` or ``-1``) the three frozen paths and the
  radix commit select the same set. Capture-safe (no host sync, no allocation with a workspace).
* ``dispatch``: per-geometry fallback rule. ``select_principled_fast`` runs the commit the Stage 1B bench adopted
  for the geometry (``radix``, or the frozen function's own search path ``commit_sort=False``) and calls the frozen
  ``select_principled`` everywhere else (``install_selector_adoption``).
"""
from __future__ import annotations

import json

import torch
import triton
import triton.language as tl

from experiments import gate1_7_dllm_kernels as g7
from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10
from experiments import gate1_13_kernels as k13

_pow2 = k13._pow2


# ----------------------------------------------------------------------------------------- fast_lse launch table
# Gate 3 rows (SDAR KV-head counts); merged ahead of the adopted Gate 1.13 rows (first match wins after sorting by
# (max_kv, max_tiles)). Filled by ``install_fast_lse_adoption`` from ``gate3_fast_lse_adoption.json``.
SDAR_ROWS: tuple = ()


def fast_lse_table():
    return tuple(SDAR_ROWS) + tuple(k13.LLADA_FAST_TABLE)


def fast_lse_launch(kv_heads, tiles):
    return k13.llada_fast_launch(kv_heads, tiles, table=fast_lse_table())


def fast_lse(q, k, k8, chan, scale, m0, length, *, out=None):
    """The frozen ``llada_fp8_fast_lse_discovery`` with the Gate 3 launch row of ``(kv, tiles)``."""
    kv = k.shape[0] if k.dim() == 3 else k.shape[0] * k.shape[1]
    return k13.llada_fp8_fast_lse_discovery(q, k, k8, chan, scale, m0, length, out=out,
                                            cfg=fast_lse_launch(kv, k10.tile_count(length)))


def install_fast_lse_adoption(path):
    global SDAR_ROWS
    doc = json.loads(open(path).read())
    SDAR_ROWS = tuple(dict(r) for r in doc.get("adopted_rows", ()))
    return doc


# ----------------------------------------------------------------------------------------- fast exact commit
P_SORT, P_SEARCH, P_TORCH = 0, 1, 2


def frozen_path(per, bc, commit_sort=None):
    """The frozen ``select_principled`` commit path of a geometry (same rule, same constants)."""
    if _pow2(per) * bc > 4096:
        return P_TORCH
    sort = _pow2(per) * bc <= k10.SORT_LIMIT if commit_sort is None else commit_sort
    return P_SORT if sort else P_SEARCH


@triton.jit
def _radix_digit(w, cand, remaining, SHIFT: tl.constexpr, BITS: tl.constexpr, N: tl.constexpr):
    """One MSB-first radix pass: the digit ``d`` of the ``remaining``-th largest candidate key, the count of
    candidates with a strictly larger digit, and the candidates of digit ``d``."""
    digit = (w >> SHIFT) & ((1 << BITS) - 1)
    hist = tl.histogram(digit, 1 << BITS, mask=cand)
    bins = tl.arange(0, 1 << BITS)
    suffix = tl.sum(hist, 0) - tl.cumsum(hist, 0) + hist             # count(digit >= d)
    d = tl.sum((suffix >= remaining).to(tl.int32), 0) - 1
    above = tl.sum(tl.where(bins > d, hist, 0), 0)
    return d, above, cand & (digit == d)


@triton.jit(do_not_specialize=["UB", "CAP", "KTOT", "T", "M0", "M1"])
def _radix_commit(Rmat, Ids, Keep, UB, CAP, KTOT, T, M0, M1, BC: tl.constexpr, BU: tl.constexpr, BT: tl.constexpr):
    """Frozen ``k10._floor_commit`` (FLOOR = 0, FIXED = -1, MARGINAL = False) with the 31-step int32 binary search
    for the threshold ``v = max{v in [0, 0x7F800000] : count(hi >= v) >= need}`` replaced by a 4-pass radix
    select (8 / 8 / 8 / 7 bits) of the ``need``-th largest ``min(hi, 0x7F800000)`` over the non-negative keys
    (``v = 0`` when fewer than ``need`` exist) - the same ``v`` for every input. Everything after the threshold
    (strict winners, rank-major tie order, keep-row writes) is the frozen code."""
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
    if left == rem:      # every remaining candidate is needed: the threshold is their minimum (exact shortcut)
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
    # ties at the threshold: lower rank first, then lower unit. The frozen rank-major cumsum over trans(eq) equals
    # (eq count of every lower rank) + (column cumsum over units) - same integers, no transposes.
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


def rank_commit(work, per, batch, cap, total, mandatory_tiles, *, path=None, warps=None):
    """Fast exact commit into ``work.keep`` from ``work.rmat`` / ``work.ids`` (frozen tail layout). ``path`` is
    informational: for every reachable priority (finite, >= +0.0; ``_principled_tail`` stores ``max(best, 0)``
    or -1) the frozen sort / search / torch commits select the same set, which this kernel reproduces."""
    units, tiles = work.keep.shape
    n = _pow2(per) * work.bc
    if warps is None:
        warps = 4 if n <= 2048 else 8 if n <= 4096 else 16
    _radix_commit[(batch,)](work.rmat, work.ids, work.keep, per, cap, int(total), tiles, mandatory_tiles.start,
                            mandatory_tiles.stop, work.bc, _pow2(per), min(256, _pow2(tiles)), num_warps=warps)
    return work.keep


def ranking(log_mass, mandatory_cols, cap, *, form, bos, q, k, scale, units_per_kv, workspace, floor=0):
    """The frozen per-unit ranking launches of ``k13.select_principled`` (normalise, rank, bos fix, principled tail)
    into ``workspace`` - copied launch-for-launch (same kernels, grids, constants, warps)."""
    units, width, rows = log_mass.shape
    work = workspace
    m0, m1 = mandatory_cols.start, mandatory_cols.stop
    g7._normalize_v2[(units, triton.cdiv(rows, 4))](log_mass, work.total, work.mand, width, rows, m0, m1,
                                                     _pow2(width), 4)
    g7._rank_v2[(units, triton.cdiv(width, 16))](log_mass, work.total, work.scores, width, rows, m0, m1, 16,
                                                 _pow2(rows))
    if bos:
        k9._bos_fix[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, q, k, width, rows, m0,
                              q.stride(0), q.stride(1), k.stride(0), units_per_kv, float(scale), _pow2(rows),
                              q.shape[-1], num_warps=4)
    mode, qc, beta, crel, tau = k13._tail_args(form)
    k13._principled_tail[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, work.sorted, work.rmat,
                                   work.ids, width, rows, cap, floor, beta, crel, tau, work.bw, work.bc,
                                   _pow2(rows), 4 if rows <= 32 else 8, bos, mode, qc,
                                   num_warps=4 if width <= 256 else 8)


# Geometries (per-request units, bc) on which Stage 1B adopted the fast commit (installed from
# ``selector_adoption.json``); empty = always frozen.
FAST_GEOMS: set = set()
FAST_CFG: dict = {}


def install_selector_adoption(path):
    """Install ``selector_adoption.json``: per adopted ``(per, bc, batch)`` the commit (``radix`` = Gate 3
    ``_radix_commit``; ``search`` = the frozen ``select_principled(commit_sort=False)`` 31-step search, the same
    selected set on every reachable priority) and its warps."""
    doc = json.loads(open(path).read())
    FAST_GEOMS.clear()
    FAST_CFG.clear()
    for g in doc.get("adopted", ()):
        key = (int(g["per"]), int(g["bc"]), int(g["batch"]))
        FAST_GEOMS.add(key)
        FAST_CFG[key] = dict(commit=str(g["commit"]), warps=int(g.get("warps", 0)) or None)
    return doc


def dispatch(per, bc, batch, form, floor):
    """The adopted commit of this geometry (``r1_geo_row``, zero floor), or None (frozen ``select_principled``)."""
    if form != "r1_geo_row" or int(floor) != 0 or (per, bc, batch) not in FAST_GEOMS:
        return None
    return FAST_CFG[(per, bc, batch)]["commit"]


def select_principled_fast(log_mass, mandatory_cols, cap, total, *, form="r1_geo_row", tiles, mandatory_tiles,
                           batch=1, bos=False, q=None, k=None, scale=1., units_per_kv=4, workspace=None,
                           commit_sort=None, floor=0, force=None, warps=None):
    """``k13.select_principled`` with the adopted fast commit of the geometry (``force`` = ``"radix"`` /
    ``"search"`` / ``"frozen"`` overrides the adoption for tests and benches). Bitwise-identical keep map."""
    units, width, rows = log_mass.shape
    if form not in k13.FORMS:
        raise ValueError(f"Unknown principled form {form}")
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if units % batch or mandatory_cols.stop != width or width > 4096:
        raise ValueError("Unsupported principled geometry")
    capc = max(0, min(cap, width - len(mandatory_cols)))
    per = units // batch
    bc = _pow2(max(capc, 1))
    if force is True:
        force = "radix"
    commit = dispatch(per, bc, batch, form, floor) if force is None else force
    if form != "r1_geo_row" or int(floor) != 0 or not log_mass.is_cuda:
        commit = None
    kw = dict(form=form, tiles=tiles, mandatory_tiles=mandatory_tiles, batch=batch, bos=bos, q=q, k=k, scale=scale,
              units_per_kv=units_per_kv, workspace=workspace, floor=floor)
    if commit in (None, "frozen"):
        return k13.select_principled(log_mass, mandatory_cols, cap, total, commit_sort=commit_sort, **kw)
    if commit == "search":
        return k13.select_principled(log_mass, mandatory_cols, cap, total, commit_sort=False, **kw)
    work = workspace or k10.FloorWorkspace(units, width, rows, capc, tiles, log_mass.device)
    assert work.bc == bc and work.keep.shape == (units, tiles)
    ranking(log_mass, mandatory_cols, capc, form=form, bos=bos, q=q, k=k, scale=scale, units_per_kv=units_per_kv,
            workspace=work, floor=0)
    if warps is None:
        warps = FAST_CFG.get((per, bc, batch), {}).get("warps")
    return rank_commit(work, per, batch, capc, total, mandatory_tiles, warps=warps)
