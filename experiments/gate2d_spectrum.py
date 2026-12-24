"""Gate 2D (D-081) zero-extra-pass spectral statistics of one refresh's FP8 ``fast_lse`` tile log-masses.

Input: the per-tile natural-log masses ``log_mass [U, W, R]`` that the frozen ``Stable-dLLM`` discovery already
computes at every refresh (units ``U`` = heads x Q blocks, ``W`` tile columns incl. mandatory canvas tiles [and the DG
BOS phantom column], ``R`` query rows; ``-inf`` rows are dead), the mandatory column range and ``m0`` optional prefix
tiles. Everything below reuses the frozen ``r1_geo_row`` semantics (``k12.unit_probabilities`` /
``k13.principled_intermediates`` / ``form_scores``) in FP32 on the device; the FP64 frozen reference is used only by the
unit tests.

* Theorem 3.3 minimax curve: per unit, optional tiles sorted by the worst-row tile mass ``s_{u,j} = max_i p_{u,j,i}``;
  ``S(u, r) = max_i R_{i,r} / sqrt(max(R_{i,0}, 1e-6))`` (non-increasing in ``r``); the sorted union of all ``S`` gives
  ``lambda*(K)`` = the worst remaining normalized residual after the best ``K`` (unit, rank) picks (uncapped; ``K = 0``
  .. ``U m0``; ``lambda*(U m0) = 0``).
* normalized knee ``K_knee = argmax_K (1 - K / (U m0) - lambda*(K) / lambda*(0))`` (scale-free in both axes);
* iso-relative / iso-absolute budgets: smallest ``K`` with ``lambda*(K) <= level * lambda*(0)`` / ``<= level``;
* prefix-conditioned effective support per live row (``q = p / R_{i,0}`` over the optional tiles, BOS excluded):
  Shannon perplexity ``exp(H(q))`` and inverse participation ratio ``1 / sum q^2``; per-row coverage counts ``k_c``
  (tiles for a ``c`` share of the row's prefix mass); aggregated per unit (prefix-activity weighted rows, or the worst
  row) and per layer (unit-activity weighted);
* per fixed tier: the frozen budget (``prefix_budget(tiles, 1, s)``, quota, ``cap = min(m0, max(3, ceil(2B)))``),
  uncapped / capped ``lambda`` at ``K = U quota``, and the realized worst / activity-weighted relative residual.

All returned values are plain floats (one device -> host transfer per call).
"""
from __future__ import annotations

import math

import torch

GRID = (0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50)
REL_LEVELS = (0.5, 0.3, 0.2, 0.1, 0.05)
ABS_LEVELS = (0.3, 0.2, 0.1, 0.05, 0.02)
COVER = (0.5, 0.8, 0.9, 0.95)
TIERS = (0.99, 0.98, 0.97, 0.95, 0.90, 0.85, 0.80)
R0_FLOOR = 1e-6


def prefix_budget(tiles, mandatory, skip, *, min_optional=1):
    """Frozen ``gate1_bvsa_selectors.prefix_budget`` (re-stated so this module stays import-light)."""
    if not 0 <= skip < 1 or not 0 <= mandatory <= tiles:
        raise ValueError("Invalid physical skip target or tile geometry")
    raw = math.ceil(tiles * (1 - skip) - 1e-9) - mandatory
    return min(tiles - mandatory, max(min_optional, raw))


def plan(budget, m0, cap_mult=2.0):
    """Frozen ``gate1_10_policy.plan`` for ``geo:2`` (quota, cap): ``quota = min(m0, ceil(B))``,
    ``cap = min(m0, max(3, ceil(2 B)))``."""
    quota = min(m0, math.ceil(budget - 1e-9))
    cap = min(m0, max(3, math.ceil(cap_mult * budget)))
    return quota, cap


def probabilities(log_mass, mandatory_cols, bos_logit=None):
    """FP32 ``k12.unit_probabilities``: ``p [U, W, R]`` (tile 0 minus ``p_bos`` when ``bos_logit [U, R]`` is given),
    mandatory (+ BOS) mass ``[U, R]`` and live rows ``[U, R]``."""
    lm = log_mass.float()
    total = lm.logsumexp(1, keepdim=True)
    live = torch.isfinite(total)
    p = torch.where(live, (lm - total.masked_fill(~live, 0)).exp(), torch.zeros_like(lm))
    mand = p[:, mandatory_cols.start:mandatory_cols.stop].sum(1)
    if bos_logit is not None:
        t0 = total[:, 0].masked_fill(~live[:, 0], 0)
        pbos = torch.where(live[:, 0], (bos_logit.float() - t0).exp(), torch.zeros_like(mand))
        mand = mand + pbos
        p[:, 0] = (p[:, 0] - pbos).clamp_min(0)
    return p, mand, live[:, 0]


def minimax_scores(p, mand, live, m0, beta=0.5):
    """``S [U, m0]`` (priority of adding rank ``r`` = worst live row's normalized residual before rank ``r``), the
    sorted column ids ``[U, m0]`` and the per-row residual tensor ``res [U, m0, R]`` (``R_{i,r}``)."""
    rows = p.shape[2]
    popt = p[:, :m0]
    livef = live[:, None, :]
    key = popt.masked_fill(~livef, 0).amax(-1)                                     # [U, m0] worst-row tile mass
    order = torch.sort(key, dim=1, descending=True, stable=True).indices           # ties -> lower column first
    pk = popt.gather(1, order[..., None].expand(-1, -1, rows))
    r0 = (1 - mand).clamp_min(0)                                                     # [U, R]
    res = r0[:, None, :] - (pk.cumsum(1) - pk)
    norm = r0.clamp_min(R0_FLOOR) ** beta
    s = (res / norm[:, None, :]).masked_fill(~livef, -math.inf).amax(-1).clamp_min(0)
    return torch.nan_to_num(s, nan=0.), order, res, r0


def lambda_curve(s):
    """``lambda*(K)`` for ``K = 0 .. U m0`` (descending union of the per-unit non-increasing priorities, then 0)."""
    flat = s.flatten().sort(descending=True).values
    return torch.cat([flat, flat.new_zeros(1)])


def _first_le(curve, level):
    """Smallest index ``K`` with ``curve[K] <= level`` (curve non-increasing, ends at 0)."""
    hit = (curve <= level).nonzero()
    return int(hit[0]) if hit.numel() else curve.numel() - 1


def spectrum(log_mass, mandatory_cols, m0, *, tiles, bos_logit=None, tiers=TIERS, grid=GRID):
    """Summary statistics (plain floats) of one (refresh, layer). ``tiles`` = KV64 tiles of the layer call (the
    ``prefix_budget`` geometry; mandatory = 1 canvas tile on SDAR / LLaDA, ``tiles - m0`` on DG)."""
    units, width, rows = log_mass.shape
    out = dict(m0=int(m0), tiles=int(tiles), units=int(units), rows=int(rows))
    if m0 <= 0:
        return out
    p, mand, live = probabilities(log_mass, mandatory_cols, bos_logit)
    s, order, res, r0 = minimax_scores(p, mand, live, m0)
    curve = lambda_curve(s)
    ktot = units * m0
    dev = log_mass.device
    vals = {}
    lam0 = curve[0]
    vals["lam0"] = lam0
    safe0 = lam0.clamp_min(1e-30)
    y = curve / safe0
    x = torch.arange(ktot + 1, device=dev, dtype=torch.float32) / ktot
    gain = 1 - x - y
    kk = int(gain.argmax())
    out["knee_K"] = kk
    vals["knee_gain"] = gain[kk]
    vals["knee_y"] = y[kk]
    for g in grid:
        vals[f"y@{g:g}"] = y[min(ktot, math.ceil(g * ktot - 1e-9))]
    # iso-relative / iso-absolute budgets (fractions of U m0)
    for lv in REL_LEVELS:
        out[f"xrel@{lv:g}"] = _first_le(y, lv) / ktot
    for lv in ABS_LEVELS:
        out[f"xabs@{lv:g}"] = _first_le(curve, lv) / ktot
    # activity and effective support
    livef = live.float()
    popt = p[:, :m0]
    valid = live & (r0 > 1e-4)
    w = r0 * valid
    act_u = w.sum(-1) / rows                                                       # [U] mean prefix mass
    vals["r0_mean"] = (r0 * livef).sum() / livef.sum().clamp_min(1)
    vals["r0_max"] = (r0 * livef).amax()
    vals["frac_units_local"] = (act_u < 0.01).float().mean()
    q = popt / r0.clamp_min(1e-12)[:, None, :]
    q = q * valid[:, None, :]
    ent = -(q * torch.log(q.clamp_min(1e-30))).sum(1)                              # [U, R]
    ess_sh = torch.exp(ent)
    ess_r2 = 1. / (q * q).sum(1).clamp_min(1e-30)
    qs = torch.sort(q, dim=1, descending=True).values.cumsum(1)                    # [U, m0, R]
    wsum = w.sum(-1).clamp_min(1e-30)

    def agg(name, per_row):
        per_row = per_row * valid
        unit_w = (w * per_row).sum(-1) / wsum                                      # activity-weighted rows
        unit_max = per_row.amax(-1)                                                # worst row
        aw = act_u / act_u.sum().clamp_min(1e-30)
        vals[f"{name}_wmean"] = (aw * unit_w).sum()                                # layer: unit-activity weighted
        vals[f"{name}_umax_wmean"] = (aw * unit_max).sum()
        vals[f"{name}_max"] = unit_max.amax()
        vals[f"{name}_mean"] = unit_w.mean()
    agg("ess_sh", ess_sh)
    agg("ess_r2", ess_r2)
    for cv in COVER:
        kc = (qs < cv).sum(1).float() + 1                                          # [U, R]
        agg(f"k{int(cv * 100)}", kc.clamp_max(m0))
    # fixed tiers: frozen budgets, uncapped / capped lambda, realized relative residuals
    for t in tiers:
        b = prefix_budget(tiles, tiles - m0, t)
        quota, cap = plan(b, m0)
        k = units * quota
        tag = f"{int(round(t * 100))}"
        out[f"B@{tag}"] = int(b)
        vals[f"lam@{tag}"] = curve[min(k, ktot)]
        sc = s[:, :cap].flatten().sort(descending=True).values
        lam_cap = sc[k] if k < sc.numel() else sc.new_zeros(())
        vals[f"lamcap@{tag}"] = lam_cap
        if k < sc.numel() and k > 0:
            thr = sc[k - 1]
            ku = (s[:, :cap] >= thr).sum(1).clamp_max(cap)                          # selected ranks per unit
        else:
            ku = torch.full((units,), cap if k >= sc.numel() else 0, device=dev, dtype=torch.long)
        rk = torch.where(ku[:, None] < m0, res.gather(1, ku.clamp_max(m0 - 1)[:, None, None].expand(-1, 1, rows))[:, 0],
                         torch.zeros_like(r0)).clamp_min(0)
        rel = rk / r0.clamp_min(R0_FLOOR)
        vals[f"rmax@{tag}"] = (rk * livef).amax()
        vals[f"relw@{tag}"] = (w * rel).sum() / w.sum().clamp_min(1e-30)
    names = list(vals)
    host = torch.stack([v.float().reshape(()) if torch.is_tensor(v) else torch.tensor(float(v), device=dev)
                        for v in vals.values()]).cpu().tolist()
    out.update(dict(zip(names, host)))
    out["knee_x"] = kk / ktot
    out["knee_B"] = kk / units
    return out


def refresh_value(p_opt, r0, live, old_keep, new_keep):
    """Value of one within-canvas refresh: realized worst / activity-weighted relative residual of the OLD (stale) and
    NEW optional keep maps under the NEW masses (``p_opt [U, m0, R]``, keeps ``[U, m0]`` bool)."""
    w = r0 * live
    out = {}
    for tag, keep in (("stale", old_keep), ("fresh", new_keep)):
        cov = (p_opt * keep[:, :, None].float()).sum(1)                             # [U, R]
        rk = (r0 - cov).clamp_min(0)
        out[f"{tag}_rmax"] = (rk * live).amax()
        out[f"{tag}_relw"] = (w * rk / r0.clamp_min(R0_FLOOR)).sum() / w.sum().clamp_min(1e-30)
    inter = (old_keep & new_keep).sum()
    union = (old_keep | new_keep).sum().clamp_min(1)
    out["jaccard"] = inter.float() / union.float()
    names = list(out)
    host = torch.stack([out[n].float().reshape(()) for n in names]).cpu().tolist()
    return dict(zip(names, host))


def snap_budget(b, tiles, mandatory, tiers=TIERS, *, lo=None, hi=None):
    """Snap a continuous per-unit budget ``b`` to the sparsest tier whose frozen budget is >= ``b`` (tiers restricted
    to ``[lo, hi]`` skip; returns (tier skip, budget)). Budgets above the densest allowed tier clamp to it."""
    allowed = [t for t in sorted(tiers, reverse=True) if (lo is None or t >= lo) and (hi is None or t <= hi)]
    assert allowed
    for t in allowed:                                                               # sparsest first
        bt = prefix_budget(tiles, mandatory, t)
        if bt >= b - 1e-9:
            return t, bt
    t = allowed[-1]
    return t, prefix_budget(tiles, mandatory, t)
