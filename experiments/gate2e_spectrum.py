"""Gate 2E (D-083) zero-extra-pass spectrum of one refresh (or of the prefill probe) and the hierarchical cross-layer
minimax (``H-MMX``) solver.

Input, as in Gate 2D: the per-tile natural-log masses ``log_mass [U, W, R]`` the frozen ``Stable-dLLM`` FP8
``fast_lse`` discovery computes (``U`` = heads x Q blocks, ``W`` tile columns incl. mandatory canvas tiles [and the DG
BOS phantom column], ``R`` query rows; ``-inf`` rows are dead), the mandatory column range and ``m0`` optional tiles.

What changed vs ``gate2d_spectrum``:

* **Effective-support fix.** Gate 2D normalized the prefix-conditioned distribution by ``R_{i,0} = 1 - mandatory
  mass``. With the exact BOS fold (LLaDA) the BOS logit can exceed tile 0's own estimate, so ``R_{i,0}`` falls below
  the actual optional mass; ``q`` then sums to far more than 1 and Shannon ``exp(H)`` overflows (``s_ess_sh_n =
  508,579`` on LLaDA). Here ``q = p_opt / sum_j p_opt`` (the actual optional mass), so ``1 <= N_eff^(2) <= exp(H) <=
  m0`` by construction; rows with optional mass ``< MASS_FLOOR`` are excluded and reported.
* **Budget curves.** ``lam(b)``: the frozen capped selector's worst normalized residual at any integer per-unit budget
  ``b`` (``quota = min(m0, b)``, ``cap = min(m0, max(3, ceil(2b)))``, global top ``K = U quota`` over the units'
  first ``cap`` ranks), evaluated on a requested budget list (fine / continuous ladders instead of 4 tiers).
* **Solver.** ``solve_minimax``: greedy water-filling of ``min max_l lam_l(b_l)`` s.t. ``sum_l w_l b_l <= total``,
  ``b_l`` in a bounded per-layer candidate set; then a second pass spends the leftover on the next-worst layers
  (lexicographic). ``network_curve`` returns the equalized network curve ``Lambda*(K)``.

All returned values are plain floats / lists (one device -> host transfer per call).
"""
from __future__ import annotations

import math

import torch

R0_FLOOR = 1e-6
MASS_FLOOR = 1e-4
COVER = (0.5, 0.8, 0.9, 0.95)
# universal skip ladder for the auto-sparsity budget curves (absolute, model-independent)
SKIP_GRID = (0.995, 0.99, 0.985, 0.98, 0.975, 0.97, 0.965, 0.96, 0.955, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.88,
             0.86, 0.84, 0.82, 0.80, 0.77, 0.74, 0.70, 0.65, 0.60, 0.50)
# H-MMX per-layer multipliers of the nominal budget (fine ladder; bounded by c_layer at solve time)
MULT_GRID = (1 / 3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0, 2.3, 2.6, 3.0)


def prefix_budget(tiles, mandatory, skip, *, min_optional=1):
    """Frozen ``gate1_bvsa_selectors.prefix_budget``."""
    if not 0 <= skip < 1 or not 0 <= mandatory <= tiles:
        raise ValueError("Invalid physical skip target or tile geometry")
    raw = math.ceil(tiles * (1 - skip) - 1e-9) - mandatory
    return min(tiles - mandatory, max(min_optional, raw))


def plan(budget, m0, cap_mult=2.0):
    """Frozen ``geo:2`` (quota, cap)."""
    quota = min(m0, math.ceil(budget - 1e-9))
    cap = min(m0, max(3, math.ceil(cap_mult * budget)))
    return quota, cap


def candidate_budgets(tiles, m0, level=None, *, skips=SKIP_GRID, mults=MULT_GRID):
    """Sorted integer per-unit budgets at which ``lam(b)`` is evaluated: the universal skip ladder and, when
    ``level`` is given, the H-MMX multiplier ladder around ``prefix_budget(tiles, mand, level)``."""
    mand = tiles - m0
    out = {prefix_budget(tiles, mand, s) for s in skips}
    if level is not None:
        bn = prefix_budget(tiles, mand, level)
        out |= {max(1, min(m0, int(round(m * bn)))) for m in mults}
    return sorted(b for b in out if 1 <= b <= m0)


def probabilities(log_mass, mandatory_cols, bos_logit=None):
    """FP32 ``k12.unit_probabilities`` (as ``gate2d_spectrum.probabilities``)."""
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
    """``S [U, m0]`` (frozen ``r1_geo_row`` priority of rank ``r``; non-increasing in ``r``) and ``r0 [U, R]``."""
    rows = p.shape[2]
    popt = p[:, :m0]
    livef = live[:, None, :]
    key = popt.masked_fill(~livef, 0).amax(-1)
    order = torch.sort(key, dim=1, descending=True, stable=True).indices
    pk = popt.gather(1, order[..., None].expand(-1, -1, rows))
    r0 = (1 - mand).clamp_min(0)
    res = r0[:, None, :] - (pk.cumsum(1) - pk)
    norm = r0.clamp_min(R0_FLOOR) ** beta
    s = (res / norm[:, None, :]).masked_fill(~livef, -math.inf).amax(-1).clamp_min(0)
    return torch.nan_to_num(s, nan=0.), r0


def lam_at(s, budgets, m0):
    """Capped minimax residual ``lam(b)`` of the frozen selector at every per-unit budget in ``budgets`` (device
    tensor ``[len(budgets)]``)."""
    units = s.shape[0]
    out = []
    for b in budgets:
        quota, cap = plan(b, m0)
        k = units * quota
        if quota >= m0:
            out.append(s.new_zeros(()))
            continue
        flat = s[:, :cap].flatten()
        if k >= flat.numel():
            out.append(s[:, cap].amax() if cap < m0 else s.new_zeros(()))
        else:
            out.append(torch.topk(flat, k + 1).values[-1])
    return torch.stack(out) if out else s.new_zeros(0)


def support(p, live, m0):
    """Prefix-conditioned effective support per live row with the fixed normalization (``q`` sums to 1 over the
    optional tiles). Returns per-row tensors and the activity weights."""
    popt = p[:, :m0]
    mass = popt.sum(1)                                                              # [U, R] actual optional mass
    valid = live & (mass > MASS_FLOOR)
    q = popt / mass.clamp_min(1e-30)[:, None, :]
    q = q * valid[:, None, :]
    ent = -(q * torch.log(q.clamp_min(1e-30))).sum(1)
    ess_sh = torch.exp(ent).clamp(1., float(m0))
    ess_r2 = (1. / (q * q).sum(1).clamp_min(1e-30)).clamp(1., float(m0))
    qs = torch.sort(q, dim=1, descending=True).values.cumsum(1)
    kc = {cv: ((qs < cv).sum(1).float() + 1).clamp_max(m0) for cv in COVER}
    return dict(mass=mass, valid=valid, ess_sh=ess_sh, ess_r2=ess_r2, kc=kc)


def spectrum(log_mass, mandatory_cols, m0, *, tiles, bos_logit=None, budgets=None, tiers=(0.97, 0.95, 0.90, 0.85,
                                                                                           0.80)):
    """Summary of one (refresh or probe, layer): effective support (fixed), coverage counts, the uncapped normalized
    knee, ``lam`` at the fixed tiers and at ``budgets`` (list of ints; returned as ``curve_b`` / ``curve_lam``)."""
    units, width, rows = log_mass.shape
    out = dict(m0=int(m0), tiles=int(tiles), units=int(units), rows=int(rows))
    if m0 <= 0:
        return out
    p, mand, live = probabilities(log_mass, mandatory_cols, bos_logit)
    s, r0 = minimax_scores(p, mand, live, m0)
    sup = support(p, live, m0)
    vals = {}
    w = sup["mass"] * sup["valid"]
    act_u = w.sum(-1) / rows
    aw = act_u / act_u.sum().clamp_min(1e-30)
    wsum = w.sum(-1).clamp_min(1e-30)
    livef = live.float()
    vals["valid_frac"] = sup["valid"].float().sum() / livef.sum().clamp_min(1)
    vals["mass_mean"] = (sup["mass"] * livef).sum() / livef.sum().clamp_min(1)
    vals["r0_mean"] = (r0 * livef).sum() / livef.sum().clamp_min(1)
    vals["frac_units_local"] = (act_u < 0.01).float().mean()

    def agg(name, per_row):
        per_row = per_row * sup["valid"]
        unit_w = (w * per_row).sum(-1) / wsum
        vals[f"{name}_wmean"] = (aw * unit_w).sum()                                 # activity-weighted (rows, units)
        vals[f"{name}_umax_wmean"] = (aw * per_row.amax(-1)).sum()                  # worst row per unit
        nvalid = sup["valid"].float().sum().clamp_min(1)
        vals[f"{name}_mean"] = per_row.sum() / nvalid                               # plain mean over valid rows
        vals[f"{name}_max"] = per_row.amax()
    agg("ess_sh", sup["ess_sh"])
    agg("ess_r2", sup["ess_r2"])
    for cv, kc in sup["kc"].items():
        agg(f"k{int(cv * 100)}", kc)
    curve = torch.cat([s.flatten().sort(descending=True).values, s.new_zeros(1)])
    ktot = units * m0
    lam0 = curve[0].clamp_min(1e-30)
    x = torch.arange(ktot + 1, device=s.device, dtype=torch.float32) / ktot
    gain = 1 - x - curve / lam0
    kk = int(gain.argmax())
    vals["lam0"] = curve[0]
    fixed = [prefix_budget(tiles, tiles - m0, t) for t in tiers]
    blist = list(budgets or [])
    lam = lam_at(s, fixed + blist, m0)
    names = list(vals)
    host = torch.cat([torch.stack([v.float().reshape(()) for v in vals.values()]), lam.float()]).cpu().tolist()
    out.update(dict(zip(names, host[:len(names)])))
    lam_h = host[len(names):]
    for t, b, v in zip(tiers, fixed, lam_h[:len(fixed)]):
        tag = f"{int(round(t * 100))}"
        out[f"B@{tag}"] = int(b)
        out[f"lamcap@{tag}"] = v
    if blist:
        out["curve_b"] = [int(b) for b in blist]
        out["curve_lam"] = lam_h[len(fixed):]
    out["knee_x"] = kk / ktot
    out["knee_B"] = kk / units
    return out


# ================================================================================================ solver
def _lam_lookup(curve):
    """``curve`` = (budgets ascending, lam) -> sorted list of (b, lam) with lam made non-increasing (running min)."""
    bs, ls = curve
    pairs = sorted(zip(bs, ls))
    out, run = [], math.inf
    for b, v in pairs:
        run = min(run, v)
        out.append((int(b), float(run)))
    return out


def lam_of(curve, b):
    """``lam`` at budget ``b`` from the largest evaluated budget ``<= b`` (conservative: ``lam`` is non-increasing, so
    the residual at a smaller evaluated budget upper-bounds the true one)."""
    best = None
    for bb, v in _lam_lookup(curve):
        if bb <= b + 1e-9:
            best = v
    if best is None:
        best = _lam_lookup(curve)[0][1]
    return best


def solve_minimax(curves, total, lo, hi, weight=None):
    """Greedy discrete minimax water-filling across layers.

    ``curves[l] = (budgets, lam)`` (per-unit budgets of layer ``l`` and its capped minimax residual), ``total`` the
    budget cap of ``sum_l weight_l * b_l``, ``lo[l]`` / ``hi[l]`` the per-layer bounds. Every layer starts at its
    smallest candidate >= ``lo``; the current worst layer is upgraded to its next candidate while the budget allows
    (exact minimax for non-increasing ``lam``: the max can only fall by upgrading the argmax layer). A second pass
    then spends the leftover on the remaining layers in descending ``lam`` order (lexicographic). Returns
    ``{layer: budget}`` and the achieved max ``lam``."""
    weight = weight or {l: 1.0 for l in curves}
    cand, pos = {}, {}
    for l, cv in curves.items():
        pts = [(b, v) for b, v in _lam_lookup(cv) if lo[l] - 1e-9 <= b <= hi[l] + 1e-9]
        if not pts:
            b = int(round(min(max(lo[l], 1), hi[l])))
            pts = [(b, lam_of(cv, b))]
        cand[l] = pts
        pos[l] = 0
    spent = sum(weight[l] * cand[l][0][0] for l in cand)

    def cur(l):
        return cand[l][pos[l]][1]
    while True:
        worst = max(cand, key=lambda l: (cur(l), -l))
        if pos[worst] + 1 >= len(cand[worst]):
            break                                           # the argmax layer is at its bound: the max cannot fall
        cost = weight[worst] * (cand[worst][pos[worst] + 1][0] - cand[worst][pos[worst]][0])
        if spent + cost > total + 1e-9:
            break                                           # upgrading the argmax does not fit: the max cannot fall
        spent += cost
        pos[worst] += 1
    # lexicographic pass: spend what is left on the next-worst layers
    order = sorted(cand, key=lambda l: (-cur(l), l))
    progress = True
    while progress:
        progress = False
        for l in order:
            if pos[l] + 1 < len(cand[l]):
                cost = weight[l] * (cand[l][pos[l] + 1][0] - cand[l][pos[l]][0])
                if spent + cost <= total + 1e-9:
                    spent += cost
                    pos[l] += 1
                    progress = True
                    break
        order = sorted(cand, key=lambda l: (-cur(l), l))
    alloc = {l: cand[l][pos[l]][0] for l in cand}
    return alloc, max(cur(l) for l in cand), spent


def network_curve(curves, totals, lo, hi):
    """Equalized network minimax curve ``Lambda*(K)`` at each total per-unit budget in ``totals``."""
    return [solve_minimax(curves, t, lo, hi)[1] for t in totals]


def uniform_max(curves, b):
    """Worst-layer ``lam`` when every layer gets per-unit budget ``b`` (the fixed tier)."""
    return max(lam_of(cv, b) for cv in curves.values())


def network_knee(specs, skip_range=(0.50, 0.995)):
    """Kneedle knee of the equalized network curve ``Lambda*(K)`` of one request (zero calibration: the only fixed
    choice is the skip range ``[0.50, 0.995]``, model and length independent).

    ``K`` runs over the totals of uniform skips on ``SKIP_GRID`` inside the range; both axes are min-max normalized and
    the knee is ``argmin (x_n + y_n)``. Returns ``(knee skip, grid, totals, lams)`` or ``None`` (flat curve)."""
    curves = {l: (s["curve_b"], s["curve_lam"]) for l, s in specs.items() if s.get("curve_b")}
    if not curves:
        return None
    lo = {l: 1.0 for l in curves}
    hi = {l: float(specs[l]["m0"]) for l in curves}
    grid = [g for g in SKIP_GRID if skip_range[0] <= g <= skip_range[1]]                 # sparsest first
    tots = [sum(prefix_budget(specs[l]["tiles"], specs[l]["tiles"] - specs[l]["m0"], g) for l in curves) for g in grid]
    lams = network_curve(curves, tots, lo, hi)
    x = [t / tots[-1] for t in tots]
    ymax, ymin = max(lams), min(lams)
    if ymax - ymin <= 1e-9 or x[-1] - x[0] <= 1e-9:
        return None
    xn = [(v - x[0]) / (x[-1] - x[0]) for v in x]
    yn = [(v - ymin) / (ymax - ymin) for v in lams]
    k = min(range(len(grid)), key=lambda i: (xn[i] + yn[i], -grid[i]))
    return grid[k], grid, tots, lams
