"""Gate 2G (D-087) math: the quantities every Stage 1 screen needs, as plain functions (CPU-testable; the GPU capture
calls the same functions on device tensors).

D1 -- fullest plan within one slowdown allowance under an unknown adaptive block length ``n >= 1``
    A block of ``n`` denoising calls with refresh every ``r`` calls costs ``T(n) = A + n U + ceil(n / r) (F - U)``
    (``F`` refresh step, ``U`` held step, ``A`` once-per-block commit). ``T(n) / n`` is affine in
    ``(ceil(n / r) / n, 1 / n)`` and every integer ``n`` lies in the triangle with vertices ``n = 1``, ``n = r`` and
    ``n -> inf``; a ratio of two such affine costs is quasi-linear, so the worst ratio of a plan to the fastest plan at
    the same ``n`` over all ``n`` is attained at one of the three vertices (``vertex_costs`` / ``worst_ratios``).

D2 -- multi-row block union demand ``D_u = sum_j max_i p_{u,i,j}`` over optional tiles (live rows), its within-row
    permuted null (each row's optional tile identities permuted independently: every single-row entropy / coverage
    count is preserved, cross-row overlap is destroyed) and row-max envelope support.

D3 -- whole-output L2 perturbation ``||p - q||^2 = sum_drop p_j^2 + (R / (1 - R))^2 sum_kept p_j^2`` (``q`` the
    renormalized kept weights incl. mandatory and BOS mass, ``R`` the dropped mass) from tile masses only; the exact
    attention-output error of a keep map from real Q / K / V (per head-row, tile partial outputs, BOS folded);
    Excess-Signal Top-p: per row the above-uniform excess ``e_j = (q_j - 1/J)_+`` of the prefix-conditioned optional
    distribution and the smallest count whose top excess reaches a share ``p`` of ``sum_j e_j``.

lam_at cap term -- the capped minimax optimum of Theorem 3.3 is ``max{lambda*, max_u S_u(c_u)}``; Gates 2D-2F
    returned only ``lambda*`` (the (K+1)-th legal priority). ``lam_corrected`` adds the cap term; ``brute_capped``
    is the exhaustive reference used by the unit tests.
"""
from __future__ import annotations

import itertools
import math

import torch

R0_FLOOR = 1e-6
MASS_FLOOR = 1e-4
LADDER = (0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.75, 0.70, 0.60, 0.50)
P_GRID = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
PERM_SEEDS = 16


# ================================================================================================ D1
def vertex_costs(F, U, A, r=4):
    """Per-call cost at the three vertices ``n = 1``, ``n = r``, ``n -> inf`` of ``T(n) / n``."""
    return (F + A, (F + (r - 1) * U + A) / r, (F + (r - 1) * U) / r)


def block_cost(F, U, A, n, r=4):
    return A + n * U + math.ceil(n / r) * (F - U)


def worst_ratios(costs, r=4, n_max=None):
    """``costs[plan] = (F, U, A)`` -> ``{plan: worst ratio to the fastest plan at the same n}`` over ``n >= 1`` (three
    vertices; with ``n_max`` the exact maximum over ``n = 1 .. n_max`` instead)."""
    if n_max is None:
        v = {p: vertex_costs(*c, r=r) for p, c in costs.items()}
        best = [min(v[p][i] for p in v) for i in range(3)]
        return {p: max(v[p][i] / best[i] for i in range(3)) for p in v}
    out = {p: 0.0 for p in costs}
    for n in range(1, n_max + 1):
        t = {p: block_cost(*c, n, r=r) for p, c in costs.items()}
        b = min(t.values())
        for p in t:
            out[p] = max(out[p], t[p] / b)
    return out


def choose_fullest(ratios, fullness, delta):
    """Fullest plan whose worst ratio is ``<= 1 + delta`` (ties -> lower ratio); if none, the minimum worst ratio
    (flagged). Returns (plan, feasible)."""
    ok = [p for p in ratios if ratios[p] <= 1 + delta + 1e-12]
    if ok:
        return max(ok, key=lambda p: (fullness[p], -ratios[p])), True
    return min(ratios, key=lambda p: ratios[p]), False


# ================================================================================================ tile masses
def tile_probs(log_mass, mandatory_cols, bos_logit=None):
    """FP32 tile probabilities of a ``[U, W, R]`` natural-log mass with the BOS token folded out of tile 0
    (``gate2e_spectrum.probabilities`` convention). Returns ``p [U, W, R]`` (BOS removed), ``pbos [U, R]``,
    ``live [U, R]``. With a DG phantom column the BOS is already a mandatory column and ``bos_logit`` is None."""
    lm = log_mass.float()
    total = lm.logsumexp(1, keepdim=True)
    live = torch.isfinite(total)
    p = torch.where(live, (lm - total.masked_fill(~live, 0)).exp(), torch.zeros_like(lm))
    pbos = torch.zeros_like(p[:, 0])
    if bos_logit is not None:
        t0 = total[:, 0].masked_fill(~live[:, 0], 0)
        pbos = torch.where(live[:, 0], (bos_logit.float() - t0).exp(), torch.zeros_like(pbos))
        pbos = torch.minimum(pbos, p[:, 0])
        p[:, 0] = (p[:, 0] - pbos).clamp_min(0)
    return p, pbos, live[:, 0]


def l2_pred(p, pbos, keep):
    """Expected squared output error ``||p - q||^2`` per (unit, row) of a keep map (``keep [U, W]`` bool over the same
    columns as ``p [U, W, R]``; mandatory columns must be kept; the BOS mass ``pbos`` is always kept) and the dropped
    mass ``R``. Returns (pred, R)."""
    k = keep[:, :, None].to(p.dtype)
    p2 = p * p
    R = (p * (1 - k)).sum(1)
    kept_sq = (p2 * k).sum(1) + pbos * pbos
    drop_sq = (p2 * (1 - k)).sum(1)
    Rc = R.clamp(0, 1 - 1e-6)
    return drop_sq + (Rc / (1 - Rc)) ** 2 * kept_sq, R


def excess_counts(p_opt, live, grid=P_GRID):
    """Excess-Signal Top-p per (unit, row): ``q`` = prefix-conditioned optional distribution (``p_opt [U, m0, R]``),
    ``e = (q - 1/J)_+`` with ``J = m0``; count = smallest ``k`` whose top-k excess reaches ``p * sum e`` (0 when the
    row is exactly uniform or dead). Returns ``{p: [U, R] long}`` and the total excess ``[U, R]`` (= TV to uniform)."""
    U, J, R = p_opt.shape
    mass = p_opt.sum(1)
    valid = live & (mass > MASS_FLOOR)
    q = p_opt / mass.clamp_min(1e-30)[:, None, :]
    e = (q - 1.0 / J).clamp_min(0) * valid[:, None, :]
    tot = e.sum(1)
    cs = torch.sort(e, dim=1, descending=True).values.cumsum(1)
    out = {}
    for pp in grid:
        need = (pp * tot)[:, None, :] - 1e-9
        k = (cs < need).sum(1) + 1
        out[pp] = torch.where(tot > 1e-12, k.clamp_max(J), torch.zeros_like(k))
    return out, tot


def excess_dropped(p_opt, keep_opt):
    """Above-uniform excess left out by a keep map (``keep_opt [U, m0]`` or ``[U, m0, R]``) per (unit, row)."""
    U, J, R = p_opt.shape
    q = p_opt / p_opt.sum(1).clamp_min(1e-30)[:, None, :]
    e = (q - 1.0 / J).clamp_min(0)
    k = keep_opt if keep_opt.dim() == 3 else keep_opt[:, :, None]
    return (e * (1 - k.to(e.dtype))).sum(1)


# ================================================================================================ D2
def union_demand(p_opt, live):
    """``D_u = sum_j max_i p_{u,i,j}`` over live rows (``p_opt [U, m0, R]``)."""
    return p_opt.masked_fill(~live[:, None, :], 0).amax(-1).sum(1)


def permuted_demand(p_opt, live, seeds=PERM_SEEDS, base=20261221):
    """Within-row permuted null: each (unit, row) gets an independent random permutation of its optional tile
    identities (row entropy and coverage counts preserved exactly). Returns ``[seeds, U]``."""
    U, J, R = p_opt.shape
    x = p_opt.masked_fill(~live[:, None, :], 0).transpose(1, 2)               # [U, R, J]
    out = []
    for s in range(seeds):
        g = torch.Generator(device=x.device).manual_seed(base + s)
        perm = torch.rand((U, R, J), generator=g, device=x.device).argsort(-1)
        out.append(x.gather(-1, perm).amax(1).sum(-1))
    return torch.stack(out)


def envelope_support(p_opt, live):
    """Row-max envelope ``s_j = max_i p_{i,j}`` normalized over optional tiles: Shannon perplexity and the 80% / 90%
    coverage counts per unit; plus the row-averaged perplexity / k80 of the per-row distributions (reference)."""
    U, J, R = p_opt.shape
    env = p_opt.masked_fill(~live[:, None, :], 0).amax(-1)                    # [U, J]
    tot = env.sum(1)
    ok = tot > MASS_FLOOR
    q = env / tot.clamp_min(1e-30)[:, None]
    ent = -(q * torch.log(q.clamp_min(1e-30))).sum(1)
    ess = torch.where(ok, torch.exp(ent).clamp(1., float(J)), torch.ones_like(ent))
    qs = torch.sort(q, 1, descending=True).values.cumsum(1)
    k80 = torch.where(ok, ((qs < 0.8).sum(1) + 1).clamp_max(J).float(), torch.ones_like(ent))
    k90 = torch.where(ok, ((qs < 0.9).sum(1) + 1).clamp_max(J).float(), torch.ones_like(ent))
    mass = p_opt.sum(1)
    valid = live & (mass > MASS_FLOOR)
    qr = p_opt / mass.clamp_min(1e-30)[:, None, :]
    er = -(qr * torch.log(qr.clamp_min(1e-30))).sum(1)
    essr = torch.exp(er).clamp(1., float(J))
    qrs = torch.sort(qr, 1, descending=True).values.cumsum(1)
    k80r = ((qrs < 0.8).sum(1) + 1).clamp_max(J).float()
    nv = valid.float().sum(1).clamp_min(1)
    return dict(env_ess=ess, env_k80=k80, env_k90=k90, row_ess=(essr * valid).sum(1) / nv,
                row_k80=(k80r * valid).sum(1) / nv, opt_mass=(mass * live).sum(1) / live.float().sum(1).clamp_min(1))


# ================================================================================================ lam_at cap term
def priorities(p, pbos, live, m0, beta=0.5):
    """Frozen ``r1_geo_row`` priorities ``S [U, m0]`` (``gate2e_spectrum.minimax_scores``) from BOS-folded masses."""
    rows = p.shape[2]
    mand = p[:, m0:].sum(1) + pbos
    popt = p[:, :m0]
    livef = live[:, None, :]
    key = popt.masked_fill(~livef, 0).amax(-1)
    order = torch.sort(key, dim=1, descending=True, stable=True).indices
    pk = popt.gather(1, order[..., None].expand(-1, -1, rows))
    r0 = (1 - mand).clamp_min(0)
    res = r0[:, None, :] - (pk.cumsum(1) - pk)
    norm = r0.clamp_min(R0_FLOOR) ** beta
    s = (res / norm[:, None, :]).masked_fill(~livef, -math.inf).amax(-1).clamp_min(0)
    return torch.nan_to_num(s, nan=0.)


def plan(b, m0, cap_mult=2.0):
    quota = min(m0, math.ceil(b - 1e-9))
    cap = min(m0, max(3, math.ceil(cap_mult * b - 1e-9)))
    return quota, cap


def lam_original(s, budgets, m0):
    """Gates 2D-2F: the (K+1)-th largest legal priority (``gate2e_spectrum.lam_at``)."""
    U = s.shape[0]
    out = []
    for b in budgets:
        quota, cap = plan(b, m0)
        k = U * quota
        if quota >= m0:
            out.append(0.0)
            continue
        flat = s[:, :cap].flatten()
        if k >= flat.numel():
            out.append(float(s[:, cap].amax()) if cap < m0 else 0.0)
        else:
            out.append(float(torch.topk(flat, k + 1).values[-1]))
    return out


def lam_corrected(s, budgets, m0):
    """Theorem 3.3 capped minimax optimum ``max{lambda*, max_u S_u(c_u)}`` (cap term over all units; for an uncapped
    unit monotonicity puts ``S_u(c_u)`` at or below its first unselected priority)."""
    orig = lam_original(s, budgets, m0)
    out = []
    for b, v in zip(budgets, orig):
        quota, cap = plan(b, m0)
        if quota >= m0:
            out.append(0.0)
            continue
        capterm = float(s[:, cap].amax()) if cap < m0 else 0.0
        out.append(max(v, capterm))
    return out


def lam_uncapped(s, budgets, m0):
    """``lambda*(K)`` without the cap (the (K+1)-th largest priority over all ranks)."""
    U = s.shape[0]
    flat = torch.cat([s.flatten().sort(descending=True).values, s.new_zeros(1)])
    return [float(flat[min(U * plan(b, m0)[0], flat.numel() - 1)]) for b in budgets]


def realized(s, b, m0):
    """Realized worst residual of the frozen greedy selector (top ``K = U quota`` legal entries)."""
    U = s.shape[0]
    quota, cap = plan(b, m0)
    if quota >= m0:
        return 0.0
    flat = s[:, :cap].flatten()
    k = min(U * quota, flat.numel())
    idx = torch.topk(flat, k).indices if k else torch.zeros(0, dtype=torch.long)
    n = torch.bincount(idx // cap, minlength=U)
    pad = torch.cat([s, s.new_zeros((U, 1))], 1)
    return float(pad.gather(1, n[:, None].clamp_max(m0)).amax())


def brute_capped(s, K, caps):
    """Exhaustive ``min over n_u <= c_u, sum n_u <= K of max_u S_u(n_u)`` (``S_u(m0) = 0``)."""
    U, m0 = s.shape
    pad = torch.cat([s, s.new_zeros((U, 1))], 1).tolist()
    best = math.inf
    for n in itertools.product(*[range(min(c, m0) + 1) for c in caps]):
        if sum(n) <= K:
            best = min(best, max(pad[u][n[u]] for u in range(U)))
    return best


# ================================================================================================ exact Q/K/V replay
def exact_errors(q, k, v, scale, keeps, m0, *, bos=True, chunk=4, unit_of=None):
    """Exact attention-output error of keep maps on real Q / K / V.

    ``q [H, R, D]``, ``k / v [KV, L, D]`` (GQA ``H / KV``), ``keeps`` list of bool ``[U, T]`` maps (``T = ceil(L / 64)``;
    unit ``u`` of head ``h`` / row ``r`` = ``unit_of(h, r)``, default ``u = h``), ``m0`` optional tiles. The BOS token
    (position 0) is always kept (fold). Per budget ``b`` and (head, row): squared error ``||o - o_b||^2`` of the
    renormalized sparse output vs the dense output, the exact dropped mass ``R``, the exact-mass L2 prediction and the
    above-uniform excess left out. Returns host-agnostic tensors (same device as ``q``)."""
    H, R, D = q.shape
    KV, L = k.shape[0], k.shape[1]
    g = H // KV
    T = (L + 63) // 64
    nb = len(keeps)
    dev = q.device
    if unit_of is None:
        kh = torch.stack([kp[:H] for kp in keeps])[:, :, None, :].expand(nb, H, R, T)
    else:
        rows_u = torch.tensor([[unit_of(h, r) for r in range(R)] for h in range(H)], device=dev)
        kh = torch.stack([kp[rows_u] for kp in keeps])                              # [nb, H, R, T]
    kh = kh.float()
    out = dict(err=torch.empty((nb, H, R), device=dev), R=torch.empty((nb, H, R), device=dev),
               pred=torch.empty((nb, H, R), device=dev), xdrop=torch.empty((nb, H, R), device=dev),
               errvec=torch.empty((nb, R, H, D), device=dev), onorm=torch.empty((H, R), device=dev),
               ovec=torch.empty((R, H, D), device=dev), Pt=torch.empty((H, R, T), device=dev),
               pbos=torch.empty((H, R), device=dev))
    pad = T * 64 - L
    vp = torch.nn.functional.pad(v.float(), (0, 0, 0, pad)).view(KV, T, 64, D)
    kf = k.float()
    for h0 in range(0, H, chunk):
        h1 = min(H, h0 + chunk)
        hk = torch.arange(h0, h1, device=dev) // g
        s = torch.einsum("hrd,hld->hrl", q[h0:h1].float(), kf[hk]) * scale
        p = torch.softmax(s, -1)
        del s
        pb = p[..., 0].clone() if bos else torch.zeros_like(p[..., 0])
        if bos:
            p[..., 0] = 0
        pp = torch.nn.functional.pad(p, (0, pad)).view(h1 - h0, R, T, 64)
        del p
        Pt = pp.sum(-1)                                                             # [h, R, T]
        Ot = torch.einsum("hrtk,htkd->hrtd", pp, vp[hk])                            # [h, R, T, D]
        del pp
        Ob = pb[..., None] * vp[hk, 0, 0][:, None, :]                               # [h, R, D]
        o = Ot.sum(2) + Ob
        out["onorm"][h0:h1] = (o * o).sum(-1)
        out["ovec"][:, h0:h1] = o.transpose(0, 1)
        out["Pt"][h0:h1], out["pbos"][h0:h1] = Pt, pb
        Popt = Pt[..., :m0]
        qn = Popt / Popt.sum(-1, keepdim=True).clamp_min(1e-30)
        ex = (qn - 1.0 / max(m0, 1)).clamp_min(0)
        P2 = Pt * Pt
        for b in range(nb):
            kb = kh[b, h0:h1]                                                       # [h, R, T]
            num = torch.einsum("hrtd,hrt->hrd", Ot, kb) + Ob
            den = (Pt * kb).sum(-1) + pb
            e = o - num / den.clamp_min(1e-30)[..., None]
            out["errvec"][b, :, h0:h1] = e.transpose(0, 1)
            out["err"][b, h0:h1] = (e * e).sum(-1)
            Rm = (1 - den).clamp(0, 1 - 1e-6)
            out["R"][b, h0:h1] = Rm
            kept_sq = (P2 * kb).sum(-1) + pb * pb
            drop_sq = (P2 * (1 - kb)).sum(-1)
            out["pred"][b, h0:h1] = drop_sq + (Rm / (1 - Rm)) ** 2 * kept_sq
            out["xdrop"][b, h0:h1] = (ex * (1 - kb[..., :m0])).sum(-1)
        del Ot
    return out


# ================================================================================================ statistics
def rankdata(x):
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(x.size)
    sv = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def partial_spearman(x, y, controls):
    """Spearman correlation of ``x`` and ``y`` after linearly removing the ranks of ``controls`` (list of arrays)."""
    import numpy as np
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(rx))] + [rankdata(z) for z in controls])
    bx = np.linalg.lstsq(Z, rx, rcond=None)[0]
    by = np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex, ey = rx - Z @ bx, ry - Z @ by
    den = math.sqrt(float((ex * ex).sum() * (ey * ey).sum()))
    return float((ex * ey).sum() / den) if den > 0 else 0.0


def topk_gain(signal, gain, frac):
    """Mean over the cell of ``gain`` on the top ``round(frac * n)`` items by ``signal`` (ties: stable by index)."""
    import numpy as np
    s = np.asarray(signal, dtype=np.float64)
    gn = np.asarray(gain, dtype=np.float64)
    n = s.size
    m = int(round(frac * n))
    if m == 0:
        return 0.0, np.zeros(n, dtype=bool)
    order = sorted(range(n), key=lambda i: (-s[i], i))
    sel = np.zeros(n, dtype=bool)
    sel[order[:m]] = True
    return float((gn * sel).sum() / n), sel
