"""Gate 1.18 (D-056) Residual-normalized centered value-Contrast Error (``RCE``) selection: FP64 references, controls,
true projected error, the corrected ``deadhead_problem`` and the physics statistics of the Stage 0B screen.

Notation (one GLOBAL layer, query head ``h`` of KV group ``g``, canvas row ``i``, key ``j``): ``p_ij`` the exact softmax
over all keys, BOS = token 0 (always kept, folded exactly), mandatory tiles ``[m0, T)`` (always kept), optional tiles
``t in [0, m0)`` (tile 0 without its BOS token). For a dropped optional set ``D``, ``R_i = sum_{t in D} P_it`` and the
exact identity ``o_hat_i - o_i = sum_{j in D} p_ij (o_hat_i - v_j)`` (linear in ``R``) gives the RCE bound

    || W_O^h sum_{j in D} p_ij (o_hat_i - v_j) || <= omega_h [ sum_{t in D} w_it + delta_i sum_{t in D} P_it ]
    w_it = sum_{j in t} p_ij n_j,   n_j = || v_j - a_g ||,   delta_i = || o~_i - a_g ||,

and the per-tile residual cost ``c_it = omega_h (w_it + delta_i P_it) sqrt(H) / sigma_i`` (``sigma_i`` the residual
stream norm at the layer input, or the attention-output norm for a sandwich-norm block). Ranking is aligned
(descending ``max_i c_it``) and ``k_u = min{k : max_i sum_{r >= k} c_{i, pi(r)} <= lambda}`` (no cummin, no floor, no
cap): every per-row suffix sum is non-increasing in ``k``.

Granularities: ``rce_head`` (unit = query head x block), ``rce_gqa`` (unit = KV group x block, rows = G heads x R, one
shared list), ``rce_layer`` (unit = layer x block, items = (head, tile), per-row constraint summed over heads against
``lambda sigma_i``). Controls: ``postbos_renorm`` ``max_i R/((1-R)(1-p_bos))``, ``rel_damp`` (Gate 1.17),
``val_err`` (raw value norms, diagnostic negative control) and the exact centered dense oracle (Reviewer 1's
``E_i(D) + lambda b_i R_i(D) <= lambda b_i`` with exact per-tile projected vectors).

All references take probabilities ``p [H, R, L]`` (or ``q, k`` through ``probabilities``) and run on CPU or GPU in
FP64 by default; nothing here is used on a timed path. Triton production kernels are in ``gate1_18_selector.py``
(discovery accumulator + fused selector) and ``gate1_18_consumer.py`` (BalancedSparse).
"""
from __future__ import annotations

import math

import torch

KV_TILE = 64
F64 = torch.float64


# ============================================================================== exact per-event statistics
def probabilities(q, k, scale, *, dtype=F64):
    """``q [H, R, D]``, ``k [KV, L, D]`` -> exact softmax ``p [H, R, L]`` (GQA by head // (H / KV)) and ``lse``."""
    heads, kv = q.shape[0], k.shape[0]
    g = heads // kv
    s = torch.einsum("hrd,hld->hrl", q.to(dtype), k.to(dtype).repeat_interleave(g, 0)) * scale
    lse = torch.logsumexp(s, -1)
    return (s - lse[..., None]).exp(), lse


def tile_sum(x, m0):
    """Sum ``x [..., L]`` over 64-token tiles ``[0, m0)`` -> ``[..., m0]`` (keys beyond ``64 m0`` ignored)."""
    head = x[..., :m0 * KV_TILE]
    return head.reshape(*x.shape[:-1], m0, KV_TILE).sum(-1)


def omegas(wo, heads, dim):
    """Per-head output-projection gains: spectral ``||W_O^h||_2`` and typical ``||W_O^h||_F / sqrt(D)`` (FP64).
    ``wo`` is ``[hidden, heads * dim]`` (``nn.Linear`` weight of the attention output projection)."""
    w = wo.to(F64).reshape(wo.shape[0], heads, dim).permute(1, 0, 2)          # [H, hidden, D]
    spec = torch.linalg.matrix_norm(w, ord=2)
    frob = torch.linalg.matrix_norm(w, ord="fro") / math.sqrt(dim)
    return spec, frob


def anchor_mean(v, upto):
    """Fixed per-KV-head anchor ``a_g`` = mean of the committed values ``v[:, :upto]`` (FP64)."""
    return v[:, :upto].to(F64).mean(1)


def event_stats(p, v, m0, *, groups, anchor, mandatory=None, bos=True, keep_u=True):
    """Exact FP64 statistics of one layer event from probabilities ``p [H, R, L]`` and values ``v [KV, L, D]``.

    ``anchor [KV, D]`` (fixed per KV head). ``mandatory`` = slice of mandatory keys (default ``[64 m0, L)``).
    Returns ``P, W, W2 [H, R, m0]`` (BOS removed from tile 0), ``pbos, pM [H, R]``, ``o [H, R, D]`` (exact dense
    output), ``U [H, R, m0, D]`` (optional per-tile ``sum p v``; BOS removed), ``mu [KV, m0, D]`` (tile value means,
    tile 0 without BOS), ``n [KV, L]`` and the tile-mean sketch ``o_sketch [H, R, D] = p_bos v_0 + p_M mean(v_M) +
    sum_t P_t mu_t``."""
    heads, rows, length = p.shape
    vv = v.to(F64)
    vg = vv.repeat_interleave(groups, 0)                                       # [H, L, D]
    mand = slice(m0 * KV_TILE, length) if mandatory is None else mandatory
    n = (vv - anchor.to(F64)[:, None, :]).norm(dim=-1)                         # [KV, L]
    ng = n.repeat_interleave(groups, 0)                                        # [H, L]
    pp = p.to(F64)
    pbos = pp[..., 0] if bos else torch.zeros(heads, rows, dtype=F64, device=p.device)
    popt = pp.clone()
    if bos:
        popt[..., 0] = 0.
    P = tile_sum(popt, m0)
    W = tile_sum(popt * ng[:, None, :], m0)
    W2 = tile_sum(popt.square() * ng[:, None, :].square(), m0)
    pM = pp[..., mand].sum(-1)
    o = torch.einsum("hrl,hld->hrd", pp, vg)
    vt = vv[:, :m0 * KV_TILE].reshape(vv.shape[0], m0, KV_TILE, -1)
    mu = vt.mean(2)
    if bos and m0 > 0:
        mu[:, 0] = vt[:, 0, 1:].mean(1)
    mug = mu.repeat_interleave(groups, 0)                                      # [H, m0, D]
    # tile-mean sketch (computable by the production selector from per-tile masses alone): exact BOS, the mandatory
    # mass times the mandatory-key value mean, the optional masses times the tile value means
    mu_m = vg[:, mand].mean(1)                                                 # [H, D]
    sketch = pbos[..., None] * vg[:, 0][:, None, :] + pM[..., None] * mu_m[:, None, :] + \
        torch.einsum("hrt,htd->hrd", P, mug)
    out = dict(P=P, W=W, W2=W2, pbos=pbos, pM=pM, o=o, mu=mu, n=n, o_sketch=sketch, anchor=anchor.to(F64))
    if keep_u:
        out["U"] = torch.einsum("hrtk,htkd->hrtd", popt[..., :m0 * KV_TILE].reshape(heads, rows, m0, KV_TILE),
                                vg[:, :m0 * KV_TILE].reshape(heads, m0, KV_TILE, -1))
    return out


def deltas(st, groups, kind):
    """``delta_i = || o~_i - a_g ||`` with ``o~`` = ``exact`` dense output, ``sketch`` (tile-mean), ``mb``
    (normalized BOS + mandatory output only) or ``zero``."""
    a = st["anchor"].repeat_interleave(groups, 0)[:, None, :]                  # [H, 1, D]
    if kind == "zero":
        return torch.zeros_like(st["pbos"])
    if kind == "exact":
        return (st["o"] - a).norm(dim=-1)
    if kind == "sketch":
        return (st["o_sketch"] - a).norm(dim=-1)
    if kind == "mb":
        U_opt = st["U"].sum(2) if "U" in st else None
        mb = (st["o"] - U_opt) / (1 - st["P"].sum(-1)).clamp_min(1e-30)[..., None]
        return (mb - a).norm(dim=-1)
    raise KeyError(kind)


# ============================================================================== costs and prefix selection
def rce_costs(st, *, omega, sigma, groups, heads_in_layer, delta="sketch", norm="sqrtH", moment="l1", kappa=None):
    """Per-tile residual costs ``c [H, R, m0]`` (FP64) of the RCE bound, normalized so the head threshold is
    ``lambda``. ``omega [H]``, ``sigma [R]``; ``norm`` ``sqrtH`` (quadrature head budget) or ``H`` (additive);
    ``moment`` ``l1`` (triangle bound) or ``blend`` (``sqrt(L2^2 + kappa^2 L1^2)``, applied by ``select_prefix``
    through ``c2``)."""
    d = deltas(st, groups, delta)
    scale = math.sqrt(heads_in_layer) if norm == "sqrtH" else float(heads_in_layer)
    fac = omega.to(F64)[:, None, None] * scale / sigma.to(F64).clamp_min(1e-30)[None, :, None]
    c = fac * (st["W"] + d[..., None] * st["P"])
    out = dict(c=c, delta=d)
    if moment == "blend":
        out["c2"] = fac.square() * (st["W2"] + d[..., None].square() * st["P"].square())
        out["kappa"] = float(kappa if kappa is not None else 1.)
    return out


def _suffix_need(c_sorted):
    """``c_sorted [U, Rr, K]`` (columns in rank order) -> ``need [U, K + 1]``: ``need[u, k] = max_i sum_{r >= k}
    c[u, i, r]`` (the smallest lambda at which a prefix of ``k`` tiles suffices); non-increasing in ``k``."""
    suf = torch.flip(torch.cumsum(torch.flip(c_sorted, [-1]), -1), [-1])
    suf = torch.cat([suf, torch.zeros_like(suf[..., :1])], -1)
    return suf.amax(1)


def _blend_need(c_sorted, c2_sorted, kappa):
    s1 = torch.flip(torch.cumsum(torch.flip(c_sorted, [-1]), -1), [-1])
    s2 = torch.flip(torch.cumsum(torch.flip(c2_sorted, [-1]), -1), [-1])
    s = torch.sqrt(s2 + (kappa * s1).square())
    s = torch.cat([s, torch.zeros_like(s[..., :1])], -1)
    return s.amax(1)


def prefix_plan(c, *, unit_rows, rank="aligned", rank_key=None, c2=None, kappa=1.):
    """Units ``c [U, Rr, K]`` (rows = all rows of the unit, items = candidate columns). Returns ``order [U, K]``
    (descending aligned priority ``max_i c``, ties by column id) and ``need [U, K + 1]``."""
    key = c.amax(1) if rank_key is None else rank_key
    # stable descending sort: ties keep the lower column id first (deterministic)
    order = torch.argsort(-key.to(F64), dim=-1, stable=True)
    cs = torch.gather(c, 2, order[:, None, :].expand(-1, c.shape[1], -1))
    if c2 is None:
        need = _suffix_need(cs)
    else:
        need = _blend_need(cs, torch.gather(c2, 2, order[:, None, :].expand(-1, c.shape[1], -1)), kappa)
    return order, need


def first_k(need, lam):
    """``k_u = min{k : need[u, k] <= lam}`` (need is non-increasing; ``need[u, K] = 0``)."""
    ok = need <= lam
    return ok.to(torch.int64).argmax(-1)


def keep_from_order(order, k, width):
    """Boolean ``[U, width]`` with the first ``k[u]`` columns of ``order[u]``."""
    rank = torch.arange(order.shape[-1], device=order.device)[None, :]
    chosen = rank < k[:, None]
    keep = torch.zeros(order.shape[0], width, dtype=torch.bool, device=order.device)
    keep.scatter_(1, order, chosen)
    return keep


def matched_keep(order, need, total):
    """Greedy layer-level matched-work allocation: keep the ``total`` (unit, rank) pairs with the largest
    ``need[u, k]`` (k < K), i.e. a common threshold lambda over the units of the layer (monotone in k)."""
    units, K = order.shape
    vals = need[:, :K].reshape(-1)
    total = int(min(max(total, 0), vals.numel()))
    k = torch.zeros(units, dtype=torch.int64, device=order.device)
    if total > 0:
        top = torch.topk(vals, total, sorted=True).indices
        k = torch.bincount(top // K, minlength=units)
    return keep_from_order(order, k, K), k


# ============================================================================== granularity wrappers
def head_units(c, rows_per_unit=None):
    """``c [H, R, m0]`` -> units = heads (one Q block of R rows)."""
    return c


def gqa_units(c, groups):
    """``c [H, R, m0]`` -> ``[KV, G * R, m0]`` (rows of the G sibling heads stacked)."""
    heads, rows, width = c.shape
    return c.reshape(heads // groups, groups * rows, width)


def layer_units(c, sigma_scale=None):
    """``c [H, R, m0]`` (already divided by sigma) -> one unit ``[1, R, H * m0]``: items = (head, tile), rows = query
    tokens (each row's cost summed over heads)."""
    heads, rows, width = c.shape
    return c.permute(1, 0, 2).reshape(1, rows, heads * width)


def select(kind, st, *, omega, sigma, groups, heads_in_layer, lam, delta="sketch", norm="sqrtH", rank="aligned",
           moment="l1", kappa=1., matched_total=None):
    """Head-level keep map ``[H, m0]`` of an RCE granularity ``rce_head`` / ``rce_gqa`` / ``rce_layer`` at ``lam`` (or
    at the matched layer-level work ``matched_total`` optional tiles). Returns ``(keep, k_units, proxy_units)`` where
    ``proxy_units`` = the unit's bound ``need[u, k_u]`` at its own ``k_u``."""
    heads = st["P"].shape[0]
    width = st["P"].shape[-1]
    if kind == "rce_layer":
        cc = rce_costs(st, omega=omega, sigma=sigma, groups=groups, heads_in_layer=1, delta=delta, norm="H",
                       moment=moment, kappa=kappa)
    else:
        cc = rce_costs(st, omega=omega, sigma=sigma, groups=groups, heads_in_layer=heads_in_layer, delta=delta,
                       norm=norm, moment=moment, kappa=kappa)
    c, c2 = cc["c"], cc.get("c2")
    wrap = {"rce_head": lambda x: x, "rce_gqa": lambda x: gqa_units(x, groups), "rce_layer": layer_units}[kind]
    cu = wrap(c)
    c2u = wrap(c2) if c2 is not None else None
    key = None
    if rank == "raw":
        key = wrap(st["P"]).amax(1)
    order, need = prefix_plan(cu, unit_rows=cu.shape[1], rank_key=key, c2=c2u, kappa=cc.get("kappa", 1.))
    if matched_total is not None:
        mult = groups if kind == "rce_gqa" else 1
        keep_u, k = matched_keep(order, need, -(-matched_total // mult))
    else:
        k = first_k(need, lam)
        keep_u = keep_from_order(order, k, cu.shape[-1])
    proxy = torch.gather(need, 1, k[:, None])[:, 0]
    if kind == "rce_head":
        keep = keep_u
    elif kind == "rce_gqa":
        keep = keep_u.repeat_interleave(groups, 0)
    else:
        keep = keep_u.reshape(heads, width)
    return keep, k, proxy


# ============================================================================== controls
def control_plan(kind, st, *, groups, val_norm=None):
    """``(order [H, m0], need [H, m0 + 1])`` of a mass-based control (raw-mass ranking; see ``control_scores``)."""
    P = st["P"]
    heads, rows, width = P.shape
    order = torch.argsort(-P.amax(1), dim=-1, stable=True)
    Ps = torch.gather(P, 2, order[:, None, :].expand(-1, rows, -1))
    R = torch.flip(torch.cumsum(torch.flip(Ps, [-1]), -1), [-1])
    R = torch.cat([R, torch.zeros_like(R[..., :1])], -1)
    R0 = R[..., :1]
    if kind == "postbos_renorm":
        s = R / ((1 - R).clamp_min(1e-30) * (1 - st["pbos"])[..., None].clamp_min(1e-30))
    elif kind == "rel_damp":
        s = R / (R0 + 0.01)
    elif kind == "rel_topp":
        s = R / R0.clamp_min(1e-6)
    elif kind == "val_err":
        nu = tile_rms(val_norm, width).repeat_interleave(groups, 0)
        nus = torch.gather(nu, 1, order)[:, None, :].expand(-1, rows, -1)
        num = torch.flip(torch.cumsum(torch.flip(Ps * nus, [-1]), -1), [-1])
        num = torch.cat([num, torch.zeros_like(num[..., :1])], -1)
        nu0 = val_norm[:, 0].to(F64).repeat_interleave(groups, 0)[:, None]
        nuM = st.get("nuM")
        nuM = nuM.repeat_interleave(groups, 0) if nuM is not None and nuM.shape[0] != heads else nuM
        nuM = nuM if nuM is not None else nu0
        zv = st["pbos"] * nu0 + st["pM"] * nuM + (P * nu[:, None, :]).sum(-1)
        s = num / ((1 - R).clamp_min(1e-30) * zv[..., None].clamp_min(1e-30))
    else:
        raise KeyError(kind)
    return order, s.amax(1)


def control_scores(kind, st, *, lam, groups, val_norm=None):
    """Keep map ``[H, m0]`` of a mass-based control at threshold ``lam`` with raw-mass ranking (the Gate 1.16/1.17
    ranking): ``postbos_renorm`` ``max_i R/((1-R)(1-p_bos))``, ``rel_damp`` ``max_i R/(R_0 + 0.01)``, ``rel_topp``
    ``max_i R/R_0`` and ``val_err`` ``max_i sum_D P_t nu_t / ((1-R) Z^V)`` with ``nu_t`` the tile RMS of raw value
    norms (``val_norm [KV, L]``) and ``Z^V = p_bos nu_0 + p_M nu_M + sum_t P_t nu_t``."""
    P = st["P"]
    heads, rows, width = P.shape
    key = P.amax(1)
    order = torch.argsort(-key, dim=-1, stable=True)
    Ps = torch.gather(P, 2, order[:, None, :].expand(-1, rows, -1))
    R = torch.flip(torch.cumsum(torch.flip(Ps, [-1]), -1), [-1])
    R = torch.cat([R, torch.zeros_like(R[..., :1])], -1)                     # [H, R, K+1]
    R0 = R[..., :1]
    if kind == "postbos_renorm":
        s = R / ((1 - R).clamp_min(1e-30) * (1 - st["pbos"])[..., None].clamp_min(1e-30))
    elif kind == "rel_damp":
        s = R / (R0 + 0.01)
    elif kind == "rel_topp":
        s = R / R0.clamp_min(1e-6)
    elif kind == "val_err":
        nu = tile_rms(val_norm, width).repeat_interleave(groups, 0)            # [H, m0]
        nus = torch.gather(nu, 1, order)[:, None, :].expand(-1, rows, -1)
        num = torch.flip(torch.cumsum(torch.flip(Ps * nus, [-1]), -1), [-1])
        num = torch.cat([num, torch.zeros_like(num[..., :1])], -1)
        nu0 = val_norm[:, 0].repeat_interleave(groups, 0)[:, None]
        nuM = st.get("nuM")
        nuM = nuM if nuM is not None else nu0
        zv = st["pbos"] * nu0 + st["pM"] * nuM + (P * nu[:, None, :]).sum(-1)
        s = num / ((1 - R).clamp_min(1e-30) * zv[..., None].clamp_min(1e-30))
    else:
        raise KeyError(kind)
    need = s.amax(1)                                                           # [H, K+1] (monotone for all four)
    k = first_k(need, lam)
    return keep_from_order(order, k, width), k, torch.gather(need, 1, k[:, None])[:, 0]


def tile_rms(val_norm, m0):
    x = val_norm[:, :m0 * KV_TILE].to(F64).reshape(val_norm.shape[0], m0, KV_TILE)
    return x.square().mean(-1).sqrt()


def oracle_select(st, *, wo_h, sigma, heads_in_layer, lam, groups):
    """Exact centered dense oracle (Reviewer 1): per-tile ``e_it = ||W_O^h (U_it - P_it o_i)||`` and the threshold
    ``sum_{t in D} e_it / b_i + lam R_i(D) <= lam`` with ``b_i = sigma_i / sqrt(H)``; aligned ranking. ``wo_h [H,
    hidden, D]`` FP64. Returns ``(keep [H, m0], k [H], e [H, R, m0])``."""
    U, P, o = st["U"], st["P"], st["o"]
    heads, rows, width = P.shape
    e = torch.empty_like(P)
    for h in range(heads):
        cen = U[h] - P[h][..., None] * o[h][:, None, :]                        # [R, m0, D]
        for t0 in range(0, width, 256):
            e[h, :, t0:t0 + 256] = torch.einsum("rtd,cd->rtc", cen[:, t0:t0 + 256], wo_h[h]).norm(dim=-1)
    b = sigma.to(F64)[None, :, None] / math.sqrt(heads_in_layer)
    c = e / b.clamp_min(1e-30) + lam * P
    order, need = prefix_plan(c, unit_rows=rows)
    k = first_k(need, lam)
    return keep_from_order(order, k, width), k, e


# ============================================================================== true projected error
def true_error(st, keep, *, wo_h, sigma, heads_in_layer):
    """Exact projected error of a head-level keep map ``keep [H, m0]`` (mandatory and BOS always kept).

    Returns per-head-row ``head_rel [H, R] = ||W_O^h (o_hat - o)|| sqrt(H) / sigma``, per-row layer
    ``layer_rel [R] = ||sum_h W_O^h (o_hat - o)|| / sigma``, ``R [H, R]`` dropped mass, ``kappa [H, R]`` the
    coherence ratio ``||sum_D p (o_hat - v)|| / sum_D p ||o_hat - v||`` evaluated at tile granularity
    (lower bound of the token-level denominator) and the (unprojected) head error ``e [H, R, D]``."""
    U, P, o = st["U"], st["P"], st["o"]
    drop = (~keep).to(F64)                                                     # [H, m0]
    R = torch.einsum("hrt,ht->hr", P, drop)
    UD = torch.einsum("hrtd,ht->hrd", U, drop)
    ohat = (o - UD) / (1 - R).clamp_min(1e-30)[..., None]
    e = ohat - o
    proj = torch.einsum("hrd,hcd->hrc", e, wo_h)                               # [H, R, hidden]
    sig = sigma.to(F64).clamp_min(1e-30)
    head_rel = proj.norm(dim=-1) * math.sqrt(heads_in_layer) / sig[None, :]
    layer_rel = proj.sum(0).norm(dim=-1) / sig
    den = (P[..., None] * ohat[:, :, None, :] - U).norm(dim=-1)                # [H, R, m0] per-tile |sum_t p(o_hat-v)|
    den = torch.einsum("hrt,ht->hr", den, drop)
    # identity: o_hat - o = sum_{j in D} p_j (o_hat - v_j) exactly, so the numerator is ||e||
    kappa = torch.where(den > 0, e.norm(dim=-1) / den.clamp_min(1e-300), torch.zeros_like(den))
    return dict(head_rel=head_rel, layer_rel=layer_rel, R=R, kappa=kappa, e=e, ohat=ohat)


def kappa_token(p, v, ohat, drop_keys, groups):
    """Token-level coherence ``kappa_i = ||sum_{j in D} p_ij (o_hat_i - v_j)|| / sum_{j in D} p_ij ||o_hat_i - v_j||``
    for a dropped key mask ``drop_keys [H, L]`` (FP64; ``p [H, R, L]``, ``v [KV, L, D]``, ``ohat [H, R, D]``)."""
    vg = v.to(F64).repeat_interleave(groups, 0)
    pd = p.to(F64) * drop_keys.to(F64)[:, None, :]
    d2 = (ohat.square().sum(-1)[..., None] - 2 * torch.einsum("hrd,hld->hrl", ohat, vg)
          + vg.square().sum(-1)[:, None, :]).clamp_min(0)
    den = (pd * d2.sqrt()).sum(-1)
    num = (pd.sum(-1)[..., None] * ohat - torch.einsum("hrl,hld->hrd", pd, vg)).norm(dim=-1)
    return torch.where(den > 0, num / den.clamp_min(1e-300), torch.zeros_like(den))


# ============================================================================== corrected dead-head problem
ARCHETYPES = ("pure_sink", "sink_local", "sunk_needle", "coherent_diffuse")


def deadhead_problem(*, tiles=64, rows=32, dim=128, gen=None, sigma=100., heads_in_layer=16, value_scale=3.,
                     needle_scale=10.):
    """Corrected Stage 0A dead-head / sunk-needle synthetic (fixes Gate 1.17's single mandatory+BOS column).

    One unit per archetype (rows ``R``, ``tiles`` x 64 keys, the last tile mandatory). BOS (token 0, explicit
    ``p_bos`` and value ``v_0`` with explicit raw norm ``nu_0``) and the mandatory canvas (``p_M``, full-norm ``V_M``)
    are SEPARATE columns:

    * ``pure_sink``: ``p_bos = 0.995``, ``p_M = 0.001``, optional ``0.004`` diffuse, ``nu_0 ~ 0`` (sink value ~ 0);
    * ``sink_local``: ``p_bos = 0.60``, ``p_M = 0.38``, optional ``0.02`` diffuse;
    * ``sunk_needle``: ``p_bos = 0.90``, ``p_needle = 0.06`` on one optional tile (value ``needle_scale`` x typical,
      off-mean), ``p_M = 0.02``, optional rest ``0.02`` diffuse;
    * ``coherent_diffuse``: ``p_bos = 0.30``, ``p_M = 0.10``, optional ``0.60`` spread over every optional tile with
      values that share one direction (coherent aggregation, ``CWE`` / ``FWE``-like).

    Returns ``(p [4, R, L], v [4, L, D], meta)`` with one KV head per unit, ``meta`` holding the archetype names, the
    needle tile, ``m0`` and the scales; units are evaluated independently (``groups = 1``)."""
    gen = gen if gen is not None else torch.Generator().manual_seed(1)
    length = tiles * KV_TILE
    m0 = tiles - 1
    nopt = m0 * KV_TILE - 1                                                    # optional keys (tile 0 minus BOS)
    p = torch.zeros(4, rows, length, dtype=F64)
    v = torch.randn(4, length, dim, generator=gen, dtype=F64) * value_scale / math.sqrt(dim)
    mand = slice(m0 * KV_TILE, length)

    def diffuse(u, mass):
        w = torch.softmax(torch.randn(rows, nopt, generator=gen, dtype=F64) * 0.5, -1) * mass
        p[u, :, 1:m0 * KV_TILE] = w

    def set_cols(u, pbos, pm):
        p[u, :, 0] = pbos
        w = torch.softmax(torch.randn(rows, length - m0 * KV_TILE, generator=gen, dtype=F64), -1) * pm
        p[u, :, mand] = w

    # pure sink: v_0 ~ 0, p_M << optional (the regime where head-internal normalizers bloat)
    set_cols(0, 0.995, 0.001)
    diffuse(0, 0.004)
    v[0, 0] = 0.
    # sink + local
    set_cols(1, 0.60, 0.38)
    diffuse(1, 0.02)
    # sunk needle
    set_cols(2, 0.90, 0.02)
    diffuse(2, 0.02)
    needle_tile = int(torch.randint(1, m0, (1,), generator=gen))
    nk = needle_tile * KV_TILE + 7
    p[2, :, nk] += 0.06
    direction = torch.randn(dim, generator=gen, dtype=F64)
    v[2, nk] = direction / direction.norm() * value_scale * needle_scale
    # coherent diffuse aggregation: optional values share one direction
    set_cols(3, 0.30, 0.10)
    diffuse(3, 0.60)
    shared = torch.randn(dim, generator=gen, dtype=F64)
    shared = shared / shared.norm() * value_scale
    v[3, 1:m0 * KV_TILE] = v[3, 1:m0 * KV_TILE] * 0.3 + shared
    p = p / p.sum(-1, keepdim=True)
    meta = dict(archetypes=ARCHETYPES, needle_tile=needle_tile, m0=m0, sigma=float(sigma), rows=rows, dim=dim,
                heads_in_layer=heads_in_layer, nu0_raw=[float(v[u, 0].norm()) for u in range(4)])
    return p, v, meta


def deadhead_check(lam, *, control_lam=0.5, gen=None, delta="sketch", kinds=("rce_head",), **kw):
    """Run every selector on ``deadhead_problem``: optional tiles kept per archetype unit and needle retention.
    Returns ``{selector: dict(kept={archetype: n}, needle_kept=bool)}``. RCE uses ``W_O = I`` (``omega = 1``),
    ``sigma`` from the problem and the committed-value mean anchor."""
    p, v, meta = deadhead_problem(gen=gen, **kw)
    m0, rows = meta["m0"], meta["rows"]
    out = {}
    anchor = anchor_mean(v, m0 * KV_TILE)
    st = event_stats(p, v, m0, groups=1, anchor=anchor)
    st["nuM"] = v[:, m0 * KV_TILE:].norm(dim=-1).square().mean(-1).sqrt().to(F64)[:, None]
    sigma = torch.full((rows,), meta["sigma"], dtype=F64)
    omega = torch.ones(4, dtype=F64)
    H = meta["heads_in_layer"]
    for kind in kinds:                     # groups = 1: rce_gqa == rce_head; rce_layer pools the 4 units as heads
        keep, k, _ = select(kind, st, omega=omega, sigma=sigma, groups=1, heads_in_layer=H, lam=lam, delta=delta)
        out[kind] = keep
    val_norm = v.norm(dim=-1)
    for kind in ("postbos_renorm", "rel_damp", "rel_topp", "val_err"):
        keep, k, _ = control_scores(kind, st, lam=control_lam, groups=1, val_norm=val_norm)
        out[kind] = keep
    res = {}
    for name, keep in out.items():
        res[name] = dict(kept={a: int(keep[u].sum()) for u, a in enumerate(ARCHETYPES)},
                         needle_kept=bool(keep[2, meta["needle_tile"]]))
    return res, meta


# ============================================================================== production RCE (Triton)
# Copied / extended from the frozen ``gate1_13_kernels._llada_fast_lse`` (e4fdf1e8 / 146f1750 untouched): the optional
# FP8 tile reduction keeps its per-tile lse and adds ONE accumulator w_t = log sum_j exp(s_j) n_j with the per-token
# centered contrast n_j = ||v_j - a_g|| (FP16, n_0 = 0 so BOS is excluded). The fused selector then normalizes,
# subtracts the exact BOS logit from tile 0, forms the tile-mean delta sketch, the residual costs, the aligned order
# and the uncapped prefix crossing with a chunked head scan (early exit). No [U, R, T] tensor beyond the two log-mass
# outputs is written.
import os

import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def _pow2(x):
    return 1 << max(int(x) - 1, 0).bit_length()


class ContrastCache:
    """Per-layer per-request contrast state: fixed per-KV-head anchor ``a_g`` (mean of the committed prefix at the
    request's first refresh), FP16 ``n_j = ||v_j - a_g||`` (``n_0 = 0``) and FP32 tile value means ``mu [KV, T, D]``
    (tile 0 without BOS), extended lazily to the committed prefix (``upto`` = 64 m0) as ``FP8Keys`` is."""

    def __init__(self, kv, capacity, dim, device):
        self.n = torch.zeros((kv, capacity + 64), dtype=torch.float16, device=device)
        self.mu = torch.zeros((kv, capacity // 64 + 2, dim), dtype=torch.float32, device=device)
        self.anchor = torch.zeros((kv, dim), dtype=torch.float32, device=device)
        self.filled = 0
        self.built = False

    def build(self, v, upto):
        self.anchor.copy_(v[:, :upto].float().mean(1))
        self.filled, self.built = 0, True
        return self.extend(v, upto)

    def extend(self, v, upto):
        if upto <= self.filled:
            return self
        lo = self.filled
        x = v[:, lo:upto].float()
        n = (x - self.anchor[:, None, :]).norm(dim=-1)
        if lo == 0:
            n[:, 0] = 0.
        self.n[:, lo:upto] = n.to(torch.float16)
        t0, t1 = lo // 64, upto // 64
        tiles = x.reshape(x.shape[0], t1 - t0, 64, -1)
        mu = tiles.mean(2)
        if t0 == 0:
            mu[:, 0] = tiles[:, 0, 1:].mean(1)
        self.mu[:, t0:t1] = mu
        self.filled = upto
        return self


@triton.jit(do_not_specialize=["L", "M0", "T", "TPP", "NCH"])
def _rce_disc(Q, K, K8, Chan, NB, Out, OutW, Scr, L, M0, T, TPP, NCH, QH, QR, KH, KT, K8H, K8T, CS, NBH, OH, SCALE2,
              GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, TPI: tl.constexpr):
    kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    obase = head.to(tl.int64) * OH + row
    if chunk == NCH:                                            # mandatory tiles: exact BF16 lse (frozen program)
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
        nb = NB + kvh.to(tl.int64) * NBH
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            kmask = keys < stop * 64
            k8 = tl.load(k8b + keys.to(tl.int64)[:, None] * K8T + dim[None, :], kmask[:, None], 0.)
            nn = tl.reshape(tl.load(nb + keys, kmask, 0.).to(tl.float32), [TPI, 64])
            sc = tl.reshape(tl.dot(q8, tl.trans(k8)), [GROUP * R, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]
            e = tl.math.exp2(sc * rsc[:, None, None] - m[:, :, None])
            v = m + tl.math.log2(tl.sum(e, 2))
            w = m + tl.math.log2(tl.maximum(tl.sum(e * nn[None, :, :], 2), 1e-38))
            tid = t0 + tl.arange(0, TPI)
            ok = (tid < stop)[None, :]
            tl.store(Out + obase[:, None] + tid[None, :] * R, v * 0.6931471805599453, ok)
            tl.store(OutW + obase[:, None] + tid[None, :] * R, w * 0.6931471805599453, ok)


def rce_discovery_reference(q, k, k8, chan, nbuf, scale, m0, length):
    """FP32 torch reference of ``_rce_disc`` (exact FP8 quantization of q, FP32 exp)."""
    heads, rows, dim = q.shape
    kv = k.shape[0]
    g = heads // kv
    tiles = (length + 63) // 64
    out = torch.empty((heads, tiles, rows), dtype=torch.float32, device=q.device)
    outw = torch.full((heads, tiles, rows), -float("inf"), dtype=torch.float32, device=q.device)
    qf = q.float()
    for h in range(heads):
        kh = h // g
        if m0 > 0:
            qs = qf[h] * chan[kh][None, :]
            s = qs.abs().amax(1).clamp_min(1e-30) / 448.
            q8 = (qs / s[:, None]).clamp(-448., 448.).to(k8.dtype).float()
            sc = q8 @ k8[kh, :64 * m0].float().T * (s * scale)[:, None]          # [R, 64 m0]
            sc = sc.reshape(rows, m0, 64)
            out[h, :m0] = torch.logsumexp(sc, -1).T
            nn = nbuf[kh, :64 * m0].float().reshape(m0, 64)
            outw[h, :m0] = torch.logsumexp(sc + nn.clamp_min(1e-38).log()[None], -1).T
        for t in range(m0, tiles):
            kk = k[kh, 64 * t:min(64 * t + 64, length)].float()
            out[h, t] = torch.logsumexp(qf[h] @ kk.T * scale, -1)
    return out, outw


def rce_discovery(q, k, k8, chan, nbuf, scale, m0, length, *, out=None, outw=None, cfg=None):
    """``[H, T, R]`` per-tile lse (optional FP8, mandatory exact BF16) and ``[H, T, R]`` contrast-weighted log mass
    (optional tiles only). LLaDA / SDAR geometry (4 query heads per KV head, 32 rows, D = 128)."""
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    heads, rows, dim = q.shape
    kv = k.shape[0]
    if heads != 4 * kv or rows != 32 or dim != 128 or q.stride(-1) != 1 or k.stride(-1) != 1:
        raise ValueError("Unsupported RCE discovery geometry")
    tiles = (length + 63) // 64
    shape = (heads, tiles, rows)
    out = torch.empty(shape, device=q.device, dtype=torch.float32) if out is None else out
    outw = torch.empty(shape, device=q.device, dtype=torch.float32) if outw is None else outw
    if not q.is_cuda and not INTERPRET:
        a, b = rce_discovery_reference(q, k, k8, chan, nbuf, scale, m0, length)
        out.copy_(a)
        outw.copy_(b)
        return out, outw
    cfg = dict(k13.llada_fast_launch(kv, tiles), **(cfg or {}))
    tpp, tpi = int(cfg["tpp"]), int(cfg["tpi"])
    nch = triton.cdiv(m0, tpp) if m0 > 0 else 0
    scr = k11._scratch(q.device, kv * 128 * 128)
    _rce_disc[(kv, nch + 1)](q, k, k8, chan, nbuf, out, outw, scr, length, m0, tiles, tpp, nch, q.stride(0),
                             q.stride(1), k.stride(0), k.stride(1), k8.stride(0), k8.stride(1), chan.stride(0),
                             nbuf.stride(0), out.stride(0), float(scale) * LOG2E, 4, 32, 128, tpi,
                             num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]))
    return out, outw


@triton.jit
def _rce_cost(LM, LW, hrow, row, t, M0, T, OH, R: tl.constexpr, lse, pbos, delta, cfac):
    """Residual costs ``c [RU, BT]`` of tiles ``t [BT]`` (``t >= M0`` -> 0); tile 0 without BOS."""
    tv = (t < M0) & (t < T)
    ptr = hrow.to(tl.int64)[:, None] * OH + t[None, :] * R + row[:, None]
    lm = tl.load(LM + ptr, tv[None, :], -float("inf"))
    lw = tl.load(LW + ptr, tv[None, :], -float("inf"))
    p = tl.exp(lm - lse[:, None])
    p = tl.where(t[None, :] == 0, tl.maximum(p - pbos[:, None], 0.), p)
    w = tl.exp(lw - lse[:, None])
    c = cfac[:, None] * (w + delta[:, None] * p)
    return tl.where(tv[None, :], c, 0.), p


@triton.jit(do_not_specialize=["L", "M0", "T"])
def _rce_select(LM, LW, Q, K, V, MU, ANC, OMEGA, SIG, KEEP, KCNT, KEYS, PERM, L, M0, T, LAM, SCALE, SQH,
                QH, QR, KH, KT, VH, VT, MUH, MUT, OH, KPH, SIGB,
                GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BR: tl.constexpr,
                TP2: tl.constexpr, GQA: tl.constexpr, HEADS: tl.constexpr, RU: tl.constexpr):
    u = tl.program_id(0)
    rows = tl.arange(0, RU)
    if GQA:
        hrow = u * GROUP + rows // R
        kvh = u
    else:
        hrow = u + rows * 0
        kvh = u // GROUP
    row = rows % R
    b = hrow // HEADS
    dim = tl.arange(0, D)
    # ---- pass 1: row lse over every column
    mx = tl.full([RU], -float("inf"), tl.float32)
    se = tl.zeros([RU], tl.float32)
    for t0 in range(0, T, BT):
        t = t0 + tl.arange(0, BT)
        x = tl.load(LM + hrow.to(tl.int64)[:, None] * OH + t[None, :] * R + row[:, None], (t < T)[None, :],
                    -float("inf"))
        mn = tl.maximum(mx, tl.max(x, 1))
        se = se * tl.exp(mx - mn) + tl.sum(tl.exp(x - mn[:, None]), 1)
        mx = mn
    lse = mx + tl.log(se)
    q = tl.load(Q + hrow.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :]).to(tl.float32)
    k0 = tl.load(K + kvh.to(tl.int64) * KH + dim).to(tl.float32)
    v0 = tl.load(V + kvh.to(tl.int64) * VH + dim).to(tl.float32)
    pbos = tl.exp(tl.sum(q * k0[None, :], 1) * SCALE - lse)
    # ---- pass 2: mandatory mass, mandatory mean, sum_t P_t mu_t
    pm = tl.zeros([RU], tl.float32)
    for tm in range(M0, T):                     # scalar loop variable: not ``t`` (re-bound to a block below)
        x = tl.load(LM + hrow.to(tl.int64) * OH + tm * R + row)
        pm += tl.exp(x - lse)
    keys = M0 * 64 + tl.arange(0, 64)
    vm = tl.load(V + kvh.to(tl.int64) * VH + keys.to(tl.int64)[:, None] * VT + dim[None, :], (keys < L)[:, None],
                 0.).to(tl.float32)
    mum = tl.sum(vm, 0) / tl.maximum(tl.minimum(L - M0 * 64, 64), 1).to(tl.float32)
    acc = tl.zeros([RU, D], tl.float32)
    for t0 in range(0, M0, BT):
        t = t0 + tl.arange(0, BT)
        tv = t < M0
        x = tl.load(LM + hrow.to(tl.int64)[:, None] * OH + t[None, :] * R + row[:, None], tv[None, :],
                    -float("inf"))
        p = tl.exp(x - lse[:, None])
        p = tl.where(t[None, :] == 0, tl.maximum(p - pbos[:, None], 0.), p)
        mu = tl.load(MU + kvh.to(tl.int64) * MUH + t.to(tl.int64)[:, None] * MUT + dim[None, :], tv[:, None], 0.)
        acc += tl.dot(p, mu, input_precision="ieee")
    anc = tl.load(ANC + kvh * D + dim)
    sk = pbos[:, None] * v0[None, :] + pm[:, None] * mum[None, :] + acc - anc[None, :]
    delta = tl.sqrt(tl.sum(sk * sk, 1))
    cfac = tl.load(OMEGA + hrow) * SQH / tl.load(SIG + b * SIGB + row)
    # ---- pass 3: costs, aligned keys, per-row totals
    tot = tl.zeros([RU], tl.float32)
    for t0 in range(0, TP2, BT):
        t = t0 + tl.arange(0, BT)
        c, p = _rce_cost(LM, LW, hrow, row, t, M0, T, OH, R, lse, pbos, delta, cfac)
        tot += tl.sum(c, 1)
        tl.store(KEYS + u.to(tl.int64) * TP2 + t, tl.where(t < M0, tl.max(c, 0), -1.))
    tl.debug_barrier()
    ids = tl.arange(0, TP2)
    kf = tl.load(KEYS + u.to(tl.int64) * TP2 + ids)
    packed = (kf.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (TP2 - 1 - ids).to(tl.int64)
    srt = tl.sort(packed, descending=True)
    perm = (TP2 - 1 - (srt & 0xFFFFFFFF)).to(tl.int32)
    tl.store(PERM + u.to(tl.int64) * TP2 + ids, perm)
    tl.debug_barrier()
    # ---- pass 4: chunked head scan with early exit: k = min{k : max_i (tot_i - prefix_i(k)) <= LAM}
    kk = 0
    if tl.max(tot, 0) > LAM:
        kk = M0
        carry = tl.zeros([RU], tl.float32)
        r0 = 0
        found = 0
        while (r0 < M0) & (found == 0):
            rk = r0 + tl.arange(0, BR)
            tt = tl.load(PERM + u.to(tl.int64) * TP2 + rk, rk < M0, 0)
            c, p = _rce_cost(LM, LW, hrow, row, tt, M0, T, OH, R, lse, pbos, delta, cfac)
            c = tl.where((rk < M0)[None, :], c, 0.)
            need = tl.max(tot[:, None] - (carry[:, None] + tl.cumsum(c, 1)), 0)
            hit = (need <= LAM) & (rk < M0)
            first = tl.min(tl.where(hit, rk, M0), 0)
            if first < M0:
                kk = first + 1
                found = 1
            carry += tl.sum(c, 1)
            r0 += BR
    tl.store(KCNT + u, kk)
    # ---- keep map (mandatory columns kept)
    for r0 in range(0, TP2, BR):
        rk = r0 + tl.arange(0, BR)
        tt = tl.load(PERM + u.to(tl.int64) * TP2 + rk)
        ok = rk < M0
        if GQA:
            for j in tl.static_range(GROUP):
                tl.store(KEEP + (u * GROUP + j).to(tl.int64) * KPH + tt, rk < kk, ok)
        else:
            tl.store(KEEP + u.to(tl.int64) * KPH + tt, rk < kk, ok)
    for t0 in range(M0, T, BT):
        t = t0 + tl.arange(0, BT)
        if GQA:
            for j in tl.static_range(GROUP):
                tl.store(KEEP + (u * GROUP + j).to(tl.int64) * KPH + t, t >= 0, t < T)
        else:
            tl.store(KEEP + u.to(tl.int64) * KPH + t, t >= 0, t < T)


class RCEWorkspace:
    def __init__(self, units_h, tiles, device):
        self.tp2 = max(_pow2(tiles), 64)
        self.keys = torch.empty((units_h, self.tp2), dtype=torch.float32, device=device)
        self.perm = torch.empty((units_h, self.tp2), dtype=torch.int32, device=device)
        self.keep = torch.empty((units_h, tiles), dtype=torch.bool, device=device)
        self.kcnt = torch.empty((units_h,), dtype=torch.int32, device=device)


def rce_costs_production(lm, lw, q, k, v, cc, omega, sigma, scale, m0, length, *, heads, norm="sqrtH"):
    """FP32 production residual costs ``c [U_h, R, m0]`` from the discovery outputs (as ``_rce_select``)."""
    uh, tiles, rows = lm.shape
    g = uh // k.shape[0]
    lse = torch.logsumexp(lm, 1)
    s0 = (q.float() * k[:, 0].float().repeat_interleave(g, 0)[:, None, :]).sum(-1) * scale
    pbos = (s0 - lse).exp()
    P = (lm[:, :m0] - lse[:, None, :]).exp()
    P[:, 0] = (P[:, 0] - pbos).clamp_min(0)
    W = (lw[:, :m0] - lse[:, None, :]).exp()
    pm = (lm[:, m0:] - lse[:, None, :]).exp().sum(1)
    mum = v[:, 64 * m0:length].float().mean(1).repeat_interleave(g, 0)
    mu = cc.mu[:, :m0].repeat_interleave(g, 0)
    sk = pbos[..., None] * v[:, 0].float().repeat_interleave(g, 0)[:, None, :] + pm[..., None] * mum[:, None, :] + \
        torch.einsum("htr,htd->hrd", P, mu) - cc.anchor.repeat_interleave(g, 0)[:, None, :]
    delta = sk.norm(dim=-1)
    b = torch.arange(uh, device=lm.device) // heads
    fac = math.sqrt(heads) if norm == "sqrtH" else 1.
    cfac = omega.float()[:, None] * fac / sigma.float()[b]
    return (cfac[:, None, :] * (W + delta[:, None, :] * P)).transpose(1, 2).contiguous()


def rce_select_layer(lm, lw, q, k, v, cc, omega, sigma, scale, m0, length, lam, *, heads):
    """Production ``rce_layer`` (torch, graph capturable): one unit per layer and request, items = (head, tile),
    per-row constraint ``sum_h omega_h (W + delta P) / sigma <= lam``. Returns ``(keep [U_h, T], k [B])``."""
    uh, tiles, rows = lm.shape
    c = rce_costs_production(lm, lw, q, k, v, cc, omega, sigma, scale, m0, length, heads=heads, norm="H")
    batch = uh // heads
    cu = c.reshape(batch, heads, rows, m0).permute(0, 2, 1, 3).reshape(batch, rows, heads * m0)
    order, need = prefix_plan(cu, unit_rows=rows)
    kk = first_k(need, float(lam))
    keep_u = keep_from_order(order, kk, heads * m0).reshape(uh, m0)
    keep = torch.ones((uh, tiles), dtype=torch.bool, device=lm.device)
    keep[:, :m0] = keep_u
    return keep, kk


def rce_select_reference(lm, lw, q, k, v, cc, omega, sigma, scale, m0, length, lam, *, gqa, heads):
    """FP32 torch reference of ``_rce_select`` (same normalization, BOS subtraction, sketch, costs, aligned order with
    ties to the lower tile id and the uncapped crossing). ``q [U_h, R, D]``, ``k / v [KV, L, D]`` (one request per
    ``heads`` query heads), ``sigma [B, R]``. Returns ``(keep [U_h, T], k_u [U])``."""
    uh, tiles, rows = lm.shape
    kv = k.shape[0]
    g = uh // kv
    lse = torch.logsumexp(lm, 1)                                               # [U_h, R]
    s0 = (q.float() * k[:, 0].float().repeat_interleave(g, 0)[:, None, :]).sum(-1) * scale
    pbos = (s0 - lse).exp()
    P = (lm[:, :m0] - lse[:, None, :]).exp()
    P[:, 0] = (P[:, 0] - pbos).clamp_min(0)
    W = (lw[:, :m0] - lse[:, None, :]).exp()
    pm = (lm[:, m0:] - lse[:, None, :]).exp().sum(1)
    mum = v[:, 64 * m0:length].float().mean(1).repeat_interleave(g, 0)
    mu = cc.mu[:, :m0].repeat_interleave(g, 0)
    sk = pbos[..., None] * v[:, 0].float().repeat_interleave(g, 0)[:, None, :] + pm[..., None] * mum[:, None, :] + \
        torch.einsum("htr,htd->hrd", P, mu) - cc.anchor.repeat_interleave(g, 0)[:, None, :]
    delta = sk.norm(dim=-1)
    b = torch.arange(uh, device=lm.device) // heads
    cfac = omega.float()[:, None] * math.sqrt(heads) / sigma.float()[b]
    c = cfac[:, None, :] * (W + delta[:, None, :] * P)                       # [U_h, m0, R]
    c = c.transpose(1, 2)                                                      # [U_h, R, m0]
    if gqa:
        c = c.reshape(uh // g, g * rows, m0)
    order, need = prefix_plan(c.double(), unit_rows=c.shape[1])
    kk = first_k(need, float(lam))
    keep_u = keep_from_order(order, kk, m0)
    if gqa:
        keep_u = keep_u.repeat_interleave(g, 0)
    keep = torch.ones((uh, tiles), dtype=torch.bool, device=lm.device)
    keep[:, :m0] = keep_u
    return keep, kk


def rce_select(lm, lw, q, k, v, cc, omega, sigma, scale, m0, length, lam, *, gqa, heads, workspace=None,
               bt=64, br=64, warps=4):
    """Fused uncapped RCE selector -> keep ``[U_h, T]`` (mandatory kept). ``gqa``: one shared list per KV group
    (``rce_gqa``), else per query head (``rce_head``)."""
    uh, tiles, rows = lm.shape
    kv = k.shape[0]
    g = uh // kv
    if rows != 32 or q.shape[-1] != 128:
        raise ValueError("Unsupported RCE selector geometry")
    if m0 == 0:
        keep = torch.ones((uh, tiles), dtype=torch.bool, device=lm.device)
        return keep, torch.zeros(uh // g if gqa else uh, dtype=torch.int32, device=lm.device)
    if not lm.is_cuda and not INTERPRET:
        return rce_select_reference(lm, lw, q, k, v, cc, omega, sigma, scale, m0, length, lam, gqa=gqa, heads=heads)
    ws = workspace or RCEWorkspace(uh, tiles, lm.device)
    units = uh // g if gqa else uh
    sig = sigma if sigma.dim() == 2 else sigma[None]
    _rce_select[(units,)](lm, lw, q, k, v, cc.mu, cc.anchor, omega, sig, ws.keep, ws.kcnt, ws.keys, ws.perm,
                          length, m0, tiles, float(lam), float(scale), math.sqrt(heads), q.stride(0), q.stride(1),
                          k.stride(0), k.stride(1), v.stride(0), v.stride(1), cc.mu.stride(0), cc.mu.stride(1),
                          lm.stride(0), ws.keep.stride(0), sig.stride(0), g, 32, 128, bt, br, ws.tp2, bool(gqa),
                          heads, g * 32 if gqa else 32, num_warps=warps)
    return ws.keep, ws.kcnt[:units]
