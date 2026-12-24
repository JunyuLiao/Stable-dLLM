"""Gate 2M (D-072) exact-tensor diagnostics (pure torch; model independent; CPU-testable).

Conventions (shared by M1 / M2 / M3; identical to the frozen method's geometry):

* queries ``q [H, R, D]`` (any float dtype, any strides), keys / values ``[KV, L, D]`` (GQA group ``G = H / KV``),
  natural-softmax attention over all ``L`` visible keys in FP32 (TF32 disabled);
* KV64 tiles; the active canvas starts at ``start``; the OPTIONAL prefix tiles are ``[0, m0)`` with
  ``m0 = start // 64``; tiles ``[m0, ceil(L / 64))`` are mandatory (canvas + the partial prefix tile it shares);
* BOS-0 is separated exactly as the method's ``bos_subtract``: tile 0's optional mass EXCLUDES token 0 (``p_bos``),
  so ``R_{i,0} = sum_t p_{i,t}`` over optional tiles is the row's optional prefix mass after BOS-0 subtraction;
* per-head "unit" keys: ``max-row`` = ``max_i p_{i,t}`` (the frozen R1-Geo sort key), ``mean-row`` = ``mean_i p_{i,t}``
  (SparseD / MAGE-style pooling), ``qprobe`` = ``max_i`` over the 8 strided probe rows (``rows[::R/8]``).
"""
from __future__ import annotations

import math

import torch

TILE = 64
R0_FLOOR = 1e-6


class _NoTF32:
    def __enter__(self):
        self.m = torch.backends.cuda.matmul.allow_tf32
        self.c = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return self

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32 = self.m
        torch.backends.cudnn.allow_tf32 = self.c


def head_probs(q, k, scale, h, G):
    """Exact FP32 attention probabilities ``[R, L]`` of query head ``h``."""
    with _NoTF32():
        s = torch.matmul(q[h].float(), k[h // G].float().transpose(0, 1)) * scale
    return torch.softmax(s, -1)


def tile_split(p, start):
    """Split row probabilities ``p [..., L]`` into (optional tile masses ``[..., m0]`` with token 0 excluded from
    tile 0, ``p_bos [...]``, ``p_mand [...]``)."""
    L = p.shape[-1]
    m0 = start // TILE
    pbos = p[..., 0]
    if m0 == 0:
        return p.new_zeros(p.shape[:-1] + (0,)), pbos, p[..., 1:].sum(-1)
    pt = p[..., :m0 * TILE].reshape(p.shape[:-1] + (m0, TILE)).sum(-1)
    pt[..., 0] = pt[..., 0] - pbos
    pmand = p[..., m0 * TILE:].sum(-1)
    assert pmand.shape == pbos.shape and L >= m0 * TILE
    return pt.clamp_min(0), pbos, pmand


def tile_masses(q, k, scale, start, *, heads=None):
    """(``pt [H, R, m0]``, ``pbos [H, R]``, ``pmand [H, R]``) exact FP32, BOS-0 separated."""
    H = q.shape[0]
    G = H // k.shape[0]
    hs = range(H) if heads is None else heads
    pts, pbs, pms = [], [], []
    for h in hs:
        p = head_probs(q, k, scale, h, G)
        pt, pb, pm = tile_split(p, start)
        pts.append(pt)
        pbs.append(pb)
        pms.append(pm)
        del p
    return torch.stack(pts), torch.stack(pbs), torch.stack(pms)


def topn(n_tiles, frac):
    """Tiles kept by a top-``frac`` set over ``n_tiles`` optional tiles (at least 1 when any exist)."""
    return 0 if n_tiles <= 0 else max(1, math.ceil(frac * n_tiles - 1e-9))


def top_mask(key, n):
    """Boolean ``[..., m0]`` mask of the ``n`` largest entries (stable: lower tile index wins ties)."""
    m0 = key.shape[-1]
    out = torch.zeros(key.shape, dtype=torch.bool, device=key.device)
    if n <= 0 or m0 == 0:
        return out
    n = min(n, m0)
    order = torch.argsort(key, dim=-1, descending=True, stable=True)
    out.scatter_(-1, order[..., :n], True)
    return out


def unit_key(pt, mode):
    """Per-head tile key ``[H, m0]`` from row masses ``pt [H, R, m0]``: ``max`` | ``mean`` | ``qprobe``."""
    if mode == "max":
        return pt.amax(1)
    if mode == "mean":
        return pt.mean(1)
    if mode == "qprobe":
        R = pt.shape[1]
        stride = max(1, R // 8)
        return pt[:, ::stride].amax(1)
    raise ValueError(mode)


# ================================================================================================ M1 drift
def m1_head_metrics(prof_t, prof_0, prof_r4, frac):
    """Per-head drift metrics of the mean-row tile profile ``prof_* [H, m0]`` at step t vs the Call-0 set and the
    periodic r = 4 set: (call0 mass recall [H], call0 Jaccard [H], r4 mass recall [H], r4 Jaccard [H])."""
    H, m0 = prof_t.shape
    n = topn(m0, frac)
    if n == 0:
        nan = torch.full((H,), float("nan"))
        return nan, nan, nan, nan
    st = top_mask(prof_t, n)
    s0 = top_mask(prof_0, n)
    s4 = top_mask(prof_r4, n)
    best = (prof_t * st).sum(-1).clamp_min(1e-30)

    def rec(s):
        return ((prof_t * s).sum(-1) / best).clamp(0, 1)

    def jac(s):
        inter = (s & st).sum(-1).float()
        union = (s | st).sum(-1).float().clamp_min(1)
        return inter / union
    return rec(s0).cpu(), jac(s0).cpu(), rec(s4).cpu(), jac(s4).cpu()


def cos_drift(qt, q0, rows=None):
    """Mean ``1 - cos(q_t, q_0)`` over heads and the selected rows (``rows`` bool ``[R]``; None = all)."""
    a, b = qt.float(), q0.float()
    c = torch.nn.functional.cosine_similarity(a, b, dim=-1)                    # [H, R]
    if rows is not None:
        if not bool(rows.any()):
            return None
        c = c[:, rows]
    return float((1 - c).mean())


# ================================================================================================ M2 step metrics
def step_metrics(conf_d, arg_d, pd_of_argd, conf_s, arg_s, ps_of_argd, masked, accept_d, accept_s):
    """Single-step paired metrics at one canvas state (1-D tensors over canvas positions):

    * ``false_reject_rate``: share of dense-accepted positions that the sparse forward does not accept;
    * ``false_accept_wrong_rate``: share of still-masked positions where the sparse forward accepts a token whose
      argmax differs from the dense argmax;
    * ``top1_flip_on_dense_accept``: share of dense-accepted positions whose sparse argmax differs;
    * ``accept_set_jaccard``: Jaccard of the accepted (position, token) pairs (1.0 when both are empty);
    * ``mean_conf_drop_on_dense_accept``: mean ``p_dense(argmax_dense) - p_sparse(argmax_dense)`` on dense accepts.
    """
    masked = masked.bool()
    ad, as_ = accept_d.bool() & masked, accept_s.bool() & masked
    flip = arg_s != arg_d
    n_ad, n_as, n_m = int(ad.sum()), int(as_.sum()), int(masked.sum())
    inter = int((ad & as_ & ~flip).sum())
    union = n_ad + n_as - inter
    return dict(
        masked_positions=n_m, dense_accepts=n_ad, sparse_accepts=n_as,
        false_reject_rate=(int((ad & ~as_).sum()) / n_ad) if n_ad else None,
        false_accept_wrong_rate=(int((as_ & flip).sum()) / n_m) if n_m else None,
        top1_flip_on_dense_accept=(int((ad & flip).sum()) / n_ad) if n_ad else None,
        accept_set_jaccard=(inter / union) if union else 1.0,
        mean_conf_drop_on_dense_accept=float((pd_of_argd - ps_of_argd)[ad].mean()) if n_ad else None,
        top1_flip_rate_masked=(int((masked & flip).sum()) / n_m) if n_m else None)


def logit_summary(logits):
    """(top-1 prob, argmax) of FP32 logits ``[n, V]`` (full-vocabulary softmax)."""
    lp = torch.log_softmax(logits.float(), -1)
    conf, arg = lp.max(-1)
    return conf.exp(), arg, lp


# ================================================================================================ omitted mass (Rmax)
def omitted_from_tiles(q, k, scale, start, keep, *, fold_bos=True, units_rows=None):
    """Exact omitted attention mass per (head, row) ``[H, R]`` of an in-house tile keep map ``keep [U, tiles]``
    (``U = H * ceil(R / units_rows)``; row ``i`` of head ``h`` uses unit ``h * PU + i // units_rows``). Token 0 is
    always attended when ``fold_bos`` (the consumer's exact BOS-0 fold), else only with tile 0."""
    H, R = q.shape[:2]
    G = H // k.shape[0]
    L = k.shape[1]
    tiles = -(-L // TILE)
    ur = units_rows or R
    PU = -(-R // ur)
    out = torch.empty((H, R), dtype=torch.float32, device=q.device)
    for h in range(H):
        p = head_probs(q, k, scale, h, G)                                      # [R, L]
        pad = tiles * TILE - L
        pp = torch.nn.functional.pad(p, (0, pad)).view(R, tiles, TILE)
        tm = pp.sum(-1)                                                        # [R, tiles]
        kr = keep[h * PU:(h + 1) * PU].bool()                                  # [PU, tiles]
        kr = kr.repeat_interleave(ur, 0)[:R]
        om = (tm * (~kr)).sum(-1)
        if fold_bos:
            om = om - p[:, 0] * (~kr[:, 0])
        out[h] = om.clamp_min(0)
        del p, pp
    return out


def omitted_from_reads(q, k, scale, read, qblock):
    """Exact omitted attention mass per (head, row) ``[H, R]`` of a SOTA read set ``read [H, P, L]`` (``P`` query
    blocks of ``qblock`` rows; ``P = 1`` means one set for all rows; None = dense = 0)."""
    H, R = q.shape[:2]
    G = H // k.shape[0]
    if read is None:
        return torch.zeros((H, R), dtype=torch.float32, device=q.device)
    out = torch.empty((H, R), dtype=torch.float32, device=q.device)
    P = read.shape[1]
    rows = torch.zeros(R, dtype=torch.long, device=q.device) if P == 1 else \
        (torch.arange(R, device=q.device) // qblock).clamp_max(P - 1)
    for h in range(H):
        p = head_probs(q, k, scale, h, G)
        m = read[h].index_select(0, rows).bool()                               # [R, L]
        out[h] = (p * (~m)).sum(-1).clamp_min(0)
        del p
    return out


def rmax_summary(omitted_by_layer):
    """``omitted_by_layer``: list of ``[H, R]`` tensors (one per sparse layer call). Per head ``Rmax = max_i R_i``;
    returns (p95 over layers x heads, mean over layers x heads, mean over layers x heads x rows)."""
    if not omitted_by_layer:
        return dict(step_rmax_p95=None, step_rmax_mean=None, step_rmean=None)
    rm = torch.cat([o.amax(1) for o in omitted_by_layer]).double()
    allr = torch.cat([o.reshape(-1) for o in omitted_by_layer]).double()
    return dict(step_rmax_p95=float(torch.quantile(rm, 0.95)), step_rmax_mean=float(rm.mean()),
                step_rmean=float(allr.mean()))


# ================================================================================================ M3 RMS error
def rms_error_samples(q, k, v, scale, start, skips, *, key_mode="max", heads=None):
    """Exact relative output error of sparse attention that keeps, per head, the top ``(1 - skip) m0`` optional
    tiles by the ``key_mode`` unit key (+ every mandatory key + BOS-0). Returns a dict of flat FP32 CPU tensors in
    (head, skip, row) order (each sample carries its ``skip`` / ``head`` labels): ``skip``, ``e`` = ``||o_hat - o|| / max(||o||, 1e-6)``, ``R`` = omitted optional mass, ``R0`` =
    optional mass after BOS-0 subtraction, ``head`` index. Uses ``o_hat - o = (R o - Omega) / (1 - R)`` with
    ``Omega = sum_{omitted} p_j v_j`` (exact)."""
    H, R = q.shape[:2]
    G = H // k.shape[0]
    L = k.shape[1]
    m0 = start // TILE
    out = dict(skip=[], e=[], R=[], R0=[], head=[])
    if m0 < 2:
        return {kk: torch.zeros(0) for kk in out}
    hs = range(H) if heads is None else heads
    for h in hs:
        p = head_probs(q, k, scale, h, G)                                      # [R, L]
        vf = v[h // G].float()                                                 # [L, D]
        with _NoTF32():
            o = p @ vf                                                         # [R, D]
            pref = p[:, :m0 * TILE].reshape(R, m0, TILE)
            wv = torch.einsum("rtj,tjd->rtd", pref, vf[:m0 * TILE].reshape(m0, TILE, -1))   # [R, m0, D]
        bos_w = p[:, 0:1] * vf[0][None, :]                                     # token-0 contribution [R, D]
        wv[:, 0] -= bos_w
        pt = pref.sum(-1)
        pt[:, 0] -= p[:, 0]
        pt = pt.clamp_min(0)
        r0 = pt.sum(-1)
        key = unit_key(pt[None], key_mode)[0]
        on = o.norm(dim=-1).clamp_min(1e-6)
        for s in skips:
            n = max(0, int(round((1 - s) * m0)))
            keep = top_mask(key, n)
            om_mask = (~keep).float()
            Rk = (pt * om_mask).sum(-1)                                        # [R]
            omega = (wv * om_mask[None, :, None]).sum(1)                       # [R, D]
            diff = (Rk[:, None] * o - omega) / (1 - Rk).clamp_min(1e-12)[:, None]
            e = diff.norm(dim=-1) / on
            out["skip"].append(torch.full((R,), float(s)))
            out["e"].append(e.cpu())
            out["R"].append(Rk.cpu())
            out["R0"].append(r0.cpu())
            out["head"].append(torch.full((R,), float(h)))
        del p, wv
    return {kk: torch.cat(vv) if vv else torch.zeros(0) for kk, vv in out.items()}


def log_mass_exact(q, k, scale, length):
    """Exact FP32 per-(unit, tile, row) log-sum-exp ``[H, tiles, R]`` (the layout of the frozen discovery output;
    LLaDA / SDAR geometry: one unit per head), for the cross-head allocation simulation."""
    H, R = q.shape[:2]
    G = H // k.shape[0]
    tiles = -(-length // TILE)
    out = torch.empty((H, tiles, R), dtype=torch.float32, device=q.device)
    for h in range(H):
        with _NoTF32():
            s = torch.matmul(q[h].float(), k[h // G, :length].float().transpose(0, 1)) * scale     # [R, L]
        pad = tiles * TILE - length
        s = torch.nn.functional.pad(s, (0, pad), value=-math.inf).view(R, tiles, TILE)
        out[h] = torch.logsumexp(s, -1).transpose(0, 1)
    return out.contiguous()


def starvation(keep, m0, r0_unit, thresh=0.05):
    """Share of units with ``R_{u,0} > thresh`` that keep ZERO optional tiles (``keep [U, tiles]``)."""
    sel = r0_unit > thresh
    if not bool(sel.any()) or m0 == 0:
        return None, int(sel.sum())
    zero = keep[:, :m0].sum(1) == 0
    return float((zero & sel).sum()) / float(sel.sum()), int(sel.sum())


# ================================================================================================ M3 profile / rows
def head_profile(pt, pbos, pmand):
    """Per-head (row-averaged) BOS / tile-0 / mass-concentration profile from ``tile_masses`` outputs."""
    H, R, m0 = pt.shape
    r0 = pt.sum(-1).mean(1)                                                   # [H]
    pb = pbos.mean(1)
    t0 = pt[..., 0].mean(1) if m0 else torch.zeros(H, device=pt.device)
    share = pb / (pb + t0).clamp_min(1e-9)
    prof = pt.mean(1)                                                          # [H, m0]
    k90, k95 = [], []
    for h in range(H):
        s = torch.sort(prof[h], descending=True).values
        tot = float(s.sum())
        if tot <= 0 or m0 == 0:
            k90.append(0)
            k95.append(0)
            continue
        c = torch.cumsum(s, 0) / tot
        k90.append(int((c < 0.90).sum()) + 1)
        k95.append(int((c < 0.95).sum()) + 1)
    return dict(R0=r0.cpu(), p_bos=pb.cpu(), p_tile0_rest=t0.cpu(), bos_share_of_tile0=share.cpu(),
                k90_tiles=torch.tensor(k90, dtype=torch.float32), k95_tiles=torch.tensor(k95, dtype=torch.float32))


def row_heterogeneity(pt, unmasked, frac=0.05):
    """Intra-canvas row disagreement per head at one step (``pt [H, R, m0]``, ``unmasked`` bool ``[R]``):
    mean pairwise top-``frac`` Jaccard by row category, and at a matched per-head budget ``ceil(frac m0)`` the worst-
    row / p95-row omitted optional mass of ``mean-row``, ``qprobe`` (8 strided rows) and ``max-row`` selection."""
    H, R, m0 = pt.shape
    n = topn(m0, frac)
    res = dict(jac_all_pairs=[], jac_unmasked_vs_masked=[], jac_masked_vs_masked=[], jac_unmasked_vs_unmasked=[])
    for mode in ("mean", "qprobe", "max"):
        res[f"worst_row_omitted_{mode}"] = []
        res[f"p95_row_omitted_{mode}"] = []
    if n == 0:
        return {kk: torch.zeros(0) for kk in res}
    um = unmasked.bool().to(pt.device)
    mk = ~um
    off = ~torch.eye(R, dtype=torch.bool, device=pt.device)
    for h in range(H):
        x = top_mask(pt[h], n).float()                                         # [R, m0]
        inter = x @ x.T
        jac = inter / (2 * n - inter).clamp_min(1)

        def mean_of(sel):
            sel = sel & off
            return float(jac[sel].mean()) if bool(sel.any()) else float("nan")
        res["jac_all_pairs"].append(mean_of(torch.ones_like(off)))
        res["jac_unmasked_vs_masked"].append(mean_of(um[:, None] & mk[None, :]))
        res["jac_masked_vs_masked"].append(mean_of(mk[:, None] & mk[None, :]))
        res["jac_unmasked_vs_unmasked"].append(mean_of(um[:, None] & um[None, :]))
        for mode in ("mean", "qprobe", "max"):
            keep = top_mask(unit_key(pt[h:h + 1], mode)[0], n)
            om = (pt[h] * (~keep).float()).sum(-1)                             # [R]
            res[f"worst_row_omitted_{mode}"].append(float(om.max()))
            res[f"p95_row_omitted_{mode}"].append(float(torch.quantile(om.double(), 0.95)))
    return {kk: torch.tensor(vv, dtype=torch.float32) for kk, vv in res.items()}


def binned(x, y, edges):
    """Per-bin (n, mean, median, p90) of ``y`` over ``x`` bins ``[e_i, e_{i+1})`` (last bin closed)."""
    import numpy as np
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    out = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        sel = (x >= lo) & ((x < hi) if i < len(edges) - 2 else (x <= hi))
        v = y[sel & np.isfinite(y)]
        out.append(dict(bin_lo=lo, bin_hi=hi, n=int(v.size), mean=float(v.mean()) if v.size else None,
                        median=float(np.median(v)) if v.size else None,
                        p90=float(np.quantile(v, 0.9)) if v.size else None))
    return out


# ================================================================================================ batched (per layer)
def layer_probs(q, k, scale, heads=None):
    """Exact FP32 probabilities ``[h, R, L]`` of the query heads ``heads`` (a contiguous range aligned to whole GQA
    groups; None = all heads) without materializing the GQA-expanded keys."""
    H, R, D = q.shape
    KV, L, _ = k.shape
    G = H // KV
    h0, h1 = (0, H) if heads is None else (heads.start, heads.stop)
    assert h0 % G == 0 and h1 % G == 0
    k0, k1 = h0 // G, h1 // G
    with _NoTF32():
        s = torch.matmul(q[h0:h1].float().reshape(k1 - k0, G * R, D), k[k0:k1].float().transpose(1, 2)) * scale
    return torch.softmax(s, -1).view(h1 - h0, R, L)


def head_chunks(H, KV, max_heads):
    """Head ranges of whole GQA groups with at most ``max(max_heads, G)`` heads each."""
    G = H // KV
    step = max(G, (max_heads // G) * G)
    return [range(h, min(H, h + step)) for h in range(0, H, step)]


def unit_rows_map(keep, H, R, units_rows):
    """Per-row view ``[H, R, tiles]`` of a unit keep map ``[H * PU, tiles]`` (unit = head x ``units_rows`` rows)."""
    PU = -(-R // units_rows)
    kr = keep.bool().view(H, PU, keep.shape[-1])
    return kr.repeat_interleave(units_rows, 1)[:, :R]


def omitted_tiles_batched(p, keep_rows, fold_bos):
    """Omitted mass ``[h, R]`` from probabilities ``p [h, R, L]`` and per-row tile keep ``[h, R or 1, tiles]``."""
    h, R, L = p.shape
    tiles = keep_rows.shape[-1]
    tm = torch.nn.functional.pad(p, (0, tiles * TILE - L)).view(h, R, tiles, TILE).sum(-1)
    drop = ~keep_rows.bool()
    om = (tm * drop).sum(-1)
    if fold_bos:
        om = om - p[..., 0] * drop[..., 0]
    return om.clamp_min(0)


def omitted_reads_batched(p, read, qblock):
    """Omitted mass ``[h, R]`` of a SOTA read set ``read [h, P, L]`` (None = dense = 0)."""
    h, R, L = p.shape
    if read is None:
        return p.new_zeros((h, R))
    P = read.shape[1]
    if P == 1:
        m = read.bool()
    else:
        rows = (torch.arange(R, device=p.device) // qblock).clamp_max(P - 1)
        m = read.bool().index_select(1, rows)
    return (p * ~m).sum(-1).clamp_min(0)


def omitted_layer(q, k, scale, *, keep=None, units_rows=None, fold_bos=True, read=None, qblock=128, max_heads=32):
    """Exact omitted attention mass ``[H, R]`` of one layer call: in-house tile ``keep [U, tiles]`` (``units_rows``
    rows per unit; None = all rows) or SOTA ``read [H, P, L]``; neither = dense (zeros)."""
    H, R = q.shape[:2]
    if keep is None and read is None:
        return torch.zeros((H, R), dtype=torch.float32, device=q.device)
    out = []
    for hs in head_chunks(H, k.shape[0], max_heads):
        p = layer_probs(q, k, scale, hs)
        if keep is not None:
            kr = unit_rows_map(keep, H, R, units_rows or R)[hs.start:hs.stop]
            out.append(omitted_tiles_batched(p, kr, fold_bos))
        else:
            out.append(omitted_reads_batched(p, read[hs.start:hs.stop], qblock))
        del p
    return torch.cat(out)


def layer_tile_masses(q, k, scale, start, max_heads=32):
    """Batched ``tile_masses``: (``pt [H, R, m0]``, ``pbos [H, R]``, ``pmand [H, R]``)."""
    pts, pbs, pms = [], [], []
    for hs in head_chunks(q.shape[0], k.shape[0], max_heads):
        pt, pb, pm = tile_split(layer_probs(q, k, scale, hs), start)
        pts.append(pt)
        pbs.append(pb)
        pms.append(pm)
    return torch.cat(pts), torch.cat(pbs), torch.cat(pms)


def native_accept(logits, masked, threshold):
    """Native greedy acceptance on still-masked rows (SDAR / LLaDA M2T rule): ``x0 = argmax``, ``conf = softmax(x0)``,
    accepted iff masked and ``conf > threshold``. Returns (accept, x0, conf, probs)."""
    probs = torch.softmax(logits.float(), -1)
    x0 = logits.argmax(-1)
    conf = probs.gather(-1, x0[:, None])[:, 0]
    return masked & (conf > threshold), x0, conf, probs
