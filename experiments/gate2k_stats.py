"""Gate 2K (D-099) measurements as pure tensor functions (CPU-testable; shared by the SDAR / LLaDA / DiffusionGemma
replays). Shapes: ``q [H, R, D]``, ``k / v [KV, L, D]``, natural softmax over all ``L`` visible keys, 64-token tiles,
optional prefix tiles ``[0, m0)``; token 0 (BOS) is always attended and is never part of the optional mass."""
from __future__ import annotations

import math

import torch

from experiments import gate1_12_kernels as k12
from experiments import gate1_13_kernels as k13
from experiments import gate2m_diag as d

TILE = 64


# ================================================================================================ C2: logits
def log_odds(z, y):
    """``logit p_y`` of each row of ``z [n, V]`` without leaving log space."""
    zy = z.gather(-1, y[:, None])[:, 0]
    rest = z.scatter(-1, y[:, None], -math.inf)
    return zy - rest.logsumexp(-1)


def entropy(z):
    lp = torch.log_softmax(z, -1)
    return -(lp.exp() * lp).sum(-1)


def position_stats(zd, zs):
    """Same input, two forwards: dense logits ``zd [n, V]`` and sparse logits ``zs``. One value per position.

    ``dz_inf`` = max |dz|; ``dz_half`` = half of (max dz - min dz), the smallest max-norm over all constant shifts, which
    softmax cannot see; ``r_y`` = max_j |dz_j - dz_y| for the dense top token ``y``; ``dz_var`` = variance of dz over
    the vocabulary; ``margin_*`` = logit of ``y`` minus the best other logit; ``lodds_*`` = log-odds of ``y``."""
    zd, zs = zd.double(), zs.double()
    dz = zs - zd
    y, ys = zd.argmax(-1), zs.argmax(-1)
    dy = dz.gather(-1, y[:, None])
    top2 = lambda z: z.gather(-1, y[:, None])[:, 0] - z.scatter(-1, y[:, None], -math.inf).amax(-1)
    return dict(dz_inf=dz.abs().amax(-1), dz_half=(dz.amax(-1) - dz.amin(-1)) / 2, dz_var=dz.var(-1),
                r_y=(dz - dy).abs().amax(-1), margin_d=top2(zd), margin_s=top2(zs), lodds_d=log_odds(zd, y),
                lodds_s=log_odds(zs, y), H_d=entropy(zd), H_s=entropy(zs), conf_d=torch.softmax(zd, -1).amax(-1),
                conf_s=torch.softmax(zs, -1).amax(-1), flip=(y != ys))


# ================================================================================================ attention pieces
def tile_values(q, k, v, scale, start):
    """Per (head, row, tile) prefix mass ``pt [H, R, m0]`` and value sum ``wv [H, R, m0, D]`` (token 0 removed), plus
    ``p_bos [H, R]``, ``p_mand [H, R]``, ``o_mand [H, R, D]`` and ``o [H, R, D]`` (exact dense output), all FP32."""
    H, R, D = q.shape
    KV, L, _ = k.shape
    G, m0 = H // KV, start // TILE
    p = d.layer_probs(q, k, scale)                                             # [H, R, L]
    vf = v.float().repeat_interleave(G, 0)                                     # [H, L, D]
    n = m0 * TILE
    with d._NoTF32():
        o_mand = torch.bmm(p[..., n:], vf[:, n:])
        pp = p[..., :n].reshape(H, R, m0, TILE).permute(0, 2, 1, 3).reshape(H * m0, R, TILE)
        wv = torch.bmm(pp, vf[:, :n].reshape(H * m0, TILE, D)).view(H, m0, R, D).permute(0, 2, 1, 3).contiguous()
    pt = pp.sum(-1).view(H, m0, R).permute(0, 2, 1).contiguous()
    pb = p[..., 0]
    if m0:
        bos = pb[..., None] * vf[:, :1]
        o = o_mand + wv.sum(2)
        wv[:, :, 0] -= bos
        pt[..., 0] = (pt[..., 0] - pb).clamp_min(0)
    else:
        o = o_mand
    return dict(pt=pt, wv=wv, p_bos=pb, p_mand=p[..., n:].sum(-1), o_mand=o_mand, o=o, v_bos=vf[:, 0])


def head_error(t, keep):
    """Exact change of each head's output when only ``keep [H, m0]`` (or ``[H, R, m0]``) optional tiles are read:
    ``o_hat - o = (R o - omega) / (1 - R)``. Returns (``||o_hat - o|| [H, R]``, omitted mass ``R [H, R]``)."""
    drop = (~keep).float()
    drop = drop[:, None, :].expand_as(t["pt"]) if drop.dim() == 2 else drop
    R = (t["pt"] * drop).sum(-1)
    omega = (t["wv"] * drop[..., None]).sum(2)
    diff = (R[..., None] * t["o"] - omega) / (1 - R).clamp_min(1e-12)[..., None]
    return diff.norm(dim=-1), R


def value_norms(t):
    """Norms of the pieces of each head output, one value per (head, row). ``pre`` / ``mand`` are the average value vectors
    of the optional prefix and of the current block + partial tile (each piece divided by its own mass)."""
    r0 = t["pt"].sum(-1)
    o_pre = t["wv"].sum(2) if t["pt"].shape[-1] else torch.zeros_like(t["o"])
    n = lambda x: x.norm(dim=-1)
    H, R = r0.shape
    return dict(R0=r0, p_bos=t["p_bos"], p_mand=t["p_mand"], v_bos=n(t["v_bos"])[:, None].expand(H, R),
                pre=n(o_pre) / r0.clamp_min(1e-9), mand=n(t["o_mand"]) / t["p_mand"].clamp_min(1e-9), dense=n(t["o"]))


# ================================================================================================ C4: cap replay
def priority_table(log_mass, q, k, scale, mandatory, beta=.5):
    """FP64 priorities of every optional tile of every head: ``ids [H, J]`` in each head's own order, ``val [H, J]``
    (non-increasing), for one selection with BOS separated."""
    J = mandatory.start
    upk = q.shape[0] // k.shape[0]
    inter = k13.principled_intermediates(log_mass, mandatory, J, bos_logit=k12.bos_logit_reference(q, k, scale, upk))
    val = (inter["res"] / inter["r0"].clamp_min(k13.R0_FLOOR) ** beta).amax(-1).clamp_min(0)
    return inter["ids"], torch.nan_to_num(val, nan=0.).float(), inter["r0"][:, 0].amax(-1)


def cap_select(ids, val, cap, total, tiles, mandatory):
    """Production commit rule at per-head cap ``cap``: keep map and the two residual levels ``lam`` (best rejected tile
    among heads below their cap) and ``M`` (best tile refused by a cap)."""
    H, J = val.shape
    cap = min(cap, J)
    keep = k12.commit_reference(ids[:, :cap], val[:, :cap], H, tiles, mandatory, total, batch=1, floor=0)
    count = keep[:, :J].sum(1)
    nxt = torch.where(count < J, val.gather(1, count.clamp_max(J - 1)[:, None])[:, 0], torch.zeros_like(val[:, 0]))
    at_cap = count >= cap
    lam = float(nxt[~at_cap].max()) if bool((~at_cap).any()) else 0.
    M = float(nxt[at_cap].max()) if bool(at_cap.any()) and cap < J else 0.
    return keep, dict(lam=lam, M=M, zero_heads=int((count == 0).sum()), capped_heads=int(at_cap.sum()),
                      kept=int(count.sum()))


# ================================================================================================ C5: drift
def split_log_mass(q, k, scale, keep_tokens):
    """(log mass omitted, log mass kept) per (head, row) over the prefix tokens; ``keep_tokens [H, P]``."""
    H, R, D = q.shape
    KV, P, _ = k.shape
    G = H // KV
    with d._NoTF32():
        s = torch.matmul(q.float().reshape(KV, G * R, D), k.float().transpose(1, 2)).view(H, R, P) * scale
    m = keep_tokens[:, None, :]
    return s.masked_fill(m, -math.inf).logsumexp(-1), s.masked_fill(~m, -math.inf).logsumexp(-1)


def drift(q0, qt, k, scale, keep_tokens, sigma=None):
    """Growth of the omitted-to-kept log-odds over the prefix between two query states, and the spread estimate
    ``scale * ||(q_t - q_0) * sigma_K||`` with ``sigma_K`` the per-dimension standard deviation of the prefix keys."""
    a, b = split_log_mass(q0, k, scale, keep_tokens), split_log_mass(qt, k, scale, keep_tokens)
    if sigma is None:
        sigma = k.float().std(1)
    G = q0.shape[0] // k.shape[0]
    spread = scale * ((qt.float() - q0.float()) * sigma.repeat_interleave(G, 0)[:, None]).norm(dim=-1)
    return (b[0] - b[1]) - (a[0] - a[1]), spread


def keep_to_tokens(keep, m0, start):
    """Token mask over the prefix ``[0, 64 m0)``; token 0 is always kept."""
    out = keep[:, :m0].repeat_interleave(TILE, 1)
    out[:, 0] = True
    return out
