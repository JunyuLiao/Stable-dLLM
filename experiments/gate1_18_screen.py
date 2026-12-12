"""Gate 1.18 Stage 0B forensic core: per-layer-event exact FP64 physics, the selector screen against the exact
projected error (refresh ``t = 0`` and held ``t = 1..3``) and the teacher-forced all-layers-sparse probes (G0.4 /
G0.5). Model-independent: the capture drivers (``gate1_18_capture``) feed ``Forensics.event`` with one layer's
``q [H, R, D]``, ``k / v [KV, L, D]``, ``W_O [hidden, H D]``, the residual (or sandwich-norm attention-output) norm
``sigma [R]`` and the canvas masked flags, and run ``Forensics.probe_*`` around extra side-effect-free forwards.

Everything here is CUDA FP64 (CPU in tests). Selector maps are produced in a vectorized way (one plan per variant,
all thresholds at once) and their true errors are computed in one batched pass:

    o_hat - o = (R o - U_D) / (1 - R),   ||W_O^h e||^2 = e^T G_h e (G_h = W_O^hT W_O^h),   layer = ||W_O e_full||.

Pre-registered screen (frozen in this file before any Stage 0B data; ``SCREEN`` is hashed into every record):
RCE thresholds ``LAM``, control thresholds ``CTRL_LAM``, RCE variants / ablations ``RCE``, controls, the exact
centered oracle, Primal ``R1-Geo(B)`` (production ``fast_lse`` FP8 + ``select_principled`` on CUDA; the FP64
``principled_reference`` on CPU) at the panel budget, and the matched-work maps (equal optional tiles per layer event
as Primal). Records hold numbers only (no values, prompts, token ids or text) and live in mode-0700 ``private``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import json
import math

import torch

from experiments import gate1_18_kernels as k

F64 = torch.float64
LAM = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512, 1.024, 2.048, 4.096)
CTRL_LAM = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6)
KAPPA_BLEND = 0.3
RCE = {
    "rce_head": dict(kind="rce_head"),
    "rce_head_frob": dict(kind="rce_head", omega="frob"),
    "rce_head_H": dict(kind="rce_head", norm="H"),
    "rce_head_mb": dict(kind="rce_head", anchor="mb"),
    "rce_head_blend": dict(kind="rce_head", moment="blend"),
    "rce_head_raw": dict(kind="rce_head", rank="raw"),
    "rce_head_dexact": dict(kind="rce_head", delta="exact"),
    "rce_gqa": dict(kind="rce_gqa"),
    "rce_layer": dict(kind="rce_layer"),
}
CONTROLS = ("postbos_renorm", "rel_damp", "val_err")
MATCHED = ("rce_head", "rce_gqa", "rce_layer", "oracle", "postbos_renorm", "rel_damp", "val_err")
PROBE_VARIANTS = ("rce_head", "rce_gqa", "rce_layer")
TMAX = 3                       # held ages recorded: t = 0 (refresh at calls 1, 5) .. 3
CALLS = 8                      # calls 1..8 of a captured canvas (two r = 4 cycles)
SCREEN = dict(sketch="p_bos v_0 + p_M mean(v_M) + sum_t P_t mu_t", LAM=LAM, CTRL_LAM=CTRL_LAM, KAPPA_BLEND=KAPPA_BLEND, RCE=RCE, CONTROLS=CONTROLS, MATCHED=MATCHED,
              PROBE_VARIANTS=PROBE_VARIANTS, TMAX=TMAX, CALLS=CALLS, refresh="calls 1, 5 (t = (call - 1) mod 4)")
SCREEN_SHA = hashlib.sha256(json.dumps(SCREEN, sort_keys=True).encode()).hexdigest()


def cfg_of(name):
    c = dict(kind="rce_head", omega="spec", norm="sqrtH", anchor="mean", moment="l1", rank="aligned", delta="sketch")
    c.update(RCE[name])
    return c


# ============================================================================== layer constants
class LayerConst:
    """Per-layer output-projection constants (FP64, cached by the caller per layer)."""

    def __init__(self, wo, heads, dim):
        w = wo.detach().to(F64)
        self.wo = w                                                            # [hidden, H D]
        wh = w.reshape(w.shape[0], heads, dim).permute(1, 0, 2)                # [H, hidden, D]
        self.gram = torch.einsum("hcd,hce->hde", wh, wh)                       # [H, D, D]
        self.spec = torch.linalg.matrix_norm(wh, ord=2)
        self.frob = torch.linalg.matrix_norm(wh, ord="fro") / math.sqrt(dim)


# ============================================================================== vectorized plans
def _keeps(order, need, lams):
    """``order [U, K]``, ``need [U, K + 1]``, ``lams [n]`` -> ``keep [n, U, K]``, ``k [n, U]``, proxy ``[n, U]``."""
    lam = torch.as_tensor(lams, dtype=need.dtype, device=need.device)
    ok = need[None] <= lam[:, None, None]
    kk = ok.to(torch.int64).argmax(-1)                                         # [n, U]
    proxy = torch.gather(need[None].expand(len(lam), -1, -1), 2, kk[..., None])[..., 0]
    rank = torch.arange(order.shape[-1], device=order.device)
    chosen = rank[None, None, :] < kk[..., None]
    keep = torch.zeros(len(lam), *order.shape, dtype=torch.bool, device=order.device)
    keep.scatter_(2, order[None].expand(len(lam), -1, -1), chosen)
    return keep, kk, proxy


def _unwrap(kind, keep_u, heads, groups):
    """``[n, U, K]`` unit keeps -> ``[n, H, m0]`` head keeps."""
    if kind == "rce_head" or kind in CONTROLS or kind == "oracle":
        return keep_u
    if kind == "rce_gqa":
        return keep_u.repeat_interleave(groups, 1)
    return keep_u.reshape(keep_u.shape[0], heads, -1)                          # rce_layer


def rce_plan(st, cfg, *, omega, sigma, groups, heads):
    kind = cfg["kind"]
    layer = kind == "rce_layer"
    cc = k.rce_costs(st, omega=omega, sigma=sigma, groups=groups, heads_in_layer=1 if layer else heads,
                     delta=cfg["delta"], norm="H" if layer else cfg["norm"], moment=cfg["moment"],
                     kappa=KAPPA_BLEND)
    wrap = {"rce_head": lambda x: x, "rce_gqa": lambda x: k.gqa_units(x, groups), "rce_layer": k.layer_units}[kind]
    cu = wrap(cc["c"])
    key = wrap(st["P"]).amax(1) if cfg["rank"] == "raw" else None
    c2 = wrap(cc["c2"]) if "c2" in cc else None
    order, need = k.prefix_plan(cu, unit_rows=cu.shape[1], rank_key=key, c2=c2, kappa=cc.get("kappa", 1.))
    return order, need, cu


def oracle_plan(st, const, sigma, heads):
    """Exact centered oracle: ``e_it = ||W_O^h (U_it - P_it o_i)||`` via the Gram matrix; returns ``(order, S_e,
    S_P)`` suffix sums ``[H, R, m0 + 1]`` in the aligned ``max_i e / b`` order (``need_lam = max_i S_e + lam S_P``)."""
    cen = st["U"] - st["P"][..., None] * st["o"][:, :, None, :]                # [H, R, m0, D]
    e2 = (torch.matmul(cen, const.gram[:, None]) * cen).sum(-1)                # [H, R, m0]
    e = e2.clamp_min(0).sqrt()
    b = sigma.to(F64)[None, :, None] / math.sqrt(heads)
    eb = e / b.clamp_min(1e-30)
    order = torch.argsort(-eb.amax(1), dim=-1, stable=True)
    idx = order[:, None, :].expand(-1, eb.shape[1], -1)

    def suffix(x):
        xs = torch.gather(x, 2, idx)
        s = torch.flip(torch.cumsum(torch.flip(xs, [-1]), -1), [-1])
        return torch.cat([s, torch.zeros_like(s[..., :1])], -1)
    return order, suffix(eb), suffix(st["P"])


def oracle_keeps(order, se, sp, lams):
    lam = torch.as_tensor(lams, dtype=F64, device=se.device)
    need = (se[None] + lam[:, None, None, None] * sp[None]).amax(2)            # [n, H, K + 1]
    ok = need <= lam[:, None, None]
    kk = ok.to(torch.int64).argmax(-1)
    proxy = torch.gather(need, 2, kk[..., None])[..., 0]
    rank = torch.arange(order.shape[-1], device=order.device)
    keep = torch.zeros(len(lam), *order.shape, dtype=torch.bool, device=order.device)
    keep.scatter_(2, order[None].expand(len(lam), -1, -1), rank[None, None, :] < kk[..., None])
    return keep, kk, proxy


def matched(order, need, total):
    """Common-threshold (layer-event) allocation of ``total`` unit-columns (``k.matched_keep``) -> ``[1, U, K]``."""
    keep, kk = k.matched_keep(order, need, total)
    return keep[None], kk[None]


# ============================================================================== Primal
def primal_plan(budget, m0, heads):
    from experiments import gate1_13_policy as p13
    parm = p13.parse_arm113("geo:2:disc=fast")
    quota, cap, floor = p13.plan(parm, budget, m0)
    return parm, quota, cap, floor


def primal_reference(st, m0, tiles, budget, heads, kv):
    """CPU FP64 Primal map ``[H, tiles]`` from exact masses (BOS mass moved into the mandatory column, as the
    production ``bos=True`` fix does)."""
    from experiments import gate1_13_kernels as k13
    parm, quota, cap, floor = primal_plan(budget, m0, heads)
    P = st["P"]
    lm = torch.empty(heads, tiles, P.shape[1], dtype=torch.float32)
    lm[:, :m0] = P.clamp_min(1e-38).log().transpose(1, 2).float()
    lm[:, m0:] = (st["pM"] + st["pbos"]).clamp_min(1e-38).log()[:, None, :].float() - math.log(tiles - m0)
    keep = k13.principled_reference(lm.contiguous(), range(m0, tiles), cap, heads * quota, form=parm.rank,
                                    tiles=tiles, mandatory_tiles=range(m0, tiles), batch=1, bos=False,
                                    units_per_kv=heads // kv, floor=floor)
    return keep.to(P.device)


class ProductionPrimal:
    """CUDA production Primal ``geo:2:disc=fast``: FP8 keys (per-event channel scales), all-row ``fast_lse``
    discovery and ``select_principled`` with the exact BOS fix. Also returns the production log masses."""

    def __init__(self):
        self.ws = {}

    def __call__(self, q, kk, scale, m0, length, budget):
        from experiments import gate1_10_kernels as k10
        from experiments import gate1_13_kernels as k13
        heads, kv = q.shape[0], kk.shape[0]
        tiles = k10.tile_count(length)
        parm, quota, cap, floor = primal_plan(budget, m0, heads)
        f8 = k10.FP8Keys(kv, 64 * m0 + 64, kk.shape[-1], q.device)
        f8.scales(kk, 64 * m0)
        f8.extend(kk, 64 * m0)
        lm = torch.empty((heads, tiles, 32), device=q.device)
        x = k13.llada_fp8_fast_lse_discovery(q.contiguous(), kk.contiguous(), f8.buf, f8.chan, scale, m0, length,
                                             out=lm)
        key = (heads, tiles, cap)
        if key not in self.ws:
            self.ws[key] = k10.FloorWorkspace(heads, tiles, 32, cap, tiles, q.device)
        keep = k13.select_principled(x, range(m0, tiles), cap, heads * quota, form=parm.rank, tiles=tiles,
                                     mandatory_tiles=range(m0, tiles), batch=1, bos=parm.bos, q=q, k=kk,
                                     scale=scale, units_per_kv=heads // kv, workspace=self.ws[key],
                                     floor=floor).clone()
        ku = (heads, tiles, m0)                          # uncapped Primal (same total, per-head cap = m0)
        if ku not in self.ws:
            self.ws[ku] = k10.FloorWorkspace(heads, tiles, 32, m0, tiles, q.device)
        self.uncapped = k13.select_principled(x, range(m0, tiles), m0, heads * quota, form=parm.rank, tiles=tiles,
                                              mandatory_tiles=range(m0, tiles), batch=1, bos=parm.bos, q=q, k=kk,
                                              scale=scale, units_per_kv=heads // kv, workspace=self.ws[ku],
                                              floor=floor).clone()
        return keep, x.clone()


def pack_map(kp):
    """bool ``[n, H, m0]`` -> dict(shape, bits uint8 packed along m0) (CPU)."""
    import numpy as np
    a = kp.detach().to(torch.bool).cpu().numpy()
    return dict(shape=list(a.shape), bits=torch.from_numpy(np.packbits(a, axis=-1)))


def unpack_map(d):
    import numpy as np
    n = d["shape"][-1]
    return torch.from_numpy(np.unpackbits(d["bits"].numpy(), axis=-1)[..., :n].astype(bool))


# ============================================================================== true error (batched)
def batch_true_error(st, keeps, const, sigma, heads, chunk=48):
    """``keeps [M, H, m0]`` (optional part) -> dict of ``head_rel [M, H, R]``, ``layer_rel [M, R]``, ``R [M, H, R]``."""
    P, U, o = st["P"], st["U"], st["o"]
    sig = sigma.to(F64).clamp_min(1e-30)
    heads_, rows, width, dim = U.shape
    hr, lr, rr = [], [], []
    for a in range(0, keeps.shape[0], chunk):
        drop = (~keeps[a:a + chunk]).to(F64)
        R = torch.einsum("hrt,mht->mhr", P, drop)
        UD = torch.einsum("hrtd,mht->mhrd", U, drop)
        e = (R[..., None] * o[None] - UD) / (1 - R).clamp_min(1e-30)[..., None]
        h2 = (torch.matmul(e, const.gram[None]) * e).sum(-1)
        hr.append(h2.clamp_min(0).sqrt() * math.sqrt(heads) / sig)
        full = e.permute(0, 2, 1, 3).reshape(e.shape[0], rows, heads * dim)
        lr.append((full @ const.wo.T).norm(dim=-1) / sig)
        rr.append(R)
    return dict(head_rel=torch.cat(hr), layer_rel=torch.cat(lr), R=torch.cat(rr))


# ============================================================================== physics
def physics(st, v, p, m0, groups, masked, keep_mid=None):
    """Per-event physical statistics (FP64 -> python floats / short lists)."""
    vv = v.to(F64)
    L = vv.shape[1]
    committed = vv[:, 1:64 * m0] if m0 > 0 else vv[:, 1:]
    norms = committed.norm(dim=-1)
    med = norms.median(-1).values.clamp_min(1e-30)
    out = dict(nu0_ratio=(vv[:, 0].norm(dim=-1) / med).tolist(),
               common_mode=(committed.mean(1).norm(dim=-1) / norms.square().mean(-1).sqrt().clamp_min(1e-30)).tolist(),
               pbos=st["pbos"].mean(-1).tolist(), pM=st["pM"].mean(-1).tolist(), R0=st["P"].sum(-1).mean(-1).tolist(),
               pbos_masked=float(st["pbos"][:, masked].mean()) if bool(masked.any()) else None,
               pbos_decoded=float(st["pbos"][:, ~masked].mean()) if bool((~masked).any()) else None)
    heads = p.shape[0]
    # coherence of the whole optional set (aggregation) and of a mid-threshold dropped set
    for tag, drop_tiles in (("all", torch.ones(heads, m0, dtype=torch.bool, device=p.device)),
                            ("mid", None if keep_mid is None else ~keep_mid)):
        if drop_tiles is None or m0 == 0:
            continue
        dk = torch.zeros(heads, L, dtype=torch.bool, device=p.device)
        dk[:, :64 * m0] = drop_tiles.repeat_interleave(64, 1)
        dk[:, 0] = False
        R = (p.to(F64) * dk[:, None, :]).sum(-1)
        UD = torch.einsum("hrl,hld->hrd", p.to(F64) * dk[:, None, :], vv.repeat_interleave(groups, 0))
        ohat = (st["o"] - UD) / (1 - R).clamp_min(1e-30)[..., None]
        kap = k.kappa_token(p, vv, ohat, dk, groups)
        w = R.clamp_min(0)
        out[f"kappa_{tag}"] = float((kap * w).sum() / w.sum().clamp_min(1e-30))
        out[f"kappa_{tag}_median"] = float(kap[w > 1e-6].median()) if bool((w > 1e-6).any()) else None
    return out


def phi_of(keep, groups):
    """GQA sibling union inflation ``|U_h K_h| / mean_h |K_h|`` per KV group (ignores empty groups)."""
    heads, width = keep.shape
    g = keep.reshape(heads // groups, groups, width)
    union = g.any(1).sum(-1).to(F64)
    mean = g.sum(-1).to(F64).mean(-1)
    ok = mean > 0
    return (union[ok] / mean[ok]).tolist()


def fp8_divergence(lm_fast, st, lse, m0):
    """Production FP8 ``fast_lse`` vs exact per-tile masses: relative mass error on tiles with ``P > 1e-3``
    (optional tiles >= 1) and on tile 0 after the exact BOS subtraction."""
    if lm_fast is None or m0 == 0:
        return None
    Pf = (lm_fast.to(F64).transpose(1, 2)[..., :m0] - lse[..., None]).exp()  # [H, R, m0] includes BOS in tile 0
    Pf0 = Pf[..., 0] - st["pbos"]
    P = st["P"]
    sel = P[..., 1:] > 1e-3
    rel = ((Pf[..., 1:] - P[..., 1:]).abs() / P[..., 1:].clamp_min(1e-30))[sel]
    sel0 = P[..., 0] > 1e-3
    rel0 = ((Pf0 - P[..., 0]).abs() / P[..., 0].clamp_min(1e-30))[sel0]
    q = lambda x, a: float(torch.quantile(x.float(), a)) if x.numel() else None  # noqa: E731
    return dict(opt_median=q(rel, .5), opt_p99=q(rel, .99), opt_n=int(rel.numel()), tile0_median=q(rel0, .5),
                tile0_p99=q(rel0, .99), tile0_n=int(rel0.numel()),
                dropped_mass_abs_err_max=float((Pf[..., 1:].sum(-1) + Pf0 - P.sum(-1)).abs().max()))


# ============================================================================== forensic recorder
class Forensics:
    """Collects Stage 0B events of one model / panel. ``event`` at captured calls; ``begin_request`` per item,
    ``begin_canvas`` per canvas; ``records`` per request (list of dicts of CPU tensors / floats)."""

    def __init__(self, model, panel, *, heads, kv, dim, budget_skip, primal=None, device="cuda"):
        self.model, self.panel = model, panel
        self.heads, self.kv, self.dim, self.groups = heads, kv, dim, heads // kv
        self.skip = budget_skip
        self.primal = primal
        self.device = device
        self.const = {}
        self.records = []
        self.held = {}
        self.item = self.task = None
        self.canvas = 0
        self.wo = {}

    def begin_request(self, item, task):
        self.item, self.task, self.records, self.held, self.canvas = item, task, [], {}, 0

    def begin_canvas(self, canvas):
        self.canvas, self.held = canvas, {}

    def layer_const(self, layer, wo):
        if layer not in self.const:
            self.const[layer] = LayerConst(wo, self.heads, self.dim)
        return self.const[layer]

    def budget(self, tiles):
        from experiments.gate1_bvsa_selectors import prefix_budget
        return prefix_budget(tiles, 1, self.skip)

    # ------------------------------------------------------------------ maps
    def maps(self, st, st_mb, const, sigma, v, q, kk, scale, m0, tiles, length):
        """All screen maps of a refresh event: dict name -> (keep [n, H, m0], proxy [n, U] or None, unit kind)."""
        heads, groups = self.heads, self.groups
        out, plans = {}, {}
        for name in RCE:
            cfg = cfg_of(name)
            s = st_mb if cfg["anchor"] == "mb" else st
            om = const.frob if cfg["omega"] == "frob" else const.spec
            order, need, _ = rce_plan(s, cfg, omega=om, sigma=sigma, groups=groups, heads=heads)
            keep_u, kk_, proxy = _keeps(order, need, LAM)
            out[name] = (_unwrap(cfg["kind"], keep_u, heads, groups), proxy, cfg["kind"])
            plans[name] = (order, need, cfg["kind"])
        vn = v.to(F64).norm(dim=-1)
        for name in CONTROLS:
            order, need = k.control_plan(name, st, groups=groups, val_norm=vn)
            keep_u, _, proxy = _keeps(order, need, CTRL_LAM)
            out[name] = (keep_u, proxy, name)
            plans[name] = (order, need, name)
        order, se, sp = oracle_plan(st, const, sigma, heads)
        keep_o, _, proxy_o = oracle_keeps(order, se, sp, LAM)
        out["oracle"] = (keep_o, proxy_o, "oracle")
        plans["oracle"] = (order, se.amax(1), "oracle")
        lm_fast = None
        if self.primal is not None:
            keep_p, lm_fast = self.primal(q, kk, scale, m0, length, self.budget(tiles))
        else:
            keep_p = primal_reference(st, m0, tiles, self.budget(tiles), heads, self.kv)
        out["primal"] = (keep_p[None, :, :m0], None, "primal")
        total = int(keep_p[:, :m0].sum())
        for name in MATCHED:
            order, need, kind = plans[name]
            mult = groups if kind == "rce_gqa" else 1
            keep_u, _ = matched(order, need, -(-total // mult))
            out[f"m_{name}"] = (_unwrap(kind, keep_u, heads, groups), None, kind)
        return out, lm_fast

    # ------------------------------------------------------------------ events
    def event(self, layer, call, q, kk, v, wo, sigma, masked, scale):
        """One captured layer call. ``call`` is the 1-based call index in the canvas."""
        if call > CALLS:
            return
        t = (call - 1) % 4
        heads, groups = self.heads, self.groups
        length = kk.shape[1]
        tiles = (length + 63) // 64
        m0 = tiles - 1
        if m0 <= 0:
            return
        const = self.layer_const(layer, wo)
        p, lse = k.probabilities(q, kk, scale)
        anchor = k.anchor_mean(v, 64 * m0)
        st = k.event_stats(p, v, m0, groups=groups, anchor=anchor)
        st["nuM"] = v[:, 64 * m0:].to(F64).norm(dim=-1).square().mean(-1).sqrt()[:, None]
        sig = sigma.to(F64)
        masked = masked.to(torch.bool)
        rec = dict(item=self.item, task=self.task, canvas=self.canvas, call=call, t=t, layer=layer, m0=m0,
                   tiles=tiles, length=length, masked_rows=int(masked.sum()), rows=int(masked.numel()))
        if t == 0:
            mb_idx = torch.cat([torch.zeros(1, dtype=torch.long, device=v.device),
                                torch.arange(64 * m0, length, device=v.device)])
            anchor_mb = v[:, mb_idx].to(F64).mean(1)
            st_mb = k.event_stats(p, v, m0, groups=groups, anchor=anchor_mb, keep_u=False)
            st_mb["U"] = st["U"]
            maps, lm_fast = self.maps(st, st_mb, const, sig, v, q, kk, scale, m0, tiles, length)
            self.held[layer] = {n: (kp, kind) for n, (kp, _, kind) in maps.items()}
            saved = {n: maps[n][0] for n in ("primal", *PROBE_VARIANTS)}
            if self.primal is not None and getattr(self.primal, "uncapped", None) is not None:
                saved["primal_uncapped"] = self.primal.uncapped[None, :, :m0]
            rec["maps"] = {n: pack_map(kp) for n, kp in saved.items()}         # real maps for Stage 1 (private)
            mid = maps["rce_head"][0][LAM.index(0.016)]
            rec["physics"] = physics(st, v, p, m0, groups, masked, keep_mid=mid)
            rec["physics"]["fp8"] = fp8_divergence(lm_fast, st, lse, m0)
            rec["phi"] = {n: [float(torch.tensor(phi_of(maps[n][0][i], groups) or [float("nan")]).nanmean())
                              for i in range(maps[n][0].shape[0])] for n in ("rce_head", "primal", "m_rce_head")}
            # masked vs decoded row attainment of the rce_head bound (mid threshold)
            cc = k.rce_costs(st, omega=const.spec, sigma=sig, groups=groups, heads_in_layer=heads)["c"]
            dropped = (~mid).to(F64)
            rowbound = torch.einsum("hrt,ht->hr", cc, dropped)
            arg = rowbound.argmax(-1)
            rec["argmax_row_masked_frac"] = float(masked[arg].to(F64).mean())
            rec["proxy"] = {n: pr.float().cpu() for n, (_, pr, _) in maps.items() if pr is not None}
            pure = (st["pbos"].amin(-1) >= 0.99) & (st["pM"].amax(-1) <= 0.01)
            rec["pure_sink_heads"] = pure.cpu()
            sunk = (st["pbos"].amin(-1) >= 0.85) & (st["P"].amax(1).amax(-1) >= 0.03)
            needle = torch.where(sunk, st["P"].amax(1).argmax(-1), torch.full_like(sunk, -1, dtype=torch.long))
            rec["sunk_needle_tile"] = needle.cpu()
            if bool(sunk.any()):
                hs = torch.nonzero(sunk)[:, 0]
                rec["needle_kept"] = {n: kp[:, hs, needle[hs]].cpu() for n, (kp, _, _) in maps.items()}
        held = self.held.get(layer)
        if held is None:
            return
        names = list(held)
        sizes = [held[n][0].shape[0] for n in names]
        stack = torch.cat([held[n][0] for n in names])
        te = batch_true_error(st, stack, const, sig, heads)
        rec["kept"], rec["head_true"], rec["layer_rms"], rec["layer_max"], rec["R_max"] = {}, {}, {}, {}, {}
        a = 0
        for n, sz in zip(names, sizes):
            sl = slice(a, a + sz)
            a += sz
            rec["kept"][n] = held[n][0].sum(-1).to(torch.int16).cpu()                       # [n, H]
            rec["head_true"][n] = te["head_rel"][sl].amax(-1).float().cpu()                 # [n, H]
            rec["layer_rms"][n] = te["layer_rel"][sl].square().mean(-1).sqrt().float().cpu()  # [n]
            rec["layer_max"][n] = te["layer_rel"][sl].amax(-1).float().cpu()
            rec["R_max"][n] = te["R"][sl].amax(-1).float().cpu()
        self.records.append(rec)

    # ------------------------------------------------------------------ teacher-forced probes
    def probe_configs(self):
        cfgs = [("allkept_ref", None), ("primal", None)]
        for name in PROBE_VARIANTS:
            cfgs += [(name, lam) for lam in LAM]
            cfgs.append((f"m_{name}", None))
        cfgs += [("rel_damp", 0.45)]
        return cfgs

    def probe_attention(self, cfg, layer, q, kk, v, wo, sigma, scale):
        """Sparse attention ``[H, R, D]`` (FP32 output, exact softmax over kept keys; BOS and mandatory always
        kept) of probe config ``cfg = (name, lam)`` selected live from this forward's own ``q / k / v``. Returns
        ``(o, kept_optional_tiles)``."""
        name, lam = cfg
        heads, groups = self.heads, self.groups
        length = kk.shape[1]
        tiles = (length + 63) // 64
        m0 = tiles - 1
        gq = groups
        s = torch.einsum("hrd,hld->hrl", q.float(), kk.float().repeat_interleave(gq, 0)) * scale
        if name == "allkept_ref" or m0 <= 0:
            keep = torch.ones(heads, max(m0, 0), dtype=torch.bool, device=q.device)
        else:
            const = self.layer_const(layer, wo)
            p = torch.softmax(s.to(F64), -1)
            need_u = name in ("oracle",)
            st = k.event_stats(p, v, m0, groups=groups, anchor=k.anchor_mean(v, 64 * m0), keep_u=need_u)
            if name == "primal" or name.startswith("m_"):
                if self.primal is not None:
                    keep_p, _ = self.primal(q, kk, scale, m0, length, self.budget(tiles))
                else:
                    st_u = st if "U" in st else k.event_stats(p, v, m0, groups=groups,
                                                               anchor=k.anchor_mean(v, 64 * m0))
                    keep_p = primal_reference(st_u, m0, tiles, self.budget(tiles), heads, self.kv)
                keep = keep_p[:, :m0]
                if name.startswith("m_"):
                    base = name[2:]
                    cfg_ = cfg_of(base)
                    order, need, _ = rce_plan(st, cfg_, omega=const.spec, sigma=sigma.to(F64), groups=groups,
                                              heads=heads)
                    mult = groups if cfg_["kind"] == "rce_gqa" else 1
                    keep_u, _ = matched(order, need, -(-int(keep.sum()) // mult))
                    keep = _unwrap(cfg_["kind"], keep_u, heads, groups)[0]
            elif name in CONTROLS:
                order, need = k.control_plan(name, st, groups=groups, val_norm=v.to(F64).norm(dim=-1))
                keep = _keeps(order, need, [lam])[0][0]
            else:
                cfg_ = cfg_of(name)
                order, need, _ = rce_plan(st, cfg_, omega=const.spec, sigma=sigma.to(F64), groups=groups,
                                          heads=heads)
                keep = _unwrap(cfg_["kind"], _keeps(order, need, [lam])[0], heads, groups)[0]
        keys = torch.ones(heads, length, dtype=torch.bool, device=q.device)
        if m0 > 0:
            keys[:, :64 * m0] = keep.repeat_interleave(64, 1)
        keys[:, 0] = True
        s = s.masked_fill(~keys[:, None, :], -math.inf)
        o = torch.einsum("hrl,hld->hrd", torch.softmax(s, -1), v.float().repeat_interleave(gq, 0))
        return o, int(keep.sum()) if m0 > 0 else 0


def accept_set(logits, masked, threshold):
    """Native first-stage transfer set: masked rows with top-1 confidence > ``threshold``; if empty, the single most
    confident masked row. Returns ``(rows bool [R], tokens [R])``."""
    prob = torch.softmax(logits.float(), -1)
    conf, tok = prob.max(-1)
    conf = torch.where(masked, conf, torch.full_like(conf, -1.))
    rows = (conf > threshold) & masked
    if not bool(rows.any()) and bool(masked.any()):
        rows = torch.zeros_like(rows)
        rows[conf.argmax()] = True
    return rows, tok


def probe_metrics(ref_logits, logits, masked, threshold):
    """Masked-row KL(ref || probe) (mean over masked rows) and native accept-set agreement."""
    if not bool(masked.any()):
        return dict(kl=None, agree=None)
    lr = torch.log_softmax(ref_logits.float()[masked], -1)
    lp = torch.log_softmax(logits.float()[masked], -1)
    kl = float((lr.exp() * (lr - lp)).sum(-1).mean())
    ra, rt = accept_set(ref_logits, masked, threshold)
    pa, pt = accept_set(logits, masked, threshold)
    agree = bool(torch.equal(ra, pa) and torch.equal(rt[ra], pt[pa]))
    return dict(kl=kl, agree=agree)


# ============================================================================== Stage 0 aggregation and decision (CPU)
CANDIDATES = ("rce_head", "rce_gqa", "rce_layer")
GROUPS = ("niah", "agg", "qa_vt", "he")
PHI_MAX = 2.5


def task_group(task):
    t = str(task).split("/")[0]
    if t.startswith("niah"):
        return "niah"
    if t in ("cwe", "fwe"):
        return "agg"
    if t in ("qa_1", "qa_2", "vt"):
        return "qa_vt"
    return "he"


def _spearman(x, y):
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    ry = np.argsort(np.argsort(y, kind="stable"), kind="stable").astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def load_capture(dirs):
    """{model: dict(events=[...], probes=[...], receipts=[...])} from capture directories."""
    out = {}
    for d in dirs:
        d = Path(d)
        rec = json.loads((d / "capture_receipt.json").read_text())
        if rec.get("screen_sha256") != SCREEN_SHA:
            raise ValueError(f"{d}: screen definition changed after capture")
        m = out.setdefault(rec["model"], dict(events=[], probes=[], receipts=[]))
        m["receipts"].append(rec)
        for f in sorted((d / "snapshots/private").glob("ev_*.pt")):
            blob = torch.load(f, weights_only=False)
            for e in blob["records"]:
                e["panel"] = rec["panel"]
            for pr in blob["probes"]:
                pr["panel"] = rec["panel"]
            m["events"] += blob["records"]
            m["probes"] += blob["probes"]
    return out


def mean_kept(events, name, idx=None, *, panels=("ruler32k_cal",)):
    vals = [float((e["kept"][name][idx] if idx is not None else e["kept"][name][0]).float().mean())
            for e in events if e["t"] == 0 and e["panel"] in panels]
    return sum(vals) / len(vals) if vals else None


def calibrate(models):
    """Pre-registered lambda*: per model and candidate, the smallest grid lambda whose mean kept optional tiles per
    head on the 32K calibration refresh events does not exceed Primal@95's; unified when equal across models."""
    lam = {}
    for model, m in models.items():
        prim = mean_kept(m["events"], "primal")
        lam[model] = {}
        for v in CANDIDATES + tuple(n for n in RCE if n not in CANDIDATES):
            ok = [i for i in range(len(LAM)) if (mean_kept(m["events"], v, i) or 0.) <= (prim or 0.)]
            lam[model][v] = dict(index=ok[0] if ok else len(LAM) - 1, lam=LAM[ok[0] if ok else -1],
                                 mean_kept=mean_kept(m["events"], v, ok[0] if ok else len(LAM) - 1),
                                 primal_mean_kept=prim)
    unified = {v: len({lam[m][v]["lam"] for m in lam}) == 1 for v in lam[next(iter(lam))]} if lam else {}
    return lam, unified


def g01(models, lam):
    res = {}
    for v in CANDIDATES:
        synth = {}
        for model in models:
            r, _ = k.deadhead_check(lam[model][v]["lam"], kinds=(v,))
            synth[model] = dict(kept=r[v]["kept"], needle_kept=r[v]["needle_kept"])
        real = {}
        for model, m in models.items():
            i = lam[model][v]["index"]
            pure = [float(e["kept"][v][i][e["pure_sink_heads"]].float().mean()) for e in m["events"]
                    if e["t"] == 0 and bool(e["pure_sink_heads"].any())]
            needle = [bool(x) for e in m["events"] if e["t"] == 0 and "needle_kept" in e
                      for x in e["needle_kept"][v][i].tolist()]
            real[model] = dict(pure_sink_events=len(pure), pure_sink_mean_kept=(sum(pure) / len(pure)) if pure else None,
                               sunk_needle_units=len(needle),
                               needle_retention=(sum(needle) / len(needle)) if needle else None)
        ok_s = all(s["kept"]["pure_sink"] <= 1 and s["needle_kept"] for s in synth.values())
        ok_r = all((r["pure_sink_mean_kept"] is None or r["pure_sink_mean_kept"] <= 1.0) and
                   (r["needle_retention"] is None or r["needle_retention"] >= 1.0) for r in real.values())
        res[v] = dict(synthetic=synth, real=real, passes=bool(ok_s and ok_r))
    ctrl = {}
    for c in ("postbos_renorm", "val_err", "rel_topp"):
        r, _ = k.deadhead_check(0.016, control_lam=0.3)
        ctrl[c] = dict(kept=r[c]["kept"], needle_kept=r[c]["needle_kept"],
                       fails_as_predicted=bool(r[c]["kept"]["pure_sink"] > 1 or not r[c]["needle_kept"]))
    return res, ctrl


def g02(models):
    import numpy as np
    res = {}
    for v in list(CANDIDATES) + [n for n in RCE if n not in CANDIDATES] + ["oracle"]:
        per = {}
        for model, m in models.items():
            px, tr, lamv = [], [], []
            for e in m["events"]:
                if e["t"] != 0 or v not in e.get("proxy", {}):
                    continue
                prox = e["proxy"][v]                                           # [n, U]
                kind = RCE.get(v, {}).get("kind", "rce_head") if v != "oracle" else "rce_head"
                if kind == "rce_layer":
                    true = e["layer_max"][v][:, None]
                elif kind == "rce_gqa":
                    ht = e["head_true"][v]
                    true = ht.reshape(ht.shape[0], prox.shape[1], -1).amax(-1)
                else:
                    true = e["head_true"][v]
                for i, lmb in enumerate(LAM):
                    px += prox[i].tolist()
                    tr += true[i].tolist()
                    lamv += [lmb] * prox.shape[1]
            px, tr, lamv = np.asarray(px), np.asarray(tr), np.asarray(lamv)
            if not len(px):
                continue
            pos = tr > 1e-12
            tight = float(np.median(px[pos] / tr[pos])) if pos.any() else None
            viol = float(np.mean((tr > lamv) & (px <= lamv / 2)))
            rho = _spearman(px, tr)
            per[model] = dict(pairs=int(len(px)), spearman=rho, median_tightness=tight, violation_rate=viol,
                              bound_exceeded_rate=float(np.mean(tr > px * (1 + 1e-9) + 1e-12)),
                              passes=bool(rho is not None and rho >= 0.80 and tight is not None and tight <= 3.0
                                          and viol <= 0.01))
        res[v] = dict(models=per, passes=bool(per) and all(p["passes"] for p in per.values()))
    return res


def g03(models):
    res = {}
    for v in ("rce_head", "rce_gqa", "rce_layer", "oracle", "postbos_renorm", "rel_damp", "val_err"):
        cells = {}
        for model, m in models.items():
            for grp in GROUPS:
                for phase, ts in (("t0", (0,)), ("held", (1, 2, 3))):
                    a = [float(e["layer_rms"][f"m_{v}"][0]) for e in m["events"]
                         if e["t"] in ts and task_group(e["task"]) == grp]
                    b = [float(e["layer_rms"]["primal"][0]) for e in m["events"]
                         if e["t"] in ts and task_group(e["task"]) == grp]
                    if not a:
                        continue
                    ra = math.sqrt(sum(x * x for x in a) / len(a))
                    rb = math.sqrt(sum(x * x for x in b) / len(b))
                    cells.setdefault(f"{model}:{grp}", {})[phase] = dict(events=len(a), rms=ra, primal_rms=rb,
                                                                         ratio=ra / rb if rb > 0 else None)
        verdict = {}
        for phase in ("t0", "held"):
            ratios = [c[phase]["ratio"] for c in cells.values() if phase in c and c[phase]["ratio"] is not None]
            missing = 8 - len(ratios)
            good = sum(r <= 0.85 for r in ratios)
            verdict[phase] = dict(cells=len(ratios), missing_cells=missing, cells_le_0p85=good,
                                  max_ratio=max(ratios) if ratios else None,
                                  passes=bool(good >= 6 and ratios and max(ratios) <= 1.10))
        res[v] = dict(cells=cells, verdict=verdict, passes=all(x["passes"] for x in verdict.values()))
    return res


def _probe_tasks(probes, key):
    by = {}
    for pr in probes:
        c = pr["configs"].get(key)
        if c is None or c["kl"] is None or pr["panel"] != "ruler32k_cal":
            continue
        by.setdefault(pr["task"], []).append(c)
    return by


def _cv(vals):
    import numpy as np
    vals = np.asarray(vals, float)
    return float(vals.std() / vals.mean()) if len(vals) > 1 and vals.mean() > 0 else None


def g04_g05(models, lam):
    res4, res5 = {}, {}
    for v in CANDIDATES:
        per4, per5 = {}, {}
        for model, m in models.items():
            key = f"{v}@{lam[model][v]['lam']}"
            tasks = _probe_tasks(m["probes"], key)
            ptasks = _probe_tasks(m["probes"], "primal@None")
            if not tasks or not ptasks:
                continue
            kl_t = {t: sum(c["kl"] for c in cs) / len(cs) for t, cs in tasks.items()}
            klp_t = {t: sum(c["kl"] for c in cs) / len(cs) for t, cs in ptasks.items()}
            frac = {}
            for pr in m["probes"]:
                c = pr["configs"].get(key)
                if c is None or pr["panel"] != "ruler32k_cal" or not pr["optional_total"]:
                    continue
                frac.setdefault(task_group(pr["task"]), []).append(c["kept_optional"] / pr["optional_total"])
            fa = sum(frac.get("agg", [0.])) / max(len(frac.get("agg", [])), 1)
            fn = sum(frac.get("niah", [0.])) / max(len(frac.get("niah", [])), 1)
            cv, cvp = _cv(list(kl_t.values())), _cv(list(klp_t.values()))
            adapt = fa / fn if fn > 0 else (float("inf") if fa > 0 else None)
            per4[model] = dict(lam=lam[model][v]["lam"], cv=cv, primal_cv=cvp, kept_fraction_agg=fa,
                               kept_fraction_niah=fn, adaptation=adapt, task_mean_kl=kl_t, primal_task_mean_kl=klp_t,
                               passes=bool(cv is not None and cvp is not None and cv <= 0.5 * cvp and adapt is not None
                                           and adapt >= 2.0))
            agree = [pr["configs"][f"m_{v}@None"]["agree"] for pr in m["probes"]
                     if pr["configs"].get(f"m_{v}@None", {}).get("agree") is not None]
            agree_p = [pr["configs"]["primal@None"]["agree"] for pr in m["probes"]
                       if pr["configs"].get("primal@None", {}).get("agree") is not None]
            ra = sum(agree) / len(agree) if agree else None
            rp = sum(agree_p) / len(agree_p) if agree_p else None
            per5[model] = dict(points=len(agree), agree_rate=ra, primal_agree_rate=rp,
                               passes=bool(ra is not None and rp is not None and ra >= rp))
        res4[v] = dict(models=per4, passes=bool(per4) and len(per4) == len(models) and all(
            p["passes"] for p in per4.values()))
        res5[v] = dict(models=per5, passes=bool(per5) and len(per5) == len(models) and all(
            p["passes"] for p in per5.values()))
    return res4, res5


def phi_summary(models, lam):
    import numpy as np
    out = {}
    for model, m in models.items():
        i = lam[model]["rce_head"]["index"]
        vals = [e["phi"]["rce_head"][i] for e in m["events"] if e["t"] == 0 and "phi" in e
                and not math.isnan(e["phi"]["rce_head"][i])]
        pv = [e["phi"]["primal"][0] for e in m["events"] if e["t"] == 0 and "phi" in e
              and not math.isnan(e["phi"]["primal"][0])]
        out[model] = dict(rce_head_at_lambda=float(np.mean(vals)) if vals else None,
                          rce_head_median=float(np.median(vals)) if vals else None,
                          primal=float(np.mean(pv)) if pv else None, events=len(vals))
    return out


def physics_summary(models):
    import numpy as np
    out = {}
    for model, m in models.items():
        by = {}
        for e in m["events"]:
            if e["t"] != 0 or "physics" not in e:
                continue
            key = f"{e['panel']}:{task_group(e['task'])}"
            ph = e["physics"]
            d = by.setdefault(key, dict(nu0_ratio=[], common_mode=[], pbos=[], pM=[], R0=[], kappa_all=[],
                                        kappa_mid=[], argmax_row_masked_frac=[], fp8_opt_median=[],
                                        fp8_tile0_median=[]))
            for f in ("nu0_ratio", "common_mode", "pbos", "pM", "R0"):
                d[f] += list(ph[f])
            for f in ("kappa_all", "kappa_mid"):
                if ph.get(f) is not None:
                    d[f].append(ph[f])
            d["argmax_row_masked_frac"].append(e["argmax_row_masked_frac"])
            if ph.get("fp8") and ph["fp8"].get("opt_median") is not None:
                d["fp8_opt_median"].append(ph["fp8"]["opt_median"])
            if ph.get("fp8") and ph["fp8"].get("tile0_median") is not None:
                d["fp8_tile0_median"].append(ph["fp8"]["tile0_median"])
        out[model] = {key: {f: (dict(median=float(np.median(x)), p10=float(np.percentile(x, 10)),
                                     p90=float(np.percentile(x, 90)), n=len(x)) if x else None)
                            for f, x in d.items()} for key, d in sorted(by.items())}
    return out


def decide(capture_dirs, out):
    models = load_capture(capture_dirs)
    lam, unified = calibrate(models)
    r1, ctrl = g01(models, lam)
    r2, r3 = g02(models), g03(models)
    r4, r5 = g04_g05(models, lam)
    phi = phi_summary(models, lam)
    gates = {v: dict(G0_1=r1[v]["passes"], G0_2=r2[v]["passes"], G0_3=r3[v]["passes"], G0_4=r4[v]["passes"],
                     G0_5=r5[v]["passes"]) for v in CANDIDATES}
    passing = [v for v in CANDIDATES if all(gates[v].values())]
    phi_ok = all(p["rce_head_at_lambda"] is not None and p["rce_head_at_lambda"] <= PHI_MAX for p in phi.values())
    if "rce_gqa" in passing and phi_ok:
        winner = "rce_gqa"
    else:
        rest = [v for v in passing if v in ("rce_head", "rce_layer")]
        score = {v: r3[v]["verdict"]["t0"]["max_ratio"] or float("inf") for v in rest}
        winner = min(rest, key=lambda v: score[v]) if rest else None
    screen = dict(gate="1.18", stage="stage0b_selector_screen", screen_sha256=SCREEN_SHA, screen=SCREEN,
                  lambda_calibration=lam, lambda_unified=unified, G0_1=r1, G0_1_controls=ctrl, G0_2=r2, G0_3=r3,
                  G0_4=r4, G0_5=r5, phi=phi,
                  counts={m: dict(events=len(v["events"]), probes=len(v["probes"])) for m, v in models.items()})
    decision = dict(gate="1.18", stage="stage0_decision", screen_sha256=SCREEN_SHA, gates=gates, passing=passing,
                    phi=phi, phi_max=PHI_MAX, phi_le_2p5=phi_ok, winner=winner,
                    winner_lambda={m: lam[m][winner]["lam"] for m in lam} if winner else None,
                    winner_lambda_unified=unified.get(winner) if winner else None,
                    fast_fail=winner is None,
                    consequence=("Stage 1 builds the production RCE selector + BalancedSparse; Stage 2 evaluates the "
                                 "frozen RCE-Winner" if winner else
                                 "FAST-FAIL: no new selector clears G0.1-G0.5; skip Stage 2 selector generation, run "
                                 "the Stage 1 symmetric consumer proof on Primal + Gate 1.17 maps, close out early"),
                    consumer=("GQA-union BLOCK_M=128" if phi_ok else "per-head") + " fixed-C persistent BalancedSparse",
                    sources=[str(Path(d)) for d in capture_dirs], utc=__import__("datetime").datetime.now(
                        __import__("datetime").timezone.utc).isoformat())
    return screen, decision, physics_summary(models), models


def main(argv=None):
    """``decide <out_dir> <capture_dir> ...``: selector_screen.json, stage0_decision.json, physics_audit.json."""
    import argparse
    from experiments import gate1_18_common as g18
    from experiments.gate1_18_capture import dg_static_audit
    ap = argparse.ArgumentParser(description=main.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decide")
    d.add_argument("out", type=Path)
    d.add_argument("captures", nargs="+", type=Path)
    d.add_argument("--hygiene", type=Path, default=None)
    args = ap.parse_args(argv)
    g18.assert_frozen()
    out = args.out.resolve()
    if not out.is_relative_to(g18.S0F):
        raise SystemExit(f"Stage 0 decision outputs must be under {g18.S0F}")
    screen, decision, phys, models = decide(args.captures, out)
    receipts = {f"{r['model']}:{r['panel']}": r for m in models.values() for r in m["receipts"]}
    physics = dict(gate="1.18", stage="stage0b_physics_audit", per_model_panel_group=phys, phi=screen["phi"],
                   architecture={k_: r.get("arch_audit") for k_, r in receipts.items()}, dg_static=dg_static_audit(),
                   captures={k_: dict(items=r.get("items"), counts=r.get("counts"), seconds=r.get("seconds"),
                                      input_sha256=r.get("input_sha256")) for k_, r in receipts.items()},
                   dg_capture="not run in Stage 0B (vLLM paged-V capture hook not built); DG architecture audited "
                              "statically from the pinned overlay source",
                   e2e_hygiene=str(args.hygiene) if args.hygiene else None, screen_sha256=SCREEN_SHA)
    decision["frozen"] = g18.assert_frozen()
    for name, val in (("selector_screen.json", screen), ("physics_audit.json", physics),
                      ("stage0_decision.json", decision)):
        g18.write_public(out / name, json.loads(json.dumps(val, default=float)), exist_ok=False)
    print(json.dumps(dict(gates=decision["gates"], winner=decision["winner"], phi=decision["phi"],
                          lam=decision["winner_lambda"]), indent=1, default=float))


if __name__ == "__main__":
    main()
