"""Gate 1.16 Stage 0C forensic sweep and pre-registered variant / operating-point decision (CPU, FP64).

``analyze <label=capture_dir> ... --out <dir>``
    Per snapshot event (one GLOBAL layer at one refresh): the production ranking (``fast_lse`` log masses, exact
    ``bos_subtract`` / DG bos phantom, the frozen unit-key sort), the FP64 score curves ``S(u, r)`` of every Dual
    family (``gate1_16_kernels.threshold_scores``) and, for every ``(variant, cap law, lambda)``, ``k_u =
    min(cap_u, #{r : S(u, r) > lambda})`` (prefix closure; ``searchsorted`` on the monotone envelope), scored against
    the exact BF16 attention probabilities along the same ranking. The frozen Primal ``R1-Geo(B)``
    (``r1_geo_row`` + global top-``U B``, cap ``2B``) is evaluated on the same events at the panel budgets.
    Metrics (pooled over events): physical optional skip ``skip_opt``, overall GLOBAL skip ``skip_all`` (mandatory
    canvas tiles counted as kept), ``cap_hit_rate``, ``Rmax`` (max over events of max_u R_u), ``Rmean`` (mean),
    ``Dmax`` (max R/(1-R)), ``E2`` (mean per event of sum_u R_u^2), ``zero_active`` (share of units with exact
    R_{u,0} > 0.10 given 0 tiles), ``max_rel_erasure``, ``needle_recall`` (units whose exact top-1 optional tile has
    mass >= 0.10: share whose top-1 tile is kept), ``waste_below_005``; per-layer (early / mid / late quartiles,
    min / max layer) and per-call (call 1 / 5 / 9+) skip profiles. Writes ``threshold_sweep.csv`` (official grid),
    ``curves.json`` (fine grid, aggregates only) and ``primal_reference.json``.
``decide --out <dir>``
    Applies ``DECISION_RULE`` (pre-registered here, before any Stage 0C result) and writes ``stage0_decision.json``.
"""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

VARIANTS = ("geo_thr", "georen_thr", "geo_l4_thr", "geo_rms_thr", "naive_topp", "rel_topp")
CANDIDATES = ("georen_thr", "geo_l4_thr", "geo_rms_thr")
CAPS = ("c64", "c128", "sq4", "f15")
GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.65, 0.80)
GRID_GEOREN = (0.15, 0.25, 0.35, 0.50, 0.70, 1.00, 1.50)
FINE = tuple(round(0.02 + 0.01 * i, 2) for i in range(199))                 # 0.02 .. 2.00
PRIMAL_BUDGETS = {"llada_ruler32k": (("skip", 0.90), ("skip", 0.95), ("skip", 0.97)),
                  "sdar_ruler32k": (("skip", 0.90), ("skip", 0.95), ("skip", 0.97)),
                  "llada_ruler4k": (("skip", 0.95892), ("skip", 0.9805)),
                  "sdar_ruler4k": (("skip", 0.95892), ("skip", 0.9805)),
                  "llada_humaneval": (("skip", 0.35), ("skip", 0.50)),
                  "sdar_humaneval": (("skip", 0.35), ("skip", 0.50)),
                  "dg_graphwalks45k": (("tiles", 64), ("tiles", 128), ("tiles", 256)),
                  "dg_humaneval": (("skip", 0.50),)}
BANDS = {"llada_ruler32k": (0.92, 0.95), "sdar_ruler32k": (0.92, 0.95), "llada_ruler4k": (0.75, 0.88),
         "sdar_ruler4k": (0.75, 0.88), "llada_humaneval": (0.30, 0.55), "sdar_humaneval": (0.30, 0.55),
         "dg_humaneval": (0.30, 0.55), "dg_graphwalks45k": (0.75, 0.90)}
MATCHED = (("llada_ruler32k", "skip", 0.95), ("llada_ruler4k", "skip", 0.95892), ("llada_ruler4k", "skip", 0.9805),
           ("sdar_ruler32k", "skip", 0.95), ("dg_graphwalks45k", "tiles", 64))
PARETO = (("tight", "llada_ruler32k", 0.90), ("stress", "llada_ruler32k", 0.97))
CAP_128K_M0 = 2047                                  # 128K tokens / 64 - 1 mandatory tile
DECISION_RULE = dict(
    description=(
        "Pre-registered before any Stage 0C result (Gate 1.16 handoff Stage 0C step 4). All skips are pooled "
        "skip_all (GLOBAL scope, mandatory canvas tiles kept) on the production fast_lse ranking, scored on the "
        "exact BF16 probabilities. (0) Cap-law eligibility: worst-case per-unit cap at 128K (m0 = 2047) gives "
        "BC = next_pow2(cap) <= 256 (f15 -> 308 -> 512 fails). (1) Universal lambda of (variant, cap): on the fine "
        "grid 0.02..2.00, the per-cell violation is the distance of skip_all to the target band (32K 0.92-0.95, "
        "4K 0.75-0.88, HumanEval 0.30-0.55, DG GW-45K 0.75-0.90); lambda_u = the smallest lambda whose max "
        "violation over all captured cells is 0, else the lambda minimizing the max violation (ties -> smaller). "
        "(2) Cap selection (on geo_thr): among eligible caps with cap_hit_rate <= 0.25 on both 32K cells at their "
        "lambda_u, rank by (max violation, -min 32K needle recall, mean Rmax over cells); the first is the primary "
        "cap, the second the alternate. (3) Variant promotion: always geo_thr and the naive_topp control; a "
        "candidate in {georen_thr, geo_l4_thr, geo_rms_thr} (primary cap) is promoted only if needle_recall >= "
        "0.98 on LLaDA 32K and SDAR 32K at lambda matched to the Primal 32K-95 skip, AND (a) its universal max "
        "violation is strictly smaller than geo_thr's by > 0.005, OR (b) at matched skip (MATCHED cells) its mean "
        "Rmax and Dmax are both <= geo_thr's and one is lower by > 1 % relative, or its mean zero_active is lower "
        "by > 1 % relative with Rmax / Dmax not worse by > 1 %; at most 2 promoted, ranked by (max violation, mean "
        "matched Dmax). (4) Pre-registered Stage 2 points per promoted variant (primary cap): lambda_u; matched "
        "lambda_m per MATCHED cell (fine-grid lambda whose pooled skip_all is nearest the Primal's on the same "
        "events); Pareto lambda_tight / lambda_stress = lambda nearest LLaDA 32K skip 0.90 / 0.97; if DG GW-45K "
        "has a non-zero violation at lambda_u, a disclosed per-block-size lambda_dg = lambda nearest DG GW-45K "
        "skip 0.85 (never silently replacing lambda_u)."),
    margin=0.01, violation_margin=0.005, cap_saturation_max=0.25, bc_max=256, needle_min=0.98)


def _p2(x):
    return 1 << max(int(x) - 1, 0).bit_length()


def lam_grid(variant):
    return GRID_GEOREN if variant == "georen_thr" else GRID


# ----------------------------------------------------------------------------- per-event state
def event_state(rec):
    """Shared FP64 per-event state: production ranking ids, exact residual curve, needles, scores per variant."""
    import torch
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_12_kernels as k12
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_16_kernels as k16
    m0, tiles = rec["m0"], rec["tiles"]
    dg = rec["model"] == "dg"
    lmf = rec["lm_fast"].double().contiguous()
    lme = rec["lm_exact"].double()
    bos = rec["bos_logit"].double()
    if dg:
        cols = range(m0, tiles + 1)
        ext = torch.cat([lme, torch.full_like(lme[:, :1], -math.inf)], 1).float()
        k11.bos_phantom_inplace(ext, tiles, bos.float())
        P, mand, live, _ = k12.unit_probabilities(ext.double(), cols)
        inter = k13.principled_intermediates(lmf, cols, m0)
    else:
        cols = range(m0, tiles)
        P, mand, live, _ = k12.unit_probabilities(lme, cols, bos_logit=bos)
        inter = k13.principled_intermediates(lmf, cols, m0, bos_logit=bos)
    ids = inter["ids"]                                                       # [U, m0] production ranking
    units, rows = ids.shape[0], P.shape[2]
    lv = live[:, 0]                                                          # [U, R]
    pe = P.gather(1, ids[..., None].expand(-1, -1, rows))                    # exact p along the ranking
    cum = torch.cat([torch.zeros_like(pe[:, :1]), pe.cumsum(1)], 1)          # [U, m0 + 1, R]
    resid = (1 - mand[:, None, :] - cum).clamp_min(0).masked_fill(~lv[:, None, :], 0.)
    Ru = resid.amax(-1).clamp(max=1 - 1e-9)                                  # [U, m0 + 1]: R_u after k tiles
    r0 = Ru[:, 0]
    key = P[:, :m0].amax(-1)                                                 # [U, m0] exact unit key
    top1v, top1 = key.max(1)
    needle = top1v >= 0.10
    pos = torch.full((units,), m0 + 1, dtype=torch.long)
    match = ids == top1[:, None]
    has = match.any(1)
    pos[has] = match.float().argmax(1)[has]
    waste_cum = torch.cat([torch.zeros(units, 1, dtype=torch.long), (Ru[:, :m0] < 0.05).long().cumsum(1)], 1)
    scores = {v: torch.cummin(k16.threshold_scores(inter, v), dim=1).values for v in VARIANTS}
    geo_primal = k13.form_scores(inter, "r1_geo_row")                        # [U, m0] FP32 Primal priorities
    return dict(ids=ids, Ru=Ru, r0=r0, needle=needle, pos=pos, waste_cum=waste_cum, scores=scores, units=units,
                m0=m0, tiles=tiles, mand_tiles=tiles - m0, geo_primal=geo_primal, inter=inter, dg=dg,
                fast_exact_total_gap=float((lmf[:, :tiles].logsumexp(1) - lme.logsumexp(1)).abs()
                                           .nan_to_num(0., posinf=0., neginf=0.).max()))


def metrics_for_k(st, k, cap):
    """Metric partial sums for per-unit tile counts ``k`` (``[U]`` or ``[U, L]``) at per-unit cap ``cap``."""
    import torch
    Ru = st["Ru"]
    kk = k if k.dim() == 2 else k[:, None]
    R = Ru.gather(1, kk)                                                     # [U, L]
    D = R / (1 - R)
    active = (st["r0"] > 0.10)[:, None]
    hits = (st["pos"][:, None] < kk) & st["needle"][:, None]
    rel = torch.where(active, R / st["r0"].clamp_min(1e-12)[:, None], torch.zeros_like(R))
    waste = st["waste_cum"].gather(1, kk)
    m0, units = st["m0"], st["units"]
    out = dict(kept_opt=kk.sum(0).double(), opt=float(units * m0), all=float(units * st["tiles"]),
               kept_all=(kk.sum(0) + units * st["mand_tiles"]).double(),
               Rmax=R.amax(0), Rmean=R.mean(0), Dmax=D.amax(0), E2=(R ** 2).sum(0),
               cap_hits=((kk >= cap) & (cap > 0)).sum(0).double() if cap else torch.zeros(kk.shape[1]).double(),
               units=float(units), zero_active=((kk == 0) & active).sum(0).double(),
               active=float(active.sum()), max_rel=rel.amax(0), needles=float(st["needle"].sum()),
               needle_hits=hits.sum(0).double(), waste=waste.sum(0).double())
    return out


def dual_k(st, variant, cap, lams):
    import torch
    s = st["scores"][variant]                                                # [U, m0] non-increasing
    if st["m0"] == 0 or cap == 0:
        return torch.zeros((st["units"], len(lams)), dtype=torch.long)
    a = (-s).contiguous()                                                    # ascending
    vals = (-torch.tensor(lams, dtype=torch.float64))[None, :].expand(st["units"], -1).contiguous()
    k = torch.searchsorted(a, vals, side="left")                             # #{r : s_r > lam}
    return k.clamp(max=cap)


def primal_budget(st, kind, value):
    """Per-unit optional budget B as the runners compute it: LLaDA / SDAR ``prefix_budget(tiles, 1, skip)``
    (Gates 1.8-1.14 rule), DG ``prefix_budget(tiles, len(mandatory), skip)`` or the fixed tile budget."""
    from experiments.gate1_bvsa_selectors import prefix_budget
    tiles, m0 = st["tiles"], st["m0"]
    if kind == "tiles":
        return min(int(value), tiles - st["mand_tiles"])
    return prefix_budget(tiles, st["mand_tiles"] if st["dg"] else 1, value)


def primal_k(st, kind, value):
    """Frozen Primal ``geo:2`` (``plan``: quota = min(m0, B), cap = min(m0, max(3, ceil(2 B)))): the production
    reference ``principled_scores_reference(r1_geo_row)`` + ``commit_reference`` on the fast-lse ranking."""
    from experiments import gate1_12_kernels as k12
    m0, tiles, units = st["m0"], st["tiles"], st["units"]
    B = primal_budget(st, kind, value)
    quota = min(m0, B)
    cap = min(m0, max(3, math.ceil(2 * B - 1e-9)))
    ids = st["ids"][:, :cap]
    val = st["geo_primal"][:, :cap].float()
    keep = k12.commit_reference(ids, val, units, tiles, range(m0, tiles), units * quota)
    return keep[:, :m0].sum(1).long(), cap, B


class Acc:
    """Pooled accumulators keyed by (cell, scope, variant, cap) with a lambda axis."""

    SUMS = ("kept_opt", "opt", "all", "kept_all", "Rmean", "E2", "cap_hits", "units", "zero_active", "active",
            "needles", "needle_hits", "waste")
    MAXS = ("Rmax", "Dmax", "max_rel")

    def __init__(self):
        self.d = {}

    def add(self, key, m):
        import torch
        slot = self.d.get(key)
        n = None
        for v in m.values():
            if torch.is_tensor(v) and v.dim() == 1:
                n = v.shape[0]
                break
        if slot is None:
            slot = self.d[key] = dict(events=0, **{s: torch.zeros(n, dtype=torch.float64) for s in self.SUMS},
                                      **{s: torch.full((n,), -math.inf, dtype=torch.float64) for s in self.MAXS})
        slot["events"] += 1
        for s in self.SUMS:
            slot[s] += torch.as_tensor(m[s], dtype=torch.float64)
        for s in self.MAXS:
            slot[s] = torch.maximum(slot[s], torch.as_tensor(m[s], dtype=torch.float64))

    @staticmethod
    def finish(slot, i):
        e = max(slot["events"], 1)
        g = lambda s: float(slot[s][i])                                      # noqa: E731
        return dict(events=slot["events"], skip_opt=1 - g("kept_opt") / g("opt") if g("opt") else 0.,
                    skip_all=1 - g("kept_all") / g("all") if g("all") else 0.,
                    cap_hit_rate=g("cap_hits") / max(g("units"), 1), Rmax=g("Rmax"), Rmean=g("Rmean") / e,
                    Dmax=g("Dmax"), E2=g("E2") / e, zero_active=g("zero_active") / g("active") if g("active") else 0.,
                    max_rel_erasure=g("max_rel"),
                    needle_recall=g("needle_hits") / g("needles") if g("needles") else None,
                    waste_below_005=g("waste") / g("kept_opt") if g("kept_opt") else 0.)


def call_bucket(call):
    return "c1" if call <= 1 else "c5" if call <= 5 else "c9+"


def analyze(args):
    import torch
    from experiments import gate1_16_common as g
    from experiments import gate1_16_kernels as k16
    torch.set_grad_enabled(False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    acc = Acc()
    pacc = Acc()
    layers_seen = defaultdict(set)
    sanity = defaultdict(float)
    counts = defaultdict(int)
    lams = FINE
    for spec in args.snap:
        label, path = spec.split("=", 1)
        files = sorted((Path(path) / "snapshots" / "private").glob("snap_*.pt"))
        for f in files:
            for rec in torch.load(f):
                st = event_state(rec)
                cell = label
                counts[cell] += 1
                sanity[cell] = max(sanity[cell], st["fast_exact_total_gap"])
                layers_seen[cell].add(rec["layer"])
                scopes = ("all", f"layer:{rec['layer']}", f"call:{call_bucket(rec['call'])}")
                for v in VARIANTS:
                    for c in CAPS:
                        cap = k16.cap_of(c, st["m0"])
                        m = metrics_for_k(st, dual_k(st, v, cap, lams), cap)
                        for sc in scopes:
                            acc.add((cell, sc, v, c), m)
                for kind, value in PRIMAL_BUDGETS.get(cell, ()):
                    k, cap, B = primal_k(st, kind, value)
                    m = metrics_for_k(st, k, cap)
                    for sc in scopes:
                        pacc.add((cell, sc, f"{kind}:{value}"), m)
    # official grid CSV + fine curves
    rows, curves = [], {}
    for (cell, sc, v, c), slot in acc.d.items():
        fine = [Acc.finish(slot, i) for i in range(len(lams))]
        curves.setdefault(cell, {}).setdefault(sc, {}).setdefault(v, {})[c] = dict(lams=list(lams), points=fine)
        if sc != "all":
            continue
        for lam in lam_grid(v):
            i = lams.index(round(lam, 2))
            prof = profile(curves_scope_getter(acc, cell, v, c, i, layers_seen[cell]))
            rows.append(dict(variant=v, cap_law=c, lam=lam, model=cell.split("_")[0], task=cell.split("_", 1)[1],
                             **fine[i], **prof))
    primal = {f"{cell}|{sc}|{b}": Acc.finish(slot, 0) for (cell, sc, b), slot in pacc.d.items()}
    fields = list(rows[0].keys()) if rows else []
    with (out / "threshold_sweep.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["model"], r["task"], r["variant"], r["cap_law"], r["lam"])):
            w.writerow(r)
    g.write_public(out / "curves.json", dict(lams=list(lams), cells={c: {"all": curves[c]["all"]} for c in curves},
                                             call_profiles={c: {sc: v for sc, v in curves[c].items()
                                                                if sc.startswith("call:")} for c in curves}),
                   exist_ok=True)
    g.write_public(out / "primal_reference.json", primal, exist_ok=True)
    g.write_public(out / "analysis_receipt.json", dict(events=dict(counts), layers={k: sorted(v) for k, v in
                                                                                  layers_seen.items()},
                                                       fast_vs_exact_row_lse_max_gap=dict(sanity),
                                                       variants=list(VARIANTS), caps=list(CAPS), grid=list(GRID),
                                                       grid_georen=list(GRID_GEOREN), fine=[lams[0], lams[-1], 0.01],
                                                       snapshots=list(args.snap)), exist_ok=True)
    print(json.dumps(dict(events=dict(counts), rows=len(rows)), indent=1))
    return acc, pacc


def curves_scope_getter(acc, cell, v, c, i, layers):
    per_layer = {}
    for layer in sorted(layers):
        slot = acc.d.get((cell, f"layer:{layer}", v, c))
        if slot is not None:
            per_layer[layer] = Acc.finish(slot, i)["skip_all"]
    per_call = {}
    for b in ("c1", "c5", "c9+"):
        slot = acc.d.get((cell, f"call:{b}", v, c))
        if slot is not None:
            per_call[b] = Acc.finish(slot, i)["skip_all"]
    return per_layer, per_call


def profile(pair):
    per_layer, per_call = pair
    out = {}
    if per_layer:
        ls = sorted(per_layer)
        q = max(1, len(ls) // 4)
        vals = [per_layer[x] for x in ls]
        out.update(layer_skip_early=sum(vals[:q]) / q, layer_skip_mid=sum(vals[q:len(vals) - q]) /
                   max(len(vals) - 2 * q, 1), layer_skip_late=sum(vals[-q:]) / q, layer_skip_min=min(vals),
                   layer_skip_max=max(vals), layer_skip_min_layer=ls[vals.index(min(vals))],
                   layer_skip_max_layer=ls[vals.index(max(vals))])
    for b in ("c1", "c5", "c9+"):
        out[f"call_skip_{b}"] = per_call.get(b)
    return out


# ----------------------------------------------------------------------------- decision
def _violation(skip, band, one_sided=False):
    lo, hi = band
    if one_sided:
        return max(0., skip - hi)
    return max(0., lo - skip, skip - hi)


AMENDMENT = dict(
    status="post-hoc amendment, written after the Stage 0C forensic aggregates and before any Stage 2 generation",
    reason=("The pre-registered minimax rule penalised under-skip on the short-context HumanEval cells exactly like "
            "over-skip on the long-context cells. SDAR HumanEval stays below 0.30 skip unless lambda >= 0.91 (geo_thr), "
            "so the minimax lambda_u (geo_thr 0.76) over-skips LLaDA RULER 32K to 0.989 (forensic needle recall 0.80 vs "
            "Primal 0.995), contradicting the handoff's long-context lossless intent. Under-skip on HumanEval is the "
            "accuracy-safe direction and its optional-tile count is small."),
    change=("HumanEval cells (llada / sdar / dg) count only over-skip (skip > 0.55) as a violation; every other part "
            "of DECISION_RULE (bands, fine grid, smallest zero-violation lambda else minimax, cap eligibility / "
            "saturation / ranking, promotion margins, matched / Pareto / per-block-size points) is unchanged. The "
            "mechanical pre-registered result stays in stage0_decision.json and its lambda_u is run once on LLaDA "
            "RULER 32K in Wave 2A as a disclosed check."))


def decide(args):
    from experiments import gate1_16_common as g
    from experiments import gate1_16_kernels as k16
    out = Path(args.out)
    amended = bool(getattr(args, "amended", False))

    def viol(cell, skip):
        return _violation(skip, BANDS[cell], one_sided=amended and cell.endswith("humaneval"))
    cv = g.read(out / "curves.json")
    primal = g.read(out / "primal_reference.json")
    lams = cv["lams"]
    cells = cv["cells"]
    present = [c for c in BANDS if c in cells]

    def pts(cell, v, c):
        return cells[cell]["all"][v][c]["points"]

    def universal(v, c):
        best = None
        for i, lam in enumerate(lams):
            worst = max(viol(cell, pts(cell, v, c)[i]["skip_all"]) for cell in present)
            if best is None or worst < best[1] - 1e-12:
                best = (i, worst)
            if worst == 0.:
                best = (i, 0.)
                break
        i, worst = best
        return dict(lam=lams[i], index=i, max_violation=worst,
                    per_cell={cell: dict(skip_all=pts(cell, v, c)[i]["skip_all"], band=BANDS[cell],
                                         violation=viol(cell, pts(cell, v, c)[i]["skip_all"]),
                                         needle_recall=pts(cell, v, c)[i]["needle_recall"],
                                         cap_hit_rate=pts(cell, v, c)[i]["cap_hit_rate"], Rmax=pts(cell, v, c)[i]["Rmax"],
                                         Rmean=pts(cell, v, c)[i]["Rmean"])
                              for cell in present})

    def nearest(cell, v, c, target):
        p = pts(cell, v, c)
        i = min(range(len(lams)), key=lambda j: (abs(p[j]["skip_all"] - target), lams[j]))
        return i

    def matched(v, c):
        res = {}
        for cell, kind, value in MATCHED:
            if cell not in cells:
                continue
            ref = primal.get(f"{cell}|all|{kind}:{value}")
            if ref is None:
                continue
            i = nearest(cell, v, c, ref["skip_all"])
            res[f"{cell}|{kind}:{value}"] = dict(lam=lams[i], primal=ref, dual=pts(cell, v, c)[i])
        return res

    eligible = [c for c in CAPS if _p2(k16.cap_of(c, CAP_128K_M0)) <= DECISION_RULE["bc_max"]]
    cap_rank = []
    for c in eligible:
        u = universal("geo_thr", c)
        sat = max((u["per_cell"][x]["cap_hit_rate"] for x in ("llada_ruler32k", "sdar_ruler32k") if x in present),
                  default=0.)
        needles = [u["per_cell"][x]["needle_recall"] for x in ("llada_ruler32k", "sdar_ruler32k")
                   if x in present and u["per_cell"][x]["needle_recall"] is not None]
        rmax = sum(u["per_cell"][x]["Rmax"] for x in present) / max(len(present), 1)
        cap_rank.append(dict(cap=c, saturation_32k=sat, eligible_saturation=sat <= DECISION_RULE["cap_saturation_max"],
                             max_violation=u["max_violation"], min_needle_32k=min(needles) if needles else None,
                             mean_Rmax=rmax, lam_u=u["lam"]))
    ok = [r for r in cap_rank if r["eligible_saturation"]] or cap_rank
    ok.sort(key=lambda r: (r["max_violation"], -(r["min_needle_32k"] or 0.), r["mean_Rmax"]))
    primary = ok[0]["cap"]
    alternate = ok[1]["cap"] if len(ok) > 1 else None
    geo_u = universal("geo_thr", primary)
    geo_m = matched("geo_thr", primary)

    def mean_of(mres, key):
        vals = [x["dual"][key] for x in mres.values()]
        return sum(vals) / len(vals) if vals else None

    promotions = []
    for v in CANDIDATES:
        u = universal(v, primary)
        m = matched(v, primary)
        needle_ok = all((m.get(f"{x}|skip:0.95", {}).get("dual", {}).get("needle_recall") or 0.) >=
                        DECISION_RULE["needle_min"] for x in ("llada_ruler32k", "sdar_ruler32k")
                        if f"{x}|skip:0.95" in m)
        a = u["max_violation"] < geo_u["max_violation"] - DECISION_RULE["violation_margin"]
        mr = DECISION_RULE["margin"]
        R1, R0 = mean_of(m, "Rmax"), mean_of(geo_m, "Rmax")
        D1, D0 = mean_of(m, "Dmax"), mean_of(geo_m, "Dmax")
        Z1, Z0 = mean_of(m, "zero_active"), mean_of(geo_m, "zero_active")
        b = False
        if None not in (R1, R0, D1, D0):
            b = (R1 <= R0 and D1 <= D0 and (R1 < R0 * (1 - mr) or D1 < D0 * (1 - mr))) or \
                (Z1 is not None and Z0 is not None and Z1 < Z0 * (1 - mr) and R1 <= R0 * (1 + mr) and
                 D1 <= D0 * (1 + mr))
        promotions.append(dict(variant=v, needle_ok=needle_ok, alignment_better=a, matched_metrics_better=b,
                               promoted_candidate=needle_ok and (a or b), max_violation=u["max_violation"],
                               lam_u=u["lam"], mean_matched_Dmax=D1, mean_matched_Rmax=R1, mean_matched_zero_active=Z1))
    chosen = sorted([p for p in promotions if p["promoted_candidate"]],
                    key=lambda p: (p["max_violation"], p["mean_matched_Dmax"] or 0.))[:2]
    promoted = ["geo_thr"] + [p["variant"] for p in chosen] + ["naive_topp"]
    points = {}
    for v in promoted:
        u = universal(v, primary)
        m = matched(v, primary)
        par = {name: lams[nearest(cell, v, primary, t)] for name, cell, t in PARETO if cell in cells}
        dg = None
        if "dg_graphwalks45k" in present and u["per_cell"]["dg_graphwalks45k"]["violation"] > 0:
            dg = lams[nearest("dg_graphwalks45k", v, primary, 0.85)]
        points[v] = dict(cap=primary, lam_u=u["lam"], universal=u, matched={k: dict(lam=x["lam"],
                         dual_skip_all=x["dual"]["skip_all"], primal_skip_all=x["primal"]["skip_all"],
                         dual_Rmax=x["dual"]["Rmax"], primal_Rmax=x["primal"]["Rmax"],
                         dual_needle=x["dual"]["needle_recall"], primal_needle=x["primal"]["needle_recall"])
                         for k, x in m.items()}, pareto=par, lam_dg_per_block_size=dg,
                         arm=f"dual:{short(v)}:{u['lam']:.2f}:{primary}")
    decision = dict(gate="1.16", stage="0C", rule=DECISION_RULE, amendment=AMENDMENT if amended else None,
                    cells_present=present, cap_ranking=cap_rank,
                    eligible_caps=eligible, primary_cap=primary, alternate_cap=alternate, promotion=promotions,
                    promoted=promoted, points=points,
                    wave2a_arms=[points[v]["arm"] for v in promoted],
                    analysis_receipt=g.read(out / "analysis_receipt.json"))
    if amended:
        decision["mechanical_reference"] = dict(file="stage0_decision.json",
                                                sha256=g.sha(out / "stage0_decision.json"))
    g.write_public(out / ("stage0_decision_amendment.json" if amended else "stage0_decision.json"), decision,
                   exist_ok=not amended)
    print(json.dumps(dict(primary_cap=primary, alternate=alternate, promoted=promoted,
                          arms=decision["wave2a_arms"]), indent=1))
    return decision


def short(v):
    return {val: key for key, val in __import__("experiments.gate1_16_kernels", fromlist=["SHORT"]).SHORT.items()}[v]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("analyze")
    s.add_argument("snap", nargs="+", help="label=capture_dir (label e.g. llada_ruler32k)")
    s.add_argument("--out", required=True)
    s = sub.add_parser("decide")
    s.add_argument("--out", required=True)
    s.add_argument("--amended", action="store_true", help="the disclosed one-sided HumanEval amendment")
    args = ap.parse_args()
    {"analyze": analyze, "decide": decide}[args.cmd](args)


if __name__ == "__main__":
    main()
