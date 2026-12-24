"""Gate 2G (D-087) Stage 1 offline analysis -> ``final_report/attempt001`` CSVs (public, sanitized: numbers, cell names
and item keys only).

Inputs (read-only): the Gate 2G D1 timing CSVs, the Gate 2G Canvas-1 Call-1 captures (private, mode 0700, never copied
out), and the Gate 2E / 2F / 2D per-item records (``gate2f_analysis.load_all``; SDAR / LLaDA trajectories are
deterministic, so a fixed-tier per-item score is an exact replay of that tier on that item).

* D1 (``d1``): three-vertex worst-case ratio of every static plan, fullest plan within ``1 + delta``, falsifier a-d.
* D2 (``d2``): within-cell top-f upgrades @95 -> @85 ranked by union demand vs a within-row-permuted null and random.
* D3 / Excess-Signal Top-p (``d3``): (i) partial Spearman of the predicted vs actual output-error reduction given the
  omitted mass; (ii) one tolerance across HumanEval -> 128K.
* ``lam_at`` audit (``lamcap``): cap-term incidence, corrected == realized, H-MMX splits / Lambda* ranking.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

from experiments import gate2g_common as c  # noqa: E402
from experiments import gate2g_math as gm  # noqa: E402

D1_DIR = c.STUDY / "d1_timing/attempt001"
CAP_RUN = "capture_attempt001"
TIER_MENU = ("dense", "primal@85", "primal@90", "primal@95", "primal@97")
EXT_MENU = TIER_MENU + ("primal_b16", "primal_b32", "primal_b64")
PLAN_ARM = {"dense": None, "primal@85": "fix@85", "primal@90": "fix@90", "primal@95": "fix@95", "primal@97": "fix@97"}
DENSE_ARM = {"sdar": "native_dense", "llada": "native_dense", "dg": "dense_piecewise"}
LSTAR1 = {"sdar": 0, "llada": 7074, "dg": 0}          # Gate 3 frozen crossover (batch 1); DG: no table -> fix@95
DELTAS = [round(0.0025 * i, 4) for i in range(201)]
ACC_CELLS = {"sdar": ("ruler8k", "ruler16k", "ruler32k", "lbv1"),
             "llada": ("ruler8k", "ruler16k", "ruler32k", "lbv1", "lbv2"),
             "dg": ("lbv1", "lbv2g2d", "gw45kg2d")}
CAP_TO_CELL = {("dg", "lbv2"): "lbv2g2d", ("dg", "gw45k"): "gw45kg2d"}
D2_CELLS = ACC_CELLS
F_GRID = (0.25, 0.10, 0.50)
D3_BOOT = 2000
EPS_GRID = [10 ** (-5 + 0.1 * i) for i in range(51)]
P_GRID = gm.P_GRID


def mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(v) / len(v) if v else None


def median(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def strat_boot(groups, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED):
    groups = [np.asarray(g, dtype=np.float64) for g in groups if len(g)]
    if not groups:
        return dict(n=0, delta=None, ci_lo=None, ci_hi=None)
    rng = np.random.default_rng(seed)
    n = sum(g.size for g in groups)
    tot = np.zeros(draws)
    for g in groups:
        idx = rng.integers(0, g.size, size=(draws, g.size))
        tot += g[idx].sum(1)
    means = tot / n
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(n=int(n), delta=float(np.concatenate(groups).mean()), ci_lo=float(lo), ci_hi=float(hi))


# ================================================================================================ inputs
def load_d1():
    rows = []
    for m in ("sdar", "llada", "dg"):
        f = D1_DIR / f"d1_{m}.csv"
        if not f.exists():
            continue
        with open(f) as fh:
            for r in csv.DictReader(fh):
                for k in ("batch", "length", "tiles", "m0", "kept_tiles"):
                    r[k] = int(float(r[k]))
                for k in ("F_ms", "U_ms", "A_ms", "attn_refresh_ms", "attn_held_ms", "commit_fp8_ms", "kept_frac"):
                    r[k] = float(r[k])
                rows.append(r)
    return rows


def load_records():
    from experiments import gate2f_analysis as fa
    data, _ = fa.load_all()
    return data


def capture_items(model, cohort):
    import torch
    d = c.PRIVATE / "capture" / CAP_RUN / f"{model}_{cohort}"
    if not d.exists():
        return []
    out = []
    for f in sorted(d.glob("item_*.pt")):
        out.append(torch.load(f, map_location="cpu", weights_only=False))
    return out


def capture_cohorts():
    d = c.PRIVATE / "capture" / CAP_RUN
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def ok_layers(item):
    return [r for r in item["layers"].values() if not r.get("skipped") and r.get("m0", 0) > 0 and "ladder_skip" in r]


# ================================================================================================ D1
def plan_costs(rows):
    by = defaultdict(dict)
    for r in rows:
        by[(r["model"], r["config"])][r["plan"]] = r
    return by


def ratios_for(cfg, menu):
    costs = {p: (cfg[p]["F_ms"], cfg[p]["U_ms"], cfg[p]["A_ms"]) for p in menu if p in cfg}
    return gm.worst_ratios(costs), costs


def fullness(cfg, p):
    return math.inf if p == "dense" else cfg[p]["kept_tiles"]


def vertex_ratio(costs, a, b):
    va, vb = gm.vertex_costs(*costs[a]), gm.vertex_costs(*costs[b])
    return max(x / y for x, y in zip(va, vb))


def d1_choices(by, delta, menu):
    """``{(model, config): (plan, feasible)}`` per config and ``{(model, length): (plan, feasible)}`` batch-invariant."""
    per, inv = {}, {}
    groups = defaultdict(list)
    for (m, cfg_name), cfg in by.items():
        rat, _ = ratios_for(cfg, menu)
        full = {p: fullness(cfg, p) for p in rat}
        per[(m, cfg_name)] = gm.choose_fullest(rat, full, delta)
        groups[(m, int(cfg_name.split("x")[1]))].append((cfg, rat))
    for key, lst in groups.items():
        plans = set.intersection(*[set(r) for _, r in lst])
        worst = {p: max(r[p] for _, r in lst) for p in plans}
        full = {p: fullness(lst[0][0], p) for p in plans}
        inv[key] = gm.choose_fullest(worst, full, delta)
    return per, inv


def nearest_context(model, P, by):
    lens = sorted({int(k.split("x")[1]) for (m, k) in by if m == model})
    return min(lens, key=lambda L: abs(math.log2(max(P, 1)) - math.log2(L)))


def config_for(model, L, by, prefer_batch=1):
    cands = sorted(int(k.split("x")[0]) for (m, k) in by if m == model and int(k.split("x")[1]) == L)
    b = prefer_batch if prefer_batch in cands else cands[0]
    return f"{b}x{L}"


def baseline_arm(model, P):
    return DENSE_ARM[model] if P < LSTAR1[model] else "fix@95"


def item_score(arms, arm, idx, model):
    if arm in arms and idx in arms[arm]:
        return float(arms[arm][idx]["score"]), arm
    if arm == DENSE_ARM[model] and "allkept_fa4" in arms and idx in arms["allkept_fa4"]:
        return float(arms["allkept_fa4"][idx]["score"]), "allkept_fa4"       # dense-equivalent proxy (disclosed)
    return None, None


def d1_accuracy(model, choose, by, data):
    """Per recorded cell: mean score of the rule's per-item plan vs dense_crossover+fix@95 (exact replay)."""
    out = []
    for cell in ACC_CELLS[model]:
        arms = data.get((model, cell), {})
        ref = arms.get("fix@95", {})
        diffs, unver, proxy = [], 0, 0
        for idx, r95 in ref.items():
            P = int(r95.get("prompt_tokens") or 0)
            L = nearest_context(model, P, by)
            plan = choose(model, L)
            if plan is None:
                continue
            arm = DENSE_ARM[model] if plan == "dense" else PLAN_ARM.get(plan)
            if arm is None:
                unver += 1
                continue
            s, used = item_score(arms, arm, idx, model)
            b, used_b = item_score(arms, baseline_arm(model, P), idx, model)
            if s is None or b is None:
                unver += 1
                continue
            proxy += int(used == "allkept_fa4") + int(used_b == "allkept_fa4")
            diffs.append(s - b)
        out.append(dict(cell=cell, n=len(diffs), unverified=unver, proxy_scores=proxy,
                        delta=mean(diffs), diffs=diffs))
    return out


def d1(by, data):
    rows, choice_rows = [], []
    for (m, cfg_name), cfg in sorted(by.items(), key=lambda kv: (kv[0][0], int(kv[0][1].split("x")[1]),
                                                                  int(kv[0][1].split("x")[0]))):
        rt, ct = ratios_for(cfg, TIER_MENU)
        re_, ce = ratios_for(cfg, EXT_MENU)
        for p, r in cfg.items():
            v = gm.vertex_costs(r["F_ms"], r["U_ms"], r["A_ms"])
            rows.append(dict(row_type="plan", model=m, config=cfg_name, batch=r["batch"], length=r["length"],
                             tiles=r["tiles"], plan=p, kept_tiles=r["kept_tiles"], kept_frac=r["kept_frac"],
                             F_ms=r["F_ms"], U_ms=r["U_ms"], A_ms=r["A_ms"], attn_refresh_ms=r["attn_refresh_ms"],
                             attn_held_ms=r["attn_held_ms"], cost_n1_ms=v[0], cost_n4_ms=v[1], cost_ninf_ms=v[2],
                             worst_ratio_tier=rt.get(p), worst_ratio_ext=re_.get(p),
                             ratio_vs_p95=vertex_ratio({q: (x["F_ms"], x["U_ms"], x["A_ms"]) for q, x in cfg.items()},
                                                       p, "primal@95") if "primal@95" in cfg else None))
    # falsifier scan
    models = sorted({m for m, _ in by})
    summary = {}
    for menu_name, menu in (("tier", TIER_MENU), ("ext", EXT_MENU)):
        for variant in ("per_config", "batch_invariant"):
            for m in models:
                passing = []
                for delta in DELTAS:
                    per, inv = d1_choices({k: v for k, v in by.items() if k[0] == m}, delta, menu)

                    def pick(model, cfg_name, per=per, inv=inv):
                        if variant == "per_config":
                            return per[(model, cfg_name)][0]
                        return inv[(model, int(cfg_name.split("x")[1]))][0]
                    flags = d1_flags(m, by, pick)
                    if flags["a"] and flags["b"] and flags["c"]:
                        passing.append((delta, flags))
                best = None
                for delta, flags in passing:
                    per, inv = d1_choices({k: v for k, v in by.items() if k[0] == m}, delta, menu)

                    def choose(model, L, per=per, inv=inv):
                        cfg_name = config_for(model, L, by)
                        if variant == "per_config":
                            return per[(model, cfg_name)][0]
                        return inv[(model, L)][0]
                    acc = d1_accuracy(m, choose, by, data)
                    d_ok = all(a["delta"] is None or a["delta"] >= -1.0 for a in acc) and \
                        all(a["unverified"] == 0 for a in acc)
                    rec = dict(delta=delta, flags=flags, acc=acc, d_ok=d_ok)
                    if d_ok and best is None:
                        best = rec
                    if best is None and delta == passing[-1][0]:
                        best = dict(rec, d_ok=False)
                summary[(menu_name, variant, m)] = dict(abc_deltas=[d for d, _ in passing], best=best)
                # one row per (menu, variant, model, delta) at a few deltas + the best passing delta
                show = sorted({0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20} |
                              ({best["delta"]} if best else set()))
                for delta in show:
                    per, inv = d1_choices({k: v for k, v in by.items() if k[0] == m}, delta, menu)
                    for (mm, cfg_name), cfg in sorted(by.items()):
                        if mm != m:
                            continue
                        plan, feas = per[(m, cfg_name)] if variant == "per_config" else \
                            inv[(m, int(cfg_name.split("x")[1]))]
                        choice_rows.append(dict(row_type="choice", menu=menu_name, variant=variant, model=m,
                                                delta=delta, config=cfg_name, plan=plan, feasible=feas,
                                                kept_tiles=cfg[plan]["kept_tiles"],
                                                ratio_vs_p95=vertex_ratio({p: (cfg[p]["F_ms"], cfg[p]["U_ms"],
                                                                               cfg[p]["A_ms"]) for p in cfg},
                                                                          plan, "primal@95"),
                                                is_best_delta=bool(best and delta == best["delta"])))
    return rows + choice_rows, summary


def d1_flags(m, by, pick):
    cfgs = {k: v for (mm, k), v in by.items() if mm == m}
    a = all(pick(m, k) == "dense" for k in cfgs if k == "1x8192")
    if m == "sdar":
        b = all((pick(m, k) == "dense") or cfgs[k][pick(m, k)]["kept_tiles"] >= cfgs[k]["primal@90"]["kept_tiles"]
                for k in cfgs if k.endswith("x16384"))
    else:
        b = True
    long_ = [k for k in cfgs if int(k.split("x")[1]) >= (65536 if m == "dg" else 32768)]
    cc = True
    for k in long_:
        cfg = cfgs[k]
        costs = {p: (cfg[p]["F_ms"], cfg[p]["U_ms"], cfg[p]["A_ms"]) for p in cfg}
        cc &= vertex_ratio(costs, pick(m, k), "primal@95") <= 1.02
    return dict(a=a, b=b, c=cc)


# ================================================================================================ D2
def join_scores(model, cap_cohort, items, data):
    cell = CAP_TO_CELL.get((model, cap_cohort), cap_cohort)
    arms = data.get((model, cell), {})
    out = []
    for it in items:
        idx = int(it["idx"])
        r85, r95 = arms.get("fix@85", {}).get(idx), arms.get("fix@95", {}).get(idx)
        if r85 is None or r95 is None:
            continue
        key_ok = r95.get("item_key") in (None, it["item_key"]) or \
            int(r95.get("prompt_tokens") or -1) == int(it.get("prompt_tokens") or -2)
        if not key_ok:
            continue
        out.append((it, float(r85["score"]) - float(r95["score"])))
    return cell, out


def item_signals(it):
    L = ok_layers(it)
    if not L:
        return None
    sig = dict(D=mean([float(r["D_est"].mean()) for r in L]),
               env_ess=mean([float(r["env_ess"].mean()) for r in L]),
               row_ess=mean([float(r["row_ess"].mean()) for r in L]),
               row_k80=mean([float(r["row_k80"].float().mean()) for r in L]))
    perm = np.stack([r["Dperm_est"].float().mean(1).numpy() for r in L]).mean(0)           # [seeds]
    sig["Dperm"] = perm
    return sig


def topf(values, f):
    """Boolean selection of the top ``f`` share (round, >= 1) by value; ties by original order."""
    n = len(values)
    k = max(1, int(round(f * n)))
    order = sorted(range(n), key=lambda i: (-values[i], i))
    sel = np.zeros(n, dtype=bool)
    sel[order[:k]] = True
    return sel


def d2(data):
    rows, per_model = [], {}
    for model in ("sdar", "llada", "dg"):
        cells = []
        for cap_cohort in [x.split("_", 1)[1] for x in capture_cohorts() if x.startswith(model + "_")]:
            if cap_cohort == "humaneval":
                continue
            items = capture_items(model, cap_cohort)
            cell, joined = join_scores(model, cap_cohort, items, data)
            if cell not in D2_CELLS[model] or len(joined) < 4:
                continue
            sigs = [(item_signals(it), g) for it, g in joined]
            sigs = [(s, g) for s, g in sigs if s is not None]
            cells.append((cell, sigs))
        for f in F_GRID:
            groups = defaultdict(list)
            tot = defaultdict(float)
            n_all = 0
            for cell, sigs in cells:
                g = np.array([x[1] for x in sigs])
                n = len(g)
                n_all += n
                sel = {name: topf([s[name] for s, _ in sigs], f) for name in ("D", "env_ess", "row_ess", "row_k80")}
                seeds = sigs[0][0]["Dperm"].shape[0]
                perm_sel = np.mean([topf([float(s["Dperm"][k]) for s, _ in sigs], f) for k in range(seeds)], 0)
                f_eff = sel["D"].sum() / n
                cellrow = dict(row_type="cell", model=model, cell=cell, f=f, n=n, f_eff=f_eff,
                               mean_gain_85_vs_95=float(g.mean()), real_gain=float((g * sel["D"]).mean()),
                               perm_gain=float((g * perm_sel).mean()), random_gain=float(g.mean() * f_eff),
                               env_ess_gain=float((g * sel["env_ess"]).mean()),
                               row_ess_gain=float((g * sel["row_ess"]).mean()),
                               row_k80_gain=float((g * sel["row_k80"]).mean()),
                               D_mean=mean([s["D"] for s, _ in sigs]),
                               Dperm_mean=mean([float(s["Dperm"].mean()) for s, _ in sigs]),
                               spearman_D_vs_gain=float(np.corrcoef(gm.rankdata([s["D"] for s, _ in sigs]),
                                                                    gm.rankdata(g))[0, 1]) if g.std() > 0 else None)
                rows.append(cellrow)
                groups["real_minus_perm"].append(g * (sel["D"] - perm_sel))
                groups["real_minus_random"].append(g * (sel["D"] - f_eff))
                for k in ("real", "perm", "random", "env_ess", "row_ess", "row_k80"):
                    tot[k] += cellrow[f"{k}_gain"] * n
            if not n_all:
                continue
            b1 = strat_boot(groups["real_minus_perm"])
            b2 = strat_boot(groups["real_minus_random"])
            pm = dict(row_type="model_pooled", model=model, f=f, n=n_all,
                      **{f"{k}_gain": tot[k] / n_all for k in tot},
                      real_minus_perm=b1["delta"], real_minus_perm_ci_lo=b1["ci_lo"], real_minus_perm_ci_hi=b1["ci_hi"],
                      real_minus_random=b2["delta"], real_minus_random_ci_lo=b2["ci_lo"],
                      real_minus_random_ci_hi=b2["ci_hi"])
            rows.append(pm)
            per_model[(model, f)] = dict(pm, groups=groups)
    # pooled over models
    verdict = {}
    for f in F_GRID:
        g1 = [x for m in ("sdar", "llada", "dg") if (m, f) in per_model for x in per_model[(m, f)]["groups"]["real_minus_perm"]]
        g2 = [x for m in ("sdar", "llada", "dg") if (m, f) in per_model for x in per_model[(m, f)]["groups"]["real_minus_random"]]
        if not g1:
            continue
        b1, b2 = strat_boot(g1), strat_boot(g2)
        wins = sum(1 for m in ("sdar", "llada", "dg") if (m, f) in per_model and
                   per_model[(m, f)]["real_gain"] > per_model[(m, f)]["perm_gain"] and
                   per_model[(m, f)]["real_gain"] > per_model[(m, f)]["random_gain"])
        passed = b1["ci_lo"] > 0 and b2["ci_lo"] > 0 and wins >= 2
        rows.append(dict(row_type="pooled", model="all", f=f, n=b1["n"], real_minus_perm=b1["delta"],
                         real_minus_perm_ci_lo=b1["ci_lo"], real_minus_perm_ci_hi=b1["ci_hi"],
                         real_minus_random=b2["delta"], real_minus_random_ci_lo=b2["ci_lo"],
                         real_minus_random_ci_hi=b2["ci_hi"], models_beating_both=wins, passed=passed))
        verdict[f] = dict(passed=passed, b_perm=b1, b_random=b2, wins=wins)
    return rows, verdict


# ================================================================================================ D3 / Excess
def ladder_idx(r, s):
    """Index of the frozen ``prefix_budget`` at skip ``s`` in the layer's (budget-deduplicated) ladder."""
    from experiments.gate1_bvsa_selectors import prefix_budget
    b = min(prefix_budget(r["tiles"], r["tiles"] - r["m0"], s), r["m0"])
    return r["ladder_b"].index(b) if b in r["ladder_b"] else None


def d3_points(model):
    pts = []
    for sub in capture_cohorts():
        if not sub.startswith(model + "_"):
            continue
        for it in capture_items(model, sub.split("_", 1)[1]):
            for r in ok_layers(it):
                i95, i85 = ladder_idx(r, 0.95), ladder_idx(r, 0.85)
                if i95 is None or i85 is None or i95 == i85 or "err_rel_mean" not in r:
                    continue
                if "proj_rel_mean" in r:
                    act_key, act = "proj_rel_mean", r["proj_rel_mean"]
                else:                   # protocol fallback (W_o unavailable): head-summed relative error, pooled rows
                    act_key = "head_rel_sum_pooled"
                    act = r["err_abs_mean"].sum(-1) / r["onorm_mean"].sum().clamp_min(1e-30)
                pe = r["prede_mean"]
                R = r["R_mean"]
                X = r["xdrop_mean"]
                pts.append(dict(item=f"{sub}:{it['idx']}", layer=r["layer"], projected=act_key == "proj_rel_mean",
                                actual=float(act[i95] - act[i85]), pred_l2=float(pe[i95].sum() - pe[i85].sum()),
                                dR=float(R[i95].mean() - R[i85].mean()), R95=float(R[i95].mean()),
                                dX=float(X[i95].mean() - X[i85].mean())))
    return pts


def clustered_partial(pts, xkey, draws=D3_BOOT, seed=c.BOOT_SEED):
    items = sorted({p["item"] for p in pts})
    by = defaultdict(list)
    for p in pts:
        by[p["item"]].append(p)

    def stat(sel):
        P = [p for it in sel for p in by[it]]
        return gm.partial_spearman([p[xkey] for p in P], [p["actual"] for p in P],
                                   [[p["dR"] for p in P], [p["R95"] for p in P]])
    est = stat(items)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(draws):
        sel = [items[i] for i in rng.integers(0, len(items), len(items))]
        bs.append(stat(sel))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    raw = gm.partial_spearman([p[xkey] for p in pts], [p["actual"] for p in pts], [])
    return dict(rho=float(est), ci_lo=float(lo), ci_hi=float(hi), raw_spearman=float(raw), points=len(pts),
                items=len(items))


TARGETS = {
    "humaneval": ("le", 0.50),
    "moderate": ("in", (0.79, 0.90)),
    "long": ("in", (0.93, 0.98)),
}


def cell_group(model, cohort):
    if cohort == "humaneval":
        return "humaneval"
    if cohort in ("ruler8k", "ruler16k", "lbv1"):
        return "moderate"
    if cohort in ("ruler32k", "lbv2", "gw45k"):
        return "long"
    return None


def layer_kept_eps(r, eps):
    mand = r["tiles"] - r["m0"]
    for i, pw in enumerate(r["pred_worst"]):
        if pw <= eps:
            return r["kept_opt"][i] + mand
    return r["tiles"]


def layer_kept_topp(r, p):
    mand = r["tiles"] - r["m0"]
    k = r.get(f"xs_kmax@{p}")
    if k is None:
        return r["tiles"]
    return float(k.float().mean()) + mand


def layer_kept_95(r):
    i = ladder_idx(r, 0.95)
    mand = r["tiles"] - r["m0"]
    return (r["kept_opt"][i] + mand) if i is not None else r["tiles"]


def item_skip(it, fn):
    L = [r for r in it["layers"].values() if not r.get("skipped")]
    if not L:
        return 0.0, None
    kept, tiles = [], []
    for r in L:
        if r.get("m0", 0) <= 0 or "ladder_skip" not in r:
            kept.append(r.get("tiles", 1))
            tiles.append(r.get("tiles", 1))
        else:
            kept.append(fn(r))
            tiles.append(r["tiles"])
    return 1 - mean([k / t for k, t in zip(kept, tiles)]), mean(kept)


def alignment(rule, params, fn_of):
    cache = {}
    for sub in capture_cohorts():
        model, cohort = sub.split("_", 1)
        cache[(model, cohort)] = capture_items(model, cohort)
    rows, best = [], None
    for prm in params:
        fn = fn_of(prm)
        ok_all, detail = True, []
        dg_long_kept, dg_long_95 = [], []
        for (model, cohort), items in sorted(cache.items()):
            grp = cell_group(model, cohort)
            if grp is None or not items:
                continue
            sk = [item_skip(it, fn) for it in items]
            med = median([s for s, _ in sk])
            kind, tgt = TARGETS[grp]
            ok = (med <= tgt) if kind == "le" else (tgt[0] <= med <= tgt[1])
            ok_all &= ok
            if model == "dg" and grp == "long":
                dg_long_kept += [k for _, k in sk if k is not None]
                dg_long_95 += [k for _, k in (item_skip(it, layer_kept_95) for it in items) if k is not None]
            detail.append((model, cohort, grp, med, ok))
            rows.append(dict(rule=rule, param=prm, model=model, cohort=cohort, group=grp, n=len(items),
                             median_skip=med, mean_skip=mean([s for s, _ in sk]), target=str(tgt), in_target=ok))
        kv = (mean(dg_long_kept) / mean(dg_long_95)) if dg_long_kept and dg_long_95 else None
        kv_ok = kv is not None and kv <= 2.0
        rows.append(dict(rule=rule, param=prm, model="dg", cohort="long_cells", group="kv_traffic",
                         n=len(dg_long_kept), median_skip=None, mean_skip=None, target="kept <= 2x fix@95",
                         in_target=kv_ok, kv_ratio_vs_fix95=kv))
        hits = sum(1 for d in detail if d[4]) + int(kv_ok)
        cand = dict(param=prm, passed=ok_all and kv_ok, hits=hits, total=len(detail) + 1, kv_ratio=kv)
        if best is None or (cand["passed"], cand["hits"]) > (best["passed"], best["hits"]):
            best = cand
    return rows, best


def d3():
    rows, verdict = [], {}
    sig = {}
    for model in ("sdar", "llada", "dg"):
        pts = d3_points(model)
        if len(pts) < 20:
            continue
        for name, key in (("l2_perturbation", "pred_l2"), ("excess_left_out", "dX")):
            r = clustered_partial(pts, key)
            ok = r["rho"] >= 0.10 and r["ci_lo"] > 0
            sig[(name, model)] = ok
            rows.append(dict(row_type="i_signal", rule=name, model=model, partial_rho=r["rho"], ci_lo=r["ci_lo"],
                             ci_hi=r["ci_hi"], raw_spearman=r["raw_spearman"], points=r["points"], items=r["items"],
                             projected_share=mean([float(p["projected"]) for p in pts]), passed=ok))
        rr = clustered_partial(pts, "dR", draws=200)
        rows.append(dict(row_type="i_reference", rule="omitted_mass_only", model=model,
                         raw_spearman=rr["raw_spearman"], points=rr["points"], items=rr["items"]))
    for name in ("l2_perturbation", "excess_left_out"):
        verdict[name] = dict(i=all(sig.get((name, m), False) for m in ("sdar", "llada", "dg")),
                             per_model={m: sig.get((name, m)) for m in ("sdar", "llada", "dg")})
    ar, best_l2 = alignment("l2_perturbation", EPS_GRID, lambda e: (lambda r: layer_kept_eps(r, e)))
    rows += [dict(row_type="ii_alignment", **x) for x in ar]
    ax, best_x = alignment("excess_topp", P_GRID, lambda p: (lambda r: layer_kept_topp(r, p)))
    rows += [dict(row_type="ii_alignment", **x) for x in ax]
    verdict["l2_perturbation"]["ii"] = best_l2
    verdict["excess_left_out"]["ii"] = best_x
    for name in verdict:
        verdict[name]["passed"] = bool(verdict[name]["i"] and verdict[name]["ii"] and verdict[name]["ii"]["passed"])
    return rows, verdict


# ================================================================================================ lam_at audit
def lamcap():
    from experiments import gate2e_control as ctl
    from experiments import gate2e_spectrum as sp
    rows = []
    totals = defaultdict(lambda: defaultdict(float))
    for sub in capture_cohorts():
        model, cohort = sub.split("_", 1)
        items = capture_items(model, cohort)
        n_pts = act = eq = imp = 0
        gaps = []
        split_change = {0.95: [], 0.97: []}
        logr = {0.95: [], 0.97: []}
        lam_o, lam_c = {0.95: [], 0.97: []}, {0.95: [], 0.97: []}
        for it in items:
            for r in ok_layers(it):
                for o, cc, rl, u in zip(r["lam_orig"], r["lam_corr"], r["lam_real"], r["lam_uncap"]):
                    n_pts += 1
                    act += int(cc > o + 1e-6)
                    eq += int(abs(cc - rl) <= 1e-5)
                    imp += int(o < u - 1e-4)
                    gaps.append(cc - o)
            pc = it.get("probe") or {}
            if pc:
                for level in (0.95, 0.97):
                    h = ctl.HMMX(level, 2.0)
                    so = {l: dict(tiles=v["tiles"], m0=v["m0"], curve_b=v["curve_b"], curve_lam=v["lam_orig"])
                          for l, v in pc.items()}
                    sc = {l: dict(tiles=v["tiles"], m0=v["m0"], curve_b=v["curve_b"], curve_lam=v["lam_corr"])
                          for l, v in pc.items()}
                    lo, hi, total = h.bounds(so)
                    ao, lmo, _ = sp.solve_minimax({l: (s["curve_b"], s["curve_lam"]) for l, s in so.items()}, total,
                                                  lo, hi)
                    ac, lmc, _ = sp.solve_minimax({l: (s["curve_b"], s["curve_lam"]) for l, s in sc.items()}, total,
                                                  lo, hi)
                    split_change[level].append(int(any(ao[l] != ac[l] for l in ao)))
                    logr[level] += [abs(math.log(max(ac[l], 1e-9) / max(ao[l], 1e-9))) for l in ao]
                    lam_o[level].append(lmo)
                    lam_c[level].append(lmc)
        row = dict(row_type="cohort", model=model, cohort=cohort, items=len(items), points=n_pts,
                   cap_term_active_share=act / n_pts if n_pts else None,
                   corrected_equals_realized_share=eq / n_pts if n_pts else None,
                   original_below_uncapped_share=imp / n_pts if n_pts else None,
                   mean_corr_minus_orig=mean(gaps), max_corr_minus_orig=max(gaps) if gaps else None)
        for level in (0.95, 0.97):
            tag = int(level * 100)
            if split_change[level]:
                row[f"hmmx{tag}_split_changed_share"] = mean(split_change[level])
                row[f"hmmx{tag}_mean_abs_log_ratio"] = mean(logr[level])
                if len(lam_o[level]) >= 3:
                    row[f"lamstar{tag}_rank_spearman_orig_vs_corr"] = float(np.corrcoef(
                        gm.rankdata(lam_o[level]), gm.rankdata(lam_c[level]))[0, 1])
        rows.append(row)
    rows += gate2d_recount()
    rows += unit_audit()
    return rows


def gate2d_recount():
    """Recount of the Gate 2D logged ordering ``lamcap@95 < lam@95 - 1e-4`` (first refresh of canvas 1, fix@95)."""
    from experiments import gate2d_analysis as da
    run = c.GATE2D / "phase1/attempt002"
    out = []
    if not run.exists():
        return [dict(row_type="gate2d_recount", note="Gate 2D phase1 run not found")]
    tot_n = tot_bad = 0
    for sub in da.subdirs(run):
        n = bad = 0
        for idx in sorted(da.load_recs(run, sub).get("fix@95", {})):
            sh = da.shard(run, sub, "fix@95", idx)
            if not sh:
                continue
            for e in sh.get("refresh_log") or []:
                if e.get("c") == 1 and e.get("t") == 1:
                    s = e.get("spec") or {}
                    if "lamcap@95" in s and "lam@95" in s and s["lamcap@95"] is not None and s["lam@95"] is not None:
                        n += 1
                        bad += int(s["lamcap@95"] < s["lam@95"] - 1e-4)
        if n:
            out.append(dict(row_type="gate2d_recount", model=sub.split("_")[0], cohort=sub.split("_", 1)[1], points=n,
                            impossible_ordering=bad, impossible_share=bad / n))
            tot_n += n
            tot_bad += bad
    out.append(dict(row_type="gate2d_recount", model="all", cohort="all", points=tot_n, impossible_ordering=tot_bad,
                    impossible_share=tot_bad / tot_n if tot_n else None))
    return out


def unit_audit():
    import torch
    g = torch.Generator().manual_seed(11)
    worst, n = 0.0, 0
    for _ in range(300):
        U, m0 = 3, 6
        s = torch.rand((U, m0), generator=g).sort(1, descending=True).values
        for b in range(1, m0):
            quota, cap = gm.plan(b, m0)
            ref = gm.brute_capped(s, U * quota, [cap] * U)
            worst = max(worst, abs(gm.lam_corrected(s, [b], m0)[0] - ref))
            n += 1
    return [dict(row_type="unit_check", model="synthetic", cohort="exhaustive", points=n,
                 max_abs_err_corrected_vs_exhaustive=worst)]


# ================================================================================================ build
def write_csv(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols and k not in ("diffs", "groups", "flags", "acc"):
                cols.append(k)
    c.write_csv(path, [{k: r.get(k) for k in cols} for r in rows], cols)


def build(write=True):
    out = c.FINAL
    out.mkdir(parents=True, exist_ok=True)
    data = load_records()
    res = {}
    d1rows = load_d1()
    if d1rows:
        by = plan_costs(d1rows)
        r1, s1 = d1(by, data)
        res["d1"] = s1
        if write:
            write_csv(out / "stage1_d1_hardware_plans.csv", r1)
    r2, v2 = d2(data)
    res["d2"] = v2
    r3, v3 = d3()
    res["d3"] = v3
    r4 = lamcap()
    res["lamcap"] = r4
    if write:
        write_csv(out / "stage1_d2_union_demand.csv", r2)
        write_csv(out / "stage1_d3_l2_and_excess_topp.csv", r3)
        write_csv(out / "stage1_lamcap_audit.csv", r4)
    return res


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if k not in ("groups", "diffs")}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return None
    return x


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--cap-run", default=None)
    p.add_argument("--only", choices=("d1", "d2", "d3", "lamcap"), default=None)
    a = p.parse_args(argv)
    if a.cap_run:
        globals()["CAP_RUN"] = a.cap_run
    if a.only:
        data = load_records() if a.only in ("d1", "d2") else None
        if a.only == "d1":
            _, s = d1(plan_costs(load_d1()), data)
            res = s
        elif a.only == "d2":
            _, res = d2(data)
        elif a.only == "d3":
            _, res = d3()
        else:
            res = lamcap()
    else:
        res = build(write=not a.no_write)
    print(json.dumps(jsonable(res), indent=1, default=str)[:20000])


if __name__ == "__main__":
    main()
