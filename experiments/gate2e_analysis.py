"""Gate 2E (D-083) analysis: mixed-regime accuracy / work tables, per-item lossless oracles, the prefill-to-Call-1
fidelity audit and the zero-calibration auto-sparsity signal audit. CPU only; reads public records and private shards,
writes public CSV / JSON (no prompts, gold, ids or text).

Fixed-tier controls on the inherited 32K+ cohorts (SDAR / LLaDA RULER-32K dev26, LLaDA LBv2 slice, DG LBv2 / GW-45K)
come from the Gate 2D Phase 1 records (read-only), joined by cohort index; Gate 2E re-runs ``fix@95`` on those items and
its outputs are checked bit-for-bit against Gate 2D (``parity``) before any join is used.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2e_common as c  # noqa: E402
from experiments import gate2e_spectrum as sp  # noqa: E402

G2D = REPO / "results/gate2d_dynamic_sparsity_20261219/phase1/attempt002"
G2D_SUB = {("sdar", "ruler32k"): "sdar_ruler", ("llada", "ruler32k"): "llada_ruler", ("llada", "lbv2"): "llada_lbv2",
           ("dg", "lbv2"): "dg_lbv2", ("dg", "gw45k"): "dg_gw45k"}
TIERS = (0.97, 0.95, 0.90, 0.85, 0.80)
FIX = {t: f"fix@{int(round(t * 100))}" for t in TIERS}
CONTEXT = {"ruler8k": "8K", "ruler16k": "16K", "lbv1": "4K-16K", "ruler32k": "32K", "lbv2": "10K-128K",
           "gw45k": "45K"}
LAM_THRESHOLDS = (0.3, 0.4, 0.5, 0.6)
LOSSLESS_TOL = 1.0                 # points (0-100) below all-kept still counted lossless (continuous metrics)
RULES = ("r2", "r2u", "sh", "k90", "k80", "knee")
RULE_KEY = {"r2": "ess_r2_wmean", "r2u": "ess_r2_umax_wmean", "sh": "ess_sh_wmean", "k90": "k90_wmean",
            "k80": "k80_wmean", "knee": "knee_B"}


# ================================================================================================ loading
def load_root(root):
    """``{(model, cohort): {arm: {idx: rec}}}`` from ``<root>/<model>_<cohort>/<arm_dir>/records.jsonl``."""
    out = defaultdict(lambda: defaultdict(dict))
    root = Path(root)
    if not root.exists():
        return out
    for f in sorted(root.glob("*_*/*/records.jsonl")):
        sub = f.parent.parent.name
        model, cohort = sub.split("_", 1)
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(model, cohort)][r["arm"]][int(r["idx"])] = r
    return out


def load_gate2d(model, cohort):
    sub = G2D_SUB.get((model, cohort))
    out = defaultdict(dict)
    if not sub or not (G2D / sub).exists():
        return out
    for f in sorted((G2D / sub).glob("*/records.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["arm"] in ("allkept_fa4",) + tuple(FIX.values()):
                    r = dict(r, source="gate2d_phase1")
                    out[r["arm"]][int(r["idx"])] = r
    return out


JOIN_MIN = 0.9


def merged(roots=None, join_min=JOIN_MIN):
    """Gate 2E records (Stage 1 + 2) with Gate 2D fixed tiers filling missing (model, cohort, arm) cells -- only where
    the Gate 2E ``fix@95`` re-run reproduces Gate 2D's outputs on at least ``join_min`` of the common items, so every
    joined tier is a same-trajectory paired reference. DG (vLLM PIECEWISE) does not reproduce across runs (0/15 GW-45K,
    1/24 LongBench-v2), so its Gate 2D tiers are left out of the paired tables."""
    roots = roots or c.RUN_ROOTS
    data = defaultdict(lambda: defaultdict(dict))
    rerun = defaultdict(lambda: [0, 0])                          # same arm + item in two attempts: identical?
    for root in roots:
        for key, arms in load_root(root).items():
            for arm, recs in arms.items():
                for i, r in recs.items():
                    old = data[key][arm].get(i)
                    if old is not None:
                        rerun[f"{key[0]}_{key[1]}|{arm}"][0] += 1
                        rerun[f"{key[0]}_{key[1]}|{arm}"][1] += old.get("output_sha256") == r.get("output_sha256")
                data[key][arm].update(recs)
    parity = {"rerun_determinism": {k: dict(common=v[0], identical=v[1]) for k, v in sorted(rerun.items())}}
    for key in list(data) + [k for k in G2D_SUB if k not in data]:
        g = load_gate2d(*key)
        if not g:
            continue
        mine, theirs = data[key].get("fix@95", {}), g.get("fix@95", {})
        common = sorted(set(mine) & set(theirs))
        same = sum(mine[i].get("output_sha256") == theirs[i].get("output_sha256") for i in common)
        joined = bool(common) and same >= join_min * len(common)
        parity[f"{key[0]}_{key[1]}"] = dict(common=len(common), identical=same, gate2d_tiers_joined=joined,
                                            arms_left_out=[] if joined else sorted(a for a in g if a not in data[key]))
        if not joined:
            continue
        for arm, recs in g.items():
            if arm not in data[key]:
                data[key][arm] = {i: r for i, r in recs.items() if i in mine}
    data = defaultdict(lambda: defaultdict(dict), {k: v for k, v in data.items() if v})
    return data, parity


def score(r):
    return float(r["score"])


def ekc(r):
    v = r.get("effkv_per_canvas")
    return float(v) if v is not None else None


def ekc_noprobe(r):
    acc = r.get("accounting") or {}
    v = acc.get("effkv_per_call_noprobe")
    if v is None:
        return ekc(r)
    return float(v) * float(r.get("N_over_C") or r["N"] / max(r["C"], 1))


# ================================================================================================ oracle
def ladder(arms):
    """Fixed tiers present for this cell, sparsest first (Gate 2D 32K+ cells stop at fix@85)."""
    return [t for t in TIERS if FIX[t] in arms]


def oracle(arms, idx):
    """(lossless skip, label): the sparsest tested fixed tier within ``LOSSLESS_TOL`` of all-kept on this item; 0.0 /
    ``below_ladder`` if no tested tier is lossless (needs all-kept and every tested tier on the item)."""
    ref = arms.get("allkept_fa4", {}).get(idx)
    tiers = ladder(arms)
    if ref is None or not tiers or any(idx not in arms[FIX[t]] for t in tiers):
        return None, None
    for t in tiers:
        if score(arms[FIX[t]][idx]) >= score(ref) - LOSSLESS_TOL:
            return t, FIX[t]
    return 0.0, "below_ladder"


def bootstrap(a, b):
    from experiments.gate2m_common import paired_bootstrap
    if not a:
        return dict(n=0, delta=None, ci_lo=None, ci_hi=None)
    return paired_bootstrap(a, b, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED)


# ================================================================================================ tables
def cell_rows(data):
    """Per (model, cohort[, family], arm): accuracy, work, paired deltas vs fix@95 and all-kept."""
    rows = []
    for (model, cohort), arms in sorted(data.items()):
        groups = {"all": None}
        if cohort == "lbv1":
            fams = {r.get("family") for recs in arms.values() for r in recs.values()}
            groups.update({f: f for f in sorted(x for x in fams if x)})
        for gname, fam in groups.items():
            for arm, recs in sorted(arms.items()):
                idxs = sorted(i for i, r in recs.items() if fam is None or r.get("family") == fam)
                if not idxs:
                    continue
                rs = [recs[i] for i in idxs]
                row = dict(model=model, cohort=cohort, ctx_len=CONTEXT.get(cohort), group=gname, arm=arm, n=len(rs),
                           accuracy=statistics.mean(score(r) for r in rs),
                           effkv_per_call=_mean(r.get("effkv_per_call") for r in rs),
                           effkv_per_canvas=_mean(ekc(r) for r in rs),
                           effkv_per_canvas_noprobe=_mean(ekc_noprobe(r) for r in rs),
                           n_over_c=_mean(r.get("N_over_C") or r["N"] / max(r["C"], 1) for r in rs),
                           realized_skip=_mean(r.get("skip") for r in rs),
                           sigma_mean=_mean((r.get("solve") or {}).get("sigma_mean") for r in rs),
                           lam_max=_mean((r.get("solve") or {}).get("lam_max") for r in rs),
                           lam_uniform=_mean((r.get("solve") or {}).get("lam_uniform") for r in rs),
                           source=rs[0].get("source", "gate2e"))
                for ref in ("fix@95", "allkept_fa4", "fix@97"):
                    rr = arms.get(ref, {})
                    common = [i for i in idxs if i in rr]
                    if ref == arm or not common:
                        continue
                    b = bootstrap([score(recs[i]) for i in common], [score(rr[i]) for i in common])
                    tag = ref.replace("@", "").replace("_fa4", "")
                    row.update({f"d_vs_{tag}": b["delta"], f"d_vs_{tag}_lo": b["ci_lo"], f"d_vs_{tag}_hi": b["ci_hi"],
                                f"n_vs_{tag}": b["n"],
                                f"wins_vs_{tag}": sum(score(recs[i]) > score(rr[i]) + 1e-9 for i in common),
                                f"losses_vs_{tag}": sum(score(recs[i]) < score(rr[i]) - 1e-9 for i in common)})
                    e1 = [ekc(recs[i]) for i in common]
                    e0 = [ekc(rr[i]) for i in common]
                    if all(x is not None for x in e1 + e0) and sum(e0):
                        row[f"effkv_canvas_ratio_vs_{tag}"] = sum(e1) / sum(e0)
                rows.append(row)
    return rows


def _mean(it):
    v = [float(x) for x in it if x is not None and math.isfinite(float(x))]
    return sum(v) / len(v) if v else None


def oracle_rows(data):
    rows = []
    for (model, cohort), arms in sorted(data.items()):
        idxs = sorted(arms.get("allkept_fa4", {}))
        labels = [oracle(arms, i) for i in idxs]
        ok = [(i, t) for i, (t, _) in zip(idxs, labels) if t is not None]
        if not ok:
            continue
        cnt = defaultdict(int)
        for _, (t, lab) in zip(idxs, labels):
            if lab:
                cnt[lab] += 1
        f95 = arms.get("fix@95", {})
        ak = arms["allkept_fa4"]
        fails95 = [i for i, _ in ok if i in f95 and score(f95[i]) < score(ak[i]) - LOSSLESS_TOL]
        rows.append(dict(model=model, cohort=cohort, ctx_len=CONTEXT.get(cohort), n=len(ok),
                         fix95_lossless_share=1 - len(fails95) / len(ok),
                         oracle_mean_skip=statistics.mean(t for _, t in ok),
                         **{f"oracle_{k}": v for k, v in sorted(cnt.items())}))
    return rows


# ================================================================================================ fidelity
def _shard(model, cohort, arm_dirname, idx, root=c.STAGE1):
    p = c.PRIVATE / "shards" / c.run_key(root) / f"{model}_{cohort}" / arm_dirname / f"item_{idx:03d}.json"
    return json.loads(p.read_text()) if p.exists() else None


def call1_specs(shard, canvas=1):
    return {e["l"]: e["spec"] for e in shard.get("refresh_log", []) if e["c"] == canvas and e["t"] == 1 and e.get("spec")}


def fidelity_rows(data, levels=(0.95, 0.97), c_layer=2.0):
    """Per (model, cohort, item): agreement of the probe's per-layer spectrum with Call 1 of canvas 1 (from the
    ``fix@95`` refresh log), and how much of the Call-1 H-MMX worst-layer residual reduction the probe split keeps."""
    from experiments import gate2e_control as ctl
    out = []
    for (model, cohort), arms in sorted(data.items()):
        if model == "dg":
            continue
        for idx in sorted(arms.get("fix@95", {})):
            probe = _shard(model, cohort, "probe", idx)
            s95 = _shard(model, cohort, "fixat95", idx)
            if not probe or not s95:
                continue
            ps = {int(k): v for k, v in probe["specs"].items() if v.get("curve_b")}
            cs = {l: v for l, v in call1_specs(s95).items() if v.get("curve_b")}
            common = sorted(set(ps) & set(cs))
            if len(common) < 3:
                continue
            row = dict(model=model, cohort=cohort, idx=idx, layers=len(common), p0=probe.get("p0"))
            for key in ("lamcap@95", "lamcap@97", "ess_r2_wmean", "ess_sh_wmean"):
                a = [ps[l][key] for l in common]
                b = [cs[l][key] for l in common]
                row[f"spearman_{key}"] = c.spearman(a, b)
                row[f"pearson_{key}"] = c.pearson(a, b)
                row[f"ratio_{key}"] = statistics.mean(x / y for x, y in zip(a, b) if y)
            ccurves = {l: (cs[l]["curve_b"], cs[l]["curve_lam"]) for l in common}
            for lv in levels:
                tag = int(round(lv * 100))
                hp = ctl.HMMX(level=lv, c_layer=c_layer)
                hp.solve({l: ps[l] for l in common})
                hc = ctl.HMMX(level=lv, c_layer=c_layer)
                hc.solve({l: cs[l] for l in common})
                if not hp.sigma or not hc.sigma:
                    continue
                geo = {l: (cs[l]["tiles"], cs[l]["m0"]) for l in common}
                bp = {l: hp.mapped(*geo[l])[l] for l in common}
                bc = {l: hc.mapped(*geo[l])[l] for l in common}
                bn = {l: sp.prefix_budget(geo[l][0], geo[l][0] - geo[l][1], lv) for l in common}
                lu = max(sp.lam_of(ccurves[l], bn[l]) for l in common)
                lp = max(sp.lam_of(ccurves[l], bp[l]) for l in common)
                lc = max(sp.lam_of(ccurves[l], bc[l]) for l in common)
                row.update({f"lam_uniform@{tag}": lu, f"lam_probe@{tag}": lp, f"lam_call1@{tag}": lc,
                            f"captured@{tag}": (lu - lp) / (lu - lc) if lu - lc > 1e-9 else None,
                            f"budget_ratio_probe@{tag}": sum(bp.values()) / sum(bn.values()),
                            f"alloc_spearman@{tag}": c.spearman([bp[l] for l in common], [bc[l] for l in common])})
                # temporal persistence: the same two splits on the NEXT canvas's Call-1 curves (what a Call-5 / held
                # activation relies on), against that canvas's own oracle split
                nxt = {l: v for l, v in call1_specs(s95, canvas=2).items() if v.get("curve_b")}
                if set(common) <= set(nxt):
                    g2 = {l: (nxt[l]["tiles"], nxt[l]["m0"]) for l in common}
                    cv2 = {l: (nxt[l]["curve_b"], nxt[l]["curve_lam"]) for l in common}
                    h2 = ctl.HMMX(level=lv, c_layer=c_layer)
                    h2.solve({l: nxt[l] for l in common})
                    b2n = {l: sp.prefix_budget(g2[l][0], g2[l][0] - g2[l][1], lv) for l in common}
                    lu2 = max(sp.lam_of(cv2[l], b2n[l]) for l in common)
                    lp2 = max(sp.lam_of(cv2[l], hp.mapped(*g2[l])[l]) for l in common)
                    lc2 = max(sp.lam_of(cv2[l], hc.mapped(*g2[l])[l]) for l in common)
                    lo2 = max(sp.lam_of(cv2[l], h2.mapped(*g2[l])[l]) for l in common) if h2.alloc0 else None
                    row.update({f"c2_lam_uniform@{tag}": lu2, f"c2_lam_probe@{tag}": lp2,
                                f"c2_lam_call1@{tag}": lc2, f"c2_lam_oracle@{tag}": lo2,
                                f"c2_captured_call1@{tag}": (lu2 - lc2) / (lu2 - lo2) if lo2 is not None and
                                lu2 - lo2 > 1e-9 else None,
                                f"c2_captured_probe@{tag}": (lu2 - lp2) / (lu2 - lo2) if lo2 is not None and
                                lu2 - lo2 > 1e-9 else None})
            out.append(row)
    return out


def profile_rows(data, arm="hmmx@95:c2", level=0.95):
    """Is the H-MMX split a request-specific allocation or a stable per-model layer profile? Per item: the worst-layer
    residual on its canvas-1 Call-1 curves of (a) uniform, (b) its own split (``arm``), (c) the leave-one-out mean
    layer profile of ``arm`` over the OTHER items of the same model (all cohorts), re-scaled to the item's nominal
    total (budget-neutral), (d) the Call-1 oracle split."""
    from experiments import gate2e_control as ctl
    prof = defaultdict(dict)                                      # model -> {(cohort, idx): {layer: sigma}}
    for (model, cohort), arms in data.items():
        for i, r in arms.get(arm, {}).items():
            if r.get("sigma"):
                prof[model][(cohort, i)] = {int(k): float(v) for k, v in r["sigma"].items()}
    out = []
    for (model, cohort), arms in sorted(data.items()):
        if model == "dg" or not prof.get(model):
            continue
        for i in sorted(arms.get(arm, {})):
            s95 = _shard(model, cohort, "fixat95", i)
            own = prof[model].get((cohort, i))
            if not s95 or not own:
                continue
            cs = {l: v for l, v in call1_specs(s95).items() if v.get("curve_b")}
            common = sorted(set(cs) & set(own))
            others = [v for k, v in prof[model].items() if k != (cohort, i)]
            if len(common) < 3 or not others:
                continue
            geo = {l: (cs[l]["tiles"], cs[l]["m0"]) for l in common}
            cv = {l: (cs[l]["curve_b"], cs[l]["curve_lam"]) for l in common}
            bn = {l: sp.prefix_budget(geo[l][0], geo[l][0] - geo[l][1], level) for l in common}
            mean_sig = {l: statistics.mean(o[l] for o in others if l in o) for l in common}
            m0min = min(g[1] for g in geo.values())

            def neutral(sig):                                     # budget-neutral split from equivalent skips
                raw = {l: ctl.budget_of(sig[l], *geo[l]) for l in common}
                scale = sum(bn.values()) / sum(raw.values())
                return ctl.largest_remainder({l: raw[l] * scale for l in common}, 1, m0min)
            loo, ownb = neutral(mean_sig), neutral(own)
            h = ctl.HMMX(level=level, c_layer=2.0)
            h.solve({l: cs[l] for l in common})
            orc = {l: h.mapped(*geo[l])[l] for l in common}

            def lmax(b):
                return max(sp.lam_of(cv[l], b[l]) for l in common)
            lu, lo_, lw, lc = lmax(bn), lmax(loo), lmax(ownb), lmax(orc)
            out.append(dict(model=model, cohort=cohort, idx=i, arm=arm, lam_uniform=lu, lam_own=lw,
                            lam_loo_profile=lo_, lam_call1_oracle=lc,
                            captured_own=(lu - lw) / (lu - lc) if lu - lc > 1e-9 else None,
                            captured_loo_profile=(lu - lo_) / (lu - lc) if lu - lc > 1e-9 else None,
                            budget_ratio_loo=sum(loo.values()) / sum(bn.values())))
    return out


def build_profiles(data, arm="hmmx@95:c2:call1", cohorts=None):
    """Per-model layer profiles from Call-1-solved H-MMX splits (no accuracy labels): for every cohort of the model the
    mean equivalent skip per layer over the requests of the OTHER cohorts (leave-cohort-out), plus ``all``."""
    per = defaultdict(lambda: defaultdict(list))                 # model -> cohort -> [sigma dicts]
    for (model, cohort), arms in data.items():
        for r in arms.get(arm, {}).values():
            if r.get("sigma"):
                per[model][cohort].append({int(k): float(v) for k, v in r["sigma"].items()})
    out = {}
    for model, by in per.items():
        names = sorted(set(by) | set((cohorts or {}).get(model, ())))
        doc = {}
        for held in names + ["all"]:
            src = [x for co, xs in by.items() if co != held for x in xs]
            if not src:
                continue
            layers = sorted(set.intersection(*(set(x) for x in src)))
            doc[held] = dict(sigma={str(l): statistics.mean(x[l] for x in src) for l in layers}, items=len(src),
                             **{"from": sorted(co for co in by if co != held)})
        out[model] = doc
    return dict(arm=arm, rule="leave-cohort-out mean equivalent skip per layer of Call-1-solved H-MMX splits; "
                              "no accuracy labels", **out)


# ================================================================================================ auto-signal audit
def request_signals(specs):
    """Request-level implied skips of each zero-calibration rule (per-layer budget = statistic, averaged over layers)
    and the equalized network curve statistics."""
    specs = {l: s for l, s in specs.items() if s.get("m0")}
    if not specs:
        return {}
    out = {}
    for rule in RULES:
        key = RULE_KEY[rule]
        out[f"skip_{rule}"] = statistics.mean(1 - (s[key] + s["tiles"] - s["m0"]) / s["tiles"] for s in specs.values())
        out[f"n_{rule}"] = statistics.mean(s[key] / s["m0"] for s in specs.values())
    out["lam95_max"] = max(s["lamcap@95"] for s in specs.values())
    out["lam95_mean"] = statistics.mean(s["lamcap@95"] for s in specs.values())
    out["tiles"] = statistics.mean(s["tiles"] for s in specs.values())
    curves = {l: (s["curve_b"], s["curve_lam"]) for l, s in specs.items() if s.get("curve_b")}
    if curves:
        nk = sp.network_knee(specs)
        if nk:
            knee, grid, tots, lams = nk
            out["skip_lknee"] = knee
            for lv in (0.97, 0.95, 0.90):
                if lv in grid:
                    out[f"Lstar@{int(lv * 100)}"] = lams[grid.index(lv)]
            for thr in LAM_THRESHOLDS:                                   # sensitivity only (a free constant)
                out[f"skip_lam{thr:g}"] = next((g for g, v in zip(grid, lams) if v <= thr + 1e-12), grid[-1])
    return out


def signal_rows(data):
    """Per item: probe (SDAR / LLaDA) or canvas-1 Call-1 (DG, ``fix@95`` log) signals vs the lossless oracle."""
    out = []
    for (model, cohort), arms in sorted(data.items()):
        for idx in sorted(arms.get("fix@95", {})):
            t, lab = oracle(arms, idx)
            if model == "dg":
                s95 = _shard(model, cohort, "fixat95", idx)
                specs = call1_specs(s95) if s95 else {}
                src = "call1"
            else:
                pr = _shard(model, cohort, "probe", idx)
                specs = {int(k): v for k, v in pr["specs"].items()} if pr else {}
                src = "probe"
            sig = request_signals(specs)
            if not sig:
                continue
            ak = arms.get("allkept_fa4", {}).get(idx)
            f95 = arms["fix@95"][idx]
            out.append(dict(model=model, cohort=cohort, ctx_len=CONTEXT.get(cohort), idx=idx, source=src,
                            family=f95.get("family"), oracle_skip=t, oracle=lab,
                            fix95_drop=(score(ak) - score(f95)) if ak else None, **sig))
    return out


def simulate_rule(data, sig_rows, rule, alpha=1.0):
    """Offline request-level rule: per item the sparsest fixed tier whose skip <= the rule's implied skip (budget x
    ``alpha``); below 0.80 -> fix@80. Returns per-item (score, EffKV/canvas, chosen tier)."""
    out = []
    for s in sig_rows:
        arms = data[(s["model"], s["cohort"])]
        if s.get(f"skip_{rule}") is None:
            continue
        sk = 1 - alpha * (1 - s[f"skip_{rule}"]) if alpha != 1.0 else s[f"skip_{rule}"]
        tiers = ladder(arms)
        if not tiers:
            continue
        tier = next((t for t in tiers if t <= sk + 1e-9), tiers[-1])
        r = arms.get(FIX[tier], {}).get(s["idx"])
        if r is None:
            continue
        out.append(dict(model=s["model"], cohort=s["cohort"], idx=s["idx"], tier=tier, score=score(r), ekc=ekc(r)))
    return out


def _cohort_policy(arms, policy_items):
    """Per item (score, EffKV/canvas) of a policy given as ``{idx: rec}``; items need all-kept and fix@95."""
    ak, f95 = arms.get("allkept_fa4", {}), arms.get("fix@95", {})
    return [(i, score(r) - score(ak[i]), ekc(r), ekc(f95[i]), ekc_noprobe(r)) for i, r in policy_items.items()
            if i in ak and i in f95 and ekc(r) is not None and ekc(f95[i])]


def mixed_pareto(data, sig_rows=None, draws=2000, seed=20261220, cells=None):
    """Mixed-regime workload: every (model, cohort) cell with all-kept and fix@95 has equal weight. Per policy and
    cell: mean accuracy change vs all-kept (points) and work ratio sum EffKV/canvas / sum EffKV/canvas(fix@95) over
    the cell's items; pooled = mean over cells. 95% CI by item bootstrap stratified by cell. Policies: fixed tiers and
    live arms present in every cell, the per-item oracle, and offline rule simulations (``sim:<rule>``)."""
    import random
    cells = cells or sorted(k for k, a in data.items() if "allkept_fa4" in a and "fix@95" in a)
    sims = defaultdict(lambda: defaultdict(dict))
    for rule in [k[5:] for k in (sig_rows[0] if sig_rows else {}) if k.startswith("skip_")]:
        for r in simulate_rule(data, sig_rows, rule):
            rec = data[(r["model"], r["cohort"])][FIX[r["tier"]]][r["idx"]]
            sims[f"sim:{rule}"][(r["model"], r["cohort"])][r["idx"]] = rec
    for key in cells:
        arms = data[key]
        for i in arms["allkept_fa4"]:
            t, lab = oracle(arms, i)
            if lab and lab != "below_ladder":
                sims["oracle"][key][i] = arms[lab][i]
            elif lab == "below_ladder":
                sims["oracle"][key][i] = arms["allkept_fa4"][i]
    policies = {}
    for name in sorted({a for k in cells for a in data[k]}):
        if all(name in data[k] for k in cells):
            policies[name] = {k: data[k][name] for k in cells}
    for name, per in sims.items():
        if all(k in per for k in cells):
            policies[name] = dict(per)
    rng = random.Random(seed)
    rows = []
    for name, per in policies.items():
        items = {k: _cohort_policy(data[k], per[k]) for k in cells}
        if any(not v for v in items.values()):
            continue

        def stat(sample):
            acc = statistics.mean(statistics.mean(x[1] for x in v) for v in sample.values())
            work = statistics.mean(sum(x[2] for x in v) / sum(x[3] for x in v) for v in sample.values())
            return acc, work
        acc, work = stat(items)
        boots = [stat({k: [rng.choice(v) for _ in v] for k, v in items.items()}) for _ in range(draws)]
        a_s, w_s = sorted(b[0] for b in boots), sorted(b[1] for b in boots)
        lo, hi = int(0.025 * draws), int(0.975 * draws) - 1
        rows.append(dict(policy=name, cells=len(cells), items=sum(len(v) for v in items.values()),
                         d_acc_vs_allkept=acc, d_acc_lo=a_s[lo], d_acc_hi=a_s[hi], work_vs_fix95=work,
                         work_lo=w_s[lo], work_hi=w_s[hi],
                         work_noprobe_vs_fix95=statistics.mean(sum(x[4] for x in v) / sum(x[3] for x in v)
                                                               for v in items.values()),
                         worst_cell_d_acc=min(statistics.mean(x[1] for x in v) for v in items.values())))
    return sorted(rows, key=lambda r: r["work_vs_fix95"])


FIXED_ARMS = ("allkept_fa4",) + tuple(FIX.values())
FID_KEYS = ("spearman_lamcap@95", "pearson_lamcap@95", "ratio_lamcap@95", "spearman_ess_r2_wmean",
            "ratio_ess_r2_wmean", "lam_uniform@95", "lam_probe@95", "lam_call1@95", "captured@95",
            "alloc_spearman@95", "captured@97", "c2_captured_call1@95", "c2_captured_probe@95")


def _median_table(rows, keys, by=("model", "cohort")):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in by)].append(r)
    out = []
    for key, rr in sorted(groups.items()):
        row = dict(zip(by, key), n=len(rr))
        for k in keys:
            v = [r[k] for r in rr if r.get(k) is not None]
            row[f"{k}_median"] = statistics.median(v) if v else None
        out.append(row)
    return out


def signal_summary(sig):
    """Per (model, cohort) and pooled: mean oracle skip, each rule's mean implied skip, the per-item Spearman with the
    oracle, the share of items where the rule is not sparser than the oracle ('safe'), and the cohort-level
    rank agreement (do rules order the cells like the oracle does?)."""
    rules = [k[5:] for k in (sig[0] if sig else {}) if k.startswith("skip_")]
    out = []
    lab = [r for r in sig if r["oracle_skip"] is not None]
    groups = defaultdict(list)
    for r in lab:
        groups[(r["model"], r["cohort"])].append(r)
    groups[("pooled", "all")] = lab
    cell_or, cell_rule = {}, defaultdict(dict)
    for key, rr in sorted(groups.items()):
        row = dict(model=key[0], cohort=key[1], n=len(rr), oracle_mean_skip=statistics.mean(r["oracle_skip"] for r in rr))
        for rule in rules:
            v = [r[f"skip_{rule}"] for r in rr if r.get(f"skip_{rule}") is not None]
            if not v:
                continue
            row[f"{rule}_mean_skip"] = statistics.mean(v)
            row[f"{rule}_spearman"] = c.spearman([r[f"skip_{rule}"] for r in rr if r.get(f"skip_{rule}") is not None],
                                                 [r["oracle_skip"] for r in rr if r.get(f"skip_{rule}") is not None])
            row[f"{rule}_safe_share"] = statistics.mean(
                float(r[f"skip_{rule}"] <= r["oracle_skip"] + 1e-9) for r in rr if r.get(f"skip_{rule}") is not None)
            if key[0] != "pooled":
                cell_rule[rule][key] = row[f"{rule}_mean_skip"]
        if key[0] != "pooled":
            cell_or[key] = row["oracle_mean_skip"]
        out.append(row)
    cells = sorted(cell_or)
    agree = dict(model="pooled", cohort="cell_rank_agreement", n=len(cells))
    for rule in rules:
        if len(cells) >= 3 and all(k in cell_rule[rule] for k in cells):
            agree[f"{rule}_spearman"] = c.spearman([cell_rule[rule][k] for k in cells], [cell_or[k] for k in cells])
    out.append(agree)
    return out


def write_tables(final=None, roots=None):
    """All CPU tables of the final report (Stage 1 audit + Stage 2 wave tables)."""
    final = Path(final or c.FINAL)
    data, parity = merged(roots)
    cells = cell_rows(data)
    orc = {(r["model"], r["cohort"]): r for r in oracle_rows(data)}
    s1 = []
    for r in cells:
        if r["arm"] in FIXED_ARMS and r["group"] == "all":
            o = orc.get((r["model"], r["cohort"]), {})
            s1.append(dict(r, cell_fix95_lossless_share=o.get("fix95_lossless_share"),
                           cell_oracle_mean_skip=o.get("oracle_mean_skip")))
    c.write_csv(final / "stage1_mixed_regime_audit.csv", s1)
    c.write_csv(final / "stage1_oracle.csv", list(orc.values()))
    fid = fidelity_rows(data)
    prof = profile_rows(data, "hmmx@95:c2") + profile_rows(data, "hmmx@95:c2:call1")
    c.write_csv(final / "stage1_prefill_fidelity_items.csv", fid)
    c.write_csv(final / "stage1_layer_profile_items.csv", prof)
    fsum = _median_table(fid, FID_KEYS)
    psum = _median_table(prof, ("lam_uniform", "lam_own", "lam_loo_profile", "lam_call1_oracle", "captured_own",
                                "captured_loo_profile"), by=("model", "cohort", "arm"))
    c.write_csv(final / "stage1_prefill_fidelity.csv", [dict(r, table="probe_vs_call1") for r in fsum]
                + [dict(r, table="layer_profile_loo") for r in psum])
    sig = signal_rows(data)
    c.write_csv(final / "stage1_signal_items.csv", sig)
    c.write_csv(final / "stage1_auto_signal_audit.csv", signal_summary(sig))
    s2 = [r for r in cells if r["arm"] not in FIXED_ARMS or r["arm"] in ("fix@95", "fix@97", "allkept_fa4")]
    c.write_csv(final / "stage2_hmmx_and_auto.csv", s2)
    base = sorted(k for k, a in data.items() if "allkept_fa4" in a and "fix@95" in a)
    scopes = {"all": base, "sdar_llada": [k for k in base if k[0] != "dg"]}
    scopes.update({m: [k for k in base if k[0] == m] for m in sorted({k[0] for k in base})})
    par = [dict(r, scope=name) for name, cl in scopes.items() if cl for r in mixed_pareto(data, sig, cells=cl)]
    c.write_csv(final / "stage2_mixed_pareto.csv", par)
    c.write_csv(final / "stage2_pooled_contrasts.csv", pooled_contrasts(data))
    return dict(parity=parity, cells=len(cells), fidelity=len(fid), profile=len(prof), signals=len(sig),
                pareto=len(par))


CONTRASTS = (("hmmx@97:c2", "fix@97"), ("hmmx@97:c2:prof", "fix@97"), ("hmmx@97:c3:prof", "fix@97"),
             ("hmmx@97:c2:prof", "fix@95"), ("hmmx@97:c2", "fix@95"), ("hmmx@95:c2", "fix@95"),
             ("hmmx@95:c2:call1", "fix@95"), ("hmmx@95:c2:prof", "fix@95"), ("hmmx@95:c3:prof", "fix@95"),
             ("hmmx@97:c3:prof", "hmmx@97:c2:prof"), ("hmmx@95:c3:prof", "hmmx@95:c2:prof"),
             ("hmmx@97:c2:prof", "hmmx@97:c2"), ("hmmx@95:c2:prof", "hmmx@95:c2"),
             ("hmmx@97:c2:call1", "fix@97"), ("hmmx@95:c2:prof", "hmmx@95:c2:call1"),
             ("hmmx@97:c2:shuf", "hmmx@97:c2"), ("hmmx@97:c2:shuf", "fix@97"),
             ("hmmx@95:c2:shuf", "hmmx@95:c2"), ("hmmx@95:c2:shuf", "fix@95"),
             ("hmmx@97:c2:call1", "hmmx@97:c2"), ("hmmx@95:c2:call1", "hmmx@95:c2"),
             ("hmmx@97:c3", "hmmx@97:c2"), ("hmmx@97:c3", "fix@97"),
             ("auto:r2:mmx:c2", "fix@95"), ("auto:r2:uni:call1", "fix@95"), ("auto:r2:mmx:c2:call1", "fix@95"),
             ("fix@97", "fix@95"), ("fix@95", "allkept_fa4"), ("fix@97", "allkept_fa4"))


def pooled_contrasts(data, contrasts=CONTRASTS, draws=4000, seed=20261220, scopes=None):
    """Paired item-level contrast ``arm - ref`` (score points) pooled over cells with equal cell weight; CI by
    cell-stratified item bootstrap; plus the work ratio sum EffKV/canvas(arm) / sum EffKV/canvas(ref) (both sides with,
    and both sides without, the probe charge) and the per-cell deltas."""
    import random
    out = []
    for arm, ref in contrasts:
        cells = {k: v for k, v in data.items() if arm in v and ref in v}
        groups = {"all": list(cells)}
        groups.update({m: [k for k in cells if k[0] == m] for m in sorted({k[0] for k in cells})})
        for scope, keys in groups.items():
            items = {}
            for k in keys:
                a, b = data[k][arm], data[k][ref]
                common = sorted(set(a) & set(b))
                if common:
                    items[k] = [(score(a[i]) - score(b[i]), ekc(a[i]), ekc_noprobe(a[i]), ekc(b[i]),
                                 ekc_noprobe(b[i])) for i in common]
            if not items:
                continue

            def stat(sm):
                return statistics.mean(statistics.mean(x[0] for x in v) for v in sm.values())
            rng = random.Random(seed)
            est = stat(items)
            boots = sorted(stat({k: [rng.choice(v) for _ in v] for k, v in items.items()}) for _ in range(draws))
            wr = [sum(x[1] for x in v if x[1] is not None) / max(1e-12, sum(x[3] for x in v if x[3] is not None))
                  for v in items.values()]
            wn = [sum(x[2] for x in v if x[2] is not None) / max(1e-12, sum(x[4] for x in v if x[4] is not None))
                  for v in items.values()]                          # both sides without the probe charge
            out.append(dict(arm=arm, ref=ref, scope=scope, cells=len(items), items=sum(len(v) for v in items.values()),
                            delta=est, ci_lo=boots[int(0.025 * draws)], ci_hi=boots[int(0.975 * draws) - 1],
                            cells_positive=sum(statistics.mean(x[0] for x in v) > 0 for v in items.values()),
                            cells_negative=sum(statistics.mean(x[0] for x in v) < 0 for v in items.values()),
                            wins=sum(x[0] > 0 for v in items.values() for x in v),
                            losses=sum(x[0] < 0 for v in items.values() for x in v),
                            work_ratio=statistics.mean(wr), work_ratio_noprobe=statistics.mean(wn),
                            per_cell=json.dumps({f"{k[0]}_{k[1]}": round(statistics.mean(x[0] for x in v), 2)
                                                 for k, v in sorted(items.items())})))
    return out


def write_stage1(final=None):
    return write_tables(final, (c.STAGE1,))


if __name__ == "__main__":
    print(json.dumps(write_stage1(), indent=1))
