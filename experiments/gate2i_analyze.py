"""Gate 2I (D-092) CPU analysis: Stage 2 dev table and candidate lock, refresh-trace export, Stage 3 joined
confirmation table with paired intervals, and Stage 4 decode-time composition from exact call counts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2i_common as c  # noqa: E402
from experiments import gate2i_policy as gp  # noqa: E402
from experiments.gate2h_runner import arm_dir  # noqa: E402

MODELS = ("sdar", "llada", "dg")


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def unified(arm):
    """Cross-model name of a Contribution 3 arm: ``r4 | rinf | drift@tau[/cool2]`` after the model's transition."""
    if arm.startswith(("a4b:c2:", "a2:carry:")):
        rest = arm.split(":", 2)[2]
        return rest.replace("a1_std_mmean_", "drift@").replace(":cool=", "/cool")
    return arm


def load(path):
    path = Path(path)
    return {r["item_key"]: r for r in c.load_jsonl(path)} if path.exists() else {}


def is_ruler(name):
    return "ruler" in name


def accuracy(recs, panel):
    if not recs:
        return None
    if not is_ruler(panel):
        return mean(r["score"] for r in recs)
    by = defaultdict(list)
    for r in recs:
        by[r["task"]].append(r["score"])
    return mean(mean(v) for v in by.values())


def paired(a, b, panel, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED):
    """Paired item bootstrap of the panel metric difference; RULER resamples items within task."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    d = np.array([a[k]["score"] - b[k]["score"] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    if is_ruler(panel):
        groups = defaultdict(list)
        for i, k in enumerate(keys):
            groups[a[k]["task"]].append(i)
        parts = [d[np.array(g)] for g in groups.values()]
        boot = np.mean([p[rng.integers(0, len(p), (draws, len(p)))].mean(1) for p in parts], axis=0)
        point = float(np.mean([p.mean() for p in parts]))
    else:
        boot, point = d[rng.integers(0, len(d), (draws, len(d)))].mean(1), float(d.mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=len(keys), delta=point, lo=float(lo), hi=float(hi), boot=boot,
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()))


# ================================================================================================ step-cost model
def read_rows(path):
    with open(path) as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


class StepCost:
    """Stage 1 step costs (ms) of one geometry. Drift steps use ``check + a * layers firing + b * KV heads firing``
    fitted to the measured activity sweep (dev projection only; Stage 4 replays recorded activity instead)."""

    def __init__(self, rows, model, config):
        self.model, self.pre = model, "attn" if model == "dg" else "step"
        sel = [r for r in rows if r["config"] == config]
        self.p = next(r for r in sel if r["row_type"] == "primitives")
        sweep = next(r for r in sel if r["row_type"] == "activity_sweep")
        batch, nkv = int(self.p["batch"]), dict(sdar=8, llada=4, dg=2)[model]
        X, y = [], []
        for k, v in sweep.items():
            if not k.startswith(f"{self.pre}_drift|") or v == "":
                continue
            name = k.split("|")[1][:-3]
            if name.startswith("spread"):
                f = float(name[6:])
                X.append([1, float(f > 0), f])
            elif name.startswith("layers"):
                f = float(name[6:])
                X.append([1, f, f])
            else:
                r, b = name[5:].split("of")
                X.append([1, int(r) / int(b), int(r) / int(b)])
            y.append(v)
        self.coef = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
        self.fit_err = float(np.abs(np.array(X) @ self.coef - np.array(y)).max() / np.mean(y))
        self.batch, self.nkv = batch, nkv

    def ms(self, name):
        return self.p[f"{self.pre}_{name}_ms"]

    def drift(self, f_layer, f_kv):
        return float(self.coef @ np.array([1., f_layer, f_kv]))

    def commit(self, fused):
        if self.model == "dg":
            return self.p["attn_dense_ms"] + self.p["commit_fp8_ms"]
        return (self.p["step_fused_ms"] if fused else self.p["step_dense_ms"] - self.p["lmhead_ms"]) + \
            self.p["commit_fp8_ms"]

    def decode(self, arm, trace, C):
        """Decode milliseconds of one recorded request (compact trace) under this geometry."""
        spec = gp.parse(arm)
        fused = spec.s0_mode == "dense_c2"
        w = (C - 1) * (self.commit(fused) + (self.p["commit_kstd_ms"] if spec.use_a1_after else 0.))
        for cv, call, *codes in trace:
            act = gp.action(spec, cv, call)
            if act == "dense":
                continue                                             # inside the fused commit step
            if act == "drift":
                fl = sum(x > 0 for x in codes) / len(codes)
                fk = sum(bin(x).count("1") for x in codes if x > 0) / (len(codes) * self.nkv)
                w += self.drift(fl, fk)
            else:
                w += self.ms({"held": "held", "carry": "held",
                              "full": "anchor" if spec.use_a1_after else "ref"}[act])
        return w


# ================================================================================================ Stage 2
def stage2_root(root, model):
    return c.STAGE2_DG if model == "dg" else Path(root)


def stage2_cells(root):
    cells = defaultdict(dict)                                        # (model, cohort) -> arm -> {key: rec}
    for m in MODELS:
        for co in c.DEV_COHORTS[m]:
            d = stage2_root(root, m) / f"{m}_{co}"
            d = d / "audit" if m == "dg" else d
            for f in sorted(d.glob("*/records.jsonl")):
                recs = load(f)
                arm = next(iter(recs.values()))["arm"]
                if arm != "fix@95":
                    cells[(m, co)][arm] = recs
            for arm in ("allkept_fa4", "fix@95"):
                ref = c.DG_DEV_REFERENCE[co] if m == "dg" else c.GATE2H / f"phase2_wavea/attempt001/{m}_{co}"
                cells[(m, co)][arm] = load(ref / f"{arm_dir(arm)}/records.jsonl")
    # all-kept of this DG build on lbv2: the same 24 items inside the Gate 2S-4 panel (joined by position)
    by_idx = {r["idx"]: r for r in reference_arms("dg_lbv2_strat60")["allkept_fa4"].values()}
    cells[("dg", "lbv2")]["allkept_fa4"] = {k: dict(by_idx[r["idx"]], item_key=k)
                                            for k, r in cells[("dg", "lbv2")]["fix@95"].items()}
    return cells


def shard_traces(root_key, sub, arm, phase=None):
    d = c.PRIVATE / "shards" / root_key / sub
    d = (d / phase if phase else d) / arm_dir(arm)
    out = {}
    for f in sorted(d.glob("item_*.json")):
        s = c.read(f)
        out[s["public"]["item_key"]] = (s["trace"], s["public"]["C"])
    return out


STAGE2_COST = {"sdar": "8x32768", "llada": "8x32768", "dg": "1x65536"}


def cmd_stage2(args):
    cells = stage2_cells(args.root)
    costs = {m: StepCost(read_rows(c.STAGE1 / f"timing/stage1_{m}.csv"), m, STAGE2_COST[m]) for m in MODELS}
    rows, acc, proj = [], defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for (m, co), arms in cells.items():
        fix, allk = arms["fix@95"], arms["allkept_fa4"]
        r4 = arms.get("a4b:c2:r4" if m != "dg" else "a2:carry:r4", {})
        for arm, recs in arms.items():
            if not recs:
                continue
            rs, u = list(recs.values()), unified(arm)
            a = accuracy(rs, co)
            acc[u][(m, co)] = a
            row = dict(model=m, cohort=co, arm=arm, unified=u, n=len(rs), planned=c.DEV_ITEMS[m][c.DEV_COHORTS[m].index(co)],
                       accuracy=round(a, 3), C=round(mean(r["C"] for r in rs), 3), N=round(mean(r["N"] for r in rs), 3),
                       N_over_C=round(sum(r["N"] for r in rs) / sum(r["C"] for r in rs), 3),
                       f_layer_refresh=mean(r.get("f_layer_refresh") for r in rs),
                       f_kv_full=mean(r.get("f_kv_full") for r in rs), effkv_per_call=mean(r.get("effkv_per_call") for r in rs))
            for tag, ref in (("fix95", fix), ("allkept", allk), ("r4", r4)):
                p = paired(recs, ref, co) if ref and ref is not recs else None
                if p:
                    row.update({f"d_{tag}": round(p["delta"], 3), f"d_{tag}_lo": round(p["lo"], 3),
                                f"d_{tag}_hi": round(p["hi"], 3)})
            if arm.startswith(("a4b", "a2")):
                tr = shard_traces(c.run_key(stage2_root(args.root, m)), f"{m}_{co}", arm, "audit" if m == "dg" else None)
                w = [costs[m].decode(arm, t, C) for t, C in tr.values()]
                row["projected_decode_ms"] = round(mean(w), 2)
                proj[u][m].append(mean(w))
            rows.append(row)
    summ = []
    for u in sorted(acc):
        ms = {m: mean(acc[u].get((m, co)) for co in c.DEV_COHORTS[m]) if all(
            (m, co) in acc[u] for co in c.DEV_COHORTS[m]) else None for m in MODELS}
        full = all(v is not None for v in ms.values())
        ratio = {m: mean(np.array(proj[u][m]) / np.array(proj["r4"][m])) for m in MODELS
                 if len(proj[u][m]) == len(c.DEV_COHORTS[m]) == len(proj["r4"][m])}
        summ.append(dict(unified=u, **{f"{m}_mean": ms[m] for m in MODELS},
                         all10=mean(acc[u].values()) if full else None, **{f"{m}_cost_vs_r4": ratio.get(m) for m in MODELS},
                         cost_vs_r4=float(np.exp(np.mean(np.log(list(ratio.values()))))) if len(ratio) == 3 else None))
    out = c.STAGE2 / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    c.write_csv(out / "stage2_cells.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    c.write_public(out / "stage2_summary.json", dict(gate="2I", utc=c.utc(), summary=summ, cost_model={
        m: dict(config=STAGE2_COST[m], coef=[round(float(x), 5) for x in k.coef], max_rel_fit_error=round(k.fit_err, 4))
        for m, k in costs.items()}))
    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
    for r in rows:
        print(f"{r['model']:5} {r['cohort']:8} {r['unified']:18} n={r['n']:3} acc={r['accuracy']:6.2f} N={r['N']:7.1f} "
              f"C={r['C']:5.2f} fL={f(r['f_layer_refresh'], 3)} fKV={f(r['f_kv_full'], 3)} dr4={r.get('d_r4', '')} "
              f"dfix={r.get('d_fix95', '')} W={r.get('projected_decode_ms', '')}")
    for s in summ:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    return summ


def apply_lock_rule(summ):
    """The pre-registered Stage 2 rule on the summary table; returns (choice, reasons)."""
    S = {s["unified"]: s for s in summ if s["all10"] is not None}
    r4, why = S["r4"], []
    drift = {u: s for u, s in S.items() if u.startswith("drift@")}
    one = {u: s for u, s in drift.items() if "/cool" not in u}
    best = max(s["all10"] for s in one.values())
    tied = [u for u, s in one.items() if s["all10"] >= best - 1.0]
    pick = min(tied, key=lambda u: one[u]["cost_vs_r4"])
    why.append(f"best cooldown-1 ALL-10 {best:.2f}; within 1.0 pt: {sorted(tied)}; cheapest: {pick}")
    for u, s in drift.items():
        if "/cool" in u:
            g = s["all10"] - drift[pick]["all10"]
            cheaper = 1 - s["cost_vs_r4"] / drift[pick]["cost_vs_r4"]
            if g > 1.0 or (cheaper >= .03 and g >= -.5):
                why.append(f"{u} replaces {pick}: accuracy {g:+.2f} pt, cost {-100 * cheaper:+.1f}%")
                pick = u
            else:
                why.append(f"{u} not adopted: accuracy {g:+.2f} pt, cost {-100 * cheaper:+.1f}%")
    d = drift[pick]
    gap = d["all10"] - r4["all10"]
    models = {m: d[f"{m}_mean"] - r4[f"{m}_mean"] for m in MODELS}
    cost = d["cost_vs_r4"]
    a, b = gap >= -.5, min(models.values()) >= -2.0
    k = cost <= 1.0 and (cost < .99 or gap > 1.0) or (cost <= 1.01 and gap > 1.0)
    why.append(f"{pick} vs r4: ALL-10 {gap:+.2f} pt (need >= -0.5: {a}); per model "
               f"{ {m: round(v, 2) for m, v in models.items()} } (need >= -2.0: {b}); cost ratio {cost:.3f} (cost rule: {k})")
    return (pick if a and b and k else "r4"), pick, why


def arm_of(u, model):
    pre = "a2:carry:" if model == "dg" else "a4b:c2:"
    return pre + u.replace("drift@", "a1_std_mmean_").replace("/cool", ":cool=")


def cmd_lock(args):
    if c.STAGE2_LOCK.exists():
        raise SystemExit("Stage 2 lock already written")
    s = c.read(c.STAGE2 / "analysis/stage2_summary.json")
    choice, best_drift, why = apply_lock_rule(s["summary"])
    ablation = best_drift if choice == "r4" else "r4"
    c.write_public(c.STAGE2_LOCK, dict(
        gate="2I", status="locked", utc=c.utc(), c3_unified=choice, ablation=ablation, reasons=why,
        arms={m: dict(candidate=arm_of(choice, m), ablation=arm_of(ablation, m)) for m in MODELS},
        one_threshold_for_all_models=True, summary=s["summary"], unseen_panels_opened_before_lock=0, **c.git_identity()))
    print(json.dumps(dict(choice=choice, ablation=ablation, why=why), indent=1))


def cmd_anchor(args):
    """Early drift triggers after anchoring at the all-mask Step 0 (block 1) versus at Step 1 (blocks >= 2)."""
    nkv, rows, rng = dict(sdar=8, llada=4, dg=2), [], np.random.default_rng(c.BOOT_SEED)
    for m in MODELS:
        for u in ("drift@1.20", "drift@1.35", "drift@1.50"):
            arm, first, later = arm_of(u, m), dict(step0=[], step1=[]), []
            for co in c.DEV_COHORTS[m]:
                tr = shard_traces(c.run_key(stage2_root(args.root, m)), f"{m}_{co}", arm, "audit" if m == "dg" else None)
                for t, _ in tr.values():
                    f, l = dict(step0=[], step1=[]), []
                    for cv, call, *codes in t:
                        if any(x < 0 for x in codes):
                            continue
                        r = sum(bin(x).count("1") for x in codes) / (len(codes) * nkv[m])
                        if cv == 1 and call == 2:
                            f["step0"].append(r)
                        elif cv >= 2 and call == 3:
                            f["step1"].append(r)
                        elif call > 3:
                            l.append(r)
                    for k, v in f.items():
                        first[k] += [mean(v)] if v else []
                    later += [mean(l)] if l else []
            row = dict(model=m, setting=u)
            for k, v in first.items():
                v = np.array(v)
                q = np.quantile(v[rng.integers(0, len(v), (4000, len(v)))].mean(1), [.025, .975])
                row.update({f"{k}_anchor_n": len(v), f"{k}_anchor_rate": round(float(v.mean()), 4),
                            f"{k}_lo": round(float(q[0]), 4), f"{k}_hi": round(float(q[1]), 4)})
            rows.append(dict(row, later_checks_rate=round(mean(later), 4)))
    c.write_csv(c.STAGE2 / "analysis/first_check_trigger_rates.csv", rows)
    for r in rows:
        print(r)


def cmd_sensitivity(args):
    """Drift / r4 decode-cost ratio under three readings of the Stage 1 activity sweep and every Stage 1 geometry."""
    rows, geoms = [], {"sdar": ["1x32768", "4x32768", "8x32768"], "llada": ["8x32768", "4x131072"],
                       "dg": ["1x65536", "1x131072"]}

    def total(m, k, u):
        arm = arm_of(u, m)
        return np.array([mean(k.decode(arm, t, C) for t, C in shard_traces(
            c.run_key(stage2_root(args.root, m)), f"{m}_{co}", arm, "audit" if m == "dg" else None).values())
            for co in c.DEV_COHORTS[m]])
    for m, gs in geoms.items():
        src = read_rows(c.STAGE1 / f"timing/stage1_{m}.csv")
        pre = "attn" if m == "dg" else "step"
        for g in gs:
            sw = next(r for r in src if r["config"] == g and r["row_type"] == "activity_sweep")
            pts = {k.split("|")[1][:-3]: v for k, v in sw.items() if k.startswith(f"{pre}_drift|") and v != ""}
            b0, X, y = pts["spread0"], [], []
            for n, v in pts.items():
                if n == "spread0":
                    continue
                f = float(n[6:]) if n[:5] != "whole" else int(n[5:].split("of")[0]) / int(n.split("of")[1])
                X.append((1., f) if n.startswith("spread") else (f, f))
                y.append(v - b0)
            co = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
            slope = (pts["layers0.25"] - b0) / .25 if "layers0.25" in pts else pts["spread0.5"] - b0
            for mode, fn in (("fit_used_by_lock_rule", None), ("idle_step_pinned_to_measurement",
                             lambda fl, fk: b0 + co[0] * fl + co[1] * fk), ("cheapest_reading", lambda fl, fk: b0 + slope * fl)):
                k = StepCost(src, m, g)
                if fn is not None:
                    k.drift = fn
                r4 = total(m, k, "r4")
                for u in ("drift@1.35/cool2", "drift@1.35", "drift@1.50"):
                    rows.append(dict(model=m, config=g, reading=mode, setting=u, lock_geometry=g == STAGE2_COST[m],
                                     cost_vs_r4=round(float((total(m, k, u) / r4).mean()), 4)))
    for mode in dict.fromkeys(r["reading"] for r in rows):
        for u in ("drift@1.35/cool2", "drift@1.35", "drift@1.50"):
            v = [r["cost_vs_r4"] for r in rows if r["reading"] == mode and r["setting"] == u and r["lock_geometry"]]
            rows.append(dict(model="all3", config="lock geometries", reading=mode, setting=u, lock_geometry=True,
                             cost_vs_r4=round(float(np.exp(np.mean(np.log(v)))), 4)))
    c.write_csv(c.STAGE2 / "analysis/lock_cost_sensitivity.csv", rows)
    for r in rows[-9:]:
        print(r)


# ================================================================================================ Stage 3
B32_REF = {                                                          # panel -> directories holding baseline arms
    "sdar_lbv2": [c.GATE2A1 / "stage1_sdar/attempt001", c.GATE2S1 / "stage2_longbenchv2/attempt001/sdar_lbv2"],
    "llada_lbv2_unseen108": [c.GATE2A1 / "stage2_llada/attempt001/unseen108"],
    "llada_lbv2_strat100": [c.GATE2A1 / "stage2_llada/attempt001/seen395",
                            c.GATE2S1 / "stage2_longbenchv2/attempt001/llada_lbv2_strat100"],
    "sdar_ruler32k": [c.GATE2A2 / "stage1_sdar_32k/attempt001", c.GATE2S1 / "stage1_ruler/attempt001/sdar_ruler32k"],
    "llada_ruler32k": [c.GATE2A2 / "stage2_llada_32k/attempt001",
                       c.GATE2S1 / "stage1_ruler/attempt001/llada_ruler32k"],
    "llada_ruler128k": [c.GATE2A2 / "stage3_llada_128k/attempt001",
                        c.GATE2S1 / "stage1_ruler/attempt001/llada_ruler128k"],
}
DG_REF = {"dg_gw90k": c.GATE2S2 / "stage3_gw90k/attempt001/dg_gw90k",
          "dg_ruler32k": c.GATE2S2 / "stage1_ruler32k/attempt001/dg_ruler32k",
          "dg_ruler128k": c.GATE2S2 / "stage2_ruler128k/attempt001/dg_ruler128k",
          "dg_lbv2_strat60": c.GATE2S4 / "merged/attempt001/dg_lbv2_strat60"}
DEV_IN_PANEL = {"dg_lbv2_strat60": ("dg", "lbv2"), "llada_lbv2_strat100": ("llada", "lbv2")}
GEO95 = {"geo_2_disc-fast-95", "geo_2_disc-fast_at_95"}


def overlap_keys(dev, panel):
    """Panel keys of the Stage 2 dev items. Item keys are gate-specific, so rows are matched by position and each match
    must be proven by an identical output of the same arm; an empty or partial match is an error, never "no overlap"."""
    by_idx = {r["idx"]: (k, r) for k, r in panel.items()}
    out = {by_idx[r["idx"]][0] for r in dev.values()
           if r["idx"] in by_idx and by_idx[r["idx"]][1]["output_sha256"] == r["output_sha256"]}
    if not dev or len(out) != len(dev):
        raise ValueError(f"dev overlap not proven: {len(out)} of {len(dev)} dev items matched")
    return out


def dev_keys(panel, cand):
    m, cohort = DEV_IN_PANEL[panel]
    arm = next(iter(cand.values()))["arm"]
    root = (c.STAGE2_DG / f"dg_{cohort}/audit") if m == "dg" else c.STAGE2 / f"{m}_{cohort}"
    return overlap_keys(load(root / arm_dir(arm) / "records.jsonl"), cand)


def dg_scores(panel, arm):
    """Per-item scores (item_key -> 0..100) of an earlier DiffusionGemma audit arm."""
    f = (c.GATE2S4 / f"private/scores/audit__{arm}.json" if panel == "dg_lbv2_strat60" else
         c.GATE2S2 / f"private/scores/{panel}__{arm}.json")
    return {k: float(v["score"]) for k, v in c.read(f)["scores"].items()}


def reference_arms(panel):
    """arm directory name -> {item_key: record with a 0..100 ``score``} of every earlier arm on the panel."""
    out = {}
    if c.PANELS[panel]["model"] != "dg":
        for root in B32_REF[panel]:
            for f in sorted(root.glob("*/records.jsonl")):
                recs = load(f)
                for r in recs.values():
                    r.setdefault("score", 100. * r["correct"] if "correct" in r else None)
                out[f.parent.name] = recs
        return out
    for f in sorted((DG_REF[panel] / "audit").glob("*/records.jsonl")):
        recs, sc = load(f), dg_scores(panel, f.parent.name)
        for k, r in recs.items():
            r["score"] = sc[k]
        out[f.parent.name] = recs
    return out


def cmd_stage3(args):
    lock, rows = c.read(c.STAGE2_LOCK), []
    assert lock["status"] == "locked"
    for panel, meta in c.PANELS.items():
        m = meta["model"]
        base = c.STAGE3 / panel / ("audit" if m == "dg" else "")
        new = {next(iter(r.values()))["arm"]: r for r in (load(f) for f in sorted(base.glob("*/records.jsonl"))) if r}
        cand, abl = (new.get(lock["arms"][m][k], {}) for k in ("candidate", "ablation"))
        if not cand:
            continue
        ref = reference_arms(panel)
        full = {k: r for k, r in new.items() if len(r) > 2 or len(cand) <= 2}      # drop the 2-item smoke arms
        task = {k: r.get("task") for k, r in cand.items()}
        arms = {**{("fix@95" if k in GEO95 else k): v for k, v in ref.items()}, **full}
        dense = arms.get("dense_full_fix51994" if m == "dg" else "native_dense")
        keyset = set(cand)
        subsets = {"all": keyset}
        if panel in DEV_IN_PANEL:
            dev = dev_keys(panel, cand)
            subsets.update(exclude_dev=keyset - dev, dev_only=keyset & dev)
        for sub, keys in subsets.items():
            pick = lambda recs: {k: dict(r, task=task[k]) for k, r in recs.items() if k in keys}
            A = {a: pick(r) for a, r in arms.items()}
            for a, recs in A.items():
                if not recs:
                    continue
                rs = list(recs.values())
                role = "candidate" if a == lock["arms"][m]["candidate"] else "ablation" if a == lock["arms"][m]["ablation"] \
                    else "baseline"
                n, cc = sum(r["N"] for r in rs), sum(r["C"] for r in rs)
                row = dict(panel=panel, model=m, label=meta["label"], priority=meta["priority"], subset=sub, arm=a,
                           role=role, source="gate2i" if a in full else "earlier_record", n=len(rs),
                           n_planned=meta["n"], accuracy=round(accuracy(rs, panel), 3), C=round(cc / len(rs), 3),
                           N=round(n / len(rs), 3), N_over_C=round(n / cc, 3), T=round(mean(r["T"] for r in rs), 1),
                           effkv_per_call=mean(r.get("effkv_per_call") for r in rs),
                           f_kv_full=mean(r.get("f_kv_full") for r in rs))
                for tag, b in (("fix95", A.get("fix@95")), ("dense", pick(dense) if dense else None),
                               ("allkept", A.get("allkept_fa4")), ("candidate", pick(cand))):
                    q = paired(recs, b, panel) if b and a != {"fix95": "fix@95", "allkept": "allkept_fa4"}.get(tag) \
                        and not (tag == "candidate" and role == "candidate") else None
                    if q:
                        row.update({f"d_{tag}_n": q["n"], f"d_{tag}": round(q["delta"], 3), f"d_{tag}_lo": round(q["lo"], 3),
                                    f"d_{tag}_hi": round(q["hi"], 3), f"d_{tag}_wl": f"{q['wins']}/{q['losses']}"})
                rows.append(row)
    out = c.STAGE3 / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    c.write_csv(out / "stage3_panels.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    pooled_contrasts(lock, out)
    ci = lambda r, t: f"{r[f'd_{t}']:+.2f} [{r[f'd_{t}_lo']:+.2f}, {r[f'd_{t}_hi']:+.2f}]" if f"d_{t}" in r else "-"
    for r in rows:
        if r["role"] != "baseline" or r["arm"] in ("fix@95", "native_dense", "dense_full_fix51994", "allkept_fa4") or args.all:
            print(f"{r['panel']:21}{r['subset']:12}{r['arm'][:34]:35} n={r['n']:3} acc={r['accuracy']:6.2f} N={r['N']:8.1f} "
                  f"N/C={r['N_over_C']:5.2f} | fix {ci(r, 'fix95')} | dense {ci(r, 'dense')} | cand {ci(r, 'candidate')}")


def pooled_contrasts(lock, out):
    """Equal-panel mean of the paired differences over complete panels (dev items excluded). Descriptive: this pooled
    contrast was not named in the frozen protocol."""
    data = {}
    for panel, meta in c.PANELS.items():
        m = meta["model"]
        base = c.STAGE3 / panel / ("audit" if m == "dg" else "")
        new = {next(iter(r.values()))["arm"]: r for r in (load(f) for f in sorted(base.glob("*/records.jsonl"))) if r}
        cand, abl = (new.get(lock["arms"][m][k], {}) for k in ("candidate", "ablation"))
        if len(cand) != meta["n"] or len(abl) != meta["n"]:
            continue
        ref = reference_arms(panel)
        fix = next((v for k, v in ref.items() if k in GEO95), None) or new["fix@95"]
        dense = ref.get("dense_full_fix51994") or ref["native_dense"]
        keys = set(cand)
        if panel in DEV_IN_PANEL:
            keys -= dev_keys(panel, cand)
        cut = lambda r: {k: v for k, v in r.items() if k in keys}
        data[panel] = dict(candidate=cut(cand), ablation=cut(abl), fix95=cut(fix), dense=cut(dense),
                           allkept=cut(ref["allkept_fa4"]))
    rows, groups = [], {"all_panels": list(data), "without_gw90k": [p for p in data if p != "dg_gw90k"]}
    for m in MODELS:
        groups[f"{m}_panels"] = [p for p in data if c.PANELS[p]["model"] == m]
    for g, panels in groups.items():
        if not panels:
            continue
        for x, y in (("candidate", "fix95"), ("candidate", "ablation"), ("candidate", "dense"), ("ablation", "fix95"),
                     ("ablation", "dense"), ("candidate", "allkept"), ("ablation", "allkept")):
            q = [paired(data[p][x], data[p][y], p, seed=c.BOOT_SEED + i) for i, p in enumerate(panels)]
            boot = np.mean([v["boot"] for v in q], axis=0)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(group=g, panels=len(panels), items=sum(v["n"] for v in q), contrast=f"{x} - {y}",
                             delta=round(float(np.mean([v["delta"] for v in q])), 3), lo=round(float(lo), 3),
                             hi=round(float(hi), 3), status="descriptive, not pre-registered"))
    c.write_csv(out / "stage3_pooled.csv", rows)
    for r in rows:
        print(f"POOLED {r['group']:14} {r['contrast']:24} panels={r['panels']} items={r['items']} "
              f"{r['delta']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]")


def cmd_live(args):
    """GW-90K live batch-1 wall clock: this gate's clean arms paired by item with the Gate 2S-2 clean arms."""
    def med_ratio(a, b, idx):
        return float(np.median(a / b)), np.quantile(np.median((a / b)[idx], axis=1), [.025, .975])
    old = {f.parent.name: load(f) for f in sorted((DG_REF["dg_gw90k"] / "clean").glob("*/records.jsonl"))}
    new = {next(iter(r.values()))["arm"]: r for r in
           (load(f) for f in sorted((c.STAGE3 / "dg_gw90k/clean").glob("*/records.jsonl"))) if r}
    dense, rows, rng = old["dense_full_fix51994"], [], np.random.default_rng(c.BOOT_SEED)
    bridge = {}
    for a in set(new) & set(old):                                    # repeated arms: session drift per request
        ks = sorted(set(new[a]) & set(old[a]))
        same = [k for k in ks if new[a][k]["N"] == old[a][k]["N"]]
        bridge[a] = dict(n=len(ks), same_calls=len(same), W_ratio_new_over_old=round(float(np.median(
            [new[a][k]["W_seconds"] / old[a][k]["W_seconds"] for k in same])), 4) if same else None)
    for src, arms in (("gate2s2", old), ("gate2i", {a: r for a, r in new.items() if a not in old})):
        for a, recs in arms.items():
            ks = sorted(set(recs) & set(dense))
            col = lambda r, f: np.array([r[k][f] for k in ks], float)
            w, wd = col(recs, "W_seconds"), col(dense, "W_seconds")
            idx = rng.integers(0, len(ks), (c.BOOT_DRAWS, len(ks)))
            tot = np.quantile(wd[idx].sum(1) / w[idx].sum(1), [.025, .975])
            med_r, med_ci = med_ratio(wd, w, idx)
            n, cc = col(recs, "N"), col(recs, "C")
            rows.append(dict(panel="dg_gw90k", arm=a, source=src, n=len(ks), W_mean_s=round(w.mean(), 3),
                             S_over_N_ms=round(1e3 * col(recs, "S_seconds").sum() / n.sum(), 3), N_total=int(n.sum()),
                             C_total=int(cc.sum()), N_over_C=round(n.sum() / cc.sum(), 3),
                             total_W_speedup_vs_dense_full=round(wd.sum() / w.sum(), 4), total_lo=round(tot[0], 4),
                             total_hi=round(tot[1], 4), median_item_speedup=round(med_r, 4),
                             median_lo=round(float(med_ci[0]), 4), median_hi=round(float(med_ci[1]), 4),
                             captures=int(col(recs, "captures_inside").sum()), bridge_W_ratio=json.dumps(bridge)
                             if src == "gate2i" else ""))
    out = c.STAGE3 / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    c.write_csv(out / "dg_gw90k_live_w.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    print("bridge", bridge)
    for r in rows:
        print({k: v for k, v in r.items() if k != "bridge_W_ratio"})


# ================================================================================================ Stage 4
STAGE4_PANEL = {"sdar": {"1x32768": "sdar_ruler32k", "4x32768": "sdar_ruler32k", "8x32768": "sdar_ruler32k",
                         "4x65536": "sdar_ruler32k"},
                "llada": {"4x32768": "llada_ruler32k", "8x32768": "llada_ruler32k", "8x65536": "llada_ruler32k",
                          "4x131072": "llada_ruler128k"},
                "dg": {"1x32768": "dg_ruler32k", "1x98304": "dg_gw90k", "1x131072": "dg_ruler128k"}}
SOTA_CELL = {("sdar", "1x32768"), ("sdar", "4x32768"), ("sdar", "8x32768"), ("llada", "4x32768"), ("llada", "8x32768"),
             ("llada", "4x131072")}


def calls_of(rec):
    return rec.get("block_calls") or rec["canvas_calls"]


def fixed_refresh_ms(calls, held, ref, first):
    """Denoising cost of one request whose map is refreshed at calls ``first, first + 4, ...`` of every block."""
    n_ref = sum(len(range(first, n + 1, 4)) for n in calls)
    return n_ref * ref + (sum(calls) - n_ref) * held


def stage4_rows(m, timing):
    """Stage 4 step costs. ``as_run``: the planned back-to-back pass, in which the 700 W board limit pulled some bursts
    below the 1755 MHz lock. ``power_headroom``: the same ops with 150 ms idle before each burst; its drift step is the
    40-pattern as-run mean times the headroom / back-to-back ratio measured on one common set of 10 patterns."""
    rows = read_rows(c.STAGE4 / f"stage4_{m}.csv")
    if timing == "as_run":
        return rows
    gap, base = (read_rows(c.STAGE4.parent / f"clockcheck_{m}_{t}/stage4_{m}.csv") for t in ("gap150", "gap0"))
    pick = lambda R, r: next(x for x in R if (x["config"], x["row_type"], x["arm"]) == (r["config"], r["row_type"], r["arm"]))
    k, out = f"{'attn' if m == 'dg' else 'step'}_drift_mean_ms", [r for r in gap if r["row_type"] == "primitives"]
    for r in rows:
        if r["row_type"] == "recorded_drift":
            out.append(dict(r, **{k: r[k] * pick(gap, r)[k] / pick(base, r)[k]}))
    return out


def cmd_stage4(args):
    lock, out_rows = c.read(c.STAGE2_LOCK), []
    pub = read_rows(c.GATE2S1 / "final_report/attempt001/sota_e2e_h100_latency.csv")
    for timing, m in itertools.product(("power_headroom", "as_run"), MODELS):
        rows, pre = stage4_rows(m, timing), "attn" if m == "dg" else "step"
        for config, panel in STAGE4_PANEL[m].items():
            prim = [r for r in rows if r["config"] == config and r["row_type"] == "primitives"]
            sdir = c.STAGE3 / panel / ("audit" if m == "dg" else "")
            if not prim or not sdir.exists():
                continue
            p, ref = prim[0], reference_arms(panel)
            g = lambda k: p[f"{pre}_{k}_ms"]
            new = {next(iter(r.values()))["arm"]: r for r in (load(x) for x in sorted(sdir.glob("*/records.jsonl"))) if r}
            dense_arm = ref.get("dense_full_fix51994") or ref["native_dense"]
            fix = next((v for k, v in ref.items() if k in GEO95), None) or new["fix@95"]
            cd = g("dense") if m == "dg" else g("dense") - p["lmhead_ms"]          # dense commit forward
            fp8, kstd = p["commit_fp8_ms"], p["commit_kstd_ms"]
            W = {}
            W["dense_std"] = {k: (r["C"] - 1) * cd + r["N"] * g("dense") for k, r in dense_arm.items()}
            if m != "dg":
                W["dense_fused"] = {k: (r["C"] - 1) * g("fused") + (r["N"] - r["C"] + 1) * g("dense")
                                    for k, r in dense_arm.items()}
            W["allkept_fa4"] = {k: (r["C"] - 1) * cd + r["N"] * g("allkept") for k, r in ref["allkept_fa4"].items()}
            W["fix@95"] = {k: (r["C"] - 1) * (cd + fp8) + fixed_refresh_ms(calls_of(r), g("held"), g("ref"), 1)
                           for k, r in fix.items()}
            counts = {"dense_std": dense_arm, "dense_fused": dense_arm, "allkept_fa4": ref["allkept_fa4"], "fix@95": fix}
            for role in ("candidate", "ablation"):
                arm = lock["arms"][m][role]
                recs = new.get(arm)
                if not recs:
                    continue
                spec = gp.parse(arm)
                dr = [r for r in rows if r["config"] == config and r["row_type"] == "recorded_drift" and r["arm"] == arm]
                tr = shard_traces(c.run_key(c.STAGE3), panel, arm, "audit" if m == "dg" else None)
                commit = (g("fused") if spec.s0_mode == "dense_c2" else cd) + fp8 + (kstd if spec.use_a1_after else 0.)
                w = {}
                for k, (t, C) in tr.items():
                    v = (C - 1) * commit
                    for cv, call, *codes in t:
                        act = gp.action(spec, cv, call)
                        v += {"dense": 0., "held": g("held"), "carry": g("held"),
                              "full": g("anchor") if spec.use_a1_after else g("ref"),
                              "drift": dr[0][f"{pre}_drift_mean_ms"] if dr else math.nan}[act]
                    w[k] = v
                W[arm], counts[arm] = w, recs
            if (m, config) in SOTA_CELL:
                for r in pub:
                    if r["model"] == m and r["cell"] == config and r["panel"] == panel and str(r["arm"]).startswith("sota"):
                        recs = ref.get(r["arm"].replace(":", "_").replace("@", "-"))
                        if not recs:
                            continue
                        step = r["step_amortized_ms"] * g("dense") / r["step_dense_ms"]
                        W[r["arm"]] = {k: (x["C"] - 1) * cd + x["N"] * step for k, x in recs.items()}
                        counts[r["arm"]] = recs
            base, rng = W["dense_std"], np.random.default_rng(c.BOOT_SEED)
            for arm, w in W.items():
                keys = sorted(set(w) & set(base) & set(W["fix@95"]))
                a, b, f95 = (np.array([x[k] for k in keys]) for x in (w, base, W["fix@95"]))
                idx = rng.integers(0, len(keys), (4000, len(keys)))
                boot = b[idx].sum(1) / a[idx].sum(1)
                bfix = f95[idx].sum(1) / a[idx].sum(1)
                R = [counts[arm][k] for k in keys]
                out_rows.append(dict(
                    timing=timing, model=m, config=config, panel=panel, arm=arm, n=len(keys), scope="5 GLOBAL attention modules" if
                    m == "dg" else "full model", C=round(mean(r["C"] for r in R), 3), N=round(mean(r["N"] for r in R), 3),
                    N_over_C=round(sum(r["N"] for r in R) / sum(r["C"] for r in R), 3), decode_ms=round(float(a.mean()), 2),
                    ms_per_call=round(float(a.sum() / sum(r["N"] for r in R)), 4),
                    speedup_vs_dense_std=round(float(b.sum() / a.sum()), 4), speedup_lo=round(float(np.quantile(boot, .025)), 4),
                    speedup_hi=round(float(np.quantile(boot, .975)), 4),
                    speedup_vs_fix95=round(float(f95.sum() / a.sum()), 4),
                    vs_fix95_lo=round(float(np.quantile(bfix, .025)), 4), vs_fix95_hi=round(float(np.quantile(bfix, .975)), 4),
                    step_cost_source="Gate 2S-1 published, scaled to this session's dense step" if
                    arm.startswith("sota") else "this session"))
    out = c.STAGE4 / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    c.write_csv(out / "stage4_decode.csv", out_rows)
    for r in out_rows:
        print(f"{r['timing'][:5]:6}{r['model']:5}{r['config']:9}{r['arm'][:34]:35} N/C={r['N_over_C']:6.2f} W={r['decode_ms']:10.1f}ms "
              f"xdense={r['speedup_vs_dense_std']:.3f} [{r['speedup_lo']:.3f},{r['speedup_hi']:.3f}] "
              f"xfix={r['speedup_vs_fix95']:.3f} [{r['vs_fix95_lo']:.3f},{r['vs_fix95_hi']:.3f}]")


# ================================================================================================ traces for Stage 4
def cmd_traces(args):
    """Private JSON ``panel -> arm -> [trace, ...]`` of the drift arms (numeric activity only)."""
    root, out = Path(args.root), {}
    for sub in args.panels:
        d = c.PRIVATE / "shards" / c.run_key(root) / sub
        phase = "audit" if sub.startswith("dg_") else None
        for a in args.arms:
            tr = [t for t, _ in shard_traces(c.run_key(root), sub, a, phase).values()]
            if tr:
                out.setdefault(sub, {})[a] = tr
        assert d.exists(), d
    path = c.private_dir(c.PRIVATE / "traces") / args.name
    c.write_private(path, out)
    print(path.name, {k: {a: len(v) for a, v in x.items()} for k, x in out.items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="cmd", required=True)
    a = s.add_parser("stage2")
    a.add_argument("--root", default=str(c.STAGE2))
    s.add_parser("lock")
    for name in ("anchor", "sensitivity"):
        a = s.add_parser(name)
        a.add_argument("--root", default=str(c.STAGE2))
    s.add_parser("stage4")
    s.add_parser("live")
    a = s.add_parser("stage3")
    a.add_argument("--all", action="store_true")
    a = s.add_parser("traces")
    a.add_argument("--root", required=True)
    a.add_argument("--panels", nargs="+", required=True)
    a.add_argument("--arms", nargs="+", required=True)
    a.add_argument("--name", required=True)
    args = p.parse_args(argv)
    dict(stage2=cmd_stage2, lock=cmd_lock, anchor=cmd_anchor, sensitivity=cmd_sensitivity, stage3=cmd_stage3, stage4=cmd_stage4, live=cmd_live, traces=cmd_traces)[args.cmd](args)


if __name__ == "__main__":
    main()
