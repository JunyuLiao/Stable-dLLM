"""Gate 2I (D-092) CPU analysis: Stage 2 dev table and candidate lock, refresh-trace export, Stage 3 joined
confirmation table with paired intervals, and Stage 4 decode-time composition from exact call counts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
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
def stage2_cells(root):
    cells = defaultdict(dict)                                        # (model, cohort) -> arm -> {key: rec}
    for m in MODELS:
        for co in c.DEV_COHORTS[m]:
            d = Path(root) / f"{m}_{co}"
            d = d / "audit" if m == "dg" else d
            for f in sorted(d.glob("*/records.jsonl")):
                recs = load(f)
                arm = next(iter(recs.values()))["arm"]
                if arm != "fix@95":
                    cells[(m, co)][arm] = recs
            for arm in ("allkept_fa4", "fix@95"):
                cells[(m, co)][arm] = load(c.GATE2H / f"phase2_wavea/attempt001/{m}_{co}/{arm_dir(arm)}/records.jsonl")
    old = "a2:carry:a1_std_mmean_1.35:min_t=2:cool=2"                # Gate 2H scorer before the correction
    for co in c.DEV_COHORTS["dg"]:
        cells[("dg", co)]["gate2h_old_scorer"] = load(
            c.GATE2H / f"phase2_waveb/attempt001/dg_{co}/{arm_dir(old)}/records.jsonl")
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
    root_key = c.run_key(args.root)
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
                tr = shard_traces(root_key, f"{m}_{co}", arm, "audit" if m == "dg" else None)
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
    a = s.add_parser("traces")
    a.add_argument("--root", required=True)
    a.add_argument("--panels", nargs="+", required=True)
    a.add_argument("--arms", nargs="+", required=True)
    a.add_argument("--name", required=True)
    args = p.parse_args(argv)
    dict(stage2=cmd_stage2, lock=cmd_lock, traces=cmd_traces)[args.cmd](args)


if __name__ == "__main__":
    main()
