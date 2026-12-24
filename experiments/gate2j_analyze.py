"""Gate 2J (D-094) CPU analysis: refresh-period lock, decode-time composition from exact call counts, joined Stage 2
accuracy tables with paired bootstrap intervals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2i_policy as gp  # noqa: E402
from experiments import gate2j_common as c  # noqa: E402
from experiments import gate2j_policy as pol  # noqa: E402
from experiments.gate2h_runner import arm_dir  # noqa: E402

MODELS = ("sdar", "llada", "dg")
LOSS_MAX, GAIN_MIN = 0.3, 0.03


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def load(path):
    return {r["item_key"]: r for r in c.load_jsonl(path)} if Path(path).exists() else {}


# ================================================================================================ composition
def calls(arm, block_calls):
    """Counter of step kinds over one request: ``dense | held | full | carry | fused | commit | commit_fp8``. The last block is never
    committed; ``a4b:c2`` Step 0 passes of blocks >= 2 run inside the fused commit."""
    n, blocks = Counter(), list(block_calls)
    if arm in ("dense_std", "dense_std_opt"):
        return +Counter(dense=sum(blocks), commit=len(blocks) - 1)
    if arm == "allkept_fa4":
        return +Counter(allkept=sum(blocks), commit=len(blocks) - 1)
    if arm == "dense_fused":
        return +Counter(dense=sum(blocks) - (len(blocks) - 1), fused=len(blocks) - 1)
    spec = pol.parse(arm)
    for i, k in enumerate(blocks, 1):
        for t in range(1, k + 1):
            act = gp.action(spec, i, t)
            n["fused" if act == "dense" else act] += 1
    n["commit_fp8"] = 0 if spec.s0_mode == "dense_c2" else len(blocks) - 1
    return +n


def decode_ms(arm, block_calls, cost):
    """Decode milliseconds after prefill: exact call counts x step costs. ``cost``: step kind -> ms."""
    return float(sum(k * cost[name] for name, k in calls(arm, block_calls).items()))


def step_costs(stats, model=None):
    """``(before, after, chosen)`` from one ablation record. ``before`` = the kernels of Gate 2H / 2I; ``after`` = the
    fastest Gate 2J variant of every pass at this geometry (the unmodified kernel stays a candidate, for every arm)."""
    s = {k: v["ms"] for k, v in stats.items()}
    fp8 = s["commit_fp8_pass"]
    before = dict(dense=s["dense_0_before"], commit=s["commit_0_before"], commit_fp8=s["commit_0_before"] + fp8,
                  fused=s["fused_0_before"] + fp8, held=s["held_0_before"], full=s["refresh_0_before"],
                  allkept=s["allkept_0_before"])
    cand = dict(dense=["dense_0_before", "dense_1_native_attention", "dense_2_native_store", "dense_2_varlen_store"],
                commit=["commit_0_before", "commit_1_prune", "commit_2_native_all", "commit_2_varlen_all"],
                commit_fp8=["commit_3_native_fp8", "commit_3_varlen_fp8"],
                fused=["fused_3_native_all", "fused_3_gqa_all", "fused_3_varlen_all"],
                held=["held_0_before", "held_1_store"], full=["refresh_0_before", "refresh_1_store"],
                allkept=["allkept_0_before", "allkept_1_store"])
    chosen = {k: min(v, key=s.get) for k, v in cand.items()}
    return before, {k: s[v] for k, v in chosen.items()}, chosen


# ================================================================================================ refresh period
def period_lock(ref, cands):
    """The pre-registered rule. ``ref`` / each candidate = (model -> accuracy, model -> projected ms)."""
    acc0, ms0 = ref
    rows, passed = {}, []
    for name, (acc, ms) in cands.items():
        loss = {m: acc0[m] - acc[m] for m in acc0}
        gain = {m: 1 - ms[m] / ms0[m] for m in ms0}
        ok = all(v <= LOSS_MAX + 1e-9 for v in loss.values()) and all(v >= GAIN_MIN for v in gain.values())
        rows[name] = dict(accuracy_loss_points=loss, decode_time_cut=gain, passes=ok)
        if ok:
            passed.append((mean(gain.values()), name))
    return dict(locked=max(passed)[1] if passed else "r4", candidates=rows)


def dev_records(model, cohort, period):
    arm = ("a2:carry:" if model == "dg" else "a4b:c2:") + period
    if period == "r4":
        root = c.GATE2I / ("stage2_dev/attempt002" if model == "dg" else "stage2_dev/attempt001")
    else:
        root = c.STAGE1_DEV
    d = root / f"{model}_{cohort}"
    return load((d / "audit" if model == "dg" else d) / arm_dir(arm) / "records.jsonl"), arm


def cohort_score(recs, cohort):
    if "ruler" not in cohort:
        return mean(r["score"] for r in recs)
    by = defaultdict(list)
    for r in recs:
        by[r["task"]].append(r["score"])
    return mean(mean(v) for v in by.values())


def paired(a, b, *, by_task=False, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED):
    """Paired bootstrap of ``mean(a - b)``: items resampled within task; ``by_task`` averages task means equally."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    d, groups = np.array([a[k]["score"] - b[k]["score"] for k in keys], dtype=float), defaultdict(list)
    for i, k in enumerate(keys):
        groups[a[k].get("task") or "all"].append(i)
    rng, n = np.random.default_rng(seed), len(keys)
    boot, point = np.zeros(draws), 0.
    for g in groups.values():
        x = d[np.array(g)]
        w = 1 / len(groups) if by_task else len(x) / n
        boot += w * x[rng.integers(0, len(x), (draws, len(x)))].mean(1)
        point += w * x.mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=n, delta=float(point), lo=float(lo), hi=float(hi), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                ties=int((d == 0).sum()))


def cmd_period(args):
    acc, ms, rows = defaultdict(dict), defaultdict(dict), []
    costs = json.loads(Path(args.costs).read_text())                 # model -> {fused, commit, held, full[, carry]}
    for p in ("r4", "r6", "r8"):
        for m in MODELS:
            cells, w = [], []
            for co in c.DEV_COHORTS[m]:
                recs, arm = dev_records(m, co, p)
                ref, _ = dev_records(m, co, "r4")
                assert set(recs) == set(ref) and recs, (m, co, p, len(recs), len(ref))
                cells.append(cohort_score(recs.values(), co))
                w.append(mean(decode_ms(arm, r["block_calls"], costs[m]) for r in recs.values()))
                d = paired(recs, ref, by_task="ruler" in co)
                rows.append(dict(model=m, cohort=co, period=p, n=len(recs), score=round(cells[-1], 3),
                                 delta_vs_r4=round(d["delta"], 3), lo=round(d["lo"], 3), hi=round(d["hi"], 3),
                                 N_over_C=round(mean(r["N"] / r["C"] for r in recs.values()), 3),
                                 C=round(mean(r["C"] for r in recs.values()), 2), projected_decode_ms=round(w[-1], 2)))
            acc[p][m], ms[p][m] = mean(cells), mean(w)
    res = period_lock((acc["r4"], ms["r4"]), {p: (acc[p], ms[p]) for p in ("r6", "r8")})
    c.write_csv(c.STAGE1_DEV / "analysis/period_cells.csv", rows)
    c.write_public(c.STAGE1_DEV / "analysis/period_decision.json", dict(
        gate="2J", utc=c.utc(), model_mean=acc, projected_decode_ms=ms, costs_ms=costs, **res, **c.git_identity()))
    for r in rows:
        print(r)
    print(json.dumps(res, indent=1))


# ================================================================================================ Stage 2 tables
LOCKED = {"sdar": "a4b:c2:r4", "llada": "a4b:c2:r4", "dg": "a2:carry:r4"}
DENSE = {"sdar": "native_dense", "llada": "native_dense", "dg": "dense_full_fix51994"}
HE_FIX = {"geo_2_disc-fast-50": "fix@50", "geo_2_disc-fast-35": "fix@35"}


def by_arm(root):
    out = {}
    for f in sorted(Path(root).glob("*/records.jsonl")):
        recs = load(f)
        if recs:
            out[next(iter(recs.values()))["arm"]] = recs
    return out


def with_scores(recs, scores):
    sc = {r["item_key"]: 100. * bool(r["passed"]) for r in c.load_jsonl(scores)}
    assert set(recs) <= set(sc), scores
    return {k: dict(r, score=sc[k]) for k, r in recs.items()}


def panel_arms(panel):
    """arm -> {item key: record with a 0..100 ``score``}: this gate's records plus the earlier records of the panel."""
    from experiments import gate2i_analyze as g
    m, root = c.PANELS[panel]["model"], c.STAGE2 / panel
    new = by_arm(root / "audit" if m == "dg" else root)
    if panel.endswith("_humaneval"):
        from experiments import gate2s3_common as s3
        base = c.GATE2S3 / {"sdar": "stage1_sdar/attempt001/sdar_humaneval/merged164",
                            "llada": "stage2_llada/attempt001/llada_humaneval/merged164",
                            "dg": "stage3_dg/attempt001/dg_humaneval"}[m]
        out = {}
        for f in sorted(base.glob("*/records.jsonl")):
            d = f.parent.name
            out[HE_FIX.get(d, d)] = with_scores(load(f), c.GATE2S3 / f"scoring/attempt001/{m}/{d}/scores.jsonl")
        for a, r in new.items():
            out[a] = with_scores(r, root / "scoring" / arm_dir(a) / "scores.jsonl")
        for r in out.values():
            for x in r.values():
                x["block_calls"] = x.get("block_calls") or x.get("canvas_calls")
        return out
    if panel.startswith("llada_lbv2"):
        out = {("fix@95" if k in g.GEO95 else k): v for k, v in g.reference_arms(panel).items()}
        lock = dict(new.get(LOCKED[m], {}))
        if panel == "llada_lbv2_unseen108":
            old = load(c.GATE2I / f"stage3_unseen/attempt001/{panel}/a4b_c2_r4/records.jsonl")
            assert not set(old) & set(lock)
            lock.update(old)
        keys = set(lock)
        return {**{k: {i: r for i, r in v.items() if i in keys} for k, v in out.items()}, LOCKED[m]: lock}
    return new


GROUPS = {"summarization": ("gov_report", "multi_news", "qmsum"), "code": ("lcc", "repobench-p")}


def cmd_stage2(args):
    rows = []
    for panel, meta in c.PANELS.items():
        if panel == c.PARENTS_PANEL:                                  # speed only (amendment002): see cmd_parents
            continue
        m = meta["model"]
        arms = panel_arms(panel) if (c.STAGE2 / panel).exists() else {}
        lock = {a: r for a, r in arms.items() if a.startswith(("a4b", "a2:"))}
        if not lock:
            continue
        cand = next(iter(lock.values()))
        task = {k: r.get("task") for k, r in cand.items()}
        subsets = {"all": set(cand)}
        if panel.endswith("_lbv1_unseen"):
            subsets.update({g: {k for k in cand if task[k] in t} for g, t in GROUPS.items()})
            subsets.update({t: {k for k in cand if task[k] == t} for t in dict.fromkeys(task.values())})
        for sub, keys in subsets.items():
            for a, recs in arms.items():
                rs = {k: dict(r, task=task[k]) for k, r in recs.items() if k in keys}
                if not rs:
                    continue
                level = a.rsplit("@", 1)[1] if a.startswith("a") and "@" in a else "95"
                fix, dense = f"fix@{level}", DENSE[m]
                v, n, cc = list(rs.values()), sum(r["N"] for r in rs.values()), sum(r["C"] for r in rs.values())
                tasks = defaultdict(list)
                for r in v:
                    tasks[r["task"]].append(r["score"])
                row = dict(panel=panel, model=m, subset=sub, arm=a, n=len(v), n_planned=len(keys), score=round(mean(r["score"] for r in v), 3),
                           task_mean=round(mean(mean(x) for x in tasks.values()), 3), C=round(cc / len(v), 2),
                           N=round(n / len(v), 2), N_over_C=round(n / cc, 3), T=round(mean(r["T"] for r in v), 1),
                           effkv_per_call=mean(r.get("effkv_per_call") for r in v))
                for tag, b in (("fix", fix), ("dense", dense), ("allkept", "allkept_fa4")):
                    if b == a or b not in arms:
                        continue
                    for eq in ((False, True) if sub in ("all", "summarization", "code") and len(tasks) > 1 else (False,)):
                        q = paired(rs, {k: r for k, r in arms[b].items() if k in keys}, by_task=eq)
                        if q:
                            t = f"d_{tag}" + ("_taskmean" if eq else "")
                            row.update({t: round(q["delta"], 3), f"{t}_lo": round(q["lo"], 3), f"{t}_hi": round(q["hi"], 3)})
                            if not eq:
                                row.update({f"{t}_n": q["n"], f"{t}_wl": f"{q['wins']}/{q['losses']}"})
                rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    c.write_csv(c.STAGE2 / "analysis/stage2_multiblock_accuracy.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    ci = lambda r, t: f"{r[t]:+.2f} [{r[t + '_lo']:+.2f}, {r[t + '_hi']:+.2f}] {r.get(t + '_wl', '')}" if t in r else "-"
    for r in rows:
        if args.all or not r["arm"].startswith(("sota", "em")):
            print(f"{r['panel']:21}{r['subset']:14}{r['arm'][:22]:23} n={r['n']:3} {r['score']:6.2f} task {r['task_mean']:6.2f} C={r['C']:5.2f} "
                  f"N/C={r['N_over_C']:5.2f} | fix {ci(r, 'd_fix')} | dense {ci(r, 'd_dense')}")


# ================================================================================================ Stage 3 tables
WORKLOADS = {"sdar": [("lbv1_summ", "sdar_lbv1_unseen", "summarization"), ("lbv1_code", "sdar_lbv1_unseen", "code"),
                      ("longbench_v2", "sdar_lbv2", None), ("ruler32k", "sdar_ruler32k", None)],
             "llada": [("lbv1_summ", "llada_lbv1_unseen", "summarization"), ("lbv1_code", "llada_lbv1_unseen", "code"),
                       ("longbench_v2", "llada_lbv2_unseen108", None), ("ruler32k", "llada_ruler32k", None),
                       ("ruler128k", "llada_ruler128k", None)],
             "dg": [("lbv1_summ", "dg_lbv1_unseen", "summarization"), ("lbv1_code", "dg_lbv1_unseen", "code"),
                    ("longbench_v2", "dg_lbv2_strat60", None), ("ruler32k", "dg_ruler32k", None),
                    ("ruler128k", "dg_ruler128k", None)]}


def workload_calls(model, panel, group):
    """arm -> {item: block_calls} on the recorded trajectories of a workload (Gate 2J panels or Gate 2I / earlier ones)."""
    if panel in c.PANELS:
        arms = panel_arms(panel)
        if panel.endswith("_lbv1_unseen"):
            arms = {a: {k: r for k, r in v.items() if r["task"] in GROUPS[group]} for a, v in arms.items()}
    else:
        from experiments import gate2i_analyze as g
        arms = {("fix@95" if k in g.GEO95 else k): v for k, v in g.reference_arms(panel).items()}
        root = c.GATE2I / "stage3_unseen/attempt001" / panel
        arms.update({a: r for a, r in by_arm(root / "audit" if model == "dg" else root).items() if a == LOCKED[model]})
    keys = set(arms[LOCKED[model]])
    bc = lambda r: r.get("block_calls") or r.get("canvas_calls")
    return {a: {k: bc(r) for k, r in v.items() if k in keys} for a, v in arms.items()
            if a in (DENSE[model], "allkept_fa4", "fix@95", LOCKED[model])}


def arm_table(model, calls_by_arm, before, after):
    """table arm -> (trajectory arm, cost table, schedule name)."""
    d, lock = DENSE[model], LOCKED[model]
    t = {"dense_std": (d, before, "dense_std"), "dense_std_opt": (d, after, "dense_std_opt"), "dense_fused": (d, after, "dense_fused"),
         "allkept_fa4": ("allkept_fa4", after, "allkept_fa4"), "fix@95": ("fix@95", after, "fix@95"), "locked": (lock, after, lock),
         "fix@95_gate2i_kernels": ("fix@95", before, "fix@95"), "locked_gate2i_kernels": (lock, before, lock)}
    if model == "dg":
        for k in ("dense_fused", "dense_std_opt"):
            t.pop(k)
    if len(calls_by_arm.get("allkept_fa4", {})) < len(calls_by_arm[lock]):
        t["allkept_fa4"] = (d, after, "allkept_fa4")                     # not recorded on every item: dense trajectories
    return t


def dg_costs(stats):
    s = {k: v["ms"] for k, v in stats.items()}
    x = dict(dense=s["attn_dense"], commit=s["attn_dense"], commit_fp8=s["attn_dense"] + s["commit_fp8"], held=s["attn_held"],
             full=s["attn_ref"], allkept=s["attn_allkept"])
    return dict(x, carry=s["attn_carry_full"]), dict(x, carry=min(s["attn_carry_full"], s["attn_carry_append"]))


def cmd_stage3(args):
    rows, scale = [], []
    for spec in args.costs:                                              # e.g. sdar=ablate_sdar_final.json
        m, name = spec.split("=")
        res = c.read(c.STAGE1 / name)["results"]
        for work, panel, group in WORKLOADS[m]:
            if panel in c.PANELS and not (c.STAGE2 / panel).exists():
                continue
            tr = workload_calls(m, panel, group)
            for geom, rec in res.items():
                before, after = dg_costs(rec["stats"]) if m == "dg" else step_costs(rec["stats"])[:2]
                table, ref = arm_table(m, tr, before, after), {}
                for a, (src, cost, sched) in table.items():
                    bc = tr[src]
                    ref[a] = {k: decode_ms(sched, v, cost) for k, v in bc.items()}
                keys = set.intersection(*(set(x) for x in ref.values()))
                W = {a: mean(v[k] for k in keys) for a, v in ref.items()}
                rng, order = np.random.default_rng(c.BOOT_SEED), sorted(keys)
                idx = rng.integers(0, len(order), (2000, len(order)))
                col = {a: np.array([v[k] for k in order]) for a, v in ref.items()}
                best = min((W[a], a) for a in W if a in ("dense_std", "dense_std_opt"))[1]
                same = {a: mean(decode_ms(sched, tr["fix@95"][k], cost) for k in keys) for a, (_, cost, sched) in table.items()}
                for a in table:
                    b = [np.quantile(col[x][idx].sum(1) / col[a][idx].sum(1), [.025, .975]) for x in ("dense_std", best, "fix@95")]
                    n = [len(x) for x in tr[table[a][0]].values()]
                    rows.append(dict(model=m, geometry=geom, workload=work, arm=a, scope="5 GLOBAL attention layers" if m == "dg" else "whole model step",
                                     n=len(keys), C=round(mean(len(tr[table[a][0]][k]) for k in keys), 2),
                                     N=round(mean(sum(tr[table[a][0]][k]) for k in keys), 1), decode_ms=round(W[a], 3),
                                     speedup_vs_dense_std=round(W["dense_std"] / W[a], 4), vs_std_lo=round(b[0][0], 4), vs_std_hi=round(b[0][1], 4),
                                     best_dense=best, speedup_vs_best_dense=round(W[best] / W[a], 4), vs_best_lo=round(b[1][0], 4),
                                     vs_best_hi=round(b[1][1], 4), speedup_vs_fix95=round(W["fix@95"] / W[a], 4),
                                     vs_fix_lo=round(b[2][0], 4), vs_fix_hi=round(b[2][1], 4),
                                     same_calls_speedup_vs_fix95=round(same["fix@95"] / same[a], 4),
                                     same_calls_speedup_vs_best_dense=round(min(v for x, v in same.items() if x in ("dense_std", "dense_std_opt")) / same[a], 4)))
                if work == "lbv1_summ":                                  # block scaling: recorded per-block call counts
                    for C in (2, 4, 8, 16, 32):
                        w = {}
                        for a, (src, cost, sched) in table.items():
                            bc = [v for v in tr[src].values()]
                            first = mean(decode_ms(sched, v[:1], cost) for v in bc)
                            pair = [decode_ms(sched, [v[0], x], cost) - decode_ms(sched, v[:1], cost) for v in bc for x in v[1:]]
                            w[a] = first + (C - 1) * mean(pair)
                        for a in table:
                            scale.append(dict(model=m, geometry=geom, blocks=C, arm=a, decode_ms=round(w[a], 3),
                                              speedup_vs_dense_std=round(w["dense_std"] / w[a], 4),
                                              speedup_vs_best_dense=round(min(w["dense_std"], w.get("dense_std_opt", 1e18)) / w[a], 4),
                                              speedup_vs_fix95=round(w["fix@95"] / w[a], 4)))
    c.write_csv(c.STAGE3 / "analysis/composed_e2e.csv", rows)
    c.write_csv(c.STAGE3 / "analysis/block_scaling.csv", scale)
    for r in rows:
        if r["arm"] in ("dense_std_opt", "dense_fused", "fix@95", "locked", "locked_gate2i_kernels"):
            print(f"{r['geometry']:16}{r['workload']:13}{r['arm']:22} C={r['C']:5.2f} W={r['decode_ms']:9.1f} std {r['speedup_vs_dense_std']:.3f} "
                  f"best {r['speedup_vs_best_dense']:.3f} [{r['vs_best_lo']:.3f}, {r['vs_best_hi']:.3f}] fix {r['speedup_vs_fix95']:.3f} "
                  f"[{r['vs_fix_lo']:.3f}, {r['vs_fix_hi']:.3f}] | same calls: dense {r['same_calls_speedup_vs_best_dense']:.3f} fix {r['same_calls_speedup_vs_fix95']:.3f}")


def cmd_parents(args):
    """Unseen GW-90K parents: live batch-1 wall clock of the clean (audit-free) passes, paired by item."""
    arms, rng, rows = {}, np.random.default_rng(c.BOOT_SEED), []
    for attempt in ("attempt001", "attempt002"):                      # amendment002: disjoint questions per arm
        for a, r in by_arm(c.STAGE2.parent / attempt / c.PARENTS_PANEL / "clean").items():
            assert not set(r) & set(arms.setdefault(a, {})), "a question was run twice"
            arms[a].update(r)
    keys = sorted(set.intersection(*(set(r) for r in arms.values())))
    idx = rng.integers(0, len(keys), (c.BOOT_DRAWS, len(keys)))
    col = lambda a, f: np.array([arms[a][k][f] for k in keys], float)
    for a in arms:
        w, n, S = col(a, "W_seconds"), col(a, "N"), col(a, "S_seconds")
        row = dict(panel=c.PARENTS_PANEL, arm=a, n=len(keys), W_mean_s=round(w.mean(), 3), S_mean_s=round(S.mean(), 3),
                   N_mean=round(n.mean(), 2), C_mean=round(col(a, "C").mean(), 2), S_over_N_ms=round(1e3 * S.sum() / n.sum(), 3))
        for tag, b in (("dense", DENSE["dg"]), ("fix95", "fix@95")):
            for f in ("W_seconds", "S_seconds"):
                x, y = col(b, f), col(a, f)
                lo, hi = np.quantile(x[idx].sum(1) / y[idx].sum(1), [.025, .975])
                k = f"{f[0]}_speedup_vs_{tag}"
                row.update({k: round(x.sum() / y.sum(), 4), f"{k}_lo": round(lo, 4), f"{k}_hi": round(hi, 4)})
        rows.append(row)
        print(row)
    c.write_csv(c.STAGE2 / "analysis/dg_parents_live_w.csv", rows)


def cmd_pooled(args):
    """Descriptive (not pre-registered): mean over panels of the paired difference; questions are resampled within each panel."""
    rng, rows = np.random.default_rng(c.BOOT_SEED), []
    groups = {"95% sparsity: LongBench v1 x3, LongBench-v2 x2": ([p for p in c.PANELS if "_lbv" in p], "95"),
              "50% sparsity: HumanEval x3": ([p for p in c.PANELS if p.endswith("_humaneval")], "50")}
    for name, (panels, level) in groups.items():
        for ref in ("fix", "dense"):
            pts, draws, n = [], [], 0
            for p in panels:
                arms, m = panel_arms(p), c.PANELS[p]["model"]
                a = arms[LOCKED[m] + ("@50" if level == "50" else "")]
                b = arms[f"fix@{level}" if ref == "fix" else DENSE[m]]
                keys = sorted(set(a) & set(b))
                d = np.array([a[k]["score"] - b[k]["score"] for k in keys])
                pts.append(d.mean())
                draws.append(d[rng.integers(0, len(d), (c.BOOT_DRAWS, len(d)))].mean(1))
                n += len(d)
            lo, hi = np.quantile(np.mean(draws, 0), [.025, .975])
            rows.append(dict(group=name, locked_minus=ref, panels=len(panels), items=n, difference=round(float(np.mean(pts)), 3), lo=round(float(lo), 3),
                             hi=round(float(hi), 3)))
            print(rows[-1])
    c.write_csv(c.STAGE2 / "analysis/pooled_accuracy.csv", rows)


LAYERS = dict(sdar=36, llada=20, dg=5)                            # layers whose Step 0 the transition changes


def cmd_receipt(args):
    """Every sparse Stage 2 record: did the block transition run exactly as designed (from the per-call route trace)?"""
    out, bad = [], 0
    for f in sorted(c.STAGE2.glob("**/records.jsonl")):
        rows = [r for r in map(json.loads, open(f)) if "layer_call_kinds" in r and r.get("phase") != "clean"]
        if not rows or rows[0]["arm"].startswith(("native_dense", "dense", "allkept")):
            continue
        arm, model = rows[0]["arm"], rows[0]["model"]
        kind = "dense" if arm.startswith("a4b:c2") else "carry" if arm.startswith("a2:carry") else None
        ok = 0
        for r in rows:
            k, later = r["layer_call_kinds"], LAYERS[model] * (r["C"] - 1)
            ok += (k.get("dense", 0) == (later if kind == "dense" else 0) and k.get("carry", 0) == (later if kind == "carry" else 0)
                   and sum(k.values()) == r["accounting"]["denoise_layer_calls"])
        bad += len(rows) - ok
        out.append(dict(file=f.relative_to(c.STAGE2).as_posix(), arm=arm, records=len(rows), as_designed=ok,
                        items_where_only_the_one_call_closing_canvas_differs=sum(r["C"] == 2 and r["block_calls"][-1] == 1 for r in rows)
                        if kind == "carry" else ""))
        print(out[-1])
    c.write_public(c.STAGE2 / "analysis/transition_receipt.json", dict(
        rule="Step 0 of every later block is dense (a4b:c2) or carried (a2:carry) on every layer in scope, and never for fix@95",
        records=sum(r["records"] for r in out), violations=bad, panels=out, utc=c.utc(), **c.git_identity()))
    assert not bad, f"{bad} records did not follow the locked schedule"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("period")
    s.add_argument("--costs", required=True)
    s = sub.add_parser("stage2")
    s.add_argument("--all", action="store_true")
    sub.add_parser("parents")
    sub.add_parser("receipt")
    sub.add_parser("pooled")
    s = sub.add_parser("stage3")
    s.add_argument("--costs", nargs="+", required=True, help="model=stage1 record, e.g. sdar=ablate_sdar_final.json")
    args = ap.parse_args(argv)
    dict(period=cmd_period, stage2=cmd_stage2, stage3=cmd_stage3, parents=cmd_parents, receipt=cmd_receipt, pooled=cmd_pooled)[args.cmd](args)


if __name__ == "__main__":
    main()
