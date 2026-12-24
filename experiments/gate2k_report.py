"""Gate 2K (D-099) CPU aggregation: public tables, item-clustered intervals and the pre-registered keep / kill verdicts.

``CRITERIA`` was committed with the frozen protocol before any measurement. Each ``cN`` function reads the records of one track,
writes its public CSVs and returns ``dict(verdict, checks, numbers)``; ``all`` stores everything in ``verdicts.json``. A track
with missing data returns ``NOT RUN``, never a verdict. Bootstrap: 10,000 resamples of whole items (seed 20261223).
"""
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
from experiments import gate2k_common as c  # noqa: E402

CRITERIA = {
    "C1": dict(keep="one fitted ridge: median |error| <= 15%, >= 80% of the 30 main cells within 20%, and the G b where the measured "
                    "speedup crosses 1.5 is within a factor 1.5 of the fitted curve's", median_err=.15, share=.80, within=.20, knee_factor=1.5),
    "C2": dict(keep="all of: (i) SDAR at 95% skip: P(||dz||_inf >= theta/2) <= 5% and wrong accepts <= 1% of masked positions; (ii) variance "
                    "explains at least half of the confidence drop on SDAR and on stale DiffusionGemma, and on DiffusionGemma > 90K fresh maps "
                    "lower the mean entropy (95% CI below 0)", p_half=.05, wrong=.01, var_share=.5),
    "C3": dict(keep="'beta = 1/2 is optimal' needs: value norms split into the two regimes (error follows R/R0 better in heads with a small BOS "
                    "value and R better in the others, on all three models) and beta = 1/2 beats beta = 0 on DiffusionGemma (paired 95% CI above 0)"),
    "C4": dict(keep="on both models the layer-mean head error or the sharpest-head error is higher at 3k, 4k and no cap than at 2k (95% CI above 0) "
                    "while lambda* does not fall"),
    "C5": dict(keep="Spearman correlation between dz_std(t) and |omega(t) - omega(t0)| of at least 0.8 on all three models", rho=.8),
    "C6": dict(keep="live / composed between 0.98 and 1.05 in every cell, all runs at 1755 MHz", low=.98, high=1.05),
}
SKIPS = (50, 75, 85, 90, 95, 97)


# ================================================================================================ statistics
def boot_ratio(num, den, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED):
    """Ratio of sums over items with a 95% interval from resampling whole items. ``num`` / ``den``: one entry per item."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if not len(num) or den.sum() == 0:
        return dict(mean=None, lo=None, hi=None, items=len(num))
    idx = np.random.default_rng(seed).integers(0, len(num), (draws, len(num)))
    d = den[idx].sum(1)
    r = num[idx].sum(1)[d > 0] / d[d > 0]
    return dict(mean=float(num.sum() / den.sum()), lo=float(np.quantile(r, .025)), hi=float(np.quantile(r, .975)), items=len(num))


def boot_mean(x, **kw):
    return boot_ratio(x, np.ones(len(x)), **kw)


def boot_task_mean(x, tasks, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED):
    """Mean of task means; items are resampled inside their task (RULER convention)."""
    x, tasks = np.asarray(x, float), np.asarray(tasks)
    if not len(x):
        return dict(mean=None, lo=None, hi=None, items=0)
    rng, names, tot = np.random.default_rng(seed), sorted(set(tasks)), 0.
    for t in names:
        v = x[tasks == t]
        tot = tot + v[rng.integers(0, len(v), (draws, len(v)))].mean(1)
    return dict(mean=float(np.mean([x[tasks == t].mean() for t in names])), lo=float(np.quantile(tot / len(names), .025)),
                hi=float(np.quantile(tot / len(names), .975)), items=len(x))


def spearman(a, b):
    def rank(x):
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        end = np.cumsum(cnt)
        return (end - (cnt - 1) / 2)[inv]
    ra, rb = rank(np.asarray(a)), rank(np.asarray(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")


def clean(x):
    """JSON-safe copy: NumPy scalars become Python numbers, NaN and infinities become None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        return (int(x) if isinstance(x, (int, np.integer)) else float(x)) if math.isfinite(x) else None
    return x


def table(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    return c.write_csv(path, [{k: r.get(k) for k in cols} for r in clean(rows)], cols)


def flat(prefix, d):
    return {prefix: d["mean"], f"{prefix}_lo": d["lo"], f"{prefix}_hi": d["hi"]}


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


# ================================================================================================ C1
def c1():
    from experiments import gate2k_roofline as rf
    rows = []
    for part in ("main", "few", "dg", "best"):
        p = c.S1 / f"roofline_{part}.csv"
        if p.exists():
            rows += [{k: (v if k == "part" or k.startswith("kernel_") else float(v)) for k, v in r.items()} for r in csv.DictReader(p.open())]
    main = [r for r in rows if r["part"] == "main"]
    if len(main) < 30:
        return dict(verdict="NOT RUN", cells=len(main))
    ridge, sheet = rf.fit_ridge([(r["Gb"], r["speedup"]) for r in main]), rf.datasheet_ridge()
    for r in rows:
        r["formula_fitted"], r["formula_datasheet"] = rf.formula(r["Gb"] / ridge), rf.formula(r["Gb"] / sheet)
        r["err_fitted"], r["err_datasheet"] = r["formula_fitted"] / r["speedup"] - 1, r["formula_datasheet"] / r["speedup"] - 1
    table(c.S1 / "roofline_bg_sweep.csv", rows)

    def knee(points):
        """G b at which the speedup, averaged per G b and interpolated in log2(G b), falls through 1.5."""
        by = defaultdict(list)
        for x, s in points:
            by[x].append(s)
        xs = sorted(by)
        for a, b in zip(xs, xs[1:]):
            sa, sb = np.mean(by[a]), np.mean(by[b])
            if sa >= 1.5 > sb:
                return float(2 ** (math.log2(a) + (sa - 1.5) / (sa - sb) * math.log2(b / a)))
        return None

    def fit(part_rows, key):
        e = np.abs([r[key] for r in part_rows])
        return dict(cells=len(e), median=float(np.median(e)), worst=float(e.max()), within20=float((e <= .20).mean()))
    seen, want = knee([(r["Gb"], r["speedup"]) for r in main]), 2 * ridge / 3
    held_out = {}
    for G in (2., 4., 8.):                                                    # fit on two values of G, predict the third
        r0 = rf.fit_ridge([(r["Gb"], r["speedup"]) for r in main if r["G"] != G])
        held_out[f"G={G:.0f}"] = dict(ridge=r0, median=float(np.median([abs(rf.formula(r["Gb"] / r0) / r["speedup"] - 1) for r in main if r["G"] == G])))
    k, f = CRITERIA["C1"], fit(main, "err_fitted")
    best = [{x: r[x] for x in ("kv_heads", "G", "b", "Gb", "D", "L", "speedup", "commit_ms", "step0_ms", "fused_ms", "kernel_commit", "kernel_step0",
                               "kernel_fused", "worst_cosine_to_native")} for r in rows if r["part"] == "best"]
    # supplementary: best kernel per operation where measured, the frozen main cells (G b >= 256) elsewhere; ridge from the frozen fit
    key = lambda r: tuple(int(r[x]) for x in ("kv_heads", "G", "b", "D", "L"))
    b_rows = [r for r in rows if r["part"] == "best"]
    pooled = b_rows + [r for r in main if key(r) not in {key(x) for x in b_rows}]
    by_heads = {f"kv{kv}_D{D}": fit([r for r in pooled if r["kv_heads"] == kv and r["D"] == D], "err_fitted")
                for kv, D in sorted({(int(r["kv_heads"]), int(r["D"])) for r in pooled})} if b_rows else None
    checks = dict(median_error=f["median"] <= k["median_err"], share_within=f["within20"] >= k["share"],
                  knee=seen is not None and 1 / k["knee_factor"] <= seen / want <= k["knee_factor"], clock=min(r["min_mhz"] for r in rows) >= c.LOCK_MHZ)
    return dict(verdict="KEEP" if all(checks.values()) else "KILL", checks=checks, ridge_fitted=ridge, ridge_datasheet=sheet, knee_measured=seen,
                knee_formula=want, main=f, main_datasheet=fit(main, "err_datasheet"), held_out=held_out, best_kernels=best,
                best_kernels_fit=fit(pooled, "err_fitted") if b_rows else None, best_kernels_by_heads=by_heads,
                few={"fitted": fit([r for r in rows if r["part"] == "few"], "err_fitted")} if any(r["part"] == "few" for r in rows) else None,
                dg={"fitted": fit([r for r in rows if r["part"] == "dg"], "err_fitted")} if any(r["part"] == "dg" for r in rows) else None)


# ================================================================================================ C2
def load_c2(model):
    out = []
    for p in sorted((c.PRIVATE / f"replay_c2/{model}").glob("*.npz")):
        z = np.load(p)
        cohort = "gw90k" if p.name.startswith("gw90k") else "gw45k" if p.name.startswith("gw45k") else "ruler32k"
        out.append(dict({k: z[k] for k in z.files if k not in ("steps", "arms")}, steps=json.loads(str(z["steps"])), arms=json.loads(str(z["arms"])),
                        cohort=cohort))
    return out


def confidence_split(items, a):
    """Mean confidence change of the dense top token, split into the part a constant log-odds shift (one per decile of the dense
    log-odds) would cause and the rest, which comes from the spread around that shift (curvature of the sigmoid)."""
    Ld = np.concatenate([x["lodds_d"][x["arm"] == a] for x in items])
    dl = np.concatenate([(x["lodds_s"] - x["lodds_d"])[x["arm"] == a] for x in items])
    item = np.concatenate([np.full(int((x["arm"] == a).sum()), i) for i, x in enumerate(items)])
    ok = np.isfinite(Ld) & np.isfinite(dl)
    Ld, dl, item = Ld[ok], dl[ok], item[ok]
    edges = np.quantile(Ld, np.linspace(0, 1, 11)[1:-1])
    b = np.searchsorted(edges, Ld)
    mu = np.array([dl[b == i].mean() if (b == i).any() else 0. for i in range(10)])
    total, mean = sigmoid(Ld + dl) - sigmoid(Ld), sigmoid(Ld + mu[b]) - sigmoid(Ld)
    per = lambda x: [x[item == i].sum() for i in range(len(items))]
    n = [(item == i).sum() for i in range(len(items))]
    return dict(total=boot_ratio(per(total), n), mean_part=boot_ratio(per(mean), n), var_part=boot_ratio(per(total - mean), n),
                shift=boot_ratio(per(dl), n), shift_sd=float(dl.std()), noise_var=float(np.mean((dl - mu[b]) ** 2)))


def c2():
    from experiments import gate2k_common  # noqa: F401
    rows, asym, out = [], [], {}
    theta = {m: math.log(t / (1 - t)) for m, t in c.THETA.items()}
    for model in ("sdar", "llada", "dg"):
        everything = load_c2(model)
        for cohort in sorted({x["cohort"] for x in everything}):
            items = [x for x in everything if x["cohort"] == cohort]
            for a, arm in enumerate(items[0]["arms"]):
                m = [x["arm"] == a for x in items]
                S = lambda f: [float(np.sum(f(x)[k])) for x, k in zip(items, m)]
                n = [int(k.sum()) for k in m]
                acc_d, acc_s = (lambda x: x["acc_d"] > .5), (lambda x: x["acc_s"] > .5)
                rej = boot_ratio(S(lambda x: acc_d(x) & ~acc_s(x)), S(acc_d))
                gain = boot_ratio(S(lambda x: ~acc_d(x) & acc_s(x)), n)       # accepted by sparse only, any token
                wrong = boot_ratio(S(lambda x: acc_s(x) & (x["flip"] > .5)), n)  # accepted token is not the dense top token
                loss = boot_ratio(S(lambda x: acc_d(x) & ~acc_s(x)), n)
                H = boot_ratio(S(lambda x: x["H_s"] - x["H_d"]), n)
                mar = boot_ratio(S(lambda x: x["margin_s"] - x["margin_d"]), n)
                dz2 = boot_ratio(S(lambda x: x["dz_inf"]), n)
                var = boot_ratio(S(lambda x: x["dz_var"]), n)
                conf = confidence_split(items, a)
                st = [[s for s in x["steps"] if s["arm"] == arm] for x in items]
                rmax = boot_ratio([sum(s["rmax_head_mean"] for s in y) for y in st], [len(y) for y in st])
                th = theta.get(model)
                half = boot_ratio(S(lambda x: x["dz_inf"] >= th / 2), n) if model == "sdar" else None
                rrow = dict(model=model, cohort=cohort, arm=arm, items=len(items), positions=sum(n), **flat("omitted_mass", rmax),
                            omitted_mass_worst=max(s["rmax"] for y in st for s in y), **flat("false_reject", rej), **flat("accept_lost", loss),
                            **flat("accept_gained", gain), **flat("wrong_accept", wrong), **flat("top1_flip", boot_ratio(S(lambda x: x["flip"]), n)),
                            **flat("d_entropy", H), **flat("d_margin", mar), **flat("d_conf", conf["total"]), **flat("d_conf_mean_part", conf["mean_part"]),
                            **flat("d_conf_var_part", conf["var_part"]), **flat("d_logodds", conf["shift"]), d_logodds_sd=conf["shift_sd"])
                rows.append(rrow)
                r_need = [np.asarray(x["r_y"])[k & acc_s(x) & ~acc_d(x)] for x, k in zip(items, m)]
                asym.append(dict(model=model, cohort=cohort, arm=arm, theta=th, **flat("dz_inf", dz2), **flat("dz_var", var),
                                 dz_inf_p95=float(np.quantile(np.concatenate([x["dz_inf"][k] for x, k in zip(items, m)]), .95)),
                                 **(flat("p_dz_ge_half_theta", half) if half else {}),
                                 p_dz_half_range_ge_half_theta=boot_ratio(S(lambda x: x["dz_half"] >= th / 2), n)["mean"] if model == "sdar" else None,
                                 r_y_median_of_gained=float(np.median(np.concatenate(r_need))) if sum(map(len, r_need)) else None))
                out[f"{model}|{cohort}|{arm}"] = dict(rrow, half=half, var_share=conf["var_part"]["mean"] / conf["total"]["mean"] if conf["total"]["mean"] else None)
    if not rows:
        return dict(verdict="NOT RUN")
    table(c.S1 / "c2_multibudget_replay.csv", rows)
    table(c.S1 / "c2_logit_asymmetry_stats.csv", asym)
    k = CRITERIA["C2"]
    s95, stale, fresh90 = out.get("sdar|ruler32k|geo_fp8@95"), out.get("dg|gw45k|geo@95:stale"), out.get("dg|gw90k|geo@95")
    if not (s95 and stale and fresh90):
        return dict(verdict="NOT RUN", have=sorted(out))
    drop = lambda r: r["d_conf_hi"] < 0 and (r["var_share"] or 0) >= k["var_share"]
    checks = dict(i_small_perturbation=s95["half"]["mean"] <= k["p_half"], i_few_wrong_accepts=s95["wrong_accept"] <= k["wrong"],
                  ii_sdar_drop_is_variance=drop(s95), ii_stale_dg_drop_is_variance=drop(stale), ii_fresh_dg_90k_entropy_falls=fresh90["d_entropy_hi"] < 0)
    return dict(verdict="KEEP" if all(checks.values()) else "KILL", checks=checks, sdar95=s95, stale_dg45=stale, fresh_dg90=fresh90)


# ================================================================================================ closed-loop tables
def ruler_records(stages, model):
    """Records per arm and item from several run directories; an item found twice (the parity items) counts once."""
    out = defaultdict(dict)
    for stage in stages:
        for p in sorted((c.STUDY / stage / model).glob("*/records.jsonl")):
            for r in c.load_jsonl(p):
                out[r["arm"]].setdefault(r["item_key"], r)
    return out


def paired(recs, a, b, key="score"):
    keys = sorted(set(recs.get(a, {})) & set(recs.get(b, {})))
    return boot_task_mean([recs[a][k][key] - recs[b][k][key] for k in keys], [recs[a][k]["task"] for k in keys])


def recorded_production(model, recs):
    """Production records of the 130-item cohort from the gate that first ran it. Used only when the items this gate repeated gave
    the identical output (``bit_exact_vs_reference``), so old and new records can be paired."""
    from experiments import gate2c_cap_ablation as g2c
    here = recs.get("geo_fp8", {})
    assert here and all(r.get("bit_exact_vs_reference") for r in here.values()), "production output not reproduced: no pairing"
    any_arm = next(v for k, v in recs.items() if k != "geo_fp8")
    ref = g2c.gate2a2_records(model, "geo:2:disc=fast@95")
    out = {}
    for key, r in any_arm.items():
        x = ref[r["idx"]]
        assert x["task"] == r["task"], (r["idx"], x["task"], r["task"])
        out[key] = dict(x, item_key=key, skip_total=x["skip"], from_earlier_gate=True)
    return out


def ruler_table(cohorts, arms, base="geo_fp8"):
    """One line per (cohort, model, arm); differences are paired by item against the production arm."""
    rows = []
    for cohort, stages in cohorts.items():
        for model in ("sdar", "llada"):
            recs = {a: r for a, r in ruler_records(stages, model).items() if a == base or a in arms}
            if len(recs) < 2 or base not in recs:
                continue
            if cohort == "n130":
                recs[base] = recorded_production(model, recs)
            for arm, rr in sorted(recs.items()):
                keys = sorted(rr)
                acc = boot_task_mean([rr[k]["score"] for k in keys], [rr[k]["task"] for k in keys])
                rows.append(dict(cohort=cohort, model=model, arm=arm, items=len(keys), **flat("score", acc),
                                 **(flat("minus_production", paired(recs, arm, base)) if arm != base else {}),
                                 N_over_C=sum(rr[k]["N"] for k in keys) / sum(rr[k]["C"] for k in keys),
                                 skip_total=float(np.mean([rr[k]["skip_total"] or 0 for k in keys])),
                                 optional_tiles=float(np.mean([rr[k].get("optional_tiles") or 0 for k in keys]))))
    return rows


def c3():
    out, tables = {}, []
    rows = ruler_table({k: (f"stage1/adakv_fm_{k}", f"stage2/keys_{k}") for k in ("dev26", "n130")}, ("geo_bf16", "raw_fp8"))
    dgr = c.load_jsonl(c.STUDY / "stage2/dg_gw45k_closed/records.jsonl")
    seeds = sorted({r["seed_index"] for r in dgr})
    # one line per seed, then the average over all seeds an arm has; seeds were added in batches, so single seeds stay visible
    for label, use in [(f"gw45k_dev15_seed{s}", {s}) for s in seeds] + ([("gw45k_dev15_all_seeds", set(seeds))] if len(seeds) > 1 else []):
        by = defaultdict(dict)
        for r in dgr:
            if r["seed_index"] in use:
                by[r["arm"]][(r["item_key"], r["seed_index"])] = r
        items = sorted({k[0] for a in by.values() for k in a})
        for arm, rr in by.items():
            pair = lambda f, a=arm, b="b64:geo": [np.mean([f(by[a][k]) - f(by[b][k]) for k in by[a] if k in by[b] and k[0] == i] or [0.]) for i in items]
            starve, live = sum(r.get("starved_units") or 0 for r in rr.values()), sum(r.get("live_units") or 0 for r in rr.values())
            rows.append(dict(cohort=label, model="dg", arm=arm, items=len({k[0] for k in rr}), **flat("score", boot_mean([np.mean(
                [r["score"] for k, r in rr.items() if k[0] == i]) for i in items])), **(flat("minus_production", boot_mean(pair(lambda r: r["score"]))) if arm != "b64:geo" else {}),
                N_over_C=sum(r["N"] for r in rr.values()) / sum(r["C"] for r in rr.values()), skip_total=float(np.mean([r["skip_total"] or 0 for r in rr.values()])),
                optional_tiles=None, starvation_rate=starve / live if live else None, runs=len(rr)))
    if rows:
        table(c.S2 / "c3ab_allocator_keys_beta.csv", rows)
    out["ab"] = rows
    # ---- factorial
    fac = c.load_jsonl(c.STUDY / "stage2/dg_lbv2_factorial/records.jsonl")
    if fac:
        val = {(r["arm"], r["item_key"]): r["score"] for r in fac}
        arms = sorted({a for a, _ in val})
        cells8 = [a for a in arms if a.startswith("fac:")]           # ``em:2`` runs at its own, slightly smaller budget
        keys = sorted(k for k in {k for _, k in val} if all((a, k) in val for a in arms))
        t = [dict(arm=a, items=len(keys), **flat("accuracy", boot_mean([val[a, k] for k in keys])),
                  N_over_C=sum(r["N"] for r in fac if r["arm"] == a) / sum(r["C"] for r in fac if r["arm"] == a),
                  skip_total=float(np.mean([r["skip_total"] or 0 for r in fac if r["arm"] == a]))) for a in arms]
        eff = {}
        for pos, (hi, name) in enumerate((("x", "cross-head minus uniform"), ("fp8", "FP8 minus BF16"), ("bos", "BOS rule minus none"))):
            d = [np.mean([val[a, k] * (1 if a.split(":")[pos + 1] == hi else -1) for a in cells8]) * 2 for k in keys]
            eff[name] = boot_mean(d)
            t.append(dict(arm=f"main effect: {name}", items=len(keys), **flat("accuracy", eff[name])))
        table(c.S2 / "c3c_dg_factorial.csv", t)
        top = max(eff, key=lambda k: abs(eff[k]["mean"]))
        out["factorial"] = dict(cells=t, effects=eff, largest=top, resolved=eff[top]["lo"] > 0 or eff[top]["hi"] < 0)
    # ---- value norms: ``v_bos`` = norm of the BOS value, ``pre`` / ``mand`` = norm of the average prefix / mandatory value, ``dense`` = head output
    regimes, nrows = {}, []
    for model in ("sdar", "llada", "dg"):
        recs = load_obs(model)
        if not recs:
            continue
        cat = lambda k: np.concatenate([r[k].reshape(-1) for x in recs for r in x["norm"]])
        d = {k: cat(k) for k in ("R0", "p_bos", "p_mand", "v_bos", "mand", "pre", "dense", "err", "om")}
        edges = np.quantile(d["R0"], [1 / 3, 2 / 3])
        g = np.searchsorted(edges, d["R0"])
        for i, nm in enumerate(("low R0", "middle R0", "high R0")):
            s = g == i
            nrows.append(dict(model=model, tertile=nm, rows=int(s.sum()), R0_mean=float(d["R0"][s].mean()),
                              **{f"{k}_median": float(np.median(d[k][s])) for k in ("p_bos", "v_bos", "mand", "pre", "dense", "err", "om")},
                              rel_err_median=float(np.median(d["err"][s] / np.maximum(d["dense"][s], 1e-6)))))
        ok = (d["om"] > 1e-4) & (d["R0"] > 1e-3) & (d["err"] > 0)
        small = d["v_bos"] < .5 * d["pre"]
        reg = {}
        for nm, s in (("small_bos_value", ok & small), ("other", ok & ~small)):
            le, lr, l0 = np.log(d["err"][s]), np.log(d["om"][s]), np.log(d["R0"][s])
            reg[nm] = dict(rows=int(s.sum()), rho_R=spearman(le, lr), rho_R_over_R0=spearman(le, lr - l0)) if s.sum() > 100 else dict(rows=int(s.sum()))
        regimes[model] = dict(reg, matches=all(r["rows"] > 100 for r in reg.values()) and reg["small_bos_value"]["rho_R_over_R0"] > reg["small_bos_value"]["rho_R"]
                              and reg["other"]["rho_R"] > reg["other"]["rho_R_over_R0"])
        bins = np.searchsorted([.05, .1, .15, .2, .25, .3, .4, .5], d["om"])
        for i, nm in enumerate(("<.05", ".05-.1", ".1-.15", ".15-.2", ".2-.25", ".25-.3", ".3-.4", ".4-.5", ">.5")):
            s = bins == i
            if s.sum() > 50:
                nrows.append(dict(model=model, tertile=f"omitted {nm}", rows=int(s.sum()), R0_mean=float(d["R0"][s].mean()),
                                  **{f"{k}_median": float(np.median(d[k][s])) for k in ("p_bos", "v_bos", "mand", "pre", "dense", "err", "om")},
                                  rel_err_median=float(np.median(d["err"][s] / np.maximum(d["dense"][s], 1e-6)))))
    if nrows:
        table(c.S2 / "c3d_value_norms.csv", nrows)
    out["norms"], out["regimes"] = nrows, regimes
    raw = next((r for r in rows if r["cohort"] == "gw45k_dev15_seed0" and r["arm"] == "b64:raw"), None)     # the planned run
    if raw is None or len(regimes) < 3:
        return dict(verdict="NOT RUN", **out)
    checks = dict(norms_split_in_two_regimes=all(r["matches"] for r in regimes.values()), half_beats_zero_on_dg=raw["minus_production_hi"] < 0)
    return dict(verdict="KEEP" if all(checks.values()) else "KILL", checks=checks, **out)


# ================================================================================================ C4, C5
def load_obs(model):
    out = []
    for p in sorted((c.PRIVATE / f"replay_obs/{model}").glob("*.npz")):
        z = np.load(p)
        rec = dict(norm=defaultdict(dict), drift=defaultdict(dict), caps=json.loads(str(z["caps"])), name=p.stem)
        for k in z.files:
            if "/" in k:
                part, i, f = k.split("/")
                rec[part][int(i)][f] = z[k]
        rec["norm"], rec["drift"] = list(rec["norm"].values()), list(rec["drift"].values())
        out.append(rec)
    return out


def c4():
    rows, checks = [], {}
    for model in ("sdar", "llada"):
        recs = [r["caps"] for r in load_obs(model)]
        if not recs:
            return dict(verdict="NOT RUN")
        worse = {}
        for cap in (1, 2, 3, 4, "inf"):
            per = lambda f, cap=cap: [np.mean([x[f] for x in r if x["cap"] == cap]) for r in recs]
            d = {f: [a - b for a, b in zip(per(f), per(f, 2))] for f in ("mean_head_err", "sharp_head_err", "worst_head_err", "lam")}
            row = dict(model=model, cap=str(cap), items=len(recs), refreshes=sum(x["cap"] == cap for r in recs for x in r),
                       **{f: float(np.mean(per(f))) for f in ("lam", "M", "zero_heads", "capped_heads", "mean_head_err", "mean_head_rel_err", "worst_head_err",
                                                               "sharp_head_err", "sharp_head_rel_err", "max_omitted", "sharp_omitted")},
                       **{k: v for f in d for k, v in flat(f"{f}_minus_2k", boot_mean(d[f])).items()})
            rows.append(row)
            if cap in (3, 4, "inf"):
                worse[str(cap)] = (row["mean_head_err_minus_2k_lo"] > 0 or row["sharp_head_err_minus_2k_lo"] > 0) and row["lam_minus_2k"] >= -1e-9
        checks[model] = worse
    table(c.S2 / "c4_cap_monotonicity_replay.csv", rows)
    return dict(verdict="KEEP" if all(all(w.values()) for w in checks.values()) else "KILL", checks=checks, rows=rows)


def c5():
    rows, rho = [], {}
    for model in ("sdar", "llada", "dg"):
        recs = load_obs(model)
        if not recs or not any(r["drift"] for r in recs):
            return dict(verdict="NOT RUN")
        for t in [None] + list(range(1, 9)):
            per, sp, dw = [], [], []
            for r in recs:
                use = [x for x in r["drift"] if t is None or int(x["call"]) - 1 == t]
                if use:
                    a, b = np.concatenate([x["spread"].reshape(-1) for x in use]), np.concatenate([x["dw"].reshape(-1) for x in use])
                    ok = np.isfinite(a) & np.isfinite(b)
                    sp.append(a[ok]); dw.append(b[ok])
                    if ok.sum() > 50 and a[ok].std() > 0:
                        per.append(spearman(a[ok], np.abs(b[ok])))
            if not sp:
                continue
            a, b = np.concatenate(sp), np.concatenate(dw)
            slope = float((a * np.abs(b)).sum() / (a * a).sum())
            rows.append(dict(model=model, steps_after_selection="all" if t is None else t, items=len(sp), head_rows=len(a), spearman_abs=spearman(a, np.abs(b)),
                             **flat("spearman_abs_item_mean", boot_mean(per)), pearson_abs=pearson(a, np.abs(b)), pearson_signed=pearson(a, b),
                             mean_dz_std=float(a.mean()), mean_abs_drift=float(np.abs(b).mean()), mean_drift=float(b.mean()), slope_abs=slope,
                             share_drift_above_dz_std=float((np.abs(b) > a).mean())))
            if t is None:
                rho[model] = rows[-1]["spearman_abs"]
    table(c.S3 / "c5c_drift_tightness.csv", rows)
    return dict(verdict="KEEP" if all(v >= CRITERIA["C5"]["rho"] for v in rho.values()) else "KILL", rho=rho, rows=rows)


def c5a():
    """SDAR code at three skip levels; "collapsed" = the answer ended after one block with at most two tokens."""
    from experiments import gate2j_report  # noqa: F401  (documents the reference table; numbers are read from its records)
    ref = c.REPO / "results/gate2j_fusion_opt_confirm_20261222/stage2_confirm/attempt001/sdar_lbv1_unseen"
    src = {"dense": ref / "native_dense", "allkept_fa4": ref / "allkept_fa4", "locked@95": ref / "a4b_c2_r4", "fix@95": ref / "fixat95"}
    src.update({f"{a}@{s}": c.S3 / f"code/sdar/{d}_{s}" for a, d in (("locked", "a4b_c2_r4"), ("fix", "fix")) for s in (90, 85)})
    recs = {k: {r["idx"]: r for r in c.load_jsonl(p / "records.jsonl")} for k, p in src.items() if (p / "records.jsonl").exists()}
    if not {"locked@90", "locked@85"} <= set(recs):
        return dict(verdict="NOT RUN")
    code = {k for k, r in recs["locked@85"].items()}                          # the 65 code items; the all-kept control ran on fewer
    rows = []
    for arm, rr in recs.items():
        keys = sorted(code & set(rr) & set(recs["dense"]))
        for task in ("lcc", "repobench-p", "both"):
            ks = [k for k in keys if task == "both" or rr[k]["task"] == task]
            tasks = [rr[k]["task"] for k in ks]
            rows.append(dict(arm=arm, task=task, items=len(ks), **flat("score", boot_task_mean([rr[k]["score"] for k in ks], tasks)),
                             **flat("minus_dense", boot_task_mean([rr[k]["score"] - recs["dense"][k]["score"] for k in ks], tasks)),
                             **(flat("minus_locked95", boot_task_mean([rr[k]["score"] - recs["locked@95"][k]["score"] for k in ks], tasks))
                                if len(ks) == sum(task in ("both", recs["locked@95"][k]["task"]) for k in code) and arm != "locked@95" else {}),
                             **flat("minus_dense_per_question", boot_mean([rr[k]["score"] - recs["dense"][k]["score"] for k in ks])),   # paper's convention
                             collapse_rate=float(np.mean([rr[k]["C"] == 1 and rr[k]["T"] <= 2 for k in ks])),
                             N_over_C=sum(rr[k]["N"] for k in ks) / sum(rr[k]["C"] for k in ks), T_mean=float(np.mean([rr[k]["T"] for k in ks])),
                             tile_skip=float(np.mean([rr[k].get("fa4_tile64_skip") or 0 for k in ks]))))
    table(c.S3 / "c5a_sdar_code_recovery.csv", rows)
    return dict(verdict="REPORTED", rows=rows)


def c5b():
    rows = ruler_table({"dev26": ("stage1/adakv_fm_dev26", "stage2/keys_dev26", "stage3/masked_rows_dev26")},
                       ("geo_fp8_r1", "geo_fp8_masked", "geo_fp8_r1_masked", "geo_bf16_r1"))
    if rows:
        table(c.S3 / "c5b_masked_rows_r1.csv", rows)
    return dict(verdict="REPORTED" if rows else "NOT RUN", rows=rows)


# ================================================================================================ C6
def sampler_split():
    """Diagnostic rerun: live time without the host-side sampler work, against the same composed step costs."""
    rows = []
    for p in sorted(c.S1.glob("live_*_*.json")):
        d = c.read(p)
        for cell, v in d["results"].items() if d.get("stage") == "C6a_split" else ():
            for arm in dict.fromkeys(r["arm"] for r in v["runs"]):
                rr = [r for r in v["runs"] if r["arm"] == arm]
                W, C, H = (sum(r[k] for r in rr) for k in ("W_ms", "composed_ms", "sampler_ms"))
                each = [(r["W_ms"] - r["sampler_ms"]) / r["composed_ms"] for r in rr]
                rows.append(dict(cell=cell, arm=arm, runs=len(rr), W_over_composed=W / C, W_over_composed_max=max(r["W_ms"] / r["composed_ms"] for r in rr),
                                 without_sampler=(W - H) / C, without_sampler_min=min(each), without_sampler_max=max(each), sampler_share=H / W,
                                 logit_rows_per_call=sum(r["logit_rows_fetched"] for r in rr) / sum(sum(r["block_calls"]) for r in rr), min_mhz=min(r["min_mhz"] for r in rr)))
    if rows:
        table(c.S1 / "live_sampler_split.csv", rows)
    return rows


def c6a():
    rows, bad = [], []
    for p in sorted(c.S1.glob("live_*_*.json")):
        d = c.read(p)
        if d.get("stage") != "C6a_live":
            continue
        for cell, v in d["results"].items():
            for arm in dict.fromkeys(r["arm"] for r in v["runs"]):
                rr = [r for r in v["runs"] if r["arm"] == arm]
                good = [r for r in rr if r["min_mhz"] >= c.LOCK_MHZ]
                n_lock = len(good)
                if not good:                                         # show the arm with its short clock dips, flagged; the verdict fails
                    bad.append((cell, arm))
                    good = rr
                best = {g: min((r for r in good if r["group"] == g), key=lambda r: r["W_ms"]) for g in sorted({r["group"] for r in good})}
                base = {r["group"]: r["W_ms"] for r in sorted((r for r in v["runs"] if r["arm"] == "dense_std" and r["min_mhz"] >= c.LOCK_MHZ), key=lambda r: -r["W_ms"])}
                ks = [g for g in best if g in base]
                W, comp = [best[g]["W_ms"] for g in best], [best[g]["composed_ms"] for g in best]
                rows.append(dict(cell=cell, model=d["model"], batch=v["batch"], length=d["length"], arm=arm, prompt_batches=len(best), runs=len(rr), runs_at_lock=n_lock,
                                 W_ms=float(np.mean(W)), composed_ms=float(np.mean(comp)), W_over_composed=sum(W) / sum(comp),
                                 W_over_composed_all_runs=sum(r["W_ms"] for r in rr) / sum(r["composed_ms"] for r in rr),
                                 lowest_mean_mhz=min(r["mean_mhz"] for r in rr), lowest_mhz_all_runs=min(r["min_mhz"] for r in rr),
                                 W_over_composed_old_rule=sum(W) / sum(best[g]["composed_eot_ms"] for g in best),
                                 **flat("speedup_vs_dense_std", boot_ratio([base[g] for g in ks], [best[g]["W_ms"] for g in ks])),
                                 calls=float(np.mean([sum(best[g]["block_calls"]) for g in best])), blocks=float(np.mean([len(best[g]["block_calls"]) for g in best])),
                                 gap_ms=v["gap_ms"], min_mhz=min(r["min_mhz"] for r in good), max_power_w=max(r["max_power_w"] for r in good)))
    if not rows:
        return dict(verdict="NOT RUN")
    table(c.S1 / "live_32k_multiblock.csv", rows)
    k = CRITERIA["C6"]
    return dict(verdict="KEEP" if not bad and all(k["low"] <= r["W_over_composed"] <= k["high"] for r in rows) else "KILL", outside=[
        dict(cell=r["cell"], arm=r["arm"], ratio=r["W_over_composed"]) for r in rows if not k["low"] <= r["W_over_composed"] <= k["high"]], no_run_at_lock=bad, rows=rows, sampler_split=sampler_split())


def c6b():
    rows = ruler_table({k: (f"stage1/adakv_fm_{k}",) for k in ("dev26", "n130")}, ("fm_fp8",))
    if rows:
        table(c.S1 / "adakv_fm_ablation.csv", rows)
    return dict(verdict="REPORTED" if rows else "NOT RUN", rows=rows)


def mage():
    p = c.S1 / "mage_step0_scores.json"
    return dict(verdict="REPORTED", **c.read(p)) if p.exists() else dict(verdict="NOT RUN")


TRACKS = dict(C1=c1, C2=c2, C3=c3, C4=c4, C5a=c5a, C5b=c5b, C5c=c5, C6a=c6a, C6b=c6b, MAGE=mage)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tracks", nargs="*", default=list(TRACKS))
    a = ap.parse_args()
    path = c.FINAL / "verdicts.json"
    doc = c.read(path) if path.exists() else {}
    for name in a.tracks or list(TRACKS):
        doc[name] = clean(TRACKS[name]())
        print(name, doc[name]["verdict"], json.dumps(doc[name].get("checks", {}), default=str))
    c.write_public(path, dict(doc, criteria=CRITERIA, utc=c.utc()), exist_ok=True)
