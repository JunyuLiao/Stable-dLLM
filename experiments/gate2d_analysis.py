"""Gate 2D (D-081) CPU analysis: Phase 1 signal audit (Direction 1 / Direction 2) and Phase 2 Pareto tables.

Phase 1 (``phase1``), per (model, cohort) of a run directory with the fixed tiers ``fix@97/95/90/85`` + ``allkept_fa4``:

* parity of ``fix@95`` / ``allkept_fa4`` with prior gates (SDAR / LLaDA dev26: Gate 2M M4 ``geo_full`` / ``allkept_fa4``
  by dev26 index; DG LBv2: Gate 2S-4 merged audit; DG GW-45K: Gate 2M M4-DG ``allkept_fa4``) -- reported, not hidden;
* per-item oracle: the sparsest fixed tier whose score is >= the matched dense (``allkept_fa4``) score (accuracy
  oracle) and the sparsest tier with a bit-identical output (trajectory oracle);
* Direction 1: per-item Call-0 statistics (canvas 1 / call 1 refresh spectra of every GLOBAL layer, ``fix@95`` run;
  layer 0's Call-0 input is identical in every arm) vs the oracle (Spearman), vs ``fix@95`` damage (AUROC) and the
  exact offline simulation of request-level tier rules (a request-level rule that fixes one tier for the request runs
  that tier's trajectory; multi-layer Call-1 statistics make this an approximation for call 1 only);
* Direction 2: exact first-divergence labels (the first sparse call whose input-state hash differs from dense marks the
  previous call as the damaging step: identical input, different native decision); indicator AUROC damage vs healthy
  (pre-divergence sparse calls) and vs every dense call (false-alarm baseline = normal uneven dense step behaviour);
  canvas-level dense variability (calls per canvas, forced commits) vs sparse; refresh value (stale vs fresh residual,
  Jaccard) of within-canvas refreshes.

Phase 2 (``phase2``): per (model, cohort, arm) accuracy, EffKV/call, EffKV/canvas, N/C, realized skip, by stratum, with
item-paired bootstrap CIs vs ``fix@95`` / ``fix@90`` / ``allkept_fa4``.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2d_common as c  # noqa: E402
from experiments.gate2d_runner import arm_dir  # noqa: E402

FIXED = ("fix@97", "fix@95", "fix@90", "fix@85")
TIER_OF = {"fix@97": 0.97, "fix@95": 0.95, "fix@90": 0.90, "fix@85": 0.85}
DENSE = "allkept_fa4"
D1_STATS = ("knee_x", "knee_gain", "knee_y", "ess_sh_n", "ess_r2_n", "ess_sh_umax_n", "k50_n", "k80_n", "k90_n",
            "k95_n", "k90_umax_n", "k95_umax_n", "rmax@95", "rmax@90", "rmax@97", "relw@95", "relw@90",
            "lamcap95_rel", "lam95_rel", "xrel@0.1", "xrel@0.05", "xabs@0.05", "xabs@0.02", "frac_units_local",
            "prompt_tokens")
D1_BUDGET_RULES = {           # request-level, parameter-free: per-unit budget (tiles) from Call-0 layer statistics
    "knee": "knee_B", "ess_sh": "ess_sh_wmean", "ess_r2": "ess_r2_wmean", "ess_sh_umax": "ess_sh_umax_wmean",
    "k90_umax": "k90_umax_wmean", "k95_umax": "k95_umax_wmean", "k80_umax": "k80_umax_wmean",
}
D2_FIELDS = ("n_masked", "n_accept", "forced", "conf_mean", "ent_mean", "conf_max_unacc", "margin_min_unacc",
             "n_near10", "n_near20", "frac_above_half_tau", "n_persist", "frac_conf_down", "mean_dconf", "frac_ent_up",
             "frac_argmax_change", "max_conf_drop")
D2_FIELDS_DG = ("n_accept", "conf_mean", "conf_mean_unacc", "conf_max_unacc", "n_conf90_unacc", "frac_argmax_change",
                "frac_conf_down", "mean_dconf", "d_accept", "lost_accept")


# ================================================================================================ loading
def subdirs(run):
    return sorted(p.name for p in Path(run).iterdir() if p.is_dir() and "_" in p.name and p.name.split("_")[0] in
                  ("sdar", "llada", "dg"))


def load_recs(run, sub):
    """{arm: {idx: record}} of one (model, cohort) of a run (last record wins on a duplicate idx)."""
    out = defaultdict(dict)
    for p in sorted((Path(run) / sub).iterdir()):
        for r in c.load_jsonl(p / "records.jsonl"):
            out[r["arm"]][r["idx"]] = r
    return out


def shard(run, sub, arm, idx):
    p = c.PRIVATE / "shards" / c.run_key(run) / sub / arm_dir(arm) / f"item_{idx:03d}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ekc(r):
    """EffKV/canvas with dense / all-kept = N/C x 1 (every eligible tile read; no discovery)."""
    v = r.get("effkv_per_canvas")
    if v is None and r.get("arm", "").split("#")[0] in (DENSE, "dense_piecewise"):
        return r["N_over_C"]
    return v


def ek(r):
    v = r.get("effkv_per_call")
    if v is None and r.get("arm", "").split("#")[0] in (DENSE, "dense_piecewise"):
        return 1.0
    return v


def mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(v) / len(v) if v else None


def auroc(pos, neg):
    """P(pos > neg) + 0.5 P(tie) (Mann-Whitney); None if a side is empty."""
    pos = [x for x in pos if x is not None]
    neg = [x for x in neg if x is not None]
    if not pos or not neg:
        return None
    import numpy as np
    a, b = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(allv.size)
    sv = allv[order]
    i = 0
    while i < sv.size:
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return float((ranks[:a.size].sum() - a.size * (a.size + 1) / 2) / (a.size * b.size))


# ================================================================================================ parity
def parity(run, sub, recs):
    model, cohort = sub.split("_", 1)
    out = dict(sub=sub, compared=0, equal=0, detail=[])
    mine = {a: recs.get(a, {}) for a in (DENSE, "fix@95")}
    if model in ("sdar", "llada") and cohort == "ruler":
        ref = defaultdict(dict)
        for r in c.load_jsonl(REPO / f"results/gate2m_motivation_ablation_20261217/stage4_m4/attempt001/{model}/"
                                     "records.jsonl"):
            ref[r["arm"]][r["idx"]] = r
        pairs = ((DENSE, "allkept_fa4"), ("fix@95", "geo_full"))
        for a, b in pairs:
            for idx, r in mine[a].items():
                q = ref[b].get(idx)
                if q:
                    out["compared"] += 1
                    out["equal"] += int(q["output_sha256"] == r["output_sha256"] and q["N"] == r["N"])
        out["reference"] = "Gate 2M M4 (allkept_fa4, geo_full) by dev26 index"
    elif model == "dg":
        if cohort == "lbv2":
            from experiments import gate2s2_common as g
            base = REPO / "results/gate2s4_dg_lbv2_complete_20261217/merged/attempt001/dg_lbv2_strat60/audit"
            ref = {a: {r["item_key"]: r for r in c.load_jsonl(base / d / "records.jsonl")}
                   for a, d in ((DENSE, "allkept_fa4"), ("fix@95", "geo_2_disc-fast_95"))}
            keyf = lambda qid: g.item_key("dg_lbv2_strat60", qid)  # noqa: E731
            out["reference"] = "Gate 2S-4 merged audit (allkept_fa4, geo:2:disc=fast@95)"
        else:
            from experiments import gate2m_common as gm
            rr = c.load_jsonl(REPO / "results/gate2m_motivation_ablation_20261217/stage4_m4/attempt001/dg/records.jsonl")
            ref = {DENSE: {r["item_key"]: r for r in rr if r["arm"] == "allkept_fa4"}}
            keyf = lambda qid: gm.item_key("dg", qid)  # noqa: E731
            out["reference"] = "Gate 2M M4-DG allkept_fa4 (fix@95 has no prior GW-45K reference: M4-DG used B = 64)"
        for a, refs in ref.items():
            for idx, r in mine[a].items():
                sh = shard(run, sub, a, idx)
                q = refs.get(keyf(sh["item"])) if sh else None
                if q:
                    out["compared"] += 1
                    same = q["output_sha256"] == r["output_sha256"] and q["N"] == r["N"]
                    out["equal"] += int(same)
                    out["detail"].append(dict(arm=a, idx=idx, equal=same, N=r["N"], N_ref=q["N"], T=r["T"],
                                              T_ref=q.get("T")))
    out["detail"] = out["detail"][:12]
    return out


# ================================================================================================ Direction 1
def call0_stats(sh):
    """Per-item Call-0 statistics: layer means over the canvas 1 / call 1 refreshes (normalized by m0 where the raw
    statistic is a per-unit tile count)."""
    ents = [e for e in (sh.get("refresh_log") or []) if e["c"] == 1 and e["t"] == 1]
    if not ents:
        return None
    rows = []
    for e in ents:
        s, m0 = e["spec"], e["spec"]["m0"]
        r = dict(knee_x=s["knee_x"], knee_gain=s["knee_gain"], knee_y=s["knee_y"],
                 ess_sh_n=s["ess_sh_wmean"] / m0, ess_r2_n=s["ess_r2_wmean"] / m0,
                 ess_sh_umax_n=s["ess_sh_umax_wmean"] / m0, k50_n=s["k50_wmean"] / m0, k80_n=s["k80_wmean"] / m0,
                 k90_n=s["k90_wmean"] / m0, k95_n=s["k95_wmean"] / m0, k90_umax_n=s["k90_umax_wmean"] / m0,
                 k95_umax_n=s["k95_umax_wmean"] / m0, frac_units_local=s.get("frac_units_local"))
        for t in ("97", "95", "90"):
            r[f"rmax@{t}"] = s.get(f"rmax@{t}")
            r[f"relw@{t}"] = s.get(f"relw@{t}")
        r["lamcap95_rel"] = s["lamcap@95"] / s["lam0"] if s.get("lam0") else None
        r["lam95_rel"] = s["lam@95"] / s["lam0"] if s.get("lam0") else None
        for lv in ("0.1", "0.05"):
            r[f"xrel@{lv}"] = s.get(f"xrel@{lv}")
        for lv in ("0.05", "0.02"):
            r[f"xabs@{lv}"] = s.get(f"xabs@{lv}")
        for k, src in D1_BUDGET_RULES.items():
            r[f"B_{k}"] = s[src]
        r.update(tiles=s.get("tiles"), m0=m0)
        rows.append(r)
    out = {k: mean([r[k] for r in rows]) for k in rows[0]}
    out["layer0"] = rows[0]
    out["layers"] = len(rows)
    return out


def snap_rule(b, tiles, m0):
    """Sparsest fixed tier whose frozen per-unit budget covers ``b`` (clamped to [0.85, 0.97])."""
    from experiments.gate2d_spectrum import prefix_budget
    for t in (0.97, 0.95, 0.90, 0.85):
        if prefix_budget(tiles, tiles - m0, t) >= b:
            return t
    return 0.85


# ================================================================================================ Direction 2
def first_divergence(steps_s, steps_d):
    """Index j of the first call whose input-state hash differs (None if never within the shorter trajectory)."""
    n = min(len(steps_s), len(steps_d))
    for j in range(n):
        if steps_s[j].get("in_hash") != steps_d[j].get("in_hash"):
            return j
    return None if len(steps_s) == len(steps_d) else n


def canvas_calls(steps):
    cnt = defaultdict(int)
    for s in steps:
        cnt[s["c"]] += 1
    return [cnt[k] for k in sorted(cnt)]


# ================================================================================================ Phase 1
def phase1(run, out_dir):
    run, out_dir = Path(run).resolve(), Path(out_dir)
    audit_rows, item_rows, summary = [], [], {}
    for sub in subdirs(run):
        model, cohort = sub.split("_", 1)
        recs = load_recs(run, sub)
        if DENSE not in recs:
            continue
        idxs = sorted(set.intersection(*[set(recs[a]) for a in (DENSE,) + FIXED if a in recs]))
        par = parity(run, sub, recs)
        # ---------------------------------------------------------------- fixed tiers + oracle
        items = []
        for i in idxs:
            d = recs[DENSE][i]
            it = dict(model=model, cohort=cohort, idx=i, item_key=d["item_key"], stratum=d.get("stratum"),
                      prompt_tokens=d.get("prompt_tokens"), score_dense=d["score"], NC_dense=d["N_over_C"],
                      T_dense=d["T"])
            for a in FIXED:
                r = recs[a][i]
                tag = a.split("@")[1]
                it.update({f"score_{tag}": r["score"], f"NC_{tag}": r["N_over_C"], f"ek_{tag}": ek(r),
                           f"ekc_{tag}": ekc(r), f"same_{tag}": r["output_sha256"] == d["output_sha256"]})
            ok = [a for a in FIXED if recs[a][i]["score"] >= d["score"]]
            it["oracle_acc"] = ok[0] if ok else DENSE
            same = [a for a in FIXED if recs[a][i]["output_sha256"] == d["output_sha256"]]
            it["oracle_traj"] = same[0] if same else DENSE
            it["oracle_rank"] = (FIXED + (DENSE,)).index(it["oracle_acc"])
            o = recs[it["oracle_acc"]][i]
            it.update(oracle_score=o["score"], oracle_ekc=ekc(o), oracle_ek=ek(o))
            best = max(recs[a][i]["score"] for a in FIXED)          # sparse-tier-only oracle (no dense fallback)
            ot = ok[0] if ok else [a for a in FIXED if recs[a][i]["score"] == best][0]
            o2 = recs[ot][i]
            it.update(oracle_tiers=ot, oracle_tiers_score=o2["score"], oracle_tiers_ekc=ekc(o2), oracle_tiers_ek=ek(o2))
            sh = shard(run, sub, "fix@95", i)
            st = call0_stats(sh) if sh else None
            if st:
                for k in D1_STATS:
                    it[f"s_{k}"] = st.get(k) if k != "prompt_tokens" else d.get("prompt_tokens")
                for k in D1_BUDGET_RULES:
                    it[f"rule_{k}"] = snap_rule(st[f"B_{k}"], st["tiles"], st["m0"])
                    it[f"rule0_{k}"] = snap_rule(st["layer0"][f"B_{k}"], st["layer0"]["tiles"], st["layer0"]["m0"])
            items.append(it)
        item_rows += items
        n = len(items)
        if not n:
            continue
        summ = dict(n=n, parity=par)
        if "dense_piecewise" in recs:                     # matched native dense vs the all-kept sparse consumer
            dp = recs["dense_piecewise"]
            both = [i for i in idxs if i in dp]
            summ["dense_vs_allkept"] = dict(
                items=len(both), identical_output=sum(dp[i]["output_sha256"] == recs[DENSE][i]["output_sha256"]
                                                      for i in both),
                score_dense=mean([dp[i]["score"] for i in both]), score_allkept=mean([recs[DENSE][i]["score"] for i in both]),
                NC_dense=mean([dp[i]["N_over_C"] for i in both]), NC_allkept=mean([recs[DENSE][i]["N_over_C"] for i in both]))
        for a in (DENSE,) + FIXED:
            rs = [recs[a][i] for i in idxs]
            summ[a] = dict(score=mean([r["score"] for r in rs]), ek=mean([ek(r) for r in rs]),
                           ekc=mean([ekc(r) for r in rs]), NC=mean([r["N_over_C"] for r in rs]),
                           T=mean([r["T"] for r in rs]), skip=mean([r.get("skip") for r in rs]))
        summ["oracle_acc"] = dict(score=mean([x["oracle_score"] for x in items]), ekc=mean([x["oracle_ekc"] for x in items]),
                                  ek=mean([x["oracle_ek"] for x in items]),
                                  tiers={a: sum(x["oracle_acc"] == a for x in items) for a in FIXED + (DENSE,)})
        summ["oracle_traj"] = {a: sum(x["oracle_traj"] == a for x in items) for a in FIXED + (DENSE,)}
        summ["oracle_tiers"] = dict(score=mean([x["oracle_tiers_score"] for x in items]),
                                    ekc=mean([x["oracle_tiers_ekc"] for x in items]),
                                    ek=mean([x["oracle_tiers_ek"] for x in items]),
                                    tiers={a: sum(x["oracle_tiers"] == a for x in items) for a in FIXED})
        # ---------------------------------------------------------------- Direction 1 audit
        dmg95 = [int(x["score_95"] < x["score_dense"]) for x in items]
        for k in D1_STATS:
            vals = [x.get(f"s_{k}") for x in items]
            if all(v is None for v in vals):
                continue
            pairs = [(v, x) for v, x in zip(vals, items) if v is not None]
            sp_or = c.spearman([v for v, _ in pairs], [x["oracle_rank"] for _, x in pairs])
            sp_d95 = c.spearman([v for v, _ in pairs], [x["score_dense"] - x["score_95"] for _, x in pairs])
            pos = [v for v, x in pairs if x["score_95"] < x["score_dense"]]
            neg = [v for v, x in pairs if x["score_95"] >= x["score_dense"]]
            audit_rows.append(dict(direction="D1", model=model, cohort=cohort, signal=k, granularity="request (Call-0 "
                                   "layer mean)", n_items=len(pairs), n_pos=len(pos), n_neg=len(neg),
                                   spearman_vs_oracle_rank=sp_or, spearman_vs_damage95=sp_d95,
                                   auroc_damage95=auroc(pos, neg), value_mean=mean(vals),
                                   value_min=min(v for v, _ in pairs), value_max=max(v for v, _ in pairs)))
        rules = {}
        for k in D1_BUDGET_RULES:
            for pre in ("rule", "rule0"):
                tiers = [x.get(f"{pre}_{k}") for x in items]
                if any(t is None for t in tiers):
                    continue
                arms = [f"fix@{int(round(t * 100))}" for t in tiers]
                rs = [recs[a][x["idx"]] for a, x in zip(arms, items)]
                rules[f"{pre}:{k}"] = dict(score=mean([r["score"] for r in rs]), ekc=mean([ekc(r) for r in rs]),
                                           ek=mean([ek(r) for r in rs]),
                                           tiers={a: arms.count(a) for a in FIXED})
        summ["d1_rules_simulated"] = rules
        summ["damage95_items"] = sum(dmg95)
        # ---------------------------------------------------------------- Direction 2 audit
        fields = D2_FIELDS_DG if model == "dg" else D2_FIELDS
        dense_steps, div = [], []
        pos_v, heal_v = defaultdict(list), defaultdict(list)
        dense_cc, sparse_cc = [], defaultdict(list)
        per_item_d2 = []
        for i in idxs:
            sd = shard(run, sub, DENSE, i)
            if not sd:
                continue
            stp_d = [s for s in sd["step_summary"] if not s.get("enc")]
            prv_d = [p for p in sd["steps"] if not p.get("enc")]
            for s, p in zip(stp_d, prv_d):
                s = dict(s, in_hash=p.get("in_hash"))
                dense_steps.append(s)
            dense_cc += canvas_calls(stp_d)
            for a in FIXED:
                ss = shard(run, sub, a, i)
                if not ss:
                    continue
                stp_s = [s for s in ss["step_summary"] if not s.get("enc")]
                prv_s = [p for p in ss["steps"] if not p.get("enc")]
                sparse_cc[a] += canvas_calls(stp_s)
                j = first_divergence(prv_s, prv_d)
                rec_s, rec_d = recs[a][i], recs[DENSE][i]
                div.append(dict(arm=a, idx=i, j=j, n_s=len(prv_s), n_d=len(prv_d),
                                damaged=rec_s["score"] < rec_d["score"], gained=rec_s["score"] > rec_d["score"],
                                nc_ratio=rec_s["N_over_C"] / max(rec_d["N_over_C"], 1e-9)))
                if j is not None and j >= 1:
                    for f in fields:
                        pos_v[f].append(stp_s[j - 1].get(f))
                        heal_v[f] += [stp_s[k].get(f) for k in range(j - 1)]
                per_item_d2.append(dict(arm=a, idx=i, damaged=rec_s["score"] < rec_d["score"],
                                        **{f: mean([s.get(f) for s in stp_s if s.get(f) is not None]) for f in fields}))
        dens_v = {f: [s.get(f) for s in dense_steps] for f in fields}
        for f in fields:
            dv = [v for v in dens_v[f] if v is not None]
            pv = [v for v in pos_v[f] if v is not None]
            med = sorted(pv)[len(pv) // 2] if pv else None
            alarm = (sum(1 for v in dv if v >= med) / len(dv)) if (dv and med is not None) else None
            dmg_items = [x[f] for x in per_item_d2 if x["damaged"]]
            ok_items = [x[f] for x in per_item_d2 if not x["damaged"]]
            audit_rows.append(dict(direction="D2", model=model, cohort=cohort, signal=f, granularity="step",
                                   n_items=len(idxs), n_pos=len(pv), n_neg=len([v for v in heal_v[f] if v is not None]),
                                   auroc_damage_vs_healthy=auroc(pos_v[f], heal_v[f]),
                                   auroc_damage_vs_dense=auroc(pos_v[f], dens_v[f]),
                                   dense_alarm_rate_at_damage_median=alarm,
                                   auroc_item_damaged_vs_not=auroc(dmg_items, ok_items),
                                   value_mean=mean(dv)))
        jd = [d for d in div if d["j"] is not None]
        summ["d2"] = dict(
            pairs=len(div), diverged=len(jd), never_diverged=len(div) - len(jd),
            first_div_call_median=sorted(d["j"] for d in jd)[len(jd) // 2] if jd else None,
            first_div_frac_of_traj=mean([d["j"] / max(d["n_d"], 1) for d in jd]),
            damaged_items={a: sum(d["damaged"] for d in div if d["arm"] == a) for a in FIXED},
            gained_items={a: sum(d["gained"] for d in div if d["arm"] == a) for a in FIXED},
            nc_ratio_mean={a: mean([d["nc_ratio"] for d in div if d["arm"] == a]) for a in FIXED},
            dense_calls_per_canvas=dict(mean=mean(dense_cc), cv=_cv(dense_cc), max=max(dense_cc) if dense_cc else None),
            sparse_calls_per_canvas={a: dict(mean=mean(v), cv=_cv(v)) for a, v in sparse_cc.items()},
            dense_forced_rate=mean([s.get("forced") for s in dense_steps]) if model != "dg" else None)
        # ---------------------------------------------------------------- refresh value (within-canvas refreshes)
        rv = defaultdict(list)
        for i in idxs:
            sh = shard(run, sub, "fix@95", i)
            for e in (sh or {}).get("refresh_log") or []:
                v = e.get("value")
                if v:
                    for k in ("jaccard", "stale_rmax", "fresh_rmax", "stale_relw", "fresh_relw"):
                        if v.get(k) is not None:
                            rv[k].append(v[k])
        summ["refresh_value_fix95"] = {k: dict(mean=mean(v), n=len(v)) for k, v in rv.items()}
        summary[sub] = summ
    out_dir.mkdir(parents=True, exist_ok=True)
    c.write_csv(out_dir / "phase1_signal_audit.csv", audit_rows,
                columns=["direction", "model", "cohort", "signal", "granularity", "n_items", "n_pos", "n_neg",
                         "spearman_vs_oracle_rank", "spearman_vs_damage95", "auroc_damage95", "auroc_damage_vs_healthy",
                         "auroc_damage_vs_dense", "dense_alarm_rate_at_damage_median", "auroc_item_damaged_vs_not",
                         "value_mean", "value_min", "value_max"])
    c.write_csv(out_dir / "phase1_items.csv", item_rows)
    c.write_csv(out_dir / "phase1_call0_variance.csv", call0_variance(run))
    c.write_public(out_dir / "phase1_summary.json", dict(run=c.rel(run), utc=c.utc(), **c.git_identity(),
                                                         subs=summary))
    return summary, audit_rows, item_rows


def _cv(v):
    v = [x for x in v if x is not None]
    if len(v) < 2:
        return None
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 / m if m else None


# ================================================================================================ Phase 2
def merged(runs):
    """{sub: {arm: {item_key: record}}} over several run directories (an arm present in several runs: later wins)."""
    out = defaultdict(lambda: defaultdict(dict))
    for run in runs:
        run = Path(run).resolve()
        for sub in subdirs(run):
            for arm, by in load_recs(run, sub).items():
                for r in by.values():
                    out[sub][arm][r["item_key"]] = dict(r, _run=c.rel(run))
    return out


VARIANCE_KEYS = ("lamcap@95", "rmax@95", "relw@95", "knee_x", "ess_r2_wmean", "k90_umax_wmean", "xrel@0.1")


def two_way(M):
    """Fractions of the total sum of squares of an items x layers matrix explained by the item (request) main effect,
    the layer main effect and their interaction (balanced two-way decomposition, one observation per cell)."""
    I, L = len(M), len(M[0])
    g = sum(map(sum, M)) / (I * L)
    im = [sum(r) / L for r in M]
    lm = [sum(M[i][j] for i in range(I)) / I for j in range(L)]
    tot = sum((M[i][j] - g) ** 2 for i in range(I) for j in range(L))
    if tot <= 0:
        return None
    si = L * sum((x - g) ** 2 for x in im)
    sl = I * sum((x - g) ** 2 for x in lm)
    return dict(item=si / tot, layer=sl / tot, interaction=1 - (si + sl) / tot)


def call0_variance(run, arm="fix@95"):
    """Request vs layer share of the variance of Call-0 spectrum statistics (first refresh of canvas 1, per layer)."""
    run = Path(run)
    rows = []
    for sub in subdirs(run):
        specs = []
        for idx in sorted(load_recs(run, sub).get(arm, {})):
            sh = shard(run, sub, arm, idx)
            if sh:
                specs.append({e["l"]: e["spec"] for e in sh.get("refresh_log") or [] if e["c"] == 1 and e["t"] == 1})
        specs = [s for s in specs if s]
        if len(specs) < 3:
            continue
        layers = sorted(set.intersection(*[set(s) for s in specs]))
        model, cohort = sub.split("_", 1)
        for key in VARIANCE_KEYS:
            M = [[s[l].get(key) for l in layers] for s in specs]
            if any(x is None or (isinstance(x, float) and math.isnan(x)) for r in M for x in r):
                continue
            d = two_way([[float(x) for x in r] for r in M])
            if d:
                rows.append(dict(model=model, cohort=cohort, statistic=key, items=len(specs), layers=len(layers),
                                 **{f"share_{k}": round(v, 4) for k, v in d.items()}))
    return rows


def mmx_receipt(runs, arms=("mmx:95", "mmx:95:canary"), level=0.95, obj="lamcap"):
    """Out-of-sample check of the cross-layer minimax allocation inside its own trajectories: at every refresh after
    the solve point (canvas 1 / call 1), compare the chosen per-layer tiers with the counterfactual uniform ``level``
    on the logged spectra: worst-layer objective, summed budget, mean mass-weighted residual."""
    rows = []
    for run in runs:
        run = Path(run)
        if not run.exists():
            continue
        for sub in subdirs(run):
            recs = load_recs(run, sub)
            for arm in arms:
                acc = defaultdict(list)
                for idx in sorted(recs.get(arm, {})):
                    sh = shard(run, sub, arm, idx)
                    if not sh:
                        continue
                    ev = defaultdict(dict)
                    for e in sh.get("refresh_log") or []:
                        ev[(e["c"], e["t"])][e["l"]] = e
                    for (cc, t), lay in sorted(ev.items()):
                        if (cc, t) == (1, 1) or len(lay) < 2:
                            continue
                        tiers = {l: e["tier"] for l, e in lay.items()}
                        if all(abs(x - level) < 1e-9 for x in tiers.values()):
                            continue

                        def g(e, tier, key):
                            return float(e["spec"][f"{key}@{int(round(tier * 100))}"])
                        acc["canvas1" if cc == 1 else "later_canvases"].append((
                            max(g(e, tiers[l], obj) for l, e in lay.items()), max(g(e, level, obj) for e in lay.values()),
                            sum(g(e, tiers[l], "B") for l, e in lay.items()), sum(g(e, level, "B") for e in lay.values()),
                            mean([g(e, tiers[l], "relw") for l, e in lay.items()]),
                            mean([g(e, level, "relw") for e in lay.values()])))
                model, cohort = sub.split("_", 1)
                for scope, v in acc.items():
                    n = len(v)
                    rows.append(dict(model=model, cohort=cohort, arm=arm, scope=scope, refreshes=n,
                                     worst_layer_obj=mean([x[0] for x in v]), worst_layer_obj_uniform=mean([x[1] for x in v]),
                                     frac_refreshes_worst_lower=sum(x[0] < x[1] - 1e-12 for x in v) / n,
                                     budget_ratio=sum(x[2] for x in v) / sum(x[3] for x in v),
                                     mean_relw=mean([x[4] for x in v]), mean_relw_uniform=mean([x[5] for x in v]),
                                     run=c.rel(run)))
    return rows


POOLS = (("deterministic", ("sdar_ruler", "llada_ruler", "llada_lbv2")),
         ("dg_gw45k_all_seeds", ("dg_gw45k", "dg_gw45k_s43", "dg_gw45k_s44")),
         ("dg_all", ("dg_lbv2", "dg_gw45k", "dg_gw45k_s43", "dg_gw45k_s44")),
         ("all", ("sdar_ruler", "llada_ruler", "llada_lbv2", "dg_lbv2", "dg_gw45k", "dg_gw45k_s43", "dg_gw45k_s44")))


def sign_test(wins, losses):
    """Exact two-sided binomial sign test on discordant pairs."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def cluster_bootstrap(diffs, clusters, seed, reps=10000):
    """Mean of ``diffs`` with a percentile CI from resampling clusters (items pooled over seeds share a cluster)."""
    import random
    by = defaultdict(list)
    for d, k in zip(diffs, clusters):
        by[k].append(d)
    keys = sorted(by)
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        v = [x for k in pick for x in by[k]]
        stats.append(sum(v) / len(v))
    stats.sort()
    return sum(diffs) / len(diffs), stats[int(0.025 * (reps - 1))], stats[int(0.975 * (reps - 1))]


def pooled(runs, arms=("mmx:95", "fix@95:canary", "fix@95:r8", "mmx:95:canary", "d2s:near_any:97/95", "fix@97",
                       "fix@90", DENSE), refs=("fix@95", "fix@97", DENSE)):
    """Post-hoc pooled paired comparisons over cohorts (and GW seeds), clustered by item (seed suffix stripped)."""
    M = merged(runs)
    rows = []
    for name, subs in POOLS:
        for arm in arms:
            for ref in refs:
                if arm == ref:
                    continue
                da, de, dw, cl, wins, losses = [], [], [], [], 0, 0
                used = []
                for sub in subs:
                    m = M.get(sub, {})
                    if arm not in m or ref not in m:
                        continue
                    common = sorted(set(m[arm]) & set(m[ref]))
                    if common:
                        used.append(sub)
                    for k in common:
                        a, b = m[arm][k], m[ref][k]
                        d = a["score"] - b["score"]
                        da.append(d)
                        de.append(ekc(a) / ekc(b) - 1)
                        dw.append(ekr(a) / ekr(b) - 1)
                        cl.append(f"{sub.split('_')[0]}:{k.split(':s')[0]}")
                        wins, losses = wins + (d > 0), losses + (d < 0)
                if len(da) < 2:
                    continue
                acc = cluster_bootstrap(da, cl, c.BOOT_SEED)
                eff = cluster_bootstrap(de, cl, c.BOOT_SEED)
                req = cluster_bootstrap(dw, cl, c.BOOT_SEED)
                rows.append(dict(pool=name, cohorts=";".join(used), arm=arm, ref=ref, n_pairs=len(da),
                                 n_clusters=len(set(cl)), d_acc=acc[0], d_acc_lo=acc[1], d_acc_hi=acc[2],
                                 wins=wins, losses=losses, sign_test_p=sign_test(wins, losses),
                                 rel_effkv_canvas=eff[0], rel_effkv_canvas_lo=eff[1], rel_effkv_canvas_hi=eff[2],
                                 rel_effkv_request=req[0], rel_effkv_request_lo=req[1], rel_effkv_request_hi=req[2]))
    return rows


RULER_FAMILY = (("niah", "retrieval"), ("cwe", "aggregation"), ("fwe", "aggregation"), ("vt", "tracking"),
                ("qa", "qa"))


def bucket(r):
    """Reporting bucket: LongBench-v2 / GraphWalks length or problem stratum; RULER task family."""
    if r.get("cohort") == "ruler":
        t = str(r.get("task") or "")
        return next((f for p, f in RULER_FAMILY if t.startswith(p)), "other")
    return r.get("stratum")


def ekr(r):
    """Attention work per request in dense-call units: N x EffKV/call (charges extra canvases, e.g. runaway output)."""
    e = ek(r)
    return None if e is None else e * r["N"]


def at_cap(r):
    """1 if the request stopped at the output-token cap instead of the native stop rule."""
    if r.get("finish_reason") is not None:
        return float(r["finish_reason"] == "length")
    if r.get("at_cap") is not None:
        return float(bool(r["at_cap"]))
    return None


def held(r):
    """Scheduled layer refreshes the temporal control held (no discovery), when the arm has one."""
    v = r.get("vetoed_refreshes")
    return r.get("ctrl_vetoed_layer_refreshes") if v is None else v


def phase2(runs, out_csv, refs=("fix@95", "fix@90", "fix@97", DENSE), only=None):
    """Per (model, cohort, arm[, stratum]) Pareto rows with item-paired bootstrap CIs vs the reference arms, merging
    several run directories by public item key (fixed-tier controls from Phase 1 pair with Phase 2 dynamic arms on
    the same items in the same deterministic runtime)."""
    rows = []
    for sub, recs in sorted(merged(runs).items()):
        model, cohort = sub.split("_", 1)
        for arm, by in sorted(recs.items()):
            if only and arm not in only and arm not in refs:
                continue
            strata = sorted({bucket(r) for r in by.values()}, key=str)
            for st in [None] + (strata if len(strata) > 1 else []):
                keys = sorted(k for k, r in by.items() if st is None or bucket(r) == st)
                rs = [by[k] for k in keys]
                row = dict(model=model, cohort=cohort, stratum=st or "all", arm=arm, n=len(rs),
                           accuracy=mean([r["score"] for r in rs]), effkv_per_call=mean([ek(r) for r in rs]),
                           effkv_per_canvas=mean([ekc(r) for r in rs]), N_over_C=mean([r["N_over_C"] for r in rs]),
                           N=mean([r["N"] for r in rs]), T=mean([r["T"] for r in rs]),
                           effkv_per_request=mean([ekr(r) for r in rs]), cap_hit_rate=mean([at_cap(r) for r in rs]),
                           realized_skip=mean([r.get("skip") for r in rs]),
                           mean_tier=mean([r.get("mean_tier") for r in rs]),
                           forced_refreshes=mean([r.get("forced_refreshes") for r in rs]),
                           layer_refreshes=mean([r.get("refreshes") for r in rs]),
                           held_refreshes=mean([held(r) for r in rs]),
                           runs=";".join(sorted({r["_run"].split("/", 2)[-1] for r in rs})))
                for ref in refs:
                    if ref == arm or ref not in recs:
                        continue
                    common = [k for k in keys if k in recs[ref]]
                    if len(common) < 2:
                        continue
                    tag = ref.replace("@", "").replace("allkept_fa4", "dense")
                    b = c.paired_bootstrap([by[k]["score"] for k in common], [recs[ref][k]["score"] for k in common],
                                           seed=c.BOOT_SEED)
                    e = c.paired_bootstrap([ekc(by[k]) for k in common], [ekc(recs[ref][k]) for k in common],
                                           seed=c.BOOT_SEED)
                    w = c.paired_bootstrap([ekr(by[k]) for k in common], [ekr(recs[ref][k]) for k in common],
                                           seed=c.BOOT_SEED)
                    row.update({f"d_ekr_vs_{tag}": w["delta"], f"d_ekr_vs_{tag}_lo": w["ci_lo"],
                                f"d_ekr_vs_{tag}_hi": w["ci_hi"]})
                    q = c.paired_bootstrap([by[k]["N_over_C"] for k in common],
                                           [recs[ref][k]["N_over_C"] for k in common], seed=c.BOOT_SEED)
                    row.update({f"d_acc_vs_{tag}": b["delta"], f"d_acc_vs_{tag}_lo": b["ci_lo"],
                                f"d_acc_vs_{tag}_hi": b["ci_hi"], f"d_ekc_vs_{tag}": e["delta"],
                                f"d_ekc_vs_{tag}_lo": e["ci_lo"], f"d_ekc_vs_{tag}_hi": e["ci_hi"],
                                f"d_nc_vs_{tag}": q["delta"], f"d_nc_vs_{tag}_lo": q["ci_lo"],
                                f"d_nc_vs_{tag}_hi": q["ci_hi"], f"n_paired_vs_{tag}": len(common)})
                rows.append(row)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("d_") or k.startswith("n_paired"), k))
    head = ["model", "cohort", "stratum", "arm", "n", "accuracy", "effkv_per_call", "effkv_per_canvas", "N_over_C", "N",
            "T", "effkv_per_request", "cap_hit_rate", "realized_skip", "mean_tier", "forced_refreshes", "layer_refreshes", "held_refreshes", "runs"]
    c.write_csv(out_csv, rows, columns=head + [k for k in cols if k not in head])
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("phase1")
    a.add_argument("--run", default=str(c.PHASE1.parent / "attempt002"))
    a.add_argument("--out", default=str(c.FINAL))
    b = sub.add_parser("phase2")
    b.add_argument("--runs", nargs="+", required=True)
    b.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "phase1":
        s, _, _ = phase1(args.run, args.out)
        print(json.dumps({k: dict(n=v["n"], parity=f"{v['parity']['equal']}/{v['parity']['compared']}")
                          for k, v in s.items()}))
    else:
        rows = phase2(args.runs, args.out)
        print(len(rows), "rows")


if __name__ == "__main__":
    main()
