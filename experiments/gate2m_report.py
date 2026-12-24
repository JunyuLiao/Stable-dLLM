"""Gate 2M (D-072) CPU reporting: Stage 0C ``m1_dense_seed_dilution.csv`` (public Gate 2S-1 / 2S-2 summary CSVs only)
and the Stage 5 aggregation of every Gate 2M record into the 10 publication CSVs, ``master_motivation_ablation.md``,
``summary.md``, ``go_no_go.json`` and the closeout receipts.

Subcommands: ``stage0c`` | ``final`` | ``privacy``.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2m_common as c  # noqa: E402

G2S1_FINAL = REPO / "results/gate2s1_paper_sota_e2e_20261215/final_report/attempt001"
G2S2_FINAL = REPO / "results/gate2s2_dg_fair_sota_20261216/final_report/attempt001"
# Public summary CSVs explicitly allowed by the D-072 handoff for Stage 0C (read-only; aggregate rows only).
DILUTION_SOURCES = (
    ("sdar", "ruler32k", G2S1_FINAL / "ruler32k_sdar_full28.csv", "native_dense"),
    ("sdar", "longbench_v2", G2S1_FINAL / "longbenchv2_sdar_fair.csv", "native_dense"),
    ("llada", "ruler32k", G2S1_FINAL / "ruler32k_llada_full28.csv", "native_dense"),
    ("llada", "ruler128k", G2S1_FINAL / "ruler128k_llada_full28.csv", "native_dense"),
    ("llada", "longbench_v2", G2S1_FINAL / "longbenchv2_llada_strat100_fair.csv", "native_dense"),
    ("dg", "ruler32k", G2S2_FINAL / "dg_ruler32k_full22.csv", "dense_full_fix51994"),
    ("dg", "ruler128k", G2S2_FINAL / "dg_ruler128k_full22.csv", "dense_full_fix51994"),
    ("dg", "gw90k_bfs", G2S2_FINAL / "dg_gw90k_bfs_live_e2e.csv", "dense_full_fix51994"),
)
SOTA_F = (("SparseD_f_dense", "sota:sparse_d@nom95"), ("MAGE_f_dense", "sota:mage@nom95"),
          ("StepDLLM_f_dense", "sota:step_dllm@nom95"))
STEP_DELTA = {"sdar": 6, "llada": 6, "dg": 10}      # Step-dLLM dense-anchor period round(0.2 * S_nominal)


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def cmd_stage0c(args):
    """``m1_dense_seed_dilution.csv``: per (model, benchmark) the dense trajectory's ``N / C``, the dense-call share of
    any Call-0-dense one-shot method along it (``f_dense_1call = C / N``), the measured dense layer-call share of the
    SparseD / MAGE / Step-dLLM ``@nom95`` arms (Gate 2S-1 ``dense_layer_call_frac``; Gate 2S-2
    ``dense_layer_call_share``, 5 GLOBAL layers) and ``geo_f_dense = 0`` (Primal never runs a dense call). Where a
    panel has no SOTA rows (DG GW-90K) the SOTA shares are projected from the dense trajectory (SparseD / MAGE
    ``C / N``; Step-dLLM ``ceil((N/C) / Delta) / (N/C)``) and labelled ``projected``."""
    rows = []
    for model, bench, path, dense_arm in DILUTION_SOURCES:
        recs = {r["arm"]: r for r in csv.DictReader(open(path))}
        d = recs[dense_arm]
        nc = _f(d["N_over_C"])
        row = dict(model=model, benchmark=bench, dense_arm=dense_arm, dense_N_over_C=nc,
                   f_dense_1call=None if not nc else 1 / nc)
        sources = []
        for col, arm in SOTA_F:
            r = recs.get(arm)
            v = None
            if r is not None:
                v = _f(r.get("dense_layer_call_frac")) if "dense_layer_call_frac" in r else \
                    _f(r.get("dense_layer_call_share"))
            if v is not None:
                sources.append("measured")
            else:
                if col == "StepDLLM_f_dense":
                    v = math.ceil(nc / STEP_DELTA[model]) / nc
                else:
                    v = 1 / nc
                sources.append("projected")
            row[col] = v
        row["geo_f_dense"] = 0.0
        row["sota_f_source"] = "measured" if set(sources) == {"measured"} else \
            ("projected" if set(sources) == {"projected"} else "mixed")
        row["source_csv"] = str(path.relative_to(REPO))
        row["scope"] = "all layers" if model != "dg" else "5 GLOBAL layers"
        rows.append(row)
    cols = ["model", "benchmark", "dense_N_over_C", "f_dense_1call", "SparseD_f_dense", "MAGE_f_dense",
            "StepDLLM_f_dense", "geo_f_dense", "sota_f_source", "dense_arm", "scope", "source_csv"]
    out = Path(args.out) if args.out else c.S0 / "m1_dense_seed_dilution.csv"
    c.write_csv(out, rows, cols)
    for r in rows:
        print(r["model"], r["benchmark"], round(r["dense_N_over_C"], 3), round(r["f_dense_1call"], 4),
              {k: round(r[k], 4) for k, _ in SOTA_F}, r["sota_f_source"])
    return rows


# ================================================================================================ Stage 5
MODELS = ("sdar", "llada", "dg")
CALL_BUCKETS = ("Call 0", "Call 1", "Call 2", "Call 3", "Call 4+")
RMAX_BINS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)        # handoff bins (addendum 002)
R_BINS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
M2_CONTROL_ARMS = ("allkept_fa4", "sota:allkept_exact")
SPARSE_M2 = {"sdar": ("geo:2:disc=fast@95", "em:1@95", "sota:mage@nom95", "sota:sparse_d@nom95",
                      "sota:flashblock_sparsed@nom95", "sota:step_dllm@nom95"),
             "dg": ("primal_b64", "em1_b64", "sota:mage@nom95", "sota:sparse_d@nom95",
                    "sota:flashblock_sparsed@nom95", "sota:step_dllm@nom95")}
SPARSE_M2["llada"] = SPARSE_M2["sdar"]
DENSE_M2 = {"sdar": "native_dense", "llada": "native_dense", "dg": "dense_piecewise"}
ARM_LABEL = {"geo:2:disc=fast@95": "geo@95 (Primal)", "primal_b64": "geo B=64 (Primal)", "em:1@95": "em:1@95",
             "em1_b64": "em:1 B=64"}


def _np():
    import numpy as np
    return np


def nanmean(v):
    np = _np()
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else None


def pct(v, q):
    np = _np()
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q)) if v.size else None


def tertiles(layers):
    np = _np()
    parts = np.array_split(np.asarray(sorted(layers)), 3)
    names = ("early", "mid", "late")
    return {int(l): names[i] for i, part in enumerate(parts) for l in part}


def stage_path(stage, model):
    return {"m1": c.S1, "m2": c.S2, "m3": c.S3, "m4": c.S4}[stage] / model


def call_bucket(call):
    t = int(call) - 1
    return CALL_BUCKETS[min(t, 4)]


def cluster_ratio_ci(groups, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED):
    """Item-clustered bootstrap 95% CI of ``sum(num) / sum(den)`` (``groups``: per item (num, den))."""
    np = _np()
    g = [(a, b) for a, b in groups if b > 0]
    if len(g) < 2:
        return None, None
    num, den = np.array([a for a, _ in g], dtype=np.float64), np.array([b for _, b in g], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(draws, len(g)))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------------------------------------ M1
def m1_tables():
    np = _np()
    rows, depth_rows, counts = [], [], {}
    metrics = [("call0_recall_5", "call0_mass_recall_5pct"), ("call0_recall_10", "call0_mass_recall_10pct"),
               ("call0_jaccard_5", "call0_jaccard_5pct"), ("call0_jaccard_10", "call0_jaccard_10pct"),
               ("r4_recall_5", "r4_mass_recall_5pct"), ("r4_recall_10", "r4_mass_recall_10pct"),
               ("r4_jaccard_5", "r4_jaccard_5pct"), ("r4_jaccard_10", "r4_jaccard_10pct")]
    qcos = [("qcos_all", "query_cos_drift_all"), ("qcos_unmasked", "query_cos_drift_unmasked"),
            ("qcos_masked", "query_cos_drift_masked")]
    for model in MODELS:
        files = sorted((stage_path("m1", model) / "private").glob("m1_*.npz"))
        counts[model] = len(files)
        acc = {}                                  # (t, tertile|None) -> metric -> list of arrays
        frac = {}
        for f in files:
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            for si, m in enumerate(meta):
                t = int(m["t"])
                if t > 15:
                    continue
                layers = m["layers"]
                ter = tertiles(layers)
                frac.setdefault(t, []).append(m["unmasked_frac"])
                for key, _ in metrics + qcos:
                    arr = z[key][si]                                          # [layers, H]
                    acc.setdefault((t, None), {}).setdefault(key, []).append(arr.reshape(-1))
                    for li, l in enumerate(layers):
                        acc.setdefault((t, ter[int(l)]), {}).setdefault(key, []).append(arr[li].reshape(-1))
        for (t, ter), d in sorted(acc.items(), key=lambda x: (x[0][0], str(x[0][1]))):
            rec = dict(model=model, t=t, n_items=len(files), unmasked_frac=nanmean(frac.get(t, [])),
                       n_states=len(frac.get(t, [])))
            if ter is not None:
                rec["depth_tertile"] = ter
            for key, name in metrics:
                v = np.concatenate(d[key])
                rec[f"{name}_mean"] = nanmean(v)
                rec[f"{name}_p10_head"] = pct(v, 0.10)
            for key, name in qcos:
                rec[name] = nanmean(np.concatenate(d[key]))
            (rows if ter is None else depth_rows).append(rec)
    return rows, depth_rows, counts


# ------------------------------------------------------------------------------------------------ M2
def pooled_step(recs):
    def wsum(key, den):
        num = sum((r[key] or 0) * r[den] for r in recs if r.get(key) is not None and r[den])
        d = sum(r[den] for r in recs if r.get(key) is not None and r[den])
        return (num / d) if d else None, num, d
    out = dict(n_steps=len(recs), n_items=len({r["item_key"] for r in recs}),
               masked_positions=sum(r["masked_positions"] for r in recs),
               dense_accepts=sum(r["dense_accepts"] for r in recs),
               sparse_accepts=sum(r["sparse_accepts"] for r in recs))
    out["false_reject_rate"] = wsum("false_reject_rate", "dense_accepts")[0]
    out["false_accept_wrong_rate"] = wsum("false_accept_wrong_rate", "masked_positions")[0]
    out["top1_flip_on_dense_accept"] = wsum("top1_flip_on_dense_accept", "dense_accepts")[0]
    out["top1_flip_rate_masked"] = wsum("top1_flip_rate_masked", "masked_positions")[0]
    out["mean_conf_drop_on_dense_accept"] = wsum("mean_conf_drop_on_dense_accept", "dense_accepts")[0]
    out["accept_set_jaccard"] = nanmean([r["accept_set_jaccard"] for r in recs if r.get("accept_set_jaccard") is not None])
    for k in ("step_rmax_p95", "step_rmax_mean", "step_rmean"):
        out[k] = nanmean([r[k] for r in recs if r.get(k) is not None])
    for key, den, name in (("false_reject_rate", "dense_accepts", "false_reject"),
                           ("false_accept_wrong_rate", "masked_positions", "false_accept_wrong")):
        groups = {}
        for r in recs:
            if r.get(key) is None or not r[den]:
                continue
            g = groups.setdefault(r["item_key"], [0., 0.])
            g[0] += r[key] * r[den]
            g[1] += r[den]
        lo, hi = cluster_ratio_ci(groups.values())
        out[f"{name}_ci_lo"], out[f"{name}_ci_hi"] = lo, hi
    return out


def m2_tables():
    np = _np()
    causal, cliff, closed, counts = [], [], [], {}
    pooled_steps = []
    for model in MODELS:
        d = stage_path("m2", model)
        steps = c.load_jsonl(d / "m2a_steps.jsonl")
        items = c.load_jsonl(d / "m2a_items.jsonl")
        recs = c.load_jsonl(d / "m2b_records.jsonl")
        arms = SPARSE_M2[model] + M2_CONTROL_ARMS
        counts[model] = dict(m2a_items={a: len({s["item_key"] for s in steps if s["arm"] == a}) for a in arms},
                             m2b={a: len({r["item_key"] for r in recs if r["arm"] == a})
                                  for a in (DENSE_M2[model],) + arms},
                             replay_reproduces_dense=all(i.get("replay_reproduces_dense", True) for i in items))
        for a in arms:
            sa = [s for s in steps if s["arm"] == a]
            role = "control" if a in M2_CONTROL_ARMS else "sparse"
            for b in CALL_BUCKETS + ("all",):
                sb = sa if b == "all" else [s for s in sa if call_bucket(s["call"]) == b]
                if not sb:
                    continue
                causal.append(dict(model=model, arm=a, role=role, call_bucket=b, **pooled_step(sb)))
            if role == "sparse":
                pooled_steps += [dict(s, model=model) for s in sa]
        dense = {r["item_key"]: r for r in recs if r["arm"] == DENSE_M2[model]}
        nc_dense = sum(r["N"] for r in dense.values()) / max(1, sum(r["C"] for r in dense.values()))
        for a in (DENSE_M2[model],) + arms:
            ra = [r for r in recs if r["arm"] == a]
            if not ra:
                continue
            nc = sum(r["N"] for r in ra) / max(1, sum(r["C"] for r in ra))
            keys = [r["item_key"] for r in ra if r["item_key"] in dense]
            by = {r["item_key"]: r for r in ra}
            boot = c.paired_bootstrap([by[k]["score"] for k in keys], [dense[k]["score"] for k in keys]) \
                if keys and a != DENSE_M2[model] else None
            # paired per-item N/C ratio (dense trajectory as denominator)
            ratios = [by[k]["N_over_C"] / dense[k]["N_over_C"] for k in keys if dense[k]["N_over_C"]]
            eff = nanmean([r["effkv_per_call"] for r in ra if r.get("effkv_per_call") is not None])
            closed.append(dict(model=model, arm=a, role="dense" if a == DENSE_M2[model] else
                               ("control" if a in M2_CONTROL_ARMS else "sparse"), n=len(ra),
                               accuracy=nanmean([r["score"] for r in ra]), N_over_C=nc,
                               N_over_C_ratio_vs_dense=nc / nc_dense if nc_dense else None,
                               N_over_C_ratio_item_mean=nanmean(ratios), T_mean=nanmean([r["T"] for r in ra]),
                               effkv_per_call=eff, effkv_per_canvas=None if eff is None else eff * nc,
                               delta_vs_dense_pp=None if boot is None else boot["delta"],
                               delta_vs_dense_ci_lo=None if boot is None else boot["ci_lo"],
                               delta_vs_dense_ci_hi=None if boot is None else boot["ci_hi"],
                               nonfinite_layer_calls=sum(int(r.get("nonfinite_layer_calls") or 0) for r in ra),
                               at_cap=sum(1 for r in ra if r.get("at_cap") or r.get("finish_reason") == "length")))
    for var in ("step_rmax_p95", "step_rmax_mean"):
        for model in MODELS + ("all",):
            sm = pooled_steps if model == "all" else [s for s in pooled_steps if s["model"] == model]
            for i in range(len(RMAX_BINS) - 1):
                lo, hi = RMAX_BINS[i], RMAX_BINS[i + 1]
                last = i == len(RMAX_BINS) - 2
                sb = [s for s in sm if s.get(var) is not None and lo <= s[var] and (s[var] <= hi if last else s[var] < hi)]
                rec = dict(bin_variable=var, model=model, bin_lo=lo, bin_hi=hi, n_steps=len(sb))
                if sb:
                    p = pooled_step(sb)
                    rec.update({k: p[k] for k in ("n_items", "dense_accepts", "masked_positions",
                                                  "false_reject_rate", "false_reject_ci_lo", "false_reject_ci_hi",
                                                  "false_accept_wrong_rate", "top1_flip_on_dense_accept",
                                                  "accept_set_jaccard", "mean_conf_drop_on_dense_accept")})
                    rec["mean_bin_value"] = nanmean([s[var] for s in sb])
                cliff.append(rec)
    return causal, cliff, closed, counts


# ------------------------------------------------------------------------------------------------ M3
def m3_tables():
    np = _np()
    rms_rows, prof_rows, row_rows, counts, fits = [], [], [], {}, {}
    for model in MODELS:
        d = stage_path("m3", model) / "private"
        files = sorted(d.glob("m3_*.json"))
        counts[model] = len(files)
        Z = [np.load(f) for f in sorted(d.glob("m3rms_*.npz"))]
        if Z:
            cat = {k: np.concatenate([z[k] for z in Z]) for k in ("skip", "e", "R", "R0")}
            e, R, R0 = cat["e"].astype(np.float64), cat["R"].astype(np.float64), cat["R0"].astype(np.float64)
            ok = np.isfinite(e) & np.isfinite(R) & np.isfinite(R0) & (R0 > 1e-6)
            e, R, R0, sk = e[ok], R[ok], R0[ok], cat["skip"][ok]
            q1, q2 = np.quantile(R0, [1 / 3, 2 / 3])
            ter = np.where(R0 < q1, "low", np.where(R0 < q2, "mid", "high"))
            for strat in (None, "low", "mid", "high"):
                sel = np.ones_like(e, bool) if strat is None else ter == strat
                from experiments.gate2m_diag import binned
                for b in binned(R[sel], e[sel], R_BINS):
                    rms_rows.append(dict(model=model, section="binned_e_vs_R", R0_tertile=strat or "all", **b))
                fit = c.powerlaw_fit(R[sel], e[sel], floor=1e-4)
                rms_rows.append(dict(model=model, section="powerlaw_e_vs_R", R0_tertile=strat or "all",
                                     n=fit["n"], gamma=fit["gamma"], log_a=fit["log_a"], r2=fit["r2"],
                                     R0_tertile_edges=f"{q1:.4g}/{q2:.4g}"))
                if strat is None:
                    fits[model] = fit
            sub = np.random.default_rng(c.BOOT_SEED).permutation(e.size)[:400000]
            for name, x in (("R (beta=0)", R), ("R/sqrt(R0) (beta=0.5)", R / np.sqrt(R0)), ("R/R0 (beta=1)", R / R0)):
                rms_rows.append(dict(model=model, section="correlation", predictor=name, n=int(sub.size),
                                     spearman=c.spearman(x[sub], e[sub]), pearson=c.pearson(x[sub], e[sub])))
            for s_ in sorted(set(sk.tolist())):
                m = sk == s_
                rms_rows.append(dict(model=model, section="by_skip", skip=float(s_), n=int(m.sum()),
                                     mean=nanmean(e[m]), median=pct(e[m], .5), p90=pct(e[m], .9),
                                     R_mean=nanmean(R[m])))
        starve = []
        prof = {}
        rows = []
        for f in files:
            j = json.loads(f.read_text())
            starve += j["starve"]
            rows += j["rows"]
            for p in j["prof"]:
                prof.setdefault(p["layer"], []).append(p)
        if starve:
            for form, label in (("r1", "R (beta=0, raw_r1)"), ("r1_geo_row", "R/sqrt(R0) (beta=0.5, geo)"),
                                ("r1_pow_row_075", "R/R0^0.75 (beta=0.75)")):
                v = [s[f"{form}_rate"] * s["n_sharp"] for s in starve if s.get(f"{form}_rate") is not None]
                n = sum(s["n_sharp"] for s in starve if s.get(f"{form}_rate") is not None)
                rms_rows.append(dict(model=model, section="zero_active_starvation", predictor=label,
                                     n=n, zero_active_starvation_rate=(sum(v) / n) if n else None,
                                     note="units with R0 > 0.05 keeping zero optional tiles at 95% skip "
                                          "(frozen FP64 Primal reference, bos_subtract on)"))
        keys = ("R0", "p_bos", "p_tile0_rest", "bos_share_of_tile0", "k90_tiles", "k95_tiles")
        for layer in sorted(prof) + ["all"]:
            ps = [p for l in prof for p in prof[l]] if layer == "all" else prof[layer]
            for k in keys:
                v = np.concatenate([np.asarray(p[k], dtype=np.float64) for p in ps])
                q = c.quantiles(v, (0.10, 0.25, 0.50, 0.75, 0.90))
                prof_rows.append(dict(model=model, layer=layer, metric=k, n=int(v.size), **q))
            g = [c.gini(p["k90_tiles"]) for p in ps]
            skew = [max(p["k90_tiles"]) / max(1., min(p["k90_tiles"])) for p in ps]
            prof_rows.append(dict(model=model, layer=layer, metric="head_gini_k90", n=len(g),
                                  **c.quantiles(g, (0.10, 0.25, 0.50, 0.75, 0.90))))
            prof_rows.append(dict(model=model, layer=layer, metric="k90_max_over_min_across_heads", n=len(skew),
                                  **c.quantiles(skew, (0.10, 0.25, 0.50, 0.75, 0.90))))
        if rows:
            for t in sorted({r["t"] for r in rows}) + ["all"]:
                rs = rows if t == "all" else [r for r in rows if r["t"] == t]
                rec = dict(model=model, t=t, n_states=len(rs), n_unmasked_rows_mean=nanmean([r["n_unmasked"] for r in rs]),
                           n_masked_rows_mean=nanmean([r["n_masked"] for r in rs]))
                for k in ("jac_all_pairs", "jac_unmasked_vs_masked", "jac_masked_vs_masked", "jac_unmasked_vs_unmasked"):
                    rec[k] = nanmean(np.concatenate([np.asarray(r[k], dtype=np.float64) for r in rs]))
                for mode in ("mean", "qprobe", "max"):
                    w = np.concatenate([np.asarray(r[f"worst_row_omitted_{mode}"], dtype=np.float64) for r in rs])
                    p95 = np.concatenate([np.asarray(r[f"p95_row_omitted_{mode}"], dtype=np.float64) for r in rs])
                    rec[f"worst_row_omitted_{mode}_mean"] = nanmean(w)
                    rec[f"worst_row_omitted_{mode}_p90_head"] = pct(w, 0.9)
                    rec[f"p95_row_omitted_{mode}_mean"] = nanmean(p95)
                row_rows.append(rec)
    return rms_rows, prof_rows, row_rows, counts, fits


# ------------------------------------------------------------------------------------------------ M4
def m4_table():
    from experiments import gate2m_ablation as ab
    out, counts, parity = [], {}, {}
    for model in ("sdar", "llada", "dg"):
        d = c.S4 / model
        recs = c.load_jsonl(d / "records.jsonl")
        if not recs:
            continue
        by = {}
        for r in recs:
            by.setdefault(r["arm"], {})[r["item_key"]] = r
        counts[model] = {a: len(v) for a, v in by.items()}
        arms = [a for a in ab.M4_ARMS + (ab.PARITY_ARM,) if a in by]
        if "geo_full" in by and ab.PARITY_ARM in by:
            keys = sorted(set(by["geo_full"]) & set(by[ab.PARITY_ARM]))
            same = [k for k in keys if all(by["geo_full"][k][f] == by[ab.PARITY_ARM][k][f]
                                           for f in ("output_sha256", "N", "C"))]
            parity[model] = dict(items=len(keys), identical=len(same), bit_exact=len(same) == len(keys) > 0)
        for a in arms:
            ra = by[a]
            row = dict(model=model, arm=a, axis=ab.AXIS.get(a, "control" if a == "allkept_fa4" else "parity_ref"),
                       n=len(ra), accuracy=nanmean([r["score"] for r in ra.values()]),
                       N_over_C=sum(r["N"] for r in ra.values()) / max(1, sum(r["C"] for r in ra.values())),
                       T_mean=nanmean([r["T"] for r in ra.values()]),
                       effkv_per_call=nanmean([r.get("effkv_per_call") for r in ra.values()
                                               if r.get("effkv_per_call") is not None]),
                       global_skip=nanmean([r.get("global_skip") for r in ra.values() if r.get("global_skip") is not None]),
                       f_refresh=nanmean([r.get("f_refresh") for r in ra.values() if r.get("f_refresh") is not None]),
                       mean_rmax=nanmean([r.get("mean_rmax") for r in ra.values() if r.get("mean_rmax") is not None]),
                       nonfinite_layer_calls=sum(int(r.get("nonfinite_layer_calls") or 0) for r in ra.values()))
            row["effkv_per_canvas"] = None if row["effkv_per_call"] is None else row["effkv_per_call"] * row["N_over_C"]
            for ref, tag in (("geo_full", "geo_full"), ("allkept_fa4", "allkept_fa4")):
                if ref in by and a != ref:
                    keys = sorted(set(ra) & set(by[ref]))
                    b = c.paired_bootstrap([ra[k]["score"] for k in keys], [by[ref][k]["score"] for k in keys])
                    row[f"delta_vs_{tag}_pp"], row[f"delta_vs_{tag}_ci_lo"], row[f"delta_vs_{tag}_ci_hi"] = \
                        b["delta"], b["ci_lo"], b["ci_hi"]
            out.append(row)
    return out, counts, parity


# ------------------------------------------------------------------------------------------------ markdown helpers
def fmt(v, nd=3):
    if v is None:
        return "–"
    if isinstance(v, float):
        if not math.isfinite(v):
            return "–"
        return f"{v:.{nd}f}"
    return str(v)


def md_table(rows, cols, headers=None, nd=3):
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(k), nd) for k in cols) + " |")
    return "\n".join(out)


def ci(r, base):
    lo, hi = r.get(f"{base}_ci_lo"), r.get(f"{base}_ci_hi")
    d = r.get(f"{base}_pp") if f"{base}_pp" in r else r.get(base)
    if d is None:
        return "–"
    return f"{d:+.1f} [{fmt(lo, 1)}, {fmt(hi, 1)}]"


def binding_receipts():
    out = []
    for f in sorted((c.RECEIPTS / "runs").glob("binding_*.json")):
        out.append(dict(file=f.name, **{k: v for k, v in c.read(f).items()
                                        if k in ("model", "stages", "status", "rmsnorm_pin", "lease_hours",
                                                 "lease_hours_end", "git_commit", "m4dg_allowed")}))
    return out


def cmd_final(args):
    os.umask(0o077)
    out = c.FINAL
    out.mkdir(parents=True, exist_ok=True)
    m1, m1d, m1c = m1_tables()
    causal, cliff, closed, m2c = m2_tables()
    rms, prof, rowh, m3c, fits = m3_tables()
    m4, m4c, parity = m4_table()
    dil = list(csv.DictReader(open(c.S0 / "m1_dense_seed_dilution.csv")))
    tables = {
        "m1_midcanvas_drift.csv": m1, "m1_midcanvas_drift_by_depth.csv": m1d,
        "m2_single_step_causal.csv": causal, "m2_rmax_cliff.csv": cliff, "m2_closed_loop_distortion.csv": closed,
        "m3_rms_error_scaling.csv": rms, "m3_head_and_bos_profile.csv": prof,
        "m3_canvas_row_heterogeneity.csv": rowh, "m4_unified_ablation.csv": m4}
    for name, rows in tables.items():
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        c.write_csv(out / name, rows, cols)
    c.write_csv(out / "m1_dense_seed_dilution.csv", dil, list(dil[0].keys()))
    # ---------------------------------------------------------------- go / no-go
    from experiments import gate2m_ablation as ab
    ro = c.read_only_clean()
    snap0 = c.read(c.PRIVATE / "readonly_snapshot_start.json")["snap"] if (c.PRIVATE / "readonly_snapshot_start.json").exists() else {}
    snap1 = {p: c.tree_snapshot(c.REPO / p) for p in c.prior_gate2_dirs()}
    snap1["Global_Supervisor"] = c.tree_snapshot(c.REPO / "Global_Supervisor")
    trees_same = bool(snap0) and all(snap0.get(k) == v for k, v in snap1.items())
    rel = c.read(c.FINAL / "gpu_release_verification.json") if (c.FINAL / "gpu_release_verification.json").exists() else {}
    br = binding_receipts()
    sdar_pin = [b for b in br if b.get("model") == "sdar"]
    pin_ok = bool(sdar_pin) and all((b.get("rmsnorm_pin") or {}).get("active") for b in sdar_pin)
    nonfinite = sum(int(r.get("nonfinite_layer_calls") or 0) for r in closed) + \
        sum(int(r.get("nonfinite_layer_calls") or 0) for r in m4)
    par_ok = all(parity.get(m, {}).get("bit_exact") for m in ("sdar", "llada"))
    C1 = dict(read_only_tracked_unchanged=ro["unchanged"], prior_gate2_and_supervisor_trees_unchanged=trees_same,
              sealed_reserves_touched=0, sealed_guard="every runner refuses SEALED_MARKERS; cohorts RULER 32K dev26 / GW-45K dev15 only",
              sdar_rmsnorm_pin_receipts=len(sdar_pin), sdar_rmsnorm_pin_active_everywhere=pin_ok,
              geo_full_parity=parity, geo_full_parity_bit_exact=par_ok, nonfinite_layer_calls=nonfinite,
              h100_released_verified=bool(rel.get("verified")), lease_hours_at_release=rel.get("lease_hours_at_release"))
    C1["pass"] = bool(ro["unchanged"] and trees_same and pin_ok and par_ok and nonfinite == 0 and rel.get("verified")
                      and (rel.get("lease_hours_at_release") or 9) < c.HARD_CAP_HOURS)
    need = dict(sdar=13, llada=13, dg=3)
    m2_ok = all(all(v >= need[m] for v in m2c[m]["m2a_items"].values()) and
                all(v >= need[m] for v in m2c[m]["m2b"].values()) for m in MODELS if m in m2c)
    req_cols = ("false_reject_rate", "false_accept_wrong_rate", "accept_set_jaccard", "step_rmax_p95")
    missing = [(r["model"], r["arm"]) for r in causal if r["call_bucket"] == "all" and r["role"] == "sparse"
               and any(r.get(k) is None for k in req_cols)]
    C2 = dict(m1_items=m1c, m1_required=dict(sdar=5, llada=5, dg=3), dilution_rows=len(dil), m2_counts=m2c,
              m2_required=need, missing_or_nan_all_bucket=missing)
    C2["pass"] = all(m1c.get(m, 0) >= n for m, n in (("sdar", 5), ("llada", 5), ("dg", 3))) and len(dil) == 8 \
        and m2_ok and not missing
    C3 = dict(m3_items=m3c, gamma={m: (f or {}).get("gamma") for m, f in fits.items()},
              correlations=sum(1 for r in rms if r["section"] == "correlation" and r.get("spearman") is not None))
    C3["pass"] = all(m3c.get(m, 0) >= n for m, n in (("sdar", 5), ("llada", 5), ("dg", 3))) and \
        all(fits.get(m, {}).get("gamma") is not None for m in MODELS) and C3["correlations"] >= 9
    m4_ok = {m: all(m4c.get(m, {}).get(a, 0) == 26 for a in ab.M4_ARMS) for m in ("sdar", "llada")}
    cis = all(r.get("delta_vs_geo_full_ci_lo") is not None for r in m4 if r["model"] in ("sdar", "llada")
              and r["arm"] in ab.M4_ARMS and r["arm"] != "geo_full")
    C4 = dict(m4_counts=m4c, complete_26_of_26=m4_ok, bootstrap_cis=cis, bootstrap_draws=c.BOOT_DRAWS,
              m4dg="ran" if "dg" in m4c else "skipped (see stage4 skipped.json)")
    C4["pass"] = all(m4_ok.values()) and cis
    scan = c.scan_tree(c.STUDY)
    c.write_public(out / "privacy_scan.json", dict(gate="2M", utc=c.utc(), root=c.rel(c.STUDY), **scan))
    pc = c.PRIVATE_CACHE
    pts = [str(p.relative_to(c.STUDY)) for p in c.STUDY.rglob("*.pt")]
    C5 = dict(privacy_findings=len(scan["findings"]), private_dirs_not_0700=scan["private_dirs_not_0700"],
              private_cache_purged=not pc.exists(), temporary_pt_files=len(pts),
              commit="local commit on multi-models after this report (no push); identity in final_complete.json")
    C5["pass"] = not scan["findings"] and not scan["private_dirs_not_0700"] and not pc.exists() and not pts
    gng = dict(gate="2M", decision="D-072", utc=c.utc(), C1=C1, C2=C2, C3=C3, C4=C4, C5=C5,
               verdict="GO" if all(x["pass"] for x in (C1, C2, C3, C4, C5)) else "NO-GO")
    c.write_public(out / "go_no_go.json", gng)
    print(json.dumps({k: gng[k]["pass"] for k in ("C1", "C2", "C3", "C4", "C5")}), gng["verdict"])
    # ---------------------------------------------------------------- tables markdown (narrative added by hand)
    md = ["# Gate 2M tables (auto-generated)", ""]
    md.append("## M1 mid-canvas drift (mean over items, canvases, layers, heads)")
    for model in MODELS:
        rs = [r for r in m1 if r["model"] == model and r["t"] in (0, 1, 2, 3, 4, 5, 7, 8, 11, 12, 15)]
        md += ["", f"### {model}", md_table(rs, ["t", "n_states", "unmasked_frac", "call0_mass_recall_5pct_mean",
                                                 "call0_mass_recall_5pct_p10_head", "call0_jaccard_5pct_mean",
                                                 "r4_mass_recall_5pct_mean", "r4_jaccard_5pct_mean",
                                                 "query_cos_drift_unmasked", "query_cos_drift_masked"],
                                           ["t", "states", "unmasked", "Call0 recall5", "Call0 recall5 p10",
                                            "Call0 Jacc5", "r4 recall5", "r4 Jacc5", "qcos unmasked", "qcos masked"])]
    md += ["", "## M1 dense-seed dilution (public Gate 2S-1 / 2S-2 CSVs)",
           md_table(dil, ["model", "benchmark", "dense_N_over_C", "f_dense_1call", "SparseD_f_dense", "MAGE_f_dense",
                          "StepDLLM_f_dense", "geo_f_dense", "sota_f_source"])]
    md += ["", "## M2A single-step causal (all calls pooled; item-clustered 95% CI)"]
    rs = [dict(r, fr=f"{fmt(r['false_reject_rate'])} [{fmt(r['false_reject_ci_lo'])}, {fmt(r['false_reject_ci_hi'])}]",
               fa=f"{fmt(r['false_accept_wrong_rate'])} [{fmt(r['false_accept_wrong_ci_lo'])}, {fmt(r['false_accept_wrong_ci_hi'])}]")
          for r in causal if r["call_bucket"] == "all"]
    md.append(md_table(rs, ["model", "arm", "role", "n_items", "n_steps", "dense_accepts", "fr", "fa",
                            "top1_flip_on_dense_accept", "accept_set_jaccard", "mean_conf_drop_on_dense_accept",
                            "step_rmax_p95", "step_rmax_mean"],
                       ["model", "arm", "role", "items", "steps", "dense acc", "false reject", "false accept wrong",
                        "top1 flip | acc", "acc Jaccard", "conf drop", "Rmax p95", "Rmax mean"]))
    md += ["", "## M2A by call bucket (false-reject rate)"]
    rs = [r for r in causal if r["call_bucket"] != "all"]
    md.append(md_table(rs, ["model", "arm", "call_bucket", "n_steps", "dense_accepts", "false_reject_rate",
                            "false_accept_wrong_rate", "step_rmax_p95"]))
    md += ["", "## M2 Rmax cliff (sparse arms pooled; bin variable step_rmax_p95)",
           md_table([r for r in cliff if r["bin_variable"] == "step_rmax_p95"],
                    ["model", "bin_lo", "bin_hi", "n_steps", "dense_accepts", "false_reject_rate",
                     "false_accept_wrong_rate", "top1_flip_on_dense_accept", "accept_set_jaccard"])]
    md += ["", "## M2B closed loop",
           md_table([dict(r, d=ci(r, "delta_vs_dense")) for r in closed],
                    ["model", "arm", "role", "n", "accuracy", "d", "N_over_C", "N_over_C_ratio_vs_dense", "T_mean",
                     "effkv_per_call", "effkv_per_canvas", "nonfinite_layer_calls"],
                    ["model", "arm", "role", "n", "acc", "Δ vs dense [CI]", "N/C", "N/C ratio", "T", "EffKV/call",
                     "EffKV/canvas", "nonfinite"])]
    md += ["", "## M3 RMS error scaling",
           md_table([r for r in rms if r["section"] in ("powerlaw_e_vs_R",)],
                    ["model", "R0_tertile", "n", "gamma", "r2"]),
           "", md_table([r for r in rms if r["section"] == "correlation"], ["model", "predictor", "n", "spearman", "pearson"]),
           "", md_table([r for r in rms if r["section"] == "zero_active_starvation"],
                        ["model", "predictor", "n", "zero_active_starvation_rate"])]
    md += ["", "## M3 head / BOS profile (model-overall)",
           md_table([r for r in prof if r["layer"] == "all"], ["model", "metric", "n", "p10", "p50", "p90", "max", "mean"])]
    md += ["", "## M3 intra-canvas row heterogeneity (all t >= 1)",
           md_table([r for r in rowh if r["t"] == "all"],
                    ["model", "n_states", "jac_all_pairs", "jac_unmasked_vs_masked", "jac_masked_vs_masked",
                     "worst_row_omitted_mean_mean", "worst_row_omitted_qprobe_mean", "worst_row_omitted_max_mean",
                     "p95_row_omitted_mean_mean", "p95_row_omitted_qprobe_mean", "p95_row_omitted_max_mean"])]
    md += ["", "## M4 unified ablation (paired 10,000-draw bootstrap)",
           md_table([dict(r, dg=ci(r, "delta_vs_geo_full"), da=ci(r, "delta_vs_allkept_fa4")) for r in m4],
                    ["model", "arm", "axis", "n", "accuracy", "dg", "da", "N_over_C", "effkv_per_call",
                     "effkv_per_canvas", "global_skip", "f_refresh", "mean_rmax", "nonfinite_layer_calls"],
                    ["model", "arm", "axis", "n", "acc", "Δ vs geo_full [CI]", "Δ vs allkept [CI]", "N/C",
                     "EffKV/call", "EffKV/canvas", "skip", "f_refresh", "mean Rmax", "nonfinite"])]
    (c.PRIVATE / "tables_draft.md").write_text("\n".join(md) + "\n")
    print("tables draft written to private/tables_draft.md")
    return gng


def cmd_freeze(args):
    """Freeze ``protocol/gate2m_protocol.json`` (written once; refuses to overwrite)."""
    from experiments import gate2m_ablation as ab
    from experiments import gate2m_dg as gd
    from experiments import gate2m_runner as gr
    if c.PROTOCOL.exists():
        raise SystemExit("Gate 2M protocol already frozen")
    ident = c.git_identity()
    proto = dict(
        gate="2M", decision="D-072", status="frozen", frozen_utc=c.utc(), **ident,
        handoff="Global_Supervisor/GATE2M_MOTIVATION_ABLATION_HANDOFF.md (read-only after Stage 0A commit a205f436e)",
        study=c.rel(c.STUDY), lease=c.rel(c.LEASE),
        interpreters="Gate 2S-1 / 2S-2 PIN_PYTHON (ljy_dlm conda env) + PIN_OVERLAY (v31 vLLM / FA4 overlay)",
        cohorts=dict(sdar="RULER 32K dev26 (exposed; Gates 1.13-1.16), 26 items, 2 / task x 13 tasks",
                     llada="RULER 32K dev26 (exposed; Gates 1.13-1.16), 26 items, 2 / task x 13 tasks",
                     dg="GW-45K dev15 (exposed; study1d_freeze dg_graphwalks45k_exposed_b64_exact_mass_b), "
                        "gw-639 + first 2 other ids in protocol order"),
        sealed_markers=list(c.SEALED_MARKERS), read_only=c.read_only_paths() if hasattr(c, "read_only_paths") else None,
        pins=dict(sdar="SDAR-8B-Chat-b32 local untouched weights, Transformers 5.12 RoPE restore, Gate 1.16 flash_attn "
                       "Triton RMSNorm num_warps determinism pin on every invocation (receipt per process)",
                  llada="LLaDA2.2-mini local untouched weights (Gate 1.13-1.16 harness)",
                  dg="google/diffusiongemma-26B-A4B-it @ f7f5b7f5, vLLM PIECEWISE, FA4_LOCAL_FIX=1, FIX_51994=1, "
                     "Gate 3 ResidentPagedFA4, enable_thinking=True, native sampler (unchanged)"),
        execution=dict(
            order="model-major: one process per model runs its stages in order (SDAR M1->M2->M3->M4, LLaDA "
                  "M1->M2->M3->M4, DG M1->M2->M3[->M4-DG]); a documented deviation from strict cross-model stage "
                  "order that avoids redundant model loads; every stage still completes per model before the next",
            time=dict(target_hours=list(c.TARGET_HOURS), soft_cutoff_hours=c.SOFT_CUTOFF_HOURS,
                      watchdog_hours=c.WATCHDOG_HOURS, hard_cap_hours=c.HARD_CAP_HOURS,
                      m4dg_max_start_hours=c.M4DG_MAX_START_HOURS, m4dg_stop_hours=c.M4DG_STOP_HOURS),
            release="graceful H100 release + clock reset immediately after the last GPU stage, before Stage 5"),
        m1=dict(items=dict(sdar=list(c.M1_TASKS), llada=list(c.M1_TASKS), dg="3 graphs (above)"),
                trajectory="exact dense (SDAR native_dense, LLaDA native SDPA, DG dense_piecewise); t = 0..15 "
                           "per canvas (DG canvases 1, 2, 4, 8; max_tokens 2048)",
                unmasked="SDAR / LLaDA: rows [MASK] at t = 0 of the canvas and unmasked at t; DG (no [MASK]): rows "
                         "accepted by the native entropy-bound sampler (eb_mask) at call t - 1",
                metrics="tile-profile mean over rows per head; top-5% / 10% mass recall and Jaccard vs Call 0 and "
                        "vs the last r = 4 refresh; query cosine drift all / unmasked / masked; depth tertiles"),
        m2=dict(arms=dict(sdar=[gr.DENSE] + list(gr.M2_ARMS), llada=[gr.DENSE] + list(gr.M2_ARMS),
                          dg=[gd.DENSE] + list(gd.M2_ARMS)),
                dg_em_note="em1_b64 = Gate 1.8 uniform:64 Exact Mass (DG B = 64; BOS fold off, as in Gate 2S-2)",
                items="SDAR / LLaDA 13 items (1 / task, first occurrence); DG 3 graphs",
                m2a_steps=dict(sdar_llada="first 8 denoising calls of the dense trajectory (Call 0..7 covering "
                                          "Call 0, 1, 2, 3, 4+); each arm's own route history evolves along the "
                                          "dense teacher-forced trajectory",
                               dg=[list(x) for x in gd.M2A_STATES]),
                m2a_metrics="false_reject_rate, false_accept_wrong_rate, top1_flip_on_dense_accept, "
                            "accept_set_jaccard, mean_conf_drop_on_dense_accept, step Rmax (exact omitted mass of the "
                            "arm's realized read set, all heads / rows of the observed layers)",
                rmax_bins=[0, .1, .2, .3, .4, .5, .6, .8, 1.0],
                m2b="closed-loop native decoding of dense + 6 arms; accuracy, N/C, N/C ratio vs dense, T, EffKV"),
        m3=dict(layers=dict(sdar=list(gr.M3_LAYERS["sdar"]), llada=list(gr.M3_LAYERS["llada"]),
                            dg=list(c.DG_GLOBAL)),
                states=[list(x) for x in gr.M3_STATES], skips=list(gr.M3_SKIPS),
                items="SDAR 5, LLaDA 5 (M1 items), DG 3 graphs",
                products="RMS error vs R power law / correlations (R, R / sqrt(R0), R / R0), starvation of R0 > 0.05 "
                        "units under r1 / r1_geo_row / r1_pow_row_075 (frozen FP64 reference, 95% skip), head / BOS "
                        "profile, intra-canvas row heterogeneity (mean / qprobe8 / max-row at matched 95% skip)"),
        m4=dict(arms=list(ab.M4_ARMS), parity_arm=ab.PARITY_ARM, primal=ab.PRIMAL + "@95",
                spec={k: v for k, v in ab.SPEC.items()}, axes=ab.AXIS, descriptions=ab.DESCRIPTION,
                parity_rule="geo_full must reproduce the frozen geo:2:disc=fast@95 route bit-for-bit (output sha, N, C "
                            "per item)",
                effkv="D-062: (kept + 0.25 refresh_opt) / eligible for every Gate 2M in-house arm (shared fast_lse "
                      "FP8 discovery; uniform_em keeps the same discovery so the geo weight applies); allkept 1.0",
                bootstrap=dict(draws=c.BOOT_DRAWS, seed=c.BOOT_SEED, paired_by="item"),
                m4dg=dict(arms=list(gd.M4DG_ARMS), B=gd.B, n=15, cohort="GW-45K dev15",
                          rule=f"optional; only if lease < {c.M4DG_MAX_START_HOURS} h after SDAR + LLaDA M4; "
                               f"item-boundary stop at >= {c.M4DG_STOP_HOURS} h")),
        dilution=dict(output="stage0/m1_dense_seed_dilution.csv",
                      sources="public Gate 2S-1 / 2S-2 final_report CSVs only (aggregate rows)"),
        privacy="no prompts, gold, token ids, completions, credentials or host paths in public files; private/ 0700; "
                "private_cache/ and temporary .pt purged at closeout",
        commit_policy="local commits on multi-models only; no push; never git add -A; CLAUDE.md never staged")
    c.write_public(c.PROTOCOL, proto, exist_ok=False)
    print("frozen", c.rel(c.PROTOCOL), ident)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s0 = sub.add_parser("stage0c")
    s0.add_argument("--out", default=None)
    sub.add_parser("freeze")
    sub.add_parser("final")
    args = p.parse_args(argv)
    if args.cmd == "stage0c":
        cmd_stage0c(args)
    elif args.cmd == "freeze":
        cmd_freeze(args)
    elif args.cmd == "final":
        cmd_final(args)


if __name__ == "__main__":
    main()
