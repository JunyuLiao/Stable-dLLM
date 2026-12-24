"""Gate 1.16 aggregation, Wave 2A freeze and the mechanical 5-criterion GO / NO-GO.

Reads only public per-arm files (LLaDA ``audit.jsonl`` / ``records.jsonl`` / ``score.json``; SDAR ``records.jsonl`` /
``score.json``; DiffusionGemma ``<id>_audit.json`` / ``official_scores.json``) and Stage 0 / 1 / 3 JSON; never opens
``private/``. Item-paired, task-stratified 10,000-draw bootstrap (``gate1_7_analysis.paired_bootstrap``).

Subcommands
* ``freeze``  -> ``stage2_screen/attempt001/dual_freeze.json`` (pre-registered Wave 2A rule, ``FREEZE_RULE``).
* ``stage2``  -> ``stage2_matrix.csv``, ``pareto_dual_vs_primal.csv``, ``paired_comparisons.json`` (``--out``).
* ``stage3``  -> ``real_mask_latency_pareto.csv``, ``e2e_dual_vs_primal.csv`` from the Stage 3 JSONs.
* ``final``   -> the full ``final_report/attempt001`` set and ``go_no_go.json`` (``CRITERIA``).
"""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate1_16_common as g  # noqa: E402

PRIMAL = "geo:2:disc=fast"
DRAWS, SEED = 10000, 20261210
RUNAWAY_T = 32768
G13 = REPO / "results/gate1_13_principled_alloc_fast_lse_20261208"
G15 = REPO / "results/gate1_15_protocol_sota_audit_20261209/stage2_exposed_sanity/attempt001"
# read-only prior-gate references with the same harness, cohort and frozen arm (LLaDA is bit-reproducible: Gate 1.15
# reproduced Gate 1.13 4K-97 130/130 output SHA-256; Gate 1.16 re-runs Primal 32K-95 in session as a further check)
CITED = {
    ("llada", "ruler32k", "primal@0.90"): ("ruler", G13 / "stage3_full_verify/attempt001/llada_ruler32k_90/geo_2_disc-fast"),
    ("llada", "ruler32k", "primal@0.95"): ("ruler", G13 / "stage2_screen/attempt001/w2_llada_ruler32k_95/geo_2_disc-fast"),
    ("llada", "ruler32k", "primal@0.97"): ("ruler", G13 / "stage3_full_verify/attempt001/llada_ruler32k_97/geo_2_disc-fast"),
    ("llada", "ruler4k", "primal@0.95"): ("ruler", G13 / "stage3_full_verify/attempt001/llada_ruler4k_95/geo_2_disc-fast"),
    ("llada", "ruler4k", "primal@0.97"): ("ruler", G13 / "stage2_screen/attempt001/w1_llada_ruler4k_97/geo_2_disc-fast"),
    ("llada", "humaneval", "primal@0.50"): ("humaneval",
                                            G13 / "stage2_screen/attempt001/w4_llada_humaneval_50/geo_2_disc-fast"),
    ("llada", "humaneval", "primal@0.35"): ("humaneval",
                                            G13 / "stage3_full_verify/attempt001/llada_humaneval_35/geo_2_disc-fast"),
    ("dg", "gw45k", "primal@64"): ("graphwalks", G13 / "stage3_full_verify/attempt001/dg_graphwalks45k_64/geo_2_disc-fast"),
    ("dg", "humaneval", "primal@0.50"): ("dg_humaneval", G13 / "stage3_full_verify/attempt001/dg_humaneval_50/geo_2_disc-fast"),
}
ARCHIVE = {("llada", "ruler32k", "allkept"): "llada/ruler32k/95/allkept_fa4",
           ("llada", "ruler4k", "allkept"): "llada/ruler4k/95/allkept_fa4",
           ("llada", "humaneval", "allkept"): "llada/humaneval/50/allkept_fa4"}
CELLS = {   # cell dir -> (model, panel, kind)
    "llada_ruler32k": ("llada", "ruler32k", "ruler"), "llada_ruler4k": ("llada", "ruler4k", "ruler"),
    "llada_humaneval": ("llada", "humaneval", "humaneval"), "sdar_ruler32k": ("sdar", "ruler32k", "ruler"),
    "sdar_ruler4k": ("sdar", "ruler4k", "ruler"), "sdar_humaneval": ("sdar", "humaneval", "humaneval"),
    "dg_gw45k": ("dg", "gw45k", "graphwalks"), "dg_humaneval": ("dg", "humaneval", "dg_humaneval"),
    "dg_gw45k_lambda_dg": ("dg", "gw45k", "graphwalks"),        # per-block-size lambda_dg (labelled, not universal)
}
SCREEN_CELLS = ("llada_ruler32k", "sdar_ruler32k", "llada_ruler4k", "dg_gw45k")
FREEZE_RULE = dict(
    pre_registered="Gate 1.16 handoff Wave 2A freeze rule; coded here before any Wave 2A result was read",
    candidates="the promoted Dual variants other than naive_topp (beta = 0 control), each at its own lambda_u and "
               "the primary cap law",
    constraints=dict(llada_sdar_32k_physical_skip_min=0.90, dg_gw45k_physical_skip_min=0.75, dg_gw45k_runaways_max=2,
                     runaway="T >= 32768 (Gate 1.13 definition)"),
    objective="maximize the mean of the cell accuracies over the cells every candidate ran (LLaDA 32K, SDAR 32K, "
              "LLaDA 4K, plus DG GW-45K when every candidate has a DG arm); ties -> geo_thr (the frozen-Primal "
              "family)",
    dg_rule="a winner that misses a DG constraint at lambda_u is still frozen on the R = 32 models; the DG miss is "
            "disclosed and a separate per-block-size lambda_dg is tested in Wave 2B (Criterion 3 then reports "
            "PARTIAL_R32_UNIVERSAL)",
    naive_check="report the winner minus naive_topp per cell (paired bootstrap) and on the cell mean")


def arm_dir(name):
    return name.replace(":", "_").replace("=", "-")


# ----------------------------------------------------------------------------- loaders
def sdar_items(d):
    items = {}
    for line in (Path(d) / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        a = r["accounting"]
        items[r["id"]] = dict(stratum=r.get("task") or "all", score=float(r["score"]), N=r["N"], C=r["C"], T=r["T"],
                              kept=a["kept_tiles"], eligible=a["eligible_tiles"], S=r.get("clean_S_seconds"),
                              W=r.get("clean_W_seconds"), clean="clean_W_seconds" in r)
    return items


def load(model, kind, d):
    """Items of a completed arm directory (``final_complete.json`` status complete)."""
    d = Path(d)
    marker = json.loads((d / "final_complete.json").read_text())
    if marker.get("status") != "complete":
        raise ValueError(f"incomplete arm {d}")
    if model == "sdar":
        items = sdar_items(d)
        if kind == "humaneval":
            for v in items.values():
                v["stratum"] = "all"
        return items
    from experiments import gate1_7_report as r17
    return r17.load(kind, d)


def summary(items, kind):
    from experiments import gate1_7_analysis as a17
    s = a17.summarize(items)
    if kind == "graphwalks":
        s["runaways"] = sum(1 for x in items.values() if x["T"] >= RUNAWAY_T)
    return s


def paired(a, b):
    from experiments import gate1_7_analysis as a17
    ids = sorted(set(a) & set(b))
    return a17.paired_bootstrap({i: a[i] for i in ids}, {i: b[i] for i in ids}, draws=DRAWS, seed=SEED)


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else p.name


def cell_arms(root, cell):
    """{arm name: (items, summary, dir)} of the completed arms under ``root/cell``."""
    model, panel, kind = CELLS[cell]
    out = {}
    base = Path(root) / cell
    if not base.exists():
        return out
    for d in sorted(p for p in base.iterdir() if p.is_dir() and (p / "final_complete.json").exists()):
        name = arm_name(d)
        try:
            items = load(model, kind, d)
        except (ValueError, FileNotFoundError, KeyError):
            continue
        if items:
            out[name] = (items, summary(items, kind), d)
    return out


def arm_name(d):
    for f in (d / "binding.json", d.with_suffix(".json")):
        if f.exists():
            x = json.loads(f.read_text())
            a = x.get("arm")
            if isinstance(a, dict):
                a = a.get("name") or a.get("arm")
            if a:
                return a
    return d.name


def cited(model, panel, label):
    key = (model, panel, label)
    if key in CITED:
        kind, d = CITED[key]
        items = load(model, kind, d)
        return items, summary(items, kind), dict(kind="cited prior-gate run (read-only)", dir=rel(d))
    if key in ARCHIVE:
        from experiments import gate1_7_analysis as a17
        items, src = a17.load_archive(ARCHIVE[key])
        return items, summary(items, CELLS[f"{model}_{panel}"][2]), dict(src, kind="archived control (read-only)",
                                                                            marker=rel(src["marker"]))
    return None


# ----------------------------------------------------------------------------- Wave 2A freeze
def freeze(args):
    out = g.S2A / "dual_freeze.json"
    plan = json.loads((g.S2A / "wave2a_plan.json").read_text())
    dec = json.loads((g.S0F / "stage0_decision_amendment.json").read_text())
    arms = {c: cell_arms(g.S2A, c) for c in SCREEN_CELLS}
    promoted = [a for a in plan["arms"] if a.startswith("dual:") and a.split(":")[3] == "sq4"
                and not a.startswith("dual:geo:0.91")]
    naive = [a for a in promoted if a.startswith("dual:naive:")]
    cands = [a for a in promoted if a not in naive]
    table = {}
    for a in promoted:
        row = {}
        for c in SCREEN_CELLS:
            if a in arms[c]:
                s = arms[c][a][1]
                row[c] = dict(accuracy=s["accuracy"], skip=s["skip"], N_over_C=s["N_over_C"], n=s["n"],
                              runaways=s.get("runaways"))
        table[a] = row
    common = [c for c in SCREEN_CELLS if all(c in table[a] for a in cands)]
    checks = {}
    for a in cands:
        r = table[a]
        ok32 = all(r[c]["skip"] >= FREEZE_RULE["constraints"]["llada_sdar_32k_physical_skip_min"]
                   for c in ("llada_ruler32k", "sdar_ruler32k") if c in r)
        dg = r.get("dg_gw45k")
        okdg = None if dg is None else (dg["skip"] >= FREEZE_RULE["constraints"]["dg_gw45k_physical_skip_min"] and
                                        dg["runaways"] <= FREEZE_RULE["constraints"]["dg_gw45k_runaways_max"])
        checks[a] = dict(skip_32k_ok=ok32, dg_ok=okdg, cells_run=sorted(r),
                         mean_accuracy_common=sum(r[c]["accuracy"] for c in common) / len(common) if common else None)
    eligible = [a for a in cands if checks[a]["skip_32k_ok"]]
    pool = eligible or cands
    winner = max(pool, key=lambda a: (checks[a]["mean_accuracy_common"], a.startswith("dual:geo:")))
    vs_naive = {}
    for nv in naive:
        per = {}
        for c in SCREEN_CELLS:
            if winner in arms[c] and nv in arms[c]:
                per[c] = dict(paired(arms[c][winner][0], arms[c][nv][0]),
                              winner_skip=arms[c][winner][1]["skip"], naive_skip=arms[c][nv][1]["skip"])
        cc = [c for c in per]
        vs_naive[nv] = dict(cells=per, mean_diff=sum(per[c]["diff"] for c in cc) / len(cc) if cc else None,
                            winner_better_cells=[c for c in cc if per[c]["diff"] > 0],
                            winner_significantly_better_cells=[c for c in cc if per[c]["ci_lo"] > 0])
    primal_ref = {}
    for c in SCREEN_CELLS:
        if winner in arms[c] and PRIMAL in arms[c]:
            primal_ref[c] = dict(paired(arms[c][winner][0], arms[c][PRIMAL][0]), primal=arms[c][PRIMAL][1],
                                 source="in-session Primal")
    from experiments import gate1_16_policy as p16
    w = p16.parse_arm116(winner)
    dg_ok = checks[winner]["dg_ok"]
    doc = dict(
        gate="1.16", stage="2A", rule=FREEZE_RULE, winner=winner, mode=w.mode, lambda_u=w.lam, cap_law=w.caplaw,
        universal=dict(arm=winner, lam=w.lam, cap=w.caplaw), candidates=cands, naive_controls=naive,
        eligible=eligible, checks=checks, common_cells=common, table=table, winner_vs_naive=vs_naive,
        winner_vs_inssession_primal=primal_ref,
        dg_disclosure=("winner meets the DG constraints at lambda_u" if dg_ok else
                       "winner misses a DG GW-45K constraint at lambda_u: per-block-size lambda_dg is tested in Wave "
                       "2B and Criterion 3 reports PARTIAL_R32_UNIVERSAL" if dg_ok is False else
                       "winner has no DG arm at lambda_u"),
        lambda_dg_needed=dg_ok is False, stage0_amendment_sha256=g.sha(g.S0F / "stage0_decision_amendment.json"),
        stage0_lambdas={v: dict(lam_u=pt.get("lam_u"), pareto=pt.get("pareto"),
                                matched={k: x["lam"] for k, x in (pt.get("matched") or {}).items()})
                        for v, pt in (dec.get("points") or {}).items()},
        sources={c: {a: rel(v[2]) for a, v in arms[c].items()} for c in SCREEN_CELLS},
        report_source_sha256=g.sha(Path(__file__)), utc=g.utc())
    g.write_public(out, doc, exist_ok=args.force)
    print(json.dumps(dict(winner=winner, checks=checks, vs_naive={k: v["mean_diff"] for k, v in vs_naive.items()}),
                     indent=1))
    return doc


# ----------------------------------------------------------------------------- Stage 2 aggregation
MATCH_RULE = ("pre-registered before Wave 2B: for each Primal point (cell, physical skip s_p) the matched Dual point is "
              "the Dual Pareto point with the smallest |skip - s_p| among those with skip >= s_p - 0.005 (no lower-"
              "skip advantage beyond 0.5 pp); 'not statistically worse' = paired 95% CI upper bound of Dual - Primal "
              ">= 0; the linear interpolation of Dual accuracy at s_p between bracketing Dual points is reported "
              "alongside")


def gather():
    """All arms: {cell: {label: (items, summary, source)}} from Wave 2A, Wave 2B and cited references."""
    out = {}
    for cell in CELLS:
        model, panel, kind = CELLS[cell]
        arms = {}
        for root, tag in ((g.S2A, "2A"), (g.S2B, "2B")):
            for name, (items, s, d) in cell_arms(root, cell).items():
                label = name if name not in arms else f"{name}#{tag}"
                arms[label] = (items, s, dict(kind=f"Gate 1.16 Wave {tag}", dir=rel(d)))
        for label in ("primal@0.90", "primal@0.95", "primal@0.97", "primal@0.50", "primal@0.35", "primal@64",
                      "allkept"):
            c = cited(model, panel, label)
            if c is not None:
                arms[f"cited:{label}"] = c
        if arms:
            out[cell] = arms
    return out


def lam_of(name):
    parts = name.split("#")[0].split(":")
    return float(parts[2]) if parts[0] == "dual" else None


def matched(dual_pts, s_p):
    ok = [p for p in dual_pts if p["skip"] >= s_p - 0.005]
    if not ok:
        return None
    return min(ok, key=lambda p: abs(p["skip"] - s_p))


def interp(dual_pts, s_p):
    pts = sorted(dual_pts, key=lambda p: p["skip"])
    for a, b in zip(pts, pts[1:]):
        if a["skip"] <= s_p <= b["skip"] and b["skip"] > a["skip"]:
            t = (s_p - a["skip"]) / (b["skip"] - a["skip"])
            return a["accuracy"] + t * (b["accuracy"] - a["accuracy"])
    return None


def stage2(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frz = json.loads((g.S2A / "dual_freeze.json").read_text())
    winner = frz["winner"]
    family = ":".join(winner.split(":")[:2])
    data = gather()
    rows, paired_doc, pareto = [], {}, []
    for cell, arms in data.items():
        model, panel, kind = CELLS[cell]
        for label, (items, s, src) in arms.items():
            rows.append(dict(model=model, cell=cell, arm=label, lam=lam_of(label) or "", n=s["n"],
                             accuracy=round(s["accuracy"], 4), physical_skip=round(s["skip"], 5),
                             N_over_C=round(s["N_over_C"], 4), N=round(s["N"], 3), C=round(s["C"], 3),
                             T=round(s["T"], 2), S_over_N=s.get("S_over_N", ""), W=s.get("W", ""),
                             clean_timing=s.get("clean_timing"), runaways=s.get("runaways", ""),
                             source=src.get("dir") or src.get("marker") or src.get("spec")))
        duals = {l: v for l, v in arms.items() if l.split("#")[0].startswith(family + ":")
                 and l.split("#")[0].split(":")[3] == winner.split(":")[3]}
        prim = {l: v for l, v in arms.items() if l.split("#")[0] == PRIMAL or l.startswith("cited:primal")}
        refs = {l: v for l, v in arms.items() if l.split("#")[0] in (PRIMAL, "allkept_fa4") or l.startswith("cited:")
                or l.split("#")[0].startswith("dual:naive:")}
        comp = {}
        for dl, (di, ds, _) in duals.items():
            for rl, (ri, rs, _) in refs.items():
                if set(di) != set(ri):
                    continue
                comp[f"{dl} vs {rl}"] = dict(paired(di, ri), dual_skip=ds["skip"], ref_skip=rs["skip"],
                                             dual_nc=ds["N_over_C"], ref_nc=rs["N_over_C"])
        dpts = [dict(label=l, lam=lam_of(l), skip=v[1]["skip"], accuracy=v[1]["accuracy"]) for l, v in duals.items()]
        for pl, (pi, ps, _) in prim.items():
            m = matched(dpts, ps["skip"])
            rec = dict(model=model, cell=cell, primal=pl, primal_skip=ps["skip"], primal_accuracy=ps["accuracy"],
                       dual_interp_accuracy=interp(dpts, ps["skip"]))
            if m is not None:
                di = duals[m["label"]][0]
                pc = paired(di, pi) if set(di) == set(pi) else None
                rec.update(dual=m["label"], dual_skip=m["skip"], dual_accuracy=m["accuracy"],
                           diff=pc["diff"] if pc else None, ci_lo=pc["ci_lo"] if pc else None,
                           ci_hi=pc["ci_hi"] if pc else None,
                           not_worse=(pc["ci_hi"] >= 0) if pc else None, better=(pc["diff"] > 0) if pc else None)
            pareto.append(rec)
        paired_doc[cell] = dict(comparisons=comp, dual_points=dpts)
    fields = ["model", "cell", "arm", "lam", "n", "accuracy", "physical_skip", "N_over_C", "N", "C", "T", "S_over_N",
              "W", "clean_timing", "runaways", "source"]
    with (out / "stage2_matrix.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    pf = ["model", "cell", "primal", "primal_skip", "primal_accuracy", "dual", "dual_skip", "dual_accuracy", "diff",
          "ci_lo", "ci_hi", "not_worse", "better", "dual_interp_accuracy"]
    with (out / "pareto_dual_vs_primal.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=pf)
        w.writeheader()
        for r in pareto:
            w.writerow({k: r.get(k, "") for k in pf})
    g.write_public(out / "paired_comparisons.json", dict(winner=winner, draws=DRAWS, seed=SEED, match_rule=MATCH_RULE,
                                                         cells=paired_doc, pareto=pareto), exist_ok=True)
    print("stage2:", len(rows), "arm rows,", len(pareto), "pareto rows ->", rel(out))
    return dict(rows=rows, pareto=pareto, paired=paired_doc, data=data)


# ----------------------------------------------------------------------------- Stage 3 tables
def stage3(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lat_rows, e2e_rows = [], []
    for f in sorted(g.S3.glob("**/latency_*.json")):
        doc = json.loads(f.read_text())
        model = doc["model"]
        configs = doc.get("configs") or doc.get("states") or {}
        for key, c in configs.items():
            if c.get("status") != "complete":
                lat_rows.append(dict(model=model, config=key, arm="", status=c.get("status")))
                continue
            for arm, m in c["module"].items():
                st = c["map_stats"].get(arm, {})
                lat_rows.append(dict(
                    model=model, config=key, batch=c.get("batch", 1), length=c["length"], arm=arm, status="complete",
                    optional_skip=st.get("optional_skip", ""), module_us=m["module_us"],
                    layer_us_min=m["layer_us_min"], layer_us_median=m["layer_us_median"],
                    layer_us_max=m["layer_us_max"],
                    ratio_vs_dense=m.get("ratio_vs_dense", {}).get("ratio", 1.0 if arm == "dense" else ""),
                    ratio_vs_dense_ci_hi=m.get("ratio_vs_dense", {}).get("ci_hi", ""),
                    ratio_vs_em2b=m.get("ratio_vs_em2b", {}).get("ratio", ""),
                    ratio_vs_em2b_ci_hi=m.get("ratio_vs_em2b", {}).get("ci_hi", ""),
                    ratio_vs_primal=m.get("ratio_vs_primal", {}).get("ratio", ""),
                    map_source=(c.get("map_source") or {}).get("kind", ""), source=rel(f)))
    for f in sorted(g.S3.glob("**/e2e_*.json")):
        if f.name.startswith("e2e_parity"):
            continue
        doc = json.loads(f.read_text())
        for key, c in doc["configs"].items():
            if c.get("status") != "complete":
                e2e_rows.append(dict(model=doc["model"], config=key, arm="", status=c.get("status")))
                continue
            for arm in c["step_ms"]:
                ci = c["ratio_ci"].get(arm, {})
                e2e_rows.append(dict(
                    model=doc["model"], config=key, batch=c["batch"], length=c["length"], arm=arm, status="complete",
                    step_ms=c["step_ms"][arm], attention_ms=c["attention_ms"][arm],
                    speedup_vs_dense=c["speedup_vs_dense"][arm],
                    step_over_dense_ci_hi=ci.get("step_over_dense", {}).get("ci_hi", ""),
                    step_over_em2b=ci.get("step_over_em2b", {}).get("ratio", ""),
                    step_over_em2b_ci_hi=ci.get("step_over_em2b", {}).get("ci_hi", ""),
                    step_over_primal=ci.get("step_over_primal", {}).get("ratio", ""),
                    step_over_primal_ci_hi=ci.get("step_over_primal", {}).get("ci_hi", ""),
                    optional_skip=c["map_stats"].get(arm, {}).get("optional_skip", ""),
                    dense_attention_share=c["dense_attention_share"],
                    map_source=(c.get("map_source") or {}).get("kind", ""), source=rel(f)))
    for name, rows in (("real_mask_latency_pareto.csv", lat_rows), ("e2e_dual_vs_primal.csv", e2e_rows)):
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with (out / name).open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
    print("stage3:", len(lat_rows), "latency rows,", len(e2e_rows), "e2e rows ->", rel(out))
    return lat_rows, e2e_rows


# ----------------------------------------------------------------------------- Wave 2B plan (pre-declared)
WAVE2B_RULE = (
    "pre-declared before the Wave 2A freeze is computed: the frozen winner (mode, lambda_u, cap) runs every remaining "
    "exposed-dev cell at lambda_u; the 3-point Pareto uses the winner family's Stage 0C amendment points "
    "(lambda_tight, lambda_u, lambda_stress) on LLaDA 32K / 4K and SDAR 32K, plus the amendment's matched lambda for "
    "LLaDA 4K-95 (the 4K-97 matched point ran in Wave 2A) so that every Primal 4K point has a matched Dual point; SDAR "
    "32K re-runs lambda_u and Primal in the same process with --record-masks 36 (36-layer Stage 3 maps and a cross-"
    "session determinism check against Wave 2A); DG GW-45K stress point = the amendment's matched lambda for "
    "tiles:64; HumanEval / SDAR 4K run --mode full (clean timing) with in-session allkept_fa4 on SDAR; when the "
    "freeze flags lambda_dg_needed, one per-block-size DG point (labelled) is appended; the optional AIME26 dynamic-"
    "length probe is not run: none of the Gate 1.16 runners (Gate 1.8 LLaDA RULER / HumanEval, Gate 1.14 SDAR "
    "RULER / HumanEval) has an AIME panel and adding one is outside the frozen harness (disclosed)")


LAMBDA_DG_RULE = ("per-block-size lambda_dg (only when the freeze flags lambda_dg_needed): the Stage 0C sweep lambda "
                  "that maximizes DG GW-45K coverage (minimum skip_all) subject to skip_all >= 0.75, at the frozen "
                  "cap law; labelled per-block-size, never universal (Criterion 3 -> PARTIAL_R32_UNIVERSAL)")


def dg_coverage_lambda(variant, cap):
    rows = list(csv.DictReader((g.S0F / "threshold_sweep.csv").open()))
    pts = [(float(r["skip_all"]), float(r["lam"])) for r in rows if r["variant"] == variant and r["cap_law"] == cap
           and r["model"] == "dg" and r["task"].startswith("graph") and float(r["skip_all"]) >= 0.75]
    return min(pts)[1]


def plan2b(args):
    frz = _j(g.S2A / "dual_freeze.json")
    amend = _j(g.S0F / "stage0_decision_amendment.json")
    w = frz["winner"]
    fam, mode, lam_u, cap = w.split(":")[0], w.split(":")[1], frz["lambda_u"], frz["cap_law"]
    variant = frz["mode"]
    pts = amend["points"][variant]
    tight, stress = pts["pareto"]["tight"], pts["pareto"]["stress"]
    m = {k.split("|")[0] + "|" + k.split("|")[1]: v["lam"] for k, v in pts["matched"].items()}
    lam4k95 = m["llada_ruler4k|skip:0.95892"]
    lam_dg = m["dg_graphwalks45k|tiles:64"]
    lam_dg_cov = dg_coverage_lambda(variant, cap)

    def arm(x):
        return f"{fam}:{mode}:{x:g}:{cap}"
    S2B = rel(g.S2B)
    llada = "experiments/gate1_16_llada_runner.py"
    sdar = "experiments/gate1_16_sdar_runner.py"
    dg = "experiments/gate1_16_dg_runner.py"
    steps = [
        dict(label="s2b_llada_ruler32k_pareto", limit=8.0, stop=11.0,
             argv=[llada, "ruler32k", "95", f"{S2B}/llada_ruler32k", "--mode", "screen", "--record-masks", "20",
                   "--arms", arm(tight), arm(stress)]),
        dict(label="s2b_llada_ruler4k_pareto", limit=8.0, stop=11.0,
             argv=[llada, "ruler4k", "95", f"{S2B}/llada_ruler4k", "--mode", "screen", "--record-masks", "20",
                   "--arms", arm(tight), arm(stress), arm(lam4k95)]),
        dict(label="s2b_sdar_ruler32k_pareto", limit=8.0, stop=11.0,
             argv=[sdar, "run", "ruler32k", "95", f"{S2B}/sdar_ruler32k", "--mode", "audit", "--record-masks", "36",
                   "--arms", arm(tight), arm(stress), w, PRIMAL]),
        dict(label="s2b_llada_humaneval", limit=8.5, stop=11.0,
             argv=[llada, "humaneval", "50", f"{S2B}/llada_humaneval", "--mode", "full", "--arms", w]),
        dict(label="s2b_sdar_ruler4k", limit=8.5, stop=11.0,
             argv=[sdar, "run", "ruler4k", "95", f"{S2B}/sdar_ruler4k", "--mode", "full", "--arms", w,
                   "allkept_fa4"]),
        dict(label="s2b_sdar_humaneval", limit=8.5, stop=11.0,
             argv=[sdar, "run", "humaneval", "50", f"{S2B}/sdar_humaneval", "--mode", "full", "--arms", w,
                   "allkept_fa4"]),
        dict(label="s2b_dg_gw45k_stress", limit=9.0, stop=11.0, halt_on_error=False,
             argv=[dg, "graphwalks45k", "64", f"{S2B}/dg_gw45k", "--mode", "screen", "--record-masks", "20",
                   "--arms", arm(lam_dg)]),
        dict(label="s2b_dg_humaneval", limit=9.0, stop=11.0, halt_on_error=False,
             argv=[dg, "humaneval", "50", f"{S2B}/dg_humaneval", "--mode", "full", "--arms", w]),
    ]
    if frz.get("lambda_dg_needed"):
        steps.insert(7, dict(label="s2b_dg_gw45k_lambda_dg", limit=9.0, stop=11.0, halt_on_error=False,
                             argv=[dg, "graphwalks45k", "64", f"{S2B}/dg_gw45k_lambda_dg", "--mode", "screen",
                                   "--record-masks", "20", "--arms", arm(args.lambda_dg or lam_dg_cov)]))
    for st in steps:
        g.sealed_guard(*st["argv"])
    plan = dict(gate="1.16", stage="2B", rule=WAVE2B_RULE, winner=w, lambda_u=lam_u, cap_law=cap,
                pareto=dict(tight=tight, lambda_u=lam_u, stress=stress, llada_4k95_matched=lam4k95),
                dg_stress_arm=arm(lam_dg), lambda_dg=(args.lambda_dg or lam_dg_cov) if frz.get("lambda_dg_needed") else None,
                lambda_dg_rule=LAMBDA_DG_RULE, aime_probe="not run (no AIME panel in the Gate 1.16 runners; disclosed)",
                steps=[dict(label=st["label"], argv=st["argv"][1:]) for st in steps],
                freeze_sha256=g.sha(g.S2A / "dual_freeze.json"), utc=g.utc())
    g.write_public(g.S2B / "wave2b_plan.json", plan, exist_ok=args.force)
    qp = g.QUEUE / "plans" / "stage2b.json"
    with qp.open("w" if args.force else "x") as fh:
        json.dump(steps, fh, indent=1)
    print(json.dumps(plan["pareto"]), [st["label"] for st in steps])
    return plan


# ----------------------------------------------------------------------------- Stage 3 plan
STAGE3_RULE = (
    "Stage 3 uses the frozen winner at lambda_u and a matched-95 arm = the winner-family Pareto arm with recorded "
    "maps whose realized physical skip on the model's 32K cell is closest to 0.95 (none when that is lambda_u "
    "itself); Primal maps = the in-session Primal arm of the same cell (LLaDA 32K Wave 2A, 20 layers; SDAR 32K Wave "
    "2B, 36 layers) and, for DiffusionGemma, the Gate 1.13 GW-45K tiles:64 Primal maps (read-only); DG stress = the "
    "Wave 2B matched tiles:64 lambda; EM@2B f / N/C = Primal's (LLaDA / SDAR, same r = 4 schedule) and the Gate 1.7 "
    "canonical EM leaf (DG, as Gate 1.13); timing 20 rounds x 10 replays")
G17_EM_LEAF = REPO / ("results/gate1_7_dllm_native_alg_20261205/stage1_attribution_latency/attempt001/"
                      "dg_graphwalks45k_64_blat/uniformx_1.28125_plain")


def plan3(args):
    frz = _j(g.S2A / "dual_freeze.json")
    p2b = _j(g.S2B / "wave2b_plan.json")
    w = frz["winner"]
    fam = ":".join(w.split(":")[:2])
    cap = frz["cap_law"]
    pick, src = {}, {}
    for model, cell, root_w, root_p in (("llada", "llada_ruler32k", g.S2A, g.S2A), ("sdar", "sdar_ruler32k", g.S2B, g.S2B)):
        best, cands = None, {}
        for root in (g.S2A, g.S2B):
            for name, (items, s_, d) in cell_arms(root, cell).items():
                if name.startswith(fam + ":") and name.endswith(":" + cap) and (d / "private").exists() and \
                        any((d / "private").glob("masks_*.pt")):
                    cands.setdefault(name, (s_["skip"], d))
        if cands:
            best = min(cands, key=lambda a: abs(cands[a][0] - 0.95))
        pick[model] = None if best in (None, w) else best
        wdir = (root_w / cell / arm_dir(w))
        src[model] = dict(winner=rel(wdir), primal=rel(root_p / cell / arm_dir(PRIMAL)),
                          matched95=rel(cands[best][1]) if pick[model] else None,
                          realized_skip={a: v[0] for a, v in cands.items()})
    dg_stress = p2b["dg_stress_arm"]
    e = "experiments/gate1_16_e2e.py"
    S3 = rel(g.S3)

    def duals(model):
        d = [f"{w}={src[model]['winner']}"]
        if pick[model]:
            d.append(f"{pick[model]}={src[model]['matched95']}")
        return d
    common = ["--rounds", "20", "--repeats", "10"]
    steps = [
        dict(label="s3_llada_latency", limit=10.0, stop=11.0,
             argv=[e, "latency", "llada", f"{S3}/llada_latency", "--primal", src["llada"]["primal"], "--dual",
                   *duals("llada"), "--configs", "1xreal", "4xreal", "8xreal", "1x131072", "4x131072", "8x131072",
                   *common]),
        dict(label="s3_sdar_latency", limit=10.0, stop=11.0,
             argv=[e, "latency", "sdar", f"{S3}/sdar_latency", "--primal", src["sdar"]["primal"], "--dual",
                   *duals("sdar"), "--configs", "1xreal", "4xreal", "8xreal", "1x65536", "4x65536", *common]),
        dict(label="s3_dg_latency", limit=10.0, stop=11.0, halt_on_error=False,
             argv=[e, "dg", f"{S3}/dg_latency", "--primal", rel(G13 / "stage3_full_verify/attempt001/"
                                                                   "dg_graphwalks45k_64/geo_2_disc-fast"),
                   "--dual", f"{w}={rel(g.S2A / 'dg_gw45k' / arm_dir(w))}",
                   f"{dg_stress}={rel(g.S2B / 'dg_gw45k' / arm_dir(dg_stress))}", "--em-rates", rel(G17_EM_LEAF),
                   "--states", "real", "131072", *common]),
        dict(label="s3_llada_e2e", limit=10.5, stop=11.0,
             argv=[e, "e2e", "llada", f"{S3}/llada_e2e", "--primal", src["llada"]["primal"], "--dual",
                   *duals("llada"), "--configs", "1xreal", "4xreal", "8xreal", "4x65536", "8x65536", "1x131072",
                   "4x131072", *common]),
        dict(label="s3_sdar_e2e", limit=10.5, stop=11.0,
             argv=[e, "e2e", "sdar", f"{S3}/sdar_e2e", "--primal", src["sdar"]["primal"], "--dual", *duals("sdar"),
                   "--configs", "1xreal", "4xreal", "8xreal", "4x65536", *common]),
    ]
    plan = dict(gate="1.16", stage="3", rule=STAGE3_RULE, winner=w, matched95=pick, sources=src,
                dg_stress_arm=dg_stress, steps=[dict(label=st["label"], argv=st["argv"][1:]) for st in steps],
                utc=g.utc())
    g.write_public(g.S3 / "stage3_plan.json", plan, exist_ok=args.force)
    with (g.QUEUE / "plans" / "stage3.json").open("w" if args.force else "x") as fh:
        json.dump(steps, fh, indent=1)
    print(json.dumps(dict(matched95=pick, realized={m: v["realized_skip"] for m, v in src.items()}), indent=1))
    return plan


# ----------------------------------------------------------------------------- Stage 4: purge, release, final
def purge(args):
    """Delete Stage 0 snapshots and ``private_cache/`` with a per-file SHA-256 receipt (written before deletion)."""
    targets = sorted(g.S0F.glob("capture/*/snapshots/private")) + [g.PRIVATE_CACHE]
    receipt = dict(gate="1.16", stage="4", rule="Stage 0 Q/K-derived snapshots and private_cache/ purged before "
                                                 "closeout; per-file SHA-256 recorded before deletion", targets={})
    for t in targets:
        if not t.exists():
            receipt["targets"][rel(t)] = dict(status="absent")
            continue
        files = {}
        for f in sorted(p for p in t.rglob("*") if p.is_file() and not p.is_symlink()):
            files[str(f.relative_to(t))] = dict(sha256=g.sha(f), bytes=f.stat().st_size)
        receipt["targets"][rel(t)] = dict(status="to_delete", files=len(files),
                                          bytes=sum(v["bytes"] for v in files.values()), file_sha256=files)
    out = g.FINAL / "purge_receipt.json"
    g.write_public(out, receipt, exist_ok=True)
    for t in targets:
        if t.exists():
            shutil.rmtree(t)
            receipt["targets"][rel(t)]["status"] = "deleted" if not t.exists() else "FAILED"
    receipt["all_deleted"] = all(not t.exists() for t in targets)
    receipt["utc"] = g.utc()
    g.write_public(out, receipt, exist_ok=True)
    print("purge:", {k: (v["status"], v.get("files")) for k, v in receipt["targets"].items()})
    return receipt


def release(args):
    """Release the lease and verify Default / 0 MiB / 0 clients / 0 ECC with the read-only Gate 1.7 verifier."""
    import subprocess
    q = g.QUEUE / "queue.jsonl"
    events = [json.loads(x) for x in q.read_text().splitlines()] if q.exists() else []
    starts = sum(e["event"] == "start" for e in events)
    ends = sum(e["event"] == "end" for e in events)
    if starts != ends:
        raise SystemExit(f"a queue step is still running ({starts} starts / {ends} ends)")
    clients = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
    from experiments import gate1_7_release as rel7
    g.FINAL.mkdir(parents=True, exist_ok=True)
    rel7.STUDY, rel7.LEASE_ROOT = g.STUDY, g.LEASE
    rel7.OUT = g.FINAL / "gpu_release_verification.json"
    rel7.HARD_CAP_HOURS, rel7.WORKER_CUTOFF_HOURS = g.HARD_CAP_HOURS, g.WORKER_CUTOFF_HOURS
    print("clients before release:", clients.strip().splitlines())
    rel7.main()


CRITERIA = dict(
    C1="commits landed (0 privacy findings, frozen kernels match); SDAR determinism fixed; select_threshold CPU / CUDA "
       "parity tests pass; 0 unseen-length recompiles; 1-graph capture replay-equal on LLaDA, SDAR and DG with 0 "
       "replay captures / compiles; 0 PTX spills; winner's selector <= 0.80x select_principled on SDAR 32K B=1 and "
       "LLaDA 128K B=1",
    C2="matched physical skip (MATCH_RULE) on LLaDA 32K, LLaDA 4K, SDAR 32K: no matched pair significantly worse "
       "(CI_hi >= 0) and >= 1 matched pair per cell; improves (diff > 0) the matched 4K-95 pair or DG GW-45K (Dual "
       "stress point vs Primal B=64 at >= its skip - 0.5 pp); beats naive_topp (diff > 0) on >= 1 32K cell",
    C3="one (lambda_u, cap): LLaDA 32K >= 89.0 (skip >= 0.90), 4K >= 79.5, HE >= 81.0 with N/C <= 1.05x allkept; SDAR "
       "32K >= 60.5 (skip >= 0.90), 4K >= 84.0, HE >= 68.0; DG HE >= 94.5, GW-45K >= 44.0 with <= 2/15 runaways at "
       ">= 0.75 skip and DG 45K attention < 0.80x dense; a separate lambda_dg -> PARTIAL_R32_UNIVERSAL",
    C4="Stage 3 real ragged masks (universal lambda_u; matched-95 arm reported, used only if lambda_u fails): LLaDA "
       "E2E 8x64K >= 1.18x, 4x128K >= 1.24x dense, step / EM@2B CI_hi < 1.0 at both; SDAR E2E 4x32K >= 1.26x, 8x32K "
       ">= 1.42x, 4x64K >= 1.48x dense, 1x32K step / EM@2B <= 1.00 and < EM@2B at B = 4, 8; DG attention 128K <= "
       "0.35x dense and < EM@2B, 45K < 0.80x dense at lambda_u, <= 0.48x at stress",
    C5="< 12.0 GPU-h with verified clean release; 0 privacy findings, private dirs 0700, purge receipts; 0 timed "
       "captures / compiles (Stage 2 clean replays, Stage 3 Gate); frozen kernel hashes, Global_Supervisor/ and "
       "sealed Gate 2 reserves untouched")


def _j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def criterion1(frz):
    s1, s0 = g.S1, g.S0P
    git = _j(s0 / "git_commits.json") or {}
    det = _j(s0 / "sdar_determinism.json") or {}
    cuda = _j(s1 / "rerun_tests/cuda_tests.json") or _j(s1 / "cuda_tests.json") or {}
    cpu = _j(g.FINAL / "cpu_tests.json") or {}
    rec = _j(s1 / "recompile_audit.json") or {}
    chain = _j(s1 / "chain_capture.json") or {}
    ptx = _j(s1 / "ptx_audit.json") or {}
    bench = _j(s1 / "selector_bench.json") or {}
    key = f"thr_{frz['mode']}_{frz['cap_law']}"
    ratios = {st: (bench.get("ratios_at_go_states") or {}).get(st, {}).get(key) for st in ("sdar_33856_b1",
                                                                                          "llada_131072_b1")}
    models = {k.split("_")[0] for k in (chain.get("chains") or {})}
    checks = dict(
        commits=bool(git.get("commits")) and git.get("privacy_findings_total") == 0 and bool(git.get("frozen_kernels_match")),
        sdar_determinism_fixed=det.get("status") == "fixed",
        cuda_parity_tests=cuda.get("returncode") == 0,
        cpu_parity_tests=cpu.get("returncode") == 0,
        zero_unseen_recompiles=bool(rec.get("zero_recompiles_unseen")),
        one_graph_capture_3_models=bool(chain.get("all_replays_bitwise_equal")) and bool(
            chain.get("all_zero_replay_capture_compile")) and {"llada", "sdar", "dg"} <= models,
        zero_spills=bool(ptx.get("zero_spills")) and bool(ptx.get("ptxas_ok")),
        selector_ratio_le_0p80=all(r is not None and r <= 0.80 for r in ratios.values()))
    return dict(passed=all(checks.values()), checks=checks, selector_ratios=dict(key=key, **ratios),
                note="EM@2B select_fused (fixed count, no threshold) is faster than both principled and threshold "
                     "selectors (selector_bench.csv); disclosed, not part of the criterion")


def criterion2(st2, frz):
    pareto = st2["pareto"]
    cells = ("llada_ruler32k", "llada_ruler4k", "sdar_ruler32k")
    per = {c: [r for r in pareto if r["cell"] == c and r.get("dual")] for c in cells}
    any_worse = [r for c in cells for r in per[c] if r.get("not_worse") is False]
    covered = {c: len(per[c]) for c in cells}
    k4 = [r for r in per["llada_ruler4k"] if r["primal"].endswith("primal@0.95")]
    improves_4k95 = any((r.get("diff") or 0) > 0 for r in k4)
    dg = st2["data"].get("dg_gw45k", {})
    prim = dg.get("cited:primal@64")
    improves_dg = False
    dg_rows = []
    if prim:
        for label, (items, s, _) in dg.items():
            if label.split("#")[0].startswith(":".join(frz["winner"].split(":")[:2]) + ":") and \
                    s["skip"] >= prim[1]["skip"] - 0.005:
                d = s["accuracy"] - prim[1]["accuracy"]
                dg_rows.append(dict(arm=label, skip=s["skip"], accuracy=s["accuracy"], diff=d,
                                    runaways=s.get("runaways")))
                improves_dg = improves_dg or d > 0
    naive = frz.get("winner_vs_naive") or {}
    naive_cells = sorted({c for v in naive.values() for c in v.get("winner_better_cells", []) if "32k" in c})
    checks = dict(no_matched_pair_significantly_worse=not any_worse,
                  every_cell_has_a_matched_pair=all(covered.values()),
                  improves_4k95_or_dg=improves_4k95 or improves_dg, beats_naive_on_a_32k_cell=bool(naive_cells))
    return dict(passed=all(checks.values()), checks=checks, matched_pairs_per_cell=covered,
                worse_pairs=[dict(cell=r["cell"], primal=r["primal"], dual=r["dual"], diff=r["diff"], ci_hi=r["ci_hi"])
                             for r in any_worse],
                improves=dict(llada_4k95=improves_4k95, dg_gw45k=improves_dg, dg_rows=dg_rows),
                naive_cells=naive_cells, match_rule=MATCH_RULE)


THRESH3 = {("llada_ruler32k", "acc"): 89.0, ("llada_ruler32k", "skip"): 0.90, ("llada_ruler4k", "acc"): 79.5,
           ("llada_humaneval", "acc"): 81.0, ("sdar_ruler32k", "acc"): 60.5, ("sdar_ruler32k", "skip"): 0.90,
           ("sdar_ruler4k", "acc"): 84.0, ("sdar_humaneval", "acc"): 68.0, ("dg_humaneval", "acc"): 94.5,
           ("dg_gw45k", "acc"): 44.0, ("dg_gw45k", "skip"): 0.75}


def universal_arm(data, cell, winner):
    arms = data.get(cell, {})
    for label in (winner, f"{winner}#2B"):
        if label in arms:
            return label, arms[label]
    return None, None


def criterion3(st2, frz, lat):
    data, winner = st2["data"], frz["winner"]
    res, checks = {}, {}
    for cell in ("llada_ruler32k", "llada_ruler4k", "llada_humaneval", "sdar_ruler32k", "sdar_ruler4k",
                 "sdar_humaneval", "dg_humaneval", "dg_gw45k"):
        label, v = universal_arm(data, cell, winner)
        if v is None:
            checks[cell] = False
            res[cell] = dict(status="missing")
            continue
        s = v[1]
        ok = s["accuracy"] >= THRESH3[(cell, "acc")]
        if (cell, "skip") in THRESH3:
            ok = ok and s["skip"] >= THRESH3[(cell, "skip")]
        r = dict(arm=label, accuracy=s["accuracy"], skip=s["skip"], N_over_C=s["N_over_C"], n=s["n"])
        if cell == "llada_humaneval":
            ak = data[cell].get("cited:allkept")
            r["allkept_N_over_C"] = ak[1]["N_over_C"] if ak else None
            ok = ok and ak is not None and s["N_over_C"] <= 1.05 * ak[1]["N_over_C"]
        if cell == "dg_gw45k":
            r["runaways"] = s.get("runaways")
            dg_attn = None
            for row in lat:
                if row.get("model") == "dg" and str(row.get("config", "")).endswith("_real") and row.get("arm") == winner:
                    dg_attn = _num(row.get("ratio_vs_dense"))
            r["attention_ratio_vs_dense"] = dg_attn
            ok = ok and (s.get("runaways") or 0) <= 2 and dg_attn is not None and dg_attn < 0.80
        r["passed"] = ok
        res[cell], checks[cell] = r, ok
    r32 = [c for c in checks if not c.startswith("dg_")]
    lam_dg = None
    if frz.get("lambda_dg_needed"):
        arms = data.get("dg_gw45k_lambda_dg", {})
        lab = next((l for l in arms if l.split("#")[0].startswith("dual:")), None)
        if lab:
            s = arms[lab][1]
            ok = s["accuracy"] >= THRESH3[("dg_gw45k", "acc")] and s["skip"] >= THRESH3[("dg_gw45k", "skip")] and \
                (s.get("runaways") or 0) <= 2
            lam_dg = dict(arm=lab, accuracy=s["accuracy"], skip=s["skip"], runaways=s.get("runaways"), passed=ok)
    if all(checks.values()):
        status = "PASS"
    elif all(checks[c] for c in r32) and lam_dg and lam_dg["passed"] and checks.get("dg_humaneval"):
        status = "PARTIAL_R32_UNIVERSAL"
    else:
        status = "FAIL"
    return dict(passed=status == "PASS", status=status, cells=res, lambda_dg=lam_dg,
                failed_cells=[c for c, v in checks.items() if not v],
                rule="PASS = every cell at the universal point; PARTIAL_R32_UNIVERSAL = every R = 32 cell and DG "
                     "HumanEval pass at lambda_u and the labelled per-block-size lambda_dg passes the DG GW-45K bar; "
                     "else FAIL", thresholds={f"{a}|{b}": v for (a, b), v in THRESH3.items()})


def criterion4(lat, e2e, frz, matched95):
    """Per model: pass at lambda_u, else at that model's matched-95 arm (``matched95``: {model: arm or None})."""
    winner = frz["winner"]
    if not isinstance(matched95, dict):
        matched95 = {m: matched95 for m in ("llada", "sdar", "dg")}

    def e(model, config, arm, key):
        for r in e2e:
            if r.get("model") == model and r.get("config") == config and r.get("arm") == arm:
                return _num(r.get(key))
        return None

    def cfg(model, b, L):
        keys = sorted({r["config"] for r in e2e if r.get("model") == model and r.get("batch") == b})
        cands = [k for k in keys if abs(int(k.split("x")[1]) - L) <= 0.05 * L]
        return cands[0] if cands else f"{b}x{L}"

    def dg(state_suffix, arm_name):
        for r in lat:
            if r.get("model") == "dg" and str(r.get("config", "")).endswith(state_suffix) and r.get("arm") == arm_name:
                return _num(r.get("ratio_vs_dense")), _num(r.get("ratio_vs_em2b"))
        return None, None

    def checks(model, arm):
        c = {}
        if model == "llada":
            for b, L, thr in ((8, 65536, 1.18), (4, 131072, 1.24)):
                k = cfg("llada", b, L)
                sp, hi = e("llada", k, arm, "speedup_vs_dense"), e("llada", k, arm, "step_over_em2b_ci_hi")
                c[f"llada_{k}"] = dict(speedup=sp, threshold=thr, em2b_ci_hi=hi,
                                       ok=sp is not None and sp >= thr and hi is not None and hi < 1.0)
        elif model == "sdar":
            for b, L, thr in ((4, 32768, 1.26), (8, 32768, 1.42), (4, 65536, 1.48)):
                k = cfg("sdar", b, L)
                sp, em = e("sdar", k, arm, "speedup_vs_dense"), e("sdar", k, arm, "step_over_em2b")
                c[f"sdar_{k}"] = dict(speedup=sp, threshold=thr, em2b_ratio=em,
                                      ok=sp is not None and sp >= thr and em is not None and em < 1.0)
            k = cfg("sdar", 1, 32768)
            em1 = e("sdar", k, arm, "step_over_em2b")
            c[f"sdar_{k}_vs_em2b"] = dict(ratio=em1, threshold=1.0, ok=em1 is not None and em1 <= 1.0)
        else:
            d128, e128 = dg("131072_stress", arm)
            c["dg_128k"] = dict(ratio_vs_dense=d128, ratio_vs_em2b=e128, threshold=0.35,
                                ok=d128 is not None and d128 <= 0.35 and e128 is not None and e128 < 1.0)
            d45, _ = dg("_real", winner)
            c["dg_45k_lambda_u"] = dict(ratio_vs_dense=d45, threshold=0.80, ok=d45 is not None and d45 < 0.80)
            stress = frz.get("dg_stress_arm")
            ds, _ = dg("_real", stress) if stress else (None, None)
            c["dg_45k_stress"] = dict(arm=stress, ratio_vs_dense=ds, threshold=0.48, ok=ds is not None and ds <= 0.48)
        return c
    out = {}
    for model in ("llada", "sdar", "dg"):
        arms = [winner] + ([matched95.get(model)] if matched95.get(model) and matched95.get(model) != winner else [])
        per = {a: checks(model, a) for a in arms}
        ok = [a for a in arms if all(v["ok"] for v in per[a].values())]
        out[model] = dict(arms=per, passed=bool(ok), passed_at=ok[0] if ok else None)
    return dict(passed=all(v["passed"] for v in out.values()), models=out,
                passed_at={m: v["passed_at"] for m, v in out.items()},
                note="LLaDA / SDAR: 20 / 36-layer graphed E2E step with real ragged maps; DG: real-mask attention "
                     "module (45K real maps; 128K planted stress)")


def criterion5(priv, hyg, rel_doc):
    checks = dict(gpu_hours_lt_12=bool(rel_doc) and rel_doc.get("status") == "verified" and rel_doc.get("gpu_hours", 99) < 12.0,
                  clean_release=bool(rel_doc) and rel_doc.get("status") == "verified",
                  privacy_zero_findings=priv.get("passed", False),
                  zero_timed_captures_compiles=hyg.get("timed_captures_compiles") == 0,
                  frozen_kernels=hyg.get("frozen_kernels_ok", False),
                  global_supervisor_untouched=hyg.get("global_supervisor_untouched", False),
                  sealed_untouched=hyg.get("sealed_untouched", False),
                  purge_receipts=hyg.get("purge_all_deleted", False))
    return dict(passed=all(checks.values()), checks=checks)


def hygiene():
    import subprocess
    out = dict(frozen_kernels_ok=False)
    try:
        out["frozen_kernels"] = g.assert_frozen()
        out["frozen_kernels_ok"] = True
    except Exception as exc:                                   # noqa: BLE001
        out["frozen_kernels_error"] = str(exc)[:200]
    st = subprocess.run(["git", "status", "--porcelain", "--", "Global_Supervisor"], cwd=REPO, capture_output=True,
                        text=True).stdout.strip()
    git = _j(g.S0P / "git_commits.json") or {}
    out["global_supervisor_git_status"] = st
    out["global_supervisor_untouched"] = st == "" and bool(git.get("global_supervisor_working_tree_matches_commit"))
    timed, sources = 0, []
    for f in list(g.S2A.rglob("records.jsonl")) + list(g.S2B.rglob("records.jsonl")) + \
            list(g.S2A.rglob("clean.jsonl")) + list(g.S2B.rglob("clean.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            t = r.get("timed_compile_capture") or {}
            timed += sum(int(v) for v in t.values() if isinstance(v, (int, float)))
        sources.append(rel(f))
    for f in list(g.S2A.rglob("*_clean.json")) + list(g.S2B.rglob("*_clean.json")):
        r = json.loads(f.read_text())
        timed += int(r.get("captures_inside_clean", 0) or 0) + int(r.get("compiles_inside_clean", 0) or 0)
    s3_ok = True
    for f in g.S3.rglob("*.json"):
        d = _j(f) or {}
        for c in list((d.get("configs") or {}).values()) + list((d.get("states") or {}).values()):
            if isinstance(c, dict) and c.get("status") == "complete" and "untimed_counters" not in c:
                s3_ok = False
    out["timed_captures_compiles"] = timed if s3_ok else -1
    out["stage3_gate_asserted"] = s3_ok
    sealed_hits = []
    for f in list(g.QUEUE.glob("queue.jsonl")):
        for line in f.read_text().splitlines():
            e = json.loads(line)
            if e.get("event") == "start":
                low = " ".join(e.get("argv", [])).lower()
                hits = [m for m in g.SEALED_MARKERS if m in low]
                if hits:
                    sealed_hits.append(dict(step=e.get("step"), markers=hits))
    out["sealed_queue_hits"] = sealed_hits
    out["sealed_untouched"] = not sealed_hits
    pr = _j(g.FINAL / "purge_receipt.json") or {}
    out["purge_all_deleted"] = bool(pr.get("all_deleted"))
    out["read_only_models_untouched"] = {p: subprocess.run(["git", "status", "--porcelain", "--", p], cwd=REPO,
                                                             capture_output=True, text=True).stdout.strip() == ""
                                         for p in ("experiments/gate1_11_kernels.py", "experiments/gate1_13_kernels.py")}
    return out


def _f(x, n=2):
    return "" if x is None or x == "" else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def write_summary(fin, doc, st2, lat, e2e, frz):
    crit = doc["criteria"]
    L = [f"# Gate 1.16 Dual top-p R1-Geo(lambda, cap): {doc['decision']}", "",
         f"Winner (frozen in Wave 2A): `{frz['winner']}` (mode {frz['mode']}, lambda_u {frz['lambda_u']}, cap "
         f"{frz['cap_law']}). Criterion 3 status: {doc['c3_status']}.", "",
         "Computed mechanically by `experiments/gate1_16_report.py final`; all cohorts are exposed development "
         "cohorts (Gate 2 reserves sealed). LLaDA Primal references are cited prior-gate runs (Gate 1.16 re-ran "
         "Primal 32K-95 in session: 26/26 identical output SHA-256).", "", "## GO / NO-GO", "",
         "| Criterion | Passed | Checks |", "|---|---|---|"]
    for k, c in crit.items():
        checks = c.get("checks") or c.get("cells") or c.get("models") or {}
        bad = [n for n, v in checks.items() if (v is False) or (isinstance(v, dict) and v.get("passed") is False)]
        L.append(f"| {k} | {'yes' if c['passed'] else 'NO'} | {'all pass' if not bad else 'fail: ' + ', '.join(bad)} |")
    L += ["", "## Universal operating point (Criterion 3)", "", "| Cell | Accuracy | Physical skip | N/C | n | Pass |",
          "|---|---|---|---|---|---|"]
    for cell, r in crit["C3"]["cells"].items():
        L.append(f"| {cell} | {_f(r.get('accuracy'))} | {_f(r.get('skip'), 4)} | {_f(r.get('N_over_C'), 3)} | "
                 f"{r.get('n', '')} | {r.get('passed', r.get('status'))} |")
    L += ["", "## Matched-skip Pareto vs Primal (Criterion 2)", "",
          "| Cell | Primal | Primal skip / acc | Dual | Dual skip / acc | Diff [95% CI] | Interp. Dual acc |",
          "|---|---|---|---|---|---|---|"]
    for r in st2["pareto"]:
        L.append(f"| {r['cell']} | {r['primal']} | {_f(r['primal_skip'], 4)} / {_f(r['primal_accuracy'])} | "
                 f"{r.get('dual', '-')} | {_f(r.get('dual_skip'), 4)} / {_f(r.get('dual_accuracy'))} | "
                 f"{_f(r.get('diff'))} [{_f(r.get('ci_lo'))}, {_f(r.get('ci_hi'))}] | "
                 f"{_f(r.get('dual_interp_accuracy'))} |")
    L += ["", "## Real-mask attention module (Stage 3)", "",
          "| Model | Config | Arm | Opt. skip | Module us | Layer us min / med / max | x dense | x EM@2B | x Primal |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in lat:
        if r.get("status") != "complete":
            L.append(f"| {r.get('model')} | {r.get('config')} | - | | {r.get('status')} | | | | |")
            continue
        L.append(f"| {r['model']} | {r['config']} | {r['arm']} | {_f(r.get('optional_skip'), 4)} | "
                 f"{_f(r['module_us'], 1)} | {_f(r['layer_us_min'], 1)} / {_f(r['layer_us_median'], 1)} / "
                 f"{_f(r['layer_us_max'], 1)} | {_f(r.get('ratio_vs_dense'), 3)} | {_f(r.get('ratio_vs_em2b'), 3)} | "
                 f"{_f(r.get('ratio_vs_primal'), 3)} |")
    L += ["", "## Full CUDA-graphed batched E2E decode step (Stage 3)", "",
          "| Model | Config | Arm | Step ms | Speedup vs dense | Step / EM@2B [CI hi] | Step / Primal [CI hi] |",
          "|---|---|---|---|---|---|---|"]
    for r in e2e:
        if r.get("status") != "complete":
            L.append(f"| {r.get('model')} | {r.get('config')} | - | {r.get('status')} | | | |")
            continue
        L.append(f"| {r['model']} | {r['config']} | {r['arm']} | {_f(r['step_ms'], 3)} | {_f(r['speedup_vs_dense'], 3)} "
                 f"| {_f(r.get('step_over_em2b'), 3)} [{_f(r.get('step_over_em2b_ci_hi'), 3)}] | "
                 f"{_f(r.get('step_over_primal'), 3)} [{_f(r.get('step_over_primal_ci_hi'), 3)}] |")
    L += ["", "## Disclosures", "",
          "- Stage 0C mechanical decision was degenerate; the disclosed amendment (`stage0_decision_amendment.json`) "
          "chose cap sq4 and the promoted lambdas; the mechanical lambda_u ran as a labelled check.",
          "- EM@2B's fixed-count `select_fused` is faster than both threshold and principled selectors "
          "(selector_bench.csv); the C1 ratio is against `select_principled` as specified.",
          "- Stage 3 real maps share one capacity per batch (ragged requests; dense / EM run the full common length); "
          "64K / 128K use the Gate 1.7 planted-stress geometry with each rule's own maps (no exposed cohort that long).",
          "- The optional AIME26 dynamic-length probe was not run (no Gate 1.16 AIME runner; disclosed in the Wave 2B "
          "plan rule).",
          "- DG GW-45K misses at lambda_u; the pre-declared per-block-size lambda_dg (LAMBDA_DG_RULE -> 0.10) also has "
          "5 / 15 runaways, so no separate lambda_dg rescues DG (C3 = FAIL, not PARTIAL_R32_UNIVERSAL). DG GW-45K "
          "has 15 runaway-dominated items: neighbouring lambdas swing accuracy by ~20 pp.",
          "- C4 SDAR passes only at the matched-95 arm (lambda 0.54): at lambda_u the 1 x 32K step / EM@2B is 1.006.",
          "- The first `final` computation (C1 / C5 false from two closeout defects: a 0775 reservation private dir, and "
          "a CPU harness that ran the frozen Gate 1.13 discovery kernel in the Triton interpreter) is retained in "
          "`superseded_r1/`; remediation and evidence in exploration_log.md and cpu_interpreter_diagnosis.json.",
          "- See exploration_log.md for incidents (failed attempts retained) and hygiene.json / privacy_scan.json."]
    (fin / "summary.md").write_text("\n".join(L) + "\n")


CPU_TEST_PROTOCOL = (
    "C1 CPU parity = (a) the full Gate 1.16 CPU suite with CUDA hidden (CPU dispatch runs the FP64 references) and "
    "(b) TRITON_INTERPRET=1 on tests/test_gate1_16_kernels.py (select_threshold Triton kernel vs reference in the "
    "interpreter). This mirrors the frozen Gate 1.13 test protocol, whose interpreter scope is the selector tail "
    "and reduction bodies; the full fast-lse discovery kernel is CUDA-validated only. (c) the full suite under "
    "TRITON_INTERPRET=1 is recorded as informational: it runs the frozen Gate 1.13 discovery kernel outside its "
    "interpreter scope (see cpu_interpreter_diagnosis.json).")


def cpu_tests():
    import os
    import subprocess
    files = sorted(str(p.relative_to(REPO)) for p in (REPO / "tests").glob("test_gate1_16_*.py"))
    runs = dict(cpu_suite=(files, {}), interpreter_select_threshold=(["tests/test_gate1_16_kernels.py"],
                                                                     {"TRITON_INTERPRET": "1"}),
                full_suite_interpreter_informational=(files, {"TRITON_INTERPRET": "1"}))
    out = dict(protocol=CPU_TEST_PROTOCOL, runs={})
    for name, (tests, extra) in runs.items():
        env = dict(os.environ)
        env.pop("TRITON_INTERPRET", None)
        env.update(CUDA_VISIBLE_DEVICES="", **extra)
        cmd = [sys.executable, "-m", "pytest", "-q", *tests]
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env)
        out["runs"][name] = dict(command=" ".join(cmd[1:]), returncode=r.returncode,
                                 summary=(r.stdout.strip().splitlines() or [""])[-1],
                                 failed=[x for x in r.stdout.splitlines() if x.startswith("FAILED")],
                                 env="CUDA_VISIBLE_DEVICES=''" + "".join(f" {k}={v}" for k, v in extra.items()))
    out["returncode"] = max(out["runs"][k]["returncode"] for k in ("cpu_suite", "interpreter_select_threshold"))
    return out


def interp_diagnosis(args):
    """Localize the full-suite interpreter failure (run with TRITON_INTERPRET=1 and CUDA hidden): the dual refresh test
    geometry, frozen Gate 1.13 fast-lse discovery in the interpreter vs its CPU reference, and select_threshold vs
    threshold_reference on each log-mass."""
    import os
    import torch
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_16_kernels as k16
    from experiments import gate1_16_policy as p16
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("run with TRITON_INTERPRET=1")
    sys.path.insert(0, str(REPO / "tests"))
    import test_gate1_16_policy as T
    k13.FAST_NUMERICS.update(split=0, deg=3)
    q, k, length, must, tiles = T._llada()
    rows = {}
    for name in ("dual:geo:0.30:c128", "dual:naive:0.20:c64", "dual:l4:0.25:sq4"):
        arm = p16.parse_arm116(name)
        pol = p16.Policy116(arm, kv_heads=4)
        pol.reset_request()
        pol.new_canvas()
        pol.event(3, 1)
        lm_k = pol.principled_discovery(3, q, k, length, must.start, 128 ** -0.5).contiguous()
        f8 = k13.k10.FP8Keys(4, length + 2048, 128, "cpu")
        f8.extend(k, 64 * must.start)
        lm_r = k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, 128 ** -0.5, must.start, length).contiguous()
        fin = torch.isfinite(lm_r) & torch.isfinite(lm_k)
        kw = dict(mode=arm.mode, tiles=tiles, mandatory_tiles=must, bos=True, q=q, k=k, scale=128 ** -0.5,
                  units_per_kv=4)
        cap = k16.cap_of(arm.caplaw, must.start)
        ref_k, ref_r = (k16.threshold_reference(x, must, cap, arm.lam, **kw) for x in (lm_k, lm_r))
        rows[name] = dict(
            discovery_interpreter_vs_reference_max_abs=float((lm_k - lm_r)[fin].abs().max()),
            select_threshold_equals_reference_on_reference_logmass=bool(torch.equal(
                k16.select_threshold(lm_r, must, cap, arm.lam, **kw), ref_r)),
            select_threshold_equals_reference_on_interpreter_logmass=bool(torch.equal(
                k16.select_threshold(lm_k, must, cap, arm.lam, **kw), ref_k)),
            tiles_differing_between_logmasses=int((ref_k != ref_r).sum()), tiles=int(ref_r.numel()))
    doc = dict(gate="1.16", finding="full-suite TRITON_INTERPRET=1 failure of test_dual_refresh_matches_reference "
                                    "is the frozen Gate 1.13 fast-lse discovery kernel run in the interpreter "
                                    "(outside its documented interpreter scope); select_threshold equals its "
                                    "reference bit-for-bit on either log-mass", arms=rows,
               command="CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 python experiments/gate1_16_report.py "
                       "interp-diagnosis", utc=g.utc())
    g.FINAL.mkdir(parents=True, exist_ok=True)
    g.write_public(g.FINAL / "cpu_interpreter_diagnosis.json", doc, exist_ok=True)
    print(json.dumps(rows, indent=1))


def final(args):
    import subprocess
    fin = g.FINAL
    fin.mkdir(parents=True, exist_ok=True)
    frz = _j(g.S2A / "dual_freeze.json")
    extra = _j(g.S2B / "wave2b_plan.json") or {}
    frz = dict(frz, dg_stress_arm=extra.get("dg_stress_arm"))
    st2 = stage2(argparse.Namespace(out=fin))
    lat, e2e = stage3(argparse.Namespace(out=fin))
    if not (fin / "cpu_tests.json").exists() or args.retest:
        g.write_public(fin / "cpu_tests.json", cpu_tests(), exist_ok=True)
    for src, name in ((g.S0F / "stage0_decision.json", "stage0_decision.json"),
                      (g.S0F / "stage0_decision_amendment.json", "stage0_decision_amendment.json"),
                      (g.S2A / "dual_freeze.json", "dual_freeze.json"),
                      (g.S1 / "selector_bench.csv", "selector_bench.csv"),
                      (g.S0P / "sdar_determinism.json", "sdar_determinism.json")):
        if src.exists():
            shutil.copyfile(src, fin / name)
    par = {f.stem.replace("e2e_parity_", ""): _j(f) for f in sorted(g.S3.glob("**/e2e_parity_*.json"))}
    if par:
        g.write_public(fin / "e2e_parity.json", dict(models=par, passed=all(v.get("pass") for v in par.values())),
                       exist_ok=True)
    hyg = hygiene()
    g.write_public(fin / "hygiene.json", hyg, exist_ok=True)
    priv = g.scan_tree(g.STUDY)
    g.write_public(fin / "privacy_scan.json", priv, exist_ok=True)
    rel_doc = _j(fin / "gpu_release_verification.json")
    p3 = _j(g.S3 / "stage3_plan.json") or {}
    m95 = p3.get("matched95") or {}
    crit = dict(C1=criterion1(frz), C2=criterion2(st2, frz), C3=criterion3(st2, frz, lat),
                C4=criterion4(lat, e2e, frz, m95), C5=criterion5(priv, hyg, rel_doc))
    go = all(c["passed"] for c in crit.values())
    doc = dict(gate="1.16", decision="GO" if go else "NO-GO", criteria_text=CRITERIA, criteria=crit,
               winner=frz["winner"], universal=frz["universal"], c3_status=crit["C3"]["status"],
               computed_by="experiments/gate1_16_report.py final", source_sha256=g.sha(Path(__file__)), utc=g.utc())
    g.write_public(fin / "go_no_go.json", doc, exist_ok=True)
    write_summary(fin, doc, st2, lat, e2e, frz)
    draft = g.STUDY / "exploration_log_draft.md"
    if draft.exists():
        shutil.copyfile(draft, fin / "exploration_log.md")
    files = sorted(p.name for p in fin.iterdir() if p.is_file() and p.name not in ("receipt.json",
                                                                                 "final_complete.json"))
    g.write_public(fin / "receipt.json", dict(
        gate="1.16", decision=doc["decision"], files={f: g.sha(fin / f) for f in files},
        source_sha256=g.source_hashes(sorted(str(p.relative_to(REPO)) for p in (REPO / "experiments").glob(
            "gate1_16_*.py")) + sorted(str(p.relative_to(REPO)) for p in (REPO / "tests").glob("test_gate1_16_*.py"))),
        frozen_kernels=hyg.get("frozen_kernels"), lease_hours_at_report=None if rel_doc else g.lease_hours(),
        gpu_hours=(rel_doc or {}).get("gpu_hours"), utc=g.utc()), exist_ok=True)
    required = ("summary.md", "exploration_log.md", "go_no_go.json", "stage0_decision.json", "dual_freeze.json",
                "stage2_matrix.csv", "pareto_dual_vs_primal.csv", "paired_comparisons.json", "selector_bench.csv",
                "real_mask_latency_pareto.csv", "e2e_dual_vs_primal.csv", "sdar_determinism.json", "hygiene.json",
                "privacy_scan.json", "gpu_release_verification.json", "receipt.json")
    missing = [f for f in required if not (fin / f).exists()]
    if not missing and rel_doc and rel_doc.get("status") == "verified":
        g.write_public(fin / "final_complete.json", dict(status="complete", decision=doc["decision"],
                                                         files={f: g.sha(fin / f) for f in required},
                                                         utc=g.utc()), exist_ok=True)
    print("GO/NO-GO:", doc["decision"], {k: v["passed"] for k, v in crit.items()}, "missing:", missing)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("interp-diagnosis")
    s = sub.add_parser("freeze")
    s.add_argument("--force", action="store_true", help="overwrite (only before Wave 2B starts)")
    s = sub.add_parser("stage2")
    s.add_argument("--out", type=Path, default=g.S2B)
    s = sub.add_parser("stage3")
    s.add_argument("--out", type=Path, default=g.S3)
    s = sub.add_parser("plan2b")
    s.add_argument("--force", action="store_true")
    s.add_argument("--lambda-dg", type=float, default=None)
    s = sub.add_parser("plan3")
    s.add_argument("--force", action="store_true")
    sub.add_parser("purge")
    sub.add_parser("release")
    s = sub.add_parser("final")
    s.add_argument("--retest", action="store_true")
    args = ap.parse_args(argv)
    dict(freeze=freeze, stage2=stage2, stage3=stage3, plan2b=plan2b, plan3=plan3, purge=purge,
         release=release, final=final, **{"interp-diagnosis": interp_diagnosis})[args.cmd](args)


if __name__ == "__main__":
    main()
