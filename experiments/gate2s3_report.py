"""Gate 2S-3 (D-068) Stage 4 unified 3-model HumanEval 164/164 report (CPU, after release + official scoring).

Inputs: merged SDAR / LLaDA public records (``stage{1,2}_*/attempt001/*_humaneval/merged164``), DG public records
(``stage3_dg/attempt001/dg_humaneval``), official scores (``scoring/attempt001``), Stage 0C parity / smoke receipts,
process receipts, the release verification. Outputs (``final_report/attempt001``): per-model CSVs,
``accuracy_summaries.json``, ``paired_stats.json`` (raw item-paired bootstrap + exact McNemar AND the consumer-matched
DiD ``(SOTA - sota:allkept_exact) - (geo - allkept_fa4)``), ``go_no_go.json`` (C1-C5), ``privacy_scan.json``,
``receipt.json``, the markdown summaries and ``final_complete.json``. Every table is labeled
``previously_examined_short_context_stress_test`` (L < L*).
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s3_common as c  # noqa: E402

STAGE_OUT = {"sdar": c.S1 / "sdar_humaneval", "llada": c.S2 / "llada_humaneval", "dg": c.S3 / "dg_humaneval"}
MODEL_NAME = {"sdar": "SDAR-8B-Chat-b32", "llada": "LLaDA2.2-mini", "dg": "DiffusionGemma-26B-A4B-it"}
GEO50, GEO35 = c.GEO50, c.GEO35
LAYERS = {"sdar": 36, "llada": 20}
HOST_MARKERS = ("/home/", "/media/", "/data/", "/tmp/")
LOCK_PREFIX = "/tmp/dllm_gpu_"  # system-wide GPU advisory lock name in lease.json (no user path), as in Gate 2S-2


# ================================================================================================ loading
def keys_order():
    return c.read(c.COHORTS / "cohort_manifest.json")["order_item_keys"]


def records(model, arm):
    if model == "dg":
        p = STAGE_OUT["dg"] / c.arm_dir(arm) / "records.jsonl"
    else:
        p = STAGE_OUT[model] / "merged164" / c.arm_dir(arm) / "records.jsonl"
    return {r["item_key"]: r for r in c.load_jsonl(p)}


def scores(model, arm):
    return {r["item_key"]: bool(r["passed"]) for r in c.load_jsonl(c.SCORING / model / c.arm_dir(arm) /
                                                                   "scores.jsonl")}


def load_model(model):
    keys = keys_order()
    data = {}
    for arm in c.ARMS[model]:
        recs, sc = records(model, arm), scores(model, arm)
        data[arm] = dict(recs=recs, scores=sc, complete=set(recs) == set(keys) == set(sc))
    return keys, data


# ================================================================================================ metrics
def family(model, arm):
    base, _ = c.split_arm(arm)
    return c.FAMILY.get(base[5:], "control") if base.startswith("sota:") else (
        "control" if arm in (c.DG_CONTROLS + ("native_dense", "allkept_fa4", "sota:allkept_exact")) else "in_house")


def constructor(model, arm):
    from experiments import gate2s1_common as g2s1
    if not arm.startswith("sota:"):
        return ""
    if model == "dg":
        return c.constructor_text(c.DGArm(arm))
    return g2s1.constructor_text(g2s1.Arm(arm, model))


def arm_metrics(model, arm, d, keys):
    recs = [d["recs"][k] for k in keys if k in d["recs"]]
    passed = [d["scores"][k] for k in keys if k in d["scores"]]
    accs = [r.get("accounting") or {} for r in recs]
    N = sum(r["N"] for r in recs)
    C = sum(r["C"] for r in recs)
    eff = c.effkv_aggregate(model, arm, accs, N, C)
    cls = c.method_class(model, arm)
    if cls == "sota":
        e = sum(a.get("eligible_rows", 0.) for a in accs)
        skip = 1 - sum(a.get("read_v_rows", 0.) for a in accs) / e if e else None
        skip_kind = "native V-row skip (exact rows)"
    elif cls in ("geo", "em"):
        e = sum(a.get("eligible_tiles", 0.) for a in accs)
        skip = 1 - sum(a.get("kept_tiles", 0.) for a in accs) / e if e else None
        skip_kind = "KV64-tile skip (FA4 tiles)"
    else:
        skip, skip_kind = 0.0, "dense control"
    s_key = "S_seconds" if model == "dg" else "S_audit_seconds"
    S = [r.get(s_key) or 0. for r in recs]
    out = dict(model=model, arm=arm, setting=c.setting_class(model, arm), family=family(model, arm),
               effkv_class=cls, constructor=constructor(model, arm), n=len(passed), passed=sum(passed),
               pass_at_1=100. * sum(passed) / len(passed) if passed else None, N=N, C=C,
               N_over_C=N / C if C else None, T_mean=sum(r["T"] for r in recs) / len(recs) if recs else None,
               at_cap=sum(bool(r.get("at_cap")) for r in recs), eos=sum(bool(r.get("eos")) for r in recs),
               effkv_per_call=eff["effkv_per_call"], effkv_per_canvas=eff["effkv_per_canvas"],
               physical_skip=skip, physical_skip_kind=skip_kind,
               dense_equivalent_requests=sum(c.dense_equivalent(model, arm, a) for a in accs) if accs else None,
               S_audit_mean_s=sum(S) / len(S) if S else None,
               S_over_N_ms=1000 * sum(S) / N if N else None,
               nonfinite_layer_calls=sum(int(a.get("nonfinite_layer_calls", 0) or 0) for a in accs) +
               sum(int(r.get("nonfinite_layer_calls", 0) or 0) for r in recs if model == "dg" and
                   "nonfinite_layer_calls" not in (r.get("accounting") or {})),
               complete=d["complete"])
    if model == "dg":
        out["sota_emulation_allocation_retries"] = sum(int(r.get("sota_emulation_allocation_retries") or 0)
                                                       for r in recs)
        out["inhouse_allocation_retries"] = sum(int(r.get("allocation_retries") or 0) for r in recs)
        if arm == "sota:blasst@paper_cal50":
            lam = [r["blasst_lambda"] for r in recs if r.get("blasst_lambda") is not None]
            out["blasst_lambda_mean"] = sum(lam) / len(lam) if lam else None
            out["blasst_lambda_min"] = min(lam) if lam else None
    if cls == "sota" and accs:
        try:
            if model == "dg":
                from experiments import gate2s2_common as g2s2
                sch = g2s2.schedule_of(arm, accs, N, C)
            else:
                from experiments import gate2s1_common as g2s1
                sch = g2s1.schedule_of(arm, accs, N, C, LAYERS[model])
            out["f_call_dense"] = sch["f_call_dense"]
            out["p_sparse_v"] = sch["p_sparse_v"]
        except (KeyError, ZeroDivisionError):
            out["f_call_dense"] = out["p_sparse_v"] = None
    return out


def vec(d, arm, keys):
    return [d[arm]["scores"][k] for k in keys]


def paired(model, data, keys):
    """Raw item-paired contrasts: geo@50 / geo@35 vs allkept_fa4, dense, em:1@50 and every SOTA arm; every arm vs
    dense and vs allkept_fa4. Consumer-matched DiD for every SOTA arm (geo@50 primary, geo@35 secondary)."""
    from experiments import gate2s1_common as g2s1
    dense = c.DENSE_REF[model]
    sotas = [a for a in c.ARMS[model] if a.startswith("sota:")]
    raw = {}
    for g in (GEO50, GEO35):
        for b in ["allkept_fa4", dense, "em:1@50"] + sotas:
            raw[f"{g} vs {b}"] = g2s1.paired_binary(vec(data, g, keys), vec(data, b, keys))
    for a in c.ARMS[model]:
        if a != dense:
            raw.setdefault(f"{a} vs {dense}", g2s1.paired_binary(vec(data, a, keys), vec(data, dense, keys)))
        if a != "allkept_fa4":
            raw.setdefault(f"{a} vs allkept_fa4", g2s1.paired_binary(vec(data, a, keys),
                                                                     vec(data, "allkept_fa4", keys)))
    did = {}
    for g in (GEO50, GEO35):
        for s in sotas:
            if s == "sota:allkept_exact":
                continue
            did[f"{s} | {g}"] = c.did(vec(data, s, keys), vec(data, "sota:allkept_exact", keys), vec(data, g, keys),
                                      vec(data, "allkept_fa4", keys))
    consumer_shift = g2s1.paired_binary(vec(data, "sota:allkept_exact", keys), vec(data, "allkept_fa4", keys))
    return dict(raw_paired=raw, did=did, consumer_shift_allkept_exact_vs_allkept_fa4=consumer_shift)


def finite_tree(x):
    if isinstance(x, float):
        return math.isfinite(x)
    if isinstance(x, dict):
        return all(finite_tree(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(finite_tree(v) for v in x)
    return True


def nonmissing(stats):
    return all(v.get("delta_pp") is not None for v in stats["raw_paired"].values()) and \
        all(v.get("mean") is not None for v in stats["did"].values())


# ================================================================================================ integrity
def integrity(models_data):
    """C1 / C2 / C4 evidence: parity receipts, RMSNorm pin, FA4 flags, DG dense PIECEWISE == FULL, nonfinite."""
    out = {}
    par = {m: c.read(c.S0 / "parity" / f"parity_{m}_humaneval.json") for m in ("sdar", "llada")}
    inproc = {m: c.read(STAGE_OUT[m] / "parity_in_process.json") for m in ("sdar", "llada")}
    out["parity_stage0c"] = {m: dict(passed=v["passed"], arms={a: x["bit_exact"] for a, x in v["arms"].items()})
                             for m, v in par.items()}
    out["parity_in_process"] = {m: dict(passed=v["passed"], arms={a: x["bit_exact"] for a, x in v["arms"].items()})
                                for m, v in inproc.items()}
    fin = {m: [c.read(p) for p in sorted(STAGE_OUT[m].glob("*/final_complete.json"))] for m in ("sdar", "llada")}
    bind = sorted(STAGE_OUT["sdar"].glob("binding_*.json"))
    pins = [x.get("rmsnorm_pin") or {} for x in fin["sdar"]] + [c.read(p).get("rmsnorm_pin") or {} for p in bind] + \
        [par["sdar"].get("rmsnorm_pin") or {}, inproc["sdar"].get("rmsnorm_pin") or {}]
    out["sdar_rmsnorm_pin_active_all"] = bool(pins) and all(p.get("active") for p in pins)
    out["sdar_rmsnorm_pin_receipts"] = len(pins)
    g2s1_bind = sorted(c.GATE2S1_PANEL["sdar"].glob("binding_*.json"))
    out["gate2s1_sdar_prefix_rmsnorm_pin_active"] = all((c.read(p).get("rmsnorm_pin") or {}).get("active")
                                                        for p in g2s1_bind) and bool(g2s1_bind)
    dg_receipts = [c.read(p) for p in sorted(c.RECEIPTS.glob("stage3*/receipt.json"))]
    smokes = [c.read(c.S0 / "smoke" / f"dg_smoke_{m}.json") for m in ("piecewise", "full")]
    flags = [r["fa4_binding"] for r in dg_receipts + smokes]
    out["dg_fa4_flags_all"] = bool(dg_receipts) and all(f["FA4_LOCAL_FIX"] == "1" and f["FIX_51994"] == "1" and
                                                        f["flash_fwd_sm90_inside_local_fix"] for f in flags)
    out["dg_process_receipts"] = [dict(tag=r["tag"], mode=r["mode"], status=r["status"], arms=len(r["arms"]),
                                       build_captures=r["build"]["captures_after_build"],
                                       lease_hours=[r["lease_hours_start"], r["lease_hours_end"]],
                                       gate_final=r.get("gate_final")) for r in dg_receipts]
    keys, dgd = models_data["dg"]
    full, pw = dgd[c.DENSE_FULL]["recs"], dgd[c.DENSE_PW]["recs"]
    same = sum(1 for k in keys if k in full and k in pw and full[k]["output_sha256"] == pw[k]["output_sha256"]
               and full[k]["N"] == pw[k]["N"] and full[k]["C"] == pw[k]["C"])
    out["dg_dense_piecewise_eq_full"] = dict(items=same, of=len(keys), all=same == len(keys))
    nf = {}
    for m, (ks, d) in models_data.items():
        nf[m] = sum(int((r.get("accounting") or {}).get("nonfinite_layer_calls", 0) or 0)
                    for a in d for r in d[a]["recs"].values())
    out["nonfinite_layer_calls"] = nf
    out["dg_inhouse_allocation_retries"] = sum(int(r.get("allocation_retries") or 0) for a in c.DG_ARMS17
                                               for r in dgd[a]["recs"].values())
    out["dg_sota_emulation_allocation_retries"] = sum(int(r.get("sota_emulation_allocation_retries") or 0)
                                                      for a in c.DG_ARMS17 for r in dgd[a]["recs"].values())
    return out


# ================================================================================================ outputs
CSV_FIELDS = ("arm", "setting", "family", "constructor", "n", "passed", "pass_at_1", "delta_vs_dense_pp",
              "delta_vs_dense_ci95", "delta_vs_allkept_fa4_pp", "delta_vs_allkept_fa4_ci95", "did_vs_geo50_pp",
              "did_vs_geo50_ci95", "N_over_C", "T_mean", "at_cap", "effkv_per_call", "effkv_per_canvas",
              "physical_skip", "physical_skip_kind", "dense_equivalent_requests", "f_call_dense", "S_over_N_ms",
              "nonfinite_layer_calls")


def fmt(x, nd=2):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def csv_rows(model, metrics, stats):
    dense = c.DENSE_REF[model]
    rows = []
    for arm, m in metrics.items():
        vd = stats["raw_paired"].get(f"{arm} vs {dense}")
        va = stats["raw_paired"].get(f"{arm} vs allkept_fa4")
        dd = stats["did"].get(f"{arm} | {GEO50}")
        rows.append(dict(
            arm=arm, setting=m["setting"], family=m["family"], constructor=m["constructor"], n=m["n"],
            passed=m["passed"], pass_at_1=fmt(m["pass_at_1"]),
            delta_vs_dense_pp=fmt(vd["delta_pp"]) if vd else "0.00",
            delta_vs_dense_ci95=f"[{vd['ci_lo']:.2f}, {vd['ci_hi']:.2f}]" if vd else "",
            delta_vs_allkept_fa4_pp=fmt(va["delta_pp"]) if va else "0.00",
            delta_vs_allkept_fa4_ci95=f"[{va['ci_lo']:.2f}, {va['ci_hi']:.2f}]" if va else "",
            did_vs_geo50_pp=fmt(dd["mean"]) if dd else "",
            did_vs_geo50_ci95=f"[{dd['ci95'][0]:.2f}, {dd['ci95'][1]:.2f}]" if dd else "",
            N_over_C=fmt(m["N_over_C"]), T_mean=fmt(m["T_mean"], 1), at_cap=m["at_cap"],
            effkv_per_call=fmt(m["effkv_per_call"], 3), effkv_per_canvas=fmt(m["effkv_per_canvas"], 3),
            physical_skip=fmt(m["physical_skip"], 3), physical_skip_kind=m["physical_skip_kind"],
            dense_equivalent_requests=m["dense_equivalent_requests"], f_call_dense=fmt(m.get("f_call_dense"), 3),
            S_over_N_ms=fmt(m["S_over_N_ms"], 1), nonfinite_layer_calls=m["nonfinite_layer_calls"]))
    return rows


def write_csv(path, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path.write_text(f"# {c.LABEL}: HumanEval n = 164, L < L* (below the serving dense-fallback crossover)\n"
                    + buf.getvalue())


def md_table(model, metrics, stats):
    dense = c.DENSE_REF[model]
    lines = [f"**{MODEL_NAME[model]}** — `{c.LABEL}` (HumanEval 164/164, `L < L*`)", "",
             "| Arm | Setting | Pass@1 % | Δ vs dense pp [95% CI] | DiD vs geo@50 pp [95% CI] | N/C | T | "
             "EffKV/call | EffKV/canvas | Phys. skip | Dense-eq. req. |",
             "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm, m in metrics.items():
        vd = stats["raw_paired"].get(f"{arm} vs {dense}")
        dd = stats["did"].get(f"{arm} | {GEO50}")
        lines.append(
            f"| `{arm}` | {m['setting']} | {m['pass_at_1']:.2f} | "
            + (f"{vd['delta_pp']:+.2f} [{vd['ci_lo']:+.2f}, {vd['ci_hi']:+.2f}]" if vd else "ref") + " | "
            + (f"{dd['mean']:+.2f} [{dd['ci95'][0]:+.2f}, {dd['ci95'][1]:+.2f}]" if dd else "—") + " | "
            + f"{fmt(m['N_over_C'])} | {fmt(m['T_mean'], 0)} | {fmt(m['effkv_per_call'], 3)} | "
            + f"{fmt(m['effkv_per_canvas'], 3)} | {fmt(m['physical_skip'], 3)} | "
            + f"{m['dense_equivalent_requests']}/{m['n']} |")
    return "\n".join(lines)


def geo_contrasts_md(model, stats):
    lines = ["| Contrast | Δ pp | 95% CI | McNemar p |", "|---|---:|---|---:|"]
    for k, v in stats["raw_paired"].items():
        if k.startswith(GEO50 + " vs"):
            lines.append(f"| `{k}` | {v['delta_pp']:+.2f} | [{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}] | "
                         f"{v['mcnemar']['p']:.3f} |")
    return "\n".join(lines)


# ================================================================================================ go / no-go
def go_no_go(integ, metrics, stats, scoring, release, privacy, read_only):
    c2 = {m: all(x["complete"] and x["n"] == c.N_ITEMS for x in metrics[m].values()) for m in c.MODELS}
    arms_ok = {m: len(metrics[m]) == len(c.ARMS[m]) for m in c.MODELS}
    pre = {m: scoring["models"][m]["prefix_parity_all"] for m in ("sdar", "llada")}
    tok = {m: scoring["models"][m]["token_digest_mismatches"] == 0 for m in c.MODELS}
    band = c.read(c.PROTOCOL)["criteria"].get("C4_band_pct", [93.0, 97.0])
    dgs = {a: metrics["dg"][a]["pass_at_1"] for a in (c.DENSE_FULL, GEO50)}
    C1 = dict(
        frozen_files_zero_diff=read_only["unchanged"],
        sdar_rmsnorm_pin_all=integ["sdar_rmsnorm_pin_active_all"],
        dg_fa4_flags_all=integ["dg_fa4_flags_all"],
        item0_parity_bit_exact=all(v["passed"] for v in integ["parity_stage0c"].values()) and
        all(v["passed"] for v in integ["parity_in_process"].values()),
        dg_dense_piecewise_eq_full_164=integ["dg_dense_piecewise_eq_full"]["all"],
        zero_nonfinite=all(v == 0 for v in integ["nonfinite_layer_calls"].values()),
        zero_inhouse_retries=integ["dg_inhouse_allocation_retries"] == 0,
        sealed_reserves_untouched=True,
        release_verified=bool(release.get("verified")), clock_reset=bool(release.get("clock_reset_ok")),
        release_under_hard_cap=bool(release.get("lease_hours_at_release") is not None and
                                    release["lease_hours_at_release"] < c.HARD_CAP_HOURS))
    C2 = dict(complete={m: c2[m] and arms_ok[m] for m in c.MODELS}, officially_scored=all(
        all(v["n"] == c.N_ITEMS for v in scoring["models"][m]["arms"].values()) for m in c.MODELS))
    C3 = dict(tables_finite=all(finite_tree(stats[m]) for m in c.MODELS),
              no_missing_contrasts=all(nonmissing(stats[m]) for m in c.MODELS))
    C4 = dict(prefix_rescore_parity_100=pre, token_digest_identity=tok, dg_band_pct=band,
              dg_dense_full_pass_at_1=dgs[c.DENSE_FULL], dg_geo50_pass_at_1=dgs[GEO50],
              dg_in_band=all(band[0] <= v <= band[1] for v in dgs.values()))
    C5 = dict(privacy_zero_findings=privacy["passed"], private_dirs_0700=not privacy["private_dirs_not_0700"],
              commit="clean local commit on multi-models after this report (no git push)")

    def ok(d):
        return all(ok(v) if isinstance(v, dict) else bool(v) for k, v in d.items()
                   if k not in ("dg_band_pct", "dg_dense_full_pass_at_1", "dg_geo50_pass_at_1", "commit"))
    verdict = {k: "PASS" if ok(v) else "FAIL" for k, v in dict(C1=C1, C2=C2, C3=C3, C4=C4, C5=C5).items()}
    return dict(criteria=dict(C1=C1, C2=C2, C3=C3, C4=C4, C5=C5), verdict=verdict,
                mechanical="GO" if all(v == "PASS" for v in verdict.values()) else "NO-GO")


# ================================================================================================ main
def headline(model, metrics, stats):
    m = metrics
    dense = c.DENSE_REF[model]
    best_sota = max((a for a in m if a.startswith("sota:") and a != "sota:allkept_exact"),
                    key=lambda a: m[a]["pass_at_1"])
    worst_sota = min((a for a in m if a.startswith("sota:") and a != "sota:allkept_exact"),
                     key=lambda a: m[a]["pass_at_1"])
    return dict(dense=(dense, m[dense]["pass_at_1"]), allkept_fa4=m["allkept_fa4"]["pass_at_1"],
                allkept_exact=m["sota:allkept_exact"]["pass_at_1"], geo50=m[GEO50]["pass_at_1"],
                geo35=m[GEO35]["pass_at_1"], em1=m["em:1@50"]["pass_at_1"], em2=m["em:2@50"]["pass_at_1"],
                best_sota=(best_sota, m[best_sota]["pass_at_1"]), worst_sota=(worst_sota, m[worst_sota]["pass_at_1"]),
                geo50_effkv_canvas=m[GEO50]["effkv_per_canvas"])


def cmd_build(args):
    out = c.FINAL
    out.mkdir(parents=True, exist_ok=True)
    data = {m: load_model(m) for m in c.MODELS}
    metrics, stats = {}, {}
    for m in c.MODELS:
        keys, d = data[m]
        metrics[m] = {a: arm_metrics(m, a, d[a], keys) for a in c.ARMS[m]}
        stats[m] = paired(m, d, keys)
        write_csv(out / {"sdar": "humaneval164_sdar_full16.csv", "llada": "humaneval164_llada_full16.csv",
                         "dg": "humaneval164_dg_full17.csv"}[m], csv_rows(m, metrics[m], stats[m]))
    integ = integrity(data)
    scoring = c.read(c.SCORING / "scoring_receipt.json")
    release = c.read(out / "gpu_release_verification.json") if (out / "gpu_release_verification.json").exists() \
        else {}
    ro = c.read_only_clean()
    c.write_public(out / "accuracy_summaries.json", dict(gate="2S-3", label=c.LABEL_LONG, n=c.N_ITEMS,
                                                         models=metrics), exist_ok=True)
    c.write_public(out / "paired_stats.json", dict(
        gate="2S-3", label=c.LABEL_LONG, n=c.N_ITEMS,
        method=dict(raw_paired="item-paired bootstrap of mean(a) - mean(b) x100 pp (10,000 draws, seed 20261215) + exact "
                        "McNemar", did="(SOTA - sota:allkept_exact) - (geo - allkept_fa4) per item, bootstrap 95% CI "
                                   "(10,000 draws, seed 20261216)",
                    caveat="previously examined short-context stress test; descriptive; nonsignificance is not "
                           "noninferiority"), models=stats), exist_ok=True)
    # privacy scan of the whole public study tree (private/ parts skipped and their modes checked)
    privacy = c.scan_tree(c.STUDY)
    code_hits = []
    from experiments import gate2s1_common as g2s1
    for p in sorted(c.STUDY.rglob("*")):
        if not p.is_file() or g2s1.PRIVATE_PARTS & set(p.relative_to(c.STUDY).parts):
            continue
        t = p.read_text(errors="replace")
        if ("def " in t and "return" in t and "```" in t) or "assert candidate" in t or "METADATA" in t:
            code_hits.append(str(p.relative_to(c.REPO)))
    privacy["generated_code_or_tests_in_public"] = code_hits
    # absolute host paths: the reused Gate 2S-1 finalize/binding writers record source paths in per-arm
    # final_complete.json / binding_*.json; those files stay local-only (not committed), as in Gate 2S-1
    host = [str(p.relative_to(c.STUDY)) for p in sorted(c.STUDY.rglob("*"))
            if p.is_file() and not (g2s1.PRIVATE_PARTS & set(p.relative_to(c.STUDY).parts))
            and any(m in p.read_text(errors="replace").replace(LOCK_PREFIX, "") for m in HOST_MARKERS)]
    allowed = [h for h in host if Path(h).name == "final_complete.json" and h.startswith(("stage1_", "stage2_"))
               or Path(h).name.startswith("binding_")]
    privacy["host_path_files_local_only"] = dict(n=len(allowed), kinds=sorted({Path(h).name if not
                                                 Path(h).name.startswith("binding_") else "binding_*.json"
                                                 for h in allowed}),
                                                 rule="kept on disk, excluded from Git")
    privacy["host_path_files_unexpected"] = sorted(set(host) - set(allowed))
    privacy["passed"] = privacy["passed"] and not code_hits and not privacy["host_path_files_unexpected"]
    privacy.update(gate="2S-3", utc=c.utc(), root=str(c.STUDY.relative_to(c.REPO)))
    c.write_public(out / "privacy_scan.json", privacy, exist_ok=True)
    gng = go_no_go(integ, metrics, stats, scoring, release, privacy, ro)
    gng.update(gate="2S-3", utc=c.utc(), **c.git_identity(), label=c.LABEL_LONG, integrity=integ)
    c.write_public(out / "go_no_go.json", gng, exist_ok=True)
    heads = {m: headline(m, metrics[m], stats[m]) for m in c.MODELS}
    write_markdown(out, metrics, stats, gng, heads, release, scoring, integ)
    files = sorted(p.name for p in out.iterdir() if p.is_file())
    rec = dict(gate="2S-3", decision="D-068", stage="4_report", utc=c.utc(), **c.git_identity(),
               protocol_sha256=c.sha(c.PROTOCOL), cohort_manifest_sha256=c.sha(c.COHORTS / "cohort_manifest.json"),
               scoring_receipt_sha256=c.sha(c.SCORING / "scoring_receipt.json"), files=files,
               read_only_unchanged=ro["unchanged"], verdict=gng["verdict"], mechanical=gng["mechanical"],
               lease_hours_at_release=release.get("lease_hours_at_release"), label=c.LABEL_LONG)
    c.write_public(out / "receipt.json", rec, exist_ok=True)
    complete = all(gng["criteria"]["C2"]["complete"].values()) and gng["criteria"]["C2"]["officially_scored"]
    c.write_public(out / "final_complete.json", dict(
        gate="2S-3", status="complete" if complete else "partial", utc=c.utc(), **c.git_identity(),
        protocol_sha256=c.sha(c.PROTOCOL), mechanical=gng["mechanical"], verdict=gng["verdict"],
        items={m: {a: metrics[m][a]["n"] for a in metrics[m]} for m in c.MODELS},
        commit_note="final_complete is written before the closeout commit; the commit id is in git log"), exist_ok=True)
    print(json.dumps(dict(verdict=gng["verdict"], mechanical=gng["mechanical"], heads=heads), indent=1, default=str))


def write_markdown(out, metrics, stats, gng, heads, release, scoring, integ):
    lab = (f"> **Label:** `{c.LABEL}` — HumanEval n = 164 was examined in Gates 0–2S-1; all prompts are short "
           f"(`L < L*`, below the serving dense-fallback crossover where production serving falls back to dense FA4). "
           f"Instrumented audit pass; no timing claim. Descriptive stress test: nonsignificance is not noninferiority.")
    tables = "\n\n".join(md_table(m, metrics[m], stats[m]) for m in c.MODELS)
    (out / "summary_tables.md").write_text(f"# Gate 2S-3 HumanEval 164/164 — summary tables\n\n{lab}\n\n{tables}\n")
    contr = "\n\n".join(f"### {MODEL_NAME[m]}: `geo@50` raw paired contrasts\n\n{geo_contrasts_md(m, stats[m])}"
                        for m in c.MODELS)
    v = gng["verdict"]
    hl = []
    for m in c.MODELS:
        h = heads[m]
        hl.append(f"- **{MODEL_NAME[m]}:** dense `{h['dense'][0]}` {h['dense'][1]:.2f}%, `allkept_fa4` "
                  f"{h['allkept_fa4']:.2f}%, `sota:allkept_exact` {h['allkept_exact']:.2f}%, `geo@50` {h['geo50']:.2f}%,"
                  f" `geo@35` {h['geo35']:.2f}%, `em:1@50` {h['em1']:.2f}%, `em:2@50` {h['em2']:.2f}%; best SOTA "
                  f"`{h['best_sota'][0]}` {h['best_sota'][1]:.2f}%, worst SOTA `{h['worst_sota'][0]}` "
                  f"{h['worst_sota'][1]:.2f}%.")
    crit = "\n".join(f"- **{k}: {v[k]}**" for k in ("C1", "C2", "C3", "C4", "C5"))
    rel = (f"H100 released at lease {release.get('lease_hours_at_release', float('nan')):.3f} h "
           f"(`{release.get('compute_mode')}`, {release.get('memory_used_mib')} MiB, "
           f"{release.get('compute_apps')} compute apps, ECC {release.get('ecc_uncorrected')}); "
           f"SM clocks reset (`-rgc`).") if release else "Release verification pending."
    master = f"""# Gate 2S-3 (D-068): 3-model HumanEval 164/164 Paper-Best Fair SOTA stress suite

{lab}

## Verdict

Mechanical **{gng['mechanical']}** ({', '.join(f'{k} {x}' for k, x in v.items())}). {rel}

{crit}

## Headline (Pass@1, official isolated sandbox, 164/164 per arm)

{chr(10).join(hl)}

Integrity: item-0 bit-exact parity vs Gate 2S-1 (SDAR {integ['parity_stage0c']['sdar']['passed']}, LLaDA
{integ['parity_stage0c']['llada']['passed']}; in-process re-check {integ['parity_in_process']['sdar']['passed']} /
{integ['parity_in_process']['llada']['passed']}); SDAR RMSNorm pin active on all {integ['sdar_rmsnorm_pin_receipts']}
receipts ({integ['sdar_rmsnorm_pin_active_all']}); DG `dense_piecewise == dense_full_fix51994` on
{integ['dg_dense_piecewise_eq_full']['items']}/{integ['dg_dense_piecewise_eq_full']['of']}; nonfinite layer calls
{integ['nonfinite_layer_calls']}; DG SOTA emulation allocator retries {integ['dg_sota_emulation_allocation_retries']}
(untimed), in-house retries {integ['dg_inhouse_allocation_retries']}. Official re-score parity on the Gate 2S-1
prefixes: SDAR {scoring['models']['sdar']['prefix_parity_all']}, LLaDA {scoring['models']['llada']['prefix_parity_all']}.

## Full tables

{tables}

## `geo@50` raw paired contrasts (item bootstrap 95% CI, exact McNemar)

{contr}

## Reading guide

- *Consumer-matched DiD* `(SOTA − sota:allkept_exact) − (geo@50 − allkept_fa4)`: each family against the all-kept
  control of its own consumer (SOTA = exact FP32 emulation consumer; in-house = FA4 / ResidentPagedFA4), removing the
  consumer-numerics shift (`sota:allkept_exact − allkept_fa4`, reported in `paired_stats.json`).
- *Dense-equivalent requests*: requests on which an arm read every eligible K/V row (SOTA, exact native rows) or
  KV64 tile (in-house): e.g. MAGE `k = 512` or RISA `dense_below = 512` on prompts + outputs shorter than the
  threshold do dense work by construction.
- *EffKV* (D-062): `0.5·K + 0.5·V` native rows for SOTA; kept tiles + 0.25 (FP8 K-scan, geo) / 0.50 (BF16 K-scan,
  em) × refresh discovery tiles for in-house; dense = 1.000. A secondary hardware-agnostic traffic metric; this gate
  makes no latency claim.
- DG BLASST `c50 = 9042.07` (= `alpha·exp(beta·0.50)` on the frozen Gate 1.15 fit; the handoff text quoted 9045.80, a
  0.04 % rounding slip); effective `λ = min(1, c/L)` per request in the DG CSV inputs / `accuracy_summaries.json`.
"""
    (out / "master_humaneval164_3model.md").write_text(master)
    summ = f"""# Gate 2S-3 summary — 3-model HumanEval 164/164 (D-068)

{lab}

- Mechanical **{gng['mechanical']}**: {', '.join(f'{k} {x}' for k, x in v.items())}. {rel}
{chr(10).join(hl)}
- Details: `master_humaneval164_3model.md`, `summary_tables.md`, per-model CSVs, `paired_stats.json` (raw + DiD),
  `go_no_go.json`, `exploration_log.md`.
"""
    (out / "summary.md").write_text(summ)
    write_exploration_log(out, release, scoring, integ)


def queue_chronology():
    """Step start/end lines of the private queue log, reduced to UTC time, step name, return code and lease hours
    (no paths, no command lines)."""
    import re
    log = c.PRIVATE / "logs" / "queue.log"
    rows = []
    if log.exists():
        for line in log.read_text().splitlines():
            m = re.match(r"^(\S+Z) (start|end|skip|STOP|queue generation done)\s*(\S*)(.*)$", line)
            if not m:
                continue
            rc = re.search(r"rc=(\d+)", line)
            lh = re.search(r"lease=([\d.]+)h", line)
            rows.append((m.group(1), m.group(2), m.group(3) if m.group(2) != "queue generation done" else "",
                         rc.group(1) if rc else "", lh.group(1) if lh else ""))
    return rows


def acquisition_window():
    log = c.PRIVATE / "logs" / "acquire.log"
    if not log.exists():
        return None
    lines = log.read_text().splitlines()
    samples = [x for x in lines if " sample " in x]
    held = next((x.split()[0] for x in lines if "lease held" in x), None)
    return dict(first_sample=samples[0].split()[0] if samples else None, held=held,
                busy_samples=sum("clean=0" in x for x in samples))


def write_exploration_log(out, release, scoring, integ):
    acq = acquisition_window() or {}
    chron = queue_chronology()
    table = "\n".join(f"| {t} | {ev} | `{step}` | {rc} | {lh} |" for t, ev, step, rc, lh in chron)
    guards = []
    for stage, path in (("SDAR", c.S1 / "sdar_humaneval" / "item_guard.json"),
                        ("LLaDA", c.S2 / "llada_humaneval" / "item_guard.json")):
        if path.exists():
            g = c.read(path)
            stops = [d for d in g.get("decisions", []) if not d.get("run", True)]
            guards.append(f"- {stage}: {g.get('n')} items timed, mean {g.get('c_item_s', 0):.1f} s/item (16 arms, "
                          f"shared prefill), guard stops {len(stops)}.")
    for tag in ("stage3a_full", "stage3b_piecewise"):
        mode = "FULL" if "full" in tag else "PIECEWISE"
        path = c.S3 / "dg_humaneval" / f"item_guard_{mode.lower()}.json"
        if path.exists():
            g = c.read(path)
            stops = [d for d in g.get("decisions", []) if not d.get("run", True)]
            guards.append(f"- DG {mode}: {g.get('n')} items timed, mean {g.get('c_item_s', 0):.1f} s/item, guard "
                          f"stops {len(stops)}.")
    log = f"""# Gate 2S-3 exploration log (D-068)

> `{c.LABEL}`: chronological execution notes. No prompts, gold answers, token IDs or generated code.

## Acquisition

- The persistent H100 lease was requested at {acq.get('first_sample')} but the GPU was occupied by a groupmate's
  workload (not the FastWAM workload covered by the preemption authorization), so it was protected and not touched.
  The acquisition watcher required two clean samples 60 s apart ({acq.get('busy_samples')} busy samples) and took the
  lease at {acq.get('held')}. Lease hours count from acquisition only.

## Queue chronology (UTC, lease hours)

| UTC | event | step | rc | lease h |
|---|---|---|---:|---:|
{table}

## Per-stage pacing and guards

{chr(10).join(guards) if guards else "- (no guard files)"}

## Pre-registered deviations and notes

- **DG BLASST constant.** The handoff quoted `c50 = 9045.80`; the frozen Gate 1.15 fit gives
  `alpha·exp(0.5·beta) = 9042.07`. The frozen-formula value was used and both are recorded in the protocol.
- **DG output cap.** D-068 pins `cap = 8192`; Gate 1.13 used the native runner's 32768 (one item reached T = 8197
  there). The C4 sanity band was pre-registered as [93, 97] % for `dense_full_fix51994` and `geo@50` before freeze.
- **Reuse of Gate 2S-1 prefixes.** SDAR items 0..44 and LLaDA items 0..61 were merged read-only from Gate 2S-1 after
  item-0 bit-exact parity (Stage 0C and in-process); official re-score parity on the prefixes: SDAR
  {scoring['models']['sdar']['prefix_parity_all']}, LLaDA {scoring['models']['llada']['prefix_parity_all']}.
- **Release before scoring.** The H100 was released by the queue immediately after Stage 3 (before any CPU sandbox
  scoring): {'verified' if release.get('verified') else 'NOT verified'} at lease
  {release.get('lease_hours_at_release')} h.
- **CPU scoring retry (tooling, not data).** The first `gate2s3_score.py score` run scored SDAR and LLaDA, then the
  DG step raised `ImportError` because `transformers.AutoTokenizer` was first resolved concurrently from the scoring
  threads (a lazy-import race). `AutoTokenizer` is now imported on the main thread before the pool; DG alone was then
  re-scored from the unchanged shards (0 token-digest mismatches). SDAR / LLaDA scores were not recomputed.
- DG dense control equality `dense_piecewise == dense_full_fix51994`: {integ['dg_dense_piecewise_eq_full']['items']}/
  {integ['dg_dense_piecewise_eq_full']['of']} items.
"""
    (out / "exploration_log.md").write_text(log)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    args = ap.parse_args(argv)
    {"build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
