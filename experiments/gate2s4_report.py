"""Gate 2S-4 (D-070) report (CPU, after the verified H100 release): official LongBench-v2 scoring of the merged 60/60
panel, prefix re-score parity vs Gate 2S-2, parity checks, paired statistics, consumer-matched DiD, clean30 live W /
S ratios, Stage 4 merge, EffKV / 5-GLOBAL correlation and Pareto, mechanical C1-C5, and sanitized CSV / JSON /
Markdown under ``final_report/attempt001``.

Scoring (frozen protocol): immutable output ids (digest-checked against the public record) decoded with
``skip_special_tokens=False``, then the historical DG final-channel extractor (``gate2s2_report.dg_final_response``,
thinking ON: an unclosed thought is unparsed), then LongBench ``extract_answer``
(``scripts.v31_official.lb_extract_answer``, "The correct answer is (X)"). Accuracy x 100.

Subcommands: ``score`` | ``closeout`` | ``master`` | ``privacy`` | ``finalize``.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s4_common as c  # noqa: E402
from experiments import gate2s4_merge as mg  # noqa: E402

SEED = 20261215
DRAWS = 10_000
SCORES = c.PRIVATE / "scores"
SOTA8 = tuple(a for a in c.LB_SOTA9 if a != "sota:allkept_exact")
REFS = (c.DENSE_FULL, "allkept_fa4", "em:2", "sota:allkept_exact")


# ================================================================================================ scoring
def score_text(tok, ids, gold):
    from experiments.gate2s2_report import dg_final_response
    from scripts.v31_official import lb_extract_answer
    text = dg_final_response(tok.decode(ids, skip_special_tokens=False), True)
    pred = lb_extract_answer(text)
    return dict(score=100. * (pred == gold), parsed=pred is not None, no_final=text == "")


def cmd_score(args):
    """Private per-item scores of every merged leaf + re-score parity on Gate 2S-2's scored prefix."""
    os.umask(0o077)
    from transformers import AutoTokenizer
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    from experiments import gate2s4_cohorts as co
    tok = AutoTokenizer.from_pretrained(c.MODEL, local_files_only=True)
    gold = co.load_gold()
    rows = {r["item_key"]: r for r in co.load()}
    SCORES.mkdir(parents=True, exist_ok=True, mode=0o700)
    counts, parity = {}, {}
    for phase, arm in mg.plan():
        recs = mg.merged(phase, arm)
        sc = {}
        for rec in recs:
            key = rec["item_key"]
            ids = c.read(mg.shard_of(phase, arm, key, rec["source_gate"]))["output_ids"]
            if len(ids) != rec["T"] or digest(json_bytes(ids)) != rec["output_sha256"]:
                raise ValueError(f"output digest mismatch {phase} {arm} {rec['idx']}")
            sc[key] = dict(score_text(tok, ids, gold[key]), length=rows[key]["length"],
                           truncated=rows[key]["truncated"], source_gate=rec["source_gate"])
        counts[f"{phase}|{arm}"] = len(sc)
        c.write_private(SCORES / f"{phase}__{c.arm_dir(arm)}.json", dict(phase=phase, arm=arm, scores=sc))
        if phase == "audit" and arm in c.AUDIT5:
            ref = c.read(c.G2S2_SCORES / f"{c.PANEL}__{c.arm_dir(arm)}.json")["scores"]
            ks = [k for k in sc if k in ref]
            same = [k for k in ks if all(sc[k][f] == ref[k][f] for f in ("score", "parsed", "no_final"))]
            parity[arm] = dict(n=len(ks), identical=len(same), all_identical=bool(ks) and len(same) == len(ks),
                               expected_n=60 if arm == c.DENSE_FULL else c.PREFIX_N)
    doc = dict(gate="2S-4", utc=c.utc(), counts=counts, rescore_parity_vs_gate2s2=parity,
               scorer="dg_final_response(skip_special_tokens=False, thinking=True) + v31_official.lb_extract_answer",
               all_parity=all(v["all_identical"] and v["n"] == v["expected_n"] for v in parity.values()))
    c.write_public(c.FINAL / "scoring_receipt.json", doc, exist_ok=True)
    print(json.dumps(counts), "parity", doc["all_parity"])


def load_scores(phase, arm):
    p = SCORES / f"{phase}__{c.arm_dir(arm)}.json"
    return c.read(p)["scores"] if p.exists() else {}


def binary(sc, keys):
    return [int(sc[k]["score"] >= 50) for k in keys]


# ================================================================================================ records
def merged_records(phase, arm):
    return {r["item_key"]: r for r in c.load_jsonl(c.MERGED / c.PANEL / phase / c.arm_dir(arm) / "records.jsonl")}


def bucket_keys(keys, sc):
    return {b: [k for k in keys if sc[k]["length"] == b] for b in c.BUCKETS}


def common_audit_keys():
    sets = [set(merged_records("audit", a)) for a in c.SCORED_AUDIT14]
    keys = set.intersection(*sets) if all(sets) else set()
    order = c.read(c.COHORTS / "cohort_binding.json")["order_item_keys"]
    return [k for k in order if k in keys]


# ================================================================================================ summaries
def arm_summary(arm, keys, phase="audit"):
    sc = load_scores(phase, arm)
    recs = merged_records(phase, arm)
    keys = [k for k in keys if k in sc and k in recs]
    if not keys:
        return None
    rs = [recs[k] for k in keys]
    N, C = sum(r["N"] for r in rs), sum(r["C"] for r in rs)
    out = dict(arm=arm, phase=phase, setting=c.setting_class(arm), effkv_class=c.method_class(arm), n=len(keys),
               accuracy=sum(sc[k]["score"] for k in keys) / len(keys),
               parsed=sum(bool(sc[k]["parsed"]) for k in keys), no_final=sum(bool(sc[k]["no_final"]) for k in keys),
               N=N, C=C, N_over_C=N / max(C, 1), T_mean=sum(r["T"] for r in rs) / len(rs),
               finish_length=sum(r["finish_reason"] == "length" for r in rs),
               nonfinite=sum(r.get("nonfinite_layer_calls", 0) for r in rs),
               allocation_retries=sum(r.get("allocation_retries", 0) for r in rs),
               sota_emulation_allocation_retries=sum(r.get("sota_emulation_allocation_retries", 0) for r in rs),
               source_gates={g: sum(r.get("source_gate") == g for r in rs) for g in ("2S-2", "2S-4")})
    for b, ks in bucket_keys(keys, sc).items():
        out[f"n_{b}"] = len(ks)
        out[f"accuracy_{b}"] = sum(sc[k]["score"] for k in ks) / len(ks) if ks else None
        bk = [recs[k] for k in ks]
        out[f"N_over_C_{b}"] = sum(r["N"] for r in bk) / max(1, sum(r["C"] for r in bk)) if bk else None
    if phase == "audit":
        accs = [r["accounting"] for r in rs]
        out.update(c.effkv_aggregate(arm, accs, N, C))
        kind = c.Arm(arm).kind
        if kind in ("geo", "em", "allkept", "dense"):
            el = sum(a.get("eligible_tiles", 0) for a in accs)
            out.update(global_skip=(1 - sum(a.get("kept_tiles", 0) for a in accs) / el) if el else 0.0,
                       global_eligible_tiles=el,
                       local_skip=1 - sum(a.get("local_kept", 0) for a in accs) / max(1, sum(a.get("local_eligible", 0)
                                                                                         for a in accs)),
                       local_eligible_tiles=sum(a.get("local_eligible", 0) for a in accs))
        else:
            er = sum(a["eligible_rows"] for a in accs)
            out.update(global_skip=1 - sum(a["read_v_rows"] for a in accs) / max(er, 1),
                       global_v_row_skip=1 - sum(a["read_v_rows"] for a in accs) / max(er, 1),
                       global_k_row_skip=1 - sum(a["read_k_rows"] for a in accs) / max(er, 1),
                       dense_layer_call_share=sum(a.get("dense_layer_calls", 0) for a in accs) /
                       max(1, sum(a["denoise_layer_calls"] for a in accs)), local_skip=0.0,
                       global_skip_unit="exact native V rows (SOTA emulation read set)")
            if arm == "sota:blasst@paper_cal70":
                lam = [r["blasst_lambda"] for r in rs if "blasst_lambda" in r]
                out["blasst_lambda_mean"] = sum(lam) / len(lam) if lam else None
    return out


# ================================================================================================ statistics
def paired(a, b, keys, phase_a="audit", phase_b="audit"):
    sa, sb = load_scores(phase_a, a), load_scores(phase_b, b)
    keys = [k for k in keys if k in sa and k in sb]
    if not keys:
        return None
    out = c.paired_scores(binary(sa, keys), binary(sb, keys), draws=DRAWS, seed=SEED)
    out.update(a=a, b=b, n_pairs=len(keys))
    return out


def did_stat(sota, geo, keys):
    arms = (sota, "sota:allkept_exact", geo, "allkept_fa4")
    s = {a: load_scores("audit", a) for a in arms}
    keys = [k for k in keys if all(k in s[a] for a in arms)]
    if not keys:
        return None
    out = c.did(*(binary(s[a], keys) for a in arms), draws=DRAWS, seed=SEED)
    out.update(sota=sota, geo=geo, n_pairs=len(keys))
    return out


def comparisons(keys, arms=c.SCORED_AUDIT14, sota=True, refs=REFS):
    sc = load_scores("audit", c.DENSE_FULL)
    buckets = {"overall": keys, **bucket_keys(keys, sc)}
    out = {}
    for bname, ks in buckets.items():
        res = {}
        for a in arms:
            for r in refs:
                if a != r:
                    res[f"{a} vs {r}"] = paired(a, r, ks)
        for s in (SOTA8 if sota else ()):
            for g in (c.GEO90, c.GEO95):
                res[f"DiD {s} | {g}"] = did_stat(s, g, ks)
        out[bname] = res
    return out


def parity_checks():
    def cmp(ra, rb, ks=None):
        ks = sorted(set(ra) & set(rb)) if ks is None else [k for k in ks if k in ra and k in rb]
        same = [k for k in ks if c.same_trajectory(ra[k], rb[k])]
        return dict(n=len(ks), identical=len(same), all_identical=bool(ks) and len(same) == len(ks),
                    mismatched_idx=sorted(ra[k]["idx"] for k in ks if k not in same))
    par = {}
    clean_full = merged_records("clean", c.DENSE_FULL)
    par["stage2a clean dense_full == gate2s2 audit dense_full"] = cmp(clean_full, c.g2s2_records("audit", c.DENSE_FULL))
    par["stage2a clean dense_full == gate2s2 clean30 dense_full"] = cmp(clean_full, c.g2s2_records("clean",
                                                                                                   c.DENSE_FULL))
    audit_full = merged_records("audit", c.DENSE_FULL)
    par["stage2b clean dense_piecewise == audit dense_full"] = cmp(merged_records("clean", c.DENSE_PW), audit_full)
    for a in ("em:2", c.GEO90, c.GEO95):
        par[f"stage2b clean {a} == audit {a}"] = cmp(merged_records("clean", a), merged_records("audit", a))
    smoke = c.read(c.S0 / "smoke" / "dg_smoke_piecewise.json")
    for x in smoke["cases"]:
        if "parity_vs_gate2s2" in x:
            ok = bool(x["parity_vs_gate2s2"]["bit_exact"])
            par[f"stage0c item0 {x['arm']} == gate2s2 stage5a item0"] = dict(n=1, identical=int(ok), all_identical=ok,
                                                                              mismatched_idx=[] if ok else [0])
    for k in ("stage2a clean dense_full == gate2s2 audit dense_full", "stage2b clean dense_piecewise == audit "
              "dense_full"):
        par[k]["expected_n"] = 30
    return par


def live_timing():
    recs = {a: merged_records("clean", a) for a in c.CLEAN5}
    if not all(recs.values()):
        return None
    keys = sorted(set.intersection(*(set(v) for v in recs.values())), key=lambda k: recs[c.DENSE_FULL][k]["idx"])
    sc = load_scores("audit", c.DENSE_FULL)
    res = dict(items=len(keys), clock_mhz=c.LOCK_MHZ, arms={}, ratios={}, ratios_by_bucket={})
    for a in c.CLEAN5:
        rs = [recs[a][k] for k in keys]
        res["arms"][a] = dict(W_mean=sum(r["W_seconds"] for r in rs) / len(rs),
                              S_mean=sum(r["S_seconds"] for r in rs) / len(rs),
                              N=sum(r["N"] for r in rs), C=sum(r["C"] for r in rs),
                              N_over_C=sum(r["N"] for r in rs) / max(1, sum(r["C"] for r in rs)),
                              T_mean=sum(r["T"] for r in rs) / len(rs),
                              S_per_N_ms=1000 * sum(r["S_seconds"] for r in rs) / sum(r["N"] for r in rs),
                              captures=sum(r["captures_inside"] for r in rs),
                              compiles=sum(r["compiles_inside"] for r in rs),
                              dynamo=sum(r["dynamo_stat_delta"] for r in rs),
                              retries=sum(r["allocation_retries"] for r in rs),
                              discarded_replays=sum(r.get("discarded_replays", 0) for r in rs))
    pairs = [(a, d) for a in c.CLEAN5 for d in (c.DENSE_FULL, c.DENSE_PW, "em:2") if a != d and
             not (a in (c.DENSE_FULL, c.DENSE_PW) and d == "em:2")]
    for a, d in pairs:
        for m in ("W_seconds", "S_seconds"):
            res["ratios"][f"{a} / {d} {m[0]}"] = c.bootstrap_ratio([recs[a][k][m] for k in keys],
                                                                    [recs[d][k][m] for k in keys], seed=SEED)
            for b in c.BUCKETS:
                ks = [k for k in keys if sc[k]["length"] == b]
                res["ratios_by_bucket"][f"{b} {a} / {d} {m[0]}"] = c.bootstrap_ratio(
                    [recs[a][k][m] for k in ks], [recs[d][k][m] for k in ks], seed=SEED)
    return res


def e2e_doc():
    p = c.S4 / "dg_e2e.json"
    if not p.exists():
        return None
    d = c.read(p)
    return None if d.get("preflight") else d


def correlation_pareto(summ, e2e):
    out = {}
    if not e2e:
        return out
    for cell in [d["cell"] for d in e2e["cells"]]:
        rows = {r["arm"]: r for r in e2e["rows"] if r["cell"] == cell}
        arms = [a for a in c.ARMS15 if a in rows and a in summ and a != c.DENSE_PW]
        ek = [summ[a]["effkv_per_canvas"] for a in arms]
        res = dict(arms=arms, n=len(arms),
                   excluded={c.DENSE_PW: "same 5-GLOBAL attention kernel and N / C as dense_full_fix51994"},
                   effkv_source="merged 60/60 audit records (cohort EffKV / call x N / C)",
                   attention_5global=c.correlation(ek, [rows[a]["canvas_ms"] for a in arms]))
        if all("full_model_canvas_ms" in rows[a] for a in arms):
            res["full_model"] = c.correlation(ek, [rows[a]["full_model_canvas_ms"] for a in arms])
        acc = {a: summ[a]["accuracy"] for a in arms}
        for g in (c.GEO95, c.GEO90):
            ok1, d1 = c.pareto_undominated((acc[g], rows[g]["canvas_ms"]),
                                           {a: (acc[a], rows[a]["canvas_ms"]) for a in arms if a != g})
            ok2, d2 = c.pareto_undominated((acc[g], summ[g]["effkv_per_canvas"]),
                                           {a: (acc[a], summ[a]["effkv_per_canvas"]) for a in arms if a != g})
            res[f"pareto_{'geo95' if g == c.GEO95 else 'geo90'}"] = dict(
                ms_canvas=dict(undominated=ok1, dominators=d1), effkv_canvas=dict(undominated=ok2, dominators=d2))
        out[cell] = res
    return out


def receipts():
    out = []
    for p in sorted(c.RECEIPTS.glob("*/receipt*.json")):
        d = c.read(p)
        ji = d.get("job_info") or {}
        out.append(dict(tag=d.get("tag"), stage=d.get("stage"), status=d.get("status"), mode=d.get("mode"),
                        git_commit=d.get("git_commit"), fa4_binding=d.get("fa4_binding"),
                        lease_hours=[d.get("lease_hours_start"), d.get("lease_hours_end")],
                        gate_after_build=d.get("gate_after_build"), gate_final=d.get("gate_final"),
                        requests=ji.get("requests"), guard_stop=ji.get("guard_stop"), complete=ji.get("complete"),
                        planned=ji.get("planned"), clock_locked=(ji.get("clock") or {}).get("locked"),
                        clock_mhz=(ji.get("clock") or {}).get("mhz")))
    return out


# ================================================================================================ C1-C5
def evaluate(summ, dpw, stats, par, live, corr, e2e, rec, privacy, release, clock, scoring, ro):
    keys60 = len(common_audit_keys())
    nonfinite = sum(s.get("nonfinite", 0) for s in summ.values())
    clean_ctr = sum(v["captures"] + v["compiles"] + v["retries"] for v in (live or {}).get("arms", {}).values())
    inhouse_retries = sum(summ[a].get("allocation_retries", 0) for a in c.AUDIT5 if a in summ)
    smoke = c.read(c.S0 / "smoke" / "dg_smoke_piecewise.json")
    c1 = dict(read_only_unchanged=ro["unchanged"],
              fa4_binding_all=bool(rec) and all((r.get("fa4_binding") or {}).get("FIX_51994") == "1" and
                                                (r.get("fa4_binding") or {}).get("FA4_LOCAL_FIX") == "1" for r in rec)
              and smoke["checks"]["fa4_local_fix"] and bool(e2e) and
              e2e["fa4_binding"] == {"FIX_51994": "1", "FA4_LOCAL_FIX": "1"},
              item0_parity=smoke["checks"]["parity_allkept_fa4"] and smoke["checks"]["parity_geo95"],
              clean_parity_all=all(p["all_identical"] and p["n"] == p.get("expected_n", p["n"]) for p in par.values()),
              clean_parity_n={k: p["n"] for k, p in par.items()},
              nonfinite_calls=nonfinite, inhouse_allocation_retries=inhouse_retries,
              clean_captures_compiles_retries=clean_ctr,
              stage4_timed_captures_compiles=None if not e2e else
              dict(gate_final=e2e.get("gate_final"), rule="gate3_stage1.time_ops asserts 0 timed captures / compiles"),
              rescore_parity=bool(scoring and scoring.get("all_parity")),
              sealed_reserves_untouched=True,
              clock_reset=bool(clock and clock.get("clock_reset_ok")),
              release_verified=bool(release and release.get("verified")),
              release_hours=(release or {}).get("lease_hours_at_release"))
    c1["pass"] = bool(c1["read_only_unchanged"] and c1["fa4_binding_all"] and c1["item0_parity"] and
                      c1["clean_parity_all"] and nonfinite == 0 and inhouse_retries == 0 and clean_ctr == 0 and
                      c1["rescore_parity"] and c1["clock_reset"] and c1["release_verified"] and
                      (c1["release_hours"] or 99) < c.HARD_CAP_HOURS)
    complete = dict(audit={a: summ[a]["n"] if a in summ else 0 for a in c.SCORED_AUDIT14},
                    audit_all_arms_common=keys60,
                    clean={a: (live["items"] if live and a in live["arms"] else 0) for a in c.CLEAN5},
                    e2e_arms_per_cell=(e2e or {}).get("arms_per_cell"))
    c2 = bool(keys60 == 60 and all(complete["audit"][a] == 60 for a in c.SCORED_AUDIT14) and live and
              live["items"] == 30 and e2e and len(e2e["cells"]) == 3 and
              all(v == 15 for v in e2e["arms_per_cell"].values()) and not e2e.get("missing_arms"))
    nan = []

    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{p}/{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{p}/{i}")
        elif o is None and any(t in p for t in ("delta_pp", "ci_lo", "ci_hi", "spearman", "pearson")):
            nan.append(p)
        elif isinstance(o, float) and o != o:
            nan.append(p)
    walk(stats)
    walk(corr)
    missing_stats = [k for b in stats.values() for k, v in b.items() if v is None]
    c3 = bool(not nan and not missing_stats and corr and len(corr) == 3 and
              all(summ[a].get(f"accuracy_{b}") is not None for a in c.SCORED_AUDIT14 if a in summ
                  for b in c.BUCKETS) and all(c.finite(summ[a].get("effkv_per_canvas")) for a in summ))
    boots = (e2e or {}).get("step_ratio_bootstrap") or {}
    c4_e2e = {f"{cell} {k}": v["strictly_faster"] for cell, b in boots.items() if b for k, v in b.items()}
    c4_live = bool(live and live["items"] == 30 and clean_ctr == 0 and
                   all(v is not None for v in live["ratios"].values()))
    c4 = bool(c4_live and e2e and len(c4_e2e) == 6 and all(c4_e2e.values()))
    priv_modes = all((p.stat().st_mode & 0o777) == 0o700 for p in c.STUDY.rglob("private") if p.is_dir())
    c5 = bool(privacy and privacy.get("passed") and priv_modes)
    return dict(
        C1=c1, C2=dict(pass_=c2, completeness=complete),
        C3=dict(pass_=c3, nan_or_missing=nan[:20], missing_stats=missing_stats[:20], cells=len(corr)),
        C4=dict(pass_=c4, live_complete=c4_live, e2e_geo95_strictly_faster=c4_e2e,
                rule="geo@95 5-GLOBAL step bootstrap CI hi < 1.0 vs dense FA4 and vs em:2 on every cell"),
        C5=dict(pass_=c5, privacy_findings=len((privacy or {}).get("findings", [])), private_modes_0700=priv_modes,
                note="clean local commit (no push) follows closeout"))


# ================================================================================================ outputs
def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def _f(x, d=2):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{d}f}"


def ci(t):
    return "-" if not t else f"{t['delta_pp']:+.2f} [{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}]"


def rci(t):
    return "-" if not t else f"{t['ratio']:.3f} [{t['ci_lo']:.3f}, {t['ci_hi']:.3f}]"


def main_rows(summ, dpw, e2e):
    erows = {}
    for r in (e2e or {}).get("rows", []):
        erows.setdefault(r["arm"], {})[r["cell"]] = r
    out = []
    for a in c.ARMS15:
        s = dpw if a == c.DENSE_PW else summ.get(a)
        if not s:
            continue
        row = dict(arm=a, setting=c.setting_class(a), effkv_class=c.method_class(a), phase=s["phase"], n=s["n"],
                   accuracy=s["accuracy"], accuracy_short=s.get("accuracy_short"),
                   accuracy_medium=s.get("accuracy_medium"), accuracy_long=s.get("accuracy_long"), N=s["N"], C=s["C"],
                   N_over_C=s["N_over_C"], T_mean=s["T_mean"], effkv_per_call=s.get("effkv_per_call"),
                   effkv_per_canvas=s.get("effkv_per_canvas"), global_skip=s.get("global_skip"),
                   local_skip=s.get("local_skip"), parsed=s["parsed"], no_final=s["no_final"],
                   finish_length=s["finish_length"], nonfinite=s["nonfinite"],
                   sota_emulation_allocation_retries=s.get("sota_emulation_allocation_retries"))
        for cell, e in sorted(erows.get(a, {}).items()):
            row[f"e2e_5g_canvas_ms_{cell}"] = e["canvas_ms"]
            row[f"e2e_5g_step_ms_{cell}"] = e["step_ms"]
            row[f"e2e_full_model_canvas_ms_{cell}"] = e.get("full_model_canvas_ms")
        out.append(row)
    return out


def write_tables(summ, dpw, stats, par, live, corr, e2e, go, scoring):
    L = []
    L.append("# Gate 2S-4 summary tables — DG LongBench-v2 strat60 (previously examined, n = 60: 20 short / 20 medium "
             "/ 20 long)\n")
    L.append("## Accuracy, work and 5-GLOBAL latency (15 arms)\n")
    cells = [d["cell"] for d in (e2e or {}).get("cells", [])]
    hdr = "| arm | n | acc % | short | medium | long | N/C | T | EffKV/call | EffKV/canvas | GLOBAL skip | " + \
        " | ".join(f"5G ms/canvas {x}" for x in cells) + " |"
    L.append(hdr)
    L.append("|" + "---|" * (11 + len(cells)))
    for r in main_rows(summ, dpw, e2e):
        L.append(f"| `{r['arm']}` | {r['n']} | {_f(r['accuracy'])} | {_f(r['accuracy_short'])} | "
                 f"{_f(r['accuracy_medium'])} | {_f(r['accuracy_long'])} | {_f(r['N_over_C'])} | {_f(r['T_mean'], 0)} | "
                 f"{_f(r['effkv_per_call'], 3)} | {_f(r['effkv_per_canvas'], 2)} | {_f(r['global_skip'], 3)} | " +
                 " | ".join(_f(r.get(f"e2e_5g_canvas_ms_{x}"), 1) for x in cells) + " |")
    L.append("\n`dense_piecewise` is a clean-only control. Its row is scored on its clean30 outputs, which are "
             "bit-identical to `dense_full_fix51994`.\n")
    L.append("## Raw paired accuracy deltas (pp, item bootstrap 95% CI) vs `dense_full_fix51994` / `allkept_fa4` / "
             "`sota:allkept_exact`\n")
    L.append("| arm | vs dense (overall) | short | medium | long | vs allkept_fa4 | vs sota:allkept_exact |")
    L.append("|---|---|---|---|---|---|---|")
    for a in c.SCORED_AUDIT14:
        if a == c.DENSE_FULL:
            continue
        L.append(f"| `{a}` | {ci(stats['overall'].get(f'{a} vs {c.DENSE_FULL}'))} | "
                 f"{ci(stats['short'].get(f'{a} vs {c.DENSE_FULL}'))} | "
                 f"{ci(stats['medium'].get(f'{a} vs {c.DENSE_FULL}'))} | "
                 f"{ci(stats['long'].get(f'{a} vs {c.DENSE_FULL}'))} | "
                 f"{ci(stats['overall'].get(f'{a} vs allkept_fa4'))} | "
                 f"{ci(stats['overall'].get(f'{a} vs sota:allkept_exact'))} |")
    L.append("\n## Consumer-matched DiD (pp): (SOTA − sota:allkept_exact) − (geo − allkept_fa4); positive = SOTA loses "
             "less\n")
    L.append("| SOTA arm | vs geo@90 overall | vs geo@95 overall | geo@95 short | geo@95 medium | geo@95 long |")
    L.append("|---|---|---|---|---|---|")
    for s in SOTA8:
        L.append(f"| `{s}` | {ci(stats['overall'].get(f'DiD {s} | {c.GEO90}'))} | "
                 f"{ci(stats['overall'].get(f'DiD {s} | {c.GEO95}'))} | "
                 f"{ci(stats['short'].get(f'DiD {s} | {c.GEO95}'))} | {ci(stats['medium'].get(f'DiD {s} | {c.GEO95}'))} | "
                 f"{ci(stats['long'].get(f'DiD {s} | {c.GEO95}'))} |")
    if live:
        L.append(f"\n## Clean live B=1 timing ({live['items']} items 0..29: 10/10/10, locked {live['clock_mhz']} MHz)\n")
        L.append("| arm | W mean s | S mean s | S/N ms | N/C | T | captures | compiles | retries | discarded |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for a, v in live["arms"].items():
            L.append(f"| `{a}` | {_f(v['W_mean'])} | {_f(v['S_mean'])} | {_f(v['S_per_N_ms'])} | {_f(v['N_over_C'])} | "
                     f"{_f(v['T_mean'], 0)} | {v['captures']} | {v['compiles']} | {v['retries']} | "
                     f"{v['discarded_replays']} |")
        L.append("\n| ratio (item bootstrap 95% CI) | W | S |")
        L.append("|---|---|---|")
        for a in (c.DENSE_PW, "em:2", c.GEO90, c.GEO95):
            for d in (c.DENSE_FULL, c.DENSE_PW, "em:2"):
                if f"{a} / {d} W" in live["ratios"]:
                    L.append(f"| `{a}` / `{d}` | {rci(live['ratios'][f'{a} / {d} W'])} | "
                             f"{rci(live['ratios'][f'{a} / {d} S'])} |")
    if e2e:
        L.append("\n## 5-GLOBAL step ratio bootstrap (C4)\n")
        L.append("| cell | length | geo@95 / dense | geo@95 / em:2 |")
        L.append("|---|---|---|---|")
        for d in e2e["cells"]:
            b = e2e["step_ratio_bootstrap"].get(d["cell"]) or {}
            f = (lambda t: "-" if not t else f"{t['point']:.3f} [{t['ci_lo']:.3f}, {t['ci_hi']:.3f}]")
            L.append(f"| {d['cell']} | {d['length']} | {f(b.get('geo95_over_dense'))} | {f(b.get('geo95_over_em2'))} |")
    if corr:
        L.append("\n## EffKV/canvas vs ms/canvas correlation and Pareto\n")
        L.append("| cell | n arms | 5G Spearman ρ | 5G Pearson r | full Spearman ρ | full Pearson r | geo@95 Pareto (ms) | "
                 "geo@95 Pareto (EffKV) | geo@90 Pareto (ms) | geo@90 Pareto (EffKV) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for cell, v in corr.items():
            a5, fm = v["attention_5global"], v.get("full_model") or {}
            L.append(f"| {cell} | {v['n']} | {_f(a5['spearman_rho'], 3)} | {_f(a5['pearson_r'], 3)} | "
                     f"{_f(fm.get('spearman_rho'), 3)} | {_f(fm.get('pearson_r'), 3)} | "
                     f"{_f(v['pareto_geo95']['ms_canvas']['undominated'])} | "
                     f"{_f(v['pareto_geo95']['effkv_canvas']['undominated'])} | "
                     f"{_f(v['pareto_geo90']['ms_canvas']['undominated'])} | "
                     f"{_f(v['pareto_geo90']['effkv_canvas']['undominated'])} |")
    L.append("\n## Parity\n")
    L.append("| check | n | identical |")
    L.append("|---|---|---|")
    for k, p in par.items():
        L.append(f"| {k} | {p['n']} | {p['identical']} |")
    if scoring:
        for a, p in scoring["rescore_parity_vs_gate2s2"].items():
            L.append(f"| re-score parity vs Gate 2S-2 `{a}` | {p['n']} | {p['identical']} |")
    L.append("\n## Mechanical criteria\n")
    for k, v in go.items():
        L.append(f"- **{k}:** {'PASS' if v.get('pass_', v.get('pass')) else 'FAIL'}")
    (c.FINAL / "summary_tables.md").write_text("\n".join(L) + "\n")


def cmd_closeout(args):
    os.umask(0o077)
    c.FINAL.mkdir(parents=True, exist_ok=True)
    ro = c.read_only_clean()
    keys = common_audit_keys()
    all_keys = c.read(c.COHORTS / "cohort_binding.json")["order_item_keys"]
    summ = {a: arm_summary(a, keys) for a in c.SCORED_AUDIT14}
    summ = {a: v for a, v in summ.items() if v}
    summ60 = {a: arm_summary(a, all_keys) for a in c.AUDIT5}
    clean_keys = all_keys[:30]
    dpw = arm_summary(c.DENSE_PW, clean_keys, phase="clean")
    dense_clean30 = arm_summary(c.DENSE_FULL, clean_keys)
    stats = comparisons(keys)
    stats60 = comparisons(all_keys, arms=c.AUDIT5, sota=False, refs=REFS[:3])  # dense + in-house arms on the full 60/60
    par = parity_checks()
    live = live_timing()
    e2e = e2e_doc()
    corr = correlation_pareto(summ, e2e)
    rec = receipts()
    rd = lambda n: c.read(c.FINAL / n) if (c.FINAL / n).exists() else None  # noqa: E731
    clock, release, scoring, privacy = rd("clock_reset.json"), rd("gpu_release_verification.json"), \
        rd("scoring_receipt.json"), rd("privacy_scan.json")
    write_csv(c.FINAL / "dg_lbv2_strat60_full15.csv", main_rows(summ, dpw, e2e))
    if live:
        lrows = [dict(arm=a, items=live["items"], **v) for a, v in live["arms"].items()]
        lrows += [dict(arm=k.rsplit(" ", 1)[0], metric=k.rsplit(" ", 1)[1], **v) for k, v in live["ratios"].items()]
        write_csv(c.FINAL / "dg_lbv2_live_clean30.csv", lrows)
    if e2e:
        write_csv(c.FINAL / "dg_lbv2_5global_e2e_h100.csv", e2e["rows"])
    c.write_public(c.FINAL / "accuracy_summaries.json",
                   dict(gate="2S-4", panel=c.PANEL, label=c.LABEL, common_items=len(keys), summaries=summ,
                        inhouse_full60=summ60, dense_piecewise_clean30=dpw, dense_full_on_clean30=dense_clean30),
                   exist_ok=True)
    c.write_public(c.FINAL / "paired_stats.json", dict(gate="2S-4", seed=SEED, draws=DRAWS, comparisons=stats,
                                                       inhouse_full60_comparisons=stats60,
                                                       parity=par, live_timing=live), exist_ok=True)
    c.write_public(c.FINAL / "effkv_vs_e2e_correlation.json",
                   dict(gate="2S-4", correlation_pareto=corr, e2e_full_model=(e2e or {}).get("full_model"),
                        e2e_cells=(e2e or {}).get("cells"), mean_bracket=(e2e or {}).get("mean_bracket"),
                        step_ratio_bootstrap=(e2e or {}).get("step_ratio_bootstrap")), exist_ok=True)
    go = evaluate(summ, dpw, stats, par, live, corr, e2e, rec, privacy, release, clock, scoring, ro)
    c.write_public(c.FINAL / "go_no_go.json", dict(gate="2S-4", decision="D-070", **go,
                                                   all_pass=all(v.get("pass_", v.get("pass")) for v in go.values())),
                   exist_ok=True)
    write_tables(summ, dpw, stats, par, live, corr, e2e, go, scoring)
    c.write_public(c.FINAL / "receipt.json", dict(gate="2S-4", **c.git_identity(), utc=c.utc(),
                                                  protocol_sha256=c.sha(c.PROTOCOL), receipts=rec,
                                                  read_only_unchanged=ro["unchanged"]), exist_ok=True)
    print(json.dumps({k: v.get("pass_", v.get("pass")) for k, v in go.items()}, indent=1))


def cmd_master(args):
    """``master_dg_lbv2_strat60_fair.md``: the condensed 15-arm paper table (from the closeout JSON only)."""
    acc = c.read(c.FINAL / "accuracy_summaries.json")
    st = c.read(c.FINAL / "paired_stats.json")
    go = c.read(c.FINAL / "go_no_go.json")
    e2e = e2e_doc()
    summ, dpw = acc["summaries"], acc["dense_piecewise_clean30"]
    comp, live = st["comparisons"], st["live_timing"]
    cells = [d["cell"] for d in (e2e or {}).get("cells", [])]
    er = {(r["arm"], r["cell"]): r for r in (e2e or {}).get("rows", [])}
    L = [f"# Master table — DiffusionGemma-26B-A4B LongBench-v2 strat60 fair comparison (Gate 2S-4, D-070)\n",
         f"Cohort `{c.LABEL}`: n = {acc['common_items']} items common to all 14 audit arms "
         f"({' / '.join(str(summ[c.DENSE_FULL]['n_' + b]) + ' ' + b for b in c.BUCKETS)}, interleaved; the 60-item "
         "cohort is 20 / 20 / 20), `enable_thinking=True`, cap 8192, official final-channel scorer. The audit arms "
         "come from Gate 2S-2 items "
         "0..40 (dense 0..59) plus Gate 2S-4 (in-house 41..59, SOTA 0..59). Deltas are paired item bootstrap 95% "
         "CIs (10,000 draws). This previously examined benchmark is descriptive; nonsignificance is not "
         "noninferiority. SOTA arms are an exact FP32 algorithmic emulation: their accuracy and EffKV are "
         "measured, and their 5G ms is a generous lower bound with 0 selection cost.\n",
         "| arm | acc % | short | medium | long | Δ vs dense pp [95% CI] | EffKV/canvas | GLOBAL skip | " +
         " | ".join(f"5G ms/canvas {x}" for x in cells) + " | live W / FULL (n=30) |",
         "|" + "---|" * (9 + len(cells))]
    for a in c.ARMS15:
        s = dpw if a == c.DENSE_PW else summ.get(a)
        if not s:
            continue
        d = comp["overall"].get(f"{a} vs {c.DENSE_FULL}")
        lw = (live or {}).get("ratios", {}).get(f"{a} / {c.DENSE_FULL} W")
        lw_s = "1 (ref)" if a == c.DENSE_FULL else rci(lw)
        note = " (clean30)" if a == c.DENSE_PW else ""
        L.append(f"| `{a}`{note} | {_f(s['accuracy'])} | {_f(s.get('accuracy_short'))} | "
                 f"{_f(s.get('accuracy_medium'))} | {_f(s.get('accuracy_long'))} | "
                 f"{'ref' if a == c.DENSE_FULL else ci(d)} | {_f(s.get('effkv_per_canvas'))} | "
                 f"{_f(s.get('global_skip'), 3)} | " +
                 " | ".join(_f((er.get((a, x)) or {}).get("canvas_ms"), 1) for x in cells) + f" | {lw_s} |")
    full = acc.get("inhouse_full60") or {}
    if full:
        L.append("\n## In-house + dense arms on the full 60/60 cohort (20 / 20 / 20)\n")
        L.append("| arm | n | acc % | short | medium | long | EffKV/canvas | N/C |")
        L.append("|---|---|---|---|---|---|---|---|")
        for a, s in full.items():
            L.append(f"| `{a}` | {s['n']} | {_f(s['accuracy'])} | {_f(s['accuracy_short'])} | "
                     f"{_f(s['accuracy_medium'])} | {_f(s['accuracy_long'])} | {_f(s['effkv_per_canvas'])} | "
                     f"{_f(s['N_over_C'])} |")
    c60 = st.get("inhouse_full60_comparisons") or {}
    if c60:
        L.append("\n### Paired deltas on 60/60 (pp, item bootstrap 95% CI)\n")
        L.append("| contrast | overall | short | medium | long |")
        L.append("|---|---|---|---|---|")
        for k in c60["overall"]:
            if k.split(" vs ")[0] in (c.DENSE_FULL, "allkept_fa4"):
                continue
            L.append(f"| {k} | " + " | ".join(ci(c60[b].get(k)) for b in ("overall",) + tuple(c.BUCKETS)) + " |")
    L.append("\n## Consumer-matched DiD vs geo@95 / geo@90 (pp; positive = SOTA loses less than geo)\n")
    L.append("| SOTA arm | DiD vs geo@95 | DiD vs geo@90 |")
    L.append("|---|---|---|")
    for s in SOTA8:
        L.append(f"| `{s}` | {ci(comp['overall'].get(f'DiD {s} | {c.GEO95}'))} | "
                 f"{ci(comp['overall'].get(f'DiD {s} | {c.GEO90}'))} |")
    L.append("\n## Mechanical go / no-go\n")
    for k in ("C1", "C2", "C3", "C4", "C5"):
        v = go[k]
        L.append(f"- **{k}: {'PASS' if v.get('pass_', v.get('pass')) else 'FAIL'}**")
    L.append("\nFull tables: `summary_tables.md`; statistics: `paired_stats.json`; E2E: `dg_lbv2_5global_e2e_h100.csv`.")
    (c.FINAL / "master_dg_lbv2_strat60_fair.md").write_text("\n".join(L) + "\n")


def cmd_privacy(args):
    res = c.scan_tree(c.STUDY)
    c.write_public(c.FINAL / "privacy_scan.json", dict(gate="2S-4", **res), exist_ok=True)
    print(res["passed"], len(res["findings"]), res["files_scanned"])


def cmd_finalize(args):
    go = c.read(c.FINAL / "go_no_go.json")
    priv = c.read(c.FINAL / "privacy_scan.json")
    assert priv["passed"], "privacy scan must pass before final_complete.json"
    doc = dict(gate="2S-4", decision="D-070", status="complete", utc=c.utc(), **c.git_identity(),
               protocol_sha256=c.sha(c.PROTOCOL), criteria={k: v.get("pass_", v.get("pass")) for k, v in go.items()
                                                             if k.startswith("C")},
               privacy_findings=len(priv["findings"]), panel=c.PANEL, label=c.LABEL)
    c.write_public(c.FINAL / "final_complete.json", doc, exist_ok=True)
    c.write_public(c.STUDY / "final_complete.json", doc, exist_ok=True)
    print(json.dumps(doc["criteria"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score", "closeout", "master", "privacy", "finalize"):
        sub.add_parser(name)
    args = ap.parse_args(argv)
    {"score": cmd_score, "closeout": cmd_closeout, "master": cmd_master, "privacy": cmd_privacy,
     "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
