"""Gate 2S-2 (D-066) report (CPU): official scoring, parity, paired statistics, EffKV, Stage 4 merge, correlation /
Pareto, mechanical C1-C5, sanitized CSV / JSON / Markdown under ``final_report/attempt001``.

Scoring (frozen protocol):
* RULER: output ids decoded with ``skip_special_tokens=False``, cut at the first end token, ``postprocess_pred``,
  pinned official ``string_match_all`` / ``string_match_part`` (``gate2a2_common.sample_score``), equal-task average;
* GW-90K BFS: independent ``reference_response`` (tokenizers) == production ``final_response`` (transformers), pinned
  dataset-card extractor + set-F1 (``official_reference``), F1 x 100;
* LongBench-v2: the historical DG final-channel extractor (verbatim copy below, thinking ON: an unclosed thought is
  unparsed) + LongBench ``extract_answer`` (``scripts.v31_official.lb_extract_answer``), accuracy x 100.

Subcommands: ``score`` (private per-item scores) | ``clock_reset`` | ``release_verify`` | ``closeout`` | ``privacy``.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s2_common as c  # noqa: E402

SEED = 20261215
DRAWS = 10_000
NI_MARGIN = -2.0
ALPHA_NI = 0.025
SCORES = c.PRIVATE / "scores"
END_TOKENS = ("<turn|>", "<|endoftext|>", "<eos>")


# ================================================================================================ extractors
def dg_final_response(raw, thinking):
    """Verbatim copy of the historical DiffusionGemma final-channel extractor used by the 503-item LongBench-v2 scorer
    (``scripts/v31_score_longbench_official.py`` via ``scripts.v31_official.load_final_response``)."""
    if '<channel|>' in raw:
        raw = raw.rsplit('<channel|>', 1)[1]
    elif thinking:
        return ''
    for token in ('<turn|>', '<|endoftext|>', '<eos>'):
        raw = raw.split(token, 1)[0]
    return raw.strip()


def cut_at_end(raw):
    for token in END_TOKENS:
        raw = raw.split(token, 1)[0]
    return raw


# ================================================================================================ records
def records(panel, phase, arm):
    return {r["item_key"]: r for r in c.load_jsonl(c.PANEL_STAGE[panel] / panel / phase / c.arm_dir(arm)
                                                  / "records.jsonl")}


def panel_arms(panel):
    if panel in ("dg_ruler32k", "dg_ruler128k"):
        return list(c.ARMS22)
    if panel == "dg_gw90k":
        return list(c.GW_AUDIT)
    return list(dict.fromkeys(c.LB_AUDIT + c.LB_SOTA9))


# ================================================================================================ scoring
def cmd_score(args):
    """Private per-item scores of every audit record (output ids digest-checked against the public record)."""
    os.umask(0o077)
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer
    from experiments import gate2s2_cohorts as co
    from experiments.gate2a2_common import sample_score
    from scripts.v31_official import lb_extract_answer
    from experiments.diffusiongemma_graphwalks_20261121.evaluator import official_reference, final_response
    from experiments.diffusiongemma_graphwalks_20261121.prepare import CARD_SHA256, digest, json_bytes
    from experiments.diffusiongemma_graphwalks_20261121.rescore import reference_response
    from experiments.gate1_diffusiongemma_cell import CARD
    tok = AutoTokenizer.from_pretrained(c.MODEL, local_files_only=True)
    fast = Tokenizer.from_file(str(Path(c.MODEL) / "tokenizer.json"))
    stop_ids = set(json.loads((Path(c.MODEL) / "generation_config.json").read_text())["eos_token_id"])
    gw_score, card_sha = official_reference(CARD, CARD_SHA256)
    SCORES.mkdir(parents=True, exist_ok=True, mode=0o700)
    out = {}
    for panel in args.panels:
        c.sealed_guard(panel)
        rows = {r["item_key"]: r for r in co.load(panel, gold=True)}
        for arm in panel_arms(panel):
            recs = records(panel, "audit", arm)
            sc = {}
            for key, rec in recs.items():
                row = rows[key]
                ids = c.read(c.SHARDS / panel / "audit" / c.arm_dir(arm) / f"{key}.json")["output_ids"]
                if len(ids) != rec["T"] or digest(json_bytes(ids)) != rec["output_sha256"]:
                    raise ValueError(f"output digest mismatch {panel} {arm} {rec['idx']}")
                if panel in ("dg_ruler32k", "dg_ruler128k"):
                    text = cut_at_end(tok.decode(ids, skip_special_tokens=False))
                    s = sample_score(row["gold"]["task_base"], text, row["gold"]["outputs"])
                    sc[key] = dict(score=s, task=row["task"], parsed=True)
                elif panel == "dg_gw90k":
                    ind = reference_response(fast, ids, stop_ids)
                    prim = final_response(tok, ids, stop_ids)
                    if ind != prim:
                        raise ValueError("independent and production final-channel decoding differ")
                    res = gw_score(ind, row["gold"])
                    sc[key] = dict(score=100. * res.f1, precision=res.precision, recall=res.recall,
                                   parsed=bool(res.parsed), has_final=bool(ind))
                else:
                    text = dg_final_response(tok.decode(ids, skip_special_tokens=False), True)
                    pred = lb_extract_answer(text)
                    sc[key] = dict(score=100. * (pred == row["gold"]), parsed=pred is not None,
                                   no_final=text == "", length=row.get("length"), truncated=row.get("truncated"))
            out[f"{panel}|{arm}"] = len(sc)
            c.write_private(SCORES / f"{panel}__{c.arm_dir(arm)}.json", dict(panel=panel, arm=arm, scores=sc))
    print(json.dumps(out, indent=1))
    print("gw grader sha", card_sha)


def load_scores(panel, arm):
    p = SCORES / f"{panel}__{c.arm_dir(arm)}.json"
    return c.read(p)["scores"] if p.exists() else {}


# ================================================================================================ statistics
def common(panel, arms, phase="audit"):
    sets = [set(records(panel, phase, a)) for a in arms]
    sets = [s for s in sets if s]
    return sorted(set.intersection(*sets)) if sets else []


def accuracy(panel, arm, keys):
    sc = load_scores(panel, arm)
    keys = [k for k in keys if k in sc]
    if not keys:
        return None
    if panel in ("dg_ruler32k", "dg_ruler128k"):
        by = {}
        for k in keys:
            by.setdefault(sc[k]["task"], []).append(sc[k]["score"])
        return dict(n=len(keys), accuracy=c.equal_task_average(by), tasks=len(by),
                    per_task={t: sum(v) / len(v) for t, v in sorted(by.items())})
    out = dict(n=len(keys), accuracy=sum(sc[k]["score"] for k in keys) / len(keys),
               parsed=sum(bool(sc[k]["parsed"]) for k in keys))
    if panel == "dg_lbv2_strat60":
        for s in ("short", "medium", "long"):
            ks = [k for k in keys if sc[k].get("length") == s]
            out[f"accuracy_{s}"] = sum(sc[k]["score"] for k in ks) / len(ks) if ks else None
            out[f"n_{s}"] = len(ks)
    return out


def paired(panel, a, b, keys, margin=None):
    sa, sb = load_scores(panel, a), load_scores(panel, b)
    keys = [k for k in keys if k in sa and k in sb]
    if not keys:
        return None
    x, y = [sa[k]["score"] for k in keys], [sb[k]["score"] for k in keys]
    if panel in ("dg_ruler32k", "dg_ruler128k"):
        out = c.stratified_bootstrap(x, y, [sa[k]["task"] for k in keys], draws=DRAWS, seed=SEED, margin=margin)
    else:
        from experiments.gate2a1_common import paired_bootstrap
        import numpy as np
        out = paired_bootstrap([v / 100. for v in x], [v / 100. for v in y], draws=DRAWS, seed=SEED, margin=margin)
        if margin is not None:
            rng = np.random.default_rng(SEED)
            d = np.asarray(x) - np.asarray(y)
            means = d[rng.integers(0, d.size, size=(DRAWS, d.size))].mean(1)
            out["p_ni_one_sided"] = float((np.sum(means <= margin) + 1) / (DRAWS + 1))
    if panel != "dg_gw90k":
        out["mcnemar"] = c.g2s1.g21.mcnemar_exact([sa[k]["score"] >= 50 for k in keys],
                                                   [sb[k]["score"] >= 50 for k in keys])
    out.update(a=a, b=b, n_pairs=len(keys))
    return out


def did(panel, sota, geo, keys):
    """Consumer-matched DiD per item: (SOTA - sota:allkept_exact) - (geo - allkept_fa4)."""
    arms = (sota, "sota:allkept_exact", geo, "allkept_fa4")
    s = {a: load_scores(panel, a) for a in arms}
    keys = [k for k in keys if all(k in s[a] for a in arms)]
    if not keys:
        return None
    x = [s[sota][k]["score"] - s["sota:allkept_exact"][k]["score"] for k in keys]
    y = [s[geo][k]["score"] - s["allkept_fa4"][k]["score"] for k in keys]
    if panel in ("dg_ruler32k", "dg_ruler128k"):
        out = c.stratified_bootstrap(x, y, [s[sota][k]["task"] for k in keys], draws=DRAWS, seed=SEED)
    else:
        from experiments.gate2a1_common import paired_bootstrap
        out = paired_bootstrap([v / 100. for v in x], [v / 100. for v in y], draws=DRAWS, seed=SEED)
    out.update(sota=sota, geo=geo, n_pairs=len(keys),
               definition="(SOTA - sota:allkept_exact) - (geo - allkept_fa4), positive = SOTA loses less")
    return out


def ratio_ci(num, den, draws=DRAWS, seed=SEED):
    """Item-paired bootstrap of sum(num) / sum(den) (95% percentile CI)."""
    import numpy as np
    x, y = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(draws, x.size))
    r = x[idx].sum(1) / y[idx].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return dict(n=int(x.size), ratio=float(x.sum() / y.sum()), ci_lo=float(lo), ci_hi=float(hi),
                geo_mean_ratio=float(np.exp(np.mean(np.log(x / y)))))


# ================================================================================================ parity
def parity(panel, a_phase, a, b_phase, b, keys=None):
    ra, rb = records(panel, a_phase, a), records(panel, b_phase, b)
    ks = sorted(set(ra) & set(rb)) if keys is None else [k for k in keys if k in ra and k in rb]
    same = [k for k in ks if all(ra[k][f] == rb[k][f] for f in ("output_sha256", "N", "C", "T"))]
    return dict(a=f"{a_phase}:{a}", b=f"{b_phase}:{b}", n=len(ks), identical=len(same),
                all_identical=bool(ks) and len(same) == len(ks),
                mismatched_idx=sorted(ra[k]["idx"] for k in ks if k not in same))


# ================================================================================================ summaries
def effkv(panel, arm, keys):
    recs = records(panel, "audit", arm)
    rs = [recs[k] for k in keys if k in recs]
    if not rs:
        return None
    N, C = sum(r["N"] for r in rs), sum(r["C"] for r in rs)
    accs = [r["accounting"] for r in rs]
    out = c.effkv_aggregate(arm, accs, N, C)
    out.update(N=N, C=C, N_over_C=N / max(C, 1), T_mean=sum(r["T"] for r in rs) / len(rs),
               W_mean_audit=sum(r["W_seconds"] for r in rs) / len(rs),
               S_mean_audit=sum(r["S_seconds"] or 0 for r in rs) / len(rs),
               nonfinite=sum(r.get("nonfinite_layer_calls", 0) for r in rs),
               allocation_retries=sum(r.get("allocation_retries", 0) for r in rs),
               sota_emulation_allocation_retries=sum(r.get("sota_emulation_allocation_retries", 0) for r in rs),
               finish_length=sum(r["finish_reason"] == "length" for r in rs))
    if c.Arm(arm).kind in ("geo", "em", "allkept"):
        el = sum(a["eligible_tiles"] for a in accs)
        out.update(global_skip=1 - sum(a["kept_tiles"] for a in accs) / max(el, 1),
                   global_eligible_tiles=el, local_skip=0.0,
                   local_eligible_tiles=sum(a.get("local_eligible", 0) for a in accs))
    elif c.Arm(arm).kind == "sota":
        er = sum(a["eligible_rows"] for a in accs)
        out.update(global_v_row_skip=1 - sum(a["read_v_rows"] for a in accs) / max(er, 1),
                   global_k_row_skip=1 - sum(a["read_k_rows"] for a in accs) / max(er, 1),
                   dense_layer_call_share=sum(a["dense_layer_calls"] for a in accs) /
                   max(1, sum(a["denoise_layer_calls"] for a in accs)), local_skip=0.0)
    return out


def e2e_rows():
    p = c.S4 / "dg_e2e.json"
    return c.read(p) if p.exists() else None


def panel_summary(panel):
    arms = [a for a in panel_arms(panel) if records(panel, "audit", a)]
    keys = common(panel, arms)
    summ = {}
    for a in arms:
        acc = accuracy(panel, a, keys)
        ek = effkv(panel, a, keys)
        if acc or ek:
            summ[a] = dict(arm=a, setting=c.setting_class(a), effkv_class=c.method_class(a), **(acc or {}),
                           **{k: v for k, v in (ek or {}).items() if k not in ("n",)})
    return dict(panel=panel, label=c.PANEL_LABEL[panel], planned=c.PLANNED[panel], arms=arms, common_items=len(keys),
                complete_items={a: len(records(panel, "audit", a)) for a in arms}, summaries=summ), keys


def comparisons(panel, keys):
    arms = [a for a in panel_arms(panel) if load_scores(panel, a)]
    out = {}
    refs = [r for r in ("allkept_fa4", c.DENSE_FULL, "em:2", "em2b_b128", "sota:allkept_exact") if r in arms]
    for a in arms:
        for r in refs:
            if a != r:
                margin = NI_MARGIN if (r == "allkept_fa4" and c.Arm(a).kind == "geo") else None
                out[f"{a} vs {r}"] = paired(panel, a, r, keys, margin=margin)
    if panel in ("dg_ruler32k", "dg_ruler128k", "dg_lbv2_strat60"):
        for s in [a for a in arms if c.Arm(a).kind == "sota" and a != "sota:allkept_exact"]:
            for g in (c.GEO90, c.GEO95):
                if g in arms:
                    out[f"DiD {s} | {g}"] = did(panel, s, g, keys)
    return out


def ni_tests(stats):
    """C3 NI: geo@90 / geo@95 vs allkept_fa4 on RULER 32K / 128K, Holm over the 4 one-sided bootstrap p-values."""
    tests = []
    for panel in ("dg_ruler32k", "dg_ruler128k"):
        for g in (c.GEO90, c.GEO95):
            t = (stats.get(panel) or {}).get(f"{g} vs allkept_fa4")
            if t:
                tests.append((panel, g, t))
    adj = c.holm([t["p_ni_one_sided"] for _, _, t in tests]) if tests else []
    return [dict(panel=p, arm=g, delta_pp=t["delta_pp"], ci_lo=t["ci_lo"], ci_hi=t["ci_hi"],
                 one_sided_lb95=t["one_sided_lb95"], p_ni=t["p_ni_one_sided"], p_ni_holm=a,
                 ni_pass=bool(a <= ALPHA_NI), margin_pp=NI_MARGIN, n=t["n"])
            for (p, g, t), a in zip(tests, adj)]


def live_timing():
    """Stage 3B (and 5A) clean paired W / S ratios."""
    out = {}
    for panel, arms in (("dg_gw90k", c.GW_CLEAN), ("dg_lbv2_strat60", c.LB_CLEAN)):
        recs = {a: records(panel, "clean", a) for a in arms}
        if not all(recs.values()):
            continue
        keys = sorted(set.intersection(*(set(v) for v in recs.values())))
        if not keys:
            continue
        res = dict(items=len(keys), arms={})
        for a in arms:
            rs = [recs[a][k] for k in keys]
            res["arms"][a] = dict(W_mean=sum(r["W_seconds"] for r in rs) / len(rs),
                                  S_mean=sum(r["S_seconds"] for r in rs) / len(rs),
                                  N=sum(r["N"] for r in rs), C=sum(r["C"] for r in rs),
                                  T_mean=sum(r["T"] for r in rs) / len(rs),
                                  S_per_N_ms=1000 * sum(r["S_seconds"] for r in rs) / sum(r["N"] for r in rs),
                                  captures=sum(r["captures_inside"] for r in rs),
                                  compiles=sum(r["compiles_inside"] for r in rs),
                                  retries=sum(r["allocation_retries"] for r in rs),
                                  discarded_replays=sum(r.get("discarded_replays", 0) for r in rs))
        ratios = {}
        for a in arms:
            for d in (c.DENSE_FULL, c.DENSE_PW):
                if a in (c.DENSE_FULL, c.DENSE_PW):
                    continue
                for m in ("W_seconds", "S_seconds"):
                    ratios[f"{a} / {d} {m[0]}"] = ratio_ci([recs[a][k][m] for k in keys], [recs[d][k][m] for k in keys])
        res["ratios"] = ratios
        out[panel] = res
    return out


def correlation_pareto(summaries, e2e):
    out = {}
    if not e2e:
        return out
    for panel, cell in (("dg_ruler32k", "32K"), ("dg_ruler128k", "128K")):
        s = summaries.get(panel, {}).get("summaries", {})
        rows = {r["arm"]: r for r in e2e["rows"] if r["cell"] == cell}
        arms = [a for a in c.ARMS22 if a in rows and a in s and a != c.DENSE_PW]
        if len(arms) < 3:
            continue
        ek = [rows[a]["effkv_per_canvas"] for a in arms]
        ms = [rows[a]["canvas_ms"] for a in arms]
        res = dict(arms=arms, excluded={c.DENSE_PW: "same 5-GLOBAL attention kernel as dense_full_fix51994"},
                   attention_5global=c.correlation(ek, ms))
        if all("full_model_canvas_ms" in rows[a] for a in arms):
            res["full_model"] = c.correlation(ek, [rows[a]["full_model_canvas_ms"] for a in arms])
        acc = {a: s[a].get("accuracy") for a in arms}
        g = c.GEO95
        if g in arms:
            ok1, d1 = c.pareto_undominated((acc[g], rows[g]["canvas_ms"]),
                                           {a: (acc[a], rows[a]["canvas_ms"]) for a in arms if a != g})
            ok2, d2 = c.pareto_undominated((acc[g], rows[g]["effkv_per_canvas"]),
                                           {a: (acc[a], rows[a]["effkv_per_canvas"]) for a in arms if a != g})
            res["pareto_geo95"] = dict(ms_canvas=dict(undominated=ok1, dominators=d1),
                                       effkv_canvas=dict(undominated=ok2, dominators=d2))
        out[panel] = res
    return out


# ================================================================================================ GPU state
def smi_state():
    q = subprocess.run(["nvidia-smi", "-i", c.GPU_UUID, "--query-gpu=compute_mode,memory.used,clocks.sm,clocks.max.sm,"
                        "clocks.applications.graphics,ecc.errors.uncorrected.volatile.total", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=60).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "-i", c.GPU_UUID, "--query-compute-apps=pid", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=60).stdout.strip()
    f = [x.strip() for x in q.split(",")]
    return dict(nvidia_smi_query=q, compute_mode=f[0], memory_used=f[1], sm_clock=f[2], max_sm_clock=f[3], app_clock=f[4],
                ecc_uncorrected=f[5], compute_apps=len([x for x in apps.splitlines() if x.strip()]), utc=c.utc())


def cmd_clock_reset(args):
    r = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", c.GPU_UUID, "-rgc"], capture_output=True, text=True,
                       timeout=60)
    st = smi_state()
    c.write_public(c.FINAL / "clock_reset.json", dict(gate="2S-2", returncode=r.returncode, stdout=r.stdout.strip()[-200:],
                                                      state=st, lease_hours=round(c.lease_hours(), 4)), exist_ok=True)
    print(st)


def cmd_release_verify(args):
    rel = c.read(c.LEASE / "released.json") if (c.LEASE / "released.json").exists() else None
    st = smi_state()
    ok = bool(rel) and st["compute_mode"] == "Default" and st["memory_used"].startswith("0 ") and \
        st["compute_apps"] == 0 and st["ecc_uncorrected"] in ("0", "[N/A]")
    c.write_public(c.FINAL / "gpu_release_verification.json",
                   dict(gate="2S-2", released=rel, state=st, verified=ok,
                        lease_hours_at_release=round(rel["elapsed_seconds"] / 3600, 4) if rel else None),
                   exist_ok=True)
    print(ok, st)


# ================================================================================================ closeout
def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def flat_rows(summary, e2e, cell):
    rows = []
    erows = {r["arm"]: r for r in (e2e or {}).get("rows", []) if r["cell"] == cell} if cell else {}
    for a, s in summary["summaries"].items():
        r = {k: v for k, v in s.items() if not isinstance(v, dict)}
        e = erows.get(a)
        if e:
            r.update(e2e_5global_step_ms=e["step_ms"], e2e_5global_canvas_ms=e["canvas_ms"],
                     e2e_full_model_canvas_ms=e.get("full_model_canvas_ms"),
                     e2e_canvas_speedup_vs_dense=e.get("canvas_speedup_vs_dense"))
        rows.append(r)
    return rows


def receipts():
    out = []
    for p in sorted((c.STUDY / "receipts").glob("*/receipt*.json")):
        d = c.read(p)
        out.append(dict(tag=d.get("tag"), file=p.name, status=d.get("status"), mode=d.get("mode"),
                        git_commit=d.get("git_commit"), fa4_binding=d.get("fa4_binding"),
                        lease_hours=[d.get("lease_hours_start"), d.get("lease_hours_end")],
                        gate_after_build=d.get("gate_after_build"), gate_final=d.get("gate_final"),
                        jobs=[dict(job=j["job"], requests=j["requests"], guard_stop=j["guard_stop"],
                                   complete=j.get("complete"), planned=j.get("planned"),
                                   clock=(j.get("clock") or {}).get("locked")) for j in d.get("job_info", [])]))
    return out


def evaluate(summaries, stats, ni, parity_doc, live, corr, e2e, receipts_doc, privacy, release, clock):
    """Mechanical C1-C5 (handoff section 5)."""
    gw = live.get("dg_gw90k", {})
    ratios = gw.get("ratios", {})
    c4_live = {}
    for a in ("primal_b64", "primal_b128"):
        for d in (c.DENSE_FULL, c.DENSE_PW):
            for m in ("W", "S"):
                r = ratios.get(f"{a} / {d} {m}")
                c4_live[f"{a} / {d} {m}"] = None if r is None else bool(r["ci_hi"] < 1.0)
    c4_e2e = {}
    for row in (e2e or {}).get("rows", []):
        if row["arm"] in (c.GEO95, "primal_b64"):
            c4_e2e[f"{row['cell']} {row['arm']} vs dense"] = bool(row["step_ms"] < row["dense_step_ms"])
            em = next((x for x in e2e["rows"] if x["cell"] == row["cell"] and x["arm"] == "em:2"), None)
            if em:
                c4_e2e[f"{row['cell']} {row['arm']} vs em:2"] = bool(row["step_ms"] < em["step_ms"])
    rho = {p: (v.get("attention_5global") or {}).get("spearman_rho") for p, v in corr.items()}
    complete = {p: dict(planned=s["planned"], common=s["common_items"], arms=len(s["arms"])) for p, s in summaries.items()}
    c2_items = all(v["common"] == v["planned"] for v in complete.values()) and set(complete) == set(c.PANELS)
    nonfinite = sum(s.get("nonfinite", 0) for p in summaries.values() for s in p["summaries"].values())
    clean_counters = [v for p in live.values() for v in p["arms"].values()]
    c1 = dict(read_only_unchanged=c.read_only_clean()["unchanged"],
              fa4_binding_all=all((r.get("fa4_binding") or {}).get("FIX_51994") == "1" and
                                  (r.get("fa4_binding") or {}).get("FA4_LOCAL_FIX") == "1"
                                  for r in receipts_doc if r.get("status") != "crashed"),
              fa4_binding_scope="receipts of processes whose records feed the panels; the crashed P2 attempt "
                                "(records retained under failed_p2_piecewise_crash/, unused) asserted the binding in "
                                "setup() before its first request but wrote no binding field",
              crashed_attempts=[r.get("tag") for r in receipts_doc if r.get("status") == "crashed"],
              nonfinite_calls=nonfinite,
              parity_all=all(p["all_identical"] for p in parity_doc.values() if p["n"]),
              clean_captures_compiles_retries=sum(v["captures"] + v["compiles"] + v["retries"] for v in clean_counters),
              clock_reset=bool(clock and clock.get("returncode") == 0),
              release_verified=bool(release and release.get("verified")),
              release_hours=(release or {}).get("lease_hours_at_release"))
    c1["pass"] = bool(c1["read_only_unchanged"] and c1["fa4_binding_all"] and nonfinite == 0 and c1["parity_all"] and
                      c1["clean_captures_compiles_retries"] == 0 and c1["clock_reset"] and c1["release_verified"] and
                      (c1["release_hours"] or 99) < c.HARD_CAP_HOURS)
    c3_ni = all(t["ni_pass"] for t in ni) and len(ni) == 4
    c3_pareto = all(v.get("pareto_geo95", {}).get(k, {}).get("undominated") for v in corr.values()
                    for k in ("ms_canvas", "effkv_canvas")) and len(corr) == 2
    return dict(
        C1=c1,
        C2=dict(pass_=bool(c2_items and e2e and len({r["cell"] for r in e2e["rows"]}) == 3), completeness=complete),
        C3=dict(pass_=bool(c3_ni and c3_pareto), ni=ni, ni_all_pass=c3_ni, pareto_all=c3_pareto),
        C4=dict(pass_=bool(c4_live and all(v for v in c4_live.values()) and c4_e2e and all(c4_e2e.values())
                           and all(r is not None and r >= 0.85 for r in rho.values()) and len(rho) == 2),
                live=c4_live, e2e=c4_e2e, spearman=rho),
        C5=dict(pass_=bool(privacy and privacy.get("passed")), privacy_findings=len((privacy or {}).get("findings", []))))


def _f(x, d=2):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    return f"{x:.{d}f}"


def write_tables(summaries, stats, ni, par, live, corr, e2e, go):
    """``summary_tables.md`` + ``master_dg_fair_sota_comparison.md`` (mechanical renderings of the JSON outputs)."""
    L = ["# Gate 2S-2 summary tables", "",
         "All numbers are generated from `accuracy_summaries.json`, `paired_stats.json`, "
         "`effkv_vs_e2e_correlation.json` and `../../stage4_e2e/attempt001/dg_e2e.json`.", ""]
    erow = {(r["cell"], r["arm"]): r for r in (e2e or {}).get("rows", [])}
    cellof = {"dg_ruler32k": "32K", "dg_ruler128k": "128K", "dg_gw90k": "90K"}
    for panel, s in summaries.items():
        L += [f"## {panel} ({s['label']}; common items {s['common_items']} / planned {s['planned']})", "",
              "| arm | setting | acc | n | N/C | T | EffKV/call | EffKV/canvas | skip | 5G ms/step | 5G ms/canvas "
              "| full ms/canvas | retries(emul) |", "|" + "---|" * 13]
        for a, v in s["summaries"].items():
            e = erow.get((cellof.get(panel), a), {})
            skip = v.get("global_skip", v.get("global_v_row_skip"))
            L.append(f"| `{a}` | {v['setting']} | {_f(v.get('accuracy'))} | {v.get('n', '-')} | {_f(v.get('N_over_C'), 1)} "
                     f"| {_f(v.get('T_mean'), 0)} | {_f(v.get('effkv_per_call'), 3)} | {_f(v.get('effkv_per_canvas'), 2)} "
                     f"| {_f(skip, 3)} | {_f(e.get('step_ms'), 3)} | {_f(e.get('canvas_ms'), 1)} "
                     f"| {_f(e.get('full_model_canvas_ms'), 1)} | {v.get('sota_emulation_allocation_retries', 0)} |")
        L.append("")
    if ni:
        L += ["## C3 non-inferiority (geo vs allkept_fa4, margin -2.0 pp, Holm over 4, one-sided 0.025)", "",
              "| panel | arm | delta pp | 95% CI | p (NI) | Holm p | pass |", "|---|---|---|---|---|---|---|"]
        for t in ni:
            L.append(f"| {t['panel']} | `{t['arm']}` | {_f(t['delta_pp'])} | [{_f(t['ci_lo'])}, {_f(t['ci_hi'])}] "
                     f"| {_f(t['p_ni'], 4)} | {_f(t['p_ni_holm'], 4)} | {_f(t['ni_pass'])} |")
        L.append("")
    for panel, lv in live.items():
        L += [f"## {panel} clean locked-clock live B=1 ({lv['items']} items)", "",
              "| arm | W mean s | S mean s | S/N ms | T mean | captures | compiles | retries | discarded |",
              "|---|---|---|---|---|---|---|---|---|"]
        for a, v in lv["arms"].items():
            L.append(f"| `{a}` | {_f(v['W_mean'])} | {_f(v['S_mean'])} | {_f(v['S_per_N_ms'])} | {_f(v['T_mean'], 0)} "
                     f"| {v['captures']} | {v['compiles']} | {v['retries']} | {v['discarded_replays']} |")
        L += ["", "| ratio | value | 95% CI | geo-mean |", "|---|---|---|---|"]
        for k, v in lv["ratios"].items():
            L.append(f"| {k} | {_f(v['ratio'], 3)} | [{_f(v['ci_lo'], 3)}, {_f(v['ci_hi'], 3)}] | "
                     f"{_f(v['geo_mean_ratio'], 3)} |")
        L.append("")
    if par:
        L += ["## Parity", "", "| check | identical / n |", "|---|---|"]
        for k, v in par.items():
            L.append(f"| {k} | {v['identical']} / {v['n']} |")
        L.append("")
    if corr:
        L += ["## EffKV/canvas vs H100 ms/canvas", "", "| panel | n arms | Spearman (5G) | Pearson (5G) | Spearman (full) "
              "| geo@95 Pareto (ms) | geo@95 Pareto (EffKV) |", "|---|---|---|---|---|---|---|"]
        for p_, v in corr.items():
            a5, fm, pg = v["attention_5global"], v.get("full_model") or {}, v.get("pareto_geo95", {})
            L.append(f"| {p_} | {a5['n']} | {_f(a5['spearman_rho'], 3)} | {_f(a5['pearson_r'], 3)} "
                     f"| {_f(fm.get('spearman_rho'), 3)} | {_f(pg.get('ms_canvas', {}).get('undominated'))} "
                     f"{pg.get('ms_canvas', {}).get('dominators', '')} | {_f(pg.get('effkv_canvas', {}).get('undominated'))} "
                     f"{pg.get('effkv_canvas', {}).get('dominators', '')} |")
        L.append("")
    L += ["## Mechanical go / no-go", ""] + [f"- **{k}**: {'PASS' if v.get('pass_', v.get('pass')) else 'FAIL'}"
                                             for k, v in go.items()]
    (c.FINAL / "summary_tables.md").write_text("\n".join(L) + "\n")
    M = ["# Master DG fair-SOTA comparison (Gate 2S-2)", "",
         "Per panel: accuracy delta vs `allkept_fa4` and vs `dense_full_fix51994` (item-paired bootstrap 95% CI), "
         "consumer-matched DiD vs `geo@95`, EffKV/canvas and the Stage 4 5-GLOBAL ms/canvas.", ""]
    for panel in summaries:
        st = stats.get(panel, {})
        M += [f"## {panel}", "", "| arm | acc | vs allkept_fa4 (95% CI) | vs dense_full (95% CI) | DiD vs geo@95 (95% CI) "
              "| EffKV/canvas | 5G ms/canvas |", "|---|---|---|---|---|---|---|"]
        for a, v in summaries[panel]["summaries"].items():
            k1, k2 = st.get(f"{a} vs allkept_fa4"), st.get(f"{a} vs {c.DENSE_FULL}")
            dd = st.get(f"DiD {a} | {c.GEO95}")
            e = erow.get((cellof.get(panel), a), {})
            ci = lambda t: "-" if not t else f"{_f(t['delta_pp'])} [{_f(t['ci_lo'])}, {_f(t['ci_hi'])}]"
            M.append(f"| `{a}` | {_f(v.get('accuracy'))} | {ci(k1)} | {ci(k2)} | {ci(dd)} | "
                     f"{_f(v.get('effkv_per_canvas'), 2)} | {_f(e.get('canvas_ms'), 1)} |")
        M.append("")
    (c.FINAL / "master_dg_fair_sota_comparison.md").write_text("\n".join(M) + "\n")


def cmd_closeout(args):
    os.umask(0o077)
    c.FINAL.mkdir(parents=True, exist_ok=True)
    e2e = e2e_rows()
    summaries, stats, keysets = {}, {}, {}
    for panel in c.PANELS:
        if not any(records(panel, "audit", a) for a in panel_arms(panel)):
            continue
        s, keys = panel_summary(panel)
        summaries[panel], keysets[panel] = s, keys
        stats[panel] = comparisons(panel, keys)
    ni = ni_tests(stats)
    par = {}
    for panel in ("dg_ruler32k", "dg_ruler128k"):
        par[f"{panel} dense_piecewise == dense_full"] = parity(panel, "audit", c.DENSE_PW, "audit", c.DENSE_FULL)
    par["dg_gw90k clean dense_piecewise == audit dense_full"] = parity("dg_gw90k", "clean", c.DENSE_PW, "audit",
                                                                       c.DENSE_FULL)
    for a in (c.DENSE_FULL, "em2b_b128", "primal_b64", "primal_b128"):
        par[f"dg_gw90k clean == audit {a}"] = parity("dg_gw90k", "clean", a, "audit", a)
    for a in c.LB_CLEAN:
        ref = c.DENSE_FULL if a == c.DENSE_PW else a
        par[f"dg_lbv2_strat60 clean {a} == audit {ref}"] = parity("dg_lbv2_strat60", "clean", a, "audit", ref)
    live = live_timing()
    corr = correlation_pareto(summaries, e2e)
    rec = receipts()
    clock = c.read(c.FINAL / "clock_reset.json") if (c.FINAL / "clock_reset.json").exists() else None
    release = c.read(c.FINAL / "gpu_release_verification.json") \
        if (c.FINAL / "gpu_release_verification.json").exists() else None
    for panel, name, cell in (("dg_ruler32k", "dg_ruler32k_full22.csv", "32K"),
                              ("dg_ruler128k", "dg_ruler128k_full22.csv", "128K"),
                              ("dg_gw90k", "dg_gw90k_bfs_live_e2e.csv", "90K"),
                              ("dg_lbv2_strat60", "dg_lbv2_strat60_fair.csv", None)):
        if panel in summaries:
            rows = flat_rows(summaries[panel], e2e, cell)
            if panel == "dg_gw90k" and "dg_gw90k" in live:
                for r in rows:
                    lv = live["dg_gw90k"]["arms"].get(r["arm"])
                    if lv:
                        r.update(clean_W_mean=lv["W_mean"], clean_S_mean=lv["S_mean"], clean_S_per_N_ms=lv["S_per_N_ms"])
                lv = live["dg_gw90k"]["arms"].get(c.DENSE_PW)
                if lv:
                    rows.append(dict(arm=c.DENSE_PW, setting="control", clean_W_mean=lv["W_mean"],
                                     clean_S_mean=lv["S_mean"], clean_S_per_N_ms=lv["S_per_N_ms"]))
            write_csv(c.FINAL / name, rows)
    if e2e:
        write_csv(c.FINAL / "dg_sota_5global_e2e_h100.csv", e2e["rows"])
    c.write_public(c.FINAL / "accuracy_summaries.json", dict(gate="2S-2", summaries=summaries), exist_ok=True)
    c.write_public(c.FINAL / "paired_stats.json", dict(gate="2S-2", seed=SEED, draws=DRAWS, comparisons=stats,
                                                       ni_tests=ni, parity=par, live_timing=live), exist_ok=True)
    c.write_public(c.FINAL / "effkv_vs_e2e_correlation.json", dict(gate="2S-2", correlation_pareto=corr,
                                                                   e2e_full_model=(e2e or {}).get("full_model"),
                                                                   e2e_cells=(e2e or {}).get("cells")), exist_ok=True)
    privacy = c.read(c.FINAL / "privacy_scan.json") if (c.FINAL / "privacy_scan.json").exists() else None
    go = evaluate(summaries, stats, ni, par, live, corr, e2e, rec, privacy, release, clock)
    c.write_public(c.FINAL / "go_no_go.json", dict(gate="2S-2", decision="D-066", **go), exist_ok=True)
    write_tables(summaries, stats, ni, par, live, corr, e2e, go)
    c.write_public(c.FINAL / "receipt.json", dict(gate="2S-2", **c.git_identity(), utc=c.utc(),
                                                  protocol_sha256=c.sha(c.PROTOCOL), receipts=rec), exist_ok=True)
    print(json.dumps({k: v.get("pass_", v.get("pass")) for k, v in go.items()}, indent=1))


def cmd_privacy(args):
    res = c.g2s1.scan_tree(c.STUDY)
    c.write_public(c.FINAL / "privacy_scan.json", dict(gate="2S-2", **res), exist_ok=True)
    print(res["passed"], len(res["findings"]), res["files_scanned"])


def cmd_stage5_gate(args):
    """Pre-registered Stage 5 start rule: Stage 4 complete and lease hours < GUARDS['stage5_start_before'] (exit 0),
    otherwise exit 3 (the sequential GPU queue stops; Stage 5 is not run)."""
    h = c.lease_hours()
    ok = (c.S4 / "dg_e2e.json").exists() and h < c.GUARDS["stage5_start_before"]
    c.write_public(c.STUDY / "receipts" / "stage5_gate.json",
                   dict(gate="2S-2", rule=f"Stage 5 runs only if Stage 4 finished before "
                                         f"{c.GUARDS['stage5_start_before']} lease hours",
                        lease_hours=round(h, 4), stage4_complete=(c.S4 / "dg_e2e.json").exists(), start_stage5=ok,
                        utc=c.utc()), exist_ok=True)
    print("stage5", ok, round(h, 3))
    sys.exit(0 if ok else 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--panels", nargs="*", default=list(c.PANELS))
    for name in ("clock_reset", "release_verify", "closeout", "privacy", "stage5_gate"):
        sub.add_parser(name)
    args = ap.parse_args(argv)
    {"score": cmd_score, "clock_reset": cmd_clock_reset, "release_verify": cmd_release_verify,
     "closeout": cmd_closeout, "privacy": cmd_privacy, "stage5_gate": cmd_stage5_gate}[args.cmd](args)


if __name__ == "__main__":
    main()
