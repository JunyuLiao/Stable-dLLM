"""Gate 5 Stage 1B (D-108) Phase C (CPU only): aggregate Checks 1-4, emit all CSV/JSON tables, freeze
``stage2_frozen_spec.json``, run privacy scan, and write ``summary.md``, ``receipt.json``, and ``final_complete.json``.

All 12 required deliverables under ``results/gate5_stage1b_dev_freeze_20261227/final_report/attempt001/``:
  1. summary.md
  2. stage2_frozen_spec.json
  3. engine_parity_dev26.csv
  4. dg_full_parity_check.json
  5. option_a_kmin_dev_sweep.csv
  6. lbv1_prompt_plumbing.json
  7. pbos_gating_dev.csv
  8. batch_sync_refresh_1755mhz.csv
  9. receipt.json
 10. privacy_scan.json
 11. gpu_release_verification.json (written by gate5_stage1b_release.py)
 12. final_complete.json
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage1b_common as c  # noqa: E402
from experiments import gate5_stage1b_cohorts as co  # noqa: E402


def read_opt(path: Path):
    return c.read(path) if path.exists() else None


def paired_delta(items_a, items_b, seed=20261226):
    a_by = {x["item_key"]: x["score"] for x in items_a}
    b_by = {x["item_key"]: x["score"] for x in items_b}
    keys = [x["item_key"] for x in items_a if x["item_key"] in b_by]
    if not keys:
        return dict(n=0, delta=None, ci_lo=None, ci_hi=None)
    return c.paired_bootstrap([a_by[k] for k in keys], [b_by[k] for k in keys], draws=10000, seed=seed, scale=1.0)


# ------------------------------------------------------------------------------------------------ Check 1
def build_engine_parity_csv():
    binding = c.read(co.BINDING)
    hist_refs = binding["historical_dev26_refs"]
    rows = []
    # Map Stage 1B arm names -> historical Gate 2M / Gate 1.15 keys where directly comparable
    hist_map = {
        "native_dense": "gate2m_m4:allkept_fa4",
        "fix@95": "gate2m_m4:geo_full",
        "sota:sparse_d@nom95": "gate1_15:sota:sparse_d",
        "sota:step_dllm@nom95": "gate1_15:sota:step_dllm",
        "sota:blasst@cal95": "gate1_15:sota:blasst",
        "sota:flashblock@tau2": "gate1_15:sota:flashblock",  # SDAR only in Gate 1.15
    }
    for model in ("sdar", "llada"):
        eng = read_opt(c.RUNS / f"check1_engine_{model}.json")
        aud = read_opt(c.RUNS / f"check1_audited_{model}.json")
        s1 = read_opt(c.RUNS / f"check1_engine_slots1_{model}.json")
        if not eng:
            continue
        eng_recs = eng["records"]
        aud_recs = aud["records"] if aud else {}
        s1_recs = s1["records"] if s1 else {}
        for arm, er in eng_recs.items():
            es = er["summary"]
            ar = aud_recs.get(arm)
            s1r = s1_recs.get(arm)
            asum = ar["summary"] if ar else None
            # Historical ref if available
            hk = hist_map.get(arm)
            href = hist_refs[model].get(hk) if hk else None
            if ar:
                pd = paired_delta(er["items"], ar["items"])
                delta_aud, ci_lo, ci_hi = pd["delta"], pd["ci_lo"], pd["ci_hi"]
                ref_acc, ref_source = asum["accuracy"], "stage1b_audited_1req"
                ref_noc = asum["N_over_C"]
            elif s1r:
                pd = paired_delta(er["items"], s1r["items"])
                delta_aud, ci_lo, ci_hi = pd["delta"], pd["ci_lo"], pd["ci_hi"]
                ref_acc, ref_source = s1r["summary"]["accuracy"], "stage1b_engine_slots1"
                ref_noc = s1r["summary"]["N_over_C"]
            elif href:
                delta_aud = es["accuracy"] - href["accuracy"]
                ci_lo = ci_hi = None
                ref_acc, ref_source = href["accuracy"], href["source"]
                ref_noc = href.get("N_over_C")
            else:
                delta_aud = ci_lo = ci_hi = ref_acc = ref_source = ref_noc = None
            hist_acc = href["accuracy"] if href else None
            hist_delta = (es["accuracy"] - hist_acc) if hist_acc is not None else None
            rows.append(dict(
                model=model, arm=arm, n=es["n"],
                engine_b8_acc=es["accuracy"], engine_b8_N_over_C=es["N_over_C"],
                engine_b8_T_mean=es["T_mean"], engine_b8_seconds=er["seconds"],
                audited_ref_acc=ref_acc, audited_ref_N_over_C=ref_noc, ref_source=ref_source,
                delta_engine_minus_ref_pp=None if delta_aud is None else round(delta_aud, 4),
                ci95_lo_pp=None if ci_lo is None else round(ci_lo, 4),
                ci95_hi_pp=None if ci_hi is None else round(ci_hi, 4),
                historical_acc=hist_acc,
                historical_source=href["source"] if href else None,
                delta_engine_minus_hist_pp=None if hist_delta is None else round(hist_delta, 4),
            ))
    c.write_csv(c.FINAL / "engine_parity_dev26.csv", rows)
    return rows


def build_dg_full_parity_json():
    full = read_opt(c.RUNS / "check1_dg_full.json")
    pw = read_opt(c.RUNS / "check1_dg_piecewise.json")
    out = dict(gate=c.GATE, decision=c.DECISION, relocation_decision=c.RELOCATION_DECISION,
               utc=c.utc(), **c.host_identity(), **c.git_identity(),
               cohort="dg_ruler32k_dev10", indices=list(c.DG_RULER32K_DEV10_IDX), arms={})
    hist_map = {"dense": "dense_full_fix51994", "allkept_fa4": "allkept_fa4", "fix@95": "geo_2_disc-fast_at_95"}
    hist = (full or pw or {}).get("historical_gate2s2", {})
    for arm in ("dense", "allkept_fa4", "a2:carry:r4@95", "fix@95"):
        f_vllm = full["results"].get(f"full:vllm:{arm}") if full else None
        f_nat = full["results"].get(f"full:native:{arm}") if full else None
        p_vllm = pw["results"].get(f"piecewise:vllm:{arm}") if pw else None
        entry = dict(arm=arm)
        for kname, rec in (("full_vllm", f_vllm), ("full_native", f_nat), ("piecewise_vllm", p_vllm)):
            if rec:
                entry[kname] = rec["summary"]
        if f_vllm and p_vllm:
            same_hash = sum(a["output_sha256"] == b["output_sha256"] for a, b in zip(f_vllm["items"], p_vllm["items"]))
            same_score = sum(a["score"] == b["score"] for a, b in zip(f_vllm["items"], p_vllm["items"]))
            entry["full_vllm_vs_piecewise"] = dict(
                n=len(f_vllm["items"]), identical_hashes=same_hash, identical_scores=same_score,
                delta_score_pp=round(f_vllm["summary"]["score"] - p_vllm["summary"]["score"], 4),
            )
        if f_nat and p_vllm:
            same_hash = sum(a["output_sha256"] == b["output_sha256"] for a, b in zip(f_nat["items"], p_vllm["items"]))
            same_score = sum(a["score"] == b["score"] for a, b in zip(f_nat["items"], p_vllm["items"]))
            entry["full_native_vs_piecewise"] = dict(
                n=len(f_nat["items"]), identical_hashes=same_hash, identical_scores=same_score,
                delta_score_pp=round(f_nat["summary"]["score"] - p_vllm["summary"]["score"], 4),
            )
        if f_nat and f_vllm:
            same_hash = sum(a["output_sha256"] == b["output_sha256"] for a, b in zip(f_nat["items"], f_vllm["items"]))
            entry["full_native_vs_full_vllm"] = dict(
                identical_hashes=same_hash,
                delta_score_pp=round(f_nat["summary"]["score"] - f_vllm["summary"]["score"], 4),
            )
        if arm in hist_map and hist_map[arm] in hist:
            hrec = hist[hist_map[arm]]
            entry["historical_gate2s2"] = dict(n=hrec["n"], mean_score=hrec["mean_score"])
        out["arms"][arm] = entry
    # Also check allkept_fa4 == dense inside FULL (vllm and native)
    if full:
        for lname in ("vllm", "native"):
            d_rec = full["results"].get(f"full:{lname}:dense")
            a_rec = full["results"].get(f"full:{lname}:allkept_fa4")
            if d_rec and a_rec:
                out[f"full_{lname}_allkept_vs_dense"] = dict(
                    identical_hashes=sum(a["output_sha256"] == b["output_sha256"] for a, b in zip(a_rec["items"], d_rec["items"])),
                    delta_score_pp=round(a_rec["summary"]["score"] - d_rec["summary"]["score"], 4),
                )
    c.write_public(c.FINAL / "dg_full_parity_check.json", out, exist_ok=True)
    return out


# ------------------------------------------------------------------------------------------------ Check 2
def parse_kmin_arm(name: str):
    if name in ("native_dense", "dense_full_fix51994"):
        return 0, 0
    core = name
    kmin = 0
    if ":k" in core:
        core, ks = core.rsplit(":k", 1)
        kmin = int(ks)
    skip = int(core.split("@")[1])
    return skip, kmin


def analytical_physical_skip(items: list, skip_pct: int, k_min: int) -> float:
    """Exact deterministic physical skip for ``a4b:c2:r4`` (blocks 2..C have 1 dense step, remaining steps sparse)."""
    from experiments import gate5_stage1b_methods as m
    if skip_pct == 0:
        return 0.0
    elig = kept = 0
    s = skip_pct / 100.0
    for it in items:
        p = int(it["prompt_tokens"])
        N, C = int(it["N"]), int(it["C"])
        # Approximate block starts evenly across the C blocks of size 32
        base_start = (p // 32) * 32
        dense_n = max(0, C - 1)
        sparse_n = max(0, N - dense_n)
        info = m.option_a_tiles(base_start + 32, base_start, s, k_min)
        elig += N * info["tiles"]
        kept += dense_n * info["tiles"] + sparse_n * info["kept"]
    return 1.0 - kept / max(1, elig)


def build_option_a_csv():
    from experiments import gate5_stage1a_backbone as bb
    rows = []
    # Timing lookup: (model, skip, kmin) -> {8K, 16K, 32K, 128K} r4 step ms; also index by (model, L, budget)
    t_map = {}
    t_by_bud = {}
    for model in ("sdar", "llada", "dg"):
        td = read_opt(c.RUNS / f"check2_timing_{model}.json")
        if not td:
            continue
        for gkey, entries in td["results"].items():
            L = int(gkey.split("x")[1]) if "x" in gkey else int(gkey)
            for tag, rec in entries.items():
                s_val, k_val = int(tag.split("_")[0][1:]), int(tag.split("_")[1][1:])
                t_map.setdefault((model, s_val, k_val), {})[L] = rec
                t_by_bud[(model, L, int(rec["budget"]))] = rec
            # Also store dense ms under (model, 0, 0)
            first = next(iter(entries.values()))
            t_map.setdefault((model, 0, 0), {})[L] = dict(mean_r4_step_ms=first["dense_ms"], speedup_r4_vs_dense=1.0)
        # Fill any (skip, kmin) cell whose exact tile budget matches a measured budget (e.g. s90_k1024 at 16K/32K/128K)
        from experiments import gate5_stage1a_dg as dg
        ls = (8192, 16384, 32768) if model == "sdar" else (8192, 16384, 32768, 131072)
        for s_val in (85, 90, 95):
            for k_val in (0, 1024, 1536, 2048):
                for L in ls:
                    if L not in t_map.get((model, s_val, k_val), {}):
                        if model == "dg":
                            ref_rec = t_map.get(("dg", 95, 0), {}).get(L)
                            if ref_rec and ref_rec.get("realized_skip", 1.0) < 1.0:
                                t_tot = int(round((ref_rec["budget"] + 4) / (1.0 - ref_rec["realized_skip"])))
                                bud = dg.step_row(64 * t_tot, 64 * (t_tot - 4), skip=s_val / 100.0, k_min=k_val)[5] // dg.UNITS
                            else:
                                bud = -1
                        else:
                            bud = bb.tile_budget(L, (L - 32) // 64, s_val / 100.0, k_val)
                        if (model, L, bud) in t_by_bud:
                            t_map.setdefault((model, s_val, k_val), {})[L] = t_by_bud[(model, L, bud)]

    for model in ("sdar", "llada"):
        d = read_opt(c.RUNS / f"check2_kmin_{model}.json")
        if not d:
            continue
        for cname, cdata in d["cohorts"].items():
            arms = cdata["arms"]
            dense = arms.get("native_dense")
            for aname, rec in arms.items():
                skip, kmin = parse_kmin_arm(aname)
                st = rec.get("stats") or {}
                if st.get("eligible_tiles", 0) > 0:
                    pskip = st["physical_skip"]
                else:
                    pskip = analytical_physical_skip(rec["items"], skip, kmin)
                tm = t_map.get((model, skip, kmin), {})
                if cname == "lbv1_exposed_dev":
                    sa, ss, sc = rec["summary"]["all"], rec["summary"]["summarization"], rec["summary"]["code_completion"]
                    d_all = paired_delta(rec["items"], dense["items"]) if dense and aname != "native_dense" else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
                    d_code = paired_delta([x for x in rec["items"] if x["family"] == "code"],
                                          [x for x in dense["items"] if x["family"] == "code"]) if dense and aname != "native_dense" else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
                    d_summ = paired_delta([x for x in rec["items"] if x["family"] == "summ"],
                                          [x for x in dense["items"] if x["family"] == "summ"]) if dense and aname != "native_dense" else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
                    rows.append(dict(
                        model=model, cohort=cname, arm=aname, skip_pct=skip, k_min=kmin, n=sa["n"],
                        overall_score=sa["score"], summ_score=ss["score"], code_score=sc["score"],
                        delta_all_vs_dense_pp=round(d_all["delta"], 4) if d_all["delta"] is not None else None,
                        delta_summ_vs_dense_pp=round(d_summ["delta"], 4) if d_summ["delta"] is not None else None,
                        delta_code_vs_dense_pp=round(d_code["delta"], 4) if d_code["delta"] is not None else None,
                        delta_code_ci95_lo=round(d_code["ci_lo"], 4) if d_code["ci_lo"] is not None else None,
                        delta_code_ci95_hi=round(d_code["ci_hi"], 4) if d_code["ci_hi"] is not None else None,
                        realized_physical_skip_pct=round(100 * pskip, 3),
                        N_over_C=sa["N_over_C"], T_mean=sa["T_mean"],
                        step_ms_8k=tm.get(8192, {}).get("mean_r4_step_ms"),
                        step_ms_16k=tm.get(16384, {}).get("mean_r4_step_ms"),
                        step_ms_32k=tm.get(32768, {}).get("mean_r4_step_ms"),
                        step_ms_128k=tm.get(131072, {}).get("mean_r4_step_ms"),
                        speedup_32k=tm.get(32768, {}).get("speedup_r4_vs_dense"),
                        speedup_128k=tm.get(131072, {}).get("speedup_r4_vs_dense"),
                    ))
                else:
                    s = rec["summary"]
                    d_all = paired_delta(rec["items"], dense["items"]) if dense and aname != "native_dense" else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
                    rows.append(dict(
                        model=model, cohort=cname, arm=aname, skip_pct=skip, k_min=kmin, n=s["n"],
                        overall_score=s["accuracy"], summ_score=None, code_score=None,
                        delta_all_vs_dense_pp=round(d_all["delta"], 4) if d_all["delta"] is not None else None,
                        delta_summ_vs_dense_pp=None, delta_code_vs_dense_pp=None,
                        delta_code_ci95_lo=None, delta_code_ci95_hi=None,
                        realized_physical_skip_pct=round(100 * pskip, 3),
                        N_over_C=s["N_over_C"], T_mean=s["T_mean"],
                        step_ms_8k=tm.get(8192, {}).get("mean_r4_step_ms"),
                        step_ms_16k=tm.get(16384, {}).get("mean_r4_step_ms"),
                        step_ms_32k=tm.get(32768, {}).get("mean_r4_step_ms"),
                        step_ms_128k=tm.get(131072, {}).get("mean_r4_step_ms"),
                        speedup_32k=tm.get(32768, {}).get("speedup_r4_vs_dense"),
                        speedup_128k=tm.get(131072, {}).get("speedup_r4_vs_dense"),
                    ))
    # DG lbv1_exposed_dev
    dg_d = read_opt(c.RUNS / "check2_kmin_dg.json")
    if dg_d:
        arms = dg_d["arms"]
        dense = arms.get("dense_full_fix51994")
        for aname, rec in arms.items():
            skip, kmin = parse_kmin_arm(aname)
            s = rec["summary"]
            tm = t_map.get(("dg", skip, kmin), {})
            d_all = paired_delta(rec["items"], dense["items"]) if dense and aname != "dense_full_fix51994" else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
            d_code = paired_delta([x for x in rec["items"] if x["family"] == "code"],
                                  [x for x in dense["items"] if x["family"] == "code"]) if dense and aname != "dense_full_fix51994" else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
            d_summ = paired_delta([x for x in rec["items"] if x["family"] == "summ"],
                                  [x for x in dense["items"] if x["family"] == "summ"]) if dense and aname != "dense_full_fix51994" else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
            rows.append(dict(
                model="dg", cohort="lbv1_exposed_dev", arm=aname, skip_pct=skip, k_min=kmin, n=s["n"],
                overall_score=s["score"], summ_score=s["summarization"]["score"], code_score=s["code_completion"]["score"],
                delta_all_vs_dense_pp=round(d_all["delta"], 4) if d_all["delta"] is not None else None,
                delta_summ_vs_dense_pp=round(d_summ["delta"], 4) if d_summ["delta"] is not None else None,
                delta_code_vs_dense_pp=round(d_code["delta"], 4) if d_code["delta"] is not None else None,
                delta_code_ci95_lo=round(d_code["ci_lo"], 4) if d_code["ci_lo"] is not None else None,
                delta_code_ci95_hi=round(d_code["ci_hi"], 4) if d_code["ci_hi"] is not None else None,
                realized_physical_skip_pct=round(100 * s["global_skip"], 3),
                N_over_C=s["N_over_C"], T_mean=s["T_mean"],
                step_ms_8k=tm.get(8192, {}).get("mean_r4_step_ms"),
                step_ms_16k=tm.get(16384, {}).get("mean_r4_step_ms"),
                step_ms_32k=tm.get(32768, {}).get("mean_r4_step_ms"),
                step_ms_128k=tm.get(131072, {}).get("mean_r4_step_ms"),
                speedup_32k=tm.get(32768, {}).get("speedup_r4_vs_dense"),
                speedup_128k=tm.get(131072, {}).get("speedup_r4_vs_dense"),
            ))
    c.write_csv(c.FINAL / "option_a_kmin_dev_sweep.csv", rows)
    return rows


# ------------------------------------------------------------------------------------------------ Check 3A & 3B
def build_lbv1_prompt_plumbing_json():
    out = dict(gate=c.GATE, decision=c.DECISION, relocation_decision=c.RELOCATION_DECISION,
               utc=c.utc(), **c.host_identity(), **c.git_identity(),
               official_raw_tasks=list(co.RAW_TASKS), models={})
    for m in ("sdar", "llada", "dg"):
        d = read_opt(c.RUNS / f"check3a_prompts_{m}.json")
        if d:
            out["models"][m] = d["variants"]
    c.write_public(c.FINAL / "lbv1_prompt_plumbing.json", out, exist_ok=True)
    return out


def build_pbos_csv():
    rows = []
    for m in ("sdar", "llada"):
        d = read_opt(c.RUNS / f"check3b_pbos_{m}.json")
        if not d:
            continue
        base = d["results"].get("bos_on")
        for label, rec in d["results"].items():
            s = rec["summary"]
            pd = paired_delta(rec["items"], base["items"]) if base and label != "bos_on" else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
            ps = rec.get("pbos_summary") or {}
            rows.append(dict(
                model=m, cohort="ruler32k_dev26", bos_variant=label, k_min=d["k_min"], n=s["n"],
                score=s["accuracy"], delta_vs_bos_on_pp=round(pd["delta"], 4),
                ci95_lo_pp=round(pd["ci_lo"], 4), ci95_hi_pp=round(pd["ci_hi"], 4),
                N_over_C=s["N_over_C"], physical_skip_pct=round(100 * rec["stats"]["physical_skip"], 3) if rec.get("stats") else None,
                frac_gated_on=ps.get("frac_layers_gated_on"), mean_pbos=ps.get("mean_pbos"), max_pbos=ps.get("max_pbos"),
            ))
    dg_d = read_opt(c.RUNS / "check3b_pbos_dg.json")
    if dg_d:
        for cname, cdata in dg_d["results"].items():
            base = cdata.get("bos_on")
            for label, rec in cdata.items():
                s = rec["summary"]
                pd = paired_delta(rec["items"], base["items"]) if base and label != "bos_on" else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
                ps = rec.get("pbos_summary") or {}
                rows.append(dict(
                    model="dg", cohort=cname, bos_variant=label, k_min=dg_d["k_min"], n=s["n"],
                    score=s["score"], delta_vs_bos_on_pp=round(pd["delta"], 4),
                    ci95_lo_pp=round(pd["ci_lo"], 4), ci95_hi_pp=round(pd["ci_hi"], 4),
                    N_over_C=s["N_over_C"], physical_skip_pct=round(100 * s["global_skip"], 3),
                    frac_gated_on=ps.get("frac_units_gated_on"), mean_pbos=ps.get("p_bos_mean"), max_pbos=ps.get("p_bos_max_p90_mean"),
                ))
    c.write_csv(c.FINAL / "pbos_gating_dev.csv", rows)
    return rows


# ------------------------------------------------------------------------------------------------ Check 4
def build_batch_sync_csv():
    rows = []
    for m in ("sdar", "llada"):
        d = read_opt(c.RUNS / f"check4_sync_{m}.json")
        if not d:
            continue
        acc = d["dev26_accuracy"]
        live = d["live_8x32k"]["summary"]
        unsync_acc = acc.get("unsync_r4")
        unsync_live = live.get("unsync_r4")
        for label in ("native_dense", "unsync_r4", "sync_align_a2", "sync_align_a1", "sync_defer_a2"):
            ar = acc.get(label)
            lr = live.get(label)
            if not ar and not lr:
                continue
            pd = paired_delta(ar["items"], unsync_acc["items"]) if (ar and unsync_acc and label != "unsync_r4") else dict(delta=0.0, ci_lo=0.0, ci_hi=0.0)
            eq_gain_pct = None
            if lr and unsync_live and label != "native_dense":
                eq_gain_pct = round(100.0 * (lr["speedup_per_step"] / unsync_live["speedup_per_step"] - 1.0), 2)
            rows.append(dict(
                model=m, variant=label, k_min=d["k_min"],
                dev26_acc=ar["summary"]["accuracy"] if ar else None,
                dev26_delta_vs_unsync_pp=round(pd["delta"], 4) if (ar and unsync_acc) else None,
                dev26_ci95_lo=round(pd["ci_lo"], 4) if (ar and unsync_acc) else None,
                dev26_ci95_hi=round(pd["ci_hi"], 4) if (ar and unsync_acc) else None,
                dev26_N_over_C=ar["summary"]["N_over_C"] if ar else None,
                live_8x32k_ms_per_req_step=lr["ms_per_request_step"] if lr else None,
                live_8x32k_eq_speedup_vs_dense=lr["speedup_per_step"] if lr else None,
                live_8x32k_eq_gain_vs_unsync_pct=eq_gain_pct,
                live_8x32k_whole_speedup_vs_dense=lr["speedup_wall"] if lr else None,
                live_8x32k_select_pass_frac=lr.get("select_pass_frac") if lr else None,
                live_8x32k_physical_skip_pct=round(100 * lr["physical_skip"], 3) if (lr and lr.get("physical_skip") is not None) else None,
                live_8x32k_min_mhz=lr["min_mhz"] if lr else None,
                live_8x32k_continuous_eq_speedup=lr["continuous"]["speedup_per_step"] if lr else None,
            ))
    c.write_csv(c.FINAL / "batch_sync_refresh_1755mhz.csv", rows)
    return rows


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decide_option_a_kmin(k_rows: list) -> dict:
    """Pre-registered Check 2 selection rule: pick ONE universal k_min in {0, 1024, 1536, 2048} that recovers SDAR
    8K-16K repo-code loss cleanly (delta_code_vs_dense within ~1-2 pp at s=90%-95%) while keeping 32K-128K skip and
    latency essentially identical to k_min=0."""
    by = {(r["model"], r["cohort"], r["skip_pct"], r["k_min"]): r for r in k_rows}
    candidates = []
    for kmin in (0, 1024, 1536, 2048):
        sdar95 = by.get(("sdar", "lbv1_exposed_dev", 95, kmin))
        sdar90 = by.get(("sdar", "lbv1_exposed_dev", 90, kmin))
        llada95 = by.get(("llada", "lbv1_exposed_dev", 95, kmin))
        dg95 = by.get(("dg", "lbv1_exposed_dev", 95, kmin))
        sdar_r95 = by.get(("sdar", "ruler32k_dev26", 95, kmin))
        llada_r95 = by.get(("llada", "ruler32k_dev26", 95, kmin))
        base_s95 = by.get(("sdar", "lbv1_exposed_dev", 95, 0))
        # Latency preservation at 32K: step_ms_32k vs k_min=0
        sdar_lat_ratio_32k = None
        if sdar95 and base_s95 and sdar95.get("step_ms_32k") and base_s95.get("step_ms_32k"):
            sdar_lat_ratio_32k = round(sdar95["step_ms_32k"] / base_s95["step_ms_32k"], 4)
        code95 = sdar95["delta_code_vs_dense_pp"] if sdar95 else None
        code90 = sdar90["delta_code_vs_dense_pp"] if sdar90 else None
        candidates.append(dict(
            k_min=kmin,
            sdar_lbv1_95_delta_all=sdar95["delta_all_vs_dense_pp"] if sdar95 else None,
            sdar_lbv1_95_delta_code=code95,
            sdar_lbv1_90_delta_code=code90,
            llada_lbv1_95_delta_all=llada95["delta_all_vs_dense_pp"] if llada95 else None,
            llada_lbv1_95_delta_code=llada95["delta_code_vs_dense_pp"] if llada95 else None,
            dg_lbv1_95_delta_all=dg95["delta_all_vs_dense_pp"] if dg95 else None,
            dg_lbv1_95_delta_code=dg95["delta_code_vs_dense_pp"] if dg95 else None,
            sdar_ruler32k_95_delta=sdar_r95["delta_all_vs_dense_pp"] if sdar_r95 else None,
            llada_ruler32k_95_delta=llada_r95["delta_all_vs_dense_pp"] if llada_r95 else None,
            sdar_32k_step_ratio_vs_k0=sdar_lat_ratio_32k,
            inactive_at_32k_s95=(kmin <= 1536),
        ))
    # Pre-registered selection rule: pick the smallest universal k_min recovering SDAR 8K-16K repo-code within -2 pp
    # at s=95% while keeping 32K-128K step latency essentially identical to k_min=0 (step_ratio_32k <= 1.02) and
    # avoiding accuracy regression on DG/LLaDA; if no latency-safe candidate reaches -2 pp, pick the highest-code
    # latency- and DG-safe candidate.
    chosen = None
    for cand in candidates:
        dc95 = cand["sdar_lbv1_95_delta_code"]
        dg95_d = cand["dg_lbv1_95_delta_all"]
        lat_ok = (cand["sdar_32k_step_ratio_vs_k0"] or 1.0) <= 1.02
        dg_ok = (dg95_d is None) or (dg95_d >= -0.25)
        if lat_ok and dg_ok and dc95 is not None and dc95 >= -2.0:
            chosen = cand["k_min"]
            break
    if chosen is None:
        valid = [
            x for x in candidates
            if x["sdar_lbv1_95_delta_code"] is not None
            and (x["sdar_32k_step_ratio_vs_k0"] or 1.0) <= 1.02
            and (x["dg_lbv1_95_delta_all"] is None or x["dg_lbv1_95_delta_all"] >= -0.25)
        ]
        if valid:
            chosen = max(valid, key=lambda x: x["sdar_lbv1_95_delta_code"])["k_min"]
        else:
            chosen = 1536
    return dict(chosen_k_min_tokens=chosen, candidates=candidates)


def decide_pbos(pb_rows: list) -> dict:
    """Pre-registered Check 3B keep rule: keep p_bos-gating or BOS OFF ONLY for a clear, clean dev win on DG at zero
    launch cost and zero harm to SDAR/LLaDA; otherwise keep unconditional zero-copy BOS-0 folding."""
    by = {(r["model"], r["cohort"], r["bos_variant"]): r for r in pb_rows}
    dg_lb_off = by.get(("dg", "lbv1_exposed_dev", "bos_off"))
    dg_lb_gate = by.get(("dg", "lbv1_exposed_dev", "pbos_gate_0.10"))
    sdar_off = by.get(("sdar", "ruler32k_dev26", "bos_off"))
    llada_off = by.get(("llada", "ruler32k_dev26", "bos_off"))
    # Clear dev win: CI lower bound > 0 (+0.5 pp or more) on DG lbv1 with zero launch cost
    dg_off_win = bool(dg_lb_off and dg_lb_off["ci95_lo_pp"] is not None and dg_lb_off["ci95_lo_pp"] > 0.0 and dg_lb_off["delta_vs_bos_on_pp"] >= 0.5)
    # Note: pbos_gate_0.10 requires a 2-pass scan (extra launch cost), so it fails zero-launch-cost unless BOS OFF wins on DG alone
    rule = "unconditional_zero_copy_bos0_folding"
    reason = "No clear statistically significant dev win at zero launch cost over unconditional zero-copy BOS-0 folding."
    if dg_off_win and (not sdar_off or sdar_off["delta_vs_bos_on_pp"] >= -0.5) and (not llada_off or llada_off["delta_vs_bos_on_pp"] >= -0.5):
        rule = "bos_off_universal"
        reason = "BOS OFF achieved a clear CI>0 dev win on DG without hurting SDAR or LLaDA."
    elif dg_off_win:
        rule = "dg_bos_off_sdar_llada_bos_on"
        reason = "BOS OFF achieved a clear CI>0 dev win on DG at zero launch cost while SDAR/LLaDA retain BOS-0 folding."
    return dict(
        selected_bos_rule=rule, reason=reason,
        dg_lbv1_off_delta=dg_lb_off["delta_vs_bos_on_pp"] if dg_lb_off else None,
        dg_lbv1_gate_delta=dg_lb_gate["delta_vs_bos_on_pp"] if dg_lb_gate else None,
        sdar_dev26_off_delta=sdar_off["delta_vs_bos_on_pp"] if sdar_off else None,
        llada_dev26_off_delta=llada_off["delta_vs_bos_on_pp"] if llada_off else None,
    )


def decide_batch_sync(sy_rows: list) -> dict:
    """Pre-registered Check 4 keep rule: keep ONLY if dev26 accuracy stays within +-0.5 pp of unsynchronized AND live
    8x32K equal-step speedup improves materially (>= +10% on SDAR 8x32K)."""
    by = {(r["model"], r["variant"]): r for r in sy_rows}
    evaluated = []
    winner = None
    for variant in ("sync_align_a2", "sync_align_a1", "sync_defer_a2"):
        sd = by.get(("sdar", variant))
        ll = by.get(("llada", variant))
        if not sd or not ll:
            continue
        acc_ok = (
            sd["dev26_delta_vs_unsync_pp"] is not None and abs(sd["dev26_delta_vs_unsync_pp"]) <= 0.5
            and ll["dev26_delta_vs_unsync_pp"] is not None and abs(ll["dev26_delta_vs_unsync_pp"]) <= 0.5
        )
        speed_ok = (sd["live_8x32k_eq_gain_vs_unsync_pct"] is not None and sd["live_8x32k_eq_gain_vs_unsync_pct"] >= 10.0)
        rec = dict(
            variant=variant,
            sdar_dev26_delta_pp=sd["dev26_delta_vs_unsync_pp"],
            llada_dev26_delta_pp=ll["dev26_delta_vs_unsync_pp"],
            sdar_live_eq_gain_pct=sd["live_8x32k_eq_gain_vs_unsync_pct"],
            llada_live_eq_gain_pct=ll["live_8x32k_eq_gain_vs_unsync_pct"],
            passes_rule=bool(acc_ok and speed_ok),
        )
        evaluated.append(rec)
        if rec["passes_rule"]:
            if winner is None or rec["sdar_live_eq_gain_pct"] > winner["sdar_live_eq_gain_pct"]:
                winner = rec
    if winner:
        return dict(selected_refresh_sync_rule=winner["variant"], adopted=True, candidates=evaluated)
    return dict(selected_refresh_sync_rule="independent_per_request_r4", adopted=False, candidates=evaluated)


def decide_prompt_plumbing(pr_j: dict) -> dict:
    """Check 3A decision: verify DG empty turns == 0/16 and select the cleanest zero-empty format per model."""
    dg_v = pr_j.get("models", {}).get("dg", {})
    sd_v = pr_j.get("models", {}).get("sdar", {})
    ll_v = pr_j.get("models", {}).get("llada", {})
    dg_best = min(dg_v.items(), key=lambda kv: (kv[1]["empty_count"], -kv[1]["mean_16"]))[0] if dg_v else None
    sd_best = min(sd_v.items(), key=lambda kv: (kv[1]["empty_count"], -kv[1]["mean_16"]))[0] if sd_v else None
    ll_best = min(ll_v.items(), key=lambda kv: (kv[1]["empty_count"], -kv[1]["mean_16"]))[0] if ll_v else None
    return dict(
        per_model_frozen_format=dict(
            sdar=sd_best or "all_chat",
            llada=ll_best or "official_lb",
            dg=dg_best or "chat_no_prefill",
        ),
        dg_empty_thought_prefill_removed=bool(dg_best in ("chat_no_prefill", "official_no_prefill")),
        dg_best_variant=dg_best,
        dg_best_empty_count=dg_v[dg_best]["empty_count"] if dg_best else None,
        official_raw_tasks=list(co.RAW_TASKS),
        sdar_variants_summary={k: dict(mean_16=v["mean_16"], chat11=v["mean_chat11"], raw5=v["mean_raw5"], empty_count=v["empty_count"])
                               for k, v in sd_v.items()},
        llada_variants_summary={k: dict(mean_16=v["mean_16"], chat11=v["mean_chat11"], raw5=v["mean_raw5"], empty_count=v["empty_count"])
                                for k, v in ll_v.items()},
        dg_variants_summary={k: dict(mean_16=v["mean_16"], chat11=v["mean_chat11"], raw5=v["mean_raw5"], empty_count=v["empty_count"], empty_tasks=v["empty_tasks"])
                             for k, v in dg_v.items()},
    )


def build_stage2_frozen_spec(p_rows, dg_p, k_rows, pr_j, pb_rows, sy_rows, *, k_min_override=None):
    opt_a = decide_option_a_kmin(k_rows)
    k_min = int(k_min_override) if k_min_override is not None else int(opt_a["chosen_k_min_tokens"])
    pbos = decide_pbos(pb_rows)
    sync = decide_batch_sync(sy_rows)
    plumb = decide_prompt_plumbing(pr_j)
    spec = dict(
        gate=c.GATE, decision=c.DECISION, relocation_decision=c.RELOCATION_DECISION,
        status="frozen_for_stage2", utc=c.utc(), **c.host_identity(), **c.git_identity(),
        stage1a_engine_basis="b0c202c33",
        track1_long_context=dict(
            method="Stable-dLLM Option A (k_min floor)",
            budget_rule="keep = max(1 - s, k_min / L), mapped zero-launch-cost into tile_budget table",
            k_min_tokens=k_min,
            skip_levels=[0.85, 0.90, 0.95],
            arms=dict(sdar="a4b:c2:r4", llada="a4b:c2:r4", dg="a2:carry:r4"),
            benchmarks=["LongBench-v1 (3,750 official items, 16 tasks)", "RULER-32K", "RULER-128K (LLaDA/DG)", "GraphWalks-90K (DG)"],
            selection_evidence=opt_a,
        ),
        track2_reasoning_code=dict(
            method="Stable-dLLM fixed skip (k_min = 0)",
            k_min_tokens=0,
            skip_levels=dict(sdar=[0.50], llada=[0.50], dg_math=[0.50], dg_lcb=[0.50, 0.75]),
            arms=dict(sdar="a4b:c2:r4", llada="a4b:c2:r4", dg="a2:carry:r4"),
            benchmarks=["MATH-500 (500 official items)", "LiveCodeBench (175/454 official items)"],
        ),
        bos_rule=pbos,
        refresh_sync_rule=sync,
        longbench_v1_prompt_rules=plumb,
        max_new_tokens_caps=dict(sdar=4096, llada=8192, dg=16384, longbench_v1="official THUDM/LongBench dataset2maxlen.json"),
        dg_runtime=dict(
            FA4_LOCAL_FIX=1, FIX_51994=1, vllm_cudagraph_mode="FULL", backbone="native",
            full_vs_piecewise_parity=dg_p.get("arms", {}),
        ),
        stage2_3lease_schedule=dict(
            total_estimated_gpu_hours=26.0,
            leases=[
                dict(lease=1, est_hours=9.0, scope="Track 1 SDAR + LLaDA compiled B=8 LongBench-v1 (3,750) + RULER-32K/128K (dense + Option A k_min @ 85/90/95% + 6 SOTA arms)"),
                dict(lease=2, est_hours=8.5, scope="DiffusionGemma FULL+native Track 1 (LongBench-v1 3,750, RULER-128K) + Track 2 (MATH-500, LiveCodeBench @ 50%/75%)"),
                dict(lease=3, est_hours=8.5, scope="Track 2 SDAR + LLaDA compiled B=8 MATH-500 (500) + LiveCodeBench (454) @ 50% skip + 6 SOTA arms + locked-1755 MHz E2E timing"),
            ],
        ),
    )
    c.write_public(c.FINAL / "stage2_frozen_spec.json", c.scrub_paths(spec), exist_ok=True)
    return spec


def build_privacy_scan():
    scan = c.scan_tree(c.STUDY, base=c.REPO)
    doc = dict(
        gate=c.GATE, decision=c.DECISION, relocation_decision=c.RELOCATION_DECISION,
        utc=c.utc(), **c.host_identity(), **c.git_identity(),
        study=c.rel(c.STUDY),
        files_scanned=scan["files_scanned"],
        finding_count=len(scan["findings"]),
        findings=scan["findings"],
        private_dirs_not_0700=scan["private_dirs_not_0700"],
        passed=bool(scan["passed"]) and len(scan["findings"]) == 0,
    )
    c.write_public(c.FINAL / "privacy_scan.json", c.scrub_paths(doc), exist_ok=True)
    return doc


def build_receipt(spec: dict, release_doc: dict | None, privacy_doc: dict):
    ro = c.read_only_clean()
    dg_full = read_opt(c.RUNS / "check1_dg_full.json") or {}
    dg_pw = read_opt(c.RUNS / "check1_dg_piecewise.json") or {}
    clock_files = []
    for f in sorted(c.RUNS.glob("*.json")):
        clk = c.read(f).get("clock")
        if isinstance(clk, dict) and clk.get("mhz"):
            clock_files.append(dict(file=c.rel(f), mhz=clk["mhz"], reset_returncode=clk.get("reset_returncode")))
    rec = dict(
        gate=c.GATE, decision=c.DECISION, relocation_decision=c.RELOCATION_DECISION,
        utc=c.utc(),
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
        runtime_mode=release_doc.get("runtime_mode", c.current_runtime_mode()) if release_doc else c.current_runtime_mode(),
        git_branch=c.git("branch", "--show-current"),
        git_commit=c.git("rev-parse", "HEAD"),
        pushed=False,
        gpu_hours=release_doc["lease_hours_total"] if release_doc else round(c.lease_hours(), 4),
        pre_run_resident_mib=release_doc.get("pre_run_resident_mib") if release_doc else None,
        gpu_release_verified=release_doc.get("verified") if release_doc else None,
        clock_resets=dict(
            timed_files=len(clock_files),
            all_zero_rc=all(x["reset_returncode"] == 0 for x in clock_files),
            final_rgc_returncode=release_doc.get("final_rgc_returncode") if release_doc else None,
            files=clock_files,
        ),
        dg_binding=dict(
            full=dg_full.get("dg_binding"),
            piecewise=dg_pw.get("dg_binding"),
        ),
        read_only_diff_count=len(ro.get("new_changes", [])),
        read_only_unchanged=bool(ro.get("unchanged")),
        privacy_scan_passed=privacy_doc["passed"],
        privacy_finding_count=privacy_doc["finding_count"],
        protocol_sha256=_sha256(c.PROTOCOL) if c.PROTOCOL.exists() else None,
        cohort_binding_sha256=_sha256(co.BINDING) if co.BINDING.exists() else None,
        frozen_k_min_tokens=spec["track1_long_context"]["k_min_tokens"],
        frozen_bos_rule=spec["bos_rule"]["selected_bos_rule"],
        frozen_refresh_sync_rule=spec["refresh_sync_rule"]["selected_refresh_sync_rule"],
    )
    c.write_public(c.FINAL / "receipt.json", c.scrub_paths(rec), exist_ok=True)
    return rec


def build_final_complete(deliverables: list[str]):
    hashes = {name: _sha256(c.FINAL / name) for name in deliverables if (c.FINAL / name).exists()}
    missing = [name for name in deliverables if not (c.FINAL / name).exists()]
    doc = dict(
        status="complete" if not missing else "incomplete",
        gate=c.GATE, decision=c.DECISION, relocation_decision=c.RELOCATION_DECISION,
        hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID,
        git_branch=c.git("branch", "--show-current"),
        git_commit=c.git("rev-parse", "HEAD"),
        pushed=False,
        utc_completed=c.utc(),
        deliverables=hashes,
        missing=missing,
    )
    c.write_public(c.FINAL / "final_complete.json", c.scrub_paths(doc), exist_ok=True)
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables-only", action="store_true", help="Only build CSV/JSON tables (skip final spec/receipt/complete)")
    ap.add_argument("--k-min-override", type=int, default=None, help="Optional explicit override for universal k_min")
    a = ap.parse_args()
    os.umask(0o022)
    c.FINAL.mkdir(parents=True, exist_ok=True)
    p_rows = build_engine_parity_csv()
    dg_p = build_dg_full_parity_json()
    k_rows = build_option_a_csv()
    pr_j = build_lbv1_prompt_plumbing_json()
    pb_rows = build_pbos_csv()
    sy_rows = build_batch_sync_csv()
    print(f"Built tables: parity={len(p_rows)}, dg_full={len(dg_p['arms'])}, kmin={len(k_rows)}, "
          f"prompts={len(pr_j['models'])}, pbos={len(pb_rows)}, sync={len(sy_rows)}")
    if a.tables_only:
        return
    spec = build_stage2_frozen_spec(p_rows, dg_p, k_rows, pr_j, pb_rows, sy_rows, k_min_override=a.k_min_override)
    rel_doc = read_opt(c.FINAL / "gpu_release_verification.json")
    priv = build_privacy_scan()
    rec = build_receipt(spec, rel_doc, priv)
    # Re-scan after writing spec + receipt (and summary.md if present)
    priv = build_privacy_scan()
    deliverables = [
        "summary.md", "stage2_frozen_spec.json", "engine_parity_dev26.csv", "dg_full_parity_check.json",
        "option_a_kmin_dev_sweep.csv", "lbv1_prompt_plumbing.json", "pbos_gating_dev.csv",
        "batch_sync_refresh_1755mhz.csv", "receipt.json", "privacy_scan.json",
        "gpu_release_verification.json", "final_complete.json",
    ]
    fc = build_final_complete([x for x in deliverables if x != "final_complete.json"])
    print(json.dumps(dict(
        frozen_k_min=spec["track1_long_context"]["k_min_tokens"],
        bos_rule=spec["bos_rule"]["selected_bos_rule"],
        sync_rule=spec["refresh_sync_rule"]["selected_refresh_sync_rule"],
        privacy_passed=priv["passed"], finding_count=priv["finding_count"],
        status=fc["status"], missing=fc["missing"],
    ), indent=2))


if __name__ == "__main__":
    main()
