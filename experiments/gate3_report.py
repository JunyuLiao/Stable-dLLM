"""Gate 3 Stage 4 closeout (CPU, after the GPU is released): sanitized deliverables, mechanical C1-C5 GO/NO-GO.

``closeout`` (GPU host, end of the lease): resets SM clocks (``-rgc``) and records ``clock_reset.json``; releases the
lease through ``scripts/gpu_reservation.py release`` and records ``gpu_release_verification.json``.
``report``: aggregates the stage outputs into ``final_report/attempt001/`` and runs the raw privacy scan.
"""
import argparse
import csv
import json
import math
import random
import shutil
import subprocess
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate3_common as g3  # noqa: E402

S2 = g3.STUDY / "stage2_dg/attempt001"
S3 = g3.STUDY / "stage3_e2e/attempt001"
FINAL = g3.STUDY / "final_report/attempt001"
STAGE0 = dict(code="31d1e8e33", docs_report="d3c12c23a")
THRESH = dict(dg_held_speedup=1.15, dg_128k_vs_dense=0.30,
              sdar={"4x32768": 1.28, "8x32768": 1.48, "4x65536": 1.50},
              llada={"8x65536": 1.20, "4x131072": 1.28})


def read(p):
    return json.loads(Path(p).read_text())


def csv_rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def boot_ratio(num, den, reps=4000, seed=7):
    """Item-paired bootstrap of sum(num) / sum(den) (items resampled jointly)."""
    n = len(num)
    rng = random.Random(seed)
    point = sum(num) / sum(den)
    xs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(den[i] for i in idx)
        if d > 0:
            xs.append(sum(num[i] for i in idx) / d)
    xs.sort()
    return dict(ratio=point, ci_lo=xs[int(0.025 * len(xs))], ci_hi=xs[int(0.975 * len(xs)) - 1], items=n)


# ----------------------------------------------------------------------------- DG serving
def dg_serving():
    recs = []
    for d in ("serve_full", "serve_piecewise"):
        p = S2 / d / "serving.json"
        if p.exists():
            doc = read(p)
            for r in doc["records"]:
                recs.append(dict(r, process=d, mode=doc["mode"]))
    clean = [r for r in recs if r["phase"] == "clean"]
    audit = {(r["panel"], r["arm"], r["id"]): r for r in recs if r["phase"] == "audit"}
    rows, by = [], {}
    for r in clean:
        by.setdefault((r["panel"], r["arm"]), {})[r["id"]] = r
    for (panel, arm), items in sorted(by.items()):
        ids = sorted(items)
        W = [items[i]["clean_W_seconds"] for i in ids]
        S = [items[i]["S_clean_seconds"] for i in ids]
        N = [items[i]["counts"]["N"] for i in ids]
        C = [items[i]["counts"]["C"] for i in ids]
        T = [items[i]["T"] for i in ids]
        row = dict(panel=panel, arm=arm, mode=items[ids[0]]["mode"], items=len(ids), ids="/".join(ids),
                   W_sum_s=sum(W), S_sum_s=sum(S), N_sum=sum(N), C_sum=sum(C), T_sum=sum(T),
                   S_per_N_ms=1e3 * sum(S) / sum(N), N_per_C=sum(N) / sum(C), W_per_item="/".join(f"{x:.2f}" for x in W),
                   N_per_item="/".join(map(str, N)), T_per_item="/".join(map(str, T)),
                   captures_inside=sum(items[i]["captures_inside"] for i in ids),
                   compiles_inside=sum(items[i]["compiles_inside"] for i in ids),
                   discarded_compiling_replays=sum(items[i]["discarded_compiling_replays"] for i in ids),
                   denoise_hook_calls=sum(items[i].get("hook_calls", {}).get("denoise", 0) for i in ids))
        aud = [audit.get((panel, arm, i)) for i in ids]
        if all(a is not None for a in aud):
            al = [a.get("allocation", {}) for a in aud]
            row["audit_replays_clean"] = all(a["output_sha256"] == items[i]["output_sha256"] for a, i in zip(aud, ids))
            g = [x.get("global", {}) for x in al]
            if all(isinstance(x, dict) and "eligible" in x for x in g):
                el, kp = sum(x["eligible"] for x in g), sum(x["kept"] for x in g)
                row.update(global_eligible_tiles=el, global_kept_tiles=kp, global_skipped_frac=1 - kp / max(el, 1))
        rows.append(row)
    # comparisons (item-paired bootstrap over the panel's items)
    comps = []
    refs = {"gw45k": {"primal_b64": "em2b_b128", "primal_b128": "em2b_b128"},
            "gw90k": {"primal_b64": "em2b_b128", "primal_b128": "em2b_b256"}}
    for panel, pairs in refs.items():
        for arm, em in pairs.items():
            for ref in ("dense_full_fix51994", "dense_piecewise", em, "allkept_fa4"):
                a, b = by.get((panel, arm)), by.get((panel, ref))
                if not a or not b:
                    continue
                ids = sorted(set(a) & set(b))
                W = boot_ratio([a[i]["clean_W_seconds"] for i in ids], [b[i]["clean_W_seconds"] for i in ids])
                SN_a = [a[i]["S_clean_seconds"] for i in ids], [a[i]["counts"]["N"] for i in ids]
                SN_b = [b[i]["S_clean_seconds"] for i in ids], [b[i]["counts"]["N"] for i in ids]
                sn = (sum(SN_a[0]) / sum(SN_a[1])) / (sum(SN_b[0]) / sum(SN_b[1]))
                # bootstrap of the S/N ratio (items resampled jointly)
                rng = random.Random(11)
                xs = []
                for _ in range(4000):
                    idx = [rng.randrange(len(ids)) for _ in ids]
                    xs.append((sum(SN_a[0][k] for k in idx) / sum(SN_a[1][k] for k in idx)) /
                              (sum(SN_b[0][k] for k in idx) / sum(SN_b[1][k] for k in idx)))
                xs.sort()
                comps.append(dict(panel=panel, arm=arm, reference=ref, items=len(ids), W_ratio=W["ratio"],
                                  W_ci_lo=W["ci_lo"], W_ci_hi=W["ci_hi"], S_per_N_ratio=sn,
                                  S_per_N_ci_lo=xs[100], S_per_N_ci_hi=xs[3899],
                                  N_ratio=sum(SN_a[1]) / sum(SN_b[1]),
                                  beats_W=W["ratio"] < 1.0, beats_S_per_N=sn < 1.0))
    return rows, comps, recs


G113_LEAF = REPO / "results/gate1_13_principled_alloc_fast_lse_20261208/stage3_full_verify/attempt001/" \
                   "dg_graphwalks45k_64/geo_2_disc-fast"


def trajectory_checks(recs):
    """Output-hash replays: live Primal B=64 GW-45K vs the Gate 1.13 recorded full-verify outputs (legacy consumer +
    frozen selector); dense FULL == dense PIECEWISE == all-kept; GW-90K dense FULL vs the exposed pilot."""
    clean = {(r["panel"], r["arm"], r["id"]): r for r in recs if r["phase"] == "clean"}
    g113 = {}
    for f in G113_LEAF.glob("gw-*_clean.json"):
        r = read(f)
        g113[f.name.split("_clean")[0]] = r
    prim = [(k[2], v["output_sha256"] == g113[k[2]]["output_sha256"] and v["counts"]["N"] == g113[k[2]]["counts"]["N"])
            for k, v in clean.items() if k[0] == "gw45k" and k[1] == "primal_b64" and k[2] in g113]
    ids45 = sorted({k[2] for k in clean if k[0] == "gw45k"})
    dense_eq = [(i, len({clean[("gw45k", a, i)]["output_sha256"] for a in ("dense_full_fix51994", "dense_piecewise",
                                                                             "allkept_fa4")}) == 1) for i in ids45]
    pilot = [(k[2], v.get("replays_pilot_dense")) for k, v in clean.items()
             if k[0] == "gw90k" and k[1] == "dense_full_fix51994"]
    return dict(primal_b64_vs_gate1_13=dict(equal=sum(x for _, x in prim), items=len(prim)),
                dense_full_eq_piecewise_eq_allkept=dict(equal=sum(x for _, x in dense_eq), items=len(dense_eq)),
                gw90k_dense_full_replays_pilot=dict(equal=sum(bool(x) for _, x in pilot), items=len(pilot)),
                source_gate1_13=str(G113_LEAF.relative_to(REPO)))


# ----------------------------------------------------------------------------- criteria
def criteria(ctx):
    c = {}
    # C1
    sel = read(g3.S1 / "selector_adoption.json")
    lse = read(g3.S1 / "lse" / "gate3_fast_lse_adoption.json")
    git_ok = all(subprocess.run(["git", "cat-file", "-e", h], cwd=REPO).returncode == 0 for h in STAGE0.values())
    frozen = g3.read_only_clean()
    par = ctx["e2e_parity"]
    dgp = ctx["dg_parity"]
    pin = ctx["sdar_pin"]
    caps = ctx["timed_captures"]
    hyg = ctx["llada_pinned_drift"]
    c1 = dict(stage0_commits_present=git_ok, frozen_and_supervisor_unchanged=frozen["unchanged"],
              keep_map_mismatches=sel["keep_map_mismatches_total"],
              fast_lse_bitwise=bool(lse["unseen_bitwise_equal"] and lse["zero_spills"] and lse["unseen_recompiles"] == 0
                                    and lse["numerics"] == dict(split=0, deg=3) and all(
                                        g["exact_configs"] == g["configs"] for k, g in lse["best_per_geometry"].items()
                                        if k.startswith("kv8_"))),
              e2e_parity_llada=par.get("llada", {}).get("pass"), e2e_parity_sdar=par.get("sdar", {}).get("pass"),
              dg_parity=dgp["pass"], sdar_rmsnorm_pin_everywhere=pin, timed_captures_compiles=caps,
              llada_pinned_drift=hyg)
    c1["pass"] = bool(git_ok and frozen["unchanged"] and sel["keep_map_mismatches_total"] == 0 and c1["fast_lse_bitwise"]
                      and c1["e2e_parity_llada"] and c1["e2e_parity_sdar"] and c1["dg_parity"] and pin and caps == 0
                      and hyg is not None and hyg <= 0.005)
    c["C1"] = c1
    # C2
    b = ctx["dg_bench"]
    held = min(s["held_speedup_vs_legacy"]["ratio"] for s in b["states"])
    allocs = ctx["dg_held_allocs"]
    comps = ctx["dg_comps"]

    def win(panel, arm, ref):
        x = [r for r in comps if r["panel"] == panel and r["arm"] == arm and r["reference"] == ref]
        return bool(x and x[0]["beats_W"] and x[0]["beats_S_per_N"])
    need = [("gw45k", "primal_b64", "dense_full_fix51994"), ("gw45k", "primal_b64", "em2b_b128"),
            ("gw90k", "primal_b64", "dense_full_fix51994"), ("gw90k", "primal_b64", "em2b_b128"),
            ("gw90k", "primal_b128", "dense_full_fix51994"), ("gw90k", "primal_b128", "em2b_b256")]
    wins = {f"{p}:{a}_vs_{r}": win(p, a, r) for p, a, r in need}
    r128 = [r for r in ctx["dg_attn_rows"] if r["state"].startswith("planted_131072") and r["arm"] == "resident_amortized"]
    a128 = dict(vs_dense_max=max(float(r["ratio_vs_dense"]) for r in r128),
                vs_em2b_ci_hi_max=max(float(r["em_ci_hi"]) for r in r128)) if r128 else {}
    c2 = dict(held_speedup_min=held, held_allocations=allocs, e2e_wins=wins, attention_128k=a128,
              rule="W: pooled sum ratio < 1; S/N: pooled sum(S) / sum(N) ratio < 1 (item-paired bootstrap CIs reported)")
    c2["pass"] = bool(held >= THRESH["dg_held_speedup"] and allocs == 0 and all(wins.values()) and a128
                      and a128["vs_dense_max"] <= THRESH["dg_128k_vs_dense"] and a128["vs_em2b_ci_hi_max"] < 1.0)
    c["C2"] = c2
    # C3 / C4 (amortized full-stack step)
    def step(model, cfg, arm):
        x = [r for r in ctx[f"{model}_rows"] if r["config"].startswith(cfg) and r["arm"] == arm]
        return x[0] if x else None
    sd = {}
    for cfg, th in THRESH["sdar"].items():
        r = step("sdar", cfg, "primal@95")
        sd[cfg] = dict(speedup=float(r["speedup_vs_dense"]) if r else None, need=th,
                       ok=bool(r and float(r["speedup_vs_dense"]) >= th))
    em = {}
    for b_ in (1, 4, 8):
        r = step("sdar", f"{b_}x32", "primal@95")
        em[b_] = dict(ratio=float(r["ratio_vs_em2b"]) if r else None, ci_hi=float(r["em2b_ci_hi"]) if r else None,
                      ok=bool(r and float(r["em2b_ci_hi"]) < 1.0))
    c["C3"] = dict(vs_split_dense=sd, vs_em2b=em, metric="amortized full-stack CUDA-graphed step",
                   pass_=all(v["ok"] for v in sd.values()) and all(v["ok"] for v in em.values()))
    ll = {}
    for cfg, th in THRESH["llada"].items():
        r = step("llada", cfg, "primal@95")
        ll[cfg] = dict(speedup=float(r["speedup_vs_dense"]) if r else None, need=th,
                       em2b_ci_hi=float(r["em2b_ci_hi"]) if r else None,
                       ok=bool(r and float(r["speedup_vs_dense"]) >= th and float(r["em2b_ci_hi"]) < 1.0))
    rg = {}
    for r in ctx["ragged_rows"]:
        if r["arm"] in ("primal@95_fallback_amortized",):
            rg[r["config"]] = dict(ratio=float(r["ratio_vs_ragged_dense"]), ci_hi=float(r["ci_hi"]),
                                   ok=float(r["ci_hi"]) < 1.0)
    cross = ctx["crossover_lengths"]
    c4 = dict(llada=ll, ragged=rg, crossover_lengths=cross, metric="amortized full-stack step (LLaDA); attention "
                                                                   "module (ragged)")
    c4["pass_"] = bool(all(v["ok"] for v in ll.values()) and rg and all(v["ok"] for v in rg.values())
                       and {4096, 131072} <= set(cross.get("llada", [])))
    c["C4"] = c4
    for k in ("C3", "C4"):
        c[k]["pass"] = c[k].pop("pass_")
    # C5
    rel = ctx["release"]
    c5 = dict(gpu_hours=rel.get("gpu_hours"), clocks_reset=ctx["clock_reset_ok"], released=rel.get("status") == "verified",
              privacy_findings=len(ctx["privacy"]["findings"]), private_dirs_not_0700=ctx["privacy"]["private_dirs_not_0700"],
              sealed_reserves_untouched=ctx["sealed"])
    c5["pass"] = bool(rel.get("gpu_hours", 99) < g3.HARD_CAP_HOURS and ctx["clock_reset_ok"] and c5["released"]
                      and c5["privacy_findings"] == 0 and not c5["private_dirs_not_0700"] and ctx["sealed"])
    c["C5"] = c5
    return c


def _f(x, d=3):
    try:
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return "" if x is None else str(x)


def tables_md(ctx, dg_rows, comps, srows, rr):
    """Mechanical markdown tables of every headline number (copied from the CSV / JSON deliverables)."""
    out = ["## DG live serving (clean `audit=False`, locked 1755 MHz)", "",
           "| panel | arm | vLLM mode | items | sum W (s) | sum N | S/N (ms) | N/C | captures+compiles in timed |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in dg_rows:
        out.append(f"| {r['panel']} | `{r['arm']}` | {r['mode']} | {r['items']} | {_f(r['W_sum_s'], 2)} | {r['N_sum']} | "
                   f"{_f(r['S_per_N_ms'], 2)} | {_f(r['N_per_C'], 2)} | {r['captures_inside'] + r['compiles_inside']} |")
    out += ["", "Item-paired bootstrap (pooled sums, 4000 draws, items resampled jointly):", "",
            "| panel | arm | reference | W ratio [95% CI] | S/N ratio [95% CI] | N ratio |", "|---|---|---|---|---|---|"]
    for c in comps:
        out.append(f"| {c['panel']} | `{c['arm']}` | `{c['reference']}` | {_f(c['W_ratio'])} [{_f(c['W_ci_lo'])}, "
                   f"{_f(c['W_ci_hi'])}] | {_f(c['S_per_N_ratio'])} [{_f(c['S_per_N_ci_lo'])}, {_f(c['S_per_N_ci_hi'])}] "
                   f"| {_f(c['N_ratio'])} |")
    out += ["", "## DG 5-GLOBAL attention module (locked, CUDA-graphed)", "",
            "| state | arm | module µs | vs dense | vs legacy held | vs EM@2B amortized [CI hi] |", "|---|---|---|---|---|---|"]
    for r in ctx["dg_attn_rows"]:
        out.append(f"| {r['state']} | {r['arm']} | {_f(r['module_us'], 1)} | {_f(r['ratio_vs_dense'])} | "
                   f"{_f(r['ratio_vs_legacy_held'])} | {_f(r['ratio_vs_em2b_amortized'])} [{_f(r['em_ci_hi'])}] |")
    for model in ("sdar", "llada"):
        rows = srows[model]
        out += ["", f"## {model.upper()} serving table (amortized full CUDA-graphed step; 21 rounds x 10 replays)", "",
                "| config | maps | arm | attn amortized µs | attn vs dense | step amortized ms | speedup vs dense [CI] | "
                "vs EM@2B [CI hi] | W_req (s) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            sp_lo = 1 / float(r["step_ci_hi"]) if r.get("step_ci_hi") else None
            sp_hi = 1 / float(r["step_ci_lo"]) if r.get("step_ci_lo") else None
            out.append(f"| {r['config']} | {r['map_source']} | `{r['arm']}` | {_f(r['attn_amortized_us'], 1)} | "
                       f"{_f(r['attn_ratio_vs_dense'])} | {_f(r['step_amortized_ms'])} | {_f(r['speedup_vs_dense'])} "
                       f"[{_f(sp_lo)}, {_f(sp_hi)}] | {_f(r['ratio_vs_em2b'])} [{_f(r['em2b_ci_hi'])}] | "
                       f"{_f(r['W_req_s'], 4)} |")
    out += ["", "## Ragged mixed-length batches (attention module, all layers)", "",
            "| config | arm | module µs | vs ragged dense [CI] | vs EM@2B amortized [CI hi] | ragged dense kernel |",
            "|---|---|---|---|---|---|"]
    for r in rr:
        out.append(f"| {r['config']} | {r['arm']} | {_f(r['module_us'], 1)} | {_f(r['ratio_vs_ragged_dense'])} "
                   f"[{_f(r['ci_lo'])}, {_f(r['ci_hi'])}] | {_f(r['ratio_vs_em2b'])} [{_f(r['em2b_ci_hi'])}] | "
                   f"{r['ragged_dense_kernel']} |")
    return "\n".join(out) + "\n"


def cmd_report(args):
    from experiments.gate1_16_common import scan_tree
    FINAL.mkdir(parents=True, exist_ok=True)
    # Stage 1 copies
    shutil.copy(g3.S1 / "lse" / "gate3_fast_lse_adoption.json", FINAL / "gate3_fast_lse_adoption.json")
    shutil.copy(g3.S1 / "selector_fast_bench.csv", FINAL / "selector_fast_bench.csv")
    cross = csv_rows(g3.S1 / "crossover_table.csv")
    extra = g3.S1 / "crossover_sdar128k" / "crossover_table.csv"
    if extra.exists():
        cross += csv_rows(extra)
    write_csv(FINAL / "crossover_table.csv", cross)
    cross_len = {}
    for r in cross:
        cross_len.setdefault(r["model"], set()).add(int(r["length"]))
    # Stage 2
    shutil.copy(S2 / "bench" / "dg_attention_bench.csv", FINAL / "dg_attention_bench.csv")
    dgb = read(S2 / "bench" / "dg_bench.json")
    syn = read(S2 / "bench" / "dg_parity_synthetic.json")
    rows, comps, recs = dg_serving()
    write_csv(FINAL / "dg_e2e_serving.csv", rows + [dict(kind="comparison", **c) for c in comps])
    live = [read(S2 / d / "serving.json")["parity_live"] for d in ("serve_piecewise",) if (S2 / d / "serving.json").exists()]
    live = live[0] if live else {}
    held_allocs = sum(a["allocations"] for a in syn["held_allocations"] if a["op"] != "legacy_held")
    dg_par = dict(gate="3", synthetic={k: v for k, v in syn.items() if k != "cases_detail"}, live_gw45k=live,
                  trajectory_replay=trajectory_checks(recs),
                  rule="max|diff| <= 2e-3 and cosine >= 0.99999 (handoff); observed bitwise equality reported")
    dg_par["pass"] = bool(syn["pass"] and live and live.get("calls", 0) > 0 and live["max_abs_diff"] <= 2e-3
                          and live["min_cosine"] >= 0.99999 and live["all_finite"])
    g3.write_public(FINAL / "dg_parity.json", dg_par, exist_ok=True)
    # Stage 3
    suites = {m: read(S3 / f"suite_{m}.json") for m in ("sdar", "llada") if (S3 / f"suite_{m}.json").exists()}
    srows = {m: csv_rows(S3 / f"{m}_e2e_serving.csv") if (S3 / f"{m}_e2e_serving.csv").exists() else []
             for m in ("sdar", "llada")}
    for m in ("sdar", "llada"):
        if srows[m]:
            shutil.copy(S3 / f"{m}_e2e_serving.csv", FINAL / f"{m}_e2e_serving.csv")
    rr = []
    for m in ("sdar", "llada"):
        if (S3 / f"{m}_ragged.csv").exists():
            rr += csv_rows(S3 / f"{m}_ragged.csv")
    if rr:
        write_csv(FINAL / "ragged_batch_serving.csv", rr)
    par = {m: s.get("parity") for m, s in suites.items()}
    g3.write_public(FINAL / "e2e_parity.json", dict(gate="3", **par), exist_ok=True)
    hyg = {m: s.get("hygiene") for m, s in suites.items()}
    drift = None
    if suites.get("llada", {}).get("hygiene", {}).get("pinned"):
        drift = suites["llada"]["hygiene"]["pinned"]["max_abs_rel_variation"]
    sdar_pin = bool(suites.get("sdar", {}).get("rmsnorm_pin", {}).get("active"))
    ins = read(g3.S1 / "selector_adoption.json").get("insitu", {})
    g3.write_public(FINAL / "hygiene.json", dict(gate="3", e2e_hygiene=hyg, llada_pinned_max_abs_rel_drift=drift,
                                                 tolerance=0.005, sdar_rmsnorm_pin=suites.get("sdar", {}).get(
                                                     "rmsnorm_pin"), insitu_sdar_pin_receipt=ins.get("sdar")),
                    exist_ok=True)
    # timed captures / compiles: every clean DG record + every suite's gate (time_ops asserts per block)
    caps = sum(r["captures_inside"] + r["compiles_inside"] for r in recs if r["phase"] == "clean")
    ctx = dict(e2e_parity=par, dg_parity=dg_par, sdar_pin=sdar_pin, timed_captures=caps, llada_pinned_drift=drift,
               dg_bench=dgb, dg_held_allocs=held_allocs, dg_comps=comps, dg_attn_rows=csv_rows(FINAL / "dg_attention_bench.csv"),
               sdar_rows=srows["sdar"], llada_rows=srows["llada"], ragged_rows=rr,
               crossover_lengths={k: sorted(v) for k, v in cross_len.items()},
               release=read(FINAL / "gpu_release_verification.json") if (FINAL / "gpu_release_verification.json").exists() else {},
               clock_reset_ok=read(FINAL / "clock_reset.json").get("verified", False)
               if (FINAL / "clock_reset.json").exists() else False,
               sealed=g3.sealed_untouched()["untouched"])
    # privacy scan of every public file of the study (before writing go/no-go: re-run after)
    ctx["privacy"] = scan_tree(g3.STUDY)
    crit = criteria(ctx)
    decision = "GO" if all(crit[k]["pass"] for k in crit) else "NO-GO"
    g3.write_public(FINAL / "go_no_go.json", dict(gate="3", decision=decision, criteria=crit, **g3.git_identity(),
                                                  utc=g3.utc()), exist_ok=True)
    g3.write_public(FINAL / "privacy_scan.json", scan_tree(g3.STUDY), exist_ok=True)
    (FINAL / "summary_tables.md").write_text(tables_md(ctx, rows, comps, srows, rr))
    print(decision, {k: v["pass"] for k, v in crit.items()})
    return decision, crit


def _smi_query(*fields):
    out = subprocess.run(["nvidia-smi", "-i", g3.GPU_UUID, f"--query-gpu={','.join(fields)}",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    return [v.strip() for v in out.strip().split(",")]


def cmd_closeout(args):
    """Stage 4 on the GPU host, after the last worker exited: ``-rgc`` + verification, lease release + verification,
    private-dir modes."""
    import time
    running = subprocess.run(["pgrep", "-f", "experiments.gate3_(dg_e2e|e2e_suite|stage1)"], capture_output=True,
                             text=True).stdout.split()
    if running:
        raise SystemExit(f"Gate 3 worker still running: {running}")
    FINAL.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", g3.GPU_UUID, "-rgc"], capture_output=True, text=True)
    sup = subprocess.run(["nvidia-smi", "-i", g3.GPU_UUID, "--query-supported-clocks=graphics",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.split()
    sup = sorted({int(x) for x in sup if x.strip().isdigit()})
    samples = []
    for _ in range(20):
        samples.append(int(_smi_query("clocks.sm")[0]))
        time.sleep(0.5)
    max_sm = int(_smi_query("clocks.max.sm")[0])
    lo, hi = 345, 1980
    doc = dict(command="sudo -n nvidia-smi -i <uuid> -rgc", returncode=rc.returncode, stdout=rc.stdout.strip()[:300],
               stderr=rc.stderr.strip()[:300], supported_graphics_mhz_range=[sup[0], sup[-1]] if sup else None,
               max_sm_mhz=max_sm, idle_sm_mhz_samples_10s=samples, locked_mhz_during_timing=g3.LOCK_MHZ,
               expected_range_mhz=[lo, hi], utc=g3.utc())
    doc["verified"] = bool(rc.returncode == 0 and sup and sup[0] == lo and sup[-1] == hi and max_sm == hi
                           and all(lo <= x <= hi for x in samples) and any(x != g3.LOCK_MHZ for x in samples))
    g3.write_public(FINAL / "clock_reset.json", doc, exist_ok=True)
    print("clock reset", doc)
    from experiments import gate1_7_release as rel7
    rel7.STUDY, rel7.LEASE_ROOT = g3.STUDY, g3.LEASE
    rel7.OUT = FINAL / "gpu_release_verification.json"
    rel7.HARD_CAP_HOURS, rel7.WORKER_CUTOFF_HOURS = g3.HARD_CAP_HOURS, g3.WORKER_CUTOFF_HOURS
    rel7.main()
    fixed = []
    for d in g3.STUDY.rglob("*"):
        if d.is_dir() and d.name in ("private", "private_cache") and (d.stat().st_mode & 0o777) != 0o700:
            d.chmod(0o700)
            fixed.append(str(d.relative_to(REPO)))
    print("private dirs re-moded:", fixed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("report")
    sub.add_parser("closeout")
    args = ap.parse_args(argv)
    {"report": cmd_report, "closeout": cmd_closeout}[args.cmd](args)


if __name__ == "__main__":
    main()
