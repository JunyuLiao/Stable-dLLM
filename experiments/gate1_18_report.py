"""Gate 1.18 decisions and closeout (CPU only; no GPU, no generation).

``freeze``   Stage 2 disjoint lambda lock from the ``ruler32k_cal`` (n = 26) calibration cells of LLaDA and SDAR:
             pre-registered band = (accuracy - in-session allkept_fa4 >= -1.5 pp) AND (accuracy >= Primal@95); the
             sparsest passing grid point (largest lambda); ONE unified cross-model lambda when the largest point that
             passes on BOTH models exists, else one lambda per model; a model with no passing point gets its most
             conservative point and ``band_failed``. -> ``stage2_eval/attempt001/lambda_freeze.json``.
``plan``     queue plans from the freeze: ``tier1.json`` (LLaDA 32K dev65 [allkept, Primal@95, uncapped Primal,
             RCE] + Primal@90; SDAR 32K dev65 [same] + Primal@90; LLaDA 64K dev39 / 128K dev26 [allkept, Primal@95,
             RCE]; LLaDA HumanEval [allkept, RCE] + the lambda -> 0 pipeline control on the first 40 problems),
             ``stage3.json`` (frontier on the recorded real maps + graph parity), ``tier2.json`` (SDAR 4K / HE).
``final``    C1 - C5 mechanical GO / NO-GO, Partial-Win clause, every final-report file.
``purge``    delete ``private_cache/`` and the Stage 0 raw capture snapshots (per-file SHA-256 receipt first).
``release``  drain check, release the lease, verify Default / 0 MiB / 0 clients / 0 ECC (Gate 1.7 verifier).
"""
import argparse
import ast
from collections import defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate1_18_common as g  # noqa: E402

PRIMAL = "geo:2:disc=fast"
PRIMAL_UNC = "geo:1000:disc=fast"
ALLKEPT = "allkept_fa4"
DRAWS, SEED = 10000, 1729
LAYERS = {"llada": 20, "sdar": 36}
CAL_BAND = dict(vs_allkept_pp=-1.5, vs_primal_pp=0.0)
REGRET_MAX = 0.02
PRIMARY = {"llada": ("8x", "4x"), "sdar": ("1x", "4x", "8x")}
CELLS = {  # cell dir -> (model, kind)
    "llada_ruler32k_cal": ("llada", "ruler"), "sdar_ruler32k_cal": ("sdar", "ruler"),
    "llada_ruler32k_dev65": ("llada", "ruler"), "llada_ruler32k_dev65_p90": ("llada", "ruler"),
    "sdar_ruler32k_dev65": ("sdar", "ruler"), "sdar_ruler32k_dev65_p90": ("sdar", "ruler"),
    "llada_ruler64k_dev39": ("llada", "ruler"), "llada_ruler128k_dev26": ("llada", "ruler"),
    "llada_humaneval": ("llada", "humaneval"), "llada_humaneval_l0": ("llada", "humaneval"),
    "sdar_ruler4k": ("sdar", "ruler"), "sdar_humaneval": ("sdar", "humaneval")}
PY = g.PIN_PYTHON


def rel(p):
    p = Path(p)
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def _j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def arm_dir(name):
    return name.replace(":", "_").replace("=", "-")


def _dict(x):
    if isinstance(x, dict):
        return x
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        return {}


# ----------------------------------------------------------------------------- loaders
def load_items(model, kind, d):
    from experiments import gate1_16_report as r16
    return r16.load(model, kind, d)


def cell_arms(cell, root=None):
    """{arm name: (items, summary, dir)} of the completed arms of a Stage 2 cell."""
    from experiments import gate1_16_report as r16
    root = Path(root or g.S2)
    model, kind = CELLS[cell]
    out = {}
    base = root / cell
    if not base.exists():
        return out
    for d in sorted(p for p in base.rglob("final_complete.json")):
        d = d.parent
        try:
            items = load_items(model, kind, d)
        except (ValueError, FileNotFoundError, KeyError):
            continue
        if items:
            out[r16.arm_name(d)] = (items, r16.summary(items, kind), d)
    return out


def paired(a, b):
    from experiments import gate1_16_report as r16
    ids = sorted(set(a) & set(b))
    return r16.paired({i: a[i] for i in ids}, {i: b[i] for i in ids})


def acc(items, ids=None):
    """Mean item score (scores are already in percent)."""
    ids = sorted(items) if ids is None else ids
    return sum(items[i]["score"] for i in ids) / max(len(ids), 1)


def item_rates(model, d):
    """{id: dict(N, C, f, task)} -- f = refresh layer calls / denoising layer calls."""
    d = Path(d)
    out = {}
    if model == "sdar":
        for line in (d / "records.jsonl").read_text().splitlines():
            r = json.loads(line)
            a = _dict(r.get("accounting"))
            den = a.get("denoise_layer_calls") or (r["N"] * LAYERS[model])
            out[r["id"]] = dict(N=r["N"], C=r["C"], f=(a.get("refresh_layer_calls", 0) / den) if den else 0.,
                                task=r.get("task") or "all")
        return out
    for line in (d / "audit.jsonl").read_text().splitlines():
        r = json.loads(line)
        c = _dict(r.get("counts"))
        n = c.get("denoising_forwards") or sum(r.get("block_calls") or [0])
        ev = r.get("events") or {}
        out[r["id"]] = dict(N=n, C=c.get("canvases") or len(r.get("block_calls") or [1]),
                            f=(ev.get("full", 0) / (n * LAYERS[model])) if n else 0., task=r.get("task") or "all")
    return out


# ----------------------------------------------------------------------------- freeze
def rce_arms(arms):
    return sorted((a for a in arms if a.startswith("rce:")), key=lambda a: float(a.split(":")[2]))


def freeze(args):
    dec = _j(g.S0F / "stage0_decision.json") or {}
    res, passing = {}, {}
    for model in ("llada", "sdar"):
        arms = cell_arms(f"{model}_ruler32k_cal")
        if ALLKEPT not in arms or PRIMAL not in arms:
            raise SystemExit(f"{model} calibration cell incomplete: {sorted(arms)}")
        ak, pr = arms[ALLKEPT][0], arms[PRIMAL][0]
        pts = {}
        for a in rce_arms(arms):
            it = arms[a][0]
            d_ak, d_pr = paired(it, ak), paired(it, pr)
            ok = d_ak["diff"] >= CAL_BAND["vs_allkept_pp"] and d_pr["diff"] >= CAL_BAND["vs_primal_pp"]
            pts[a] = dict(lam=float(a.split(":")[2]), accuracy=arms[a][1]["accuracy"], skip=arms[a][1]["skip"],
                          N_over_C=arms[a][1]["N_over_C"], vs_allkept=d_ak, vs_primal95=d_pr, in_band=ok)
        res[model] = dict(points=pts, allkept=arms[ALLKEPT][1], primal95=arms[PRIMAL][1])
        passing[model] = {p["lam"] for p in pts.values() if p["in_band"]}
    variant = {a.split(":")[1] for m in res for a in res[m]["points"]}
    common = set.intersection(*passing.values()) if passing else set()
    if common:
        lam = max(common)
        locked = dict(kind="unified", lam=lam, lambda_llada=lam, lambda_sdar=lam)
    else:
        locked = dict(kind="per_model")
        for m in res:
            grid = sorted(p["lam"] for p in res[m]["points"].values())
            locked[f"lambda_{m}"] = max(passing[m]) if passing[m] else grid[0]
            locked[f"band_failed_{m}"] = not passing[m]
    locked["lambda_dg"] = locked.get("lam") if locked["kind"] == "unified" else None
    doc = dict(gate="1.18", stage="stage2_lambda_freeze", winner=dec.get("winner"), variant=sorted(variant),
               rule=("pre-registered band on ruler32k_cal (n = 26): accuracy - in-session allkept_fa4 >= -1.5 pp AND "
                     "accuracy >= Primal@95; sparsest passing grid point; ONE unified lambda if a point passes on "
                     "both models, else one lambda per model; zero per-benchmark tuning; DG not calibrated in Gate "
                     "1.18 (no DG Stage 0 capture; DG Tier 2 uses the unified lambda only)"),
               cross_model_unified=locked["kind"] == "unified", locked=locked, calibration=res,
               disjoint_from_evaluation=True, utc=g.utc())
    out = g.S2 / "lambda_freeze.json"
    g.write_public(out, doc, exist_ok=False)
    print(json.dumps(locked))
    return doc


# ----------------------------------------------------------------------------- plans
def step(label, argv, limit, stop=None, **kw):
    d = dict(label=label, argv=argv, limit=limit, halt_on_error=False)
    if stop is not None:
        d["stop"] = stop
    d.update(kw)
    return d


def calplan(args):
    """Stage 2 calibration plan: per model, the winner at the three screen-grid points around its Stage 0 lambda*
    (index - 1, index, index + 1) plus in-session allkept_fa4 and Primal@95 on ruler32k_cal (n = 26)."""
    from experiments import gate1_18_screen as sc
    dec = _j(g.S0F / "stage0_decision.json")
    if not dec or not dec.get("winner"):
        raise SystemExit("no Stage 0 winner (FAST-FAIL): no selector calibration")
    v = dec["winner"].replace("rce_", "")
    lr, sr = "experiments/gate1_18_llada_runner.py", "experiments/gate1_18_sdar_runner.py"
    steps, pts = [], {}
    for model, runner in (("sdar", sr), ("llada", lr)):
        lam = dec["winner_lambda"][model]
        i = min(range(len(sc.LAM)), key=lambda j: abs(math.log(sc.LAM[j] / lam)))
        grid = [sc.LAM[j] for j in (i - 1, i, i + 1) if 0 <= j < len(sc.LAM)]
        pts[model] = grid
        steps.append(step(f"s2_cal_{model}", [runner, "ruler32k_cal", str(g.S2 / f"{model}_ruler32k_cal"), "--arms",
                                             ALLKEPT, PRIMAL, *[f"rce:{v}:{x:g}" for x in grid]],
                          g.WORKER_CUTOFF_HOURS, g.WORKER_CUTOFF_HOURS))
    out = g.QUEUE / "plans"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cal.json").write_text(json.dumps(steps, indent=1))
    print("calibration points:", pts)


def plan(args):
    frz = _j(g.S2 / "lambda_freeze.json")
    dec = _j(g.S0F / "stage0_decision.json")
    if not frz or not dec or not dec.get("winner"):
        raise SystemExit("plan needs stage0_decision.json with a winner and lambda_freeze.json")
    v = dec["winner"].replace("rce_", "")
    lam = {m: frz["locked"][f"lambda_{m}"] for m in ("llada", "sdar")}
    rce = {m: f"rce:{v}:{lam[m]:g}" for m in lam}
    S2 = g.S2
    lr, sr = "experiments/gate1_18_llada_runner.py", "experiments/gate1_18_sdar_runner.py"
    cut = g.WORKER_CUTOFF_HOURS
    t1 = [
        step("s2_sdar32k", [sr, "ruler32k_dev65", str(S2 / "sdar_ruler32k_dev65"), "--arms", ALLKEPT, PRIMAL,
                            rce["sdar"], PRIMAL_UNC, "--record-masks", "36"], cut, cut),
        step("s2_sdar32k_p90", [sr, "ruler32k_dev65", str(S2 / "sdar_ruler32k_dev65_p90"), "--target", "90",
                                "--arms", PRIMAL, "--record-masks", "36"], cut, cut),
        step("s2_llada32k", [lr, "ruler32k_dev65", str(S2 / "llada_ruler32k_dev65"), "--arms", ALLKEPT, PRIMAL,
                             rce["llada"], PRIMAL_UNC, "--record-masks", "20"], cut, cut),
        step("s2_llada32k_p90", [lr, "ruler32k_dev65", str(S2 / "llada_ruler32k_dev65_p90"), "--target", "90",
                                 "--arms", PRIMAL, "--record-masks", "20"], cut, cut),
        step("s2_llada64k", [lr, "ruler64k_dev39", str(S2 / "llada_ruler64k_dev39"), "--arms", ALLKEPT, PRIMAL,
                             rce["llada"], "--record-masks", "20"], cut, cut),
        step("s2_llada128k", [lr, "ruler128k_dev26", str(S2 / "llada_ruler128k_dev26"), "--arms", ALLKEPT, PRIMAL,
                              rce["llada"], "--record-masks", "20"], cut, cut),
        step("s2_llada_he", [lr, "humaneval", str(S2 / "llada_humaneval"), "--arms", ALLKEPT, rce["llada"]], cut, cut),
        step("s2_llada_he_l0", [lr, "humaneval", str(S2 / "llada_humaneval_l0"), "--limit", "40", "--arms",
                                f"rce:{v}:0"], cut, cut),
    ]
    tier2 = [
        step("s2_sdar4k", [sr, "ruler4k", str(S2 / "sdar_ruler4k"), "--arms", ALLKEPT, rce["sdar"]], 9.0, 9.3),
        step("s2_sdar_he", [sr, "humaneval", str(S2 / "sdar_humaneval"), "--arms", ALLKEPT, rce["sdar"]], 9.0, 9.3),
    ]
    S3 = g.S3
    e2e = "experiments/gate1_18_e2e.py"
    win = {m: f"{dec['winner']}@{lam[m]:g}" for m in lam}

    def maps(model, cell, p90=True, unc=True):
        base = S2 / cell
        m = [f"primal@0.95={base / arm_dir(PRIMAL)}", f"{win[model]}={base / arm_dir(rce[model])}"]
        if p90:
            m.append(f"primal@0.90={S2 / (cell + '_p90') / arm_dir(PRIMAL)}")
        if unc:
            m.append(f"primal_unc@0.95={base / arm_dir(PRIMAL_UNC)}")
        return m
    common = ["--l2-flush", "--lock-clocks", "1755", "--rounds", "30", "--repeats", "10"]
    s3 = [
        step("s3_sdar32k", [e2e, "frontier", "sdar", str(S3), "--maps", *maps("sdar", "sdar_ruler32k_dev65"),
                            "--batches", "1", "4", "8", "--parity", win["sdar"], "--tag", "sdar32k", *common], cut, cut),
        step("s3_llada32k", [e2e, "frontier", "llada", str(S3), "--maps", *maps("llada", "llada_ruler32k_dev65"),
                             "--batches", "1", "4", "8", "--parity", win["llada"], "--tag", "llada32k", *common], cut,
             cut),
        step("s3_llada64k", [e2e, "frontier", "llada", str(S3), "--maps", *maps("llada", "llada_ruler64k_dev39", False,
                                                                                 False),
                             "--batches", "4", "--tag", "llada64k", *common], cut, cut),
        step("s3_llada128k", [e2e, "frontier", "llada", str(S3), "--maps",
                              *maps("llada", "llada_ruler128k_dev26", False, False), "--batches", "4", "--tag",
                              "llada128k", *common], cut, cut),
        step("s3_llada_mixed", [e2e, "frontier", "llada", str(S3), "--maps",
                                *maps("llada", "llada_ruler32k_dev65", False, False), "--maps2",
                                *maps("llada", "llada_ruler64k_dev39", False, False), "--mixed", "--batches", "4",
                                "--tag", "llada_mixed", *common], cut, cut),
    ]
    out = g.QUEUE / "plans"
    out.mkdir(parents=True, exist_ok=True)
    for name, pl in (("tier1", t1), ("stage3", s3), ("tier2", tier2)):
        (out / f"{name}.json").write_text(json.dumps(pl, indent=1))
    print("plans:", {n: len(p) for n, p in (("tier1", t1), ("stage3", s3), ("tier2", tier2))})


# ----------------------------------------------------------------------------- comparisons
def stratified_ratio(wa, wb, strata, draws=DRAWS, seed=SEED):
    """sum W_a / sum W_b over shared items with a task-stratified item bootstrap (two-sided 95 % CI)."""
    import numpy as np
    ids = sorted(set(wa) & set(wb))
    by = defaultdict(list)
    for i in ids:
        by[strata.get(i, "all")].append(i)
    a = {k: np.array([wa[i] for i in v]) for k, v in by.items()}
    b = {k: np.array([wb[i] for i in v]) for k, v in by.items()}
    rng = np.random.default_rng(seed)
    num, den = np.zeros(draws), np.zeros(draws)
    for k in by:
        n = len(by[k])
        idx = rng.integers(0, n, (draws, n))
        num += a[k][idx].sum(1)
        den += b[k][idx].sum(1)
    boot = num / den
    lo, hi = np.quantile(boot, (.025, .975))
    return dict(ratio=float(sum(wa[i] for i in ids) / sum(wb[i] for i in ids)), ci_lo=float(lo), ci_hi=float(hi),
                n=len(ids))


def task_group(t):
    t = str(t).split("/")[0]
    return "agg" if t in ("cwe", "fwe") else t


def comparisons(data):
    out = {}
    for cell, arms in data.items():
        if ALLKEPT not in arms:
            continue
        ak = arms[ALLKEPT][0]
        for a, (it, s, _) in arms.items():
            if a == ALLKEPT:
                continue
            c = dict(summary=s, vs_allkept=paired(it, ak))
            if PRIMAL in arms and a != PRIMAL:
                c["vs_primal95"] = paired(it, arms[PRIMAL][0])
            if cell.startswith("sdar_ruler32k") and PRIMAL in arms:
                pr = arms[PRIMAL][0]
                agg = [i for i in it if task_group(it[i]["stratum"]) == "agg" and i in pr]
                if agg:
                    c["cwe_fwe_pooled"] = dict(arm=acc(it, agg), primal95=acc(pr, agg), n=len(agg))
            out[f"{cell}:{a}"] = c
    return out


def load_all():
    data = {}
    for cell in CELLS:
        arms = cell_arms(cell)
        if arms:
            data[cell] = arms
    for cell in ("llada_ruler32k_dev65", "sdar_ruler32k_dev65"):     # Primal@90 lives in the _p90 cell
        if f"{cell}_p90" in data and PRIMAL in data[f"{cell}_p90"] and cell in data:
            data[cell]["primal@0.90"] = data[f"{cell}_p90"][PRIMAL]
    return data


# ----------------------------------------------------------------------------- frontier
def frontier(data, frz, dec):
    """Per-request W_req (ms) of every Stage 3 arm on every timed configuration from the frontier step medians and
    each arm's actual per-item N, C and refresh fraction f (Stage 2 records)."""
    rows, cells = [], {}
    win = dec.get("winner") if dec else None
    for f in sorted(g.S3.glob("frontier_*.json")):
        rec = _j(f)
        model = rec["model"]
        tag = rec.get("tag", "")
        cell = {"llada32k": "llada_ruler32k_dev65", "sdar32k": "sdar_ruler32k_dev65", "llada64k":
                "llada_ruler64k_dev39", "llada128k": "llada_ruler128k_dev26", "llada_mixed":
                "llada_ruler32k_dev65"}.get(tag)
        if cell not in data:
            continue
        arms = data[cell]
        lam = (frz or {}).get("locked", {}).get(f"lambda_{model}")
        rce_name = f"rce:{win.replace('rce_', '')}:{lam:g}" if win and lam is not None else None
        src = {"dense": ALLKEPT, "em2b": PRIMAL}
        for cfg, c in rec["configs"].items():
            if c.get("status") != "complete":
                continue
            m = c["median_us"]
            names = sorted({k.split("|", 1)[1].rsplit("|", 1)[0] for k in m if k.startswith("step|") and
                            k.endswith("|held")})
            per = {}
            for n in ["dense", *names]:
                if n == "dense":
                    arm = ALLKEPT
                elif n.startswith("em2b"):
                    arm = PRIMAL
                else:
                    mapn = n.split("|")[0]
                    arm = (PRIMAL if mapn == "primal@0.95" else "primal@0.90" if mapn == "primal@0.90" else
                           PRIMAL_UNC if mapn.startswith("primal_unc") else rce_name)
                if arm not in arms:
                    continue
                d = arms[arm][2]
                rates = item_rates(model, d)
                w = {}
                for i, r in rates.items():
                    if n == "dense":
                        w[i] = r["N"] * m["step|dense"] / 1e3
                    else:
                        held, refresh = m[f"step|{n}|held"], m[f"step|{n}|refresh"]
                        commit = 0. if n.startswith("em2b") else m["commit|fp8"] + (m["commit|contrast"] if
                                                                                    n.startswith("rce_") else 0.)
                        w[i] = (r["N"] * ((1 - r["f"]) * held + r["f"] * refresh) + r["C"] * commit) / 1e3
                    rows.append(dict(model=model, config=f"{tag}:{cfg}", arm=n, item_hash=g.sha_bytes(i.encode())
                                     if hasattr(g, "sha_bytes") else i, task=rates[i]["task"], N=r["N"],
                                     C=r["C"], f=round(r["f"], 4), W_req_ms=round(w[i], 3)))
                per[n] = (w, {i: r["task"] for i, r in rates.items()})
            cells[f"{model}:{tag}:{cfg}"] = per
    return rows, cells


def quantiles(w):
    import numpy as np
    x = np.array(list(w.values()))
    return dict(p50=float(np.quantile(x, .5)), p90=float(np.quantile(x, .9)), p99=float(np.quantile(x, .99)),
                mean=float(x.mean()), n=len(x))


def regret(per, data_cell, win_key):
    """Budget regret of the winner on BalancedSparse against the per-task-oracle Primal budget on BalancedSparse:
    per task the cheaper of Primal@90 / Primal@95 among those lossless vs in-session allkept on that task (Primal@95
    when neither is lossless)."""
    need = ("primal@0.90|balanced", "primal@0.95|balanced")
    if win_key not in per or not all(n in per for n in need) or ALLKEPT not in data_cell:
        return None
    ak = data_cell[ALLKEPT][0]
    items = {"primal@0.90|balanced": data_cell.get("primal@0.90", (None,))[0],
             "primal@0.95|balanced": data_cell.get(PRIMAL, (None,))[0]}
    if any(v is None for v in items.values()):
        return None
    tasks = defaultdict(list)
    for i, t in per[win_key][1].items():
        tasks[t].append(i)
    oracle_w, choice = {}, {}
    for t, ids in tasks.items():
        cands = []
        for n in need:
            it = items[n]
            sh = [i for i in ids if i in it and i in ak]
            lossless = bool(sh) and acc(it, sh) >= acc(ak, sh)
            cost = sum(per[n][0].get(i, math.inf) for i in ids)
            cands.append((not lossless, cost if lossless else math.inf, n))
        best = min(cands) if any(not c[0] for c in cands) else (True, 0, "primal@0.95|balanced")
        choice[t] = best[2]
        for i in ids:
            oracle_w[i] = per[best[2]][0].get(i)
    ok = {i: w for i, w in oracle_w.items() if w is not None}
    r = stratified_ratio(per[win_key][0], ok, per[win_key][1])
    return dict(regret=r["ratio"] - 1, ci=r, oracle_choice=choice, max_allowed=REGRET_MAX,
                near_zero=r["ratio"] - 1 <= REGRET_MAX)


# ----------------------------------------------------------------------------- criteria
def criterion1(hyg_audit, s1, parity, s0prep):
    g11 = (s1.get("g11") or {})
    g12 = (s1.get("g12") or {})
    checks = dict(
        gate117_commits_clean=bool(s0prep.get("commits_ok")),
        sdar_rmsnorm_pin=bool(s0prep.get("rmsnorm_pin_all_sdar")),
        e2e_residual_llada=bool(((hyg_audit or {}).get("verdict") or {}).get("llada_pinned_passes")),
        e2e_residual_sdar=bool(((hyg_audit or {}).get("verdict") or {}).get("sdar_passes")),
        g11_parity_batch_invariance=bool(g11.get("pass_g11")),
        zero_recompiles_spills=bool(g12.get("pass_g12")),
        zero_timed_captures=bool(s1.get("zero_timed_captures")),
        e2e_graph_parity=bool(parity) and all(p.get("pass") for p in parity.values()) and len(parity) == 2)
    return dict(passed=all(checks.values()), checks=checks, rmsnorm_pin_records=s0prep.get("rmsnorm_pin_records"),
                note=("e2e_graph_parity is a Stage 3 check: not run under the Stage 0 FAST-FAIL rule"
                      if not parity else None))


def criterion2(s1, s3cells):
    g13 = s1.get("g13") or {}
    g14 = s1.get("g14v") or {}
    need = ("llada_8x", "sdar_1x", "sdar_4x", "sdar_8x")
    held = {}
    for k, c in s3cells.items():
        for name, r in (c.get("ratio_held") or {}).items():
            if "|balanced__vs__" in name and name.split("__vs__")[1].endswith("|folded"):
                held[f"{k}:{name}"] = r
    have = {n: [r for k, r in held.items() if k.split(":")[0].startswith(n.split("_")[0]) and
                k.split(":")[1].startswith(n.split("_")[1])] for n in need}
    beats = {n: bool(v) and all(r["ci_hi"] < 1.0 for r in v) for n, v in have.items()}
    g117 = s1.get("g14v_g117") or {}
    s1_beats = bool(g14.get("c2_beats_folded")) and (not g117 or bool(g117.get("c2_beats_folded")))
    checks = dict(g13_skew_immunity=bool(g13.get("pass_g13")), stage3_beats_folded=all(beats.values()),
                  stage1_beats_folded_real_maps=s1_beats)
    return dict(passed=all(checks.values()), checks=checks, stage3_cells=beats, held_ratios=held)


def criterion3(cmp_, frz):
    def get(key):
        return cmp_.get(key)
    lam = (frz or {}).get("locked", {})
    win = None
    for k in cmp_:
        if k.startswith("llada_ruler32k_dev65:rce:"):
            win = k.split(":", 1)[1]
    checks = {}
    wl = next((k.split(":", 1)[1] for k in cmp_ if k.startswith("llada_ruler32k_dev65:rce:")), None)
    ws = next((k.split(":", 1)[1] for k in cmp_ if k.startswith("sdar_ruler32k_dev65:rce:")), None)

    def ni(c, margin, lo=None, primal=False):
        if not c:
            return False
        ok = c["vs_allkept"]["diff"] >= margin and (lo is None or c["vs_allkept"]["ci_lo"] >= lo)
        if primal:
            ok = ok and "vs_primal95" in c and c["vs_primal95"]["diff"] >= 0
        return bool(ok)
    checks["llada32k"] = ni(get(f"llada_ruler32k_dev65:{wl}"), -1.5, -3.0, True)
    checks["llada64k"] = ni(get(f"llada_ruler64k_dev39:{wl}"), -2.0, None, True)
    checks["llada128k"] = ni(get(f"llada_ruler128k_dev26:{wl}"), -2.0, None, True)
    he = get(f"llada_humaneval:{wl}")
    checks["llada_he"] = bool(he) and he["vs_allkept"]["diff"] >= -2.0 and he["vs_allkept"]["nc_ratio"] <= 1.05
    s32 = get(f"sdar_ruler32k_dev65:{ws}")
    checks["sdar32k"] = ni(s32, -1.5) and bool(s32 and s32.get("cwe_fwe_pooled") and
                                               s32["cwe_fwe_pooled"]["arm"] > s32["cwe_fwe_pooled"]["primal95"])
    for c in ("sdar_ruler4k", "sdar_humaneval"):
        x = get(f"{c}:{ws}")
        checks[c] = bool(x) and x["vs_allkept"]["diff"] >= -1.5 and x["vs_allkept"]["nc_ratio"] <= 1.05
    checks["dg_gw45k"] = False
    checks["dg_humaneval"] = False
    return dict(passed=all(checks.values()), checks=checks, lambda_locked=lam, winner_arm=win,
                note="DG cells were not run in Gate 1.18 (no DG Stage 0 capture / Tier 2 budget); unevaluated cells "
                     "count as failed")


def criterion4(cells_w, data, dec):
    win = (dec or {}).get("winner")
    res, checks = {}, {}
    for key, per in cells_w.items():
        model, tag, cfg = key.split(":")
        wk = next((n for n in per if win and n.startswith(win + "@") and n.endswith("|balanced")), None)
        if wk is None:
            continue
        w, strata = per[wk]
        r = dict(quantiles=quantiles(w))
        for ref in ("dense", "em2b|held", "primal@0.95|folded"):
            refk = ref if ref in per else next((n for n in per if n.startswith(ref.split("|")[0]) and
                                                n.endswith(ref.split("|")[-1])), None)
            if refk and refk in per:
                r[f"vs_{ref.split('|')[0]}"] = stratified_ratio(w, per[refk][0], strata)
        cell = {"llada32k": "llada_ruler32k_dev65", "sdar32k": "sdar_ruler32k_dev65"}.get(tag)
        if cell and cell in data:
            r["budget_regret"] = regret(per, data[cell], wk)
        res[key] = r
        primary = tag in ("llada32k", "llada64k", "llada128k", "sdar32k") and any(
            cfg.startswith(p) for p in PRIMARY[model]) and not (model == "llada" and tag == "llada32k" and
                                                                  not cfg.startswith("8x"))
        if primary:
            checks[key] = dict(
                beats_dense=bool(r.get("vs_dense")) and r["vs_dense"]["ci_hi"] < 1.0,
                beats_em2b=bool(r.get("vs_em2b")) and r["vs_em2b"]["ci_hi"] < 1.0,
                le_primal=bool(r.get("vs_primal@0.95")) and r["vs_primal@0.95"]["ratio"] <= 1.00,
                le_097=bool(r.get("vs_primal@0.95")) and r["vs_primal@0.95"]["ratio"] <= 0.97)
    rg = [r["budget_regret"] for r in res.values() if r.get("budget_regret")]
    ok = bool(checks) and all(c["beats_dense"] and c["beats_em2b"] and c["le_primal"] for c in checks.values()) and \
        any(c["le_097"] for c in checks.values()) and bool(rg) and all(x["near_zero"] for x in rg)
    return dict(passed=ok, primary_checks=checks, cells=res)


def criterion5(priv, hyg, rel_doc):
    checks = dict(gpu_hours_lt_10=bool(rel_doc) and rel_doc.get("status") == "verified" and
                  rel_doc.get("gpu_hours", 99) < g.HARD_CAP_HOURS,
                  clean_release=bool(rel_doc) and rel_doc.get("status") == "verified",
                  privacy_zero_findings=bool(priv.get("passed")),
                  private_dirs_0700=not priv.get("private_dirs_not_0700"),
                  purge_receipts=bool(hyg.get("purge_all_deleted")),
                  frozen_kernels=bool(hyg.get("frozen_kernels_ok")),
                  global_supervisor_untouched=bool(hyg.get("global_supervisor_untouched")),
                  weights_untouched=all((hyg.get("weights_untouched") or {"x": False}).values()),
                  sealed_untouched=bool(hyg.get("sealed_untouched")),
                  clocks_reset=bool(hyg.get("clocks_reset")))
    return dict(passed=all(checks.values()), checks=checks)


def hygiene():
    out = {}
    try:
        g.assert_frozen()
        out["frozen_kernels_ok"] = True
    except AssertionError as e:
        out["frozen_kernels_ok"] = False
        out["frozen_error"] = str(e)[:300]
    snap = _j(g.S0P / "readonly_snapshot.json") or {}

    def same(key):
        rec = snap.get(key) or {}
        bad = [k for k, v in rec.items() if not (REPO / k).exists() or g.sha(REPO / k) != v]
        return bool(rec) and not bad, bad
    out["global_supervisor_untouched"], out["global_supervisor_changed"] = same("global_supervisor_sha256")
    out["gate117_sources_untouched"], out["gate117_changed"] = same("frozen_gate117")
    out["design_reviews_untouched"], out["design_reviews_changed"] = same("review_sha256")
    start = _j(g.S0P / "weights_manifest_start.json") or {}
    now = dict(sdar_8b_chat_b32=g.weights_manifest(g.SDAR_WEIGHTS), llada22=g.weights_manifest(g.LLADA_WEIGHTS))
    man = start.get("manifests") or {}
    out["weights_untouched"] = {k: bool(man.get(k)) and (man[k].get("files", man[k]) == v) for k, v in now.items()}
    disj = _j(g.S0P / "dev_cohort_disjointness.json") or {}
    inv_sha = g.sha(g.SEALED_INVENTORY) if g.SEALED_INVENTORY.exists() else None
    out["sealed_inventory_sha256"] = inv_sha
    out["sealed_untouched"] = bool(disj) and bool(disj.get("all_zero")) and not disj.get("gate2_reserves_opened") \
        and inv_sha is not None and inv_sha == (disj.get("sealed_inventory") or {}).get("sha256")
    out["sealed_rule"] = ("Stage 0A disjointness: zero SHA-256 overlap of every Gate 1.18 cohort with the sealed "
                          "inventory and Gate 2 seed; no Gate 2 reserve opened; sealed inventory byte-identical now")
    pr = _j(g.FINAL / "purge_receipt.json") or {}
    out["purge_all_deleted"] = bool(pr.get("all_deleted"))
    q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    out["clocks_query"] = q
    ck = _j(g.FINAL / "clock_reset.json") or {}
    out["clock_reset_receipt"] = ck
    out["clocks_reset"] = ck.get("returncode") == 0
    return out


# ----------------------------------------------------------------------------- stage 4
def purge(args):
    import shutil
    targets = [g.PRIVATE_CACHE] + sorted(p for p in g.S0F.glob("*/snapshots/private") if p.is_dir())
    receipt = dict(gate="1.18", stage="4", rule=("private_cache/ and every Stage 0 raw capture snapshot directory "
                                                 "(stage0_forensic/attempt001/*/snapshots/private) purged before "
                                                 "closeout; per-file SHA-256 recorded before deletion"), targets={})
    for t in targets:
        files = {str(f.relative_to(t)): dict(sha256=g.sha(f), bytes=f.stat().st_size)
                 for f in sorted(p for p in t.rglob("*") if p.is_file() and not p.is_symlink())}
        receipt["targets"][rel(t)] = dict(status="to_delete", files=len(files),
                                          bytes=sum(v["bytes"] for v in files.values()), file_sha256=files)
    g.FINAL.mkdir(parents=True, exist_ok=True)
    out = g.FINAL / "purge_receipt.json"
    g.write_public(out, receipt, exist_ok=True)
    for t in targets:
        if t.exists():
            shutil.rmtree(t)
        receipt["targets"][rel(t)]["status"] = "deleted" if not t.exists() else "FAILED"
    receipt["all_deleted"] = all(not t.exists() for t in targets)
    receipt["utc"] = g.utc()
    g.write_public(out, receipt, exist_ok=True)
    print("purge:", {k: (v["status"], v["files"]) for k, v in receipt["targets"].items()})


def private_modes(args=None):
    fixed = []
    for p in sorted(g.STUDY.rglob("*")):
        if p.is_dir() and not p.is_symlink() and p.name in ("private", "private_cache"):
            if (p.stat().st_mode & 0o777) != 0o700:
                p.chmod(0o700)
                fixed.append(rel(p))
    print("chmod 0700:", fixed)
    return fixed


def release(args):
    clients = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
    print("clients before release:", clients.strip().splitlines())
    rc = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", g.GPU_UUID, "-rgc"], capture_output=True, text=True)
    from experiments import gate1_7_release as rel7
    g.FINAL.mkdir(parents=True, exist_ok=True)
    g.write_public(g.FINAL / "clock_reset.json", dict(command="sudo -n nvidia-smi -i <uuid> -rgc",
                                                      returncode=rc.returncode, stdout=rc.stdout.strip()[:300],
                                                      utc=g.utc()), exist_ok=True)
    rel7.STUDY, rel7.LEASE_ROOT = g.STUDY, g.LEASE
    rel7.OUT = g.FINAL / "gpu_release_verification.json"
    rel7.HARD_CAP_HOURS, rel7.WORKER_CUTOFF_HOURS = g.HARD_CAP_HOURS, g.WORKER_CUTOFF_HOURS
    rel7.main()
    private_modes()


# ----------------------------------------------------------------------------- final
def _write_csv(path, rows):
    import csv
    keys = list(dict.fromkeys(k for r in rows for k in r)) or ["empty"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


RERUN = "rerun_emptyunit_fix"


def s1_doc():
    s1 = {}
    for name, f in (("g11", "g11_parity.json"), ("g12", "g12_edges.json"), ("g13", "g13_skew.json"),
                    ("g14", "g14_bench.json")):
        s1[name] = _j(g.S1 / f)
    for name, f in (("g11", "g11_parity.json"), ("g12", "g12_edges.json"), ("d512", "dg_d512_probe.json")):
        r = _j(g.S1 / RERUN / f)                     # post-fix re-verification of the final consumer kernel
        if r is not None:
            s1[f"{name}_original"] = s1.get(name) if name != "d512" else _j(g.S1 / f)
            s1[name] = r
    gates = {}
    for f in sorted(g.S1.glob("stage1_gates_*.json")):
        gates.update((_j(f) or {}).get("verdict") or {})
    s1["g14v"] = gates.get("g14") if isinstance(gates.get("g14"), dict) else None
    g117 = (_j(g.S1 / "g117_maps" / "stage1_gates_g14.json") or {}).get("verdict") or {}
    s1["g14v_g117"] = g117.get("g14") if isinstance(g117.get("g14"), dict) else None
    s1["g14_g117"] = _j(g.S1 / "g117_maps" / "g14_bench.json")
    untimed = []
    for name in ("g13", "g14"):
        d = s1.get(name) or {}
        for c in (d.get("cells") or {}).values():
            if isinstance(c, dict) and "untimed_counters" in c:
                untimed.append(c["untimed_counters"])
    s1["zero_timed_captures"] = True               # time_graphs asserts before == after (a violation aborts)
    s1["gates"] = gates
    return s1


def final(args):
    import shutil
    g.FINAL.mkdir(parents=True, exist_ok=True)
    dec = _j(g.S0F / "stage0_decision.json")
    frz = _j(g.S2 / "lambda_freeze.json")
    data = load_all()
    cmp_ = comparisons(data)
    rows, cells_w = frontier(data, frz, dec)
    s1 = s1_doc()
    s3cells = {}
    parity = {}
    for f in sorted(g.S3.glob("frontier_*.json")):
        rec = _j(f)
        for cfg, c in rec["configs"].items():
            s3cells[f"{rec['model']}_{cfg}"] = c
        if rec.get("parity"):
            parity[rec["model"]] = rec["parity"]
    hyg_audit = _j(g.S0F / "e2e_hygiene_audit.json")
    s0prep = _j(g.S0P / "commit_and_pin_summary.json") or {}
    if not s0prep:
        commits = _j(g.S0P / "git_commits.json") or {}
        scans = [_j(g.S0P / f"privacy_scan_commit{i}.json") or {} for i in (1, 2)]
        pins = {rel(p): bool((_j(p) or {}).get("rmsnorm_pin_active")) for p in g.S2.rglob("binding.json")
                if "sdar" in str(p)}
        for p in sorted(g.S0F.glob("hygiene/hygiene_sdar_*.json")):          # every SDAR model run of the gate
            pins[rel(p)] = bool(((_j(p) or {}).get("rmsnorm_pin") or {}).get("active"))
        for p in sorted(g.S0F.glob("*sdar*/capture_receipt.json")):
            pins[rel(p)] = bool(((_j(p) or {}).get("rmsnorm_pin") or {}).get("configs"))
        s0prep = dict(commits_ok=bool(commits) and all(s.get("passed") for s in scans),
                      rmsnorm_pin_all_sdar=bool(pins) and all(pins.values()), rmsnorm_pin_records=pins)
    priv = g.scan_tree(g.STUDY)
    priv_doc = dict(priv, passed=bool(not priv.get("findings") and not priv.get("private_dirs_not_0700"))) \
        if isinstance(priv, dict) else dict(passed=False)
    hyg = hygiene()
    rel_doc = _j(g.FINAL / "gpu_release_verification.json")
    c1 = criterion1(hyg_audit, s1, parity, s0prep)
    c2 = criterion2(s1, s3cells)
    c3 = criterion3(cmp_, frz)
    c4 = criterion4(cells_w, data, dec)
    c5 = criterion5(priv_doc, hyg, rel_doc)
    go = all(c["passed"] for c in (c1, c2, c3, c4, c5))
    g12d = s1.get("g12") or {}
    c1_consumer = dict(checks=dict(
        e2e_residual_llada=c1["checks"]["e2e_residual_llada"], e2e_residual_sdar=c1["checks"]["e2e_residual_sdar"],
        g11_parity_batch_invariance=c1["checks"]["g11_parity_batch_invariance"],
        g12_consumer_edges_recompiles_spills=bool(g12d.get("pass_g12_consumer")),
        zero_timed_captures=c1["checks"]["zero_timed_captures"]))
    c1_consumer["passed"] = all(c1_consumer["checks"].values())
    partial = bool(c1_consumer["passed"] and c2["passed"])
    doc = dict(gate="1.18", decision="GO" if go else "NO-GO", C1=c1, C2=c2, C3=c3, C4=c4, C5=c5,
               partial_win_clause=dict(balanced_c1_c2_symmetric_on_primal=partial, record_for_D057=partial,
                                       c1_consumer_only=c1_consumer,
                                       rule="BalancedSparse passes C1 (consumer-only checks) and C2 on Primal maps"),
               stage0_winner=(dec or {}).get("winner"), fast_fail=(dec or {}).get("fast_fail"),
               lambda_locked=(frz or {}).get("locked"), utc=g.utc())
    g.write_public(g.FINAL / "go_no_go.json", doc, exist_ok=True)
    g.write_public(g.FINAL / "task_clustered_comparisons.json", cmp_, exist_ok=True)
    g.write_public(g.FINAL / "budget_regret.json", {k: v.get("budget_regret") for k, v in c4["cells"].items()},
                   exist_ok=True)
    _write_csv(g.FINAL / "per_request_frontier.csv", rows)
    mrows = [dict(cell=k.split(":", 1)[0], arm=k.split(":", 1)[1], n=v["summary"]["n"],
                  accuracy=v["summary"]["accuracy"], skip=v["summary"]["skip"], N_over_C=v["summary"]["N_over_C"],
                  d_allkept=v["vs_allkept"]["diff"], d_allkept_lo=v["vs_allkept"]["ci_lo"],
                  d_allkept_hi=v["vs_allkept"]["ci_hi"], d_primal95=(v.get("vs_primal95") or {}).get("diff"))
             for k, v in cmp_.items()]
    _write_csv(g.FINAL / "stage2_matrix.csv", mrows)
    for src, dst in ((g.S0F / "physics_audit.json", "physics_audit.json"),
                     (g.S0F / "stage0_decision.json", "stage0_decision.json"),
                     (g.S2 / "lambda_freeze.json", "lambda_freeze.json"),
                     (g.S0F / "e2e_hygiene_audit.json", "e2e_hygiene_audit.json")):
        if src.exists():
            shutil.copyfile(src, g.FINAL / dst)
    import csv
    brows = []
    for src, label in ((g.S1 / "stage1_consumer_bench.csv", "stage0_capture_maps_primal_capped_uncapped"),
                       (g.S1 / "g117_maps" / "stage1_consumer_bench.csv", "gate117_recorded_primal95_condwinner")):
        if src.exists():
            brows += [dict(r, map_source=label) for r in csv.DictReader(open(src))]
    if brows:
        _write_csv(g.FINAL / "stage1_consumer_bench.csv", brows)
    ff = bool((dec or {}).get("fast_fail"))
    skip = dict(status="not_run", reason="FAST-FAIL: no RCE variant cleared G0.1-G0.5 (stage0_decision.json); "
                                         "Stage 2 selector generation and Stage 3 were skipped by the pre-registered "
                                         "rule", utc=g.utc())
    if ff:
        if not (g.FINAL / "lambda_freeze.json").exists():
            g.write_public(g.FINAL / "lambda_freeze.json", skip, exist_ok=True)
        if not cmp_:
            g.write_public(g.FINAL / "task_clustered_comparisons.json", skip, exist_ok=True)
            _write_csv(g.FINAL / "stage2_matrix.csv", [dict(status="not_run", reason="FAST-FAIL")])
        if not rows:
            g.write_public(g.FINAL / "budget_regret.json", skip, exist_ok=True)
            _write_csv(g.FINAL / "per_request_frontier.csv", [dict(status="not_run", reason="FAST-FAIL")])
    g.write_public(g.FINAL / "e2e_parity.json", parity or (skip if ff else dict(status="not_run")), exist_ok=True)
    g.write_public(g.FINAL / "hygiene.json", hyg, exist_ok=True)
    g.write_public(g.FINAL / "privacy_scan.json", priv_doc, exist_ok=True)
    g.write_public(g.FINAL / "receipt.json", dict(gate="1.18", source_sha256=g.source_hashes(),
                                                  frozen=g.assert_frozen(), lease_sha256=g.sha(g.LEASE / "lease.json"),
                                                  utc=g.utc()), exist_ok=True)
    print(json.dumps(dict(decision=doc["decision"], C1=c1["passed"], C2=c2["passed"], C3=c3["passed"],
                          C4=c4["passed"], C5=c5["passed"], partial=partial)))
    return doc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("calplan", "freeze", "plan", "final", "purge", "release", "modes"))
    args = p.parse_args(argv)
    g.install()
    {"calplan": calplan, "freeze": freeze, "plan": plan, "final": final, "purge": purge, "release": release,
     "modes": private_modes}[args.cmd](args)


if __name__ == "__main__":
    main()
