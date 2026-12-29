"""Gate 5 Stage 2, Lease 3 (D-117): tables, intervals, audits and the report. CPU only.

    build     everything in ``final_report/lease3_attempt001/`` except the release, privacy and completion files
              (``--takeaway FILE``: the hand-written opening paragraphs)
    resume    writes ``resume_state.json``: which arms and timing cells are missing
    finish    privacy scan, sealed-data audit and completion marker, after the GPU release was verified
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import median  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3_common as c  # noqa: E402
from experiments import gate5_stage2_lease3_score as sc  # noqa: E402
from experiments import gate5_stage2_report as lease1  # noqa: E402
from experiments.gate5_stage2_report import bootstrap, table  # noqa: E402

c.bind_study()
TITLE = {"dg_ruler32k": "DiffusionGemma, RULER-32K (130)", "dg_ruler128k": "DiffusionGemma, RULER-128K (130)", "dg_lcb_v6": "DiffusionGemma, LiveCodeBench v6 increment (175)"}
LAYERS = ("vllm", "native")
SDAR_LLADA_PANEL = {("sdar", 8, 32768): "sdar_ruler32k", ("sdar", 4, 65536): "sdar_ruler32k", ("llada", 8, 32768): "llada_ruler32k", ("llada", 4, 131072): "llada_ruler128k"}
FILES = ("summary.md", "lease3_headline_table.csv", "dg_ruler_per_task.csv", "dg_lcb_by_difficulty.csv", "paired_bootstrap_ci.json", "historical_parity_audit.json", "full_vs_piecewise_parity.json",
         "live_vs_composed_1755mhz.csv", "pareto_e2e_sdar_llada_1755mhz.csv", "pareto_e2e_dg_1755mhz.csv", "dg_full_crossover_1755mhz.csv", "official_kernels_1755mhz.csv", "receipt.json",
         "privacy_scan.json", "read_only_audit.json", "sealed_reserve_audit.json", "gpu_release_verification.json", "final_complete.json")


# ------------------------------------------------------------------------------------------------ accuracy
def collect():
    data = {}
    for panel, spec in c.PANELS.items():
        got = {a: sc.load_public(panel, a) for a in c.arms_of(panel) if sc.public_path(panel, a).exists()}
        if got:
            assert all([r["idx"] for r in rows] == list(range(spec["n"])) for rows in got.values()), f"{panel}: an arm is not complete"
            data[panel] = got
    return data


def headline(data):
    rows = []
    for p, arms in data.items():
        s = {a: sc.summary(c.PANELS[p]["kind"], r) for a, r in arms.items()}
        for a, x in s.items():
            rows.append(dict(panel=p, arm=a, build=next(m for m, v in c.PANELS[p]["arms"].items() if a in v), items=x["items"], score=round(x["score"], 3),
                             delta_vs_dense_pp=round(x["score"] - s["native_dense"]["score"], 3), realized_skip=round(x["realized_skip"], 4), eff_kv_per_call=round(x["eff_kv_per_call"], 4),
                             eff_kv_per_canvas=round(x["eff_kv_per_canvas"], 4), N=round(x["N"], 2), C=round(x["C"], 3), N_over_C=round(x["N_over_C"], 3), T=round(x["T"], 1),
                             empty_pct=round(100 * x["empty"], 2), hit_cap_pct=round(100 * x["hit_cap"], 2)))
    return rows


def per_group(data, kind):
    out = []
    for p, arms in data.items():
        if c.PANELS[p]["kind"] != kind:
            continue
        for a, rows in arms.items():
            groups = {}
            for r in rows:
                groups.setdefault(r["difficulty"] if kind == "lcb" else r["task"], []).append(r)
            for g, rs in groups.items():
                s = sc.summary("lcb", rs)
                out.append({"panel": p, "arm": a, "difficulty" if kind == "lcb" else "task": g, "items": len(rs), "score": round(s["score"], 4), "eff_kv_per_call": round(s["eff_kv_per_call"], 6),
                            "realized_skip": round(s["realized_skip"], 6), "N_over_C": round(s["N_over_C"], 4), "T": round(s["T"], 2), "empty": round(s["empty"], 4), "hit_cap": round(s["hit_cap"], 4)})
    return out


def intervals(data):
    """Paired bootstrap of every Stable-dLLM arm against dense decoding and every published arm; Holm within a panel. The other arms against dense: described, not tested."""
    from experiments.gate2a1_common import holm
    out = {}
    for panel, arms in data.items():
        ruler = c.PANELS[panel]["kind"] == "ruler"

        def compare(a, b):
            assert [r["idx"] for r in arms[a]] == [r["idx"] for r in arms[b]]
            strata = [r["task"] if ruler else r["difficulty"] for r in arms[a]]
            return dict(arm=a, versus=b, **bootstrap([r["score"] for r in arms[a]], [r["score"] for r in arms[b]], strata, ruler))
        tests = [compare(a, b) for a in arms if c.kind_of(a) == "stable" for b in arms if b == "native_dense" or c.kind_of(b) == "sota"]
        for t, p in zip(tests, holm([t["p_two_sided"] for t in tests])):
            t.update(p_holm=p, resolved=bool(p < .05))
        out[panel] = dict(tests=tests, described=[compare(a, "native_dense") for a in arms if a != "native_dense" and c.kind_of(a) != "stable"])
    return out


def flags(rows):
    """Reasons why a panel is not a clean win for Stable-dLLM. ``rows``: arm -> summary."""
    ours, sota = ({a: r for a, r in rows.items() if c.kind_of(a) == k} for k in ("stable", "sota"))
    out, dense = [], rows["native_dense"]["score"]
    if ours and sota:
        best, top = max(ours, key=lambda a: ours[a]["score"]), max(sota, key=lambda a: sota[a]["score"])
        if ours[best]["score"] < sota[top]["score"]:
            out.append(f"the most accurate published arm ({top}, {sota[top]['score']:.2f}) scores above the most accurate Stable-dLLM arm ({best}, {ours[best]['score']:.2f})")
    for a, r in ours.items():
        over = [x for x, y in sota.items() if y["score"] >= r["score"] and y["eff_kv_per_canvas"] <= r["eff_kv_per_canvas"]]
        if over:
            out.append(f"{a} is dominated (at least the same score for no more EffKV per canvas) by {', '.join(over)}")
        if r["score"] < dense - 2:
            out.append(f"{a} is {dense - r['score']:.2f} pp below dense decoding")
    return out


# ------------------------------------------------------------------------------------------------ timing
def timing(name):
    p = c.TIMING / f"{name}.json"
    return c.read(p)["results"] if p.exists() else {}


def group_wall(runs, arm, group=0):
    """``W`` of one group of requests: device time of its paced decode plus the host's share of its continuous decodes."""
    mine = [r for r in runs if r["arm"] == arm and r["group"] == group]
    paced, free = [r for r in mine if r["paced"]], [r for r in mine if not r["paced"]]
    return sum(r["gpu_ms"] for r in paced) / len(paced) + sum(r["wall_ms"] - r["gpu_ms"] for r in free) / len(free)


def dense_passes(calls):
    """Passes that fused dense decoding needs for requests with these steps per block: ``[requests that take a step, finished blocks written in the same pass]``.
    All requests start together; a finished block is written in the pass of the next block's first step, and the last block of a request is not written."""
    out = []
    for blocks in calls:
        first = {sum(blocks[:i]) for i in range(1, len(blocks))}
        for p in range(sum(blocks)):
            if p == len(out):
                out.append([0, 0])
            out[p][0] += 1
            out[p][1] += p in first
    return out


def cache_rows(written, sizes=(0, 1, 2, 4, 8)):
    return next(x for x in sizes if x >= written)


def pass_model(rows):
    """Least-squares time of a dense pass from its load, fitted to the live passes of fused dense decoding. ``rows``: ``[requests, written, cache rows, ms]``.
    The product term was chosen by the error on held-out passes (``held_out_error``): lower than or equal to the fit without it in every cell."""
    import numpy as np
    def features(n, w, k):
        return [1., n, w, float(k > 0), k, n * k]
    x, y = np.array([features(*r[:3]) for r in rows]), np.array([r[3] for r in rows])
    keep = [i for i in range(x.shape[1]) if i == 0 or np.ptp(x[:, i]) > 0]           # (one request: the number of requests never changes)
    beta = np.linalg.lstsq(x[:, keep], y, rcond=None)[0]
    def ms(n, w):
        f = features(n, w, cache_rows(w))
        return float(sum(b * f[i] for b, i in zip(beta, keep)))
    return ms


def held_out_error(rows, folds=5):
    """Largest relative error of the summed time of a fifth of the passes, predicted from a fit to the other four."""
    out = []
    for h in range(folds):
        ms, test = pass_model([r for i, r in enumerate(rows) if i % folds != h]), rows[h::folds]
        out.append(abs(sum(ms(n, w) for n, w, *_ in test) / sum(r[3] for r in test) - 1))
    return max(out)


def equal_steps(cell):
    """Speedup of every arm over fused dense decoding for the same steps of the same requests: what dense decoding needs for this arm's own schedule, over the arm's measured ``W``.
    ``W`` per request step does not show that in a batch: requests stop at different times, and a pass with fewer active requests costs more per request.
    ``model_error``: ``held_out_error`` of the fitted dense time. ``native_ratio``: fitted over measured time for native dense decoding, which also writes finished blocks while
    their request waits; fused decoding has no such passes, so this is a harder test than the use made of the fit."""
    plan = cell.get("schedule")
    assert plan, "this live cell has no step schedule yet: run the live command of the timing suite once more, it adds only that"
    fused = plan["dense_passes"]["dense_fused"]
    for g, calls in plan["calls"]["dense_fused"].items():
        assert dense_passes(calls) == [r[1:3] for r in fused if r[0] == int(g)], "the passes derived from the steps per block are not the passes that ran"
    ms = pass_model([r[1:] for r in fused])
    d = cell["summary"]["dense_fused"]
    host, out = (d["W_ms"] - d["gpu_ms"]) / len(fused), {}
    for a, s in cell["summary"].items():
        device = {g: sum(ms(*p) for p in dense_passes(calls)) for g, calls in plan["calls"][a].items()}
        passes = {g: len(dense_passes(calls)) for g, calls in plan["calls"][a].items()}
        dense = sum(device.values()) + host * sum(passes.values())
        out[a] = dict(speedup=dense / s["W_ms"], dense_ms=dense, dense_device_ms_group0=device["0"], requests_per_pass=s["steps"] / sum(passes.values()))
    real = plan["dense_passes"]["native_dense"]
    ratio = sum(ms(n, w) for _, n, w, _, _ in real) / sum(r[4] for r in real)
    return dict(arms=out, model_error=held_out_error([r[1:] for r in fused]), native_ratio=ratio, fit_error=out["dense_fused"]["speedup"])


def live_rows():
    out = []
    for model in c.LIVE:
        for name, cell in timing(f"live_{model}").items():
            batch, length = map(int, name.split("_")[1].split("x"))
            check = cell["composed"]
            same = equal_steps(cell)
            for a, s in cell["summary"].items():
                k = check.get(a)
                row = dict(model=model, batch=batch, length=length, arm=a, k_min_tokens=c.K_MIN[1] if a.startswith("a4b") else "", requested_skip=int(a[-2:]) / 100 if a.startswith("a4b") else "",
                           realized_skip_sparse_steps="", realized_skip_all_steps="", W_ms=round(s["W_ms"], 3), device_ms=round(s["gpu_ms"], 3), composed_ms="", W_over_composed="", device_over_composed="", live_over_replay_same_passes="",
                           composed_equal_step_speedup="", equal_step_speedup=round(same["arms"][a]["speedup"], 4), dense_ms_for_the_same_steps=round(same["arms"][a]["dense_ms"], 3),
                           dense_model_error=round(same["model_error"], 4), dense_model_on_native_passes=round(same["native_ratio"], 4), active_requests_per_pass=round(same["arms"][a]["requests_per_pass"], 3), raw_ms_per_request_step_ratio=round(s["equal_step_speedup"], 4), own_step_speedup=round(s["own_step_speedup"], 4), steps=s["steps"], blocks=s["blocks"],
                           N_over_C=round(s["N_over_C"], 3), ms_per_request_step=round(s["ms_per_request_step"], 5), min_mhz=s["min_mhz"], continuous_min_mhz=s["continuous_min_mhz"],
                           timed_captures=s["captures_and_compiles"], replayed_states="")
                if k:
                    row.update(realized_skip_sparse_steps=round(k["realized_skip_sparse_steps"], 4), realized_skip_all_steps=round(k["realized_skip"], 4), composed_ms=round(k["composed_ms"], 3),
                               W_over_composed=round(group_wall(cell["runs"], a) / k["composed_ms"], 4), device_over_composed=round(k["gpu_over_composed"], 4), live_over_replay_same_passes=round(k["live_over_replay"], 4),
                               composed_equal_step_speedup=round(same["arms"][a]["dense_device_ms_group0"] / k["composed_ms"], 4), replayed_states=k["states"])
                out.append(row)
    return out


def dominated(rows, cost):
    """Mark rows for which another row is at least as accurate and at least as fast, and better in one of the two."""
    for r in rows:
        r["on_pareto_front"] = "" if r["score"] == "" else not any(
            o is not r and o["score"] != "" and o["score"] >= r["score"] and o[cost] <= r[cost] and (o["score"] > r["score"] or o[cost] < r[cost]) for o in rows)
    return rows


def lease1_scores():
    import csv
    with open(c.LEASE1_FINAL / "lease1_headline_table.csv", newline="") as f:
        return {(r["panel"], r["arm"]): r for r in csv.DictReader(f)}


def pareto_sdar_llada():
    """Live time per step at the lock (selection, commits and host included) x the official steps per block of Lease 1. The time per step is fused dense decoding's, divided by the arm's
    equal-step speedup, so that every arm is priced with the same number of active requests per pass."""
    old, out = lease1_scores(), []
    for model, cells in c.PARETO_CELLS.items():
        live = timing(f"live_{model}")
        for batch, length in cells:
            cell = live.get(f"{model}_{batch}x{length}")
            if not cell:
                continue
            panel, rows, same = SDAR_LLADA_PANEL[model, batch, length], [], equal_steps(cell)["arms"]
            fused = cell["summary"]["dense_fused"]["ms_per_request_step"]
            for a, s in cell["summary"].items():
                o = old[panel, "native_dense" if a == "dense_fused" else a]                       # the fused commit changes the time, not the method
                nc, step = float(o["N_over_C"]), fused / same[a]["speedup"]
                rows.append(dict(model=model, batch=batch, length=length, arm=a, score_panel=panel, score_measured_at_this_length=length == (131072 if "128k" in panel else 32768),
                                 score=float(o["score"]), N_over_C=nc, eff_kv_per_canvas=float(o["eff_kv_per_canvas"]), ms_per_request_step=round(step, 5),
                                 ms_per_canvas=round(nc * step, 4), equal_step_speedup=round(same[a]["speedup"], 4), live_N_over_C=round(s["N_over_C"], 3), min_mhz=s["min_mhz"]))
            best = min(r["ms_per_canvas"] for r in rows if r["arm"] in ("native_dense", "dense_fused"))
            for r in rows:
                r["per_canvas_speedup"] = round(best / r["ms_per_canvas"], 4)
            out += dominated(rows, "ms_per_canvas")
    return out


def refresh_share(panel, arm):
    """Share of denoising calls that select tiles, from the calls per canvas of the panel's own requests."""
    from experiments.gate2i_policy import action, parse
    spec, full, calls = parse(c.STABLE), 0, 0
    for r in sc.merged(panel, arm).values():
        for k, n in enumerate(r["calls"], 1):
            full, calls = full + sum(action(spec, k, t) == "full" for t in range(1, n + 1)), calls + n
    c.bind_study()
    return full / calls


SELECTING = {"mage": "in the first call of a canvas (not in layer 5, which is always dense)", "sparse_d": "in every dense call", "step_dllm": "in every dense call", "flashblock": "never here: every call is dense",
             "risa": "once per canvas, on two summary rows per 16-token page", "blasst": "in every call"}


def selection_scans(arm, p):
    """Exact passes over all keys per GLOBAL layer call that the method's selection needs. Ranking and bookkeeping are not charged, which favours the published methods."""
    base = arm.split(":", 1)[1].split("@")[0]
    if base == "mage":
        return max(0., p["f_layer_dense"] - .2)
    if base in ("sparse_d", "step_dllm"):
        return p["f_layer_dense"] if p["p_sparse_opt"] < 1 else 0.
    return dict(flashblock=0., blasst=1., risa=(2 / 16) / p["N_over_C"])[base]


def published_layer(arm, p, stats, tiles):
    """``(attention, selection)`` in ms of one GLOBAL layer, averaged over the calls of the arm."""
    dense = min(v["ms"] for k, v in stats.items() if k.startswith("dense|"))
    sparse = min(dense, stats[f"tiles|{tiles}"]["ms"])
    return p["f_layer_dense"] * dense + (1 - p["f_layer_dense"]) * sparse, selection_scans(arm, p) * stats["scan"]["ms"]


def pareto_dg(data):
    """Full step of ours: replayed step graphs. Full step of a published method: the dense step with its five GLOBAL layers replaced by the method's layers. Both x the panel's own N/C."""
    full, att, out = timing("dg_full"), timing("dg_attention"), []
    for cell, panel in (("32K", "dg_ruler32k"), ("128K", "dg_ruler128k")):
        steps, a = full.get(str(c.DG_ATTENTION_CELLS[cell])), att.get(cell)
        if not steps or not a or panel not in data:
            continue
        st, rows = steps["steps"]["stats"], []
        sums = {x: sc.summary("ruler", r) for x, r in data[panel].items()}
        layer = min(v["ms"] for k, v in a["stats"].items() if k.startswith("dense|"))
        for arm, s in sums.items():
            row = dict(cell=cell, visible_tokens=steps["steps"]["visible_tokens"], arm=arm, score_panel=panel, score=round(s["score"], 3), N_over_C=round(s["N_over_C"], 4),
                       eff_kv_per_canvas=round(s["eff_kv_per_canvas"], 4), refresh_share="", schedule_from="")
            kind, extra = c.kind_of(arm), {}
            if kind == "sota":
                if arm not in a["schedules"]:
                    continue
                p = a["schedules"][arm]
                att_ms, sel_ms = published_layer(arm, p, a["stats"], a["kept_optional_tiles"][arm])
                row["schedule_from"], extra = p["source"], dict(attention=att_ms, selection=sel_ms)
            elif kind == "stable":
                f, pct = refresh_share(panel, arm), arm.rsplit("@", 1)[1]
                row["refresh_share"] = round(f, 4)
            for x in LAYERS:
                dense = st[f"{x}:dense"]["ms"]
                if kind == "stable":
                    ms = f * st[f"{x}:refresh@{pct}"]["ms"] + (1 - f) * st[f"{x}:held@{pct}"]["ms"]
                elif kind == "sota":
                    ms = dense + 5 * (extra["attention"] + extra["selection"] - layer)
                    row[f"{x}_ms_per_step_without_selection"] = round(ms - 5 * extra["selection"], 4)
                else:
                    ms = dense if arm == "native_dense" else st[f"{x}:allkept"]["ms"]
                row.update({f"{x}_ms_per_step": round(ms, 4), f"{x}_equal_step_speedup": round(dense / ms, 4), f"{x}_ms_per_canvas": round(ms * s["N_over_C"], 3),
                            f"{x}_per_canvas_speedup": round(dense * sums["native_dense"]["N_over_C"] / (ms * s["N_over_C"]), 4)})
            row["min_mhz"] = min(v["min_mhz"] for v in (*st.values(), *a["stats"].values()))
            rows.append(row)
        out += dominated(rows, "vllm_ms_per_canvas")
    keys = list(dict.fromkeys(k for r in out for k in r))
    return [{k: r.get(k, "") for k in keys} for r in out]


def total(rows, key):
    """Sum over the timing prompts of the median over the repeats."""
    return sum(median(r[key] for r in rows if r["item"] == i) for i in {r["item"] for r in rows})


def crossover_rows():
    """Step times and live requests per length, and the first length at which the sparse step or request is faster (linear interpolation)."""
    from experiments.gate5_stage1a_report import crossover, cycle_ms
    c.bind_study()
    out, gains = [], {}
    for n, cell in sorted(timing("dg_full").items(), key=lambda kv: int(kv[0])):
        st, live = cell["steps"]["stats"], {}
        for r in cell["live"]:
            live.setdefault((r["layers"], r["arm"]), []).append(r)
        assert all(len({r["output_sha256"] for r in v if r["item"] == i}) == 1 for v in live.values() for i in {r["item"] for r in v}), f"{n}: a repeated request gave another output"
        for x in LAYERS:
            timed = {a: [r for r in v if r["repeat"]] for (y, a), v in live.items() if y == x}
            step = {a: 1e3 * total(v, "S_seconds") / total(v, "N") for a, v in timed.items()}
            for arm in ("native_dense", "allkept_fa4", *(f"{c.STABLE}@{round(100 * s)}" for s in c.DG_SKIPS)):
                pct = arm.rsplit("@", 1)[1] if "@" in arm else None
                dense = st[f"{x}:dense"]["ms"]
                held, refresh = (st[f"{x}:{k}@{pct}"]["ms"] for k in ("held", "refresh")) if pct else (None, None)
                ms = cycle_ms(dict(held=held, refresh=refresh)) if pct else dense if arm == "native_dense" else st[f"{x}:allkept"]["ms"]
                rows, d = timed[arm], timed["native_dense"]
                audit = next((r for r in live[x, arm] if r["repeat"] == 0), {})
                keys = [k for k in st if k.startswith(f"{x}:") and (k.endswith(f"@{pct}") if pct else k == f"{x}:{'dense' if arm == 'native_dense' else 'allkept'}")]
                row = dict(length=int(n), visible_tokens=cell["steps"]["visible_tokens"], cached_tokens=cell["steps"]["start"], layers=x, arm=arm, held_ms=held or "", refresh_ms=refresh or "", step_ms=round(ms, 4),
                           equal_step_speedup=round(dense / ms, 4), kept_share=round(cell["steps"]["kept_share"][pct], 4) if pct else "", live_ms_per_step=round(step[arm], 4),
                           live_equal_step_speedup=round(step["native_dense"] / step[arm], 4), live_S_speedup=round(total(d, "S_seconds") / total(rows, "S_seconds"), 4),
                           live_W_speedup=round(total(d, "W_seconds") / total(rows, "W_seconds"), 4), live_prompts=len({r["item"] for r in rows}), live_N=total(rows, "N"), live_C=total(rows, "C"),
                           live_T=total(rows, "T"), live_global_skip=round(audit["global_skip"], 4) if audit.get("global_skip") is not None else "", step_min_mhz=min(st[k]["min_mhz"] for k in keys),
                           live_min_mhz=min(r["min_mhz"] for r in rows), timed_captures=sum(r["captures_inside"] + r["compiles_inside"] for r in rows), step_crossover_tokens="", live_crossover_tokens="")
                out.append(row)
                if pct:
                    gains.setdefault((x, arm), []).append((row["cached_tokens"], dense - ms, step["native_dense"] - step[arm], len(out) - 1))
    for v in gains.values():
        a, b = crossover([(n, g) for n, g, _, _ in v]), crossover([(n, g) for n, _, g, _ in v])
        for *_, i in v:
            out[i].update(step_crossover_tokens=a, live_crossover_tokens=b)
    return out


def kernel_rows():
    return [dict(r, cell=name) for m in c.PARETO_CELLS for name, rows in timing(f"kernels_{m}").items() for r in rows]


# ------------------------------------------------------------------------------------------------ missing work
def missing():
    arms = {p: [a for a in c.arms_of(p) if not sc.public_path(p, a).exists()] for p in c.PANELS}
    cells = {f"live_{m}": [f"{b}x{n}" for b, n in v if f"{m}_{b}x{n}" not in timing(f"live_{m}")] for m, v in c.LIVE.items()}
    cells.update({f"kernels_{m}": [f"{b}x{n}" for b, n in v if f"{m}_{b}x{n}" not in timing(f"kernels_{m}")] for m, v in c.PARETO_CELLS.items()})
    cells["dg_full"] = [n for n in c.DG_LENGTHS if str(n) not in timing("dg_full")]
    cells["dg_attention"] = [x for x in c.DG_ATTENTION_CELLS if x not in timing("dg_attention")]
    return {k: v for k, v in arms.items() if v}, {k: v for k, v in cells.items() if v}


def resume():
    arms, cells = missing()
    items = {p: {a: sum(1 for _ in open(sc.partial(p, a))) for a in v if sc.partial(p, a).exists()} for p, v in arms.items()}
    c.write_public(c.RESUME, dict(c.stamp(), complete=not arms and not cells, missing_arms=arms, items_done_of_missing_arms={k: v for k, v in items.items() if v}, missing_timing=cells,
                                  how="a new lease runs `gate5_stage2_lease3_dg --mode ...` and `gate5_stage2_lease3_timing ...` again; finished items and cells are skipped"), exist_ok=True)
    print(json.dumps(dict(arms=arms, timing=cells)))


# ------------------------------------------------------------------------------------------------ report
def fmt(rows, columns):
    """Markdown table; ``columns``: heading -> key or function of the row."""
    get = lambda r, k: k(r) if callable(k) else r[k]
    return table(list(columns), [[get(r, k) for k in columns.values()] for r in rows])


def build(takeaway):
    data, FIN = collect(), c.FINAL
    FIN.mkdir(parents=True, exist_ok=True)
    put = lambda name, value: c.write_public(FIN / name, c.scrub_paths(value), exist_ok=True)
    save = lambda name, rows: rows and c.write_csv(FIN / name, rows)
    sums = {p: {a: sc.summary(c.PANELS[p]["kind"], r) for a, r in arms.items()} for p, arms in data.items()}
    ci, flagged = intervals(data), {p: flags(s) for p, s in sums.items()}
    tasks, difficulty = per_group(data, "ruler"), per_group(data, "lcb")
    live, ours, dg, cross, kernels = live_rows(), pareto_sdar_llada(), pareto_dg(data), crossover_rows(), kernel_rows()
    for name, rows in (("lease3_headline_table.csv", headline(data)), ("dg_ruler_per_task.csv", tasks), ("dg_lcb_by_difficulty.csv", difficulty), ("live_vs_composed_1755mhz.csv", live),
                       ("pareto_e2e_sdar_llada_1755mhz.csv", ours), ("pareto_e2e_dg_1755mhz.csv", dg), ("dg_full_crossover_1755mhz.csv", cross), ("official_kernels_1755mhz.csv", kernels)):
        save(name, rows)
    put("paired_bootstrap_ci.json", dict(gate=c.GATE, utc=c.utc(), draws=c.BOOT_DRAWS, seed=c.BOOT_SEED, unit="percentage points of the headline score, Stable-dLLM arm minus comparator",
                                         family="Holm over all tests of a panel", panels=ci))
    parity = {p: c.read(c.RECEIPTS / f"parity_{p}.json") for p in data if c.PANELS[p]["kind"] == "ruler"}
    put("historical_parity_audit.json", dict(gate=c.GATE, utc=c.utc(), passed=all(not x["stop"] for x in parity.values()), panels=parity,
                                             note="Item by item for RULER-32K. For RULER-128K the handoff asked for parity on orig65, but Gate 2S-2 ran 65 other prompts; only panel means are compared."))
    builds = c.RECEIPTS / "full_vs_piecewise_parity.json"
    if builds.exists():
        put("full_vs_piecewise_parity.json", c.read(builds))
    put("read_only_audit.json", lease1.read_only_audit())
    put("sealed_reserve_audit.json", c.sealed_audit())
    arms, cells = missing()
    lease, runs = c.read(c.LEASE / "lease.json"), c.read_jsonl(c.RECEIPTS / "runner.jsonl")
    clocks = [r["min_mhz"] for r in (*live, *dg)] + [r["step_min_mhz"] for r in cross] + [int(r["min_mhz"]) for r in kernels]
    put("receipt.json", dict(gate=c.GATE, decision=c.DECISION, lease="lease3", utc=c.utc(), **c.git_identity(), host=c.host_identity(), gpu_hours=round(c.lease_hours(), 4),
                             released=(c.LEASE / "released.json").exists(), limits_hours=dict(target=c.TARGET_HOURS, soft=c.SOFT_CUTOFF_HOURS, hard=c.HARD_CAP_HOURS), runtime_mode="EXCLUSIVE_PROCESS + private MPS",
                             mps_binding=lease["enforcement"], lock_mhz=c.LOCK_MHZ, lowest_clock_in_reported_times_mhz=min(clocks) if clocks else None,
                             timed_captures=sum(r["timed_captures"] for r in live if not r["arm"].startswith("sota:risa")) + sum(r["timed_captures"] for r in cross),
                             timed_captures_note="RISA plans its pages outside the captured graphs and is listed separately", timed_captures_risa=sum(r["timed_captures"] for r in live if r["arm"].startswith("sota:risa")),
                             panels_complete={p: p not in arms for p in c.PANELS}, missing_arms=arms, timing_complete=not cells, missing_timing=cells, runs=runs, protocol_sha256=c.sha(c.PROTOCOL),
                             deviations=c.frozen_protocol()["deviations_from_the_handoff"], changes_during_the_run=list(CHANGES), subsampling="none", pushed=False))
    text = write_summary(data, sums, ci, flagged, tasks, difficulty, live, ours, dg, cross, kernels, parity, arms, cells, takeaway)
    c.write_atomic(FIN / "summary.md", text, 0o644)
    print(json.dumps(dict(arms={p: len(a) for p, a in data.items()}, missing_arms=arms, missing_timing=cells, lowest_clock=min(clocks) if clocks else None, flags=flagged), indent=1))


CHANGES = (                                                    # after the protocol was frozen; none of them changes an accuracy result
    "The guard on empty dense answers first stopped the LiveCodeBench run at 5 of 96 answers (5.2%). The work order sets the limit for the dense arm, so it is now applied once to all 175: 7 are empty (4.0%), 6 of them still thinking at the 16,384-token cap.",
    "On LiveCodeBench the published arms took 2.5 times (MAGE) and 2 times (SparseD) as long as dense, not 1.1 times as on RULER. The timing suite therefore ran after the first of them, and no arm was started that could not finish before the 12.3-hour stop.",
    "Every arm gets two paced decodes per group of requests, and of each pass the faster of its two times counts. The protocol did not name the number of repeats.",
    "Live SDAR and LLaDA cells: the equal-step speedup compares with fused dense decoding for the same steps of the same requests. The time per request step, which was planned, depends in a batch on when the requests happen to stop. It is kept as `raw_ms_per_request_step_ratio`.",
    "Engine limit: the prompts of the longest cells have 65,152 (SDAR 4x64K) and 130,688 tokens (LLaDA 4x128K). DiffusionGemma's longest prompt has 129,792 tokens, away from the end of its window, where the canvas is cut and does not stop natively.",
    "LLaDA 8x64K was measured twice. The first prompts were whole chat prompts joined end to end, and most answers ended after one block; that result is kept in `timing/superseded/` and not used. The new prompts are single conversations, and cells with fewer than 3 blocks per request are refused.",
    "DiffusionGemma's live requests ask for a summary of about 700 words, because RULER answers of 6 to 10 tokens would measure fixed costs. Lengths up to 32K use three prompts, longer ones one.",
    "The accuracy runner was interrupted once on purpose between two arms, and two timing steps ended with errors on the host before or between measurements; the missing parts were run again.",
)


def write_summary(data, sums, ci, flagged, tasks, difficulty, live, ours, dg, cross, kernels, parity, arms, cells, takeaway):
    text = ["# Gate 5 Stage 2, Lease 3: DiffusionGemma on the official panels, and the final timing suite", "", Path(takeaway).read_text().strip() if takeaway else "", "",
            "## How to read the tables", "",
            "- **Score** is accuracy or the official metric, 0-100. RULER averages over its 13 tasks, LiveCodeBench over problems.",
            "- **Skip** is the share of 64-token cache tiles, in DiffusionGemma's five GLOBAL layers, that no key or value was read from. BLASST reads every key, so its skip is low by this measure.",
            "- **EffKV/call** is the share of dense decoding's key and value reads in one denoising step (dense = 1). **EffKV/canvas** multiplies it by the steps per 256-token canvas (N/C).",
            "- **vs dense** is the paired difference to `native_dense` with a 95% bootstrap interval. `*` marks Stable-dLLM differences that hold after the Holm correction within the panel.",
            "- **Equal-step speedup** compares the time of the same steps with dense decoding: vLLM's dense path for DiffusionGemma, and fused dense, our fastest dense version, for SDAR and LLaDA. **Per-canvas (or per-block) speedup** also counts how many steps a method needs and compares with the better dense arm.", ""]
    for p, s in sums.items():
        tests = {(t["arm"], t["versus"]): t for t in ci[p]["tests"] + ci[p]["described"]}

        def versus(a):
            t = tests.get((a, "native_dense"))
            return f"{t['delta_pp']:+.2f} [{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}]{'*' if t.get('resolved') else ''}" if t else ""
        text += [f"## {c.PANELS[p]['label']}. {TITLE[p]}", "", table(["arm", "score", "vs dense (pp)", "skip", "EffKV/call", "EffKV/canvas", "N", "N/C", "T", "empty %", "at cap %"], [
            [f"`{a}`", f"{x['score']:.2f}", versus(a), f"{x['realized_skip']:.3f}", f"{x['eff_kv_per_call']:.3f}", f"{x['eff_kv_per_canvas']:.3f}", f"{x['N']:.1f}", f"{x['N_over_C']:.2f}", f"{x['T']:.1f}",
             f"{100 * x['empty']:.1f}", f"{100 * x['hit_cap']:.1f}"] for a, x in s.items()]), ""]
        gone = arms.get(p, [])
        scope = "No published arm" + (" that was run" if gone else "")
        text += ["Flags: " + ("; ".join(flagged[p]) + "." if flagged[p] else f"none. {scope} matches a Stable-dLLM arm at equal or lower EffKV per canvas, and no Stable-dLLM arm is more than 2 pp below dense."), ""]
        rows, key = (difficulty, "difficulty") if c.PANELS[p]["kind"] == "lcb" else (tasks, "task")
        by = {(r["arm"], r[key]): r["score"] for r in rows if r["panel"] == p}
        names = sorted({g for _, g in by}, key=lambda t: ({"easy": 0, "medium": 1, "hard": 2}.get(t, 0), t))
        text += [f"By {key}:", "", table(["arm", *names], [[f"`{a}`", *(f"{by[a, n]:.1f}" for n in names)] for a in s]), ""]
        if gone:
            text += [f"Not run or not complete: {', '.join(f'`{a}`' for a in gone)}.", ""]
    text += ["## Parity", ""]
    for p, x in parity.items():
        body = [[f"`{a}`", f"{r['score']:.2f}", f"{r['gate2s2_score']:.2f}", f"{r['difference_pp']:+.2f}", f"{r['N_over_C']:.2f} / {r['gate2s2_N_over_C']:.2f}",
                 f"{r['identical_outputs']}/{r['items']}" if "identical_outputs" in r else "other prompts"] for a, r in x["arms"].items() if "gate2s2_score" in r]
        text += [f"{TITLE[p]} against Gate 2S-2 ({x['comparison']}):", "", table(["arm", "now", "Gate 2S-2", "difference (pp)", "N/C now / before", "identical outputs"], body), ""]
    if cross:
        text += ["## DiffusionGemma: time per step and per request, FULL build, 1755 MHz", "",
                 "`step` is the replayed step (mean over the schedule with 8 calls per canvas), `live` the measured decoding of whole requests with up to 768 output tokens and native stopping.", ""]
        for x in LAYERS:
            text += [f"{x} layers:", "", fmt([r for r in cross if r["layers"] == x and r["arm"] in (f"{c.STABLE}@95", f"{c.STABLE}@85")], {
                "prompt": "length", "arm": lambda r: f"`{r['arm']}`", "step ms": lambda r: f"{r['step_ms']:.2f}", "step speedup": lambda r: f"{r['equal_step_speedup']:.3f}x",
                "live ms/step": lambda r: f"{r['live_ms_per_step']:.2f}", "live speedup per step": lambda r: f"{r['live_equal_step_speedup']:.3f}x", "live speedup, decoding": lambda r: f"{r['live_S_speedup']:.3f}x",
                "crossover, step / live (cached tokens)": lambda r: f"{r['step_crossover_tokens']} / {r['live_crossover_tokens']}", "lowest clock, step / live": lambda r: f"{r['step_min_mhz']} / {r['live_min_mhz']}"}), ""]
    if dg:
        text += ["## DiffusionGemma: accuracy against time per canvas", "",
                 "Ours is a measured step. A published method is the measured dense step with its five GLOBAL layers replaced by dense and sparse layers in the shares that its panel run had, "
                 "plus one pass over the keys per selection; ranking is not charged, which favours the published methods.", ""]
        for cell in c.DG_ATTENTION_CELLS:
            text += [f"{cell}:", "", fmt([r for r in dg if r["cell"] == cell], {
                "arm": lambda r: f"`{r['arm']}`", "score": lambda r: f"{r['score']:.2f}", "N/C": lambda r: f"{r['N_over_C']:.2f}", "ms/step": lambda r: f"{r['vllm_ms_per_step']:.2f}",
                "equal-step speedup": lambda r: f"{r['vllm_equal_step_speedup']:.3f}x", "ms/canvas": lambda r: f"{r['vllm_ms_per_canvas']:.1f}", "per-canvas speedup": lambda r: f"{r['vllm_per_canvas_speedup']:.3f}x",
                "native layers": lambda r: f"{r['native_per_canvas_speedup']:.3f}x", "Pareto front": lambda r: "yes" if r["on_pareto_front"] else ""}), ""]
    if live:
        text += ["## SDAR and LLaDA: live decodes and their composed times (closes ERR-001)", "",
                 "`W` is the wall time of a batched decode at the lock; `composed` the sum of replayed pass costs over the passes that this decode really took. Skip is counted from the tables of the same decode.", "",
                 f"The equal-step speedup compares each arm with fused dense decoding for the same steps of the same requests. Time per request step alone would mislead in a batch, because requests stop at different times and a pass with fewer active requests costs more per request. "
                 f"Dense time for a given schedule is a least-squares fit to dense decoding's own live passes. On held-out passes its total is off by at most {100 * max(r['dense_model_error'] for r in live):.1f}%; on native dense decoding, which has a kind of pass that the fit never saw, by at most {100 * max(abs(r['dense_model_on_native_passes'] - 1) for r in live):.1f}%. "
                 "The own-step speedup also contains how many steps each arm happened to need on these few timing prompts, so it is no result about the methods; the official step counts are used in the next table.", ""]
        text += [fmt([r for r in live if r["composed_ms"] != ""], {
            "cell": lambda r: f"{r['model']} {r['batch']}x{r['length'] // 1024}K", "arm": lambda r: f"`{r['arm']}`", "skip, sparse steps": lambda r: f"{r['realized_skip_sparse_steps']:.3f}", "W ms": lambda r: f"{r['W_ms']:.1f}",
            "W / composed": lambda r: f"{r['W_over_composed']:.3f}", "device / composed": lambda r: f"{r['device_over_composed']:.3f}", "live / replay, same passes": lambda r: f"{r['live_over_replay_same_passes']:.3f}", "equal-step speedup": lambda r: f"{r['equal_step_speedup']:.3f}x",
            "own-step speedup": lambda r: f"{r['own_step_speedup']:.3f}x", "lowest clock": "min_mhz"}), ""]
    if ours:
        text += ["## SDAR and LLaDA: accuracy against live time per 32-token block", "", "Accuracy and N/C are the official ones of Lease 1; the time per step is live, with selection, commits and host, and the same number of active requests per pass for every arm.", "",
                 fmt(ours, {"cell": lambda r: f"{r['model']} {r['batch']}x{r['length'] // 1024}K", "arm": lambda r: f"`{r['arm']}`",
                            "score": lambda r: f"{r['score']:.2f}" + ("" if r["score_measured_at_this_length"] else " (at 32K)"), "N/C": lambda r: f"{r['N_over_C']:.2f}", "ms/step": lambda r: f"{r['ms_per_request_step']:.3f}",
                            "equal-step speedup": lambda r: f"{r['equal_step_speedup']:.3f}x", "ms/block": lambda r: f"{r['ms_per_canvas']:.2f}", "per-block speedup": lambda r: f"{r['per_canvas_speedup']:.3f}x",
                            "Pareto front": lambda r: "yes" if r["on_pareto_front"] else ""}), ""]
    if kernels:
        us = {}
        for r in kernels:
            if r["calls_per_graph"] != 1:
                us.setdefault((r["cell"], str(r["skip"])), {})[r["kernel"]] = r["us"]
        body = []
        for (cell, skip), v in us.items():
            if skip:
                show = lambda k: f"{v[k]:.0f}" if k in v else ""
                body.append([cell, skip, *(show(k) for k in ("ours_real", "ours_independent", "ours_shared", "mage_triton", "sparsed_flex"))])
        text += ["## Official kernels, one layer, microseconds", "",
                 "`ours, real overlap` reads the union of the maps of the heads that share keys, with the overlap seen in real decodes. MAGE's and SparseD's rows are their authors' kernels on the same tensors.", "",
                 table(["cell", "skip", "ours, real overlap", "ours, independent maps", "ours, shared map", "MAGE Triton", "SparseD FlexAttention"], body), ""]
    protocol = c.frozen_protocol()
    text += ["## Limits and deviations", "", "Written into the protocol before the run:", ""] + [f"- {x}" for x in protocol["deviations_from_the_handoff"]] + ["", "During the run:", ""] + [f"- {x}" for x in CHANGES] + ["", "Limits:", ""] + [
        "- The published methods are re-implementations on one common engine with settings frozen in Gate 2S, not the authors' code.",
        "- Intervals describe the sampled items with one seed. An interval that contains 0 means the difference is not resolved, not that the arms are equal.",
        "- The timing prompts are cut LongBench reports; they are not scored. Accuracy and timing therefore come from different prompts.",
        f"- GPU time used: {c.lease_hours():.2f} h."]
    text += [f"- Missing arms: {json.dumps(arms)}." if arms else "- All 37 arms of the three panels are complete.", f"- Missing timing cells: {json.dumps(cells)}." if cells else "- All timing cells are complete.", ""]
    return "\n".join(text)


def finish():
    FIN = c.FINAL
    c.write_public(FIN / "sealed_reserve_audit.json", c.scrub_paths(c.sealed_audit()), exist_ok=True)      # once more, with the release's own record
    scan = {p.name: c.scan_tree(p) for p in (c.STUDY, FIN, c.LEASE)}
    found = [f for s in scan.values() for f in s["findings"]]
    c.write_public(FIN / "privacy_scan.json", dict(gate=c.GATE, utc=c.utc(), passed=not found and all(s["passed"] for s in scan.values()), files_scanned=sum(s["files_scanned"] for s in scan.values()),
                                                   findings=found, findings_count=len(found)), exist_ok=True)
    assert not found, found[:5]
    checks = {n: c.read(FIN / n)[k] for n, k in (("gpu_release_verification.json", "verified"), ("read_only_audit.json", "passed"), ("sealed_reserve_audit.json", "passed"),
                                                 ("historical_parity_audit.json", "passed"), ("full_vs_piecewise_parity.json", "passed"), ("privacy_scan.json", "passed"))}
    receipt, want = c.read(FIN / "receipt.json"), [n for n in FILES if n != "final_complete.json"]
    absent = [n for n in want if not (FIN / n).exists()]
    done = all(receipt["panels_complete"].values()) and receipt["timing_complete"]
    c.write_public(FIN / "final_complete.json", dict(gate=c.GATE, decision=c.DECISION, lease="lease3", complete=done and all(checks.values()) and not absent, panels_complete=receipt["panels_complete"],
                                                     timing_complete=receipt["timing_complete"], missing_arms=receipt["missing_arms"], missing_timing=receipt["missing_timing"], checks=checks,
                                                     deliverables=want, absent=absent, utc=c.utc(), pushed=False, **c.git_identity()), exist_ok=True)
    print(json.dumps(dict(checks=checks, absent=absent, complete=done)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("build", "resume", "finish"))
    p.add_argument("--takeaway")
    a = p.parse_args()
    os.umask(0o022)
    c.cpu_env()
    c.tripwire(f"report_{a.cmd}")
    build(a.takeaway) if a.cmd == "build" else resume() if a.cmd == "resume" else finish()
    c.save_tripwire()


if __name__ == "__main__":
    main()
