"""Gate 5 Stage 1A (D-106): report files from the recorded measurements (CPU only, nothing is timed here).

    tables   the five CSV files, ``parity_verification.json`` and ``stage2_cost_projection.json``; prints the tables of the summary
    close    after the GPU release: tests, frozen paths, privacy scan, ``receipt.json``, ``final_complete.json``

Three hardware limits are used for "share of the limit", all at 1755 MHz and 132 SMs: the 3.35 TB/s data-sheet bandwidth of
the HBM, the tensor cores (2048 BF16 or 4096 FP8 multiply-adds per clock and SM), and for the FP8 scan the 16 exponentials
per clock and SM. The limit of a component is the largest of these times; launches, latency and synchronization are not in it.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

from experiments import gate5_stage1a_common as c  # noqa: E402

HBM, CLOCK = 3.35e12, 1755e6 * 132
MACS = dict(bf16=2048 * CLOCK, fp8=4096 * CLOCK)
STAGE0 = c.REPO / "results/gate5_stage0_feasibility_20261224"
OFFICIAL = dict(math=("math_500", dict(level1=43, level2=90, level3=105, level4=128, level5=134)), aime=("aime24_25_60", dict(aime24=30, aime25=30)),
                lcb=("lcb_v6_increment_175", dict(easy=43, medium=52, hard=80)))
FAMILY = {"mage": "MAGE", "sparse_d": "Sparse-dLLM", "step_dllm": "Step-dLLM", "flashblock": "FlashBlock", "risa": "RISA", "blasst": "BLASST"}
FILES = ("summary.md", "exploration_log.md", "component_before_after_1755mhz.csv", "e2e_before_after_1755mhz.csv", "dg_full_graph_crossover_1755mhz.csv",
         "official_kernel_comparison_1755mhz.csv", "sota_selection_overhead_1755mhz.csv", "parity_verification.json", "stage2_cost_projection.json",
         "gpu_release_verification.json", "privacy_scan.json", "receipt.json")
TAGS = {}


def load(folder, name, kind):
    """A measurement file by the tag chosen for its kind (``--tags kind=tag``; default ``final``), or ``None``."""
    p = c.STUDY / folder / f"{name}_{TAGS.get(kind, {'parity_short': 'final_short', 'dg_parity': 'final_parity'}.get(kind, 'final'))}.json"
    if not p.exists():
        print(f"missing: {c.rel(p)}")
        return None
    return dict(c.read(p), _file=c.rel(p))


def r(x, n=3):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


# ------------------------------------------------------------------------------------------------ components
def limit(nbytes, macs=0., kind="bf16", exps=0.):
    """``(us, what limits)`` for one launch group."""
    return max((1e6 * nbytes / HBM, "HBM"), (1e6 * macs / MACS[kind], f"{kind.upper()} tensor cores"), (1e6 * exps / (16 * CLOCK), "exponentials"))


def limits(model, B, L, rec):
    """Hardware limit of each component, per layer (LM head: per step)."""
    s = c.SHAPE[model]
    NH, NKV, H, U, KV, T = s["NH"], s["NKV"], s["H"], B * s["NH"], B * s["NKV"], -(-L // 64)
    rows, m0 = 32 * B, T - 1
    qkv, o = (NH + 2 * NKV) * 128 * H, NH * 128 * H
    if model == "sdar":
        ffn, active = 3 * 12288 * H, 3 * 12288 * H
    else:                                                                  # experts read by the batch; 8 + 1 shared per row
        one = 3 * 512 * H
        ffn, active = (float(np.mean(rec["experts_per_layer"])) + 1) * one, 9 * one
    out = dict(discovery=limit(KV * m0 * 64 * 128 + KV * 64 * 256, U * 32 * L * 128, "fp8", U * 32 * L),
               allocator_pack=limit(U * T * 32 * 4), dense_attention=limit(KV * L * 512, U * 32 * L * 256),
               network=limit(2 * (qkv + o + ffn) + 2 * s["VOCAB"] * H / s["L"], rows * (qkv + o + active + s["VOCAB"] * H / s["L"])),
               ffn=limit(2 * ffn, rows * active), projections=limit(2 * (qkv + o), rows * (qkv + o)), lm_head=limit(2 * s["VOCAB"] * H, rows * s["VOCAB"] * H))
    if rec.get("tiles"):
        out["sparse_consumer"] = limit(rec["tiles"]["read_per_layer"] * 64 * 512, rec["tiles"]["kept_per_layer"] * 64 * 32 * 256)
    return out


def geometry(name):
    model, rest = name.split("_")
    return (model, *map(int, rest.split("x")))


def component_rows():
    rows = []
    for m in ("sdar", "llada"):
        old, new, live = load("bench", f"before_{m}", "before"), load("bench", f"after_{m}", "after"), load("bench", f"live_{m}", "live")
        if not old or not new:
            continue
        for name, b in new["results"].items():
            a = old["results"].get(name)
            if a is None:
                continue
            _, B, L = geometry(name)
            n, lim = b["layers"], limits(m, B, L, b)
            x, y = {k: 1e3 * v["ms"] / n for k, v in a["stats"].items()}, {k: 1e3 * v["ms"] / n for k, v in b["stats"].items()}
            sx, sy = {k: 1e3 * v / n for k, v in a["steps"].items()}, {k: 1e3 * v / n for k, v in b["steps"].items()}

            def add(part, before, after, bound=None, note=""):
                us, kind = lim.get(bound, (None, ""))
                rows.append(dict(model=m, geometry=name, component=part, unit="us/layer", before=r(before, 2), after=r(after, 2), speedup=r(before / after, 3) if before and after else "",
                                 limit_us=r(us, 2), limited_by=kind, before_pct_of_limit=r(100 * us / before, 1) if us and before else "",
                                 after_pct_of_limit=r(100 * us / after, 1) if us and after else "", note=note))
            add("FP8 store", x["fp8_pass"], max(0., sy["commit"] - sy["commit_plain"]), note="before: a launch of its own; after: extra time of a commit pass that also stores FP8 keys")
            add("fast_lse discovery", x["disc"], y["disc"], "discovery")
            add("allocator + pack", x["rank_commit"] + x["pack"], y["select"] - y["disc"], "allocator_pack", "after: selection launch minus its scan; limit counts only the table reads")
            add("selection, whole chain", x["disc"] + x["rank_commit"] + x["pack"], y["select"])
            add("sparse attention consumer", x["attn_held"], y["attn_held"], "sparse_consumer", "95% skip, independent maps per query head")
            add("dense attention", sx["attn_dense"], y["attn_dense"], "dense_attention")
            add("fused Commit + Step 0 attention", sx["attn_fused"], y["attn_fused"], "dense_attention", "one read of K and V")
            add("MoE/FFN + norms + projections", sx["dense"] - sx["attn_dense"], sy["dense"] - y["attn_dense"], "network", "dense step minus attention, LM head and embedding included")
            for part, key, bound in (("  norm + q/k/v product + store", "qkv_store", None), ("  output projection", "o_proj", None), ("  norm + FFN or experts", "mlp", "ffn")):
                add(part, None, y.get(key), bound)
            rows.append(dict(model=m, geometry=name, component="  LM head", unit="us/step", before="", after=r(1e3 * b["stats"]["head"]["ms"], 1), speedup="", limit_us=r(lim["lm_head"][0], 1),
                             limited_by=lim["lm_head"][1], before_pct_of_limit="", after_pct_of_limit=r(100 * lim["lm_head"][0] / (1e3 * b["stats"]["head"]["ms"]), 1), note=""))
            rows.append(host_row(m, name, live))
    parts, full = load("bench", "dg_parts", "dg_parts"), load("bench", "dg_full", "dg")
    whole = (full or {}).get("results", {}).get("steps", {})
    for n, rec in (parts or {}).get("results", {}).items():
        us = {k: 1e3 * v["ms"] / 5 for k, v in rec["stats"].items()}
        L, T = rec["visible_tokens"], -(-rec["visible_tokens"] // 64)
        disc, dense, pack = limit(2 * 64 * (T - 4) * 512, 16 * 256 * L * 512, "fp8", 16 * 256 * L), limit(2 * L * 2048, 16 * 256 * L * 1024), limit(32 * T * 128 * 4)
        held = limit(rec["tiles_read"] * 64 * 2048, rec["tiles_kept"] * 64 * 128 * 1024)
        for part, before, after, (bound, kind), note in (
                ("FP8 store", us["before_fp8_store"], max(0., us["select_store"] - us["select"]), (None, ""), "one canvas of new keys; after: extra time of a selection launch that also copies them"),
                ("fast_lse discovery", us["before_discovery"], us["disc"] - us["bos"], disc, "the FP8 scan and the exact canvas tiles"),
                ("allocator + pack", us["before_anchor"] - us["before_discovery"] + us["before_pages"], us["select"] - us["disc"] + us["bos"], pack, "with the token-0 logits; limit counts only the table reads"),
                ("selection, whole chain", us["before_anchor"] + us["before_pages"], us["select"], (None, ""), ""),
                ("sparse attention consumer", us["before_held"], us["held"], held, "pinned FlashAttention-4 kernel on both sides; after includes the query layout step"),
                ("dense attention", us["before_dense"], us["before_dense"], dense, "native FlashAttention-4, unchanged")):
            rows.append(dict(model="dg", geometry=f"dg_1x{n}", component=part, unit="us/layer", before=r(before, 2), after=r(after, 2), speedup=r(before / after, 3) if after else "",
                             limit_us=r(bound, 2), limited_by=kind, before_pct_of_limit=r(100 * bound / before, 1) if bound else "",
                             after_pct_of_limit=r(100 * bound / after, 1) if bound and after else "", note=note))
        if n in whole:                                                     # both sides are dense steps in FULL graphs, on vLLM's and on the native layers
            before, after = (1e3 * whole[n]["stats"][f"{k}:dense"]["ms"] / 30 - us["before_dense"] / 6 for k in ("vllm", "native"))
            rows.append(dict(model="dg", geometry=f"dg_1x{n}", component="MoE/FFN + norms + projections", unit="us/layer", before=r(before, 2), after=r(after, 2), speedup=r(before / after, 3), limit_us="", limited_by="",
                             before_pct_of_limit="", after_pct_of_limit="", note="dense step minus GLOBAL attention over 30 layers; includes LOCAL attention, LM head and vLLM's sampling step"))
        rows.append(dict(model="dg", geometry=f"dg_1x{n}", component="sampler / host sync", unit="us/step", before="", after="", speedup="", limit_us="", limited_by="", before_pct_of_limit="",
                         after_pct_of_limit="", note="vLLM's sampler and scheduler, unchanged and not timed on their own"))
    return rows


def host_row(m, name, live):
    """Host time per pass: wall clock of a continuous dense decode minus the device time of the same passes. It grows with the batch, not
    with the length, so the earlier value is the best dense run of Gate 2J with as many requests (16K prompts)."""
    out = dict(model=m, geometry=name, component="sampler / host sync", unit="us/pass", before="", after="", speedup="", limit_us="", limited_by="", before_pct_of_limit="", after_pct_of_limit="", note="")
    runs = [x for x in (live or {}).get("results", {}).get(name, {}).get("runs", []) if x["arm"] == "native_dense" and not x["paced"]]
    if runs:
        out["after"] = r(1e3 * sum(x["wall_ms"] - x["gpu_ms"] for x in runs) / sum(x["passes"] for x in runs), 1)
    old = [1e3 * (float(x["live_W_ms"]) - float(x["composed_ms"])) / float(x["lockstep_calls"])
           for x in csv_rows("results/gate2j_fusion_opt_confirm_20261222/final_report/attempt001/stage3_e2e_and_live_w_1755mhz.csv")
           if x["section"] == "live_wall_clock" and x["geometry"] == f"{m}_{geometry(name)[1]}x16384" and x["arm"].startswith("dense") and x["live_W_ms"]]
    if old and runs:
        out.update(before=r(min(old), 1), speedup=r(min(old) / out["after"], 2), note="before: fastest dense live run of Gate 2J at the same batch size, 16K prompts")
    return out


def csv_rows(path):
    import csv
    with open(c.REPO / path) as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------ whole steps and decodes
def costs(steps, native):
    """Cost of each kind of pass, for dense decoding (no FP8 keys) and for Stable-dLLM."""
    x = dict(dense=steps["dense"], held=steps["held"], full=steps["refresh"], allkept=steps["allkept"], commit_fp8=steps["commit"])
    plain = dict(commit=steps.get("commit_plain", steps["commit"]), fused=steps.get("fused_plain", steps["fused"]))
    return {**x, **plain}, {**x, "commit": steps["commit"], "fused": steps["fused"]}


def e2e_rows():
    from statistics import mean
    from experiments import gate2j_analyze as an
    rows, steps = [], []
    for m in ("sdar", "llada"):
        old, new, live = load("bench", f"before_{m}", "before"), load("bench", f"after_{m}", "after"), load("bench", f"live_{m}", "live")
        if not old or not new:
            continue
        for name, b in new["results"].items():
            a = old["results"].get(name)
            if a is None:
                continue
            for k in ("dense", "commit_plain", "commit", "fused_plain", "fused", "held", "refresh", "allkept"):
                x, y = a["steps"].get(k.replace("_plain", "")), b["steps"].get(k)
                if y:
                    steps.append(dict(section="pass", model=m, geometry=name, item=k, before_ms=r(x, 4), after_ms=r(y, 4), speedup=r(x / y, 3)))
            share = lambda s, st, att, step: 100 * (st[att]["ms"] if att in st else s[att]) / s[step]
            steps.append(dict(section="attention_share_pct", model=m, geometry=name, item="dense step", before_ms=r(100 * a["steps"]["attn_dense"] / a["steps"]["dense"], 1),
                              after_ms=r(share(b["steps"], b["stats"], "attn_dense", "dense"), 1), speedup=""))
            steps.append(dict(section="attention_share_pct", model=m, geometry=name, item="held step", before_ms=r(share(a["steps"], a["stats"], "attn_held", "held"), 1),
                              after_ms=r(share(b["steps"], b["stats"], "attn_held", "held"), 1), speedup=""))
            for k, v in b.get("counters", {}).items():                          # hardware counters, percent of the data-sheet limits
                steps += [dict(section=f"measured_{what}_in_use_pct", model=m, geometry=name, item=k, before_ms="", after_ms=v[f"{what}_pct"], speedup="") for what in ("memory", "tensor")]
            for work, panel, group in an.WORKLOADS[m]:
                tr = an.workload_calls(m, panel, group)
                arms = {"dense_std": "native_dense", "dense_fused": "native_dense", "fix@95": "fix@95", "a4b:c2:r4": "a4b:c2:r4"}
                keys = set.intersection(*(set(tr[t]) for t in arms.values()))
                same, own = {}, {}
                for side, s in (("before", a["steps"]), ("after", b["steps"])):
                    dense, stable = costs(s, side == "after")
                    for arm, traj in arms.items():
                        cost = dense if arm.startswith("dense") else stable
                        own[side, arm] = mean(an.decode_ms(arm, tr[traj][k], cost) for k in keys)
                        same[side, arm] = mean(an.decode_ms(arm, tr["fix@95"][k], cost) for k in keys)
                for side in ("before", "after"):
                    best_same, best_own = (min(t[side, x] for x in ("dense_std", "dense_fused")) for t in (same, own))
                    for arm, traj in arms.items():
                        N, C = mean(sum(tr[traj][k]) for k in keys), mean(len(tr[traj][k]) for k in keys)
                        rows.append(dict(section="composed", model=m, geometry=name, workload=work, side=side, arm=arm, items=len(keys), C=r(C, 2), N=r(N, 1),
                                         decode_ms=r(own[side, arm], 2), ms_per_step=r(own[side, arm] / N, 4), ms_per_canvas=r(own[side, arm] / C, 2),
                                         equal_step_speedup_vs_best_dense=r(best_same / same[side, arm], 4), own_step_speedup_vs_best_dense=r(best_own / own[side, arm], 4),
                                         speedup_vs_same_arm_before=r(own["before", arm] / own[side, arm], 4)))
            for arm, s in (live or {}).get("results", {}).get(name, {}).get("summary", {}).items():
                rows.append(dict(section="live", model=m, geometry=name, workload="exposed 32K prompts", side="after", arm=arm.replace("fix@95@95", "fix@95"), items="", C="", N="", decode_ms=s["wall_ms"],
                                 ms_per_step=s["ms_per_request_step"], ms_per_canvas=r(s["ms_per_request_step"] * s["steps_per_block"], 3),
                                 equal_step_speedup_vs_best_dense=s["speedup_per_step"], own_step_speedup_vs_best_dense=s["speedup_wall"], speedup_vs_same_arm_before="",
                                 live_over_gpu=s["live_over_gpu"], min_mhz=s["min_mhz"], continuous_ms_per_step=s["continuous"]["ms_per_request_step"],
                                 continuous_equal_step_speedup=s["continuous"]["speedup_per_step"], continuous_min_mhz=s["continuous"]["min_mhz"]))
    return rows, steps


# ------------------------------------------------------------------------------------------------ DiffusionGemma
def cycle_ms(ms, calls=8, canvases=8):
    """Mean step of ``a2:carry:r4`` for ``canvases`` canvases of ``calls`` steps."""
    from experiments.gate2i_policy import action, parse
    spec = parse("a2:carry:r4")
    kinds = [action(spec, k, t) for k in range(1, canvases + 1) for t in range(1, calls + 1)]
    return sum(ms["refresh"] if x == "full" else ms["held"] for x in kinds) / len(kinds)


def crossover(points):
    """First length at which ``gain`` (dense minus sparse) turns positive, by linear interpolation. Lengths: cached tokens for steps, prompt tokens for requests."""
    points = sorted(points)
    if points[0][1] > 0:
        return f"<= {points[0][0]}"
    for (a, x), (b, y) in zip(points, points[1:]):
        if x <= 0 < y:
            return round(a + (b - a) * -x / (y - x))
    return f"> {points[-1][0]}"


def dg_rows():
    """One row per prompt length and set of layers (``native``: every layer's second half in two launches, ``vllm``: vLLM's modules)."""
    full, piece, parts = load("bench", "dg_full", "dg"), load("bench", "dg_piecewise", "dg"), load("bench", "dg_parts", "dg_parts")
    rows, stars = [], {}
    if not full:
        return rows, {}
    pick = lambda f, n, path, layers, arm: [x for x in (f or {}).get("results", {}).get("live", []) if (x["length"], x["path"], x["layers"], x["arm"]) == (n, path, layers, arm)]
    med = lambda v: float(np.median([x["S_over_N_ms"] for x in v])) if v else None
    steps, prompts = full["results"].get("steps", {}), sorted({x["length"] for x in full["results"].get("live", []) or [dict(length=0)]})
    for layers in ("native", "vllm"):
        gains = dict(step=[], live=[], live_before=[])
        for key, rec in sorted(steps.items(), key=lambda x: int(x[0])):
            # the longest prompt is cut to leave room for the output; the timed step is one of the request's second canvas, so it sees 256 tokens more
            n, cached = max(x for x in prompts if x <= int(key)), rec["prompt_tokens"]
            ms = {k.split(":")[1]: v["ms"] for k, v in rec["stats"].items() if k.startswith(layers + ":")}
            stable, used = cycle_ms(ms), rec.get("counters", {}).get(f"{layers}:dense", {})  # hardware counters of the dense step
            attn = (parts or {}).get("results", {}).get(key, {}).get("stats", {}).get("before_dense", {}).get("ms")
            d, k, s = (med(pick(full, n, "new", layers, a)) for a in ("dense", "allkept_fa4", "a2:carry:r4"))
            pd, ps = med(pick(piece, n, "new", "vllm", "dense")), med(pick(piece, n, "frozen", "vllm", "a2:carry:r4"))
            rows.append(dict(prompt_tokens=n, cached_tokens=cached, layers=layers, full_dense_ms=r(ms["dense"], 3), full_allkept_ms=r(ms["allkept"], 3),
                             allkept_over_dense_pct=r(100 * (ms["allkept"] / ms["dense"] - 1), 2), full_held_ms=r(ms["held"], 3), full_refresh_ms=r(ms["refresh"], 3),
                             full_stable_mean_ms=r(stable, 3), step_speedup_vs_full_dense=r(ms["dense"] / stable, 3), live_dense_S_over_N_ms=r(d), live_allkept_S_over_N_ms=r(k),
                             live_stable_S_over_N_ms=r(s), live_speedup_vs_full_dense=r(d / s, 3) if d and s else "", piecewise_dense_S_over_N_ms=r(pd),
                             piecewise_frozen_stable_S_over_N_ms=r(ps), stable_full_vs_piecewise_speedup=r(ps / s, 3) if ps and s else "",
                             before_speedup_vs_full_dense=r(d / ps, 3) if d and ps else "", global_attention_share_pct=r(100 * attn / ms["dense"], 1) if attn else "",
                             dense_memory_in_use_pct=used.get("memory_pct", ""), dense_gb_per_step=used.get("gb_per_replay", ""),
                             live_min_mhz=min([x["min_mhz"] for x in full["results"].get("live", []) if x["length"] == n and x["layers"] == layers] or [0]),
                             timed_captures=max([x["captures_inside"] for x in full["results"].get("live", []) if x["length"] == n] or [0])))
            gains["step"].append((cached, ms["dense"] - stable))
            if d and s:
                gains["live"].append((n, d - s))
            if d and ps:
                gains["live_before"].append((n, d - ps))
        stars[layers] = {k: crossover(v) for k, v in gains.items() if v}
    return rows, stars


# ------------------------------------------------------------------------------------------------ other methods' kernels
def official_rows():
    kernels, select = load("bench", "official_kernels", "official_kernels"), load("bench", "official_select", "official_select")
    rows, by = [], {}
    for x in (kernels or {}).get("rows", []):
        by.setdefault((x["model_geometry"], x["batch"], x["length"], x["calls_per_graph"], x["skip"]), {})[x["kernel"]] = x
    for (m, B, L, calls, skip), k in by.items():
        if not skip:
            continue
        dense, sdpa = by[m, B, L, calls, ""], by[m, B, L, 1, ""]["sdpa_flash_dense"]
        for kind in ("independent", "real", "shared"):
            o = k[f"ours_{kind}"]
            rows.append(dict(model_geometry=m, batch=B, length=L, skip=skip, calls_per_graph=calls, our_map=kind, tiles_read_per_kv_head=o["kv_tiles_read"], ours_us=o["us"], before_us=k[f"before_{kind}"]["us"] if f"before_{kind}" in k else "",
                             mage_triton_us=k["mage_triton"]["us"], sparsed_flex_us=k["sparsed_flex"]["us"], speedup_vs_mage=r(k["mage_triton"]["us"] / o["us"], 3),
                             speedup_vs_sparsed=r(k["sparsed_flex"]["us"] / o["us"], 2), beats_both=o["us"] < min(k["mage_triton"]["us"], k["sparsed_flex"]["us"]),
                             ours_dense_us=dense["ours_dense"]["us"], fa4_dense_us=dense["fa4_dense"]["us"], sdpa_dense_us=sdpa["us"],
                             min_mhz=min(v["min_mhz"] for v in k.values())))
    rows.sort(key=lambda x: (x["model_geometry"] != "sdar", x["length"], x["batch"], x["calls_per_graph"], x["skip"], x["our_map"]))
    return rows, (select or {}).get("rows", [])


# ------------------------------------------------------------------------------------------------ parity
def parity():
    """``gates`` must all hold for the gate to close. ``bars``: agreement of whole-model logits with the earlier path, as set before the
    runs; a missed one stays on record with the distances of both paths to FP32."""
    out, gates, bars = dict(gate=c.GATE, utc=c.utc()), {}, {}
    for suite in ("suite", "dg_suite"):
        f = load("bench", f"parity_{suite}", "parity")
        if f:
            out[f"kernels_{suite}"] = dict(file=f["_file"], git_commit=f["git_commit"], cases=f["cases"], failed=f["failed"], results=f["results"])
            gates[f"kernels_{suite}"] = not f["failed"]
    out["full_model_steps"] = {}
    for m, kind in ((m, kind) for m in ("sdar", "llada") for kind in ("parity", "parity_short")):          # long contexts, short prompts
        f = load("bench", f"parity_{m}", kind)
        if f:
            out["full_model_steps"][f"{m}_{kind}"] = dict(file=f["_file"], results=f["results"])
            gates[f"{m}_{kind}: held step equals refresh step"] = all(x["held_equals_refresh"] and x["same_bits_without_overlap"] for x in f["results"].values())
            for k, x in f["results"].items():
                bars[f"{k}: logit cosine >= 0.999, dense and fused"] = x["ok"]
    if f := load("bench", "fp32_llada", "parity"):
        out["llada_distance_to_fp32"] = dict(file=f["_file"], unit="1 - cosine of the logits of a 32-token block; median over the states", states=len(f["results"]["states"]), median=f["results"]["median"])
    runs, repeats = {}, {}
    for mode in ("full", "piecewise"):
        f = load("bench", f"dg_{mode}", "dg")
        same = f if mode == "full" else load("bench", f"dg_{mode}", "dg_parity")       # run again with the sampler's block sizes of the other build
        for x in (f or {}).get("results", {}).get("live", []):
            repeats.setdefault((mode, x["path"], x["layers"], x["arm"], x["length"]), []).append(x["output_sha256"])
        for x in (same or {}).get("results", {}).get("parity", []):
            runs[mode, x["path"], x["layers"], x.get("sampler", "native"), x["arm"], x["item"], x["length"]] = x["output_sha256"], x["N"]
    if runs:
        def compare(first, second):
            """Outputs of ``first`` = (build, path, layers, sampling step, arm) and ``second`` on the same prompts."""
            pairs = [(k[5:], v, runs[(*second, *k[5:])]) for k, v in runs.items() if k[:5] == first and (*second, *k[5:]) in runs]
            differ = [dict(item=i, prompt_tokens=n, steps=[v[1], w[1]]) for (i, n), v, w in pairs if v[0] != w[0]]
            name = f"{' '.join(first)} = {' '.join(second)}"
            out.setdefault("dg_outputs", []).append(dict(compared=name, requests=len(pairs), identical=len(pairs) - len(differ), different=differ))
            if pairs:
                gates["dg: " + name] = not differ
        sparse = "a2:carry:r4", "fix@95"
        for mode, layers, step in (("full", "native", "native"), ("full", "vllm", "native"), ("piecewise", "vllm", "native"), ("piecewise", "vllm", "observed")):
            compare((mode, "new", layers, step, "allkept_fa4"), (mode, "new", layers, step, "dense"))
        for arm in ("dense", "allkept_fa4", *sparse):
            compare(("piecewise", "new", "vllm", "observed", arm), ("piecewise", "frozen", "vllm", "observed", arm))
            compare(("piecewise", "new", "vllm", "native", arm), ("piecewise", "new", "vllm", "observed", arm))
            compare(("full", "new", "vllm", "native", arm), ("piecewise", "new", "vllm", "native", arm))             # vLLM's two builds, its own dense path included
    if repeats:                                                            # the same request again, on other pages of the KV cache
        changed = [":".join(map(str, k)) for k, v in repeats.items() if len(set(v)) > 1]
        out["dg_repeated_requests"] = dict(requests=len(repeats), runs_of_each=min(map(len, repeats.values())), changed=changed)
        gates["dg_requests_repeat"] = not changed
    out["compiled_runner_vs_audited"] = {}
    for m in ("sdar", "llada"):
        f = load("runs", f"compare_{m}", "compare")
        if f:
            out["compiled_runner_vs_audited"][m] = dict(file=f["_file"], by_arm=f["by_arm"])
    return dict(out, gates=gates, bars=bars, missed_bars=[k for k, x in bars.items() if not x], all_gates_passed=bool(gates) and all(gates.values()))


# ------------------------------------------------------------------------------------------------ Stage 2 hours
def probe(model, panel):
    return c.load_jsonl(STAGE0 / "probe/attempt001/dense" / model / f"{panel}.jsonl")


def projection():
    old, out = c.read(STAGE0 / "final_report/attempt001/cost_projection.json"), {}
    lengths, taken = c.read(STAGE0 / "private/lbv1_lengths.json"), c.read(STAGE0 / "final_report/attempt001/cost_projection.json")["panels"]
    window = dict(sdar=32768, llada=131072)
    for m in ("sdar", "llada"):
        f = load("runs", f"engine_{m}", "engine")
        if not f:
            continue
        recs = {(x["panel"], x["arm"]): x for x in f["records"] if x["kind"] == "speed"}
        slots, res = f["records"][0]["slots"], {}
        fills = np.array([p for x in recs.values() for p in x["prompts"]], float)
        per_prompt = np.polyfit(fills[:, 0] / 1e4, fills[:, 1], 2) if len(fills) else np.zeros(3)
        for panel, (name, counts) in OFFICIAL.items():                      # answers of thousands of tokens, short prompts
            rows = probe(m, panel)
            by = {s: [x for x in rows if x["stratum"] == s] for s in counts}
            N = sum(n * np.mean([x["N"] for x in by[s] or rows]) for s, n in counts.items())
            res[name] = {}
            for (p, arm), x in recs.items():
                if p == panel:
                    ratio = x["steps"] / recs[panel, "native_dense"]["steps"]
                    res[name][arm] = N * ratio * x["ms_per_step"] / 3.6e6
        task, dense = taken["longbench_v1_3750"][m]["per_task"], recs["lbv1", "native_dense"]
        N = sum(task[t]["items"] * task[t]["steps_per_item"] for t in lengths)
        P = np.minimum(np.concatenate([np.array(by[m], float) for by in lengths.values()]), window[m])
        prefill = float(np.polyval(per_prompt, P / 1e4).clip(0.).sum()) / 3600
        res["longbench_v1_3750"] = {arm: N * x["steps"] / dense["steps"] * x["ms_per_step"] / 3.6e6 for (p, arm), x in recs.items() if p == "lbv1"}
        grid = {}
        for panel, by in res.items():
            sota = {FAMILY[a.split(":")[1].split("@")[0]]: h for a, h in by.items() if a.startswith("sota:")}
            stable = next(h for a, h in by.items() if a.startswith("a4b"))
            pre = prefill if panel.startswith("longbench") else 0.
            grid[panel] = dict(dense_h=by["native_dense"], stable_each_h=stable, sota_h=sota, sota_6_h=sum(sota.values()), shared_prefill_h=pre,
                               total_h=pre + by["native_dense"] + 3 * stable + sum(sota.values()), old_total_h=taken[panel][m]["total_h"])
        out[m] = dict(file=f["_file"], slots=slots, panels=grid, total_h=sum(x["total_h"] for x in grid.values()), extra_h_if_prompts_are_not_shared=9 * prefill)
    out["dg"] = dg_projection(taken)
    new = sum(x["total_h"] for x in out.values() if x)
    return dict(gate=c.GATE, utc=c.utc(), unit="H100 hours, one seed, every official item, 10 arms (dense, Stable-dLLM at 3 skip levels, 6 published methods)",
                old=dict(total_h=old["options"]["full_grid"]["total_h"], per_model=old["options"]["full_grid"]["per_model"], runner="one request at a time, audited runners"),
                new=dict(total_h=new, per_model={m: x["total_h"] for m, x in out.items() if x}, models=out), targets=dict(required_below=60., stretch_below=40.),
                method=["steps per item: Stage 0 dense probe runs weighted by the official strata, LongBench steps per task from the Stage 0 cost model; other arms scaled by their measured steps on the same probe items",
                        "time per step: measured on the same probe items on the compiled engine with 8 slots at the locked 1755 MHz, tile and token selection of every arm included",
                        "LongBench: the probe prompts are about as long as the official ones when weighted by steps, and most slots were empty while they were timed, so the price is on the high side",
                        "LongBench prompts are written once and shared by all ten arms (SDAR, LLaDA); extra_h_if_prompts_are_not_shared is the price of not doing so", "the three Stable-dLLM skip levels are priced at the measured level"], **c.git_identity())


def dg_probe_ms():
    """Milliseconds per call of the Stage 0 dense runs on short prompts."""
    rows = [x for p in ("math", "lcb", "aime") for x in probe("dg", p)]
    return 1e3 * sum(x["S_seconds"] for x in rows) / sum(x["N"] for x in rows)


def dg_projection(old):
    """DiffusionGemma: dense and Stable-dLLM in FULL graphs with the native layers, the published methods on the unchanged
    PIECEWISE runner. The hours scale with the measured time per call at the shortest prompt length."""
    full = load("bench", "dg_full", "dg")
    if not full:
        return None
    live = [x for x in full["results"].get("live", []) if x["path"] == "new" and x["layers"] == "native"]
    med = lambda n, a: float(np.median([x["S_over_N_ms"] for x in live if x["length"] == n and x["arm"] == a]))
    short = min(x["length"] for x in live)
    # Time per step of a whole request includes its commit passes, so it falls with the number of steps per canvas; the ratio of the two methods
    # comes from the replayed steps instead.
    ms = {k.split(":")[1]: v["ms"] for k, v in full["results"]["steps"][str(short)]["stats"].items() if k.startswith("native:")}
    ratio, faster, grid = cycle_ms(ms) / ms["dense"], med(short, "dense") / dg_probe_ms(), {}
    for panel in ("longbench_v1_3750", *(x[0] for x in OFFICIAL.values())):
        o = old[panel]["dg"]
        pre = o.get("prefill_once_h", 0.)
        dense = (o["dense_h"] - pre) * faster + pre
        stable = (dense - pre) * ratio + pre
        grid[panel] = dict(dense_h=dense, stable_each_h=stable, sota_h=o["sota_h"], sota_6_h=o["sota_6_h"], total_h=dense + 3 * stable + o["sota_6_h"], old_total_h=o["total_h"])
    return dict(stable_over_dense_step=ratio, dense_step_over_stage0=faster, measured_at_prompt_tokens=short, panels=grid, total_h=sum(x["total_h"] for x in grid.values()),
                note="one request at a time (vLLM build of Gate 2S-2); published methods keep their Stage 0 times")


def rounded(x):
    return {k: rounded(v) for k, v in x.items()} if isinstance(x, dict) else [rounded(v) for v in x] if isinstance(x, (list, tuple)) else round(x, 4) if isinstance(x, float) else x


# ------------------------------------------------------------------------------------------------ output
def markdown(rows, columns=None):
    if not rows:
        return "(no rows)"
    columns = columns or list(rows[0])
    head = "| " + " | ".join(columns) + " |\n|" + "---|" * len(columns)
    return head + "".join("\n| " + " | ".join(str(x.get(k, "")) for k in columns) + " |" for x in rows)


def write_csv(name, rows):
    if rows:
        keys = list(dict.fromkeys(k for x in rows for k in x))
        c.FINAL.mkdir(parents=True, exist_ok=True)
        path = c.FINAL / name
        path.unlink(missing_ok=True)
        c.write_csv(path, [{k: x.get(k, "") for k in keys} for x in rows])


def cmd_tables():
    comp, (e2e, steps), (dg, star), (kernels, select) = component_rows(), e2e_rows(), dg_rows(), official_rows()
    write_csv("component_before_after_1755mhz.csv", comp)
    write_csv("e2e_before_after_1755mhz.csv", steps + e2e)
    write_csv("dg_full_graph_crossover_1755mhz.csv", [dict(x, **{f"crossover_{b}": star[x["layers"]].get(a, "") for a, b in (("step", "from_steps"), ("live", "live"), ("live_before", "before"))}) for x in dg])
    write_csv("official_kernel_comparison_1755mhz.csv", kernels)
    write_csv("sota_selection_overhead_1755mhz.csv", select)
    c.write_public(c.FINAL / "parity_verification.json", rounded(parity()), exist_ok=True)
    plan = rounded(projection())
    c.write_public(c.FINAL / "stage2_cost_projection.json", plan, exist_ok=True)
    for title, rows in (("components", comp), ("passes", steps), ("decodes", [x for x in e2e if x["arm"] in ("dense_fused", "a4b:c2:r4", "native_dense", "a4b:c2:r4@95")]), ("dg", dg),
                        ("official kernels", kernels), ("selection", select)):
        print(f"\n## {title}\n{markdown(rows)}")
    print("\ncrossover", star, "\nstage 2", json.dumps(dict(old=plan["old"], new={k: v for k, v in plan["new"].items() if k != "models"}), indent=1))


def cmd_close(gpu_tests):
    from experiments.gate2m_common import scan_file
    release = c.read(c.FINAL / "gpu_release_verification.json")
    assert release["verified"] and release["lease_hours_total"] <= c.HARD_CAP_HOURS, "GPU release not verified"
    missing = [f for f in FILES[:10] if not (c.FINAL / f).exists()]
    assert not missing, missing
    par = c.read(c.FINAL / "parity_verification.json")
    assert par["all_gates_passed"], "a parity gate failed"
    frozen = c.assert_read_only() or c.read_only_clean()
    test = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not cuda", "tests/test_gate5_stage1a.py"], cwd=c.REPO, capture_output=True, text=True,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="src"))
    tests = re.sub(r" in .*", "", test.stdout.strip().splitlines()[-1])
    assert test.returncode == 0, tests
    scan = c.scan_tree(c.STUDY)
    code = [f for p in [*sorted((c.REPO / "experiments").glob("gate5_stage1a_*.py")), *sorted((c.REPO / "experiments/gate5_stage1a_kernels").rglob("*.c*")), c.REPO / "tests/test_gate5_stage1a.py"]
            for f in scan_file(p, c.rel(p)) if f["rule"] == "credential"]
    c.write_public(c.FINAL / "privacy_scan.json", dict(gate=c.GATE, study=c.rel(c.STUDY), utc=c.utc(), finding_count=len(scan["findings"]) + len(code), code_files_checked_for_credentials=True,
                                                       **dict(scan, findings=scan["findings"] + code)), exist_ok=True)
    assert scan["passed"] and not code, scan["findings"] + code
    mode = oct(c.PRIVATE.stat().st_mode & 0o777)
    assert mode == "0o700" and not c.PRIVATE_CACHE.exists()
    plan = c.read(c.FINAL / "stage2_cost_projection.json")
    receipt = dict(gate=c.GATE, decision=c.DECISION, status="complete", utc=c.utc(), **c.git_identity(), protocol=c.rel(c.PROTOCOL), lease_hours=release["lease_hours_total"],
                   hard_limit_met=True, gpu_release_verified=True, cpu_tests=tests, gpu_tests=gpu_tests, parity_gates_passed=True, parity_bars_missed=par["missed_bars"], read_only_clean=frozen, method_tuning="none", outputs_scored=False,
                   sealed_reserves_opened=[], stage2_hours=dict(old=plan["old"]["total_h"], new=plan["new"]["total_h"]), private_cache_purged=True, private_dir_mode=mode, pushed=False)
    c.write_public(c.FINAL / "receipt.json", receipt, exist_ok=True)
    c.write_public(c.FINAL / "final_complete.json", dict(gate=c.GATE, decision=c.DECISION, complete=True, utc=c.utc(), git_commit=receipt["git_commit"], branch=receipt["branch"], deliverables=list(FILES),
                                                         privacy_findings=0, gpu_release_verified=True, parity_gates_passed=True, parity_bars_missed=par["missed_bars"],
                                                         private_cache_purged=True, private_dir_mode=mode), exist_ok=True)
    print("complete |", tests, "|", scan["files_scanned"], "files scanned")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("tables", "close"))
    ap.add_argument("--tags", nargs="*", default=[], help="kind=tag of the measurement files (kinds: before after live parity parity_short dg dg_parts official_kernels official_select engine compare)")
    ap.add_argument("--gpu-tests", default="", help="result line of the GPU test run")
    a = ap.parse_args(argv)
    os.umask(0o022)
    TAGS.update(x.split("=") for x in a.tags)
    cmd_tables() if a.cmd == "tables" else cmd_close(a.gpu_tests)


if __name__ == "__main__":
    main()
