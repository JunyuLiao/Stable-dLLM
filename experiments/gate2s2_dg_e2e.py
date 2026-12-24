"""Gate 2S-2 (D-066) Stage 4: DiffusionGemma same-FA4-backend real-H100 5-GLOBAL attention E2E timing of all 22
arms at 32K / 90K / 128K (locked 1755 MHz, ``Gate()`` 0 timed captures / compiles, 15 randomized rounds x 10 repeats).

Per geometry one synthetic DG paged cache (``gate3_dg_e2e.State``: Gate 1.7 ``Geometry``, H = 16, H_kv = 2, D = 512,
R = 256 query rows) at the length / m0 of the longest real recorded request (``gate1_16_e2e.ragged_batch``) and the
REAL recorded first-refresh keep maps of the panel (5 GLOBAL layers):

* native dense (``dense_full_fix51994`` / ``dense_piecewise``, one attention kernel): paged FA4 at its best split;
* ``allkept_fa4``: ``ResidentPagedFA4`` with every tile kept;
* in-house ``geo``: real ragged ``ResidentPagedFA4`` held + full refresh (``dg_fp8_fast_lse_discovery`` +
  ``bos_phantom_inplace`` + ``select_principled_fast`` + resident repack + held) + FP8 commit / (N / C), amortized
  ``(1 - f) held + f refresh`` per layer;
* in-house ``em``: real held + exact GQA BF16 discovery + ``select_fused`` + repack + held;
* every SOTA arm (generous lower bound, 0 selection overhead): ``f_call_dense x 5 dense + (1 - f_call_dense) x
  min(sparse, 5 dense)``; sparse = balanced KV64 ``ResidentPagedFA4`` with ``ceil(p_sparse_opt x m0)`` optional tiles
  per unit + mandatory on every layer; ``*_d5``: 1 dense + 4 sparse layers; BLASST: BF16 QK^T scan of every tile +
  sparse, lower bound ``proxy - (k / m0) x scan`` floored at the sparse step.

Full-model estimate: ``(S/N of the dense_full_fix51994 clean GW-90K pass - 5 x dense layer ms at 90K) + arm 5-GLOBAL
ms/step`` (the LOCAL sliding-window / MoE / norm cost of a 256-token canvas is length-independent).

``bench`` (GPU) writes ``stage4_e2e/attempt001/dg_e2e.json`` + ``dg_sota_5global_e2e_h100.csv``; ``--synthetic``
runs the same code on planted-stress maps (pre-launch debugging, no real maps, no records needed).
"""
import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s2_common as c  # noqa: E402

L = len(c.GLOBAL)
DENSE_SPLITS = (1, 2, 4, 8, 16)
CELLS = (
    dict(cell="32K", panel="dg_ruler32k", sota_panel="dg_ruler32k", nc_panel=None,
         maps={c.GEO95: c.GEO95, c.GEO90: c.GEO90, "em:2": "em:2"}),
    dict(cell="90K", panel="dg_gw90k", sota_panel="dg_ruler128k", nc_panel="dg_gw90k",
         maps={c.GEO95: "primal_b64", c.GEO90: "primal_b128", "em:2": "em2b_b128"}),
    dict(cell="128K", panel="dg_ruler128k", sota_panel="dg_ruler128k", nc_panel=None,
         maps={c.GEO95: c.GEO95, c.GEO90: c.GEO90, "em:2": "em:2"}),
)
GW_ROWS = ("primal_b64", "primal_b128", "em2b_b128")


# ================================================================================================ records
def records(panel, arm, phase="audit"):
    stage = c.PANEL_STAGE[panel]
    return c.load_jsonl(stage / panel / phase / c.arm_dir(arm) / "records.jsonl")


def common_keys(panel, arms, phase="audit"):
    sets = [{r["item_key"] for r in records(panel, a, phase)} for a in arms]
    sets = [s for s in sets if s]
    return set.intersection(*sets) if sets else set()


def arm_inputs(panel, arm, keys=None):
    """Cohort sums over the arm's records on ``panel`` (restricted to ``keys``): N / C, refresh fraction f,
    SOTA schedule, EffKV / call and / canvas."""
    recs = [r for r in records(panel, arm) if keys is None or r["item_key"] in keys]
    if not recs:
        return None
    N, C = sum(r["N"] for r in recs), sum(r["C"] for r in recs)
    accs = [r["accounting"] for r in recs]
    out = dict(arm=arm, panel=panel, n=len(recs), N=N, C=C, N_over_C=N / max(C, 1), effkv_class=c.method_class(arm))
    if c.Arm(arm).kind in ("geo", "em", "allkept"):
        out["f"] = sum(a["refresh_layer_calls"] for a in accs) / max(1, sum(a["denoise_layer_calls"] for a in accs))
    if c.Arm(arm).kind == "sota":
        out["schedule"] = c.schedule_of(arm, accs, N, C)
    out.update(c.effkv_aggregate(arm, accs, N, C))
    return out


# ================================================================================================ maps
def balanced_map(U, T, m0, k, gen):
    """``[U, T]``: mandatory ``[m0, T)`` + exactly ``k`` uniformly random optional tiles per unit."""
    import torch
    rank = torch.rand((U, m0), generator=gen).argsort(dim=1).argsort(dim=1)
    keep = torch.zeros(U, T, dtype=torch.bool)
    keep[:, m0:] = True
    keep[:, :m0] = rank < k
    return keep


def real_maps(cell):
    from experiments import gate1_16_e2e as e16
    events = {name: e16.first_events(c.REAL_MAPS / cell["panel"] / c.arm_dir(src), L)
              for name, src in cell["maps"].items()}
    maps, meta = e16.ragged_batch(events, 1, L, order=c.GEO95, mandatory=4)
    return {k: [m.bool() for m in v] for k, v in maps.items()}, meta


def synthetic_maps(length, budget95):
    from experiments import gate3_dg_e2e as e3
    tiles = math.ceil(length / 64)
    st = e3.State(length, tiles - 4, plant=11)
    m95 = e3.primal_maps(st, budget95)
    m90 = e3.primal_maps(st, 2 * budget95)
    em = e3.primal_maps(st, 2 * budget95)
    meta = dict(length=length, tiles=tiles, m0=tiles - 4, source="planted stress (synthetic debugging)")
    del st
    return {c.GEO95: m95, c.GEO90: m90, "em:2": em}, meta


# ================================================================================================ one geometry
def bench_cell(cell, gate, args, synthetic=False):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate3_dg_e2e as e3
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    from experiments.gate3_stage1 import time_ops
    t0 = time.time()
    if synthetic:
        length = cell["length"]
        tiles = math.ceil(length / 64)
        maps, meta = synthetic_maps(length, prefix_budget(tiles, 4, 0.95))
    else:
        maps, meta = real_maps(cell)
    length, m0 = meta["length"], meta["m0"]
    st = e3.State(length, m0)
    T, U, G = st.T, st.units, st.G
    assert T == meta["tiles"] and all(m.shape == (U, T) for v in maps.values() for m in v)
    mand = T - m0
    gw = cell["cell"] == "90K"
    budgets = {c.GEO95: 64 if gw else prefix_budget(T, mand, 0.95), c.GEO90: 128 if gw else prefix_budget(T, mand, 0.90)}
    b_em = min(m0, 128 if gw else 2 * prefix_budget(T, mand, 0.95))
    # ---- inputs (records)
    rows_in = {}
    if not synthetic:
        panel = cell["panel"]
        keys = None
        for a in c.ARMS22:
            if c.Arm(a).kind == "sota":
                rows_in[a] = arm_inputs(cell["sota_panel"], a)
            elif gw and a in cell["maps"]:
                rows_in[a] = arm_inputs(panel, cell["maps"][a], keys)
            elif gw and a in (c.DENSE_PW,):
                rows_in[a] = arm_inputs(panel, c.DENSE_FULL, keys)
            else:
                rows_in[a] = arm_inputs(panel, a, keys)
        if gw:
            for a in GW_ROWS:
                rows_in[a] = arm_inputs(panel, a, keys)
            nc_ref = arm_inputs(panel, "allkept_fa4") or arm_inputs(panel, c.DENSE_FULL)
            for a in c.ARMS22:
                if c.Arm(a).kind == "sota" and rows_in[a] is not None:
                    rows_in[a] = dict(rows_in[a], N_over_C=nc_ref["N_over_C"], nc_source=f"{panel} allkept_fa4",
                                      effkv_per_canvas=nc_ref["N_over_C"] * rows_in[a]["effkv_per_call"])
    else:
        for a in c.ARMS22:
            kind = c.Arm(a).kind
            rows_in[a] = dict(arm=a, n=0, N=40, C=2, N_over_C=20., f=0.25, effkv_per_call=1., effkv_per_canvas=20.)
            if kind == "sota":
                rows_in[a]["schedule"] = dict(f_call_dense=0.1, f_layer_dense=0.3 if a.endswith("_d5") else 0.1,
                                              p_sparse_opt=0.05 if "nom95" in a else 0.3, p_sparse_v=0.1,
                                              mode="blasst" if "blasst" in a else ("mixed_d5" if a.endswith("_d5")
                                                                                   else "sparse"))
    missing = sorted(a for a, v in rows_in.items() if v is None)
    sota = [a for a in c.ARMS22 if c.Arm(a).kind == "sota" and rows_in.get(a)]
    ks = {a: c.kept_tiles(rows_in[a]["schedule"]["p_sparse_opt"], m0) for a in sota}
    distinct = sorted(set(ks.values()))
    # ---- consumers
    res = ResidentPagedFA4()
    gen = torch.Generator().manual_seed(20261216 + length)
    dev = {name: [m.cuda().contiguous() for m in mp] for name, mp in maps.items()}
    for name, mp in dev.items():
        fold = name != "em:2"
        for l in range(L):
            res.refresh((name, l), mp[l], st.cache, st.table, st.length, st.n, st.splits, fold=fold)
    allkept = torch.ones((U, T), dtype=torch.bool, device="cuda")
    res.refresh("allkept", allkept, st.cache, st.table, st.length, st.n, st.splits, fold=False)
    bal = {k: balanced_map(U, T, m0, k, gen).cuda() for k in distinct}
    for k, mp in bal.items():
        res.refresh(("k", k), mp, st.cache, st.table, st.length, st.n, st.splits, fold=False)
    sel = {name: st.selector(budgets[name], True) for name in (c.GEO95, c.GEO90)}
    sw = k8.SelectWorkspace(G.discover(), b_em)
    must = range(m0, T)
    ops = {}
    for s in sorted(set(DENSE_SPLITS) | {st.splits}):
        ops[f"dense|s{s}"] = (lambda s=s: G.dense(0, s))
    for name in (c.GEO95, c.GEO90):
        for l in range(L):
            ops[f"{name}|held|l{l}"] = (lambda name=name, l=l: res.held((name, l), st.query, st.cache, st.table,
                                                                         st.output))

            def rr(name=name, l=l):
                sel[name](st.discover())
                res.refresh((name, l), dev[name][l], st.cache, st.table, st.length, st.n, st.splits)
                return res.held((name, l), st.query, st.cache, st.table, st.output)
            ops[f"{name}|refresh|l{l}"] = rr
    for l in range(L):
        ops[f"em|held|l{l}"] = (lambda l=l: res.held(("em:2", l), st.query, st.cache, st.table, st.output))

        def er(l=l):
            k8.select_fused(G.discover(), must, 0., b_em, fixed=b_em, workspace=sw)
            res.refresh(("em:2", l), dev["em:2"][l], st.cache, st.table, st.length, st.n, st.splits, fold=False)
            return res.held(("em:2", l), st.query, st.cache, st.table, st.output)
        ops[f"em|refresh|l{l}"] = er
    ops["allkept|held"] = lambda: res.held("allkept", st.query, st.cache, st.table, st.output)
    for k in distinct:
        ops[f"k{k}|held"] = (lambda k=k: res.held(("k", k), st.query, st.cache, st.table, st.output))
    ops["qkscan"] = lambda: G.discover()
    ops["fp8_commit"] = _commit_op(st.f8, st.cache, 64 * m0 - 256, 64 * m0, st.table)
    torch.cuda.reset_peak_memory_stats()
    samples, _, untimed = time_ops(ops, args.rounds, args.repeats, gate, seed=length + 7)
    S = {k: np.asarray(v) / 1000. for k, v in samples.items()}                    # us -> ms
    m = {k: float(np.median(v)) for k, v in S.items()}
    sd = min((k for k in m if k.startswith("dense|")), key=lambda k: m[k])
    dense1 = m[sd]
    dense5 = L * dense1
    commit = m["fp8_commit"]
    rows = []
    gw_rows = GW_ROWS if gw and not synthetic else ()
    for a in c.ARMS22 + gw_rows:
        inp = rows_in.get(a)
        if inp is None:
            continue
        kind = c.Arm(a).kind
        nc = inp["N_over_C"]
        row = dict(cell=cell["cell"], length=length, tiles=T, m0=m0, arm=a, setting=c.setting_class(a),
                   effkv_class=c.method_class(a), family=c.FAMILY.get(a[5:].split("@")[0], "in_house")
                   if a.startswith("sota:") else ("control" if a in c.CONTROLS else "in_house"),
                   N_over_C=nc, n_records=inp["n"], effkv_per_call=inp.get("effkv_per_call"),
                   effkv_per_canvas=inp.get("effkv_per_canvas"), records_panel=inp.get("panel"))
        if kind == "dense":
            step = dense5
            row.update(composition="5 x paged FA4 dense (best split)", split=sd)
        elif kind == "allkept":
            step = L * m["allkept|held"]
            row.update(composition="5 x ResidentPagedFA4 every tile kept")
        elif kind in ("geo", "em"):
            name = a if a in maps else next((k for k, v in cell["maps"].items() if v == a), None)
            f = inp["f"]
            if kind == "geo":
                held = [m[f"{name}|held|l{l}"] for l in range(L)]
                ref = [m[f"{name}|refresh|l{l}"] for l in range(L)]
                step = sum(c.compose_inhouse_step(h, r, commit, f, nc) for h, r in zip(held, ref))
                row.update(composition="sum_l (1 - f) held + f refresh (fast_lse + select_principled_fast + repack) "
                                       "+ FP8 commit / (N/C)", commit_ms=commit,
                           map_source=cell["maps"].get(name, name), budget=budgets[name])
            else:
                held = [m[f"em|held|l{l}"] for l in range(L)]
                ref = [m[f"em|refresh|l{l}"] for l in range(L)]
                step = sum((1 - f) * h + f * r for h, r in zip(held, ref))
                row.update(composition="sum_l (1 - f) held + f refresh (exact BF16 discovery + select_fused + "
                                       "repack)", map_source=cell["maps"]["em:2"], budget=b_em)
            row.update(f=f, held_ms=sum(held), refresh_ms=sum(ref))
        else:
            sch, k = inp["schedule"], ks[a]
            sparse1 = m[f"k{k}|held"]
            if sch["mode"] == "mixed_d5":
                sparse = dense1 + (L - 1) * sparse1
            elif sch["mode"] == "blasst":
                proxy = L * (m["qkscan"] + sparse1)
                sparse = max(L * sparse1, proxy - (k / max(m0, 1)) * L * m["qkscan"])
                row.update(blasst_proxy_ms=proxy, qkscan_ms=L * m["qkscan"])
            else:
                sparse = L * sparse1
            step = c.compose_sota_step(dense5, sparse, sch["f_call_dense"])
            row.update(k_opt_tiles=k, p_sparse_opt=sch["p_sparse_opt"], p_sparse_v=sch["p_sparse_v"],
                       f_call_dense=sch["f_call_dense"], f_layer_dense=sch["f_layer_dense"], mode=sch["mode"],
                       sparse_step_ms=sparse, dense_fallback_applied=bool(sparse > dense5),
                       composition="f_call_dense x 5 dense + (1 - f_call_dense) x min(sparse, 5 dense); 0 selection "
                                   "overhead")
        row.update(step_ms=step, canvas_ms=nc * step, dense_step_ms=dense5, speedup_vs_dense_step=dense5 / step)
        rows.append(row)
    if rows:
        d = next(r for r in rows if r["arm"] == c.DENSE_FULL)
        for r in rows:
            r["canvas_speedup_vs_dense"] = d["canvas_ms"] / r["canvas_ms"]
    detail = dict(cell=cell["cell"], length=length, tiles=T, m0=m0, units=U, native_splits=st.splits, dense_split=sd,
                  dense_layer_ms=dense1, budgets=budgets, em_budget=b_em, distinct_k=distinct,
                  map_meta={k: v for k, v in meta.items() if k != "requests"},
                  ops={k: dict(median_ms=m[k], p10_ms=float(np.percentile(S[k], 10)),
                               p90_ms=float(np.percentile(S[k], 90)), n=len(S[k])) for k in S},
                  missing_arms=missing, max_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                  gate_before_timing=untimed, seconds=time.time() - t0)
    del ops, res, st, dev, bal, samples
    gc.collect()
    torch.cuda.empty_cache()
    return rows, detail, S


def full_model(rows, cells):
    """Estimated full-model step: non-GLOBAL baseline from the clean GW-90K dense_full_fix51994 pass."""
    recs = records("dg_gw90k", c.DENSE_FULL, "clean")
    d90 = next((d for d in cells if d["cell"] == "90K"), None)
    if not recs or d90 is None:
        return None
    s_per_step_ms = 1000. * sum(r["S_seconds"] for r in recs) / sum(r["N"] for r in recs)
    base = s_per_step_ms - L * d90["dense_layer_ms"]
    for r in rows:
        r["full_model_step_ms"] = base + r["step_ms"]
        r["full_model_canvas_ms"] = r["N_over_C"] * r["full_model_step_ms"]
    for r in rows:
        dense = next(x for x in rows if x["cell"] == r["cell"] and x["arm"] == c.DENSE_FULL)
        r["full_model_canvas_speedup_vs_dense"] = dense["full_model_canvas_ms"] / r["full_model_canvas_ms"]
    return dict(clean_gw90k_dense_full_S_per_N_ms=s_per_step_ms, dense_5global_90k_ms=L * d90["dense_layer_ms"],
                non_global_step_ms=base, items=len(recs),
                rule="(S/N clean dense_full GW-90K) - 5 x dense layer ms at 90K, added to every arm's 5-GLOBAL step")


# ================================================================================================ command
def cmd_bench(args):
    import torch
    from experiments import gate2s2_dg_runner as rn
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    os.umask(0o077)
    g3 = rn.repoint_g3()
    g3.setup_worker()
    from experiments import gate1_13_kernels as k13
    from experiments.gate3_kernels import install_selector_adoption
    from experiments import gate3_dg_e2e as e3
    k13.require_adoption()
    install_selector_adoption(c.G3_SELECTOR_ADOPTION)
    e3._paths()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    c.bind_caches()
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    binding = bind_runtime(c.PRIVATE_CACHE / "fa4_local_fix")
    assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    torch.set_grad_enabled(False)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows, cells = [], []
    t0 = time.time()
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        for cell in CELLS:
            if args.cells and cell["cell"] not in args.cells:
                continue
            c.checkpoint(args.stop_hours)
            if args.synthetic:
                cell = dict(cell, length={"32K": 32768, "90K": 90000, "128K": 129000}[cell["cell"]])
            r, d, _ = bench_cell(cell, gate, args, synthetic=args.synthetic)
            rows += r
            cells.append(d)
            print(cell["cell"], {x["arm"]: round(x["canvas_ms"], 1) for x in r}, flush=True)
        final = gate.snapshot()
    fm = None if args.synthetic else full_model(rows, cells)
    doc = dict(gate="2S-2", stage="4_dg_5global_e2e", synthetic=bool(args.synthetic), **c.git_identity(),
               utc=c.utc(), lease_hours=round(c.lease_hours(), 4), clock=clk, rounds=args.rounds,
               fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")},
               repeats=args.repeats, cells=cells, full_model=fm, gate_final=final, seconds=time.time() - t0,
               rows=rows)
    name = "dg_e2e_synthetic.json" if args.synthetic else "dg_e2e.json"
    c.write_public(out / name, doc, exist_ok=True)
    if rows and not args.synthetic:
        fields = sorted({k for r in rows for k in r})
        with open(out / "dg_sota_5global_e2e_h100.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print("stage4 done", time.time() - t0, flush=True)
    os._exit(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("bench")
    s.add_argument("--output", default=str(c.S4))
    s.add_argument("--lock", type=int, default=c.LOCK_MHZ)
    s.add_argument("--rounds", type=int, default=15)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--cells", nargs="*", default=[])
    s.add_argument("--synthetic", action="store_true")
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    args = ap.parse_args(argv)
    if args.synthetic:                     # pre-launch debugging run: never stall the GPU queue on a failure
        try:
            cmd_bench(args)
        except BaseException:              # noqa: BLE001 (logged; the queue continues)
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
    {"bench": cmd_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
