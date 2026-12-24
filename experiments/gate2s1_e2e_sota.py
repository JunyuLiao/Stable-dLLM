"""Gate 2S-1 (D-064) Stage 4: same-FA4-backend, generous lower-bound, CUDA-graphed real-weight E2E latency of every
SOTA arm next to the frozen in-house stack on one H100 (locked 1755 MHz, 0 timed captures / compiles).

Per cell (batch x length) one real-weight decode-step engine (``gate1_16_e2e.load_engine``: SDAR with the Gate 1.16
RMSNorm pin, LLaDA with pinned MoE routing) on the REAL recorded unseen Primal maps of the panel (Gate 2A-2 RULER real
maps; LongBench-v2 addendum: Gate 2A-1 maps), ragged on the recorded common capacity:

* dense ``native_dense``: ``SplitDenseFused`` at its best split; ``allkept_fa4``: FoldedSparse with every tile kept;
* in-house ``geo@95 / geo@90`` (real maps, Gate 3 fast_lse + selector refresh graph) and ``em:1 / em:2`` (exact
  discovery + fused selection at B / 2B), amortized ``(1 - f) held + f refresh + FP8 commit / (N / C)``;
* every SOTA arm from its measured native schedule (``gate2s1_common.schedule_of`` over the panel's records):
  dense / anchor / seed calls at the dense step, sparse calls at a FoldedSparse step over BALANCED KV64 maps with
  ``k = round(p_sparse_opt x m0)`` optional tiles per unit (best split per k), ZERO selection / pooling / metadata /
  merge overhead; ``*_d2``: layers 0..1 dense + layers 2.. FoldedSparse(k) in one graph; BLASST: graphed proxy
  (exact BF16 QK^T scan of every K tile + FoldedSparse(k)) and the headline lower bound
  ``proxy - (k / m0) x one-step QK^T scan``, floored at the FoldedSparse(k) step; a sparse step slower than the dense
  step is charged the dense step.

Outputs per cell: ``step_amortized_ms`` and ``canvas_ms = (N / C) x step_amortized_ms`` for every arm, with the arm's
EffKV / canvas (D-062) for the consistency proof (``gate2s1_report closeout``).
"""
import argparse
import csv
import gc
import json
import math
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s1_common as c  # noqa: E402

CELLS = {"ruler": {"sdar": [(1, 32768), (4, 32768), (8, 32768)],
                   "llada": [(4, 32768), (8, 32768), (1, 131072), (4, 131072)]},
         "lbv2": {"sdar": [(4, 32768), (8, 32768)], "llada": [(4, 131072)]}}
RULER_PANEL = {("sdar", 32768): "sdar_ruler32k", ("llada", 32768): "llada_ruler32k",
               ("llada", 131072): "llada_ruler128k"}
LBV2_PANEL = {("sdar", 32768): "sdar_lbv2", ("llada", 131072): "llada_lbv2_strat100"}
INHOUSE_TIMED = ("native_dense", "allkept_fa4", "em:1", "em:2", c.GEO90, c.GEO95)
DENSE_SPLITS = (1, 2, 4, 8, 16, 32)
FOLD_SPLITS = (1, 2, 4, 8)


def timed_arms(panel):
    """Every arm of the merged panel table that has a same-FA4-backend timing (``sota:allkept_exact`` is an
    algorithmic FP32 control with no serving consumer)."""
    if panel in c.RULER_PANELS:
        names = list(c.GATE2A2_ARMS) + list(c.STAGE1_ARMS)
    elif panel == "sdar_lbv2":
        names = list(INHOUSE_TIMED) + list(c.NOMINAL) + list(c.PAPER_LONG8)
    else:
        names = list(INHOUSE_TIMED) + list(c.NOMINAL) + list(c.PAPER_LONG8)
    return [a for a in dict.fromkeys(names) if a != "sota:allkept_exact"]


def panel_keys(panel):
    if panel == "llada_lbv2_strat100":
        from experiments import gate2a1_common as g21
        return set(g21.read(c.GATE2A1_COHORTS)["cohorts"]["llada_seen395"]["stretch_c1_slice"]["item_keys"])
    return None


def arm_inputs(panel, arm, model):
    """Measured inputs of one arm from the panel's records (cohort sums): N / C, refresh fraction f (in-house),
    SOTA schedule, EffKV / call and / canvas, the number of records and their source."""
    keys = panel_keys(panel)
    recs = list(c.panel_records(panel, arm, keys).values())
    if not recs:
        return None
    N, C = sum(r["N"] for r in recs), sum(r["C"] for r in recs)
    accs = [dict(r["accounting"]) for r in recs]
    cls = c.method_class(arm)
    out = dict(arm=arm, n=len(recs), N=N, C=C, N_over_C=N / max(C, 1), effkv_class=cls,
               source="gate2s1" if arm in c.STAGE_ARMS.get(panel, ()) else "prior gate (read-only)")
    if cls in ("geo", "em"):
        if not all("refresh_opt_tiles" in a for a in accs):
            from experiments.gate2a2_report import reconstruct_refresh_opt
            layers, units = (36, 32) if model == "sdar" else (20, 16)
            for r, a in zip(recs, accs):
                a["refresh_opt_tiles"], a["optional_tiles"], _ = reconstruct_refresh_opt(r, layers, units)
        out["f"] = sum(a["refresh_layer_calls"] for a in accs) / max(1, sum(a["denoise_layer_calls"] for a in accs))
    if cls == "sota":
        out["schedule"] = c.schedule_of(arm, accs, N, C, c.LAYERS[model])
        if "eligible_rows" not in accs[0]:                        # Gate 2A-1 tile-only SOTA records
            for a in accs:
                a.update(eligible_rows=a["eligible_tiles"], read_k_rows=a["kept_tiles"],
                         read_v_rows=a.get("pv_tiles", a["kept_tiles"]))
    out.update(c.effkv_aggregate(arm, accs, N, C))
    return out


def balanced_maps(U, T, m0, layers, k, gen):
    """Per-layer ``[U, T]`` maps: mandatory ``[m0, T)`` + exactly ``k`` uniformly random optional tiles per unit
    (nested in k for one seed: the k smallest of one random rank per unit / layer)."""
    import torch
    out = []
    for l in range(layers):
        rank = torch.rand((U, m0), generator=gen).argsort(dim=1).argsort(dim=1)
        keep = torch.zeros(U, T, dtype=torch.bool)
        keep[:, m0:] = True
        keep[:, :m0] = rank < k
        out.append(keep)
    return out


def serve_cell(model, eng, make_step, batch, nominal, panel, mapdirs, gate, args):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_16_e2e as e16
    from experiments import gate2a1_e2e as e21
    from experiments import gate3_e2e_suite as es
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate3_stage1 import med, time_ops
    L = e16.GEOM[model]["layers"]
    t_cell = time.time()
    events = {a: e21.first_events(mapdirs[a], L) for a in ("primal@95", "primal@90")}
    maps, meta = e16.ragged_batch(events, batch, L, order="primal@95")
    length, m0 = meta["length"], meta["m0"]
    ls = es.Layerset(model, batch, length)
    T, U = ls.T, ls.U
    assert T == meta["tiles"]
    ls.fp8(m0)
    qs, K, V = ls.qs, ls.K, ls.V
    must = range(m0, T)
    arms = timed_arms(panel)
    inputs = {a: arm_inputs(panel, a, model) for a in arms}
    missing = [a for a, v in inputs.items() if v is None]
    arms = [a for a in arms if inputs[a] is not None]
    sota = [a for a in arms if c.method_class(a) == "sota"]
    # distinct balanced tile counts of the SOTA sparse calls
    ks = {a: c.kept_tiles(inputs[a]["schedule"]["p_sparse_opt"], m0) for a in sota}
    distinct = sorted(set(ks.values()))
    gen = torch.Generator().manual_seed(20261215 + batch)
    bmaps = {k: [mp.cuda().contiguous() for mp in balanced_maps(U, T, m0, L, k, gen)] for k in distinct}
    dmaps = {a: [mp.cuda().contiguous() for mp in maps[a]] for a in ("primal@95", "primal@90")}
    B = prefix_budget(T, 1, 0.95)
    b1, b2 = min(m0, B), min(m0, 2 * B)
    lm = torch.empty((U, T, 32), device="cuda")
    cfg = k8.discovery_launch(disc_table(), T * batch)
    allkept = torch.ones((U, T), dtype=torch.bool, device="cuda")
    sws = {b: [k8.SelectWorkspace(lm, b) for _ in range(L)] for b in (b1, b2)}
    keep_em = {b: k8.select_fused(k8.llada_gqa_exact_discovery(qs, K[0], ls.scale, out=lm, **cfg), must, 0., b,
                                  fixed=b, workspace=sws[b][0]).clone() for b in (b1, b2)}
    # ---- best split per consumer on layer 0 (each consumer its own best: generous)
    cand = {}
    dense = {s: k8.SplitDenseFused(U, ls.KV, length, s, ls.scale, "cuda") for s in DENSE_SPLITS}
    for s_, op in dense.items():
        cand[f"dense|s{s_}"] = (lambda op=op: op(qs, K[0], V[0]))
    probe = {"allkept": (allkept, False), "em1": (keep_em[b1], False), "em2": (keep_em[b2], False),
             "primal@95": (dmaps["primal@95"][0], True), "primal@90": (dmaps["primal@90"][0], True)}
    probe.update({f"k{k}": (bmaps[k][0], False) for k in distinct})
    for a, (mp, bos) in probe.items():
        for s_ in FOLD_SPLITS:
            cn = k8.FoldedSparse(U, T, s_, ls.scale, "cuda", bos=bos)
            cn.pack(mp)
            cand[f"{a}|s{s_}"] = (lambda cn=cn: cn(qs, K[0], V[0]))
    samples, _, _ = time_ops(cand, 5, 5, gate, warmup=1)
    mc = {k: med(v) for k, v in samples.items()}
    best = {}
    for k, v in mc.items():
        a = k.rsplit("|", 1)[0]
        if a not in best or v < mc[best[a]]:
            best[a] = k
    split = {a: int(k.rsplit("|s", 1)[1]) for a, k in best.items()}
    del cand, samples
    dense_op = dense[split["dense"]]
    del dense
    torch.cuda.empty_cache()

    def consumers(name, layer_maps, bos):
        out = []
        for l in range(L):
            cn = k8.FoldedSparse(U, T, split[name], ls.scale, "cuda", bos=bos)
            cn.pack(layer_maps[l])
            out.append(cn)
        return out
    cons = {"allkept": consumers("allkept", [allkept] * L, False), "em1": consumers("em1", [keep_em[b1]] * L, False),
            "em2": consumers("em2", [keep_em[b2]] * L, False)}
    for a in ("primal@95", "primal@90"):
        cons[a] = consumers(a, dmaps[a], True)
    for k in distinct:
        cons[f"k{k}"] = consumers(f"k{k}", bmaps[k], False)
    fns = {"dense": lambda l, q, k, v: dense_op(q, k, v),
           "allkept_fa4": lambda l, q, k, v: cons["allkept"][l](q, k, v)}
    for name, b in (("em1", b1), ("em2", b2)):
        fns[f"{name}|held"] = (lambda l, q, k, v, name=name: cons[name][l](q, k, v))

        def em_refresh(l, q, k, v, name=name, b=b):
            x = k8.llada_gqa_exact_discovery(q, k, ls.scale, out=lm, **cfg)
            cons[name][l].pack(k8.select_fused(x, must, 0., b, fixed=b, workspace=sws[b][l]))
            return cons[name][l](q, k, v)
        fns[f"{name}|refresh"] = em_refresh
    for a in ("primal@95", "primal@90"):
        fns[f"{a}|held"] = (lambda l, q, k, v, a=a: cons[a][l](q, k, v))
        fns[f"{a}|refresh"], _ = es.primal_refresh_fn(ls, a, m0, cons[a], hold=dmaps[a])
    modes = {}
    for a in sota:
        sch, k = inputs[a]["schedule"], ks[a]
        if sch["mode"] == "mixed_d2":
            key = f"d2k{k}"
            fns.setdefault(key, (lambda l, q, kk, v, k=k: dense_op(q, kk, v) if l < 2 else cons[f"k{k}"][l](q, kk, v)))
        elif sch["mode"] == "blasst":
            key = f"blasstk{k}"

            def blasst(l, q, kk, v, k=k):
                k8.llada_gqa_exact_discovery(q, kk, ls.scale, out=lm, **cfg)       # QK^T of every K tile
                return cons[f"k{k}"][l](q, kk, v)
            fns.setdefault(key, blasst)
            fns.setdefault(f"k{k}", (lambda l, q, kk, v, k=k: cons[f"k{k}"][l](q, kk, v)))
        else:
            key = f"k{k}"
            fns.setdefault(key, (lambda l, q, kk, v, k=k: cons[f"k{k}"][l](q, kk, v)))
        modes[a] = key
    ids0 = torch.randint(1000, 150000, (batch, ls.BLOCK), device="cuda", generator=ls.gen)
    pin = None
    torch.cuda.reset_peak_memory_stats()
    if model == "llada":
        eng.route_mode = "native"
        st, sid = make_step(batch, length, K, V, fns["dense"])
        sid.copy_(ids0)
        eng.route_mode, eng.route_rec = "record", {}
        st()
        torch.cuda.synchronize()
        eng.route_mode = "pinned"
        pin = dict(layers=len(eng.route_rec), source="eager dense pass of the same inputs")
    ops = {}
    for name, fn in fns.items():
        st, sid = make_step(batch, length, K, V, fn)
        sid.copy_(ids0)
        ops[f"step|{name}"] = st
    ops["attn|qkscan"] = lambda: [k8.llada_gqa_exact_discovery(qs, K[l], ls.scale, out=lm, **cfg)
                                  for l in range(L)][-1]
    commits = [_commit_op(ls.f8[l], K[l], 64 * m0 - 64, 64 * m0 - 32) for l in range(L)]
    ops["commit|fp8"] = lambda: [cm() for cm in commits][-1]
    t_time = time.time()
    samples, _, untimed = time_ops(ops, args.rounds, args.repeats, gate, seed=batch * 1000003 + length + 7)
    S = {k: np.asarray(v) / 1000. for k, v in samples.items()}                   # us -> ms
    m = {k: float(np.median(v)) for k, v in S.items()}
    step_dense = m["step|dense"]
    commit = m["commit|fp8"]
    rows = []
    key = f"{batch}x{nominal}"
    for a in arms:
        inp = inputs[a]
        nc = inp["N_over_C"]
        cls = c.method_class(a)
        row = dict(cell=key, model=model, batch=batch, length=length, panel=panel, arm=a, setting=c.setting_class(a),
                   family=c.FAMILY.get(a[5:].split("@")[0], "in_house") if a.startswith("sota:") else
                   ("control" if cls == "control" else "in_house"),
                   N_over_C=nc, n_records=inp["n"], records_source=inp["source"],
                   effkv_per_call=inp["effkv_per_call"], effkv_per_canvas=inp["effkv_per_canvas"])
        if a == "native_dense":
            step = step_dense
            row.update(composition="SplitDenseFused (best split)", split=split["dense"])
        elif a == "allkept_fa4":
            step = m["step|allkept_fa4"]
            row.update(composition="FoldedSparse every tile kept", split=split["allkept"])
        elif cls in ("geo", "em"):
            nm = {"em:1": "em1", "em:2": "em2", c.GEO95: "primal@95", c.GEO90: "primal@90"}[a]
            f = inp["f"]
            step = c.compose_inhouse_step(m[f"step|{nm}|held"], m[f"step|{nm}|refresh"], commit, f, nc)
            row.update(composition="(1 - f) held + f refresh + FP8 commit / (N/C)", f=f, split=split[nm],
                       held_ms=m[f"step|{nm}|held"], refresh_ms=m[f"step|{nm}|refresh"], commit_ms=commit)
        else:
            sch = inp["schedule"]
            k = ks[a]
            sp_key = modes[a]
            sparse_ms = m[f"step|{sp_key}"]
            row.update(k_opt_tiles=k, m0=m0, p_sparse_opt=sch["p_sparse_opt"], p_sparse_v=sch["p_sparse_v"],
                       f_call_dense=sch["f_call_dense"], f_layer_dense=sch["f_layer_dense"], mode=sch["mode"],
                       schedule_exact_dense_rows=sch["exact_dense_rows"], granularity=sch["granularity"],
                       split=split[f"k{k}"], sparse_step_graph_ms=sparse_ms)
            if sch["mode"] == "blasst":
                fold = m[f"step|k{k}"]
                lb = max(fold, sparse_ms - (k / max(m0, 1)) * m["attn|qkscan"])
                row.update(blasst_proxy_ms=sparse_ms, blasst_fold_only_ms=fold, qkscan_all_layers_ms=m["attn|qkscan"],
                           blasst_lower_bound_ms=lb)
                sparse_ms = lb
            step = c.compose_sota_step(step_dense, sparse_ms, sch["f_call_dense"], fallback=True)
            row.update(dense_fallback_applied=bool(sparse_ms > step_dense), sparse_step_ms=sparse_ms,
                       composition="f_call_dense x dense + (1 - f_call_dense) x min(sparse, dense); zero selection "
                                   "overhead")
        row.update(step_amortized_ms=step, canvas_ms=c.canvas_ms(step, nc), step_dense_ms=step_dense,
                   speedup_vs_dense_step=step_dense / step)
        rows.append(row)
    p95 = next(r for r in rows if r["arm"] == c.GEO95)
    for r in rows:
        r["canvas_ratio_vs_primal95"] = r["canvas_ms"] / p95["canvas_ms"]
        r["canvas_speedup_vs_dense"] = next(x for x in rows if x["arm"] == "native_dense")["canvas_ms"] / r["canvas_ms"]
    detail = dict(cell=key, model=model, panel=panel, length=length, m0=m0, tiles=T, units=U, splits=split,
                  map_meta={k: v for k, v in meta.items() if k != "requests"}, distinct_k=distinct,
                  ops={k: dict(median_ms=m[k], p10_ms=float(np.percentile(S[k], 10)),
                               p90_ms=float(np.percentile(S[k], 90)), n=len(S[k])) for k in S},
                  missing_arms=missing, pin=pin, max_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                  gate_before_timing=untimed, seconds=dict(cell=time.time() - t_cell, timing=time.time() - t_time))
    del ops, fns, cons, bmaps, dmaps, ls, lm
    gc.collect()
    torch.cuda.empty_cache()
    return rows, detail


def repoint_g3():
    from experiments import gate3_common as g3
    g3.STUDY, g3.LEASE, g3.PRIVATE, g3.PRIVATE_CACHE = c.STUDY, c.LEASE, c.PRIVATE, c.PRIVATE_CACHE
    g3.S3, g3.FINAL, g3.QUEUE = c.S4, c.FINAL, c.QUEUE
    g3.TARGET_HOURS, g3.WORKER_CUTOFF_HOURS, g3.HARD_CAP_HOURS = c.TARGET_HOURS, c.WORKER_CUTOFF_HOURS, \
        c.HARD_CAP_HOURS
    g3.sealed_guard = c.sealed_guard
    g3.checkpoint = lambda stop_hours=c.WORKER_CUTOFF_HOURS: c.checkpoint(stop_hours)
    g3.lease_hours = lambda: c.lease_hours()
    return g3


def mapdirs_of(source, model, length):
    if source == "ruler":
        root = c.GATE2A2_MAPS[RULER_PANEL[(model, length)]]
    elif model == "sdar":
        root = c.GATE2A1_MAPS["sdar"]
    else:
        root = c.GATE2A1_MAPS["llada"]
    return {"primal@95": root / c.arm_dir(c.GEO95), "primal@90": root / c.arm_dir(c.GEO90)}


def cmd_suite(args):
    c.sealed_guard(args.output)
    out = Path(args.output).resolve()
    assert out.is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL)["status"] == "frozen"
    g3 = repoint_g3()
    g3.setup_worker()
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_18_e2e as g18e
    from experiments.gate3_kernels import install_fast_lse_adoption, install_selector_adoption
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    from experiments import gate1_13_kernels as k13
    k13.require_adoption()
    # pre-import every lazily used module (an inherited engine may swap the ``experiments`` package)
    from experiments import gate1_8_kernels, gate1_10_latency, gate1_14_policy, gate1_bvsa_selectors  # noqa: F401
    from experiments import gate2a1_e2e, gate2a2_report, gate3_e2e_suite, gate3_stage1  # noqa: F401
    model = args.model
    out.mkdir(parents=True, exist_ok=True)
    install_fast_lse_adoption(c.G3_FAST_LSE_ADOPTION)
    install_selector_adoption(c.G3_SELECTOR_ADOPTION)
    cells = CELLS[args.source][model]
    if args.only:
        cells = [x for x in cells if f"{x[0]}x{x[1]}" in args.only]
    eng, make_step = e16.load_engine(model)
    if model == "llada":
        g18e.install_routing(eng)
    else:
        kern = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
        assert getattr(kern, "gate116_pinned", False), "SDAR RMSNorm num_warps pin not installed"
    rec = dict(gate="2S-1", stage=f"4A_e2e_{args.source}", model=model, **c.git_identity(), started_utc=c.utc(),
               lease_hours_start=round(c.lease_hours(), 4), protocol_sha256=c.sha(c.PROTOCOL), cells={},
               timing=f"CUDA-graph replays, fresh seeded random order per round, {args.rounds} rounds x "
                      f"{args.repeats} replays after 2 warm-up rounds; Gate asserts 0 timed captures / compiles",
               design=c.read(c.PROTOCOL)["e2e"])
    rows = []
    started = time.time()

    def dump(final=False):
        if model == "sdar":
            from experiments import gate1_16_sdar_runner as s16
            rec["rmsnorm_pin"] = dict(active=True, configs=s16.pin_receipt())
        rec.update(seconds=time.time() - started, lease_hours_now=round(c.lease_hours(), 4), torch=torch.__version__,
                   rows=rows)
        c.write_public(out / (f"e2e_{args.source}_{model}.json" if final else
                              f"e2e_{args.source}_{model}.partial.json"), rec, exist_ok=True)
        if rows:
            with open(out / f"e2e_{args.source}_{model}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                w.writeheader()
                w.writerows(rows)

    status = "complete"
    try:
        with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
            rec["clock"] = clk
            for batch, length in cells:
                c.checkpoint(args.stop_hours)
                panel = (RULER_PANEL if args.source == "ruler" else LBV2_PANEL)[(model, length)]
                key = f"{batch}x{length}"
                try:
                    rr, detail = serve_cell(model, eng, make_step, batch, length, panel,
                                            mapdirs_of(args.source, model, length), gate, args)
                    rows.extend(rr)
                    rec["cells"][key] = detail
                    p = {r["arm"]: round(r["canvas_ms"], 2) for r in rr}
                    print("cell", model, key, panel, json.dumps(p), flush=True)
                except TimeoutError:
                    raise
                except torch.cuda.OutOfMemoryError as e:
                    rec["cells"][key] = dict(status="oom", error=str(e)[:300])
                    print("FAILED oom", key, flush=True)
                except Exception as e:                            # noqa: BLE001 (recorded; the run continues)
                    import traceback
                    rec["cells"][key] = dict(status="error", error=f"{type(e).__name__}: {str(e)[:300]}",
                                             where=[f"{Path(fr.filename).name}:{fr.lineno}"
                                                    for fr in traceback.extract_tb(e.__traceback__)][-6:])
                    print("FAILED", key, rec["cells"][key], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                dump()
            rec["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    rec["status"] = status
    dump(final=True)
    print("e2e", model, args.source, status, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suite")
    s.add_argument("model", choices=c.MODELS)
    s.add_argument("output")
    s.add_argument("--source", choices=("ruler", "lbv2"), default="ruler")
    s.add_argument("--rounds", type=int, default=21)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--lock", type=int, default=c.LOCK_MHZ)
    s.add_argument("--only", nargs="*", default=[])
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    args = ap.parse_args(argv)
    {"suite": cmd_suite}[args.cmd](args)


if __name__ == "__main__":
    main()
