"""Gate 2G (D-087) Direction 1 hardware profile: locked-clock (1755 MHz) CUDA-graphed H100 component times of every
static plan, for the "fullest fast plan under unknown adaptive block length" rule (``gate2g_math.worst_ratios``).

Plans (one per row): ``dense`` (frozen ``SplitDenseFused``, best split), ``allkept_fa4`` (sparse consumer keeping every
tile; control), the frozen tiers ``primal@85/90/95/97`` and fixed kept-tile counts ``primal_b16/b32/b64`` (``B``
kept KV tiles per unit including the mandatory canvas tile(s): ``B = 32`` = 2,048 tokens; dense when ``J <= B``).

SDAR / LLaDA (``suite``): the frozen Gate 3 suite pieces (``gate3_e2e_suite.Layerset``, ``gate1_16_e2e.load_engine``
decode step, pinned LLaDA MoE routing, SDAR RMSNorm pin), synthetic K / V and synthetic balanced maps (mandatory +
``b`` random optional tiles per unit; the profile is task-label free). Per plan: full decode step held ``U`` and
refresh ``F`` (frozen ``fast_lse`` -> ``select_principled_fast`` at the plan's budget -> pack -> consumer), the
attention module held / refresh, the FP8 key commit, and the LM head; the once-per-block commit forward is
``A = step(dense) - LM head`` (SDAR / LLaDA commit forwards are dense in every arm) ``+ FP8 commit`` for sparse plans.
15 rounds x 10 replays, fresh seeded random order per round, ``Gate`` asserts 0 timed captures / compiles.

DG (``dg``): the 5-GLOBAL attention module per plan on synthetic DG geometries (``gate3_dg_e2e.State``: canvas 256,
4 mandatory tiles, BOS phantom) at 8K-128K, resident paged FA4 held / refresh, FP8 commit; the full step adds the
non-GLOBAL decode cost of a 256-token canvas (length independent; Gate 2S-4 anchor, disclosed).
"""
from __future__ import annotations

import argparse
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
from experiments import gate2g_common as c  # noqa: E402

TIERS = {"primal@85": 0.85, "primal@90": 0.90, "primal@95": 0.95, "primal@97": 0.97}
COUNTS = {"primal_b16": 16, "primal_b32": 32, "primal_b64": 64}
CONFIGS = {"sdar": [(1, 8192), (8, 8192), (1, 16384), (8, 16384), (1, 32768), (8, 32768)],
           "llada": [(1, 8192), (8, 8192), (1, 16384), (8, 16384), (1, 32768), (8, 32768), (4, 131072)]}
DG_LENGTHS = (8192, 16384, 32768, 65536, 131072)
DG_MANDATORY = 4
DG_NON_GLOBAL_MS = 20.842348468539853      # Gate 2S-4 stage4 full_model.non_global_step_ms (256-token canvas)
DENSE_SPLITS = (1, 2, 4, 8, 16, 32)
FOLD_SPLITS = (1, 2, 4, 8)


def plan_budgets(T, mand):
    """Optional per-unit budget of every sparse plan at ``T`` tiles (``None`` = the plan is dense here)."""
    from experiments.gate1_bvsa_selectors import prefix_budget
    m0 = T - mand
    out = {a: prefix_budget(T, mand, s) for a, s in TIERS.items()}
    for a, B in COUNTS.items():
        out[a] = (B - mand) if B - mand < m0 else None
    return out


def samples_stats(v):
    import numpy as np
    v = np.asarray(v, dtype=np.float64)
    return dict(median=float(np.median(v)), n=int(v.size))


# ================================================================================================ SDAR / LLaDA
def serve(model, eng, make_step, batch, length, gate, args, rows, raw):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_18_e2e as g18e
    from experiments import gate3_e2e_suite as es
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate2e_e2e import layer_refresh_fn
    from experiments.gate3_stage1 import med, time_ops
    ls = es.Layerset(model, batch, length)
    T = ls.T
    m0 = T - 1
    ls.fp8(m0)
    U, L = ls.U, ls.L
    qs, K, V = ls.qs, ls.K, ls.V
    budgets = plan_budgets(T, 1)
    sparse = {a: b for a, b in budgets.items() if b is not None}
    cgen = torch.Generator().manual_seed(29)
    maps = {a: g18e.synthetic_maps(U, T, m0, L, b, cgen) for a, b in sparse.items()}
    allkept = torch.ones((U, T), dtype=torch.bool, device="cuda")
    cand = {}
    dense = {s: k8.SplitDenseFused(U, ls.KV, length, s, ls.scale, "cuda") for s in DENSE_SPLITS}
    for s_, op in dense.items():
        cand[f"dense|s{s_}"] = (lambda op=op: op(qs, K[0], V[0]))
    probe = {"allkept": (allkept, False), **{a: (maps[a][0], True) for a in sparse}}
    for a, (mp, bos) in probe.items():
        for s_ in FOLD_SPLITS:
            cc = k8.FoldedSparse(U, T, s_, ls.scale, "cuda", bos=bos)
            cc.pack(mp)
            cand[f"{a}|s{s_}"] = (lambda cc=cc: cc(qs, K[0], V[0]))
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

    def consumers(a, layer_maps, bos):
        out = []
        for l in range(L):
            cc = k8.FoldedSparse(U, T, split[a], ls.scale, "cuda", bos=bos)
            cc.pack(layer_maps[l])
            out.append(cc)
        return out
    cons = {"allkept": consumers("allkept", [allkept] * L, False)}
    for a in sparse:
        cons[a] = consumers(a, maps[a], True)
    fns = {"dense": lambda l, q, k, v: dense_op(q, k, v),
           "allkept_fa4": lambda l, q, k, v: cons["allkept"][l](q, k, v)}
    plans = {}
    for a in sparse:
        fns[f"{a}|held"] = (lambda l, q, k, v, a=a: cons[a][l](q, k, v))
        fns[f"{a}|refresh"], plans[a] = layer_refresh_fn(ls, m0, cons[a], maps[a])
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
        ops[f"attn|{name}"] = (lambda fn=fn: [fn(l, qs, K[l], V[l]) for l in range(L)][-1])
    commits = [_commit_op(ls.f8[l], K[l], 64 * m0 - 64, 64 * m0 - 32) for l in range(L)]
    ops["commit|fp8"] = lambda: [cm() for cm in commits][-1]
    if model == "sdar":
        hid = torch.randn((batch, ls.BLOCK, eng.model.config.hidden_size), device="cuda", dtype=torch.bfloat16)
        ops["lmhead"] = lambda: eng.model.lm_head(eng.core.norm(hid))
    else:
        from experiments.gate1_10_batched_e2e import rms
        hid = torch.randn((batch * ls.BLOCK, eng.norm.shape[0]), device="cuda", dtype=torch.bfloat16)
        ops["lmhead"] = lambda: rms(hid, eng.norm) @ eng.lm.T
    samples, _, untimed = time_ops(ops, args.rounds, args.repeats, gate, seed=batch * 1000003 + length + 7)
    S = {k: np.asarray(v) for k, v in samples.items()}
    m = {k: med(v) for k, v in samples.items()}
    key = f"{batch}x{length}"
    A_dense = m["step|dense"] - m["lmhead"]
    for name in ["dense", "allkept_fa4"] + list(TIERS) + list(COUNTS):
        b = budgets.get(name)
        if name in ("dense", "allkept_fa4") or b is None:
            src = "allkept_fa4" if name == "allkept_fa4" else "dense"
            F = U_ = m[f"step|{src}"]
            aF = aU = m[f"attn|{src}"]
            A = A_dense
            kept = T
        else:
            F, U_ = m[f"step|{name}|refresh"], m[f"step|{name}|held"]
            aF, aU = m[f"attn|{name}|refresh"], m[f"attn|{name}|held"]
            A = A_dense + m["commit|fp8"]
            kept = b + 1
            src = name
        rows.append(dict(model=model, config=key, batch=batch, length=length, tiles=T, m0=m0, plan=name,
                         timed_as=src, kept_tiles=kept, kept_frac=kept / T, F_ms=F / 1e3, U_ms=U_ / 1e3, A_ms=A / 1e3,
                         attn_refresh_ms=aF / 1e3, attn_held_ms=aU / 1e3, lmhead_ms=m["lmhead"] / 1e3,
                         commit_fp8_ms=m["commit|fp8"] / 1e3, split=split.get(src.replace("allkept_fa4", "allkept"))))
    raw[key] = dict(status="complete", batch=batch, length=length, tiles=T, m0=m0, budgets=budgets, splits=split,
                    plans={a: {k: v for k, v in p.items() if k != "form"} for a, p in plans.items()},
                    median_us=m, samples_us={k: [float(x) for x in v] for k, v in S.items()},
                    untimed_counters=untimed, pinned_routing=pin, peak_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    print(model, key, {r["plan"]: (round(r["F_ms"], 2), round(r["U_ms"], 2), round(r["A_ms"], 2))
                       for r in rows if r["config"] == key}, flush=True)
    del cons, ops, fns, ls, maps, samples
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def cmd_suite(args):
    g3 = c.repoint_g3()
    g3.setup_worker()
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_18_e2e as g18e
    from experiments import gate1_13_kernels as k13
    from experiments.gate3_kernels import install_fast_lse_adoption, install_selector_adoption
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    c.sealed_guard(args.output)
    out = Path(args.output).resolve()
    assert out.is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL)["status"] == "frozen"
    out.mkdir(parents=True, exist_ok=True)
    k13.require_adoption()
    install_fast_lse_adoption(g3.S1 / "lse" / "gate3_fast_lse_adoption.json")
    install_selector_adoption(g3.S1 / "selector_adoption.json")
    model = args.model
    eng, make_step = e16.load_engine(model)
    if model == "llada":
        g18e.install_routing(eng)
    else:
        kern = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
        assert getattr(kern, "gate116_pinned", False), "SDAR RMSNorm num_warps pin not installed"
    rec = dict(gate="2G", stage="d1_suite", model=model, **c.git_identity(), started_utc=c.utc(),
               lease_hours_start=round(c.lease_hours(), 4), configs={},
               timing=f"CUDA-graph replays, fresh seeded random order per round, {args.rounds} rounds x {args.repeats} "
                      "replays after 1 warm-up round; Gate asserts 0 timed captures / compiles",
               maps="synthetic balanced (mandatory + b random optional tiles per unit; task-label free)")
    rows = []
    status = "complete"
    t0 = time.time()

    def dump(final=False):
        if model == "sdar":
            from experiments import gate1_16_sdar_runner as s16
            rec["rmsnorm_pin"] = dict(active=True, configs=s16.pin_receipt())
        rec.update(seconds=time.time() - t0, lease_hours_now=round(c.lease_hours(), 4), torch=torch.__version__)
        c.write_public(out / (f"d1_{model}.json" if final else f"d1_{model}.partial.json"), rec, exist_ok=not final)
        if rows:
            c.write_csv(out / f"d1_{model}.csv", rows)
    try:
        with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
            rec["clock"] = clk
            for batch, length in CONFIGS[model]:
                if args.only and f"{batch}x{length}" not in args.only:
                    continue
                c.checkpoint()
                try:
                    serve(model, eng, make_step, batch, length, gate, args, rows, rec["configs"])
                except torch.cuda.OutOfMemoryError as e:
                    rec["configs"][f"{batch}x{length}"] = dict(status="oom", error=str(e)[:300])
                    gc.collect()
                    torch.cuda.empty_cache()
                dump()
            rec["gate_final"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    rec.update(status=status, finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4))
    dump(final=True)
    print("d1 suite", model, status, flush=True)
    sys.stdout.flush()
    os._exit(0)


# ================================================================================================ DG
def cmd_dg(args):
    g3 = c.repoint_g3()
    g3.setup_worker()
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8  # noqa: F401
    from experiments import gate3_dg_e2e as d3
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    from experiments.gate3_kernels import install_selector_adoption
    from experiments.gate3_stage1 import locked_clocks, med, time_ops
    from scripts.llada_value_compile_gate import Gate
    d3._paths()
    c.sealed_guard(args.output)
    out = Path(args.output).resolve()
    assert out.is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL)["status"] == "frozen"
    out.mkdir(parents=True, exist_ok=True)
    install_selector_adoption(g3.S1 / "selector_adoption.json")
    rows, states = [], {}
    rec = dict(gate="2G", stage="d1_dg_module", **c.git_identity(), started_utc=c.utc(),
               lease_hours_start=round(c.lease_hours(), 4), non_global_step_ms=DG_NON_GLOBAL_MS,
               non_global_source="Gate 2S-4 stage4_e2e/attempt001/dg_e2e.json full_model.non_global_step_ms "
                                 "(clean30 dense_full_fix51994 S/N minus the fitted 5-GLOBAL dense cost)")
    t0 = time.time()
    status = "complete"
    try:
        with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
            rec["clock"] = clk
            for length in DG_LENGTHS:
                c.checkpoint()
                T = math.ceil(length / 64)
                m0 = T - DG_MANDATORY
                st = d3.State(length, m0)
                assert st.T == T, (st.T, T)
                budgets = plan_budgets(T, DG_MANDATORY)
                res = ResidentPagedFA4()
                sel, maps = {}, {}
                for a, b in budgets.items():
                    if b is None:
                        continue
                    if b not in sel:
                        sel[b] = st.selector(b, True)
                    maps[a] = sel[b](st.discover()).clone()
                    res.refresh(a, maps[a], st.cache, st.table, st.length, st.n, st.splits)
                allk = torch.ones((st.units, T), dtype=torch.bool, device="cuda")
                res.refresh("allkept", allk, st.cache, st.table, st.length, st.n, st.splits, fold=False)
                ops = {}
                for s_ in sorted({1, 2, 4, 8, st.splits}):
                    ops[f"dense|s{s_}"] = (lambda s_=s_: st.G.dense(0, s_))
                ops["allkept|held"] = lambda: res.held("allkept", st.query, st.cache, st.table, st.output)
                for a in maps:
                    ops[f"{a}|held"] = (lambda a=a: res.held(a, st.query, st.cache, st.table, st.output))

                    def rr(a=a, b=budgets[a]):
                        sel[b](st.discover())
                        res.refresh(a, maps[a], st.cache, st.table, st.length, st.n, st.splits)
                        return res.held(a, st.query, st.cache, st.table, st.output)
                    ops[f"{a}|refresh"] = rr
                ops["fp8_commit"] = _commit_op(st.f8, st.cache, 64 * m0 - 256, 64 * m0, st.table)
                samples, _, untimed = time_ops(ops, args.rounds, args.repeats, gate, seed=length + 2027)
                m = {k: med(v) for k, v in samples.items()}
                sd = min((k for k in m if k.startswith("dense|")), key=lambda k: m[k])
                dense5 = 5 * m[sd] / 1e3
                C0 = DG_NON_GLOBAL_MS
                for name in ["dense", "allkept_fa4"] + list(TIERS) + list(COUNTS):
                    b = budgets.get(name)
                    if name == "dense" or (name in COUNTS and b is None):
                        mF = mU = dense5
                        A = C0 + dense5
                        kept, src = T, "dense"
                    elif name == "allkept_fa4":
                        mF = mU = 5 * m["allkept|held"] / 1e3
                        A = C0 + dense5
                        kept, src = T, "allkept_fa4"
                    else:
                        mF, mU = 5 * m[f"{name}|refresh"] / 1e3, 5 * m[f"{name}|held"] / 1e3
                        A = C0 + dense5 + 5 * m["fp8_commit"] / 1e3
                        kept, src = b + DG_MANDATORY, name
                    rows.append(dict(model="dg", config=f"1x{length}", batch=1, length=length, tiles=T, m0=m0,
                                     plan=name, timed_as=src, kept_tiles=kept, kept_frac=kept / T, F_ms=C0 + mF,
                                     U_ms=C0 + mU, A_ms=A, attn_refresh_ms=mF, attn_held_ms=mU,
                                     commit_fp8_ms=5 * m["fp8_commit"] / 1e3, non_global_ms=C0,
                                     dense_split=sd))
                states[f"1x{length}"] = dict(length=length, tiles=T, m0=m0, budgets=budgets, dense_split=sd,
                                             median_us=m, samples_us={k: [float(x) for x in v] for k, v in
                                                                      samples.items()}, untimed_counters=untimed)
                print("dg", length, {r["plan"]: (round(r["attn_refresh_ms"], 3), round(r["attn_held_ms"], 3))
                                     for r in rows if r["length"] == length}, flush=True)
                del st, res, ops, samples, maps, sel
                gc.collect()
                torch.cuda.empty_cache()
                rec["states"] = states
                c.write_public(out / "d1_dg.partial.json", rec, exist_ok=True)
                c.write_csv(out / "d1_dg.csv", rows)
            rec["gate_final"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    rec.update(status=status, states=states, seconds=time.time() - t0, finished_utc=c.utc(),
               lease_hours_end=round(c.lease_hours(), 4))
    c.write_public(out / "d1_dg.json", rec)
    c.write_csv(out / "d1_dg.csv", rows)
    print("d1 dg", status, flush=True)
    sys.stdout.flush()
    os._exit(0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suite")
    s.add_argument("--model", choices=("sdar", "llada"), required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--rounds", type=int, default=15)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--lock", type=int, default=1755)
    s.add_argument("--only", nargs="*", default=None)
    d = sub.add_parser("dg")
    d.add_argument("--output", required=True)
    d.add_argument("--rounds", type=int, default=15)
    d.add_argument("--repeats", type=int, default=10)
    d.add_argument("--lock", type=int, default=1755)
    args = p.parse_args(argv)
    {"suite": cmd_suite, "dg": cmd_dg}[args.cmd](args)


if __name__ == "__main__":
    main()
