"""Gate 2E (D-083) Stage 3: locked-clock (1755 MHz) CUDA-graphed batched E2E decode timing of the strongest Track A /
Track B policies with REAL recorded keep maps, on the frozen Gate 3 suite (``gate3_e2e_suite``, imported read-only and
re-pointed at this study; no file modified).

Per (model, batch x length): every arm's attention module and full CUDA-graphed decode step (held / refresh), the
amortized step ``(1 - f) held + f refresh + FP8 commit / (N/C)`` with the arm's measured ``f`` and ``N/C`` from the
Gate 2E accuracy records of the same length class, ``W_req = N_req x amortized step``, plus the frozen suite's dense,
``allkept_fa4`` and ``em@2B`` baselines. 21 rounds x 10 replays, fresh seeded random order per round, ``Gate`` asserts
0 timed captures / compiles; SM clock locked at 1755 MHz and reset with ``-rgc`` on exit (``gate3_stage1.locked_clocks``).

Gate 2E additions:

* per-layer refresh budgets (``hmmx@*`` / ``auto``): the refresh step of layer ``l`` selects with the layer's own budget
  (mean kept optional tiles per unit of the recorded maps of that layer), so heterogeneous layer budgets are timed;
* per-request overhead of the prefill probe (frozen ``fast_lse`` on the last prompt block of every layer + the budget
  curves as implemented here) and of the CPU minimax solve, timed eagerly (CUDA events / perf_counter), reported in ms
  and as a share of ``W_req``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2e_common as c  # noqa: E402

MAPS_RUN = c.STUDY / "stage3_maps/attempt001"               # public records of the map-recording run
MAPS = c.PRIVATE / "stage3_maps" / c.run_key(MAPS_RUN)    # its keep maps (mode 0700)
# suite arm name -> Gate 2E policy. Every timed arm name starts with ``primal`` so the frozen suite's row builder finds
# its ``|held`` / ``|refresh`` ops; ``primal@NN`` are the frozen uniform tiers, the rest use per-layer budgets.
SUITE_ARMS = {"primal@95": "fix@95", "primal@97": "fix@97", "primal_hmmx95": "hmmx@95:c2",
              "primal_hmmx97": "hmmx@97:c2"}
COHORT_OF = {("sdar", 8192): "ruler8k", ("sdar", 32768): "ruler32k", ("llada", 8192): "ruler8k",
             ("llada", 32768): "ruler32k", ("llada", 131072): "lbv2"}
MIN_TOKENS = {("llada", 131072): 100000}                  # rates of the 128K configs from the long LBv2 items only
CONFIGS = {"sdar": [(1, 8192, "real"), (4, 8192, "real"), (8, 8192, "real"), (1, 32768, "real"), (4, 32768, "real"),
                    (8, 32768, "real")],
           "llada": [(4, 8192, "real"), (8, 8192, "real"), (4, 32768, "real"), (8, 32768, "real"),
                     (4, 131072, "real")]}


def arm_dir(name):
    from experiments.gate2d_runner import arm_dir as ad
    return ad(name)


def events_of(leaf, layers, second=False):
    """``gate1_16_e2e.first_events`` for the first refresh event (Call 1), or for a Call-5-activated arm the SECOND
    event (its first refresh with the solved split; the runner records 2 x layers maps for ``:call1`` arms)."""
    import torch
    from experiments import gate1_16_e2e as e16
    if not second:
        return e16.first_events(leaf, layers)
    out = {}
    for f in sorted((Path(leaf) / "private").glob("masks_*.pt")):
        ev = torch.load(f)[layers:2 * layers]
        if len(ev) == layers and len({m["layer"] for m in ev}) == layers and len({m["length"] for m in ev}) == 1:
            out[f.stem[len("masks_"):]] = dict(length=ev[0]["length"], m0=ev[0]["m0"],
                                               maps=[m["keep"].bool() for m in ev])
    if not out:
        raise FileNotFoundError(f"no complete second refresh events under {leaf}")
    return out


def rates_of(model, cohort, arm, roots, min_tokens=0, fallback=True, _sub=None):
    """f (refresh layer calls / denoise layer calls), N/C and mean N per request of ``arm`` on ``cohort`` (requests
    with at least ``min_tokens`` prompt tokens)."""
    refresh = layer_calls = N = C = n = 0
    for root in roots:
        f = Path(root) / (_sub or f"{model}_{cohort}") / arm_dir(arm) / "records.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("prompt_tokens", min_tokens) < min_tokens:
                continue
            a = r["accounting"]
            refresh += a["refresh_layer_calls"]
            layer_calls += a["denoise_layer_calls"]
            N += r["N"]
            C += r["C"]
            n += 1
    if not n and arm.startswith(("fix@", "allkept")) and fallback:
        # fixed tiers of the inherited 32K+ cells come from Gate 2D Phase 1 (same frozen path; fix@95 parity checked)
        from experiments.gate2e_analysis import G2D, G2D_SUB
        sub = G2D_SUB.get((model, cohort))
        if sub and (G2D / sub / arm_dir(arm) / "records.jsonl").exists():
            r = rates_of(model, sub.split("_", 1)[1], arm, [G2D.parent / G2D.name], min_tokens, fallback=False,
                         _sub=sub)
            return dict(r, source=f"gate2d_phase1:{sub}/{arm_dir(arm)}")
    if not n:
        raise FileNotFoundError(f"no records for {model} {cohort} {arm}")
    return dict(f=refresh / layer_calls, calls_per_canvas=N / C, N_req=N / n, requests=n,
                source=f"{model}_{cohort}/{arm_dir(arm)}")


def repoint_g3():
    """Bind the read-only Gate 3 configuration module to this study's lease, private dirs and cutoffs (runtime
    attributes only). ``S1`` (Gate 3's adopted fast-lse / selector tables) is kept: it is read, never written."""
    from experiments import gate3_common as g3
    g3.STUDY, g3.LEASE, g3.PRIVATE, g3.PRIVATE_CACHE = c.STUDY, c.LEASE, c.PRIVATE, c.PRIVATE_CACHE
    g3.S2, g3.S3, g3.FINAL, g3.QUEUE = c.STAGE3, c.STAGE3, c.FINAL, c.STUDY / "queue"
    g3.TARGET_HOURS, g3.WORKER_CUTOFF_HOURS, g3.HARD_CAP_HOURS = c.TARGET_HOURS, c.SOFT_CUTOFF_HOURS, c.HARD_CAP_HOURS
    g3.sealed_guard = c.sealed_guard
    g3.checkpoint = lambda stop_hours=c.SOFT_CUTOFF_HOURS: c.checkpoint(stop_hours)
    g3.lease_hours = lambda: c.lease_hours()
    return g3


def parse_policies(items, default):
    """``["primal_hmmx97=hmmx@97:c2:prof", ...]`` -> mapping (suite arm names must start with ``primal``)."""
    out = dict(default)
    for it in items or []:
        k, v = it.split("=", 1)
        assert k.startswith("primal"), k
        out[k] = v
    return out


def repoint(model, auto_arm, roots, policies=None, maps_run=None):
    from experiments import gate3_e2e_suite as es
    from experiments import gate1_16_e2e as e16
    repoint_g3()
    es.req_stats = lambda leaf, model_: dict(note="per-config rates from the Gate 2E records (cohort of the length)")
    arms = dict(policies or SUITE_ARMS, **({"primal_auto": auto_arm} if auto_arm else {}))
    cur = {}

    maps_root = c.PRIVATE / "stage3_maps" / c.run_key(maps_run) if maps_run else MAPS

    def mapdir(arm):
        return maps_root / f"{model}_{COHORT_OF[(model, cur['length'])]}" / arm_dir(arms[arm])

    es.LEAVES = {model: {a: mapdir for a in arms}}

    def real_maps(model_, batch, arms_, layers):
        events = {a: events_of(mapdir(a), layers, second=":call1" in arms[a]) for a in arms_}
        maps, meta = e16.ragged_batch(events, batch, layers, order="primal@95")
        cur["maps"] = maps
        return maps, meta["m0"], dict(kind=f"real recorded Gate 2E maps ({model}_{COHORT_OF[(model, cur['length'])]},"
                                           " first refresh event = canvas 1 Call 1)", **meta)
    orig_refresh = es.primal_refresh_fn

    def refresh_fn(ls, arm, m0, cons, kernels="gate3", keeps=None, hold=None):
        if arm.startswith("primal@"):
            return orig_refresh(ls, arm, m0, cons, kernels=kernels, keeps=keeps, hold=hold)
        return layer_refresh_fn(ls, m0, cons, hold)
    orig_serve = es.serve_config

    def serve_config(model_, eng, make_step, batch, length, source, rates, gate, args, rows, kernels_both=False):
        cur["length"] = length
        cohort = COHORT_OF[(model_, length)]
        mt = MIN_TOKENS.get((model_, length), 0)
        rates = {a: rates_of(model_, cohort, arms[a], roots, mt) for a in arms}
        n0 = len(rows)
        out = orig_serve(model_, eng, make_step, batch, length, source, rates, gate, args, rows, kernels_both=False)
        own = dict(rates)
        for a in ("allkept_fa4",):
            try:
                own[a] = rates_of(model_, cohort, a, roots, mt)
            except FileNotFoundError:
                pass
        for r in rows[n0:]:
            r["cohort_rates"] = cohort
            r["policy"] = arms.get(r["arm"], r["arm"])
            pol = r["arm"] if r["arm"] in own else ("allkept_fa4" if r["arm"] in ("dense", "allkept_fa4") else None)
            if pol in own:                                            # W with the arm's own measured N per request
                r["N_req_own"] = round(own[pol]["N_req"], 2)
                r["W_req_own_s"] = r["step_amortized_ms"] / 1e3 * own[pol]["N_req"]
        if isinstance(out, dict):
            out["rates"] = rates
            out["policies"] = arms
            out["overhead"] = overhead(model_, batch, out.get("length") or length, out.get("m0"), auto_arm, roots)
        return out
    es.real_maps = real_maps
    es.primal_refresh_fn = refresh_fn
    es.serve_config = serve_config
    es.CONFIGS = {model: CONFIGS[model]}
    return es


def layer_refresh_fn(ls, m0, cons, hold):
    """Refresh closure with a per-layer budget: layer ``l`` selects ``B_l`` = the mean kept optional tiles per unit of
    its recorded held map (frozen ``fast_lse`` -> ``select_principled_fast`` -> pack -> consumer)."""
    import torch
    from experiments import gate3_kernels as k3
    from experiments.gate1_18_screen import primal_plan
    T, must = ls.T, range(m0, ls.T)
    lm8 = torch.empty((ls.U, T, 32), device="cuda")
    pas, fws = [], []
    for l in range(ls.L):
        b = max(1, int(round(float(hold[l][:, :m0].sum()) / ls.U)))
        parm, quota, cap, floor = primal_plan(b, m0, ls.NH)
        pas.append(dict(cap=cap, total=ls.NH * quota, floor=floor, bos=parm.bos, form=parm.rank, budget=b))
        fws.append(ls.k10.FloorWorkspace(ls.U, T, 32, cap, T, "cuda"))

    def fn(l, q, k, v):
        pa = pas[l]
        x = k3.fast_lse(q, k, ls.f8[l].buf, ls.f8[l].chan, ls.scale, m0, ls.length, out=lm8)
        k3.select_principled_fast(x, must, pa["cap"], pa["total"], workspace=fws[l], q=q, k=k, form=pa["form"],
                                  tiles=T, mandatory_tiles=must, batch=ls.batch, bos=pa["bos"], scale=ls.scale,
                                  units_per_kv=ls.NH // ls.NKV, floor=pa["floor"])
        cons[l].pack(hold[l])
        return cons[l](q, k, v)
    return fn, dict(per_layer_budget=[p["budget"] for p in pas], cap=[p["cap"] for p in pas])


def overhead(model, batch, length, m0, auto_arm, roots, reps=7):
    """Per-request probe (all layers, one request) and minimax-solve wall time, eager, median of ``reps``."""
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_10_kernels as k10
    from experiments import gate3_kernels as k3
    from experiments import gate2e_policy as gp
    from experiments import gate2e_control as ctl
    G = e16.GEOM[model]
    L, NH, NKV, D = G["layers"], G["NH"], G["NKV"], e16.D
    p0 = max(256, ((length - 64) // 64) * 64)
    gen = torch.Generator(device="cuda").manual_seed(31)
    K = [torch.randn((NKV, p0, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    q = torch.randn((NH, 32, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    scale = D ** -0.5
    m0p = (p0 - 32) // 64
    tiles = k10.tile_count(p0)
    f8 = [k10.FP8Keys(NKV, p0 + 64, D, "cuda").extend(K[l], 64 * m0p) for l in range(L)]
    lm = torch.empty((NH, tiles, 32), device="cuda")

    def disc_only():
        for l in range(L):
            k3.fast_lse(q, K[l], f8[l].buf, f8[l].chan, scale, m0p, p0, out=lm)

    def full_probe():
        return {l: gp.probe_layer(q, K[l], p0, scale)[0] for l in range(L)}
    t_disc, t_full, t_solve = [], [], []
    specs = full_probe()
    disc_only()
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        disc_only()
        torch.cuda.synchronize()
        t_disc.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        specs = full_probe()
        torch.cuda.synchronize()
        t_full.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for name in ("hmmx@95:c2", "hmmx@97:c2") + ((auto_arm,) if auto_arm else ()):
            cc = ctl.build(name, model, range(L))
            cc.set_probe(specs)
        t_solve.append((time.perf_counter() - t0) / (3 if auto_arm else 2))
    del K, f8
    torch.cuda.empty_cache()
    return dict(probe_p0=p0, layers=L, probe_discovery_ms=1e3 * statistics.median(t_disc),
                probe_full_ms=1e3 * statistics.median(t_full), solve_ms=1e3 * statistics.median(t_solve),
                note="per request (batch-independent); probe_full = FP8 key copy + fast_lse + spectrum / budget "
                     "curves as implemented in gate2e_policy.probe_layer; probe_discovery = fast_lse only (an FP8 key "
                     "cache shared with the policy); solve = CPU H-MMX / auto solve")


# ----------------------------------------------------------------------------- DG 5-GLOBAL module bench
DG_POLICIES = {"primal@95": "fix@95", "primal_hmmx95": "hmmx@95:c2:call1", "primal_hmmx97": "hmmx@97:c2:call1"}
G113_REAL45K = REPO / "results/gate1_13_principled_alloc_fast_lse_20261208/stage3_full_verify/attempt001/" \
                      "dg_graphwalks45k_64/geo_2_disc-fast"


def dg_layer_sigmas(cohort, arm, roots, layers=5):
    """Mean per-layer equivalent skip over the requests of a dynamic DG arm (layer order = sorted layer ids)."""
    acc = [[] for _ in range(layers)]
    for root in roots:
        f = Path(root) / f"dg_{cohort}" / arm_dir(arm) / "records.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                sg = json.loads(line).get("sigma") or {}
                for i, k in enumerate(sorted(sg, key=int)[:layers]):
                    acc[i].append(float(sg[k]))
    return [statistics.mean(a) if a else None for a in acc]


def cmd_dg(args):
    """5-GLOBAL attention module of DG on the real exposed GW-45K geometry (Gate 1.13 recorded Primal maps fix the
    length / m0); per arm, per layer: resident held and refresh (frozen fast_lse + bos phantom + select_principled_fast
    at the layer's own budget + resident pack + held). Module per call = sum_l [(1 - f) held_l + f refresh_l +
    commit / (N/C)] with the arm's measured f and N/C on GW-45K."""
    g3 = repoint_g3()
    g3.setup_worker()
    import gc
    import numpy as np
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate3_dg_e2e as d3
    from experiments.gate1_7_latency import ratio_ci
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    from experiments.gate3_kernels import install_selector_adoption
    from experiments.gate3_stage1 import locked_clocks, med, time_ops
    from scripts.llada_value_compile_gate import Gate
    from experiments import gate2e_control as ctl
    d3._paths()
    out = Path(args.output).resolve()
    c.sealed_guard(out)
    assert out.is_relative_to(c.STUDY)
    out.mkdir(parents=True, exist_ok=True)
    install_selector_adoption(g3.S1 / "selector_adoption.json")
    roots = [Path(r) for r in (args.rate_roots or [c.STAGE1, c.STAGE2])]
    pols = dict(parse_policies(args.policy, DG_POLICIES), **({"primal_auto": args.auto_arm} if args.auto_arm else {}))
    rates = {a: rates_of("dg", args.cohort, p, roots) for a, p in pols.items()}
    rows, states = [], []
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        ev = e16.first_events(G113_REAL45K, 5)
        _, meta = e16.ragged_batch({"primal": ev}, 1, 5, mandatory=4)
        length, m0 = meta["length"], meta["m0"]
        st = d3.State(length, m0)
        T = st.T
        b95 = prefix_budget(T, T - m0, 0.95)
        budgets = {}
        for a, p in pols.items():
            if p.startswith("fix@"):
                budgets[a] = [prefix_budget(T, T - m0, int(p[4:]) / 100)] * 5
            else:
                sig = dg_layer_sigmas(args.cohort, p, roots)
                raw = [ctl.budget_of(s_, T, m0) if s_ is not None else b95 for s_ in sig]
                if p.startswith("hmmx@"):                        # budget-neutral at the arm's own level
                    lv = int(p[5:7]) / 100
                    tot = 5 * prefix_budget(T, T - m0, lv)
                    nb = ctl.largest_remainder({i: x * tot / sum(raw) for i, x in enumerate(raw)}, 1, m0)
                    raw = [nb[i] for i in range(5)]
                budgets[a] = raw
        res = ResidentPagedFA4()
        sel = {}
        maps = {}
        for a, bl in budgets.items():
            maps[a] = []
            for l, b in enumerate(bl):
                if b not in sel:
                    sel[b] = st.selector(b, True)
                keep = sel[b](st.discover()).clone()
                maps[a].append(keep)
                res.refresh(f"{a}|{l}", keep, st.cache, st.table, st.length, st.n, st.splits)
        from experiments import gate1_8_kernels as k8
        from experiments.gate1_8_latency import uniform_map
        b2 = min(m0, 2 * b95)
        em_map = uniform_map(st.units, T, m0, b2, b2).cuda()
        res.refresh("em", em_map, st.cache, st.table, st.length, st.n, st.splits, fold=False)
        sw = k8.SelectWorkspace(st.G.discover(), b2)
        must = range(m0, T)
        ops = {}
        for s_ in sorted({1, 2, 4, 8, st.splits}):
            ops[f"dense|s{s_}"] = (lambda s_=s_: st.G.dense(0, s_))
        for a, bl in budgets.items():
            for l, b in enumerate(bl):
                key = f"{a}|{l}"
                ops[f"held|{key}"] = (lambda key=key: res.held(key, st.query, st.cache, st.table, st.output))

                def rr(key=key, b=b, l=l, a=a):
                    sel[b](st.discover())
                    res.refresh(key, maps[a][l], st.cache, st.table, st.length, st.n, st.splits)
                    return res.held(key, st.query, st.cache, st.table, st.output)
                ops[f"refresh|{key}"] = rr
        ops["em2b_held"] = lambda: res.held("em", st.query, st.cache, st.table, st.output)

        def em_refresh():
            k8.select_fused(st.G.discover(), must, 0., b2, fixed=b2, workspace=sw)
            res.refresh("em", em_map, st.cache, st.table, st.length, st.n, st.splits, fold=False)
            return res.held("em", st.query, st.cache, st.table, st.output)
        ops["em2b_refresh"] = em_refresh
        ops["fp8_commit"] = _commit_op(st.f8, st.cache, 64 * m0 - 256, 64 * m0, st.table)
        samples, _, untimed = time_ops(ops, args.rounds, args.repeats, gate, seed=length + 2026)
        S = {k: np.asarray(v) for k, v in samples.items()}
        m = {k: med(v) for k, v in samples.items()}
        sd = min((k for k in m if k.startswith("dense|")), key=lambda k: m[k])
        f95, nc95 = rates["primal@95"]["f"], rates["primal@95"]["calls_per_canvas"]
        mod = {"dense_fa4": 5 * S[sd], "em2b": 5 * ((1 - f95) * S["em2b_held"] + f95 * S["em2b_refresh"])}
        for a in budgets:
            f, nc = rates[a]["f"], rates[a]["calls_per_canvas"]
            mod[a] = sum((1 - f) * S[f"held|{a}|{l}"] + f * S[f"refresh|{a}|{l}"] + S["fp8_commit"] / nc
                         for l in range(5))
        for a, v in mod.items():
            rd, rp = ratio_ci(v, mod["dense_fa4"]), ratio_ci(v, mod["primal@95"])
            r_ = rates.get(a, rates["primal@95"])
            n_req = r_["N_req"]
            rows.append(dict(model="dg", config=f"1x{length}", cohort=args.cohort, arm=a, policy=pols.get(a, a),
                             layer_budgets=json.dumps(budgets.get(a)) if a in budgets else None,
                             module_us=float(np.median(v)), ratio_vs_dense=rd["ratio"], dense_ci_lo=rd["ci_lo"],
                             dense_ci_hi=rd["ci_hi"], ratio_vs_fix95=rp["ratio"], fix95_ci_lo=rp["ci_lo"],
                             fix95_ci_hi=rp["ci_hi"], f=round(r_["f"], 4),
                             calls_per_canvas=round(r_["calls_per_canvas"], 3), N_req=round(n_req, 1),
                             attn_module_per_req_s=float(np.median(v)) * n_req / 1e6,
                             kept_optional_per_unit=(float(sum(float(k[:, :m0].sum()) for k in maps[a]))
                                                     / (5 * st.units)) if a in maps else None))
        states.append(dict(length=length, tiles=T, m0=m0, b95=b95, em2b_tiles=b2, dense_split=sd, budgets=budgets,
                           median_us=m, untimed_counters=untimed, map_geometry=meta))
        rec = dict(gate="2e", stage="stage3_dg_module", **c.git_identity(), utc=c.utc(), clock=clk, rates=rates,
                   states=states, gate_final=gate.snapshot(),
                   note="DG 5-GLOBAL attention module only (the vLLM PIECEWISE decode step around it is not graphed "
                        "here); real GW-45K geometry, synthetic Q / KV, per-layer budgets from the recorded Gate 2E "
                        "solves (mean equivalent skip per layer over the cohort)")
    c.write_public(out / "dg_module.json", rec)
    c.write_csv(out / "dg_module.csv", rows)
    print("dg module", {r_["arm"]: (round(r_["module_us"], 1), round(r_["ratio_vs_dense"], 3)) for r_ in rows},
          flush=True)
    del st, res, ops, samples
    gc.collect()
    os._exit(0)


def cmd_suite(args):
    c.sealed_guard(args.output)
    out = Path(args.output).resolve()
    assert out.is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL)["status"] == "frozen"
    roots = [Path(r) for r in (args.rate_roots or [c.STAGE1, c.STAGE2])]
    es = repoint(args.model, args.auto_arm, roots, parse_policies(args.policy, SUITE_ARMS),
                 Path(args.maps_run).resolve() if args.maps_run else None)
    if args.only:
        es.CONFIGS = {args.model: [x for x in es.CONFIGS[args.model] if f"{x[0]}x{x[1]}" in args.only]}
    ns = argparse.Namespace(model=args.model, output=str(out), rounds=args.rounds, repeats=args.repeats,
                            lock=args.lock, only=None, skip_parity=args.skip_parity, skip_hygiene=args.skip_hygiene,
                            skip_ragged=True)
    es.cmd_suite(ns)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suite")
    s.add_argument("--model", choices=("sdar", "llada"), required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--auto-arm", default=None)
    s.add_argument("--policy", nargs="*", default=None, help="suite arm overrides, e.g. primal_hmmx97=hmmx@97:c2:prof")
    s.add_argument("--rate-roots", nargs="*", default=None)
    s.add_argument("--maps-run", default=None, help="map-recording run dir (default stage3_maps/attempt001)")
    s.add_argument("--rounds", type=int, default=21)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--lock", type=int, default=1755)
    s.add_argument("--only", nargs="*", default=None)
    s.add_argument("--skip-parity", action="store_true")
    s.add_argument("--skip-hygiene", action="store_true")
    d = sub.add_parser("dg")
    d.add_argument("--output", required=True)
    d.add_argument("--cohort", default="gw45k")
    d.add_argument("--auto-arm", default=None)
    d.add_argument("--policy", nargs="*", default=None)
    d.add_argument("--rate-roots", nargs="*", default=None)
    d.add_argument("--rounds", type=int, default=21)
    d.add_argument("--repeats", type=int, default=10)
    d.add_argument("--lock", type=int, default=1755)
    args = p.parse_args(argv)
    {"suite": cmd_suite, "dg": cmd_dg}[args.cmd](args)


if __name__ == "__main__":
    main()
