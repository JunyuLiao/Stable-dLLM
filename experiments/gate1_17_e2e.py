"""Gate 1.17 Stage 3: the core Accuracy-Latency Joint Frontier timing. Real recorded per-layer ragged maps of every
point of the frozen Cond-Winner curve and of Primal ``R1-Geo(B) + fast_lse`` at 90 / 95 / 97 %, against EM@2B and
SplitDenseFused, on

* ``latency <llada|sdar>``: the attention module only (every layer's own map, one shared K/V buffer; per layer held =
  FoldedSparse on the packed real map, refresh = fast-lse FP8 discovery + the rule's selector (into its workspace) +
  FoldLists pack + FoldedSparse; per-layer amortized = (1 - f) held + f refresh + FP8 commit / (N/C));
* ``e2e <llada|sdar>``: one CUDA graph per full decode step (20-layer LLaDA2.2-mini ``gate1_10_batched_e2e.Engine``;
  36-layer SDAR-8B-Chat-b32 ``gate1_14_sdar_e2e.Step`` under the Gate 1.16 RMSNorm num_warps pin), each layer consuming
  its own real map, plus the graphed-vs-eager parity of the Cond-Winner refresh step (``e2e_parity_<model>.json``:
  logits bitwise, max |diff| = 0.0, selection maps equal in every layer);
* ``dg``: DiffusionGemma GLOBAL-layer attention (5 layers; paged FA4 local fix, exact BOS-0 merge) on the real GW-45K
  state and the 128K planted-stress state.

This is the Gate 1.16 Stage 3 harness (``experiments/gate1_16_e2e.py``, read-only: its map loaders, ragged batching,
planted geometry, amortization and summaries are imported unchanged) generalized from one Primal + Dual arms to any
number of Primal budget points (``primal@0.90=DIR``; per-length budget ``prefix_budget(T, 1, 0.90)``; DG ``primal@64``
= fixed tiles:64, stress 102) and Gate 1.17 cond arms (``cond:<rel|damp>:<lambda>:<cap>=DIR``; selector
``gate1_17_kernels.select_threshold``). EM@2B = exact BF16 discovery + ``select_fused`` fixed 2 x B95 (LLaDA / SDAR;
Primal@95's f and N/C, same r = 4 schedule) or 2 x 64 / 2 x 102 (DG; Gate 1.7 canonical EM leaf rates). Lengths with no
exposed cohort (64K, 128K) use the Gate 1.7 planted-stress geometry with each rule's own maps. Timing: CUDA-graph
replays, randomized interleaved rounds (``gate1_7_latency.time_graphs``); ``Gate`` asserts zero timed captures /
compiles.
"""
import argparse
import gc
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate1_17_common as g17  # noqa: E402
from experiments import gate1_16_e2e as e16  # noqa: E402

GEOM = e16.GEOM
D, BLOCK = e16.D, e16.BLOCK
PRIMAL = "geo:2:disc=fast"
EM_SKIP = 0.95
SOURCES = ("experiments/gate1_17_e2e.py", "experiments/gate1_17_kernels.py", "experiments/gate1_17_policy.py",
           "experiments/gate1_17_common.py", *e16.SOURCES)


# ----------------------------------------------------------------------------- arms
def parse_arms(specs):
    """``NAME=DIR`` specs -> (primal {name: target}, cond {name: Arm117 / Arm116}, leaves {name: Path})."""
    from experiments import gate1_17_policy as p17
    primal, cond, leaves = {}, {}, {}
    for spec in specs:
        name, leaf = spec.split("=", 1)
        if name in leaves:
            raise ValueError(f"duplicate arm {name}")
        leaves[name] = Path(leaf).resolve()
        if name.startswith("primal@"):
            primal[name] = float(name.split("@", 1)[1])
        else:
            cond[name] = p17.parse_any(name)
    if not primal or not cond:
        raise ValueError("need at least one primal@... and one cond arm")
    return primal, cond, leaves


def ref_primal(primal):
    """The Primal point whose f / N/C and budget define EM@2B (the 95 % point, else the closest)."""
    return min(primal, key=lambda n: abs(primal[n] - (EM_SKIP if primal[n] < 1 else 64)))


def budget_of(target, T, mandatory=1):
    from experiments.gate1_bvsa_selectors import prefix_budget
    return prefix_budget(T, mandatory, target)


def plans(primal, T, m0, mandatory=1, fixed=None):
    """{primal name: (B, quota, cap, floor)}; DG names carry a fixed tile budget (``fixed`` overrides it)."""
    from experiments import gate1_17_policy as p17
    out = {}
    for n, t in primal.items():
        B = int(fixed if fixed is not None else (t if t >= 1 else budget_of(t, T, mandatory)))
        out[n] = (B, *p17.primal_plan(B, m0))
    return out


def cap_of(arm, m0):
    from experiments import gate1_17_kernels as k17
    return k17.cap_of(arm.caplaw, m0)


def caps(arms, cond, pl, m0):
    return {a: (pl[a][2] if a in pl else cap_of(cond[a], m0)) for a in arms}


def selectors_planted(primal, cond, mandatory=1):
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_17_kernels as k17
    parm = p13.parse_arm113(PRIMAL)
    sels = {}
    for n, t in primal.items():
        def sel(geo, lm, T, m0, t=t):
            must = getattr(geo, "mandatory", None) or range(m0, T)
            B = int(t) if t >= 1 else budget_of(t, T, mandatory)
            q, c, fl = p13.plan(parm, B, m0)
            return k13.select_principled(lm, must, c, lm.shape[0] * q, form=parm.rank, tiles=T, mandatory_tiles=must,
                                         floor=fl)
        sels[n] = sel
    for n, a in cond.items():
        def csel(geo, lm, T, m0, a=a):
            must = getattr(geo, "mandatory", None) or range(m0, T)
            return k17.select_threshold(lm, must, k17.cap_of(a.caplaw, m0), a.lam, mode=a.mode, tiles=T,
                                        mandatory_tiles=must)
        sels[n] = csel
    return sels


def maps_for(model, spec, batch, events, primal, cond, units):
    layers = GEOM[model]["layers"]
    if spec == "real":
        maps, meta = e16.ragged_batch(events, batch, layers, order=ref_primal(primal))
        return maps, meta["m0"], meta["length"], dict(kind="real ragged maps", **meta)
    length = int(spec)
    maps, m0, _ = e16.planted(length, layers, units, batch, selectors_planted(primal, cond))
    T = math.ceil(length / 64)
    return maps, m0, length, dict(kind="Gate 1.7 planted-stress geometry, each rule's own maps",
                                  primal_budgets={n: budget_of(t, T) for n, t in primal.items()})


def arms_and_rates(args, model):
    from experiments import gate1_13_policy as p13
    primal, cond, leaves = parse_arms(args.arms)
    parm = p13.parse_arm113(PRIMAL)
    r = {n: e16.rates(leaves[n], model, parm) for n in primal}
    r.update({n: e16.rates(leaves[n], model, a) for n, a in cond.items()})
    if args.em_rates:
        from experiments.gate1_8_policy import parse_arm as parse18
        r["em2b"] = e16.rates(args.em_rates, model, parse18("uniformx:1"))
    else:
        rp = ref_primal(primal)
        r["em2b"] = dict(r[rp], note=f"EM@2B uses {rp}'s f and N/C (same r = 4 schedule)")
    return primal, cond, leaves, r


# ----------------------------------------------------------------------------- LLaDA / SDAR attention module
def module_latency(model, batch, length, maps, m0, primal, cond, arm_rates, gate, args, rows):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_17_kernels as k17
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import median, time_graphs
    G = GEOM[model]
    NH, NKV, L = G["NH"], G["NKV"], G["layers"]
    T = math.ceil(length / 64)
    must = range(m0, T)
    U, KV, scale = batch * NH, batch * NKV, D ** -.5
    pl = plans(primal, T, m0)
    parm = p13.parse_arm113(PRIMAL)
    B95 = budget_of(EM_SKIP, T)
    b2 = min(m0, 2 * B95)
    gen = torch.Generator(device="cuda").manual_seed(11)
    K = torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    V = torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    f8 = k10.FP8Keys(KV, length + 64, D, "cuda").extend(K, 64 * m0)
    qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    lm8 = torch.empty((U, T, 32), device="cuda")
    lm = torch.empty((U, T, 32), device="cuda")
    cfg = k8.discovery_launch(disc_table(), T * batch)
    fw = {n: k10.FloorWorkspace(U, T, 32, pl[n][2], T, "cuda") for n in primal}
    sw = k8.SelectWorkspace(lm, b2)
    tw = {n: k17.ThresholdWorkspace(U, T, 32, T, "cuda") for n in cond}
    keep_em = k8.select_fused(k8.llada_gqa_exact_discovery(qs, K, scale, out=lm, **cfg), must, 0., b2, fixed=b2,
                              workspace=sw).clone()
    arms = list(maps)
    maps = {a: [m.cuda().contiguous() for m in v] for a, v in maps.items()}
    cand = {}
    dense = {s: k8.SplitDenseFused(U, KV, length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
    for s, op in dense.items():
        cand[f"dense_s{s}"] = (lambda op=op: op(qs, K, V))
    for a, mp in [*((a, maps[a][0]) for a in arms), ("em2b", keep_em)]:
        for s in (1, 2, 4, 8):
            c = k8.FoldedSparse(U, T, s, scale, "cuda", bos=a != "em2b")
            c.pack(mp)
            cand[f"{a}_s{s}"] = (lambda c=c: c(qs, K, V))
    samples, graphs, _ = time_graphs(cand, 5, 5, gate)
    del graphs
    mc = {k: median(v) for k, v in samples.items()}
    splits = {a: min((1, 2, 4, 8), key=lambda s: mc[f"{a}_s{s}"]) for a in arms + ["em2b"]}
    splits["dense"] = min((1, 2, 4, 8, 16, 32), key=lambda s: mc[f"dense_s{s}"])
    del cand, samples
    dense_op = dense[splits["dense"]]
    em = k8.FoldedSparse(U, T, splits["em2b"], scale, "cuda", bos=False)
    em.pack(keep_em)

    def select(a):
        if a in primal:
            _, quota, cap_p, floor = pl[a]
            return lambda x: k13.select_principled(x, must, cap_p, NH * quota, form=parm.rank, tiles=T,
                                                   mandatory_tiles=must, batch=batch, bos=parm.bos, q=qs, k=K,
                                                   scale=scale, workspace=fw[a], floor=floor)
        ca = cond[a]
        cap = cap_of(ca, m0)
        return lambda x: k17.select_threshold(x, must, cap, ca.lam, mode=ca.mode, tiles=T, mandatory_tiles=must,
                                              bos=ca.bos, q=qs, k=K, scale=scale, units_per_kv=NH // NKV,
                                              workspace=tw[a])
    ops = {"dense": lambda: dense_op(qs, K, V), "em2b_held": lambda: em(qs, K, V)}

    def em_refresh():
        x = k8.llada_gqa_exact_discovery(qs, K, scale, out=lm, **cfg)
        em.pack(k8.select_fused(x, must, 0., b2, fixed=b2, workspace=sw))
        return em(qs, K, V)
    ops["em2b_refresh"] = em_refresh
    ops["fp8_commit"] = _commit_op(f8, K, 64 * m0 - 64, 64 * m0 - 32)
    for a in arms:
        sel = select(a)
        for l in range(L):
            c = k8.FoldedSparse(U, T, splits[a], scale, "cuda")
            c.pack(maps[a][l])
            ops[f"{a}_held_l{l:02d}"] = (lambda c=c: c(qs, K, V))

            def refresh(c=c, m=maps[a][l], sel=sel):
                x = k13.llada_fp8_fast_lse_discovery(qs, K, f8.buf, f8.chan, scale, m0, length, out=lm8)
                sel(x)
                c.pack(m)
                return c(qs, K, V)
            ops[f"{a}_refresh_l{l:02d}"] = refresh
    samples, graphs, untimed = time_graphs(ops, args.rounds, args.repeats, gate)
    del graphs
    m = {k: median(v) for k, v in samples.items()}
    key = f"{batch}x{length}"
    per_layer = {"dense": [np.asarray(samples["dense"])] * L,
                 "em2b": [e16.amortize(samples, "em2b_held", "em2b_refresh", arm_rates["em2b"]["f"])] * L}
    for a in arms:
        r = arm_rates[a]
        per_layer[a] = [e16.amortize(samples, f"{a}_held_l{l:02d}", f"{a}_refresh_l{l:02d}", r["f"], "fp8_commit",
                                     r["calls_per_canvas"]) for l in range(L)]
        for l in range(L):
            rows.append(dict(model=model, config=key, batch=batch, length=length, arm=a, layer=l,
                             held_us=m[f"{a}_held_l{l:02d}"], refresh_us=m[f"{a}_refresh_l{l:02d}"],
                             amortized_us=float(np.median(per_layer[a][l]))))
    for a, (h, r) in (("dense", ("dense", "dense")), ("em2b", ("em2b_held", "em2b_refresh"))):
        rows.append(dict(model=model, config=key, batch=batch, length=length, arm=a, layer=-1, held_us=m[h],
                         refresh_us=m[r], amortized_us=float(np.median(per_layer[a][0]))))
    res = dict(status="complete", batch=batch, length=length, tiles=T, m0=m0,
               primal_plans={n: dict(budget=p[0], quota=p[1], cap=p[2], floor=p[3]) for n, p in pl.items()},
               em2b_tiles=b2, splits=splits, median_us={k: v for k, v in m.items() if "_l" not in k},
               map_stats={a: e16.map_stats(maps[a], m0, c) for a, c in caps(arms, cond, pl, m0).items()},
               em2b_kept_optional_per_unit=float(keep_em[:, :m0].sum()) / U,
               module=e16.summarize(per_layer, ["dense", "em2b", *primal]), untimed_counters=untimed,
               peak_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    print(model, "latency", key, {a: round(v["module_us"], 1) for a, v in res["module"].items()},
          {a: round(v.get("ratio_vs_dense", {}).get("ratio", 1.), 3) for a, v in res["module"].items()}, flush=True)
    return res


# ----------------------------------------------------------------------------- DiffusionGemma attention
def dg_latency(label, length, maps, m0, primal, cond, arm_rates, budget, gate, args, rows):
    import numpy as np
    import torch
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_17_kernels as k17
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_7_latency import Geometry, median, time_graphs
    from experiments.gate1_8_latency import OPERATOR, uniform_map
    import json
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    G = Geometry("diffusiongemma", length, m0, gqa)
    T, must = G.tiles, G.mandatory
    L = GEOM["dg"]["layers"]
    qb = math.ceil(G.n / 128)
    units = G.h * qb
    q, cache, table = G.q3[0], G.cache_native, G.table
    parm = p13.parse_arm113(PRIMAL)
    pl = plans(primal, T, m0, fixed=budget)
    b2 = min(m0, 2 * budget)
    f8 = k10.FP8Keys(G.hk, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    ext = torch.empty((units, T + 1, 128), device="cuda")
    cols = range(m0, T + 1)
    fw = {n: k10.FloorWorkspace(units, T + 1, 128, pl[n][2], T, "cuda") for n in primal}
    tw = {n: k17.ThresholdWorkspace(units, T + 1, 128, T, "cuda") for n in cond}
    bos_buf = torch.full((G.h, qb * 128), -float("inf"), device="cuda")
    work = g7.no_tail(g7.TailWorkspaceV2.allocate(G.q3[0], G.hk, 1))

    def bos_logits():
        k0 = cache.index_select(0, table[:1].long())[0, :, 0, :512].float()
        bos_buf[:, :G.n] = torch.einsum("hrd,hd->hr", q.float(), k0.repeat_interleave(G.h // G.hk, 0))
        return bos_buf.view(units, 128)

    def disc():
        k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=ext, qh=q.stride(0),
                                      qr=q.stride(1))
        k11.bos_phantom_inplace(ext, T, bos_logits())
        return ext

    def select(a):
        if a in primal:
            _, quota, cap_p, floor = pl[a]
            return lambda x: k13.select_principled(x, cols, cap_p, units * quota, form=parm.rank, tiles=T,
                                                   mandatory_tiles=must, workspace=fw[a], floor=floor)
        ca = cond[a]
        cap = cap_of(ca, m0)
        return lambda x: k17.select_threshold(x, cols, cap, ca.lam, mode=ca.mode, tiles=T, mandatory_tiles=must,
                                              workspace=tw[a])

    def consume(keep, packed, bos=True):
        kept = G.sparse(1, packed, bos)
        if not bos:
            return kept
        return g7.bos_merge_v2(G.q3[1], G.cache, keep, kept.value, kept.log_z, 1., work, tail=False)
    ops = {f"dense_s{s}": (lambda s=s: G.dense(0, s)) for s in (1, 2, 4, 8)}
    em_map = uniform_map(units, T, m0, b2, b2).cuda()
    em_packed = G.pack(em_map)
    sw = k8.SelectWorkspace(G.discover(), b2)
    ops["em2b_held"] = lambda: consume(em_map, em_packed, False)

    def em_refresh():
        x = G.discover()
        k8.select_fused(x, must, 0., b2, fixed=b2, workspace=sw)
        return consume(em_map, G.pack(em_map), False)
    ops["em2b_refresh"] = em_refresh
    ops["fp8_commit"] = _commit_op(f8, cache, 64 * m0 - 256, 64 * m0, table)
    arms = list(maps)
    dev_maps = {a: [m.cuda().contiguous() for m in v] for a, v in maps.items()}
    for a in arms:
        sel = select(a)
        for l in range(L):
            keep = dev_maps[a][l]
            packed = G.pack(keep)
            ops[f"{a}_held_l{l}"] = (lambda keep=keep, packed=packed: consume(keep, packed))

            def refresh(keep=keep, sel=sel):
                sel(disc())
                return consume(keep, G.pack(keep))
            ops[f"{a}_refresh_l{l}"] = refresh
    samples, graphs, untimed = time_graphs(ops, args.rounds, args.repeats, gate)
    del graphs
    m = {k: median(v) for k, v in samples.items()}
    sd = min((1, 2, 4, 8), key=lambda s: m[f"dense_s{s}"])
    per_layer = {"dense": [np.asarray(samples[f"dense_s{sd}"])] * L,
                 "em2b": [e16.amortize(samples, "em2b_held", "em2b_refresh", arm_rates["em2b"]["f"])] * L}
    for a in arms:
        r = arm_rates[a]
        per_layer[a] = [e16.amortize(samples, f"{a}_held_l{l}", f"{a}_refresh_l{l}", r["f"], "fp8_commit",
                                     r["calls_per_canvas"]) for l in range(L)]
        for l in range(L):
            rows.append(dict(model="dg", config=label, batch=1, length=length, arm=a, layer=l,
                             held_us=m[f"{a}_held_l{l}"], refresh_us=m[f"{a}_refresh_l{l}"],
                             amortized_us=float(np.median(per_layer[a][l]))))
    rows.append(dict(model="dg", config=label, batch=1, length=length, arm="dense", layer=-1,
                     held_us=m[f"dense_s{sd}"], refresh_us=m[f"dense_s{sd}"], amortized_us=m[f"dense_s{sd}"]))
    rows.append(dict(model="dg", config=label, batch=1, length=length, arm="em2b", layer=-1, held_us=m["em2b_held"],
                     refresh_us=m["em2b_refresh"], amortized_us=float(np.median(per_layer["em2b"][0]))))
    res = dict(status="complete", state=label, length=length, tiles=T, m0=m0, budget=budget,
               primal_plans={n: dict(budget=p[0], quota=p[1], cap=p[2], floor=p[3]) for n, p in pl.items()},
               em2b_tiles=b2, dense_split=sd, median_us={k: v for k, v in m.items() if "_l" not in k},
               map_stats={a: e16.map_stats(maps[a], m0, c) for a, c in caps(arms, cond, pl, m0).items()},
               module=e16.summarize(per_layer, ["dense", "em2b", *primal]), untimed_counters=untimed)
    print("dg", label, {a: round(v["module_us"], 1) for a, v in res["module"].items()},
          {a: round(v.get("ratio_vs_dense", {}).get("ratio", 1.), 3) for a, v in res["module"].items()}, flush=True)
    del G
    torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- E2E
def e2e_config(model, make_step, batch, length, maps, m0, primal, cond, arm_rates, gate, args, rows):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_17_kernels as k17
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import median, ratio_ci, time_graphs
    G = GEOM[model]
    NH, NKV, L = G["NH"], G["NKV"], G["layers"]
    T = math.ceil(length / 64)
    must = range(m0, T)
    U, KV, scale = batch * NH, batch * NKV, D ** -.5
    pl = plans(primal, T, m0)
    parm = p13.parse_arm113(PRIMAL)
    B95 = budget_of(EM_SKIP, T)
    b2 = min(m0, 2 * B95)
    gen = torch.Generator(device="cuda").manual_seed(11)
    K = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    V = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    f8 = [k10.FP8Keys(KV, length + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(L)]
    lm8 = torch.empty((U, T, 32), device="cuda")
    lm = torch.empty((U, T, 32), device="cuda")
    cfg = k8.discovery_launch(disc_table(), T * batch)
    qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    fws = {n: [k10.FloorWorkspace(U, T, 32, pl[n][2], T, "cuda") for _ in range(L)] for n in primal}
    sws = [k8.SelectWorkspace(lm, b2) for _ in range(L)]
    tws = {n: [k17.ThresholdWorkspace(U, T, 32, T, "cuda") for _ in range(L)] for n in cond}
    keep_em = k8.select_fused(k8.llada_gqa_exact_discovery(qs, K[0], scale, out=lm, **cfg), must, 0., b2, fixed=b2,
                              workspace=sws[0]).clone()
    arms = list(maps)
    maps = {a: [mp.cuda().contiguous() for mp in v] for a, v in maps.items()}
    cand, dense = {}, {s: k8.SplitDenseFused(U, KV, length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
    for s, op in dense.items():
        cand[f"dense_s{s}"] = (lambda op=op: op(qs, K[0], V[0]))
    for a, mp in [*((a, maps[a][0]) for a in arms), ("em2b", keep_em)]:
        for s in (1, 2, 4, 8):
            c = k8.FoldedSparse(U, T, s, scale, "cuda", bos=a != "em2b")
            c.pack(mp)
            cand[f"{a}_s{s}"] = (lambda c=c: c(qs, K[0], V[0]))
    samples, graphs, _ = time_graphs(cand, 5, 5, gate)
    del graphs
    mc = {k: median(v) for k, v in samples.items()}
    splits = {a: min((1, 2, 4, 8), key=lambda s: mc[f"{a}_s{s}"]) for a in arms + ["em2b"]}
    splits["dense"] = min((1, 2, 4, 8, 16, 32), key=lambda s: mc[f"dense_s{s}"])
    del cand, samples
    dense_op = dense[splits["dense"]]
    cons = {a: [k8.FoldedSparse(U, T, splits[a], scale, "cuda", bos=a != "em2b") for _ in range(L)]
            for a in arms + ["em2b"]}
    for a in arms:
        for l, c in enumerate(cons[a]):
            c.pack(maps[a][l])
    for c in cons["em2b"]:
        c.pack(keep_em)

    def selector(a):
        if a in primal:
            _, quota, cap_p, floor = pl[a]
            return lambda x, q, k, l: k13.select_principled(x, must, cap_p, NH * quota, form=parm.rank, tiles=T,
                                                            mandatory_tiles=must, batch=batch, bos=parm.bos, q=q,
                                                            k=k, scale=scale, workspace=fws[a][l], floor=floor)
        ca = cond[a]
        cap = cap_of(ca, m0)
        return lambda x, q, k, l: k17.select_threshold(x, must, cap, ca.lam, mode=ca.mode, tiles=T,
                                                       mandatory_tiles=must, bos=ca.bos, q=q, k=k, scale=scale,
                                                       units_per_kv=NH // NKV, workspace=tws[a][l])
    fns = {"dense": lambda l, q, k, v: dense_op(q, k, v)}

    def held(a):
        return lambda l, q, k, v: cons[a][l](q, k, v)

    def refresh(a):
        if a == "em2b":
            def run_em(l, q, k, v):
                x = k8.llada_gqa_exact_discovery(q, k, scale, out=lm, **cfg)
                cons[a][l].pack(k8.select_fused(x, must, 0., b2, fixed=b2, workspace=sws[l]))
                return cons[a][l](q, k, v)
            return run_em
        sel = selector(a)

        def run(l, q, k, v):
            x = k13.llada_fp8_fast_lse_discovery(q, k, f8[l].buf, f8[l].chan, scale, m0, length, out=lm8)
            sel(x, q, k, l)                                         # the rule's in-graph selection
            cons[a][l].pack(maps[a][l])                             # the layer's real recorded map
            return cons[a][l](q, k, v)
        return run
    for a in arms + ["em2b"]:
        fns[f"{a}_held"] = held(a)
        fns[f"{a}_refresh"] = refresh(a)
    ops = {}
    ids0 = torch.randint(1000, 150000, (batch, BLOCK), device="cuda", generator=gen)
    for name, fn in fns.items():
        st, sid = make_step(batch, length, K, V, fn)
        sid.copy_(ids0)
        ops[f"step_{name}"] = st
    for name in fns:
        if name.endswith("_refresh"):
            ops[f"step_{name}"]()
    for name, fn in fns.items():
        ops[f"attn_{name}"] = (lambda fn=fn: [fn(l, qs, K[l], V[l]) for l in range(L)][-1])
    commits = [_commit_op(f8[l], K[l], 64 * m0 - 64, 64 * m0 - 32) for l in range(L)]
    ops["fp8_commit"] = lambda: [cm() for cm in commits][-1]
    samples, graphs, untimed = time_graphs(ops, args.rounds, args.repeats, gate)
    del graphs
    m = {k: median(v) for k, v in samples.items()}
    key = f"{batch}x{length}"
    for k, v in m.items():
        rows.append(dict(model=model, config=key, batch=batch, length=length, op=k, us=v))
    r = {k: np.asarray(v) for k, v in samples.items()}

    def amort(a, prefix):
        ra = arm_rates[a]
        x = (1 - ra["f"]) * r[f"{prefix}_{a}_held"] + ra["f"] * r[f"{prefix}_{a}_refresh"]
        return x + r["fp8_commit"] / ra["calls_per_canvas"] if a != "em2b" else x
    step, attn = {"dense": r["step_dense"]}, {"dense": r["attn_dense"]}
    for a in arms + ["em2b"]:
        step[a], attn[a] = amort(a, "step"), amort(a, "attn")
    res = dict(status="complete", batch=batch, length=length, tiles=T, m0=m0,
               primal_plans={n: dict(budget=p[0], quota=p[1], cap=p[2], floor=p[3]) for n, p in pl.items()},
               em2b_tiles=b2, splits=splits, median_us=m,
               map_stats={a: e16.map_stats(maps[a], m0, c) for a, c in caps(arms, cond, pl, m0).items()},
               step_ms={k: float(np.median(v)) / 1e3 for k, v in step.items()},
               attention_ms={k: float(np.median(v)) / 1e3 for k, v in attn.items()},
               dense_attention_share=m["attn_dense"] / m["step_dense"],
               speedup_vs_dense={k: float(np.median(step["dense"]) / np.median(v)) for k, v in step.items()},
               attention_speedup_vs_dense={k: float(np.median(attn["dense"]) / np.median(v)) for k, v in attn.items()},
               ratio_ci={}, untimed_counters=untimed, peak_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    for a in arms + ["em2b"]:
        d = dict(step_over_dense=ratio_ci(step[a], step["dense"]), attn_over_dense=ratio_ci(attn[a], attn["dense"]))
        if a != "em2b":
            d.update(step_over_em2b=ratio_ci(step[a], step["em2b"]), attn_over_em2b=ratio_ci(attn[a], attn["em2b"]))
        for p in primal:
            if p != a:
                d[f"step_over_{p}"] = ratio_ci(step[a], step[p])
                d[f"attn_over_{p}"] = ratio_ci(attn[a], attn[p])
        res["ratio_ci"][a] = d
    print(model, "e2e", key, "splits", splits, "step ms", {k: round(v, 3) for k, v in res["step_ms"].items()},
          "speedup", {k: round(v, 3) for k, v in res["speedup_vs_dense"].items()}, flush=True)
    return res


def parity(model, make_step, length, m0, name, arm, out):
    """Graphed vs eager Cond-Winner refresh step (fast_lse -> k17.select_threshold -> pack -> FoldedSparse in every
    layer of the real-weight step). Pass = logits bitwise equal (max |diff| = 0.0) and every layer's map equal."""
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_17_kernels as k17
    G = GEOM[model]
    NH, NKV, L = G["NH"], G["NKV"], G["layers"]
    T = math.ceil(length / 64)
    must = range(m0, T)
    scale = D ** -.5
    gen = torch.Generator(device="cuda").manual_seed(23)
    K = [torch.randn((NKV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    V = [torch.randn((NKV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    f8 = [k10.FP8Keys(NKV, length + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(L)]
    lm8 = torch.empty((NH, T, 32), device="cuda")
    tws = [k17.ThresholdWorkspace(NH, T, 32, T, "cuda") for _ in range(L)]
    cons = [k8.FoldedSparse(NH, T, 1, scale, "cuda") for _ in range(L)]
    cap = cap_of(arm, m0)

    def fn(l, q, k, v):
        x = k13.llada_fp8_fast_lse_discovery(q, k, f8[l].buf, f8[l].chan, scale, m0, length, out=lm8)
        keep = k17.select_threshold(x, must, cap, arm.lam, mode=arm.mode, tiles=T, mandatory_tiles=must, bos=arm.bos,
                                    q=q, k=k, scale=scale, units_per_kv=NH // NKV, workspace=tws[l])
        cons[l].pack(keep)
        return cons[l](q, k, v)
    st, sid = make_step(1, length, K, V, fn)
    sid.copy_(torch.randint(1000, 150000, (1, BLOCK), device="cuda", generator=gen))
    eager = st().float().clone()
    keeps_e = [w.keep.clone() for w in tws]
    st()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = st()
    graph.replay()
    torch.cuda.synchronize()
    keeps_g = [w.keep.clone() for w in tws]
    a = out_g.float()
    doc = dict(model=model, length=length, arm=name, mode=arm.mode, lam=arm.lam, cap_law=arm.caplaw, layers=L,
               logits_bitwise_equal=bool(torch.equal(a, eager)), max_abs=float((a - eager).abs().max()),
               argmax_agreement=float((a.argmax(-1) == eager.argmax(-1)).float().mean()),
               selection_maps_equal_all_layers=all(torch.equal(x, y) for x, y in zip(keeps_e, keeps_g)),
               kept_optional_per_unit_layer0=float(keeps_g[0][:, :m0].sum()) / NH,
               note="graph capture of the full fast_lse -> gate1_17 select_threshold -> FoldLists.pack -> "
                    "FoldedSparse chain in every layer of the real-weight step (synthetic N(0,1) prefix K/V); "
                    "parity capture happens before the timed Gate block")
    doc["pass"] = bool(doc["logits_bitwise_equal"] and doc["max_abs"] == 0.0 and doc["selection_maps_equal_all_layers"])
    g17.write_public(out / f"e2e_parity_{model}.json", doc, exist_ok=True)
    print("parity", model, doc, flush=True)
    del K, V, f8, graph, st
    torch.cuda.empty_cache()
    return doc


# ----------------------------------------------------------------------------- drivers
def _setup(args):
    g = g17.install()
    g17.assert_frozen()
    g17.checkpoint(args.stop_hours)
    os.umask(0o077)
    g.lease_env()
    g.repoint_g111()
    g.preimport()
    import torch
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    from experiments import gate1_13_kernels as k13
    k13.require_adoption()
    out = args.output.resolve()
    if not out.is_relative_to(g17.STUDY):
        raise SystemExit(f"Gate 1.17 Stage 3 output must be under {g17.STUDY}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _record(args, model, primal, cond, leaves, rates, events):
    return dict(gate="1.17", subcommand=args.cmd, model=model, layers=GEOM[model]["layers"],
                primal_points={n: t for n, t in primal.items()}, cond_arms={n: a.describe() for n, a in cond.items()},
                leaves={n: e16._rel(p) for n, p in leaves.items()}, rates=rates,
                recorded_requests={a: len(e) for a, e in events.items()},
                timing=f"CUDA-graph replays, randomized interleaved rounds, {args.rounds} rounds x {args.repeats} "
                       "replays; Gate asserts 0 timed captures / compiles")


def cmd_module(args):
    out = _setup(args)
    import torch
    from scripts.llada_value_compile_gate import Gate
    model = args.model
    G = GEOM[model]
    primal, cond, leaves, arm_rates = arms_and_rates(args, model)
    events = {n: e16.first_events(leaves[n], G["layers"]) for n in leaves}
    record = _record(args, model, primal, cond, leaves, arm_rates, events)
    record.update(configs={}, kv_contents="synthetic N(0,1) prefix K/V" + (
        "; the current block's K/V from the real step" if args.cmd == "e2e" else " (one shared buffer)"))
    started = time.time()
    make_step = None
    if args.cmd == "e2e":
        _, make_step = e16.load_engine(model)                   # SDAR: load_model -> pin_rmsnorm -> Step
        if model == "sdar":
            import sys as _sys
            kern = _sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
            assert getattr(kern, "gate116_pinned", False), "SDAR RMSNorm num_warps pin not installed"
        pa = args.parity_arm or next(iter(cond))
        ev = max(events[pa].values(), key=lambda e: e["length"])
        record["parity"] = parity(model, make_step, ev["length"], ev["m0"], pa, cond[pa], out)
        if model == "sdar":                                     # the autotune cache fills on the first forward
            from experiments import gate1_16_sdar_runner as s16
            record["rmsnorm_pin"] = dict(active=True, configs_after_parity=s16.pin_receipt())
    rows = []
    with Gate() as gate:
        for spec in args.configs:
            g17.checkpoint(args.stop_hours)
            b, L = spec.split("x")
            batch = int(b)
            t0 = time.time()
            try:
                maps, m0, length, source = maps_for(model, L, batch, events, primal, cond, G["NH"])
                if args.cmd == "e2e":
                    res = e2e_config(model, make_step, batch, length, maps, m0, primal, cond, arm_rates, gate, args,
                                     rows)
                else:
                    res = module_latency(model, batch, length, maps, m0, primal, cond, arm_rates, gate, args, rows)
                res.update(map_source=source, seconds=time.time() - t0)
                record["configs"][f"{batch}x{length}"] = res
            except torch.OutOfMemoryError:
                record["configs"][spec] = dict(status="does not fit in 80 GB")
                print(spec, "does not fit", flush=True)
            res = maps = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        record["gate_final"] = gate.snapshot()
    if args.cmd == "e2e" and model == "sdar":
        from experiments import gate1_16_sdar_runner as s16
        record["rmsnorm_pin"]["configs_final"] = s16.pin_receipt()
    tag = f"{args.cmd}_{model}"
    files = {f"{tag}.csv": e16._write_csv(out / f"{tag}.csv", rows)}
    record.update(seconds=time.time() - started, torch=torch.__version__, device=torch.cuda.get_device_name(),
                  status="complete", frozen_kernels=g17.assert_frozen(), source_sha256=g17.source_hashes(SOURCES),
                  files=files)
    g17.write_public(out / f"{tag}.json", record, exist_ok=True)
    sys.stdout.flush()
    os._exit(0)


def cmd_dg(args):
    out = _setup(args)
    g = g17.install()
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    binding = bind_runtime(g.PRIVATE_CACHE / "fa4_local_fix")
    assert binding["FA4_LOCAL_FIX"] == "1" and binding["FIX_51994"] == "1"
    import torch
    from scripts.llada_value_compile_gate import Gate
    primal, cond, leaves, arm_rates = arms_and_rates(args, "dg")
    events = {n: e16.first_events(leaves[n], 5) for n in leaves}
    record = _record(args, "dg", primal, cond, leaves, arm_rates, events)
    record.update(states={}, fa4_binding=binding, budget=args.budget, stress_budget=args.stress_budget)
    rows = []
    started = time.time()
    with torch.inference_mode(), Gate() as gate:
        for spec in args.states:
            g17.checkpoint(args.stop_hours)
            t0 = time.time()
            if spec == "real":
                maps, meta = e16.ragged_batch(events, 1, 5, order=ref_primal(primal), mandatory=4)
                m0, length, budget = meta["m0"], meta["length"], args.budget
                source = dict(kind="real ragged maps (GLOBAL layers 5, 11, 17, 23, 29)", **meta)
                label = f"dg_{length}_real"
            else:
                length, budget = int(spec), args.stress_budget
                sels = selectors_planted({n: float(budget) for n in primal}, cond)
                maps, m0, _ = e16.planted(length, 5, 32, 1, {n: s for n, s in sels.items()}, model="diffusiongemma")
                source = dict(kind="Gate 1.7 planted-stress geometry, each rule's own maps", primal_budget=budget)
                label = f"dg_{length}_stress"
            res = dg_latency(label, length, maps, m0, primal, cond, arm_rates, budget, gate, args, rows)
            res.update(map_source=source, seconds=time.time() - t0)
            record["states"][label] = res
            maps = res = None
            gc.collect()
            torch.cuda.empty_cache()
        record["gate_final"] = gate.snapshot()
    files = {"latency_dg.csv": e16._write_csv(out / "latency_dg.csv", rows)}
    record.update(seconds=time.time() - started, torch=torch.__version__, device=torch.cuda.get_device_name(),
                  status="complete", frozen_kernels=g17.assert_frozen(), source_sha256=g17.source_hashes(SOURCES),
                  files=files)
    g17.write_public(out / "latency_dg.json", record, exist_ok=True)
    sys.stdout.flush()
    os._exit(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("latency", "e2e", "dg"):
        s = sub.add_parser(name)
        if name != "dg":
            s.add_argument("model", choices=("llada", "sdar"))
        s.add_argument("output", type=Path)
        s.add_argument("--arms", nargs="+", required=True,
                       help="NAME=DIR: primal@<skip target | DG tiles>=DIR or cond:<rel|damp>:<lam>:<cap>=DIR")
        s.add_argument("--em-rates", type=Path, default=None, help="arm dir whose histograms give EM@2B's f, N/C")
        s.add_argument("--rounds", type=int, default=20)
        s.add_argument("--repeats", type=int, default=10)
        s.add_argument("--stop-hours", type=float, default=g17.WORKER_CUTOFF_HOURS)
        if name == "dg":
            s.add_argument("--states", nargs="+", default=["real", "131072"])
            s.add_argument("--budget", type=int, default=64, help="Primal / EM budget on the real state (tiles:64)")
            s.add_argument("--stress-budget", type=int, default=102, help="Primal / EM budget on planted states")
        else:
            s.add_argument("--configs", nargs="+", required=True, help="BxL, L = 'real' or a length")
            s.add_argument("--parity-arm", default=None, help="cond arm for the e2e graph parity (default: first)")
    args = ap.parse_args(argv)
    (cmd_dg if args.cmd == "dg" else cmd_module)(args)


if __name__ == "__main__":
    main()
