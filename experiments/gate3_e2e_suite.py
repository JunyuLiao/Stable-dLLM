"""Gate 3 Stage 3: submission-grade locked-clock E2E suite for SDAR-8B-Chat-b32 (36 layers) and LLaDA2.2-mini
(20 layers) with the Gate 3 kernels (``gate3_kernels``: extended fast_lse launch table + bitwise-exact fast selector
commit), reusing the Gate 1.16 / 1.18 real-weight decode step (``gate1_16_e2e.load_engine``), pinned LLaDA MoE routing
(``gate1_18_e2e.install_routing``), the hygiene audit (``gate1_18_e2e.hygiene_config``) and the SDAR RMSNorm
``num_warps`` determinism pin (``gate1_16_sdar_runner.pin_rmsnorm``, receipt on every SDAR process).

One process per model (``suite <model> <output>``):

1. parity: eager vs CUDA-graphed Primal@95 refresh step (``gate3_kernels.fast_lse`` -> ``select_principled_fast`` ->
   ``FoldedSparse.pack`` -> consumer in every layer) and held step; pass = logits bitwise equal, maps equal;
2. hygiene: non-attention residual drift (step - attention module) across arms (LLaDA native + pinned routing);
3. serving table: per geometry, every arm's attention module and full CUDA-graphed step (held / refresh), the
   amortized step ``(1 - f) held + f refresh + FP8 commit / (N/C)`` with the arm's recorded ``f`` and ``N/C`` and
   per-request ``W_req = N_req * amortized step``; 21 rounds x 10 replays, locked SM clock, fresh seeded random order
   per round, ``Gate`` asserts 0 timed captures / compiles;
4. ragged mixed-length batches (attention module): Primal@95 (+ dense fallback for ``L_b < L*``) and EM@2B on the
   common-capacity layout (each slot's map covers only its own true prefix) vs a genuinely ragged dense baseline (each
   slot attends exactly its own ``L_b``: per-length-group ``SplitDenseFused`` and a single FA4 varlen call; the faster
   is the baseline) and the padded dense reference.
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
from experiments import gate3_common as g3  # noqa: E402

# The exposed RULER-32K recorded Primal leaves of the Gate 1.17 E2E frontier (the source of its SDAR 1x32K 1.024x EM@2B
# gap); the Gate 1.17 screen re-recorded every layer (36-layer SDAR first events; Gate 1.16 recorded 20 entries).
G17S = REPO / "results/gate1_17_cond_topp_20261210/stage2_screen/attempt001"
G17M = REPO / "results/gate1_17_cond_topp_20261210/stage2_matrix/attempt001"
LEAVES = {
    "sdar": {"primal@95": G17S / "sdar_ruler32k/geo_2_disc-fast", "primal@90": G17M / "sdar_ruler32k_p90/geo_2_disc-fast"},
    "llada": {"primal@95": G17S / "llada_ruler32k/geo_2_disc-fast", "primal@90": G17M / "llada_ruler32k_p90/geo_2_disc-fast",
              "primal@97": G17M / "llada_ruler32k_p97/geo_2_disc-fast"},
}
CONFIGS = {
    "sdar": [(1, 32768, "real"), (4, 32768, "real"), (8, 32768, "real"), (1, 65536, "synthetic"),
             (4, 65536, "synthetic")],
    "llada": [(1, 32768, "real"), (4, 32768, "real"), (8, 32768, "real"), (4, 65536, "synthetic"),
              (8, 65536, "synthetic"), (1, 131072, "synthetic"), (4, 131072, "synthetic")],
}
RAGGED = {
    "sdar": {4: [8192, 16384, 32768, 32768], 8: [4096, 8192, 16384, 16384, 32768, 32768, 32768, 32768]},
    "llada": {4: [16384, 32768, 65536, 131072], 8: [8192, 16384, 32768, 32768, 65536, 65536, 65536, 65536]},
}
DENSE_SPLITS = (1, 2, 4, 8, 16, 32)
FOLD_SPLITS = (1, 2, 4, 8)


def req_stats(leaf, model):
    """f, N/C (``gate1_16_e2e.rates``) and the mean denoising calls per request N_req of a recorded arm."""
    from experiments import gate1_16_e2e as e16
    r = e16.rates(leaf, model)
    N = n = 0
    if (leaf / "audit.jsonl").exists():
        for line in (leaf / "audit.jsonl").read_text().splitlines():
            N += json.loads(line)["counts"]["denoising_forwards"]
            n += 1
    else:
        for line in (leaf / "records.jsonl").read_text().splitlines():
            N += json.loads(line)["N"]
            n += 1
    return dict(r, N_req=N / max(n, 1))


def skip_of(arm):
    return float(arm.split("@")[1]) / 100


# ----------------------------------------------------------------------------- shared op construction
class Layerset:
    """Per-layer synthetic prefix K / V (+ FP8 keys) of one geometry and the arm closures (attention fn
    ``(l, q, k, v)``) over them."""

    def __init__(self, model, batch, length, seed=11):
        import torch
        from experiments import gate1_16_e2e as e16
        from experiments import gate1_10_kernels as k10
        G = e16.GEOM[model]
        self.model, self.batch, self.length = model, batch, length
        self.NH, self.NKV, self.L, self.D, self.BLOCK = G["NH"], G["NKV"], G["layers"], e16.D, e16.BLOCK
        self.T = math.ceil(length / 64)
        self.U, self.KV, self.scale = batch * self.NH, batch * self.NKV, self.D ** -.5
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.gen = gen
        self.K = [torch.randn((self.KV, length, self.D), device="cuda", dtype=torch.bfloat16, generator=gen)
                  for _ in range(self.L)]
        self.V = [torch.randn((self.KV, length, self.D), device="cuda", dtype=torch.bfloat16, generator=gen)
                  for _ in range(self.L)]
        self.qs = torch.randn((self.U, self.BLOCK, self.D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
        self.k10 = k10
        self.f8 = None

    def fp8(self, m0):
        self.f8 = [self.k10.FP8Keys(self.KV, self.length + 64, self.D, "cuda").extend(self.K[l], 64 * m0)
                   for l in range(self.L)]
        return self.f8


def primal_refresh_fn(ls, arm, m0, cons, kernels="gate3", keeps=None, hold=None):
    """Refresh closure of Primal@<target>: fast_lse discovery -> principled selection -> pack -> consumer.

    ``hold`` (serving table): after the in-graph selection the layer's recorded / synthetic held map is packed (as in
    Gate 1.16), so a refresh replay never changes the map the held graphs of the same consumer read."""
    import torch
    from experiments import gate1_13_kernels as k13
    from experiments import gate3_kernels as k3
    from experiments.gate3_stage1 import primal_args
    T, must = ls.T, range(m0, ls.T)
    pa = primal_args(T, m0, ls.NH, ls.batch, skip_of(arm))
    lm8 = torch.empty((ls.U, T, 32), device="cuda")
    fws = [ls.k10.FloorWorkspace(ls.U, T, 32, pa["cap"], T, "cuda") for _ in range(ls.L)]
    kw = dict(form=pa["form"], tiles=T, mandatory_tiles=must, batch=ls.batch, bos=pa["bos"], scale=ls.scale,
              units_per_kv=ls.NH // ls.NKV, floor=pa["floor"])

    def fn(l, q, k, v):
        if kernels == "gate3":
            x = k3.fast_lse(q, k, ls.f8[l].buf, ls.f8[l].chan, ls.scale, m0, ls.length, out=lm8)
            keep = k3.select_principled_fast(x, must, pa["cap"], pa["total"], workspace=fws[l], q=q, k=k, **kw)
        else:
            x = k13.llada_fp8_fast_lse_discovery(q, k, ls.f8[l].buf, ls.f8[l].chan, ls.scale, m0, ls.length, out=lm8)
            keep = k13.select_principled(x, must, pa["cap"], pa["total"], workspace=fws[l], q=q, k=k, **kw)
        if keeps is not None:
            keeps[l] = keep
        cons[l].pack(keep if hold is None else hold[l])
        return cons[l](q, k, v)
    return fn, pa


# ----------------------------------------------------------------------------- 1. parity
def parity(model, make_step, length, out):
    import torch
    from experiments import gate1_8_kernels as k8
    ls = Layerset(model, 1, length, seed=23)
    m0 = ls.T - 1
    ls.fp8(m0)
    cons = [k8.FoldedSparse(ls.U, ls.T, 2, ls.scale, "cuda", bos=True) for _ in range(ls.L)]
    keeps = [None] * ls.L
    refresh, pa = primal_refresh_fn(ls, "primal@95", m0, cons, keeps=keeps)
    held = lambda l, q, k, v: cons[l](q, k, v)                                   # noqa: E731
    doc = dict(model=model, length=length, layers=ls.L, arm="primal@95 (gate3 kernels)", cap=pa["cap"],
               total=pa["total"])
    ids = torch.randint(1000, 150000, (1, ls.BLOCK), device="cuda", generator=ls.gen)
    for name, fn in (("refresh", refresh), ("held", held)):
        st, sid = make_step(1, length, ls.K, ls.V, fn)
        sid.copy_(ids)
        eager = st().float().clone()
        keeps_e = [x.clone() for x in keeps]
        st()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = st()
        graph.replay()
        torch.cuda.synchronize()
        a = out_g.float()
        doc[name] = dict(logits_bitwise_equal=bool(torch.equal(a, eager)), max_abs=float((a - eager).abs().max()),
                         maps_equal_all_layers=all(torch.equal(x, y) for x, y in zip(keeps_e, keeps)))
        del graph, st
    doc["kept_optional_per_unit_layer0"] = float(keeps[0][:, :m0].sum()) / ls.U
    doc["pass"] = all(doc[n]["logits_bitwise_equal"] and doc[n]["max_abs"] == 0.0 and doc[n]["maps_equal_all_layers"]
                      for n in ("refresh", "held"))
    print("parity", model, doc, flush=True)
    del ls, cons
    torch.cuda.empty_cache()
    return doc


# ----------------------------------------------------------------------------- 3. serving table
def real_maps(model, batch, arms, layers):
    """Per arm, per layer held maps from the recorded exposed RULER-32K first refresh events (``ragged_batch``)."""
    from experiments import gate1_16_e2e as e16
    events = {a: e16.first_events(LEAVES[model][a], layers) for a in arms}
    maps, meta = e16.ragged_batch(events, batch, layers, order="primal@95")
    return maps, meta["m0"], dict(kind="real recorded RULER-32K Primal maps (exposed)", **meta)


def synthetic(ls, arms):
    """Synthetic Primal-budget maps (mandatory + B random optional tiles per unit, ``gate1_18_e2e.synthetic_maps``)."""
    import torch
    from experiments import gate1_18_e2e as g18e
    from experiments.gate1_bvsa_selectors import prefix_budget
    T = ls.T
    m0 = T - 1
    cgen = torch.Generator().manual_seed(29)
    maps = {a: g18e.synthetic_maps(ls.U, T, m0, ls.L, prefix_budget(T, 1, skip_of(a)), cgen) for a in arms}
    return maps, m0, dict(kind="synthetic Primal-budget maps (mandatory + B random optional tiles per unit)",
                          length=ls.length, tiles=T, m0=m0)


def serve_config(model, eng, make_step, batch, length, source, rates, gate, args, rows, kernels_both=False):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import ratio_ci
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate3_stage1 import med, time_ops
    from experiments import gate1_16_e2e as e16
    arms = sorted(LEAVES[model])
    nominal = length                                              # the table's label (e.g. 4x32768)
    if source == "real":
        maps, m0, meta = real_maps(model, batch, arms, e16.GEOM[model]["layers"])
        length = meta["length"]                                   # the recorded requests' common capacity
        ls = Layerset(model, batch, length)
        assert ls.T == meta["tiles"]
    else:
        ls = Layerset(model, batch, length)
        maps, m0, meta = synthetic(ls, arms)
    T = ls.T
    ls.fp8(m0)
    must = range(m0, T)
    U, L = ls.U, ls.L
    qs, K, V = ls.qs, ls.K, ls.V
    dmaps = {a: [mp.cuda().contiguous() for mp in maps[a]] for a in arms}
    b2 = min(m0, 2 * prefix_budget(T, 1, 0.95))
    lm = torch.empty((U, T, 32), device="cuda")
    cfg = k8.discovery_launch(disc_table(), T * batch)
    sws = [k8.SelectWorkspace(lm, b2) for _ in range(L)]
    keep_em = k8.select_fused(k8.llada_gqa_exact_discovery(qs, K[0], ls.scale, out=lm, **cfg), must, 0., b2,
                              fixed=b2, workspace=sws[0]).clone()
    allkept = torch.ones((U, T), dtype=torch.bool, device="cuda")
    # configuration choice on layer 0 (every consumer its best split)
    cand = {}
    dense = {s: k8.SplitDenseFused(U, ls.KV, length, s, ls.scale, "cuda") for s in DENSE_SPLITS}
    for s_, op in dense.items():
        cand[f"dense|s{s_}"] = (lambda op=op: op(qs, K[0], V[0]))
    probe = {"em2b": (keep_em, False), "allkept": (allkept, False), **{a: (dmaps[a][0], True) for a in arms}}
    for a, (mp, bos) in probe.items():
        for s_ in FOLD_SPLITS:
            c = k8.FoldedSparse(U, T, s_, ls.scale, "cuda", bos=bos)
            c.pack(mp)
            cand[f"{a}|s{s_}"] = (lambda c=c: c(qs, K[0], V[0]))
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
            c = k8.FoldedSparse(U, T, split[a], ls.scale, "cuda", bos=bos)
            c.pack(layer_maps[l])
            out.append(c)
        return out
    cons = {"em2b": consumers("em2b", [keep_em] * L, False), "allkept": consumers("allkept", [allkept] * L, False)}
    for a in arms:
        cons[a] = consumers(a, dmaps[a], True)
    fns = {"dense": lambda l, q, k, v: dense_op(q, k, v),
           "allkept_fa4": lambda l, q, k, v: cons["allkept"][l](q, k, v),
           "em2b|held": lambda l, q, k, v: cons["em2b"][l](q, k, v)}

    def em_refresh(l, q, k, v):
        x = k8.llada_gqa_exact_discovery(q, k, ls.scale, out=lm, **cfg)
        cons["em2b"][l].pack(k8.select_fused(x, must, 0., b2, fixed=b2, workspace=sws[l]))
        return cons["em2b"][l](q, k, v)
    fns["em2b|refresh"] = em_refresh
    plans = {}
    for a in arms:
        fns[f"{a}|held"] = (lambda l, q, k, v, a=a: cons[a][l](q, k, v))
        fns[f"{a}|refresh"], plans[a] = primal_refresh_fn(ls, a, m0, cons[a], hold=dmaps[a])
        if kernels_both and a == "primal@95":
            fns[f"{a}_g113|refresh"], _ = primal_refresh_fn(ls, a, m0, cons[a], kernels="gate1_13", hold=dmaps[a])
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
    samples, _, untimed = time_ops(ops, args.rounds, args.repeats, gate, seed=batch * 1000003 + length)
    S = {k: np.asarray(v) for k, v in samples.items()}
    m = {k: med(v) for k, v in samples.items()}
    key = f"{batch}x{nominal}"
    r95 = rates["primal@95"]
    am = {"dense": S["step|dense"], "allkept_fa4": S["step|allkept_fa4"]}
    am_attn = {"dense": S["attn|dense"], "allkept_fa4": S["attn|allkept_fa4"]}
    f_em = r95["f"]
    am["em2b"] = (1 - f_em) * S["step|em2b|held"] + f_em * S["step|em2b|refresh"]
    am_attn["em2b"] = (1 - f_em) * S["attn|em2b|held"] + f_em * S["attn|em2b|refresh"]
    variants = [(a, a) for a in arms] + ([("primal@95_g113", "primal@95")] if kernels_both else [])
    for name, a in variants:
        r = rates[a]
        ref = f"{name}|refresh" if f"step|{name}|refresh" in S else f"{a}|refresh"
        am[name] = (1 - r["f"]) * S[f"step|{a}|held"] + r["f"] * S[f"step|{ref}"] + S["commit|fp8"] / r[
            "calls_per_canvas"]
        am_attn[name] = (1 - r["f"]) * S[f"attn|{a}|held"] + r["f"] * S[f"attn|{ref}"] + S["commit|fp8"] / r[
            "calls_per_canvas"]
    n_req = r95["N_req"]
    for name, v in am.items():
        rd, re_ = ratio_ci(v, am["dense"]), ratio_ci(v, am["em2b"])
        ra = ratio_ci(am_attn[name], am_attn["dense"])
        rr = rates.get(name.split("_g113")[0], r95)
        held_k = f"{name.split('_g113')[0]}|held" if name.startswith("primal") else (
            "em2b|held" if name == "em2b" else name)
        refr_k = (f"{name}|refresh" if f"step|{name}|refresh" in S else f"{name.split('_g113')[0]}|refresh") \
            if name.startswith("primal") else ("em2b|refresh" if name == "em2b" else name)
        rows.append(dict(model=model, config=key, batch=batch, length=length, map_source=meta["kind"].split()[0],
                         arm=name, attn_held_us=m[f"attn|{held_k}"], attn_refresh_us=m[f"attn|{refr_k}"],
                         attn_amortized_us=float(np.median(am_attn[name])), attn_ratio_vs_dense=ra["ratio"],
                         step_held_ms=m[f"step|{held_k}"] / 1e3, step_refresh_ms=m[f"step|{refr_k}"] / 1e3,
                         step_amortized_ms=float(np.median(v)) / 1e3, step_ratio_vs_dense=rd["ratio"],
                         step_ci_lo=rd["ci_lo"], step_ci_hi=rd["ci_hi"], speedup_vs_dense=1 / rd["ratio"],
                         ratio_vs_em2b=re_["ratio"], em2b_ci_lo=re_["ci_lo"], em2b_ci_hi=re_["ci_hi"],
                         f=round(rr["f"] if name not in ("dense", "allkept_fa4") else 0., 4),
                         calls_per_canvas=round(rr["calls_per_canvas"], 3),
                         N_req=round(n_req, 1), W_req_s=float(np.median(v)) * n_req / 1e6,
                         split=split.get(name.split("_g113")[0].replace("allkept_fa4", "allkept"), None)))
    res = dict(status="complete", batch=batch, nominal_length=nominal, length=length, tiles=T, m0=m0, meta=meta, em2b_tiles=b2,
               splits=split, plans={a: {k: v for k, v in p.items() if k != "form"} for a, p in plans.items()},
               median_us=m, untimed_counters=untimed, pinned_routing=pin,
               map_stats={a: _map_stats(maps[a], m0) for a in arms},
               attention_share_dense=float(m["attn|dense"] / m["step|dense"]),
               peak_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    print(model, "serve", key, {r_["arm"]: (round(r_["step_amortized_ms"], 3), round(r_["speedup_vs_dense"], 3),
                                            round(r_["ratio_vs_em2b"], 3))
                                for r_ in rows if r_["config"] == key}, flush=True)
    del cons, ops, fns, ls, dmaps, maps, samples
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return res


def _map_stats(maps, m0):
    import torch
    c = torch.cat([m[:, :m0].sum(1).double().cpu() for m in maps])
    return dict(kept_optional_per_unit_mean=float(c.mean()), max=float(c.max()), optional_skip=1 - float(c.mean()) / m0)


# ----------------------------------------------------------------------------- 4. ragged mixed-length batches
def ragged_config(model, batch, lengths, lstar, rates, gate, args, rows):
    import numpy as np
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate3_kernels as k3
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import ratio_ci
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate3_stage1 import med, primal_args, time_ops
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
    G = e16.GEOM[model]
    NH, NKV, L, D, BLOCK = G["NH"], G["NKV"], G["layers"], e16.D, e16.BLOCK
    scale = D ** -.5
    Lmax = max(lengths)
    T = math.ceil(Lmax / 64)
    m0 = T - 1
    U, KV = batch * NH, batch * NKV
    gen = torch.Generator(device="cuda").manual_seed(41)
    cgen = torch.Generator().manual_seed(43)
    K = torch.randn((KV, Lmax, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    V = torch.randn((KV, Lmax, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    f8 = k10.FP8Keys(KV, Lmax + 64, D, "cuda").extend(K, 64 * m0)
    # per-slot maps on the common capacity: slot b sees its own prefix [0, m0_b) + the mandatory current tile
    m0s = [math.ceil(Lb / 64) - 1 for Lb in lengths]

    def slot_map(k_of):
        keep = torch.zeros((U, T), dtype=torch.bool)
        keep[:, m0:] = True
        for b, mb in enumerate(m0s):
            k = min(mb, k_of(mb + 1))
            for u in range(b * NH, (b + 1) * NH):
                if k:
                    keep[u, torch.randperm(mb, generator=cgen)[:k]] = True
        return keep.cuda()
    primal_map = slot_map(lambda Tb: prefix_budget(Tb, 1, 0.95))
    em_map = slot_map(lambda Tb: 2 * prefix_budget(Tb, 1, 0.95))
    dense_slots = [b for b, Lb in enumerate(lengths) if lstar and Lb < lstar]
    fb_map = primal_map.clone()
    for b in dense_slots:                                   # dense-fallback slots: their whole true prefix
        fb_map[b * NH:(b + 1) * NH, :m0s[b]] = True
    # genuinely ragged dense: (a) per-length-group SplitDenseFused on contiguous true-length K/V
    groups = {}
    for b, Lb in enumerate(lengths):
        groups.setdefault(Lb, []).append(b)
    gK = {Lb: torch.randn((len(bs) * NKV, Lb, D), device="cuda", dtype=torch.bfloat16, generator=gen)
          for Lb, bs in groups.items()}
    gV = {Lb: torch.randn((len(bs) * NKV, Lb, D), device="cuda", dtype=torch.bfloat16, generator=gen)
          for Lb, bs in groups.items()}
    gq = {Lb: torch.randn((len(bs) * NH, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
          for Lb, bs in groups.items()}
    # (b) one FA4 varlen call over the packed true-length K/V
    pk = torch.randn((sum(lengths), NKV, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    pv = torch.randn((sum(lengths), NKV, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    pq = torch.randn((batch * BLOCK, NH, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    cuq = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * BLOCK
    cuk = torch.tensor([0] + list(np.cumsum(lengths)), device="cuda", dtype=torch.int32)
    cand = {}
    for s_ in DENSE_SPLITS:
        ops_g = {Lb: k8.SplitDenseFused(len(bs) * NH, len(bs) * NKV, Lb, s_, scale, "cuda") for Lb, bs in groups.items()}
        cand[f"ragged_split|s{s_}"] = (lambda ops_g=ops_g: [op(gq[Lb], gK[Lb], gV[Lb]) for Lb, op in ops_g.items()][-1])
        pad = k8.SplitDenseFused(U, KV, Lmax, s_, scale, "cuda")
        cand[f"padded_dense|s{s_}"] = (lambda pad=pad: pad(qs, K, V))
        varlen = (lambda s_=s_: _flash_attn_fwd(
            pq, pk, pv, cu_seqlens_q=cuq, cu_seqlens_k=cuk, max_seqlen_q=BLOCK, max_seqlen_k=Lmax,
            softmax_scale=scale, causal=False, pack_gqa=True, num_splits=s_)[0])
        try:
            varlen()
            torch.cuda.synchronize()
            cand[f"ragged_varlen|s{s_}"] = varlen
        except Exception as e:                                    # noqa: BLE001 (recorded; split / varlen unsupported)
            print("varlen split", s_, "unsupported:", type(e).__name__, str(e)[:120], flush=True)
    for a, (mp, bos) in {"primal@95": (primal_map, True), "em2b": (em_map, False),
                         "primal@95_fallback": (fb_map, True)}.items():
        for s_ in FOLD_SPLITS:
            c = k8.FoldedSparse(U, T, s_, scale, "cuda", bos=bos)
            c.pack(mp)
            cand[f"{a}|s{s_}"] = (lambda c=c: c(qs, K, V))
    samples, _, _ = time_ops(cand, 5, 5, gate, warmup=1)
    mc = {k: med(v) for k, v in samples.items()}
    best = {}
    for k, v in mc.items():
        a = k.rsplit("|", 1)[0]
        if a not in best or v < mc[best[a]]:
            best[a] = k
    ops = {a: cand[k] for a, k in best.items()}
    del samples
    pa = primal_args(T, m0, NH, batch, 0.95)
    lm8 = torch.empty((U, T, 32), device="cuda")
    lm = torch.empty((U, T, 32), device="cuda")
    fw = k10.FloorWorkspace(U, T, 32, pa["cap"], T, "cuda")
    must = range(m0, T)
    cons = {}
    for a, mp, bos in (("primal@95", primal_map, True), ("em2b", em_map, False)):
        c = k8.FoldedSparse(U, T, int(best[a].rsplit("|s", 1)[1]), scale, "cuda", bos=bos)
        c.pack(mp)
        cons[a] = c

    def p_refresh():
        x = k3.fast_lse(qs, K, f8.buf, f8.chan, scale, m0, Lmax, out=lm8)
        keep = k3.select_principled_fast(x, must, pa["cap"], pa["total"], form=pa["form"], tiles=T,
                                         mandatory_tiles=must, batch=batch, bos=True, q=qs, k=K, scale=scale,
                                         units_per_kv=NH // NKV, workspace=fw, floor=pa["floor"])
        cons["primal@95"].pack(keep)
        return cons["primal@95"](qs, K, V)
    b2 = 2 * prefix_budget(T, 1, 0.95)
    cfg = k8.discovery_launch(disc_table(), T * batch)
    sw = k8.SelectWorkspace(lm, min(m0, b2))

    def e_refresh():
        x = k8.llada_gqa_exact_discovery(qs, K, scale, out=lm, **cfg)
        cons["em2b"].pack(k8.select_fused(x, must, 0., min(m0, b2), fixed=min(m0, b2), workspace=sw))
        return cons["em2b"](qs, K, V)
    ops["primal@95|refresh_padded_discovery"] = p_refresh
    ops["em2b|refresh_padded_discovery"] = e_refresh
    from experiments.gate1_10_latency import _commit_op
    ops["fp8_commit"] = _commit_op(f8, K, 64 * m0 - 64, 64 * m0 - 32)
    samples, _, _ = time_ops(ops, args.rounds, args.repeats, gate, seed=sum(lengths) + batch)
    S = {k: np.asarray(v) for k, v in samples.items()}
    r = rates["primal@95"]
    f, nc = r["f"], r["calls_per_canvas"]
    rd = "ragged_varlen" if "ragged_varlen" in S and med(S["ragged_varlen"]) < med(S["ragged_split"]) \
        else "ragged_split"
    mod = {"ragged_dense": L * S[rd], "padded_dense": L * S["padded_dense"],
           "ragged_split_dense": L * S["ragged_split"],
           "primal@95_held": L * S["primal@95"], "em2b_held": L * S["em2b"],
           "primal@95_amortized": L * ((1 - f) * S["primal@95"] + f * S["primal@95|refresh_padded_discovery"]
                                       + S["fp8_commit"] / nc),
           "primal@95_fallback_amortized": L * ((1 - f) * S["primal@95_fallback"]
                                                + f * S["primal@95|refresh_padded_discovery"] + S["fp8_commit"] / nc),
           "em2b_amortized": L * ((1 - f) * S["em2b"] + f * S["em2b|refresh_padded_discovery"])}
    if "ragged_varlen" in S:
        mod["ragged_varlen_dense"] = L * S["ragged_varlen"]
    key = f"{model}_b{batch}_" + "-".join(str(x // 1024) + "K" for x in lengths)
    for a, v in mod.items():
        x, y = ratio_ci(v, mod["ragged_dense"]), ratio_ci(v, mod["em2b_amortized"])
        rows.append(dict(model=model, config=key, batch=batch, lengths="/".join(map(str, lengths)), arm=a,
                         module_us=float(np.median(v)), ratio_vs_ragged_dense=x["ratio"], ci_lo=x["ci_lo"],
                         ci_hi=x["ci_hi"], ratio_vs_em2b=y["ratio"], em2b_ci_lo=y["ci_lo"], em2b_ci_hi=y["ci_hi"],
                         ragged_dense_kernel=rd, dense_fallback_slots=len(dense_slots), lstar=lstar, f=round(f, 4)))
    res = dict(batch=batch, lengths=lengths, lstar=lstar, dense_fallback_slots=dense_slots, best=best,
               ragged_dense_kernel=rd, median_us={k: med(v) for k, v in samples.items()},
               primal_kept_optional_per_unit=float(primal_map[:, :m0].sum()) / U,
               em_kept_optional_per_unit=float(em_map[:, :m0].sum()) / U,
               note="maps: per-slot Primal-budget (B_b = prefix_budget(T_b, 1, 0.95)) / EM 2B_b random optional tiles "
                    "inside each slot's own prefix on the common capacity (held exact per slot); refresh runs the "
                    "discovery over the common capacity (padded discovery: a conservative upper bound for the sparse "
                    "arms)")
    print(model, "ragged", key, {a: round(float(np.median(v)), 1) for a, v in mod.items()}, flush=True)
    del K, V, f8, gK, gV, pk, pv, cand, ops, cons
    gc.collect()
    torch.cuda.empty_cache()
    return res


def lstar_table():
    """Observed-f L* (Primal@95 vs SplitDenseFused) from the Stage 1C crossover table: model -> batch -> L*."""
    doc = json.loads((g3.S1 / "crossover.json").read_text())
    out = {}
    for r in doc["lstar"]:
        if r["f_mode"] == "observed" and r["arm"] == "primal@95":
            v = r["lstar_interpolated"]
            if isinstance(v, str):                                # sparse already wins at the shortest benched L
                v = 0
            elif v is None:                                       # never crosses inside the grid
                v = r["first_winning_length"] or 10 ** 9
            out.setdefault(r["model"], {})[r["batch"]] = int(v)
    return out


# ----------------------------------------------------------------------------- driver
def cmd_suite(args):
    g3.setup_worker()
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_18_e2e as g18e
    from experiments.gate3_kernels import install_fast_lse_adoption, install_selector_adoption
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    from experiments import gate1_13_kernels as k13
    k13.require_adoption()
    model = args.model
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    install_fast_lse_adoption(g3.S1 / "lse" / "gate3_fast_lse_adoption.json")
    install_selector_adoption(g3.S1 / "selector_adoption.json")
    rates = {a: req_stats(leaf, model) for a, leaf in LEAVES[model].items()}
    rates = {a: {k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()} for a, r in rates.items()}
    eng, make_step = e16.load_engine(model)
    if model == "llada":
        g18e.install_routing(eng)
    else:
        kern = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
        assert getattr(kern, "gate116_pinned", False), "SDAR RMSNorm num_warps pin not installed"
    rec = dict(gate="3", stage="stage3_e2e_suite", model=model, **g3.git_identity(), started_utc=g3.utc(),
               lease_hours_start=round(g3.lease_hours(), 4), rates=rates, configs={}, ragged={},
               timing=f"CUDA-graph replays, fresh seeded random order per round, {args.rounds} rounds x "
                      f"{args.repeats} replays after 2 warm-up rounds; Gate asserts 0 timed captures / compiles")
    rows, rrows = [], []
    started = time.time()

    def dump(final=False):
        """Public snapshot after every step (a crash or the worker cutoff keeps every finished table)."""
        gc.collect()
        torch.cuda.empty_cache()
        if model == "sdar":
            from experiments import gate1_16_sdar_runner as s16
            rec["rmsnorm_pin"] = dict(active=True, configs=s16.pin_receipt())
        rec.update(seconds=time.time() - started, lease_hours_now=round(g3.lease_hours(), 4), torch=torch.__version__)
        g3.write_public(out / (f"suite_{model}.json" if final else f"suite_{model}.partial.json"), rec,
                        exist_ok=not final)
        for name, rr in ((f"{model}_e2e_serving.csv", rows), (f"{model}_ragged.csv", rrows)):
            if rr:
                with open(out / name, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r_ in rr for k in r_)))
                    w.writeheader()
                    w.writerows(rr)

    def guarded(key, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except torch.cuda.OutOfMemoryError as e:
            out_ = dict(status="oom", error=str(e)[:300])
        except TimeoutError:
            raise
        except Exception as e:                                        # noqa: BLE001 (recorded, run continues)
            import traceback
            out_ = dict(status="error", error=f"{type(e).__name__}: {str(e)[:300]}",
                        where=[f"{Path(fr.filename).name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:])
        print("FAILED", key, out_, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return out_

    status = "complete"
    try:
        with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
            rec["clock"] = clk
            if not args.skip_parity:
                rec["parity"] = guarded("parity", parity, model, make_step, 32768, out)
                dump()
            if not args.skip_hygiene:
                hy = argparse.Namespace(splits=2, dense_splits=4, rounds=args.rounds, repeats=args.repeats, warmup=2,
                                        l2_flush=False)
                rec["hygiene"] = {}
                for routing in (["native", "pinned"] if model == "llada" else ["native"]):
                    g3.checkpoint()
                    rec["hygiene"][routing] = guarded(f"hygiene_{routing}", g18e.hygiene_config, model, eng,
                                                      make_step, 8, 32768, routing, hy, gate)
                    dump()
            for batch, length, source in CONFIGS[model]:
                if args.only and f"{batch}x{length}" not in args.only:
                    continue
                g3.checkpoint()
                rec["configs"][f"{batch}x{length}"] = guarded(
                    f"{batch}x{length}", serve_config, model, eng, make_step, batch, length, source, rates, gate, args,
                    rows, kernels_both=(model == "sdar" and batch == 1 and length == 32768))
                dump()
            ls_tab = lstar_table().get(model, {})
            for batch, lengths in RAGGED[model].items():
                if args.skip_ragged:
                    break
                g3.checkpoint()
                rec["ragged"][f"b{batch}"] = guarded(f"ragged_b{batch}", ragged_config, model, batch, lengths,
                                                     ls_tab.get(batch, 0), rates, gate, args, rrows)
                dump()
            rec["gate_final"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    rec.update(status=status, finished_utc=g3.utc(), lease_hours_end=round(g3.lease_hours(), 4))
    dump(final=True)
    print("suite", model, status, flush=True)
    sys.stdout.flush()
    os._exit(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suite")
    s.add_argument("model", choices=("sdar", "llada"))
    s.add_argument("output")
    s.add_argument("--rounds", type=int, default=21)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--lock", type=int, default=g3.LOCK_MHZ)
    s.add_argument("--only", nargs="*", default=[])
    s.add_argument("--skip-parity", action="store_true")
    s.add_argument("--skip-hygiene", action="store_true")
    s.add_argument("--skip-ragged", action="store_true")
    args = ap.parse_args(argv)
    {"suite": cmd_suite}[args.cmd](args)


if __name__ == "__main__":
    main()
