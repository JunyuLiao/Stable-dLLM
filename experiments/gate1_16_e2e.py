"""Gate 1.16 Stage 3: real-mask attention-module latency (LLaDA2.2-mini, SDAR-8B-Chat-b32, DiffusionGemma) and full
CUDA-graphed batched E2E decode steps (20-layer LLaDA, 36-layer SDAR) for the Dual winner vs SplitDenseFused, EM@2B and
the frozen Primal ``geo:2:disc=fast``.

Subcommands
* ``latency <llada|sdar> <out> --primal DIR --dual NAME=DIR ... --configs BxL ...``: attention module only, one
  shared K/V buffer, every layer's OWN real map; per layer: held = FoldedSparse on the packed map, refresh = fast-lse FP8
  discovery + the rule's selector (into its workspace) + FoldLists pack of the layer's real map + FoldedSparse; dense =
  SplitDenseFused (best split); EM@2B = exact BF16 GQA discovery + ``select_fused`` fixed 2B + FoldedSparse without BOS
  fold (Gate 1.8 canonical). Per-layer amortized = (1 - f) held + f refresh + FP8 commit / (N/C) (fast-lse arms);
  module = sum over layers. Per-layer min / median / max reported.
* ``e2e <llada|sdar> <out> ...``: one CUDA graph per full decode step (real weights, LM head included; LLaDA =
  ``gate1_10_batched_e2e.Engine``, SDAR = ``gate1_14_sdar_e2e.Step`` with the Gate 1.16 RMSNorm pin), each layer
  consuming its own real map; refresh steps run fast_lse -> select_threshold / select_principled -> FoldLists.pack ->
  FoldedSparse in-graph. ``e2e_parity_<model>.json``: graphed vs eager dual refresh step.
* ``dg <out> --primal DIR --dual NAME=DIR ... --states real 131072``: DiffusionGemma GLOBAL-layer attention (5 layers,
  paged FA4 local fix, exact BOS-0 merge), per-layer own maps.

Real maps: the first refresh event of a request (layers 0..L-1, ``--record-masks``); batch element b uses the b-th
longest request common to every arm (cycled with a layer shift when the batch exceeds the recorded requests). Requests
of different lengths share one capacity T (the longest): each request keeps its own optional map in [0, m0_b), tiles
[m0_b, m0) are not kept and the mandatory tiles [m0, T) are kept (ragged real maps; dense and EM run the full common
length, a <= few % bias toward dense cost, disclosed with the length spread). Lengths with no exposed cohort (64K,
128K) use the Gate 1.7 planted-stress geometry with each rule's own maps (unit permutations per layer; as Gate 1.13).
Timing: CUDA-graph replays, randomized interleaved rounds (``gate1_7_latency.time_graphs``); ``Gate`` asserts zero
timed captures / compiles.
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
from experiments import gate1_16_common as g  # noqa: E402

GEOM = {"llada": dict(NH=16, NKV=4, layers=20), "sdar": dict(NH=32, NKV=8, layers=36), "dg": dict(layers=5)}
D, BLOCK = 128, 32
PRIMAL = "geo:2:disc=fast"
SOURCES = ("experiments/gate1_16_e2e.py", "experiments/gate1_16_kernels.py", "experiments/gate1_16_common.py",
           "experiments/gate1_16_policy.py", "experiments/gate1_16_sdar_runner.py", "experiments/gate1_13_kernels.py",
           "experiments/gate1_10_batched_e2e.py", "experiments/gate1_14_sdar_e2e.py", "experiments/gate1_8_kernels.py",
           "experiments/gate1_7_latency.py", "experiments/gate1_11_kernels.py", "experiments/gate1_10_kernels.py")


# ----------------------------------------------------------------------------- Stage 2 rates and masks (CPU)
def rates(leaf, model, arm=None):
    """Refresh fraction f (per layer call), calls per canvas N/C and request count of a Stage 2 arm directory."""
    leaf = Path(leaf).resolve()
    if model == "dg":
        from experiments.gate1_13_latency import fraction, hist_of
        f, calls, nc = fraction(hist_of(leaf.relative_to(REPO)), arm)
        return dict(f=f, calls_per_canvas=nc, calls=calls, leaf=_rel(leaf))
    refresh = layer_calls = N = C = n = 0
    if (leaf / "audit.jsonl").exists():                       # LLaDA (Gate 1.8 runner)
        for line in (leaf / "audit.jsonl").read_text().splitlines():
            c = json.loads(line)["counts"]
            refresh += c["refresh_layer_calls"]
            layer_calls += c["denoise_layer_calls"]
            N += c["denoising_forwards"]
            C += c["canvases"]
            n += 1
    else:                                                     # SDAR (item-major)
        for line in (leaf / "records.jsonl").read_text().splitlines():
            r = json.loads(line)
            a = r["accounting"]
            refresh += a["refresh_layer_calls"]
            layer_calls += a["denoise_layer_calls"]
            N += r["N"]
            C += r["C"]
            n += 1
    return dict(f=refresh / max(layer_calls, 1), calls_per_canvas=N / max(C, 1), requests=n, leaf=_rel(leaf))


def _rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else path.name


def first_events(leaf, layers):
    """{request key: dict(length, m0, maps)} for requests whose first ``layers`` recorded maps are one refresh event
    (distinct layers, one length)."""
    import torch
    out = {}
    for f in sorted((Path(leaf) / "private").glob("masks_*.pt")):
        masks = torch.load(f)
        first = masks[:layers]
        if len(first) == layers and len({m["layer"] for m in first}) == layers and \
                len({m["length"] for m in first}) == 1:
            out[f.stem[len("masks_"):]] = dict(length=first[0]["length"], m0=first[0]["m0"],
                                               maps=[m["keep"].bool() for m in first])
    if not out:
        raise FileNotFoundError(f"no complete {layers}-layer first refresh events under {leaf}")
    return out


def place(keep, m0b, m0, tiles):
    """A request's map on the common capacity: its optional prefix [0, m0b), nothing in [m0b, m0), mandatory kept."""
    import torch
    assert m0b <= m0 < tiles
    out = torch.zeros((keep.shape[0], tiles), dtype=torch.bool)
    out[:, :m0b] = keep[:, :m0b]
    out[:, m0:] = True
    return out


def ragged_batch(events, batch, layers, order="primal", mandatory=1):
    """Per arm, per layer [batch * units, T] maps from the requests common to every arm (longest first)."""
    import torch
    common = sorted(set.intersection(*(set(e) for e in events.values())))
    if not common:
        raise ValueError("no request is recorded for every arm")
    common.sort(key=lambda i: (-events[order][i]["length"], i))
    picks = [(common[b % len(common)], b // len(common)) for b in range(batch)]
    length = max(events[a][i]["length"] for a in events for i, _ in picks)
    tiles = math.ceil(length / 64)
    m0 = min(max(events[a][i]["m0"] for a in events for i, _ in picks), tiles - mandatory)
    out = {}
    for a, ev in events.items():
        out[a] = [torch.cat([place(ev[i]["maps"][(l + s) % layers], min(ev[i]["m0"], m0), m0, tiles)
                             for i, s in picks]) for l in range(layers)]
    lengths = [events[order][i]["length"] for i, _ in picks]
    meta = dict(requests=[i for i, _ in picks], layer_shift=[s for _, s in picks], length=length, tiles=tiles, m0=m0,
                request_lengths=lengths, length_spread=(max(lengths) - min(lengths)) / max(lengths),
                distinct_requests=len({i for i, _ in picks}))
    return out, meta


def map_stats(maps, m0, cap):
    import torch
    c = torch.cat([m[:, :m0].sum(1).double().cpu() for m in maps])
    per_layer = [float(m[:, :m0].sum()) / (m.shape[0] * m0) for m in maps]
    return dict(kept_optional_per_unit_mean=float(c.mean()), max=float(c.max()), min=float(c.min()),
                optional_skip=1 - float(c.mean()) / m0, cap=cap,
                cap_hit_rate=float((c >= cap).double().mean()) if cap else 0.,
                layer_keep_fraction_min=min(per_layer), layer_keep_fraction_max=max(per_layer))


def planted(length, layers, units_per_req, batch, selectors, model="llada22_mini", seed=11):
    """Each selector's maps on the Gate 1.7 planted-stress geometry (unit permutations per layer / request)."""
    import torch
    from experiments.gate1_7_latency import Geometry
    from experiments.gate1_8_latency import OPERATOR
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    tiles = math.ceil(length / 64)
    m0 = tiles - (1 if model == "llada22_mini" else 4)
    geo = Geometry(model, length, m0, gqa)
    geo.plant_stress(seed)
    lm = geo.discover().contiguous()
    base = {name: fn(geo, lm, tiles, m0).cpu() for name, fn in selectors.items()}
    del geo, lm
    torch.cuda.empty_cache()
    return replicate(base, units_per_req, batch, layers), m0, tiles


def replicate(base, units_per_req, batch, layers, seed=5):
    """Per arm, ``layers`` maps of ``batch * units_per_req`` rows: unit permutations of each planted base map."""
    import torch
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name, keep in base.items():
        u = keep.shape[0]
        if units_per_req % u:
            raise ValueError(f"{units_per_req} units per request is not a multiple of the planted {u}")
        reps = units_per_req // u
        out[name] = [torch.cat([keep[torch.randperm(u, generator=gen)] for _ in range(batch * reps)])
                     for _ in range(layers)]
    return out


def amortize(samples, held, refresh, f, commit=None, nc=1.):
    import numpy as np
    x = (1 - f) * np.asarray(samples[held]) + f * np.asarray(samples[refresh])
    if commit is not None:
        x = x + np.asarray(samples[commit]) / nc
    return x


def summarize(per_layer, ref):
    """Module totals and per-layer min / median / max of amortized per-layer arrays (paired rounds)."""
    import numpy as np
    from experiments.gate1_7_latency import ratio_ci
    out = {}
    mods = {a: np.sum(np.stack(v), 0) for a, v in per_layer.items()}
    for a, v in per_layer.items():
        med = [float(np.median(x)) for x in v]
        out[a] = dict(module_us=float(np.median(mods[a])), layer_us_min=min(med), layer_us_median=float(np.median(med)),
                      layer_us_max=max(med), layer_us=med)
        for r in ref:
            if r != a and r in mods:
                out[a][f"ratio_vs_{r}"] = ratio_ci(mods[a], mods[r])
    return out


# ----------------------------------------------------------------------------- arm setup
def parse_duals(specs):
    from experiments import gate1_16_policy as p16
    arms, leaves = {}, {}
    for spec in specs:
        name, leaf = spec.split("=", 1)
        arms[name] = p16.parse_arm116(name)
        leaves[name] = Path(leaf).resolve()
    return arms, leaves


def selectors_llada(dual_arms, B):
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_16_kernels as k16
    arm = p13.parse_arm113(PRIMAL)

    def primal(geo, lm, T, m0):
        q, c, fl = p13.plan(arm, B, m0)
        return k13.select_principled(lm, range(m0, T), c, lm.shape[0] * q, form=arm.rank, tiles=T,
                                     mandatory_tiles=range(m0, T), floor=fl)
    sels = {"primal": primal}
    for n, a in dual_arms.items():
        sels[n] = (lambda geo, lm, T, m0, a=a: k16.select_threshold(
            lm, range(m0, T), k16.cap_of(a.caplaw, m0), a.lam, mode=a.mode, tiles=T, mandatory_tiles=range(m0, T)))
    return sels


def maps_for(model, spec, batch, events, dual_arms, units):
    """(maps by arm, m0, length, source dict) for config length ``spec`` ('real' or an int); ``units`` per request."""
    from experiments.gate1_bvsa_selectors import prefix_budget
    layers = GEOM[model]["layers"]
    if spec == "real":
        maps, meta = ragged_batch(events, batch, layers)
        return maps, meta["m0"], meta["length"], dict(kind="real ragged maps", **meta)
    length = int(spec)
    T = math.ceil(length / 64)
    B = prefix_budget(T, 1, 0.95)
    maps, m0, _ = planted(length, layers, units, batch, selectors_llada(dual_arms, B))
    return maps, m0, length, dict(kind="Gate 1.7 planted-stress geometry, each rule's own maps", primal_budget=B)


def _caps(arms, dual_arms, cap_p, m0):
    from experiments import gate1_16_kernels as k16
    return {a: (cap_p if a == "primal" else k16.cap_of(dual_arms[a].caplaw, m0)) for a in arms}


# ----------------------------------------------------------------------------- LLaDA / SDAR module latency
def module_latency(model, batch, length, maps, m0, dual_arms, arm_rates, gate, args, rows):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_16_kernels as k16
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import median, time_graphs
    from experiments.gate1_bvsa_selectors import prefix_budget
    G = GEOM[model]
    NH, NKV, L = G["NH"], G["NKV"], G["layers"]
    T = math.ceil(length / 64)
    must = range(m0, T)
    U, KV, scale = batch * NH, batch * NKV, D ** -.5
    B = prefix_budget(T, 1, 0.95)
    parm = p13.parse_arm113(PRIMAL)
    quota, cap_p, floor = p13.plan(parm, B, m0)
    b2 = min(m0, 2 * B)
    gen = torch.Generator(device="cuda").manual_seed(11)
    K = torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    V = torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    f8 = k10.FP8Keys(KV, length + 64, D, "cuda").extend(K, 64 * m0)
    qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    lm8 = torch.empty((U, T, 32), device="cuda")
    lm = torch.empty((U, T, 32), device="cuda")
    cfg = k8.discovery_launch(disc_table(), T * batch)
    fw = k10.FloorWorkspace(U, T, 32, cap_p, T, "cuda")
    sw = k8.SelectWorkspace(lm, b2)
    tw = {n: k16.ThresholdWorkspace(U, T, 32, T, "cuda") for n in dual_arms}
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
        if a == "primal":
            return lambda x: k13.select_principled(x, must, cap_p, NH * quota, form=parm.rank, tiles=T,
                                                   mandatory_tiles=must, batch=batch, bos=parm.bos, q=qs, k=K,
                                                   scale=scale, workspace=fw, floor=floor)
        da = dual_arms[a]
        cap = k16.cap_of(da.caplaw, m0)
        return lambda x: k16.select_threshold(x, must, cap, da.lam, mode=da.mode, tiles=T, mandatory_tiles=must,
                                              bos=da.bos, q=qs, k=K, scale=scale, units_per_kv=NH // NKV,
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
                 "em2b": [amortize(samples, "em2b_held", "em2b_refresh", arm_rates["em2b"]["f"])] * L}
    for a in arms:
        r = arm_rates[a]
        per_layer[a] = [amortize(samples, f"{a}_held_l{l:02d}", f"{a}_refresh_l{l:02d}", r["f"], "fp8_commit",
                                 r["calls_per_canvas"]) for l in range(L)]
        for l in range(L):
            rows.append(dict(model=model, config=key, batch=batch, length=length, arm=a, layer=l,
                             held_us=m[f"{a}_held_l{l:02d}"], refresh_us=m[f"{a}_refresh_l{l:02d}"],
                             amortized_us=float(np.median(per_layer[a][l]))))
    for a, (h, r) in (("dense", ("dense", "dense")), ("em2b", ("em2b_held", "em2b_refresh"))):
        rows.append(dict(model=model, config=key, batch=batch, length=length, arm=a, layer=-1, held_us=m[h],
                         refresh_us=m[r], amortized_us=float(np.median(per_layer[a][0]))))
    res = dict(status="complete", batch=batch, length=length, tiles=T, m0=m0, primal_budget=B, primal_cap=cap_p,
               em2b_tiles=b2, splits=splits, median_us={k: v for k, v in m.items() if "_l" not in k},
               map_stats={a: map_stats(maps[a], m0, c) for a, c in _caps(arms, dual_arms, cap_p, m0).items()},
               em2b_kept_optional_per_unit=float(keep_em[:, :m0].sum()) / U,
               module=summarize(per_layer, ["dense", "em2b", "primal"]), untimed_counters=untimed,
               peak_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    print(model, "latency", key, {a: round(v["module_us"], 1) for a, v in res["module"].items()},
          {a: round(v.get("ratio_vs_dense", {}).get("ratio", 1.), 3) for a, v in res["module"].items()}, flush=True)
    return res


# ----------------------------------------------------------------------------- DiffusionGemma latency
def dg_latency(label, length, maps, m0, dual_arms, arm_rates, budget, gate, args, rows):
    import numpy as np
    import torch
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_16_kernels as k16
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_7_latency import Geometry, median, time_graphs
    from experiments.gate1_8_latency import OPERATOR, uniform_map
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    G = Geometry("diffusiongemma", length, m0, gqa)
    T, must = G.tiles, G.mandatory
    L = GEOM["dg"]["layers"]
    qb = math.ceil(G.n / 128)
    units = G.h * qb
    q, cache, table = G.q3[0], G.cache_native, G.table
    parm = p13.parse_arm113(PRIMAL)
    quota, cap_p, floor = p13.plan(parm, budget, m0)
    b2 = min(m0, 2 * budget)
    f8 = k10.FP8Keys(G.hk, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    ext = torch.empty((units, T + 1, 128), device="cuda")
    cols = range(m0, T + 1)
    fw = k10.FloorWorkspace(units, T + 1, 128, cap_p, T, "cuda")
    tw = {n: k16.ThresholdWorkspace(units, T + 1, 128, T, "cuda") for n in dual_arms}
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
        if a == "primal":
            return lambda x: k13.select_principled(x, cols, cap_p, units * quota, form=parm.rank, tiles=T,
                                                   mandatory_tiles=must, workspace=fw, floor=floor)
        da = dual_arms[a]
        cap = k16.cap_of(da.caplaw, m0)
        return lambda x: k16.select_threshold(x, cols, cap, da.lam, mode=da.mode, tiles=T, mandatory_tiles=must,
                                              workspace=tw[a])

    def consume(keep, packed, bos=True):
        kept = G.sparse(1, packed, bos)
        if not bos:
            return kept                                       # plain consumer: the output tensor (Gate 1.13 held_em)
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
                 "em2b": [amortize(samples, "em2b_held", "em2b_refresh", arm_rates["em2b"]["f"])] * L}
    for a in arms:
        r = arm_rates[a]
        per_layer[a] = [amortize(samples, f"{a}_held_l{l}", f"{a}_refresh_l{l}", r["f"], "fp8_commit",
                                 r["calls_per_canvas"]) for l in range(L)]
        for l in range(L):
            rows.append(dict(model="dg", config=label, batch=1, length=length, arm=a, layer=l,
                             held_us=m[f"{a}_held_l{l}"], refresh_us=m[f"{a}_refresh_l{l}"],
                             amortized_us=float(np.median(per_layer[a][l]))))
    rows.append(dict(model="dg", config=label, batch=1, length=length, arm="dense", layer=-1,
                     held_us=m[f"dense_s{sd}"], refresh_us=m[f"dense_s{sd}"], amortized_us=m[f"dense_s{sd}"]))
    rows.append(dict(model="dg", config=label, batch=1, length=length, arm="em2b", layer=-1, held_us=m["em2b_held"],
                     refresh_us=m["em2b_refresh"], amortized_us=float(np.median(per_layer["em2b"][0]))))
    res = dict(status="complete", state=label, length=length, tiles=T, m0=m0, budget=budget, primal_cap=cap_p,
               em2b_tiles=b2, dense_split=sd, median_us={k: v for k, v in m.items() if "_l" not in k},
               map_stats={a: map_stats(maps[a], m0, c) for a, c in _caps(arms, dual_arms, cap_p, m0).items()},
               module=summarize(per_layer, ["dense", "em2b", "primal"]), untimed_counters=untimed)
    print("dg", label, {a: round(v["module_us"], 1) for a, v in res["module"].items()},
          {a: round(v.get("ratio_vs_dense", {}).get("ratio", 1.), 3) for a, v in res["module"].items()}, flush=True)
    del G
    torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- E2E
def load_engine(model):
    if model == "llada":
        from experiments.gate1_10_batched_e2e import MODEL, Engine
        eng = Engine(MODEL)
        return eng, eng.make_step
    from experiments import gate1_14_sdar_runtime as rt
    from experiments import gate1_16_sdar_runner as s16
    from experiments.gate1_14_sdar_e2e import Step
    g14 = s16.configure()
    hf, _ = rt.load_model(str(g14.SDAR_DIR))
    s16.pin_rmsnorm()
    st = Step(hf)
    return st, st.make


def e2e_config(model, make_step, batch, length, maps, m0, dual_arms, arm_rates, gate, args, rows):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_16_kernels as k16
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import median, ratio_ci, time_graphs
    from experiments.gate1_bvsa_selectors import prefix_budget
    G = GEOM[model]
    NH, NKV, L = G["NH"], G["NKV"], G["layers"]
    T = math.ceil(length / 64)
    must = range(m0, T)
    U, KV, scale = batch * NH, batch * NKV, D ** -.5
    B = prefix_budget(T, 1, 0.95)
    parm = p13.parse_arm113(PRIMAL)
    quota, cap_p, floor = p13.plan(parm, B, m0)
    b2 = min(m0, 2 * B)
    gen = torch.Generator(device="cuda").manual_seed(11)
    K = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    V = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    f8 = [k10.FP8Keys(KV, length + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(L)]
    lm8 = torch.empty((U, T, 32), device="cuda")
    lm = torch.empty((U, T, 32), device="cuda")
    cfg = k8.discovery_launch(disc_table(), T * batch)
    qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    fws = [k10.FloorWorkspace(U, T, 32, cap_p, T, "cuda") for _ in range(L)]
    sws = [k8.SelectWorkspace(lm, b2) for _ in range(L)]
    tws = {n: [k16.ThresholdWorkspace(U, T, 32, T, "cuda") for _ in range(L)] for n in dual_arms}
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
        if a == "primal":
            return lambda x, q, k, l: k13.select_principled(x, must, cap_p, NH * quota, form=parm.rank, tiles=T,
                                                            mandatory_tiles=must, batch=batch, bos=parm.bos, q=q,
                                                            k=k, scale=scale, workspace=fws[l], floor=floor)
        da = dual_arms[a]
        cap = k16.cap_of(da.caplaw, m0)
        return lambda x, q, k, l: k16.select_threshold(x, must, cap, da.lam, mode=da.mode, tiles=T,
                                                       mandatory_tiles=must, bos=da.bos, q=q, k=k, scale=scale,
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
    res = dict(status="complete", batch=batch, length=length, tiles=T, m0=m0, primal_budget=B, primal_cap=cap_p,
               em2b_tiles=b2, splits=splits, median_us=m,
               map_stats={a: map_stats(maps[a], m0, c) for a, c in _caps(arms, dual_arms, cap_p, m0).items()},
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
        if a in dual_arms:
            d.update(step_over_primal=ratio_ci(step[a], step["primal"]),
                     attn_over_primal=ratio_ci(attn[a], attn["primal"]))
        res["ratio_ci"][a] = d
    print(model, "e2e", key, "splits", splits, "step ms", {k: round(v, 3) for k, v in res["step_ms"].items()},
          "speedup", {k: round(v, 3) for k, v in res["speedup_vs_dense"].items()}, flush=True)
    return res


def parity(model, make_step, length, m0, name, arm, out):
    """Graphed vs eager dual refresh step (full fast_lse -> select_threshold -> pack -> FoldedSparse in every layer)."""
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_16_kernels as k16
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
    tws = [k16.ThresholdWorkspace(NH, T, 32, T, "cuda") for _ in range(L)]
    cons = [k8.FoldedSparse(NH, T, 1, scale, "cuda") for _ in range(L)]
    cap = k16.cap_of(arm.caplaw, m0)

    def fn(l, q, k, v):
        x = k13.llada_fp8_fast_lse_discovery(q, k, f8[l].buf, f8[l].chan, scale, m0, length, out=lm8)
        keep = k16.select_threshold(x, must, cap, arm.lam, mode=arm.mode, tiles=T, mandatory_tiles=must, bos=arm.bos,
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
    doc = dict(model=model, length=length, arm=name, layers=L, logits_bitwise_equal=bool(torch.equal(a, eager)),
               max_abs=float((a - eager).abs().max()),
               argmax_agreement=float((a.argmax(-1) == eager.argmax(-1)).float().mean()),
               selection_maps_equal_all_layers=all(torch.equal(x, y) for x, y in zip(keeps_e, keeps_g)),
               kept_optional_per_unit_layer0=float(keeps_g[0][:, :m0].sum()) / NH,
               note="graph capture of the full fast_lse -> select_threshold -> FoldLists.pack -> FoldedSparse chain "
                    "in every layer of the real-weight step (synthetic N(0,1) prefix K/V)")
    doc["pass"] = doc["selection_maps_equal_all_layers"] and doc["argmax_agreement"] == 1.0
    g.write_public(out / f"e2e_parity_{model}.json", doc, exist_ok=True)
    print("parity", model, doc, flush=True)
    del K, V, f8, graph, st
    torch.cuda.empty_cache()
    return doc


# ----------------------------------------------------------------------------- drivers
def _setup(args):
    g.assert_frozen()
    g.checkpoint(args.stop_hours)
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
    out.mkdir(parents=True, exist_ok=True)
    return out


def _arms_and_rates(args, model):
    from experiments import gate1_13_policy as p13
    dual_arms, leaves = parse_duals(args.dual)
    arm_rates = {"primal": rates(args.primal, model, p13.parse_arm113(PRIMAL))}
    arm_rates.update({n: rates(l, model, dual_arms[n]) for n, l in leaves.items()})
    if args.em_rates:
        from experiments.gate1_8_policy import parse_arm as parse18
        arm_rates["em2b"] = rates(args.em_rates, model, parse18("uniformx:1"))
    else:
        arm_rates["em2b"] = dict(arm_rates["primal"], note="EM@2B uses Primal's f and N/C (same r = 4 schedule)")
    return dual_arms, leaves, arm_rates


def _write_csv(path, rows):
    if not rows:
        return None
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return g.sha(path)


def cmd_module(args):
    out = _setup(args)
    import torch
    from scripts.llada_value_compile_gate import Gate
    model = args.model
    G = GEOM[model]
    dual_arms, leaves, arm_rates = _arms_and_rates(args, model)
    events = {"primal": first_events(args.primal, G["layers"])}
    events.update({n: first_events(l, G["layers"]) for n, l in leaves.items()})
    make_step = None
    record = dict(subcommand=args.cmd, model=model, layers=G["layers"],
                  dual_arms={n: a.describe() for n, a in dual_arms.items()}, rates=arm_rates,
                  recorded_requests={a: len(e) for a, e in events.items()}, configs={},
                  kv_contents="synthetic N(0,1) prefix K/V" + (
                      "; the current block's K/V from the real step" if args.cmd == "e2e" else " (one shared buffer)"),
                  timing=f"CUDA-graph replays, randomized interleaved rounds, {args.rounds} rounds x {args.repeats} "
                         "replays; Gate asserts 0 timed captures / compiles")
    started = time.time()
    if args.cmd == "e2e":
        _, make_step = load_engine(model)
        first = next(iter(dual_arms))
        ev = max(events[first].values(), key=lambda e: e["length"])
        record["parity"] = parity(model, make_step, ev["length"], ev["m0"], first, dual_arms[first], out)
    rows = []
    with Gate() as gate:
        for spec in args.configs:
            g.checkpoint(args.stop_hours)
            b, L = spec.split("x")
            batch = int(b)
            t0 = time.time()
            try:
                maps, m0, length, source = maps_for(model, L, batch, events, dual_arms, G["NH"])
                if args.cmd == "e2e":
                    res = e2e_config(model, make_step, batch, length, maps, m0, dual_arms, arm_rates, gate, args, rows)
                else:
                    res = module_latency(model, batch, length, maps, m0, dual_arms, arm_rates, gate, args, rows)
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
    tag = f"{args.cmd}_{model}"
    files = {f"{tag}.csv": _write_csv(out / f"{tag}.csv", rows)}
    record.update(seconds=time.time() - started, torch=torch.__version__, device=torch.cuda.get_device_name(),
                  status="complete", frozen_kernels=g.assert_frozen(), source_sha256=g.source_hashes(SOURCES),
                  files=files)
    g.write_public(out / f"{tag}.json", record, exist_ok=True)
    sys.stdout.flush()
    os._exit(0)


def cmd_dg(args):
    out = _setup(args)
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    binding = bind_runtime(g.PRIVATE_CACHE / "fa4_local_fix")
    assert binding["FA4_LOCAL_FIX"] == "1" and binding["FIX_51994"] == "1"
    import torch
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_16_kernels as k16
    from scripts.llada_value_compile_gate import Gate
    dual_arms, leaves, arm_rates = _arms_and_rates(args, "dg")
    planted_only = parse_duals([f"{n}={args.primal}" for n in args.dual_planted])[0]
    for n in planted_only:
        arm_rates[n] = dict(arm_rates[next(iter(leaves))], note="rates of the first real dual arm")
    events = {"primal": first_events(args.primal, 5)}
    events.update({n: first_events(l, 5) for n, l in leaves.items()})
    record = dict(subcommand="dg", model="dg", layers=5, dual_arms={n: a.describe() for n, a in dual_arms.items()},
                  planted_only_arms={n: a.describe() for n, a in planted_only.items()}, rates=arm_rates,
                  recorded_requests={a: len(e) for a, e in events.items()}, states={}, fa4_binding=binding,
                  budget=args.budget, stress_budget=args.stress_budget,
                  timing=f"CUDA-graph replays, randomized interleaved rounds, {args.rounds} rounds x {args.repeats} "
                         "replays; Gate asserts 0 timed captures / compiles")
    rows = []
    started = time.time()
    parm = p13.parse_arm113(PRIMAL)
    with torch.inference_mode(), Gate() as gate:
        for spec in args.states:
            g.checkpoint(args.stop_hours)
            t0 = time.time()
            if spec == "real":
                maps, meta = ragged_batch(events, 1, 5, mandatory=4)
                m0, length, budget, arms_here = meta["m0"], meta["length"], args.budget, dual_arms
                source = dict(kind="real ragged maps (GLOBAL layers 5, 11, 17, 23, 29)", **meta)
                label = f"dg_{length}_real"
            else:
                length, budget = int(spec), args.stress_budget
                arms_here = dict(dual_arms, **planted_only)

                def primal(geo, lm, T, m0, budget=budget):
                    q, c, fl = p13.plan(parm, budget, m0)
                    return k13.select_principled(lm, geo.mandatory, c, lm.shape[0] * q, form=parm.rank, tiles=T,
                                                 mandatory_tiles=geo.mandatory, floor=fl)
                sels = {"primal": primal}
                for n, a in arms_here.items():
                    sels[n] = (lambda geo, lm, T, m0, a=a: k16.select_threshold(
                        lm, geo.mandatory, k16.cap_of(a.caplaw, m0), a.lam, mode=a.mode, tiles=T,
                        mandatory_tiles=geo.mandatory))
                maps, m0, _ = planted(length, 5, 32, 1, sels, model="diffusiongemma")
                source = dict(kind="Gate 1.7 planted-stress geometry, each rule's own maps", primal_budget=budget)
                label = f"dg_{length}_stress"
            res = dg_latency(label, length, maps, m0, arms_here, arm_rates, budget, gate, args, rows)
            res.update(map_source=source, seconds=time.time() - t0)
            record["states"][label] = res
            maps = res = None
            gc.collect()
            torch.cuda.empty_cache()
        record["gate_final"] = gate.snapshot()
    files = {"latency_dg.csv": _write_csv(out / "latency_dg.csv", rows)}
    record.update(seconds=time.time() - started, torch=torch.__version__, device=torch.cuda.get_device_name(),
                  status="complete", frozen_kernels=g.assert_frozen(), source_sha256=g.source_hashes(SOURCES),
                  files=files)
    g.write_public(out / "latency_dg.json", record, exist_ok=True)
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
        s.add_argument("--primal", type=Path, required=True, help="arm dir with recorded Primal maps")
        s.add_argument("--dual", nargs="+", required=True, help="NAME=DIR (arm dir with recorded Dual maps)")
        s.add_argument("--em-rates", type=Path, default=None, help="arm dir whose histograms give EM@2B's f, N/C")
        s.add_argument("--rounds", type=int, default=10)
        s.add_argument("--repeats", type=int, default=5)
        s.add_argument("--stop-hours", type=float, default=g.WORKER_CUTOFF_HOURS)
        if name == "dg":
            s.add_argument("--states", nargs="+", default=["real", "131072"])
            s.add_argument("--budget", type=int, default=64, help="Primal / EM budget on the real state (tiles:64)")
            s.add_argument("--stress-budget", type=int, default=102, help="Primal / EM budget on planted states")
            s.add_argument("--dual-planted", nargs="*", default=[], help="extra dual arms on planted states only")
        else:
            s.add_argument("--configs", nargs="+", required=True, help="BxL, L = 'real' or a length")
    args = ap.parse_args(argv)
    (cmd_dg if args.cmd == "dg" else cmd_module)(args)


if __name__ == "__main__":
    main()
