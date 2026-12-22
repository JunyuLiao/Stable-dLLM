"""Gate 2J (D-094) geometry bench for the b = 32 models: Stage 1 kernel ablation and parity, Stage 3 step costs.

Every timed op is a captured CUDA graph at the locked 1755 MHz SM clock, started after a 150 ms idle gap with NVML clock
sampling (``gate2j_timing.PowerTimer``). Prefix K / V are synthetic at real scale; weights are the real models'.
LLaDA arms share one recorded expert assignment per pass (the router still runs), so MoE load cannot differ by arm.
"""
from __future__ import annotations

import argparse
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
from experiments import gate2j_common as c  # noqa: E402

SPLITS, FOLD_SPLITS = (1, 2, 4, 8, 16, 32), (1, 2, 4, 8)
TILE_N = (None, 160, 176)


def pick(cands, gate, pt, scope):
    """Fastest candidate (captured graphs, power-headroom timing). Returns ``(key, {key: ms})``."""
    from experiments.gate2i_e2e import capture
    pt.scope = scope
    ms = pt.time_jobs(capture(cands), {k: (k, None) for k in cands}, 5, 8, gate, seed=31)
    return min(ms, key=ms.get), {str(k): round(v, 5) for k, v in ms.items()}


class Geom:
    """One geometry: caches, consumers, attention closures and the step builders of ``gate2j_steps``."""

    def __init__(self, eng, model, batch, length, gate, pt, *, tune=True, chosen=None):
        import torch
        from experiments import gate1_8_kernels as k8
        from experiments import gate1_18_e2e as g18e
        from experiments import gate2h_kernels as kh
        from experiments import gate2j_kernels as kj
        from experiments import gate2j_steps as sj
        from experiments import gate3_e2e_suite as es
        from experiments.gate1_10_latency import _commit_op
        from experiments.gate1_bvsa_selectors import prefix_budget
        from experiments.gate2e_e2e import layer_refresh_fn
        from experiments.gate3_dg_consumer import PartialPool
        c.checkpoint()
        self.eng, self.model, self.batch, self.length, self.gate, self.pt = eng, model, batch, length, gate, pt
        self.name = f"{model}_{batch}x{length}"
        self.full = full = es.Layerset(model, batch, length + 32)
        self.T = T = math.ceil(length / 64)
        self.m0 = m0 = T - 1
        self.L, self.U, self.KV, self.NKV, self.NH, self.scale = full.L, full.U, full.KV, full.NKV, full.NH, full.scale
        self.K, self.V = full.K, full.V
        self.f8 = [full.k10.FP8Keys(self.KV, length + 64, 128, "cuda").extend(self.K[l], 64 * m0) for l in range(self.L)]
        full.length, full.T, full.f8 = length, T, self.f8
        U, KV, B, NH, NKV, scale, K, V = self.U, self.KV, batch, self.NH, self.NKV, self.scale, self.K, self.V
        self.pool = pool = PartialPool()
        g = full.gen
        self.q32 = torch.randn((B, 32, NH, 128), device="cuda", dtype=torch.bfloat16, generator=g) * 3
        self.q64 = torch.randn((B, 64, NH, 128), device="cuda", dtype=torch.bfloat16, generator=g) * 3
        u32, u64 = (q.permute(0, 2, 1, 3).reshape(U, -1, 128) for q in (self.q32, self.q64))
        self.u32, self.u64 = u32, u64
        KL, VL = [k[:, :length] for k in K], [v[:, :length] for v in V]
        b95 = prefix_budget(T, 1, 0.95)
        maps = [m.cuda().contiguous() for m in g18e.synthetic_maps(U, T, m0, self.L, b95,
                                                                   torch.Generator().manual_seed(29))]
        self.tuning = {}
        if chosen is None:
            def tuned(name, cands):
                best, ms = pick(cands, gate, pt, f"{self.name}|tune|{name}")
                self.tuning[name] = dict(best=str(best), ms_per_layer=ms)
                return best
            ds = tuned("dense_varlen", {s: (lambda op=k8.SplitDenseFused(U, KV, length, s, scale, "cuda"):
                                            op(u32, KL[0], VL[0])) for s in SPLITS})
            fs = tuned("fused_gate2h", {s: (lambda op=kh.FusedCommitStep0Attn(U, KV, length + 32, s, scale, "cuda"):
                                            op(u64, K[0], V[0])) for s in SPLITS})
            nd = tuned("dense_native", {(s, None): (lambda op=kj.NativeDense(B, NH, NKV, length, s, scale, "cuda", pool=pool):
                                            op(self.q32, K[0], V[0])) for s in SPLITS})
            nf = tuned("fused_native", {(s, None): (lambda op=kj.NativeFused(B, NH, NKV, length + 32, s, scale, "cuda", pool=pool):
                                            op(self.q64, K[0], V[0])) for s in SPLITS})
            if tune:
                nd = tuned("dense_native_tile", {(nd[0], t): (lambda op=kj.NativeDense(
                    B, NH, NKV, length, nd[0], scale, "cuda", pool=pool, tile_mn=t and (128, t)): op(self.q32, K[0], V[0]))
                    for t in TILE_N})
                nf = tuned("fused_native_tile", {(nf[0], t): (lambda op=kj.NativeFused(
                    B, NH, NKV, length + 32, nf[0], scale, "cuda", pool=pool, tile_mn=t and (128, t)):
                    op(self.q64, K[0], V[0])) for t in TILE_N})
            cc = {s: k8.FoldedSparse(U, T, s, scale, "cuda", bos=True) for s in FOLD_SPLITS}
            for x in cc.values():
                x.pack(maps[0])
            ps = tuned("sparse", {s: (lambda x=x: x(u32, KL[0], VL[0])) for s, x in cc.items()})
            ones = torch.ones((U, T), dtype=torch.bool, device="cuda")
            cc = {s: k8.FoldedSparse(U, T, s, scale, "cuda", bos=False) for s in FOLD_SPLITS}
            for x in cc.values():
                x.pack(ones)
            ak = tuned("allkept", {s: (lambda x=x: x(u32, KL[0], VL[0])) for s, x in cc.items()})
            del cc
            chosen = dict(dense_varlen=ds, fused_gate2h=fs, dense_native=nd, fused_native=nf, sparse=ps, allkept=ak)
        self.chosen = chosen
        mk = lambda cls, n, key: cls(B, NH, NKV, n, chosen[key][0], scale, "cuda", pool=pool,
                                     tile_mn=chosen[key][1] and (128, chosen[key][1]))
        dense0 = k8.SplitDenseFused(U, KV, length, chosen["dense_varlen"], scale, "cuda")
        dense_last0 = k8.SplitDenseFused(U, KV, length + 32, chosen["dense_varlen"], scale, "cuda")
        fused0 = kh.FusedCommitStep0Attn(U, KV, length + 32, chosen["fused_gate2h"], scale, "cuda")
        fused_gqa = kj.GqaMergeFused(U, KV, length + 32, scale, "cuda")
        dense1, dense_last1 = mk(kj.NativeDense, length, "dense_native"), mk(kj.NativeDense, length + 32, "dense_native")
        fused1 = mk(kj.NativeFused, length + 32, "fused_native")
        ones = torch.ones((U, T), dtype=torch.bool, device="cuda")
        allkept = k8.FoldedSparse(U, T, chosen["allkept"], scale, "cuda", bos=False)
        allkept.pack(ones)
        self.cons = cons = []
        for l in range(self.L):
            x = k8.FoldedSparse(U, T, chosen["sparse"], scale, "cuda", bos=True)
            x.pack(maps[l])
            cons.append(x)
        full_view = type("LS", (), dict(vars(full), K=KL, V=VL))()
        ref95, self.ref_info = layer_refresh_fn(full_view, m0, cons, maps)
        cut = lambda x: x[:, :length]
        # name -> (closure, native layout?)
        self.attn = dict(
            dense0=(lambda l, q, k, v: dense0(q, cut(k), cut(v)), False),
            dense1=(lambda l, q, k, v: dense1(q, k, v), True),
            last0=(lambda l, q, k, v: dense_last0(q, k, v), False),
            last1=(lambda l, q, k, v: dense_last1(q, k, v), True),
            fused0=(lambda l, q, k, v: fused0(q, k, v), False),
            fused_gqa=(lambda l, q, k, v: fused_gqa(q, k, v), False),
            fused1=(lambda l, q, k, v: fused1(q, k, v), True),
            allkept=(lambda l, q, k, v: allkept(q, cut(k), cut(v)), False),
            held=(lambda l, q, k, v: cons[l](q, cut(k), cut(v)), False),
            ref=(lambda l, q, k, v: ref95(l, q, cut(k), cut(v)), False))
        vocab = 120000 if model == "llada" else 150000
        self.ids32 = torch.randint(1000, vocab, (B, 32), device="cuda", generator=g)
        self.ids64 = torch.cat((self.ids32, torch.randint(1000, vocab, (B, 32), device="cuda", generator=g)), 1)
        self.sj, self.routes = sj, {}
        if model == "llada":
            eng.route_mode = "native"
            self.routes = {k: sj.record_routes(eng, B, n, K, V, sj.legacy(self.attn[a][0]), k, i) for k, n, a, i in (
                ("dense", length, "dense0", self.ids32), ("fused", length + 32, "fused0", self.ids64))}
        self.fp8 = [_commit_op(self.f8[l], K[l], length - 32, length) for l in range(self.L)]

    def step(self, kind, attn, **kw):
        """Step closure for pass ``kind`` with attention ``attn`` (a key of ``self.attn``)."""
        fused = kind == "fused"
        fn, native = self.attn[attn]
        lkey = "last1" if native else "last0"
        return self.sj.make_step(self.model, self.eng, self.batch, self.length + (32 if fused else 0), self.K, self.V, fn,
                                 kind=kind, attn_last=self.attn[lkey][0], native=native,
                                 ids=self.ids64 if fused else self.ids32,
                                 routes=self.routes.get("fused" if fused else "dense"), **kw)[0]

    def attn_op(self, name):
        fn, native = self.attn[name]
        fused = name.startswith("fused")
        q = (self.q64 if fused else self.q32) if native else (self.u64 if fused else self.u32)
        return lambda: [fn(l, q, self.K[l], self.V[l]) for l in range(self.L)][-1]

    def fp8_op(self):
        return lambda: [f() for f in self.fp8][-1]


# ================================================================================================ Stage 1
# name -> (pass, attention closure, switches). ``varlen`` = the Gate 2H split-KV kernels (needed when few KV heads leave SMs
# idle, batch 1), ``native`` = the single-launch FA4 kernels of ``gate2j_kernels``. ``fp8``: FP8 key copy in the K / V store.
STEP_OPS = {
    "fused_0_before": ("fused", "fused0", ()),
    "fused_1_gqa_merge": ("fused", "fused_gqa", ()),
    "fused_1_native_attention": ("fused", "fused1", ()),
    "fused_2_prune": ("fused", "fused1", ("prune",)),
    "fused_3_native_all": ("fused", "fused1", ("prune", "store", "fp8")),
    "fused_3_gqa_all": ("fused", "fused_gqa", ("prune", "store", "fp8")),
    "fused_3_varlen_all": ("fused", "fused0", ("prune", "store", "fp8")),
    "dense_0_before": ("dense", "dense0", ()),
    "dense_1_native_attention": ("dense", "dense1", ()),
    "dense_2_native_store": ("dense", "dense1", ("store",)),
    "dense_2_varlen_store": ("dense", "dense0", ("store",)),
    "commit_0_before": ("commit", "dense0", ()),
    "commit_1_prune": ("commit", "dense0", ("prune",)),
    "commit_2_native_all": ("commit", "dense1", ("prune", "store")),
    "commit_2_varlen_all": ("commit", "dense0", ("prune", "store")),
    "commit_3_native_fp8": ("commit", "dense1", ("prune", "store", "fp8")),
    "commit_3_varlen_fp8": ("commit", "dense0", ("prune", "store", "fp8")),
    "held_0_before": ("dense", "held", ()), "held_1_store": ("dense", "held", ("store",)),
    "refresh_0_before": ("dense", "ref", ()), "refresh_1_store": ("dense", "ref", ("store",)),
    "allkept_0_before": ("dense", "allkept", ()), "allkept_1_store": ("dense", "allkept", ("store",)),
}


def switches(flags, f8):
    return dict(prune="prune" in flags, store="store" in flags, f8=f8 if "fp8" in flags else None)


def ablation_ops(g):
    ops = {"attn_dense_before": g.attn_op("dense0"), "attn_dense_native": g.attn_op("dense1"),
           "attn_fused_before": g.attn_op("fused0"), "attn_fused_gqa_merge": g.attn_op("fused_gqa"),
           "attn_fused_native": g.attn_op("fused1"), "commit_fp8_pass": g.fp8_op()}
    for name, (kind, attn, flags) in STEP_OPS.items():
        ops[name] = g.step(kind, attn, **switches(flags, g.f8))
    return ops


def cmd_ablate(args, eng, gate, pt):
    from experiments.gate2i_e2e import capture
    out = {}
    for batch, length in args.geoms:
        t0 = time.time()
        g = Geom(eng, args.model, batch, length, gate, pt)
        graphs = capture(ablation_ops(g))
        pt.scope = f"{g.name}|ablate"
        pt.time_jobs(graphs, {k: (k, None) for k in graphs}, args.rounds, args.repeats, gate, seed=length + batch)
        out[g.name] = dict(stats=pt.stats(), chosen={k: str(v) for k, v in g.chosen.items()}, tuning=g.tuning,
                           seconds=round(time.time() - t0, 1))
        for k, v in out[g.name]["stats"].items():
            print(f"{g.name:16} {k:28} {v['ms']:8.3f} ms  MHz {v['mean_mhz']:.0f}/{v['min_mhz']} P {v['max_power_w']:.0f}",
                  flush=True)
        del g, graphs
        free()
    return out


def compare(a, b):
    import torch
    a, b = a.float().flatten(), b.float().flatten()
    return dict(cos=float(torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0)),
                max_abs=float((a - b).abs().max()), mean_abs=float((a - b).abs().mean()))


def noise_batch2(g, n):
    """The unfused Commit + Step 0 with every request duplicated (batch 2B): the BF16 rounding floor, because only the
    shape of each matrix multiply changes (2B x 32 rows, the same row count as the fused pass)."""
    import torch
    from experiments import gate2j_kernels as kj
    K2 = [torch.cat((k, k)) for k in g.K]
    V2 = [torch.cat((v, v)) for v in g.V]
    B = 2 * g.batch
    mk = lambda length: kj.NativeDense(B, g.NH, g.NKV, length, g.chosen["dense_native"][0], g.scale, "cuda", pool=g.pool)
    a, b, ids = mk(g.length), mk(n), torch.cat((g.ids64, g.ids64))
    g.sj.make_step(g.model, g.eng, B, g.length, K2, V2, lambda l, q, k, v: a(q, k, v), kind="commit", ids=ids[:, :32])[0]()
    lo = g.sj.make_step(g.model, g.eng, B, n, K2, V2, lambda l, q, k, v: b(q, k, v), ids=ids[:, 32:])[0]()
    for l in range(g.L):
        g.K[l][:, g.length - 32:n] = K2[l][:g.KV, g.length - 32:n]
        g.V[l][:, g.length - 32:n] = V2[l][:g.KV, g.length - 32:n]
    return lo.reshape(B, 32, -1)[:g.batch]


def fp32_parity(g, n):
    """The same two schedules with the whole SDAR model, the cache and the attention in FP32: separates the mathematics
    of the fused pass from BF16 rounding (which depends on the shape of each matrix multiply)."""
    import torch
    g.eng.model.float()                                                # BF16 -> FP32 is lossless; undone below
    K, V = [k[:, :n].float() for k in g.K], [v[:, :n].float() for v in g.V]
    KV0 = [(k[:, g.length - 32:].clone(), v[:, g.length - 32:].clone()) for k, v in zip(K, V)]

    def attend(q, k, v, used):
        r = g.NH // g.NKV
        k, v = (x[:, :used].repeat_interleave(r, 0) for x in (k, v))
        u = q.permute(0, 2, 1, 3).reshape(g.U, -1, 128)
        o = torch.softmax(torch.baddbmm(torch.zeros((), device="cuda"), u, k.transpose(1, 2), beta=0, alpha=g.scale), -1) @ v
        return o.view(g.batch, g.NH, -1, 128).transpose(1, 2)
    L_c = g.length
    com, s0 = (lambda l, q, k, v: attend(q, k, v, L_c)), (lambda l, q, k, v: attend(q, k, v, n))
    mk = lambda total, fn, **kw: g.sj.make_step(g.model, g.eng, g.batch, total, K, V, fn, **kw)[0]
    mk(L_c, com, kind="commit", ids=g.ids64[:, :32])()
    a = mk(n, s0, ids=g.ids64[:, 32:])().float()
    kva = [(k[:, L_c - 32:].clone(), v[:, L_c - 32:].clone()) for k, v in zip(K, V)]
    for k, v, (k0, v0) in zip(K, V, KV0):
        k[:, L_c - 32:], v[:, L_c - 32:] = k0, v0
    fused = lambda l, q, k, v: torch.cat((com(l, q[:, :32], k, v), s0(l, q[:, 32:], k, v)), 1)
    b = mk(n, fused, kind="fused", prune=True, attn_last=s0, ids=g.ids64)().float()
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    rec = dict(logits=compare(a, b), prob_max_abs=float((torch.softmax(a, -1) - torch.softmax(b, -1)).abs().max()),
               argmax_agree=float((a.argmax(-1) == b.argmax(-1)).float().mean()),
               kv_min_cos=min(compare(x, y[:, L_c - 32:])["cos"] for (p, q), k, v in zip(kva, K, V) for x, y in ((p, k), (q, v))))
    g.eng.model.bfloat16()
    return rec


def cmd_parity(args, eng, gate, pt):
    """(a) attention kernels against the FP32 block-causal reference; (b) one full fused step against a separate Commit
    pass followed by a separate dense Step 0, on the K / V rows both write, on the FP8 rows and on the logits."""
    import torch
    from experiments import gate2j_kernels as kj
    out = {}
    for batch, length in args.geoms:
        g = Geom(eng, args.model, batch, length, gate, pt, tune=False,
                 chosen=dict(dense_varlen=args.s, fused_gate2h=args.s, dense_native=(args.s, None),
                             fused_native=(args.s, None), sparse=2, allkept=2))
        rec, scale, n = {}, g.scale, length + 32
        ref = kj.fused_reference(g.q64, g.K[0], g.V[0], n, scale)
        for name in ("fused0", "fused_gqa", "fused1"):
            fn, native = g.attn[name]
            o = fn(0, g.q64, g.K[0], g.V[0]) if native else g.sj.legacy(fn)(0, g.q64, g.K[0], g.V[0])
            rec[f"attn_{name}_vs_fp32"] = dict(commit=compare(o[:, :32], ref[:, :32]), step0=compare(o[:, 32:], ref[:, 32:]))
        refd = kj.fused_reference(torch.cat((g.q32, g.q32), 1), g.K[0], g.V[0], n, scale)[:, :32]
        for name in ("dense0", "dense1"):
            fn, native = g.attn[name]
            o = fn(0, g.q32, g.K[0], g.V[0]) if native else g.sj.legacy(fn)(0, g.q32, g.K[0], g.V[0])
            rec[f"attn_{name}_vs_fp32"] = compare(o, refd)
        rows, fp8_before = slice(length - 32, n), [f.buf[:, length - 32:length].clone() for f in g.f8]
        new = lambda: [(g.K[l][:, rows].clone(), g.V[l][:, rows].clone()) for l in range(g.L)]
        native_routes, g.routes = g.routes, {}                     # parity uses the models' own routing

        def separate(prune, attn, last):
            g.step("commit", attn, prune=prune)()
            kv0 = [(g.K[l][:, length - 32:length].clone(), g.V[l][:, length - 32:length].clone()) for l in range(g.L)]
            logits = g.sj.make_step(g.model, g.eng, batch, n, g.K, g.V, g.attn[last][0], kind="dense",
                                    native=g.attn[last][1], ids=g.ids64[:, 32:])[0]()
            return logits.clone(), new(), kv0
        base, kv, _ = separate(False, "dense0", "last0")
        for f in g.fp8:
            f()
        fp8_ref = [f.buf[:, length - 32:length].clone() for f in g.f8]
        cases = {"separate_native": lambda: separate(True, "dense1", "last1")[0]}
        # Controls. ``fused_two_calls``: the same 64-row model pass, but its attention is two separate dense calls (Commit
        # rows over [0, L_c), Step 0 rows over [0, L_c + 32)): only the fused attention differs from ``fused_native``.
        # ``noise_batch2``: the unfused passes with the batch duplicated: nothing but the matrix-multiply shapes changes.
        two = lambda l, q, k, v: torch.cat((g.attn["dense1"][0](l, q[:, :32], k, v).clone(),
                                            g.attn["last1"][0](l, q[:, 32:], k, v)), 1)
        g.attn["fused_two_calls"] = (two, True)
        cases["fused_two_calls"] = lambda: g.step("fused", "fused_two_calls")()
        cases["noise_batch2"] = lambda: noise_batch2(g, n)
        for tag, kw in (("fused_before", dict(attn="fused0")), ("fused_native", dict(attn="fused1")),
                        ("fused_final", dict(attn="fused1", prune=True, store=True, f8=g.f8)),
                        ("fused_varlen_all", dict(attn="fused0", prune=True, store=True, f8=g.f8)),
                        ("fused_gqa_all", dict(attn="fused_gqa", prune=True, store=True, f8=g.f8))):
            cases[tag] = lambda kw=kw: g.step("fused", kw["attn"], **{k: v for k, v in kw.items() if k != "attn"})()
        shape, hold = (lambda x: x.view(batch, 32, -1).float()), {}
        for tag, fn in cases.items():
            for l in range(g.L):
                g.f8[l].buf[:, length - 32:length] = fp8_before[l]
            lo, now = shape(fn().clone()), new()
            b = shape(base)
            pb, pl = torch.softmax(b, -1), torch.softmax(lo, -1)
            r = dict(logits=compare(lo, b), prob_max_abs=float((pb - pl).abs().max()),
                     argmax_agree=float((lo.argmax(-1) == b.argmax(-1)).float().mean()),
                     top1_prob_max_abs=float((pb.max(-1).values - pl.max(-1).values).abs().max()),
                     k_last_commit=compare(now[-1][0][:, :32], kv[-1][0][:, :32]),
                     v_last_commit=compare(now[-1][1][:, :32], kv[-1][1][:, :32]),
                     kv_min_cos=min(compare(x, y)["cos"] for p, q in zip(now, kv) for x, y in zip(p, q)))
            if tag.endswith("_all") or tag.endswith("_final"):
                want = [torch.minimum(torch.maximum(now[l][0][:, :32].float() / g.f8[l].chan[:, None], torch.tensor(-448., device="cuda")),
                                      torch.tensor(448., device="cuda")).to(torch.float8_e4m3fn) for l in range(g.L)]
                r["fp8_mismatches"] = int(sum((g.f8[l].buf[:, length - 32:length].float() != want[l].float()).sum()
                                              for l in range(g.L)))
            rec[tag] = r
            hold[tag] = (lo, now)
        a, b = hold["fused_native"], hold["fused_two_calls"]
        rec["fused_native_vs_two_calls"] = dict(
            logits=compare(a[0], b[0]), prob_max_abs=float((torch.softmax(a[0], -1) - torch.softmax(b[0], -1)).abs().max()),
            kv_min_cos=min(compare(x, y)["cos"] for p, q in zip(a[1], b[1]) for x, y in zip(p, q)),
            kv_max_abs=max(compare(x, y)["max_abs"] for p, q in zip(a[1], b[1]) for x, y in zip(p, q)))
        g.routes = native_routes
        if args.model == "sdar" and batch * length <= 8192:
            rec["fused_fp32_vs_separate_fp32"] = fp32_parity(g, n)
        out[g.name] = rec
        print(g.name, json.dumps(rec, indent=1), flush=True)
        del g, kv, base
        free()
    return out


def cmd_storecheck(args, eng, gate, pt):
    """The one-launch K / V / FP8 store against the separate copies + FP8 pass, and the tile maps that the frozen
    selector picks from either FP8 key cache (layer by layer, on K rows that end a complete tile)."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate2j_kernels as kj
    from experiments import gate3_kernels as k3
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_18_screen import primal_plan
    from experiments.gate1_bvsa_selectors import prefix_budget
    out = {}
    for batch, length in args.geoms:
        assert length % 64 == 0
        g = Geom(eng, args.model, batch, length, gate, pt, tune=False,
                 chosen=dict(dense_varlen=args.s, fused_gate2h=args.s, dense_native=(args.s, None), fused_native=(args.s, None),
                             sparse=2, allkept=2))
        n = length + 32                                               # the next block's first selection reads [0, length)
        T, m0 = math.ceil(n / 64), length // 64
        parm, quota, cap, floor = primal_plan(prefix_budget(T, 1, .95), m0, g.NH)
        work, gen = k10.FloorWorkspace(g.U, T, 32, cap, T, "cuda"), g.full.gen
        bad, nan = dict(k=0, v=0, fp8=0, fp8_older_rows=0, keep_map=0, kept_tiles=0), dict(new_rows=0, older_rows=0)
        for l in range(g.L):
            g.f8[l].extend(g.K[l], length - 32)                       # Geom stops at the last complete tile
            new = torch.randn((batch, 32, 2 * g.NKV, 128), device="cuda", dtype=torch.bfloat16, generator=gen) * 4
            kn, vn = new[:, :, :g.NKV].contiguous(), new[:, :, g.NKV:]   # LLaDA-like: K packed, V a strided slice
            ka, va, fa = g.K[l].clone(), g.V[l].clone(), g.f8[l].buf.clone()
            view = lambda x: x.view(batch, g.NKV, x.shape[1], 128)[:, :, length - 32:length]
            view(ka).copy_(kn.transpose(1, 2))
            view(va).copy_(vn.transpose(1, 2))
            old = k10.FP8Keys(g.KV, fa.shape[1], 128, "cuda")
            old.buf, old.chan, old.filled = fa, g.f8[l].chan, length - 32
            _commit_op(old, ka, length - 32, length)()
            kj.kv_store(kn, vn, g.K[l], g.V[l], length - 32, g.f8[l], 32)
            maps = []
            for k, f in ((ka, fa), (g.K[l], g.f8[l].buf)):
                kk = k[:, :n]
                lm = k3.fast_lse(g.u32, kk, f, g.f8[l].chan, g.scale, m0, n, out=torch.empty((g.U, T, 32), device="cuda"))
                maps.append(k3.select_principled_fast(lm, range(m0, T), cap, g.U * quota, workspace=work, q=g.u32, k=kk,
                                                      form=parm.rank, tiles=T, mandatory_tiles=range(m0, T), batch=batch, bos=parm.bos,
                                                      scale=g.scale, units_per_kv=g.NH // g.NKV, floor=floor).clone())
            bad["k"] += int((ka != g.K[l]).sum())
            bad["v"] += int((va != g.V[l]).sum())
            one, two = fa.view(torch.uint8), g.f8[l].buf.view(torch.uint8)        # raw bytes: a NaN equals itself
            bad["fp8"] += int((one[:, length - 32:length] != two[:, length - 32:length]).sum())
            bad["fp8_older_rows"] += int((one[:, :length - 32] != two[:, :length - 32]).sum())
            nan["new_rows"] += int(torch.isnan(g.f8[l].buf[:, length - 32:length].float()).sum())
            nan["older_rows"] += int(torch.isnan(g.f8[l].buf[:, :length - 32].float()).sum())
            bad["keep_map"] += int((maps[0] != maps[1]).sum())
            bad["kept_tiles"] += int(maps[0].sum())
        out[g.name] = dict(mismatches={k: v for k, v in bad.items() if k != "kept_tiles"}, kept_tiles_compared=bad["kept_tiles"], fp8_nan=nan,
                           f8_filled=int(g.f8[0].filled), layers=g.L)
        print(g.name, out[g.name], flush=True)
        del g
        free()
    return out


def free():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("ablate", "parity", "storecheck"))
    ap.add_argument("--model", choices=("sdar", "llada"), required=True)
    ap.add_argument("--geoms", nargs="+", required=True, help="BxL, e.g. 8x32768")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--s", type=int, default=2, help="splits used by parity")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args(argv)
    args.geoms = [tuple(int(x) for x in g.split("x")) for g in args.geoms]
    os.umask(0o077)
    assert c.read(c.PROTOCOL).get("status") == "frozen"
    c.bind_gate2i("dev")
    c.checkpoint()
    c.lease_env()
    import torch
    from experiments import gate2i_e2e as e
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    from experiments.gate2j_timing import PowerTimer
    torch.set_grad_enabled(False)
    e.setup(c.STAGE1)
    eng, _ = e.load_engine(args.model)
    dst = c.STAGE1 / f"{args.cmd}_{args.model}_{args.tag}.json"
    with torch.inference_mode(), Gate() as gate, locked_clocks(c.LOCK_MHZ) as clk, PowerTimer(args.tag) as pt:
        res = dict(ablate=cmd_ablate, parity=cmd_parity, storecheck=cmd_storecheck)[args.cmd](args, eng, gate, pt)
    c.write_public(dst, c.scrub_paths(dict(gate="2J", stage=f"stage1_{args.cmd}", model=args.model, results=res, clock=clk,
                                           gap_ms=c.GAP_MS, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
                                           **c.git_identity())))
    print("wrote", c.rel(dst), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
