"""Gate 5 Stage 1A (D-106): locked-clock timing of SDAR-8B-Chat-b32 and LLaDA2.2-mini passes, before and after this gate.

    before   every pass of Gate 2J in its fastest variant for the geometry, and the Gate 3 selection kernels
    after    the same passes, and every kernel in them, on the native stack
    parity   one pass of each kind on both sides from the same cache and tokens, next to the rounding noise of the old path
    fp32     LLaDA only: how far the pass of either path is from the same pass in FP32, dense and at 95%, over many prompts
    live     whole decodes of exposed 32K prompts by the batched engine, against the GPU time of the same passes

``before`` and ``after`` use the synthetic cache, tokens and 95% tile maps of ``gate2j_e2e.Geom`` (same generators, so the same
numbers) and expert routes recorded from a dense pass, so both sides read the same bytes. Times are medians of short bursts at
the 1755 MHz lock (``gate2j_timing.PowerTimer``); graph captures and compilations are counted and must not change.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import gc
import math
import os
import sys
import time

from experiments import gate5_stage1a_common as c

BLOCK, D = c.BLOCK, c.D
KERNELS = c.REPO / "results/gate2j_fusion_opt_confirm_20261222/stage1_kernels/attempt001"
PROMPTS = c.REPO / "results/gate2k_paper_hardening_20261223/private/cohorts"
SKIP = .95
BURST, GAP = 15., .1                               # paced decodes: ms of passes, seconds of rest


@contextmanager
def session(tag):
    """GPU session inside the lease: ``(capture counter, clock record, burst timer)`` at the locked clock."""
    c.frozen_protocol()
    c.bind()
    c.checkpoint()
    c.lease_env()
    import torch
    from experiments.gate2j_timing import PowerTimer
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    torch.set_grad_enabled(False)
    with torch.inference_mode(), Gate() as gate, locked_clocks(c.LOCK_MHZ) as clk, PowerTimer(tag) as pt:
        yield gate, clk, pt


def engine(model):
    """The model as the earlier gates load it; the native stack uses the same weight tensors."""
    from experiments import gate2i_e2e as e
    e.setup(c.STUDY / "before")
    eng, _ = e.load_engine(model)
    if model == "llada":
        eng.route_mode = "native"
    return eng


def weights(model, eng, copy=False):
    """``copy``: the earlier code path goes on with untouched weights (comparisons)."""
    from experiments import gate5_stage1a_backbone as bb
    return bb.sdar_weights(eng.model, copy) if model == "sdar" else bb.llada_weights(eng)


def free():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def chosen(model, batch, length):
    """Kernel settings Gate 2J tuned for this geometry (None: tune now, with the same candidates)."""
    rec = c.read(KERNELS / f"ablate_{model}_final.json")["results"].get(f"{model}_{batch}x{length}")
    return {k: ast.literal_eval(v) if isinstance(v, str) else v for k, v in rec["chosen"].items()} if rec else None


def counters(graphs, jobs, seconds=.3):
    """What the GPU's own counters (NVML) say while a graph is replayed in a loop: percent of the data-sheet memory bandwidth in
    use, percent of the time that tensor cores work, and the gigabytes moved per replay. Taken apart from the timings, because a
    long loop may reach the power limit. ``jobs`` as in ``PowerTimer.time_jobs``."""
    import pynvml as nv
    import torch
    nv.nvmlInit()
    dev = nv.nvmlDeviceGetHandleByUUID(f"GPU-{torch.cuda.get_device_properties(0).uuid}")
    marks, got = [nv.nvmlGpmSampleAlloc() for _ in range(2)], nv.c_nvmlGpmMetricsGet_t()
    got.version, got.numMetrics, got.sample1, got.sample2 = nv.NVML_GPM_METRICS_GET_VERSION, 2, *marks
    got.metrics[0].metricId, got.metrics[1].metricId = nv.NVML_GPM_METRIC_DRAM_BW_UTIL, nv.NVML_GPM_METRIC_ANY_TENSOR_UTIL
    out, done = {}, [torch.cuda.Event() for _ in range(2)]
    for name, (key, setup) in jobs.items():
        graph, n = graphs[key][0], 0
        if setup is not None:
            setup()
        torch.cuda.synchronize()
        time.sleep(.1)
        t = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        some = max(1, int(.004 / (time.perf_counter() - t)))                   # replays per 4 ms; two such chunks are queued
        for i in range(4):
            [graph.replay() for _ in range(some)]
            done[i & 1].record()
            done[~i & 1].synchronize()
        nv.nvmlGpmSampleGet(dev, marks[0])
        t0, i = time.perf_counter(), 0
        while time.perf_counter() - t0 < seconds:
            [graph.replay() for _ in range(some)]
            done[i & 1].record()
            done[~i & 1].synchronize()
            i, n = i + 1, n + some
        nv.nvmlGpmSampleGet(dev, marks[1])
        wall = time.perf_counter() - t0
        torch.cuda.synchronize()
        nv.nvmlGpmMetricsGet(got)
        memory, tensor = got.metrics[0].value, got.metrics[1].value
        out[name] = dict(memory_pct=round(memory, 1), tensor_pct=round(tensor, 1), gb_per_replay=round(memory / 100 * 3350 * wall / n, 3))
    [nv.nvmlGpmSampleFree(m) for m in marks]
    return out


# ------------------------------------------------------------------------------------------------ before
BEFORE_STEPS = ("dense_0_before", "dense_1_native_attention", "dense_2_native_store", "dense_2_varlen_store", "commit_3_native_fp8",
                "commit_3_varlen_fp8", "fused_3_native_all", "fused_3_gqa_all", "fused_3_varlen_all", "held_0_before", "held_1_store",
                "refresh_0_before", "refresh_1_store", "allkept_0_before", "allkept_1_store")


def old_selection(g):
    """Gate 3's refresh chain, one closure per kernel, over all layers."""
    import torch
    from experiments import gate3_kernels as k3
    from experiments.gate1_18_screen import primal_plan
    from experiments.gate1_bvsa_selectors import prefix_budget
    must, B = range(g.m0, g.T), prefix_budget(g.T, 1, SKIP)
    parm, quota, cap, floor = primal_plan(B, g.m0, g.NH)
    lm = torch.empty((g.U, g.T, 32), device="cuda")
    work = g.full.k10.FloorWorkspace(g.U, g.T, 32, cap, g.T, "cuda")
    keys = [k[:, :g.length] for k in g.K]
    disc = lambda: [k3.fast_lse(g.u32, k, f.buf, f.chan, g.scale, g.m0, g.length, out=lm) for k, f in zip(keys, g.f8)][-1]
    disc()
    pick = lambda: [k3.select_principled_fast(lm, must, cap, g.NH * quota, workspace=work, q=g.u32, k=k, form=parm.rank, tiles=g.T, mandatory_tiles=must,
                                              batch=g.batch, bos=parm.bos, scale=g.scale, units_per_kv=g.NH // g.NKV, floor=floor) for k in keys][-1]
    maps = [x.keep for x in g.cons]
    return dict(disc=disc, rank_commit=pick, pack=lambda: [x.pack(m) for x, m in zip(g.cons, maps)][-1])


def cmd_before(args):
    from experiments import gate2i_e2e as e
    from experiments import gate2j_analyze as an
    from experiments import gate2j_e2e as j
    out = {}
    with session(f"before_{args.model}") as (gate, clk, pt):
        eng = engine(args.model)
        for batch, length in args.geoms:
            c.checkpoint()
            t0 = time.time()
            g = j.Geom(eng, args.model, batch, length, gate, pt, chosen=chosen(args.model, batch, length))
            ops = {k: g.step(j.STEP_OPS[k][0], j.STEP_OPS[k][1], **j.switches(j.STEP_OPS[k][2], g.f8)) for k in BEFORE_STEPS}
            ops.update({f"attn_{k}": g.attn_op(k) for k in ("dense0", "dense1", "fused0", "fused_gqa", "fused1", "held", "allkept")})
            ops.update(fp8_pass=g.fp8_op(), **old_selection(g))
            graphs = e.capture(ops)
            pt.scope = f"{g.name}|before"
            pt.time_jobs(graphs, {k: (k, None) for k in graphs}, args.rounds, 4, gate, seed=length + batch)
            st = pt.stats()
            ms = {k: v["ms"] for k, v in st.items()}
            best = {k: min(v, key=ms.get) for k, v in dict(
                dense=[x for x in ms if x.startswith("dense_")], commit=[x for x in ms if x.startswith("commit_")],
                fused=[x for x in ms if x.startswith("fused_")], held=[x for x in ms if x.startswith("held_")],
                refresh=[x for x in ms if x.startswith("refresh_")], allkept=[x for x in ms if x.startswith("allkept_")],
                attn_dense=["attn_dense0", "attn_dense1"], attn_fused=["attn_fused0", "attn_fused_gqa", "attn_fused1"]).items()}
            out[g.name] = dict(steps={k: ms[v] for k, v in best.items()}, best=best, stats=st, layers=g.L, chosen={k: str(v) for k, v in g.chosen.items()},
                               seconds=round(time.time() - t0, 1))
            show(g.name, out[g.name]["steps"], ms, g.L, ("attn_held", "attn_allkept", "disc", "rank_commit", "pack", "fp8_pass"))
            del g, graphs, ops
            free()
            save(args, out, clk)
    return out


def show(name, steps, ms, layers, parts):
    print(name, " ".join(f"{k} {v:.3f}" for k, v in steps.items()), "ms |", " ".join(f"{k} {1e3 * ms[k] / layers:.1f}" for k in parts if k in ms),
          "us/layer", flush=True)


def save(args, results, clk):
    c.write_timed(c.STUDY / "bench" / f"{args.cmd}_{args.model}_{args.tag}.json", clk, stage=args.cmd, model=args.model, results=results, gap_ms=150)


# ------------------------------------------------------------------------------------------------ after
class Native:
    """The native stack on the synthetic state of ``gate2j_e2e.Geom``. ``ops``: closure per pass and per kernel over all
    layers; ``setup[pass]`` loads that pass's tables (untimed)."""

    def __init__(self, w, model, batch, length, *, skip=SKIP, components=True):
        import torch
        from experiments import gate1_18_e2e as g18e
        from experiments import gate3_e2e_suite as es
        from experiments import gate5_stage1a_backbone as bb
        from experiments.gate5_stage1a_parity import pack_lists
        s = es.Layerset(model, batch, length + 32)
        self.batch, self.length, self.L, self.name = batch, length, s.L, f"{model}_{batch}x{length}"
        self.st = st = bb.Stack(w, batch, length + 32, s.K, s.V, steps=batch, commits=batch, keep=1.2 * (1 - skip))
        g, B, T, m0 = s.gen, batch, bb.tiles_of(length), bb.tiles_of(length) - 1
        q = torch.randn((B, 32, s.NH, 128), device="cuda", dtype=torch.bfloat16, generator=g) * 3
        torch.randn((B, 64, s.NH, 128), device="cuda", dtype=torch.bfloat16, generator=g)       # keeps the generator in step with Geom
        self.q = q.permute(0, 2, 1, 3).reshape(s.KV, 128, D)
        vocab = 120000 if model == "llada" else 150000
        ids = torch.randint(1000, vocab, (B, 32), device="cuda", generator=g)
        nxt = torch.randint(1000, vocab, (B, 32), device="cuda", generator=g)
        for l in range(st.L):
            for i in range(B):
                st.key_copy(l, i, 64 * m0, length)
        self.budget = bb.tile_budget(length, m0, skip)
        case = type("Case", (), dict(NKV=s.NKV, KV=s.KV, B=B, L=length))
        maps = g18e.synthetic_maps(s.U, T, m0, st.L, self.budget, torch.Generator().manual_seed(29))
        for l in range(st.L):
            self.put(l, pack_lists(case, maps[l].cpu()))
        self.tiles = dict(kept_per_layer=sum(int(x.sum()) for x in maps) / st.L, read_per_layer=sum(int(x.view(s.KV, 4, T).any(1).sum()) for x in maps) / st.L)
        full = pack_lists(case, torch.ones(s.U, T, dtype=torch.bool))
        i32 = dict(dtype=torch.int32, device="cuda")
        pad = lambda x: torch.nn.functional.pad(x, (0, st.tcap - x.shape[1]))
        self.full = pad(full[2]), None, self.grow(full[0], full[1])
        self.scratch = torch.zeros(st.groups, st.tcap, **i32), torch.zeros(st.groups, 2, **i32), tuple(torch.zeros_like(x) for x in st.table_of[0])
        live, clean = [length - 32] * B, [length - 32] * B
        self.setup = dict(
            dense=lambda: (st.ids[:32 * B].copy_(ids.view(-1)), st.set_rows(live)),
            sparse=lambda: (st.ids[:32 * B].copy_(ids.view(-1)), st.set_rows(live, budget=self.budget)),
            commit=lambda **kw: (st.ids[:32 * B].copy_(ids.view(-1)), st.set_rows((), clean, **kw)),
            fused=lambda **kw: (st.ids[:32 * B].copy_(nxt.view(-1)), st.ids[32 * B:64 * B].copy_(ids.view(-1)), st.set_rows([length] * B, clean, **kw)))
        self.passes = dict(dense=("dense", lambda: st.run(B)), commit=("commit", lambda: st.run(0, B)), fused=("fused", lambda: st.run(B, B)),
                           held=("sparse", lambda: st.run(B, mode=1)), refresh=("sparse", self.refresh), allkept=("sparse", self.allkept))
        self.routes = {}
        if model == "llada":                                                    # experts of a dense and of a fused pass
            for kind in ("dense", "fused"):
                self.setup[kind]()
                self.routes[kind] = self.record(self.passes[kind][1])
        self.parts = self.components(model) if components else {}

    def grow(self, segs, span):
        """Host tables cover this pass's rows; the stack's own cover live and clean rows."""
        import torch
        st = self.st
        a, b = (torch.zeros_like(x) for x in st.table_of[0])
        a[:, :segs.shape[1]], b[:span.shape[0]] = segs, span
        return a, b

    def put(self, l, table):
        segs, span, lists = table
        st = self.st
        st.lists[l][:lists.shape[0], :lists.shape[1]] = lists
        for dst, src in zip(st.table_of[l], self.grow(segs, span)):
            dst.copy_(src)

    def swapped(self, other, fn):
        """Run ``fn`` with the tile lists and tables of every layer replaced (the graph records the pointers in use)."""
        st = self.st
        own = st.lists, st.count, st.table_of
        st.lists, st.count, st.table_of = ([x] * self.L for x in other)
        try:
            fn()
        finally:
            st.lists, st.count, st.table_of = own

    def refresh(self):
        """A pass that selects into scratch tables and reads the synthetic map: refresh and held steps differ only in the selection."""
        st, inner = self.st, self.st.select
        st.select = lambda l, nb: self.swapped(self.scratch, lambda: inner(l, nb))
        try:
            st.run(self.batch, mode=1, select=True)
        finally:
            del st.select

    def allkept(self):
        self.swapped(self.full, lambda: self.st.run(self.batch, mode=1))

    def record(self, run):
        st, inner, got = self.st, self.st.call, []

        def spy(name, *a):
            inner(name, *a)
            if name == "g5_experts":
                got.append(st.tid.clone())
        st.call = spy
        try:
            run()
        finally:
            st.call = inner
        return [None] + got

    def components(self, model):
        """``name -> (tables, closure)``; every closure runs its kernel once per layer."""
        st, B, L = self.st, self.batch, self.L
        y, R = st.w.layers, 32 * B

        def each(fn):
            def run():
                for l in range(L):
                    fn(l)
            return run
        out = dict(
            attn_dense=("dense", each(lambda l: st.attend(l, B, st.table_last, 0, early=True))),
            attn_held=("sparse", each(lambda l: st.attend(l, B, st.table_of[l], 1, early=True))),
            attn_allkept=("sparse", lambda: self.swapped(self.full, each(lambda l: st.attend(l, B, st.table_of[l], 1, early=True)))),
            attn_fused=("fused", each(lambda l: st.attend(l, 2 * B, st.table_last if l == L - 1 else st.table_all, 0, early=True))),
            select=("sparse", lambda: self.swapped(self.scratch, each(lambda l: st.select(l, B)))),
            disc=("sparse", lambda: self.swapped(self.scratch, each(lambda l: st.select(l, B, scan_only=True)))),
            qkv_store=("dense", each(lambda l: st.project(l, B))), qkv_store_fp8=("commit", each(lambda l: st.project(l, B, only=2))),
            o_proj=("dense", each(lambda l: st.output(l, B))),
            mlp=("dense", each(lambda l: st.mlp(l, B))), head=("dense", lambda: st.head(R)))
        if model == "sdar":
            out["mlp_up"] = ("dense", each(lambda l: st.gemm(2, st.x, y[l].w13, st.act, R, y[l].w2.shape[-1], sum=st.sq)))
        else:
            for part, name in (("router", "g5_route"), ("experts", "g5_experts")):
                out[part] = ("dense", self.only(out["mlp"][1], name))
        return out

    def only(self, whole, kernel):
        """The launches of ``whole`` that run ``kernel``."""
        def run():
            st, inner = self.st, self.st.call
            st.call = lambda name, *a: inner(name, *a) if name == kernel else None
            try:
                whole()
            finally:
                st.call = inner
        return run

    def graphs(self, names=None):
        """Captured graphs and timing jobs of the passes and components."""
        import torch
        graphs, jobs = {}, {}
        for name, (tables, fn) in {**self.passes, **self.parts}.items():
            if names and name not in names:
                continue
            self.setup[tables]()
            if self.routes:
                self.st.fixed = self.routes["fused" if tables == "fused" else "dense"]
            if name.startswith("attn"):
                self.st.q[0][:self.q.shape[0]] = self.q
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            graphs[name] = (g, None)
            jobs[name] = (name, self.setup[tables])
            if name in ("commit", "fused"):                                     # the same graph as dense decoding uses it: no FP8 keys
                jobs[f"{name}_plain"] = (name, lambda load=self.setup[tables]: load(fp8=False))
        self.st.fixed = None
        return graphs, jobs


def cmd_after(args):
    out = {}
    with session(f"after_{args.model}") as (gate, clk, pt):
        w = weights(args.model, engine(args.model))
        for batch, length in args.geoms:
            c.checkpoint()
            t0 = time.time()
            n = Native(w, args.model, batch, length)
            graphs, jobs = n.graphs(args.only)
            pt.scope = f"{n.name}|after"
            pt.time_jobs(graphs, jobs, args.rounds, 4, gate, seed=length + batch)
            used = counters(graphs, {k: v for k, v in jobs.items() if k in n.passes or k.startswith("attn")})
            n.st.check()
            st = pt.stats()
            ms = {k: v["ms"] for k, v in st.items()}
            experts = [r.unique().numel() for r in n.routes["dense"][1:]] if n.routes else None
            out[n.name] = dict(steps={k: ms[k] for k in (*n.passes, "commit_plain", "fused_plain") if k in ms}, stats=st, layers=n.L, budget=n.budget, tiles=n.tiles, experts_per_layer=experts,
                               counters=used, launches=launches(n), seconds=round(time.time() - t0, 1))
            show(n.name, out[n.name]["steps"], ms, n.L, n.parts)
            print("  memory / tensor cores in use, %:", " ".join(f"{k} {v['memory_pct']:.0f}/{v['tensor_pct']:.0f}" for k, v in used.items()), flush=True)
            del n, graphs, jobs
            free()
            save(args, out, clk)
    return out


def launches(n):
    """Kernel launches of every pass."""
    out, st = {}, n.st
    for name, (tables, fn) in n.passes.items():
        count, inner = [0], st.call

        def spy(kernel, *a):
            count[0] += 1
            inner(kernel, *a)
        n.setup[tables]()
        st.call = spy
        try:
            fn()
        finally:
            st.call = inner
        out[name] = count[0]
    return out


# ------------------------------------------------------------------------------------------------ parity of whole passes
def cmd_parity(args):
    """The same real state on both sides: exposed 32K prompts cut to ``length``, prefilled by the old path."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_8_kernels as k8
    from experiments import gate2h_kernels as kh
    from experiments import gate2j_steps as sj
    from experiments import gate3_kernels as k3
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate5_stage1a_parity import compare
    out = {}
    with session(f"parity_{args.model}") as (gate, clk, pt):
        eng = engine(args.model)
        w = weights(args.model, eng, copy=True)
        s = c.SHAPE[args.model]
        for batch, length in args.geoms:
            prompts = c.read(PROMPTS / f"live32k.{args.model}.json")[:batch]
            ids = torch.tensor([p[-length:] for p in prompts], device="cuda")
            P, KV, cap, scale = length - 64, batch * s["NKV"], length + 64, D ** -.5
            new = lambda: [torch.zeros((KV, cap, D), dtype=torch.bfloat16, device="cuda") for _ in range(s["L"])]
            K, V = new(), new()

            def old_pass(b, n, tokens, *, kind="dense", K=K, V=V):
                """One pass of the Gate 2J path whose last token is ``n - 1``."""
                rows = tokens.shape[1]
                if kind == "fused":
                    op = kh.FusedCommitStep0Attn(b * s["NH"], b * s["NKV"], n, 2, scale, "cuda")
                    at = lambda l, q, k, v: op(q, k[:, :n], v[:, :n])
                elif kind == "sparse":                                              # selection and sparse attention of the frozen path
                    T, m0 = bb.tiles_of(n), (n - 32) // 64
                    must, budget = range(m0, T), bb.tile_budget(n, m0, SKIP)
                    head = bb.head_cap(budget, m0)
                    f8 = [k10.FP8Keys(b * s["NKV"], cap, D, "cuda").extend(k, 64 * m0) for k in K]
                    op, work = k8.FoldedSparse(b * s["NH"], T, 1, scale, "cuda", bos=True), k10.FloorWorkspace(b * s["NH"], T, 32, head, T, "cuda")

                    def at(l, q, k, v):
                        k, v = k[:, :n], v[:, :n]
                        op.pack(k3.select_principled_fast(k3.fast_lse(q, k, f8[l].buf, f8[l].chan, scale, m0, n), must, head, s["NH"] * budget, workspace=work,
                                                          q=q, k=k, form="r1_geo_row", tiles=T, mandatory_tiles=must, batch=b, bos=True, scale=scale, units_per_kv=4, floor=0))
                        return op(q, k, v)
                else:
                    op = k8.SplitDenseFused(b * s["NH"], b * s["NKV"], n, 2, scale, "cuda")
                    at = lambda l, q, k, v: op(q, k[:, :n], v[:, :n])
                assert rows == (64 if kind == "fused" else 32)
                return sj.make_step(args.model, eng, b, n, K, V, at, kind="dense" if kind == "sparse" else kind, native=False, ids=tokens)[0]()
            for p in range(0, P, 32):
                old_pass(batch, p + 32, ids[:, p:p + 32], kind="commit")
            K0, V0 = [k.clone() for k in K], [v.clone() for v in V]
            rec = {}
            # prefill of the native path, against the old one
            fill = bb.Stack(w, batch, cap, steps=0, commits=32, sparse=False, stride=128)
            for i in range(batch):
                fill.prefill(i, ids[i, :P].tolist())
            rec["prefill"] = dict(k_min_cos=min(compare(a[:, :P], b[:, :P])["cos"] for a, b in zip(fill.K, K)),
                                  v_min_cos=min(compare(a[:, :P], b[:, :P])["cos"] for a, b in zip(fill.V, V)))
            del fill
            free()
            st = bb.Stack(w, batch, cap, K, V, steps=batch, commits=batch)
            st.logits = torch.zeros((batch * 32, s["VOCAB"]), dtype=torch.bfloat16, device="cuda")
            for l in range(st.L):
                for i in range(batch):
                    st.key_copy(l, i, 64 * bb.optional_tiles(P), P)
            block, nxt = ids[:, P:P + 32], ids[:, P + 32:P + 64]

            def native(steps, commits, tokens, **kw):
                st.ids[:tokens.numel()].copy_(tokens.reshape(-1))
                budget = kw.pop("budget", None)
                st.set_rows(steps, commits, budget=budget)
                st.run(len(steps), len(commits), **kw)
                return st.logits[:32 * len(steps)].clone()

            def restore():
                for a, b in zip(K + V, K0 + V0):
                    a.copy_(b)

            def other_shape(ref, kind="dense"):
                """Rounding of the old path: every request again at another batch size (alone, or twice if it was alone)."""
                if batch == 1:
                    k, v = ([torch.cat((x, x)) for x in y] for y in (K0, V0))
                    return logit_diff(old_pass(2, P + 32, block.expand(2, -1), kind=kind, K=k, V=v).reshape(64, -1)[:32], ref)
                rows = []
                for i in range(batch):
                    k, v = ([x[i * s["NKV"]:(i + 1) * s["NKV"]].clone() for x in y] for y in (K0, V0))
                    rows.append(old_pass(1, P + 32, block[i:i + 1], kind=kind, K=k, V=v).reshape(32, -1).clone())
                return logit_diff(torch.cat(rows), ref)
            ref = old_pass(batch, P + 32, block).reshape(batch * 32, -1).clone()
            restore()
            rec["dense"] = dict(native=logit_diff(native([P] * batch, (), block), ref), old_path_other_batch_shape=other_shape(ref))
            restore()
            old_pass(batch, P + 32, block, kind="commit")
            ref = old_pass(batch, P + 64, nxt).reshape(batch * 32, -1).clone()
            restore()
            fused = old_pass(batch, P + 64, torch.cat((block, nxt), 1), kind="fused").reshape(batch * 32, -1).clone()
            restore()
            rec["fused"] = dict(native=logit_diff(native([P + 32] * batch, [P] * batch, torch.cat((nxt, block))), ref),
                                old_path_fused=logit_diff(fused, ref))
            restore()
            m0 = bb.optional_tiles(P)
            ref = native([P] * batch, (), block)
            full = native([P] * batch, (), block, mode=1, select=True, budget=m0)
            held = native([P] * batch, (), block, mode=1, budget=m0)
            rec["refresh_all_kept"] = logit_diff(full, ref)
            rec["held_equals_refresh"] = bool(torch.equal(full, held))
            b = bb.tile_budget(P + 32, m0, SKIP)
            full = native([P] * batch, (), block, mode=1, select=True, budget=b)
            rec["refresh_95"] = dict(logit_diff(full, ref), held_equal=bool(torch.equal(full, native([P] * batch, (), block, mode=1, budget=b))),
                                     tiles_kept=int(st.count[0].sum()), budget=b)
            restore()
            old = old_pass(batch, P + 32, block, kind="sparse").reshape(batch * 32, -1).clone()
            rec["refresh_95_against_old_path"] = dict(native=logit_diff(full, old), old_path_other_batch_shape=other_shape(old, "sparse"))
            restore()
            def every():
                return (native([P] * batch, (), block), native([P] * batch, (), block, mode=1, select=True, budget=b), native([P] * batch, (), block, mode=1, budget=b),
                        native([P + 32] * batch, [P] * batch, torch.cat((nxt, block))))
            overlapped = every()
            st.call("g5_overlap", 0)
            alone = every()                                                         # one launch after the other
            st.call("g5_overlap", 1)
            rec["same_bits_without_overlap"] = all(torch.equal(x, y) for x, y in zip(overlapped, alone))
            st.check()
            rec["ok"] = min(rec["dense"]["native"]["cos"], rec["fused"]["native"]["cos"]) >= .999 and rec["held_equals_refresh"] and rec["same_bits_without_overlap"]
            out[f"{args.model}_{batch}x{length}"] = rec
            print(batch, length, rec, flush=True)
            del st, K, V, K0, V0
            free()
        save(args, out, clk)
    return out


def cmd_fp32(args):
    """LLaDA picks 8 of 256 experts per token by near-ties, so two correct BF16 passes can differ visibly. The yardstick is the
    same pass in FP32 (experts in BF16) from the same cache, and that pass again with 0.2% noise on its input. ``--geoms``:
    PROMPTSxLENGTH, the block starts at ``LENGTH - 64``."""
    from statistics import median
    import torch
    import torch.nn.functional as F
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_8_kernels as k8
    from experiments import gate2j_steps as sj
    from experiments import gate3_kernels as k3
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate1_10_batched_e2e import rms, rope
    assert args.model == "llada", "SDAR has the other batch shape of the old path as its yardstick"
    NH, NKV, L, H, VOCAB = (c.SHAPE["llada"][k] for k in ("NH", "NKV", "L", "H", "VOCAB"))
    scale, states = D ** -.5, []

    def distance(a, b):
        row = F.cosine_similarity(a.double(), b.double(), dim=-1)
        return dict(all=1 - float(F.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0)), median_row=1 - float(row.median()), worst_row=1 - float(row.min()),
                    argmax_differs=int((a.argmax(-1) != b.argmax(-1)).sum()))
    with session("fp32_llada") as (gate, clk, pt):
        eng = engine("llada")
        w = weights("llada", eng, copy=True)
        prompts = c.read(PROMPTS / "live32k.llada.json")
        for i, length in ((i, length) for n, length in args.geoms for i in range(n)):
            ids, P = torch.tensor([prompts[i][-length:]], device="cuda"), length - 64
            n, m0, T = P + 32, P // 64, bb.tiles_of(P + 32)
            K, V = ([torch.zeros((NKV, length + 64, D), dtype=torch.bfloat16, device="cuda") for _ in range(L)] for _ in range(2))
            dense = lambda end: (lambda op: lambda l, q, k, v: op(q, k[:, :end], v[:, :end]))(k8.SplitDenseFused(NH, NKV, end, 2, scale, "cuda"))
            old = lambda at, a, b, kind: sj.make_step("llada", eng, 1, b, K, V, at, kind=kind, native=False, ids=ids[:, a:b])[0]()
            for a in range(0, P, 32):
                old(dense(a + 32), a, a + 32, "commit")
            K0, V0 = [k.clone() for k in K], [v.clone() for v in V]
            budget = bb.tile_budget(n, m0, SKIP)
            cap = bb.head_cap(budget, m0)
            f8, work = [k10.FP8Keys(NKV, length + 64, D, "cuda").extend(k, 64 * m0) for k in K], k10.FloorWorkspace(NH, T, 32, cap, T, "cuda")

            def pick(l, q, k):
                return k3.select_principled_fast(k3.fast_lse(q, k, f8[l].buf, f8[l].chan, scale, m0, n), range(m0, T), cap, NH * budget, workspace=work, q=q, k=k,
                                                 form="r1_geo_row", tiles=T, mandatory_tiles=range(m0, T), batch=1, bos=True, scale=scale, units_per_kv=4, floor=0)

            def sparse():
                op = k8.FoldedSparse(NH, T, 1, scale, "cuda", bos=True)

                def at(l, q, k, v):
                    op.pack(pick(l, q, k[:, :n]))
                    return op(q, k[:, :n], v[:, :n])
                return at

            def exact(sparse, noise=0.):
                up, gen = lambda t: t.float(), torch.Generator("cuda").manual_seed(i)
                cos, sin = map(up, eng.cos_sin(P, 32))
                x = up(eng.embed[ids[0, P:n]])
                x = x * (1 + noise * torch.randn(x.shape, device="cuda", generator=gen))
                for l in range(L):
                    y = {k: up(t) for k, t in eng.L[l].items() if k != "bias"}
                    z = (rms(x, y["input_layernorm.weight"]) @ y["attention.query_key_value.weight"].T).view(1, 32, NH + 2 * NKV, D)
                    q = rope(rms(z[:, :, :NH], y["attention.query_layernorm.weight"]), cos, sin)[0].transpose(0, 1)
                    k = torch.cat((up(K0[l][:, :P]), rope(rms(z[:, :, NH:NH + NKV], y["attention.key_layernorm.weight"]), cos, sin)[0].transpose(0, 1)), 1)
                    v = torch.cat((up(V0[l][:, :P]), z[0, :, NH + NKV:].transpose(0, 1)), 1)
                    score = q @ k.repeat_interleave(4, 0).transpose(1, 2) * scale
                    if sparse:
                        see = pick(l, q.bfloat16().contiguous(), k.bfloat16().contiguous()).bool().repeat_interleave(64, 1)[:, :n].clone()
                        see[:, 0] = True
                        score = score.masked_fill(~see[:, None], -math.inf)
                    x = x + (torch.softmax(score, -1) @ v.repeat_interleave(4, 0)).transpose(0, 1).reshape(32, H) @ y["attention.dense.weight"].T
                    h = rms(x, y["post_attention_layernorm.weight"])
                    a, b = ("w13", "w2") if l == 0 else ("sw13", "sw2")
                    g, u = (h @ y[a].T).chunk(2, -1)
                    add = (F.silu(g) * u) @ y[b].T
                    if l:
                        tid, weight = sj.router(eng, l, h)
                        add = add + eng.fused_experts(h.bfloat16(), eng.w1[l], eng.w2[l], weight, tid)
                    x = x + add
                return rms(x, up(eng.norm)) @ up(eng.lm).T

            def native(mode):
                st = bb.Stack(w, 1, length + 64, [k.clone() for k in K0], [v.clone() for v in V0], steps=1, commits=0)
                st.logits = torch.zeros((32, VOCAB), dtype=torch.bfloat16, device="cuda")
                for l in range(L):
                    st.key_copy(l, 0, 64 * m0, P)
                st.ids[:32].copy_(ids[0, P:n])
                st.set_rows([P], (), budget=budget if mode else None)            # (a budget leaves the tables of dense passes empty)
                st.run(1, mode=mode, select=bool(mode))
                st.check()
                return st.logits[:32]
            rec = dict(item=i, length=length, optional_tiles=m0)
            for mode, name in enumerate(("dense", "skip95")):
                ref = exact(mode)
                rec[name] = {k: distance(x, ref) for k, x in dict(native=native(mode), old_path=old(sparse() if mode else dense(n), P, n, "dense"), fp32_with_input_noise=exact(mode, 2e-3)).items()}
            states.append(rec)
            print(i, length, {k: {a: f"{b['all']:.5f}" for a, b in rec[k].items()} for k in ("dense", "skip95")}, flush=True)
            del K, V, K0, V0, f8, work
            free()
        mid = {k: {a: {f: median(r[k][a][f] for r in states) for f in ("all", "median_row", "worst_row", "argmax_differs")} for a in states[0][k]} for k in ("dense", "skip95")}
        print("median distance to FP32 (1 - cosine)", {k: {a: f"{x['all']:.5f}" for a, x in v.items()} for k, v in mid.items()}, flush=True)
        save(args, dict(states=states, median=mid), clk)
    return mid


def logit_diff(a, b):
    """Agreement of two logit blocks ``[rows, vocabulary]``."""
    import torch
    a, b = a.float(), b.float()
    cos = float(torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0))
    p, q = torch.softmax(a, -1), torch.softmax(b, -1)
    each = [float(torch.nn.functional.cosine_similarity(x.double().flatten(), y.double().flatten(), dim=0)) for x, y in zip(a.split(32), b.split(32))]
    return dict(cos=cos, cos_of_each_block=each, max_abs=float((a - b).abs().max()), argmax_agree=float((a.argmax(-1) == b.argmax(-1)).float().mean()),
                top1_prob_max_abs=float((p.amax(-1) - q.amax(-1)).abs().max()))


# ------------------------------------------------------------------------------------------------ live decoding
def cmd_live(args):
    """Whole decodes of exposed prompts: wall time against the GPU time of the same passes, and dense against Stable-dLLM.
    A continuous decode of several requests draws 700 W, and the clock falls below the lock, most of all for dense. So every
    decode also runs ``paced``, with GAP seconds of rest after every BURST ms of passes, which keeps the clock (see ``live_summary``)."""
    import torch
    from experiments import gate5_stage1a_engine as en

    class Timed(en.Engine):
        gpu, kinds, paced, busy, rested = 0., None, False, 0., 0.

        def execute(self, variant, n):
            if self.paced and self.busy > BURST:                                    # (the previous pass is over: see below)
                t0 = time.perf_counter()
                time.sleep(GAP)
                self.rested, self.busy = self.rested + time.perf_counter() - t0, 0.
            graph = self.cache[self.graph_key(variant, n)]
            a, b = self.events
            a.record()
            graph.replay()
            b.record()
            torch.cuda.synchronize()
            ms = a.elapsed_time(b)
            self.gpu, self.busy = self.gpu + ms, self.busy + ms
            key = (*variant, n)
            k = self.kinds.setdefault(key, [0, 0.])
            k[0], k[1] = k[0] + 1, k[1] + ms
    out = {}
    with session(f"live_{args.model}") as (gate, clk, pt):
        w = weights(args.model, engine(args.model))
        prompts = c.read(PROMPTS / f"live32k.{args.model}.json")
        for batch, length in args.geoms:
            e = Timed(w, batch, length + args.tokens, keep=.1)
            e.events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            groups = [prompts[i:i + batch] for i in range(0, min(len(prompts), args.groups * batch) // batch * batch, batch)]
            arms, runs = [en.Dense(), en.Stable("a4b:c2:r4", SKIP), en.Stable("fix@95", SKIP)], []
            for a in arms:
                e.use(a)
            for gi, group in enumerate(groups):
                reqs = [en.Request(f"{gi}:{i}", p[-length:], args.tokens) for i, p in enumerate(group)]
                for rep in range(args.repeats + 1):
                    for a in arms if rep % 2 else arms[::-1]:
                        e.gpu, e.kinds, e.paced, e.busy, e.rested = 0., {}, bool(rep % 2), 0., 0.
                        if e.paced:
                            time.sleep(1.)                         # the clock recovers from the decode before
                        for q in reqs:
                            q.reset()
                        before, w0 = gate.snapshot(), time.monotonic()
                        r = e.run(reqs, a)
                        clkw = pt.clock_window(w0, time.monotonic())
                        assert gate.snapshot() == before, "graph capture inside a timed decode"
                        steps, wall = sum(sum(q.calls) for q in reqs), 1e3 * (r["seconds"] - e.rested)
                        if rep:                                    # the first round fills the caches
                            runs.append(dict(arm=a.name, group=gi, paced=e.paced, wall_ms=wall, gpu_ms=e.gpu, live_over_gpu=wall / e.gpu, passes=r["passes"],
                                             steps=steps, blocks=sum(len(q.calls) for q in reqs), new_tokens=sum(len(q.tokens) for q in reqs),
                                             kinds={str(k): v for k, v in e.kinds.items()}, min_mhz=int(clkw[:, 1].min()), max_power_w=float(clkw[:, 3].max() / 1e3)))
            name = f"{args.model}_{batch}x{length}"
            out[name] = dict(runs=runs, summary=live_summary(runs), observed=observe(e, reqs, arms[1]))
            print(name, out[name]["summary"], out[name]["observed"], flush=True)
            del e, arms, a                                      # an arm holds its engine: without this the next one finds no memory
            free()
            save(args, out, clk)
    return out


def observe(e, reqs, arm):
    """One more decode of the same prompts, not timed, with a look at the tile lists after every selection. ``tiles_read_per_tile_kept``:
    tiles that a KV head reads per tile that one of its four query heads keeps (1/4 = all heads agree, 1 = no overlap)."""
    import torch
    from experiments.gate5_stage1a_backbone import SELECT
    st, run, read, kept = e.stack, e.execute, 0, 0

    def execute(variant, n):
        nonlocal read, kept
        run(variant, n)
        if variant[1]:
            count = torch.stack(st.count)[:, :st.steps * st.NKV].long()
            rows = [x for x in st.rb[:st.steps].tolist() for _ in range(st.NKV)]
            for g, x in enumerate(rows):
                if x[3] & SELECT:
                    read += int(count[:, g, 0].sum()) - (-(-x[2] // 64) - x[4]) * st.L
                    kept += int(count[:, g, 1].sum())
    e.execute = execute
    try:
        for q in reqs:
            q.reset()
        e.run(reqs, arm)
    finally:
        del e.execute
    return dict(tiles_read_per_tile_kept=round(read / kept, 4) if kept else None)


def live_summary(runs):
    """Per arm: decodes at the locked clock = device time of the paced decode + host time of the continuous one (waking up after a rest
    takes the host longer). ``continuous``: the continuous decodes as they were."""
    from statistics import mean
    by, plain = {}, {}
    for p in runs:
        if p["paced"]:
            host = [r["wall_ms"] - r["gpu_ms"] for r in runs if not r["paced"] and (r["arm"], r["group"], r["steps"]) == (p["arm"], p["group"], p["steps"])]
            wall = p["gpu_ms"] + mean(host)
            by.setdefault(p["arm"], []).append(dict(p, wall_ms=wall, live_over_gpu=wall / p["gpu_ms"]))
        else:
            plain.setdefault(p["arm"], []).append(p)
    ms = lambda v: sum(r["wall_ms"] for r in v) / sum(r["steps"] for r in v)

    def summary(by):
        dense = by["native_dense"]
        return {a: dict(ms_per_request_step=round(ms(v), 4), live_over_gpu=round(mean(r["live_over_gpu"] for r in v), 4), steps_per_block=round(
            sum(r["steps"] for r in v) / sum(r["blocks"] for r in v), 2), wall_ms=round(mean(r["wall_ms"] for r in v), 1), speedup_wall=round(
                sum(r["wall_ms"] for r in dense) / sum(r["wall_ms"] for r in v), 3), speedup_per_step=round(ms(dense) / ms(v), 3), min_mhz=min(r["min_mhz"] for r in v))
                for a, v in by.items()}
    a, b = summary(by), summary(plain)
    return {k: dict(v, continuous=b[k]) for k, v in a.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("before", "after", "parity", "fp32", "live"))
    ap.add_argument("--model", choices=("sdar", "llada"), required=True)
    ap.add_argument("--geoms", nargs="+", default=None, help="BATCHxLENGTH")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--tag", default="r0")
    args = ap.parse_args(argv)
    args.geoms = [tuple(map(int, g.split("x"))) for g in args.geoms] if args.geoms else list(c.CELLS[args.model])
    os.umask(0o077)
    c.sealed_guard(args.tag, *(argv or sys.argv[1:]))
    dict(before=cmd_before, after=cmd_after, parity=cmd_parity, fp32=cmd_fp32, live=cmd_live)[args.cmd](args)
    c.finish_timed()
    print("done", args.cmd, args.model, args.tag, f"lease {c.lease_hours():.3f} h", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
