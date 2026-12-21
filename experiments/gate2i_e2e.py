"""Gate 2I (D-092) locked-clock 1755 MHz H100 bench: Stage 1 (predicated-kernel parity and step scaling) and Stage 4
(end-to-end decode latency from recorded Stage 3 trajectories).

* ``parity``  GPU exactness of the device-predicated chain against the frozen kernels, on random and planted inputs and
  random activity: keep maps, FA4 lists, untouched inactive requests, drift statistic, running key statistics.
* ``stage1``  CUDA-graphed primitives and the full model step as a function of how many KV heads fire.
* ``stage4``  the same graphs plus activity patterns replayed from the Stage 3 refresh traces: a drift step is timed on
  recorded per-layer / per-KV-head patterns (batched requests get independent items at the same call index), so no
  latency is interpolated. ``W`` = decode time after prefill at fixed context length, composed from exact call counts.

Consumers always read one fixed 95%-sparse map per layer, so every sparse arm carries the same attention load and arms
differ only in refresh work. Every timed op is a captured CUDA graph; ``Gate`` asserts zero captures inside timing.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2i_common as c  # noqa: E402

GEOMS = {
    "stage1": {"sdar": [(1, 32768), (4, 32768), (8, 32768)], "llada": [(8, 32768), (4, 131072)],
               "dg": [(1, 65536), (1, 131072)]},
    "stage4": {"sdar": [(1, 32768), (4, 32768), (8, 32768), (4, 65536)],
               "llada": [(4, 32768), (8, 32768), (8, 65536), (4, 131072)], "dg": [(1, 32768), (1, 98304), (1, 131072)]},
}
DENSE_SPLITS, FOLD_SPLITS = (1, 2, 4, 8, 16, 32), (1, 2, 4, 8)


# ================================================================================================ timing
def med(x):
    import numpy as np
    return float(np.median(np.asarray(x)))


def capture(ops):
    """Two eager warm-ups, one capture, one replay per op."""
    import torch
    graphs = {}
    for key, op in ops.items():
        for _ in range(2):
            op()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            res = op()
        g.replay()
        torch.cuda.synchronize()
        graphs[key] = (g, res)
    return graphs


def time_jobs(graphs, jobs, rounds, repeats, gate, *, seed=1, warmup=2):
    """``jobs``: label -> (graph key, setup or None). ``setup`` (untimed) loads the activity pattern the static graph
    reads. Fresh random order per round; medians in ms."""
    import torch
    rng, labels, samples = random.Random(seed), list(jobs), defaultdict(list)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def one(label, timed):
        key, setup = jobs[label]
        g = graphs[key][0]
        if setup is not None:
            setup()
            g.replay()
        torch.cuda.synchronize()
        if timed:
            start.record()
        for _ in range(repeats):
            g.replay()
        if timed:
            end.record()
            end.synchronize()
            samples[label].append(start.elapsed_time(end) / repeats)
    for _ in range(warmup):
        for label in rng.sample(labels, len(labels)):
            one(label, False)
    before = gate.snapshot()
    for _ in range(rounds):
        for label in rng.sample(labels, len(labels)):
            one(label, True)
    after = gate.snapshot()
    assert before == after, ("graph capture or compile inside timing", before, after)
    return {k: med(v) for k, v in samples.items()}


def best_split(cands, gate):
    ms = time_jobs(capture(cands), {k: (k, None) for k in cands}, 5, 6, gate, seed=31)
    return min(ms, key=ms.get)


# ================================================================================================ b = 32 models
class Geom32:
    """One SDAR / LLaDA geometry: per-layer synthetic prefix K / V, FP8 keys, consumers and the Gate 2I refresh state."""

    def __init__(self, eng, make_step, model, batch, length, gate):
        import torch
        from experiments import gate1_8_kernels as k8
        from experiments import gate1_18_e2e as g18e
        from experiments import gate2h_kernels as kh
        from experiments import gate2i_kernels as ki
        from experiments import gate3_e2e_suite as es
        from experiments.gate1_10_latency import _commit_op
        from experiments.gate1_18_screen import primal_plan
        from experiments.gate1_bvsa_selectors import prefix_budget
        from experiments.gate2e_e2e import layer_refresh_fn
        from experiments.gate2h_phase1_bench import make_llada_fused_step, make_sdar_fused_step
        c.checkpoint()
        self.model, self.batch, self.length, self.eng, self.make_step = model, batch, length, eng, make_step
        full = es.Layerset(model, batch, length + 32)
        self.T = T = math.ceil(length / 64)
        self.m0 = m0 = T - 1
        self.L, self.U, self.KV, self.NKV, self.NH = full.L, full.U, full.KV, full.NKV, full.NH
        self.K = [k[:, :length] for k in full.K]
        self.V = [v[:, :length] for v in full.V]
        self.qs, scale = full.qs, full.scale
        self.f8 = [full.k10.FP8Keys(self.KV, length + 64, 128, "cuda").extend(self.K[l], 64 * m0) for l in range(self.L)]
        full.length, full.T, full.K_ext, full.V_ext = length, T, full.K, full.V
        full.K, full.V, full.f8 = self.K, self.V, self.f8
        U, KV, qs, K, V = self.U, self.KV, self.qs, self.K, self.V
        self.b95 = prefix_budget(T, 1, 0.95)
        maps = [m.cuda().contiguous() for m in g18e.synthetic_maps(U, T, m0, self.L, self.b95,
                                                                   torch.Generator().manual_seed(29))]
        q64 = torch.randn((U, 64, 128), device="cuda", dtype=torch.bfloat16, generator=full.gen) * 3
        ds = best_split({s: (lambda op=k8.SplitDenseFused(U, KV, length, s, scale, "cuda"): op(qs, K[0], V[0]))
                         for s in DENSE_SPLITS}, gate)
        fs = best_split({s: (lambda op=kh.FusedCommitStep0Attn(U, KV, length + 32, s, scale, "cuda"):
                             op(q64, full.K_ext[0], full.V_ext[0])) for s in DENSE_SPLITS}, gate)
        cands = {}
        for s in FOLD_SPLITS:
            cc = k8.FoldedSparse(U, T, s, scale, "cuda", bos=True)
            cc.pack(maps[0])
            cands[s] = (lambda cc=cc: cc(qs, K[0], V[0]))
        ps = best_split(cands, gate)
        del cands
        ones = torch.ones((U, T), dtype=torch.bool, device="cuda")

        def allkept_at(split):
            cc = k8.FoldedSparse(U, T, split, scale, "cuda", bos=False)
            cc.pack(ones)
            return cc
        kept = {s: allkept_at(s) for s in FOLD_SPLITS}
        ak = best_split({s: (lambda cc=cc: cc(qs, K[0], V[0])) for s, cc in kept.items()}, gate)
        allkept = kept[ak]                                           # one list object: every layer keeps every tile
        del kept
        self.splits = dict(dense=ds, fused=fs, sparse=ps, allkept=ak)
        dense, fused = k8.SplitDenseFused(U, KV, length, ds, scale, "cuda"), \
            kh.FusedCommitStep0Attn(U, KV, length + 32, fs, scale, "cuda")
        self.cons = []
        for l in range(self.L):
            cc = k8.FoldedSparse(U, T, ps, scale, "cuda", bos=True)
            cc.pack(maps[l])
            self.cons.append(cc)
        cons = self.cons
        ref95, _ = layer_refresh_fn(full, m0, cons, maps)
        self.dr = dr = ki.DriftRefresh32(self.L, batch, self.NH, self.NKV, T, m0, primal_plan(self.b95, m0, self.NH),
                                         scale, math.inf)
        self.tau = torch.full((self.L, KV), math.inf, device="cuda")
        self.mask = torch.ones((batch, 32), dtype=torch.uint8, device="cuda")
        self.kstd = [ki.KeyStd(KV, 128, "cuda").extend(K[l], 0, 64 * m0) for l in range(self.L)]
        for l in range(self.L):
            dr.state[l].tau = self.tau[l]
            dr.anchor(l, qs, K[l], self.f8[l], length, cons[l].lists, hold=maps[l])

        def drift(l, q, k, v):
            dr.step(l, q, k, self.f8[l], self.kstd[l].std, self.mask, length, cons[l].lists, hold=maps[l])
            return cons[l](q, k, v)

        def drift_only(l, q, k, v):
            ki.kv_drift_masked(q, dr.q_ref[l], self.kstd[l].std, self.mask, scale, dr.state[l], nkv_per_req=self.NKV)
            return cons[l](q, k, v)

        def anchor(l, q, k, v):
            dr.anchor(l, q, k, self.f8[l], length, cons[l].lists, hold=maps[l])
            return cons[l](q, k, v)
        self.fns = dict(dense=lambda l, q, k, v: dense(q, k, v), allkept=lambda l, q, k, v: allkept(q, k, v),
                        held=lambda l, q, k, v: cons[l](q, k, v), ref=ref95,
                        anchor=anchor, drift=drift, driftcheck=drift_only)
        ids = torch.randint(1000, 150000, (batch, 32), device="cuda", generator=full.gen)
        if model == "llada":
            eng.route_mode = "native"
        self.ops = {}
        for name, fn in self.fns.items():
            st, sid = make_step(batch, length, K, V, fn)
            sid.copy_(ids)
            self.ops[f"step_{name}"] = st
            self.ops[f"attn_{name}"] = lambda fn=fn: [fn(l, qs, K[l], V[l]) for l in range(self.L)][-1]
        mk = make_sdar_fused_step if model == "sdar" else make_llada_fused_step
        st, sid = mk(eng, batch, length + 32, full.K_ext, full.V_ext, lambda l, q, k, v: fused(q, k, v))
        sid.copy_(torch.randint(1000, 150000, (batch, 64), device="cuda", generator=full.gen))
        self.ops["step_fused"] = st
        self.ops["attn_fused"] = lambda: [fused(q64, full.K_ext[l], full.V_ext[l]) for l in range(self.L)][-1]
        if model == "sdar":
            hid = torch.randn((batch, 32, eng.model.config.hidden_size), device="cuda", dtype=torch.bfloat16)
            self.ops["lmhead"] = lambda: eng.model.lm_head(eng.core.norm(hid))
        else:
            from experiments.gate1_10_batched_e2e import rms
            hid = torch.randn((batch * 32, eng.norm.shape[0]), device="cuda", dtype=torch.bfloat16)
            self.ops["lmhead"] = lambda: rms(hid, eng.norm) @ eng.lm.T
        fp8 = [_commit_op(self.f8[l], K[l], 64 * m0 - 64, 64 * m0 - 32) for l in range(self.L)]
        self.ops["commit_fp8"] = lambda: [f() for f in fp8][-1]
        # count=False: a replayed graph keeps the timed statistic fixed-size; the launch is the real one
        self.ops["commit_kstd"] = lambda: [self.kstd[l].extend(K[l], 64 * m0 - 64, 64 * m0 - 32, count=False)
                                           for l in range(self.L)][-1]
        self.graphs = capture(self.ops)

    def pattern(self, bits):
        """Setup closure loading a bool activity pattern ``[L, KV]`` into the static graph's thresholds."""
        import torch
        from experiments import gate2i_kernels as ki
        t = ki.replay_tau(torch.as_tensor(bits, dtype=torch.bool))
        assert t.shape == self.tau.shape
        return lambda: self.tau.copy_(t)

    def sweep(self):
        """Activity sweeps: ``spread`` = the same number of heads in every request; ``whole`` = whole requests."""
        import torch
        jobs = {}
        for f in (0., 1 / self.NKV, .25, .5, 1.):
            n = round(f * self.NKV)
            b = torch.zeros((self.L, self.batch, self.NKV), dtype=torch.bool)
            b[:, :, :n] = True
            jobs[f"spread{f:g}"] = self.pattern(b.flatten(1))
        for r in sorted({1, max(1, self.batch // 2)}):
            if r < self.batch:
                b = torch.zeros((self.L, self.batch, self.NKV), dtype=torch.bool)
                b[:, :r] = True
                jobs[f"whole{r}of{self.batch}"] = self.pattern(b.flatten(1))
        for f in (.25, .5):                                       # whole layers fire, the others only check
            b = torch.zeros((self.L, self.KV), dtype=torch.bool)
            b[:round(f * self.L)] = True
            jobs[f"layers{f:g}"] = self.pattern(b)
        return jobs


def recorded_patterns(records, layers, nkv, batch, n, seed):
    """``n`` batched drift-step patterns ``[L, batch * NKV]`` drawn from recorded refresh traces: the first request is a
    uniformly random recorded drift step, the others are other items' drift steps at the same call index."""
    import torch
    by_call, pool = defaultdict(list), []
    for i, trace in enumerate(records):
        for cv, call, *codes in trace:
            if any(x < 0 for x in codes) or call == 1:
                continue                                          # dense / carry / full-discovery steps
            pool.append((i, call, codes))
            by_call[call].append((i, codes))
    if not pool:
        return [], 0
    rng, out = random.Random(seed), []
    for _ in range(n):
        i, call, codes = rng.choice(pool)
        group = [codes]
        others = [x for x in by_call[call] if x[0] != i] or by_call[call]
        group += [rng.choice(others)[1] for _ in range(batch - 1)]
        b = torch.zeros((layers, batch, nkv), dtype=torch.bool)
        for r, cs in enumerate(group):
            for l, code in enumerate(cs):
                for h in range(nkv):
                    b[l, r, h] = bool(code >> h & 1)
        out.append(b.flatten(1))
    return out, len(pool)


# ================================================================================================ DiffusionGemma
class GeomDG:
    """Five GLOBAL layers of one DiffusionGemma geometry (batch 1, native paged cache layout)."""

    def __init__(self, length, gate):
        import torch
        from experiments import gate1_10_kernels as k10
        from experiments import gate1_10_latency as l10
        from experiments import gate1_13_policy as p13
        from experiments import gate2i_kernels as ki
        from experiments import gate2i_policy as gp
        from experiments import gate3_dg_consumer as dg
        from experiments import gate3_dg_e2e as d3
        from experiments.gate1_bvsa_selectors import prefix_budget
        from experiments.numerical_qk_reuse import v27_fa4
        d3._paths()
        c.checkpoint()
        fa4 = v27_fa4.load()
        T = math.ceil(length / 64)
        self.T, self.m0, self.length = T, T - 4, length
        self.st = st = d3.State(length, self.m0)
        b95 = prefix_budget(T, 4, 0.95)
        arm = p13.parse_arm113("geo:2:disc=fast")
        quota, cap, floor = p13.plan(arm, b95, self.m0)
        self.plan = plan = (arm, quota, cap, floor)
        maps = [m.cuda().contiguous() for m in d3.primal_maps(st, b95, layers=5)]
        self.res = res = dg.ResidentPagedFA4()
        self.work = work = k10.FloorWorkspace(32, T + 1, 128, cap, T, "cuda")
        self.lm = lm = [torch.zeros((32, T + 1, 128), device="cuda") for _ in range(5)]
        self.keep = keep = [m.clone() for m in maps]
        self.q_ref = q_ref = [st.q3.contiguous().clone() for _ in range(5)]
        self.kstd = kstd = [ki.KeyStd(2, 512, "cuda").extend(st.cache, 0, 64 * self.m0, table=st.table) for _ in range(5)]
        self.state = state = [ki.DriftState(2, math.inf, "cuda") for _ in range(5)]
        self.tau = torch.full((5, 2), math.inf, device="cuda")
        self.mask = mask = torch.ones((1, 256), dtype=torch.uint8, device="cuda")
        for l in range(5):
            state[l].tau = self.tau[l]
            res.refresh(l, maps[l], st.cache, st.table, length, st.n, st.splits)
            gp.dg_anchor(st.q3, st.cache, st.table, st.f8, self.m0, length, plan, lm[l], keep[l], work)
        kp, vp, tbl = st.G.pages[..., :512], st.G.pages[..., 512:], st.table[None]
        self.res_all = res_all = dg.ResidentPagedFA4()
        res_all.refresh(0, torch.ones_like(maps[0]), st.cache, st.table, length, st.n, st.splits, fold=False)

        def held(l):
            return res.held(l, st.query, st.cache, st.table, st.output, st.n)

        def dense(l):
            return fa4(st.query, kp, vp, cu_seqlens_q=st.G.cuq, seqused_k=st.G.seq_lens, max_seqlen_q=256,
                       max_seqlen_k=length, page_table=tbl, softmax_scale=1., causal=True,
                       dynamic_causal=st.G.dense_flags, pack_gqa=True, num_splits=st.splits)[0]

        def anchor(l, copy=True):
            gp.dg_anchor(st.q3, st.cache, st.table, st.f8, self.m0, length, plan, lm[l], keep[l], work)
            if copy:
                q_ref[l].copy_(st.q3)
                state[l].anchor()
            res.refresh(l, maps[l], st.cache, st.table, length, st.n, st.splits)
            return held(l)

        def check(l):
            ki.kv_drift_masked(st.q3, q_ref[l], kstd[l].std, mask, 1., state[l], nkv_per_req=2)

        def drift(l):
            ki.dg_drift_step(st.q3, st.cache, st.table, st.f8, kstd[l].std, mask, self.m0, length, plan, state[l],
                             lm[l], q_ref[l], keep[l], work)
            ki.dg_page_lists_predicated(res, l, maps[l], state[l].active, st.cache, st.table, length, st.n, st.splits)
            return held(l)
        fp8 = l10._commit_op(st.f8, st.cache, 64 * self.m0 - 256, 64 * self.m0, table=st.table)
        each = lambda f: (lambda: [f(l) for l in range(5)][-1])
        allkept = lambda l: res_all.held(0, st.query, st.cache, st.table, st.output, st.n)
        self.ops = dict(attn_dense=each(dense), attn_allkept=each(allkept), attn_held=each(held), attn_ref=each(lambda l: anchor(l, False)),
                        attn_anchor=each(anchor), attn_drift=each(drift), drift_check=each(check),
                        commit_fp8=each(lambda l: fp8()),
                        commit_kstd=each(lambda l: kstd[l].extend(st.cache, 64 * self.m0 - 256, 64 * self.m0,
                                                                  table=st.table, count=False)))
        self.graphs = capture(self.ops)
        self.L, self.KV, self.NKV, self.batch = 5, 2, 2, 1

    pattern = Geom32.pattern

    def sweep(self):
        import torch
        return {f"spread{n / 2:g}": self.pattern(torch.tensor([[i < n for i in range(2)]] * 5)) for n in (0, 1, 2)}


# ================================================================================================ parity
def _lists_equal(a, b):
    import torch
    if not torch.equal(a.cnt, b.cnt):
        return False
    j = torch.arange(a.idx.shape[-1], device=a.idx.device)
    live = j < a.cnt[..., None]
    return bool(((a.idx == b.idx) | ~live).all())


def parity_b32(model, batch, length, seed, planted):
    """Predicated chain vs frozen kernels on the mixed reference queries; one record per activity pattern."""
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_18_screen as scr
    from experiments import gate2h_kernels as kh
    from experiments import gate2i_kernels as ki
    from experiments import gate3_kernels as k3
    from experiments import gate3_stage1 as s1
    from experiments.gate1_bvsa_selectors import prefix_budget
    G = s1.GEOM[model]
    NH, NKV, T = G["NH"], G["NKV"], math.ceil(length / 64)
    m0, U, KV, scale = T - 1, batch * NH, batch * NKV, 128 ** -0.5
    gen = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn((KV, length, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
    q0 = torch.randn((U, 32, 128), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    if planted:                                                   # needles + a BOS-like sink, as in Gate 3 Stage 1
        for h in range(KV):
            for j in torch.randint(0, m0, (6,), generator=torch.Generator().manual_seed(seed + h)).tolist():
                k[h, 64 * j:64 * j + 8] = q0[h * (NH // NKV), :8].mean(0, keepdim=True).to(k.dtype) * 2
        k[:, 0] *= 4
    q1 = q0 + torch.randn(q0.shape, device="cuda", dtype=torch.bfloat16, generator=gen)
    f8 = k10.FP8Keys(KV, length + 64, 128, "cuda").extend(k, 64 * m0)
    plan = scr.primal_plan(prefix_budget(T, 1, .95), m0, NH)
    kstd = ki.KeyStd(KV, 128, "cuda").extend(k, 0, 4096).extend(k, 4096, 64 * m0)
    sref = kh.PrefixKeyStats(KV, 128, "cuda").extend(k[:, :64 * m0]).std
    mask = (torch.rand((batch, 32), device="cuda", generator=gen) < .6).to(torch.uint8)
    mask[0] = 0                                                   # one request without masked rows: all-row fallback
    pats = {"none": torch.zeros(KV), "all": torch.ones(KV), "one": torch.eye(KV)[KV // 2],
            "rand": (torch.rand(KV, generator=torch.Generator().manual_seed(seed)) < .3).float()}
    out = []
    for name, act in pats.items():
        act = act.bool()
        dr = ki.DriftRefresh32(1, batch, NH, NKV, T, m0, plan, scale, 0.)
        lists, ref_lists = k8.FoldLists(1, U, T, 4, "cuda"), k8.FoldLists(1, U, T, 4, "cuda")
        dr.anchor(0, q0, k, f8, length, lists)
        old_keep = dr.keep[0].clone()
        dr.state[0].tau.copy_(ki.replay_tau(act))
        dr.step(0, q1, k, f8, kstd.std, mask, length, lists)
        g = act.cuda().repeat_interleave(NH // NKV)
        q_mix = torch.where(g[:, None, None], q1, q0)
        lm = k3.fast_lse(q_mix, k, f8.buf, f8.chan, scale, m0, length, out=torch.empty((U, T, 32), device="cuda"))
        ref = k3.select_principled_fast(lm, range(m0, T), dr.cap, dr.total, q=q_mix, k=k,
                                        workspace=k10.FloorWorkspace(U, T, 32, dr.cap, T, "cuda"), **dr.sel)
        live = act.view(batch, NKV).any(1).cuda().repeat_interleave(NH)
        ref_lists.pack(dr.keep[0])
        dref = ki.drift_masked_reference(q1.cpu(), q0.cpu(), kstd.std.cpu(), scale, mask.cpu(), KV)
        out.append(dict(
            model=model, config=f"{batch}x{length}", seed=seed, planted=planted, pattern=name,
            active_kv=int(act.sum()), keep_diff_active=int((ref != dr.keep[0])[live].sum()),
            keep_diff_inactive=int((old_keep != dr.keep[0])[~live].sum()),
            log_mass_diff=int((lm != dr.lm[0]).sum()), q_ref_diff=int((q_mix != dr.q_ref[0]).sum()),
            lists_equal=_lists_equal(lists, ref_lists), active_as_commanded=bool(
                torch.equal(dr.state[0].active.cpu().bool(), act)),
            drift_max_rel_err=float(((dr.state[0].drift.cpu() - dref).abs() / dref).max()),
            key_std_max_rel_err=float(((kstd.std - sref).abs() / sref).max()),
            optional_tiles_per_request=int(dr.keep[0][:NH, :m0].sum()), budget_per_request=dr.total))
    return out


def parity_dg(length, seed):
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_policy as p13
    from experiments import gate2h_kernels as kh
    from experiments import gate2i_kernels as ki
    from experiments import gate2i_policy as gp
    from experiments import gate3_dg_consumer as dg
    from experiments import gate3_dg_e2e as d3
    from experiments.gate1_bvsa_selectors import prefix_budget
    d3._paths()
    T = math.ceil(length / 64)
    m0 = T - 4
    st = d3.State(length, m0, seed=seed)
    arm = p13.parse_arm113("geo:2:disc=fast")
    plan = (arm, *p13.plan(arm, prefix_budget(T, 4, .95), m0))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q0 = st.q3.contiguous()
    q1 = q0 + torch.randn(q0.shape, device="cuda", dtype=q0.dtype, generator=gen) * q0.float().std()
    kstd = ki.KeyStd(2, 512, "cuda").extend(st.cache, 0, 4096, table=st.table).extend(st.cache, 4096, 64 * m0,
                                                                                      table=st.table)
    ps = st.cache.shape[2]
    dense_k = st.cache[st.table[:(64 * m0 + ps - 1) // ps].long(), :, :, :512].transpose(0, 1).flatten(1, 2)[:, :64 * m0]
    sref = kh.PrefixKeyStats(2, 512, "cuda").extend(dense_k).std
    mask = (torch.rand((1, 256), device="cuda", generator=gen) < .5).to(torch.uint8)
    out = []
    for name, act in dict(none=[0, 0], kv0=[1, 0], kv1=[0, 1], all=[1, 1]).items():
        act_b = torch.tensor(act).bool()
        work = k10.FloorWorkspace(32, T + 1, 128, plan[2], T, "cuda")
        lm, keep, q_ref = torch.empty((32, T + 1, 128), device="cuda"), torch.empty((32, T), dtype=torch.bool,
                                                                                    device="cuda"), q0.clone()
        res, rres = dg.ResidentPagedFA4(), dg.ResidentPagedFA4()
        gp.dg_anchor(q0, st.cache, st.table, st.f8, m0, length, plan, lm, keep, work)
        res.refresh(0, keep, st.cache, st.table, length, st.n, st.splits)
        old = keep.clone()
        state = ki.DriftState(2, 0., "cuda")
        state.tau.copy_(ki.replay_tau(act_b))
        ki.dg_drift_step(q1, st.cache, st.table, st.f8, kstd.std, mask, m0, length, plan, state, lm, q_ref, keep, work)
        ki.dg_page_lists_predicated(res, 0, keep, state.active, st.cache, st.table, length, st.n, st.splits)
        q_mix = torch.where(act_b.cuda().repeat_interleave(8)[:, None, None], q1, q0)
        rlm, rkeep = torch.empty_like(lm), torch.empty_like(keep)
        gp.dg_anchor(q_mix, st.cache, st.table, st.f8, m0, length, plan, rlm, rkeep, work)
        rres.refresh(0, keep, st.cache, st.table, length, st.n, st.splits)
        a, b = res.layers[0], rres.layers[0]
        j = torch.arange(a.pages.shape[1], device="cuda")
        sub = res.bind(st.cache)["subps"]
        used = j < ((a.lengths[:32, None] + sub - 1) // sub)
        fin = torch.isfinite(rlm)
        dref = ki.drift_masked_reference(q1.cpu(), q0.cpu(), kstd.std.cpu(), 1., mask.cpu(), 2)
        out.append(dict(
            model="dg", config=f"1x{length}", seed=seed, planted=False, pattern=name, active_kv=int(sum(act)),
            keep_diff_active=int((rkeep != keep).sum()) if any(act) else 0,
            keep_diff_inactive=0 if any(act) else int((old != keep).sum()),
            log_mass_diff=int((rlm != lm).sum()),
            phantom_max_abs_err=float((rlm - lm)[fin].abs().max()), q_ref_diff=int((q_mix != q_ref).sum()),
            lists_equal=bool(torch.equal(a.lengths[:32], b.lengths[:32]) and torch.equal(a.bosk[:32], b.bosk[:32])
                             and ((a.pages[:32] == b.pages[:32]) | ~used).all()),
            active_as_commanded=state.active.tolist() == act,
            drift_max_rel_err=float(((state.drift.cpu() - dref).abs() / dref).max()),
            key_std_max_rel_err=float(((kstd.std - sref).abs() / sref).max())))
    return out


# ================================================================================================ commands
def setup(out):
    g3 = c.repoint_g3(out)
    g3.setup_worker()
    from experiments import gate1_13_kernels as k13
    from experiments.gate3_kernels import install_fast_lse_adoption, install_selector_adoption
    k13.require_adoption()
    install_fast_lse_adoption(g3.S1 / "lse" / "gate3_fast_lse_adoption.json")
    install_selector_adoption(g3.S1 / "selector_adoption.json")


def load_engine(model):
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_18_e2e as g18e
    eng, make_step = e16.load_engine(model)
    if model == "llada":
        g18e.install_routing(eng)
    else:
        kern = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
        assert getattr(kern, "gate116_pinned", False)
    return eng, make_step


def free():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("parity", "stage1", "stage4"))
    p.add_argument("--model", choices=("sdar", "llada", "dg"), required=True)
    p.add_argument("--traces", default=None, help="private JSON: panel -> arm -> [trace, ...] (stage4)")
    p.add_argument("--panel-of", default="{}", help="JSON: 'batchxlength' -> panel supplying the recorded activity")
    p.add_argument("--patterns", type=int, default=40)
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    os.umask(0o077)
    out = Path(args.output).resolve()
    assert out.is_relative_to(c.STUDY) and c.read(c.PROTOCOL).get("status") == "frozen"
    if args.cmd == "stage4":
        assert c.lock_status() == "locked"
    out.mkdir(parents=True, exist_ok=True)
    setup(out)
    binding = None
    if args.model == "dg":                                           # same pinned FA4 build as the live DG runner
        from experiments import gate3_dg_e2e as d3
        from experiments.gate0_diffusiongemma_runner import bind_runtime
        d3._paths()
        binding = bind_runtime(c.PRIVATE_CACHE / "fa4_local_fix")
        assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    import torch
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    rec = dict(gate="2I", cmd=args.cmd, model=args.model, started_utc=c.utc(), **c.git_identity(),
               lease_hours_start=round(c.lease_hours(), 4), rounds=args.rounds, repeats=args.repeats,
               fa4_binding=binding and {k: v for k, v in binding.items() if k != "flash_fwd_sm90_file"})
    t0, rows = time.time(), []
    with torch.inference_mode(), Gate() as gate:
        if args.cmd == "parity":
            for batch, length in GEOMS["stage1"][args.model]:
                for seed in (11, 12):
                    if args.model == "dg":
                        rows += parity_dg(length, seed)
                    else:
                        rows += parity_b32(args.model, batch, length, seed, planted=seed == 12)
                    free()
                    for r in rows[-4:]:
                        print(json.dumps(r), flush=True)
            exact = all(r["keep_diff_active"] == r["keep_diff_inactive"] == r["log_mass_diff"] == r["q_ref_diff"] == 0
                        and r["lists_equal"] and r["active_as_commanded"] for r in rows)
            rec["exact"] = exact
        else:
            traces = json.loads(Path(args.traces).read_text()) if args.traces else {}
            panel_of = json.loads(args.panel_of)
            if args.model != "dg":
                eng, make_step = load_engine(args.model)
            with locked_clocks(c.LOCK_MHZ) as clk:
                rec["clock"], base = clk, None
                for batch, length in GEOMS[args.cmd][args.model]:
                    key = f"{batch}x{length}"
                    g = GeomDG(length, gate) if args.model == "dg" else \
                        Geom32(eng, make_step, args.model, batch, length, gate)
                    static = {k: (k, None) for k in g.ops if not k.endswith("_drift")}
                    ms = time_jobs(g.graphs, static, args.rounds, args.repeats, gate, seed=length + batch)
                    row = dict(model=args.model, config=key, batch=batch, length=length, row_type="primitives",
                               **{f"{k}_ms": round(v, 5) for k, v in ms.items()}, **getattr(g, "splits", {}))
                    rows.append(row)
                    drift_ops = [k for k in g.ops if k.endswith("_drift")]
                    sweep = g.sweep()
                    dm = time_jobs(g.graphs, {f"{o}|{k}": (o, s) for o in drift_ops for k, s in sweep.items()},
                                   args.rounds, args.repeats, gate, seed=length + batch + 1)
                    rows.append(dict(model=args.model, config=key, batch=batch, length=length, row_type="activity_sweep",
                                     **{f"{k}_ms": round(v, 5) for k, v in dm.items()}))
                    for arm, recs in traces.get(panel_of.get(key, ""), {}).items():
                        pats, pool = recorded_patterns(recs, g.L, g.NKV, batch, args.patterns, seed=length + batch)
                        if not pats:
                            continue
                        jobs = {f"{o}|{i}": (o, g.pattern(b)) for o in drift_ops for i, b in enumerate(pats)}
                        pm = time_jobs(g.graphs, jobs, 5, 4, gate, seed=length + batch + 2, warmup=1)
                        rr = dict(model=args.model, config=key, batch=batch, length=length, row_type="recorded_drift",
                                  panel=panel_of[key], arm=arm, patterns=len(pats), recorded_drift_steps=pool,
                                  kv_active_fraction=round(float(torch.stack(pats).float().mean()), 5))
                        for o in drift_ops:
                            v = [pm[f"{o}|{i}"] for i in range(len(pats))]
                            rr[f"{o}_mean_ms"] = round(sum(v) / len(v), 5)
                            rr[f"{o}_min_ms"], rr[f"{o}_max_ms"] = round(min(v), 5), round(max(v), 5)
                        rows.append(rr)
                    for r in rows[-4:]:
                        if r["config"] == key:
                            print(json.dumps(r), flush=True)
                    c.write_public(out / f"{args.cmd}_{args.model}_{key}.json",
                                   [r for r in rows if r["config"] == key], exist_ok=True)
                    g = sweep = static = jobs = None                 # the pattern closures hold the whole geometry
                    free()
                    left = torch.cuda.memory_allocated() / 2 ** 30
                    base = left if base is None else base
                    assert left < base + 1., ("previous geometry still allocated", base, left)
        rec["gate_final"] = gate.snapshot()
    rec.update(status="complete", rows=len(rows), seconds=round(time.time() - t0, 1), finished_utc=c.utc(),
               lease_hours_end=round(c.lease_hours(), 4))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    c.write_csv(out / f"{args.cmd}_{args.model}.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    c.write_public(out / f"{args.cmd}_{args.model}.json", c.scrub_paths(dict(rec, table=rows)))
    print(f"{args.cmd} {args.model} complete {rec['seconds']}s exact={rec.get('exact')}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
