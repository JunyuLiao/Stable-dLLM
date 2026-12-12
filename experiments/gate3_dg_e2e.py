"""Gate 3 Stage 2: DiffusionGemma ``ResidentPagedFA4`` parity / microbench (``bench``) and live clean E2E serving
(``serve``) on exposed dev cohorts only (GW-45K dev15 subset, exposed GW-90K pilot IDs).

``bench`` (locked SM clock, CUDA-graph replays, fresh seeded random order per round, ``Gate`` asserts 0 timed
captures / compiles): per state (real exposed GW-45K Primal B=64 maps; planted-stress 45K / 90K / 128K at B=64 / 128)
the 5-GLOBAL attention module of

* ``dense_fa4``: the native paged dense FA4 call (``FA4_LOCAL_FIX=1``), best of the native and 1/2/4/8 splits;
* ``legacy``: the inherited held consumer (``tail.paged_fa4`` + ``bos_merge_v2`` + ``output[:n].copy_``) and its
  refresh (fast_lse discovery + bos phantom + frozen ``select_principled`` + ``fa4_layout(make_lists)`` + held);
* ``resident``: ``ResidentPagedFA4`` held and refresh (fast_lse discovery + bos phantom +
  ``gate3_kernels.select_principled_fast`` + ``_dg_page_lists_resident`` + held);
* ``em2b``: Exact Mass at 2B (BF16 exact GQA discovery + ``select_fused`` fixed 2B) on the resident consumer;

plus BF16 parity of resident vs legacy (incl. partial canvases ``n < 256``, tile 0 kept / dropped, ``L % 64 != 0``),
the held-call allocation counter and the unseen-length recompile counter.
"""
import argparse
import csv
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
from experiments import gate3_common as g3  # noqa: E402

PRIMAL = "geo:2:disc=fast"
REAL45K = REPO / "results/gate1_13_principled_alloc_fast_lse_20261208/stage3_full_verify/attempt001/" \
                 "dg_graphwalks45k_64/geo_2_disc-fast"


def _paths():
    import experiments.gate1_8_dg_runner  # noqa: F401  (appends the Gate 1.5b reference dir for live_common.tail)


def dg_rates():
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_13_policy as p13
    return e16.rates(REAL45K, "dg", p13.parse_arm113(PRIMAL))


def compare(a, b):
    import torch
    x, y = a.float().reshape(-1), b.float().reshape(-1)
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    cos = float(torch.nn.functional.cosine_similarity(x, y, dim=0))
    return dict(max_abs_diff=float((x - y).abs().max()), cosine=cos, bitwise_equal=bool(torch.equal(a, b)),
                finite=finite)


class State:
    """One DG geometry: synthetic paged cache + queries (Gate 1.7 ``Geometry``), the policy pieces and both
    consumers."""

    def __init__(self, length, m0, seed=1729, plant=None):
        import torch
        from experiments.gate1_5b_jdtc_kernels import KVCache
        from experiments.gate1_7_latency import Geometry
        from experiments.gate1_8_latency import OPERATOR
        from experiments import gate1_7_dllm_kernels as g7
        from experiments import gate1_10_kernels as k10
        gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
        self.G = G = Geometry("diffusiongemma", length, m0, gqa, seed=seed)
        if plant is not None:
            G.plant_stress(plant)
        self.length, self.m0, self.T = length, m0, G.tiles
        self.n = G.n
        self.query = G.raw_q[0]                                   # [n, 16, 512] (vLLM layout)
        self.q3 = self.query.transpose(0, 1)
        self.cache, self.table = G.cache_native, G.table
        self.kv = KVCache(G.pages[..., :512], G.pages[..., 512:], self.table)
        self.splits = G.native_splits
        self.f8 = k10.FP8Keys(G.hk, length + 64, 512, "cuda").extend(self.cache, 64 * m0, self.table)
        self.work = g7.no_tail(g7.TailWorkspaceV2.allocate(self.q3, G.hk, 1))
        self.output = torch.empty((self.n, 16, 512), device="cuda", dtype=torch.bfloat16)
        self.units = 16 * math.ceil(self.n / 128)
        self.ext = torch.empty((self.units, self.T + 1, 128), device="cuda")
        self.bos_buf = torch.full((16, math.ceil(self.n / 128) * 128), -float("inf"), device="cuda")

    def bos_logits(self):
        import torch
        k0 = self.cache.index_select(0, self.table[:1].long())[0, :, 0, :512].float()
        self.bos_buf[:, :self.n] = torch.einsum("hrd,hd->hr", self.q3.float(), k0.repeat_interleave(8, 0))
        return self.bos_buf.view(self.units, 128)

    def discover(self):
        from experiments import gate1_11_kernels as k11
        from experiments import gate1_13_kernels as k13
        k13.dg_fp8_fast_lse_discovery(self.q3, self.cache, self.table, self.f8.buf, self.f8.chan, self.m0,
                                      self.length, out=self.ext, qh=self.q3.stride(0), qr=self.q3.stride(1))
        k11.bos_phantom_inplace(self.ext, self.T, self.bos_logits())
        return self.ext

    def selector(self, budget, fast):
        from experiments import gate1_10_kernels as k10
        from experiments import gate1_13_kernels as k13
        from experiments import gate1_13_policy as p13
        from experiments import gate3_kernels as k3
        parm = p13.parse_arm113(PRIMAL)
        quota, cap, floor = p13.plan(parm, budget, self.m0)
        cols, must = range(self.m0, self.T + 1), range(self.m0, self.T)
        fw = k10.FloorWorkspace(self.units, self.T + 1, 128, cap, self.T, "cuda")
        if fast:
            return lambda x: k3.select_principled_fast(x, cols, cap, self.units * quota, form=parm.rank,
                                                       tiles=self.T, mandatory_tiles=must, workspace=fw, floor=floor)
        return lambda x: k13.select_principled(x, cols, cap, self.units * quota, form=parm.rank, tiles=self.T,
                                               mandatory_tiles=must, workspace=fw, floor=floor)


def primal_maps(st, budget, layers=5):
    """Per-layer Primal maps on the state's (planted) geometry: unit permutations of the selected base map."""
    import torch
    keep = st.selector(budget, True)(st.discover()).clone().cpu()
    gen = torch.Generator().manual_seed(5)
    return [keep[torch.randperm(keep.shape[0], generator=gen)] for _ in range(layers)]


def parity_cases(st, res, maps, tag, out):
    """Resident vs legacy on every layer map, n in {256, 200, 100}, tile 0 as selected / forced kept / dropped."""
    import torch
    from experiments.gate3_dg_consumer import legacy_consume
    for l, keep in enumerate(maps):
        keep = keep.cuda()
        for n in (st.n, 200, 100):
            qb = math.ceil(n / 128)
            for bos in ("selected", "kept", "dropped", "alternate"):
                k = keep[:16 * qb].clone() if n == st.n else torch.cat(
                    [keep[u * 2:u * 2 + qb] for u in range(16)]).clone()
                if bos == "kept":
                    k[:, 0] = True
                elif bos == "dropped":
                    k[:, 0] = False
                elif bos == "alternate":
                    k[::2, 0] = True
                    k[1::2, 0] = False
                q = st.query[:n]
                flags = torch.zeros(16 * qb // 2, device="cuda", dtype=torch.int32)
                from experiments import gate1_7_dllm_kernels as g7
                work = g7.no_tail(g7.TailWorkspaceV2.allocate(q.transpose(0, 1), 2, 1))
                ref = legacy_consume(q.transpose(0, 1), st.cache, st.table, st.length, k, st.splits, flags, work,
                                     st.kv)
                o = torch.full((n, 16, 512), float("nan"), device="cuda", dtype=torch.bfloat16)
                res.refresh(99, k, st.cache, st.table, st.length, n, st.splits)
                res.held(99, q, st.cache, st.table, o, n)
                c = compare(o, ref)
                out.append(dict(state=tag, layer=l, n=n, bos=bos, tile0_dropped_units=int((~k[:, 0]).sum()),
                                length=st.length, length_mod_64=st.length % 64, splits=st.splits, **c))
            if n != st.n:
                continue
    return out


def bench_state(tag, st, maps, budget, rates, gate, args, rows, parity, allocs):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments.diffusiongemma_longbench_20261117 import kernels as dgk
    from experiments.gate1_7_latency import ratio_ci
    from experiments.gate1_8_latency import uniform_map
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate3_dg_consumer import ResidentPagedFA4, legacy_consume
    from experiments.gate3_stage1 import time_ops, med
    from experiments import gate1_7_dllm_kernels as g7
    G = st.G
    res = ResidentPagedFA4()
    parity_cases(st, res, maps[:2] if args.quick else maps, tag, parity)
    L = len(maps)
    dev = [m.cuda().contiguous() for m in maps]
    b2 = min(st.m0, 2 * budget)
    flags = torch.zeros(st.units // 2, device="cuda", dtype=torch.int32)
    layouts = [dgk.fa4_layout(st.cache, st.table, st.length, dgk.make_lists(k), st.n, 16) for k in dev]
    for l, k in enumerate(dev):
        res.refresh(l, k, st.cache, st.table, st.length, st.n, st.splits)
    sel_fast, sel_frozen = st.selector(budget, True), st.selector(budget, False)
    em_map = uniform_map(st.units, st.T, st.m0, b2, b2).cuda()
    res.refresh("em", em_map, st.cache, st.table, st.length, st.n, st.splits, fold=False)
    sw = k8.SelectWorkspace(G.discover(), b2)
    out_legacy = torch.empty_like(st.output)
    must = range(st.m0, st.T)
    ops = {}
    for s in sorted({1, 2, 4, 8, st.splits}):
        ops[f"dense|s{s}"] = (lambda s=s: G.dense(0, s))
    for l in range(L):
        def lh(l=l):
            out_legacy.copy_(legacy_consume(st.q3, st.cache, st.table, st.length, dev[l], st.splits, flags, st.work,
                                            st.kv, layout=layouts[l]))
            return out_legacy
        ops[f"legacy_held|l{l}"] = lh

        def lr(l=l):
            sel_frozen(st.discover())
            out_legacy.copy_(legacy_consume(st.q3, st.cache, st.table, st.length, dev[l], st.splits, flags, st.work,
                                            st.kv))
            return out_legacy
        ops[f"legacy_refresh|l{l}"] = lr
        ops[f"resident_held|l{l}"] = (lambda l=l: res.held(l, st.query, st.cache, st.table, st.output))

        def rr(l=l):
            sel_fast(st.discover())
            res.refresh(l, dev[l], st.cache, st.table, st.length, st.n, st.splits)
            return res.held(l, st.query, st.cache, st.table, st.output)
        ops[f"resident_refresh|l{l}"] = rr
    ops["em2b_held"] = lambda: res.held("em", st.query, st.cache, st.table, st.output)

    def em_refresh():
        k8.select_fused(G.discover(), must, 0., b2, fixed=b2, workspace=sw)
        res.refresh("em", em_map, st.cache, st.table, st.length, st.n, st.splits, fold=False)
        return res.held("em", st.query, st.cache, st.table, st.output)
    ops["em2b_refresh"] = em_refresh
    ops["fp8_commit"] = _commit_op(st.f8, st.cache, 64 * st.m0 - 256, 64 * st.m0, st.table)
    # held-call allocation counter (eager, after the refresh-time pool fill)
    for key in ("resident_held|l0", "legacy_held|l0", "em2b_held"):
        ops[key]()
        torch.cuda.synchronize()
        a0 = torch.cuda.memory_stats()["allocation.all.allocated"]
        for _ in range(10):
            ops[key]()
        torch.cuda.synchronize()
        allocs.append(dict(state=tag, op=key.split("|")[0], calls=10,
                           allocations=torch.cuda.memory_stats()["allocation.all.allocated"] - a0,
                           pool_buffers=len(res.pool.buffers)))
    samples, _, untimed = time_ops(ops, args.rounds, args.repeats, gate, seed=st.length + budget)
    S = {k: np.asarray(v) for k, v in samples.items()}
    m = {k: med(v) for k, v in samples.items()}
    sd = min((k for k in m if k.startswith("dense|")), key=lambda k: m[k])
    f, nc = rates["f"], rates["calls_per_canvas"]
    mod = {"dense_fa4": L * S[sd],
           "legacy_held": sum(S[f"legacy_held|l{l}"] for l in range(L)),
           "resident_held": sum(S[f"resident_held|l{l}"] for l in range(L)),
           "legacy_amortized": sum((1 - f) * S[f"legacy_held|l{l}"] + f * S[f"legacy_refresh|l{l}"]
                                   + S["fp8_commit"] / nc for l in range(L)),
           "resident_amortized": sum((1 - f) * S[f"resident_held|l{l}"] + f * S[f"resident_refresh|l{l}"]
                                     + S["fp8_commit"] / nc for l in range(L)),
           "em2b_held": L * S["em2b_held"],
           "em2b_amortized": L * ((1 - f) * S["em2b_held"] + f * S["em2b_refresh"])}
    out = dict(state=tag, length=st.length, tiles=st.T, m0=st.m0, budget=budget, em2b_tiles=b2,
               native_splits=st.splits, dense_split=sd, f=f, calls_per_canvas=nc,
               kept_optional_per_unit=float(sum(float(k[:, :st.m0].sum()) for k in maps)) / (L * st.units),
               median_us=m, untimed_counters=untimed)
    for a, v in mod.items():
        r_d, r_l, r_e = ratio_ci(v, mod["dense_fa4"]), ratio_ci(v, mod["legacy_held"]), \
            ratio_ci(v, mod["em2b_amortized"])
        rows.append(dict(state=tag, length=st.length, budget=budget, arm=a, module_us=float(np.median(v)),
                         ratio_vs_dense=r_d["ratio"], dense_ci_lo=r_d["ci_lo"], dense_ci_hi=r_d["ci_hi"],
                         ratio_vs_legacy_held=r_l["ratio"], legacy_ci_lo=r_l["ci_lo"], legacy_ci_hi=r_l["ci_hi"],
                         ratio_vs_em2b_amortized=r_e["ratio"], em_ci_lo=r_e["ci_lo"], em_ci_hi=r_e["ci_hi"],
                         f=round(f, 4), native_splits=st.splits))
    sp = ratio_ci(mod["legacy_held"], mod["resident_held"])
    out["held_speedup_vs_legacy"] = sp
    print("dg", tag, {a: round(float(np.median(v)), 1) for a, v in mod.items()},
          "held speedup", round(sp["ratio"], 3), flush=True)
    del ops, samples, res
    gc.collect()
    torch.cuda.empty_cache()
    return out


def cmd_bench(args):
    g3.setup_worker()
    _paths()
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments.gate3_kernels import install_selector_adoption
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    install_selector_adoption(g3.S1 / "selector_adoption.json")
    rates = dg_rates()
    rows, parity, allocs, states = [], [], [], []
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        ev = e16.first_events(REAL45K, 5)
        maps, meta = e16.ragged_batch({"primal": ev}, 1, 5, mandatory=4)
        st = State(meta["length"], meta["m0"])
        states.append(bench_state(f"gw45k_real_{meta['length']}_b64", st, [m.bool() for m in maps["primal"]], 64,
                                  rates, gate, args, rows, parity, allocs) | dict(map_source=meta))
        del st
        compiles_after_first = gate.snapshot()
        for length in args.lengths:
            for budget in (64, 128):
                g3.checkpoint()
                tiles = math.ceil(length / 64)
                st = State(length, tiles - 4, plant=11)
                mp = primal_maps(st, budget)
                states.append(bench_state(f"planted_{length}_b{budget}", st, mp, budget, rates, gate, args, rows,
                                          parity, allocs) | dict(map_source="Gate 1.7 planted stress, Primal maps"))
                del st
                gc.collect()
                torch.cuda.empty_cache()
        final = gate.snapshot()
    doc = dict(gate="3", stage="stage2a_resident_consumer", **g3.git_identity(), utc=g3.utc(), clock=clk,
               rates=rates, states=states, gate_after_first_state=compiles_after_first, gate_final=final,
               unseen_length_compiles={k: final[k] - compiles_after_first[k] for k in final})
    parity_doc = dict(gate="3", cases=len(parity), all_finite=all(p["finite"] for p in parity),
                      max_abs_diff=max(p["max_abs_diff"] for p in parity),
                      min_cosine=min(p["cosine"] for p in parity),
                      bitwise_equal_cases=sum(p["bitwise_equal"] for p in parity),
                      tile0_dropped_cases=sum(p["tile0_dropped_units"] > 0 for p in parity),
                      tile0_kept_cases=sum(p["bos"] == "kept" for p in parity),
                      partial_canvas_cases=sum(p["n"] < 256 for p in parity),
                      length_mod_64_nonzero_cases=sum(p["length_mod_64"] != 0 for p in parity),
                      held_allocations=allocs, cases_detail=parity,
                      pass_rule="max|diff| <= 2e-3, cosine >= 0.99999, finite; resident held allocations == 0")
    parity_doc["pass"] = bool(parity_doc["all_finite"] and parity_doc["max_abs_diff"] <= 2e-3
                              and parity_doc["min_cosine"] >= 0.99999
                              and all(a["allocations"] == 0 for a in allocs if a["op"] != "legacy_held"))
    g3.write_public(out / "dg_bench.json", doc, exist_ok=True)
    g3.write_public(out / "dg_parity_synthetic.json", parity_doc, exist_ok=True)
    with open(out / "dg_attention_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("parity", {k: v for k, v in parity_doc.items() if k not in ("cases_detail", "held_allocations")},
          flush=True)
    print("allocs", allocs, flush=True)
    os._exit(0)


# ----------------------------------------------------------------------------- live serving (Tier 2 PIECEWISE)
GW45K_IDS = ("gw-605", "gw-601", "gw-600", "gw-630", "gw-608")
GW45K_RULE = ("exposed GW-45K dev15, n = 5: the 11 non-runaway items sorted by the Gate 1.13 Primal B=64 audit T, "
              "split into contiguous groups of 4 / 4 / 3, middle item of each (gw-605, gw-601, gw-600), plus the "
              "runaway (finish 'length') items with the smallest and largest Primal N (gw-630, gw-608)")
GW45K_WARM = "gw-639"
GW90K_IDS = ("gw-654", "gw-678", "gw-693")
GW90K_RULE = ("exposed GW-90K pilot, n = 3: the 12 pilot IDs sorted by their pilot dense_full_fix51994 audit N, "
              "positions round(q * 11) for q = 0.25 / 0.5 / 0.75")
ARMS = {
    "dense_full_fix51994": dict(mode="FULL", policy=None, budget=128),
    "dense_piecewise": dict(mode="PIECEWISE", policy=None, budget=128),
    "allkept_fa4": dict(mode="PIECEWISE", policy="allkept", budget=128),
    "em2b_b128": dict(mode="PIECEWISE", policy="uniform:128", budget=128),
    "em2b_b256": dict(mode="PIECEWISE", policy="uniform:256", budget=256),
    "primal_b64": dict(mode="PIECEWISE", policy=PRIMAL, budget=64),
    "primal_b128": dict(mode="PIECEWISE", policy=PRIMAL, budget=128),
}


def fast_policy_class():
    """``Policy113DG`` with ``gate3_kernels.select_principled_fast`` (bitwise-identical keep maps) in place of the
    frozen ``select_principled``; everything else inherited."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_10_policy as p10
    from experiments import gate1_13_policy as p13
    from experiments import gate3_kernels as k3

    class Policy3DG(p13.Policy113DG):
        def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                    pool_discover=None, group_discover=None, instrument=True):
            arm = self.arm
            if not getattr(arm, "is_principled", False) or getattr(arm, "is_fsem", False):
                return super().refresh(layer, q, length, mandatory, budget, kind=kind, call=call, eps=eps,
                                       discover=discover, pool_discover=pool_discover,
                                       group_discover=group_discover, instrument=instrument)
            heads, rows = q.shape[:2]
            units = heads * ((rows + 127) // 128)
            tiles = k10.tile_count(length)
            m0 = mandatory.start
            quota, cap, floor = p13.plan(arm, budget, m0)
            if m0 == 0:
                keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
                cap = 0
            else:
                log_mass, cols = self.principled_discovery(layer, q, length, mandatory, discover)
                work = k10.FloorWorkspace(units, log_mass.shape[1], 128, cap, tiles, q.device)
                keep = k3.select_principled_fast(log_mass, cols, cap, units * quota, form=arm.rank, tiles=tiles,
                                                 mandatory_tiles=mandatory, workspace=work, floor=floor).clone()
            p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
            return keep
    return Policy3DG


class AllKept:
    """All tiles kept through the sparse consumer (refresh schedule of the principled arms: calls 1, 5, 9, ...)."""

    class _Arm:
        name, needs_tail = "allkept_fa4", True

    def __init__(self):
        self.arm = self._Arm()
        self.masks = []
        self.reset_request()

    def reset_request(self):
        from experiments.gate1_8_policy import Stats
        self.cycle, self.stats, self.work = {}, Stats(), {}

    def new_canvas(self):
        pass

    def event(self, layer, call):
        return "full" if call == 1 or (call - 1) % 4 == 0 else None

    def refresh(self, layer, q, length, mandatory, budget, *, kind, **kw):
        import torch
        keep = torch.ones((q.shape[0] * ((q.shape[1] + 127) // 128), math.ceil(length / 64)), dtype=torch.bool,
                          device=q.device)
        self.cycle[layer] = dict(keep=keep)
        return keep

    def merge(self, layer, q, cache, kept_value, kept_lse, scale):
        from experiments import gate1_7_dllm_kernels as g7
        key = (tuple(q.shape), q.dtype, cache.heads)
        work = self.work.get(key)
        if work is None:
            work = self.work[key] = g7.no_tail(g7.TailWorkspaceV2.allocate(q, cache.heads, 1))
        return g7.bos_merge_v2(q, cache, self.cycle[layer]["keep"], kept_value, kept_lse, scale, work, tail=False)


def install_g3_runtime(gqa):
    """``runtime.Runtime`` subclass: the Gate 1.8 GLOBAL hook (same refresh schedule, budgets, audit accounting) with
    the ``ResidentPagedFA4`` consumer; dense arms (policy None) keep the native path. Returns the GraphWalks runner."""
    import re
    import torch
    from experiments.diffusiongemma_graphwalks_20261121 import runner
    from experiments.diffusiongemma_longbench_20261117 import kernels, runtime
    from experiments.gate1_5b_jdtc_kernels import KVCache
    from experiments.gate1_6_dg_gqa_discovery import dg_gqa_exact_discovery
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    from live_common import tail

    class G3Runtime(runtime.Runtime):
        policy = None
        epsilon = None
        resident = None
        parity_left = 0
        parity = None
        hook_calls = None

        def reset(self, prompt_length):
            if self.policy is not None:
                self.policy.reset_request()
            self.denoise_begin = None
            super().reset(prompt_length)

        def retire_maps(self):
            if self.policy is not None:
                self.policy.new_canvas()
            super().retire_maps()

        def before(self, phase, length, query_start, nquery):
            if phase == "denoise" and self.denoise_begin is None:
                self.denoise_begin = time.perf_counter()
            super().before(phase, length, query_start, nquery)

        def attention(self, impl, layer, query, key, value, cache, md, output, *args, **kwargs):
            index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
            if self.hook_calls is not None and index in runtime.GLOBAL:
                self.hook_calls[self.phase] = self.hook_calls.get(self.phase, 0) + 1
            if self.policy is None or self.phase != "denoise" or index not in runtime.GLOBAL:
                return None
            n, length = md.num_actual_tokens, self.length
            q = query[:n].transpose(0, 1)
            assert q.shape[0] == 16 and q.shape[-1] == 512 and impl.scale == 1.
            assert impl.logits_soft_cap in (None, 0.)
            mandatory = range(self.current_start // 64, math.ceil(self.current_end / 64))
            tiles = math.ceil(length / 64)
            assert mandatory.stop == tiles
            table = md.block_table[0]
            sig = (index, length, n, self.current_start, self.current_end)
            policy = self.policy
            kind = policy.event(index, self.call)
            if kind is None and sig not in self.maps:
                kind = "full"
            fold = policy.arm.needs_tail
            if kind is not None:
                budget = min(int(self.mass_optional_budget), tiles - len(mandatory))
                work = self.workspace(query, rank=0, with_value=False, allocate_kv=False)
                shape = (16 * ((n + 127) // 128), tiles, 128)
                out = work["stats"]["lm"][:math.prod(shape)].view(shape)
                discover = lambda: dg_gqa_exact_discovery(query[:n], cache, table, length, 1., out=out, **gqa)
                if self.audit and kind == "full":
                    self.counts["discovery_qk_pairs"] += 16 * n * length
                    self.counts["discovery_qk_passes"] += 1
                keep = policy.refresh(index, q, length, mandatory, budget, kind=kind, call=self.call,
                                      eps=self.epsilon, discover=discover, pool_discover=None,
                                      instrument=self.audit)
                splits = self.consumer_splits(impl, query, md)
                self.resident.refresh(index, keep, cache, table, length, n, splits, fold=fold)
                entry = dict(keep=keep, layer=index, length=length, nquery=n, current_start=self.current_start,
                             current_end=self.current_end, canvas=self.canvas, first=0, history=0, held=0,
                             num_splits=splits)
                if self.audit:
                    mapping = torch.arange(tiles, device=q.device)
                    entry["mandatory"] = (mapping >= mandatory.start) & (mapping < mandatory.stop)
                    self.entries.append({k: entry[k] for k in (
                        "keep", "layer", "length", "nquery", "current_start", "current_end",
                        "canvas", "first", "history", "held", "mandatory")})
                    entry["audit"] = self.entries[-1]
                    self.counts["refresh_layer_calls"] += 1
                self.maps[sig] = entry
            else:
                entry = self.maps[sig]
                if self.audit:
                    self.counts["held_layer_calls"] += 1
            if self.audit:
                entry["audit"]["first" if kind is not None and self.call == 1 else
                               "history" if kind is not None else "held"] += 1
                self.counts["consumer_paged_calls"] += 1
                self.counts["consumer_fa4_launches"] += 1
            self.resident.held(index, query, cache, table, output, n)
            if self.audit and self.parity_left > 0:
                self.parity_left -= 1
                layout = kernels.fa4_layout(cache, table, length, kernels.make_lists(entry["keep"]), n, 16)
                flags = torch.zeros(layout[2].numel() - 1, device=q.device, dtype=torch.int32)
                kept = tail.paged_fa4(q, cache, layout, length, 1., entry["num_splits"], flags, fold)
                if fold:
                    pages = cache.transpose(1, 2)
                    kv = KVCache(pages[..., :512], pages[..., 512:], table)
                    kept = policy.merge(index, q, kv, kept.value, kept.log_z, 1.)
                ref, got = kept.transpose(0, 1), output[:n].view(n, 16, 512)
                d = (ref.float() - got.float()).abs().max()
                cos = torch.nn.functional.cosine_similarity(ref.float().reshape(-1), got.float().reshape(-1), dim=0)
                self.parity.append((d, cos, torch.equal(ref, got), (~entry["keep"][:, 0]).sum(),
                                    torch.isfinite(got).all(), length % 64, n))
            return output

    runtime.Runtime = G3Runtime
    return runner


def make_policy(spec):
    from experiments import gate1_8_policy as p8
    from experiments import gate1_13_policy as p13
    if spec == "allkept":
        return AllKept()
    if spec.startswith("uniform"):
        return p8.Policy(p8.parse_arm(spec), kv_heads=2, fused=True)
    return fast_policy_class()(p13.parse_arm113(spec), kv_heads=2, fused=True)


def gw45k_items():
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    from live_common import ARCHIVE
    base = json.loads((ARCHIVE / "protocols" / "dg_graphwalks45k_exposed_b64_exact_mass_b.json").read_text())
    assert len(base["ids"]) == 15 and base["split"] == "evaluation"
    prepared = Path(base["prepared"])
    manifest = json.loads((prepared / "private/evaluation.json").read_text())
    assert digest(json_bytes(manifest)) == base["manifest_sha256"]
    rows = {r["id"]: r for r in manifest}
    assert set(GW45K_IDS) | {GW45K_WARM} <= set(base["ids"])
    return base, prepared, rows


def gw90k_items():
    """Rows for the exposed pilot IDs from the pilot's own per-ID audit records (the prepared manifest, which also
    lists the 26 untouched reserve rows, is never opened)."""
    receipt = g3.gw90k_pilot_guard(list(GW90K_IDS))
    proto = json.loads((g3.GW90K_PILOT_SOURCE / "protocol.json").read_text())
    rows = {}
    for qid in GW90K_IDS:
        a = json.loads((g3.GW90K_PILOT_SOURCE / "attempt001" / f"{qid}_audit.json").read_text())
        rows[qid] = dict(id=qid, bin=a["bin"], problem_type=a["problem_type"], input_sha256=a["input_sha256"],
                         pilot_dense_N=a["counts"]["N"], pilot_dense_output_sha256=a["output_sha256"],
                         pilot_dense_T=a["T"])
    return Path(REPO / proto["prepared"]), rows, receipt


def load_tokens(prepared, row):
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    tokens = json.loads((prepared / "private" / f"{row['id']}.json").read_text())
    assert digest(json_bytes(tokens)) == row["input_sha256"]
    return tokens


def public_record(rec):
    keep = ("id", "arm", "bin", "problem_type", "input_sha256", "output_sha256", "rng_seed", "T", "finish_reason",
            "canvas_calls", "clean_W_seconds", "instrumented_W_seconds", "captures_inside", "compiles_inside",
            "dynamo_stat_delta", "allocation_retries", "counts", "canvas_call_histogram", "S_seconds",
            "S_definition", "policy", "allocation")
    return {k: rec[k] for k in keep if k in rec}


def cmd_serve(args):
    g3.setup_worker()
    _paths()
    import numpy as np
    import torch
    from experiments import gate1_8_dg_runner as r8dg
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    from experiments.gate1_8_latency import OPERATOR
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    from experiments.gate3_kernels import install_selector_adoption
    from experiments.gate3_stage1 import locked_clocks
    from scripts.gpu_reservation import environment
    from scripts.llada_value_compile_gate import Gate
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "private").mkdir(mode=0o700)
    install_selector_adoption(g3.S1 / "selector_adoption.json")
    arms = list(args.gw45k_arms) + [a for a in args.gw90k_arms if a not in args.gw45k_arms]
    modes = {ARMS[a]["mode"] for a in arms}
    assert len(modes) == 1, "one vLLM build mode per process"
    mode = modes.pop()
    first = "dense_full_fix51994" if mode == "FULL" else "dense_piecewise"
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    os.environ.update(environment(g3.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for name, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                       ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[name] = str(g3.PRIVATE_CACHE / ("dg_" + leaf))
    binding = bind_runtime(g3.PRIVATE_CACHE / "fa4_local_fix")
    assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    base45, prep45, rows45 = gw45k_items()
    panels = {"gw45k": (prep45, rows45, list(GW45K_IDS), list(args.gw45k_arms))}
    guard90 = None
    if args.gw90k_arms:
        prep90, rows90, guard90 = gw90k_items()
        panels["gw90k"] = (prep90, rows90, list(GW90K_IDS), list(args.gw90k_arms))
    runner = install_g3_runtime(gqa)
    for a in arms:
        runner.ARMS[a] = a if ARMS[a]["policy"] is not None else runner.ARMS[a]
    rng = random.Random(args.seed)
    records, parity = [], []
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        worker = runner.Worker(g3.LEASE, first, 0., 128)
        rt = worker.rt
        rt.resident = ResidentPagedFA4()
        rt.parity = parity
        rt.hook_calls = {}
        generate = worker.model.generate

        def generation(*a, **kw):
            result = generate(*a, **kw)
            worker.generation_span = time.perf_counter() - rt.denoise_begin
            return result
        worker.model.generate = generation

        def set_arm(name):
            spec = ARMS[name]
            worker.arm = name
            rt.policy = None if spec["policy"] is None else make_policy(spec["policy"])
            rt.mass_optional_budget = spec["budget"]
            rt.epsilon = None

        def run(name, row, tokens, phase, progress):
            set_arm(name)
            for attempt in range(3):
                before = gate.snapshot()
                rec, output_ids = runner.request_phase(worker, row, tokens, phase, progress)
                after = gate.snapshot()
                bad = before != after or any(rec[k] for k in ("captures_inside", "compiles_inside",
                                                               "dynamo_stat_delta", "allocation_retries"))
                if phase != "clean" or not bad:
                    break
            else:
                raise ValueError("clean request repeatedly captured / compiled")
            rec = public_record(rec)
            rec.update(phase=phase, S_clean_seconds=worker.generation_span if phase == "clean" else None,
                       discarded_compiling_replays=attempt if phase == "clean" else 0,
                       gate_delta={k: after[k] - before[k] for k in before})
            if rt.policy is not None and hasattr(rt.policy, "stats") and phase == "audit":
                rec["policy"] = rt.policy.stats.summary()
            return rec, output_ids

        build = dict(captures_after_build=worker.capture_count, mode=mode, receipt=worker.receipt)
        progress = out / "private" / "progress.jsonl"
        # warm-up (discarded): one short exposed request per arm
        tokw = load_tokens(prep45, rows45[GW45K_WARM])
        for name in arms:
            g3.checkpoint()
            run(name, rows45[GW45K_WARM], tokw, "warmup", progress)
        hook_after_warm = dict(rt.hook_calls)
        for panel, (prep, rows, ids, parms) in panels.items():
            for qid in ids:
                g3.checkpoint()
                tokens = load_tokens(prep, rows[qid])
                audit_arms = [a for a in parms if a in args.audit_arms.get(panel, ())]
                for name in rng.sample(audit_arms, len(audit_arms)):
                    rt.parity_left = args.parity_calls if (name == "primal_b64" and panel == "gw45k"
                                                           and qid == ids[0]) else 0
                    hook0 = dict(rt.hook_calls)
                    rec, oid = run(name, rows[qid], tokens, "audit", progress)
                    rec.update(panel=panel, hook_calls={k: rt.hook_calls.get(k, 0) - hook0.get(k, 0)
                                                        for k in rt.hook_calls})
                    records.append(rec)
                    g3.write_private(out / "private" / f"{panel}_{name}_{qid}_audit_ids.json", oid)
                    print(panel, name, qid, "audit N", rec["counts"]["N"], "C", rec["counts"]["C"], "T", rec["T"],
                          flush=True)
                for name in rng.sample(parms, len(parms)):
                    hook0 = dict(rt.hook_calls)
                    rec, oid = run(name, rows[qid], tokens, "clean", progress)
                    rec.update(panel=panel, hook_calls={k: rt.hook_calls.get(k, 0) - hook0.get(k, 0)
                                                        for k in rt.hook_calls})
                    if panel == "gw90k":
                        rec["replays_pilot_dense"] = rec["output_sha256"] == rows[qid]["pilot_dense_output_sha256"]
                    records.append(rec)
                    print(panel, name, qid, "clean W", round(rec["clean_W_seconds"], 2), "S",
                          round(rec["S_clean_seconds"], 2), "N", rec["counts"]["N"], "T", rec["T"], flush=True)
        final = gate.snapshot()
    par = [tuple(float(x) if torch.is_tensor(x) else x for x in p) for p in parity]
    doc = dict(gate="3", stage="stage2c_dg_serving", **g3.git_identity(), utc=g3.utc(), clock=clk, mode=mode,
               tier="Tier 2: ResidentPagedFA4 under vLLM cudagraph_mode=PIECEWISE (sparse arms); dense_full_fix51994 "
                    "under FULL", fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")},
               gw45k_rule=GW45K_RULE, gw90k_rule=GW90K_RULE, gw90k_guard=guard90, arms=arms,
               arm_specs={a: ARMS[a] for a in arms}, build=dict(captures_after_build=build["captures_after_build"],
                                                                mode=mode),
               hook_calls_after_warmup=hook_after_warm, records=records, gate_final=final,
               parity_live=dict(calls=len(par), bitwise_equal=sum(bool(p[2]) for p in par),
                                max_abs_diff=max((p[0] for p in par), default=None),
                                min_cosine=min((p[1] for p in par), default=None),
                                tile0_dropped_calls=sum(p[3] > 0 for p in par),
                                all_finite=all(bool(p[4]) for p in par),
                                length_mod_64_nonzero=sum(p[5] != 0 for p in par)))
    g3.write_public(out / "serving.json", doc)
    print("parity_live", doc["parity_live"], flush=True)
    os._exit(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("bench")
    s.add_argument("output")
    s.add_argument("--lengths", type=int, nargs="+", default=[45056, 90112, 131072])
    s.add_argument("--rounds", type=int, default=15)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--lock", type=int, default=g3.LOCK_MHZ)
    s.add_argument("--quick", action="store_true")
    s = sub.add_parser("serve")
    s.add_argument("output")
    s.add_argument("--gw45k-arms", nargs="*", default=[])
    s.add_argument("--gw90k-arms", nargs="*", default=[])
    s.add_argument("--audit45", nargs="*", default=[])
    s.add_argument("--audit90", nargs="*", default=[])
    s.add_argument("--parity-calls", type=int, default=100000)
    s.add_argument("--seed", type=int, default=3)
    s.add_argument("--lock", type=int, default=g3.LOCK_MHZ)
    args = ap.parse_args(argv)
    if args.cmd == "serve":
        args.audit_arms = {"gw45k": set(args.audit45), "gw90k": set(args.audit90)}
    {"bench": cmd_bench, "serve": cmd_serve}[args.cmd](args)


if __name__ == "__main__":
    main()
