"""Gate 1.16 Stage 1: select_threshold CUDA audits and selector microbench (host execution under the lease).

``tests``    ``pytest -m cuda tests/test_gate1_16_kernels.py`` (CUDA parity over all 6 modes on LLaDA 16Q/4KV, SDAR
             32Q/8KV, DG 32U/128R phantom; 0 recompiles over 5 unseen widths; CUDA-graph capture of select_threshold)
             -> ``cuda_tests.json``.
``chain``    one CUDA graph per (model, B) capturing the full refresh chain ``fast_lse -> [bos phantom] ->
             select_threshold -> FoldLists.pack -> FoldedSparse`` (LLaDA / SDAR at 32K, B = 1, 4, 8; batched requests
             as KV-head groups) and DG at 45K (paged fast_lse -> bos phantom -> select_threshold; B = 1 with the paged
             pack + sparse FA4 + exact BOS merge; B = 4, 8 as the batched selector chain, units = 32 B); replay must
             equal eager bit-for-bit, and the Gate counters must show 0 compiles / captures during replays; then 5
             unseen lengths through the eager chain must add 0 ``_threshold_tail`` compiles -> ``chain_capture.json``.
``ptxas``    ``ptxas -v`` (sm_90a) of every ``_threshold_tail`` binary compiled in this process (all 6 modes x
             the BC / RB / BK / BOS / warps configurations the tests, chain and bench used) -> ``ptx_audit.json``.
``bench``    CUDA-graphed (20 calls per graph, 31 shuffled interleaved rounds, Gate asserts 0 timed captures /
             compiles) median us of ``select_threshold`` (6 modes x caps c64 / c128 / sq4 at lambda 0.30) vs frozen
             Primal ``select_principled(r1_geo_row)`` (cap 2B, total U B, skip 0.95 budget) vs canonical fused EM
             (``gate1_8_kernels.select_fused``, EM@B and EM@2B, on the same log masses) on LLaDA (4K / 32K / 128K,
             B = 1 / 4 / 8), SDAR (32K / 64K, B = 1 / 4 / 8) and DG (45K / 128K) -> ``selector_bench.csv`` + json.
``all``      tests, chain, bench, ptxas in one process order (ptxas last so it sees every compiled binary).
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate1_16_common as g  # noqa: E402

MODES = ("geo_thr", "georen_thr", "geo_l4_thr", "geo_rms_thr", "naive_topp", "rel_topp")
BENCH_CAPS = ("c64", "c128", "sq4")
BENCH_LAM = 0.30
LLADA_STATES = ((4160, 1), (4160, 4), (4160, 8), (33856, 1), (33856, 4), (33856, 8), (131072, 1), (131072, 4),
                (131072, 8))
SDAR_STATES = ((33856, 1), (33856, 4), (33856, 8), (65536, 1), (65536, 4), (65536, 8))
DG_STATES = (45056, 131072)
GO_STATES = ("sdar_33856_b1", "llada_131072_b1")
GO_RATIO = 0.80
SOURCES = ("experiments/gate1_16_stage1.py", "experiments/gate1_16_kernels.py", "experiments/gate1_16_common.py",
           "experiments/gate1_13_kernels.py", "experiments/gate1_12_kernels.py", "experiments/gate1_11_kernels.py",
           "experiments/gate1_10_kernels.py", "experiments/gate1_9_kernels.py", "experiments/gate1_8_kernels.py",
           "tests/test_gate1_16_kernels.py")


def setup():
    g.assert_frozen()
    g.checkpoint()
    os.umask(0o077)
    g.lease_env()
    g.repoint_g111()
    g.preimport()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    return torch


# ----------------------------------------------------------------------------- inputs
class LladaLike:
    """Random LLaDA-layout (H query heads x 32 rows, KV heads, D = 128) batched state at ``length``."""

    def __init__(self, heads, kv, length, batch, gen):
        import torch
        from experiments import gate1_10_kernels as k10
        self.U, self.KV, self.length, self.batch = heads * batch, kv * batch, length, batch
        self.T = k10.tile_count(length)
        self.m0 = self.T - 1
        self.must = range(self.m0, self.T)
        self.scale = 128 ** -0.5
        self.q = torch.randn(self.U, 32, 128, device="cuda", generator=gen).bfloat16() * 2
        self.k = torch.randn(self.KV, length, 128, device="cuda", generator=gen).bfloat16()
        self.v = torch.randn(self.KV, length, 128, device="cuda", generator=gen).bfloat16()
        self.k[:, 0] *= 4
        spike = torch.randint(0, length, (self.KV, 64), device="cuda", generator=gen)
        idx = spike[..., None].expand(-1, -1, 128)
        self.k.scatter_(1, idx, self.k.gather(1, idx) * 3)
        self.f8 = k10.FP8Keys(self.KV, length + 64, 128, "cuda").extend(self.k, 64 * self.m0)
        self.lm = torch.empty((self.U, self.T, 32), device="cuda")

    def fast_lse(self):
        from experiments import gate1_13_kernels as k13
        return k13.llada_fp8_fast_lse_discovery(self.q, self.k, self.f8.buf, self.f8.chan, self.scale, self.m0,
                                                self.length, out=self.lm)

    def exact(self, out):
        from experiments import gate1_8_kernels as k8
        from experiments.gate1_14_policy import disc_table
        cfg = k8.discovery_launch(disc_table(), self.T)
        return k8.llada_gqa_exact_discovery(self.q, self.k, self.scale, out=out, **cfg)


class DgLike:
    """Gate 1.13 DG geometry (planted stress, paged native cache) for the chain capture and the selector bench."""

    def __init__(self, length, gen):
        import torch
        from experiments import gate1_10_kernels as k10
        self.length = length
        self.T = k10.tile_count(length)
        self.m0 = (length - 256) // 64
        self.must = range(self.m0, self.T)
        self.cols = range(self.m0, self.T + 1)
        pages = (length + 15) // 16
        self.cache = torch.randn(pages, 2, 16, 1024, device="cuda", generator=gen).bfloat16() * .2
        self.table = torch.arange(pages, device="cuda", dtype=torch.int32)
        self.q = (torch.randn(256, 16, 512, device="cuda", generator=gen).bfloat16() * .25).transpose(0, 1)
        self.f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(self.cache, 64 * self.m0, self.table)
        self.U = 32
        self.ext = torch.empty((self.U, self.T + 1, 128), device="cuda")
        self.bos_buf = torch.full((16, 256), -float("inf"), device="cuda")

    def bos_logits(self):
        import torch
        k0 = self.cache.index_select(0, self.table[:1].long())[0, :, 0, :512].float()
        self.bos_buf.copy_(torch.einsum("hrd,hd->hr", self.q.float(), k0.repeat_interleave(8, 0)))
        return self.bos_buf.view(self.U, 128)

    def fast_lse(self):
        from experiments import gate1_11_kernels as k11
        from experiments import gate1_13_kernels as k13
        k13.dg_fp8_fast_lse_discovery(self.q, self.cache, self.table, self.f8.buf, self.f8.chan, self.m0,
                                      self.length, out=self.ext, qh=self.q.stride(0), qr=self.q.stride(1))
        k11.bos_phantom_inplace(self.ext, self.T, self.bos_logits())
        return self.ext


# ----------------------------------------------------------------------------- tests
def tests(out):
    env = dict(os.environ, PYTHONPATH=g.PIN_OVERLAY + ":" + str(REPO))
    t0 = time.time()
    r = subprocess.run([g.PIN_PYTHON, "-m", "pytest", "-q", "-m", "cuda", "-p", "no:cacheprovider",
                        "tests/test_gate1_16_kernels.py"], cwd=REPO, env=env, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    g.write_public(out / "cuda_tests.json", dict(returncode=r.returncode, summary=tail, seconds=time.time() - t0,
                                                 command="pytest -q -m cuda tests/test_gate1_16_kernels.py",
                                                 source_sha256=g.source_hashes(SOURCES)), exist_ok=True)
    print("cuda tests:", tail, flush=True)
    return r.returncode == 0


# ----------------------------------------------------------------------------- chain capture
def chain(out, gate):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_16_kernels as k16
    res = {}
    gen = torch.Generator(device="cuda").manual_seed(29)
    lam, mode = BENCH_LAM, "geo_thr"
    for model, heads, kv in (("llada", 16, 4), ("sdar", 32, 8)):
        for batch in (1, 4, 8):
            g.checkpoint()
            st = LladaLike(heads, kv, 33856, batch, gen)
            cap = k16.cap_of("c128", st.m0)
            work = k16.ThresholdWorkspace(st.U, st.T, 32, st.T, "cuda")
            cons = k8.FoldedSparse(st.U, st.T, 1, st.scale, "cuda")

            def run():
                lm = st.fast_lse()
                keep = k16.select_threshold(lm, st.must, cap, lam, mode=mode, tiles=st.T, mandatory_tiles=st.must,
                                            bos=True, q=st.q, k=st.k, scale=st.scale, units_per_kv=heads // kv,
                                            workspace=work)
                cons.pack(keep)
                return cons(st.q, st.k, st.v)
            res[f"{model}_33856_b{batch}"] = _capture(run, gate, lambda: (work.keep.clone(),))
            del st, work, cons
            torch.cuda.empty_cache()
    for batch in (1, 4, 8):
        g.checkpoint()
        st = DgLike(45056, gen)
        cap = k16.cap_of("c128", st.m0)
        if batch == 1:
            res["dg_45056_b1"] = _dg_full_chain(st, cap, lam, mode, gate)
        else:
            ext = st.fast_lse().repeat(batch, 1, 1).contiguous()
            work = k16.ThresholdWorkspace(st.U * batch, st.T + 1, 128, st.T, "cuda")

            def run(ext=ext, work=work):
                st.fast_lse()
                ext.copy_(st.ext.repeat(batch, 1, 1))
                return k16.select_threshold(ext, st.cols, cap, lam, mode=mode, tiles=st.T, mandatory_tiles=st.must,
                                            workspace=work)
            res[f"dg_45056_b{batch}_selector_chain"] = _capture(run, gate, lambda work=work: (work.keep.clone(),))
        del st
        torch.cuda.empty_cache()
    # recompile audit: 5 unseen lengths through the eager chain (LLaDA layout)
    before = len(k16.compiled_binaries())
    widths = []
    for length in (20544, 27712, 36160, 41024, 50240):
        st = LladaLike(16, 4, length, 1, gen)
        cap = k16.cap_of("c128", st.m0)
        k16.select_threshold(st.fast_lse(), st.must, cap, lam, mode=mode, tiles=st.T, mandatory_tiles=st.must,
                             bos=True, q=st.q, k=st.k, scale=st.scale, units_per_kv=4)
        torch.cuda.synchronize()
        widths.append(st.T)
        del st
    after = len(k16.compiled_binaries())
    doc = dict(chains=res, unseen_widths=widths, threshold_tail_compiles_unseen=after - before,
               zero_recompiles=after == before, mode=mode, lam=lam, cap="c128",
               all_replays_bitwise_equal=all(r["replay_equal"] for r in res.values()),
               all_zero_replay_capture_compile=all(r["replay_gate_delta_zero"] for r in res.values()),
               note=("batched requests share one length (KV-head groups); DG B = 4 / 8 capture the batched selector "
                     "chain (fast_lse + phantom + select_threshold over 32 B units); DG B = 1 adds the paged pack, "
                     "sparse FA4 and the exact BOS-0 merge"))
    g.write_public(out / "chain_capture.json", doc, exist_ok=True)
    print("chain:", {k: (v["replay_equal"], v["replay_gate_delta_zero"]) for k, v in res.items()},
          "unseen compiles", after - before, flush=True)
    return doc


def _capture(run, gate, probe):
    import torch
    eager = run()
    torch.cuda.synchronize()
    ref = (eager.clone(),) + probe()
    for _ in range(2):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    c0 = gate.snapshot()
    with torch.cuda.graph(graph):
        cap_out = run()
    c1 = gate.snapshot()
    graph.replay()
    torch.cuda.synchronize()
    b0 = gate.snapshot()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    b1 = gate.snapshot()
    got = (cap_out.clone(),) + probe()
    equal = all(torch.equal(a, b) for a, b in zip(ref, got))
    del graph
    return dict(captured=True, capture_gate_delta={k: c1[k] - c0[k] for k in c1}, replay_equal=equal,
                replay_gate_delta_zero=b0 == b1)


def _dg_full_chain(st, cap, lam, mode, gate):
    import torch
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_16_kernels as k16
    from experiments.gate1_7_latency import Geometry
    from experiments.gate1_8_latency import OPERATOR
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    G = Geometry("diffusiongemma", st.length, st.m0, gqa)
    G.plant_stress(11)
    cache, table, q = G.cache_native, G.table, G.q3[0]
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    T = G.tiles
    m0 = st.m0
    units = G.h * math.ceil(G.n / 128)
    f8 = k10.FP8Keys(G.hk, st.length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    ext = torch.empty((units, T + 1, 128), device="cuda")
    bos_buf = torch.full((G.h, math.ceil(G.n / 128) * 128), -float("inf"), device="cuda")
    work = k16.ThresholdWorkspace(units, T + 1, 128, T, "cuda")
    wk = g7.no_tail(g7.TailWorkspaceV2.allocate(G.q3[0], G.hk, 1))
    cols = range(m0, T + 1)

    def bos_logits():
        k0 = cache.index_select(0, table[:1].long())[0, :, 0, :512].float()
        bos_buf[:, :G.n] = torch.einsum("hrd,hd->hr", q.float(), k0.repeat_interleave(G.h // G.hk, 0))
        return bos_buf.view(units, 128)

    def run():
        k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, st.length, out=ext, qh=q.stride(0),
                                      qr=q.stride(1))
        k11.bos_phantom_inplace(ext, T, bos_logits())
        keep = k16.select_threshold(ext, cols, cap, lam, mode=mode, tiles=T, mandatory_tiles=G.mandatory,
                                    workspace=work)
        packed = G.pack(keep)
        kept = G.sparse(1, packed, True)
        return g7.bos_merge_v2(G.q3[1], G.cache, keep, kept.value, kept.log_z, 1., wk, tail=False)
    r = _capture(run, gate, lambda: (work.keep.clone(),))
    del G
    return r


def recompile(out):
    """Bucket-warmed recompile audit: the tail's constexpr block sizes are powers of two (BT = next_pow2(width), BC =
    next_pow2(cap), BK); warm one length per bucket, then 5 unseen lengths inside the warmed buckets must add 0
    compiles (LLaDA, SDAR and DG geometries); one more length in a fresh bucket shows the per-bucket compile."""
    import torch
    from experiments import gate1_16_kernels as k16
    gen = torch.Generator(device="cuda").manual_seed(31)
    lam, res = BENCH_LAM, {}

    def run_llada(heads, kv, length, capl="sq4"):
        st = LladaLike(heads, kv, length, 1, gen)
        k16.select_threshold(st.fast_lse(), st.must, k16.cap_of(capl, st.m0), lam, mode="geo_thr", tiles=st.T,
                             mandatory_tiles=st.must, bos=True, q=st.q, k=st.k, scale=st.scale,
                             units_per_kv=heads // kv)
        torch.cuda.synchronize()
        return st.T

    for model, heads, kv in (("llada", 16, 4), ("sdar", 32, 8)):
        # buckets: width 513-1024 (BT 1024); caps sq4 at m0 in [512, 1023] -> 91..128 (BC 128)
        warm = [run_llada(heads, kv, L) for L in (33856, 61504)]
        before = len(k16.compiled_binaries())
        unseen = [run_llada(heads, kv, L) for L in (36160, 41024, 45120, 50240, 57344)]
        after = len(k16.compiled_binaries())
        fresh = run_llada(heads, kv, 90112)                       # width 1408 -> new BT 2048 bucket
        after2 = len(k16.compiled_binaries())
        res[model] = dict(warm_widths=warm, unseen_widths=unseen, unseen_compiles=after - before,
                          fresh_bucket_width=fresh, fresh_bucket_compiles=after2 - after)
    st = DgLike(45056, gen)
    k16.select_threshold(st.fast_lse(), st.cols, k16.cap_of("sq4", st.m0), lam, mode="geo_thr", tiles=st.T,
                         mandatory_tiles=st.must)
    torch.cuda.synchronize()
    del st
    before = len(k16.compiled_binaries())
    widths = []
    for L in (41024, 47168, 51200, 55360, 60416):
        st = DgLike(L, gen)
        k16.select_threshold(st.fast_lse(), st.cols, k16.cap_of("sq4", st.m0), lam, mode="geo_thr", tiles=st.T,
                             mandatory_tiles=st.must)
        torch.cuda.synchronize()
        widths.append(st.T + 1)
        del st
    res["dg"] = dict(unseen_widths=widths, unseen_compiles=len(k16.compiled_binaries()) - before)
    doc = dict(results=res, zero_recompiles_unseen=all(r["unseen_compiles"] == 0 for r in res.values()),
               rule=("constexpr block sizes BT / BC / BK are power-of-two buckets; every runtime dimension (T, R, CAP, "
                     "TK, MK0, MK1, LAM) is do_not_specialize, so lengths never recompile inside a warmed bucket; the "
                     "first length of a new bucket compiles once (Stage 2 warm-up passes precede every clean replay)"))
    g.write_public(out / "recompile_audit.json", doc, exist_ok=True)
    print("recompile:", json.dumps(res), flush=True)
    return doc


# ----------------------------------------------------------------------------- bench
def bench(out, gate):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_16_kernels as k16
    from experiments.gate1_13_stage1_bench import paired
    from experiments.gate1_bvsa_selectors import prefix_budget
    rows, started = [], time.time()
    gen = torch.Generator(device="cuda").manual_seed(17)
    states = [("llada", 16, 4, L, b) for L, b in LLADA_STATES] + [("sdar", 32, 8, L, b) for L, b in SDAR_STATES]
    for model, heads, kv, length, batch in states:
        g.checkpoint()
        st = LladaLike(heads, kv, length, batch, gen)
        T, m0, must, U = st.T, st.m0, st.must, st.U
        B = prefix_budget(T, 1, 0.95)
        cap_p = min(m0, max(3, 2 * B))
        lm = st.fast_lse().clone()
        lme = st.exact(torch.empty((U, T, 32), device="cuda")).clone()
        fw = k10.FloorWorkspace(U, T, 32, cap_p, T, "cuda")
        tw = k16.ThresholdWorkspace(U, T, 32, T, "cuda")
        kw = dict(tiles=T, mandatory_tiles=must, bos=True, q=st.q, k=st.k, scale=st.scale,
                  units_per_kv=heads // kv)
        ops = {"select_principled": lambda: k13.select_principled(lm, must, cap_p, U * B, form="r1_geo_row",
                                                                  batch=batch, workspace=fw, floor=0, **kw)}
        for b, tag in ((B, "em_B"), (min(m0, 2 * B), "em_2B")):
            sw = k8.SelectWorkspace(lme, b)
            ops[tag] = (lambda b=b, sw=sw: k8.select_fused(lme, must, 0., b, fixed=b, workspace=sw))
        for capl in BENCH_CAPS:
            cap = k16.cap_of(capl, m0)
            for mode in (MODES if capl == "c128" else ("geo_thr", "naive_topp")):
                ops[f"thr_{mode}_{capl}"] = (lambda mode=mode, cap=cap: k16.select_threshold(
                    lm, must, cap, BENCH_LAM, mode=mode, workspace=tw, **kw))
        m = paired(ops, gate)
        label = f"{model}_{length}_b{batch}"
        for op, us in m.items():
            rows.append(dict(state=label, model=model, length=length, batch=batch, tiles=T, units=U, budget_B=B,
                             primal_cap=cap_p, op=op, us=us, ratio_vs_principled=us / m["select_principled"],
                             ratio_vs_em_2B=us / m["em_2B"]))
        print(label, {k: round(v, 2) for k, v in m.items() if k in ("select_principled", "em_2B",
                                                                       "thr_geo_thr_c128", "thr_geo_thr_sq4")},
              flush=True)
        del st, lm, lme, fw, tw, ops
        torch.cuda.empty_cache()
    for length in DG_STATES:
        g.checkpoint()
        st = DgLike(length, gen)
        T, m0, must, cols, U = st.T, st.m0, st.must, st.cols, st.U
        B = prefix_budget(T, T - m0, 0.95)
        cap_p = min(m0, max(3, 2 * B))
        ext = st.fast_lse().clone()
        fw = k10.FloorWorkspace(U, T + 1, 128, cap_p, T, "cuda")
        tw = k16.ThresholdWorkspace(U, T + 1, 128, T, "cuda")
        ops = {"select_principled": lambda: k13.select_principled(ext, cols, cap_p, U * B, form="r1_geo_row",
                                                                  tiles=T, mandatory_tiles=must, workspace=fw,
                                                                  floor=0)}
        lmd = ext[:, :T].contiguous()
        for b, tag in ((B, "em_B"), (min(m0, 2 * B), "em_2B")):
            try:
                sw = k8.SelectWorkspace(lmd, b)
                k8.select_fused(lmd, must, 0., b, fixed=b, workspace=sw)
                ops[tag] = (lambda b=b, sw=sw: k8.select_fused(lmd, must, 0., b, fixed=b, workspace=sw))
            except Exception as e:                                 # noqa: BLE001 - recorded, not fatal
                print("dg EM unsupported", type(e).__name__, flush=True)
        for capl in BENCH_CAPS:
            cap = k16.cap_of(capl, m0)
            for mode in (MODES if capl == "c128" else ("geo_thr", "naive_topp")):
                ops[f"thr_{mode}_{capl}"] = (lambda mode=mode, cap=cap: k16.select_threshold(
                    ext, cols, cap, BENCH_LAM, mode=mode, tiles=T, mandatory_tiles=must, workspace=tw))
        m = paired(ops, gate)
        label = f"dg_{length}"
        for op, us in m.items():
            rows.append(dict(state=label, model="dg", length=length, batch=1, tiles=T, units=U, budget_B=B,
                             primal_cap=cap_p, op=op, us=us, ratio_vs_principled=us / m["select_principled"],
                             ratio_vs_em_2B=us / m["em_2B"] if "em_2B" in m else None))
        print(label, {k: round(v, 2) for k, v in m.items() if k in ("select_principled", "thr_geo_thr_c128")},
              flush=True)
        del st, ext, fw, tw, ops
        torch.cuda.empty_cache()
    with (out / "selector_bench.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    go = {}
    for st_ in GO_STATES:
        go[st_] = {r["op"]: r["ratio_vs_principled"] for r in rows if r["state"] == st_ and r["op"].startswith("thr_")}
    doc = dict(go_states=GO_STATES, go_ratio=GO_RATIO, ratios_at_go_states=go,
               timing="CUDA graph of 20 calls per op, 31 shuffled interleaved rounds, median per call; Gate asserts 0 "
                      "timed captures / compiles", lam=BENCH_LAM, caps=BENCH_CAPS, modes=MODES,
               primal="select_principled(r1_geo_row), cap min(m0, max(3, 2B)), total U B, floor 0, bos_subtract; "
                      "B = prefix_budget(T, 1, 0.95) (LLaDA / SDAR) / prefix_budget(T, T - m0, 0.95) (DG)",
               em="gate1_8_kernels.select_fused fixed count (EM@B, EM@2B) on exact BF16 discovery log masses (DG: "
                  "the fast-lse masses without the phantom; selector cost only)",
               seconds=time.time() - started, device=torch.cuda.get_device_name(), torch=torch.__version__,
               source_sha256=g.source_hashes(SOURCES), frozen_kernels=g.assert_frozen())
    g.write_public(out / "selector_bench.json", doc, exist_ok=True)
    return doc


# ----------------------------------------------------------------------------- ptxas
def ptxas(out):
    import re
    import tempfile
    import triton
    from experiments import gate1_16_kernels as k16
    tool = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"
    rows = []
    with tempfile.TemporaryDirectory(dir=g.private_dir(g.PRIVATE_CACHE / "ptx")) as td:
        for kern in k16.compiled_binaries():
            if True:
                ptx = kern.asm["ptx"]
                p = Path(td) / f"k{len(rows)}.ptx"
                p.write_text(ptx)
                r = subprocess.run([str(tool), "-arch=sm_90a", "-v", str(p), "-o", "/dev/null"], capture_output=True,
                                   text=True)
                regs = [int(x) for x in re.findall(r"Used (\d+) registers", r.stderr)]
                spills = [int(a) + int(b) for a, b in re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads",
                                                                 r.stderr)]
                try:
                    consts = dict(kern.src.constants)
                except Exception:                                   # noqa: BLE001 - metadata only
                    consts = {}
                rows.append(dict(index=len(rows), registers=max(regs) if regs else None, spill_bytes=sum(spills),
                                 ptxas_ok=r.returncode == 0, num_warps=kern.metadata.num_warps,
                                 n_spills_runtime=getattr(kern, "n_spills", None),
                                 n_regs_runtime=getattr(kern, "n_regs", None),
                                 constexprs={str(k): (v if isinstance(v, (int, float, bool)) else str(v))
                                             for k, v in consts.items()}))
    doc = dict(kernel="gate1_16_kernels._threshold_tail", binaries=rows, count=len(rows),
               zero_spills=bool(rows) and all(r["spill_bytes"] == 0 for r in rows),
               ptxas_ok=bool(rows) and all(r["ptxas_ok"] for r in rows), arch="sm_90a",
               note="every binary compiled in this Stage 1 process (tests run in a subprocess; chain + bench here)")
    g.write_public(out / "ptx_audit.json", doc, exist_ok=True)
    print("ptxas:", len(rows), "binaries, zero spills:", doc["zero_spills"], flush=True)
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("tests", "chain", "bench", "ptxas", "recompile", "all"))
    ap.add_argument("--out", type=Path, default=g.S1)
    ap.add_argument("--stop-hours", type=float, default=g.WORKER_CUTOFF_HOURS)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch = setup()
    from scripts.llada_value_compile_gate import Gate
    done = {}
    if args.what in ("tests", "all"):
        done["tests"] = tests(out)
    with torch.inference_mode(), Gate() as gate:
        if args.what in ("chain", "all"):
            done["chain"] = chain(out, gate)["all_replays_bitwise_equal"]
        if args.what in ("bench", "all"):
            bench(out, gate)
            done["bench"] = True
        if args.what == "recompile":
            done["recompile"] = recompile(out)["zero_recompiles_unseen"]
        if args.what in ("ptxas", "all"):
            done["ptxas"] = ptxas(out)["zero_spills"]
    g.write(out / f"stage1_{args.what}_complete.json", dict(status="complete", done=done, lease_hours=g.lease_hours(),
                                                            source_sha256=g.source_hashes(SOURCES)), exist_ok=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
