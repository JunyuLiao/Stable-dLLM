"""Gate 1.17 Stage 1: ``rel_topp`` / ``rel_damp`` selector audits, selector bench and the 128K dead-head microcheck
(host execution under the lease; outputs in ``stage1_kernels/attempt001/``).

``tests``     ``pytest -m cuda tests/test_gate1_17_kernels.py`` (CUDA parity of both modes on LLaDA 16Q/4KV, SDAR
              32Q/8KV, DG 32U/128R phantom, ``rel_topp`` bit-identical to Gate 1.16; 0 recompiles over 5 unseen widths;
              graph capture of the selector) -> ``cuda_tests.json``.
``chain``     one CUDA graph per (model, B, mode) of the full refresh chain ``fast_lse -> [bos phantom] ->
              select_threshold -> FoldLists.pack -> FoldedSparse`` (LLaDA / SDAR 32K, B = 1, 4, 8; DG 45K B = 1 with
              the paged pack + sparse FA4 + exact BOS merge, B = 4, 8 as the batched selector chain); replay must
              equal eager bit-for-bit with 0 compiles / captures during replays -> ``chain_capture.json``.
``recompile`` bucket-warmed audit: after one warm length per (BT, BC) bucket, 5 unseen lengths per model (LLaDA,
              SDAR, DG) and mode add 0 ``_cond_tail`` compiles -> ``recompile_audit.json``.
``bench``     CUDA-graphed selector latency (20 calls per graph, 31 shuffled interleaved rounds, Gate asserts 0 timed
              captures / compiles): ``rel_topp`` / ``rel_damp`` (``c128`` and ``sq4``, lambda 0.50) vs frozen Primal
              ``select_principled(r1_geo_row)`` (skip 0.95 budget) vs fused EM@B / EM@2B on LLaDA 32K / 128K
              (B = 1, 4, 8), SDAR 32K / 64K (B = 1, 4, 8), DG 45K / 128K -> ``selector_bench.csv``.
``deadhead``  synthetic 128K (LLaDA geometry, 2047 optional tiles) dead-head check: per sink mass (0.90 .. 0.999 BOS)
              and lambda, kept optional tiles per dead unit / per active (needle) unit and needle retention for
              ``rel_topp`` vs ``rel_damp`` (c128, sq4); CUDA vs FP64 reference parity -> ``deadhead.csv``.
``ptxas``     ``ptxas -v`` (sm_90a) of every ``_cond_tail`` binary compiled in this process -> ``ptx_audit.json``.
``all``       tests, chain, recompile, bench, deadhead, ptxas in one process; then ``selector_and_deadhead.csv``.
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
from experiments import gate1_17_common as g17  # noqa: E402

MODES = ("rel_topp", "rel_damp")
BENCH_CAPS = ("c128", "sq4")
BENCH_LAM = 0.50
LLADA_STATES = ((33856, 1), (33856, 4), (33856, 8), (131072, 1), (131072, 4), (131072, 8))
SDAR_STATES = ((33856, 1), (33856, 4), (33856, 8), (65536, 1), (65536, 4), (65536, 8))
DG_STATES = (45056, 131072)
GO_STATES = ("sdar_33856_b1", "llada_131072_b1")
GO_RATIO = 0.80
SINKS = (0.90, 0.97, 0.99, 0.995, 0.999)
DEAD_LAMS = (0.40, 0.50, 0.65, 0.80)
SOURCES = ("experiments/gate1_17_stage1.py", "experiments/gate1_17_kernels.py", "experiments/gate1_17_common.py",
           "experiments/gate1_16_stage1.py", "experiments/gate1_16_kernels.py", "experiments/gate1_13_kernels.py",
           "experiments/gate1_12_kernels.py", "experiments/gate1_11_kernels.py", "experiments/gate1_10_kernels.py",
           "experiments/gate1_9_kernels.py", "experiments/gate1_8_kernels.py", "tests/test_gate1_17_kernels.py")


def setup():
    g = g17.install()
    g17.assert_frozen()
    g17.checkpoint()
    os.umask(0o077)
    g.lease_env()
    g.repoint_g111()
    g.preimport()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    return torch


# ----------------------------------------------------------------------------- tests
def tests(out):
    env = dict(os.environ, PYTHONPATH=g17.PIN_OVERLAY + ":" + str(REPO))
    t0 = time.time()
    r = subprocess.run([g17.PIN_PYTHON, "-m", "pytest", "-q", "-m", "cuda", "-p", "no:cacheprovider",
                        "tests/test_gate1_17_kernels.py"], cwd=REPO, env=env, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    g17.write_public(out / "cuda_tests.json", dict(returncode=r.returncode, summary=tail, seconds=time.time() - t0,
                                                   command="pytest -q -m cuda tests/test_gate1_17_kernels.py",
                                                   source_sha256=g17.source_hashes(SOURCES)), exist_ok=True)
    print("cuda tests:", tail, flush=True)
    return r.returncode == 0


# ----------------------------------------------------------------------------- chain capture
def chain(out, gate):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_16_stage1 as st16
    from experiments import gate1_17_kernels as k17
    res = {}
    gen = torch.Generator(device="cuda").manual_seed(29)
    lam = BENCH_LAM
    for mode in MODES:
        for model, heads, kv in (("llada", 16, 4), ("sdar", 32, 8)):
            for batch in (1, 4, 8):
                g17.checkpoint()
                st = st16.LladaLike(heads, kv, 33856, batch, gen)
                cap = k17.cap_of("c128", st.m0)
                work = k17.ThresholdWorkspace(st.U, st.T, 32, st.T, "cuda")
                cons = k8.FoldedSparse(st.U, st.T, 1, st.scale, "cuda")

                def run():
                    lm = st.fast_lse()
                    keep = k17.select_threshold(lm, st.must, cap, lam, mode=mode, tiles=st.T,
                                                mandatory_tiles=st.must, bos=True, q=st.q, k=st.k, scale=st.scale,
                                                units_per_kv=heads // kv, workspace=work)
                    cons.pack(keep)
                    return cons(st.q, st.k, st.v)
                r = st16._capture(run, gate, lambda: (work.keep.clone(),))
                r["kept_optional_per_unit"] = float(work.keep[:, :st.m0].sum()) / st.U
                res[f"{mode}_{model}_33856_b{batch}"] = r
                del st, work, cons
                torch.cuda.empty_cache()
        for batch in (1, 4, 8):
            g17.checkpoint()
            st = st16.DgLike(45056, gen)
            cap = k17.cap_of("c128", st.m0)
            if batch == 1:
                res[f"{mode}_dg_45056_b1"] = _dg_full_chain(st, cap, lam, mode, gate)
            else:
                ext = st.fast_lse().repeat(batch, 1, 1).contiguous()
                work = k17.ThresholdWorkspace(st.U * batch, st.T + 1, 128, st.T, "cuda")

                def run(ext=ext, work=work, st=st):
                    st.fast_lse()
                    ext.copy_(st.ext.repeat(batch, 1, 1))
                    return k17.select_threshold(ext, st.cols, cap, lam, mode=mode, tiles=st.T,
                                                mandatory_tiles=st.must, workspace=work)
                res[f"{mode}_dg_45056_b{batch}_selector_chain"] = st16._capture(
                    run, gate, lambda work=work: (work.keep.clone(),))
            del st
            torch.cuda.empty_cache()
    doc = dict(chains=res, modes=MODES, lam=lam, cap="c128",
               all_captured=all(r["captured"] for r in res.values()),
               all_replays_bitwise_equal=all(r["replay_equal"] for r in res.values()),
               all_zero_replay_capture_compile=all(r["replay_gate_delta_zero"] for r in res.values()),
               models=["llada", "sdar", "dg"],
               note=("one CUDA graph per (mode, model, B) of the full refresh chain; batched requests share one length "
                     "(KV-head groups); DG B = 4 / 8 capture the batched selector chain (fast_lse + phantom + "
                     "select_threshold over 32 B units); DG B = 1 adds the paged pack, sparse FA4 and the exact BOS-0 "
                     "merge"))
    g17.write_public(out / "chain_capture.json", doc, exist_ok=True)
    print("chain:", {k: (v["replay_equal"], v["replay_gate_delta_zero"]) for k, v in res.items()}, flush=True)
    return doc


def _dg_full_chain(st, cap, lam, mode, gate):
    import torch
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_16_stage1 as st16
    from experiments import gate1_17_kernels as k17
    from experiments.gate1_7_latency import Geometry
    from experiments.gate1_8_latency import OPERATOR
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    G = Geometry("diffusiongemma", st.length, st.m0, gqa)
    G.plant_stress(11)
    cache, table, q = G.cache_native, G.table, G.q3[0]
    T, m0 = G.tiles, st.m0
    units = G.h * math.ceil(G.n / 128)
    f8 = k10.FP8Keys(G.hk, st.length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    ext = torch.empty((units, T + 1, 128), device="cuda")
    bos_buf = torch.full((G.h, math.ceil(G.n / 128) * 128), -float("inf"), device="cuda")
    work = k17.ThresholdWorkspace(units, T + 1, 128, T, "cuda")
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
        keep = k17.select_threshold(ext, cols, cap, lam, mode=mode, tiles=T, mandatory_tiles=G.mandatory,
                                    workspace=work)
        packed = G.pack(keep)
        kept = G.sparse(1, packed, True)
        return g7.bos_merge_v2(G.q3[1], G.cache, keep, kept.value, kept.log_z, 1., wk, tail=False)
    r = st16._capture(run, gate, lambda: (work.keep.clone(),))
    r["kept_optional_per_unit"] = float(work.keep[:, :m0].sum()) / units
    del G
    return r


# ----------------------------------------------------------------------------- recompile
def recompile(out):
    """After one warm length per power-of-two (BT, BC, BK) bucket, 5 unseen lengths per model add 0 compiles."""
    import torch
    from experiments import gate1_16_stage1 as st16
    from experiments import gate1_17_kernels as k17
    gen = torch.Generator(device="cuda").manual_seed(31)
    res = {}

    def run_llada(heads, kv, length, mode, capl="c128"):
        st = st16.LladaLike(heads, kv, length, 1, gen)
        k17.select_threshold(st.fast_lse(), st.must, k17.cap_of(capl, st.m0), BENCH_LAM, mode=mode, tiles=st.T,
                             mandatory_tiles=st.must, bos=True, q=st.q, k=st.k, scale=st.scale,
                             units_per_kv=heads // kv)
        torch.cuda.synchronize()
        return st.T

    for mode in MODES:
        for model, heads, kv in (("llada", 16, 4), ("sdar", 32, 8)):
            warm = [run_llada(heads, kv, L, mode) for L in (33856, 61504)]      # BT 1024, BC 128, BK 1024
            before = len(k17.compiled_binaries())
            unseen = [run_llada(heads, kv, L, mode) for L in (36160, 41024, 45120, 50240, 57344)]
            after = len(k17.compiled_binaries())
            res[f"{mode}_{model}"] = dict(warm_widths=warm, unseen_widths=unseen, unseen_compiles=after - before)
        st = st16.DgLike(45056, gen)
        k17.select_threshold(st.fast_lse(), st.cols, k17.cap_of("c128", st.m0), BENCH_LAM, mode=mode, tiles=st.T,
                             mandatory_tiles=st.must)
        torch.cuda.synchronize()
        del st
        before = len(k17.compiled_binaries())
        widths = []
        for L in (41024, 47168, 51200, 55360, 60416):
            st = st16.DgLike(L, gen)
            k17.select_threshold(st.fast_lse(), st.cols, k17.cap_of("c128", st.m0), BENCH_LAM, mode=mode,
                                 tiles=st.T, mandatory_tiles=st.must)
            torch.cuda.synchronize()
            widths.append(st.T + 1)
            del st
        res[f"{mode}_dg"] = dict(unseen_widths=widths, unseen_compiles=len(k17.compiled_binaries()) - before)
    doc = dict(results=res, zero_recompiles_unseen=all(r["unseen_compiles"] == 0 for r in res.values()),
               unseen_lengths_per_model=5,
               rule=("constexpr block sizes BT / BC / BK are power-of-two buckets; every runtime dimension (T, R, CAP, "
                     "TK, MK0, MK1, LAM) is do_not_specialize, so lengths never recompile inside a warmed bucket"))
    g17.write_public(out / "recompile_audit.json", doc, exist_ok=True)
    print("recompile:", json.dumps(res), flush=True)
    return doc


# ----------------------------------------------------------------------------- bench
def bench(out, gate):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_16_stage1 as st16
    from experiments import gate1_17_kernels as k17
    from experiments.gate1_13_stage1_bench import paired
    from experiments.gate1_bvsa_selectors import prefix_budget
    rows, started = [], time.time()
    gen = torch.Generator(device="cuda").manual_seed(17)
    states = [("llada", 16, 4, L, b) for L, b in LLADA_STATES] + [("sdar", 32, 8, L, b) for L, b in SDAR_STATES]
    for model, heads, kv, length, batch in states:
        g17.checkpoint()
        st = st16.LladaLike(heads, kv, length, batch, gen)
        T, m0, must, U = st.T, st.m0, st.must, st.U
        B = prefix_budget(T, 1, 0.95)
        cap_p = min(m0, max(3, 2 * B))
        lm = st.fast_lse().clone()
        lme = st.exact(torch.empty((U, T, 32), device="cuda")).clone()
        fw = k10.FloorWorkspace(U, T, 32, cap_p, T, "cuda")
        tw = k17.ThresholdWorkspace(U, T, 32, T, "cuda")
        kw = dict(tiles=T, mandatory_tiles=must, bos=True, q=st.q, k=st.k, scale=st.scale, units_per_kv=heads // kv)
        ops = {"select_principled": lambda: k13.select_principled(lm, must, cap_p, U * B, form="r1_geo_row",
                                                                  batch=batch, workspace=fw, floor=0, **kw)}
        for b, tag in ((B, "em_B"), (min(m0, 2 * B), "em_2B")):
            sw = k8.SelectWorkspace(lme, b)
            ops[tag] = (lambda b=b, sw=sw: k8.select_fused(lme, must, 0., b, fixed=b, workspace=sw))
        for capl in BENCH_CAPS:
            cap = k17.cap_of(capl, m0)
            for mode in MODES:
                ops[f"{mode}_{capl}"] = (lambda mode=mode, cap=cap: k17.select_threshold(
                    lm, must, cap, BENCH_LAM, mode=mode, workspace=tw, **kw))
        m = paired(ops, gate)
        label = f"{model}_{length}_b{batch}"
        for op, us in m.items():
            rows.append(dict(kind="selector", state=label, model=model, length=length, batch=batch, tiles=T,
                             units=U, budget_B=B, primal_cap=cap_p, op=op, lam=BENCH_LAM, us=us,
                             ratio_vs_principled=us / m["select_principled"], ratio_vs_em_2B=us / m["em_2B"]))
        print(label, {k: round(v, 2) for k, v in m.items()}, flush=True)
        del st, lm, lme, fw, tw, ops
        torch.cuda.empty_cache()
    for length in DG_STATES:
        g17.checkpoint()
        st = st16.DgLike(length, gen)
        T, m0, must, cols, U = st.T, st.m0, st.must, st.cols, st.U
        B = prefix_budget(T, T - m0, 0.95)
        cap_p = min(m0, max(3, 2 * B))
        ext = st.fast_lse().clone()
        fw = k10.FloorWorkspace(U, T + 1, 128, cap_p, T, "cuda")
        tw = k17.ThresholdWorkspace(U, T + 1, 128, T, "cuda")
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
            cap = k17.cap_of(capl, m0)
            for mode in MODES:
                ops[f"{mode}_{capl}"] = (lambda mode=mode, cap=cap: k17.select_threshold(
                    ext, cols, cap, BENCH_LAM, mode=mode, tiles=T, mandatory_tiles=must, workspace=tw))
        m = paired(ops, gate)
        label = f"dg_{length}"
        for op, us in m.items():
            rows.append(dict(kind="selector", state=label, model="dg", length=length, batch=1, tiles=T, units=U,
                             budget_B=B, primal_cap=cap_p, op=op, lam=BENCH_LAM, us=us,
                             ratio_vs_principled=us / m["select_principled"],
                             ratio_vs_em_2B=us / m["em_2B"] if "em_2B" in m else None))
        print(label, {k: round(v, 2) for k, v in m.items()}, flush=True)
        del st, ext, fw, tw, ops
        torch.cuda.empty_cache()
    _write_csv(out / "selector_bench.csv", rows)
    go = {s: {r["op"]: r["ratio_vs_principled"] for r in rows if r["state"] == s and r["op"].startswith("rel_")}
          for s in GO_STATES}
    doc = dict(go_states=GO_STATES, go_ratio=GO_RATIO, ratios_at_go_states=go,
               timing="CUDA graph of 20 calls per op, 31 shuffled interleaved rounds, median per call; Gate asserts 0 "
                      "timed captures / compiles", lam=BENCH_LAM, caps=BENCH_CAPS, modes=MODES,
               primal="select_principled(r1_geo_row), cap min(m0, max(3, 2B)), total U B, floor 0, bos_subtract; "
                      "B = prefix_budget(T, 1, 0.95) (LLaDA / SDAR) / prefix_budget(T, T - m0, 0.95) (DG)",
               em="gate1_8_kernels.select_fused fixed count (EM@B, EM@2B) on exact BF16 discovery log masses (DG: "
                  "the fast-lse masses without the phantom; selector cost only)",
               seconds=time.time() - started, device=torch.cuda.get_device_name(), torch=torch.__version__,
               source_sha256=g17.source_hashes(SOURCES), frozen_kernels=g17.assert_frozen())
    g17.write_public(out / "selector_bench.json", doc, exist_ok=True)
    return rows


# ----------------------------------------------------------------------------- dead-head microcheck
def deadhead(out):
    import torch
    from experiments import gate1_17_kernels as k17
    rows = []
    units, active, rows_per_unit = 64, 16, 32
    length = 131072
    T = math.ceil(length / 64)
    m0 = T - 1
    parity_ok, parity_checked = True, 0
    for sink in SINKS:
        gen = torch.Generator().manual_seed(int(sink * 1e4))
        lm, cols, hot = k17.deadhead_problem(units, T, rows_per_unit, sink_mass=sink, active_units=active, gen=gen)
        lmc = lm.cuda()
        work = k17.ThresholdWorkspace(units, T, rows_per_unit, T, "cuda")
        for capl in BENCH_CAPS:
            cap = k17.cap_of(capl, m0)
            for lam in DEAD_LAMS:
                for mode in MODES:
                    keep = k17.select_threshold(lmc, cols, cap, lam, mode=mode, tiles=T, mandatory_tiles=cols,
                                                workspace=work).clone().cpu()
                    if capl == "c128" and lam in (0.50, 0.65):
                        ref = k17.cond_reference(lm, cols, cap, lam, mode=mode, tiles=T, mandatory_tiles=cols)
                        if not torch.equal(ref, keep):           # allow FP32-boundary units only (|S - lam| < 1e-5)
                            from experiments import gate1_13_kernels as k13
                            s = k17.cond_scores(k13.principled_intermediates(lm, cols, cap), mode)
                            bad = (ref != keep).any(1).nonzero().flatten().tolist()
                            parity_ok &= all(bool(((s[u] - lam).abs() < 1e-5).any()) for u in bad)
                        parity_checked += 1
                    kopt = keep[:, :m0].sum(1).double()
                    dead, act = kopt[active:], kopt[:active]
                    rows.append(dict(kind="deadhead", length=length, optional_tiles=m0, sink_mass=sink,
                                     r0=round(1 - sink, 6), cap_law=capl, cap=cap, lam=lam, mode=mode,
                                     zero_tile_cutoff_r0=(k17.zero_tile_cutoff(lam) if mode == "rel_damp" else 0.),
                                     dead_units=units - active, dead_kept_per_unit=float(dead.mean()),
                                     dead_zero_unit_rate=float((dead == 0).double().mean()),
                                     dead_cap_hit_rate=float((dead >= cap).double().mean()),
                                     active_units=active, active_kept_per_unit=float(act.mean()),
                                     needle_retained=float(keep[torch.arange(active), hot].double().mean()),
                                     layer_kept_fraction=float(kopt.sum()) / (units * m0)))
        del lmc, work
        torch.cuda.empty_cache()
    _write_csv(out / "deadhead.csv", rows)
    summ = {}
    for r in rows:
        if r["cap_law"] == "c128" and r["sink_mass"] == 0.995:
            summ.setdefault(f"lam{r['lam']:.2f}", {})[r["mode"]] = dict(dead_kept=r["dead_kept_per_unit"],
                                                                         needle=r["needle_retained"])
    doc = dict(geometry="LLaDA 128K: 2048 tiles (2047 optional + 1 mandatory), 64 units x 32 rows (48 dead, 16 "
                        "active needle units); the mandatory column carries the exact mandatory + BOS-0 sink mass",
               sinks=SINKS, lams=DEAD_LAMS, caps=BENCH_CAPS, cuda_vs_reference_parity=parity_ok,
               parity_cases=parity_checked, summary_c128_sink0995=summ,
               reduction_c128_sink0995={k: (v["rel_topp"]["dead_kept"] - v["rel_damp"]["dead_kept"])
                                        for k, v in summ.items()},
               source_sha256=g17.source_hashes(SOURCES))
    g17.write_public(out / "deadhead.json", doc, exist_ok=True)
    print("deadhead:", json.dumps(doc["summary_c128_sink0995"]), "parity", parity_ok, flush=True)
    return rows


# ----------------------------------------------------------------------------- ptxas
def ptxas(out):
    import re
    import tempfile
    import triton
    from experiments import gate1_17_kernels as k17
    tool = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"
    rows = []
    with tempfile.TemporaryDirectory(dir=g17.private_dir(g17.PRIVATE_CACHE / "ptx")) as td:
        for kern in k17.compiled_binaries():
            p = Path(td) / f"k{len(rows)}.ptx"
            p.write_text(kern.asm["ptx"])
            r = subprocess.run([str(tool), "-arch=sm_90a", "-v", str(p), "-o", "/dev/null"], capture_output=True,
                               text=True)
            regs = [int(x) for x in re.findall(r"Used (\d+) registers", r.stderr)]
            spills = [int(a) + int(b) for a, b in re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads",
                                                             r.stderr)]
            try:
                consts = dict(kern.src.constants)
            except Exception:                                       # noqa: BLE001 - metadata only
                consts = {}
            rows.append(dict(index=len(rows), registers=max(regs) if regs else None, spill_bytes=sum(spills),
                             ptxas_ok=r.returncode == 0, num_warps=kern.metadata.num_warps,
                             n_spills_runtime=getattr(kern, "n_spills", None),
                             n_regs_runtime=getattr(kern, "n_regs", None),
                             constexprs={str(k): (v if isinstance(v, (int, float, bool)) else str(v))
                                         for k, v in consts.items()}))
    doc = dict(kernel="gate1_17_kernels._cond_tail", binaries=rows, count=len(rows),
               zero_spills=bool(rows) and all(r["spill_bytes"] == 0 for r in rows),
               ptxas_ok=bool(rows) and all(r["ptxas_ok"] for r in rows), arch="sm_90a",
               note="every _cond_tail binary compiled in this Stage 1 process (both modes; chain, recompile, bench, "
                    "deadhead configurations; CUDA unit tests run in a subprocess)")
    g17.write_public(out / "ptx_audit.json", doc, exist_ok=True)
    print("ptxas:", len(rows), "binaries, zero spills:", doc["zero_spills"], flush=True)
    return doc


def _write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("tests", "chain", "bench", "deadhead", "ptxas", "recompile", "all"))
    ap.add_argument("--out", type=Path, default=g17.S1)
    ap.add_argument("--stop-hours", type=float, default=g17.WORKER_CUTOFF_HOURS)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch = setup()
    from scripts.llada_value_compile_gate import Gate
    done, sel, dead = {}, [], []
    if args.what in ("tests", "all"):
        done["tests"] = tests(out)
    with torch.inference_mode(), Gate() as gate:
        if args.what in ("chain", "all"):
            done["chain"] = chain(out, gate)["all_replays_bitwise_equal"]
        if args.what in ("recompile", "all"):
            done["recompile"] = recompile(out)["zero_recompiles_unseen"]
        if args.what in ("bench", "all"):
            sel = bench(out, gate)
            done["bench"] = True
        if args.what in ("deadhead", "all"):
            dead = deadhead(out)
            done["deadhead"] = True
        if args.what in ("ptxas", "all"):
            done["ptxas"] = ptxas(out)["zero_spills"]
        done["gate_final"] = gate.snapshot()
    if sel or dead:
        _write_csv(out / ("selector_and_deadhead.csv" if args.what == "all" else f"selector_and_deadhead_{args.what}.csv"),
                   sel + dead)
    g17.write(out / f"stage1_{args.what}_complete.json", dict(status="complete", gate="1.17", done=done,
                                                              lease_hours=g17.lease_hours(),
                                                              source_sha256=g17.source_hashes(SOURCES),
                                                              frozen_kernels=g17.assert_frozen()), exist_ok=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
