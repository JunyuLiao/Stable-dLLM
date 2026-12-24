"""Gate 3 Stage 1 (D-058): SDAR / LLaDA pure-systems serving polish on the frozen ``Primal R1-Geo(B) + fast_lse``.

``python -m experiments.gate3_stage1 profile <out.json>``
    Per-launch CUDA-graph timing of the frozen ``select_principled`` (normalise / rank / bos / tail / commit) and of
    the fast exact commit on the SDAR / LLaDA / DG selector geometries (diagnostic, unlocked or locked clock).
``python -m experiments.gate3_stage1 lse <out_dir>``
    1A: ``fast_lse`` launch sweep for SDAR KV-head counts (kv = 8 / 32 / 64), bitwise check vs the frozen launch on
    the benched and 5 unseen lengths, recompile count, PTX spill audit -> ``gate3_fast_lse_adoption.json``.
``python -m experiments.gate3_stage1 selector <out_dir> [--real DIR ...]``
    1B: ``select_principled_fast`` keep-map parity vs frozen ``select_principled`` (synthetic ties, edge cases,
    planted geometries, real captured log masses) and the locked-clock bench -> ``selector_parity.json``,
    ``selector_fast_bench.csv``, ``selector_adoption.json``.
``python -m experiments.gate3_stage1 crossover <out_dir>``
    1C: locked-clock CUDA-graphed attention-module crossover (``L in {4K, 8K, 16K, 32K}``, B in {1, 4, 8}) of
    SplitDenseFused vs Primal@90 / Primal@95 (gate3 kernels) and EM@2B -> ``crossover_table.csv``.

Synthetic inputs only (random / planted K and Q on the model geometries) plus the real log masses captured from
exposed RULER-32K requests (``capture``): no Gate 2 reserve is opened.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate3_common as g3  # noqa: E402

GEOM = {"llada": dict(NH=16, NKV=4, D=128, rows=32), "sdar": dict(NH=32, NKV=8, D=128, rows=32)}


# ----------------------------------------------------------------------------- helpers
def smi():
    from experiments.gate1_18_e2e import smi as _smi
    return _smi()


class locked_clocks:
    """``sudo -n nvidia-smi -lgc f,f`` for a timing block; ALWAYS ``-rgc`` on exit (try/finally semantics via the
    context manager), the reset receipt is kept in ``info``."""

    def __init__(self, mhz=g3.LOCK_MHZ):
        self.mhz, self.info = int(mhz or 0), dict(locked=False)

    def _smi(self, *a):
        return subprocess.run(["sudo", "-n", "nvidia-smi", "-i", g3.GPU_UUID, *a], capture_output=True, text=True,
                              timeout=60)

    def __enter__(self):
        if self.mhz:
            r = self._smi("-lgc", f"{self.mhz},{self.mhz}")
            self.info = dict(locked=r.returncode == 0, mhz=self.mhz, stdout=r.stdout.strip()[-200:],
                             stderr=r.stderr.strip()[-200:], before=smi(), utc=g3.utc())
            if r.returncode != 0:
                self._smi("-rgc")
                raise SystemExit(f"clock lock failed: {r.stderr.strip()[-300:]}")
        return self.info

    def __exit__(self, *exc):
        if self.mhz:
            r = self._smi("-rgc")
            self.info.update(reset_returncode=r.returncode, after=smi(), reset_utc=g3.utc())
        return False


def time_ops(ops, rounds, repeats, gate, *, warmup=2, seed=None):
    """Capture every op once (2 eager warm-ups first), ``warmup`` untimed rounds, then ``rounds`` timed rounds in a
    fresh seeded random order every round. Gate asserts 0 timed captures / compiles. Returns (samples, results)."""
    import torch
    from collections import defaultdict
    graphs = {}
    for key, op in ops.items():
        for _ in range(2):
            op()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = op()
        graph.replay()
        torch.cuda.synchronize()
        graphs[key] = (graph, result)
    rng = random.Random(seed if seed is not None else 1729)
    order = list(graphs)
    for _ in range(warmup):
        for key in rng.sample(order, len(order)):
            for _ in range(repeats):
                graphs[key][0].replay()
    torch.cuda.synchronize()
    before = gate.snapshot()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = defaultdict(list)
    for _ in range(rounds):
        for key in rng.sample(order, len(order)):
            g = graphs[key][0]
            start.record()
            for _ in range(repeats):
                g.replay()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end) * 1000 / repeats)
    after = gate.snapshot()
    assert before == after, (before, after)
    return dict(samples), {k: v[1] for k, v in graphs.items()}, before


def med(x):
    import numpy as np
    return float(np.median(np.asarray(x)))


def build(model, batch, length, *, seed=11, planted=False):
    """Random (optionally planted) Q / K / FP8 keys and the fast-lse log masses of one selector geometry."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate3_kernels as k3
    G = GEOM[model]
    NH, NKV, D = G["NH"], G["NKV"], G["D"]
    T = math.ceil(length / 64)
    m0 = T - 1
    U, KV = batch * NH, batch * NKV
    gen = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    q = torch.randn((U, 32, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    if planted:                                    # needles: a few strongly aligned key tiles per KV head
        for h in range(KV):
            for j in torch.randint(0, m0, (6,), generator=torch.Generator().manual_seed(seed + h)).tolist():
                k[h, 64 * j:64 * j + 8] = q[h * (NH // NKV), :8].mean(0, keepdim=True).to(k.dtype) * 2
        k[:, 0] *= 4                               # BOS-like sink
    f8 = k10.FP8Keys(KV, length + 64, D, "cuda").extend(k, 64 * m0)
    lm = torch.empty((U, T, 32), device="cuda")
    k3.fast_lse(q, k, f8.buf, f8.chan, D ** -.5, m0, length, out=lm)
    return dict(q=q, k=k, f8=f8, lm=lm, T=T, m0=m0, U=U, KV=KV, NH=NH, scale=D ** -.5)


def primal_args(T, m0, NH, batch, skip):
    from experiments.gate1_18_screen import primal_plan
    from experiments.gate1_bvsa_selectors import prefix_budget
    parm, quota, cap, floor = primal_plan(prefix_budget(T, 1, skip), m0, NH)
    return dict(cap=cap, total=NH * quota, floor=floor, bos=parm.bos, form=parm.rank)


# ----------------------------------------------------------------------------- profile
PROFILE_GEOMS = [("sdar", 1, 32768, .95), ("sdar", 1, 32768, .90), ("sdar", 4, 32768, .95), ("sdar", 8, 32768, .95),
                 ("sdar", 4, 32768, .90), ("sdar", 8, 32768, .90), ("sdar", 1, 65536, .95),
                 ("llada", 1, 32768, .95), ("llada", 4, 32768, .95), ("llada", 8, 32768, .95),
                 ("llada", 8, 32768, .90), ("llada", 1, 131072, .95), ("llada", 4, 131072, .95),
                 ("llada", 1, 131072, .90)]


def profile_geometry(model, batch, length, skip, gate, rounds, repeats):
    import torch
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_9_kernels as k9
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate3_kernels as k3
    x = build(model, batch, length)
    T, m0, U, NH = x["T"], x["m0"], x["U"], x["NH"]
    must = range(m0, T)
    a = primal_args(T, m0, NH, batch, skip)
    cap = a["cap"]
    ws = k10.FloorWorkspace(U, T, 32, cap, T, "cuda")
    wf = k10.FloorWorkspace(U, T, 32, cap, T, "cuda")
    lm, q, k = x["lm"], x["q"], x["k"]
    kw = dict(form=a["form"], tiles=T, mandatory_tiles=must, batch=batch, bos=a["bos"], q=q, k=k, scale=x["scale"],
              units_per_kv=NH // GEOM[model]["NKV"], floor=0)
    per = U // batch
    path = k3.frozen_path(per, ws.bc)
    width, rows = T, 32
    mode, qc, beta, crel, tau = k13._tail_args(a["form"])
    ops = {
        "frozen_total": lambda: k13.select_principled(lm, must, cap, a["total"], workspace=ws, **kw),
        "fast_total": lambda: k3.select_principled_fast(lm, must, cap, a["total"], workspace=wf, force=True, **kw),
        "normalize": lambda: g7._normalize_v2[(U, triton_cdiv(rows, 4))](lm, ws.total, ws.mand, width, rows, m0, T,
                                                                          k13._pow2(width), 4),
        "rank": lambda: g7._rank_v2[(U, triton_cdiv(width, 16))](lm, ws.total, ws.scores, width, rows, m0, T, 16,
                                                                  k13._pow2(rows)),
        "bos_fix": lambda: k9._bos_fix[(U,)](lm, ws.total, ws.mand, ws.scores, ws.pbos, q, k, width, rows, m0,
                                             q.stride(0), q.stride(1), k.stride(0), NH // GEOM[model]["NKV"],
                                             float(x["scale"]), k13._pow2(rows), q.shape[-1], num_warps=4),
        "tail": lambda: k13._principled_tail[(U,)](lm, ws.total, ws.mand, ws.scores, ws.pbos, ws.sorted, ws.rmat,
                                                   ws.ids, width, rows, cap, 0, beta, crel, tau, ws.bw, ws.bc,
                                                   k13._pow2(rows), 4 if rows <= 32 else 8, a["bos"], mode, qc,
                                                   num_warps=4 if width <= 256 else 8),
        "commit_fast": lambda: k3.rank_commit(wf, per, batch, cap, a["total"], must, path=path),
    }
    if path == k3.P_TORCH:
        ops["commit_frozen"] = lambda: k10._floor_commit_torch(ws, per, batch, cap, a["total"], None, 0, must, False)
    else:
        ops["commit_frozen"] = lambda: k10._floor_commit[(batch,)](
            ws.rmat, ws.ids, ws.sorted, ws.keep, per, cap, int(a["total"]), T, must.start, must.stop, -1, 0, ws.bw,
            ws.bc, k13._pow2(per), min(256, k13._pow2(T)), path == k3.P_SORT, False,
            num_warps=4 if k13._pow2(per) * ws.bc <= 1024 else 8)
    ref = k13.select_principled(lm, must, cap, a["total"], workspace=ws, **kw).clone()
    got = k3.select_principled_fast(lm, must, cap, a["total"], workspace=wf, force=True, **kw).clone()
    samples, _, _ = time_ops(ops, rounds, repeats, gate)
    m = {k_: med(v) for k_, v in samples.items()}
    rec = dict(model=model, batch=batch, length=length, skip=skip, tiles=T, units=U, per=per, cap=cap, bc=ws.bc,
               path=["sort", "search", "torch"][path], total=a["total"], keep_equal=bool(torch.equal(ref, got)),
               kept_optional_per_unit=float(ref[:, :m0].sum()) / U, median_us=m,
               fast_vs_frozen=m["fast_total"] / m["frozen_total"])
    print(json.dumps({k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in rec.items() if k_ != "median_us"}),
          {k_: round(v, 2) for k_, v in m.items()}, flush=True)
    del x, ws, wf
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def triton_cdiv(a, b):
    return (a + b - 1) // b


def cmd_profile(args):
    g3.setup_worker()
    import torch
    from scripts.llada_value_compile_gate import Gate
    out = Path(args.output).resolve()
    recs = []
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        for geo in PROFILE_GEOMS:
            g3.checkpoint()
            recs.append(profile_geometry(*geo, gate, args.rounds, args.repeats))
    doc = dict(gate="3", stage="stage1_profile", clock=clk, records=recs, **g3.git_identity(), utc=g3.utc())
    g3.write_public(out, doc, exist_ok=True)


# ----------------------------------------------------------------------------- 1A: fast_lse launch sweep
LSE_GEOMS = {8: (4096, 8192, 16384, 32768, 65536), 32: (32768, 65536), 64: (32768,)}
LSE_UNSEEN = (5000, 12345, 23456, 40000, 50432)
LSE_GRID = [dict(tpp=p_, tpi=i_, warps=w_, stages=s_) for p_ in (8, 16, 32, 64, 128) for i_ in (1, 2)
            for w_ in (4, 8) for s_ in (3,) if p_ % i_ == 0]


def lse_inputs(kv, length, seed=5):
    import torch
    from experiments import gate1_10_kernels as k10
    T = math.ceil(length / 64)
    m0 = T - 1
    gen = torch.Generator(device="cuda").manual_seed(seed + length + kv)
    k = torch.randn((kv, length, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
    q = torch.randn((4 * kv, 32, 128), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    k[:, :64] *= 3
    f8 = k10.FP8Keys(kv, length + 64, 128, "cuda").extend(k, 64 * m0)
    return q, k, f8, T, m0


def kernel_stats():
    """(registers, spills) of every compiled ``_llada_fast_lse`` variant in the JIT cache."""
    from experiments import gate1_13_kernels as k13
    out = []
    for dev_cache in k13._llada_fast_lse.device_caches.values():
        for kern in dev_cache[0].values():
            try:
                kern._init_handles()
            except Exception:                                           # noqa: BLE001
                pass
            out.append(dict(warps=kern.metadata.num_warps, stages=kern.metadata.num_stages,
                            registers=int(getattr(kern, "n_regs", -1)), spills=int(getattr(kern, "n_spills", -1))))
    return out


def cmd_lse(args):
    g3.setup_worker()
    import numpy as np
    import torch
    from experiments import gate1_13_kernels as k13
    from experiments import gate3_kernels as k3
    from experiments.gate1_7_latency import ratio_ci
    from scripts.llada_value_compile_gate import Gate
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    k13.require_adoption()
    rows, best = [], {}
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        for kv, lengths in LSE_GEOMS.items():
            for length in lengths:
                g3.checkpoint()
                q, k, f8, T, m0 = lse_inputs(kv, length)
                frozen_cfg = k13.llada_fast_launch(kv, T)
                outs = {}
                ref = torch.empty((4 * kv, T, 32), device="cuda")
                k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, 128 ** -.5, m0, length, out=ref)
                ops, exact = {}, {}
                for c in LSE_GRID:
                    key = f"tpp{c['tpp']}_tpi{c['tpi']}_w{c['warps']}_s{c['stages']}"
                    o = outs[key] = torch.empty_like(ref)
                    k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, 128 ** -.5, m0, length, out=o, cfg=c)
                    exact[key] = bool(torch.equal(o.view(torch.int32), ref.view(torch.int32)))
                    ops[key] = (lambda c=c, o=o: k13.llada_fp8_fast_lse_discovery(
                        q, k, f8.buf, f8.chan, 128 ** -.5, m0, length, out=o, cfg=c))
                ops["frozen"] = lambda: k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, 128 ** -.5, m0,
                                                                         length, out=ref)
                samples, _, _ = time_ops(ops, args.rounds, args.repeats, gate, seed=kv * 7 + length)
                fz = med(samples["frozen"])
                for key, v in samples.items():
                    rows.append(dict(kv=kv, length=length, tiles=T, config=key, us=med(v), vs_frozen=med(v) / fz,
                                     bitwise_equal=exact.get(key, True), frozen_config=json.dumps(frozen_cfg)))
                cands = [(med(samples[kk]), kk) for kk in exact if exact[kk]]
                tbest = min(cands)
                best[(kv, length)] = dict(config=tbest[1], us=tbest[0], frozen_us=fz,
                                          ratio=ratio_ci(samples[tbest[1]], samples["frozen"]),
                                          exact_configs=sum(exact.values()), configs=len(exact),
                                          frozen_config=frozen_cfg)
                print("lse", kv, length, "frozen", round(fz, 2), "best", tbest[1], round(tbest[0], 2),
                      "exact", sum(exact.values()), "/", len(exact), flush=True)
                del q, k, f8, outs, ops, ref
                torch.cuda.empty_cache()
    # adoption: one row per (kv, tile bin) = the best bitwise-exact config shared by the lengths of that row, adopted
    # only when it beats the frozen launch on every length of the row (median ratio < 0.98)
    parse = lambda key: dict(tpp=int(key.split("_")[0][3:]), tpi=int(key.split("_")[1][3:]),  # noqa: E731
                             warps=int(key.split("_")[2][1:]), stages=int(key.split("_")[3][1:]))
    adopted, decisions = [], []
    by_key = {}
    for r in rows:
        by_key.setdefault((r["kv"], r["config"]), {})[r["length"]] = r
    for kv, lengths in LSE_GEOMS.items():
        tl_ = [math.ceil(L / 64) for L in lengths]
        # one bin per benched length: upper edge = geometric midpoint to the next length (last: the frozen 1041)
        edges = [int(math.sqrt(a * b)) for a, b in zip(tl_, tl_[1:])] + [k13.TILE_BINS[1]]
        for b, L in zip(edges, lengths):
            ls = [L]
            scored = []
            for c in LSE_GRID:
                key = f"tpp{c['tpp']}_tpi{c['tpi']}_w{c['warps']}_s{c['stages']}"
                rr_ = [by_key[(kv, key)][L] for L in ls]
                if all(x["bitwise_equal"] for x in rr_):
                    scored.append((float(np.exp(np.mean(np.log([x["vs_frozen"] for x in rr_])))), key,
                                   max(x["vs_frozen"] for x in rr_)))
            gm, key, worst = min(scored)
            ok = worst < 0.98
            decisions.append(dict(kv=kv, max_tiles=b, lengths=ls, best=key, geomean_vs_frozen=gm,
                                  worst_vs_frozen=worst, adopted=ok))
            if ok:
                adopted.append(dict(max_kv=kv, max_tiles=b, **parse(key)))
    # unseen-length recompile check of the adopted rows (and the frozen rows) + spill audit
    k3.SDAR_ROWS = tuple(adopted)
    unseen = []
    with torch.inference_mode(), Gate() as gate:
        for kv in LSE_GEOMS:
            for L in LSE_UNSEEN:
                q, k, f8, T, m0 = lse_inputs(kv, L, seed=99)
                a = torch.empty((4 * kv, T, 32), device="cuda")
                b_ = torch.empty_like(a)
                k3.fast_lse(q, k, f8.buf, f8.chan, 128 ** -.5, m0, L, out=a)      # first call may compile a bin
                before = gate.snapshot()
                k3.fast_lse(q, k, f8.buf, f8.chan, 128 ** -.5, m0, L, out=a)
                k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, 128 ** -.5, m0, L, out=b_)
                unseen.append(dict(kv=kv, length=L, config=k3.fast_lse_launch(kv, T),
                                   bitwise_equal=bool(torch.equal(a.view(torch.int32), b_.view(torch.int32))),
                                   recompiles_on_repeat=gate.snapshot()["triton"] - before["triton"]))
                del q, k, f8, a, b_
        compiles_total = gate.snapshot()["triton"]
    stats = kernel_stats()
    doc = dict(gate="3", stage="stage1a_fast_lse_adoption", **g3.git_identity(), utc=g3.utc(), clock=clk,
               numerics=dict(k13.FAST_NUMERICS), frozen_table=[dict(r) for r in k13.LLADA_FAST_TABLE],
               adopted_rows=adopted, decisions=decisions, best_per_geometry={f"kv{k_}_L{L}": v for (k_, L), v in
                                                                            best.items()},
               unseen_lengths=unseen, unseen_bitwise_equal=all(u["bitwise_equal"] for u in unseen),
               unseen_recompiles=sum(u["recompiles_on_repeat"] for u in unseen),
               unseen_phase_compiles_total=compiles_total, compiled_variants=stats,
               zero_spills=all(s_["spills"] == 0 for s_ in stats),
               note="pure launch configuration of the frozen _llada_fast_lse kernel; a row is adopted only if every "
                    "length of its (kv, tile bin) is bitwise equal (int32 view) to the frozen launch and faster on "
                    "every length (median ratio < 0.98)")
    g3.write_public(out / "gate3_fast_lse_adoption.json", doc, exist_ok=True)
    with open(out / "fast_lse_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(dict(adopted=adopted, decisions=decisions, unseen_ok=doc["unseen_bitwise_equal"],
                          unseen_recompiles=doc["unseen_recompiles"], zero_spills=doc["zero_spills"]), indent=1))


# ----------------------------------------------------------------------------- 1B: in-situ real-tensor parity
def insitu_wrapper(stats, skips=(0.90, 0.95, 0.97)):
    """Wrap ``k13.select_principled`` (returns the frozen result unchanged): on every live call, re-run the frozen
    selector and ``select_principled_fast`` (+ the frozen search-path commit) on the SAME real log masses / q / k at
    the Primal plans of ``skips`` and count keep-map mismatches."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate3_kernels as k3
    from experiments.gate1_bvsa_selectors import prefix_budget
    orig = k13.select_principled

    def wrapped(log_mass, mandatory_cols, cap, total, **kw):
        keep = orig(log_mass, mandatory_cols, cap, total, **kw)
        ref0 = keep.clone()
        units, width, rows = log_mass.shape
        tiles, must = kw["tiles"], kw["mandatory_tiles"]
        batch = kw.get("batch", 1)
        m0 = must.start
        extra = {k_: v for k_, v in kw.items() if k_ not in ("workspace", "commit_sort")}
        plans = [("live", cap, total)]
        for sk in skips:
            B = prefix_budget(tiles, len(must), sk)
            q_ = min(m0, B)
            plans.append((f"p{int(round(sk * 100))}", min(m0, max(3, math.ceil(2 * B - 1e-9))), units * q_ // batch))
        for tag, c_, t_ in plans:
            capc = max(0, min(c_, width - len(mandatory_cols)))
            wsr = k10.FloorWorkspace(units, width, rows, capc, tiles, log_mass.device)
            ref = ref0 if tag == "live" else orig(log_mass, mandatory_cols, c_, t_, workspace=wsr, **extra).clone()
            wf = k10.FloorWorkspace(units, width, rows, capc, tiles, log_mass.device)
            fast = k3.select_principled_fast(log_mass, mandatory_cols, c_, t_, workspace=wf, force=True, **extra)
            ws2 = k10.FloorWorkspace(units, width, rows, capc, tiles, log_mass.device)
            srch = orig(log_mass, mandatory_cols, c_, t_, workspace=ws2, commit_sort=False, **extra)
            key = f"{tag}|U{units}|W{width}|R{rows}|cap{capc}|b{batch}"
            st = stats.setdefault(key, dict(calls=0, radix_mismatch=0, search_mismatch=0, kept_optional=0.))
            st["calls"] += 1
            st["radix_mismatch"] += int(not torch.equal(fast, ref))
            st["search_mismatch"] += int(not torch.equal(srch, ref))
            st["kept_optional"] += float(ref[:, :m0].sum()) / units
        return keep
    k13.select_principled = wrapped
    return orig


def cmd_insitu(args):
    """Real exposed RULER-32K requests (``--limit`` items, the frozen Primal arm only) under the in-situ wrapper."""
    import torch
    out = Path(args.output).resolve()
    g3.sealed_guard(args.model, args.panel, out)
    stats = {}
    t0 = time.time()
    if args.model == "sdar":
        g3.install()
        from experiments import gate1_16_sdar_runner as s16
        g3.setup_worker()
        insitu_wrapper(stats)
        s16.run(argparse.Namespace(panel=args.panel, target=args.target, output=out / "run", arms=[g3.PRIMAL_ARM],
                                   mode="audit", clean_limit=0, record_masks=0, limit=args.limit,
                                   stop_hours=g3.WORKER_CUTOFF_HOURS))
        pin = dict(active=True, configs=s16.pin_receipt())
    else:
        g3.install()
        from experiments import gate1_16_llada_runner as l16
        g3.setup_worker()
        insitu_wrapper(stats)

        def hook(r8):
            r8._gate3_limit = args.limit
        ns = argparse.Namespace(panel=args.panel, target=args.target, output=out / "run", arms=[g3.PRIMAL_ARM],
                                mode="screen", record_masks=0, stop_hours=g3.WORKER_CUTOFF_HOURS, limit=args.limit,
                                ids=None)
        l16.run(ns, rows_hook=hook)
        pin = None
    doc = dict(gate="3", stage="stage1b_insitu_parity", model=args.model, panel=args.panel, target=args.target,
               limit=args.limit, **g3.git_identity(), utc=g3.utc(), seconds=time.time() - t0, geometries=stats,
               calls=sum(v["calls"] for v in stats.values()),
               radix_mismatches=sum(v["radix_mismatch"] for v in stats.values()),
               search_mismatches=sum(v["search_mismatch"] for v in stats.values()), rmsnorm_pin=pin,
               note="exposed RULER-32K dev items (diagnostic capture, not a scored claim); every live refresh call of "
                    "every layer: frozen select_principled vs select_principled_fast (radix commit) and the frozen "
                    "search-path commit on the same real log masses, at the live plan and the 90/95/97 Primal plans")
    g3.write_public(out / f"insitu_parity_{args.model}.json", doc, exist_ok=True)
    print(json.dumps({k_: v for k_, v in doc.items() if k_ != "geometries"}, indent=1), flush=True)
    sys.stdout.flush()
    os._exit(0)


# ----------------------------------------------------------------------------- 1B: parity grid + bench
def synth_case(per, batch, T, kind, bos, gen, rows=32, D=128, dg=False):
    """Synthetic selector inputs: ``random`` log masses, ``ties`` (8 quantized levels -> heavy priority ties),
    ``dup`` (every unit a copy of unit 0 -> cross-unit ties), ``sharp`` (one dominant tile per row)."""
    import torch
    U = per * batch
    width = T + 1 if dg else T
    lm = torch.randn((U, width, rows), generator=gen) * 2
    if kind == "ties":
        lm = (lm * 2).round() / 2
    elif kind == "dup":
        lm = lm[:1].expand(U, width, rows).clone()
    elif kind == "sharp":
        lm = lm - 6
        hot = torch.randint(0, T - 1, (U, rows), generator=gen)
        lm.scatter_(1, hot[:, None, :], 8.)
    lm = lm.float().cuda().contiguous()
    q = (torch.randn((U, rows, D), generator=gen) * 3).to(torch.bfloat16).cuda() if bos else None
    k = torch.randn((max(U // 4, 1), 128, D), generator=gen).to(torch.bfloat16).cuda() if bos else None
    return lm, q, k


def parity_grid():
    cases = []
    for per in (16, 32):
        for batch in (1, 4, 8):
            for cap in (0, 9, 25, 50, 102, 204, 10 ** 6):
                for bos in (False, True):
                    for kind in ("random", "ties", "dup", "sharp"):
                        cases.append(dict(per=per, batch=batch, cap=cap, bos=bos, kind=kind, T=512, dg=False))
    for batch in (1,):                                         # DiffusionGemma layout (bos phantom column, 128 rows)
        for cap in (0, 64, 128, 256):
            for kind in ("random", "ties", "dup"):
                cases.append(dict(per=32, batch=batch, cap=cap, bos=False, kind=kind, T=704, dg=True))
    return cases


def run_parity(cases, totals=("quota", "big", "zero")):
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate3_kernels as k3
    gen = torch.Generator().manual_seed(20261212)
    res = dict(cases=0, radix_mismatch=0, search_mismatch=0, bc_seen=set(), paths_seen=set(), failures=[])
    for c in cases:
        rows = 128 if c["dg"] else 32
        lm, q, k = synth_case(c["per"], c["batch"], c["T"], c["kind"], c["bos"], gen, rows=rows, dg=c["dg"])
        U, width = lm.shape[:2]
        T = c["T"]
        m0 = T - (4 if c["dg"] else 1)
        cols = range(m0, width)
        must = range(m0, T)
        capc = max(0, min(c["cap"], width - len(cols)))
        for tt in totals:
            quota = max(1, capc // 2)
            total = dict(quota=c["per"] * quota, big=10 ** 7, zero=0)[tt]
            kw = dict(form="r1_geo_row", tiles=T, mandatory_tiles=must, batch=c["batch"], bos=c["bos"], q=q, k=k,
                      scale=128 ** -.5, units_per_kv=4, floor=0)
            wr = k10.FloorWorkspace(U, width, rows, capc, T, "cuda")
            ref = k13.select_principled(lm, cols, c["cap"], total, workspace=wr, **kw).clone()
            wf = k10.FloorWorkspace(U, width, rows, capc, T, "cuda")
            fast = k3.select_principled_fast(lm, cols, c["cap"], total, workspace=wf, force="radix", **kw).clone()
            ws = k10.FloorWorkspace(U, width, rows, capc, T, "cuda")
            srch = k13.select_principled(lm, cols, c["cap"], total, workspace=ws, commit_sort=False, **kw).clone()
            res["cases"] += 1
            res["bc_seen"].add(wr.bc)
            res["paths_seen"].add(["sort", "search", "torch"][k3.frozen_path(c["per"], wr.bc)])
            if not torch.equal(fast, ref):
                res["radix_mismatch"] += 1
                res["failures"].append(dict(c, total=tt, which="radix"))
            if not torch.equal(srch, ref):
                res["search_mismatch"] += 1
                res["failures"].append(dict(c, total=tt, which="search"))
        del lm, q, k
    res["bc_seen"], res["paths_seen"] = sorted(res["bc_seen"]), sorted(res["paths_seen"])
    return res


BENCH_GEOMS = PROFILE_GEOMS + [("sdar", 1, 32768, .97), ("llada", 1, 32768, .90), ("llada", 4, 32768, .90),
                               ("llada", 4, 131072, .90), ("llada", 1, 65536, .95), ("llada", 4, 65536, .95),
                               ("llada", 8, 65536, .95), ("sdar", 4, 65536, .95)]
DG_BENCH = [(45056, 64), (45056, 128), (90112, 64), (90112, 128), (131072, 64)]


def bench_geometry(model, batch, length, skip, gate, rounds, repeats, rows_out):
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate3_kernels as k3
    from experiments.gate1_7_latency import ratio_ci
    if model == "dg":
        T = math.ceil(length / 64)
        m0 = T - 4
        U = 32
        gen = torch.Generator().manual_seed(length)
        lm = (torch.randn((U, T + 1, 128), generator=gen) * 2).float().cuda()
        cols, must = range(m0, T + 1), range(m0, T)
        B = skip
        cap = min(m0, max(3, 2 * B))
        total = U * min(m0, B)
        kw = dict(form="r1_geo_row", tiles=T, mandatory_tiles=must, batch=1, bos=False, floor=0)
        width, nrows, per = T + 1, 128, U
        label = dict(model="dg", batch=1, length=length, skip=f"B{B}")
    else:
        x = build(model, batch, length)
        T, m0, U, NH = x["T"], x["m0"], x["U"], x["NH"]
        a = primal_args(T, m0, NH, batch, skip)
        cap, total, lm = a["cap"], a["total"], x["lm"]
        cols = must = range(m0, T)
        kw = dict(form=a["form"], tiles=T, mandatory_tiles=must, batch=batch, bos=a["bos"], q=x["q"], k=x["k"],
                  scale=x["scale"], units_per_kv=NH // GEOM[model]["NKV"], floor=0)
        width, nrows, per = T, 32, U // batch
        label = dict(model=model, batch=batch, length=length, skip=skip)
    ws = {v: k10.FloorWorkspace(U, width, nrows, cap, T, "cuda") for v in ("frozen", "search", "radix")}
    bc = ws["frozen"].bc
    path = k3.frozen_path(per, bc)
    ops = {"frozen": lambda: k13.select_principled(lm, cols, cap, total, workspace=ws["frozen"], **kw),
           "radix": lambda: k3.select_principled_fast(lm, cols, cap, total, workspace=ws["radix"], force="radix", **kw)}
    if path != k3.P_TORCH:
        ops["search"] = lambda: k3.select_principled_fast(lm, cols, cap, total, workspace=ws["search"],
                                                          force="search", **kw)
    keeps = {v: op().clone() for v, op in ops.items()}
    exact = {v: bool(torch.equal(keeps[v], keeps["frozen"])) for v in ops}
    samples, _, _ = time_ops(ops, rounds, repeats, gate, seed=length + batch)
    m = {v: med(samples[v]) for v in ops}
    best = min((m[v], v) for v in ops if exact[v])[1]
    rec = dict(label, per=per, bc=bc, cap=cap, frozen_path=["sort", "search", "torch"][path], frozen_us=m["frozen"],
               radix_us=m["radix"], search_us=m.get("search"), exact=exact, best=best, best_us=m[best],
               best_vs_frozen=ratio_ci(samples[best], samples["frozen"]))
    for v in ops:
        rows_out.append(dict(label, per=per, bc=bc, cap=cap, frozen_path=rec["frozen_path"], variant=v, us=m[v],
                             vs_frozen=m[v] / m["frozen"], bitwise_equal=exact[v]))
    print("bench", label, "frozen %.1f radix %.1f search %s -> %s" % (
        m["frozen"], m["radix"], "%.1f" % m["search"] if "search" in m else "-", best), flush=True)
    torch.cuda.empty_cache()
    return rec


def cmd_selector(args):
    g3.setup_worker()
    import torch
    from scripts.llada_value_compile_gate import Gate
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with torch.inference_mode():
        par = run_parity(parity_grid())
    print("parity", {k_: v for k_, v in par.items() if k_ != "failures"}, par["failures"][:5], flush=True)
    recs, rows = [], []
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        for geo in BENCH_GEOMS:
            g3.checkpoint()
            recs.append(bench_geometry(*geo, gate, args.rounds, args.repeats, rows))
        for length, B in DG_BENCH:
            recs.append(bench_geometry("dg", 1, length, B, gate, args.rounds, args.repeats, rows))
    adopted = []
    seen = {}
    for r in recs:
        key = (r["per"], r["bc"], r["batch"])
        if r["best"] != "frozen" and r["best_vs_frozen"]["ci_hi"] < 1.0:
            seen.setdefault(key, []).append(r)
        else:
            seen.setdefault(key, []).append(dict(r, best="frozen"))
    for key, rs in seen.items():
        choices = {x["best"] for x in rs}
        if len(choices) == 1 and "frozen" not in choices:          # every benched instance agrees and wins
            adopted.append(dict(per=key[0], bc=key[1], batch=key[2], commit=choices.pop(), warps=0,
                                evidence=[dict(model=x["model"], length=x["length"], skip=x["skip"],
                                               ratio=x["best_vs_frozen"]) for x in rs]))
    insitu = {}
    for m_ in ("sdar", "llada"):
        f = out / "insitu" / m_ / f"insitu_parity_{m_}.json"
        if f.exists():
            d = json.loads(f.read_text())
            insitu[m_] = dict(calls=d["calls"], radix_mismatches=d["radix_mismatches"],
                              search_mismatches=d["search_mismatches"])
    doc = dict(gate="3", stage="stage1b_selector", **g3.git_identity(), utc=g3.utc(), clock=clk, seconds=time.time() - t0,
               parity=dict({k_: v for k_, v in par.items() if k_ != "failures"}, failures=par["failures"][:20]),
               insitu=insitu, bench=recs, adopted=adopted,
               keep_map_mismatches_total=par["radix_mismatch"] + par["search_mismatch"] + sum(
                   v["radix_mismatches"] + v["search_mismatches"] for v in insitu.values()),
               rule="per (per-request units, bc, batch): adopt the fastest bitwise-equal commit only if it beats the "
                    "frozen select_principled with round-bootstrap CI hi < 1.0 on every benched instance; else "
                    "dispatch to the frozen select_principled")
    g3.write_public(out / "selector_adoption.json", doc, exist_ok=True)
    with open(out / "selector_fast_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(dict(adopted=[(a["per"], a["bc"], a["batch"], a["commit"]) for a in adopted],
                          mismatches=doc["keep_map_mismatches_total"]), indent=1))


# ----------------------------------------------------------------------------- 1C: dense-fallback crossover
CROSS_LENGTHS = (4096, 8192, 16384, 32768, 65536, 131072)
RATE_LEAVES = {
    "sdar": "results/gate1_16_dual_topp_20261210/stage2_screen/attempt001/sdar_ruler32k/geo_2_disc-fast",
    "llada": "results/gate1_16_dual_topp_20261210/stage2_screen/attempt001/llada_ruler32k/geo_2_disc-fast"}


def observed_rates(model):
    from experiments import gate1_16_e2e as e16
    return e16.rates(REPO / RATE_LEAVES[model], model)


def crossover_config(model, batch, length, gate, args, rates, rows):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate3_kernels as k3
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import ratio_ci
    G = GEOM[model]
    NH, NKV, D = G["NH"], G["NKV"], G["D"]
    x = build(model, batch, length, planted=True)
    T, m0, U, KV, scale = x["T"], x["m0"], x["U"], x["KV"], x["scale"]
    q, K, f8 = x["q"], x["k"], x["f8"]
    gen = torch.Generator(device="cuda").manual_seed(13)
    V = torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    must = range(m0, T)
    lm8 = torch.empty((U, T, 32), device="cuda")
    plans = {f"primal@{int(sk * 100)}": primal_args(T, m0, NH, batch, sk) for sk in (0.90, 0.95)}
    fws = {a: k10.FloorWorkspace(U, T, 32, p_["cap"], T, "cuda") for a, p_ in plans.items()}
    sel_kw = lambda p_: dict(form=p_["form"], tiles=T, mandatory_tiles=must, batch=batch, bos=p_["bos"], q=q,  # noqa
                             k=K, scale=scale, units_per_kv=NH // NKV, floor=0)
    maps = {}
    for a, p_ in plans.items():
        k3.fast_lse(q, K, f8.buf, f8.chan, scale, m0, length, out=lm8)
        maps[a] = k3.select_principled_fast(lm8, must, p_["cap"], p_["total"], workspace=fws[a],
                                            **sel_kw(p_)).clone()
    from experiments.gate1_bvsa_selectors import prefix_budget
    b2 = min(m0, 2 * prefix_budget(T, 1, 0.95))
    lm = torch.empty((U, T, 32), device="cuda")
    cfg = k8.discovery_launch(disc_table(), T * batch)
    sw = k8.SelectWorkspace(lm, b2)
    maps["em2b"] = k8.select_fused(k8.llada_gqa_exact_discovery(q, K, scale, out=lm, **cfg), must, 0., b2, fixed=b2,
                                   workspace=sw).clone()
    cand = {}
    dense = {s_: k8.SplitDenseFused(U, KV, length, s_, scale, "cuda") for s_ in (1, 2, 4, 8, 16, 32)}
    for s_, op in dense.items():
        cand[f"dense|s{s_}"] = (lambda op=op: op(q, K, V))
    for a, mp in maps.items():
        for s_ in (1, 2, 4, 8):
            c = k8.FoldedSparse(U, T, s_, scale, "cuda", bos=a != "em2b")
            c.pack(mp)
            cand[f"{a}|s{s_}"] = (lambda c=c: c(q, K, V))
    samples, _, _ = time_ops(cand, 5, 5, gate, warmup=1)
    mc = {k_: med(v) for k_, v in samples.items()}
    best = {}
    for k_, v in mc.items():
        a = k_.split("|")[0]
        if a not in best or v < mc[best[a]]:
            best[a] = k_
    del cand, samples
    dense_op = dense[int(best["dense"].split("|s")[1])]
    cons = {}
    for a, mp in maps.items():
        c = k8.FoldedSparse(U, T, int(best[a].split("|s")[1]), scale, "cuda", bos=a != "em2b")
        c.pack(mp)
        cons[a] = c
    ops = {"dense": lambda: dense_op(q, K, V)}
    for a in maps:
        ops[f"{a}|held"] = (lambda c=cons[a]: c(q, K, V))
    for a, p_ in plans.items():
        def refresh(a=a, p_=p_):
            xx = k3.fast_lse(q, K, f8.buf, f8.chan, scale, m0, length, out=lm8)
            keep = k3.select_principled_fast(xx, must, p_["cap"], p_["total"], workspace=fws[a], **sel_kw(p_))
            cons[a].pack(keep)
            return cons[a](q, K, V)
        ops[f"{a}|refresh"] = refresh

    def em_refresh():
        xx = k8.llada_gqa_exact_discovery(q, K, scale, out=lm, **cfg)
        cons["em2b"].pack(k8.select_fused(xx, must, 0., b2, fixed=b2, workspace=sw))
        return cons["em2b"](q, K, V)
    ops["em2b|refresh"] = em_refresh
    ops["fp8_commit"] = _commit_op(f8, K, 64 * m0 - 64, 64 * m0 - 32)
    samples, _, untimed = time_ops(ops, args.rounds, args.repeats, gate, seed=length * 3 + batch)
    S = {k_: np.asarray(v) for k_, v in samples.items()}
    out = dict(model=model, batch=batch, length=length, tiles=T, m0=m0,
               splits={a: best[a] for a in best}, median_us={k_: med(v) for k_, v in samples.items()},
               kept_optional_per_unit={a: float(mp[:, :m0].sum()) / U for a, mp in maps.items()})
    for ftag, f, nc in (("f0.25", 0.25, rates["calls_per_canvas"]), ("observed", rates["f"],
                                                                       rates["calls_per_canvas"])):
        amort = {"dense": S["dense"]}
        for a in maps:
            amort[a] = (1 - f) * S[f"{a}|held"] + f * S[f"{a}|refresh"]
            if a != "em2b":
                amort[a] = amort[a] + S["fp8_commit"] / nc
        for a in maps:
            r_ = ratio_ci(amort[a], amort["dense"])
            rows.append(dict(model=model, batch=batch, length=length, f_mode=ftag, f=round(f, 4),
                             calls_per_canvas=round(nc, 3), arm=a, amortized_us=float(np.median(amort[a])),
                             dense_us=float(np.median(amort["dense"])), ratio_vs_dense=r_["ratio"],
                             ci_lo=r_["ci_lo"], ci_hi=r_["ci_hi"], held_us=out["median_us"][f"{a}|held"],
                             refresh_us=out["median_us"].get(f"{a}|refresh"),
                             kept_optional_per_unit=out["kept_optional_per_unit"][a],
                             sparse_beats_dense=bool(r_["ci_hi"] < 1.0)))
    print("cross", model, batch, length, {a: round(out["median_us"][f"{a}|held"], 1) for a in maps},
          "dense", round(out["median_us"]["dense"], 1),
          {r_["arm"]: round(r_["ratio_vs_dense"], 3) for r_ in rows[-len(maps):]}, flush=True)
    del x, V, cons, dense, ops, maps
    gc.collect()
    torch.cuda.empty_cache()
    return out


def lstar(rows):
    """Per (model, batch, f_mode, arm): smallest benched L with ratio CI hi < 1, and the log-linear interpolated
    break-even L* between the last losing and first winning grid point."""
    out = []
    keys = sorted({(r["model"], r["batch"], r["f_mode"], r["arm"]) for r in rows})
    for key in keys:
        rr = sorted((r for r in rows if (r["model"], r["batch"], r["f_mode"], r["arm"]) == key),
                    key=lambda r: r["length"])
        first = next((r["length"] for r in rr if r["sparse_beats_dense"]), None)
        interp = None
        for a, b in zip(rr, rr[1:]):
            if a["ratio_vs_dense"] >= 1.0 > b["ratio_vs_dense"]:
                la, lb = math.log(a["length"]), math.log(b["length"])
                t = (a["ratio_vs_dense"] - 1.0) / (a["ratio_vs_dense"] - b["ratio_vs_dense"])
                interp = int(round(math.exp(la + t * (lb - la))))
        if rr and rr[0]["ratio_vs_dense"] < 1.0:
            interp = f"<={rr[0]['length']}"
        out.append(dict(model=key[0], batch=key[1], f_mode=key[2], arm=key[3], first_winning_length=first,
                        lstar_interpolated=interp,
                        ratios={r["length"]: round(r["ratio_vs_dense"], 4) for r in rr}))
    return out


def cmd_crossover(args):
    g3.setup_worker()
    import torch
    from experiments import gate3_kernels as k3
    from scripts.llada_value_compile_gate import Gate
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    adopt = Path(args.adoption).resolve() if args.adoption else out
    k3.install_fast_lse_adoption(adopt / "lse" / "gate3_fast_lse_adoption.json")
    k3.install_selector_adoption(adopt / "selector_adoption.json")
    rates = {m_: observed_rates(m_) for m_ in ("sdar", "llada")}
    rows, recs = [], []
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        for model in args.models:
            for batch in (1, 4, 8):
                for length in CROSS_LENGTHS:
                    if length > args.max_length.get(model, 131072) or (args.lengths and length not in args.lengths):
                        continue
                    g3.checkpoint()
                    try:
                        recs.append(crossover_config(model, batch, length, gate, args, rates[model], rows))
                    except torch.cuda.OutOfMemoryError as e:
                        recs.append(dict(model=model, batch=batch, length=length, status="oom", error=str(e)[:200]))
                        gc.collect()
                        torch.cuda.empty_cache()
        final = gate.snapshot()
    doc = dict(gate="3", stage="stage1c_crossover", **g3.git_identity(), utc=g3.utc(), clock=clk, rates=rates,
               configs=recs, lstar=lstar(rows), gate_final=final,
               method="per-layer attention module (identical geometry every layer; module = layers x per-layer): "
                      "dense SplitDenseFused (best split) vs Primal@90/95 = (1-f) held FoldedSparse + f (gate3 "
                      "fast_lse + select_principled_fast + FoldLists.pack + FoldedSparse) + FP8 commit / (N/C), and "
                      "EM@2B = (1-f) held + f (exact BF16 GQA discovery + select_fused fixed 2B + pack + consumer); "
                      "planted synthetic K / Q (each rule's own map), locked SM clock, CUDA-graph replays, fresh "
                      "seeded random order per round, Gate asserts 0 timed captures / compiles")
    g3.write_public(out / "crossover.json", doc, exist_ok=True)
    with open(out / "crossover_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in doc["lstar"]:
        if r["f_mode"] == "observed":
            print(r, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("profile")
    s.add_argument("output")
    s.add_argument("--rounds", type=int, default=7)
    s.add_argument("--repeats", type=int, default=20)
    s.add_argument("--lock", type=int, default=0)
    s = sub.add_parser("lse")
    s.add_argument("output")
    s.add_argument("--rounds", type=int, default=9)
    s.add_argument("--repeats", type=int, default=20)
    s.add_argument("--lock", type=int, default=g3.LOCK_MHZ)
    s = sub.add_parser("insitu")
    s.add_argument("model", choices=("llada", "sdar"))
    s.add_argument("output")
    s.add_argument("--panel", default="ruler32k")
    s.add_argument("--target", type=int, default=95)
    s.add_argument("--limit", type=int, default=2)
    s = sub.add_parser("selector")
    s.add_argument("output")
    s.add_argument("--rounds", type=int, default=15)
    s.add_argument("--repeats", type=int, default=20)
    s.add_argument("--lock", type=int, default=g3.LOCK_MHZ)
    s = sub.add_parser("crossover")
    s.add_argument("output")
    s.add_argument("--models", nargs="+", default=["sdar", "llada"])
    s.add_argument("--rounds", type=int, default=15)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--lock", type=int, default=g3.LOCK_MHZ)
    s.add_argument("--lengths", type=int, nargs="*", default=[])
    s.add_argument("--adoption", default="", help="directory of the Stage 1 adoption files (default: output)")
    s.add_argument("--sdar-max", type=int, default=65536)
    args = ap.parse_args(argv)
    args.max_length = {"sdar": getattr(args, "sdar_max", 65536), "llada": 131072}
    {"profile": cmd_profile, "lse": cmd_lse, "insitu": cmd_insitu, "selector": cmd_selector,
     "crossover": cmd_crossover}[args.cmd](args)


if __name__ == "__main__":
    main()
