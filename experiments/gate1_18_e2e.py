"""Gate 1.18 E2E timing: Stage 0B timing-hygiene audit (``hygiene``) and the Stage 3 symmetric serving frontier
(``frontier``; added in Stage 1).

``hygiene <llada|sdar> <out> --configs 8x32768 1x32768 [--routing native pinned] [--l2-flush]``
    Root-causes Gate 1.17's arm-dependent non-attention residual (``step - attention``). For each config one CUDA
    graph per full decode step (20-layer LLaDA2.2-mini ``gate1_10_batched_e2e.Engine`` / 36-layer SDAR
    ``gate1_14_sdar_e2e.Step`` under the Gate 1.16 RMSNorm pin) and one attention-only graph per arm:

    * ``dense``      SplitDenseFused (best split);
    * ``primal``     FoldedSparse on a Primal-budget map (``prefix_budget(T, 1, 0.95)`` optional tiles per unit);
    * ``primal_dup`` the SAME map in a separately allocated consumer and a separately captured graph (capture /
      allocation / address-alignment control);
    * ``skewed``     FoldedSparse on a c128-capped skewed map with ~2/3 of Primal's mean tiles (Gate 1.17 cond-like).

    LLaDA2.2-mini layers 1-19 are block-routed MoE (256 experts, top-8 within 48 per 32-token block): the expert set,
    hence the fused-expert weight traffic, depends on the hidden states, which depend on each arm's attention output.
    ``--routing pinned`` replaces every MoE layer's router decision (block experts, top-8 ids and weights) by the one
    recorded on an eager dense pass of the same inputs (static buffers; the MoE kernels, shapes and FLOPs are the
    native ones), so the non-attention work is arm-invariant by construction; ``native`` keeps the live router.
    Timing: a fresh seeded random op order every round (a fixed rotation gives every op a fixed predecessor, which
    biased power-capped clocks in pass p1 / r1), ``--warmup`` untimed rounds first, optional locked SM clock
    (``--lock-clocks``, reset on exit), optional L2 flush (a 128 MiB write) before each timed replay batch, nvidia-smi SM clock /
    power / temperature logged before and after every condition. Gate asserts zero timed captures / compiles.
    Criterion (D-056): ``max_a |res_a - res_dense| / res_dense <= 0.5 %`` on both models.
"""
import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import types

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate1_18_common as g18  # noqa: E402

TOL = 0.005
SOURCES = ("experiments/gate1_18_e2e.py", "experiments/gate1_18_common.py", "experiments/gate1_16_e2e.py",
           "experiments/gate1_17_e2e.py", "experiments/gate1_10_batched_e2e.py", "experiments/gate1_14_sdar_e2e.py",
           "experiments/gate1_8_kernels.py", "experiments/gate1_7_latency.py")


def smi():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                              "clocks_throttle_reasons.active", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        sm, mem, pw, temp, thr = [x.strip() for x in out.split(",")]
        return dict(sm_mhz=float(sm), mem_mhz=float(mem), power_w=float(pw), temp_c=float(temp), throttle=thr)
    except Exception as exc:                                           # noqa: BLE001
        return dict(error=str(exc)[:200])


class locked_clocks:
    """Lock the H100 SM clock (``sudo -n nvidia-smi -lgc f,f``) for a timing block; always ``-rgc`` on exit. The
    reservation tool already drives the device mode through ``sudo -n nvidia-smi``. ``mhz`` 0: no-op."""

    def __init__(self, mhz):
        self.mhz, self.info = int(mhz or 0), dict(locked=False)

    def _smi(self, *a):
        return subprocess.run(["sudo", "-n", "nvidia-smi", "-i", g18.GPU_UUID, *a], capture_output=True, text=True,
                              timeout=60)

    def __enter__(self):
        if self.mhz:
            r = self._smi("-lgc", f"{self.mhz},{self.mhz}")
            self.info = dict(locked=r.returncode == 0, mhz=self.mhz, stdout=r.stdout.strip()[-200:],
                             before=smi(), utc=g18.utc())
            if r.returncode != 0:
                raise SystemExit(f"clock lock failed: {r.stderr.strip()[-300:]}")
        return self.info

    def __exit__(self, *exc):
        if self.mhz:
            r = self._smi("-rgc")
            self.info.update(reset_returncode=r.returncode, after=smi(), reset_utc=g18.utc())
        return False


def time_ops(ops, rounds, repeats, gate, *, warmup=3, flush=None):
    """Capture every op once (2 eager warm-ups first), ``warmup`` untimed rotation rounds, then ``rounds`` timed
    rotation rounds (round r starts at op r mod n). Returns (samples, graphs, counters)."""
    import torch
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
        if isinstance(result, torch.Tensor) and result.is_floating_point():
            assert bool(result.isfinite().all()), key
        graphs[key] = (graph, result)
    fl = None
    if flush is not None:
        buf = torch.empty(flush // 4, device="cuda", dtype=torch.float32)
        fl = lambda: buf.fill_(1.0)                                   # noqa: E731
    import random
    order = list(graphs)
    n = len(order)
    rng = random.Random(1729)
    for r in range(warmup):
        for key in rng.sample(order, n):
            g = graphs[key][0]
            for _ in range(repeats):
                g.replay()
    torch.cuda.synchronize()
    before = gate.snapshot()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = defaultdict(list)
    for r in range(rounds):
        for key in rng.sample(order, n):                 # fresh random order per round (no fixed predecessor)
            g = graphs[key][0]
            if fl is not None:
                fl()
            start.record()
            for _ in range(repeats):
                g.replay()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end) * 1000 / repeats)
    after = gate.snapshot()
    assert before == after, (before, after)
    return samples, graphs, before


# ----------------------------------------------------------------------------- maps
def synthetic_maps(units, T, m0, layers, budget, gen, *, skewed=False):
    """Per-layer keep maps ``[U, T]``: mandatory ``[m0, T)`` + either ``budget`` random optional tiles per unit
    (Primal-like) or a skewed c128 profile (most units few tiles, ~6 % at the 128-tile cap) with ~2/3 of the mean."""
    import torch
    out = []
    for _ in range(layers):
        keep = torch.zeros(units, T, dtype=torch.bool)
        keep[:, m0:] = True
        for u in range(units):
            if skewed:
                heavy = torch.rand((), generator=gen) < 0.06
                k = min(m0, 128) if heavy else int(min(m0, max(0, round(budget * 0.45))))
            else:
                k = min(m0, budget)
            if k:
                keep[u, torch.randperm(m0, generator=gen)[:k]] = True
        out.append(keep.cuda().contiguous())
    return out


# ----------------------------------------------------------------------------- pinned MoE routing (LLaDA)
def install_routing(eng):
    """Instance-level LLaDA MoE router control: ``eng.route_mode`` in ``native`` | ``record`` | ``pinned``."""
    import torch
    import torch.nn.functional as F
    from experiments import gate1_10_batched_e2e as be
    eng.route_mode, eng.route_rec = "native", {}
    native = eng.ffn

    def ffn(self, l, h):
        if l == 0 or self.route_mode == "native":
            return native(l, h)
        p = self.L[l]
        if self.route_mode == "record":
            n = h.shape[0]
            scores = torch.sigmoid(F.linear(h.float(), p["gate"]))
            sr = scores + p["bias"]
            nb = n // be.BLOCK
            _, bidx = sr.view(nb, be.BLOCK, be.EXPERTS).amax(1).topk(be.CAPACITY, dim=-1)
            allowed = torch.zeros((nb, be.EXPERTS), dtype=torch.bool, device=h.device).scatter_(1, bidx, True)
            allowed = allowed[:, None, :].expand(nb, be.BLOCK, be.EXPERTS).reshape(n, be.EXPERTS)
            _, tid = sr.masked_fill(~allowed, -float("inf")).topk(be.TOPK, dim=-1)
            w = scores.gather(1, tid)
            w = w / (w.sum(-1, keepdim=True) + 1e-20) * 2.5
            self.route_rec[l] = (tid.to(torch.int32).clone(), w.float().clone())
        tid, w = self.route_rec[l]
        y = self.fused_experts(h, self.w1[l], self.w2[l], w, tid)
        gg, u = (h @ p["sw13"].T).chunk(2, -1)
        return y + (F.silu(gg) * u) @ p["sw2"].T
    eng.ffn = types.MethodType(ffn, eng)
    return eng


# ----------------------------------------------------------------------------- hygiene audit
def hygiene_config(model, eng, make_step, batch, length, routing, args, gate):
    import numpy as np
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_8_kernels as k8
    from experiments.gate1_7_latency import median
    from experiments.gate1_bvsa_selectors import prefix_budget
    G = e16.GEOM[model]
    NH, NKV, L = G["NH"], G["NKV"], G["layers"]
    D, BLOCK = e16.D, e16.BLOCK
    T = math.ceil(length / 64)
    m0 = T - 1
    U, KV, scale = batch * NH, batch * NKV, D ** -.5
    gen = torch.Generator(device="cuda").manual_seed(11)
    cgen = torch.Generator().manual_seed(29)
    K = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    V = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    budget = prefix_budget(T, 1, 0.95)
    maps = dict(primal=synthetic_maps(U, T, m0, L, budget, cgen),
                skewed=synthetic_maps(U, T, m0, L, budget, cgen, skewed=True))
    maps["primal_dup"] = [m.clone() for m in maps["primal"]]
    splits = dict(primal=args.splits, primal_dup=args.splits, skewed=args.splits)
    dense = k8.SplitDenseFused(U, KV, length, args.dense_splits, scale, "cuda")
    cons = {a: [k8.FoldedSparse(U, T, splits[a], scale, "cuda") for _ in range(L)] for a in maps}
    for a in maps:
        for l, c in enumerate(cons[a]):
            c.pack(maps[a][l])
    fns = {"dense": lambda l, q, k, v: dense(q, k, v)}
    for a in maps:
        fns[a] = (lambda l, q, k, v, a=a: cons[a][l](q, k, v))
    ids0 = torch.randint(1000, 150000, (batch, BLOCK), device="cuda", generator=gen)
    pin_info = None
    if model == "llada":
        eng.route_mode = "native"
        if routing == "pinned":                                  # record the dense pass's router decisions
            st, sid = make_step(batch, length, K, V, fns["dense"])
            sid.copy_(ids0)
            eng.route_mode, eng.route_rec = "record", {}
            st()
            torch.cuda.synchronize()
            eng.route_mode = "pinned"
            pin_info = dict(layers=len(eng.route_rec), source="eager dense pass of the same inputs")
    ops = {}
    for name, fn in fns.items():
        st, sid = make_step(batch, length, K, V, fn)
        sid.copy_(ids0)
        ops[f"step_{name}"] = st
        ops[f"attn_{name}"] = (lambda fn=fn: [fn(l, qs, K[l], V[l]) for l in range(L)][-1])
    clocks_before = smi()
    samples, graphs, counters = time_ops(ops, args.rounds, args.repeats, gate, warmup=args.warmup,
                                         flush=(128 << 20) if args.l2_flush else None)
    clocks_after = smi()
    del graphs
    r = {k: np.asarray(v) for k, v in samples.items()}
    m = {k: median(v) for k, v in samples.items()}
    resid = {a: float(np.median(r[f"step_{a}"] - r[f"attn_{a}"])) for a in fns}
    ref = resid["dense"]
    var = {a: (resid[a] - ref) / ref for a in fns}
    res = dict(batch=batch, length=length, tiles=T, m0=m0, routing=routing, primal_budget=budget,
               mean_kept_optional={a: float(torch.stack([mp[:, :m0].sum(1) for mp in maps[a]]).float().mean())
                                   for a in maps},
               max_kept_optional={a: int(max(int(mp[:, :m0].sum(1).max()) for mp in maps[a])) for a in maps},
               splits=dict(splits, dense=args.dense_splits), median_us=m, residual_us=resid,
               residual_rel_vs_dense=var, max_abs_rel_variation=max(abs(v) for v in var.values()),
               passes_0p5pct=max(abs(v) for v in var.values()) <= TOL,
               dup_vs_primal_rel=(resid["primal_dup"] - resid["primal"]) / ref,
               clocks_before=clocks_before, clocks_after=clocks_after, pinned_routing=pin_info,
               untimed_counters=counters, l2_flush=bool(args.l2_flush), warmup_rounds=args.warmup,
               rounds=args.rounds, repeats=args.repeats)
    print(model, f"{batch}x{length}", routing, "residual us", {a: round(v, 1) for a, v in resid.items()},
          "rel", {a: round(100 * v, 3) for a, v in var.items()}, flush=True)
    del cons, dense, K, V, maps, ops
    gc.collect()
    torch.cuda.empty_cache()
    return res


def setup(args):
    g = g18.install()
    g18.assert_frozen()
    g18.checkpoint(args.stop_hours)
    os.umask(0o077)
    g.lease_env()
    g.repoint_g111()
    g.preimport()
    import torch
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.output.resolve()
    if not out.is_relative_to(g18.STUDY):
        raise SystemExit(f"Gate 1.18 outputs must be under {g18.STUDY}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def cmd_hygiene(args):
    out = setup(args)
    import torch
    from experiments import gate1_16_e2e as e16
    from scripts.llada_value_compile_gate import Gate
    model = args.model
    eng, make_step = e16.load_engine(model)
    if model == "llada":
        install_routing(eng)
    else:
        kern = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
        assert getattr(kern, "gate116_pinned", False), "SDAR RMSNorm num_warps pin not installed"
    routings = args.routing if model == "llada" else ["native"]
    record = dict(gate="1.18", stage="stage0b_e2e_hygiene", model=model, process_tag=args.tag, configs={},
                  tolerance=TOL, started_utc=g18.utc(), lease_hours_start=round(g18.lease_hours(), 4))
    started = time.time()
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock_clocks) as clk:
        record["clock_lock"] = clk
        for spec in args.configs:
            b, L = spec.split("x")
            for routing in routings:
                g18.checkpoint(args.stop_hours)
                record["configs"][f"{spec}_{routing}"] = hygiene_config(model, eng, make_step, int(b), int(L),
                                                                        routing, args, gate)
        record["gate_final"] = gate.snapshot()
    if model == "sdar":
        from experiments import gate1_16_sdar_runner as s16
        record["rmsnorm_pin"] = dict(active=True, configs=s16.pin_receipt())
    record.update(status="complete", seconds=time.time() - started, torch=torch.__version__,
                  device=torch.cuda.get_device_name(), frozen_kernels=g18.assert_frozen(),
                  source_sha256=g18.source_hashes(SOURCES), lease_hours_end=round(g18.lease_hours(), 4))
    g18.write_public(out / f"hygiene_{model}_{args.tag}.json", record, exist_ok=True)
    sys.stdout.flush()
    os._exit(0)


def summarize_hygiene(paths, out, diagnostics=()):
    """``e2e_hygiene_audit.json`` from the per-process hygiene records (CPU)."""
    recs = [json.loads(Path(p).read_text()) for p in paths]
    by = defaultdict(list)
    for r in recs:
        for key, c in r["configs"].items():
            by[(r["model"], key)].append(c)
    rows = {}
    for (model, key), cs in sorted(by.items()):
        rows[f"{model}:{key}"] = dict(processes=len(cs), max_abs_rel_variation=[c["max_abs_rel_variation"] for c in cs],
                                      dup_vs_primal_rel=[c["dup_vs_primal_rel"] for c in cs],
                                      residual_rel_vs_dense=[c["residual_rel_vs_dense"] for c in cs],
                                      passes=all(c["passes_0p5pct"] for c in cs), routing=cs[0]["routing"])
    llada_pinned = [v for k, v in rows.items() if k.startswith("llada:") and v["routing"] == "pinned"]
    llada_native = [v for k, v in rows.items() if k.startswith("llada:") and v["routing"] == "native"]
    sdar = [v for k, v in rows.items() if k.startswith("sdar:")]
    verdict = dict(llada_native_passes=all(v["passes"] for v in llada_native) if llada_native else None,
                   llada_pinned_passes=all(v["passes"] for v in llada_pinned) if llada_pinned else None,
                   sdar_passes=all(v["passes"] for v in sdar) if sdar else None)
    verdict["harness_for_stage1_3"] = ("pinned MoE routing (LLaDA) + native (SDAR)"
                                       if verdict["llada_pinned_passes"] and verdict["sdar_passes"] else "unresolved")
    verdict["passes"] = bool(verdict["llada_pinned_passes"] and verdict["sdar_passes"])
    res = dict(gate="1.18", stage="stage0b_e2e_hygiene_audit", tolerance=TOL, rows=rows, verdict=verdict,
               sources=[str(Path(p).resolve().relative_to(REPO)) for p in paths], utc=g18.utc(),
               timing_protocol=("SM clock locked at the recorded MHz (sudo nvidia-smi -lgc, reset on exit), fresh "
                                "seeded random op order per round, L2 flush before each replay batch"))
    if diagnostics:
        diag = {}
        for p in diagnostics:
            r = json.loads(Path(p).read_text())
            for key, c in r["configs"].items():
                diag[f"{r['model']}:{r.get('process_tag')}:{key}"] = dict(
                    residual_rel_vs_dense=c["residual_rel_vs_dense"], dup_vs_primal_rel=c["dup_vs_primal_rel"],
                    throttle_after=(c.get("clocks_after") or {}).get("throttle"))
        res["root_cause_diagnostics"] = dict(
            runs=diag, finding=("unlocked boost clocks under the 700 W software power cap (throttle 0x4) plus a fixed "
                                "rotation order (every op always preceded by the same op) biased step-minus-attention "
                                "residuals by up to ~0.6-0.8 % even between two identical maps (primal vs primal_dup); "
                                "native LLaDA MoE routing adds a genuine 4-6 % arm-dependent expert-load difference on "
                                "synthetic states, removed by pinning the dense pass's router decisions"))
    g18.write_public(out, res, exist_ok=True)
    print(json.dumps(verdict, indent=1))
    return res


# ----------------------------------------------------------------------------- Stage 3 symmetric frontier
CHUNKS = (8, 16, 32)
FOLD_SPLITS = (1, 2, 4, 8)
PHI_MAX = 2.5


def parse_maps(specs):
    """``NAME=DIR`` (Stage 2 arm directories with ``private/masks_*.pt``): primal@0.95, primal@0.90,
    primal_unc@0.95, rce_<v>@<lambda>."""
    out = {}
    for spec in specs:
        name, leaf = spec.split("=", 1)
        if not (name.startswith("primal@") or name.startswith("primal_unc@") or name.startswith("rce_") or
                name.startswith("cond_")):
            raise ValueError(f"unknown frontier map arm {name}")
        out[name] = Path(leaf).resolve()
    return out


def combos(names):
    """(map arm, consumer) pairs timed in Stage 3 (symmetric: Primal on FoldedSparse AND BalancedSparse)."""
    out = []
    for n in names:
        if n.startswith("primal@") or n.startswith("cond_"):
            out += [(n, "folded"), (n, "balanced")]
        else:
            out.append((n, "balanced"))
    return out


def mixed_batch(ev_a, ev_b, batch, layers):
    """Ragged mixed-length batch: ``batch / 2`` requests from cohort A (e.g. 32K) and ``batch / 2`` from cohort B
    (64K), every arm on the same requests; maps placed on the common capacity as ``gate1_16_e2e.ragged_batch``."""
    import torch
    from experiments import gate1_16_e2e as e16
    arms = sorted(set(ev_a) & set(ev_b))
    ca = sorted(set.intersection(*(set(ev_a[a]) for a in arms)))
    cb = sorted(set.intersection(*(set(ev_b[a]) for a in arms)))
    picks = [("a", ca[i % len(ca)]) for i in range(batch // 2)] + [("b", cb[i % len(cb)]) for i in range(batch -
                                                                                                         batch // 2)]
    src = dict(a=ev_a, b=ev_b)
    length = max(src[c][a][i]["length"] for a in arms for c, i in picks)
    tiles = math.ceil(length / 64)
    m0 = min(max(src[c][a][i]["m0"] for a in arms for c, i in picks), tiles - 1)
    out = {a: [torch.cat([e16.place(src[c][a][i]["maps"][l], min(src[c][a][i]["m0"], m0), m0, tiles)
                          for c, i in picks]) for l in range(layers)] for a in arms}
    lengths = [src[c][arms[0]][i]["length"] for c, i in picks]
    return out, dict(requests=[f"{c}:{i}" for c, i in picks], length=length, tiles=tiles, m0=m0,
                     request_lengths=lengths, kind="mixed-length ragged batch")


def frontier_config(model, eng, make_step, batch, maps, meta, args, gate, rows):
    import numpy as np
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_18_consumer as cs
    from experiments import gate1_18_kernels as k18
    from experiments import gate1_18_screen as sc
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import median, ratio_ci, time_graphs
    from experiments.gate1_bvsa_selectors import prefix_budget
    G = e16.GEOM[model]
    NH, NKV, L = G["NH"], G["NKV"], G["layers"]
    D, BLOCK = e16.D, e16.BLOCK
    length, T, m0 = meta["length"], meta["tiles"], meta["m0"]
    must = range(m0, T)
    U, KV, scale = batch * NH, batch * NKV, D ** -.5
    grp = NH // NKV
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    gen = torch.Generator(device="cuda").manual_seed(11)
    K = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    V = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    f8 = [k10.FP8Keys(KV, length + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(L)]
    cc = [k18.ContrastCache(KV, length + 64, D, "cuda").build(V[l], 64 * m0) for l in range(L)]
    lm8 = torch.empty((U, T, 32), device="cuda")
    lmw = torch.empty((U, T, 32), device="cuda")
    lm = torch.empty((U, T, 32), device="cuda")
    cfg = k8.discovery_launch(disc_table(), T * batch)
    qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    B95 = prefix_budget(T, 1, 0.95)
    b2 = min(m0, 2 * B95)
    sws = [k8.SelectWorkspace(lm, b2) for _ in range(L)]
    keep_em = k8.select_fused(k8.llada_gqa_exact_discovery(qs, K[0], scale, out=lm, **cfg), must, 0., b2, fixed=b2,
                              workspace=sws[0]).clone()
    names = list(maps)
    dmaps = {a: [mp.cuda().contiguous() for mp in maps[a]] for a in names}
    pairs = combos(names)
    modes = {}
    for a in names:
        phis = [cs.union_inflation(mp, grp) for mp in dmaps[a]]
        phi = float(np.nanmedian(phis))
        modes[a] = ("gqa" if phi <= PHI_MAX else "head", phi)
    # configuration choice on layer 0 (every consumer its best configuration; 5 x 5 graph replays)
    cand = {}
    dense = {s: k8.SplitDenseFused(U, KV, length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
    for s_, op in dense.items():
        cand[f"dense|s{s_}"] = (lambda op=op: op(qs, K[0], V[0]))
    for s_ in FOLD_SPLITS:
        c = k8.FoldedSparse(U, T, s_, scale, "cuda", bos=False)
        c.pack(keep_em)
        cand[f"em2b|folded|s{s_}"] = (lambda c=c: c(qs, K[0], V[0]))
    for a, cons in pairs:
        if cons == "folded":
            for s_ in FOLD_SPLITS:
                c = k8.FoldedSparse(U, T, s_, scale, "cuda")
                c.pack(dmaps[a][0])
                cand[f"{a}|folded|s{s_}"] = (lambda c=c: c(qs, K[0], V[0]))
        else:
            for ch in CHUNKS:
                for gm in (1, 2):
                    c = cs.BalancedSparse(U, T, scale, "cuda", heads=NH, group=grp, mode=modes[a][0], chunk=ch,
                                          grid=gm * sms)
                    c.pack(dmaps[a][0])
                    cand[f"{a}|balanced|c{ch}g{gm}"] = (lambda c=c: c(qs, K[0], V[0]))
    samples, graphs, _ = time_graphs(cand, 5, 5, gate)
    del graphs
    mc = {k: median(v) for k, v in samples.items()}
    best = {}
    for k in mc:
        key = k.rsplit("|", 1)[0]
        if key not in best or mc[k] < mc[best[key]]:
            best[key] = k
    del cand, samples
    torch.cuda.empty_cache()

    def consumer(a, cons, layer_maps):
        tag = best[f"{a}|{cons}"].rsplit("|", 1)[1]
        out = []
        if cons == "balanced":
            ch, gm = int(tag[1:].split("g")[0]), int(tag.split("g")[1])
            for l in range(L):
                c = cs.BalancedSparse(U, T, scale, "cuda", heads=NH, group=grp, mode=modes[a][0], chunk=ch,
                                      grid=gm * sms)
                if out:
                    c.share_workspace(out[0])
                c.pack(layer_maps[l])
                out.append(c)
        else:
            for l in range(L):
                c = k8.FoldedSparse(U, T, int(tag[1:]), scale, "cuda", bos=a != "em2b")
                c.pack(layer_maps[l])
                out.append(c)
        return out
    dense_op = dense[int(best["dense"].rsplit("|s", 1)[1])]
    cons = {"em2b|folded": consumer("em2b", "folded", [keep_em] * L)}
    for a, c in pairs:
        cons[f"{a}|{c}"] = consumer(a, c, dmaps[a])
    fws = {}
    ws = [k18.RCEWorkspace(U, T, "cuda") for _ in range(L)]
    omega = torch.ones(NH, device="cuda")
    sigma = torch.full((batch, BLOCK), 3., device="cuda")

    def selector(a):
        if a.startswith("cond_"):                               # Gate 1.17 cond_<rel|damp>_<lambda>, c128 cap law
            from experiments import gate1_17_kernels as k17
            _, md, lv = a.split("_")[:3]
            twk = [k17.ThresholdWorkspace(U, T, 32, T, "cuda") for _ in range(L)]
            capc = k17.cap_of("c128", m0)

            def run_cond(q, k, v, l, md=md, lv=float(lv)):
                x = k13.llada_fp8_fast_lse_discovery(q, k, f8[l].buf, f8[l].chan, scale, m0, length, out=lm8)
                return k17.select_threshold(x, must, capc, lv, mode="rel_damp" if md == "damp" else "rel_topp",
                                            tiles=T, mandatory_tiles=must, bos=True, q=q, k=k, scale=scale,
                                            units_per_kv=grp, workspace=twk[l])
            return run_cond
        if a.startswith("primal"):
            target = float(a.split("@")[1])
            parm, quota, cap, floor = sc.primal_plan(prefix_budget(T, 1, target), m0, NH)
            if a.startswith("primal_unc"):
                cap = m0
            for l in range(L):
                fws.setdefault((cap, l), k10.FloorWorkspace(U, T, 32, cap, T, "cuda"))

            def run(q, k, v, l, parm=parm, quota=quota, cap=cap, floor=floor):
                x = k13.llada_fp8_fast_lse_discovery(q, k, f8[l].buf, f8[l].chan, scale, m0, length, out=lm8)
                return k13.select_principled(x, must, cap, NH * quota, form=parm.rank, tiles=T, mandatory_tiles=must,
                                             batch=batch, bos=parm.bos, q=q, k=k, scale=scale,
                                             workspace=fws[(cap, l)], floor=floor)
            return run
        vname, lam = a.split("@")
        lam = float(lam)

        def run_rce(q, k, v, l):
            x, w = k18.rce_discovery(q, k, f8[l].buf, f8[l].chan, cc[l].n, scale, m0, length, out=lm8, outw=lmw)
            if vname == "rce_layer":
                return k18.rce_select_layer(x, w, q, k, v, cc[l], omega, sigma, scale, m0, length, lam, heads=NH)[0]
            return k18.rce_select(x, w, q, k, v, cc[l], omega, sigma, scale, m0, length, lam, gqa=vname == "rce_gqa",
                                  heads=NH, workspace=ws[l])[0]
        return run_rce
    fns = {"dense": lambda l, q, k, v: dense_op(q, k, v)}
    em = cons["em2b|folded"]
    fns["em2b|held"] = lambda l, q, k, v: em[l](q, k, v)

    def em_refresh(l, q, k, v):
        x = k8.llada_gqa_exact_discovery(q, k, scale, out=lm, **cfg)
        em[l].pack(k8.select_fused(x, must, 0., b2, fixed=b2, workspace=sws[l]))
        return em[l](q, k, v)
    fns["em2b|refresh"] = em_refresh
    for a, c in pairs:
        cl = cons[f"{a}|{c}"]
        sel = selector(a)
        fns[f"{a}|{c}|held"] = (lambda l, q, k, v, cl=cl: cl[l](q, k, v))

        def refresh(l, q, k, v, cl=cl, sel=sel):
            keep = sel(q, k, v, l)                         # the rule's OWN map, packed and consumed
            cl[l].pack(keep)
            return cl[l](q, k, v)
        fns[f"{a}|{c}|refresh"] = refresh
    ids0 = torch.randint(1000, 150000, (batch, BLOCK), device="cuda", generator=gen)
    pin_info = None
    if model == "llada":
        eng.route_mode = "native"
        st, sid = make_step(batch, length, K, V, fns["dense"])
        sid.copy_(ids0)
        eng.route_mode, eng.route_rec = "record", {}
        st()
        torch.cuda.synchronize()
        eng.route_mode = "pinned"
        pin_info = dict(layers=len(eng.route_rec), source="eager dense pass of the same inputs (Stage 0B hygiene)")
    ops = {}
    for name, fn in fns.items():
        st, sid = make_step(batch, length, K, V, fn)
        sid.copy_(ids0)
        ops[f"step|{name}"] = st
        ops[f"attn|{name}"] = (lambda fn=fn: [fn(l, qs, K[l], V[l]) for l in range(L)][-1])
    commits = [_commit_op(f8[l], K[l], 64 * m0 - 64, 64 * m0 - 32) for l in range(L)]
    ops["commit|fp8"] = lambda: [cm() for cm in commits][-1]

    def cc_commit():
        for l in range(L):
            cc[l].filled = 64 * (m0 - 1)
            cc[l].extend(V[l], 64 * m0)
        return cc[-1].n
    ops["commit|contrast"] = cc_commit
    samples, graphs, untimed = time_ops(ops, args.rounds, args.repeats, gate, warmup=args.warmup,
                                        flush=(128 << 20) if args.l2_flush else None)
    del graphs
    r = {k: np.asarray(v) for k, v in samples.items()}
    m = {k: median(v) for k, v in samples.items()}
    key = f"{batch}x{meta['kind'].split()[0]}_{length}"
    for k, v in m.items():
        rows.append(dict(model=model, config=key, batch=batch, length=length, op=k, us=v))
    resid = {n: float(np.median(r[f"step|{n}"] - r[f"attn|{n}"])) for n in fns}
    rel = {n: (resid[n] - resid["dense"]) / resid["dense"] for n in fns}
    res = dict(status="complete", batch=batch, length=length, tiles=T, m0=m0, meta=meta, em2b_tiles=b2,
               best_configs=best, modes=modes, median_us=m, residual_us=resid, residual_rel_vs_dense=rel,
               residual_max_abs_rel=max(abs(v) for v in rel.values()), residual_ok=max(abs(v) for v in rel.values())
               <= TOL, pinned_routing=pin_info, untimed_counters=untimed,
               map_stats={a: e16.map_stats(maps[a], m0, None) for a in names},
               peak_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
               rounds={k: [float(x) for x in v] for k, v in samples.items() if k.startswith("step|") or
                       k.startswith("commit|")},
               ratio_held={}, ratio_refresh={})
    for a, c in pairs:
        for ref in ("dense", "em2b|held"):
            res["ratio_held"][f"{a}|{c}__vs__{ref}"] = ratio_ci(r[f"step|{a}|{c}|held"], r[f"step|{ref}"])
        if c == "balanced" and (a.startswith("primal@") or a.startswith("cond_")):
            res["ratio_held"][f"{a}|balanced__vs__{a}|folded"] = ratio_ci(r[f"step|{a}|balanced|held"],
                                                                          r[f"step|{a}|folded|held"])
            res["ratio_refresh"][f"{a}|balanced__vs__{a}|folded"] = ratio_ci(r[f"step|{a}|balanced|refresh"],
                                                                             r[f"step|{a}|folded|refresh"])
    print(model, "frontier", key, "step ms", {k[5:]: round(v / 1e3, 3) for k, v in m.items() if k.startswith("step|")},
          "resid max", round(100 * res["residual_max_abs_rel"], 3), flush=True)
    del cons, K, V, f8, cc, ops, dmaps
    gc.collect()
    torch.cuda.empty_cache()
    return res


def e2e_parity(model, make_step, length, lam, variant, out):
    """Graphed vs eager RCE-Winner refresh step (rce_discovery -> rce_select -> BalancedSparse pack -> consumer in
    every layer of the real-weight step). Pass = logits bitwise equal (max |diff| = 0.0) and all maps equal."""
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_18_consumer as cs
    from experiments import gate1_18_kernels as k18
    G = e16.GEOM[model]
    NH, NKV, L = G["NH"], G["NKV"], G["layers"]
    D, BLOCK = e16.D, e16.BLOCK
    T = math.ceil(length / 64)
    m0 = T - 1
    scale = D ** -.5
    gen = torch.Generator(device="cuda").manual_seed(23)
    K = [torch.randn((NKV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    V = [torch.randn((NKV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    f8 = [k10.FP8Keys(NKV, length + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(L)]
    cc = [k18.ContrastCache(NKV, length + 64, D, "cuda").build(V[l], 64 * m0) for l in range(L)]
    lm8 = torch.empty((NH, T, 32), device="cuda")
    lmw = torch.empty((NH, T, 32), device="cuda")
    ws = [k18.RCEWorkspace(NH, T, "cuda") for _ in range(L)]
    keeps = [None] * L
    omega = torch.ones(NH, device="cuda")
    sigma = torch.full((1, BLOCK), 3., device="cuda")
    primal = variant.startswith("primal")
    cons = [cs.BalancedSparse(NH, T, scale, "cuda", heads=NH, group=NH // NKV, mode="gqa" if variant in (
        "rce_gqa", "primal") else "head", chunk=16) for _ in range(L)]
    if primal:
        from experiments import gate1_13_kernels as k13
        from experiments import gate1_18_screen as sc
        from experiments.gate1_bvsa_selectors import prefix_budget
        pm, qt, cp, fl = sc.primal_plan(prefix_budget(T, 1, lam), m0, NH)
        fws = [k10.FloorWorkspace(NH, T, 32, cp, T, "cuda") for _ in range(L)]
        must = range(m0, T)

    def fn(l, q, k, v):
        if primal:
            x = k13.llada_fp8_fast_lse_discovery(q, k, f8[l].buf, f8[l].chan, scale, m0, length, out=lm8)
            keep = k13.select_principled(x, must, cp, NH * qt, form=pm.rank, tiles=T, mandatory_tiles=must, batch=1,
                                         bos=pm.bos, q=q, k=k, scale=scale, workspace=fws[l], floor=fl)
            keeps[l] = keep
            cons[l].pack(keep)
            return cons[l](q, k, v)
        x, w = k18.rce_discovery(q, k, f8[l].buf, f8[l].chan, cc[l].n, scale, m0, length, out=lm8, outw=lmw)
        if variant == "rce_layer":
            keep = k18.rce_select_layer(x, w, q, k, v, cc[l], omega, sigma, scale, m0, length, lam, heads=NH)[0]
        else:
            keep = k18.rce_select(x, w, q, k, v, cc[l], omega, sigma, scale, m0, length, lam,
                                  gqa=variant == "rce_gqa", heads=NH, workspace=ws[l])[0]
        keeps[l] = keep
        cons[l].pack(keep)
        return cons[l](q, k, v)
    st, sid = make_step(1, length, K, V, fn)
    sid.copy_(torch.randint(1000, 150000, (1, BLOCK), device="cuda", generator=gen))
    eager = st().float().clone()
    keeps_e = [x.clone() for x in keeps]
    st()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = st()
    graph.replay()
    torch.cuda.synchronize()
    keeps_g = [x.clone() for x in keeps]
    a = out_g.float()
    doc = dict(model=model, length=length, variant=variant, lam=lam, layers=L,
               logits_bitwise_equal=bool(torch.equal(a, eager)), max_abs=float((a - eager).abs().max()),
               selection_maps_equal_all_layers=all(torch.equal(x, y) for x, y in zip(keeps_e, keeps_g)),
               kept_optional_per_unit_layer0=float(keeps_g[0][:, :m0].sum()) / NH,
               note=("graph capture of the selector (" + ("fast_lse -> select_principled (Primal)" if primal else
                                                          "rce_discovery -> rce_select") + ") -> BalancedSparse.pack "
                     "-> BalancedSparse in every layer of the real-weight step (synthetic prefix K/V)"))
    doc["pass"] = bool(doc["logits_bitwise_equal"] and doc["max_abs"] == 0.0 and doc["selection_maps_equal_all_layers"])
    g18.write_public(out / f"e2e_parity_{model}.json", doc, exist_ok=True)
    print("parity", model, doc, flush=True)
    del K, V, f8, cc, graph, st
    torch.cuda.empty_cache()
    return doc


def cmd_frontier(args):
    out = setup(args)
    import torch
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_16_e2e as e16
    from scripts.llada_value_compile_gate import Gate
    k13.require_adoption()
    model = args.model
    L = e16.GEOM[model]["layers"]
    leaves = parse_maps(args.maps)
    events = {n: e16.first_events(d, L) for n, d in leaves.items()}
    events2 = {n: e16.first_events(Path(d).resolve(), L) for n, d in (s.split("=", 1) for s in args.maps2)} \
        if args.maps2 else None
    eng, make_step = e16.load_engine(model)
    if model == "llada":
        install_routing(eng)
    else:
        kern = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
        assert getattr(kern, "gate116_pinned", False), "SDAR RMSNorm num_warps pin not installed"
    rec = dict(gate="1.18", stage="stage3_frontier", model=model, tag=args.tag, leaves={n: str(p.relative_to(
        g18.REPO)) if p.is_relative_to(g18.REPO) else str(p) for n, p in leaves.items()},
        recorded_requests={a: len(e) for a, e in events.items()}, configs={}, started_utc=g18.utc(),
        lease_hours_start=round(g18.lease_hours(), 4), tolerance=TOL,
        timing=f"CUDA-graph replays, rotation interleaving, {args.warmup} warm-up + {args.rounds} rounds x "
               f"{args.repeats} replays, L2 flush={bool(args.l2_flush)}; Gate asserts 0 timed captures / compiles",
        source_sha256=g18.source_hashes(SOURCES + ("experiments/gate1_18_consumer.py", "experiments/gate1_18_kernels.py",
                                                   "experiments/gate1_18_screen.py")))
    rows = []
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock_clocks) as clk:
        rec["clock_lock"] = clk
        if args.parity is not None:
            variant, lam = args.parity.split("@")
            rec["parity"] = e2e_parity(model, make_step, 33856, float(lam), variant, out)
        for b in args.batches:
            g18.checkpoint(args.stop_hours)
            if args.mixed:
                maps, meta = mixed_batch(events, events2, b, L)
            else:
                maps, meta = e16.ragged_batch(events, b, L, order=next(n for n in events if n.startswith("primal@"))
                                              if any(n.startswith("primal@") for n in events) else next(iter(events)))
                meta["kind"] = "real ragged maps"
            try:
                rec["configs"][f"{b}x{meta['length']}"] = frontier_config(model, eng, make_step, b, maps, meta, args,
                                                                          gate, rows)
            except torch.cuda.OutOfMemoryError as e:
                rec["configs"][f"{b}x{meta['length']}"] = dict(status="oom", error=str(e)[:300])
                gc.collect()
                torch.cuda.empty_cache()
        rec["gate_final"] = gate.snapshot()
    rec["finished_utc"] = g18.utc()
    rec["lease_hours_end"] = round(g18.lease_hours(), 4)
    g18.write_public(out / f"frontier_{model}_{args.tag}.json", rec, exist_ok=False)
    keys = list(dict.fromkeys(k for r_ in rows for k in r_))
    import csv
    with open(out / f"frontier_{model}_{args.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("hygiene")
    s.add_argument("model", choices=("llada", "sdar"))
    s.add_argument("output", type=Path)
    s.add_argument("--configs", nargs="+", default=["8x32768"])
    s.add_argument("--routing", nargs="+", default=["native", "pinned"])
    s.add_argument("--rounds", type=int, default=20)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--warmup", type=int, default=3)
    s.add_argument("--splits", type=int, default=2)
    s.add_argument("--dense-splits", type=int, default=4)
    s.add_argument("--l2-flush", action="store_true")
    s.add_argument("--tag", default="p1")
    s.add_argument("--lock-clocks", type=int, default=0, help="SM MHz (sudo nvidia-smi -lgc; reset on exit)")
    s.add_argument("--stop-hours", type=float, default=g18.WORKER_CUTOFF_HOURS)
    s = sub.add_parser("frontier")
    s.add_argument("model", choices=("llada", "sdar"))
    s.add_argument("output", type=Path)
    s.add_argument("--maps", nargs="+", required=True, help="NAME=DIR Stage 2 arm dirs with recorded masks")
    s.add_argument("--maps2", nargs="*", default=[], help="second cohort (mixed-length ragged batch)")
    s.add_argument("--mixed", action="store_true")
    s.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    s.add_argument("--parity", default=None, help="<variant>@<lambda>: graphed-vs-eager parity first")
    s.add_argument("--rounds", type=int, default=30)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--warmup", type=int, default=2)
    s.add_argument("--l2-flush", action="store_true")
    s.add_argument("--tag", default="a")
    s.add_argument("--lock-clocks", type=int, default=0)
    s.add_argument("--stop-hours", type=float, default=g18.WORKER_CUTOFF_HOURS)
    s = sub.add_parser("hygiene-summary")
    s.add_argument("output", type=Path)
    s.add_argument("inputs", nargs="+", type=Path)
    s.add_argument("--diagnostics", nargs="*", type=Path, default=[])
    args = ap.parse_args(argv)
    if args.cmd == "hygiene":
        cmd_hygiene(args)
    elif args.cmd == "frontier":
        cmd_frontier(args)
    elif args.cmd == "hygiene-summary":
        summarize_hygiene(args.inputs, args.output, args.diagnostics)


if __name__ == "__main__":
    main()
