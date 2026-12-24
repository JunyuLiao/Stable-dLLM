"""Gate 1.18 Stage 1: production RCE selector + BalancedSparse-SM90 consumer proofs and the symmetric module bench
(host execution under the lease; outputs in ``stage1_kernels/attempt001/``).

``tests``   CUDA ``pytest tests/test_gate1_18_triton.py`` (fused selector == FP32 reference, BalancedSparse exact /
            bitwise batch invariant / replay-stable, edge cases) -> ``cuda_tests.json``.
``g11``     G1.1 on REAL maps (Stage 0 capture: Primal capped 2B, Primal uncapped, RCE variants at the frozen lambda):
            BalancedSparse vs the FP32 reference within the BF16 envelope (``max|err| <= max(2 x FoldedSparse's
            max|err|, 2^-8)``); bitwise identical across 100 CUDA-graph replays; bitwise per-unit invariance when the
            other requests' maps change; RCE discovery CUDA vs reference and selector CUDA == reference on the CUDA
            discovery output -> ``g11_parity.json``.
``g12``     G1.2: ``k_u = 0``, ``k_u = T``, partial last tile, empty tail slots (ragged lengths), BOS fold with tile 0
            omitted; 0 compiles over 5 unseen lengths after one warm length per selector pow2 bucket; 0 register
            spills (``n_spills`` of every compiled Gate 1.18 kernel) -> ``g12_edges.json``.
``g13``     G1.3: fixed-sum synthetic maps (mean optional kept 5 % of T) sweeping max ``k_u`` 1x..8x the mean (LLaDA
            16Q/4KV and SDAR 32Q/8KV 32K, B = 1, 4, 8), BalancedSparse (both modes) vs FoldedSparse; latency growth
            (<= 5 %) and unique-byte HBM bandwidth (union of kept K/V tiles per KV group + Q + Y) vs the measured
            device copy bandwidth (>= 70 % at B >= 4) -> ``g13_skew.json``.
``g14``     G1.4 / G1.5 / C2: per model (LLaDA 20L, SDAR 36L) and B in {1, 4, 8} on the real ragged maps of every arm:
            held per layer on FoldedSparse (best split), ChunkPack-FA4 (best split), BalancedSparse (best C x grid;
            mode by the phi <= 2.5 rule) and FlashInfer (if installed); refresh = commit + discovery + selector + plan
            + consumer, the selector's OWN map packed and consumed (no stale map); EM@2B and SplitDenseFused
            references; amortized (r = 4: f = 1/4 nominal for every arm) -> ``stage1_consumer_bench.csv``,
            ``g14_bench.json``.
``d512``    narrow DG D = 512 feasibility probe of the balanced consumer (compile / spills / empty-unit NaN safety /
            M = 64 rows) -> ``dg_d512_probe.json``.
``gates``   G1.1 - G1.5 verdicts -> ``stage1_gates.json``.
``bench``   g11, g12, g13, g14, d512 in one process (``tests`` runs as its own CUDA process first).
``all``     everything above in one process.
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
from experiments import gate1_18_common as g18  # noqa: E402

GEOM = {"llada": dict(NH=16, NKV=4, layers=20), "sdar": dict(NH=32, NKV=8, layers=36)}
D, R = 128, 32
PHI_MAX = 2.5
CHUNKS = (8, 16, 32)
GRIDS = (1, 2)                       # x SM count
SPLITS = (1, 2, 4, 8)
SKEWS = (1, 2, 4, 8)
ENVELOPE_FLOOR = 2. ** -8
BAL_MODES = ("gqa", "head")
CONSUMER_KERNELS = {"_balanced"}


def parse_bal_tag(tag):
    """``c{C}g{grid multiple}{g|h}`` -> (C, grid multiple, mode); a tag without the suffix is GQA-union."""
    md = {"g": "gqa", "h": "head"}.get(tag[-1]) if not tag[-1].isdigit() else None
    body = tag[:-1] if md else tag
    ch, gm = int(body[1:].split("g")[0]), int(body.split("g")[1])
    return ch, gm, md or "gqa"
F_REFRESH = 0.25
SOURCES = ("experiments/gate1_18_stage1.py", "experiments/gate1_18_consumer.py", "experiments/gate1_18_kernels.py",
           "experiments/gate1_18_screen.py", "experiments/gate1_18_common.py", "tests/test_gate1_18_triton.py",
           "experiments/gate1_16_e2e.py", "experiments/gate1_8_kernels.py", "experiments/gate1_13_kernels.py")
KERNEL_FNS = (("experiments.gate1_18_consumer", "_balanced"), ("experiments.gate1_18_kernels", "_rce_select"),
              ("experiments.gate1_18_kernels", "_rce_disc"))


def setup():
    g = g18.install()
    g18.assert_frozen()
    g18.checkpoint()
    os.umask(0o077)
    g.lease_env()
    g.repoint_g111()
    g.preimport()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    return torch


def _write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def sm_count():
    import torch
    return torch.cuda.get_device_properties(0).multi_processor_count


# ----------------------------------------------------------------------------- tests
def tests(out):
    env = dict(os.environ, PYTHONPATH=g18.PIN_OVERLAY + ":" + str(REPO))
    env.pop("TRITON_INTERPRET", None)
    t0 = time.time()
    r = subprocess.run([g18.PIN_PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_gate1_18_triton.py"],
                       cwd=REPO, env=env, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    g18.write_public(out / "cuda_tests.json", dict(returncode=r.returncode, summary=tail, seconds=time.time() - t0,
                                                   command="pytest -q tests/test_gate1_18_triton.py (CUDA, BF16)",
                                                   source_sha256=g18.source_hashes(SOURCES)), exist_ok=True)
    print("cuda tests:", tail, flush=True)
    return r.returncode == 0


# ----------------------------------------------------------------------------- real maps
def winner_lambda(decision, model):
    if not decision or not decision.get("winner"):
        return None, None
    lam = (decision.get("winner_lambda") or {}).get(model)
    return decision["winner"], lam


def capture_events(model, captures, decision):
    """``{arm: {request: dict(length, m0, maps=[keep [H, T] per layer])}}`` from the Stage 0 capture records
    (first t = 0 refresh event of each item: canvas 1, call 1, every layer)."""
    import torch
    from experiments import gate1_18_screen as sc
    layers = GEOM[model]["layers"]
    win, lam = winner_lambda(decision, model)
    li = min(range(len(sc.LAM)), key=lambda i: abs(math.log(sc.LAM[i] / lam))) if lam else None
    ev = {}
    for cap in captures:
        for f in sorted((Path(cap) / "snapshots/private").glob(f"ev_{model}_*.pt")):
            d = torch.load(f, weights_only=False)
            first = {}
            for rec in d["records"]:
                if rec.get("t") != 0 or "maps" not in rec or rec["call"] != 1:
                    continue
                key = (rec["canvas"], rec["layer"])
                if key not in first:
                    first[key] = rec
            canv = min({c for c, _ in first}, default=None)
            if canv is None or len({l for c, l in first if c == canv}) != layers:
                continue
            req = f"{Path(cap).name}:{d['item']}"
            for layer in range(layers):
                rec = first[(canv, layer)]
                m0, tiles = rec["m0"], rec["tiles"]
                for name, packed in rec["maps"].items():
                    kp = sc.unpack_map(packed)
                    if name in sc.PROBE_VARIANTS:
                        if name != win:
                            continue
                        arm, kp = f"{name}@{sc.LAM[li]:g}", kp[li]
                    else:
                        arm, kp = name, kp[0]
                    full = torch.ones((kp.shape[0], tiles), dtype=torch.bool)
                    full[:, :m0] = kp
                    e = ev.setdefault(arm, {}).setdefault(req, dict(length=rec["length"], m0=m0, maps=[]))
                    e["maps"].append(full)
    return {a: {r: e for r, e in v.items() if len(e["maps"]) == layers} for a, v in ev.items()}


def leaf_events(model, leaves):
    from experiments import gate1_16_e2e as e16
    return {name: e16.first_events(leaf, GEOM[model]["layers"]) for name, leaf in leaves.items()}


def load_maps(args, model):
    decision = g18.read(args.decision) if args.decision and Path(args.decision).exists() else None
    ev = capture_events(model, args.captures, decision) if args.captures else {}
    ev.update(leaf_events(model, dict(s.split("=", 1) for s in args.leaf if s.startswith(model + ":"))))
    ev = {a.split(":", 1)[-1] if a.startswith(model + ":") else a: v for a, v in ev.items()}
    if not ev:
        raise FileNotFoundError(f"no real maps for {model}")
    return ev, decision


def batch_maps(ev, batch, layers):
    from experiments import gate1_16_e2e as e16
    order = "primal" if "primal" in ev else next(iter(ev))
    maps, meta = e16.ragged_batch(ev, batch, layers, order=order)
    return maps, meta


def phi_mode(keep, group):
    from experiments import gate1_18_consumer as cs
    phi = cs.union_inflation(keep, group)
    return ("gqa" if (phi == phi and phi <= PHI_MAX) else "head"), phi


def state(model, batch, length, gen):
    import torch
    G = GEOM[model]
    U, KV = batch * G["NH"], batch * G["NKV"]
    q = torch.randn((U, R, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 2
    k = torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    v = torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    k[:, 0] *= 4
    return q, k, v


# ----------------------------------------------------------------------------- G1.1
def g11(out, gate, maps_by_model):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_18_consumer as cs
    res, ok_env, ok_rep, ok_inv = {}, True, True, True
    gen = torch.Generator(device="cuda").manual_seed(31)
    scale = D ** -.5
    for model, ev in maps_by_model.items():
        G = GEOM[model]
        grp = G["NH"] // G["NKV"]
        for batch in (1, 4):
            g18.checkpoint()
            maps, meta = batch_maps(ev, batch, G["layers"])
            length, T = meta["length"], meta["tiles"]
            q, k, v = state(model, batch, length, gen)
            qf, kf, vf = q.float(), k.float(), v.float()
            for arm, per_layer in maps.items():
                for l in sorted({0, G["layers"] // 2, G["layers"] - 1}):
                    keep = per_layer[l].cuda()
                    mode, phi = phi_mode(keep, grp)
                    bal = cs.BalancedSparse(batch * G["NH"], T, scale, "cuda", heads=G["NH"], group=grp, mode=mode,
                                            chunk=16)
                    bal.pack(keep)
                    y = bal(q, k, v).float().clone()
                    ref = cs.sparse_attention_reference(qf, kf, vf, keep, scale, heads=G["NH"])
                    fold = k8.FoldedSparse(batch * G["NH"], T, 1, scale, "cuda")
                    fold.pack(keep)
                    yf = fold(q, k, v).float()
                    eb, ef = float((y - ref).abs().max()), float((yf - ref).abs().max())
                    env = max(2 * ef, ENVELOPE_FLOOR)
                    ok_env &= eb <= env
                    res[f"{model}_b{batch}_{arm}_l{l:02d}"] = dict(mode=mode, phi=phi, err_balanced=eb,
                                                                  err_folded=ef, envelope=env, within=eb <= env,
                                                                  kept_optional_per_unit=float(
                                                                      keep[:, :meta["m0"]].sum()) / keep.shape[0])
            # 100 graph replays + per-unit invariance on the primal (or first) arm, middle layer
            arm = "primal" if "primal" in maps else next(iter(maps))
            keep = maps[arm][G["layers"] // 2].cuda()
            mode, _ = phi_mode(keep, grp)
            bal = cs.BalancedSparse(batch * G["NH"], T, scale, "cuda", heads=G["NH"], group=grp, mode=mode, chunk=16)

            def run(keep=keep, bal=bal):
                bal.pack(keep)
                return bal(q, k, v)
            ref0 = run().clone()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            c0 = gate.snapshot()
            with torch.cuda.graph(graph):
                o = run()
            c1 = gate.snapshot()
            same = 0
            for _ in range(100):
                graph.replay()
                torch.cuda.synchronize()
                same += int(torch.equal(o, ref0))
            del graph
            ok_rep &= same == 100
            inv = None
            if batch > 1:
                other = [a for a in maps if a != arm]
                alt = maps[other[0]][G["layers"] // 2].cuda() if other else torch.flip(keep, (0,))
                k2 = keep.clone()
                k2[G["NH"]:] = alt[G["NH"]:]
                k2[G["NH"]:, meta["m0"]:] = True
                bal.pack(k2)
                y2 = bal(q, k, v)
                inv = bool(torch.equal(y2[:, :G["NH"]], ref0[:, :G["NH"]]))
                ok_inv &= inv
            res[f"{model}_b{batch}_replay"] = dict(arm=arm, mode=mode, replays=100, bitwise_equal=same,
                                                   capture_delta={kk: c1[kk] - c0[kk] for kk in c1},
                                                   per_unit_invariance=inv)
            del q, k, v, qf, kf, vf
            torch.cuda.empty_cache()
    sel = selector_parity()
    doc = dict(cells=res, envelope_rule="max|Y_bal - Y_ref32| <= max(2 x max|Y_folded - Y_ref32|, 2^-8)",
               all_within_envelope=ok_env, all_replays_bitwise=ok_rep, per_unit_invariance=ok_inv, selector=sel,
               pass_g11=bool(ok_env and ok_rep and ok_inv and sel["selector_equal"]))
    g18.write_public(out / "g11_parity.json", doc, exist_ok=True)
    print("G1.1", doc["pass_g11"], dict(env=ok_env, replay=ok_rep, inv=ok_inv, sel=sel["selector_equal"]), flush=True)
    return doc


def selector_parity():
    """RCE discovery CUDA vs reference (FP8 optional / exact mandatory) and fused selector == FP32 reference fed the
    CUDA discovery outputs (both variants, five lambdas), LLaDA and SDAR geometry, 32K."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_18_kernels as k18
    out, equal = {}, True
    gen = torch.Generator(device="cuda").manual_seed(37)
    for model in ("llada", "sdar"):
        G = GEOM[model]
        length = 33856
        q, k, v = state(model, 1, length, gen)
        T = k10.tile_count(length)
        m0 = T - 1
        f8 = k10.FP8Keys(G["NKV"], length + 64, D, "cuda").extend(k, 64 * m0)
        cc = k18.ContrastCache(G["NKV"], length + 64, D, "cuda").build(v, 64 * m0)
        lm, lw = k18.rce_discovery(q, k, f8.buf, f8.chan, cc.n, D ** -.5, m0, length)
        rl, rw = k18.rce_discovery_reference(q, k, f8.buf, f8.chan, cc.n, D ** -.5, m0, length)
        fin = torch.isfinite(rw)
        d_lm = float((lm - rl).abs().max())
        d_lw = float((lw - rw)[fin].abs().max()) if bool(fin.any()) else 0.
        omega = torch.rand(G["NH"], device="cuda", generator=gen) + .5
        sigma = torch.rand((1, R), device="cuda", generator=gen) * 4 + 1
        cells = {}
        for gqa in (False, True):
            for lam in (0.004, 0.016, 0.064, 0.256, 1.0):
                kc, ncu = k18.rce_select(lm, lw, q, k, v, cc, omega, sigma, D ** -.5, m0, length, lam, gqa=gqa,
                                         heads=G["NH"])
                kr, nr = k18.rce_select_reference(lm, lw, q, k, v, cc, omega, sigma, D ** -.5, m0, length, lam,
                                                  gqa=gqa, heads=G["NH"])
                diff = int((kc.cpu() != kr.cpu()).sum())
                cells[f"{'gqa' if gqa else 'head'}_{lam:g}"] = dict(differing_tiles=diff,
                                                                    kept_mean=float(ncu.float().mean()))
                equal &= diff == 0
        out[model] = dict(discovery_max_abs_lm=d_lm, discovery_max_abs_lw=d_lw, selector=cells)
        del q, k, v, f8, cc
        torch.cuda.empty_cache()
    return dict(models=out, selector_equal=bool(equal),
                note="selector equality on identical (CUDA) discovery inputs; discovery deviation reported (FP8 sum "
                     "order) -- the frozen fast-lse kernel has the same FP8 order dependence")


# ----------------------------------------------------------------------------- G1.2
def compiled_kernels():
    import importlib
    out = []
    for mod, name in KERNEL_FNS:
        fn = getattr(importlib.import_module(mod), name)
        caches = getattr(fn, "device_caches", None)
        if caches:
            for c in caches.values():
                kc = c[0] if isinstance(c, tuple) else c
                out += [(name, kern) for kern in kc.values()]
        elif hasattr(fn, "cache"):
            for kc in fn.cache.values():
                out += [(name, kern) for kern in kc.values()]
    return out


def spills():
    rows = []
    for name, kern in compiled_kernels():
        try:
            kern._init_handles()
        except Exception:                                                       # noqa: BLE001
            pass
        rows.append(dict(kernel=name, n_regs=getattr(kern, "n_regs", None), n_spills=getattr(kern, "n_spills", None)))
    return rows


def g12(out, gate):
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_18_consumer as cs
    from experiments import gate1_18_kernels as k18
    gen = torch.Generator(device="cuda").manual_seed(41)
    scale = D ** -.5
    cases, ok = {}, True
    H, KV = 16, 4
    L = 64 * 37 - 21                                    # partial last tile
    T = k10.tile_count(L)
    q, k, v = state("llada", 2, L, gen)
    qf, kf, vf = q.float(), k.float(), v.float()
    base = torch.rand((2 * H, T), device="cuda", generator=gen) < 0.3
    variants = dict(k_zero=torch.zeros_like(base), k_all=torch.ones_like(base), random=base.clone(),
                    tile0_omitted=base.clone())
    variants["tile0_omitted"][:, 0] = False
    for name, keep in variants.items():
        keep = keep.clone()
        keep[:, -1] = True
        for mode in ("gqa", "head"):
            bal = cs.BalancedSparse(2 * H, T, scale, "cuda", heads=H, group=H // KV, mode=mode, chunk=8)
            bal.pack(keep)
            y = bal(q, k, v).float()
            ref = cs.sparse_attention_reference(qf, kf, vf, keep, scale, heads=H)
            err = float((y - ref).abs().max())
            cases[f"{name}_{mode}"] = dict(err=err, ok=err < 2e-2 and bool(y.isfinite().all()))
            ok &= cases[f"{name}_{mode}"]["ok"]
    # empty tail slots: capacity tiles > request tiles, ragged per-request lengths
    Tc = T + 9
    Lc = 64 * Tc
    q2, k2, v2 = state("llada", 2, Lc, gen)
    lens = torch.tensor([L, Lc - 100], dtype=torch.int32, device="cuda")
    keep = torch.rand((2 * H, Tc), device="cuda", generator=gen) < 0.3
    keep[:H, T:] = False
    keep[:H, T - 1] = True
    keep[H:, -1] = True
    for mode in ("gqa", "head"):
        bal = cs.BalancedSparse(2 * H, Tc, scale, "cuda", heads=H, group=H // KV, mode=mode, chunk=8)
        bal.pack(keep, lens=lens)
        y = bal(q2, k2, v2).float()
        ref = cs.sparse_attention_reference(q2.float(), k2.float(), v2.float(), keep, scale, lens.tolist(), heads=H)
        err = float((y - ref).abs().max())
        cases[f"ragged_tail_{mode}"] = dict(err=err, ok=err < 2e-2 and bool(y.isfinite().all()))
        ok &= cases[f"ragged_tail_{mode}"]["ok"]
    del q, k, v, qf, kf, vf, q2, k2, v2
    torch.cuda.empty_cache()

    # recompile audit: warm one length per selector pow2 bucket, then 5 unseen lengths -> 0 compiles
    def chain(model, length):
        G = GEOM[model]
        qq, kk, vv = state(model, 1, length, gen)
        TT = k10.tile_count(length)
        m0 = TT - 1
        f8 = k10.FP8Keys(G["NKV"], length + 64, D, "cuda").extend(kk, 64 * m0)
        cc = k18.ContrastCache(G["NKV"], length + 64, D, "cuda").build(vv, 64 * m0)
        lm, lw = k18.rce_discovery(qq, kk, f8.buf, f8.chan, cc.n, scale, m0, length)
        om = torch.ones(G["NH"], device="cuda")
        sg = torch.full((1, R), 3., device="cuda")
        for gqa in (False, True):
            keep, _ = k18.rce_select(lm, lw, qq, kk, vv, cc, om, sg, scale, m0, length, 0.03, gqa=gqa, heads=G["NH"])
            for mode in ("gqa", "head"):
                bal = cs.BalancedSparse(G["NH"], TT, scale, "cuda", heads=G["NH"], group=G["NH"] // G["NKV"],
                                        mode=mode, chunk=16)
                bal.pack(keep)
                bal(qq, kk, vv)
        torch.cuda.synchronize()
    # one warm length per selector TP2 bucket: T in (256, 512] (<= 32K) and T in (512, 1024] (32K-64K)
    warm = {"llada": (32000, 65536), "sdar": (32000, 65536)}
    unseen = {"llada": (30001, 32769, 34500, 40961, 61000), "sdar": (29999, 31000, 33000, 37777, 64000)}
    for model in warm:
        for length in warm[model]:
            chain(model, length)

    def by_kernel():
        cnt = {}
        for name, _ in compiled_kernels():
            cnt[name] = cnt.get(name, 0) + 1
        return cnt
    c0, b0 = gate.snapshot(), by_kernel()
    for model in unseen:
        for length in unseen[model]:
            chain(model, length)
    c1, b1 = gate.snapshot(), by_kernel()
    compiles = c1["triton"] - c0["triton"]
    per_kernel = {n: b1.get(n, 0) - b0.get(n, 0) for n in set(b0) | set(b1)}
    sp = spills()
    zero_spills = bool(sp) and all((r["n_spills"] or 0) == 0 for r in sp)
    consumer = [r for r in sp if r["kernel"] in CONSUMER_KERNELS]
    zero_spills_consumer = bool(consumer) and all((r["n_spills"] or 0) == 0 for r in consumer)
    consumer_compiles = sum(v for n, v in per_kernel.items() if n in CONSUMER_KERNELS)
    doc = dict(cases=cases, edge_cases_ok=ok, warm_lengths=warm, unseen_lengths=unseen, unseen_compiles=compiles,
               unseen_compiles_by_kernel=per_kernel, spills=sp, zero_spills=zero_spills,
               consumer_kernels=sorted(CONSUMER_KERNELS), consumer_unseen_compiles=consumer_compiles,
               zero_spills_consumer=zero_spills_consumer,
               note="selector TP2 (next pow2 of T) is a constexpr: one warm length per bucket (T <= 512 and "
                    "512 < T <= 1024); the consumer and discovery do not specialize on the length (do_not_specialize). "
                    "pass_g12 covers every Gate 1.18 kernel (incl. the fused RCE selector); pass_g12_consumer covers "
                    "the BalancedSparse consumer alone (the selector-agnostic systems claim)",
               pass_g12=bool(ok and compiles == 0 and zero_spills),
               pass_g12_consumer=bool(ok and consumer_compiles == 0 and zero_spills_consumer))
    g18.write_public(out / "g12_edges.json", doc, exist_ok=True)
    print("G1.2", doc["pass_g12"], dict(edges=ok, compiles=compiles, by_kernel=per_kernel, spills=zero_spills,
                                        consumer=doc["pass_g12_consumer"]), flush=True)
    return doc


# ----------------------------------------------------------------------------- G1.3
def copy_bandwidth():
    import torch
    x = torch.empty(2 ** 30, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = 0.
    for _ in range(10):
        s.record()
        y.copy_(x)
        e.record()
        e.synchronize()
        best = max(best, 2 * x.numel() / (s.elapsed_time(e) * 1e-3))
    del x, y
    torch.cuda.empty_cache()
    return best


def skew_map(batch, heads, group, T, mean_k, skew, gen):
    """Fixed per-request sum ``heads * mean_k`` optional tiles; head 0 of each request keeps ``skew * mean_k``, the
    others share the remainder equally; positions uniform without replacement; mandatory last tile kept."""
    import torch
    m0 = T - 1
    keep = torch.zeros((batch * heads, T), dtype=torch.bool)
    heavy = min(m0, int(round(skew * mean_k)))
    light = (heads * mean_k - heavy) / (heads - 1)
    for b in range(batch):
        for h in range(heads):
            kk = heavy if h == 0 else int(round(light))
            idx = torch.randperm(m0, generator=gen)[:kk]
            keep[b * heads + h, idx] = True
    keep[:, m0:] = True
    return keep


def unique_bytes(keep, group, length, rows=R):
    u, t = keep.shape
    union = keep.reshape(u // group, group, t).any(1).sum()
    kv_tok = min(int(union) * 64, (u // group) * length)
    return int(kv_tok * D * 2 * 2 + 2 * u * rows * D * 2)


def g13(out, gate, args):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_18_consumer as cs
    from experiments.gate1_7_latency import median, time_graphs
    from experiments import gate1_10_kernels as k10
    peak = copy_bandwidth()
    gen = torch.Generator().manual_seed(43)
    cg = torch.Generator(device="cuda").manual_seed(47)
    scale = D ** -.5
    rows, cells = [], {}
    sms = sm_count()
    for model in ("llada", "sdar"):
        G = GEOM[model]
        grp = G["NH"] // G["NKV"]
        length = 33856
        T = k10.tile_count(length)
        mean_k = max(1, round(0.05 * (T - 1)))
        for batch in (1, 4, 8):
            g18.checkpoint()
            q, k, v = state(model, batch, length, cg)
            ops, meta = {}, {}
            for s in SKEWS:
                keep = skew_map(batch, G["NH"], grp, T, mean_k, s, gen).cuda()
                meta[s] = dict(unique_bytes=unique_bytes(keep, grp, length), phi=cs.union_inflation(keep, grp))
                for mode in ("head", "gqa"):
                    for c in CHUNKS:
                        bal = cs.BalancedSparse(batch * G["NH"], T, scale, "cuda", heads=G["NH"], group=grp,
                                                mode=mode, chunk=c, grid=2 * sms)
                        bal.pack(keep)
                        ops[f"bal_{mode}_c{c}_s{s}"] = (lambda b=bal: b(q, k, v))
                for sp in SPLITS:
                    f = k8.FoldedSparse(batch * G["NH"], T, sp, scale, "cuda")
                    f.pack(keep)
                    ops[f"fold_p{sp}_s{s}"] = (lambda f=f: f(q, k, v))
            samples, graphs, _ = time_graphs(ops, args.rounds, args.repeats, gate)
            del graphs
            med = {kk: median(vv) for kk, vv in samples.items()}
            cell = {}
            for fam, cands in (("bal_head", [f"bal_head_c{c}" for c in CHUNKS]),
                               ("bal_gqa", [f"bal_gqa_c{c}" for c in CHUNKS]),
                               ("folded", [f"fold_p{sp}" for sp in SPLITS])):
                best = min(cands, key=lambda c: med[f"{c}_s1"])          # config fixed at skew 1, held across skews
                t = {s: med[f"{best}_s{s}"] for s in SKEWS}
                growth = max(t[s] / t[1] - 1 for s in SKEWS)
                bw = {s: meta[s]["unique_bytes"] / (t[s] * 1e-6) for s in SKEWS}
                cell[fam] = dict(config=best, us=t, growth_max=growth, unique_bw_frac_of_copy={
                    s: bw[s] / peak for s in SKEWS}, unique_bw_GBps={s: bw[s] / 1e9 for s in SKEWS})
                for s in SKEWS:
                    rows.append(dict(model=model, batch=batch, length=length, family=fam, config=best, skew=s,
                                     us=t[s], unique_bytes=meta[s]["unique_bytes"], phi=meta[s]["phi"],
                                     unique_bw_frac=bw[s] / peak))
            cells[f"{model}_b{batch}"] = dict(cell, mean_k=mean_k, tiles=T, phi={s: meta[s]["phi"] for s in SKEWS})
            print("G1.3", model, batch, {f: (round(c["growth_max"], 3), round(min(c["unique_bw_frac_of_copy"].values()),
                                                                          3)) for f, c in cell.items()}, flush=True)
            del q, k, v, ops
            torch.cuda.empty_cache()
    bal_fam = lambda c: min((c["bal_head"], c["bal_gqa"]), key=lambda x: x["us"][1])  # noqa: E731
    growth_ok = all(bal_fam(c)["growth_max"] <= 0.05 for c in cells.values())
    bw_ok = all(min(bal_fam(c)["unique_bw_frac_of_copy"].values()) >= 0.70 for kk, c in cells.items()
                if not kk.endswith("_b1"))
    doc = dict(cells=cells, copy_bandwidth_GBps=peak / 1e9, nominal_hbm3_GBps=3350.,
               rule=dict(growth="max_s t(s) / t(1) - 1 <= 5 % (config fixed at skew 1)",
                         bandwidth="unique bytes / t >= 70 % of the measured device copy bandwidth, B >= 4"),
               growth_ok=growth_ok, bandwidth_ok=bw_ok, pass_g13=bool(growth_ok and bw_ok),
               np_version=np.__version__)
    g18.write_public(out / "g13_skew.json", doc, exist_ok=True)
    _write_csv(out / "g13_skew.csv", rows)
    print("G1.3", doc["pass_g13"], dict(growth=growth_ok, bw=bw_ok, copy_GBps=round(peak / 1e9)), flush=True)
    return doc


# ----------------------------------------------------------------------------- G1.4 / G1.5 / C2 module bench
def upper95(num, den, draws=10000, seed=1729):
    import numpy as np
    a, d = np.asarray(num), np.asarray(den)
    idx = np.random.default_rng(seed).integers(0, len(a), (draws, len(a)))
    boot = np.median(a[idx], 1) / np.median(d[idx], 1)
    return dict(ratio=float(np.median(a) / np.median(d)), upper95=float(np.quantile(boot, .95)),
                lower95=float(np.quantile(boot, .05)))


def g14(out, gate, args, maps_by_model, decision):
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_18_consumer as cs
    from experiments import gate1_18_kernels as k18
    from experiments import gate1_18_screen as sc
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import median, time_graphs
    from experiments.gate1_bvsa_selectors import prefix_budget
    try:
        import flashinfer  # noqa: F401
        fi_ok, fi_note = True, "flashinfer importable"
    except Exception as e:                                                      # noqa: BLE001
        fi_ok, fi_note = False, f"flashinfer unavailable in the pinned env: {type(e).__name__}"
    rows, cells = [], {}
    sms = sm_count()
    scale = D ** -.5
    gen = torch.Generator(device="cuda").manual_seed(53)
    for model, ev in maps_by_model.items():
        G = GEOM[model]
        NH, NKV, L = G["NH"], G["NKV"], G["layers"]
        grp = NH // NKV
        win, lam = winner_lambda(decision, model)
        for batch in args.batches:
            g18.checkpoint()
            if g18.lease_hours() >= args.stop_hours:
                break
            maps, meta = batch_maps(ev, batch, L)
            length, T, m0 = meta["length"], meta["tiles"], meta["m0"]
            must = range(m0, T)
            U, KV = batch * NH, batch * NKV
            q, k, v = state(model, batch, length, gen)
            f8 = k10.FP8Keys(KV, length + 64, D, "cuda").extend(k, 64 * m0)
            cc = k18.ContrastCache(KV, length + 64, D, "cuda").build(v, 64 * m0)
            lm8 = torch.empty((U, T, 32), device="cuda")
            lmw = torch.empty((U, T, 32), device="cuda")
            lm = torch.empty((U, T, 32), device="cuda")
            parm, quota, cap, floor = sc.primal_plan(prefix_budget(T, 1, 0.95), m0, NH)
            B95 = prefix_budget(T, 1, 0.95)
            b2 = min(m0, 2 * B95)
            cfg = k8.discovery_launch(disc_table(), T * batch)
            sw = k8.SelectWorkspace(lm, b2)
            keep_em = k8.select_fused(k8.llada_gqa_exact_discovery(q, k, scale, out=lm, **cfg), must, 0., b2,
                                      fixed=b2, workspace=sw).clone()
            arms = list(maps)
            dmaps = {a: [m.cuda().contiguous() for m in maps[a]] for a in arms}
            mid = L // 2
            # --- configuration choice (per arm, middle layer; every consumer gets its best configuration)
            cand = {}
            dense = {s: k8.SplitDenseFused(U, KV, length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
            for s, op in dense.items():
                cand[f"dense|s{s}"] = (lambda op=op: op(q, k, v))
            modes = {}
            for a in arms + ["em2b"]:
                mp = keep_em if a == "em2b" else dmaps[a][mid]
                modes[a], _ = phi_mode(mp, grp)
                for s in SPLITS:
                    c = k8.FoldedSparse(U, T, s, scale, "cuda", bos=a != "em2b")
                    c.pack(mp)
                    cand[f"{a}|folded|s{s}"] = (lambda c=c: c(q, k, v))
                    if a != "em2b":
                        c2 = cs.ChunkPackFA4(U, T, s, scale, "cuda")
                        c2.pack(mp)
                        cand[f"{a}|chunkpack|s{s}"] = (lambda c=c2: c(q, k, v))
                if a == "em2b":
                    continue
                for ch in CHUNKS:
                    for gm in GRIDS:
                        for md in BAL_MODES:            # phi rule's mode AND the other one: best config wins
                            b = cs.BalancedSparse(U, T, scale, "cuda", heads=NH, group=grp, mode=md, chunk=ch,
                                                  grid=gm * sms)
                            b.pack(mp)
                            cand[f"{a}|balanced|c{ch}g{gm}{md[0]}"] = (lambda b=b: b(q, k, v))
            samples, graphs, _ = time_graphs(cand, 5, 5, gate)
            del graphs
            mc = {kk: median(vv) for kk, vv in samples.items()}
            best = {}
            for kk in mc:
                key = kk.rsplit("|", 1)[0]
                if key not in best or mc[kk] < mc[best[key]]:
                    best[key] = kk
            del cand, samples
            torch.cuda.empty_cache()

            shared = {}

            def make(a, cons, keep):
                tag = best[f"{a}|{cons}"].rsplit("|", 1)[1]
                if cons == "balanced":
                    ch, gm, md = parse_bal_tag(tag)
                    c = cs.BalancedSparse(U, T, scale, "cuda", heads=NH, group=grp, mode=md, chunk=ch,
                                          grid=gm * sms)
                    if a in shared:                     # ops replay sequentially: one workspace per arm
                        c.share_workspace(shared[a])
                    else:
                        shared[a] = c
                elif cons == "chunkpack":
                    c = cs.ChunkPackFA4(U, T, int(tag[1:]), scale, "cuda")
                else:
                    c = k8.FoldedSparse(U, T, int(tag[1:]), scale, "cuda", bos=a != "em2b")
                c.pack(keep)
                return c
            ops = {"dense": (lambda op=dense[int(best["dense"].rsplit("|s", 1)[1])]: op(q, k, v))}
            em = make("em2b", "folded", keep_em)
            ops["em2b_held"] = lambda: em(q, k, v)

            def em_refresh():
                x = k8.llada_gqa_exact_discovery(q, k, scale, out=lm, **cfg)
                em.pack(k8.select_fused(x, must, 0., b2, fixed=b2, workspace=sw))
                return em(q, k, v)
            ops["em2b_refresh"] = em_refresh
            ops["fp8_commit"] = _commit_op(f8, k, 64 * m0 - 64, 64 * m0 - 32)

            def cc_commit():
                cc.filled = 64 * (m0 - 1)
                cc.extend(v, 64 * m0)
                return cc.n
            ops["contrast_commit"] = cc_commit
            # selectors (the refresh consumes the selector's OWN map)
            fw = {}
            ws = k18.RCEWorkspace(U, T, "cuda")
            omega = torch.rand(NH, device="cuda", generator=gen) + .5
            sigma = torch.rand((batch, R), device="cuda", generator=gen) * 4 + 1

            def primal_select(capx, target=0.95):
                pm, qt, cp, fl = sc.primal_plan(prefix_budget(T, 1, target), m0, NH)
                capx = cp if capx is None else capx
                if capx not in fw:
                    fw[capx] = k10.FloorWorkspace(U, T, 32, capx, T, "cuda")
                x = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, scale, m0, length, out=lm8)
                return k13.select_principled(x, must, capx, NH * qt, form=pm.rank, tiles=T, mandatory_tiles=must,
                                             batch=batch, bos=pm.bos, q=q, k=k, scale=scale, workspace=fw[capx],
                                             floor=fl)
            tw = {}

            def cond_select(mode, lamv):
                from experiments import gate1_17_kernels as k17
                if "w" not in tw:
                    tw["w"] = k17.ThresholdWorkspace(U, T, 32, T, "cuda")
                capc = k17.cap_of("c128", m0)
                x = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, scale, m0, length, out=lm8)
                return k17.select_threshold(x, must, capc, lamv, mode=mode, tiles=T, mandatory_tiles=must, bos=True,
                                            q=q, k=k, scale=scale, units_per_kv=grp, workspace=tw["w"])

            def rce_select_fn(variant, lamv):
                def run():
                    x, w = k18.rce_discovery(q, k, f8.buf, f8.chan, cc.n, scale, m0, length, out=lm8, outw=lmw)
                    if variant == "rce_layer":
                        kp, _ = k18.rce_select_layer(x, w, q, k, v, cc, omega, sigma, scale, m0, length, lamv,
                                                     heads=NH)
                        return kp
                    kp, _ = k18.rce_select(x, w, q, k, v, cc, omega, sigma, scale, m0, length, lamv,
                                           gqa=variant == "rce_gqa", heads=NH, workspace=ws)
                    return kp
                return run

            def selector_of(a):
                if a == "primal":
                    return lambda: primal_select(cap)
                if a == "primal_uncapped":
                    return lambda: primal_select(m0)
                if a.startswith("primal@"):
                    return lambda t=float(a.split("@")[1]): primal_select(None, t)
                if a.startswith("primal_unc@"):
                    return lambda t=float(a.split("@")[1]): primal_select(m0, t)
                if a.startswith("cond_"):                       # Gate 1.17 cond_<rel|damp>_<lambda> (c128 cap law)
                    _, md, lv = a.split("_")[:3]
                    return lambda md=md, lv=float(lv): cond_select("rel_damp" if md == "damp" else "rel_topp", lv)
                if a.startswith("rce_") and "@" in a:
                    vname, lv = a.split("@")
                    return rce_select_fn(vname, float(lv))
                return None
            consumers = ["folded", "chunkpack", "balanced"]
            for a in arms:
                sel = selector_of(a)
                for cons in consumers:
                    for l in range(L):
                        c = make(a, cons, dmaps[a][l])
                        ops[f"{a}|{cons}|held_l{l:02d}"] = (lambda c=c: c(q, k, v))
                    if sel is not None:
                        c = make(a, cons, dmaps[a][mid])

                        def refresh(c=c, sel=sel):
                            kp = sel()
                            c.pack(kp)
                            return c(q, k, v)
                        ops[f"{a}|{cons}|refresh"] = refresh
            if fi_ok:
                for a in arms:
                    try:
                        fic = cs.FlashInferUnion(U, KV, T, scale, "cuda")
                        fic.pack(dmaps[a][mid], length)
                        ops[f"{a}|flashinfer|held_mid"] = (lambda c=fic: c(q, k, v))
                    except Exception as e:                                       # noqa: BLE001
                        fi_note = f"flashinfer plan failed: {type(e).__name__}: {str(e)[:120]}"
                        break
            samples, graphs, untimed = time_graphs(ops, args.rounds, args.repeats, gate)
            del graphs
            m = {kk: median(vv) for kk, vv in samples.items()}
            key = f"{model}_{batch}x{length}"
            per = {"dense": [np.asarray(samples["dense"])] * L,
                   "em2b": [np.asarray(samples["em2b_held"]) * (1 - F_REFRESH) +
                            np.asarray(samples["em2b_refresh"]) * F_REFRESH] * L}
            held_mod = {}
            for a in arms:
                commit = np.asarray(samples["fp8_commit"]) + (np.asarray(samples["contrast_commit"]) if "@" in a
                                                              else 0.)
                for cons in consumers:
                    hk = [np.asarray(samples[f"{a}|{cons}|held_l{l:02d}"]) for l in range(L)]
                    held_mod[f"{a}|{cons}"] = np.sum(np.stack(hk), 0)
                    rk = f"{a}|{cons}|refresh"
                    if rk in samples:
                        rf = np.asarray(samples[rk])
                        # refresh cost measured on the middle layer's selector + consumer; held per layer
                        per[f"{a}|{cons}"] = [(1 - F_REFRESH) * h + F_REFRESH * (rf - np.asarray(
                            samples[f"{a}|{cons}|held_l{mid:02d}"]) + h) + commit / 8. for h in hk]
                    for l in range(L):
                        rows.append(dict(model=model, config=key, batch=batch, length=length, arm=a, consumer=cons,
                                         layer=l, held_us=m[f"{a}|{cons}|held_l{l:02d}"],
                                         refresh_us=m.get(rk), consumer_config=best[f"{a}|{cons}"].rsplit("|", 1)[1],
                                         mode=(parse_bal_tag(best[f"{a}|{cons}"].rsplit("|", 1)[1])[2]
                                               if cons == "balanced" else ""), phi_rule_mode=modes[a]))
            mods = {a: np.sum(np.stack(vv), 0) for a, vv in per.items()}
            ratios = {}
            for a in mods:
                for ref in ("dense", "em2b", "primal|folded", "primal@0.95|folded"):
                    if ref in mods and ref != a:
                        ratios[f"{a}__vs__{ref}"] = upper95(mods[a], mods[ref])
            held_ratio = {}
            for a in arms:
                for cons in ("balanced", "chunkpack"):
                    held_ratio[f"{a}|{cons}__vs__{a}|folded"] = upper95(held_mod[f"{a}|{cons}"], held_mod[f"{a}|folded"])
            cells[key] = dict(model=model, batch=batch, length=length, tiles=T, m0=m0, meta=meta, em2b_tiles=b2,
                              primal_plan=dict(quota=quota, cap=cap, floor=floor), best_configs=best, modes=modes,
                              module_us={a: float(np.median(vv)) for a, vv in mods.items()},
                              held_module_us={a: float(np.median(vv)) for a, vv in held_mod.items()},
                              ratios=ratios, held_ratios=held_ratio, untimed_counters=untimed,
                              flashinfer_mid_us={a: m.get(f"{a}|flashinfer|held_mid") for a in arms},
                              map_stats={a: dict(phi=cs.union_inflation(dmaps[a][mid], grp),
                                                 kept_optional_per_unit=float(dmaps[a][mid][:, :m0].sum()) / U,
                                                 max_k=int(dmaps[a][mid][:, :m0].sum(1).max())) for a in arms})
            print("G1.4", key, {a: round(vv, 1) for a, vv in cells[key]["module_us"].items()}, flush=True)
            del q, k, v, f8, cc, ops, samples, dmaps
            torch.cuda.empty_cache()
    _write_csv(out / "stage1_consumer_bench.csv", rows)
    doc = dict(cells=cells, f_refresh=F_REFRESH, flashinfer=fi_note, chunks=CHUNKS, grids=GRIDS, splits=SPLITS,
               note=("held per layer on each arm's real map; refresh = selector (discovery + rule) on a synthetic "
                     "state of the cell's geometry, its OWN output map packed and consumed; commit = FP8 key commit "
                     "(+ contrast-cache extend for RCE) per canvas amortized over N/C = 8 calls; r = 4 schedule, "
                     "f = 1/4 for every arm"))
    g18.write_public(out / "g14_bench.json", doc, exist_ok=True)
    return doc


def g14_verdict(doc, decision):
    win = decision.get("winner") if decision else None
    cells = doc["cells"]

    def winner_arm(cell):
        return next((a.split("|")[0] for a in cell["module_us"] if win and a.startswith(win + "@")), None)
    checks = {}
    for key, cell in cells.items():
        wa = winner_arm(cell)
        if wa is None:
            continue
        r = cell["ratios"]
        checks[key] = dict(vs_em2b=r.get(f"{wa}|balanced__vs__em2b"), vs_primal_folded=r.get(
            f"{wa}|balanced__vs__primal|folded"))
    sdar1 = next((c for k, c in checks.items() if k.startswith("sdar_1x")), None)
    eight = [c for k, c in checks.items() if "_8x" in k]
    ok = bool(sdar1 and sdar1["vs_em2b"] and sdar1["vs_em2b"]["ratio"] <= 1.0 and eight and
              all(c["vs_primal_folded"]["upper95"] <= 1.0 for c in eight) and
              any(c["vs_primal_folded"]["upper95"] <= 0.97 for c in checks.values() if c["vs_primal_folded"]))
    # C2: Balanced strictly beats Folded on real maps (held, upper95 < 1) on the listed cells, Primal maps included
    c2_cells = [k for k in cells if k.startswith("llada_8x") or k.startswith("sdar_")]
    c2 = {k: {a: v for a, v in cells[k]["held_ratios"].items() if "|balanced__vs__" in a} for k in c2_cells}
    c2_ok = bool(c2) and all(v["upper95"] < 1.0 for d in c2.values() for v in d.values())
    return dict(winner=win, checks=checks, pass_g14=ok if win else None, c2_held_ratios=c2, c2_beats_folded=c2_ok)


# ----------------------------------------------------------------------------- DG D = 512 probe
def d512(out):
    import torch
    from experiments import gate1_18_consumer as cs
    res = {}
    gen = torch.Generator(device="cuda").manual_seed(59)
    for rows in (64, 32):
        try:
            U, T = 8, 704
            L = 64 * T
            q = torch.randn((U, rows, 512), device="cuda", dtype=torch.bfloat16, generator=gen)
            k = torch.randn((2, L, 512), device="cuda", dtype=torch.bfloat16, generator=gen)
            v = torch.randn((2, L, 512), device="cuda", dtype=torch.bfloat16, generator=gen)
            keep = torch.rand((U, T), device="cuda", generator=gen) < 0.05
            keep[1] = False                                                      # empty unit (seqused_k = 0)
            keep[:, -1] = True
            keep[1, -1] = False
            bal = cs.BalancedSparse(U, T, 512 ** -.5, "cuda", heads=U, group=4, mode="head", chunk=8, rows=rows,
                                    dim=512)
            bal.pack(keep)
            y = bal(q, k, v)
            torch.cuda.synchronize()
            ref = cs.sparse_attention_reference(q.float(), k.float(), v.float(), keep, 512 ** -.5, heads=U)
            res[f"rows{rows}"] = dict(compiled=True, finite=bool(y.isfinite().all()),
                                      err=float((y.float() - ref).abs().max()), spills=spills())
        except Exception as e:                                                  # noqa: BLE001
            res[f"rows{rows}"] = dict(compiled=False, error=f"{type(e).__name__}: {str(e)[:300]}")
        torch.cuda.empty_cache()
    doc = dict(probe=res, scope=("narrow feasibility probe only: D = 512 BalancedSparse compile / spill / empty-unit "
                                 "(BOS-only) NaN safety on a synthetic DG-like geometry; no DG paged-FA4 comparison "
                                 "on real 45K / 128K maps was run (DG Tier 2 is gated on time)"))
    g18.write_public(out / "dg_d512_probe.json", doc, exist_ok=True)
    return doc


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("tests", "g11", "g12", "g13", "g14", "d512", "bench", "all"))
    p.add_argument("--out", type=Path, default=g18.S1)
    p.add_argument("--captures", nargs="*", default=[])
    p.add_argument("--leaf", nargs="*", default=[], help="model:name=DIR recorded-mask leaves (Gate 1.17 maps)")
    p.add_argument("--decision", default=str(g18.S0F / "stage0_decision.json"))
    p.add_argument("--models", nargs="+", default=["llada", "sdar"])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    p.add_argument("--rounds", type=int, default=21)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--stop-hours", type=float, default=g18.WORKER_CUTOFF_HOURS)
    p.add_argument("--lock-clocks", type=int, default=0)
    args = p.parse_args(argv)
    setup()
    from scripts.llada_value_compile_gate import Gate
    out = args.out.resolve()
    if not out.is_relative_to(g18.STUDY):
        raise SystemExit("Stage 1 outputs must live under the Gate 1.18 study")
    out.mkdir(parents=True, exist_ok=True)
    g18.write_public(out / f"config_{args.cmd}.json", dict(vars(args), out=str(out), captures=[str(c) for c in
                                                                                             args.captures],
                                                           source_sha256=g18.source_hashes(SOURCES),
                                                           frozen=g18.assert_frozen(), utc=g18.utc()),
                     exist_ok=True)
    verdict = {}
    from experiments.gate1_18_e2e import locked_clocks
    with Gate() as gate, locked_clocks(args.lock_clocks) as clk:
        verdict["clock_lock"] = clk
        if args.cmd in ("tests", "all"):
            verdict["cuda_tests"] = tests(out)
        maps_by_model, decision = {}, None
        if args.cmd in ("g11", "g14", "bench", "all"):
            for model in args.models:
                maps_by_model[model], decision = load_maps(args, model)
        if args.cmd in ("g11", "bench", "all"):
            verdict["g11"] = g11(out, gate, maps_by_model)["pass_g11"]
        if args.cmd in ("g12", "bench", "all"):
            d12 = g12(out, gate)
            verdict["g12"], verdict["g12_consumer"] = d12["pass_g12"], d12["pass_g12_consumer"]
        if args.cmd in ("g13", "bench", "all"):
            verdict["g13"] = g13(out, gate, args)["pass_g13"]
        if args.cmd in ("g14", "bench", "all"):
            doc = g14(out, gate, args, maps_by_model, decision)
            verdict["g14"] = g14_verdict(doc, decision)
        if args.cmd in ("d512", "bench", "all"):
            verdict["d512"] = d512(out)["probe"]
    g18.write_public(out / f"stage1_gates_{args.cmd}.json", dict(verdict=verdict, lease_hours=g18.lease_hours(),
                                                                 utc=g18.utc()), exist_ok=True)
    print(json.dumps(verdict, default=str)[:2000], flush=True)


if __name__ == "__main__":
    main()
