"""Gate 2K (D-099) Track C1: does one fused block-causal pass cost less than two separate passes, and where does that stop?

Attention only, no model. For ``b`` rows per block, ``G`` query heads per KV head, key width ``D`` and prefix length ``L``
the sweep times three captured graphs:

* ``commit``: ``b`` rows over ``L`` keys;  ``step0``: ``b`` rows over ``L + b`` keys;
* ``fused``: ``2b`` rows ``[commit || step0]`` in one FA4 launch, each half with its own visible length.

Measured speedup = (commit + step0) / fused, against ``S(x) = 2 max(1, x) / max(1, 2x)`` with ``x = G b / I_ridge``. The
number of KV heads is kept at 64 so that one pass already fills the GPU (the assumption behind the formula); a second
grid with 8 KV heads shows what happens when it does not. Every kernel gets its own best split count.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402

c.bind()

BLOCKS, GROUPS, LENGTHS = (16, 32, 64, 128, 256), (2, 4, 8), (32768, 131072)
KV_FULL, KV_FEW = 64, 8
SPLITS = {KV_FULL: (1, 2), KV_FEW: (1, 2, 4, 8, 16)}
CLOCK, SMS, FLOP_PER_SM_CYCLE = 1.755e9, 132, 4096
HBM_BYTES = 3.35e12
# NVIDIA data sheet: 989.4 TFLOP/s dense BF16 at the 1,830 MHz boost of the SXM5 board with 132 SMs = 4,096 FLOP per SM and
# cycle; 3.35 TB/s HBM3. At the 1,755 MHz lock: 948.8 TFLOP/s, so the data-sheet ridge is 283.2 FLOP per byte.


def formula(x):
    """Predicted speedup of one fused pass over two separate passes; ``x`` = ``G b / ridge``."""
    return 2 * max(1., x) / max(1., 2 * x)


def datasheet_ridge():
    return CLOCK * SMS * FLOP_PER_SM_CYCLE / HBM_BYTES


def cells(part):
    """(KV heads, G, b, D, L) in run order."""
    if part == "main":
        return [(KV_FULL, G, b, 128, L) for L in LENGTHS for G in GROUPS for b in BLOCKS]
    if part == "few":
        return [(KV_FEW, G, b, 128, L) for L in LENGTHS for G in (4,) for b in BLOCKS]
    if part == "dg":                                                 # DiffusionGemma GLOBAL layers: 2 KV heads, D = 512
        return [(kv, 8, b, 512, L) for L in LENGTHS for kv in (2, 16) for b in (32, 64, 128, 256)]
    if part == "best":                                               # the cells where one thread block per head may not be enough
        return cells("few") + cells("dg") + [x for x in cells("main") if x[1] * x[2] <= 128]
    raise ValueError(part)


class SplitFused:
    """One fused block-causal pass whose prefix is cut into ``splits`` pieces that run as separate thread blocks (as our sparse and
    dense split kernels do), plus Step 0's own block as one more piece, all combined exactly. Works for every ``b`` and ``D``.
    ``q [U, 2b, D]``, ``k / v [KV, L + b, D]`` -> ``[2b, U, D]``."""

    def __init__(self, units, kv, L, b, splits, scale, D):
        import torch
        from experiments.numerical_qk_reuse import v27_fa4
        self.fwd, self.U, self.b, self.L, self.scale, self.D = v27_fa4.load(), units, b, L, scale, D
        chunk = -(-(-(-L // splits)) // 128) * 128
        bounds = [min(i * chunk, L) for i in range(splits + 1)]
        self.n = sum(y > x for x, y in zip(bounds, bounds[1:]))
        i32 = dict(device="cuda", dtype=torch.int32)
        self.cuk, self.cuq = torch.tensor(bounds[:self.n + 1], **i32), torch.arange(self.n + 1, **i32) * 2 * b
        self.max_k = max(y - x for x, y in zip(bounds, bounds[1:]))
        self.qrep = torch.empty((self.n, 2 * b, units, D), device="cuda", dtype=torch.bfloat16)
        self.out = torch.zeros(((self.n + 1) * 2 * b, units, D), device="cuda", dtype=torch.bfloat16)
        self.lse = torch.full((units, (self.n + 1) * 2 * b), -float("inf"), device="cuda")
        self.y = torch.empty((2 * b, units, D), device="cuda", dtype=torch.bfloat16)

    def __call__(self, q, k, v):
        from experiments import gate1_8_kernels as k8
        b, U, D, n, qs = self.b, self.U, self.D, self.n, q.transpose(0, 1)
        self.qrep.copy_(qs.expand(n, -1, -1, -1))
        o, lse, *_ = self.fwd(self.qrep.view(-1, U, D), k.transpose(0, 1)[:self.L], v.transpose(0, 1)[:self.L], cu_seqlens_q=self.cuq,
                              cu_seqlens_k=self.cuk, max_seqlen_q=2 * b, max_seqlen_k=self.max_k, softmax_scale=self.scale, causal=False,
                              return_lse=True, num_splits=1)
        self.out[:n * 2 * b].copy_(o)
        self.lse[:, :n * 2 * b].copy_(lse)
        o, lse, *_ = self.fwd(qs[None, b:], k.transpose(0, 1)[None, self.L:self.L + b], v.transpose(0, 1)[None, self.L:self.L + b],
                              softmax_scale=self.scale, causal=False, return_lse=True)
        self.out[n * 2 * b + b:].copy_(o[0])                         # the commit rows of this piece keep lse = -inf (they do not see it)
        self.lse[:, n * 2 * b + b:].copy_(lse[0])
        r = 2 * b
        return k8.fused_split_merge(self.out, self.lse, batch=1, splits=n + 1, heads=U, rows=r, y=self.y,
                                    out_strides=(r * self.out.stride(0), self.out.stride(0), self.out.stride(1)),
                                    lse_strides=(r * self.lse.stride(1), self.lse.stride(0), self.lse.stride(1)),
                                    y_strides=(0, self.y.stride(0), self.y.stride(1)))


PIECES = {KV_FULL: (2,), KV_FEW: (2, 4, 8, 16), 2: (4, 8, 16, 32), 16: (2, 4)}


def variants(kj, pool, kv, G, b, D, L, scale, q1, q2, K, V):
    """``{operation: {kernel name: call}}``: native FA4 (default tile and, for D = 128, the 128 x 160 tile chosen in Gate 2J) and
    the split kernels. Outputs come as ``[rows, heads, D]``."""
    from experiments import gate1_8_kernels as k8
    NH, n = kv * G, L + b
    u1, u2 = (x[0].transpose(0, 1).contiguous() for x in (q1, q2))
    out = dict(commit={}, step0={}, fused={})
    for t in (None, (128, 160)) if D == 128 else (None,):
        name = "native" if t is None else "native160"
        for op, length in (("commit", L), ("step0", n)):
            out[op][name] = lambda a=kj.NativeDense(1, NH, kv, length, 1, scale, "cuda", rows=b, dim=D, pool=pool, tile_mn=t): a(q1, K, V)[0]
        out["fused"][name] = lambda f=kj.NativeFused(1, NH, kv, n, 1, scale, "cuda", block=b, dim=D, pool=pool, tile_mn=t): f(q2, K, V).view(2 * b, NH, D)
    for s in PIECES[kv]:
        for op, length in (("commit", L), ("step0", n)):
            out[op][f"split{s}"] = lambda a=k8.SplitDenseFused(NH, kv, length, s, scale, "cuda", rows=b, dim=D), m=length: a(u1, K[:, :m], V[:, :m])
        out["fused"][f"split{s}"] = lambda f=SplitFused(NH, kv, L, b, s, scale, D): f(u2, K, V)
    return out


def check_outputs(ops):
    """Every kernel of one operation must give the native result: cosine of each output row, worst case over rows."""
    import torch
    worst = 1.
    for calls in ops.values():
        ref = calls["native"]().float().clone()
        for name, call in calls.items():
            cos = torch.nn.functional.cosine_similarity(call().float(), ref, dim=-1)
            worst = min(worst, float(cos.min()))
            assert worst > .999, (name, worst)
    return worst


def fit_ridge(rows):
    """One constant fitted to all (G b, speedup) pairs by least squares in log speedup."""
    grid = [2 ** (i / 32) for i in range(32 * 4, 32 * 12)]
    loss = lambda r: sum((math.log(formula(x / r)) - math.log(s)) ** 2 for x, s in rows)
    return min(grid, key=loss)


def run(args):
    os.umask(0o077)
    c.frozen_protocol()
    c.checkpoint(args.stop_hours)
    c.lease_env()
    import torch
    from experiments import gate2i_e2e as e
    from experiments import gate2j_kernels as kj
    from experiments.gate2j_timing import PowerTimer
    from experiments.gate3_dg_consumer import PartialPool
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    torch.set_grad_enabled(False)
    e.setup(c.S1)
    out, raw = c.S1 / f"roofline_{args.part}.csv", []
    gen = torch.Generator("cuda").manual_seed(0)
    with torch.inference_mode(), Gate() as gate, locked_clocks(c.LOCK_MHZ) as clk, PowerTimer(f"roofline_{args.part}") as pt:
        cache = None
        for kv, G, b, D, L in cells(args.part):
            c.checkpoint(args.stop_hours)
            NH, n, scale = kv * G, L + b, D ** -.5
            # The formula depends on G b only, so the batch is folded into the head axis: one request, ``kv`` KV heads.
            shape = (kv, L + 256, D)
            if cache is None or cache[0].shape != shape:
                cache = None
                e.free()
                cache = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(2)]
            K, V = cache
            q1 = torch.randn((1, b, NH, D), device="cuda", dtype=torch.bfloat16, generator=gen)
            q2 = torch.randn((1, 2 * b, NH, D), device="cuda", dtype=torch.bfloat16, generator=gen)
            pool, ops, cos = PartialPool(), {}, None
            if args.part == "best":
                byop = variants(kj, pool, kv, G, b, D, L, scale, q1, q2, K, V)
                cos = check_outputs(byop)
                ops = {f"{op}|{name}": call for op, calls in byop.items() for name, call in calls.items()}
            for s in () if args.part == "best" else SPLITS.get(kv, (1, 2, 4, 8, 16)):
                mk = lambda length, s=s: kj.NativeDense(1, NH, kv, length, s, scale, "cuda", rows=b, dim=D, pool=pool)
                f = kj.NativeFused(1, NH, kv, n, s, scale, "cuda", block=b, dim=D, pool=pool)
                ops[f"commit|{s}"] = lambda a=mk(L): a(q1, K, V)
                ops[f"step0|{s}"] = lambda a=mk(n): a(q1, K, V)
                ops[f"fused|{s}"] = lambda f=f: f(q2, K, V)
            graphs = e.capture(ops)
            pt.scope = f"{kv}|{G}|{b}|{D}|{L}"
            pt.time_jobs(graphs, {k: (k, None) for k in graphs}, args.rounds, 16, gate, seed=b + G)
            st = pt.stats()
            best = {k: min((x for x in st if x.startswith(k + "|")), key=lambda x: st[x]["ms"]) for k in ("commit", "step0", "fused")}
            t = {k: st[v]["ms"] for k, v in best.items()}
            row = dict(part=args.part, kv_heads=kv, G=G, b=b, Gb=G * b, D=D, L=L, commit_ms=t["commit"], step0_ms=t["step0"],
                       fused_ms=t["fused"], speedup=(t["commit"] + t["step0"]) / t["fused"], **{f"{'kernel' if cos else 'splits'}_{k}": v.split("|")[1] for k, v in best.items()},
                       bytes_per_pass=4 * kv * L * D, flop_commit=4 * NH * b * L * D, min_mhz=min(st[v]["min_mhz"] for v in best.values()),
                       max_power_w=max(st[v]["max_power_w"] for v in best.values()),
                       discarded_low_clock=sum(st[v]["discarded_low_clock"] for v in best.values()), lease_hours=round(c.lease_hours(), 4))
            if cos:
                row.update(worst_cosine_to_native=cos, native_commit_ms=st["commit|native"]["ms"], native_fused_ms=st["fused|native"]["ms"])
            row["commit_tb_per_s"] = row["bytes_per_pass"] / (t["commit"] * 1e9)
            row["fused_tflop_per_s"] = 2 * row["flop_commit"] / (t["fused"] * 1e9)
            raw.append(row)
            c.write_csv(out, raw)
            print(f"kv={kv} G={G} b={b} D={D} L={L}: {t['commit']:.3f} + {t['step0']:.3f} vs {t['fused']:.3f} ms = {row['speedup']:.2f}x "
                  f"[{' '.join(v.split('|')[1] for v in best.values())}] MHz {row['min_mhz']} P {row['max_power_w']:.0f} W lease={c.lease_hours():.3f}h", flush=True)
            del graphs, ops, q1, q2, pool
            e.free()
        snap = gate.snapshot()
    c.write_public(c.S1 / f"roofline_{args.part}_receipt.json", c.scrub_paths(dict(
        gate="2K", stage="C1", part=args.part, cells=len(raw), clock=clk, gate_cumulative=snap, graph_captures_inside_timing=0,
        datasheet_ridge=datasheet_ridge(), min_mhz=min(r["min_mhz"] for r in raw), utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
        **c.git_identity())))
    print("done roofline", args.part, flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("main", "few", "dg", "best"))
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    run(ap.parse_args())
