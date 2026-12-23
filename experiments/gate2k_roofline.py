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
    raise ValueError(part)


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
            pool, ops = PartialPool(), {}
            for s in SPLITS.get(kv, (1, 2, 4, 8, 16)):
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
                       fused_ms=t["fused"], speedup=(t["commit"] + t["step0"]) / t["fused"], splits_commit=int(best["commit"].split("|")[1]),
                       splits_step0=int(best["step0"].split("|")[1]), splits_fused=int(best["fused"].split("|")[1]),
                       bytes_per_pass=4 * kv * L * D, flop_commit=4 * NH * b * L * D, min_mhz=min(st[v]["min_mhz"] for v in best.values()),
                       max_power_w=max(st[v]["max_power_w"] for v in best.values()),
                       discarded_low_clock=sum(st[v]["discarded_low_clock"] for v in best.values()), lease_hours=round(c.lease_hours(), 4))
            row["commit_tb_per_s"] = row["bytes_per_pass"] / (t["commit"] * 1e9)
            row["fused_tflop_per_s"] = 2 * row["flop_commit"] / (t["fused"] * 1e9)
            raw.append(row)
            c.write_csv(out, raw)
            print(f"kv={kv} G={G} b={b} D={D} L={L}: {t['commit']:.3f} + {t['step0']:.3f} vs {t['fused']:.3f} ms = {row['speedup']:.2f}x "
                  f"MHz {row['min_mhz']} P {row['max_power_w']:.0f} W lease={c.lease_hours():.3f}h", flush=True)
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
    ap.add_argument("part", choices=("main", "few", "dg"))
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    run(ap.parse_args())
