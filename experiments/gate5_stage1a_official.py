"""Gate 5 Stage 1A (D-106): official kernels of other methods next to ours, and what their selection costs on the H100.

    kernels   one layer of sparse attention at equal kept fraction: our native kernel (with token 0 folded in), our previous one,
              MAGE's official Triton kernels (SNU-ARC/MAGE) and SparseD's official FlexAttention path (INV-WZQ/SparseD)
    select    one tile or token selection of one layer: the frozen audit callback, the native implementation that the compiled
              engine uses, and the official code where a repository contains it (MAGE, SparseD)

Official files are loaded read-only from the shallow checkouts of Gate 2S-1. MAGE keeps tokens that all four query heads of a
KV head share; our maps are per query head, so at the same kept fraction our kernel has to read the union of four maps. Three
map types show how much that matters: ``independent`` heads (the largest union), ``real`` (the union measured on real decodes),
and ``shared`` (one map per KV head, as in MAGE).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

from experiments import gate5_stage1a_bench as b
from experiments import gate5_stage1a_common as c

OFFICIAL = c.REPO / "results/gate2s1_paper_sota_e2e_20261215/private_cache/sota_kernels"
MAGE_DIR = OFFICIAL / "MAGE/sglang/python/sglang/srt/dllm/mage"
SKIPS, BATCHES, LENGTHS = (.7, .9, .95), (1, 4, 8), (32768, 65536, 131072)
METHODS = ("sota:mage@paper_k1024_d2", "sota:sparse_d@paper_r30", "sota:step_dllm@paper_d4", "sota:blasst@paper_cal70")


CHAIN, ALONE = 8, " (alone)"       # calls per captured graph: consecutive ones, as in a pass over the layers, and one alone


def chain(f, calls):
    def op():
        for _ in range(calls):
            out = f()
        return out
    return op


def union_maps(x, skip, overlap, seed):
    """Tile maps with exactly ``k`` optional tiles per head; a share ``overlap`` of them is common to the four heads of a KV
    head and the rest is independent. The last tile is always kept."""
    import torch
    T = -(-x.L // 64)
    k = max(1, round((1 - skip) * (T - 1)))
    common = round(overlap * k)
    g = torch.Generator().manual_seed(seed)
    keep = torch.zeros(x.U, T, dtype=torch.bool)
    for kv in range(x.KV):
        order = torch.randperm(T - 1, generator=g)
        for h in range(4):
            rest = order[common:][torch.randperm(T - 1 - common, generator=g)[:k - common]]
            keep[4 * kv + h, order[:common]] = True
            keep[4 * kv + h, rest] = True
    keep[:, -1] = True
    return keep


def read_fraction(keep):
    """Share of the tiles that a KV head has to read for its four query heads."""
    return float(keep.view(-1, 4, keep.shape[1]).any(1).float().mean())


def cmd_kernels(args):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.flex_attention import flex_attention
    from experiments import gate1_8_kernels as k8
    from experiments import gate2i_e2e as e
    from experiments import gate2s1_kernel_spotcheck as old
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate5_stage1a_kernels import call
    from experiments.gate5_stage1a_parity import Case, compare, pack_lists
    rows = []
    with b.session("official") as (gate, clk, pt):
        sdu = old.load("sparsed_utils", OFFICIAL / "SparseD/models/LLaDA/SparseD_utils.py")
        mage = old.load("mage_attention_kernels", MAGE_DIR / "attention_kernels.py")
        torch._dynamo.config.recompile_limit = 256               # one compiled version per geometry (the default allows 8, then runs eagerly)
        flex = torch.compile(flex_attention, dynamic=False)
        for model in args.models:
            old.NH, old.NKV = c.SHAPE[model]["NH"], c.SHAPE[model]["NKV"]
            for batch in args.batches:
                for length in args.lengths:
                    c.checkpoint()
                    x, t0 = Case(model, batch, length, qscale=1.), time.time()
                    NH, NKV, P = x.NH, x.NKV, length - 32
                    q4, k4, v4 = x.u.view(batch, NH, 32, 128), x.K.view(batch, NKV, length, 128), x.V.view(batch, NKV, length, 128)
                    gen = torch.Generator().manual_seed(batch + length)
                    ops, fraction, hold = {}, {}, []
                    part = torch.zeros(bb.SMS + x.KV, bb.PART_ROWS, 128, device="cuda")
                    work = torch.zeros(1 + x.KV, dtype=torch.int32, device="cuda")

                    def ours(table, mode, lists=None):
                        segs, span = table
                        hold.append((segs, span, lists))

                        def op():
                            call("g5_attn", mode, x.q, x.KV, x.K, x.V, x.KV, x.cap, segs, span, work, segs.shape[1], bb.SMS, lists, None,
                                 lists.shape[1] if mode else 0, x.out, part, len(part), None, NKV, bb.SCALE2, 1)
                            return x.out
                        return op
                    dense = tuple(torch.from_numpy(t).cuda() for t in bb.dense_segments([[(i, i, length) for i in range(batch)]], NKV, x.KV))
                    ops["ours_dense"] = ours(dense, 0)
                    for s in (1, 2, 4, 8, 16):
                        f = k8.SplitDenseFused(x.U, x.KV, length, s, x.scale, "cuda")
                        ops[f"fa4_dense|{s}"] = lambda f=f: f(x.u, x.K, x.V)

                    def sdpa():
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                            return torch.nn.functional.scaled_dot_product_attention(q4, k4, v4, enable_gqa=True)
                    ops["sdpa_flash_dense"] = sdpa
                    kc, vc = (z.permute(0, 2, 1, 3).reshape(batch * length, NKV, 128).contiguous() for z in (k4, v4))
                    qm = q4.permute(0, 2, 1, 3).reshape(batch * 32, NH, 128).contiguous()
                    kb, vb = (z.view(batch, length, NKV, 128)[:, P:].reshape(batch * 32, NKV, 128).contiguous() for z in (kc, vc))
                    checks = {}
                    for skip in args.skips:
                        for kind, overlap in (("independent", 0.), ("real", args.overlap), ("shared", 1.)):
                            keep = union_maps(x, skip, overlap, seed=int(1000 * skip) + batch)
                            fraction[f"{kind}@{skip}"] = read_fraction(keep)
                            segs, span, lists = pack_lists(x, keep)
                            ops[f"ours_{kind}@{skip}"] = ours((segs, span), 1, lists)
                            if kind != "shared":
                                cuda = keep.cuda().contiguous()
                                for s in (1, 2, 4):
                                    f = k8.FoldedSparse(x.U, keep.shape[1], s, x.scale, "cuda", bos=True)
                                    f.pack(cuda)
                                    ops[f"before_{kind}@{skip}|{s}"] = lambda f=f: f(x.u, x.K, x.V)
                                if kind == "independent" and batch * length <= 32768:
                                    checks[skip] = compare(x.units(ops[f"ours_{kind}@{skip}"]()), x.reference(keep=cuda))
                        ops[f"mage_triton@{skip}"] = old.MageSparse(mage, batch, length, int(round((1 - skip) * P)), qm, kc, vc, kb, vb, gen)
                        nkb = math.ceil(length / 128)
                        score = torch.rand((batch, NH, 1, nkb), generator=gen).cuda()
                        top = torch.topk(score, k=max(1, int(nkb * (1 - skip)) + 1), dim=-1, sorted=False).indices
                        mask = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, top, True)
                        mask[..., -1] = True
                        blk = sdu.create_block_mask_cached(sdu.customize_mask(mask, block_size=128), batch, NH, 32, length, device="cuda", _compile=True)
                        ops[f"sparsed_flex@{skip}"] = lambda blk=blk: flex(q4, k4, v4, block_mask=blk, enable_gqa=True)
                    name, st = f"{model}_{batch}x{length}", {}
                    for calls in (1, CHAIN):
                        graphs = e.capture({k: chain(f, calls) for k, f in ops.items() if calls == 1 or not k.startswith("sdpa")})
                        pt.scope = f"{name}|official{calls}"
                        pt.time_jobs(graphs, {k: (k, None) for k in graphs}, args.rounds, 16 // calls, gate, seed=batch + length)
                        st.update({k if calls == CHAIN else f"{k}{ALONE}": dict(v, ms=v["ms"] / calls, iqr_ms=v["iqr_ms"] / calls) for k, v in pt.stats().items()})
                        del graphs
                    best = {}
                    for k, v in st.items():                                # settings of one kernel: its fastest split count
                        key = k.removesuffix(ALONE).split("|")[0] + (ALONE if k.endswith(ALONE) else "")
                        if key not in best or v["ms"] < st[best[key]]["ms"]:
                            best[key] = k
                    us = {k: 1e3 * st[v]["ms"] for k, v in best.items()}
                    for alone, v in us.items():
                        k = alone.removesuffix(ALONE)
                        s, skip = st[best[alone]], k.split("@")[1] if "@" in k else ""
                        rows.append(dict(model_geometry=model, batch=batch, length=length, skip=skip, kernel=k.split("@")[0], calls_per_graph=1 if alone != k else CHAIN, us=round(v, 2),
                                         setting=best[alone].removesuffix(ALONE).partition("|")[2],
                                         kv_tiles_read=round(fraction.get(k.removeprefix("ours_"), float("nan")), 4) if k.startswith("ours_") and skip else "",
                                         mean_mhz=s["mean_mhz"], min_mhz=s["min_mhz"], bursts=s["bursts"], iqr_us=round(1e3 * s["iqr_ms"], 2)))
                    print(name, " ".join(f"{k} {v:.1f}" for k, v in us.items()), "| check", {k: round(v["cos"], 7) for k, v in checks.items()}, f"{time.time() - t0:.0f}s", flush=True)
                    del ops, x, hold, part, q4, k4, v4, kc, vc, qm, kb, vb, dense
                    b.free()
                    save("kernels", rows, clk, args)
    return rows


def save(what, rows, clk, args):
    c.write_timed(c.STUDY / "bench" / f"official_{what}_{args.tag}.json", clk, stage=f"official_{what}", rows=rows, overlap=args.overlap,
                  sources=dict(MAGE=head("MAGE"), SparseD=head("SparseD")))


def head(name):
    from experiments.gate2s1_kernel_spotcheck import git_head
    return git_head(OFFICIAL / name)


# ------------------------------------------------------------------------------------------------ selection cost
class MageSelection:
    """``MageAttention._select_topk`` of the official code for ``batch`` requests, launched as there."""

    def __init__(self, x, topk):
        import torch
        from experiments.gate2s1_kernel_spotcheck import load
        self.sk = load("mage_selection_kernels", MAGE_DIR / "selection_kernels.py")
        B, L, NKV = x.B, x.L, x.NKV
        i32 = dict(dtype=torch.int32, device="cuda")
        self.x, self.topk, self.entries = x, topk, B * NKV
        self.q = x.u.view(B, x.NH, 32, 128).permute(0, 2, 1, 3).reshape(B * 32, x.NH, 128).contiguous()
        self.k = x.K.view(B, NKV, L, 128).permute(0, 2, 1, 3).reshape(B * L, NKV, 128).contiguous()
        self.req = torch.arange(B * L, **i32).view(B, L)
        self.pool, self.lens, self.on = torch.arange(B, **i32), torch.full((B,), L, **i32), torch.ones(B, **i32)
        self.lse = torch.zeros(B * 32, x.NH, device="cuda")
        self.scores, self.n = torch.zeros(self.entries, L, device="cuda"), torch.zeros(self.entries, **i32)
        self.row_to_req, self.idx = torch.zeros(self.entries, **i32), torch.zeros(B, NKV, topk, **i32)

    def __call__(self):
        import flashinfer
        x, q, k = self.x, self.q, self.k
        self.sk._importance[(2 * 132,)](
            q, k, self.req, self.pool, self.lens, self.on, self.lse, self.scores, self.n, self.row_to_req, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
            self.req.stride(0), self.lse.stride(0), self.lse.stride(1), self.scores.stride(0), x.B, x.scale * self.sk.LOG2E, NUM_KV_HEADS=x.NKV, G=4, B=32,
            R=128, D=128, BLOCK_R=128, BLOCK_N=64, num_warps=4, num_stages=3)
        got = flashinfer.top_k_page_table_transform(self.scores, self.req, self.n, self.topk, row_to_batch=self.row_to_req, dsa_graph_safe=True)
        self.sk._commit_selection[(self.entries,)](got, self.on, self.pool, self.idx, self.idx.stride(0), self.idx.stride(1), NUM_KV_HEADS=x.NKV,
                                                   TOPK=self.topk, BLOCK=256, num_warps=4)
        return self.idx


def sparsed_selection(x, rho, block=128):
    """SparseD's official steps at a selecting call: attention map, block ranking, FlexAttention block mask (eager PyTorch)."""
    import torch
    from experiments.gate2s1_kernel_spotcheck import load
    sdu = load("sparsed_utils_select", OFFICIAL / "SparseD/models/LLaDA/SparseD_utils.py")
    q, k = x.u.view(x.B, x.NH, 32, 128), x.K.view(x.B, x.NKV, x.L, 128).repeat_interleave(4, 1)

    def op():
        w = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * x.scale, -1, dtype=torch.float32).to(q.dtype)
        mask = sdu.create_attention_block_mask(w, block_size=block, keep_ratio=rho)
        return sdu.create_block_mask_cached(sdu.customize_mask(mask, block), x.B, x.NH, 32, x.L, device="cuda", _compile=True)
    return op


def eager_us(fn, repeats=7):
    """Median wall time of an eager operation between two synchronizations."""
    import statistics
    import torch
    for _ in range(2):
        fn()
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        time.sleep(.05)
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(1e6 * (time.perf_counter() - t))
    return statistics.median(out)


def cmd_select(args):
    """Selection cost of one layer. ``ours`` = the three refresh launches of Stable-dLLM on the same keys."""
    import torch
    from experiments import gate2i_e2e as e
    from experiments import gate5_stage1a_backbone as bb
    from experiments import gate5_stage1a_parity as pa
    rows = []
    with b.session("select") as (gate, clk, pt):
        for model in args.models:
            for batch, length in args.geoms or ((1, 32768), (8, 32768)):
                c.checkpoint()
                x = pa.hot_keys(pa.Case(model, batch, length), 1)
                ops, eager = {"ours:a4b:c2:r4@95": pa.Selection(x)}, {}
                for name in METHODS:
                    arm, st, refs = pa.sota_state(x, name, [length] * batch, length - 1000)
                    ops[f"native:{name}"] = lambda name=name, arm=arm, st=st: pa.sota_select(name, arm, st)
                    eager[f"frozen:{name}"] = lambda name=name, refs=refs: [pa.sota_reads(name, m, ctx) for m, ctx in refs][-1]
                ops["official:mage"] = MageSelection(x, 1024)
                eager["official:sparse_d"] = sparsed_selection(x, .3)
                graphs = e.capture(ops)
                name = f"{model}_{batch}x{length}"
                pt.scope = f"{name}|select"
                pt.time_jobs(graphs, {k: (k, None) for k in graphs}, args.rounds, 16, gate, seed=batch)
                st = pt.stats()
                for k, v in st.items():
                    rows.append(dict(model=model, batch=batch, length=length, implementation=k.split(":", 1)[0], method=k.split(":", 1)[1], us_per_layer=round(1e3 * v["ms"], 2),
                                     timing="graph", mean_mhz=v["mean_mhz"], min_mhz=v["min_mhz"]))
                for k, fn in eager.items():
                    rows.append(dict(model=model, batch=batch, length=length, implementation=k.split(":", 1)[0], method=k.split(":", 1)[1], us_per_layer=round(eager_us(fn), 1),
                                     timing="eager", mean_mhz="", min_mhz=""))
                    b.free()
                for r in rows[-len(st) - len(eager):]:
                    print(name, r["implementation"], r["method"], r["us_per_layer"], flush=True)
                del graphs, ops, eager, x
                b.free()
                save("select", rows, clk, args)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("kernels", "select"))
    ap.add_argument("--models", nargs="+", default=["sdar", "llada"])
    ap.add_argument("--batches", type=int, nargs="+", default=list(BATCHES))
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    ap.add_argument("--skips", type=float, nargs="+", default=list(SKIPS))
    ap.add_argument("--overlap", type=float, default=.5, help="share of a head's tiles common to its KV head in ``real`` maps")
    ap.add_argument("--geoms", nargs="*", default=None)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--tag", default="r0")
    args = ap.parse_args(argv)
    args.geoms = [tuple(map(int, g.split("x"))) for g in args.geoms] if args.geoms else None
    os.umask(0o077)
    dict(kernels=cmd_kernels, select=cmd_select)[args.cmd](args)
    c.finish_timed()
    print("done", args.cmd, f"lease {c.lease_hours():.3f} h", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
