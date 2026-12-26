"""Gate 5 Stage 1A (D-106): parity of every native kernel against its frozen or PyTorch reference (synthetic states).

Each ``check_*`` function returns ``dict(ok=bool, ...numbers)``. Two kinds of bar are used:

* bit-exact: tile selection against the frozen Triton chain, the KV / FP8 store, and row results across batch sizes;
* rounding only: outputs of matrix products and attention. FP32 sums in another order round differently in BF16, so the
  native result must be as close to an FP64 / FP32 reference as the existing kernel is, with cosine >= 0.99999.

    python -m experiments.gate5_stage1a_parity --suite SUITE|DG_SUITE [--names ...] --tag r0
"""
from __future__ import annotations

import argparse
import math
import os
import sys

from experiments import gate5_stage1a_common as c

COS = 0.99999
TWICE = 4e-3                        # largest relative difference of two results that were each rounded to BF16 twice (partial and final)


def compare(a, b):
    import torch
    a, b = a.double().flatten(), b.double().flatten()
    return dict(cos=float(torch.nn.functional.cosine_similarity(a, b, dim=0)), max_abs=float((a - b).abs().max()),
                rel=float((a - b).norm() / b.norm()))


def randn(*shape, seed=0, scale=1., dtype=None):
    import torch
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, device="cuda", generator=g) * scale).to(dtype or torch.bfloat16)


# ------------------------------------------------------------------------------------------------ linear layers
def squares(x):
    """Sums of squares of every 64 channels, as the kernels leave them for the norm of the next product."""
    return x.float().view(x.shape[0], -1, 64).pow(2).sum(-1)


def rms_norm(x, w):
    """The model code's norm in BF16 (FP64 input: in FP64)."""
    import torch
    y = x if x.dtype == torch.float64 else x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
    return w.double() * y if x.dtype == torch.float64 else w * y.to(x.dtype)


# How ``g5_gemm`` can divide a product (``with_cut`` in gemm.cu): modes that the cut supports
CUTS = {**{c: (0, 1) for c in (1, 3, 5, 10, 11, 12, 13, 14)}, **{c: (0, 1, 2) for c in (2, 4, 6, 7, 8, 9)}}
HEADS = (2, 4, 6, 7, 8, 9, 11, 12, 14)                                      # blocks of 128 channels: also for q, k, v (9: LM head only)
SPLIT = {10: 32, 11: 64, 12: 32, 13: 64, 14: 128}                           # several blocks sum parts of K: most rows (of 3072 channels)


def check_gemm(m=32, k=2048, n=1024, cut=0):
    """Modes 0 (store), 1 (residual), 2 (SwiGLU): error against FP64 compared with PyTorch's BF16 operations, without and with
    the RMS norm of the input inside the product, and identical row results for any number of rows."""
    import torch
    from experiments.gate5_stage1a_kernels import call
    out, ok = {}, True
    x, w, r, nw = randn(m, k, seed=1), randn(2 * n, k, seed=2, scale=.02), randn(m, n, seed=3), randn(k, seed=4).abs()
    modes = CUTS[cut] if cut else (0, 1, 2)
    sums = []

    def run(mode, x, m, res=None, cut=cut, w=w, sum=None):
        y, sq = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16), torch.zeros(m, n // 64, device="cuda")
        call("g5_gemm", mode, x, sum, w, y, res, sq if mode == 1 else None, m, n, k, k, n, n, 132, cut)
        if mode == 1:                                                       # sums of squares for the next norm
            sums.append(compare(sq, squares(y))["rel"])
        return y

    def judge(name, got, torch_y, ref):
        nonlocal ok
        a, b = compare(got, ref), compare(torch_y, ref)
        out[name] = dict(native=a, torch=b)
        ok &= a["cos"] >= COS and a["rel"] <= 1.05 * b["rel"] + 1e-6
    z = 3 * x                                                               # input of a norm
    h64, h16 = rms_norm(z.double(), nw), rms_norm(z, nw)
    if 0 in modes:
        ref, torch_y = x.double() @ w[:n].double().T, x @ w[:n].T
        judge("store", run(0, x, m), torch_y, ref)
        judge("store_normed", run(0, z, m, w=w * nw, sum=squares(z)), h16 @ w[:n].T, h64 @ w[:n].double().T)
        judge("residual", run(1, x, m, r), r + torch_y, r.double() + ref)
        out["squares"] = max(sums)
        ok &= max(sums) < 1e-5
    if 2 in modes:
        def glu(x):
            g, v = (x @ w.to(x.dtype).T).chunk(2, -1)
            return torch.nn.functional.silu(g) * v
        judge("swiglu", run(2, x, m), glu(x), glu(x.double()))
        judge("swiglu_normed", run(2, z, m, w=w * nw, sum=squares(z)), glu(h16), glu(h64))
    if m > 32 or cut:                                                       # the same rows alone, 32 at a time
        # (in the same way: outputs that are sums of partial sums over K have other last bits than those of a single sum)
        same = all(torch.equal(run(mode, x[i:i + 32], 32, r[i:i + 32], cut if cut in SPLIT else 1 + (mode == 2)), run(mode, x, m, r)[i:i + 32])
                   for mode in modes for i in range(0, m, 32))
        out["rows_independent_of_batch"] = same
        ok &= same
    return dict(ok=bool(ok), **out)


def check_head(m=32, k=2048, vocab=157184, cut=0):
    """Mode 3 plus the head reduction: best three tokens and top probability against the full BF16 logits."""
    import torch
    from experiments.gate5_stage1a_kernels import call
    h, w = randn(m, k, seed=5), randn(vocab, k, seed=6, scale=.05)
    logits = torch.empty(m, vocab, device="cuda", dtype=torch.bfloat16)
    call("g5_gemm", 0, h, None, w, logits, None, None, m, vocab, k, k, vocab, 0, 132, 0)
    s = torch.zeros(vocab // 128, m, 8, device="cuda")
    top, conf = torch.zeros(m, 3, dtype=torch.int32, device="cuda"), torch.zeros(m, device="cuda")
    call("g5_gemm", 3, h, None, w, s, None, None, m, vocab, k, k, 0, 0, 132, cut)
    call("g5_head", s, vocab // 128, m, top, conf)
    # ties: the lowest token id first, as torch.argmax returns
    order = torch.sort(logits.float(), dim=-1, descending=True, stable=True).indices[:, :3]
    p = torch.softmax(logits.float(), -1).max(-1).values
    ref = compare(h @ w.T, h.double() @ w.double().T)
    a = compare(logits, h.double() @ w.double().T)
    err = float(((conf - p).abs() / p).max())
    ok = torch.equal(order.int(), top) and torch.equal(logits.argmax(-1).int(), top[:, 0]) and err < 2e-6 and a["rel"] <= 1.05 * ref["rel"] + 1e-6
    return dict(ok=bool(ok), top3_mismatches=int((order.int() != top).sum()), conf_max_rel_err=err, logits=a, logits_torch=ref)


def check_cuts():
    """Every way ``g5_gemm`` and ``g5_qkv`` can divide a product, at row counts that do and do not fill its blocks."""
    bad, n = [], 0
    for cut in CUTS:
        most = SPLIT.get(cut, 512)
        cases = [(check_gemm, dict(m=m, k=512, n=1024)) for m in (32, 64, 96, 256, 288, 512) if m <= most]
        if cut in HEADS and cut not in SPLIT:
            cases += [(check_head, dict(m=m, k=512, vocab=128 * 37)) for m in (32, 96, 256)]
            cases += [(check_epilogue, dict(model=model, nb=nb)) for model in ("sdar", "llada") for nb in (1, 3, 8, 11, 16) if cut != 9]
        elif cut in HEADS:
            cases += [(check_epilogue, dict(model=model, nb=nb)) for model, nb in (("llada", most // 32), ("sdar", most // 64)) if nb]
        for fn, kw in cases:
            n += 1
            if not fn(**kw, cut=cut)["ok"]:
                bad.append(f"{fn.__name__} {kw} cut={cut}")
    return dict(ok=not bad, cases=n, failed=bad)


# ------------------------------------------------------------------------------------------------ embedding, rotary, store
def check_embed(model="sdar", rows=96):
    """Embedding rows bit for bit, and their sums of squares."""
    import torch
    from experiments.gate5_stage1a_kernels import call
    H = c.SHAPE[model]["H"]
    table, ids = randn(5000, H, seed=1), torch.randint(0, 5000, (rows,), device="cuda")
    x, sq = torch.zeros(rows, H, dtype=torch.bfloat16, device="cuda"), torch.zeros(rows, H // 64, device="cuda")
    call("g5_embed", ids, table, x, sq, rows, H)
    err = compare(sq, squares(x))["rel"]
    return dict(ok=torch.equal(x, table[ids]) and err < 1e-6, squares=err)


def check_epilogue(model="sdar", nb=2, cut=0):
    """The q / k / v epilogue against the model code's BF16 operations; K, V and FP8 rows in the cache."""
    import torch
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate5_stage1a_kernels import call
    s = c.SHAPE[model]
    NH, NKV, P = s["NH"], s["NKV"], s["PAIRS"]
    R, cap, slots, D = nb * 32, 64 * nb + 128, nb, 128
    ok = True
    qkv, wq, wk = randn(R, (NH + 2 * NKV) * D, seed=13, scale=2), randn(D, seed=14).abs(), randn(D, seed=15).abs()
    cs = bb.rotary_table(cap, P, s["THETA"]).cuda()
    starts = [64 * i + 96 for i in range(nb)]
    rb = torch.tensor([bb.row_block(i, p, flags=bb.STORE8) for i, p in enumerate(starts)], dtype=torch.int32, device="cuda")
    q = torch.zeros(nb * NKV, 128, D, dtype=torch.bfloat16, device="cuda")
    K, V = torch.zeros(slots * NKV, cap, D, dtype=torch.bfloat16, device="cuda"), torch.zeros(slots * NKV, cap, D, dtype=torch.bfloat16, device="cuda")
    k8, chan = torch.zeros(slots * NKV, cap, D, dtype=torch.float8_e4m3fn, device="cuda"), randn(slots * NKV, D, seed=16, dtype=torch.float32).abs() / 50 + .001
    one = torch.eye(qkv.shape[1], dtype=torch.bfloat16, device="cuda")          # the product itself is then exact
    call("g5_qkv", qkv, None, one, wq, wk, cs, q, K, V, k8, chan, rb, nb, qkv.shape[1], cap, cap, NH, NKV, P, 0, 132, cut)
    t = qkv.view(nb, 32, NH + 2 * NKV, D)
    miss = 0
    for b, p in enumerate(starts):
        co, si = cs[p:p + 32, 0][:, None], cs[p:p + 32, 1][:, None]

        def rope(z):
            r, rest = z[..., :2 * P], z[..., 2 * P:]
            c2, s2 = torch.cat((co, co), -1), torch.cat((si, si), -1)
            rot = torch.cat((-r[..., P:], r[..., :P]), -1)
            return torch.cat((r * c2 + rot * s2, rest), -1)
        qr = rope(rms_norm(t[b, :, :NH], wq)).view(32, NKV, 4, D).permute(1, 2, 0, 3).reshape(NKV, 128, D)
        kr = rope(rms_norm(t[b, :, NH:NH + NKV], wk)).transpose(0, 1)
        vr = t[b, :, NH + NKV:].transpose(0, 1)
        kk, sl = K[b * NKV:(b + 1) * NKV, p:p + 32], slice(b * NKV, (b + 1) * NKV)
        ok &= compare(q[b * NKV:(b + 1) * NKV], qr)["cos"] >= COS and compare(kk, kr)["cos"] >= COS
        miss += int((q[sl] != qr).sum() + (kk != kr).sum() + (V[sl, p:p + 32] != vr).sum())
        f8 = (kk.float() / chan[sl][:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        ok &= torch.equal(f8.float(), k8[sl, p:p + 32].float()) and torch.equal(V[sl, p:p + 32], vr)
    untouched = sum(int(K[i * NKV:(i + 1) * NKV].count_nonzero(dim=(0, 2)).bool().sum()) for i in range(slots)) == 32 * nb
    return dict(ok=bool(ok and untouched and miss <= 1e-4 * q.numel()), epilogue_mismatched_values=miss, only_own_rows_written=untouched)


# ------------------------------------------------------------------------------------------------ attention
class Case:
    """Random keys, values and queries of one geometry in both layouts. ``steep``: the keys of tile ``t`` are scaled by
    ``2 ** (t % 8)``, so that the largest scores of a row grow by hundreds from tile to tile and fall again."""

    def __init__(self, model="sdar", batch=1, length=4096, qscale=3., cap=None, steep=False):
        import torch
        s = c.SHAPE[model]
        self.model, self.B, self.L, self.NH, self.NKV, self.D = model, batch, length, s["NH"], s["NKV"], 128
        self.U, self.KV, self.cap, self.scale = batch * self.NH, batch * self.NKV, cap or length, 128 ** -.5
        self.K, self.V = randn(self.KV, self.cap, 128, seed=21), randn(self.KV, self.cap, 128, seed=22)
        if steep:
            self.K *= 2. ** (torch.arange(self.cap, device="cuda") // 64 % 8)[:, None]
        self.q = randn(self.KV, 4, 32, 128, seed=23, scale=qscale)          # native layout [query group, head, row, D]
        self.u = self.q.view(self.U, 32, 128).contiguous()                  # frozen layout [unit, row, D] (same memory order)
        self.out = torch.zeros(batch, 32, self.NH, 128, dtype=torch.bfloat16, device="cuda")

    def reference(self, keep=None, lengths=None, token_mask=None):
        """FP32 attention ``[U, 32, D]``; ``keep [U, T]`` tiles or ``token_mask [U, L]``; token 0 always counts."""
        import torch
        o = torch.empty(self.U, 32, 128, device="cuda")
        for i in range(self.U):
            n = lengths[i // self.NH] if lengths else self.L
            k, v = self.K[i // 4, :n].float(), self.V[i // 4, :n].float()
            s = self.u[i].float() @ k.T * self.scale
            if keep is not None:
                m = keep[i].bool().repeat_interleave(64)[:n].clone()
                m[0] = True
                s[:, ~m] = -math.inf
            if token_mask is not None:
                s[:, ~token_mask[i, :n]] = -math.inf
            o[i] = torch.softmax(s, -1) @ v
        return o

    def units(self, y=None):
        return (self.out if y is None else y).permute(0, 2, 1, 3).reshape(self.U, 32, 128)


def attend(case, segs, span, *, mode=0, lists=None, bits=None, total=None):
    import torch
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate5_stage1a_kernels import call
    part = torch.zeros(bb.SMS + case.KV, bb.PART_ROWS, 128, device="cuda")
    work = torch.zeros(1 + case.KV, dtype=torch.int32, device="cuda")
    first = None
    for early in (1, 0):                                                    # the order of the loads must not change a bit
        case.out.fill_(float("nan"))
        call("g5_attn", mode, case.q, case.KV, case.K, case.V, case.KV, case.cap, segs, span, work, segs.shape[1], bb.SMS, lists, bits,
             lists.shape[1] if lists is not None else 0, case.out, part, len(part), total, case.NKV, bb.SCALE2, early)
        assert not work.any(), "a partial result was missing, or the counters were not cleared"
        first = case.out.clone() if first is None else first
    assert torch.equal(first.view(torch.int16), case.out.view(torch.int16)), "early loads changed the result"     # (rows without work stay NaN)
    return case.out


def check_dense(model="sdar", batch=1, length=4096, steep=False):
    """All-tiles attention with different visible lengths per request, against FP32 and against FA4."""
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate5_stage1a_backbone as bb
    x = Case(model, batch, length, steep=steep)
    lengths = [length - 32 * (i % 3) for i in range(batch)]
    segs, span = (torch.from_numpy(t).cuda() for t in bb.dense_segments([[(i, i, n) for i, n in enumerate(lengths)]], x.NKV, x.KV))
    attend(x, segs, span)
    ref = x.reference(lengths=lengths)
    a = compare(x.units(), ref)
    fa4 = k8.SplitDenseFused(x.U, x.KV, length, 4, x.scale, "cuda")(x.u, x.K, x.V)
    b = compare(fa4.transpose(0, 1)[:x.NH], ref[:x.NH])                     # request 0 sees the full length
    return dict(ok=a["cos"] >= COS and a["rel"] <= 1.1 * b["rel"] + 1e-5, native=a, fa4=b)


def check_fused(model="sdar", batch=2, length=4096):
    """A fused pass: the live rows see ``length`` tokens of a request, the clean rows 32 fewer. Both sets must equal the results
    of a pass of their own."""
    import torch
    from experiments import gate5_stage1a_backbone as bb
    x = Case(model, 2 * batch, length)                                           # rows [0, batch) live, [batch, 2 batch) clean
    lanes = [[(i, i, length) for i in range(batch)], [(batch + i, i, length - 32) for i in range(batch)]]

    def run(rows):
        segs, span = (torch.from_numpy(t).cuda() for t in bb.dense_segments(rows, x.NKV, x.KV))
        return attend(x, segs, span).clone()
    both, alone = run(lanes), [run([rows]) for rows in lanes]
    err = compare(both, torch.cat([alone[0][:batch], alone[1][batch:]]))
    return dict(ok=err["cos"] >= COS and err["rel"] <= TWICE, against_own_passes=err)


def pack_lists(case, keep, lengths=None, fold=True):
    """Work table for given tile maps ``keep [U, T]``: the host version of ``table.cuh``."""
    import numpy as np
    import torch
    from experiments import gate5_stage1a_backbone as bb
    keep = keep.bool().cpu().numpy()
    N, T = case.NKV, keep.shape[1]
    lists, segs, span = np.zeros((case.KV, T), np.uint32), np.zeros((bb.SMS, bb.STRIDE, bb.SEG_WORDS), np.int32), np.zeros((case.KV, bb.SPAN_WORDS), np.int32)
    segs[:, 0, 0] = -1
    for r, (c0, blocks) in enumerate(bb.share_blocks(case.B)):
        n = lengths[r] if lengths else case.L
        counts = []
        for g in range(r * N, (r + 1) * N):
            m = sum(keep[g * 4 + i, :bb.tiles_of(n)].astype(np.uint32) << i for i in range(4))
            idx = np.nonzero(m)[0]
            lists[g, :len(idx)] = (idx.astype(np.uint32) << 4) | m[idx]
            counts.append(len(idx))
        slot, used = c0 + r * N, [0] * blocks
        for g, pieces in enumerate(bb.deal(counts, blocks), r * N):
            split = len(pieces) if len(pieces) > 1 else 0
            span[g] = (slot, split, split)
            for i, (j, a, b) in enumerate(pieces):
                first = 15 if lists[g, 0] >> 4 else int(15 & ~lists[g, 0])
                segs[c0 + j, used[j]] = (g, g, a, b, bb.place(slot, i, split), n, g, first if fold and i == 0 else 0)
                used[j] += 1
                segs[c0 + j, used[j], 0] = -1
            slot += split
    return tuple(torch.from_numpy(t.astype(np.int32)).cuda() for t in (segs, span, lists))


def random_maps(case, skip, seed=0, shared=False):
    """Exactly ``round((1 - skip) T)`` tiles per head at random places (last tile always kept)."""
    import torch
    T = -(-case.L // 64)
    n = max(1, round((1 - skip) * T))
    g = torch.Generator().manual_seed(seed)
    keep = torch.zeros(case.U, T, dtype=torch.bool)
    for i in range(case.U):
        keep[i, torch.randperm(T - 1, generator=g)[:n - 1]] = True
    if shared:
        keep = keep.view(-1, 4, T)[:, :1].expand(-1, 4, -1).reshape(case.U, T).clone()
    keep[:, -1] = True
    return keep


def check_sparse(model="sdar", batch=1, length=4096, skip=.9, steep=False):
    """Folded sparse attention: against FP32 and against the frozen FA4 consumer (``FoldedSparse``)."""
    from experiments import gate1_8_kernels as k8
    x = Case(model, batch, length, steep=steep)
    keep = random_maps(x, skip)
    keep[::3, 0] = True                                                     # some heads keep tile 0, the others fold token 0
    segs, span, lists = pack_lists(x, keep)
    attend(x, segs, span, mode=1, lists=lists)
    ref = x.reference(keep=keep.cuda())
    a = compare(x.units(), ref)
    f = k8.FoldedSparse(x.U, keep.shape[1], 2, x.scale, "cuda", bos=True)
    f.pack(keep.cuda().contiguous())
    b = compare(f(x.u, x.K, x.V).transpose(0, 1), ref)
    return dict(ok=a["cos"] >= COS and a["rel"] <= 1.1 * b["rel"] + 1e-5, native=a, frozen=b)


def check_token_mask(model="sdar", batch=1, length=4096, seed=5, first=0):
    """Token-masked attention (evaluation of other methods' read sets) against FP32 over exactly the read tokens. The masks
    differ between the two halves of a block; the table kernel builds the tile lists from them."""
    import torch
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate5_stage1a_kernels import call
    x = Case(model, batch, length)
    T = -(-length // 64)
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(x.U, 2, length, generator=g) < torch.tensor([.1, .002])[:, None]       # [unit, half, key]
    mask[:, :, -32:] = True
    pad = torch.zeros(x.U, 2, T * 64, dtype=torch.bool)
    pad[..., :length] = mask
    words = (pad.view(x.KV, 8, T, 64).long() << torch.arange(64)).sum(-1)                     # [KV, (head, half), T]
    bits = words.transpose(1, 2).contiguous().cuda()
    rb = torch.tensor([bb.row_block(i, length - 32, flags=bb.MASK, c0=a, nc=n) for i, (a, n) in enumerate(bb.share_blocks(batch))],
                      dtype=torch.int32, device="cuda")
    segs, lists = torch.zeros(bb.SMS, bb.STRIDE, bb.SEG_WORDS, dtype=torch.int32, device="cuda"), torch.zeros(x.KV, T, dtype=torch.int32, device="cuda")
    span = torch.zeros(x.KV, bb.SPAN_WORDS, dtype=torch.int32, device="cuda")
    call("g5_table", rb, [bits], [lists], None, [segs], [span], 1, batch, x.NKV, T, bb.STRIDE, 1)
    ws, wp, wl = pack_lists(x, pad.view(x.U, 2, T, 64).any(-1).any(1), fold=False)
    tables = torch.equal(wp, span) and torch.equal(wl, lists) and torch.equal(live_entries(ws), live_entries(segs))
    if first:
        segs[..., 7] = first                                                                  # visible keys start here
        mask[..., :first] = False
    total = torch.zeros(x.KV, 128, device="cuda")
    attend(x, segs, span, mode=2, lists=lists, bits=bits, total=total)
    got = x.units()
    a = [compare(got[:, 16 * h:16 * h + 16], x.reference(token_mask=mask[:, h].cuda())[:, 16 * h:16 * h + 16]) for h in (0, 1)]
    return dict(ok=tables and all(y["cos"] >= COS for y in a), tables_equal=bool(tables), first_half=a[0], second_half=a[1])


def live_entries(segs):
    """The used entries of a work table (everything after a block's end mark is stale)."""
    import torch
    end = torch.cumsum((segs[..., 0] < 0).int(), 1) > 0
    return segs.masked_fill(end[..., None], -1)


# ------------------------------------------------------------------------------------------------ selection
class Selection:
    """Buffers and launches of the native tile selection for one layer of ``x`` (every request at length ``x.L``)."""

    def __init__(self, x, skip=.95, k_min=0, bos=True):
        import torch
        from experiments import gate1_10_kernels as k10
        from experiments import gate5_stage1a_backbone as bb
        start = x.L - 32
        self.x, self.T, self.m0 = x, bb.tiles_of(x.L), bb.optional_tiles(start)
        self.budget = bb.tile_budget(x.L, self.m0, skip, k_min)
        self.cap = bb.head_cap(self.budget, self.m0)
        self.f8 = k10.FP8Keys(x.KV, x.L, 128, "cuda").extend(x.K, 64 * self.m0)
        f32, i32 = dict(device="cuda", dtype=torch.float32), dict(device="cuda", dtype=torch.int32)
        self.rb = torch.tensor([bb.row_block(i, start, flags=bb.SELECT | (bb.BOS if bos else 0), budget=self.budget, heads=x.NH, c0=a, nc=n)
                                for i, (a, n) in enumerate(bb.share_blocks(x.B))], **i32)
        self.stride, self.ready = bb.rank_slots(self.cap), torch.zeros(bb.select_words(x.B, x.NKV), **i32)
        self.lm = torch.full((x.U, self.T, 32), 7., **f32)
        self.score, self.tile = torch.zeros(x.U, self.stride, **f32), torch.zeros(x.U, self.stride, **i32)
        self.lists, self.count = torch.zeros(x.KV, self.T, **i32), torch.zeros(x.KV, 2, **i32)
        self.segs, self.span = torch.zeros(bb.SMS, bb.STRIDE, bb.SEG_WORDS, **i32), torch.zeros(x.KV, bb.SPAN_WORDS, **i32)

    def __call__(self):
        from experiments import gate5_stage1a_backbone as bb
        from experiments.gate5_stage1a_kernels import call
        x = self.x
        call("g5_select", False, x.q, x.K, x.KV, x.cap, self.f8.buf, self.f8.buf.shape[1], self.f8.chan, self.rb, self.rb.shape[0], self.lm, self.ready,
             self.score, self.tile, self.lists, self.count, self.segs, self.span, bb.SMS, x.NKV, self.T, self.stride, bb.STRIDE, bb.SCALE, bb.SCALE2)

    def keep(self):
        """The packed lists as a map ``[heads, tiles]``."""
        import torch
        out, n = torch.zeros(self.x.U, self.T, dtype=torch.bool, device="cuda"), self.count[:, 0].tolist()
        for g in range(self.x.KV):
            e = self.lists[g, :n[g]]
            for i in range(4):
                out[g * 4 + i, (e[(e >> i) & 1 == 1] >> 4).long()] = True
        return out


def last_bin(score, pick, batch):
    """Most priorities of a request in the histogram bin in which its budget ends: above 512 the launch searches all of them."""
    import torch
    bins = ((score.contiguous().view(torch.int32) >> 17) - (0x40000000 >> 17) + 2048).clamp(0, 2047).view(batch, -1).long()
    counts = torch.zeros((batch, 2048), dtype=torch.long, device=score.device).scatter_add_(1, bins, torch.ones_like(bins))
    above = counts.flip(1).cumsum(1).flip(1)
    return max(int(c[int((n >= min(pick, int(n[0]))).nonzero().max())]) for n, c in zip(above, counts))


def check_selection(model="sdar", batch=1, length=4096, skip=.95, qscale=3., seed=0, k_min=0, bos=True, last=1.):
    """The native launch against the frozen chain ``fast_lse -> select_principled_fast -> FoldLists``: identical log
    masses, scores and kept tiles, and identical work tables. ``last``: factor on the always-kept keys (large: no other tile gets
    any attention, so all priorities are 0 and the order of the ties decides)."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate3_kernels as k3
    from experiments import gate5_stage1a_backbone as bb
    x = Case(model, batch, length, qscale=qscale)
    if seed:
        hot_keys(x, seed)
    x.K[:, 64 * bb.optional_tiles(length - 32):] *= last
    s = Selection(x, skip, k_min, bos)
    T, m0, cap = s.T, s.m0, s.cap
    lm = k3.fast_lse(x.u, x.K, s.f8.buf, s.f8.chan, x.scale, m0, length)
    work = k10.FloorWorkspace(x.U, T, 32, cap, T, "cuda")
    must = range(m0, T)
    keep = k3.select_principled_fast(lm, must, cap, x.NH * s.budget, workspace=work, q=x.u, k=x.K, tiles=T, mandatory_tiles=must,
                                     batch=batch, bos=bos, scale=x.scale, units_per_kv=4, form="r1_geo_row", floor=0).clone()
    s()
    mine, n = s.keep(), s.count[:, 0].tolist()
    ws, wp, wl = pack_lists(x, keep, fold=bos)
    tables = torch.equal(wp, s.span) and all(torch.equal(wl[g, :n[g]], s.lists[g, :n[g]]) for g in range(x.KV))
    tables = tables and torch.equal(live_entries(ws), live_entries(s.segs))
    rep = dict(log_mass_mismatches=int((lm != s.lm).sum()), log_mass_max_diff=float((lm - s.lm).abs().nan_to_num().max()),
               score_mismatches=int((work.rmat[:, :cap] != s.score[:, :cap]).sum()), rank_mismatches=int((work.ids[:, :cap] != s.tile[:, :cap]).sum()),
               keep_mismatches=int((keep.bool() != mine).sum()), kept=int(mine.sum()), budget=s.budget, tables_equal=bool(tables), counters_left=int(s.ready.abs().sum()),
               most_in_last_bin=last_bin(s.score[:, :cap], x.NH * s.budget, batch))
    exact = not any(rep[f"{k}_mismatches"] for k in ("log_mass", "score", "rank", "keep"))
    return dict(ok=exact and rep["tables_equal"] and rep["counters_left"] == 0, **rep)


def check_selection_mixed(model="sdar", lengths=(4096, 1024, 2080, 4096, 608), chosen=(0, 2, 3, 4), skip=.9, seed=4):
    """A pass in which only some requests select, at different lengths: the scan is dealt to all blocks, and every request must
    get exactly the log masses, priorities and lists of a pass of its own."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate5_stage1a_kernels import call
    n, top = len(lengths), max(lengths)
    x = hot_keys(Case(model, n, top), seed)
    T, N = bb.tiles_of(top), x.NKV
    f8 = k10.FP8Keys(x.KV, top, 128, "cuda").extend(x.K, 64 * bb.optional_tiles(top - 32))
    f32, i32 = dict(device="cuda", dtype=torch.float32), dict(device="cuda", dtype=torch.int32)
    budget = [bb.tile_budget(L, bb.optional_tiles(L - 32), skip) for L in lengths]
    stride = bb.rank_slots(max(bb.head_cap(b, bb.optional_tiles(L - 32)) for b, L in zip(budget, lengths)))
    parts = bb.share_blocks(n)

    def select(rows, q):
        rb = torch.tensor([bb.row_block(i, lengths[i] - 32, flags=bb.SELECT | bb.BOS if i in chosen else bb.DENSE, budget=budget[i], heads=x.NH, c0=parts[i][0], nc=parts[i][1])
                           for i in rows], **i32)
        m = len(rows)
        out = dict(lm=torch.zeros(m * x.NH, T, 32, **f32), ready=torch.zeros(bb.select_words(m, N), **i32), score=torch.zeros(m * x.NH, stride, **f32),
                   tile=torch.zeros(m * x.NH, stride, **i32), lists=torch.zeros(m * N, T, **i32), count=torch.zeros(m * N, 2, **i32))
        segs, span = torch.zeros(bb.SMS, bb.STRIDE, bb.SEG_WORDS, **i32), torch.zeros(m * N, bb.SPAN_WORDS, **i32)
        call("g5_select", False, q, x.K, x.KV, x.cap, f8.buf, f8.buf.shape[1], f8.chan, rb, m, *out.values(), segs, span, bb.SMS, N, T, stride, bb.STRIDE, bb.SCALE, bb.SCALE2)
        return out
    whole, bad = select(range(n), x.q), {}
    for i in range(n):
        alone = select([i], x.q[i * N:(i + 1) * N]) if i in chosen else None          # a request that does not select leaves its buffers alone
        for k, a in whole.items():
            size = {"lists": N, "count": N}.get(k, x.NH)
            if k != "ready":
                a = a[i * size:(i + 1) * size]
                bad[k] = bad.get(k, 0) + int((a != (alone[k] if alone else torch.zeros_like(a))).sum())
    left = int(whole["ready"].abs().sum())
    return dict(ok=not any(bad.values()) and left == 0, mismatches=bad, counters_left=left, budgets=budget)


def check_mixed(model="sdar", batch=4, length=8192, skip=.9, seed=8):
    """A pass whose requests are at different stages, with the work table built on the device: dense rows with and without a clean
    block before them and rows with tile lists. How the blocks are shared must not change any row by more than rounding."""
    import torch
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate5_stage1a_engine import share
    from experiments.gate5_stage1a_kernels import call
    x = Case(model, 2 * batch, length)                                              # rows [0, batch) live, then clean
    s = Selection(hot_keys(x, seed), skip)
    s()
    clean = [i for i in range(batch) if i % 4 != 1]                                 # requests that commit a block in this pass
    nb, out, once = batch + len(clean), {}, True
    for shared in (True, False):
        twins = {i: batch + clean.index(i) for i in clean if i % 4 != 3} if shared else {}
        t = bb.tiles_of(length)
        parts = share([t / 8 if i % 4 == 1 else t for i in range(batch)] + [t] * len(clean), twins)
        once &= all(parts[a][1] == parts[b][1] for a, b in twins.items())
        rows = []
        for i in range(batch):
            f = bb.LIST | bb.BOS if i % 4 == 1 else bb.DENSE
            rows.append(bb.row_block(i, length - 32, flags=f, budget=s.budget, heads=x.NH, c0=parts[i][0], nc=parts[i][1]))
        for j, i in enumerate(clean):
            rows.append(bb.row_block(i, length - 64, flags=bb.COMMIT, c0=parts[batch + j][0], nc=parts[batch + j][1]))
        rb = torch.tensor(rows, dtype=torch.int32, device="cuda")
        tables = [[torch.zeros_like(y) for _ in range(2)] for y in (s.segs, s.span)]     # of two layers, the second is the last one
        call("g5_table", rb, None, [s.lists] * 2, [s.count] * 2, *tables, 2, nb, x.NKV, s.T, bb.STRIDE, 1)
        for last, (segs, span) in enumerate(zip(*tables)):
            seen = torch.zeros(x.KV, s.T, dtype=torch.int32)
            for block in live_entries(segs).tolist():
                for w in block:
                    if w[0] >= 0:
                        seen[w[0], w[2]:w[3]] += 1
            for b, row in enumerate(rows):
                for h in range(x.NKV):
                    g = b * x.NKV + h
                    n = 0 if last and b >= batch else int(s.count[g, 0]) if row[3] & bb.LIST else t
                    once &= bool((seen[g, :n] == 1).all()) and not seen[g, n:].any()
            x.out.zero_()
            y = attend(x, segs, span, mode=1, lists=s.lists)
            out[shared, last] = y[:batch if last else nb].clone()
    err = [compare(out[True, last], out[False, last]) for last in (0, 1)]
    return dict(ok=once and all(e["cos"] >= COS and e["rel"] <= TWICE for e in err), every_tile_once=once, all_layers=err[0], last_layer=err[1])


def check_deal(model="sdar", batch=4, length=16384, skip=.9, seed=6):
    """Tile lists of a selection dealt again to other shares of attention blocks (``RB_LIST``): every entry exactly once, the
    same output up to rounding, and the row totals of the merge step."""
    import torch
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate5_stage1a_kernels import call
    x = Case(model, batch, length)
    s = Selection(hot_keys(x, seed), skip)
    s()
    first = attend(x, s.segs, s.span, mode=1, lists=s.lists).clone()
    shares = [3 + i for i in range(batch - 1)]
    rows, c0 = [], 0
    for i, nc in enumerate(shares + [bb.SMS - sum(shares)]):
        rows.append(bb.row_block(i, length - 32, flags=bb.LIST | bb.BOS | bb.PART, budget=s.budget, heads=x.NH, c0=c0, nc=nc))
        c0 += nc
    rb = torch.tensor(rows, dtype=torch.int32, device="cuda")
    segs, span, total = torch.zeros_like(s.segs), torch.zeros_like(s.span), torch.zeros(x.KV, 128, device="cuda")
    call("g5_table", rb, None, [s.lists], [s.count], [segs], [span], 1, batch, x.NKV, s.T, bb.STRIDE, 1)
    seen = torch.zeros(x.KV, s.T, dtype=torch.int32)
    fold = torch.zeros(x.KV, dtype=torch.int32)
    for block in live_entries(segs).tolist():
        for qg, kv, a, b, part, n, _, f in block:
            if qg >= 0:
                seen[qg, a:b] += 1
                fold[qg] |= f
                slot, pieces, _ = span[qg].tolist()
                assert (kv, n) == (qg, length) and part == bb.place(slot, (part & 4095) - slot, pieces) and slot <= part & 4095 < slot + pieces
    once = all((seen[g, :n] == 1).all() and not seen[g, n:].any() for g, n in enumerate(s.count[:, 0].tolist()))
    again = attend(x, segs, span, mode=1, lists=s.lists, total=total).clone()
    keep = s.keep()
    a, b, ref = compare(first, again), compare(x.units(again), x.reference(keep=keep)), torch.zeros(x.U, 32, device="cuda")
    for i in range(x.U):                                                    # log2 of the softmax sum over the read keys
        m = keep[i].repeat_interleave(64)[:length].clone()
        m[0] = True
        ref[i] = torch.logsumexp(x.u[i].float() @ x.K[i // 4, m].float().T * x.scale, -1) / math.log(2.)
    d = float((total.view(x.U, 32) - ref).abs().max())
    folds = torch.equal(fold.bool(), ~keep[:, 0].view(-1, 4).all(1).cpu())
    return dict(ok=once and folds and a["cos"] >= COS and b["cos"] >= COS and d < 1e-3, every_entry_once=once, folds=folds, redealt=a, against_fp32=b, total_max_diff=d)



# ------------------------------------------------------------------------------------------------ mixture of experts
def check_moe(nb=2, seed=0):
    """Norm, router decisions identical to the reference, expert sums as close to FP32 as vLLM's Triton kernels, next norm."""
    import torch
    import torch.nn.functional as F
    from experiments import gate5_stage1a_backbone as bb
    from experiments.gate5_stage1a_kernels import call
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    H, E, R = 2048, 256, nb * 32
    bf, i32 = torch.bfloat16, torch.int32
    w1, w2 = randn(E, 1024, H, seed=31, scale=.02), randn(E, H, 512, seed=32, scale=.05)
    sw13, sw2 = randn(1024, H, seed=33, scale=.02), randn(H, 512, seed=34, scale=.05)
    gate, bias = randn(E, H, seed=35, scale=.03, dtype=torch.float32), randn(E, seed=36, scale=.02, dtype=torch.float32)
    x = (randn(R, H, seed=38 + seed).view(nb, 32, H) * .7 + randn(nb, 1, H, seed=37 + seed) * .7).view(R, H).to(bf)
    here, nxt = randn(H, seed=39).abs(), randn(H, seed=40).abs()

    def rms(x, w):
        return w * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(bf)
    new = lambda *s, dtype=torch.float32: torch.zeros(s, dtype=dtype, device="cuda")
    cap, n = bb.item_rows(nb), bb.most_items(nb)
    h, y, score, best, t2, tw = new(R, H, dtype=bf), x.clone(), new(R, E), new(R // 4, E), new(R, 8, dtype=i32), new(R, 8)
    use, state, done = new(E, 16 * ((nb + 1) // 2), dtype=torch.uint8), new(5, dtype=i32), new(n, dtype=i32)
    act, out = new(n * cap, 512, dtype=bf), new(R, 9, H, dtype=bf)
    call("g5_route", x, here, x.float().view(R, -1, 64).pow(2).sum(-1), h, bb.split_gate(gate), bias, score, best, nb)
    normed = h.clone()
    call("g5_experts", h, y, nxt, w1, sw13, w2, sw2, score, best, bias, None, use, state, done, act, out, t2, tw, nb, cap, n, 132)
    # Reference decisions on the same normalized rows
    exact = F.linear(normed.float(), gate)
    scores = torch.sigmoid(exact)
    sr = scores + bias
    bidx = sr.view(nb, 32, E).amax(1).topk(48, -1).indices
    allowed = torch.zeros((nb, E), dtype=torch.bool, device="cuda").scatter_(1, bidx, True)
    allowed = allowed[:, None].expand(nb, 32, E).reshape(R, E)
    tid = sr.masked_fill(~allowed, -math.inf).topk(8, -1).indices
    w = scores.gather(1, tid)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * 2.5
    # FP32 reference of the whole sublayer, and vLLM's kernels
    ref = torch.zeros(R, H, device="cuda")
    for i in range(R):
        for k in range(8):
            e = int(tid[i, k])
            g, u = (w1[e].float() @ normed[i].float()).chunk(2)
            ref[i] += w[i, k] * (w2[e].float() @ (F.silu(g) * u))
    g, u = (normed.float() @ sw13.float().T).chunk(2, -1)
    ref = x.float() + ref + (F.silu(g) * u) @ sw2.float().T
    g, u = (normed @ sw13.T).chunk(2, -1)
    tri = x + (fused_experts(normed, w1, w2, w.float(), tid.to(i32)) + (F.silu(g) * u) @ sw2.T)
    a, b = compare(y, ref), compare(tri, ref)
    rep = dict(norm=compare(normed, rms(x, here)), router_score_max_err=float((score - scores).abs().max()),
               expert_id_mismatches=int((tid.int() != t2).sum()), weight_max_err=float((w - tw).abs().max()),
               active_experts=len(set(tid.flatten().tolist())), native=a, vllm=b, next_norm=compare(h, rms(y, nxt)),
               counters=[int(done.abs().sum()), int(state.abs().sum())])
    return dict(ok=rep["expert_id_mismatches"] == 0 and a["cos"] >= COS and a["rel"] <= 1.1 * b["rel"] + 1e-5 and rep["norm"]["cos"] >= COS
                and rep["next_norm"]["cos"] >= COS and not any(rep["counters"]), **rep)


def check_dg_ffn(rows=256, seed=0, scalar=.7, ties=False):
    """Feed-forward half of a DiffusionGemma layer in two launches: the experts of the model code, and sums as close to FP32 as with vLLM's kernels.
    ``ties``: 32 experts get the scores of 32 others, and the lower one comes first. In some rows (``ties_for_last``) two equal ones compete for the eighth
    place and all better ones are different."""
    import torch
    import torch.nn.functional as F
    from experiments.gate5_stage1a_kernels import call
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    H, E, N, W = 2816, 128, 704, 2112
    bf, i32 = torch.bfloat16, torch.int32
    up, down = randn(E, 2 * N, H, seed=31, scale=.02), randn(E, H, N, seed=32, scale=.05)
    wup, wdown = randn(2 * W, H, seed=33, scale=.02), randn(H, W, seed=34, scale=.05)
    like = torch.arange(E, device="cuda")
    if ties:
        like[96:112], like[120:] = like[64:80].clone(), like[:8].clone()                    # looked after by two threads of a warp, of different warps,
        like[33:49:2] = like[32:48:2].clone()                                               # by the same thread
    gate, scale, per = randn(E, H, seed=35, scale=.6)[like], randn(H, seed=36, scale=.2).abs() + 1, randn(E, seed=37, scale=.1, dtype=torch.float32) + 1
    kind = randn(8, H, seed=38 + seed).repeat_interleave(rows // 8, 0)                       # rows of a kind share some of their experts
    o, x0 = (randn(rows, H, seed=39 + seed) + kind).to(bf), (randn(rows, H, seed=40 + seed) + kind).to(bf)
    n = [randn(H, seed=41 + i, scale=.3).abs() + .5 for i in range(7)]                       # after attention, y1, y2, MLP, experts, their sum, next layer
    n = [y.to(bf) for y in n]
    scalar = float(torch.tensor(scalar, dtype=bf))
    root = float(torch.tensor(H ** -.5, dtype=bf))

    def rms(x, w=1.):                                                                        # vLLM's norm: one rounding
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (w.float() if torch.is_tensor(w) else w)).to(bf)
    gelu = lambda x: F.gelu(x, approximate="tanh")
    new = lambda *s, dtype=bf: torch.zeros(s, dtype=dtype, device="cuda")
    cap, items = 64, E + 9 * rows // 64
    x, y1, y2, h, tid, tw = x0.clone(), new(rows, H), new(rows, H), new(rows, H), new(rows, 8, dtype=i32), new(rows, 8, dtype=torch.float32)
    use, state, done = new(E, 16 * ((rows // 32 + 1) // 2), dtype=torch.uint8), new(5, dtype=i32), new(items, dtype=i32)
    call("g5_dg_route", o, x, y1, y2, n[0], n[1], n[2], scale, gate, per, tid, tw, use, root, rows)
    # the model code, operation by operation
    h1 = rms(o, n[0]) + x0
    ref1, ref2 = rms(h1, n[1]), rms(h1, n[2])
    logits = ((rms(h1) * root * scale).float() @ gate.float().T)[:, like]
    ids = torch.sort(logits, dim=-1, descending=True, stable=True).indices[:, :8]
    w = torch.exp2((logits.gather(1, ids) - logits.amax(-1, keepdim=True)) * 1.4426950408889634)
    w = w / w.sum(-1, keepdim=True) * per[ids]
    best = logits.sort(-1, descending=True).values[:, :9]
    same = best[:, 1:] == best[:, :-1]
    wrong = 0
    for _ in range(200 if ties else 0):                                                      # threads that raced for a place gave another expert now and then
        again = torch.zeros_like(tid)
        call("g5_dg_route", o, x0.clone(), new(rows, H), new(rows, H), n[0], n[1], n[2], scale, gate, per, again, new(rows, 8, dtype=torch.float32), torch.zeros_like(use), root, rows)
        wrong += int((ids.int() != again).sum())
    first = dict(wrong_in_repeats=wrong, ties_for_last=int((same[:, 7] & ~same[:, :7].any(-1)).sum()), residual=compare(x, h1), mlp_input=compare(y1, ref1), expert_input=compare(y2, ref2), expert_id_mismatches=int((ids.int() != tid).sum()),
                 weight_max_err=float((w - tw).abs().max()), active_experts=len(set(ids.flatten().tolist())))
    call("g5_dg_experts", y1, y2, x, h, up, down, wup, wdown, n[3], n[4], n[5], n[6], scalar, use, state, done, new(items * cap, N), new(rows, W),
         new(rows, 9, H), tid, tw, rows, cap, items, 132)
    e = torch.zeros(rows, H, device="cuda")
    for i in torch.unique(ids).tolist():                                                     # FP32 reference
        r, k = (ids == i).nonzero(as_tuple=True)
        g, u = (ref2[r].float() @ up[i].float().T).chunk(2, -1)
        e.index_put_((r,), ((gelu(g) * u) @ down[i].float().T) * w[r, k][:, None], accumulate=True)
    g, u = (ref1.float() @ wup.float().T).chunk(2, -1)
    m = (gelu(g) * u) @ wdown.float().T
    exact = lambda x, w: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
    ref = (exact(exact(m, n[3]) + exact(e, n[4]), n[5]) + h1.float()) * scalar
    g, u = (ref1.float() @ wup.float().T).to(bf).chunk(2, -1)                                # vLLM's kernels
    m = ((gelu(g.float()).to(bf) * u).float() @ wdown.float().T).to(bf)
    e = fused_experts(ref2, up, down, w.float(), ids.to(i32), activation=MoEActivation("gelu_tanh"))
    tri = (rms(rms(m, n[3]) + rms(e, n[4]), n[5]) + h1) * torch.tensor(scalar, dtype=bf, device="cuda")
    a, b = compare(x, ref), compare(tri, ref)
    rep = dict(**first, native=a, vllm=b, next_norm=compare(h, rms(x, n[6])), counters=[int(done.abs().sum()), int(state.abs().sum())])
    return dict(ok=rep["expert_id_mismatches"] == 0 and (not ties or rep["ties_for_last"] > 0 and not wrong) and a["cos"] >= COS and a["rel"] <= 1.1 * b["rel"] + 1e-5 and not any(rep["counters"])
                and all(rep[k]["cos"] >= COS for k in ("residual", "mlp_input", "expert_input", "next_norm")), **rep)


def check_dg_heads(width=256, seed=0):
    """Norms, rotary embedding and cache write of DiffusionGemma's queries, keys and values: closer to FP32 than vLLM's kernels, every row in its place."""
    import torch
    from experiments.gate5_stage1a_kernels import call
    D, KV, R, NH, bf = width, 8 if width == 256 else 2, 256, 16, torch.bfloat16
    slots, most, start = 4096, 5000, 4100
    x, wq, wk = randn(R, (NH + 2 * KV) * D, seed=70 + seed, scale=3.), randn(D, seed=71, scale=.3).abs().to(bf) + .5, randn(D, seed=72, scale=.3).abs().to(bf) + .5
    pairs = D // 2 if D == 256 else 64                                                       # the other pairs do not turn
    angle = torch.zeros(most, D // 2, device="cuda")
    angle[:, :pairs] = torch.arange(most, device="cuda")[:, None].float() * (1e4 ** -(torch.arange(pairs, device="cuda").float() / pairs))
    cs = torch.cat([angle.cos(), angle.sin()], -1).to(bf)
    pos = torch.arange(start, start + R, device="cuda")
    slot = torch.randperm(slots, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))[:R]
    slot[-9:] = -1                                                                           # padded rows
    q, cache = torch.zeros(R, NH, D, dtype=bf, device="cuda"), torch.full((slots, KV, 2 * D), 7., dtype=bf, device="cuda")
    call("g5_dg_heads", x, wq, wk, cs, most, pos, slot, q, cache, slots, R, KV, D)
    parts = x.view(R, NH + 2 * KV, D).split([NH, KV, KV], 1)

    def reference(one):                                                                      # ``one``: rounding after each operation, as vLLM's kernels do
        norm = lambda y, w: one(y.float() * torch.rsqrt(y.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w)

        def turn(y):
            c, s = cs[pos].float()[:, None].chunk(2, -1)
            a, b = y.chunk(2, -1)
            return one(torch.cat([a * c - b * s, b * c + a * s], -1))
        return turn(norm(parts[0], wq.float())), turn(norm(parts[1], wk.float())), norm(parts[2], 1.)
    exact, steps = reference(lambda y: y), reference(lambda y: y.to(bf).float())
    live, rows = slot[slot >= 0], slot >= 0
    mine = q, cache[live, :, :D], cache[live, :, D:]
    rep = {n: compare(a, b if n == "queries" else b[rows]) for n, a, b in zip(("queries", "keys", "values"), mine, exact)}
    ref = {n: compare(a, b) for n, a, b in zip(("queries", "keys", "values"), steps, exact)}
    untouched = torch.ones(slots, dtype=torch.bool, device="cuda")
    untouched[live] = False
    return dict(ok=all(rep[n]["cos"] >= COS and rep[n]["rel"] <= 1.02 * ref[n]["rel"] + 1e-6 for n in rep) and bool((cache[untouched] == 7).all()),
                **rep, vllm_rounding={n: v["rel"] for n, v in ref.items()})


def check_dg_local(start=5000, rows=256, causal=False, seed=0):
    """Windowed attention of DiffusionGemma's LOCAL layers over the paged cache, against the exact result and vLLM's kernel. ``rows``: real rows
    of the canvas (the graph always runs 256)."""
    import numpy as np
    import torch
    from experiments.gate5_stage1a_kernels import call
    D, KV, PAGE, W, n = 256, 8, 16, 1023, start + rows
    need, rng = -(-n // PAGE), np.random.default_rng(seed)
    pages = need + 40
    order, left, table = rng.permutation(pages // 8), None, []                               # runs of pages upwards and downwards, some of them broken
    for r in order:
        run = np.arange(8 * r, 8 * r + 8)
        kind = rng.integers(4)
        table += list(run if kind < 2 else run[::-1] if kind == 2 else rng.permutation(run))
    table = torch.tensor(np.array(table[:need]), device="cuda")
    q, k, v = (randn(*x, seed=50 + i + 10 * seed, scale=sc) for i, (x, sc) in enumerate((((256, 2 * KV, D), .5), ((n, KV, D), .5), ((n, KV, D), 1.))))
    cache = torch.full((pages, PAGE, KV, 2 * D), 1e4, dtype=torch.bfloat16, device="cuda")     # what the request has not written must not matter
    at = torch.arange(n, device="cuda")
    cache[table[at // PAGE], at % PAGE] = torch.cat([k, v], -1)
    i32 = lambda *x: torch.tensor(x, dtype=torch.int32, device="cuda")
    long, length, span, flag, out = torch.zeros(8192, dtype=torch.int32, device="cuda"), i32(n), i32(0, rows), i32(int(causal)), torch.zeros_like(q)
    long[:need] = table
    part, work = torch.zeros(512 * 16512, dtype=torch.uint8, device="cuda"), torch.zeros(33, dtype=torch.int32, device="cuda")
    call("g5_dg_local", q, cache, pages, long, long.numel(), length, span, flag, out, part, work)
    lo = max(0, start - W)
    pos, row = torch.arange(lo, n, device="cuda"), start + torch.arange(rows, device="cuda")
    seen = (pos[None] >= row[:, None] - W) & (pos[None] <= row[:, None] + (0 if causal else W))
    ref = torch.zeros(rows, 2 * KV, D, device="cuda")
    for h in range(2 * KV):
        x = (q[:rows, h].float() @ k[lo:, h // 2].float().T).masked_fill(~seen, -torch.inf)
        ref[:, h] = x.softmax(-1) @ v[lo:, h // 2].float()
    a = compare(out[:rows], ref)
    # The same tokens on other pages, all upwards, all downwards, all single: vLLM places every request somewhere else, and its outputs must repeat.
    up, moved = np.arange(need), []
    for pages_ in (up, up[::-1].copy(), rng.permutation(pages)[:need]):
        there = torch.tensor(pages_, device="cuda")
        other, again = torch.full_like(cache, 1e4), torch.zeros_like(out)
        other[there[at // PAGE], at % PAGE] = torch.cat([k, v], -1)
        long[:need] = there
        call("g5_dg_local", q, other, pages, long, long.numel(), length, span, flag, again, part, work)
        moved.append(int((again[:rows] != out[:rows]).sum()))
    long[:need] = table
    rep = dict(native=a, finite=bool(out.isfinite().all()), counters=int(work.abs().sum()), values_changed_by_other_pages=moved)
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
    except ImportError:
        flash_attn_varlen_func = None
    if flash_attn_varlen_func:
        seq, tri = cache.transpose(1, 2), torch.zeros_like(q)
        flash_attn_varlen_func(q=q, k=seq.transpose(1, 2)[..., :D], v=seq.transpose(1, 2)[..., D:], out=tri, cu_seqlens_q=span, max_seqlen_q=256, seqused_k=length,
                               max_seqlen_k=long.numel() * PAGE, softmax_scale=1., causal=False, window_size=[W, W], block_table=long[None], fa_version=4,
                               dynamic_causal=flag, num_splits=0)
        rep.update(vllm=compare(tri[:rows], ref), native_vs_vllm=compare(out[:rows], tri[:rows]))
    b = rep.get("vllm", dict(rel=.004))
    return dict(ok=a["cos"] >= COS and a["rel"] <= 1.1 * b["rel"] and rep["finite"] and not rep["counters"] and not any(moved), **rep)


# ------------------------------------------------------------------------------------------------ other methods
def hot_keys(x, seed, tiles=8):
    """Make a few tiles of ``x`` matter much more than the rest, as real maps do."""
    import torch
    for t in torch.randint(0, x.L // 64, (tiles,), generator=torch.Generator().manual_seed(seed)).tolist():
        x.K[:, t * 64:t * 64 + 8] = x.q.float().mean((1, 2))[:, None].to(torch.bfloat16) * 2
    return x


def sota_state(x, name, lengths, prompt):
    """A published method on the keys and queries of ``x``: ``(native arm, stack stand-in, [(frozen callback, its context)])``;
    request ``i`` sees ``lengths[i]`` tokens and is at the first call of a block."""
    from types import SimpleNamespace
    import torch
    from experiments import gate1_15_sota as frozen
    from experiments import gate5_stage1a_backbone as bb
    from experiments import gate5_stage1a_sota as sota
    from experiments.gate2s1_common import Arm, make_method
    from experiments.gate5_stage1a_kernels import call
    T = bb.tiles_of(x.L)
    st = SimpleNamespace(call=call, NH=x.NH, NKV=x.NKV, slots=x.B, cap=x.cap, tcap=T, L=3, q=[x.q] * 3, K=[x.K] * 3, V=[x.V] * 3,
                         bits=[torch.zeros(x.KV, T, 8, dtype=torch.long, device="cuda") for _ in range(3)],
                         rb=torch.zeros(x.B, bb.ROW_WORDS, dtype=torch.int32, device="cuda"))
    arm, refs = sota.build(name, x.model), []
    arm.bind(SimpleNamespace(slots=x.B, stack=st))
    for i, n in enumerate(lengths):
        r = SimpleNamespace(call=1, start=n - 32, req=SimpleNamespace(prompt=range(prompt)))
        flags, _, extra = arm.row(i, r)
        row = bb.row_block(i, n - 32, flags=flags)
        row[9:9 + len(extra)] = extra
        st.rb[i] = torch.tensor(row, dtype=torch.int32)
        a, k = slice(i * x.NH, (i + 1) * x.NH), slice(i * x.NKV, (i + 1) * x.NKV)
        ref = make_method(Arm(name, x.model))
        m = getattr(ref, "inner", ref)
        m.new_request(prompt_len=prompt)
        m.new_canvas(n - 32, n)
        refs.append((m, frozen.Ctx(layer=2, call=1, start=n - 32, q=x.u[a], k=x.K[k, :n], v=x.V[k, :n], scale=x.scale, budget_tiles=1, changed=32,
                                   gen_start=prompt // 32 * 32, prompt_len=prompt)))
    return arm, st, refs


def sota_reads(name, m, ctx):
    """Read set the frozen callback chooses at the first call of a block: ``[heads, 1 or 2 halves, keys]``."""
    from experiments import gate1_15_sota as frozen
    if name.startswith("sota:mage"):
        return m.select(ctx).repeat_interleave(4, 0)[:, None]
    if name.startswith("sota:sparse_d"):
        return m.select(ctx)
    if name.startswith("sota:step_dllm"):
        return m.anchor(ctx)
    skip = frozen.blasst_skip(frozen.blasst_block_max(ctx), frozen.log_lambda(m.c, ctx.L), m.unit_rows, m.order)
    return frozen.rows_from_blocks(~skip, 64, ctx.L)


def sota_select(name, arm, st):
    """The native selection of layer 2: launches only."""
    from experiments import gate5_stage1a_backbone as bb
    if name.startswith("sota:blasst"):
        arm.scan(2, 0, arm.scan_out, flag=bb.MASK)
        st.call("g5_skip", arm.scan_out, st.rb, st.bits[2], arm.groups, st.NKV, st.tcap)
    else:
        arm.select(2)


def check_sota(name, model="sdar", batch=2, length=4096, prompt=3000, seed=1, alike=0.):
    """Read set of a published method: native scan and batched decision against its frozen callback. The scores are the same
    products in another summation order, so single near-ties may flip; at most 1 in 1,000 selected tokens may differ.
    ``alike``: share of every query that all rows of a head have in common (BLASST skips a tile only if all rows agree)."""
    import torch
    x = hot_keys(Case(model, batch, length), seed)
    if alike:
        x.q.copy_(alike * x.q[:, :, :1] + (1 - alike ** 2) ** .5 * x.q)
    lengths = [length - 32 * i for i in range(batch)]
    arm, st, refs = sota_state(x, name, lengths, prompt)
    want = torch.zeros(x.U, 2, length, dtype=torch.bool, device="cuda")
    for i, (m, ctx) in enumerate(refs):
        want[i * x.NH:(i + 1) * x.NH, :, :lengths[i]] = sota_reads(name, m, ctx).expand(-1, 2, -1)
    sota_select(name, arm, st)
    words = st.bits[2].view(x.KV, st.tcap, 4, 2).permute(0, 2, 3, 1).reshape(x.U, 2, st.tcap)
    got = ((words[..., None] >> torch.arange(64, device="cuda")) & 1).bool().reshape(x.U, 2, st.tcap * 64)[..., :length].clone()
    for i, n in enumerate(lengths):
        got[i * x.NH:(i + 1) * x.NH, :, n:] = False                          # not visible, whatever the mask says
    diff, read = int((got != want).sum()), int(want.sum())
    keep = read / (2 * x.NH * sum(lengths))
    return dict(ok=diff <= 1e-3 * read and (not alike or keep < .9), tokens_read=read, tokens_different=diff, keep_fraction=keep)


def check_steps(name, model="sdar", batch=2, start=1536, blocks=11, calls=4, seed=1, tail=-20):
    """A method that keeps state between steps (RISA's token counters, FlashBlock's prefix results) over several blocks: attention
    output of every step against the frozen callback with the same keys, queries and numbers of changed tokens. One clean row
    runs along. The prompt ends ``tail`` tokens after the first block's start (0 to 31 as in a real run)."""
    from types import SimpleNamespace as Obj
    import numpy as np
    import torch
    from experiments import gate1_15_sota as frozen
    from experiments import gate5_stage1a_backbone as bb
    from experiments import gate5_stage1a_sota as sota
    from experiments.gate2s1_common import Arm, make_method
    cap, prompt = -(-(start + 32 * blocks) // 128) * 128 + 128, start + tail
    st = bb.Stack(Obj(model=model, layers=[Obj(moe=False, w2=torch.empty(1, 128))] * 2), batch, cap, commits=1, sparse=False, masks=True, layers=2)
    x = hot_keys(Case(model, batch, cap), seed)
    st.K[0].copy_(x.K)
    st.V[0].copy_(x.V)
    live = [Obj(req=Obj(prompt=range(prompt - 96 * i)), start=0, block=0, call=1, changed=32) for i in range(batch)]
    e = Obj(slots=batch, stack=st, live=live, ran=list(range(batch)), table=np.zeros((st.nb, bb.ROW_WORDS), np.int32), used=1)
    arm, refs = sota.build(name, model), []
    arm.bind(e)
    for r in live:
        m = make_method(Arm(name, model))
        m = getattr(m, "inner", m)
        m.new_request(prompt_len=len(r.req.prompt))
        refs.append(m)
    shares, worst, clean, read, changed = bb.share_blocks(batch + 1), [], [], 0, (32, 5, 1, 1, 0, 3)
    for b in range(blocks):
        for i, r in enumerate(live):
            r.start, r.block = start - 96 * i + 32 * b, b + 1
            arm.begin_block(i, r)
            refs[i].new_canvas(r.start, r.start + 32)
        for call in range(1, calls + 1):
            st.q[0].copy_(randn(st.groups, 128, 128, seed=1000 * b + call, scale=3.))
            rows = []
            for i, r in enumerate(live):
                r.call, r.changed = call, changed[call - 1]
                rows.append(arm.row(i, r))
                row = bb.row_block(i, r.start, flags=rows[-1][0], c0=shares[i][0], nc=shares[i][1])
                row[9:9 + len(rows[-1][2])] = rows[-1][2]
                e.table[i] = row
            e.table[batch] = bb.row_block(0, start - 32, flags=bb.COMMIT, c0=shares[batch][0], nc=shares[batch][1])
            st.rb.copy_(torch.from_numpy(e.table))
            variant = arm.variant(rows, True)
            arm.begin()
            arm.attention(*variant)(0, st.nb)
            got = st.o.view(st.nb, 32, st.NH, 128).transpose(1, 2)
            for i, r in enumerate(live):
                a, k, n = slice(i * st.NKV, (i + 1) * st.NKV), slice(i * st.NKV, (i + 1) * st.NKV), r.start + 32
                ctx = frozen.Ctx(layer=0, call=call, start=r.start, q=st.q[0][a].reshape(st.NH, 32, 128), k=st.K[0][k, :n], v=st.V[0][k, :n],
                                 scale=x.scale, budget_tiles=1, changed=r.changed, gen_start=len(r.req.prompt) // 32 * 32, prompt_len=len(r.req.prompt))
                want, _, kind, keep, _ = refs[i].call(ctx)
                worst.append((compare(got[i], want)["cos"], b, call, i, kind))
                read += int(keep.sum()) if keep is not None else 0
            a, n = slice(batch * st.NKV, (batch + 1) * st.NKV), start
            q = st.q[0][a].reshape(st.NH, 32, 128).float()
            p = torch.softmax(q @ st.K[0][:st.NKV, :n].float().repeat_interleave(4, 0).transpose(1, 2) * x.scale, -1)
            clean.append(compare(got[batch], p @ st.V[0][:st.NKV, :n].float().repeat_interleave(4, 0))["cos"])
    low = min(worst)
    return dict(ok=low[0] >= COS and min(clean) >= COS, steps=len(worst), lowest_cos=low, clean_row_cos=min(clean), kinds=sorted({w[4] for w in worst}), tokens_read=read)


def check_sampler(model="llada", slots=64, seeds=512):
    """Sampler kernel against the plain Python rule on a toy model (which equals the publishers' code, see the tests), and
    its random draws against ``torch.randint`` on this device."""
    import sys
    import numpy as np
    import torch
    sys.path.insert(0, str(c.REPO / "tests"))
    import test_gate5_stage1a as t
    from experiments import gate5_stage1a_engine as en
    from experiments.gate5_stage1a_kernels import call
    out = {}
    miss = 0
    for seed in (0, 42, 123456789, (7 << 32) + 5):
        torch.cuda.manual_seed_all(seed)
        for k in range(40):
            n = 1 + (k * 7) % 32
            miss += int(torch.randint(n, (1,), device="cuda")) != t.philox(seed, k) % n
    out["draw_mismatches"] = miss
    ids = dict(t.TOY) if model == "llada" else dict(mask=36)
    s = dict(en.SAMPLER[model], **ids)
    state = torch.zeros(slots, en.SLOT_WORDS, dtype=torch.int32, device="cuda")
    hist, hash_ = torch.zeros(slots, en.HIST, 32, dtype=torch.int32, device="cuda"), torch.zeros(slots, en.HIST, dtype=torch.int64, device="cuda")
    i32 = lambda *n: torch.zeros(n, dtype=torch.int32)
    cmd, clean, table, rec = (i32(*n).pin_memory() for n in ((slots, en.SLOT_WORDS), (1, 32), (slots, 12), (slots, en.REC_WORDS)))
    token_ids, rb = torch.zeros(slots * 32, dtype=torch.long, device="cuda"), i32(slots, 12).cuda()
    top, conf = i32(slots * 32, 3).cuda(), torch.zeros(slots * 32, device="cuda")
    todo, live, steps, bad, draws = list(range(seeds)), [None] * slots, 0, 0, {}
    x = cmd.numpy()
    while todo or any(live):
        for i in range(slots):
            x[i, 9] = 0
            if live[i] is None and todo:
                seed = todo.pop()
                tail = [3 + j for j in range(seed % 4 * 5)]
                draws[seed] = 0

                def draw(n, seed=seed):
                    draws[seed] += 1
                    return t.philox(seed, draws[seed] - 1) % n
                live[i] = (seed, t.Rule(model, tail, draw, ids))
                x[i] = 0
                x[i, 0], x[i, 6], x[i, 8], x[i, 9] = s["rule"], seed, 32 - len(tail), 1
                x[i, en.CUR] = tail + [s["mask"]] * (32 - len(tail))
                x[i, en.ORIG], x[i, en.PROMPT] = [0] * len(tail) + [1] * (32 - len(tail)), [1] * len(tail) + [0] * (32 - len(tail))
        call("g5_begin", cmd, clean, table, state, token_ids, rb, slots, 0)
        now = token_ids.view(slots, 32).cpu().numpy()
        a, b = np.zeros((slots, 32, 3), np.int32), np.zeros((slots, 32), np.float32)
        for i, y in enumerate(live):
            if y:
                bad += list(now[i]) != y[1].cur
                a[i], b[i] = t.best(t.toy_logits(y[0], y[1].cur, y[1].step))
        top.copy_(torch.from_numpy(a).view(-1, 3))
        conf.copy_(torch.from_numpy(b).view(-1))
        call("g5_sample", top, conf, state, hist, hash_, rec, slots, s["mask"], s["delete"], s["split"])
        torch.cuda.synchronize()
        for i, y in enumerate(live):
            if y:
                y[1].update(a[i], b[i])
                steps += 1
                got = rec[i].tolist()
                bad += got[:32] != y[1].cur or bool(got[32]) != y[1].done or got[33] != y[1].step or int(state[i, 4]) != draws[y[0]]
                if y[1].done:
                    live[i] = None
    return dict(ok=bad == 0 and miss == 0, steps=steps, step_mismatches=bad, blocks=seeds, draws=sum(draws.values()), **out)


# ------------------------------------------------------------------------------------------------ DiffusionGemma
def dg_state(length, seed=0):
    """Random paged cache of one GLOBAL layer (layout of vLLM's KV cache), page table and canvas queries."""
    import torch
    n = -(-length // 32)
    store = randn(n + 8, 32, 2, 1024, seed=51 + seed)                       # [page, token, KV head, K | V]
    table = torch.randperm(n + 8, generator=torch.Generator().manual_seed(seed))[:n + 2].int().cuda()
    q = randn(256, 16, 512, seed=52 + seed, scale=.13)
    return store.transpose(1, 2), table, q


def check_dg(length=8229, skip=.95, seed=0):
    """Refresh, held and carried steps of DiffusionGemma against the frozen Triton chain and consumer: identical log
    masses, tiles, page lists and output bits."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_policy as p13
    from experiments import gate2h_policy as gp
    from experiments import gate2i_policy as pol
    from experiments import gate5_stage1a_dg as dg
    from experiments.gate2d_spectrum import prefix_budget
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    cache, table, q = dg_state(length + 256, seed)
    out, ok = {}, True
    sg = dg.SparseGlobal(ranks=1024 if skip < .9 else 256)
    arm, frozen, f8 = p13.parse_arm113("geo:2:disc=fast"), ResidentPagedFA4(), None
    prev = None
    for canvas, end in ((1, length), (2, length + 256)):                    # two canvases: refresh, held, then carry, refresh
        start = end - 256
        T, m0 = dg.tiles_of(end), start // 64
        for call in (1, 2):
            fresh_map = (canvas, call) in ((1, 1), (2, 2))
            sched = sg.schedule or dg.Schedule("a2:carry:r4", skip=skip)
            sg.schedule = sched
            kind, row = sched.step(canvas, call, end, start)
            ok &= kind == ("refresh" if fresh_map else "held")
            sg.write_row(row)
            sg.cache, sg.table = [cache] * 5, table
            if kind == "refresh" and canvas == 1:
                sg.scales(0)
            if fresh_map:
                if f8 is None:
                    f8 = k10.FP8Keys(2, 64 * m0 + 4096, 512, "cuda")
                f8.extend(cache, 64 * m0, table)
                b = min(int(prefix_budget(T, T - m0, skip)), m0)
                quota, cap, floor = p13.plan(arm, b, m0)
                lm = torch.empty(32, T + 1, 128, device="cuda")
                keep = torch.empty((32, T), dtype=torch.bool, device="cuda")
                work = k10.FloorWorkspace(32, T + 1, 128, cap, T, "cuda")
                pol.dg_anchor(q.transpose(0, 1), cache, table, f8, m0, end, (arm, quota, cap, floor), lm, keep, work)
                frozen.refresh(5, keep, cache, table, end, 256, dg.SPLITS)
                prev = (keep, m0)
            elif canvas == 2:
                keep = gp._adapt_keep(prev[0], prev[1], m0, T, keep_new_committed=True)
                frozen.refresh(5, keep, cache, table, end, 256, dg.SPLITS)
            a, z = torch.zeros(256, 16, 512, dtype=torch.bfloat16, device="cuda"), torch.zeros(256, 16, 512, dtype=torch.bfloat16, device="cuda")
            frozen.held(5, q, cache, table, a, 256)
            sg.attention(kind, 0, q, cache, table, z)
            F, M = frozen.layers[5], sg.fa4.layer(5, 32)
            n = (F.lengths + 63) // 64 * 2
            live = torch.arange(F.pages.shape[1], device="cuda")[None] < n[:, None]
            r = dict(kind=kind, output_mismatches=int((a != z).sum()), length_mismatches=int((F.lengths != M.lengths).sum()),
                     page_mismatches=int(((F.pages != M.pages) & live).sum()), bos_mismatches=int((F.bosk != M.bosk).sum()),
                     kept=int(keep.sum()))
            if fresh_map:
                mine = sg.keep[0][:, :T].bool()
                r.update(keep_mismatches=int((mine != keep).sum()), budget=quota,
                         log_mass_mismatches=int((sg.lm[:, 1:T] != lm[:, 1:T]).sum()),
                         fp8_mismatches=int((sg.k8[0][:, :64 * m0].view(torch.uint8) != f8.buf[:, :64 * m0].view(torch.uint8)).sum()),
                         total_mismatches=int((sg.row[:, 0] != work.total.view(32, 128)).sum()))
            out[f"canvas{canvas}_call{call}"] = r
            ok &= not any(v for k, v in r.items() if k.endswith("mismatches"))
    return dict(ok=bool(ok), **out)


SUITE = [("gemm_32", check_gemm, dict(m=32)), ("gemm_64", check_gemm, dict(m=64)), ("gemm_128", check_gemm, dict(m=128)),
         ("gemm_256", check_gemm, dict(m=256)), ("gemm_288", check_gemm, dict(m=288)), ("gemm_512_sdar", check_gemm, dict(m=512, k=4096, n=4096)),
         ("product_cuts", check_cuts, dict()),
         ("head_llada", check_head, dict(m=32)), ("head_sdar_256", check_head, dict(m=256, k=4096, vocab=151936)),
         ("embed_sdar", check_embed, dict()), ("embed_llada", check_embed, dict(model="llada")),
         ("epilogue_sdar", check_epilogue, dict(model="sdar")), ("epilogue_llada", check_epilogue, dict(model="llada", nb=4)),
         ("dense_sdar_1x4k", check_dense, dict()), ("dense_llada_4x8k", check_dense, dict(model="llada", batch=4, length=8192)),
         ("dense_sdar_8x4k", check_dense, dict(batch=8)), ("dense_llada_1x100", check_dense, dict(model="llada", length=96)),
         ("dense_llada_1x32k", check_dense, dict(model="llada", length=32768)),                    # more warpgroups than rows to merge
         ("fused_sdar_1x4k", check_fused, dict(batch=1)), ("fused_sdar_8x4k", check_fused, dict(batch=8, length=4128)),
         ("fused_llada_4x32k", check_fused, dict(model="llada", batch=4, length=32768 + 64)), ("fused_short", check_fused, dict(length=96)),
         ("fused_llada_1x32k", check_fused, dict(model="llada", batch=1, length=32768)), ("sparse_llada_1x32k", check_sparse, dict(model="llada", length=32768, skip=.7)),
         ("sparse_sdar_1x4k", check_sparse, dict()), ("sparse_llada_4x8k", check_sparse, dict(model="llada", batch=4, length=8192, skip=.7)),
         ("sparse_sdar_8x32k", check_sparse, dict(batch=8, length=32768, skip=.95)),
         ("dense_sdar_steep", check_dense, dict(steep=True, length=32768)), ("sparse_llada_steep", check_sparse, dict(model="llada", length=32768, skip=.7, steep=True)),
         ("token_mask_sdar", check_token_mask, dict()), ("token_mask_llada_4x", check_token_mask, dict(model="llada", batch=4)),
         ("token_mask_first_key", check_token_mask, dict(first=1000)),
         ("select_sdar_1x4k", check_selection, dict()), ("select_sdar_1x32k", check_selection, dict(length=32768)),
         ("select_sdar_8x32k", check_selection, dict(batch=8, length=32768, seed=3)),
         ("select_llada_1x32k_s70", check_selection, dict(model="llada", length=32768, skip=.7, seed=1)),
         ("select_llada_8x32k", check_selection, dict(model="llada", batch=8, length=32768, seed=2)),
         ("select_llada_4x128k", check_selection, dict(model="llada", batch=4, length=131072, seed=4)),
         ("select_sdar_4x64k_full", check_selection, dict(batch=4, length=65536 + 32, seed=9)),       # tables filled to the last entry
         ("select_llada_4x128k_full", check_selection, dict(model="llada", batch=4, length=131072 + 32, seed=10)),
         ("select_two_tiles", check_selection, dict(model="llada", length=160, seed=11)), ("select_three_tiles", check_selection, dict(length=224, seed=12)),
         ("select_some_sdar", check_selection_mixed, dict()), ("select_some_llada", check_selection_mixed, dict(model="llada", lengths=(32768, 8192, 20000, 32768, 4096, 96, 9056, 16384), chosen=(0, 1, 2, 4, 5, 6), skip=.8, seed=7)),
         ("select_all_equal", check_selection, dict(length=32768, qscale=0.)), ("select_all_zero", check_selection, dict(length=8192, skip=.5, qscale=30., last=8.)),
         ("select_short", check_selection, dict(length=608, skip=.5)), ("select_odd_length", check_selection, dict(length=9056, skip=.9, seed=5)),
         ("mixed_sdar", check_mixed, dict()), ("mixed_llada_8x", check_mixed, dict(model="llada", batch=8, length=16384, skip=.95)),
         ("deal_sdar", check_deal, dict()), ("deal_llada", check_deal, dict(model="llada", batch=8, length=8192, skip=.95, seed=7)),
         ("moe_1", check_moe, dict(nb=1)), ("moe_2", check_moe, dict(nb=2)), ("moe_8", check_moe, dict(nb=8)), ("moe_16", check_moe, dict(nb=16)), ("moe_32", check_moe, dict(nb=32)),
         ("sampler_llada", check_sampler, dict()), ("sampler_sdar", check_sampler, dict(model="sdar", seeds=128))]
SUITE += [(f"{n.split(':')[1]}_{m}", check_sota, dict(name=n, model=m, batch=b, length=length, prompt=length - 1000, alike=.97 if "blasst" in n else 0.))
          for n in ("sota:mage@paper_k1024_d2", "sota:sparse_d@paper_r30", "sota:sparse_d@paper_short", "sota:step_dllm@paper_d4", "sota:blasst@paper_cal70")
          for m, b, length in (("sdar", 2, 4096), ("llada", 4, 16384))]
SUITE += [(f"{n.split(':')[1]}_{m}", check_steps, dict(name=n, model=m)) for n in ("sota:flashblock@tau2", "sota:risa@paper_def") for m in ("sdar", "llada")]
SUITE += [(f"{n.split(':')[1]}_first_blocks", check_steps, dict(name=n, batch=1, start=64, tail=15)) for n in ("sota:flashblock@tau2", "sota:risa@paper_def")]
SUITE += [(f"{n.split(':')[1]}_first_blocks", check_sota, dict(name=n, batch=1, length=length, prompt=79, alike=.9995 if "blasst" in n else 0.))
          for n, length in (("sota:mage@paper_k512_d2", 1024), ("sota:sparse_d@paper_short", 160), ("sota:step_dllm@paper_short", 160), ("sota:blasst@paper_cal50", 160))]
DG_SUITE = [("dg_8k", check_dg, dict()), ("dg_45k", check_dg, dict(length=45093, seed=1)), ("dg_45k_s50", check_dg, dict(length=45093, skip=.5, seed=2)),
            ("dg_128k", check_dg, dict(length=130816, seed=3)), ("dg_short", check_dg, dict(length=700, skip=.5, seed=4)),
            ("dg_ffn", check_dg_ffn, dict()), ("dg_ffn_32", check_dg_ffn, dict(rows=32, seed=5)),
            ("dg_ffn_ties", check_dg_ffn, dict(ties=True, seed=8)),
            ("dg_heads_local", check_dg_heads, dict()), ("dg_heads_global", check_dg_heads, dict(width=512, seed=1)),
            ("dg_local", check_dg_local, dict()), ("dg_local_causal", check_dg_local, dict(causal=True, seed=1)), ("dg_local_short", check_dg_local, dict(start=300, seed=2)),
            ("dg_local_part", check_dg_local, dict(start=2111, rows=77, seed=3)), ("dg_local_first", check_dg_local, dict(start=0, rows=40, causal=True, seed=4))]


def install_frozen_settings():
    """The recorded settings with which every earlier run used the frozen Triton selection chain."""
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_14_common as g14
    from experiments import gate2a1_common as a1
    from experiments import gate3_kernels as k3
    k13.install_adoption(g14.FAST_LSE_ADOPTION)
    k3.install_fast_lse_adoption(a1.G3_FAST_LSE_ADOPTION)
    k3.install_selector_adoption(a1.G3_SELECTOR_ADOPTION)


def run(names=None, suite=None, log=print):
    """Run the cases (all, or those whose name contains one of ``names``); ``{name: result}``. Needs the GPU."""
    import time
    import traceback
    import torch
    install_frozen_settings()
    out = {}
    for name, fn, kw in suite or SUITE:
        if names and not any(n in name for n in names):
            continue
        t = time.time()
        try:
            r = fn(**kw)
        except Exception as e:  # noqa: BLE001  (a broken case must not hide the others)
            r = dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
        torch.cuda.empty_cache()
        out[name] = r
        log(f"{'ok  ' if r['ok'] else 'FAIL'} {name} {time.time() - t:.1f}s {({k: v for k, v in r.items() if k != 'ok'})}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("SUITE", "DG_SUITE"), default="SUITE")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--tag", default="r0")
    args = ap.parse_args(argv)
    os.umask(0o077)
    c.frozen_protocol()
    c.bind()
    c.checkpoint()
    c.lease_env()
    import torch
    with torch.inference_mode():
        out = run(args.names, globals()[args.suite])
    c.write_public(c.STUDY / "bench" / f"parity_{args.suite.lower()}_{args.tag}.json", c.scrub_paths(dict(
        gate=c.GATE, stage="kernel_parity", suite=args.suite, status="complete", cases=len(out), failed=[k for k, r in out.items() if not r["ok"]],
        results=out, utc=c.utc(), lease_hours=round(c.lease_hours(), 4), **c.git_identity())), exist_ok=True)
    print("done parity", args.suite, len(out), "cases,", sum(not r["ok"] for r in out.values()), "failed", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
