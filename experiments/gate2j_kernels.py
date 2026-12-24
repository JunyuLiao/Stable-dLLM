"""Gate 2J (D-094) Stage 1 kernels: exact dense and fused ``[Commit(c) || Step 0(c+1)]`` attention for the b = 32 models.

Three independent ideas, each exact and each timed on its own in ``gate2j_bench``:

* ``NativeDense`` / ``NativeFused``: one FlashAttention-4 call in the model's own ``[B, rows, heads, D]`` layout with
  FA4's native split-KV, so nothing is copied, replicated or transposed. ``NativeFused`` gives FA4 two batch entries per
  request that point at the SAME key / value memory and differ only in ``seqused_k``: the Commit rows may use
  ``L_c`` keys, the Step 0 rows ``L_c + 32``. That is exactly the block-causal mask, with no epilogue.
* ``GqaMergeFused``: the Gate 2H two-stage form (FA4 over the prefix, then a Triton merge) with the merge fixed: the
  Commit rows are not rewritten when there is one KV piece, and the 32 x 32 self-attention of Step 0 runs once per KV
  head on its 4 x 32 = 128 packed query rows instead of eight times on 16-row blocks.
* ``KVStore``: one launch writes the new rows' K and V into the cache and, for the Commit rows, the FP8 key copy that
  discovery reads. This replaces two copies per layer plus the separate post-step FP8 pass. FP8 channel scales are fixed
  at the first build (Gate 1.10), so there is nothing else to update.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


# ================================================================================================ native FA4
def _fwd():
    from experiments.numerical_qk_reuse import v27_fa4
    return v27_fa4.load()


class NativeDense:
    """Dense attention of ``rows`` queries per request over ``length`` keys. ``q [B, rows, NH, D]``,
    ``k / v [B * NKV, L_alloc, D]`` -> ``[B, rows, NH, D]``."""

    def __init__(self, batch, heads, kv_heads, length, splits, scale, device, *, rows=32, dim=128, tile_mn=None,
                 pool=None, dtype=torch.bfloat16):
        self.fwd, self.pool = _fwd(), pool
        self.b, self.nh, self.nkv, self.length, self.dim = batch, heads, kv_heads, length, dim
        self.splits, self.scale, self.tile_mn = splits, scale, tile_mn
        self.y = torch.empty((batch, rows, heads, dim), device=device, dtype=dtype)

    def __call__(self, q, k, v):
        ks, vs = (x.view(self.b, self.nkv, x.shape[1], self.dim).transpose(1, 2)[:, :self.length] for x in (k, v))
        with self.pool:
            self.fwd(q, ks, vs, softmax_scale=self.scale, causal=False, num_splits=self.splits, out=self.y,
                     tile_mn=self.tile_mn)
        return self.y


class NativeFused:
    """Block-causal ``[Commit(c) || Step 0(c+1)]`` in one FA4 launch. ``q [B, 2 * block, NH, D]`` (Commit rows first),
    ``k / v [B * NKV, L_alloc, D]`` with ``length_total = L_c + block`` valid keys -> ``[B, 2 * block, NH, D]``."""

    def __init__(self, batch, heads, kv_heads, length_total, splits, scale, device, *, block=32, dim=128,
                 tile_mn=None, pool=None, dtype=torch.bfloat16):
        self.fwd, self.pool = _fwd(), pool
        self.b, self.nh, self.nkv, self.total, self.dim, self.block = batch, heads, kv_heads, length_total, dim, block
        self.splits, self.scale, self.tile_mn = splits, scale, tile_mn
        self.cuq = torch.arange(2 * batch + 1, device=device, dtype=torch.int32) * block
        self.used = torch.tensor([length_total - block, length_total] * batch, device=device, dtype=torch.int32)
        self.cuk, self.alloc = None, None
        self.y = torch.empty((batch * 2 * block, heads, dim), device=device, dtype=dtype)

    def _bind(self, alloc):
        starts = [r * self.nkv * alloc for r in range(self.b) for _ in range(2)]
        self.cuk = torch.tensor(starts + [starts[-1] + alloc], device=self.cuq.device, dtype=torch.int32)
        self.alloc = alloc

    def __call__(self, q, k, v):
        alloc = k.shape[1]
        if self.alloc != alloc:                                    # first (eager) call only
            self._bind(alloc)
        assert k.stride(1) == self.dim and v.stride(1) == self.dim and k.stride(0) == v.stride(0) == alloc * self.dim
        size = ((self.b - 1) * self.nkv * alloc + alloc, self.nkv, self.dim)
        strides = (self.dim, alloc * self.dim, 1)
        ks, vs = (x.as_strided(size, strides, x.storage_offset()) for x in (k, v))
        with self.pool:
            self.fwd(q.reshape(-1, self.nh, self.dim), ks, vs, cu_seqlens_q=self.cuq, cu_seqlens_k=self.cuk,
                     seqused_k=self.used, max_seqlen_q=self.block, max_seqlen_k=self.total, softmax_scale=self.scale,
                     causal=False, num_splits=self.splits, out=self.y, tile_mn=self.tile_mn)
        return self.y.view(self.b, 2 * self.block, self.nh, self.dim)


# ================================================================================================ GQA-packed merge
@triton.jit(do_not_specialize=["S", "OP", "OR", "OH", "LP", "LH", "LR", "QH", "QR", "KH", "KT", "VH", "VT", "YR",
                               "YH", "SCALE"])
def _gqa_step0_merge(Out, Lse, Q, KSelf, VSelf, Y, S, OP, OR, OH, LP, LH, LR, QH, QR, KH, KT, VH, VT, YR, YH, SCALE,
                     GROUP: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr):
    """Per KV head: the ``GROUP * BLK`` Step 0 rows (rows ``BLK..2 BLK - 1`` of ``GROUP`` query heads), prefix pieces
    merged by LSE plus exact attention over the block's own ``BLK`` keys, loaded once."""
    kvh = tl.program_id(0)
    j = tl.arange(0, GROUP * BLK)
    head, row = kvh * GROUP + j // BLK, BLK + j % BLK
    dim = tl.arange(0, D)
    kk = tl.arange(0, BLK)
    q = tl.load(Q + (head.to(tl.int64) * QH + row * QR)[:, None] + dim[None, :])
    ks = tl.load(KSelf + kvh.to(tl.int64) * KH + kk[:, None] * KT + dim[None, :])
    vs = tl.load(VSelf + kvh.to(tl.int64) * VH + kk[:, None] * VT + dim[None, :])
    logits = tl.dot(q, tl.trans(ks)) * SCALE
    m = tl.max(logits, axis=1)
    for s in range(S):
        m = tl.maximum(m, tl.load(Lse + s.to(tl.int64) * LP + head * LH + row * LR))
    w = tl.exp(logits - m[:, None])
    total = tl.sum(w, axis=1)
    acc = tl.dot(w.to(vs.dtype), vs, out_dtype=tl.float32)
    for s in range(S):
        a = tl.exp(tl.load(Lse + s.to(tl.int64) * LP + head * LH + row * LR) - m)
        o = tl.load(Out + s.to(tl.int64) * OP + (row.to(tl.int64) * OR + head * OH)[:, None] + dim[None, :])
        acc += a[:, None] * o.to(tl.float32)
        total += a
    tl.store(Y + (row.to(tl.int64) * YR + head * YH)[:, None] + dim[None, :], (acc / total[:, None]).to(Y.dtype.element_ty))


class GqaMergeFused:
    """Gate 2H fused attention with the merge confined to the Step 0 rows and packed per KV head. One KV piece only:
    FA4's own output already holds the Commit rows. ``q [U, 2 * block, D]`` -> ``[2 * block, U, D]``."""

    def __init__(self, units, kv_units, length_total, scale, device, *, block=32, dim=128, dtype=torch.bfloat16):
        self.fwd = _fwd()
        self.units, self.kv_units, self.group, self.block = units, kv_units, units // kv_units, block
        self.dim, self.scale, self.total, self.length_c = dim, scale, length_total, length_total - block
        self.y = torch.empty((1, 2 * block, units, dim), device=device, dtype=dtype)
        self.lse = torch.empty((1, units, 2 * block), device=device, dtype=torch.float32)

    def __call__(self, q, k, v):
        c, t = self.length_c, self.total
        self.fwd(q.transpose(0, 1)[None], k[:, :c].transpose(0, 1)[None], v[:, :c].transpose(0, 1)[None],
                 softmax_scale=self.scale, causal=False, out=self.y, lse=self.lse, return_lse=True)
        ks, vs, y, lse = k[:, c:t], v[:, c:t], self.y, self.lse
        _gqa_step0_merge[(self.kv_units,)](
            y, lse, q, ks, vs, y, 1, 0, y.stride(1), y.stride(2), 0, lse.stride(1), lse.stride(2), q.stride(0),
            q.stride(1), ks.stride(0), ks.stride(1), vs.stride(0), vs.stride(1), y.stride(1), y.stride(2),
            float(self.scale), self.group, self.dim, self.block, num_warps=8)
        return y[0]


# ================================================================================================ fused KV store
@triton.jit(do_not_specialize=["P0", "KB", "KR", "KH", "VB", "VR", "VH", "CH", "CT", "OH", "OT", "CS"])
def _kv_store(KNew, VNew, K, V, Chan, F8, P0, KB, KR, KH, VB, VR, VH, CH, CT, OH, OT, CS,
              NKV: tl.constexpr, ROWS: tl.constexpr, QROWS: tl.constexpr, D: tl.constexpr):
    """Per KV head: ``KNew / VNew [B, ROWS, NKV, D]`` -> cache rows ``[P0, P0 + ROWS)``; rows ``[0, QROWS)`` are also
    quantized with the fixed channel scales (same arithmetic as ``gate1_10_kernels._fp8_commit``)."""
    pid = tl.program_id(0)
    row, dim = tl.arange(0, ROWS), tl.arange(0, D)
    off_k = (pid // NKV).to(tl.int64) * KB + (pid % NKV) * KH + row[:, None] * KR + dim[None, :]
    off_v = (pid // NKV).to(tl.int64) * VB + (pid % NKV) * VH + row[:, None] * VR + dim[None, :]
    dst = pid.to(tl.int64) * CH + (P0 + row)[:, None] * CT + dim[None, :]
    k = tl.load(KNew + off_k)
    tl.store(K + dst, k)
    tl.store(V + dst, tl.load(VNew + off_v))
    if QROWS > 0:
        sc = tl.load(Chan + pid * CS + dim)
        x = tl.minimum(tl.maximum(tl.math.div_rn(k.to(tl.float32), sc[None, :]), -448.), 448.)
        tl.store(F8 + pid.to(tl.int64) * OH + (P0 + row)[:, None] * OT + dim[None, :], x.to(F8.dtype.element_ty),
                 (row < QROWS)[:, None])


def kv_store(k_new, v_new, K, V, p0, f8=None, commit_rows=0):
    """Write ``k_new / v_new [B, rows, NKV, D]`` at token ``p0``; the first ``commit_rows`` rows also go to ``f8``."""
    b, rows, nkv, d = k_new.shape
    assert k_new.stride(3) == v_new.stride(3) == 1 and v_new.shape == k_new.shape and K.stride() == V.stride()
    if f8 is None:
        chan, buf, oh, ot, cs, commit_rows = K, K, 0, 0, 0, 0
    else:
        chan, buf, oh, ot, cs = f8.chan, f8.buf, f8.buf.stride(0), f8.buf.stride(1), f8.chan.stride(0)
    _kv_store[(b * nkv,)](k_new, v_new, K, V, chan, buf, p0, k_new.stride(0), k_new.stride(1), k_new.stride(2),
                          v_new.stride(0), v_new.stride(1), v_new.stride(2), K.stride(0), K.stride(1), oh, ot, cs, nkv, rows, commit_rows, d, num_warps=4)


# ================================================================================================ references
def fused_reference(q, k, v, length_total, scale, block=32):
    """FP32 block-causal reference in the model layout (one KV head at a time to bound memory)."""
    b, rows, nh, d = q.shape
    nkv = k.shape[0] // b
    g, out = nh // nkv, torch.empty((b, rows, nh, d), device=q.device, dtype=torch.float32)
    for r in range(b):
        for h in range(nkv):
            kk, vv = k[r * nkv + h, :length_total].float(), v[r * nkv + h, :length_total].float()
            s = torch.einsum("rhd,ld->rhl", q[r, :, h * g:(h + 1) * g].float(), kk) * scale
            s[:rows - block, :, length_total - block:] = -math.inf
            out[r, :, h * g:(h + 1) * g] = torch.softmax(s, -1) @ vv
    return out
