"""Crossing a block boundary without a wasted dense pass.

Committing block ``c`` and running step 0 of block ``c+1`` both read the whole prefix. :class:`FusedAttention` serves both in
one 2-block pass with a block-causal mask: rows of block ``c`` read keys ``[0, L)``, rows of block ``c+1`` read
``[0, L + block)``. The result equals two separate passes. Three interchangeable kernels cover different batch sizes:

* :class:`NativeFused`: one FA4 call whose two entries per request share the KV memory and differ only in visible length.
* :class:`GqaMergeFused`: one FA4 pass over the prefix plus one merge kernel per KV head for block ``c+1``'s own keys.
* :class:`SplitFused`: the same with the prefix split into parallel chunks, for few KV heads.

For long blocks, where one block already saturates the GPU, :func:`carry_tiles` transfers the previous block's selection
instead. :func:`store_keys_values` writes new keys, values and the FP8 key copy in one launch.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import fa4_backend
from .fp8_discovery import FP8KeyStore
from .sparse_attention import merge_groups


def carry_tiles(previous: torch.Tensor, previous_prefix: int, prefix: int, tiles: int) -> torch.Tensor:
    """Selection of block ``c`` carried into step 0 of block ``c+1``.

    Args:
        previous: ``[units, *]`` keep map of block ``c``, whose first ``previous_prefix`` tiles were optional.
        previous_prefix, prefix: Prefix tiles of block ``c`` and of block ``c+1``.
        tiles: Tiles visible to block ``c+1``.

    Old choices are copied. Tiles committed since then have not been judged yet, so they are kept, as are the tiles of the
    active block.
    """
    keep = torch.ones((previous.shape[0], tiles), dtype=torch.bool, device=previous.device)
    shared = min(previous_prefix, prefix)
    keep[:, :shared] = previous[:, :shared]
    return keep


# ------------------------------------------------------------------------------------------------- dense attention
def _chunks(length: int, splits: int) -> list[int]:
    """Boundaries of ``splits`` nearly equal chunks of ``length`` keys, aligned to 128."""
    size = -(-(-(-length // splits)) // 128) * 128
    bounds = [min(i * size, length) for i in range(splits + 1)]
    return bounds[:1 + sum(b > a for a, b in zip(bounds, bounds[1:]))]


def default_splits(kv_heads: int) -> int:
    """Prefix chunks that keep an H100 busy with ``kv_heads`` KV heads and short blocks (measured)."""
    return max(1, min(16, 64 // kv_heads))


class DenseAttention:
    """Exact dense attention for short blocks. ``q [units, rows, D]``, ``k, v [kv_heads, length, D]`` ->
    ``[rows, units, D]``. The prefix is split into chunks that run in parallel and are merged by log-sum-exp."""

    def __init__(self, units: int, kv_heads: int, length: int, scale: float, device, *, splits: int | None = None,
                 rows: int = 32, dim: int = 128, dtype=torch.bfloat16):
        self.units, self.length, self.scale, self.rows, self.dim = units, length, scale, rows, dim
        bounds = _chunks(length, default_splits(kv_heads) if splits is None else splits)
        self.pieces = len(bounds) - 1
        self.k_offsets = torch.tensor(bounds, device=device, dtype=torch.int32)
        self.q_offsets = torch.arange(self.pieces + 1, device=device, dtype=torch.int32) * rows
        self.longest = max(b - a for a, b in zip(bounds, bounds[1:]))
        self.repeated = torch.empty(self.pieces, rows, units, dim, device=device, dtype=dtype)
        self.y = torch.empty((rows, units, dim), device=device, dtype=dtype)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        k, v = k[:, :self.length], v[:, :self.length]
        if not q.is_cuda:
            return self.y.copy_(fa4_backend.attention_reference(q, k, v, self.scale)[0].transpose(0, 1))
        fa4 = fa4_backend.load().forward
        qs, ks, vs = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        if self.pieces == 1:
            return fa4(qs[None], ks[None], vs[None], softmax_scale=self.scale, causal=False)[0][0]
        self.repeated.copy_(qs.expand(self.pieces, -1, -1, -1))
        out, lse, *_ = fa4(self.repeated.view(-1, self.units, self.dim), ks, vs, cu_seqlens_q=self.q_offsets,
                           cu_seqlens_k=self.k_offsets, max_seqlen_q=self.rows, max_seqlen_k=self.longest,
                           softmax_scale=self.scale, causal=False, return_lse=True, num_splits=1)
        r = self.rows
        return merge_groups(out, lse, self.y, splits=self.pieces, units=self.units, rows=r,
                            out_strides=(r * out.stride(0), out.stride(0), out.stride(1)),
                            lse_strides=(r * lse.stride(1), lse.stride(0), lse.stride(1)))


class NativeDense:
    """One FA4 call in the model's layout: ``q [batch, rows, heads, D]``, ``k, v [batch * kv_heads, capacity, D]`` ->
    ``[batch, rows, heads, D]``. Best once 64 or more KV heads share the GPU."""

    def __init__(self, batch: int, heads: int, kv_heads: int, length: int, scale: float, device, *, splits: int = 1,
                 rows: int = 32, dim: int = 128, tile_mn=None, pool=None, dtype=torch.bfloat16):
        self.batch, self.heads, self.kv_heads, self.length, self.dim = batch, heads, kv_heads, length, dim
        self.splits, self.scale, self.tile_mn = splits, scale, tile_mn
        self.pool = pool or (fa4_backend.BufferPool() if torch.device(device).type == "cuda" else None)
        self.y = torch.empty((batch, rows, heads, dim), device=device, dtype=dtype)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ks, vs = (x.view(self.batch, self.kv_heads, x.shape[1], self.dim).transpose(1, 2)[:, :self.length]
                  for x in (k, v))
        if not q.is_cuda:
            return self.y.copy_(_model_layout_reference(q, k, v, self.length, self.scale))
        with self.pool:
            fa4_backend.load().forward(q, ks, vs, softmax_scale=self.scale, causal=False, num_splits=self.splits,
                                       out=self.y, tile_mn=self.tile_mn)
        return self.y


def _model_layout_reference(q, k, v, length, scale, visible=None):
    batch, rows, heads, dim = q.shape
    out, _ = fa4_backend.attention_reference(q.transpose(1, 2).reshape(batch * heads, rows, dim), k[:, :length],
                                             v[:, :length], scale, visible=visible)
    return out.view(batch, heads, rows, dim).transpose(1, 2)


# -------------------------------------------------------------------------------------- fused commit + step 0 attention
def fused_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, block: int = 32) -> torch.Tensor:
    """FP32 block-causal attention: ``q [units, 2 * block, D]`` over ``k, v [kv_heads, L + block, D]``, returned as
    ``[2 * block, units, D]``. The first ``block`` rows read ``L`` keys, the others ``L + block``."""
    total = k.shape[1]
    visible = torch.tensor([total - block] * block + [total] * block, device=q.device)
    return fa4_backend.attention_reference(q, k, v, scale, visible=visible)[0].transpose(0, 1).contiguous()


class NativeFused:
    """Block-causal fused attention in one FA4 launch, model layout.

    FA4 receives two entries per request that point at the same KV memory. The commit rows may use ``L`` keys and the step-0
    rows ``L + block``, which is exactly the block-causal mask. ``q [batch, 2 * block, heads, D]``,
    ``k, v [batch * kv_heads, capacity, D]`` -> ``[batch, 2 * block, heads, D]``.
    """

    def __init__(self, batch: int, heads: int, kv_heads: int, total: int, scale: float, device, *, splits: int = 1,
                 block: int = 32, dim: int = 128, tile_mn=None, pool=None, dtype=torch.bfloat16):
        self.batch, self.heads, self.kv_heads, self.total = batch, heads, kv_heads, total
        self.block, self.dim, self.splits, self.scale, self.tile_mn = block, dim, splits, scale, tile_mn
        self.pool = pool or (fa4_backend.BufferPool() if torch.device(device).type == "cuda" else None)
        self.q_offsets = torch.arange(2 * batch + 1, device=device, dtype=torch.int32) * block
        self.visible = torch.tensor([total - block, total] * batch, device=device, dtype=torch.int32)
        self.k_offsets, self.capacity = None, None
        self.y = torch.empty((batch * 2 * block, heads, dim), device=device, dtype=dtype)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, h, d, capacity = self.batch, self.kv_heads, self.dim, k.shape[1]
        if not q.is_cuda:
            visible = self.visible[:2].repeat_interleave(self.block)
            out = _model_layout_reference(q, k, v, self.total, self.scale, visible)
            return self.y.view(b, 2 * self.block, self.heads, d).copy_(out)
        if self.capacity != capacity:                                                       # first (uncaptured) call
            starts = [r * h * capacity for r in range(b) for _ in range(2)]
            self.k_offsets = torch.tensor(starts + [starts[-1] + capacity], device=q.device, dtype=torch.int32)
            self.capacity = capacity
        if k.stride() != (capacity * d, d, 1) or v.stride() != k.stride():
            raise ValueError("NativeFused needs a contiguous [batch * kv_heads, capacity, D] cache")
        ks, vs = (x.as_strided(((b - 1) * h * capacity + capacity, h, d), (d, capacity * d, 1), x.storage_offset())
                  for x in (k, v))
        with self.pool:
            fa4_backend.load().forward(
                q.reshape(-1, self.heads, d), ks, vs, cu_seqlens_q=self.q_offsets, cu_seqlens_k=self.k_offsets,
                seqused_k=self.visible, max_seqlen_q=self.block, max_seqlen_k=self.total, softmax_scale=self.scale,
                causal=False, num_splits=self.splits, out=self.y, tile_mn=self.tile_mn)
        return self.y.view(b, 2 * self.block, self.heads, d)


@triton.jit(do_not_specialize=["S", "OP", "OR", "OH", "LP", "LH", "LR", "QH", "QR", "KH", "KT", "VH", "VT", "YR",
                               "YH", "SCALE"])
def _merge_step0_gqa(Out, Lse, Q, KSelf, VSelf, Y, S, OP, OR, OH, LP, LH, LR, QH, QR, KH, KT, VH, VT, YR, YH, SCALE,
                     GROUP: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr):
    """Per KV head: all step-0 rows of its query heads; merges the prefix result with exact attention over the
    block's own keys, which are loaded once."""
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
    """Fused attention as one FA4 pass over the shared prefix plus a merge confined to the step-0 rows, packed per KV head.
    ``q [units, 2 * block, D]``, ``k, v [kv_heads, L + block, D]`` -> ``[2 * block, units, D]``."""

    def __init__(self, units: int, kv_heads: int, total: int, scale: float, device, *, block: int = 32, dim: int = 128,
                 dtype=torch.bfloat16):
        self.kv_heads, self.group, self.block, self.dim = kv_heads, units // kv_heads, block, dim
        self.scale, self.total, self.prefix = scale, total, total - block
        self.y = torch.empty((1, 2 * block, units, dim), device=device, dtype=dtype)
        self.lse = torch.empty((1, units, 2 * block), device=device, dtype=torch.float32)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        c, t, y, lse = self.prefix, self.total, self.y, self.lse
        if not q.is_cuda:
            return y[0].copy_(fused_reference(q, k[:, :t], v[:, :t], self.scale, self.block))
        fa4_backend.load().forward(q.transpose(0, 1)[None], k[:, :c].transpose(0, 1)[None],
                                   v[:, :c].transpose(0, 1)[None], softmax_scale=self.scale, causal=False, out=y, lse=lse,
                                   return_lse=True)
        ks, vs = k[:, c:t], v[:, c:t]
        _merge_step0_gqa[(self.kv_heads,)](
            y, lse, q, ks, vs, y, 1, 0, y.stride(1), y.stride(2), 0, lse.stride(1), lse.stride(2), q.stride(0),
            q.stride(1), ks.stride(0), ks.stride(1), vs.stride(0), vs.stride(1), y.stride(1), y.stride(2),
            float(self.scale), self.group, self.dim, self.block, num_warps=8)
        return y[0]


@triton.jit(do_not_specialize=["S", "H", "OP", "OR", "OH", "LP", "LH", "LR",
                               "QH", "QR", "KH", "KT", "VH", "VT", "YB", "YR", "YH", "SCALE"])
def _merge_fused(Out, Lse, Q, KSelf, VSelf, Y, S, H, OP, OR, OH, LP, LH, LR,
                 QH, QR, KH, KT, VH, VT, YB, YR, YH, SCALE,
                 GROUP: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr, BR: tl.constexpr):
    """Merge ``S`` prefix chunks for ``2 * BLK`` rows. The first ``BLK`` rows (commit) stop there; the others (step
    0) also attend to their own ``BLK`` keys."""
    unit = tl.program_id(0)
    row_blk = tl.program_id(1)
    row = row_blk * BR + tl.arange(0, BR)
    is_step0 = row_blk * BR >= BLK
    dim = tl.arange(0, D)
    m = tl.full((BR,), -float("inf"), tl.float32)
    for s in range(S):
        piece = s.to(tl.int64)
        m = tl.maximum(m, tl.load(Lse + piece * LP + unit * LH + row * LR))
    shift = tl.where(m == -float("inf"), 0., m)
    acc = tl.zeros((BR, D), tl.float32)
    total = tl.zeros((BR,), tl.float32)
    for s in range(S):
        piece = s.to(tl.int64)
        w = tl.exp(tl.load(Lse + piece * LP + unit * LH + row * LR) - shift)
        o = tl.load(Out + piece * OP + row[:, None] * OR + unit * OH + dim[None, :])
        acc += tl.where(w[:, None] > 0., w[:, None] * o.to(tl.float32), 0.)
        total += w
    if is_step0:
        hk = (unit // GROUP).to(tl.int64)
        q_row = tl.load(Q + unit.to(tl.int64) * QH + row[:, None] * QR + dim[None, :])
        kk = tl.arange(0, BLK)
        k_self = tl.load(KSelf + hk * KH + kk[:, None] * KT + dim[None, :])
        v_self = tl.load(VSelf + hk * VH + kk[:, None] * VT + dim[None, :])
        logits = tl.dot(q_row, tl.trans(k_self)) * SCALE
        m_self = tl.max(logits, axis=1)
        m_new = tl.maximum(shift, m_self)
        # rescale prefix accumulators to m_new
        scale_pre = tl.exp(shift - m_new)
        acc = acc * scale_pre[:, None]
        total = total * scale_pre
        w_self = tl.exp(logits - m_new[:, None])
        acc += tl.dot(w_self.to(v_self.dtype), v_self)
        total += tl.sum(w_self, axis=1)
    value = acc / tl.where(total > 0., total, 1.)[:, None]
    tl.store(Y + row[:, None] * YR + unit * YH + dim[None, :], value)


class SplitFused:
    """Fused attention with the shared prefix split into parallel chunks; the fastest form for fewer than 64 KV heads.
    Same shapes as :class:`GqaMergeFused`."""

    def __init__(self, units: int, kv_heads: int, total: int, scale: float, device, *, splits: int | None = None,
                 block: int = 32, dim: int = 128, dtype=torch.bfloat16):
        self.units, self.group, self.block, self.rows, self.dim = units, units // kv_heads, block, 2 * block, dim
        self.scale, self.total, self.prefix = scale, total, total - block
        bounds = _chunks(self.prefix, default_splits(kv_heads) if splits is None else splits)
        self.pieces = len(bounds) - 1
        self.k_offsets = torch.tensor(bounds, device=device, dtype=torch.int32)
        self.q_offsets = torch.arange(self.pieces + 1, device=device, dtype=torch.int32) * self.rows
        self.longest = max(b - a for a, b in zip(bounds, bounds[1:]))
        self.repeated = torch.empty((self.pieces, self.rows, units, dim), device=device, dtype=dtype)
        self.y = torch.empty((self.rows, units, dim), device=device, dtype=dtype)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        c, t, r = self.prefix, self.total, self.rows
        if not q.is_cuda:
            return self.y.copy_(fused_reference(q, k[:, :t], v[:, :t], self.scale, self.block))
        fa4 = fa4_backend.load().forward
        qs, ks, vs = q.transpose(0, 1), k[:, :c].transpose(0, 1), v[:, :c].transpose(0, 1)
        if self.pieces == 1:
            out, lse, *_ = fa4(qs[None], ks[None], vs[None], softmax_scale=self.scale, causal=False, return_lse=True)
            strides = (*out.stride()[:3], *lse.stride())
        else:
            self.repeated.copy_(qs.expand(self.pieces, -1, -1, -1))
            out, lse, *_ = fa4(self.repeated.view(-1, self.units, self.dim), ks, vs, cu_seqlens_q=self.q_offsets,
                               cu_seqlens_k=self.k_offsets, max_seqlen_q=r, max_seqlen_k=self.longest,
                               softmax_scale=self.scale, causal=False, return_lse=True, num_splits=1)
            strides = (r * out.stride(0), out.stride(0), out.stride(1), r * lse.stride(1), lse.stride(0), lse.stride(1))
        kb, vb, y = k[:, c:t], v[:, c:t], self.y
        _merge_fused[(self.units, r // 16)](
            out, lse, q, kb, vb, y, self.pieces, self.units, *strides, q.stride(0), q.stride(1), kb.stride(0),
            kb.stride(1), vb.stride(0), vb.stride(1), 0, y.stride(0), y.stride(1), float(self.scale), self.group,
            self.dim, self.block, 16, num_warps=4)
        return y


class _HeadLayout:
    """Runs a ``[units, rows, D] -> [rows, units, D]`` attention in the model layout."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, q, k, v):
        b, rows, heads, d = q.shape
        out = self.inner(q.permute(0, 2, 1, 3).reshape(b * heads, rows, d), k, v)
        return out.reshape(rows, b, heads, d).transpose(0, 1)


NATIVE_TILE = (128, 160)
"""FA4 tile size of the native kernels; fastest on H100 for 32-row blocks (measured)."""


def make_dense(batch, heads, kv_heads, length, scale, device, *, dim=128, block=32, pool=None, dtype=torch.bfloat16):
    """The fastest dense attention for this shape, in the model layout ``[batch, rows, heads, D]``."""
    if batch * kv_heads >= 64:
        return NativeDense(batch, heads, kv_heads, length, scale, device, rows=block, dim=dim, pool=pool,
                           tile_mn=NATIVE_TILE, dtype=dtype)
    return _HeadLayout(DenseAttention(batch * heads, batch * kv_heads, length, scale, device, rows=block, dim=dim,
                                      dtype=dtype))


def make_fused(batch, heads, kv_heads, total, scale, device, *, dim=128, block=32, pool=None, dtype=torch.bfloat16):
    """The fastest fused attention for this shape, in the model layout ``[batch, 2 * block, heads, D]``."""
    if batch * kv_heads >= 64:
        return NativeFused(batch, heads, kv_heads, total, scale, device, block=block, dim=dim, pool=pool,
                           tile_mn=NATIVE_TILE, dtype=dtype)
    return _HeadLayout(SplitFused(batch * heads, batch * kv_heads, total, scale, device, block=block, dim=dim,
                                  dtype=dtype))


# ------------------------------------------------------------------------------------------------ cache and FP8 update
@triton.jit(do_not_specialize=["P0", "KB", "KR", "KH", "VB", "VR", "VH", "CH", "CT", "OH", "OT", "CS"])
def _store_keys_values(KNew, VNew, K, V, Chan, F8, P0, KB, KR, KH, VB, VR, VH, CH, CT, OH, OT, CS,
                       NKV: tl.constexpr, ROWS: tl.constexpr, QROWS: tl.constexpr, D: tl.constexpr):
    """Per KV head: copy new keys and values into the cache; rows ``[0, QROWS)`` are also quantized to FP8."""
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


def store_keys_values(k_new: torch.Tensor, v_new: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: int,
                      keys8: FP8KeyStore | None = None, commit_rows: int = 0) -> None:
    """Write ``k_new, v_new [batch, rows, kv_heads, D]`` at token ``start`` of ``k, v [batch * kv_heads, capacity, D]``.

    The first ``commit_rows`` rows are final, so their keys also go to ``keys8`` with its existing channel scales. The caller
    advances ``keys8.filled``.
    """
    batch, rows, kv_heads, dim = k_new.shape
    if k.stride() != v.stride() or k_new.stride(3) != 1 or v_new.stride(3) != 1:
        raise ValueError("unsupported cache or key/value layout")
    commit_rows = commit_rows if keys8 is not None else 0
    if not k.is_cuda:
        flat = [x.permute(0, 2, 1, 3).reshape(batch * kv_heads, rows, dim) for x in (k_new, v_new)]
        k[:, start:start + rows], v[:, start:start + rows] = flat[0], flat[1]
        if commit_rows:
            scaled = (flat[0][:, :commit_rows].float() / keys8.scale[:, None, :]).clamp(-448., 448.)
            keys8.buf[:, start:start + commit_rows] = scaled.to(torch.float8_e4m3fn)
        return
    if commit_rows:
        scale, buf, strides = keys8.scale, keys8.buf, (*keys8.buf.stride()[:2], keys8.scale.stride(0))
    else:
        scale, buf, strides = k, k, (0, 0, 0)
    _store_keys_values[(batch * kv_heads,)](k_new, v_new, k, v, scale, buf, start, *k_new.stride()[:3],
                                            *v_new.stride()[:3], *k.stride()[:2], *strides, kv_heads, rows, commit_rows,
                                            dim, num_warps=4)
