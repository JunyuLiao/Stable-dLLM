"""Value-free tile discovery from an 8-bit copy of the keys.

Tile selection only needs to know how much attention each row pays to each 64-key tile, and that depends on queries and
keys alone. :class:`FP8KeyStore` therefore keeps an FP8 (e4m3) copy of the committed keys, with one scale per channel. The
discovery kernels scan this copy with Hopper's FP8 matrix instructions and return the log-sum-exp of every tile for every
row, reading one byte per key channel and no values. Tiles that touch the active block are scored from the exact BF16 keys.

FP8 decides only *which* tiles are read. Attention outputs always come from the original keys and values.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .config import KV_TILE, tile_count

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
FP8_MAX = 448.0


# ------------------------------------------------------------------------------------------------------- FP8 key store
@triton.jit(do_not_specialize=["S0", "S1", "KS0", "KS1", "KS2", "PS", "OH", "OT", "CS"])
def _quantize_keys(K, Table, Chan, Out, S0, S1, KS0, KS1, KS2, PS, OH, OT, CS,
                D: tl.constexpr, BD: tl.constexpr, PAGED: tl.constexpr):
    """Divide keys ``[S0, S1)`` by their channel scales and store them as FP8 e4m3 (saturating)."""
    kvh = tl.program_id(0)
    tok = S0 + tl.program_id(1) * 64 + tl.arange(0, 64)
    live = tok < S1
    if PAGED:
        page = tl.load(Table + tok // PS, live, 0)
        base = page.to(tl.int64) * KS0 + kvh * KS1 + (tok % PS).to(tl.int64) * KS2
    else:
        base = kvh.to(tl.int64) * KS1 + tok.to(tl.int64) * KS2
    for c in tl.static_range(D // BD):
        dim = c * BD + tl.arange(0, BD)
        k = tl.load(K + base[:, None] + dim[None, :], live[:, None], 0.).to(tl.float32)
        sc = tl.load(Chan + kvh * CS + dim)
        v = tl.minimum(tl.maximum(tl.math.div_rn(k, sc[None, :]), -448.), 448.)
        tl.store(Out + kvh.to(tl.int64) * OH + tok.to(tl.int64)[:, None] * OT + dim[None, :],
                 v.to(Out.dtype.element_ty), live[:, None])


class FP8KeyStore:
    """FP8 e4m3 copy ``[kv_heads, capacity, D]`` of the committed keys.

    Channel scales are fixed by the first :meth:`extend` (the prompt), so later blocks are appended without touching the
    existing copy. Keys may be contiguous ``[kv_heads, length, D]`` or paged ``[pages, kv_heads, page_size, >= D]`` with a
    page table.
    """

    def __init__(self, kv_heads: int, capacity: int, dim: int, device):
        self.buf = torch.empty((kv_heads, capacity, dim), dtype=torch.float8_e4m3fn, device=device)
        self.scale = torch.empty((kv_heads, dim), dtype=torch.float32, device=device)
        self.filled = 0

    def reset(self) -> None:
        """Forget the current request."""
        self.filled = 0

    def _keys(self, k, upto, table):
        if table is None:
            return k[:, :upto]
        page = k.shape[2]
        pages = table[:(upto + page - 1) // page].long()
        return k[pages, :, :, :self.buf.shape[2]].transpose(0, 1).flatten(1, 2)[:, :upto]

    def extend(self, k: torch.Tensor, upto: int, table: torch.Tensor | None = None) -> "FP8KeyStore":
        """Quantize keys ``[filled, upto)``."""
        if upto <= self.filled:
            return self
        if upto > self.buf.shape[1]:
            raise ValueError("FP8 key store is too small")
        if self.filled == 0:
            self.scale.copy_((self._keys(k, upto, table).float().abs().amax(1) / FP8_MAX).clamp_min(1e-8))
        if not k.is_cuda:
            new = self._keys(k, upto, table)[:, self.filled:].float() / self.scale[:, None, :]
            self.buf[:, self.filled:upto] = new.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        else:
            kv, _, dim = self.buf.shape
            source = ((k, k, 0, k.stride(0), k.stride(1), 1, False) if table is None else
                      (k, table, k.stride(0), k.stride(1), k.stride(2), k.shape[2], True))
            tensor, pages, s0, s1, s2, page, paged = source
            _quantize_keys[(kv, triton.cdiv(upto - self.filled, 64))](
                tensor, pages, self.scale, self.buf, self.filled, upto, s0, s1, s2, page, self.buf.stride(0),
                self.buf.stride(1), self.scale.stride(0), dim, min(dim, 128), paged, num_warps=4)
        self.filled = upto
        return self


# --------------------------------------------------------------------------------------------------- discovery kernels
@triton.jit
def _log2(s):
    return tl.inline_asm_elementwise("lg2.approx.ftz.f32 $0, $1;", "=f,f", [s], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit(do_not_specialize=["L", "M0", "T", "TPP", "NCH", "SCALE2"])
def _discover_contiguous(Q, K, K8, Chan, Out, Scr, L, M0, T, TPP, NCH, QH, QR, KH, KT, K8H, K8T, CS, OH, SCALE2,
                         GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, TPI: tl.constexpr):
    """One program per (KV head, chunk of tiles): quantize the 128 query rows, score FP8 tiles, and reduce each
    tile to its log-sum-exp. The last chunk scores the mandatory tiles from BF16 keys."""
    kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    obase = head.to(tl.int64) * OH + row
    if chunk == NCH:
        kb = K + kvh.to(tl.int64) * KH
        for t in tl.range(M0, T, num_stages=1):
            keys = t * 64 + tl.arange(0, 64)
            valid = keys < L
            k = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
            d = tl.where(valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
            m = tl.max(d, 1)
            ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
            v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
            tl.store(Out + obase + t * R, v * 0.6931471805599453)
    else:
        qs = q.to(tl.float32) * tl.load(Chan + kvh * CS + dim)[None, :]
        s = tl.maximum(tl.max(tl.abs(qs), 1), 1e-30) / 448.
        sp = Scr + kvh.to(tl.int64) * (GROUP * R * D) + rows[:, None] * D + dim[None, :]
        tl.store(sp, tl.minimum(tl.maximum(tl.math.div_rn(qs, s[:, None]), -448.), 448.).to(K8.dtype.element_ty))
        tl.debug_barrier()
        q8 = tl.load(sp)
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            k8 = tl.load(k8b + keys.to(tl.int64)[:, None] * K8T + dim[None, :], (keys < stop * 64)[:, None], 0.)
            sc = tl.reshape(tl.dot(q8, tl.trans(k8)), [GROUP * R, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]
            x = sc * rsc[:, None, None] - m[:, :, None]
            v = m + _log2(tl.sum(tl.math.exp2(x), 2))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * R, v * 0.6931471805599453, (tid < stop)[None, :])


@triton.jit(do_not_specialize=["N", "L", "M0", "T", "TPP", "NCH", "QB", "SCALE2"])
def _discover_paged(Q, K, Table, K8, Chan, Out, Scr, N, L, M0, T, TPP, NCH, QB, QH, QR, KS0, KS1, KS2, PS, K8H, K8T, CS,
                    OU, OT, SCALE2, GROUP: tl.constexpr, R: tl.constexpr, TPI: tl.constexpr):
    """``_discover_contiguous`` for a paged cache with D = 512 and 128-row query blocks."""
    rb = tl.program_id(0)
    kvh = tl.program_id(1)
    chunk = tl.program_id(2)
    HB: tl.constexpr = 128 // R
    SUB: tl.constexpr = 128 // R
    hg = rb // (QB * SUB)
    rem = rb % (QB * SUB)
    qtile = rem // SUB
    sub = rem % SUB
    g = tl.arange(0, 128)
    row = sub * R + g % R
    tok = qtile * 128 + row
    head = kvh * GROUP + hg * HB + g // R
    rlive = tok < N
    qoff = head.to(tl.int64) * QH + tok.to(tl.int64) * QR
    obase = (head * QB + qtile).to(tl.int64) * OU + row
    c0 = tl.arange(0, 128)
    if chunk == NCH:
        for t in tl.range(M0, T, num_stages=1):
            keys = t * 64 + tl.arange(0, 64)
            kv = keys < L
            page = tl.load(Table + keys // PS, kv, 0)
            koff = page.to(tl.int64) * KS0 + kvh * KS1 + (keys % PS).to(tl.int64) * KS2
            acc = tl.zeros((128, 64), tl.float32)
            for c in tl.static_range(4):
                dc = c * 128 + c0
                qb = tl.load(Q + qoff[:, None] + dc[None, :], rlive[:, None], 0.)
                kb = tl.load(K + koff[:, None] + dc[None, :], kv[:, None], 0.)
                acc = tl.dot(qb, tl.trans(kb), acc)
            d = tl.where(kv[None, :] & rlive[:, None], acc, -float("inf"))
            m = tl.max(d, 1)
            ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
            v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
            tl.store(Out + obase + t * OT, v * 0.6931471805599453)
    else:
        cb = Chan + kvh * CS
        amax = tl.zeros((128,), tl.float32)
        for c in tl.static_range(4):
            x = tl.load(Q + qoff[:, None] + (c * 128 + c0)[None, :], rlive[:, None], 0.).to(tl.float32) \
                * tl.load(cb + c * 128 + c0)[None, :]
            amax = tl.maximum(amax, tl.max(tl.abs(x), 1))
        s = tl.maximum(amax, 1e-30) / 448.
        sp = Scr + (kvh * tl.num_programs(0) + rb).to(tl.int64) * (128 * 512) + g[:, None] * 512 + c0[None, :]
        for c in tl.static_range(4):
            x = tl.load(Q + qoff[:, None] + (c * 128 + c0)[None, :], rlive[:, None], 0.).to(tl.float32) \
                * tl.load(cb + c * 128 + c0)[None, :]
            tl.store(sp + c * 128,
                     tl.minimum(tl.maximum(tl.math.div_rn(x, s[:, None]), -448.), 448.).to(K8.dtype.element_ty))
        tl.debug_barrier()
        c512 = tl.arange(0, 512)
        q8 = tl.load(Scr + (kvh * tl.num_programs(0) + rb).to(tl.int64) * (128 * 512) + g[:, None] * 512
                     + c512[None, :])
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            live = (keys < stop * 64)[:, None]
            kp = k8b + keys.to(tl.int64)[:, None] * K8T + c512[None, :]
            sc = tl.dot(q8, tl.trans(tl.load(kp, live, 0.)))
            sc = tl.reshape(sc, [128, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]
            xt = sc * rsc[:, None, None] - m[:, :, None]
            v = m + _log2(tl.sum(tl.math.exp2(xt), 2))
            v = tl.where(rlive[:, None], v, -float("inf"))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * OT, v * 0.6931471805599453, (tid < stop)[None, :])


# Launch configurations measured on H100: tiles per program, tiles per WGMMA, warps, pipeline stages. They change speed
# only. The first row that covers (KV heads, tiles) is used.
_CONTIGUOUS_LAUNCH = (
    (4, 185, 4, 1, 8), (4, 1041, 8, 1, 8), (4, 1 << 30, 32, 1, 8),
    (8, 90, 8, 2, 8), (8, 181, 8, 2, 8), (8, 362, 8, 1, 8), (8, 724, 16, 1, 8),
    (16, 185, 32, 1, 8), (16, 1041, 32, 1, 8), (16, 1 << 30, 128, 1, 8),
    (32, 185, 64, 2, 8), (32, 1041, 64, 2, 8), (64, 1041, 128, 2, 8))
_CONTIGUOUS_DEFAULT = (64, 2, 4)


def _contiguous_launch(kv_heads, tiles):
    for max_kv, max_tiles, *cfg in _CONTIGUOUS_LAUNCH:
        if kv_heads <= max_kv and tiles <= max_tiles:
            return cfg
    return _CONTIGUOUS_DEFAULT


_STAGING: dict = {}


def _staging(device, size):
    """FP8 staging buffer for quantized queries (allocated once per size, reused inside CUDA graphs)."""
    key = (str(device), int(size))
    if key not in _STAGING:
        _STAGING[key] = torch.empty(int(size), dtype=torch.float8_e4m3fn, device=device)
    return _STAGING[key]


def discover_tiles(q: torch.Tensor, k: torch.Tensor, keys8: FP8KeyStore, scale: float, first_mandatory: int, length: int,
                   *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Log-sum-exp of every row over every tile, for a contiguous KV cache.

    Args:
        q: ``[units, rows, 128]`` BF16 queries (heads of all requests; 128 rows per KV head in total).
        k: ``[kv_heads, >= length, 128]`` BF16 keys.
        keys8: FP8 copy covering tiles ``[0, first_mandatory)``.
        scale: Softmax scale.
        first_mandatory: First tile that touches the active block; from here on scores are exact.
        length: Visible keys.
        out: Optional ``[units, tiles, rows]`` FP32 output buffer.

    Returns:
        ``[units, tiles, rows]`` natural-log values.
    """
    units, rows, dim = q.shape
    kv, tiles = k.shape[0], tile_count(length)
    group = units // kv
    if out is None:
        out = torch.empty((units, tiles, rows), device=q.device, dtype=torch.float32)
    if out.shape != (units, tiles, rows) or out.dtype != torch.float32 or not out.is_contiguous():
        raise ValueError("invalid output buffer")
    if keys8.filled < KV_TILE * first_mandatory:
        raise ValueError("the FP8 key store does not cover the prefix tiles")
    if not q.is_cuda:
        return out.copy_(discover_tiles_reference(q, k, keys8, scale, first_mandatory, length))
    if units != group * kv or group * rows != 128 or dim != 128:
        raise ValueError("the GPU kernel needs D = 128 and 128 query rows per KV head")
    per_program, per_step, warps = _contiguous_launch(kv, tiles)
    chunks = triton.cdiv(first_mandatory, per_program) if first_mandatory > 0 else 0
    k8, sc = keys8.buf, keys8.scale
    _discover_contiguous[(kv, chunks + 1)](
        q, k, k8, sc, out, _staging(q.device, kv * 128 * 128), length, first_mandatory, tiles, per_program, chunks,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k8.stride(0), k8.stride(1), sc.stride(0), out.stride(0),
        float(scale) * LOG2E, group, rows, 128, per_step, num_warps=warps, num_stages=3)
    return out


def discover_tiles_paged(q: torch.Tensor, cache: torch.Tensor, table: torch.Tensor, keys8: FP8KeyStore,
                         first_mandatory: int, length: int, *, scale: float = 1.0,
                         out: torch.Tensor | None = None) -> torch.Tensor:
    """:func:`discover_tiles` for a paged KV cache ``[pages, kv_heads, page_size, 2 * 512]`` (keys first).

    ``q`` is ``[heads, n, 512]``. Rows are grouped into blocks of 128, so the result is ``[heads * blocks, tiles, 128]``
    with ``-inf`` for rows past ``n``. ``out`` may have extra columns.
    """
    heads, n, dim = q.shape
    kv, blocks, tiles = cache.shape[1], (n + 127) // 128, tile_count(length)
    if out is None:
        out = torch.empty((heads * blocks, tiles, 128), device=q.device, dtype=torch.float32)
    if out.shape[0] != heads * blocks or out.shape[1] < tiles or out.shape[2] != 128 or out.stride(2) != 1:
        raise ValueError("invalid output buffer")
    if keys8.filled < KV_TILE * first_mandatory:
        raise ValueError("the FP8 key store does not cover the prefix tiles")
    if not q.is_cuda:
        out[:, :tiles].copy_(discover_tiles_paged_reference(q, cache, table, keys8, first_mandatory, length, scale))
        return out
    if dim != 512 or heads != 8 * kv:
        raise ValueError("the paged GPU kernel needs D = 512 and 8 query heads per KV head")
    per_program = 64 if tiles <= 1200 else 256
    chunks = triton.cdiv(first_mandatory, per_program) if first_mandatory > 0 else 0
    programs = 8 * blocks
    k8, sc = keys8.buf, keys8.scale
    _discover_paged[(programs, kv, chunks + 1)](
        q, cache, table, k8, sc, out, _staging(q.device, kv * programs * 128 * 512), n, length, first_mandatory, tiles,
        per_program, chunks, blocks, q.stride(0), q.stride(1), cache.stride(0), cache.stride(1), cache.stride(2),
        cache.shape[2], k8.stride(0), k8.stride(1), sc.stride(0), out.stride(0), out.stride(1), float(scale) * LOG2E,
        8, 128, 1, num_warps=8, num_stages=3)
    return out


def split_off_bos(log_mass: torch.Tensor, column: int, bos_logit: torch.Tensor) -> torch.Tensor:
    """Give BOS its own column, in place.

    Column 0 loses token 0's exact weight and column ``column`` receives it. With that column counted as mandatory, the
    allocator sees the same masses as with :class:`~stable_dllm.allocator.BosInputs`. ``log_mass`` is
    ``[units, >= column + 1, rows]`` and ``bos_logit`` ``[units, rows]``.
    """
    tile0 = log_mass[:, 0]
    bos = torch.minimum(bos_logit.float(), tile0)
    finite = torch.isfinite(tile0)
    ratio = torch.where(finite, torch.exp(bos - torch.where(finite, tile0, 0.)), torch.zeros_like(tile0))
    log_mass[:, column] = torch.where(finite, bos, tile0)
    log_mass[:, 0] = torch.where(finite, tile0 + torch.log1p(-ratio.clamp(max=1 - 2 ** -20)), tile0)
    return log_mass


# ----------------------------------------------------------------------------------------------------- FP32 references
def _quantize_queries(q, scale):
    qs = q * scale
    step = qs.abs().amax(-1, keepdim=True).clamp_min(1e-30) / FP8_MAX
    return (qs / step).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float(), step


def discover_tiles_reference(q, k, keys8, scale, first_mandatory, length) -> torch.Tensor:
    """FP32 PyTorch reference of :func:`discover_tiles` (same FP8 rounding)."""
    units, rows, dim = q.shape
    kv, tiles = k.shape[0], tile_count(length)
    prefix = KV_TILE * first_mandatory
    grouped = q.float().reshape(kv, units // kv, rows, dim)
    q8, step = _quantize_queries(grouped, keys8.scale.float()[:, None, None, :])
    near = torch.einsum("gjrd,gnd->gjrn", q8, keys8.buf[:, :prefix].float()) * step * scale
    exact = torch.einsum("gjrd,gnd->gjrn", grouped, k[:, prefix:length].float()) * scale
    exact = torch.nn.functional.pad(exact, (0, KV_TILE * tiles - length), value=-math.inf)
    scores = torch.cat((near, exact), -1).view(kv, units // kv, rows, tiles, KV_TILE)
    return scores.logsumexp(-1).reshape(units, rows, tiles).transpose(1, 2).contiguous()


def discover_tiles_paged_reference(q, cache, table, keys8, first_mandatory, length, scale=1.0) -> torch.Tensor:
    """FP32 PyTorch reference of :func:`discover_tiles_paged`."""
    heads, n, dim = q.shape
    page, blocks, tiles = cache.shape[2], (n + 127) // 128, tile_count(length)
    pages = table[:(length + page - 1) // page].long()
    k = cache[pages, :, :, :dim].transpose(0, 1).flatten(1, 2)[:, :length]
    dense = discover_tiles_reference(q, k, keys8, scale, first_mandatory, length)          # [heads, tiles, n]
    out = torch.full((heads, tiles, blocks * 128), -math.inf, device=q.device)
    out[:, :, :n] = dense
    return out.view(heads, tiles, blocks, 128).transpose(1, 2).reshape(heads * blocks, tiles, 128).contiguous()
