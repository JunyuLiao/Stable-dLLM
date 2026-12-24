"""Exact attention over the selected tiles.

* :class:`SparseAttention` serves contiguous KV caches (blocks of 32 rows). The kept tiles of **each head** are dealt round
  robin into ``splits`` groups, FlashAttention-4 runs all groups in parallel, and one Triton launch merges them by their
  log-sum-exp. Few query rows per head would otherwise leave most of the GPU idle.
* :class:`PagedSparseAttention` reads the selected tiles in place from a paged KV cache (vLLM), with no key/value copies.

Both merge kernels add token 0 exactly for every head whose tile 0 was not selected:
``out = kept + sigmoid(z_bos - z_kept) * (v_bos - kept)``.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import fa4_backend
from .config import KV_TILE, tile_count


# ---------------------------------------------------------------------------------------- per-head split-KV partitions
@triton.jit(do_not_specialize=["T", "S", "H", "W"])
def _deal_tiles(Keep, Cnt, Idx, T, S, H, W, BT: tl.constexpr):
    """Per head: walk the kept tiles in order and append tile number ``i`` to group ``i % S``."""
    unit = tl.program_id(0)
    b = unit // H
    h = unit % H
    base = 0
    for t0 in range(0, T, BT):
        tile = t0 + tl.arange(0, BT)
        kept = tl.load(Keep + unit.to(tl.int64) * T + tile, tile < T, 0).to(tl.int32)
        rank = base + tl.cumsum(kept, 0) - kept
        split = rank % S
        tl.store(Idx + (((b * S + split) * H + h).to(tl.int64) * W + rank // S), tile, kept > 0)
        base += tl.sum(kept, 0)
    for s in range(S):
        tl.store(Cnt + (b * S + s) * H + h, tl.maximum(base - s + S - 1, 0) // S)


class TileLists:
    """FA4 block lists for ``splits`` groups, rebuilt in place at every selection."""

    def __init__(self, units: int, tiles: int, splits: int, device):
        self.units, self.tiles, self.splits = units, tiles, splits
        self.width = -(-tiles // splits)
        i32 = dict(device=device, dtype=torch.int32)
        self.count = torch.zeros((splits, units, 1), **i32)
        self.index = torch.zeros((splits, units, 1, self.width), **i32)
        self.fa4 = None
        if torch.device(device).type == "cuda":
            self.fa4 = fa4_backend.load().block_lists(
                mask_block_cnt=torch.zeros((splits, units, 1), **i32),
                mask_block_idx=torch.zeros((splits, units, 1, 1), **i32),
                full_block_cnt=self.count, full_block_idx=self.index, block_size=(128, KV_TILE))

    def update(self, keep: torch.Tensor) -> "TileLists":
        """Deal the kept tiles of ``keep [units, tiles]`` into the groups."""
        if keep.shape != (self.units, self.tiles) or not keep.is_contiguous():
            raise ValueError("the keep map does not match these lists")
        if keep.is_cuda:
            _deal_tiles[(self.units,)](keep, self.count, self.index, self.tiles, self.splits, self.units, self.width,
                                       min(1024, triton.next_power_of_2(self.tiles)), num_warps=4)
        else:
            self.count.zero_()
            for u in range(self.units):
                kept = torch.nonzero(keep[u]).flatten().to(torch.int32)
                for s in range(self.splits):
                    part = kept[s::self.splits]
                    self.count[s, u, 0] = part.numel()
                    self.index[s, u, 0, :part.numel()] = part
        return self

    def group(self, s: int) -> torch.Tensor:
        """Keep map ``[units, tiles]`` of group ``s`` (reference path)."""
        keep = torch.zeros((self.units, self.tiles), dtype=torch.bool, device=self.count.device)
        for u in range(self.units):
            keep[u, self.index[s, u, 0, :int(self.count[s, u, 0])].long()] = True
        return keep


# ------------------------------------------------------------------------------------------------- merge and BOS fold
@triton.jit(do_not_specialize=["S", "H", "R", "TILES", "OP", "OR", "OH", "LP", "LH", "LR",
                               "QH", "QR", "KH", "VH", "YB", "YR", "YH", "SCALE"])
def _merge_groups(Out, Lse, Q, K, V, Keep, Y, S, H, R, TILES, OP, OR, OH, LP, LH, LR,
                 QH, QR, KH, VH, YB, YR, YH, SCALE,
                 GROUP: tl.constexpr, D: tl.constexpr, BR: tl.constexpr, BOS: tl.constexpr):
    """Per (unit, 16 rows): log-sum-exp merge of ``S`` partial outputs, then the exact BOS fold for units without
    tile 0."""
    unit = tl.program_id(0)                 # batch * H + head
    b = unit // H
    h = unit % H
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    live = row < R
    dim = tl.arange(0, D)
    m = tl.full((BR,), -float("inf"), tl.float32)
    for s in range(S):
        piece = (b * S + s).to(tl.int64)
        m = tl.maximum(m, tl.load(Lse + piece * LP + h * LH + row * LR, live, -float("inf")))
    shift = tl.where(m == -float("inf"), 0., m)
    acc = tl.zeros((BR, D), tl.float32)
    total = tl.zeros((BR,), tl.float32)
    for s in range(S):
        piece = (b * S + s).to(tl.int64)
        w = tl.exp(tl.load(Lse + piece * LP + h * LH + row * LR, live, -float("inf")) - shift)
        o = tl.load(Out + piece * OP + row[:, None] * OR + h * OH + dim[None, :], live[:, None], 0.)
        acc += tl.where(w[:, None] > 0., w[:, None] * o.to(tl.float32), 0.)
        total += w
    value = acc / tl.where(total > 0., total, 1.)[:, None]
    if BOS:
        z = shift + tl.log(total)
        omitted = tl.load(Keep + unit.to(tl.int64) * TILES).to(tl.int1) == 0
        if omitted:
            hk = (unit // GROUP).to(tl.int64)
            q = tl.load(Q + unit.to(tl.int64) * QH + row[:, None] * QR + dim[None, :], live[:, None], 0.)
            k0 = tl.load(K + hk * KH + dim).to(tl.float32)
            v0 = tl.load(V + hk * VH + dim).to(tl.float32)
            bos = SCALE * tl.sum(q.to(tl.float32) * k0[None, :], 1)
            value += tl.sigmoid(bos - z)[:, None] * (v0[None, :] - value)
    tl.store(Y + b.to(tl.int64) * YB + row[:, None] * YR + h * YH + dim[None, :], value, live[:, None])


def merge_groups(out, lse, y, *, splits, units, rows, out_strides, lse_strides, q=None, k=None, v=None, keep=None,
                 scale=1.0) -> torch.Tensor:
    """Merge ``splits`` partial attention results into ``y [rows, units, D]`` with one launch.

    Group ``s`` of unit ``u``, row ``r`` lies at ``out[s * O0 + r * O1 + u * O2]`` with log-normalizer
    ``lse[s * L0 + u * L1 + r * L2]``. When ``keep`` is given, token 0 is added for every unit with ``keep[u, 0]`` false.
    """
    fold, dim, block = keep is not None, y.shape[-1], 16
    if fold:
        inputs = (q, k, v, keep)
        extra = (q.stride(0), q.stride(1), k.stride(0), v.stride(0))
        group, tiles = q.shape[0] // k.shape[0], keep.shape[1]
    else:
        inputs, extra, group, tiles = (lse,) * 4, (0,) * 4, 1, 0
    _merge_groups[(units, triton.cdiv(rows, block))](
        out, lse, *inputs, y, splits, units, rows, tiles, *out_strides, *lse_strides, *extra, 0, y.stride(0), y.stride(1),
        float(scale), group, dim, block, fold, num_warps=4)
    return y


def merge_groups_reference(parts, lses, *, bos_logit=None, bos_value=None, bos_missing=None) -> torch.Tensor:
    """FP32 merge of ``parts [S, units, rows, D]`` with ``lses [S, units, rows]``, then the exact BOS fold."""
    top = lses.amax(0)
    shift = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
    weight = (lses - shift).exp()
    total = weight.sum(0)
    value = (weight[..., None] * parts.float()).sum(0) / total.clamp_min(1e-30)[..., None]
    if bos_logit is None:
        return value
    folded = value + torch.sigmoid(bos_logit - (shift + total.log()))[..., None] * (bos_value[:, None] - value)
    return torch.where(bos_missing[:, None, None], folded, value)


class SparseAttention:
    """Block-sparse attention with per-head split-KV execution and exact BOS.

    Args:
        units: Query heads of all requests.
        tiles: Tiles visible to the block.
        splits: Groups per head. The default fills an H100 for common head counts.
        scale: Softmax scale.
        rows, dim: Query rows and head dimension.

    Call :meth:`update` after every selection, then call the object as often as the selection is reused.
    """

    def __init__(self, units: int, tiles: int, scale: float, device, *, splits: int | None = None, rows: int = 32,
                 dim: int = 128, dtype=torch.bfloat16):
        self.units, self.tiles, self.scale, self.rows, self.dim = units, tiles, scale, rows, dim
        self.splits = default_sparse_splits(units) if splits is None else splits
        self.lists = TileLists(units, tiles, self.splits, device)
        self.y = torch.empty((rows, units, dim), device=device, dtype=dtype)
        self.keep: torch.Tensor | None = None

    def update(self, keep: torch.Tensor) -> None:
        """Use ``keep [units, tiles]`` from now on (kept by reference; do not overwrite it while in use)."""
        self.keep = keep
        self.lists.update(keep)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``q [units, rows, D]``, ``k, v [kv_heads, length, D]`` -> ``[rows, units, D]``."""
        if self.keep is None:
            raise RuntimeError("call update() with a keep map first")
        if not q.is_cuda:
            return self._reference(q, k, v)
        s = self.splits
        qs, ks, vs = (x.transpose(0, 1)[None].expand(s, -1, -1, -1) for x in (q, k, v))
        out, lse, *_ = fa4_backend.load().forward(qs, ks, vs, softmax_scale=self.scale, causal=False,
                                                  block_sparse_tensors=self.lists.fa4, tile_mn=(128, KV_TILE),
                                                  return_lse=True)
        return merge_groups(out, lse, self.y, splits=s, units=self.units, rows=self.rows,
                            out_strides=out.stride()[:3], lse_strides=lse.stride(), q=q, k=k, v=v, keep=self.keep,
                            scale=self.scale)

    def _reference(self, q, k, v):
        groups = [fa4_backend.attention_reference(q, k, v, self.scale, keep=self.lists.group(s))
                  for s in range(self.splits)]
        serve = q.shape[0] // k.shape[0]
        k0, v0 = (x[:, 0].float().repeat_interleave(serve, 0) for x in (k, v))
        logit = self.scale * (q.float() * k0[:, None]).sum(-1)
        value = merge_groups_reference(torch.stack([g[0] for g in groups]), torch.stack([g[1] for g in groups]),
                                       bos_logit=logit, bos_value=v0, bos_missing=~self.keep[:, 0])
        return self.y.copy_(value.transpose(0, 1))


def default_sparse_splits(units: int) -> int:
    """Groups per head that keep an H100 busy with 32-row blocks (measured)."""
    return max(1, min(4, 128 // units))


# ------------------------------------------------------------------------------------------------------ paged KV cache
@triton.jit(do_not_specialize=["N", "QS0", "QS1", "ROWS"])
def _pack_queries(Q, OUT, N, QS0, QS1, ROWS, D: tl.constexpr, R: tl.constexpr):
    """``OUT[h * ROWS + r, 0] = Q[r, h]`` for ``r < N`` and zeros up to ``ROWS`` (one packed entry per 128-row
    block)."""
    h, blk = tl.program_id(0), tl.program_id(1)
    r = blk * R + tl.arange(0, R)
    d = tl.arange(0, D)
    live = r < N
    x = tl.load(Q + r[:, None].to(tl.int64) * QS0 + h * QS1 + d[None, :], live[:, None], 0.)
    tl.store(OUT + (h * ROWS + r[:, None]).to(tl.int64) * D + d[None, :], x, (r < ROWS)[:, None])


@triton.jit(do_not_specialize=["KS", "TILES", "L", "WIDTH"])
def _build_page_lists(KEEP, KS, TABLE, PAGES, LENS, BOSK, TILES, L, WIDTH,
                            H: tl.constexpr, QB: tl.constexpr, HK: tl.constexpr, PS: tl.constexpr,
                            SUBPS: tl.constexpr, COMBINED: tl.constexpr, SINGLE: tl.constexpr, BT: tl.constexpr):
    """Per unit: ascending kept tiles -> page-table entries that address them inside the original cache."""
    u = tl.program_id(0)
    S: tl.constexpr = 64 // SUBPS
    kvhead = (u // QB) // (H // HK)
    base = tl.zeros([], tl.int32)
    last = tl.zeros([], tl.int32)
    for start in range(0, TILES, BT):
        t = start + tl.arange(0, BT)
        m = t < TILES
        k = tl.load(KEEP + u * KS + t, m, 0).to(tl.int32)
        slot = base + tl.cumsum(k, 0) - 1
        live = m & (k > 0)
        for s in tl.static_range(S):
            pos = t * 64 + s * SUBPS
            physical = tl.load(TABLE + pos // PS, live & (pos < L), 0)
            if COMBINED:
                mapped = (physical * HK + kvhead) * (PS // SUBPS) + (pos % PS) // SUBPS
            else:
                mapped = physical * (PS // SUBPS) + (pos % PS) // SUBPS
                if SINGLE:
                    mapped = mapped * (SUBPS * HK) + kvhead
            tl.store(PAGES + u * WIDTH + slot * S + s, mapped, live)
        base += tl.sum(k, 0)
        last = tl.maximum(last, tl.max(tl.where(live, t, 0), 0))
    count = base
    # entries past the kept list point at the first page
    for start in range(0, TILES * S, BT):
        x = start + tl.arange(0, BT)
        tail = (x >= count * S) & (x < TILES * S)
        pos = (x % S) * SUBPS
        if COMBINED:
            mapped = kvhead * (PS // SUBPS) + (pos % PS) // SUBPS
        else:
            mapped = (pos % PS) // SUBPS
            if SINGLE:
                mapped = mapped * (SUBPS * HK) + kvhead
        tl.store(PAGES + u * WIDTH + x, mapped, tail)
    length = count * 64 - tl.where((last == tl.cdiv(L, 64) - 1) & (L % 64 != 0) & (count > 0), 64 - L % 64, 0)
    tl.store(LENS + u, length)
    tl.store(BOSK + u, tl.load(KEEP + u * KS).to(tl.int32))


@triton.jit(do_not_specialize=["N", "ROWS", "QH", "QR", "KP", "KH", "OR", "OH", "SCALE"])
def _fold_paged_output(Q, K, V, Table, BOSK, Kept, LSE, Out, N, ROWS, QH, QR, KP, KH, OR, OH, SCALE,
                       GROUP: tl.constexpr, D: tl.constexpr, FOLD: tl.constexpr):
    """Write FA4's output to the caller's buffer and add token 0 exactly where tile 0 was not selected."""
    h, row = tl.program_id(0), tl.program_id(1)
    dim = tl.arange(0, D)
    flat = h * ROWS + row
    kept = tl.load(Kept + flat.to(tl.int64) * D + dim).to(tl.float32)
    if FOLD:
        z = tl.full([], float("-inf"), tl.float32)
        bos_omitted = tl.load(BOSK + h * (ROWS // 128) + row // 128) == 0
        if (z != -float("inf")) | bos_omitted:
            mean = tl.zeros((D,), tl.float32)
            if bos_omitted:
                q = tl.load(Q + h * QH + row * QR + dim).to(tl.float32)
                page = tl.load(Table).to(tl.int64)
                hk = h // GROUP
                k0 = tl.load(K + page * KP + hk * KH + dim).to(tl.float32)
                v0 = tl.load(V + page * KP + hk * KH + dim).to(tl.float32)
                bos = SCALE * tl.sum(q * k0, 0)
                mean = mean + tl.sigmoid(bos - z) * (v0 - mean)
                z = tl.maximum(z, bos) + tl.log(1. + tl.exp(-tl.abs(z - bos)))
            kept_z = tl.load(LSE + flat)
            kept += tl.sigmoid(z - kept_z) * (mean - kept)
    tl.store(Out + row.to(tl.int64) * OR + h * OH + dim, kept)


class _PagedLayer:
    def __init__(self, heads, blocks, dim, width, device, dtype):
        units, i32 = heads * blocks, dict(device=device, dtype=torch.int32)
        self.pages = torch.zeros((units, width), **i32)
        self.lengths, self.zeros = torch.zeros(units, **i32), torch.zeros(units, **i32)
        self.has_bos = torch.ones(units, **i32)
        self.row_offsets = torch.arange(units + 1, **i32) * 128
        self.q = torch.zeros((units * 128, 1, dim), device=device, dtype=dtype)
        self.out = torch.empty((units * 128, 1, dim), device=device, dtype=dtype)
        self.lse = torch.empty(units * 128, device=device, dtype=torch.float32)
        self.geometry = None


class PagedSparseAttention:
    """Block-sparse attention that reads selected tiles in place from vLLM's paged KV cache.

    Each layer owns static page lists and buffers, so a step that reuses its tiles allocates nothing and copies no keys or
    values. The cache is ``[pages, kv_heads, page_size, 2 * D]`` with keys in the first ``D`` channels.
    """

    def __init__(self, heads: int = 16, dim: int = 512, *, max_rows: int = 256, max_tokens: int = 131072,
                 device="cuda", dtype=torch.bfloat16):
        self.heads, self.dim, self.max_blocks = heads, dim, max_rows // 128
        self.max_tiles, self.device, self.dtype = tile_count(max_tokens), torch.device(device), dtype
        self.layers: dict[int, _PagedLayer] = {}
        self.pool = fa4_backend.BufferPool() if self.device.type == "cuda" else None
        self._views: dict = {}
        self._keep: dict = {}

    def _bind(self, cache):
        """Views of the cache that FA4 can address through page lists."""
        key = (cache.data_ptr(), tuple(cache.shape), tuple(cache.stride()))
        if key in self._views:
            return self._views[key]
        page, kv, d = cache.shape[2], cache.shape[1], self.dim
        sub = min(page, KV_TILE)
        if KV_TILE % sub or page % sub:
            raise ValueError("the KV page size must divide or be a multiple of 64")
        by_head = cache.stride(1) == page * cache.stride(2)
        if not by_head and cache.stride(2) != kv * cache.stride(1):
            raise ValueError("unsupported KV cache strides")
        if by_head:
            pages = cache.view(-1, sub, 1, 2 * d)
        else:
            # KV heads are interleaved: a page id also encodes the head, and consecutive tokens are ``kv`` rows apart.
            flat = cache.permute(0, 2, 1, 3).view(-1, sub, kv, 2 * d)
            pages = torch.as_strided(flat, ((flat.shape[0] - 1) * sub * kv + kv, sub, 1, 2 * d),
                                     (2 * d, kv * 2 * d, 2 * d, 1))
        view = dict(page=page, sub=sub, by_head=by_head, k=pages[..., :d], v=pages[..., d:],
                    value=cache.transpose(1, 2)[..., d:])
        if len(self._views) >= 16:
            self._views.pop(next(iter(self._views)))
        self._views[key] = view
        return view

    def update(self, layer: int, keep: torch.Tensor, cache: torch.Tensor, table: torch.Tensor, length: int, n: int,
               splits: int = 1) -> None:
        """Install ``keep [heads * ceil(n / 128), tiles]`` for ``layer``; ``splits`` is FA4's own split-KV count."""
        blocks, (units, tiles) = -(-n // 128), keep.shape
        if units != self.heads * blocks or tiles != tile_count(length):
            raise ValueError("the keep map does not match the geometry")
        if blocks > self.max_blocks or tiles > self.max_tiles:
            raise ValueError("the request exceeds max_rows or max_tokens")
        self._keep[layer] = (keep, n, length)
        if not cache.is_cuda:
            return
        view = self._bind(cache)
        state = self.layers.get(layer)
        if state is None:
            state = self.layers[layer] = _PagedLayer(self.heads, self.max_blocks, self.dim,
                                                     self.max_tiles * (KV_TILE // view["sub"]), self.device, self.dtype)
        keep = keep if keep.stride(1) == 1 else keep.contiguous()
        _build_page_lists[(units,)](keep, keep.stride(0), table, state.pages, state.lengths, state.has_bos, tiles, length,
                                    state.pages.shape[1], self.heads, blocks, cache.shape[1], view["page"], view["sub"],
                                    view["by_head"], not view["by_head"], 1024, num_warps=4)
        state.geometry = (n, blocks, length, int(splits))

    def __call__(self, layer: int, query: torch.Tensor, cache: torch.Tensor, table: torch.Tensor,
                 output: torch.Tensor) -> torch.Tensor:
        """``query [>= n, heads, D]`` -> ``output[:n]`` (``[>= n, heads, D]`` or ``[>= n, heads * D]``), in place."""
        if not cache.is_cuda:
            return self._reference(layer, query, cache, table, output)
        state, view = self.layers[layer], self._bind(cache)
        n, blocks, length, splits = state.geometry
        rows, units, d = blocks * 128, self.heads * blocks, self.dim
        _pack_queries[(self.heads, triton.cdiv(rows, 16))](query, state.q, n, query.stride(0), query.stride(1), rows, d,
                                                           16, num_warps=4)
        with self.pool:
            fa4_backend.load().forward(
                state.q[:units * 128], view["k"], view["v"], cu_seqlens_q=state.row_offsets[:units + 1],
                seqused_k=state.lengths[:units], max_seqlen_q=128, max_seqlen_k=length, page_table=state.pages[:units],
                softmax_scale=1., causal=True, dynamic_causal=state.zeros[:units], return_lse=True, pack_gqa=False,
                num_splits=splits, out=state.out[:units * 128], lse=state.lse[:units * 128].view(1, -1))
        out = output if output.dim() == 3 else output.view(output.shape[0], self.heads, d)
        _fold_paged_output[(self.heads, n)](
            query, cache, view["value"], table, state.has_bos, state.out, state.lse, out, n, rows, query.stride(1),
            query.stride(0), cache.stride(0), cache.stride(1), out.stride(0), out.stride(1), 1.,
            self.heads // cache.shape[1], d, True, num_warps=4)
        return output

    def _reference(self, layer, query, cache, table, output):
        keep, n, length = self._keep[layer]
        page, d = cache.shape[2], self.dim
        pages = table[:(length + page - 1) // page].long()
        kv = cache[pages].transpose(0, 1).flatten(1, 2)[:, :length]
        q = query[:n].transpose(0, 1)
        result = torch.empty((n, self.heads, d), dtype=torch.float32)
        blocks = -(-n // 128)
        for b in range(blocks):
            rows = slice(b * 128, min(n, (b + 1) * 128))
            part, _ = fa4_backend.attention_reference(q[:, rows], kv[..., :d], kv[..., d:], 1., keep=keep[b::blocks],
                                                      include_bos=True)
            result[rows] = part.transpose(0, 1)
        output[:n].copy_(result.reshape(output[:n].shape))
        return output
