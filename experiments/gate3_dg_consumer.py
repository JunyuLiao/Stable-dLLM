"""Gate 3 zero-copy resident paged FA4 consumer for DiffusionGemma GLOBAL layers (``ResidentPagedFA4``).

Pure systems replacement of the inherited held-call consumer chain of ``gate1_8_dg_runner`` (Gate 1.8 - 1.18)::

    layout = kernels.fa4_layout(cache, table, length, kernels.make_lists(keep), n, 16)      # refresh
    kept   = tail.paged_fa4(q, cache, layout, length, 1., splits, flags, True)              # every call
    result = policy.merge(layer, q, kv, kept.value, kept.log_z, 1.)                         # exact BOS-0 fold
    output[:n].copy_(result.transpose(0, 1))

The selection (discovery, R1-Geo(B) + fast_lse ranking, commit) is untouched: ``refresh`` consumes the keep map the
frozen policy produced. Per GLOBAL layer, static buffers sized once for 131,072 tokens / 2048 tiles hold the page
list, lengths, BOS keep bit, flags, ``cu_seqlens_q``, packed Q, FA4 output / LSE and the FA4 split partials, so a
held call allocates nothing and issues

* ``_dg_q_pack``: vLLM ``query[:n]`` ``[n, 16, 512]`` -> static ``q_packed`` ``[16 * qb * 128, 1, 512]``
  (zero rows for ``n < qb * 128``; head-major, so KV group g is the contiguous row range ``g * 8 * qb * 128``);
* ONE FA4 call for both KV groups on the static buffers (the inherited path issues one per KV group): the same
  ``_flash_attn_fwd`` arguments as ``tail.paged_fa4`` (``causal=True``, ``dynamic_causal`` flags, ``return_lse``,
  ``pack_gqa=False``, the native split count) on a read-only one-head page view of the interleaved native pages
  whose page ids also encode the KV head (same element addresses, so every unit's attention is computed by the same
  kernel on the same data: bitwise-identical output and LSE), with ``out=`` / ``lse=`` and the split partials
  served from a resident pool (``PartialPool``);
* ``_dg_out_bos_fold``: one launch that reads FA4's output and LSE, folds the exact current-query BOS-0 logit when
  tile 0 is omitted (the ``gate1_7_dllm_kernels._merge_v2`` arithmetic with ``TAIL=False``, operation for
  operation) and writes vLLM's ``output[:n]`` directly (no ``torch.cat``, transpose copy, merge workspace or
  ``copy_``).

A refresh call additionally runs ``_dg_page_lists_resident`` (one launch: ``make_lists`` compaction + ``_page_lists``
page mapping, writing the same page-table entries for every position ``x < tiles * 64 / subps`` and the same
lengths as the inherited two kernels) into the layer's static buffers.
"""
import math

import torch
import triton
import triton.language as tl

GLOBAL = (5, 11, 17, 23, 29)
HEADS, KV_HEADS, DIM = 16, 2, 512
MAX_TOKENS, MAX_TILES, MAX_ROWS = 131072, 2048, 256


# ----------------------------------------------------------------------------- kernels
@triton.jit(do_not_specialize=["N", "QS0", "QS1", "ROWS"])
def _dg_q_pack(Q, OUT, N, QS0, QS1, ROWS, D: tl.constexpr, R: tl.constexpr):
    """OUT[h * ROWS + r, 0, :] = Q[r, h, :] for r < N, 0 for N <= r < ROWS (ROWS = qb * 128)."""
    h, blk = tl.program_id(0), tl.program_id(1)
    r = blk * R + tl.arange(0, R)
    d = tl.arange(0, D)
    live = r < N
    x = tl.load(Q + r[:, None].to(tl.int64) * QS0 + h * QS1 + d[None, :], live[:, None], 0.)
    tl.store(OUT + (h * ROWS + r[:, None]).to(tl.int64) * D + d[None, :], x, (r < ROWS)[:, None])


@triton.jit(do_not_specialize=["KS", "TILES", "L", "WIDTH"])
def _dg_page_lists_resident(KEEP, KS, TABLE, PAGES, LENS, BOSK, TILES, L, WIDTH,
                            H: tl.constexpr, QB: tl.constexpr, HK: tl.constexpr, PS: tl.constexpr,
                            SUBPS: tl.constexpr, COMBINED: tl.constexpr, SINGLE: tl.constexpr, BT: tl.constexpr):
    """One program per unit u: ascending kept tiles -> page-table entries (``make_lists`` + ``_page_lists``)."""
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
    # entries past the kept list: the inherited kernel's (tile 0, physical 0) mapping, up to tiles * S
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
def _dg_out_bos_fold(Q, K, V, Table, BOSK, Kept, LSE, Out, N, ROWS, QH, QR, KP, KH, OR, OH, SCALE,
                     GROUP: tl.constexpr, D: tl.constexpr, FOLD: tl.constexpr):
    """Out[row, h, :] = kept (FOLD=False) or the ``_merge_v2`` (TAIL=False) exact BOS-0 fold of it."""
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


# ----------------------------------------------------------------------------- FA4 partial-buffer pool
class PartialPool:
    """Serve the pinned FA4 interface's split-KV ``out_partial`` / ``lse_partial`` ``torch.empty`` calls from
    resident buffers (keyed by shape / dtype; created on the first, refresh-time call of a shape). Active only
    inside ``with pool:`` around our own FA4 calls; every other attribute is the real ``torch``."""

    def __init__(self):
        from vllm.vllm_flash_attn.cute import interface
        self.interface, self.real, self.buffers, self.created = interface, interface.torch, {}, 0
        pool = self

        class Shim:
            def __getattr__(self, name):
                return getattr(pool.real, name)

            @staticmethod
            def empty(*shape, dtype=None, device=None, **kw):
                if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
                    shape = tuple(shape[0])
                key = (tuple(int(s) for s in shape), dtype, str(device))
                buf = pool.buffers.get(key)
                if buf is None:
                    buf = pool.buffers[key] = pool.real.empty(*shape, dtype=dtype, device=device, **kw)
                    pool.created += 1
                return buf
        self.shim = Shim()

    def __enter__(self):
        self.interface.torch = self.shim
        return self

    def __exit__(self, *exc):
        self.interface.torch = self.real
        return False


# ----------------------------------------------------------------------------- resident layer state
class _Layer:
    def __init__(self, device, dtype, width):
        units = HEADS * (MAX_ROWS // 128)
        rows = units * 128
        i32 = dict(device=device, dtype=torch.int32)
        self.pages = torch.zeros((units, width), **i32)
        self.lengths = torch.zeros(units, **i32)
        self.bosk = torch.ones(units, **i32)
        self.flags = torch.zeros(units, **i32)
        self.cuq = torch.arange(units + 1, **i32) * 128
        self.q_packed = torch.zeros((rows, 1, DIM), device=device, dtype=dtype)
        self.out_packed = torch.empty((rows, 1, DIM), device=device, dtype=dtype)
        self.lse = torch.empty(rows, device=device, dtype=torch.float32)
        self.geometry = None                    # (n, qb, length, splits, fold) of the live map


class ResidentPagedFA4:
    """Static per-GLOBAL-layer state + the three resident launches around the native FA4 calls."""

    def __init__(self, device="cuda", dtype=torch.bfloat16, layers=GLOBAL, page_size=None, single=True):
        self.device, self.dtype = torch.device(device), dtype
        self.single = single
        self.layer_ids = tuple(layers)
        self.layers = {}
        self.page_size = page_size
        self.pool = PartialPool()
        self._alias = {}

    # -- cache layout (views only; no KV materialization) -------------------------------------------------
    def bind(self, cache):
        key = (cache.data_ptr(), tuple(cache.shape), tuple(cache.stride()))
        hit = self._alias.get(key)
        if hit is not None:
            return hit
        ps = cache.shape[2]
        subps = min(ps, 64)
        if 64 % subps or ps % subps:
            raise ValueError("unsupported native page alignment")
        combined = cache.stride(1) == ps * cache.stride(2)
        if not combined and cache.stride(2) != cache.shape[1] * cache.stride(1):
            raise ValueError("unsupported native cache strides")
        hk, d = cache.shape[1], DIM
        alias = cache.view(-1, subps, 1, 2 * d) if combined else cache.permute(0, 2, 1, 3).view(-1, subps, hk, 2 * d)
        single = self.single and not combined
        if single:
            # One-head page view over the interleaved (LBNHC) pages: page id P = subpage * subps * hk + kv_head
            # addresses subpage `subpage` of KV head `kv_head` (page stride 2d, token stride hk * 2d). Read-only
            # overlapping view; the same element addresses as the inherited per-group strided view.
            pages = (alias.shape[0] - 1) * subps * hk + hk
            one = torch.as_strided(alias, (pages, subps, 1, 2 * d), (2 * d, hk * 2 * d, 2 * d, 1))
            kv, groups = [(one[..., :d], one[..., d:])], 1
        else:
            groups = 1 if combined else hk
            kv = []
            for g in range(groups):
                cur = alias if combined else alias[:, :, g:g + 1]
                kv.append((cur[..., :d], cur[..., d:]))
        value = cache.transpose(1, 2)[..., d:]
        hit = self._alias[key] = dict(ps=ps, subps=subps, combined=combined, groups=groups, kv=kv, single=single,
                                      kp=cache.stride(0), kh=cache.stride(1), value=value)
        if len(self._alias) > 16:
            self._alias.pop(next(iter(self._alias)))
        return hit

    def layer(self, index, subps):
        st = self.layers.get(index)
        if st is None:
            st = self.layers[index] = _Layer(self.device, self.dtype, MAX_TILES * (64 // subps))
        return st

    # -- refresh: page list for the live keep map ---------------------------------------------------------
    def refresh(self, index, keep, cache, table, length, n, splits, fold=True):
        """Write the layer's static page list / lengths / BOS bit for ``keep`` ``[16 * qb, tiles]`` (bool)."""
        b = self.bind(cache)
        st = self.layer(index, b["subps"])
        qb = -(-n // 128)
        units, tiles = keep.shape
        if units != HEADS * qb or tiles != -(-length // 64) or tiles > MAX_TILES or n > MAX_ROWS:
            raise ValueError("keep map / geometry mismatch")
        if keep.stride(1) != 1:
            keep = keep.contiguous()
        _dg_page_lists_resident[(units,)](
            keep, keep.stride(0), table, st.pages, st.lengths, st.bosk, tiles, length, st.pages.shape[1],
            HEADS, qb, cache.shape[1], b["ps"], b["subps"], b["combined"], b["single"], 1024, num_warps=4)
        st.geometry = (n, qb, length, int(splits), bool(fold))
        return st

    # -- every call: Q pack, FA4 per KV group, fused output / BOS-0 fold ------------------------------------
    def held(self, index, query, cache, table, output, n=None):
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
        st = self.layers[index]
        n0, qb, length, splits, fold = st.geometry
        n = n0 if n is None else n
        if n != n0:
            raise ValueError("held call geometry differs from the refresh geometry")
        b = self.bind(cache)
        rows = qb * 128
        units = HEADS * qb
        _dg_q_pack[(HEADS, triton.cdiv(rows, 16))](query, st.q_packed, n, query.stride(0), query.stride(1), rows,
                                                   DIM, 16, num_warps=4)
        g_units = units // b["groups"]
        with self.pool:
            for g, (k, v) in enumerate(b["kv"]):
                r0, r1 = g * g_units * 128, (g + 1) * g_units * 128
                _flash_attn_fwd(
                    st.q_packed[r0:r1], k, v, cu_seqlens_q=st.cuq[:g_units + 1],
                    seqused_k=st.lengths[g * g_units:(g + 1) * g_units], max_seqlen_q=128, max_seqlen_k=length,
                    page_table=st.pages[g * g_units:(g + 1) * g_units], softmax_scale=1., causal=True,
                    dynamic_causal=st.flags[:g_units], return_lse=fold, pack_gqa=False, num_splits=splits,
                    out=st.out_packed[r0:r1], lse=st.lse[r0:r1].view(1, -1) if fold else None)
        o3 = output if output.dim() == 3 else output.view(output.shape[0], HEADS, DIM)
        _dg_out_bos_fold[(HEADS, n)](
            query, cache, b["value"], table, st.bosk, st.out_packed, st.lse, o3, n, rows,
            query.stride(1), query.stride(0), b["kp"], b["kh"], o3.stride(0), o3.stride(1), 1.,
            HEADS // cache.shape[1], DIM, fold, num_warps=4)
        return output


# ----------------------------------------------------------------------------- inherited reference path
def legacy_consume(q3, cache, table, length, keep, splits, flags, work, kv, fold=True, layout=None):
    """The inherited chain (``fa4_layout`` + ``tail.paged_fa4`` + ``bos_merge_v2``); returns ``[n, 16, 512]``."""
    from experiments.diffusiongemma_longbench_20261117 import kernels
    from experiments import gate1_7_dllm_kernels as g7
    from live_common import tail
    n = q3.shape[1]
    if layout is None:
        layout = kernels.fa4_layout(cache, table, length, kernels.make_lists(keep), n, HEADS)
    kept = tail.paged_fa4(q3, cache, layout, length, 1., splits, flags, fold)
    result = g7.bos_merge_v2(q3, kv, keep, kept.value, kept.log_z, 1., work, tail=False) if fold else kept
    return result.transpose(0, 1)


def native_splits(length, n=256):
    """``native_global_splits`` for the DG GLOBAL geometry at sequence length ``length``."""
    from types import SimpleNamespace
    from experiments.diffusiongemma_graphwalks_20261121.native_splits import native_global_splits
    cuq = torch.tensor([0, n], dtype=torch.int32)
    return native_global_splits(SimpleNamespace(head_size=DIM, num_heads=HEADS, num_kv_heads=KV_HEADS),
                                torch.empty(1, device="cuda"),
                                SimpleNamespace(max_query_len=n, max_seq_len=length, query_start_loc=cuq,
                                                max_num_splits=0))


def tiles_of(length):
    return math.ceil(length / 64)
