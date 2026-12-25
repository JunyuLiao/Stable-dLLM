// SPDX-License-Identifier: Apache-2.0
// The work table of the attention kernel: deals the entries (tiles) of one row block to its attention blocks in equal
// contiguous shares. A query group whose entries fall into several shares gets one partial result per share, in consecutive
// slots; the slots of row block ``b`` start at ``c0 + b * nkv``, which keeps all row blocks apart.
#pragma once
#include "g5.cuh"

namespace g5 {
struct Table {
    Seg* segs;                      // [attention block][seg_stride]
    Span* span;                     // [query group]
    int nkv, seg_stride;
    int bank;                       // where the partial results of paired clean rows start
};
constexpr int DEAL_WORDS = 3 * 17;  // shared-memory scratch (32-bit words) for up to 16 KV heads

// ``n[kv]``: entries of each KV head, ``fold[kv]``: ``Seg::fold`` of the piece with the first entry (both in shared memory).
// All threads of the team call this; it starts after a barrier that published ``n`` and ``fold``.
// ``mate``: row block of the clean rows that read the same tiles, up to token ``seen`` (or -1).
G5D void deal(Table const& a, RowBlock const& rb, int b, int t, Team team, int const* n, int const* fold, bool listed, int* w, int mate = -1,
              int seen = 0) {
    int *cum = w, *j0 = w + 17, *slot = w + 34;
    if (t < 32) {                                                                  // a lane per KV head
        const int x = t < a.nkv ? n[t] : 0;
        auto prefix = [&](int y) {
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int z = __shfl_up_sync(0xffffffff, y, d);
                if (t >= d) y += z;
            }
            return y;
        };
        const int end = prefix(x), all = __shfl_sync(0xffffffff, end, 31), nc = min(rb.nc, all);
        int first = 0, pieces = 0;
        if (x) {                                                                   // share of entry e: ((e + 1) nc - 1) / all
            first = (u32(end - x + 1) * nc - 1) / u32(all);
            const int last = (u32(end) * nc - 1) / u32(all);
            pieces = first == last && !(rb.flags & RB_PART) ? 0 : last - first + 1;
        }
        const int s = rb.c0 + b * a.nkv + prefix(pieces) - pieces;
        if (t < a.nkv) {
            cum[t] = end - x;
            j0[t] = first;
            slot[t] = pieces ? s : -1;
            a.span[b * a.nkv + t] = Span{s, pieces, pieces};
            if (mate >= 0) a.span[mate * a.nkv + t] = Span{s + a.bank, pieces, pieces};
        }
        if (t == 0) cum[a.nkv] = all;
    }
    team.sync();
    const int entries = cum[a.nkv], nc = min(rb.nc, entries);
    for (int j = t; j < rb.nc; j += team.n) {
        const int lo = j < nc ? u32(entries) * j / nc : entries, hi = j < nc ? u32(entries) * (j + 1) / nc : entries;
        Seg* out = a.segs + i64(rb.c0 + j) * a.seg_stride;
        int k = 0;
        for (int kv = 0; kv < a.nkv; ++kv) {
            const int first = cum[kv], s = max(lo, first), e = min(hi, cum[kv + 1]);
            if (s >= e) continue;
            const int part = slot[kv] < 0 ? -1 : slot[kv] + j - j0[kv];
            out[k++] = Seg{b * a.nkv + kv, rb.slot * a.nkv + kv, s - first, e - first, part, rb.len,
                           mate >= 0 ? (part < 0 ? -1 : part + a.bank) : listed ? b * a.nkv + kv : -1,
                           mate >= 0 ? seen : s == first ? fold[kv] : 0, mate >= 0 ? mate * a.nkv + kv : -1};
        }
        if (k < a.seg_stride) out[k].qg = -1;
    }
}
}  // namespace g5
