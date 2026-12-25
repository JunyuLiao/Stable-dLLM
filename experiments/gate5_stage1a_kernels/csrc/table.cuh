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
};
constexpr int DEAL_WORDS = 4 * 17;  // shared-memory scratch (32-bit words) for up to 16 KV heads

// ``n[kv]``: entries of each KV head, ``fold[kv]``: ``Seg::fold`` of the piece with the first entry (both in shared memory).
// All threads of the block call this; it starts after a barrier that published ``n`` and ``fold``.
G5D void deal(Table const& a, RowBlock const& rb, int b, int t, int threads, int const* n, int const* fold, bool listed, int* w) {
    int *cum = w, *j0 = w + 17, *j1 = w + 34, *slot = w + 51;
    const bool split = rb.flags & RB_PART;
    if (t == 0) {
        int run = 0;
        for (int kv = 0; kv < a.nkv; ++kv) { cum[kv] = run; run += n[kv]; }
        cum[a.nkv] = run;
        const int nc = min(rb.nc, run);
        int s = rb.c0 + b * a.nkv;
        for (int kv = 0; kv < a.nkv; ++kv) {
            int pieces = 0;
            j0[kv] = j1[kv] = 0;
            if (n[kv]) {                                                           // share of entry e: ((e + 1) nc - 1) / run
                j0[kv] = int((i64(cum[kv] + 1) * nc - 1) / run);
                j1[kv] = int((i64(cum[kv + 1]) * nc - 1) / run);
                pieces = j0[kv] == j1[kv] && !split ? 0 : j1[kv] - j0[kv] + 1;
            }
            slot[kv] = pieces ? s : -1;
            a.span[b * a.nkv + kv] = Span{s, pieces};
            s += pieces;
        }
    }
    __syncthreads();
    const int entries = cum[a.nkv], nc = min(rb.nc, entries);
    for (int j = t; j < rb.nc; j += threads) {
        const int lo = j < nc ? int(i64(entries) * j / nc) : entries, hi = j < nc ? int(i64(entries) * (j + 1) / nc) : entries;
        Seg* out = a.segs + i64(rb.c0 + j) * a.seg_stride;
        int k = 0;
        for (int kv = 0; kv < a.nkv; ++kv) {
            const int first = cum[kv], s = max(lo, first), e = min(hi, cum[kv + 1]);
            if (s >= e) continue;
            out[k++] = Seg{b * a.nkv + kv, rb.slot * a.nkv + kv, s - first, e - first, slot[kv] < 0 ? -1 : slot[kv] + j - j0[kv], rb.len,
                           listed ? b * a.nkv + kv : -1, s == first ? fold[kv] : 0};
        }
        if (k < a.seg_stride) out[k].qg = -1;
    }
}
}  // namespace g5
