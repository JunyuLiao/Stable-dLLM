// SPDX-License-Identifier: Apache-2.0
// The work table of the attention kernel: deals the entries (tiles) of one row block to its attention blocks. A block that works for a
// second query group has to load other queries in between, which costs as much time as several tiles. So every block gets one query group
// if the largest share then stays close to the even one, and otherwise the entries are cut into equal contiguous shares. A query group
// in several pieces gets one partial result per piece, in consecutive slots that no other row block uses.
#pragma once
#include "g5.cuh"

namespace g5 {
struct Table {
    Seg* segs;                      // [attention block][seg_stride]
    Span* span;                     // [query group]
    int nkv, seg_stride;
};
constexpr int DEAL_WORDS = 3 * 17 + 2;     // shared-memory scratch (32-bit words) for up to 16 KV heads

// ``n[kv]``: entries of each KV head, ``fold[kv]``: ``Seg::fold`` of the piece with the first entry (both in shared memory).
// All threads of the team call this; it starts after a barrier that published ``n`` and ``fold``.
G5D void deal(Table const& a, RowBlock const& rb, int b, int t, Team team, int const* n, int const* fold, bool listed, int* w) {
    int *cum = w, *j0 = w + 17, *slot = w + 34, &blocks = w[51], &single = w[52];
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
        const int end = prefix(x), all = __shfl_sync(0xffffffff, end, 31), nc = min(int(rb.nc), all);
        // Tiles go in pairs: the smallest even share for which nc blocks are enough. Every lane tries one size.
        const int even = nc ? (all + nc - 1) / nc : 0, size = ((even + 1) & ~1) + 2 * t;
        int need = 0;
        if (nc)
            for (int kv = 0; kv < a.nkv; ++kv) need += (n[kv] + size - 1) / size;
        const u32 fits = __ballot_sync(0xffffffff, nc && need <= nc && 16 * size * nc <= 17 * all + 64 * nc);
        const int best = fits ? ((even + 1) & ~1) + 2 * (__ffs(fits) - 1) : 0;
        int first = 0, pieces = 0;
        if (best) {
            pieces = (x + best - 1) / best;
            first = prefix(pieces) - pieces;
        } else if (x) {                                                            // share of entry e: ((e + 1) nc - 1) / all
            first = (u32(end - x + 1) * nc - 1) / u32(all);
            pieces = (u32(end) * nc - 1) / u32(all) - first + 1;
        }
        const int parts = pieces == 1 && !(rb.flags & RB_PART) ? 0 : pieces, s = rb.c0 + rb.shift + b * a.nkv + prefix(parts) - parts;
        if (t < a.nkv) {
            cum[t] = end - x;
            j0[t] = first;
            slot[t] = parts ? s : -1;
            a.span[b * a.nkv + t] = Span{s, parts, parts};
        }
        if (t == a.nkv) j0[t] = first;                                             // (one query group per block: the blocks in use)
        if (t == 0) { cum[a.nkv] = all; blocks = nc; single = best; }
    }
    team.sync();
    const int entries = cum[a.nkv], nc = blocks;
    for (int j = t; j < rb.nc; j += team.n) {
        const int lo = j < nc ? u32(entries) * j / nc : entries, hi = j < nc ? u32(entries) * (j + 1) / nc : entries;
        Seg* out = a.segs + i64(rb.c0 + j * (1 + rb.gap)) * a.seg_stride;
        int k = 0;
        for (int kv = 0; kv < a.nkv; ++kv) {
            const int len = cum[kv + 1] - cum[kv];
            int s, e;
            if (single) {
                const int i = j - j0[kv], pieces = j0[kv + 1] - j0[kv], pairs = (len + 1) / 2;
                if (i < 0 || i >= pieces) continue;
                s = 2 * (pairs * i / pieces); e = min(len, 2 * (pairs * (i + 1) / pieces));
            } else {
                s = max(lo, cum[kv]) - cum[kv]; e = min(hi, cum[kv + 1]) - cum[kv];
                if (s >= e) continue;
            }
            const int part = slot[kv] < 0 ? -1 : slot[kv] + j - j0[kv];
            out[k++] = Seg{b * a.nkv + kv, rb.slot * a.nkv + kv, s, e, part, rb.len, listed ? b * a.nkv + kv : -1, s ? 0 : fold[kv]};
        }
        if (k < a.seg_stride) out[k].qg = -1;
    }
}
}  // namespace g5
