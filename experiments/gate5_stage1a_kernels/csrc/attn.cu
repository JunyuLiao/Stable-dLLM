// SPDX-License-Identifier: Apache-2.0
// Exact grouped-query attention for block-diffusion decode steps (head width 128, 4 query heads per KV head, 32 rows).
//
// A query group is the 4 heads x 32 rows = 128 rows that share a KV head, so every key and value tile (64 tokens) is read
// from HBM once per KV head, also when the four heads keep different tiles: a tile is loaded if any head keeps it, and a
// head that did not keep it gives it zero weight. The same kernel therefore runs
//   * dense passes          every tile, all heads;
//   * sparse passes         a list of (tile, 4-bit head mask) entries, with token 0 folded in exactly (no copy) for the
//                           heads that did not keep tile 0;
//   * token-masked passes   one 64-bit mask per tile, head and half block (16 rows), used only to evaluate other methods.
// In a pass that commits a block and starts the next one, the clean and the live rows are two query groups over the same
// keys. The work table gives them blocks that go through these keys side by side, so the L2 cache serves one of the two.
//
// Work arrives as a table of segments in device memory (``Seg``), so one captured graph serves any lengths, lists and mix
// of requests, and the host or the selection kernel can balance the load: a block runs the segments
// ``segs[block][0], segs[block][1], ...`` up to the first one with ``qg < 0``, two tiles (128 keys) per step. A segment that
// covers its whole list writes the output directly; otherwise it writes a partial result. When a block has no segments left
// it helps to merge: every warpgroup owns a few rows and channels of the pass, waits until all partial results of their query
// group are there and combines them. (All blocks of the launch run at the same time, one per SM, so waiting for each other
// is safe.)
//
// With keys and values in the cache the loop reaches about 72% of the tensor cores' peak. What limits it are the instructions next
// to the products, so the softmax does without the running maximum of the usual online form: the weights are relative to a
// reference score that stays the same (see ``weigh``).
#include "g5.cuh"

namespace g5 {
struct AttnArgs {
    CUtensorMap q, k, v;            // [qgroup, 128, 128], [kv, cap, 128] x 2
    BF const *qp, *kp, *vp;
    Seg const* segs;                // [block][stride]
    Span const* span;               // [qgroup]
    u32* error;                     // set when a wait was given up
    u32* work;                      // [qgroup] finished half pieces (low 16 bits) and merged shares (high); 0 between launches
    u32 const* lists;               // [list][list_cap]  (tile << 4) | head mask
    u64 const* bits;                // [list][tile][8] token masks of (head, 16 rows) (token-masked mode)
    BF* out;                        // [row block][32][heads][128]
    char* part;                     // [slot][PART] partial results in the order of ``Sums``: [half][value / 4][thread], then the rows' masses
    float* total;                   // [qgroup][128] log2 of the softmax sum of every row, or null
    i64 ldkv;                       // elements between KV heads
    int stride, list_cap, nkv, qgroups;
    bool early;                     // the work table is older than the kernel before this one: load old tiles at once
    float scale2;                   // softmax scale * log2(e)
};
constexpr int PART_MASS = 128 * 128 * 4, PART = PART_MASS + 256 * 8;           // bytes: the values, all of a partial result
struct Stage { int entry[2], keys[2], last, spare[3]; u64 bits[2][8]; };      // two tiles: entry, visible keys; last ones of the segment
static_assert(sizeof(Stage) % 16 == 0);                                       // bulk copies need this alignment

G5D int again(int x) { asm volatile("" : "+r"(x)); return x; }                // derive values from ``x`` here instead of keeping them in registers

// The merge: a query group has SHARES shares, 8 values of 32 threads each. Shared memory of a warpgroup: the spans of the query groups
// that it helps with, whether a wait for them was given up, and sums that its warps exchange.
constexpr int SHARES = 64, NEAR = 8;
struct Fold { float m[2], z[2], y[8]; };                                       // two rows: log2 of the largest mass so far; sums relative to it
struct Merge { Span near[NEAR]; int late, spare; Fold sums[128]; };

constexpr int A_ST = 3, A_TILE = 32768, A_KV = 2 * A_TILE, A_Q = A_ST * A_KV, A_META = A_Q + 32768, A_ZERO = A_META + A_ST * int(sizeof(Stage)), A_SEG = A_ZERO + 1024,
              A_BAR = (A_SEG + 3 * int(sizeof(Seg)) + 7) & ~7, A_BYTES = A_BAR + (4 * A_ST + 2) * 8;
static_assert(A_BYTES <= SMEM_MAX);

// ------------------------------------------------------------------------------------------------ the arithmetic
// A warpgroup computes 64 rows (2 heads x 32); a thread holds 2 of them (t1 + 8 v1 + 16 w), with 32 output channels each.
struct Sums { float O[64], m[2], z[2]; };                                          // sum of P V; reference score; this thread's part of the sum of P
G5D int head_of(int t) { return (t >> 6) & 3; }                                   // constant within a warp

// Weights are 2^(score - reference) * LOW, with the largest score of the first keys that a row saw as its reference.
constexpr float LOW_LOG2 = -60.f, LOW = 0x1p-60f;
// Two neighbouring channels ``c``, ``c + 1`` of a row; its 128 channels lie in two halves of ``lines`` lines, swizzled.
G5D u32 pair_at(char const* p, int lines, int line, int c) {
    return *reinterpret_cast<u32 const*>(p + ((c >> 6) * lines + line) * 128 + ((((c >> 3) ^ line) & 7) << 4) + (c & 6) * 2);
}
// Token 0 as a further term of the softmax, for heads that did not keep tile 0. ``q``: the warpgroup's queries, ``zero``: key and value of
// token 0, all in shared memory. No product may be in flight.
G5D void add_first_token(AttnArgs const& a, Seg const& w, char const* q, BF const* zero, Sums& y) {
    const int t = threadIdx.x, t0 = t & 3, row = ((t & 31) >> 2) + ((t >> 1) & 48);
    if (!((w.fold >> head_of(t)) & 1)) return;
    float d[2] = {0.f, 0.f}, g[2], r[2];
#pragma unroll 4
    for (int c = 2 * t0; c < 128; c += 8) {
        const u32 k = *reinterpret_cast<u32 const*>(zero + c), qa = pair_at(q, 64, row, c), qb = pair_at(q, 64, row + 8, c);
        d[0] += lo(qa) * lo(k) + hi(qa) * hi(k);
        d[1] += lo(qb) * lo(k) + hi(qb) * hi(k);
    }
#pragma unroll
    for (int v = 0; v < 2; ++v) {
        d[v] = shfl_sum<2>(d[v]);
        const float mx = fmaxf(y.m[v], d[v]);
        r[v] = ex2((y.m[v] - mx) * a.scale2);
        g[v] = ex2((d[v] - mx) * a.scale2) * LOW;
        y.m[v] = mx;
        y.z[v] = y.z[v] * r[v] + (t0 ? 0.f : g[v]);
    }
#pragma unroll
    for (int j = 0; j < 64; j += 4) {
        const u32 x = *reinterpret_cast<u32 const*>(zero + 128 + 2 * j + 2 * t0);
        y.O[j] = fmaf(lo(x), g[0], y.O[j] * r[0]); y.O[j + 1] = fmaf(hi(x), g[0], y.O[j + 1] * r[0]);
        y.O[j + 2] = fmaf(lo(x), g[1], y.O[j + 2] * r[1]); y.O[j + 3] = fmaf(hi(x), g[1], y.O[j + 3] * r[1]);
    }
}
// S = Q K^T and O += P V for 128 keys; addresses in shared memory. The keys of both tiles lie behind each other per 64 channels.
G5D void score(float (&S)[64], u32 q, u32 k) {
#pragma unroll
    for (int c = 0; c < 8; ++c) mma_ss<128>(desc(q + (c >> 2) * 8192 + (c & 3) * 32), desc(k + (c >> 2) * 16384 + (c & 3) * 32), S, c);
    wg_commit();
}
G5D void gather(u32 const (&P)[32], u32 v, float (&O)[64]) {
#pragma unroll
    for (int c = 0; c < 8; ++c) mma_rs<128>(P + 4 * c, desc(v + (c >> 2) * 16384 + (c & 3) * 2048, 8192), O);
    wg_commit();
}
// Scores of keys that a head may not see become -inf: all keys of a tile that it did not keep.
template <int MODE> G5D void hide(float (&S)[64], Stage const& st, Seg const& w) {
    const int t = threadIdx.x, t0 = t & 3, head = head_of(t);
    auto key_of = [&](int j) { return 8 * (j >> 2) + 2 * t0 + (j & 1); };           // key (of its tile) of accumulator register j (of 32)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int e = st.entry[h], nk = !MODE || (e >> head) & 1 ? st.keys[h] : 0;
        if (MODE == 2 && w.list >= 0) {
            u32 const* keep = reinterpret_cast<u32 const*>(st.bits[h]) + 4 * head + ((t >> 4) & 2);
            const u32 k0 = keep[0], k1 = keep[1];
#pragma unroll
            for (int j = 0; j < 32; ++j)
                if (!(((j < 16 ? k0 : k1) >> (key_of(j) & 31)) & 1)) S[32 * h + j] = -INFINITY;
        }
        if (nk < 64) {
#pragma unroll
            for (int j = 0; j < 32; ++j)
                if (key_of(j) >= nk) S[32 * h + j] = -INFINITY;
        }
        if (const int first = w.fold - (e >> 4) * 64; MODE == 2 && first > 0) {
#pragma unroll
            for (int j = 0; j < 32; ++j)
                if (key_of(j) < first) S[32 * h + j] = -INFINITY;
        }
    }
}
// Softmax weights of 128 keys for the two rows of this thread, in place. A later score may exceed the reference by 150 (log2) before
// its weight becomes too large, and a weight that vanishes is below 2^-66 of the largest one. So the reference can stay: no maximum
// over every tile, no rescaling of the sums, and no exchange between threads until the end. ``refer`` sets the reference (``r``:
// factors that bring the sums so far to it). ``weigh`` returns false, and leaves the sums alone, if a weight of the warp is too large.
G5D void refer(float scale2, float const (&S)[64], Sums& y, float (&r)[2]) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
        float mx = S[2 * v];
#pragma unroll
        for (int j = 1; j < 32; ++j) mx = fmaxf(mx, S[4 * (j >> 1) + 2 * v + (j & 1)]);
        mx = fmaxf(shfl_max<2>(mx), y.m[v]);
        r[v] = ex2((y.m[v] - mx) * scale2);
        y.m[v] = mx;
        y.z[v] *= r[v];
    }
}
G5D bool weigh(float scale2, float (&S)[64], Sums& y) {
    const float c0 = LOW_LOG2 - y.m[0] * scale2, c1 = LOW_LOG2 - y.m[1] * scale2;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 64; j += 4) {
        S[j] = ex2(fmaf(S[j], scale2, c0)); S[j + 1] = ex2(fmaf(S[j + 1], scale2, c0));
        S[j + 2] = ex2(fmaf(S[j + 2], scale2, c1)); S[j + 3] = ex2(fmaf(S[j + 3], scale2, c1));
        s0 += S[j]; s0 += S[j + 1]; s1 += S[j + 2]; s1 += S[j + 3];
    }
    if (!__all_sync(0xffffffff, s0 + s1 < 1e30f)) return false;
    y.z[0] += s0; y.z[1] += s1;
    return true;
}
// The scores once more by ordinary arithmetic, for a warp that has to change its reference. ``q``, ``k``: as for ``score``. (Eight sums at
// a time: the products in flight leave few registers.)
G5D void rescore(float (&S)[64], char const* q, char const* k) {
    const int t = threadIdx.x, t0 = t & 3, row = ((t & 31) >> 2) + ((t >> 1) & 48);
#pragma unroll
    for (int i = 0; i < 64; ++i) S[i] = 0.f;
#pragma unroll
    for (int h = 0; h < 64; h += 8)
        for (int c = 0; c < 128; c += 2) {
            const u32 qa = pair_at(q, 64, row, c), qb = pair_at(q, 64, row + 8, c);
#pragma unroll
            for (int i = h; i < h + 8; i += 4)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const u32 kk = pair_at(k, 128, 2 * i + 2 * t0 + e, c);
                    S[i + e] += lo(qa) * lo(kk) + hi(qa) * hi(kk);
                    S[i + 2 + e] += lo(qb) * lo(kk) + hi(qb) * hi(kk);
                }
        }
}
// Scales the sums and packs the weights for the next product. No product may be in flight.
G5D void settle(float const (&S)[64], u32 (&P)[32], float (&O)[64], float const (&r)[2]) {
    if (r[0] != 1.f || r[1] != 1.f)
#pragma unroll
        for (int j = 0; j < 64; j += 4) { O[j] *= r[0]; O[j + 1] *= r[0]; O[j + 2] *= r[1]; O[j + 3] *= r[1]; }
#pragma unroll
    for (int j = 0; j < 32; ++j) P[j] = pack2(S[2 * j], S[2 * j + 1]);
}
// The warpgroup's rows of query group ``qg``: partial result ``part``, or the output by way of ``y0`` (its half of the query buffer, which
// no warp of it multiplies with any more). ``id``: the warpgroup's barrier.
G5D void finish(AttnArgs const& a, int qg, int part, BF* y0, Sums& y, int id) {
    const int t = threadIdx.x, tt = t & 127, t0 = t & 3, t1 = (t & 31) >> 2, wp = tt >> 5, half = (t >> 7) & 1;
    float f[2];
#pragma unroll
    for (int v = 0; v < 2; ++v) {
        y.z[v] = shfl_sum<2>(y.z[v]);
        f[v] = y.z[v] > 0.f ? 1.f / y.z[v] : 0.f;
    }
    if (part >= 0) {
        char* p = a.part + i64(part) * PART + (half * 2048 + tt) * 16;
#pragma unroll
        for (int r = 0; r < 16; ++r)
            reinterpret_cast<float4*>(p)[r * 128] = make_float4(y.O[4 * r] * f[0], y.O[4 * r + 1] * f[0], y.O[4 * r + 2] * f[1], y.O[4 * r + 3] * f[1]);
        float2 m;
        m.x = f[0] > 0.f ? fmaf(y.m[0], a.scale2, lg2(y.z[0]) - LOW_LOG2) : -INFINITY;
        m.y = f[1] > 0.f ? fmaf(y.m[1], a.scale2, lg2(y.z[1]) - LOW_LOG2) : -INFINITY;
        reinterpret_cast<float2*>(a.part + i64(part) * PART + PART_MASS)[t] = m;
        __threadfence();                                                           // the partial result first, then the count
        bar(id, 128);
        if (tt == 0) atomicAdd(a.work + qg, 1u);
        return;
    }
    bar(id, 128);
#pragma unroll
    for (int j = 0; j < 64; j += 2) {
        const int v1 = (j >> 1) & 1, row = t1 + 8 * v1 + 16 * wp, col = 8 * (j >> 2) + 2 * t0;
        *reinterpret_cast<u32*>(y0 + row * 128 + col) = pack2(y.O[j] * f[v1], y.O[j + 1] * f[v1]);
    }
    bar(id, 128);
    BF* o = a.out + (i64(qg / a.nkv) * 32 * a.nkv * 4 + (qg % a.nkv) * 4) * 128;
    for (int j = tt; j < 1024; j += 128) {                                         // 64 rows x 16 chunks of 16 bytes
        const int row = half * 64 + (j >> 4);
        *reinterpret_cast<uint4*>(o + (i64(row & 31) * a.nkv * 4 + (row >> 5)) * 128 + 8 * (j & 15)) = reinterpret_cast<uint4 const*>(y0)[j];
    }
    proxy_fence();                                                                 // the buffer is loaded again
    bar(id, 128);
}

// ------------------------------------------------------------------------------------------------ merging partial results
// Share ``u`` = values [8 j, 8 j + 8) of the 32 threads of one warp, for its two rows: a lane of the merging warp per thread.
G5D float mass(float m, float mx) { return m > -INFINITY ? ex2(m - mx) : 0.f; }
G5D Fold nothing() { return Fold{{-INFINITY, -INFINITY}, {0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}}; }
G5D void join(Fold& f, Fold const& g) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
        const float mx = fmaxf(f.m[v], g.m[v]), r = mass(f.m[v], mx), w = mass(g.m[v], mx);
        f.m[v] = mx;
        f.z[v] = fmaf(g.z[v], w, f.z[v] * r);
#pragma unroll
        for (int c = 0; c < 4; ++c) { const int i = 4 * (c >> 1) + 2 * v + (c & 1); f.y[i] = fmaf(g.y[i], w, f.y[i] * r); }
    }
}
struct Part { float4 x[2]; float2 m; };                                        // a lane's part of a partial result, all of mass 1
G5D Part fetch(AttnArgs const& a, int slot, int u) {
    const int thread = (u >> 5 & 1) * 128 + (u >> 3 & 3) * 32 + (threadIdx.x & 31);
    char const *b = a.part + i64(slot) * PART, *x = b + ((u >> 5 & 1) * 2048 + (u & 7) * 256 + (thread & 127)) * 16;
    return Part{{as_float4(seen4(x)), as_float4(seen4(x + 2048))}, seen2(b + PART_MASS + thread * 8)};
}
G5D void add(Fold& f, Part const& y) {
    join(f, Fold{{y.m.x, y.m.y}, {1.f, 1.f}, {y.x[0].x, y.x[0].y, y.x[0].z, y.x[0].w, y.x[1].x, y.x[1].y, y.x[1].z, y.x[1].w}});
}
G5D void put(AttnArgs const& a, int u, Fold const& f, bool late) {
    const int lane = threadIdx.x & 31, qg = u / SHARES;
#pragma unroll
    for (int v = 0; v < 2; ++v) {
        const int row = (u >> 5 & 1) * 64 + (u >> 3 & 3) * 16 + 8 * v + (lane >> 2);
        const float s = late ? NAN : f.z[v] > 0.f ? 1.f / f.z[v] : 0.f;
        if (a.total && !(u & 7) && !(lane & 3)) a.total[i64(qg) * 128 + row] = f.z[v] > 0.f ? f.m[v] + lg2(f.z[v]) : -INFINITY;
        BF* o = a.out + ((i64(qg / a.nkv) * 32 + (row & 31)) * a.nkv * 4 + (qg % a.nkv) * 4 + (row >> 5)) * 128 + (u & 7) * 16 + 2 * (lane & 3);
        *reinterpret_cast<u32*>(o) = pack2(f.y[2 * v] * s, f.y[2 * v + 1] * s);
        *reinterpret_cast<u32*>(o + 8) = pack2(f.y[4 + 2 * v] * s, f.y[5 + 2 * v] * s);
    }
}
// A warp takes every fourth share and goes through all their partial results, with up to K of them on the way.
G5D void merge_shares(AttnArgs const& a, Merge const& g, int u0, int u1) {
    constexpr int K = 8;
    int u = u0 + ((threadIdx.x >> 5) & 3), p = 0;                                  // the next one: share, piece
    auto span = [&](int v) { return g.near[v / SHARES - u0 / SHARES]; };
    while (u < u1 && !span(u).pieces) u += 4;
    Fold f = nothing();
    while (u < u1) {
        Part y[K];
        int of[K];                                                                 // its share, the complement if it is the last one, u1: none
#pragma unroll
        for (int k = 0; k < K; ++k) {
            of[k] = u1;
            if (u >= u1) continue;
            const Span sp = span(u);
            y[k] = fetch(a, sp.first + p, u);
            of[k] = ++p < sp.pieces ? u : ~u;
            if (p < sp.pieces) continue;
            p = 0;
            do u += 4; while (u < u1 && !span(u).pieces);
        }
#pragma unroll
        for (int k = 0; k < K; ++k) {
            if (of[k] == u1) break;
            add(f, y[k]);
            if (of[k] < 0) { put(a, ~of[k], f, g.late); f = nothing(); }
        }
    }
}
// ``team`` warps split the partial results of a share.
G5D void merge_split(AttnArgs const& a, Merge& g, int u0, int u1, int team, int id) {
    constexpr int K = 8;
    const int t = threadIdx.x & 127, wp = t >> 5, u = u0 + wp / team, i = wp % team;
    const Span sp = u < u1 ? g.near[u / SHARES - u0 / SHARES] : Span{0, 0, 0};
    const int end = sp.pieces * (i + 1) / team;
    Fold f = nothing();
    for (int p = sp.pieces * i / team; p < end; p += K) {
        Part y[K];
#pragma unroll
        for (int k = 0; k < K; ++k)
            if (p + k < end) y[k] = fetch(a, sp.first + p + k, u);
#pragma unroll
        for (int k = 0; k < K; ++k)
            if (p + k < end) add(f, y[k]);
    }
    if (i) g.sums[t] = f;
    bar(id, 128);
    if (i || !sp.pieces) return;
    for (int j = 1; j < team; ++j) join(f, g.sums[t + 32 * j]);
    put(a, u, f, g.late);
}
// The 128 threads with barrier ``id`` merge shares [u0, u1); ``most``: the largest number of shares that a warpgroup of the launch has.
G5D void merge(AttnArgs const& a, Merge& g, int u0, int u1, int most, int id) {
    if (u0 == u1) return;                                                          // more warpgroups than shares: the counters may be reset already
    const int t = threadIdx.x & 127, lane = t & 31, qg = u0 / SHARES + lane;
    const bool mine = t < NEAR && qg * SHARES < u1;
    const Span sp = mine ? a.span[qg] : Span{0, 0, 0};
    if (t < 32) {                                                                  // a lane per query group waits for its partial results
        int late = 0;
        const long long t0 = clock64();
        while (sp.pieces && (fresh(a.work + qg) & 0xffff) != 2 * sp.fresh)
            if (clock64() - t0 > 2000000000ll) { late = 1; *a.error = 1; break; }  // a wrong table must not hang the device: the rows become NaN
        if (mine) g.near[lane] = sp;
        const bool any = __any_sync(0xffffffff, late);
        if (lane == 0) g.late = any;
    }
    bar(id, 128);
    if (most <= 2) merge_split(a, g, u0, u1, 4 / most, id);
    else merge_shares(a, g, u0, u1);
    if (sp.pieces) {                                                               // signs off; the last one leaves the counter at 0
        const int n = min(u1, (qg + 1) * SHARES) - max(u0, qg * SHARES);
        if (int(atomicAdd(a.work + qg, u32(n) << 16) >> 16) + n == SHARES) a.work[qg] = 0;
    }
}

// ------------------------------------------------------------------------------------------------ the kernel
// A consumer's place in the ring of stages and the parity of its segment, in one register: stage (2 bits), phase of the stage's barriers, parity
struct Ring {
    u32 x;
    G5D int stage() const { return x & 3; }
    G5D u32 phase() const { return x >> 2 & 1; }
    G5D int segment() const { return x >> 3 & 1; }
    G5D void next() { x = stage() == A_ST - 1 ? (x & ~3u) ^ 4 : x + 1; }
    G5D void turn() { x ^= 8; }
    G5D u32 phase_of(int before) const { return phase() ^ u32(before >= stage()); }     // of a stage that was passed less than a turn ago
};
// Two warpgroups multiply and one warp loads. A warpgroup overlaps the products of successive steps, and in passes over every tile
// the two issue theirs in turn, so that one computes weights while the other's products run. There is one buffer for queries: the
// first tiles of a segment (and token 0) go ahead of its queries, which are loaded as soon as both warpgroups are done with the
// segment before it.
template <int MODE> __global__ void __launch_bounds__(384, 1) attn_kernel(const __grid_constant__ AttnArgs a) {
    extern __shared__ __align__(1024) char buf[];
    u64 *kfull = reinterpret_cast<u64*>(buf + A_BAR), *kempty = kfull + A_ST, *vfull = kempty + A_ST, *vempty = vfull + A_ST;     // keys, values of a stage
    u64 *qfull = vempty + A_ST, *qempty = qfull + 1;
    Stage* meta = reinterpret_cast<Stage*>(buf + A_META);
    Seg* seg = reinterpret_cast<Seg*>(buf + A_SEG);
    const int t = threadIdx.x;
    if (t == 256) {
        for (int s = 0; s < A_ST; ++s) { mbar_init(kfull + s, 1); mbar_init(kempty + s, 8); mbar_init(vfull + s, 1); mbar_init(vempty + s, 8); }
        mbar_init(qfull, 1); mbar_init(qempty, 8);
    }
    __syncthreads();
    int s = 0;
    u32 ph = 0;
    // ---------------------------------------------------------------- producer: one warp, lane 0 issues the loads
    if (t >= 256) {
        regs_dec<40>();
        if (t >= 288) return;
        const int lane = t & 31;
        bool early = a.early;                                                      // this launch may still overlap the one before it
        if (!early) in_order();
        int* own = reinterpret_cast<int*>(seg + 2);                                // the loader's copy of the segment record
        Seg const& w = seg[2];
        constexpr int WORDS = sizeof(Seg) / 4;
        for (int u = 0;; ++u) {
            __syncwarp();                                                          // every lane is done with the last record
            if (lane < WORDS) own[lane] = reinterpret_cast<int const*>(a.segs + i64(blockIdx.x) * a.stride + u)[lane];
            __syncwarp();
            // Opens the segment for the consumers: its record and its queries.
            bool closed = true;
            auto open = [&] {
                if (early) in_order();
                early = closed = false;
                if (u) mbar_wait(qempty, (u - 1) & 1);
                if (lane < WORDS) reinterpret_cast<int*>(seg + (u & 1))[lane] = own[lane];
                __syncwarp();
                if (lane) return;
                if (w.qg < 0) { mbar_arrive(qfull); return; }
                mbar_expect(qfull, 32768);
#pragma unroll
                for (int i = 0; i < 4; ++i) tma3(&a.q, buf + A_Q + i * 8192, qfull, (i & 1) * 64, (i >> 1) * 64, w.qg);
            };
            if (w.qg < 0) { open(); return; }
            const int ahead = u ? 2 * A_ST - 2 : 2 * A_ST;                         // tiles that find room before the queries are due
            u32 mine = 0;
            for (int i = w.begin; i < w.end; i += 2) {
                const bool two = i + 1 < w.end;
                u32 e0 = u32(i) << 4 | 15u, e1 = u32(i + 1) << 4 | 15u;
                if (MODE && w.list >= 0) {                                         // the warp reads 32 entries at a time
                    const int j = (i - w.begin) & 31;
                    if (j == 0) mine = i + lane < w.end ? a.lists[i64(w.list) * a.list_cap + i + lane] : 0;
                    e0 = __shfl_sync(0xffffffff, mine, j);
                    e1 = __shfl_sync(0xffffffff, mine, j + 1);
                }
                const int k0 = int(e0 >> 4) * 64, k1 = int(e1 >> 4) * 64;
                // the kernel before this one writes at most the last 64 visible keys and values
                if (closed && (i - w.begin >= ahead || (early && (two ? k1 : k0) + 128 > w.len))) open();
                if (lane == 0) {
                    const bool masked = MODE == 2 && w.list >= 0;
                    mbar_wait(kempty + s, ph ^ 1);
                    Stage& m = meta[s];
                    m.entry[0] = int(e0); m.entry[1] = two ? int(e1) : 0;
                    m.keys[0] = min(64, w.len - k0); m.keys[1] = two ? min(64, w.len - k1) : 0;
                    m.last = i + 2 >= w.end;
                    const bool zero = MODE == 1 && w.fold && i == w.begin;
                    mbar_expect(kfull + s, (two ? A_TILE : A_TILE / 2) + (masked ? 128 : 0) + (zero ? 512 : 0));
                    if (zero) {
                        bulk(buf + A_ZERO + (u & 1) * 512, a.kp + w.kv * a.ldkv, 256, kfull + s);
                        bulk(buf + A_ZERO + (u & 1) * 512 + 256, a.vp + w.kv * a.ldkv, 256, kfull + s);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int key = h && two ? k1 : k0;
#pragma unroll
                        for (int c = 0; c < 2; ++c)
                            if (!h || two) tma3(&a.k, buf + s * A_KV + c * 16384 + h * 8192, kfull + s, c * 64, key, w.kv);
                        if (masked) bulk(m.bits[h], a.bits + (i64(w.list) * a.list_cap + (key >> 6)) * 8, 64, kfull + s);
                    }
                    // Without a second tile the values of the first one fill its place: weight 0 times what is left there may be NaN.
                    mbar_wait(vempty + s, ph ^ 1);
                    mbar_expect(vfull + s, A_TILE);
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 2; ++c) tma3(&a.v, buf + s * A_KV + A_TILE + h * 16384 + c * 8192, vfull + s, c * 64, h && two ? k1 : k0, w.kv);
                }
                if (++s == A_ST) { s = 0; ph ^= 1; }
            }
            if (closed) open();
        }
    }
    // ---------------------------------------------------------------- consumers
    regs_inc<232>();
    const int lane = t & 31, mine = 3 << (head_of(t) & 2);
    auto wg = [&] { return again(t) >> 7; };
    auto release = [&](u64* b) { if (lane == 0) mbar_arrive(b); };
    if (!MODE && wg()) bar_arrive(4, 256);                                         // the first warpgroup starts
    Ring at{0};
    for (;; at.turn()) {
        mbar_wait(qfull, at.segment());
        Seg const& w = seg[at.segment()];                                          // the segment record stays in shared memory
        if (w.qg < 0) break;
        const u32 kv = sp(buf), q = kv + A_Q + wg() * 16384;
        Sums y;
        y.m[0] = y.m[1] = -1e30f; y.z[0] = y.z[1] = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i) y.O[i] = 0.f;
        pin(y.O);
        bool more = true, based = false;                                           // the segment has further steps; the warp's rows have a reference score
        auto weights = [&](float (&S)[64], float (&r)[2]) {                        // makes them from the scores; ``r``: factors for the sums so far
            r[0] = r[1] = 1.f;
            const int s = at.stage();
            hide<MODE>(S, meta[s], w);
            // With token masks the reference follows every step instead: no weight becomes too large, and ``rescore`` finds no registers there.
            if (MODE == 2 || !based) { refer(a.scale2, S, y, r); based = y.m[0] > -1e29f; }
            if (!weigh(a.scale2, S, y) && MODE != 2) {                             // (rare)
                rescore(S, buf + A_Q + wg() * 16384, buf + s * A_KV);
                hide<MODE>(S, meta[s], w);
                refer(a.scale2, S, y, r);
                weigh(a.scale2, S, y);
            }
            release(kempty + s);
        };
        // steps that neither head of this warpgroup keeps are only released
        auto wanted = [&] {
            const int s = at.stage();
            mbar_wait(kfull + s, at.phase());
            more = !meta[s].last;
            if (!MODE || ((meta[s].entry[0] | meta[s].entry[1]) & mine)) return true;
            release(kempty + s);
            // Signs off the values, too, which only the other warpgroup reads. That may still lag behind and use what lay here before:
            // this must not count for the round before.
            if (lane == 0) { mbar_wait(vempty + s, at.phase() ^ 1); mbar_arrive(vempty + s); }
            at.next();
            return false;
        };
        while (more) {                                                             // one round = a chain of overlapped steps
            bool found = false;
            while (more && !found) found = wanted();
            if (!found) break;
            u32 P[32];
            {
                float S[64];
                pin(S);
                wg_fence();
                score(S, again(q), kv + at.stage() * A_KV);
                wg_wait<0>();
                pin(S);
                float r[2];
                weights(S, r);
                settle(S, P, y.O, r);
            }
            int prev = at.stage();                                                 // the step whose values are due next
            at.next();
            // The chain still holds the values of stage ``prev``. When the ring comes back to it (only skipped steps since), the
            // loader waits for them, so the chain ends here and releases them.
            while (more && (!MODE || at.stage() != prev)) {
                if (!wanted()) continue;
                float S[64];
                pin(S); pin(P); pin(y.O);
                mbar_wait(vfull + prev, at.phase_of(prev));
                wg_fence();
                if (!MODE) bar(4 + wg(), 256);
                score(S, again(q), kv + at.stage() * A_KV);
                gather(P, kv + prev * A_KV + A_TILE, y.O);
                if (!MODE) bar_arrive(5 - wg(), 256);                              // the other warpgroup's turn
                wg_wait<1>();
                pin(S);
                float r[2];
                weights(S, r);
                wg_wait<0>();
                pin(y.O); pin(P);
                settle(S, P, y.O, r);
                release(vempty + prev);
                prev = at.stage();
                at.next();
            }
            pin(P); pin(y.O);
            mbar_wait(vfull + prev, at.phase_of(prev));
            wg_fence();
            gather(P, kv + again(prev) * A_KV + A_TILE, y.O);
            wg_wait<0>();
            pin(y.O);
            release(vempty + prev);
        }
        if (MODE == 1) add_first_token(a, w, buf + A_Q + wg() * 16384, reinterpret_cast<BF const*>(buf + A_ZERO + at.segment() * 512), y);
        const bool direct = w.part >= 0;                                           // the results do not go by way of the query buffer
        __syncwarp();
        if (direct) release(qempty);
        finish(a, w.qg, w.part, reinterpret_cast<BF*>(buf + A_Q + wg() * 16384), y, 1 + wg());
        if (!direct) release(qempty);
    }
    // ---------------------------------------------------------------- merge: this warpgroup's part of the rows and channels
    bar(3, 256);                                                                   // all stages are free
    const i64 shares = i64(a.qgroups) * SHARES, me = i64(blockIdx.x) * 2 + wg(), all = i64(gridDim.x) * 2;
    merge(a, reinterpret_cast<Merge*>(buf)[wg()], int(shares * me / all), int(shares * (me + 1) / all), int((shares + all - 1) / all), 1 + wg());
}
}  // namespace g5

using namespace g5;
// ``mode``: 0 every tile, 1 tile lists with token 0 folded in, 2 token masks. ``work``: 1 + qgroups words, an error flag and the
// counters (all 0 before the first launch). ``part``: ``slots`` partial results of PART bytes. ``early``: the work table is older than the
// kernel before this one. Blocks run in clusters of two, i.e. on neighbouring SMs: tables let 2 i and 2 i + 1 read the same tiles.
extern "C" int g5_attn(int mode, void const* q, int qgroups, void const* k, void const* v, int kvs, i64 cap, void const* segs, void const* span,
                       void* work, int stride, int blocks, void const* lists, void const* bits, int list_cap, void* out, void* part, int slots,
                       void* total, int nkv, float scale2, int early, void* stream) {
    if (blocks > sm_count() || blocks % 2) return -3;                              // blocks wait for each other: all must fit at once
    if (qgroups > 2 * blocks * (NEAR - 2)) return -1;                              // a warpgroup merges for up to NEAR query groups
    AttnArgs a{};
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    if (map3d(&a.q, q, T, 2, 128, 128, qgroups, 128, 128 * 128, 64) || map3d(&a.k, k, T, 2, 128, cap, kvs, 128, cap * 128, 64) ||
        map3d(&a.v, v, T, 2, 128, cap, kvs, 128, cap * 128, 64))
        return -2;
    a.qp = static_cast<BF const*>(q); a.kp = static_cast<BF const*>(k); a.vp = static_cast<BF const*>(v);
    a.segs = static_cast<Seg const*>(segs); a.span = static_cast<Span const*>(span);
    a.error = static_cast<u32*>(work); a.work = a.error + 1;
    a.lists = static_cast<u32 const*>(lists); a.bits = static_cast<u64 const*>(bits);
    a.out = static_cast<BF*>(out); a.part = static_cast<char*>(part); a.total = static_cast<float*>(total);
    a.ldkv = cap * 128; a.stride = stride; a.list_cap = list_cap; a.nkv = nkv; a.qgroups = qgroups; a.early = early; a.scale2 = scale2;
    const auto fn = mode == 0 ? attn_kernel<0> : mode == 1 ? attn_kernel<1> : attn_kernel<2>;
    return launch_in(Place{2, true}, fn, dim3(blocks), 384, A_BYTES, static_cast<cudaStream_t>(stream), a);
}
