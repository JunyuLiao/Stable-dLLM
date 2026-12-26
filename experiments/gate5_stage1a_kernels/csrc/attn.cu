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
// it helps to merge: it owns a few rows and channels of the pass, waits until all partial results of their query group are
// there and combines them. (All blocks of the launch run at the same time, one per SM, so waiting for each other is safe.)
//
// With keys and values in the cache the loop reaches about 72% of the tensor cores' peak. What limits it are the instructions next
// to the products, so the softmax does without the running maximum of the usual online form: the weights are relative to a
// reference score that stays the same (see ``weigh``). The machine code should stay below 64 KB: only that much is there when a kernel
// starts, and the rest has to come from the L2 cache or from HBM. So steps that run once are written as loops.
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
    char* part;                     // partial results, PART bytes per slot; those of a query group: [SHARES][piece][SHARE]
    float* total;                   // [qgroup][128] log2 of the softmax sum of every row, or null
    i64 ldkv;                       // elements between KV heads
    int stride, list_cap, nkv, qgroups;
    bool early;                     // the work table is older than the kernel before this one: load old tiles at once
    bool once;                      // a single request with one row block: no other block reads the same tiles
    float scale2;                   // softmax scale * log2(e)
};
// A query group has SHARES shares: a warp's 16 rows, 16 channels each. In a partial result a share takes SHARE bytes: 8 values of every thread
// (2 rows x 2 neighbouring channels, twice, 8 channels apart), relative to the row's mass and as 16-bit floats, which are 8 times finer than
// the output; then the log2 of the masses of the 16 rows. The pieces of a share are neighbours, so whoever merges it loads one range.
constexpr int SHARES = 64, SHARE = 512 + 64, PART = SHARES * SHARE;
struct Stage { int entry[2], keys[2], last, spare[3]; u64 bits[2][8]; };      // two tiles: entry, visible keys; last ones of the segment
static_assert(sizeof(Stage) % 16 == 0);                                       // bulk copies need this alignment

// The merge in the shared memory of a block: the shares [x, y) that lie in the stages, and where the partial results of each query group are
constexpr int NEAR = 16;
struct Near { int at, first, count, pieces; };                                  // offset of the first one; shares [first, first + count)
struct Merge { int x, y, last, late, group, spare[3]; Near near[NEAR]; };      // ``group``: the query group of the first entry
struct Fold { float z[2], y[8]; };                                             // two rows: sum of the masses, sums of 4 values each
static_assert(sizeof(Merge) % 16 == 0);

constexpr int A_ST = 3, A_TILE = 32768, A_KV = 2 * A_TILE, A_Q = A_ST * A_KV, A_META = A_Q + 32768, A_ZERO = A_META + A_ST * int(sizeof(Stage)), A_SEG = A_ZERO + 1024,
              A_MERGE = A_SEG + 3 * int(sizeof(Seg)), A_BAR = A_MERGE + int(sizeof(Merge)), A_BYTES = A_BAR + (4 * A_ST + 4) * 8;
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
#pragma unroll 1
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
// The scores once more by ordinary arithmetic, for a warp that has to change its reference. ``q``, ``k``: as for ``score``. (Eight sums at a
// time enter at the end of the array and move down: a loop cannot index registers.)
G5D void rescore(float (&S)[64], char const* q, char const* k) {
    const int t = threadIdx.x, t0 = t & 3, row = ((t & 31) >> 2) + ((t >> 1) & 48);
#pragma unroll
    for (int i = 0; i < 64; ++i) S[i] = 0.f;
#pragma unroll 1
    for (int h = 0; h < 64; h += 8) {
#pragma unroll
        for (int i = 0; i < 56; ++i) S[i] = S[i + 8];
#pragma unroll
        for (int i = 56; i < 64; ++i) S[i] = 0.f;
#pragma unroll 1
        for (int c = 0; c < 128; c += 2) {
            const u32 qa = pair_at(q, 64, row, c), qb = pair_at(q, 64, row + 8, c);
#pragma unroll
            for (int i = 0; i < 8; i += 4)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const u32 kk = pair_at(k, 128, 2 * (h + i) + 2 * t0 + e, c);
                    S[56 + i + e] += lo(qa) * lo(kk) + hi(qa) * hi(kk);
                    S[58 + i + e] += lo(qb) * lo(kk) + hi(qb) * hi(kk);
                }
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
// The warpgroup's rows of query group ``qg``: partial result ``part`` (see ``Seg``), or the output by way of ``y0`` (its half of the query
// buffer, which no warp of it multiplies with any more). ``id``: the warpgroup's barrier.
G5D void finish(AttnArgs const& a, int qg, int part, BF* y0, Sums& y, int id) {
    const int t = threadIdx.x, tt = t & 127, t0 = t & 3, t1 = (t & 31) >> 2, wp = tt >> 5, half = (t >> 7) & 1;
    float f[2];
#pragma unroll
    for (int v = 0; v < 2; ++v) {
        y.z[v] = shfl_sum<2>(y.z[v]);
        f[v] = y.z[v] > 0.f ? 1.f / y.z[v] : 0.f;
    }
    if (part >= 0) {
        const int slot = part & 4095, k = part >> 12 & 255, step = (part >> 20) * SHARE;
        char* p = a.part + i64(slot - k) * PART + (half * 32 + wp * 8) * step + k * SHARE;                 // the eight shares of this warp
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float const* o = y.O + 8 * i;
            reinterpret_cast<uint4*>(p + i * step)[t & 31] = make_uint4(half2(o[0] * f[0], o[1] * f[0]), half2(o[2] * f[1], o[3] * f[1]),
                                                                       half2(o[4] * f[0], o[5] * f[0]), half2(o[6] * f[1], o[7] * f[1]));
        }
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const float m = f[v] > 0.f ? fmaf(y.m[v], a.scale2, lg2(y.z[v]) - LOW_LOG2) : -INFINITY;
#pragma unroll
            for (int i = 0; i < 2; ++i) reinterpret_cast<float*>(p + (2 * t0 + i) * step + 512)[t1 + 8 * v] = m;
        }
        proxy_fence_all();                                                         // other blocks load it by asynchronous copies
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
// The loader's part: waits for the partial results of the block's shares and copies them into the stages, which must be free. A round takes as
// many shares as fit; more than one is rare. ``full``, ``empty``: barriers of a round.
G5D void load_shares(AttnArgs const& a, char* buf, u64* full, u64* empty) {
    Merge* m = reinterpret_cast<Merge*>(buf + A_MERGE);
    const int lane = threadIdx.x & 31;
    const u32 all = u32(a.qgroups) * SHARES;
    const int u0 = all * blockIdx.x / gridDim.x, u1 = all * (blockIdx.x + 1) / gridDim.x, group = u0 / SHARES, qg = group + lane;
    const bool mine = lane < NEAR && qg * SHARES < u1;                             // a lane per query group
    Span sp{0, 0, 0};
    if (mine) sp = a.span[qg];
    int late = sp.pieces < 0 || sp.pieces > A_Q / SHARE;                           // a wrong table must not hang the device: the rows become NaN
    if (late) sp.pieces = 0;
    if (sp.pieces) {
        const long long t0 = clock64();
        while (!late && (fresh(a.work + qg) & 0xffff) != 2 * sp.fresh) late = clock64() - t0 > 2000000000ll;
        const int n = min(u1, (qg + 1) * SHARES) - max(u0, qg * SHARES);           // signs off; the last one leaves the counter at 0
        if (int(atomicAdd(a.work + qg, u32(n) << 16) >> 16) + n == SHARES) a.work[qg] = 0;
    }
    if (late) *a.error = 1;
    late = __any_sync(0xffffffff, late);
    proxy_fence_all();
    const int end = mine ? min(u1, (qg + 1) * SHARES) : 0, bytes = sp.pieces * SHARE;
    u32 ph = 0;
    for (int x = u0;; ph ^= 1) {
        if (lane == 0 && x > u0) mbar_wait(empty, ph ^ 1);
        // Every lane finds the room for its query group: behind the groups before it, and as many of its shares as fit.
        const int first = max(x, qg * SHARES), left = max(0, end - first);
        int sum = left * bytes;
#pragma unroll 1
        for (int d = 1; d < 32; d <<= 1) {
            const int z = __shfl_up_sync(0xffffffff, sum, d);
            if (lane >= d) sum += z;
        }
        const int at = sum - left * bytes, room = max(0, A_Q - at), fit = left * bytes <= room ? left : room / bytes;
        const u32 over = __ballot_sync(0xffffffff, fit < left);                    // the round ends with the first share that does not fit
        const int stop = over ? __ffs(over) - 1 : 31, n = lane <= stop ? fit : 0, y = over ? __shfl_sync(0xffffffff, first + fit, stop) : u1;
        const int total = __shfl_sync(0xffffffff, at + n * bytes, stop);
        if (mine) m->near[lane] = Near{at, first, n, sp.pieces};
        __syncwarp();
        if (lane == 0) {
            m->x = x; m->y = y; m->last = y == u1; m->late = late; m->group = group;
            if (total) mbar_expect(full, total);
            else mbar_arrive(full);
        }
        __syncwarp();
        if (n > 0 && bytes) bulk(buf + at, a.part + i64(sp.first) * PART + (first - qg * SHARES) * bytes, n * bytes, full);
        if (y == u1) return;
        x = y;
    }
}
// The consumers' part, all 256 threads. A warp takes every eighth share of a round. If there are few, a team of warps splits the partial
// results of a share and adds up its sums in ``swap``: free memory of which each warpgroup writes only its half.
G5D void merge(AttnArgs const& a, char* buf, char* swap, u64* full, u64* empty) {
    Merge const* m = reinterpret_cast<Merge const*>(buf + A_MERGE);
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    auto sums = [&](int t) { return reinterpret_cast<Fold*>(swap + (t >> 7) * 16384) + (t & 127); };
    for (u32 ph = 0;; ph ^= 1) {
        mbar_wait(full, ph);
        const int y = m->y, n = y - m->x, log = n > 4 ? 0 : n > 2 ? 1 : n > 1 ? 2 : 3, team = 1 << log, member = warp & (team - 1);
#pragma unroll 1
        for (int u = m->x + (warp >> log); u < y; u += 8) {
            Near const& near = m->near[u / SHARES - m->group];
            const int pieces = near.pieces;
            if (!pieces) continue;                                                 // written directly
            char const* part = buf + near.at + (u - near.first) * pieces * SHARE;
            auto mass = [&](int p, int v) { return reinterpret_cast<float const*>(part + p * SHARE + 512)[(lane >> 2) + 8 * v]; };
            float m0 = -INFINITY, m1 = -INFINITY;                                  // the largest masses are the reference
#pragma unroll 1
            for (int p = 0; p < pieces; ++p) { m0 = fmaxf(m0, mass(p, 0)); m1 = fmaxf(m1, mass(p, 1)); }
            Fold f{{0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
            for (int p = member; p < pieces; p += team) {
                const float w0 = mass(p, 0) > -INFINITY ? ex2(mass(p, 0) - m0) : 0.f, w1 = mass(p, 1) > -INFINITY ? ex2(mass(p, 1) - m1) : 0.f;
                f.z[0] += w0; f.z[1] += w1;
                const uint4 x = reinterpret_cast<uint4 const*>(part + p * SHARE)[lane];
                const u32 h[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) f.y[i] = fmaf(half_at(h[i >> 1], i & 1), i & 2 ? w1 : w0, f.y[i]);
            }
            if (team > 1) {
                *sums(t) = f;
                bar(6 + (warp >> log), 32 * team);
                if (member) break;
#pragma unroll 1
                for (int j = 1; j < team; ++j) {
                    Fold const& g = *sums(t + 32 * j);
                    f.z[0] += g.z[0]; f.z[1] += g.z[1];
#pragma unroll
                    for (int i = 0; i < 8; ++i) f.y[i] += g.y[i];
                }
            }
            const int qg = u / SHARES;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const int row = (u >> 5 & 1) * 64 + (u >> 3 & 3) * 16 + 8 * v + (lane >> 2);
                const float s = m->late ? NAN : f.z[v] > 0.f ? 1.f / f.z[v] : 0.f;
                if (a.total && !(u & 7) && !(lane & 3)) a.total[i64(qg) * 128 + row] = f.z[v] > 0.f ? (v ? m1 : m0) + lg2(f.z[v]) : -INFINITY;
                BF* o = a.out + ((i64(qg / a.nkv) * 32 + (row & 31)) * a.nkv * 4 + (qg % a.nkv) * 4 + (row >> 5)) * 128 + (u & 7) * 16 + 2 * (lane & 3);
                *reinterpret_cast<u32*>(o) = pack2(f.y[2 * v] * s, f.y[2 * v + 1] * s);
                *reinterpret_cast<u32*>(o + 8) = pack2(f.y[4 + 2 * v] * s, f.y[5 + 2 * v] * s);
            }
        }
        if (m->last) return;
        __syncwarp();
        if (lane == 0) mbar_arrive(empty);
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
    u64 *qfull = vempty + A_ST, *qempty = qfull + 1, *mfull = qfull + 2, *mempty = qfull + 3;                                     // queries; the merge
    Stage* meta = reinterpret_cast<Stage*>(buf + A_META);
    Seg* seg = reinterpret_cast<Seg*>(buf + A_SEG);
    const int t = threadIdx.x;
    if (t == 256) {
        for (int s = 0; s < A_ST; ++s) { mbar_init(kfull + s, 1); mbar_init(kempty + s, 8); mbar_init(vfull + s, 1); mbar_init(vempty + s, 8); }
        mbar_init(qfull, 1); mbar_init(qempty, 8); mbar_init(mfull, 1); mbar_init(mempty, 8);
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
            const bool over = w.qg < 0;                                            // no more segments: the consumers only get the record
            const int ahead = u ? 2 * A_ST - 2 : 2 * A_ST;                         // tiles that find room before the queries are due
            bool closed = true;
            u32 mine = 0;
#pragma unroll 1
            for (int i = over ? 0 : w.begin;; i += 2) {
                const bool done = over || i >= w.end, two = i + 1 < w.end;
                u32 e0 = u32(i) << 4 | 15u, e1 = u32(i + 1) << 4 | 15u;
                if (MODE && !done && w.list >= 0) {                                // the warp reads 32 entries at a time
                    const int j = (i - w.begin) & 31;
                    if (j == 0) mine = i + lane < w.end ? a.lists[i64(w.list) * a.list_cap + i + lane] : 0;
                    e0 = __shfl_sync(0xffffffff, mine, j);
                    e1 = __shfl_sync(0xffffffff, mine, j + 1);
                }
                const int k0 = int(e0 >> 4) * 64, k1 = int(e1 >> 4) * 64;
                // Opens the segment for the consumers: its record and its queries. The kernel before this one writes at most the last 64 visible
                // keys and values.
                if (closed && (done || i - w.begin >= ahead || (early && (two ? k1 : k0) + 128 > w.len))) {
                    if (early) in_order();
                    early = closed = false;
                    if (u) mbar_wait(qempty, (u - 1) & 1);
                    if (lane < WORDS) reinterpret_cast<int*>(seg + (u & 1))[lane] = own[lane];
                    __syncwarp();
                    if (lane == 0) {
                        if (over) mbar_arrive(qfull);
                        else mbar_expect(qfull, 32768);
#pragma unroll 1
                        for (int i = 0; i < 4 && !over; ++i) tma3(&a.q, buf + A_Q + i * 8192, qfull, (i & 1) * 64, (i >> 1) * 64, w.qg);
                    }
                }
                if (done) break;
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
                            if (!h || two) tma3(&a.k, buf + s * A_KV + c * 16384 + h * 8192, kfull + s, c * 64, key, w.kv, MODE != 2 && a.once);
                        if (masked) bulk(m.bits[h], a.bits + (i64(w.list) * a.list_cap + (key >> 6)) * 8, 64, kfull + s);
                    }
                    // Without a second tile the values of the first one fill its place: weight 0 times what is left there may be NaN.
                    mbar_wait(vempty + s, ph ^ 1);
                    mbar_expect(vfull + s, A_TILE);
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 2; ++c) tma3(&a.v, buf + s * A_KV + A_TILE + h * 16384 + c * 8192, vfull + s, c * 64, h && two ? k1 : k0, w.kv, MODE != 2 && a.once);
                }
                if (++s == A_ST) { s = 0; ph ^= 1; }
            }
            if (over) break;
        }
#pragma unroll 1
        for (int i = 0; i < A_ST; ++i) {                                           // until all stages are free
            if (lane == 0) { mbar_wait(kempty + s, ph ^ 1); mbar_wait(vempty + s, ph ^ 1); }
            if (++s == A_ST) { s = 0; ph ^= 1; }
        }
        load_shares(a, buf, mfull, mempty);
        return;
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
#pragma unroll 1
            for (bool redo = false;; redo = true) {
                hide<MODE>(S, meta[s], w);
                // With token masks the reference follows every step instead: no weight becomes too large, and ``rescore`` finds no registers there.
                if (MODE == 2 || redo || !based) { refer(a.scale2, S, y, r); based = y.m[0] > -1e29f; }
                if (weigh(a.scale2, S, y) || MODE == 2 || redo) break;             // (nearly always at once)
                rescore(S, buf + A_Q + wg() * 16384, buf + s * A_KV);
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
            u32 P[32], values = kv + A_Q;                                          // the first step gathers weights of 0, from the queries
#pragma unroll
            for (int i = 0; i < 32; ++i) P[i] = 0;
            int prev = -1;                                                         // the step whose values are due next
            do {
                float S[64];
                pin(S); pin(P); pin(y.O);
                if (prev >= 0) mbar_wait(vfull + prev, at.phase_of(prev));
                wg_fence();
                if (!MODE) bar(4 + wg(), 256);
                score(S, again(q), kv + at.stage() * A_KV);
                gather(P, values, y.O);
                if (!MODE) bar_arrive(5 - wg(), 256);                              // the other warpgroup's turn
                wg_wait<1>();
                pin(S);
                float r[2];
                weights(S, r);
                wg_wait<0>();
                pin(y.O); pin(P);
                settle(S, P, y.O, r);
                if (prev >= 0) release(vempty + prev);
                prev = at.stage();
                values = kv + prev * A_KV + A_TILE;
                at.next();
                // The chain still holds the values of stage ``prev``. When the ring comes back to it (only skipped steps since), the
                // loader waits for them, so the chain ends here and releases them.
                found = false;
                while (more && !found && (!MODE || at.stage() != prev)) found = wanted();
            } while (found);
            pin(P); pin(y.O);
            mbar_wait(vfull + prev, at.phase_of(prev));
            wg_fence();
            gather(P, values, y.O);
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
    merge(a, buf, buf + A_Q, mfull, mempty);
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
    if (qgroups > blocks * (NEAR - 2)) return -1;                                  // a block merges for up to NEAR query groups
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
    a.ldkv = cap * 128; a.stride = stride; a.list_cap = list_cap; a.nkv = nkv; a.qgroups = qgroups; a.early = early; a.scale2 = scale2; a.once = qgroups <= nkv;
    const auto fn = mode == 0 ? attn_kernel<0> : mode == 1 ? attn_kernel<1> : attn_kernel<2>;
    return launch_in(Place{2, true}, fn, dim3(blocks), 384, A_BYTES, static_cast<cudaStream_t>(stream), a);
}
