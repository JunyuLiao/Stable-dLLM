// SPDX-License-Identifier: Apache-2.0
// Tile selection of a refresh step in one launch (head width 128, 4 query heads per KV head, 32 rows per head):
//
//   1. scan   log-sum-exp of every KV64 tile and row, from the FP8 copy of the keys (the last tiles exactly from the BF16
//             keys). Bound by reading the FP8 keys from HBM.
//   2. rank   per head: normalise, move token 0 into the always-kept mass, sort the tiles, priorities and their histogram.
//   3. pack   per request: take the best ``pick`` priorities over all heads (at most ``cap`` per head), then write the
//             union lists of each KV head and the work table of the attention kernel.
//
// All blocks of the launch run at the same time, one per SM. A block takes its share of one step after the other and waits,
// through counters in device memory, until the inputs of that share are complete. The scan is divided evenly over the blocks
// whichever requests select in this pass.
//
// Semantics are those of the frozen chain (``fast_lse`` -> ``select_principled``, form ``r1_geo_row``, token-0 fold). Sums
// follow the same order as the frozen Triton kernels, so the kept tiles are bit-identical, not just close. A minimum
// number of kept tokens (``k_min``) only changes ``pick`` and ``cap`` in the row-block table: no extra launch.
#include "pick.cuh"
#include "table.cuh"

namespace g5 {
struct SelectArgs {
    CUtensorMap k8, q, k;           // [kv][cap8][128] FP8, [qgroup][128][128], [kv][cap][128]
    BF const *qp, *kp;
    float const* chan;              // [kv][128] scales of the FP8 keys
    RowBlock const* rb;
    float* lm;                      // [head][tcap][32] log-sum-exp
    int* error;                     // set when a wait was given up
    // Passed on between the steps, all 0 between launches:
    int *scanned, *ranked;          // [qgroup] tiles scanned (low 16 bits) and heads ranked (high); [row block] heads ranked
    u32* peak;                      // [head][32] largest log mass of each row, as an ordered integer
    int* hist;                      // [row block][BINS] number of priorities per bin
    float* score;                   // [head][stride] priorities, non-increasing up to rounding, one per rank
    int* tile;                      // [head][stride]
    u32* lists;                     // [qgroup][tcap]  (tile << 4) | head mask, ascending tiles
    int* count;                     // [qgroup][2]: entries of the list, kept (head, optional tile) pairs
    Table table;
    i64 ldkv;
    int rows, tcap, stride;
    float scale, scale2;            // softmax scale; times log2(e)
    bool once;                      // a single request: the keys push nothing else out of the L2 cache
    bool scan_only;                 // to time the scan alone: nothing is passed on
    G5D void peaks(int qg, int r0, float const (&v)[2]) const;
    G5D void done(int qg, int tiles) const { if (!scan_only) atomicAdd(scanned + qg, tiles); }
};
constexpr int EXACT = 4, TEAMS = 3;                                                // blocks that do the always-kept tiles; pairs of warpgroups
constexpr int S_ST = 24, S_Q8 = S_ST * 8192, S_ZERO = S_Q8 + 16384, ZERO = 8192 + 256, S_ROOM = 225 << 10, S_ROW = S_ROOM, S_BAR = S_ROW + 512,
              S_READY = S_BAR + 2 * S_ST * 8, S_PLAN = S_READY + 32, S_BYTES = SMEM_MAX;
static_assert(S_ZERO + 2 * ZERO <= S_ROOM);

constexpr int BINS = 2048, BIN_SHIFT = 17, BIN_BASE = (0x40000000 >> BIN_SHIFT) - BINS;         // 64 bins per power of two, 2^-31 to 2
G5D int bin_of(int bits) { return min(max((bits >> BIN_SHIFT) - BIN_BASE, 0), BINS - 1); }      // of a priority (a float >= 0)
G5D u32 rising(float x) { const int i = __float_as_int(x); return u32(i ^ ((i >> 31) & 0x7fffffff)) ^ 0x80000000u; }    // ordered integer
G5D float unrising(u32 y) { const int i = int(y ^ 0x80000000u); return __int_as_float(i ^ ((i >> 31) & 0x7fffffff)); }

G5D void SelectArgs::peaks(int qg, int r0, float const (&v)[2]) const {            // rows r0 and r0 + 8 of a KV head's 128
    if (scan_only) return;
    atomicMax(peak + i64(qg) * 128 + r0, rising(v[0]));
    atomicMax(peak + i64(qg) * 128 + r0 + 8, rising(v[1]));
}

// The selecting requests of a pass, in order, and the optional tiles of one of their KV heads before each of them.
struct Plan { int n, row[32], before[33]; };
G5D void make_plan(Plan& p, RowBlock const* rb, int rows) {                        // one warp
    const int r = threadIdx.x & 31;
    int m = 0, on = 0;
    if (r < rows) {
        const uint4 a = *reinterpret_cast<uint4 const*>(rb + r);
        on = (int(a.w) & RB_SELECT) != 0;
        m = on ? rb[r].m0 : 0;
    }
    int sum = m;
#pragma unroll 1
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, sum, d);
        if (r >= d) sum += y;
    }
    const u32 votes = __ballot_sync(0xffffffff, on);
    const int k = __popc(votes & ((1u << r) - 1));
    if (on) { p.row[k] = r; p.before[k] = sum - m; }
    if (r == 31) { p.n = __popc(votes); p.before[p.n] = sum; }
}
// The scan as one line of tiles (request by request, KV head by KV head): the piece that starts at ``pos``.
struct Piece { int b, kv, first, n; };                                             // row block, KV head, tiles [first, first + n)
G5D Piece piece(Plan const& p, int nkv, int pos, int end) {
    int j = 0;
    while (pos >= p.before[j + 1] * nkv) ++j;
    const int m0 = p.before[j + 1] - p.before[j], off = pos - p.before[j] * nkv, kv = off / m0, first = off - kv * m0;
    return {p.row[j], kv, first, min(m0 - first, end - pos)};
}

// ------------------------------------------------------------------------------------------------ 1. scan
// Queries of a group in FP8: times the channel scales of the keys, with one scale per row.
template <int C> G5D void queries(SelectArgs const& a, char* buf, int qg, int kv, int t) {
    float* row_s = reinterpret_cast<float*>(buf + S_ROW);
#pragma unroll 1
    for (int i = t; i < 1024; i += C) {                                            // 8 threads x 16 values per row
        const int row = i >> 3, c = i & 7;
        uint4 const* q = reinterpret_cast<uint4 const*>(a.qp + (i64(qg) * 128 + row) * 128 + 16 * c);
        float4 const* f = reinterpret_cast<float4 const*>(a.chan + i64(kv) * 128 + 16 * c);
        float x[16], top = 0.f, s = 0.f, inv = 0.f;
        {
            const uint4 q0 = q[0], q1 = q[1];
            const float4 f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
            const u32 w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const float g[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w, f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = ((j & 1) ? hi(w[j >> 1]) : lo(w[j >> 1])) * g[j];
        }
        uint4 y = make_uint4(0, 0, 0, 0);
#pragma unroll 1
        for (int h = 0; h < 4; ++h) {                                              // the two halves of ``x`` twice: first the scale, then FP8
            if (h < 2) {
#pragma unroll
                for (int j = 0; j < 8; ++j) top = fmaxf(top, fabsf(x[j]));
            } else {
                u32 z[2] = {0, 0};
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    const float2 g = make_float2(fminf(fmaxf(div_by(x[j], s, inv), -448.f), 448.f), fminf(fmaxf(div_by(x[j + 1], s, inv), -448.f), 448.f));
                    z[j >> 2] |= u32(__nv_cvt_float2_to_fp8x2(g, __NV_SATFINITE, __NV_E4M3)) << (8 * (j & 2));
                }
                y = make_uint4(y.z, y.w, z[0], z[1]);
            }
            if (h == 1) {
                s = div_full(fmaxf(shfl_max<3>(top), 1e-30f), 448.f);
                inv = refined_rcp(s);
                if (c == 0) row_s[row] = s * a.scale2;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) { const float z = x[j]; x[j] = x[j + 8]; x[j + 8] = z; }
        }
        *reinterpret_cast<uint4*>(buf + S_Q8 + row * 128 + ((c ^ (row & 7)) << 4)) = y;
    }
}

// Loader of a scanning block. Optional tiles were written before this pass (a request never selects in the pass that commits its last
// block), so it may run ahead of the previous kernel.
G5D void load_scan(SelectArgs const& a, char* buf, Plan const& plan, int pos, int end) {
    u64 *full = reinterpret_cast<u64*>(buf + S_BAR), *empty = full + S_ST;
    for (int i = 0; pos < end;) {
        const Piece p = piece(plan, a.table.nkv, pos, end);
        const int kv = a.rb[p.b].slot * a.table.nkv + p.kv;
#pragma unroll 1
        for (int k = 0; k < p.n; ++k, ++i) {
            const int s = i % S_ST;
            mbar_wait(empty + s, ((i / S_ST) & 1) ^ 1);
            mbar_expect(full + s, 8192);
            tma3(&a.k8, buf + s * 8192, full + s, 0, (p.first + k) * 64, kv, a.once);
        }
        pos += p.n;
    }
}
// Loader of a block that does always-kept tiles (at most two per KV head), exactly from the BF16 keys: every EXACT-th KV head from ``g`` on.
// A stage holds 32 KB of queries and the tiles.
template <int PAIRS> G5D void load_exact(SelectArgs const& a, char* buf, Plan const& plan, int g, int groups) {
    u64 *full = reinterpret_cast<u64*>(buf + S_BAR), *empty = full + S_ST;
    const int nkv = a.table.nkv;
    for (int j = 0; g < groups; ++j, g += EXACT) {
        const int b = plan.row[u32(g) / u32(nkv)], s = j % PAIRS, h = g & (nkv - 1);                 // (nkv is a power of two)
        const RowBlock rb = a.rb[b];
        const int tiles = ((rb.len + 63) >> 6) - rb.m0;
        char* d = buf + s * 65536;
        mbar_wait(empty + s, ((j / PAIRS) & 1) ^ 1);
        mbar_expect(full + s, 32768 + 16384 * tiles);
#pragma unroll 1
        for (int i = 0; i < 4; ++i) tma3(&a.q, d + i * 8192, full + s, (i & 1) * 64, (i >> 1) * 64, b * nkv + h);
#pragma unroll 1
        for (int i = 0; i < 2 * tiles; ++i) tma3(&a.k, d + 32768 + i * 8192, full + s, (i & 1) * 64, (rb.m0 + (i >> 1)) * 64, rb.slot * nkv + h);
    }
}
// The workers of both kinds of blocks. Pairs of warpgroups take the tiles of a piece in turn, one warpgroup rows 0-63, the other 64-127.
// ``g`` >= 0: always-kept tiles, a KV head at a time.
template <int PAIRS> G5D void scan(SelectArgs const& a, char* buf, Plan const& plan, int t, int pos, int end, int g, int groups) {
    constexpr int C = 256 * PAIRS;
    u64 *full = reinterpret_cast<u64*>(buf + S_BAR), *empty = full + S_ST;
    float const* row_s = reinterpret_cast<float*>(buf + S_ROW);
    const int nkv = a.table.nkv, wg = t >> 7, half = wg & 1, pair = wg >> 1, lane = t & 31, t0 = lane & 3;
    const int r0 = half * 64 + 16 * ((t & 127) >> 5) + (lane >> 2);
    const u32 base = sp(buf);
    const bool exact = g >= 0;
#pragma unroll 1
    for (int seq = 0, j = 0; exact ? g < groups : pos < end; ++j) {
        Piece p;
        if (exact) {
            p.b = plan.row[u32(g) / u32(nkv)]; p.kv = g & (nkv - 1);
            p.first = a.rb[p.b].m0; p.n = ((a.rb[p.b].len + 63) >> 6) - p.first;
            seq = 0;
        } else {
            p = piece(plan, nkv, pos, end);
        }
        const int qg = p.b * nkv + p.kv, len = a.rb[p.b].len;
        const u32 stage = base + j % PAIRS * 65536;                                // of an always-kept piece
        float rsc[2] = {a.scale2, a.scale2};
        if (exact) {
            mbar_wait(full + j % PAIRS, (j / PAIRS) & 1);
        } else {
            queries<C>(a, buf, qg, a.rb[p.b].slot * nkv + p.kv, t);
            proxy_fence();
            bar(1, C);
            rsc[0] = row_s[r0]; rsc[1] = row_s[r0 + 8];
        }
        float* out = a.lm + ((qg * 4 + (r0 >> 5)) * a.tcap + p.first - seq) * 32 + (r0 & 31);
        float top[2] = {-INFINITY, -INFINITY};
#pragma unroll 1
        for (int i = seq + (pair + PAIRS - seq % PAIRS) % PAIRS; i < seq + p.n; i += PAIRS) {
            const int s = i % S_ST;
            float S[32], v[2];
            if (!exact) mbar_wait(full + s, (i / S_ST) & 1);
            pin(S);
            wg_fence();
            if (exact) {
                const u64 dq = desc(stage + half * 16384), dk = desc(stage + 32768 + i * 16384);
#pragma unroll
                for (int c = 0; c < 8; ++c) mma_ss<64>(dq + 2 * (c & 3) + 512 * (c >> 2), dk + 2 * (c & 3) + 512 * (c >> 2), S, c);
            } else {
                const u64 dq = desc(base + S_Q8 + half * 8192), dk = desc(base + s * 8192);
#pragma unroll
                for (int c = 0; c < 4; ++c) mma_ss<64, true>(dq + 2 * c, dk + 2 * c, S, c);
            }
            wg_commit();
            wg_wait<0>();
            pin(S);
            if (!exact) {
                if (lane == 0) mbar_arrive(empty + s);
            } else if (const int nk = len - (p.first + i) * 64; nk < 64) {
#pragma unroll
                for (int c = 0; c < 32; ++c)
                    if (8 * (c >> 2) + 2 * t0 + (c & 1) >= nk) S[c] = -INFINITY;
            }
            tile_lse(S, rsc, v, exact);
            if (t0 == 0) { out[i * 32] = v[0]; out[i * 32 + 8] = v[1]; }
            top[0] = fmaxf(top[0], v[0]);
            top[1] = fmaxf(top[1], v[1]);
        }
        if (t0 == 0) a.peaks(qg, r0, top);
        proxy_fence_all();                                                         // other blocks load the log masses by an asynchronous copy
        __threadfence();
        bar(1, C);
        if (exact && lane == 0 && wg < 2) mbar_arrive(empty + j % PAIRS);
        if (t == 0) a.done(qg, p.n);
        seq += p.n;
        pos += p.n;
        g += EXACT;
    }
}

// ------------------------------------------------------------------------------------------------ 2. rank
// ``p[i]``: a value of item ``i`` in this lane's row. Returns the maximum over the 32 rows of item ``lane / (32 / N)``. Every step
// halves the items of a lane, so 32 items cost 31 shuffles instead of 160.
template <int N, int BIT = 16> G5D float top_of_rows(float (&p)[N]) {
    float q[N > 1 ? N / 2 : 1];
    if constexpr (N > 1) {
        const bool up = threadIdx.x & BIT;
#pragma unroll
        for (int i = 0; i < N / 2; ++i)
            q[i] = fmaxf(up ? p[i + N / 2] : p[i], __shfl_xor_sync(0xffffffff, up ? p[i] : p[i + N / 2], BIT));
        return top_of_rows<N / 2, BIT / 2>(q);
    } else if constexpr (BIT > 0) {
        q[0] = fmaxf(p[0], __shfl_xor_sync(0xffffffff, p[0], BIT));
        return top_of_rows<1, BIT / 2>(q);
    } else {
        return p[0];
    }
}
// Merges groups of four neighbouring lists, each sorted from the largest to the smallest key; equal keys of an earlier list
// come first. ``size``: length of a list (a power of two; the last one may be shorter), ``n``: length of all lists together.
G5D void merge4(int const* key, u16 const* who, int* key_out, u16* who_out, int size, int n, int t, int threads) {
    const int log = __ffs(size) - 1;
#pragma unroll 1
    for (int e = t; e < n; e += threads) {
        const int x = key[e], l = e >> log, l0 = l & ~3;
        int at[3], len[3], bound[3], k[3] = {0, 0, 0};
#pragma unroll
        for (int f = 0; f < 3; ++f) {                                              // the other three lists
            const int o = l0 + f + (l0 + f >= l);
            at[f] = o << log;
            len[f] = min(max(n - at[f], 0), size);
            bound[f] = x - (o < l);
        }
#pragma unroll 1
        for (int step = size >> 1; step; step >>= 1)                               // how many of their keys come first
#pragma unroll
            for (int f = 0; f < 3; ++f)
                if (k[f] + step <= len[f] && key[at[f] + k[f] + step - 1] > bound[f]) k[f] += step;
#pragma unroll
        for (int f = 0; f < 3; ++f)
            if (k[f] < len[f] && key[at[f] + k[f]] > bound[f]) ++k[f];
        const int out = (l0 << log) + (e & (size - 1)) + k[0] + k[1] + k[2];
        key_out[out] = x;
        who_out[out] = who[e];
    }
}

// The queries of head ``j`` of the pass (32 rows) and its key of token 0 go to memory that the scan leaves alone, so the first ones can be
// loaded ahead. One thread of team ``me``.
G5D void load_zero(SelectArgs const& a, char* buf, Plan const& plan, int j, int me) {
    const int nkv = a.table.nkv, nh = 4 * nkv;                                     // (a power of two)
    if (j >= plan.n * nh) return;
    const int b = plan.row[j >> __ffs(nh) - 1], h = j & (nh - 1);
    u64* got = reinterpret_cast<u64*>(buf + S_READY) + 2 + me;
    if (!(a.rb[b].flags & RB_BOS)) { mbar_arrive(got); return; }
    mbar_expect(got, ZERO);
    bulk(buf + S_ZERO + me * ZERO, a.qp + (i64(b) * nh + h) * 32 * 128, 8192, got);
    bulk(buf + S_ZERO + me * ZERO + 8192, a.kp + (i64(a.rb[b].slot) * nkv + (h >> 2)) * a.ldkv, 256, got);
}
// Ranks the optional tiles of every head. A block has one team of 16 warps, or two of eight if there are more heads than blocks
// (not for very long contexts, whose tables need the whole shared memory). Lane = row of the head throughout. The log masses come through
// shared memory: all at once if they fit, otherwise in windows and twice.
enum { TOTAL = 0, MAND = 1, PB = 2, DOT = 3, KEPT = 4, R_ROWS = 8 };
constexpr int TWO_TEAMS = 1024;                                                    // most tiles for two teams in a block
G5D int team_warps(SelectArgs const& a, Plan const& plan) { return plan.n * 4 * a.table.nkv > int(gridDim.x) && a.tcap <= TWO_TEAMS ? 8 : 16; }
G5D void rank_heads(SelectArgs const& a, char* buf, Plan const& plan, int t, int warps) {
    const int threads = 32 * warps, me = t / threads, room = S_ZERO / 16 * warps, most = warps == 16 ? 2048 : TWO_TEAMS;
    const int nkv = a.table.nkv, nh = 4 * nkv, heads = plan.n * nh, step = 16 / warps * gridDim.x;
    // shared memory of a team: values per row, sums per residue (tile mod 32), two sets of sorted keys and their tiles, sums per group of
    // ranks, and the window
    constexpr int PART = R_ROWS * 128, KEY = PART + 32 * 128;
    const int at_order = KEY + 8 * most, at_sums = at_order + 4 * most, at_here = at_sums + 16 * most, window = (room - at_here) / 4096 * 32;
    const Team team{2 + me, threads};
    u64 *ready = reinterpret_cast<u64*>(buf + S_READY) + me, *got = ready + 2;
    BF const *q = reinterpret_cast<BF const*>(buf + S_ZERO + me * ZERO), *k0 = q + 4096;
    char* const all = buf;
    buf += me * room;
    t &= threads - 1;
    const int lane = t & 31, wp = t >> 5;
    using Rows = float (*)[32];
    Rows row = reinterpret_cast<Rows>(buf), part = reinterpret_cast<Rows>(buf + PART), sums = reinterpret_cast<Rows>(buf + at_sums), here = reinterpret_cast<Rows>(buf + at_here);
    auto keys = [&](int i) { return reinterpret_cast<int*>(buf + KEY + i * most * 4); };
    auto order = [&](int i) { return reinterpret_cast<u16*>(buf + at_order + i * most * 2); };
    u32 phase = 0, turn = 0;                                                       // of ``ready`` and ``got``
#pragma unroll 1
    for (int j = blockIdx.x + me * gridDim.x; j < heads; j += step, turn ^= 1) {
        const int b = plan.row[j >> __ffs(nh) - 1], h = j & (nh - 1), qg = b * nkv + (h >> 2), u = b * nh + h;
        const RowBlock rb = a.rb[b];
        const int tiles = (rb.len + 63) >> 6, m0 = rb.m0, cap = min(rb.cap, m0), groups = (cap + 7) >> 3, lists = (m0 + 31) >> 5, slots = lists * 32;
        const bool bos = rb.flags & RB_BOS, near = tiles <= window;
        float const* const far = a.lm + u * a.tcap * 32;                           // [tile][row]
        auto fetch = [&](int first) {                                              // the window from this tile on
            if (t == 0) {
                const int bytes = min(window, tiles - first) * 128;
                mbar_expect(ready, bytes);
                bulk(here, far + first * 32, bytes, ready);
            }
            mbar_wait(ready, phase);
            phase ^= 1;
        };
        mbar_wait(got, turn);
        if (bos && wp < 8) {                                                       // token 0's exact score; here a warp takes four rows
#pragma unroll 1
            for (int r = wp * 4; r < wp * 4 + 4; ++r) {
                float d[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) d[c] = __bfloat162float(q[r * 128 + lane + 32 * c]) * __bfloat162float(k0[lane + 32 * c]);
#pragma unroll 1
                for (int bit = 16; bit; bit >>= 1)
#pragma unroll
                    for (int c = 0; c < 4; ++c) d[c] += __shfl_xor_sync(0xffffffff, d[c], bit);
                if (lane == 0) row[DOT][r] = (d[0] + d[2]) + (d[1] + d[3]);
            }
        }
        if (t == 0) {
            wait_for(a.scanned + qg, 0xffff, tiles, a.error);
            proxy_fence_all();
        }
        team.sync();
        __threadfence();
        if (t == 0) load_zero(a, all, plan, j + step, me);                         // for the next head
        u32* peak = a.peak + u * 32 + lane;
        float shift = unrising(*peak);
        if (shift == -INFINITY) shift = 0.f;
        if (wp < 2) row[KEPT + wp][lane] = m0 + wp < tiles ? expn(far[(m0 + wp) * 32 + lane] - shift) : 0.f;           // always-kept tiles
        // sum of the exponentials per residue, in ascending order: a warp adds up two residues at a time
#pragma unroll 1
        for (int first = 0; first < tiles; first += window) {
            fetch(first);
            const int n = min(window, tiles - first);
#pragma unroll 1
            for (int g = wp; g < 16; g += warps) {
                constexpr int N = 16;                                              // loads at a time
                float s[2] = {0.f, 0.f};
                if (first) { s[0] = part[2 * g][lane]; s[1] = part[2 * g + 1][lane]; }
#pragma unroll 1
                for (int k = 2 * g; k < n; k += N / 2 * 32) {
                    float v[N];
#pragma unroll
                    for (int i = 0; i < N; ++i) v[i] = k + i / 2 * 32 + i % 2 < n ? here[k + i / 2 * 32 + i % 2][lane] : -INFINITY;
#pragma unroll
                    for (int i = 0; i < N; ++i) s[i % 2] += expn(v[i] - shift);
                }
                part[2 * g][lane] = s[0]; part[2 * g + 1][lane] = s[1];
            }
            team.sync();
        }
        if (wp == 0) {
            float y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {                                           // the frozen order of ``tree``: 4, 2, 1, 16, 8
                auto e = [&](int c) { return part[8 * i + c][lane]; };
                y[i] = ((e(0) + e(4)) + (e(2) + e(6))) + ((e(1) + e(5)) + (e(3) + e(7)));
            }
            const float sum = (y[0] + y[2]) + (y[1] + y[3]), m = row[KEPT][lane] + row[KEPT + 1][lane];
            const float total = shift + log_ref(sum);
            float mand = sum > 0.f ? div_full(m, sum) : 1.f, pb = 0.f;
            if (bos) {                                                             // token 0's exact probability
                if (total > -INFINITY) pb = expn(fmaf(a.scale, row[DOT][lane], -total));
                mand += pb;
            }
            row[TOTAL][lane] = total; row[MAND][lane] = mand; row[PB][lane] = pb;
            *peak = 0;
        }
        team.sync();
        const float tot = row[TOTAL][lane], pbos = row[PB][lane];
        const bool live = tot > -INFINITY;
        // The probabilities take the place of the log masses in the window. Rank key of a tile: its largest probability over the rows. Every warp
        // sorts lists of 32 neighbouring tiles ...
#pragma unroll 1
        for (int first = 0; first < m0; first += window) {
            if (!near) fetch(first);
#pragma unroll 1
            for (int l = wp; l < window / 32 && first + l * 32 < m0; l += warps) {
                const int k = first + l * 32;
                Rows x = here + l * 32;
#pragma unroll 1
                for (int d = 0; d < 32; d += 16) {
                    float p[16];
#pragma unroll
                    for (int i = 0; i < 16; ++i) p[i] = k + d + i < m0 ? x[d + i][lane] : -INFINITY;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        p[i] = expn(p[i] - (live ? tot : 0.f));
                        if (i == 0 && k + d == 0 && bos) p[i] = live ? fmaxf(p[i] - pbos, 0.f) : 0.f;
                        x[d + i][lane] = p[i];
                    }
                }
                __syncwarp();
                float4 v[8];
                float top = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = reinterpret_cast<float4 const*>(x[lane])[i];
#pragma unroll
                for (int i = 0; i < 8; ++i) top = fmaxf(top, fmaxf(fmaxf(v[i].x, v[i].y), fmaxf(v[i].z, v[i].w)));
                const int y = __float_as_int(top);
                int rank = 0;
#pragma unroll 4
                for (int d = 1; d < 33; ++d) {                                     // equal keys: the lower tile first (d = 32: itself)
                    const int o = (lane + d) & 31, z = __shfl_sync(0xffffffff, y, o);
                    rank += z > y || (z == y && o < lane);
                }
                keys(0)[k + rank] = y;
                order(0)[k + rank] = u16(k + lane);
            }
            team.sync();
        }
        int now = 0;                                                               // ... and the team merges them
#pragma unroll 1
        for (int size = 32; size < slots; size *= 4, now ^= 1) {
            merge4(keys(now), order(now), keys(now ^ 1), order(now ^ 1), size, slots, t, threads);
            team.sync();
        }
        // Priorities of the first ``cap`` ranks: a warp takes groups of 8 ranks. First the groups' sums, then everything with the sums of
        // all earlier groups.
        // (``div_full`` multiplies by an approximate reciprocal, so one serves all. Not ``rcp``: the assembler would turn 1 / 2^x into 2^-x.)
        const float space = 1.f - row[MAND][lane], inv = div_full(1.f, ex2(0.5f * log2_ref(fmaxf(space, 1e-6f))));
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int c = wp; c < groups; c += warps) {
                int k[8];
                float p[8], y[8], w[8], x[8];                                      // ``x``: running sums within the group
#pragma unroll
                for (int i = 0; i < 8; ++i) k[i] = c * 8 + i < cap && live ? order(now)[c * 8 + i] : -1;
#pragma unroll
                for (int i = 0; i < 8; ++i) p[i] = k[i] < 0 ? -INFINITY : (near ? here[0] : far)[k[i] * 32 + lane];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (!near) p[i] = expn(p[i] - tot);
                    if (!near && k[i] == 0 && bos) p[i] = fmaxf(p[i] - pbos, 0.f);
                    if (k[i] < 0) p[i] = 0.f;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) y[i] = i > 0 ? p[i] + p[i - 1] : p[i];
#pragma unroll
                for (int i = 0; i < 8; ++i) w[i] = i > 1 ? y[i] + y[i - 2] : y[i];
#pragma unroll
                for (int i = 0; i < 8; ++i) x[i] = i > 3 ? w[i] + w[i - 4] : w[i];
                if (!pass) { sums[c][lane] = x[7]; continue; }
                const float before = sums[c][lane];
#pragma unroll
                for (int i = 0; i < 8; ++i) p[i] = live ? (space + (p[i] - (x[i] + before))) * inv : -INFINITY;
                const float z = fmaxf(top_of_rows(p), 0.f);
                const int r = c * 8 + (lane >> 2);
                if (!(lane & 3) && r < cap) {
                    a.score[u * a.stride + r] = z;
                    a.tile[u * a.stride + r] = order(now)[r];
                    atomicAdd(a.hist + b * BINS + bin_of(__float_as_int(z)), 1);
                }
            }
            if (pass) break;
            team.sync();
            if (wp == 0) {
                float run = 0.f;
#pragma unroll 1
                for (int c = 0; c < groups; ++c) { const float y = sums[c][lane]; sums[c][lane] = run; run += y; }
            }
            team.sync();
        }
        __threadfence();
        team.sync();
        if (t == 0) {
            atomicAdd(a.ranked + b, 1);
            if (atomicAdd(a.scanned + qg, 1 << 16) >> 16 == 3) a.scanned[qg] = 0;  // the last of the four heads cleans up
        }
    }
}

// ------------------------------------------------------------------------------------------------ 3. commit and pack
constexpr int P_ACT = 32768, ACT = 512, P_SMALL = P_ACT + ACT * 8, P_X = 65536, P_ENTRIES = 39936;
static_assert(P_X + P_ENTRIES * 4 <= S_ROOM && P_X + 512 * 128 <= S_ROOM);
G5D int part_of(uint4 x, int i) { return int(i == 0 ? x.x : i == 1 ? x.y : i == 2 ? x.z : x.w); }
G5D int prefix_sum(int x) {                                                        // over the lanes of a warp, inclusive
#pragma unroll 1
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, x, d);
        if ((threadIdx.x & 31) >= d) x += y;
    }
    return x;
}
// The union lists of a request from ``map``: [KV head][optional tile] four flags. ``cnt``, ``bal``: scratch, two words per group of 32 tiles;
// ``len``, ``folds``: per KV head the length of the list and the heads that fold token 0.
G5D void write_lists(SelectArgs const& a, u32* map, RowBlock const& rb, int b, int t, Team team, int* cnt, u32* bal, int* len, int* folds) {
    const int lane = t & 31, wp = t >> 5, nkv = a.table.nkv, tiles = (rb.len + 63) >> 6, m0 = rb.m0;
    // Union lists: a warp takes groups of 32 neighbouring tiles
    const int per = (m0 + 31) >> 5, groups = nkv * per;
#pragma unroll 1
    for (int c = wp; c < groups; c += 16) {
        const int kv = u32(c) / u32(per), k = (c - kv * per) * 32 + lane, at = kv * m0 + k;
        const bool in = k < m0;
        u32 y = in ? map[at] : 0;
        y = (y | (y >> 7) | (y >> 14) | (y >> 21)) & 15u;
        if (in) map[at] = y;
        const u32 votes = __ballot_sync(0xffffffff, y != 0);
        int pairs = __popc(y);
#pragma unroll 1
        for (int d = 16; d; d >>= 1) pairs += __shfl_xor_sync(0xffffffff, pairs, d);
        if (lane == 0) { bal[c] = votes; cnt[c] = pairs << 16 | __popc(votes); }
    }
    team.sync();
    if (wp < nkv) {                                                            // a warp per KV head: where its groups start in the list
        int run = 0;
#pragma unroll 1
        for (int c0 = 0; c0 < per; c0 += 32) {
            const int c = wp * per + c0 + lane, y = c0 + lane < per ? cnt[c] : 0, x = prefix_sum(y);
            if (c0 + lane < per) cnt[c] = (run + x - y) & 0xffff;
            run += __shfl_sync(0xffffffff, x, 31);
        }
        const int pairs = run >> 16, qg = b * nkv + wp;
        run &= 0xffff;
        if (lane < tiles - m0) a.lists[i64(qg) * a.tcap + run + lane] = (u32(m0 + lane) << 4) | 15u;
        if (lane == 0) {
            len[wp] = run + tiles - m0;
            a.count[2 * qg] = run + tiles - m0;
            a.count[2 * qg + 1] = pairs;
            folds[wp] = m0 > 0 && (rb.flags & RB_BOS) ? int(15u & ~map[wp * m0]) : 0;
        }
    }
    team.sync();
#pragma unroll 1
    for (int c = wp; c < groups; c += 16) {
        const int kv = u32(c) / u32(per), k = (c - kv * per) * 32 + lane;
        const u32 y = k < m0 ? map[kv * m0 + k] : 0;
        if (y) a.lists[i64(b * nkv + kv) * a.tcap + cnt[c] + __popc(bal[c] & ((1u << lane) - 1))] = (u32(k) << 4) | y;
    }
}
G5D void pack_lists(SelectArgs const& a, char* buf, Plan const& plan, int t) {
    const Team team{4, 512};
    const int lane = t & 31, wp = t >> 5, nkv = a.table.nkv, nh = 4 * nkv, log = __ffs(nh) - 1;       // (nh is a power of two)
    u32* map = reinterpret_cast<u32*>(buf);                                        // [KV head][optional tile] four flags, then a 4-bit mask
    uint2* act = reinterpret_cast<uint2*>(buf + P_ACT);
    int *ws = reinterpret_cast<int*>(buf + P_SMALL), *cut = ws + 16, *cnt = ws + 64, *len = cnt + 512, *folds = len + 16, *dealt = folds + 16;
    u32* bal = reinterpret_cast<u32*>(dealt + DEAL_WORDS);
    for (int i = gridDim.x - 1 - blockIdx.x; i < plan.n; i += gridDim.x) {         // blocks with the fewest heads to rank
        const int b = plan.row[i];
        const RowBlock rb = a.rb[b];
        const int m0 = rb.m0, cap = min(rb.cap, m0), n = nh * cap, nv = ((cap + 3) >> 2) * nh;
#pragma unroll 1
        for (int k = t; k < (nkv * m0 + 3) >> 2; k += 512) reinterpret_cast<uint4*>(map)[k] = make_uint4(0, 0, 0, 0);
        if (t == 0) {
            cut[3] = 0;
            wait_for(a.ranked + b, -1, nh, a.error);
            a.ranked[b] = 0;
        }
        team.sync();
        __threadfence();
        // Priorities come in the order (rank, head), which also decides ties. Four neighbouring ranks of a head are one load; a thread
        // takes four of them at a time by way of shared memory, ``mine``: [4] priorities, [4] tiles.
        uint4* mine = reinterpret_cast<uint4*>(buf + P_X) + 8 * t;
        auto load = [&](int v0) {
            uint4 x[4], y[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = v0 + 512 * j;
                const int at = (b * nh + (v & (nh - 1))) * a.stride + (v >> log) * 4;
                if (v < nv) { x[j] = *reinterpret_cast<uint4 const*>(a.score + at); y[j] = *reinterpret_cast<uint4 const*>(a.tile + at); }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) if (v0 + 512 * j < nv) { mine[j] = x[j]; mine[4 + j] = y[j]; }
        };
        uint4* hist = reinterpret_cast<uint4*>(a.hist + i64(b) * BINS) + t;
        const uint4 h = *hist;
        *hist = make_uint4(0, 0, 0, 0);
        // The bin in which the budget ends: ``more`` entries lie in this thread's four bins and above
        const int own = h.x + h.y + h.z + h.w;
        int more = own, all = 0;
#pragma unroll 1
        for (int d = 1; d < 32; d <<= 1) {
            const int y = __shfl_down_sync(0xffffffff, more, d);
            if (lane + d < 32) more += y;
        }
        if (lane == 0) ws[wp] = more;
        team.sync();
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            const int y = ws[w];
            all += y;
            if (w > wp) more += y;
        }
        const int need = min(rb.pick, all);
        if (need <= 0) {
            if (t == 0) { cut[0] = BINS; cut[1] = cut[2] = 0; }
        } else if (more >= need && more - own < need) {
            const int c3 = more - own + h.w, c2 = c3 + h.z, c1 = c2 + h.y, j = c3 >= need ? 3 : c2 >= need ? 2 : c1 >= need ? 1 : 0;
            cut[0] = 4 * t + j;
            cut[1] = j == 3 ? more - own : j == 2 ? c3 : j == 1 ? c2 : c1;         // entries above that bin
            cut[2] = part_of(h, j);                                                // entries in it
        }
        team.sync();
        const int bin = cut[0], inside = cut[2], rest = need - cut[1];
        const bool whole = rest >= inside;
        auto mark = [&](int head, int tile) { reinterpret_cast<u8*>(map)[((head >> 2) * m0 + tile) * 4 + (head & 3)] = 1; };
        if (__builtin_expect(inside > ACT && !whole, 0)) goto search;
#pragma unroll 1
        for (int v0 = t; v0 < nv; v0 += 2048) {
            load(v0);
#pragma unroll 1
            for (int i = 0; i < 16; ++i) {
                const int v = v0 + 512 * (i >> 2), head = v & (nh - 1), r = (v >> log) * 4 + (i & 3);
                if (v >= nv || r >= cap) continue;
                const int x = reinterpret_cast<int const*>(mine)[i], tile = reinterpret_cast<int const*>(mine)[16 + i], y = bin_of(x);
                if (y < bin) continue;
                if (y > bin || whole) mark(head, tile);
                else act[atomicAdd(cut + 3, 1) & (ACT - 1)] = make_uint2(x, u32(r * nh + head) << 16 | tile);
            }
        }
        team.sync();
        if (!whole && t < inside) {                                                // the best ``rest`` of that bin
            const uint2 z = act[t];
            int rank = 0;
#pragma unroll 4
            for (int e = 0; e < inside; ++e) {
                const uint2 y = act[e];
                rank += y.x > z.x || (y.x == z.x && y.y < z.y);
            }
            if (rank < rest) mark((z.y >> 16) & (nh - 1), z.y & 0xffff);
        }
    marked:
        team.sync();
        write_lists(a, map, rb, b, t, team, cnt, bal, len, folds);
        deal(a.table, rb, b, t, team, len, folds, true, dealt);
        team.sync();
        continue;
    search:                                                                        // among very many almost equal priorities; rare, so at the end of the code
        int* x = reinterpret_cast<int*>(buf + P_X);
#pragma unroll 1
        for (int e = t; e < n; e += 512) x[e] = __float_as_int(a.score[i64(b * nh + (e & (nh - 1))) * a.stride + (e >> log)]);
        team.sync();
        pick_best<2>(x, n, rb.pick, ws, t, team, [&](int e) { mark(e & (nh - 1), a.tile[i64(b * nh + (e & (nh - 1))) * a.stride + (e >> log)]); });
        goto marked;
    }
}

template <int PAIRS> __global__ void __launch_bounds__(256 * PAIRS + 32, 1) select_kernel(const __grid_constant__ SelectArgs a) {
    constexpr int C = 256 * PAIRS;                                                 // workers; then the loader's warp
    extern __shared__ __align__(1024) char buf[];
    Plan& plan = *reinterpret_cast<Plan*>(buf + S_PLAN);
    const int t = threadIdx.x, x = blockIdx.x, scans = gridDim.x - EXACT;
    if (t >= C) {
        u64 *full = reinterpret_cast<u64*>(buf + S_BAR), *empty = full + S_ST;
        if (t == C)
#pragma unroll 1
            for (int s = 0; s < S_ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 8); }
        if (t < C + 4) mbar_init(reinterpret_cast<u64*>(buf + S_READY) + t - C, 1);
        make_plan(plan, a.rb, a.rows);
    }
    __syncthreads();
    const int line = plan.before[plan.n] * a.table.nkv, groups = plan.n * a.table.nkv;
    const int pos = u32(line) * x / u32(scans), end = u32(line) * (x + 1) / u32(scans);        // (at most 2^19 tiles)
    if (t >= C) {
        if (t > C) return;
        if (x < scans) {
            load_scan(a, buf, plan, pos, end);
        } else {
            in_order();
            load_exact<PAIRS>(a, buf, plan, x - scans, groups);
        }
        return;
    }
    in_order();
    const int warps = team_warps(a, plan);
    if (!a.scan_only && t < 512 && t % (32 * warps) == 0) load_zero(a, buf, plan, x + t / (32 * warps) * gridDim.x, t / (32 * warps));
    scan<PAIRS>(a, buf, plan, t, pos, end, x - scans, groups);
    if (a.scan_only) return;
    bar(1, C);
    if constexpr (PAIRS > 2) {                                                     // two pairs go on with the registers of the third
        if (t >= 512) { regs_dec<24>(); return; }
        regs_inc<96>();
    }
    rank_heads(a, buf, plan, t, warps);
    bar(1, 512);
    pack_lists(a, buf, plan, t);
}
}  // namespace g5

using namespace g5;
// ``rows`` row blocks; ``work`` holds the error flag and the tables that are 0 between launches: ``w + rows * (128 nkv + 2048)``
// words with ``w = 1 + rows * (nkv + 1)`` rounded up to a multiple of 4. ``blocks`` must fit on the GPU together. The tables in shared
// memory hold optional tiles, at most ``tcap - 1``: the tile of the current block is not one of them.
extern "C" int g5_select(int scan_only, void const* q, void const* k, int kvs, i64 cap, void const* k8, i64 cap8, void const* chan, void const* rb,
                         int rows, void* lm, void* work, void* score, void* tile, void* lists, void* count, void* segs, void* span, int blocks,
                         int nkv, int tcap, int stride, int seg_stride, float scale, float scale2, void* stream) {
    if (rows > 32 || 4 * nkv * stride > P_ENTRIES || nkv > 16 || nkv * (tcap - 1) > 8192 || tcap > 2049 || stride % 4) return -1;
    if (blocks > sm_count() || blocks <= EXACT) return -3;
    SelectArgs a{};
    if (map3d(&a.k8, k8, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 128, cap8, kvs, 128, cap8 * 128, 64)) return -2;
    if (map3d(&a.q, q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 128, 128, rows * nkv, 128, 128 * 128, 64)) return -2;
    if (map3d(&a.k, k, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 128, cap, kvs, 128, cap * 128, 64)) return -2;
    a.qp = static_cast<BF const*>(q); a.kp = static_cast<BF const*>(k);
    a.chan = static_cast<float const*>(chan); a.rb = static_cast<RowBlock const*>(rb); a.lm = static_cast<float*>(lm);
    a.error = static_cast<int*>(work); a.scanned = a.error + 1; a.ranked = a.scanned + rows * nkv;
    a.peak = reinterpret_cast<u32*>(a.error + ((rows * (nkv + 1) + 4) & ~3)); a.hist = reinterpret_cast<int*>(a.peak + rows * nkv * 128);
    a.score = static_cast<float*>(score); a.tile = static_cast<int*>(tile);
    a.lists = static_cast<u32*>(lists); a.count = static_cast<int*>(count);
    a.table = {static_cast<Seg*>(segs), static_cast<Span*>(span), nkv, seg_stride};
    a.ldkv = cap * 128; a.scan_only = scan_only; a.rows = rows; a.once = rows == 1; a.tcap = tcap; a.stride = stride;
    a.scale = scale; a.scale2 = scale2;
    return launch(select_kernel<TEAMS>, dim3(blocks), 256 * TEAMS + 32, S_BYTES, static_cast<cudaStream_t>(stream), a);
}
