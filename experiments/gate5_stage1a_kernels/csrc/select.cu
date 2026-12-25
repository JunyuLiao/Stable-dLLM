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
    bool scan_only;                 // to time the scan alone: nothing is passed on
    G5D void peaks(int qg, int r0, float const (&v)[2]) const;
    G5D void done(int qg, int tiles) const { if (!scan_only) atomicAdd(scanned + qg, tiles); }
};
constexpr int EXACT = 4, TEAMS = 3;                                                // blocks that do the always-kept tiles; pairs of warpgroups
constexpr int S_ST = 24, S_Q8 = S_ST * 8192, S_ROOM = 225 << 10, S_ROW = S_ROOM, S_BAR = S_ROW + 512, S_PLAN = S_BAR + 2 * S_ST * 8,
              S_BYTES = SMEM_MAX;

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
#pragma unroll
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
    for (int i = t; i < 1024; i += C) {                                            // 8 threads x 16 values per row
        const int row = i >> 3, c = i & 7;
        const uint4 q = *reinterpret_cast<uint4 const*>(a.qp + (i64(qg) * 128 + row) * 128 + 16 * c),
                    q2 = *reinterpret_cast<uint4 const*>(a.qp + (i64(qg) * 128 + row) * 128 + 16 * c + 8);
        const u32 w[8] = {q.x, q.y, q.z, q.w, q2.x, q2.y, q2.z, q2.w};
        float x[16], top = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            x[j] = ((j & 1) ? hi(w[j >> 1]) : lo(w[j >> 1])) * a.chan[i64(kv) * 128 + 16 * c + j];
            top = fmaxf(top, fabsf(x[j]));
        }
        const float s = div_full(fmaxf(shfl_max<3>(top), 1e-30f), 448.f);
        if (c == 0) row_s[row] = s * a.scale2;
        u32 y[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            const float2 g = make_float2(fminf(fmaxf(x[j] / s, -448.f), 448.f), fminf(fmaxf(x[j + 1] / s, -448.f), 448.f));
            y[j >> 2] |= u32(__nv_cvt_float2_to_fp8x2(g, __NV_SATFINITE, __NV_E4M3)) << (8 * (j & 2));
        }
        *reinterpret_cast<uint4*>(buf + S_Q8 + row * 128 + ((c ^ (row & 7)) << 4)) = make_uint4(y[0], y[1], y[2], y[3]);
    }
}

// Loader of a scanning block. Optional tiles were written before this pass, so it may run ahead of the previous kernel.
G5D void load_scan(SelectArgs const& a, char* buf, Plan const& plan, int pos, int end) {
    u64 *full = reinterpret_cast<u64*>(buf + S_BAR), *empty = full + S_ST;
    for (int i = 0; pos < end;) {
        const Piece p = piece(plan, a.table.nkv, pos, end);
        const int kv = a.rb[p.b].slot * a.table.nkv + p.kv;
        for (int k = 0; k < p.n; ++k, ++i) {
            const int s = i % S_ST;
            mbar_wait(empty + s, ((i / S_ST) & 1) ^ 1);
            mbar_expect(full + s, 8192);
            tma3(&a.k8, buf + s * 8192, full + s, 0, (p.first + k) * 64, kv);
        }
        pos += p.n;
    }
}
template <int PAIRS> G5D void scan(SelectArgs const& a, char* buf, Plan const& plan, int t, int pos, int end) {
    constexpr int C = 256 * PAIRS;
    u64 *full = reinterpret_cast<u64*>(buf + S_BAR), *empty = full + S_ST;
    float const* row_s = reinterpret_cast<float*>(buf + S_ROW);
    const int wg = t >> 7, half = wg & 1, pair = wg >> 1, lane = t & 31, t0 = lane & 3;             // rows 0-63 / 64-127, every PAIRS-th tile
    const int r0 = half * 64 + 16 * ((t & 127) >> 5) + (lane >> 2);
    const u32 base = sp(buf);
    const u64 dq = desc(base + S_Q8 + half * 8192);
    for (int seq = 0; pos < end;) {
        const Piece p = piece(plan, a.table.nkv, pos, end);
        const int qg = p.b * a.table.nkv + p.kv;
        queries<C>(a, buf, qg, a.rb[p.b].slot * a.table.nkv + p.kv, t);
        proxy_fence();
        bar(1, C);
        const float rsc[2] = {row_s[r0], row_s[r0 + 8]};
        float* out = a.lm + ((i64(qg) * 4 + (r0 >> 5)) * a.tcap + p.first - seq) * 32 + (r0 & 31);
        float top[2] = {-INFINITY, -INFINITY};
        for (int i = seq + (pair + PAIRS - seq % PAIRS) % PAIRS; i < seq + p.n; i += PAIRS) {
            const int s = i % S_ST;
            mbar_wait(full + s, (i / S_ST) & 1);
            const u64 dk = desc(base + s * 8192);
            float S[32], v[2];
            pin(S);
            wg_fence();
#pragma unroll
            for (int c = 0; c < 4; ++c) mma_ss<64, true>(dq + 2 * c, dk + 2 * c, S, c);
            wg_commit();
            wg_wait<0>();
            pin(S);
            if (lane == 0) mbar_arrive(empty + s);
            tile_lse<false>(S, rsc, v);
            if (t0 == 0) { out[i64(i) * 32] = v[0]; out[i64(i) * 32 + 8] = v[1]; }
            top[0] = fmaxf(top[0], v[0]);
            top[1] = fmaxf(top[1], v[1]);
        }
        if (t0 == 0) a.peaks(qg, r0, top);
        __threadfence();
        bar(1, C);
        if (t == 0) a.done(qg, p.n);
        seq += p.n;
        pos += p.n;
    }
}

// Always-kept tiles (at most two per KV head), exactly from the BF16 keys. A stage holds 32 KB of queries and the tiles.
template <int PAIRS> G5D void load_exact(SelectArgs const& a, char* buf, Plan const& plan, int g, int groups) {
    u64 *full = reinterpret_cast<u64*>(buf + S_BAR), *empty = full + S_ST;
    const int nkv = a.table.nkv;
    for (int j = 0; g < groups; ++j, g += EXACT) {
        const int b = plan.row[g / nkv], s = j % PAIRS, qg = b * nkv + g % nkv;
        const RowBlock rb = a.rb[b];
        const int kv = rb.slot * nkv + g % nkv, tiles = ((rb.len + 63) >> 6) - rb.m0;
        char* d = buf + s * 65536;
        mbar_wait(empty + s, ((j / PAIRS) & 1) ^ 1);
        mbar_expect(full + s, 32768 + 16384 * tiles);
        for (int i = 0; i < 4; ++i) tma3(&a.q, d + i * 8192, full + s, (i & 1) * 64, (i >> 1) * 64, qg);
        for (int i = 0; i < 2 * tiles; ++i) tma3(&a.k, d + 32768 + i * 8192, full + s, (i & 1) * 64, (rb.m0 + (i >> 1)) * 64, kv);
    }
}
template <int PAIRS> G5D void scan_exact(SelectArgs const& a, char* buf, Plan const& plan, int t, int g, int groups) {
    u64 *full = reinterpret_cast<u64*>(buf + S_BAR), *empty = full + S_ST;
    const int nkv = a.table.nkv, wg = t >> 7, half = wg & 1, pair = wg >> 1, lane = t & 31, t0 = lane & 3;
    const int r0 = half * 64 + 16 * ((t & 127) >> 5) + (lane >> 2);
    const float rsc[2] = {a.scale2, a.scale2};
    const u32 base = sp(buf) + pair * 65536;
    const u64 dq[2] = {desc(base + half * 16384), desc(base + half * 16384 + 8192)};
    g += pair * EXACT;
    for (int j = 0; g < groups; ++j, g += PAIRS * EXACT) {
        const int b = plan.row[g / nkv], qg = b * nkv + g % nkv;
        const RowBlock rb = a.rb[b];
        const int tiles = ((rb.len + 63) >> 6) - rb.m0;
        mbar_wait(full + pair, j & 1);
        for (int i = 0; i < tiles; ++i) {
            const u64 dk[2] = {desc(base + 32768 + i * 16384), desc(base + 40960 + i * 16384)};
            float S[32], v[2];
            pin(S);
            wg_fence();
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) mma_ss<64>(dq[h] + 2 * c, dk[h] + 2 * c, S, h | c);
            wg_commit();
            wg_wait<0>();
            pin(S);
            const int nk = rb.len - (rb.m0 + i) * 64;
            if (nk < 64)
#pragma unroll
                for (int c = 0; c < 32; ++c)
                    if (8 * (c >> 2) + 2 * t0 + (c & 1) >= nk) S[c] = -INFINITY;
            tile_lse<true>(S, rsc, v);
            float* out = a.lm + ((i64(qg) * 4 + (r0 >> 5)) * a.tcap + rb.m0 + i) * 32 + (r0 & 31);
            if (t0 == 0) { out[0] = v[0]; out[8] = v[1]; a.peaks(qg, r0, v); }
        }
        __threadfence();
        bar(5 + pair, 256);                                                        // ids of their own: the pairs finish at different times
        if (lane == 0) mbar_arrive(empty + pair);
        if ((t & 255) == 0) a.done(qg, tiles);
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

// Ranks the optional tiles of every head. A block has one team of 16 warps, or two of eight if there are more heads than blocks
// (not for very long contexts, whose tables need the whole shared memory).
// Lane = row of the head throughout.
enum { TOTAL = 0, MAND = 1, PB = 2, DOT = 3, KEPT = 4, R_ROWS = 8 };
constexpr int TWO_TEAMS = 1024;                                                    // most tiles for two teams in a block
template <int NW> G5D void rank_heads(SelectArgs const& a, char* buf, Plan const& plan, int t) {
    constexpr int THREADS = 32 * NW, TEAMS_ = 16 / NW, R = 32 / NW, STEP = 1024 / R;       // ``R``: residues (tile mod 32) per warp
    const int nkv = a.table.nkv, nh = 4 * nkv, heads = plan.n * nh, grid = gridDim.x, me = t / THREADS;
    // shared memory of a team: values per row, sums per residue, two sets of sorted keys and their tiles, sums per group of ranks,
    // and a copy of the log masses if they fit
    constexpr int MOST = TEAMS_ == 1 ? 2048 : TWO_TEAMS, ROOM = S_ROOM / TEAMS_, PART = R_ROWS * 128, KEY = PART + 32 * 128, ORDER = KEY + 2 * MOST * 4,
                  SUMS = ORDER + 2 * MOST * 2, COPY = SUMS + MOST / 8 * 128;
    const Team team{2 + me, THREADS};
    buf += me * ROOM;
    t %= THREADS;
    const int lane = t & 31, wp = t >> 5;
    using Rows = float (*)[32];
    Rows row = reinterpret_cast<Rows>(buf);
    auto keys = [&](int i) { return reinterpret_cast<int*>(buf + KEY + i * MOST * 4); };
    auto order = [&](int i) { return reinterpret_cast<u16*>(buf + ORDER + i * MOST * 2); };
    for (int j = blockIdx.x + me * grid; j < heads; j += TEAMS_ * grid) {
        const int b = plan.row[j / nh], h = j % nh, qg = b * nkv + (h >> 2), g = h & 3, u = b * nh + h;
        const RowBlock rb = a.rb[b];
        const int tiles = (rb.len + 63) >> 6, m0 = rb.m0, cap = min(rb.cap, m0), groups = (cap + 7) >> 3, lists = (m0 + 31) >> 5, slots = lists * 32;
        const bool bos = rb.flags & RB_BOS;
        const bool near = COPY + (tiles + STEP - 1) / STEP * STEP * 128 <= ROOM;
        float const* const far = a.lm + i64(u) * a.tcap * 32;                      // [tile][row]
        auto mass = [&](int k) { return near ? reinterpret_cast<Rows>(buf + COPY)[k][lane] : far[k * 32 + lane]; };
        // token 0's exact score, while the scan may still run; here a warp takes four rows
        if (bos && wp < 8) {
            BF const *k0 = a.kp + (i64(rb.slot) * nkv + (h >> 2)) * a.ldkv, *q = a.qp + (i64(qg) * 128 + g * 32 + wp * 4) * 128;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float d[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    d[c] = __bfloat162float(q[r * 128 + lane + 32 * c]) * __bfloat162float(k0[lane + 32 * c]);
#pragma unroll
                    for (int bit = 16; bit; bit >>= 1) d[c] += __shfl_xor_sync(0xffffffff, d[c], bit);
                }
                if (lane == 0) row[DOT][wp * 4 + r] = (d[0] + d[2]) + (d[1] + d[3]);
            }
        }
        if (t == 0) wait_for(a.scanned + qg, 0xffff, tiles, a.error);
        team.sync();
        __threadfence();
        u32* peak = a.peak + i64(u) * 32 + lane;
        float shift = unrising(*peak);
        if (shift == -INFINITY) shift = 0.f;
        if (wp < 2) row[KEPT + wp][lane] = m0 + wp < tiles ? expn(far[(m0 + wp) * 32 + lane] - shift) : 0.f;           // always-kept tiles
        // sum of the exponentials: a warp adds up the tiles of ``R`` residues in ascending order
        float s[R] = {};
        for (int k0 = wp * R; k0 < tiles; k0 += STEP) {
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int k = k0 + i / R * 32 + i % R;
                v[i] = k < tiles ? far[k * 32 + lane] : -INFINITY;
            }
            if (near)
#pragma unroll
                for (int i = 0; i < 32; ++i) reinterpret_cast<Rows>(buf + COPY)[k0 + i / R * 32 + i % R][lane] = v[i];
#pragma unroll
            for (int i = 0; i < 32; ++i) s[i % R] += expn(v[i] - shift);
        }
#pragma unroll
        for (int i = 0; i < R; ++i) reinterpret_cast<Rows>(buf + PART)[wp * R + i][lane] = s[i];
        team.sync();
        if (wp == 0) {
            float y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {                                           // the frozen order of ``tree``: 4, 2, 1, 16, 8
                auto e = [&](int c) { return reinterpret_cast<Rows>(buf + PART)[8 * i + c][lane]; };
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
        // rank key of a tile: its largest probability over the rows. Every warp sorts lists of 32 neighbouring tiles ...
        for (int l = wp; l < lists; l += NW) {
            float p[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) p[i] = l * 32 + i < m0 ? mass(l * 32 + i) : -INFINITY;
#pragma unroll
            for (int i = 0; i < 32; ++i) p[i] = expn(p[i] - (live ? tot : 0.f));
            if (l == 0 && bos) p[0] = live ? fmaxf(p[0] - pbos, 0.f) : 0.f;
            const int x = __float_as_int(top_of_rows(p));
            int rank = 0;
#pragma unroll 4
            for (int d = 1; d < 33; ++d) {                                         // equal keys: the lower tile first (d = 32: itself)
                const int o = (lane + d) & 31, y = __shfl_sync(0xffffffff, x, o);
                rank += y > x || (y == x && o < lane);
            }
            keys(0)[l * 32 + rank] = x;
            order(0)[l * 32 + rank] = u16(l * 32 + lane);
        }
        team.sync();
        int now = 0;                                                               // ... and the team merges them
        for (int size = 32; size < slots; size *= 4, now ^= 1) {
            merge4(keys(now), order(now), keys(now ^ 1), order(now ^ 1), size, slots, t, THREADS);
            team.sync();
        }
        // priorities of the first ``cap`` ranks: a warp takes groups of 8 ranks
        const float space = 1.f - row[MAND][lane], den = ex2(0.5f * log2_ref(fmaxf(space, 1e-6f)));
        auto ladder = [&](int c, float(&p)[8], float(&x)[8]) {                      // running sums within a group
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k = c * 8 + i < cap ? order(now)[c * 8 + i] : -1;
                p[i] = k >= 0 && live ? expn(mass(k) - tot) : 0.f;
                if (k == 0 && bos) p[i] = fmaxf(p[i] - pbos, 0.f);
            }
            float y[8], w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = i > 0 ? p[i] + p[i - 1] : p[i];
#pragma unroll
            for (int i = 0; i < 8; ++i) w[i] = i > 1 ? y[i] + y[i - 2] : y[i];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = i > 3 ? w[i] + w[i - 4] : w[i];
        };
        for (int c = wp; c < groups; c += NW) {
            float p[8], x[8];
            ladder(c, p, x);
            reinterpret_cast<Rows>(buf + SUMS)[c][lane] = x[7];
        }
        team.sync();
        if (wp == 0) {                                                             // sums of all earlier groups, in order
            float run = 0.f;
            for (int c0 = 0; c0 < groups; c0 += 8) {
                float y[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) y[i] = c0 + i < groups ? reinterpret_cast<Rows>(buf + SUMS)[c0 + i][lane] : 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (c0 + i < groups) reinterpret_cast<Rows>(buf + SUMS)[c0 + i][lane] = run;
                    run += y[i];
                }
            }
        }
        team.sync();
        for (int c = wp; c < groups; c += NW) {
            float p[8], x[8];
            ladder(c, p, x);
            const float before = reinterpret_cast<Rows>(buf + SUMS)[c][lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) p[i] = live ? div_full(space + (p[i] - (x[i] + before)), den) : -INFINITY;
            const float y = fmaxf(top_of_rows(p), 0.f);
            const int r = c * 8 + (lane >> 2);
            if (!(lane & 3) && r < cap) {
                a.score[i64(u) * a.stride + r] = y;
                a.tile[i64(u) * a.stride + r] = order(now)[r];
                atomicAdd(a.hist + i64(b) * BINS + bin_of(__float_as_int(y)), 1);
            }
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
static_assert(P_X + P_ENTRIES * 4 <= S_ROOM);
G5D int part_of(uint4 x, int i) { return int(i == 0 ? x.x : i == 1 ? x.y : i == 2 ? x.z : x.w); }
G5D int prefix_sum(int x) {                                                        // over the lanes of a warp, inclusive
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, x, d);
        if ((threadIdx.x & 31) >= d) x += y;
    }
    return x;
}
G5D void pack_lists(SelectArgs const& a, char* buf, Plan const& plan, int t) {
    const Team team{4, 512};
    const int lane = t & 31, wp = t >> 5, nkv = a.table.nkv, nh = 4 * nkv;
    u32* map = reinterpret_cast<u32*>(buf);                                        // [KV head][optional tile] four flags, then a 4-bit mask
    uint2* act = reinterpret_cast<uint2*>(buf + P_ACT);
    int *ws = reinterpret_cast<int*>(buf + P_SMALL), *cut = ws + 16, *cnt = ws + 64, *len = cnt + 512, *folds = len + 16, *dealt = folds + 16;
    u32* bal = reinterpret_cast<u32*>(dealt + DEAL_WORDS);
    for (int i = gridDim.x - 1 - blockIdx.x; i < plan.n; i += gridDim.x) {         // blocks with the fewest heads to rank
        const int b = plan.row[i];
        const RowBlock rb = a.rb[b];
        const int tiles = (rb.len + 63) >> 6, m0 = rb.m0, cap = min(rb.cap, m0), n = nh * cap, nv = ((cap + 3) >> 2) * nh;
        for (int k = t; k < (nkv * m0 + 3) >> 2; k += 512) reinterpret_cast<uint4*>(map)[k] = make_uint4(0, 0, 0, 0);
        if (t == 0) {
            cut[3] = 0;
            wait_for(a.ranked + b, -1, nh, a.error);
            a.ranked[b] = 0;
        }
        team.sync();
        __threadfence();
        // Priorities come in the order (rank, head), which also decides ties. Four neighbouring ranks of a head are one load.
        uint4* hist = reinterpret_cast<uint4*>(a.hist + i64(b) * BINS) + t;
        const uint4 h = *hist;
        uint4 s[4], k4[4];
        auto load = [&](int v0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = v0 + 512 * j;
                const i64 at = (i64(b) * nh + v % nh) * a.stride + v / nh * 4;
                if (v < nv) { s[j] = *reinterpret_cast<uint4 const*>(a.score + at); k4[j] = *reinterpret_cast<uint4 const*>(a.tile + at); }
            }
        };
        load(t);
        *hist = make_uint4(0, 0, 0, 0);
        // The bin in which the budget ends: ``more`` entries lie in this thread's four bins and above
        const int own = h.x + h.y + h.z + h.w;
        int more = own, all = 0;
#pragma unroll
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
        if (inside > ACT && !whole) {                                              // very many almost equal priorities: a search over all of them
            int* x = reinterpret_cast<int*>(buf + P_X);
            for (int e = t; e < n; e += 512) x[e] = __float_as_int(a.score[i64(b * nh + e % nh) * a.stride + e / nh]);
            team.sync();
            pick_best(x, n, rb.pick, ws, t, team, [&](int e) { mark(e % nh, a.tile[i64(b * nh + e % nh) * a.stride + e / nh]); });
        } else {
            for (int v0 = t; v0 < nv; v0 += 2048) {
                if (v0 != t) load(v0);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int v = v0 + 512 * j, head = v % nh, r0 = v / nh * 4;
                    if (v >= nv) continue;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int x = part_of(s[j], c), y = bin_of(x);
                        if (r0 + c >= cap || y < bin) continue;
                        if (y > bin || whole) mark(head, part_of(k4[j], c));
                        else act[atomicAdd(cut + 3, 1) & (ACT - 1)] = make_uint2(x, u32((r0 + c) * nh + head) << 16 | part_of(k4[j], c));
                    }
                }
            }
            team.sync();
            if (!whole && t < inside) {                                            // the best ``rest`` of that bin
                const uint2 z = act[t];
                int rank = 0;
                for (int e = 0; e < inside; ++e) {
                    const uint2 y = act[e];
                    rank += y.x > z.x || (y.x == z.x && y.y < z.y);
                }
                if (rank < rest) mark((z.y >> 16) % nh, z.y & 0xffff);
            }
        }
        team.sync();
        // Union lists: a warp takes groups of 32 neighbouring tiles
        const int per = (m0 + 31) >> 5, groups = nkv * per;
        for (int c = wp; c < groups; c += 16) {
            const int at = c / per * m0 + (c % per) * 32 + lane;
            const bool in = (c % per) * 32 + lane < m0;
            u32 y = in ? map[at] : 0;
            y = (y | (y >> 7) | (y >> 14) | (y >> 21)) & 15u;
            if (in) map[at] = y;
            const u32 votes = __ballot_sync(0xffffffff, y != 0);
            int pairs = __popc(y);
#pragma unroll
            for (int d = 16; d; d >>= 1) pairs += __shfl_xor_sync(0xffffffff, pairs, d);
            if (lane == 0) { bal[c] = votes; cnt[c] = pairs << 16 | __popc(votes); }
        }
        team.sync();
        if (wp < nkv) {                                                            // a warp per KV head: where its groups start in the list
            const int c = wp * per + lane, y0 = lane < per ? cnt[c] : 0, y1 = lane + 32 < per ? cnt[c + 32] : 0;
            const int x0 = prefix_sum(y0), t0 = __shfl_sync(0xffffffff, x0, 31), x1 = t0 + prefix_sum(y1), t1 = __shfl_sync(0xffffffff, x1, 31);
            if (lane < per) cnt[c] = (x0 - y0) & 0xffff;
            if (lane + 32 < per) cnt[c + 32] = (x1 - y1) & 0xffff;
            const int run = t1 & 0xffff, qg = b * nkv + wp;
            if (lane < tiles - m0) a.lists[i64(qg) * a.tcap + run + lane] = (u32(m0 + lane) << 4) | 15u;
            if (lane == 0) {
                len[wp] = run + tiles - m0;
                a.count[2 * qg] = run + tiles - m0;
                a.count[2 * qg + 1] = t1 >> 16;
                folds[wp] = m0 > 0 && (rb.flags & RB_BOS) ? int(15u & ~map[wp * m0]) : 0;
            }
        }
        team.sync();
        for (int c = wp; c < groups; c += 16) {
            const int kv = c / per, k = (c % per) * 32 + lane;
            const u32 y = k < m0 ? map[kv * m0 + k] : 0;
            if (y) a.lists[i64(b * nkv + kv) * a.tcap + cnt[c] + __popc(bal[c] & ((1u << lane) - 1))] = (u32(k) << 4) | y;
        }
        deal(a.table, rb, b, t, team, len, folds, true, dealt);
        team.sync();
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
            for (int s = 0; s < S_ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 8); }
        make_plan(plan, a.rb, a.rows);
    }
    __syncthreads();
    const int line = plan.before[plan.n] * a.table.nkv, groups = plan.n * a.table.nkv;
    const int pos = int(i64(line) * x / scans), end = int(i64(line) * (x + 1) / scans);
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
    if (x < scans) scan<PAIRS>(a, buf, plan, t, pos, end);
    else scan_exact<PAIRS>(a, buf, plan, t, x - scans, groups);
    if (a.scan_only) return;
    bar(1, C);
    if constexpr (PAIRS > 2) {                                                     // two pairs go on with the registers of the third
        if (t >= 512) { regs_dec<24>(); return; }
        regs_inc<96>();
    }
    if (plan.n * 4 * a.table.nkv > int(gridDim.x) && a.tcap <= TWO_TEAMS) rank_heads<8>(a, buf, plan, t);
    else rank_heads<16>(a, buf, plan, t);
    bar(1, 512);
    pack_lists(a, buf, plan, t);
}
}  // namespace g5

using namespace g5;
// ``rows`` row blocks; ``work`` holds the error flag and the tables that are 0 between launches: ``w + rows * (128 nkv + 2048)``
// words with ``w = 1 + rows * (nkv + 1)`` rounded up to a multiple of 4. ``blocks`` must fit on the GPU together.
extern "C" int g5_select(int scan_only, void const* q, void const* k, int kvs, i64 cap, void const* k8, i64 cap8, void const* chan, void const* rb,
                         int rows, void* lm, void* work, void* score, void* tile, void* lists, void* count, void* segs, void* span, int blocks,
                         int nkv, int tcap, int stride, int seg_stride, float scale, float scale2, void* stream) {
    if (rows > 32 || 4 * nkv * stride > P_ENTRIES || nkv > 16 || nkv * tcap > 8192 || tcap > 2048 || stride % 4) return -1;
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
    a.ldkv = cap * 128; a.scan_only = scan_only; a.rows = rows; a.tcap = tcap; a.stride = stride;
    a.scale = scale; a.scale2 = scale2;
    return launch(select_kernel<TEAMS>, dim3(blocks), 256 * TEAMS + 32, S_BYTES, static_cast<cudaStream_t>(stream), a);
}
