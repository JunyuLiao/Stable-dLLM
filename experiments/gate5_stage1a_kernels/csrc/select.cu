// SPDX-License-Identifier: Apache-2.0
// Tile selection of a refresh step in one launch (head width 128, 4 query heads per KV head, 32 rows per head):
//
//   1. scan   log-sum-exp of every KV64 tile and row, from the FP8 copy of the keys (the last tiles exactly from the BF16
//             keys). Bound by reading the FP8 keys from HBM.
//   2. rank   per head: normalise, move token 0 into the always-kept mass, sort the tiles, priorities.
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
    int *scanned, *ranked;          // [qgroup] tiles scanned (low 16 bits) and heads ranked (high); [row block] heads ranked;
                                    // all 0 between launches
    float* score;                   // [head][stride] priorities, non-increasing up to rounding, one per rank
    int* tile;                      // [head][stride]
    u32* lists;                     // [qgroup][tcap]  (tile << 4) | head mask, ascending tiles
    int* count;                     // [qgroup][2]: entries of the list, kept (head, optional tile) pairs
    Table table;
    i64 ldkv;
    int steps, rows, tcap, stride;                                                 // ``steps``: bits 1 scan, 2 rank, 4 pack
    float scale, scale2;            // softmax scale; times log2(e)
};
constexpr int EXACT = 4, TEAMS = 3;                                                // blocks that do the always-kept tiles; pairs of warpgroups
constexpr int S_ST = 24, S_Q8 = S_ST * 8192, S_ROOM = 225 << 10, S_ROW = S_ROOM, S_BAR = S_ROW + 512, S_PLAN = S_BAR + 2 * S_ST * 8,
              S_BYTES = SMEM_MAX;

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
        }
        __threadfence();
        bar(1, C);
        if (t == 0) atomicAdd(a.scanned + qg, p.n);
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
            if (t0 == 0) { out[0] = v[0]; out[8] = v[1]; }
        }
        __threadfence();
        bar(5 + pair, 256);                                                        // ids of their own: the pairs finish at different times
        if (lane == 0) mbar_arrive(empty + pair);
        if ((t & 255) == 0) atomicAdd(a.scanned + qg, tiles);
    }
}

// ------------------------------------------------------------------------------------------------ 2. rank
// A team of 256 threads per head; a block has a second team when there are more heads than blocks.
G5D void rank_heads(SelectArgs const& a, char* buf, Plan const& plan, int t) {
    const int nkv = a.table.nkv, nh = 4 * nkv, heads = plan.n * nh, grid = gridDim.x, teams = heads > grid ? 2 : 1, me = t >> 8;
    if (me >= teams) return;
    const Team team{2 + me, 256};
    const int room = S_ROOM / teams;
    buf += me * room;
    t &= 255;
    const int lane = t & 31, wp = t >> 5;
    for (int j = blockIdx.x + me * grid; j < heads; j += teams * grid) {
        const int b = plan.row[j / nh], h = j % nh, qg = b * nkv + (h >> 2), g = h & 3, u = b * nh + h;
        const RowBlock rb = a.rb[b];
        const int tiles = (rb.len + 63) >> 6, m0 = rb.m0, cap = min(rb.cap, m0), groups = (cap + 7) >> 3;
        const bool bos = rb.flags & RB_BOS;
        int n = 2;                                                                 // even, so that the arrays below stay aligned
        while (n < m0) n <<= 1;
        // shared memory of the team; the log masses get a copy there if they fit
        float *rows = reinterpret_cast<float*>(buf), *part = rows + 128 + 2 * n, *sums = part + 8 * m0;
        i64* key = reinterpret_cast<i64*>(rows + 128);
        float4 *copy = reinterpret_cast<float4*>(sums + 32 * groups);
        float4 const* far = reinterpret_cast<float4 const*>(a.lm + i64(u) * a.tcap * 32);
        const bool near = (reinterpret_cast<char*>(copy) - buf) + tiles * 128 <= room;
        auto four = [&](int k) { return near ? copy[k * 8 + wp] : far[k * 8 + wp]; };                 // tile k, the 4 rows of this warp
        auto one = [&](int k) { return near ? reinterpret_cast<float const*>(copy)[k * 32 + lane] : reinterpret_cast<float const*>(far)[k * 32 + lane]; };
        // token 0's exact score, while the scan may still run
        float dot[4] = {};
        if (bos) {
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
                dot[r] = (d[0] + d[2]) + (d[1] + d[3]);
            }
        }
        if (t == 0) wait_for(a.scanned + qg, 0xffff, tiles, a.error);
        team.sync();
        __threadfence();
        // warp = 4 rows, lane = tile mod 32
        float shift[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, all[4] = {}, kept[4] = {}, total[4], mand[4], pb[4] = {};
        for (int k0 = lane; k0 < tiles; k0 += 256) {
            float4 x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k = k0 + 32 * i;
                x[i] = k < tiles ? far[k * 8 + wp] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                shift[0] = fmaxf(shift[0], x[i].x); shift[1] = fmaxf(shift[1], x[i].y);
                shift[2] = fmaxf(shift[2], x[i].z); shift[3] = fmaxf(shift[3], x[i].w);
                const int k = k0 + 32 * i;
                if (near && k < tiles) copy[k * 8 + wp] = x[i];
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            shift[r] = shfl_max<5>(shift[r]);
            if (shift[r] == -INFINITY) shift[r] = 0.f;
        }
        team.sync();
        for (int k0 = lane; k0 < tiles; k0 += 128) {
            float4 x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (k0 + 32 * i < tiles) x[i] = four(k0 + 32 * i);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = k0 + 32 * i;
                if (k >= tiles) break;
                const float v[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float w = expn(v[r] - shift[r]);
                    all[r] += w;
                    if (k >= m0) kept[r] += w;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float s = tree(all[r]), m = tree(kept[r]);
            total[r] = shift[r] + log_ref(s);
            mand[r] = s > 0.f ? div_full(m, s) : 1.f;
            if (bos) {                                                             // token 0's exact probability
                if (total[r] > -INFINITY) pb[r] = expn(fmaf(a.scale, dot[r], -total[r]));
                mand[r] += pb[r];
            }
            if (lane == 0) { rows[wp * 4 + r] = total[r]; rows[32 + wp * 4 + r] = mand[r]; rows[64 + wp * 4 + r] = pb[r]; }
        }
        for (int k0 = lane; k0 < m0; k0 += 128) {
            float4 x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (k0 + 32 * i < m0) x[i] = four(k0 + 32 * i);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = k0 + 32 * i;
                if (k >= m0) break;
                const float v[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
                float top = 0.f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const bool live = total[r] > -INFINITY;
                    float p = expn(v[r] - (live ? total[r] : 0.f));
                    if (k == 0 && bos) p = live ? fmaxf(p - pb[r], 0.f) : 0.f;
                    top = fmaxf(top, p);
                }
                part[wp * m0 + k] = top;
            }
        }
        team.sync();
        for (int k = t; k < n; k += 256) {
            i64 y = -1;
            if (k < m0) {
                float top = part[k];
#pragma unroll
                for (int w = 1; w < 8; ++w) top = fmaxf(top, part[w * m0 + k]);
                y = (i64(__float_as_int(top)) << 32) | (tiles - 1 - k);
            }
            key[k] = y;
        }
        sort_desc(key, n, t, team);
        // priorities of the first ``cap`` ranks: warp = group of 8 ranks (mod 8), lane = row
        const float tot = rows[lane], md = rows[32 + lane], pbos = rows[64 + lane];
        const bool live = tot > -INFINITY;
        const float space = 1.f - md, den = ex2(0.5f * log2_ref(fmaxf(space, 1e-6f)));
        auto ladder = [&](int c, float(&p)[8], float(&x)[8]) {                      // running sums within a group of 8 ranks
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = c * 8 + i;
                p[i] = 0.f;
                if (r < cap) {
                    const int k = tiles - 1 - int(key[r] & 0xffffffff);
                    if (live) p[i] = expn(one(k) - tot);
                    if (k == 0 && bos) p[i] = fmaxf(p[i] - pbos, 0.f);
                }
            }
            float y[8], w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = i > 0 ? p[i] + p[i - 1] : p[i];
#pragma unroll
            for (int i = 0; i < 8; ++i) w[i] = i > 1 ? y[i] + y[i - 2] : y[i];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = i > 3 ? w[i] + w[i - 4] : w[i];
        };
        for (int c = wp; c < groups; c += 8) {
            float p[8], x[8];
            ladder(c, p, x);
            sums[c * 32 + lane] = x[7];
        }
        team.sync();
        if (wp == 0) {                                                             // sums of all earlier groups, in order
            float run = sums[lane];
            for (int c = 1; c < groups; ++c) {
                const float x = sums[c * 32 + lane];
                sums[c * 32 + lane] = run;
                run += x;
            }
        }
        team.sync();
        for (int c = wp; c < groups; c += 8) {
            float p[8], x[8];
            ladder(c, p, x);
            const float before = sums[c * 32 + lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = c * 8 + i;
                const float cum = c ? x[i] + before : x[i];
                float s = live ? div_full(space + (p[i] - cum), den) : -INFINITY;
                s = fmaxf(shfl_max<5>(s), 0.f);
                if (lane == i && r < cap) {
                    a.score[i64(u) * a.stride + r] = s;
                    a.tile[i64(u) * a.stride + r] = tiles - 1 - int(key[r] & 0xffffffff);
                }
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
constexpr int P_X = 65536, P_CNT = P_X + 156 * 1024, P_ENTRIES = (P_CNT - P_X) / 4;
static_assert(P_CNT + 2 * 512 * 4 + 1024 <= S_ROOM);
G5D void pack_lists(SelectArgs const& a, char* buf, Plan const& plan, int t) {
    const Team team{4, 512};
    const int lane = t & 31, wp = t >> 5, nkv = a.table.nkv, nh = 4 * nkv;
    u32 *map = reinterpret_cast<u32*>(buf), *bal = reinterpret_cast<u32*>(buf + P_CNT);
    int *x = reinterpret_cast<int*>(buf + P_X), *cnt = reinterpret_cast<int*>(bal) + 512, *ws = cnt + 512;
    int *len = ws + 64, *folds = len + 16, *held = folds + 16;                     // per KV head
    for (int i = gridDim.x - 1 - blockIdx.x; i < plan.n; i += gridDim.x) {         // blocks with the fewest heads to rank
        const int b = plan.row[i];
        const RowBlock rb = a.rb[b];
        const int tiles = (rb.len + 63) >> 6, m0 = rb.m0, cap = min(rb.cap, m0), n = nh * cap;
        for (int k = t; k < (nkv * m0 + 3) >> 2; k += 512) reinterpret_cast<uint4*>(map)[k] = make_uint4(0, 0, 0, 0);
        if (t < nkv) held[t] = 0;
        if (t == 0) {
            wait_for(a.ranked + b, -1, nh, a.error);
            a.ranked[b] = 0;
        }
        team.sync();
        __threadfence();
        // entries in rank-major order: ties go to the lower rank, then to the lower head
        for (int e0 = t; e0 < n; e0 += 4096) {
            int y[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int e = e0 + 512 * k;
                y[k] = e < n ? __float_as_int(a.score[i64(b * nh + e % nh) * a.stride + e / nh]) : -1;
            }
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (e0 + 512 * k < n) x[e0 + 512 * k] = y[k];
        }
        team.sync();
        pick_best(x, n, rb.pick, ws, t, team, [&](int e) {
            const int h = e % nh;
            reinterpret_cast<u8*>(map)[((h >> 2) * m0 + a.tile[i64(b * nh + h) * a.stride + e / nh]) * 4 + (h & 3)] = 1;
        });
        team.sync();
        // union lists: warps take groups of 32 consecutive tiles
        auto mask4 = [](u32 y) { return (y | (y >> 7) | (y >> 14) | (y >> 21)) & 15u; };
        const int per = (m0 + 31) >> 5, groups = nkv * per;
        for (int c = wp; c < groups; c += 16) {
            const int kv = c / per, k = (c % per) * 32 + lane;
            const u32 y = k < m0 ? mask4(map[kv * m0 + k]) : 0, votes = __ballot_sync(0xffffffff, y != 0);
            int pairs = __popc(y);
#pragma unroll
            for (int d = 16; d; d >>= 1) pairs += __shfl_xor_sync(0xffffffff, pairs, d);
            if (lane == 0) { bal[c] = votes; cnt[c] = __popc(votes); atomicAdd(held + kv, pairs); }
        }
        team.sync();
        if (t < nkv) {
            int run = 0;
            for (int c = t * per; c < (t + 1) * per; ++c) { const int y = cnt[c]; cnt[c] = run; run += y; }
            const int qg = b * nkv + t;
            for (int k = m0; k < tiles; ++k) a.lists[i64(qg) * a.tcap + run + k - m0] = (u32(k) << 4) | 15u;
            len[t] = run + tiles - m0;
            a.count[2 * qg] = run + tiles - m0;
            a.count[2 * qg + 1] = held[t];
            folds[t] = m0 > 0 && (rb.flags & RB_BOS) ? int(15u & ~mask4(map[t * m0])) : 0;
        }
        team.sync();
        for (int c = wp; c < groups; c += 16) {
            const int kv = c / per, k = (c % per) * 32 + lane;
            const u32 y = k < m0 ? mask4(map[kv * m0 + k]) : 0;
            if (y) a.lists[i64(b * nkv + kv) * a.tcap + cnt[c] + __popc(bal[c] & ((1u << lane) - 1))] = (u32(k) << 4) | y;
        }
        deal(a.table, rb, b, t, team, len, folds, true, held + 16);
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
        if (t > C || !(a.steps & 1)) return;
        if (x < scans) {
            load_scan(a, buf, plan, pos, end);
        } else {
            in_order();
            load_exact<PAIRS>(a, buf, plan, x - scans, groups);
        }
        return;
    }
    in_order();
    if (a.steps & 1) {
        if (x < scans) scan<PAIRS>(a, buf, plan, t, pos, end);
        else scan_exact<PAIRS>(a, buf, plan, t, x - scans, groups);
    }
    bar(1, C);
    if constexpr (PAIRS > 2) {                                                     // two pairs go on with the registers of the third
        if (t >= 512) { regs_dec<24>(); return; }
        regs_inc<96>();
    }
    if (a.steps & 2) {
        rank_heads(a, buf, plan, t);
        bar(1, 512);
    }
    if (a.steps & 4) pack_lists(a, buf, plan, t);
}
}  // namespace g5

using namespace g5;
// ``rows`` row blocks; ``work`` holds 1 + rows * (nkv + 1) words. ``blocks`` must fit on the GPU together.
extern "C" int g5_select(int steps, void const* q, void const* k, int kvs, i64 cap, void const* k8, i64 cap8, void const* chan, void const* rb,
                         int rows, void* lm, void* work, void* score, void* tile, void* lists, void* count, void* segs, void* span, int blocks,
                         int nkv, int tcap, int stride, int seg_stride, float scale, float scale2, void* stream) {
    if (rows > 32 || 4 * nkv * stride > P_ENTRIES || nkv > 16) return -1;
    if (blocks > sm_count() || blocks <= EXACT) return -3;
    SelectArgs a{};
    if (map3d(&a.k8, k8, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 128, cap8, kvs, 128, cap8 * 128, 64)) return -2;
    if (map3d(&a.q, q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 128, 128, rows * nkv, 128, 128 * 128, 64)) return -2;
    if (map3d(&a.k, k, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 128, cap, kvs, 128, cap * 128, 64)) return -2;
    a.qp = static_cast<BF const*>(q); a.kp = static_cast<BF const*>(k);
    a.chan = static_cast<float const*>(chan); a.rb = static_cast<RowBlock const*>(rb); a.lm = static_cast<float*>(lm);
    a.error = static_cast<int*>(work); a.scanned = a.error + 1; a.ranked = a.scanned + rows * nkv;
    a.score = static_cast<float*>(score); a.tile = static_cast<int*>(tile);
    a.lists = static_cast<u32*>(lists); a.count = static_cast<int*>(count);
    a.table = {static_cast<Seg*>(segs), static_cast<Span*>(span), nkv, seg_stride};
    a.ldkv = cap * 128; a.steps = steps; a.rows = rows; a.tcap = tcap; a.stride = stride;
    a.scale = scale; a.scale2 = scale2;
    return launch(select_kernel<TEAMS>, dim3(blocks), 256 * TEAMS + 32, S_BYTES, static_cast<cudaStream_t>(stream), a);
}
