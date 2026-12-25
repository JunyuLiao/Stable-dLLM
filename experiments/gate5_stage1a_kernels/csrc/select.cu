// SPDX-License-Identifier: Apache-2.0
// Tile selection of a refresh step in three launches (head width 128, 4 query heads per KV head, 32 rows per head):
//
//   1. ``disc_kernel``   log-sum-exp of every KV64 tile and row, from the FP8 copy of the keys (the last tiles exactly
//                        from the BF16 keys). Bound by reading the FP8 keys from HBM.
//   2. ``rank_kernel``   per head: normalise, move token 0 into the always-kept mass, sort the tiles, priorities.
//   3. ``pack_kernel``   per request: take the best ``pick`` priorities over all heads (at most ``cap`` per head), then
//                        write the union lists of each KV head and the work table of the attention kernel.
//
// Semantics are those of the frozen chain (``fast_lse`` -> ``select_principled``, form ``r1_geo_row``, token-0 fold). Sums
// follow the same order as the frozen Triton kernels, so the kept tiles are bit-identical, not just close. A minimum
// number of kept tokens (``k_min``) only changes ``pick`` and ``cap`` in the row-block table: no extra launch.
#include "pick.cuh"
#include "table.cuh"

namespace g5 {
// ------------------------------------------------------------------------------------------------ 1. discovery
struct DiscArgs {
    CUtensorMap k8, q, k;           // [kv][cap8][128] FP8, [qgroup][128][128], [kv][cap][128]
    BF const* qp;
    float const* chan;              // [kv][128]
    RowBlock const* rb;
    float *lm, *rmax;               // [qgroup * 4][tcap][32], [qgroup][splits + 1][128]
    int nkv, splits, units, tcap;   // units = query groups
    float scale2;                   // softmax scale * log2(e)
};
constexpr int D_ST = 10, D_TILES = 256, D_Q8 = D_ST * 8192, D_TAB = D_Q8 + 16384, D_ROW = D_TAB + D_TILES * 512,
              D_BAR = D_ROW + 1536, D_BYTES = D_BAR + 2 * D_ST * 8;

__global__ void __launch_bounds__(640, 1) disc_kernel(const __grid_constant__ DiscArgs a) {
    in_order();
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + D_BAR), *empty = full + D_ST;
    float *tab = reinterpret_cast<float*>(buf + D_TAB), *row_s = reinterpret_cast<float*>(buf + D_ROW);
    const int t = threadIdx.x, wg = t >> 7, streams = a.units * a.splits;
    const bool exact = blockIdx.x >= streams;                                      // the last blocks do the always-kept tiles
    const int half = wg & 1, pair = wg >> 1;                                       // rows 0-63 / 64-127, even / odd stages
    if (t == 512)
        for (int s = 0; s < D_ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 8); }
    __syncthreads();
    const int tt = t & 127, lane = tt & 31, wp = tt >> 5, t0 = lane & 3, t1 = lane >> 2;
    if (exact) {
        // ------------------------------------------------------------ always-kept tiles: exact BF16 scores
        const int step = gridDim.x - streams, first = blockIdx.x - streams;
        auto stage = [&](int s) { return buf + (s ? D_TAB : 0); };                 // 32 KB of Q, then 16 KB per tile
        if (wg == 4) {
            if (t != 512) return;
            for (int j = 0, u = first; u < a.units; ++j, u += step) {
                const RowBlock rb = a.rb[u / a.nkv];
                if (!(rb.flags & RB_SELECT)) { --j; continue; }
                const int s = j & 1, kv = rb.slot * a.nkv + u % a.nkv, tiles = ((rb.len + 63) >> 6) - rb.m0;
                mbar_wait(empty + s, ((j >> 1) & 1) ^ 1);
                mbar_expect(full + s, 32768 + 16384 * tiles);
                char* d = stage(s);
                for (int i = 0; i < 4; ++i) tma3(&a.q, d + i * 8192, full + s, (i & 1) * 64, (i >> 1) * 64, u);
                for (int i = 0; i < tiles; ++i) {
                    tma3(&a.k, d + 32768 + i * 16384, full + s, 0, (rb.m0 + i) * 64, kv);
                    tma3(&a.k, d + 40960 + i * 16384, full + s, 64, (rb.m0 + i) * 64, kv);
                }
            }
            return;
        }
        const float rsc[2] = {a.scale2, a.scale2};
        for (int j = 0, u = first; u < a.units; ++j, u += step) {
            const RowBlock rb = a.rb[u / a.nkv];
            if (!(rb.flags & RB_SELECT)) { --j; continue; }
            if ((j & 1) != pair) continue;
            const int s = j & 1, tiles = ((rb.len + 63) >> 6) - rb.m0;
            mbar_wait(full + s, (j >> 1) & 1);
            const u32 b = sp(stage(s));
            const u64 dq[2] = {desc(b + half * 16384), desc(b + half * 16384 + 8192)};
            float top[2] = {-INFINITY, -INFINITY};
            for (int i = 0; i < tiles; ++i) {
                const u64 dk[2] = {desc(b + 32768 + i * 16384), desc(b + 40960 + i * 16384)};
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
                if (t0 == 0)
#pragma unroll
                    for (int v1 = 0; v1 < 2; ++v1) {
                        const int row = half * 64 + 16 * wp + 8 * v1 + t1;
                        a.lm[((i64(u) * 4 + (row >> 5)) * a.tcap + rb.m0 + i) * 32 + (row & 31)] = v[v1];
                        top[v1] = fmaxf(top[v1], v[v1]);
                    }
            }
            if (t0 == 0)
#pragma unroll
                for (int v1 = 0; v1 < 2; ++v1)
                    a.rmax[(i64(u) * (a.splits + 1) + a.splits) * 128 + half * 64 + 16 * wp + 8 * v1 + t1] = top[v1];
            bar(1 + pair, 256);
            if (lane == 0) mbar_arrive(empty + s);
        }
        return;
    }
    // ---------------------------------------------------------------- optional tiles: FP8 scores
    const int u = blockIdx.x / a.splits, sp_ = blockIdx.x % a.splits;
    const RowBlock rb = a.rb[u / a.nkv];
    if (!(rb.flags & RB_SELECT)) return;
    const int kv = rb.slot * a.nkv + u % a.nkv, first = int(i64(rb.m0) * sp_ / a.splits),
              n = int(i64(rb.m0) * (sp_ + 1) / a.splits) - first;
    if (wg == 4) {
        if (t != 512) return;
        for (int i = 0; i < n; ++i) {
            const int s = i % D_ST;
            mbar_wait(empty + s, ((i / D_ST) & 1) ^ 1);
            mbar_expect(full + s, 8192);
            tma3(&a.k8, buf + s * 8192, full + s, 0, (first + i) * 64, kv);
        }
        return;
    }
    // queries: channel scales, one FP8 scale per row (8 threads x 16 values per row; 1024 pieces over 512 threads)
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = t + 512 * it, row = i >> 3, c = i & 7;
        const uint4 q = *reinterpret_cast<uint4 const*>(a.qp + (i64(u) * 128 + row) * 128 + 16 * c),
                    q2 = *reinterpret_cast<uint4 const*>(a.qp + (i64(u) * 128 + row) * 128 + 16 * c + 8);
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
        *reinterpret_cast<uint4*>(buf + D_Q8 + row * 128 + ((c ^ (row & 7)) << 4)) = make_uint4(y[0], y[1], y[2], y[3]);
    }
    proxy_fence();
    bar(1, 512);
    const int r0 = half * 64 + 16 * wp + t1;
    const float rsc[2] = {row_s[r0], row_s[r0 + 8]};
    const u64 dq = desc(sp(buf) + D_Q8 + half * 8192);
    float top[2] = {-INFINITY, -INFINITY};
    for (int i = pair; i < n; i += 2) {
        const int s = i % D_ST;
        mbar_wait(full + s, (i / D_ST) & 1);
        const u64 dk = desc(sp(buf) + s * 8192);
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
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1) {
            if (t0 == 0) tab[i * 128 + r0 + 8 * v1] = v[v1];
            top[v1] = fmaxf(top[v1], v[v1]);
        }
    }
    // both stage parities hold part of the row maximum
    if (t0 == 0) { row_s[128 + pair * 128 + r0] = top[0]; row_s[128 + pair * 128 + r0 + 8] = top[1]; }
    bar(1, 512);
    if (t < 128) a.rmax[(i64(u) * (a.splits + 1) + sp_) * 128 + t] = fmaxf(row_s[128 + t], row_s[256 + t]);
    for (int i = t; i < n * 32; i += 512) {
        const int tile = i >> 5, g = i & 31;                                       // 4 rows per 16-byte piece
        *reinterpret_cast<float4*>(a.lm + ((i64(u) * 4 + (g >> 3)) * a.tcap + first + tile) * 32 + (g & 7) * 4) =
            reinterpret_cast<float4 const*>(tab)[i];
    }
}

// ------------------------------------------------------------------------------------------------ 2. ranking
struct RankArgs {
    float const *lm, *rmax;
    BF const *q, *k;                // [qgroup][128][128], [kv][cap][128]
    RowBlock const* rb;
    float* score;                   // [head][stride], non-increasing up to rounding, one value per rank
    int* tile;                      // [head][stride]
    i64 ldkv;
    int nkv, splits, tcap, stride;
    float scale;
};
constexpr int R_SORT = 8 * 2048 * 4, R_ROWS = R_SORT + 2048 * 8, R_SUM = R_ROWS + 3 * 128, R_BYTES = R_SUM + 256 * 128;

__global__ void __launch_bounds__(256) rank_kernel(const __grid_constant__ RankArgs a) {
    in_order();
    extern __shared__ __align__(1024) char buf[];
    const int nh = 4 * a.nkv, u = blockIdx.x, h = u % nh, t = threadIdx.x, lane = t & 31, wp = t >> 5;
    const RowBlock rb = a.rb[u / nh];
    if (!(rb.flags & RB_SELECT)) return;
    const int tiles = (rb.len + 63) >> 6, m0 = rb.m0, cap = min(rb.cap, m0), qg = (u / nh) * a.nkv + (h >> 2), g = h & 3;
    float const* lm = a.lm + i64(u) * a.tcap * 32;
    float *part = reinterpret_cast<float*>(buf), *rows = reinterpret_cast<float*>(buf + R_ROWS), *sums = reinterpret_cast<float*>(buf + R_SUM);
    i64* key = reinterpret_cast<i64*>(buf + R_SORT);
    // warp = 4 rows, lane = tile mod 32
    float shift[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, all[4] = {}, kept[4] = {}, total[4], mand[4], pb[4] = {};
    for (int s = lane; s <= a.splits; s += 32) {
        const float4 x = *reinterpret_cast<float4 const*>(a.rmax + (i64(qg) * (a.splits + 1) + s) * 128 + g * 32 + wp * 4);
        shift[0] = fmaxf(shift[0], x.x); shift[1] = fmaxf(shift[1], x.y); shift[2] = fmaxf(shift[2], x.z); shift[3] = fmaxf(shift[3], x.w);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        shift[r] = shfl_max<5>(shift[r]);
        if (shift[r] == -INFINITY) shift[r] = 0.f;
    }
    for (int k = lane; k < tiles; k += 32) {
        const float4 x = *reinterpret_cast<float4 const*>(lm + k * 32 + wp * 4);
        const float v[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float w = expn(v[r] - shift[r]);
            all[r] += w;
            if (k >= m0) kept[r] += w;
        }
    }
    BF const* k0 = a.k + (i64(rb.slot) * a.nkv + (h >> 2)) * a.ldkv;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = tree(all[r]), m = tree(kept[r]);
        total[r] = shift[r] + log_ref(s);
        mand[r] = s > 0.f ? div_full(m, s) : 1.f;
        if (rb.flags & RB_BOS) {                                                   // token 0's exact probability
            BF const* q = a.q + (i64(qg) * 128 + g * 32 + wp * 4 + r) * 128;
            float d[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                d[c] = __bfloat162float(q[lane + 32 * c]) * __bfloat162float(k0[lane + 32 * c]);
#pragma unroll
                for (int bit = 16; bit; bit >>= 1) d[c] += __shfl_xor_sync(0xffffffff, d[c], bit);
            }
            if (total[r] > -INFINITY) pb[r] = expn(fmaf(a.scale, (d[0] + d[2]) + (d[1] + d[3]), -total[r]));
            mand[r] += pb[r];
        }
        if (lane == 0) { rows[wp * 4 + r] = total[r]; rows[32 + wp * 4 + r] = mand[r]; rows[64 + wp * 4 + r] = pb[r]; }
    }
    for (int k = lane; k < m0; k += 32) {
        const float4 x = *reinterpret_cast<float4 const*>(lm + k * 32 + wp * 4);
        const float v[4] = {x.x, x.y, x.z, x.w};
        float top = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool live = total[r] > -INFINITY;
            float p = expn(v[r] - (live ? total[r] : 0.f));
            if (k == 0 && (rb.flags & RB_BOS)) p = live ? fmaxf(p - pb[r], 0.f) : 0.f;
            top = fmaxf(top, p);
        }
        part[wp * m0 + k] = top;
    }
    __syncthreads();
    int n = 1;
    while (n < m0) n <<= 1;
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
    sort_desc(key, n, t, 256);
    // priorities of the first ``cap`` ranks: warp = group of 8 ranks (mod 8), lane = row
    const float tot = rows[lane], md = rows[32 + lane], pbos = rows[64 + lane];
    const bool live = tot > -INFINITY;
    const float room = 1.f - md, den = ex2(0.5f * log2_ref(fmaxf(room, 1e-6f)));
    const int groups = (cap + 7) >> 3;
    auto ladder = [&](int c, float(&p)[8], float(&x)[8]) {                          // running sums within a group of 8 ranks
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = c * 8 + i;
            p[i] = 0.f;
            if (r < cap) {
                const int k = tiles - 1 - int(key[r] & 0xffffffff);
                if (live) p[i] = expn(lm[k * 32 + lane] - tot);
                if (k == 0 && (rb.flags & RB_BOS)) p[i] = fmaxf(p[i] - pbos, 0.f);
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
    __syncthreads();
    if (wp == 0) {                                                                 // sums of all earlier groups, in order
        float run = sums[lane];
        for (int c = 1; c < groups; ++c) {
            const float x = sums[c * 32 + lane];
            sums[c * 32 + lane] = run;
            run += x;
        }
    }
    __syncthreads();
    for (int c = wp; c < groups; c += 8) {
        float p[8], x[8];
        ladder(c, p, x);
        const float before = sums[c * 32 + lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = c * 8 + i;
            const float cum = c ? x[i] + before : x[i];
            float s = live ? div_full(room + (p[i] - cum), den) : -INFINITY;
            s = fmaxf(shfl_max<5>(s), 0.f);
            if (lane == i && r < cap) {
                a.score[i64(u) * a.stride + r] = s;
                a.tile[i64(u) * a.stride + r] = tiles - 1 - int(key[r] & 0xffffffff);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ 3. commit and pack
struct PackArgs {
    float const* score;
    int const* tile;
    RowBlock const* rb;
    u32* lists;                     // [qgroup][list_cap]  (tile << 4) | head mask, ascending tiles
    int* count;                     // [qgroup][2]: entries of the list, kept (head, optional tile) pairs
    Table table;
    int stride, list_cap;
};
constexpr int P_MAP = 0, P_BAL = 65536, P_CNT = P_BAL + 512 * 4, P_KV = P_CNT + 512 * 4, P_BYTES = P_KV + 1024;

template <int K> __global__ void __launch_bounds__(512) pack_kernel(const __grid_constant__ PackArgs a) {      // K * 512 >= heads * cap
    in_order();
    extern __shared__ __align__(1024) char buf[];
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, wp = t >> 5, nkv = a.table.nkv, nh = 4 * nkv;
    const RowBlock rb = a.rb[b];
    if (!(rb.flags & RB_SELECT)) return;
    const int tiles = (rb.len + 63) >> 6, m0 = rb.m0, cap = min(rb.cap, m0), n = nh * cap;
    u32 *map = reinterpret_cast<u32*>(buf + P_MAP), *bal = reinterpret_cast<u32*>(buf + P_BAL);
    int *cnt = reinterpret_cast<int*>(buf + P_CNT), *kvs = reinterpret_cast<int*>(buf + P_KV);
    int *len = kvs, *folds = kvs + 16, *held = kvs + 32;                           // per KV head
    for (int i = t; i < (nkv * m0 + 3) >> 2; i += 512) reinterpret_cast<uint4*>(map)[i] = make_uint4(0, 0, 0, 0);
    // entries in rank-major order: ties go to the lower rank, then to the lower head
    int x[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        const int e = i * 512 + t;
        x[i] = e < n ? __float_as_int(a.score[i64(b * nh + e % nh) * a.stride + e / nh]) : -1;
    }
    const u64 chosen = pick_best(x, rb.pick, kvs + 128);
#pragma unroll
    for (int i = 0; i < K; ++i)
        if ((chosen >> i) & 1) {
            const int e = i * 512 + t, h = e % nh;
            reinterpret_cast<u8*>(map)[((h >> 2) * m0 + a.tile[i64(b * nh + h) * a.stride + e / nh]) * 4 + (h & 3)] = 1;
        }
    __syncthreads();
    // union lists: warps take groups of 32 consecutive tiles
    auto mask4 = [](u32 y) { return (y | (y >> 7) | (y >> 14) | (y >> 21)) & 15u; };
    const int per = (m0 + 31) >> 5, groups = nkv * per;
    if (t < nkv) held[t] = 0;
    __syncthreads();
    for (int c = wp; c < groups; c += 16) {
        const int kv = c / per, k = (c % per) * 32 + lane;
        const u32 y = k < m0 ? mask4(map[kv * m0 + k]) : 0, votes = __ballot_sync(0xffffffff, y != 0);
        int pairs = __popc(y);
#pragma unroll
        for (int d = 16; d; d >>= 1) pairs += __shfl_xor_sync(0xffffffff, pairs, d);
        if (lane == 0) { bal[c] = votes; cnt[c] = __popc(votes); atomicAdd(held + kv, pairs); }
    }
    __syncthreads();
    if (t < nkv) {
        int run = 0;
        for (int c = t * per; c < (t + 1) * per; ++c) { const int y = cnt[c]; cnt[c] = run; run += y; }
        const int qg = b * nkv + t;
        for (int k = m0; k < tiles; ++k) a.lists[i64(qg) * a.list_cap + run + k - m0] = (u32(k) << 4) | 15u;
        len[t] = run + tiles - m0;
        a.count[2 * qg] = run + tiles - m0;
        a.count[2 * qg + 1] = held[t];
        folds[t] = m0 > 0 && (rb.flags & RB_BOS) ? int(15u & ~mask4(map[t * m0])) : 0;
    }
    __syncthreads();
    for (int c = wp; c < groups; c += 16) {
        const int kv = c / per, k = (c % per) * 32 + lane;
        const u32 y = k < m0 ? mask4(map[kv * m0 + k]) : 0;
        if (y) a.lists[i64(b * nkv + kv) * a.list_cap + cnt[c] + __popc(bal[c] & ((1u << lane) - 1))] = (u32(k) << 4) | y;
    }
    deal(a.table, rb, b, t, 512, len, folds, true, kvs + 48);
}
}  // namespace g5

using namespace g5;
extern "C" int g5_disc(void const* q, int qgroups, void const* k, int kvs, i64 cap, void const* k8, i64 cap8, void const* chan,
                       void const* rb, void* lm, void* rmax, int nkv, int splits, int extra, int tcap, float scale2, void* stream) {
    DiscArgs a{};
    if (map3d(&a.k8, k8, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 128, cap8, kvs, 128, cap8 * 128, 64)) return -2;
    if (map3d(&a.q, q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 128, 128, qgroups, 128, 128 * 128, 64)) return -2;
    if (map3d(&a.k, k, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 128, cap, kvs, 128, cap * 128, 64)) return -2;
    a.qp = static_cast<BF const*>(q); a.chan = static_cast<float const*>(chan); a.rb = static_cast<RowBlock const*>(rb);
    a.lm = static_cast<float*>(lm); a.rmax = static_cast<float*>(rmax);
    a.nkv = nkv; a.splits = splits; a.units = qgroups; a.tcap = tcap; a.scale2 = scale2;
    return launch(disc_kernel, dim3(qgroups * splits + extra), 640, D_BYTES, static_cast<cudaStream_t>(stream), a);
}
extern "C" int g5_rank(void const* lm, void const* rmax, void const* q, void const* k, i64 cap, void const* rb, void* score,
                       void* tile, int heads, int nkv, int splits, int tcap, int stride, float scale, void* stream) {
    RankArgs a{static_cast<float const*>(lm), static_cast<float const*>(rmax), static_cast<BF const*>(q), static_cast<BF const*>(k),
               static_cast<RowBlock const*>(rb), static_cast<float*>(score), static_cast<int*>(tile), cap * 128, nkv, splits, tcap,
               stride, scale};
    return launch(rank_kernel, dim3(heads), 256, R_BYTES, static_cast<cudaStream_t>(stream), a);
}
extern "C" int g5_pack(void const* score, void const* tile, void const* rb, void* lists, void* count, void* segs, void* span,
                       int blocks, int nkv, int stride, int list_cap, int seg_stride, void* stream) {
    PackArgs a{static_cast<float const*>(score), static_cast<int const*>(tile), static_cast<RowBlock const*>(rb), static_cast<u32*>(lists),
               static_cast<int*>(count), {static_cast<Seg*>(segs), static_cast<Span*>(span), nkv, seg_stride}, stride, list_cap};
    const int k = (4 * nkv * stride + 511) / 512;
    auto s = static_cast<cudaStream_t>(stream);
    if (k <= 4) return launch(pack_kernel<4>, dim3(blocks), 512, P_BYTES, s, a);
    if (k <= 8) return launch(pack_kernel<8>, dim3(blocks), 512, P_BYTES, s, a);
    if (k <= 32) return launch(pack_kernel<32>, dim3(blocks), 512, P_BYTES, s, a);
    if (k <= 64) return launch(pack_kernel<64>, dim3(blocks), 512, P_BYTES, s, a);
    return -1;
}
