// SPDX-License-Identifier: Apache-2.0
// Tile selection of a refresh step in DiffusionGemma's GLOBAL layers (head width 512, 16 query heads x 256 canvas rows, 2 KV
// heads, softmax scale 1, paged BF16 cache). All lengths and budgets are read from a device table, so the whole chain can
// be captured once inside vLLM's FULL CUDA graph and replayed for any canvas position.
//
// A unit is (head, 128 rows); there are 32. Launches:
//   disc    log-sum-exp of every KV64 tile and row from the FP8 keys (the canvas tiles exactly from the BF16 pages)
//   norm    per unit and 32 rows: token 0 moves into a phantom always-kept column, totals, partial tile maxima
//   tail    per unit: sort the tiles, priorities of the first ``cap`` ranks
//   commit  best ``pick`` priorities over all units -> keep map
//   lists   per unit: ascending kept optional tiles -> page table entries of the FlashAttention-4 consumer
// ``qpack`` runs in every sparse step: it lays out the queries for the consumer and appends the tiles ``[base, T)`` that are
// always kept. ``base`` is the first canvas tile at the last refresh, so carrying a map to the next canvas needs nothing but
// a new table row: the tiles committed since then simply belong to the always-kept tail. ``store8`` copies newly committed
// keys to FP8. Fields of the table row: ``pad[0]`` = base, ``pad[1]`` = tokens that already have an FP8 copy.
// Sums follow the order of the frozen Triton chain (``dg_fast_lse`` -> phantom -> ``select_principled``).
#include "pick.cuh"

namespace g5 {
constexpr int UNITS = 32, HK = 2, DW = 512;

struct DgDiscArgs {
    CUtensorMap k8;                 // [2][cap8][512] FP8
    BF const *q, *cache;            // query [row * qs0 + head * qs1 + d]; cache [page * kp + kv * kh + token * kt + d]
    int const* table;               // page table of the request (32 tokens per page)
    float const* chan;              // [2][512]
    RowBlock const* st;             // one entry: len, m0, pick, cap
    float *lm, *rmax;               // [32][tcap][128], [32][splits][128]
    i64 qs0, qs1, kp, kh, kt;
    int splits, tcap;
    float scale2;
};
constexpr int G_ST = 3, G_STAGE = 32768, G_Q = G_ST * G_STAGE, G_ROW = G_Q + 131072, G_BAR = G_ROW + 2048, G_BYTES = G_BAR + 2 * G_ST * 8;

__global__ void __launch_bounds__(544, 1) dg_disc_kernel(const __grid_constant__ DgDiscArgs a) {
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + G_BAR), *empty = full + G_ST;
    float *rs = reinterpret_cast<float*>(buf + G_ROW), *top_s = rs + 256;
    const int t = threadIdx.x, wg = t >> 7, lane = t & 31, h = blockIdx.x / a.splits, sp_ = blockIdx.x % a.splits, kv = h >> 3;
    const RowBlock st = *a.st;
    const int first = int(i64(st.m0) * sp_ / a.splits), n = int(i64(st.m0) * (sp_ + 1) / a.splits) - first;
    if (t == 512)
        for (int s = 0; s < G_ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 16); }
    __syncthreads();
    if (wg == 4) {
        if (t != 512) return;
        for (int i = 0; i < n; ++i) {
            const int s = i % G_ST;
            mbar_wait(empty + s, ((i / G_ST) & 1) ^ 1);
            mbar_expect(full + s, G_STAGE);
            for (int c = 0; c < 4; ++c) tma3(&a.k8, buf + s * G_STAGE + c * 8192, full + s, c * 128, (first + i) * 64, kv);
        }
        return;
    }
    // ---------------------------------------------------------------- FP8 queries: a warp quantizes one row at a time
    {
        float ch[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) ch[j] = a.chan[kv * DW + 16 * lane + j];
        for (int row = t >> 5; row < 256; row += 16) {
            BF const* q = a.q + row * a.qs0 + h * a.qs1 + 16 * lane;
            const uint4 q0 = *reinterpret_cast<uint4 const*>(q), q1 = *reinterpret_cast<uint4 const*>(q + 8);
            const u32 w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            float x[16], top = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                x[j] = ((j & 1) ? hi(w[j >> 1]) : lo(w[j >> 1])) * ch[j];
                top = fmaxf(top, fabsf(x[j]));
            }
            const float s = div_full(fmaxf(shfl_max<5>(top), 1e-30f), 448.f);
            if (lane == 0) rs[row] = s * a.scale2;
            u32 y[4] = {0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                const float2 g = make_float2(fminf(fmaxf(x[j] / s, -448.f), 448.f), fminf(fmaxf(x[j + 1] / s, -448.f), 448.f));
                y[j >> 2] |= u32(__nv_cvt_float2_to_fp8x2(g, __NV_SATFINITE, __NV_E4M3)) << (8 * (j & 2));
            }
            *reinterpret_cast<uint4*>(buf + G_Q + (lane >> 3) * 32768 + row * 128 + (((lane & 7) ^ (row & 7)) << 4)) = make_uint4(y[0], y[1], y[2], y[3]);
        }
    }
    proxy_fence();
    bar(1, 512);
    const int tt = t & 127, wp = tt >> 5, t0 = lane & 3, t1 = lane >> 2, r0 = wg * 64 + 16 * wp + t1, qb = r0 >> 7;
    const float rsc[2] = {rs[r0], rs[r0 + 8]};
    const u32 qs = sp(buf) + G_Q + wg * 8192;
    float top[2] = {-INFINITY, -INFINITY};
    for (int i = 0; i < n; ++i) {
        const int s = i % G_ST;
        mbar_wait(full + s, (i / G_ST) & 1);
        const u32 ks = sp(buf) + s * G_STAGE;
        float S[32], v[2];
        pin(S);
        wg_fence();
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_ss<64, true>(desc(qs + c * 32768) + 2 * j, desc(ks + c * 8192) + 2 * j, S, c | j);
        wg_commit();
        wg_wait<0>();
        pin(S);
        if (lane == 0) mbar_arrive(empty + s);
        tile_lse<false>(S, rsc, v);
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1) {
            if (t0 == 0) a.lm[(i64(h * 2 + qb) * a.tcap + first + i) * 128 + ((r0 + 8 * v1) & 127)] = v[v1];
            if (first + i > 0) top[v1] = fmaxf(top[v1], v[v1]);                    // tile 0 changes later (phantom column)
        }
    }
    if (t0 == 0) { top_s[r0] = top[0]; top_s[r0 + 8] = top[1]; }
    bar(1, 512);
    // ---------------------------------------------------------------- canvas tiles, exact: 128 rows, a share of the tiles
    const int half = sp_ & 1, tiles = (st.len + 63) >> 6, share = a.splits >> 1;
    const int unit = h * 2 + half;
    float best[2] = {-INFINITY, -INFINITY};
    char *qx = buf, *kx = buf + 131072;                                            // [8 K chunks][128 rows], [8 K chunks][64 keys]
    if (sp_ < 2 * share && st.m0 + (sp_ >> 1) < tiles) {
        for (int i = t; i < 8192; i += 512) {                                      // 128 rows x 64 pieces of 16 bytes
            const int row = i >> 6, p = i & 63;
            *reinterpret_cast<uint4*>(qx + (p >> 3) * 16384 + row * 128 + (((p & 7) ^ (row & 7)) << 4)) =
                *reinterpret_cast<uint4 const*>(a.q + (half * 128 + row) * a.qs0 + h * a.qs1 + 8 * p);
        }
        for (int k = st.m0 + (sp_ >> 1); k < tiles; k += share) {
            for (int i = t; i < 4096; i += 512) {
                const int row = i >> 6, p = i & 63, x = k * 64 + row;
                uint4 y = make_uint4(0, 0, 0, 0);
                if (x < st.len) y = *reinterpret_cast<uint4 const*>(a.cache + a.table[x >> 5] * a.kp + kv * a.kh + (x & 31) * a.kt + 8 * p);
                *reinterpret_cast<uint4*>(kx + (p >> 3) * 8192 + row * 128 + (((p & 7) ^ (row & 7)) << 4)) = y;
            }
            proxy_fence();
            bar(1, 512);
            if (wg < 2) {
                float S[32], v[2];
                const float sc[2] = {a.scale2, a.scale2};
                const int nk = st.len - k * 64;
                pin(S);
                wg_fence();
#pragma unroll
                for (int c = 0; c < 8; ++c)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        mma_ss<64>(desc(sp(qx) + c * 16384 + wg * 8192) + 2 * j, desc(sp(kx) + c * 8192) + 2 * j, S, c | j);
                wg_commit();
                wg_wait<0>();
                pin(S);
                if (nk < 64)
#pragma unroll
                    for (int c = 0; c < 32; ++c)
                        if (8 * (c >> 2) + 2 * t0 + (c & 1) >= nk) S[c] = -INFINITY;
                tile_lse<true>(S, sc, v);
#pragma unroll
                for (int v1 = 0; v1 < 2; ++v1) {
                    if (t0 == 0) a.lm[(i64(unit) * a.tcap + k) * 128 + r0 + 8 * v1] = v[v1];
                    best[v1] = fmaxf(best[v1], v[v1]);
                }
            }
            bar(1, 512);
        }
    }
    if (wg < 2 && t0 == 0)
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1) {
            const int row = r0 + 8 * v1;
            top_s[half * 128 + row] = fmaxf(top_s[half * 128 + row], best[v1]);
        }
    bar(1, 512);
    if (t < 256) a.rmax[(i64(h * 2 + (t >> 7)) * a.splits + sp_) * 128 + (t & 127)] = top_s[t];
}

// ------------------------------------------------------------------------------------------------ totals and tile maxima
struct DgRankArgs {
    float const *lm, *rmax, *bos;   // [32][tcap][128], [32][splits][128], [32][128] logits of token 0
    RowBlock const* st;
    float *row, *pmax;              // [32][3][128] total, always-kept share, log mass of tile 0 without token 0; [32][4][tcap]
    float* score;                   // [32][stride]
    int* tile;                      // [32][stride]
    int splits, tcap, stride;
};
__global__ void __launch_bounds__(256) dg_norm_kernel(const __grid_constant__ DgRankArgs a) {
    extern __shared__ __align__(1024) char buf[];
    float* part = reinterpret_cast<float*>(buf);                                   // [8 warps][tiles]
    const int unit = blockIdx.x, r32 = blockIdx.y * 32, t = threadIdx.x, lane = t & 31, wp = t >> 5;
    const RowBlock st = *a.st;
    const int tiles = (st.len + 63) >> 6, m0 = st.m0;
    float const* lm = a.lm + i64(unit) * a.tcap * 128 + r32 + 4 * wp;
    const float4 a0 = *reinterpret_cast<float4 const*>(lm), b0 = *reinterpret_cast<float4 const*>(a.bos + unit * 128 + r32 + 4 * wp);
    const float a1[4] = {a0.x, a0.y, a0.z, a0.w}, b1[4] = {b0.x, b0.y, b0.z, b0.w};
    float first[4], ph[4], shift[4], all[4] = {}, kept[4] = {}, total[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {                                                  // ``bos_phantom_inplace``
        const float b = fminf(b1[r], a1[r]);
        const bool ok = isfinite(a1[r]);
        const float ratio = ok ? expf(b - a1[r]) : 0.f;
        ph[r] = ok ? b : a1[r];
        first[r] = ok ? a1[r] + log1pf(-fminf(ratio, 1.f - 9.5367431640625e-07f)) : a1[r];
        shift[r] = -INFINITY;
    }
    for (int s = lane; s < a.splits; s += 32) {
        const float4 x = *reinterpret_cast<float4 const*>(a.rmax + (i64(unit) * a.splits + s) * 128 + r32 + 4 * wp);
        shift[0] = fmaxf(shift[0], x.x); shift[1] = fmaxf(shift[1], x.y); shift[2] = fmaxf(shift[2], x.z); shift[3] = fmaxf(shift[3], x.w);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        shift[r] = fmaxf(shfl_max<5>(shift[r]), fmaxf(first[r], ph[r]));
        if (shift[r] == -INFINITY) shift[r] = 0.f;
    }
    auto load = [&](int k, float(&v)[4]) {                                         // column k of the widened log-mass table
        if (k == tiles) {
#pragma unroll
            for (int r = 0; r < 4; ++r) v[r] = ph[r];
        } else {
            const float4 x = *reinterpret_cast<float4 const*>(lm + i64(k) * 128);
            v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w;
            if (k == 0)
#pragma unroll
                for (int r = 0; r < 4; ++r) v[r] = first[r];
        }
    };
    for (int k = lane; k <= tiles; k += 32) {
        float v[4];
        load(k, v);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float w = expn(v[r] - shift[r]);
            all[r] += w;
            if (k >= m0) kept[r] += w;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = tree(all[r]), m = tree(kept[r]);
        total[r] = shift[r] + log_ref(s);
        if (lane == 0) {
            float* o = a.row + i64(unit) * 384 + r32 + 4 * wp + r;
            o[0] = total[r];
            o[128] = s > 0.f ? div_full(m, s) : 1.f;
            o[256] = first[r];
        }
        if (total[r] == -INFINITY) total[r] = 0.f;
    }
    for (int k = lane; k < m0; k += 32) {
        float v[4], top = 0.f;
        load(k, v);
#pragma unroll
        for (int r = 0; r < 4; ++r) top = fmaxf(top, expn(v[r] - total[r]));
        part[wp * m0 + k] = top;
    }
    __syncthreads();
    for (int k = t; k < m0; k += 256) {
        float top = part[k];
#pragma unroll
        for (int w = 1; w < 8; ++w) top = fmaxf(top, part[w * m0 + k]);
        a.pmax[(i64(unit) * 4 + blockIdx.y) * a.tcap + k] = top;
    }
}

constexpr int W_SUM = 2048 * 8;                                                      // then 512 bytes per group of 4 ranks
__global__ void __launch_bounds__(256) dg_tail_kernel(const __grid_constant__ DgRankArgs a) {
    extern __shared__ __align__(1024) char buf[];
    i64* key = reinterpret_cast<i64*>(buf);
    float* sums = reinterpret_cast<float*>(buf + W_SUM);                           // [groups of 4 ranks][128 rows]
    const int unit = blockIdx.x, t = threadIdx.x, lane = t & 31, wp = t >> 5;
    const RowBlock st = *a.st;
    const int tiles = (st.len + 63) >> 6, m0 = st.m0, cap = min(st.cap, m0);
    int n = 1;
    while (n < m0) n <<= 1;
    for (int k = t; k < n; k += 256) {
        i64 y = -1;
        if (k < m0) {
            float top = 0.f;
#pragma unroll
            for (int g = 0; g < 4; ++g) top = fmaxf(top, a.pmax[(i64(unit) * 4 + g) * a.tcap + k]);
            y = (i64(__float_as_int(top)) << 32) | (tiles - k);
        }
        key[k] = y;
    }
    sort_desc(key, n, t, 256);
    float const *lm = a.lm + i64(unit) * a.tcap * 128, *row = a.row + i64(unit) * 384;
    const int groups = (cap + 3) >> 2;
    float tot[4], md[4], first[4], den[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int r = g * 32 + lane;
        tot[g] = row[r]; md[g] = row[128 + r]; first[g] = row[256 + r];
        den[g] = ex2(0.5f * log2_ref(fmaxf(1.f - md[g], 1e-6f)));
    }
    auto ladder = [&](int c, int g, float(&p)[4], float(&x)[4]) {                   // running sums within 4 ranks
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = c * 4 + i;
            p[i] = 0.f;
            if (r < cap && tot[g] > -INFINITY) {
                const int k = tiles - int(key[r] & 0xffffffff);
                p[i] = expn((k ? lm[i64(k) * 128 + g * 32 + lane] : first[g]) - tot[g]);
            }
        }
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = i > 0 ? p[i] + p[i - 1] : p[i];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = i > 1 ? y[i] + y[i - 2] : y[i];
    };
    for (int c = wp; c < groups; c += 8)
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float p[4], x[4];
            ladder(c, g, p, x);
            sums[c * 128 + g * 32 + lane] = x[3];
        }
    __syncthreads();
    if (t < 128) {
        float run = sums[t];
        for (int c = 1; c < groups; ++c) {
            const float x = sums[c * 128 + t];
            sums[c * 128 + t] = run;
            run += x;
        }
    }
    __syncthreads();
    for (int c = wp; c < groups; c += 8) {
        float best[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float p[4], x[4];
            ladder(c, g, p, x);
            const float before = sums[c * 128 + g * 32 + lane];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float cum = c ? x[i] + before : x[i];
                best[i] = fmaxf(best[i], tot[g] > -INFINITY ? div_full((1.f - md[g]) + (p[i] - cum), den[g]) : -INFINITY);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = c * 4 + i;
            const float s = fmaxf(shfl_max<5>(best[i]), 0.f);
            if (lane == i && r < cap) {
                a.score[i64(unit) * a.stride + r] = s;
                a.tile[i64(unit) * a.stride + r] = tiles - int(key[r] & 0xffffffff);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ keep map
struct DgCommitArgs { float const* score; int const* tile; RowBlock const* st; u8* keep; int stride, tcap; };
template <int K> __global__ void __launch_bounds__(512) dg_commit_kernel(DgCommitArgs a) {
    extern __shared__ __align__(1024) u8 map[];                                    // [32][2048], then 64 words
    int* ws = reinterpret_cast<int*>(map + UNITS * 2048);
    const RowBlock st = *a.st;
    const int t = threadIdx.x, tiles = (st.len + 63) >> 6, m0 = st.m0, cap = min(st.cap, m0), n = UNITS * cap;
    for (int i = t; i < UNITS * 128; i += 512) reinterpret_cast<uint4*>(map)[i] = make_uint4(0, 0, 0, 0);
    int x[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        const int e = i * 512 + t;
        x[i] = e < n ? __float_as_int(a.score[i64(e % UNITS) * a.stride + e / UNITS]) : -1;
    }
    const u64 chosen = pick_best(x, st.pick, ws);
#pragma unroll
    for (int i = 0; i < K; ++i)
        if ((chosen >> i) & 1) {
            const int e = i * 512 + t, u = e % UNITS;
            map[u * 2048 + a.tile[i64(u) * a.stride + e / UNITS]] = 1;
        }
    for (int i = t; i < UNITS * (tiles - m0); i += 512) map[(i % UNITS) * 2048 + m0 + i / UNITS] = 1;
    __syncthreads();
    for (int i = t; i < UNITS * 128; i += 512) {
        const int u = i >> 7, p = i & 127;
        if (p * 16 < a.tcap) *reinterpret_cast<uint4*>(a.keep + i64(u) * a.tcap + p * 16) = reinterpret_cast<uint4 const*>(map)[i];
    }
}

// ------------------------------------------------------------------------------------------------ page lists of the consumer
// Page ids address one KV head of the interleaved cache: ``subpage * (32 * HK) + kv`` with 32-token pages (the read-only
// one-head view of ``gate3_dg_consumer.ResidentPagedFA4``).
struct DgListArgs {
    u8 const* keep;
    int const* table;
    RowBlock const* st;
    int *pages, *count;             // [32][width]; [32][2] = {optional tiles kept, tile 0 kept}
    int tcap, width;
};
__global__ void __launch_bounds__(256) dg_lists_kernel(DgListArgs a) {
    __shared__ int cnt[64];
    __shared__ u32 bits[64];
    const RowBlock st = *a.st;
    const int u = blockIdx.x, t = threadIdx.x, lane = t & 31, wp = t >> 5, kv = u >> 4, words = (st.m0 + 31) >> 5;
    u8 const* keep = a.keep + i64(u) * a.tcap;
    for (int c = wp; c < words; c += 8) {
        const int k = c * 32 + lane;
        const u32 v = __ballot_sync(0xffffffff, k < st.m0 && keep[k]);
        if (lane == 0) { bits[c] = v; cnt[c] = __popc(v); }
    }
    __syncthreads();
    if (t == 0) {
        int run = 0;
        for (int c = 0; c < words; ++c) { const int y = cnt[c]; cnt[c] = run; run += y; }
        a.count[2 * u] = run;
        a.count[2 * u + 1] = words ? bits[0] & 1 : 0;
    }
    __syncthreads();
    int* pages = a.pages + i64(u) * a.width;
    for (int c = wp; c < words; c += 8)
        if ((bits[c] >> lane) & 1) {
            const int k = c * 32 + lane, at = cnt[c] + __popc(bits[c] & ((1u << lane) - 1));
            pages[2 * at] = a.table[2 * k] * (32 * HK) + kv;
            pages[2 * at + 1] = a.table[2 * k + 1] * (32 * HK) + kv;
        }
}

struct DgPackArgs {
    BF const* q;                    // [rows][16][512]
    int const* table;
    RowBlock const* st;
    int const* count;
    BF* out;                        // [32][128][512]
    int *pages, *lengths, *bosk;    // [32][width], [32], [32]
    i64 qs0, qs1;
    int width;
};
__global__ void __launch_bounds__(256) dg_qpack_kernel(DgPackArgs a) {
    const RowBlock st = *a.st;
    const int u = blockIdx.x, t = threadIdx.x, h = u >> 1, n = st.len - st.start, kv = u >> 4;
    const int base = st.pad[0], tiles = (st.len + 63) >> 6, cnt = a.count[2 * u];
    for (int i = t; i < 8192; i += 256) {                                          // 128 rows x 64 pieces of 16 bytes
        const int r = i >> 6, row = (u & 1) * 128 + r;
        uint4 x = make_uint4(0, 0, 0, 0);
        if (row < n) x = *reinterpret_cast<uint4 const*>(a.q + row * a.qs0 + h * a.qs1 + (i & 63) * 8);
        *reinterpret_cast<uint4*>(a.out + (i64(u) * 128 + r) * DW + (i & 63) * 8) = x;
    }
    int* pages = a.pages + i64(u) * a.width + 2 * cnt;
    for (int i = t; i < 2 * (tiles - base); i += 256) {
        const int x = 2 * base + i;                                                // page of 32 tokens
        pages[i] = (32 * x < st.len ? a.table[x] : 0) * (32 * HK) + kv;
    }
    if (t == 0) {
        a.lengths[u] = (cnt + tiles - base) * 64 - (st.len & 63 ? 64 - (st.len & 63) : 0);
        a.bosk[u] = base == 0 || a.count[2 * u + 1];
    }
}

// ------------------------------------------------------------------------------------------------ FP8 copy of the keys
struct DgStoreArgs { BF const* cache; int const* table; float const* chan; RowBlock const* st; u8* k8; float* top; i64 kp, kh, kt, cap8; };
G5D BF const* key_row(DgStoreArgs const& a, int kv, int x) { return a.cache + a.table[x >> 5] * a.kp + kv * a.kh + (x & 31) * a.kt; }
__global__ void __launch_bounds__(256) dg_store8_kernel(DgStoreArgs a) {
    const RowBlock st = *a.st;
    const int kv = blockIdx.x, t = threadIdx.x, lane = t & 31, from = st.pad[1], n = 64 * st.m0 - from;
    if (n <= 0) return;
    const int r0 = from + int(i64(n) * blockIdx.y / gridDim.y), r1 = from + int(i64(n) * (blockIdx.y + 1) / gridDim.y);
    float ch[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) ch[j] = a.chan[kv * DW + 16 * lane + j];
    for (int x = r0 + (t >> 5); x < r1; x += 8) {
        BF const* k = key_row(a, kv, x) + 16 * lane;
        const uint4 q0 = *reinterpret_cast<uint4 const*>(k), q1 = *reinterpret_cast<uint4 const*>(k + 8);
        const u32 w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        u32 y[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            const float2 g = make_float2(fminf(fmaxf(lo(w[j >> 1]) / ch[j], -448.f), 448.f), fminf(fmaxf(hi(w[j >> 1]) / ch[j + 1], -448.f), 448.f));
            y[j >> 2] |= u32(__nv_cvt_float2_to_fp8x2(g, __NV_SATFINITE, __NV_E4M3)) << (8 * (j & 2));
        }
        *reinterpret_cast<uint4*>(a.k8 + (i64(kv) * a.cap8 + x) * DW + 16 * lane) = make_uint4(y[0], y[1], y[2], y[3]);
    }
}
__global__ void __launch_bounds__(256) dg_amax_kernel(DgStoreArgs a) {             // largest |key| per channel over the optional tiles
    const RowBlock st = *a.st;
    const int kv = blockIdx.x, t = threadIdx.x, lane = t & 31, n = 64 * st.m0;
    const int r0 = int(i64(n) * blockIdx.y / gridDim.y), r1 = int(i64(n) * (blockIdx.y + 1) / gridDim.y);
    float top[16] = {};
    for (int x = r0 + (t >> 5); x < r1; x += 8) {
        BF const* k = key_row(a, kv, x) + 16 * lane;
        const uint4 q0 = *reinterpret_cast<uint4 const*>(k), q1 = *reinterpret_cast<uint4 const*>(k + 8);
        const u32 w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) top[j] = fmaxf(top[j], fabsf((j & 1) ? hi(w[j >> 1]) : lo(w[j >> 1])));
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) atomicMax(reinterpret_cast<int*>(a.top + kv * DW + 16 * lane + j), __float_as_int(top[j]));   // >= 0
}
}  // namespace g5

using namespace g5;
extern "C" int g5_dg_disc(void const* q, i64 qs0, i64 qs1, void const* cache, i64 kp, i64 kh, i64 kt, void const* table, void const* k8,
                          i64 cap8, void const* chan, void const* st, void* lm, void* rmax, int splits, int tcap, float scale2,
                          void* stream) {
    DgDiscArgs a{};
    if (splits & 1 || map3d(&a.k8, k8, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, DW, cap8, HK, DW, cap8 * DW, 64)) return -2;
    a.q = static_cast<BF const*>(q); a.cache = static_cast<BF const*>(cache); a.table = static_cast<int const*>(table);
    a.chan = static_cast<float const*>(chan); a.st = static_cast<RowBlock const*>(st);
    a.lm = static_cast<float*>(lm); a.rmax = static_cast<float*>(rmax);
    a.qs0 = qs0; a.qs1 = qs1; a.kp = kp; a.kh = kh; a.kt = kt;
    a.splits = splits; a.tcap = tcap; a.scale2 = scale2;
    return launch(dg_disc_kernel, dim3(16 * splits), 544, G_BYTES, static_cast<cudaStream_t>(stream), a);
}
extern "C" int g5_dg_rank(void const* lm, void const* rmax, void const* bos, void const* st, void* row, void* pmax, void* score,
                          void* tile, int splits, int tcap, int stride, void* stream) {
    DgRankArgs a{static_cast<float const*>(lm), static_cast<float const*>(rmax), static_cast<float const*>(bos),
                 static_cast<RowBlock const*>(st), static_cast<float*>(row), static_cast<float*>(pmax), static_cast<float*>(score),
                 static_cast<int*>(tile), splits, tcap, stride};
    auto s = static_cast<cudaStream_t>(stream);
    const int rc = launch(dg_norm_kernel, dim3(UNITS, 4), 256, 8 * size_t(tcap) * 4, s, a);
    return rc ? rc : launch(dg_tail_kernel, dim3(UNITS), 256, W_SUM + size_t((stride + 3) >> 2) * 512, s, a);
}
extern "C" int g5_dg_pack(void const* score, void const* tile, void const* st, void const* table, void* keep, void* pages,
                          void* count, int stride, int tcap, int width, void* stream) {
    if (tcap > 2048 || tcap & 15) return -1;
    DgCommitArgs a{static_cast<float const*>(score), static_cast<int const*>(tile), static_cast<RowBlock const*>(st), static_cast<u8*>(keep), stride, tcap};
    DgListArgs b{static_cast<u8 const*>(keep), static_cast<int const*>(table), static_cast<RowBlock const*>(st), static_cast<int*>(pages),
                 static_cast<int*>(count), tcap, width};
    auto s = static_cast<cudaStream_t>(stream);
    const int k = (UNITS * stride + 511) / 512;
    if (k > 64) return -1;
    const int rc = launch(k <= 16 ? dg_commit_kernel<16> : dg_commit_kernel<64>, dim3(1), 512, UNITS * 2048 + 256, s, a);
    if (rc) return rc;
    dg_lists_kernel<<<UNITS, 256, 0, s>>>(b);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int g5_dg_qpack(void const* q, i64 qs0, i64 qs1, void const* table, void const* st, void const* count, void* out,
                           void* pages, void* lengths, void* bosk, int width, void* stream) {
    DgPackArgs a{static_cast<BF const*>(q), static_cast<int const*>(table), static_cast<RowBlock const*>(st), static_cast<int const*>(count),
                 static_cast<BF*>(out), static_cast<int*>(pages), static_cast<int*>(lengths), static_cast<int*>(bosk), qs0, qs1, width};
    dg_qpack_kernel<<<UNITS, 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return static_cast<int>(cudaGetLastError());
}
// ``top`` set: channel maxima of the optional keys (the caller zeroes it); otherwise FP8 copy of the keys ``[pad[1], 64 m0)``
extern "C" int g5_dg_store8(void const* cache, i64 kp, i64 kh, i64 kt, void const* table, void const* chan, void const* st, void* k8,
                            i64 cap8, void* top, int blocks, void* stream) {
    DgStoreArgs a{static_cast<BF const*>(cache), static_cast<int const*>(table), static_cast<float const*>(chan), static_cast<RowBlock const*>(st),
                  static_cast<u8*>(k8), static_cast<float*>(top), kp, kh, kt, cap8};
    auto s = static_cast<cudaStream_t>(stream);
    if (top) dg_amax_kernel<<<dim3(HK, blocks), 256, 0, s>>>(a);
    else dg_store8_kernel<<<dim3(HK, blocks), 256, 0, s>>>(a);
    return static_cast<int>(cudaGetLastError());
}
