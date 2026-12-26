// SPDX-License-Identifier: Apache-2.0
// Attention of DiffusionGemma's LOCAL layers over vLLM's paged cache: a canvas of 256 rows, 16 heads of width 256, two per KV head, and a window
// of 1023 tokens to either side. Exact, like the FlashAttention-4 kernel that vLLM uses here, for dense and sparse steps alike.
//
// A unit is one half (128 rows) of a head. Its keys, at most 21 tiles of 64 tokens, are split over four blocks. When these are done with their
// products, each of them combines the partial results for a quarter of the rows. All 128 blocks run at the same time, so they may wait for each
// other. Neighbours (clusters of two) are the two heads of a KV head and read the same tiles.
//
// A page holds only 16 tokens, i.e. 2 KB of the 128-byte wide pieces that a tensor copy can load. But pages that follow each other in the
// sequence mostly follow each other in memory, too, upwards or downwards. The four pages of a tile are then loaded as one piece. Where the
// pages lie changes from request to request, so the result must not depend on it, not even in its last bit: the mask knows the order of the
// pages, the sum of the weights is the same from either end, and the values are added page by page in the order of the sequence.
#include "g5.cuh"

namespace g5 {
struct LocalArgs {
    CUtensorMap q, tile, page;      // queries [256][16 * 256]; the cache as rows of 8 heads x (256 K | 256 V) channels, in boxes of 64 and of 16 tokens
    int const *table, *len, *rows, *causal;  // page table (16 tokens per page), visible tokens, [0, rows of the canvas], 1: also causal
    BF* out;                        // [256][16][256]
    char* part;                     // partial results [unit][quarter][split], L_SHARE bytes each
    int *error, *work;              // set when a wait was given up; [unit] finished splits (low 16 bits) and quarters (high), 0 between launches
    int pages;                      // length of the table
};
constexpr int L_SPLITS = 4, L_D = 256, L_WINDOW = 1023, L_KST = 3, L_VST = 2, L_TILE = 32768, L_MOST = 6;              // most tiles of a block
constexpr int L_K = 65536, L_V = L_K + L_KST * L_TILE, L_END = L_V + L_VST * L_TILE, L_SHARE = 32 * L_D * 2 + 128;      // a share: 32 rows as 16-bit floats, their masses
static_assert(L_SPLITS * L_SHARE <= L_END);
struct LocalPlan { int page[4 * L_MOST], kind[L_MOST], spare[2]; };                // the pages; 0 single ones, 1 upwards, 2 downwards
constexpr int L_PLAN = L_END, L_BAR = L_PLAN + int(sizeof(LocalPlan)), L_BYTES = L_BAR + (2 * L_KST + 2 * L_VST + 2) * 8;
static_assert(L_BYTES <= SMEM_MAX && sizeof(LocalPlan) % 16 == 0);

// Scores of 64 keys that a row may not see become -inf. ``first``: position of the tile, ``flip``: 48 if its pages lie the other way round.
G5D void hide_local(float (&S)[32], int first, int flip, int len, int row0, bool causal) {
    const int t = threadIdx.x, t0 = t & 3, row = row0 + 16 * ((t >> 5) & 3) + ((t & 31) >> 2);
    if (first + 64 <= len && first + L_WINDOW >= row0 + 63 && (!causal || first + 63 <= row0)) return;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int at = first + ((8 * (j >> 2) + 2 * t0 + (j & 1)) ^ flip), r = row + 8 * ((j >> 1) & 1);
        if (at >= len || at + L_WINDOW < r || (causal && at > r)) S[j] = -INFINITY;
    }
}
__global__ void __launch_bounds__(384, 1) local_kernel(const __grid_constant__ LocalArgs a) {
    extern __shared__ __align__(1024) char buf[];
    LocalPlan& plan = *reinterpret_cast<LocalPlan*>(buf + L_PLAN);
    u64 *kfull = reinterpret_cast<u64*>(buf + L_BAR), *kempty = kfull + L_KST, *vfull = kempty + L_KST, *vempty = vfull + L_VST, *qfull = vempty + L_VST, *got = qfull + 1;
    const int t = threadIdx.x, lane = t & 31, split = blockIdx.y & 3, half = (blockIdx.y >> 2) & 1, head = (blockIdx.y >> 3) * 2 + blockIdx.x, unit = 2 * head + half;
    // the block's tiles [x, x + n)
    const int len = min(*a.len, 16 * a.pages), start = len - a.rows[1], from = max(0, start + 128 * half - L_WINDOW) >> 6, tiles = max(0, ((len + 63) >> 6) - from);
    const int x = from + tiles * split / L_SPLITS, n = min(from + tiles * (split + 1) / L_SPLITS - x, L_MOST);
    if (t == 0) {
#pragma unroll 1
        for (int s = 0; s < L_KST; ++s) { mbar_init(kfull + s, 2); mbar_init(kempty + s, 8); }
#pragma unroll 1
        for (int s = 0; s < L_VST; ++s) { mbar_init(vfull + s, 2); mbar_init(vempty + s, 8); }
        mbar_init(qfull, 1); mbar_init(got, 1);
    }
    __syncthreads();
    if (t >= 256) {                                                                // ---- four warps load: keys and values, two of their four pieces each
        regs_dec<40>();
        const int wp = (t >> 5) & 3, value = wp >> 1, piece = 2 * (wp & 1);
        if (t - 256 < 4 * n) {                                                     // (a page behind the last token: any other, the mask hides it)
            const int p = 4 * x + t - 256;
            plan.page[t - 256] = a.table[16 * p < len ? p : 4 * x + ((t - 256) & ~3)];
        }
        bar(2, 128);
        if (t - 256 < n) {
            int const* p = plan.page + 4 * (t - 256);
            const int d = p[1] - p[0];
            plan.kind[t - 256] = (d == 1 || d == -1) && p[2] - p[1] == d && p[3] - p[2] == d ? (d == 1 ? 1 : 2) : 0;
        }
        bar(2, 128);
        const int col = (head >> 1) * 2 * L_D + value * L_D + 64 * piece, stages = value ? L_VST : L_KST;
        char* const room = buf + (value ? L_V : L_K);
        u64 *full = value ? vfull : kfull, *empty = value ? vempty : kempty;
        bool early = true;                                                         // tokens before the canvas are older than the launch before this one
#pragma unroll 1
        for (int i = 0; i <= n; ++i) {
            if (early && (i == n || i == stages || (x + i + 1) * 64 > start)) {
                in_order();
                early = false;
                if (t == 256) {
                    mbar_expect(qfull, 65536);
#pragma unroll 1
                    for (int c = 0; c < 8; ++c) tma2(&a.q, buf + c * 8192, qfull, head * L_D + 64 * (c & 3), half * 128 + 64 * (c >> 2));
                }
            }
            if (i == n) break;
            const int s = i % stages;
            if (lane) continue;
            mbar_wait(empty + s, ((i / stages) & 1) ^ 1);
            mbar_expect(full + s, L_TILE / 2);
            int const* p = plan.page + 4 * i;
            const int kind = plan.kind[i];
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                char* d = room + s * L_TILE + (piece + c) * 8192;
                if (kind) tma2(&a.tile, d, full + s, col + 64 * c, 16 * p[kind == 1 ? 0 : 3]);
                else
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) tma2(&a.page, d + j * 2048, full + s, col + 64 * c, 16 * p[j]);
            }
        }
    } else {                                                                       // ---- two warpgroups multiply, 64 rows each
        regs_inc<232>();
        in_order();
        const int wg = t >> 7, w = (t >> 5) & 3, t0 = lane & 3, t1 = lane >> 2;
        const bool causal = *a.causal;
        const u32 q = sp(buf) + wg * 32768;
        mbar_wait(qfull, 0);
        float O[128], m[2] = {-1e30f, -1e30f}, z[2] = {0.f, 0.f};                  // sum of P V; the largest score so far; this thread's part of the sum of P
#pragma unroll
        for (int i = 0; i < 128; ++i) O[i] = 0.f;
        u32 P[16];
        auto score = [&](float (&S)[32], int i) {
            const u32 k = sp(buf) + L_K + i % L_KST * L_TILE;
            mbar_wait(kfull + i % L_KST, (i / L_KST) & 1);
            wg_fence();
#pragma unroll
            for (int c = 0; c < 16; ++c) mma_ss<64>(desc(q + (c >> 2) * 8192 + (c & 3) * 32), desc(k + (c >> 2) * 8192 + (c & 3) * 32), S, c);
            wg_commit();
        };
        auto gather = [&](int i) {
            const u32 v = sp(buf) + L_V + i % L_VST * L_TILE;
            mbar_wait(vfull + i % L_VST, (i / L_VST) & 1);
            wg_fence();
            if (plan.kind[i] == 2) {                                               // a product adds the 16 tokens of one page: the first page comes last in memory
#pragma unroll
                for (int c = 3; c >= 0; --c) mma_rs<256>(P + 4 * c, desc(v + c * 2048, 8192), O);
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) mma_rs<256>(P + 4 * c, desc(v + c * 2048, 8192), O);
            }
            wg_commit();
        };
        auto weigh = [&](float (&S)[32], float (&r)[2], int i) {                   // softmax weights in place; ``r``: factors for the sums so far
            hide_local(S, (x + i) * 64, plan.kind[i] == 2 ? 48 : 0, len, start + 128 * half + 64 * wg, causal);
            if (lane == 0) mbar_arrive(kempty + i % L_KST);
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                float top = S[2 * v];
#pragma unroll
                for (int j = 1; j < 16; ++j) top = fmaxf(top, S[4 * (j >> 1) + 2 * v + (j & 1)]);
                top = fmaxf(shfl_max<2>(top), m[v]);
                r[v] = ex2((m[v] - top) * LOG2E);
                m[v] = top;
                float sum[4] = {};                                                 // per page
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float& y = S[4 * (j >> 1) + 2 * v + (j & 1)];
                    y = ex2((y - top) * LOG2E);
                    sum[j >> 2] += y;
                }
                z[v] = z[v] * r[v] + ((sum[0] + sum[1]) + (sum[2] + sum[3]));      // (the same bits from either end)
            }
        };
        if (n > 0) {
            {
                float S[32], r[2];
                pin(S); pin(O);
                score(S, 0);
                wg_wait<0>();
                pin(S);
                weigh(S, r, 0);
#pragma unroll
                for (int j = 0; j < 16; ++j) P[j] = pack2(S[2 * j], S[2 * j + 1]);
            }
#pragma unroll 1
            for (int i = 1; i < n; ++i) {
                float S[32], r[2];
                pin(S); pin(P); pin(O);
                score(S, i);
                gather(i - 1);
                wg_wait<1>();
                pin(S);
                weigh(S, r, i);
                wg_wait<0>();
                pin(O); pin(P);
                if (lane == 0) mbar_arrive(vempty + (i - 1) % L_VST);
                if (r[0] != 1.f || r[1] != 1.f)
#pragma unroll
                    for (int j = 0; j < 128; ++j) O[j] *= r[(j >> 1) & 1];
#pragma unroll
                for (int j = 0; j < 16; ++j) P[j] = pack2(S[2 * j], S[2 * j + 1]);
            }
            pin(P); pin(O);
            gather(n - 1);
            wg_wait<0>();
            pin(O);
        }
        bar(1, 256);                                                               // nobody needs queries, keys or values any more
        // The partial result, relative to the mass of each row and as 16-bit floats: a thread's eight neighbouring values together.
        {
            const int set = w & 1;                                                 // the 16 rows of this warp are one of two sets of their quarter
            char* share = a.part + i64((unit * 4 + 2 * wg + (w >> 1)) * L_SPLITS + split) * L_SHARE;
            float f[2];
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                z[v] = shfl_sum<2>(z[v]);
                f[v] = z[v] > 0.f ? 1.f / z[v] : 0.f;
                if (t0 == 0) reinterpret_cast<float*>(share + 16384)[16 * set + 8 * v + t1] = z[v] > 0.f ? fmaf(m[v], LOG2E, lg2(z[v])) : -INFINITY;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float const* o = O + 8 * i;
                reinterpret_cast<uint4*>(share + set * 8192)[32 * i + lane] = make_uint4(half2(o[0] * f[0], o[1] * f[0]), half2(o[2] * f[1], o[3] * f[1]),
                                                                                         half2(o[4] * f[0], o[5] * f[0]), half2(o[6] * f[1], o[7] * f[1]));
            }
        }
        proxy_fence_all();                                                         // the others load it by asynchronous copies
        __threadfence();
        bar(1, 256);
        if (t == 0) {
            atomicAdd(a.work + unit, 1);
            wait_for(a.work + unit, 0xffff, L_SPLITS, a.error);
            proxy_fence_all();
            mbar_expect(got, L_SPLITS * L_SHARE);
            bulk(buf, a.part + i64(unit * 4 + split) * L_SPLITS * L_SHARE, L_SPLITS * L_SHARE, got);
            if ((atomicAdd(a.work + unit, 1 << 16) >> 16) == 3) a.work[unit] = 0;
        }
        mbar_wait(got, 0);
        // the quarter of this block: a warp takes one set of rows and a quarter of the channels
        const int wp = t >> 5, set = wp >> 2;
        float mass[L_SPLITS][2], sum[2], f[2];
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            float top = -INFINITY;
            sum[v] = 0.f;
#pragma unroll
            for (int s = 0; s < L_SPLITS; ++s) { mass[s][v] = reinterpret_cast<float const*>(buf + s * L_SHARE + 16384)[16 * set + 8 * v + t1]; top = fmaxf(top, mass[s][v]); }
#pragma unroll
            for (int s = 0; s < L_SPLITS; ++s) { mass[s][v] = mass[s][v] > -INFINITY ? ex2(mass[s][v] - top) : 0.f; sum[v] += mass[s][v]; }
            f[v] = sum[v] > 0.f ? 1.f / sum[v] : 0.f;
        }
        BF* o = a.out + (i64(half * 128 + 32 * split + 16 * set + t1) * 16 + head) * L_D + 2 * t0;
#pragma unroll 1
        for (int i = 4 * (wp & 3); i < 4 * (wp & 3) + 4; ++i) {
            float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s = 0; s < L_SPLITS; ++s) {
                const uint4 h = reinterpret_cast<uint4 const*>(buf + s * L_SHARE + set * 8192)[32 * i + lane];
                const u32 g[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = fmaf(half_at(g[k >> 1], k & 1), mass[s][(k >> 1) & 1], y[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) *reinterpret_cast<u32*>(o + (k & 1) * 8 * 16 * L_D + 16 * i + 8 * (k >> 1)) = pack2(y[2 * k] * f[k & 1], y[2 * k + 1] * f[k & 1]);
        }
    }
}
}  // namespace g5

using namespace g5;
// ``cache``: [pages][16 tokens][8 KV heads][K 256 | V 256], ``pages`` of them; ``table``: [entries] page of every 16 tokens; ``len`` [1], ``rows`` [2], ``causal`` [1]:
// vLLM's own int32 tensors. ``part``: room for 512 shares of 16512 bytes; ``work`` [33]: an error flag and counters, 0 at first.
extern "C" int g5_dg_local(void const* q, void const* cache, i64 pages, void const* table, int entries, void const* len, void const* rows, void const* causal,
                           void* out, void* part, void* work, void* stream) {
    if (sm_count() < L_SPLITS * 32) return -3;
    LocalArgs a{};
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    if (map2d(&a.q, q, T, 2, 16 * L_D, 256, 16 * L_D, 64) || map2d(&a.tile, cache, T, 2, 16 * L_D, 16 * pages, 16 * L_D, 64) ||
        map2d(&a.page, cache, T, 2, 16 * L_D, 16 * pages, 16 * L_D, 16))
        return -2;
    a.table = static_cast<int const*>(table); a.len = static_cast<int const*>(len); a.rows = static_cast<int const*>(rows); a.causal = static_cast<int const*>(causal);
    a.out = static_cast<BF*>(out); a.pages = entries; a.part = static_cast<char*>(part); a.error = static_cast<int*>(work); a.work = a.error + 1;
    return launch_in(Place{2, true}, local_kernel, dim3(2, L_SPLITS * 16), 384, L_BYTES, static_cast<cudaStream_t>(stream), a);
}
