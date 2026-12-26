// SPDX-License-Identifier: Apache-2.0
// Feed-forward half of a DiffusionGemma layer for the 256 rows of a canvas: 128 experts (2816 -> 704 -> 2816, eight per token) next to a
// dense MLP of width 2112, with a norm before and after everything. PyTorch needs 24 launches for it. Here it is two:
//   route    the attention output is normalized and added to the residual rows; from the sum come the input of the dense MLP, that of
//            the experts, and that of the router; then the router's product and the best eight experts of every row with their weights.
//            The eight blocks of a cluster hold different channels of the same 32 rows and send each other their parts of the sums.
//   experts  ``experts.cuh`` with the dense MLP as the expert for every row; then, row by row, the norms of both outputs, the norm of
//            their sum, the residual, the layer's scalar, and the norm at the start of the next layer (or of the LM head).
// The first launch rounds to BF16 where vLLM's kernels do, so its results have the same bits; the second keeps the sum of the experts and the
// norms behind it in FP32 and rounds the residual rows only.
// Both do their work on rows as short loops over shared memory: they run once per launch, so their code is always read from memory.
#include "experts.cuh"

namespace g5 {
constexpr int GH = 2816, GEXPERTS = 128;

// ------------------------------------------------------------------------------------------------ router
struct GemmaRouteArgs {
    CUtensorMap w, os, xs;          // router weights [128][2816]; attention output and residual rows [rows][2816]
    BF *x, *y1, *y2;                // residual rows (in place); normalized: input of the dense MLP and of the experts
    BF const *wn[4];                // norm weights for ``o``, ``y1``, ``y2``; scale of the router's input
    float const* per;               // [128] scale of every expert's output
    int* tid;                       // [rows][8] experts, best first
    float* weight;                  // [rows][8]
    u8* use;                        // see ``ExpertArgs``
    float root;                     // 1 / sqrt(2816) in BF16
    int stride;                     // of ``use``
};
struct Picks {
    BF wn[4][6 * 64];               // the norm weights for the block's channels
    float part[2][8][32];           // sums of squares over the channels of block q, per row: of ``o``, of the residual rows
    float sum[8][GEXPERTS][4];      // the products of block q for the four rows this block finishes
    float logit[4][GEXPERTS];
    int key[4][GEXPERTS];           // the same as integers of the same order
    int pick[4][TOP];
    u32 use[GEXPERTS];
};
struct GemmaRoute {
    static constexpr int ROWS = 32, KQ = 8, ST = 6, X = 2 * 8192, O = X + ROWS * 128, STAGE = O + ROWS * 128;      // K in 44 steps of 64: 6 for blocks 0-3, 5 for the others
    static constexpr int PICKS = ST * STAGE, BAR = PICKS + int(sizeof(Picks)), BYTES = BAR + 5 * 8;                     // full, rows, got[3]
    static_assert(BYTES <= SMEM_MAX && sizeof(Picks) % 16 == 0);
};
G5D uint4 scale8(uint4 x, float f) {
    return make_uint4(pack2(lo(x.x) * f, hi(x.x) * f), pack2(lo(x.y) * f, hi(x.y) * f), pack2(lo(x.z) * f, hi(x.z) * f), pack2(lo(x.w) * f, hi(x.w) * f));
}
G5D uint4 times8(uint4 x, uint4 y) {
    return make_uint4(pack2(lo(x.x) * lo(y.x), hi(x.x) * hi(y.x)), pack2(lo(x.y) * lo(y.y), hi(x.y) * hi(y.y)),
                      pack2(lo(x.z) * lo(y.z), hi(x.z) * hi(y.z)), pack2(lo(x.w) * lo(y.w), hi(x.w) * hi(y.w)));
}
G5D float gemma_norm(float sum) { return rsqrt(sum / float(GH) + 1e-6f); }
G5D uint4 norm8_once(uint4 x, uint4 w, float f) {                                  // vLLM's norm: one rounding
    auto n = [f](u32 x, u32 w) { return pack2(lo(x) * f * lo(w), hi(x) * f * hi(w)); };
    return make_uint4(n(x.x, w.x), n(x.y, w.y), n(x.z, w.z), n(x.w, w.w));
}

__global__ void __launch_bounds__(256, 1) gemma_route_kernel(const __grid_constant__ GemmaRouteArgs a) {
    using G = GemmaRoute;
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + G::BAR), *there = full + 1, *got = full + 2;
    Picks& m = *reinterpret_cast<Picks*>(buf + G::PICKS);
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5, q = blockIdx.x, row0 = blockIdx.y * G::ROWS;
    const int n = 5 + (q < 4), from = 5 * q + min(q, 4);                           // the block's steps of K
    if (t == 0) {
        mbar_init(full, 1); mbar_init(there, 1);
#pragma unroll 1
        for (int i = 0; i < 3; ++i) { mbar_init(got + i, 1); mbar_expect(got + i, (G::KQ - 1) * int(i < 2 ? sizeof(m.part[0][0]) : sizeof(m.sum[0]))); }
        init_fence();
        mbar_expect(full, n * 2 * 8192);
#pragma unroll 1
        for (int s = 0; s < 2 * n; ++s) tma2(&a.w, buf + (s >> 1) * G::STAGE + (s & 1) * 8192, full, (from + (s >> 1)) * 64, (s & 1) * 64);
    }
    if (t < GEXPERTS) m.use[t] = 0;
    __syncthreads();
    cluster_sync();
    in_order();
    if (t == 0) {
        mbar_expect(there, n * (2 * G::ROWS * 128 + 4 * 128));
#pragma unroll 1
        for (int s = 0; s < 2 * n; ++s) tma2(s & 1 ? &a.os : &a.xs, buf + (s >> 1) * G::STAGE + (s & 1 ? G::O : G::X), there, (from + (s >> 1)) * 64, row0);
#pragma unroll 1
        for (int k = 0; k < 4; ++k) bulk(m.wn[k], a.wn[k] + from * 64, n * 128, there);
    }
    mbar_wait(there, 0);
    // What all threads have written at ``src`` (+ ``step`` for every further block) goes to ``dst`` in the other blocks.
    auto exchange = [&](void* dst, void const* src, int step, int bytes, u64* mb) {
        proxy_fence();
        __syncthreads();
        if (t == 0)
#pragma unroll 1
            for (int d = 1; d < G::KQ; ++d) { const int to = (q + d) & (G::KQ - 1); send(dst, to, static_cast<char const*>(src) + to * step, bytes, mb); }
    };
    float scaled;
    {                                                                              // eight threads per row, 8 channels at a time
        const int r = t >> 3, c = t & 7;
        auto rows = [&](int s, int at) -> uint4& { return *reinterpret_cast<uint4*>(buf + s * G::STAGE + at + r * 128 + ((c ^ (r & 7)) << 4)); };
        auto wn = [&](int k, int s) { return reinterpret_cast<uint4 const*>(m.wn[k])[s * 8 + c]; };
        // rsqrt(mean + eps) over all channels of the row: every block sends its part to all blocks
        auto factor = [&](float x, int which) {
            x = shfl_sum<3>(x);
            if (c == 0) m.part[which][q][r] = x;
            exchange(m.part[which][q], m.part[which][q], 0, sizeof(m.part[0][0]), got + which);
            mbar_wait(got + which, 0);
            x = 0.f;
#pragma unroll 1
            for (int b = 0; b < G::KQ; ++b) x += m.part[which][b][r];
            return gemma_norm(x);
        };
        float f = 0.f, g = 0.f;
#pragma unroll 1
        for (int s = 0; s < n; ++s) f += sq8(rows(s, G::O));
        f = factor(f, 0);
#pragma unroll 1
        for (int s = 0; s < n; ++s) {
            const uint4 x = add_rows(norm8_once(rows(s, G::O), wn(0, s), f), rows(s, G::X));
            rows(s, G::O) = x;                                                     // the residual rows take the place of the attention output,
            g += sq8(x);
        }
        g = factor(g, 1);
#pragma unroll 1
        for (int s = 0; s < n; ++s) rows(s, G::X) = times8(scale8(scale8(rows(s, G::O), g), a.root), wn(3, s));                // and the router's input theirs
        proxy_fence();
        scaled = g;
    }
    __syncthreads();
    mbar_wait(full, 0);
    float (*mine)[GEXPERTS][4] = reinterpret_cast<float (*)[GEXPERTS][4]>(buf);    // the block's products for the rows of every block, in place of the first weights
    static_assert(sizeof(m.sum) <= G::X);
    {                                                                              // a warpgroup multiplies 64 experts with the 32 rows
        const int wg = t >> 7, w = wp & 3, t0 = lane & 3, t1 = lane >> 2;
        float A[16];                                                               // register v0 + 2 v1 + 4 v2: expert t1 + 8 v1 + 16 w, row v0 + 2 t0 + 8 v2
        pin(A);
#pragma unroll 1
        for (int s = 0; s < n; ++s) {
            const u32 b = sp(buf) + s * G::STAGE;
            wg_fence();
#pragma unroll
            for (int c = 0; c < 4; ++c) mma_ss<32>(desc(b + wg * 8192) + 2 * c, desc(b + G::X) + 2 * c, A, s | c);
            wg_commit();
        }
        wg_wait<0>();
        pin(A);
        __syncthreads();                                                           // both warpgroups are done with the weights
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const int e = 64 * wg + 16 * w + 8 * ((i >> 1) & 1) + t1, r = 8 * (i >> 2) + 2 * t0;
            *reinterpret_cast<float2*>(&mine[r >> 2][e][r & 3]) = make_float2(A[i], A[i + 1]);
        }
    }
    exchange(m.sum[q], mine[0], sizeof(m.sum[0]), sizeof(m.sum[0]), got + 2);
    {                                                                              // the results of the first part, while the products travel
        const int r = t >> 3, c = t & 7;
#pragma unroll 1
        for (int s = 0; s < n; ++s) {
            const uint4 x = *reinterpret_cast<uint4 const*>(buf + s * G::STAGE + G::O + r * 128 + ((c ^ (r & 7)) << 4));
            const i64 at = i64(row0 + r) * GH + (from + s) * 64 + 8 * c;
            *reinterpret_cast<uint4*>(a.x + at) = x;
            *reinterpret_cast<uint4*>(a.y1 + at) = norm8_once(x, reinterpret_cast<uint4 const*>(m.wn[1])[s * 8 + c], scaled);
            *reinterpret_cast<uint4*>(a.y2 + at) = norm8_once(x, reinterpret_cast<uint4 const*>(m.wn[2])[s * 8 + c], scaled);
        }
    }
    mbar_wait(got + 2, 0);
    cluster_arrive();
#pragma unroll 1
    for (int i = t; i < 4 * GEXPERTS; i += 256) {                                  // block q finishes rows 4 q ... 4 q + 3
        float x = 0.f;
#pragma unroll
        for (int b = 0; b < G::KQ; ++b) x += (b == q ? mine[q] : m.sum[b])[i >> 2][i & 3];
        m.logit[i & 3][i >> 2] = x;
        const int z = __float_as_int(x + 0.f);                                     // (one zero only)
        m.key[i & 3][i >> 2] = z ^ (z >> 31 & 0x7fffffff);
    }
    __syncthreads();
    // The best eight: how many experts are better? First by the logit alone. Equal logits lead to the same place, and one of the experts then finds another one
    // in its place (also in the eighth, behind which no place is left empty). Then again, the lower expert first.
#pragma unroll 1
    for (int again = 0; again < 2; ++again) {
        const int r = wp >> 1, e = 2 * (t & 63);
        const int2 z = *reinterpret_cast<int2 const*>(&m.key[r][e]);
        int n0 = 0, n1 = 0;
        if (!again) {
#pragma unroll 4
            for (int d = 0; d < GEXPERTS; d += 4) {
                const int4 y = *reinterpret_cast<int4 const*>(&m.key[r][d]);
                n0 += (y.x > z.x) + (y.y > z.x) + (y.z > z.x) + (y.w > z.x);
                n1 += (y.x > z.y) + (y.y > z.y) + (y.z > z.y) + (y.w > z.y);
            }
        } else {
#pragma unroll 1
            for (int d = 0; d < GEXPERTS; ++d) {
                const int y = m.key[r][d];
                n0 += y > z.x || (y == z.x && d < e);
                n1 += y > z.y || (y == z.y && d <= e);
            }
        }
        if (n0 < TOP) m.pick[r][n0] = e;
        if (n1 < TOP) m.pick[r][n1] = e + 1;
        __syncthreads();
        if (!__syncthreads_or((n0 < TOP && m.pick[r][n0] != e) || (n1 < TOP && m.pick[r][n1] != e + 1))) break;
    }
    const int row = row0 + 4 * q;
    if (t < 4 * TOP) {                                                             // softmax over the eight, times the experts' scales
        const int r = t >> 3, k = t & 7, e = m.pick[r][k];
        const float s = ex2((m.logit[r][e] - m.logit[r][m.pick[r][0]]) * LOG2E), all = shfl_sum<3>(s);
        a.tid[(row + r) * TOP + k] = e;
        a.weight[(row + r) * TOP + k] = s * rcp(all > 0.f ? all : 1.f) * a.per[e];
        atomicOr(&m.use[e], 1u << r);
    }
    __syncthreads();
    if (t < GEXPERTS) a.use[t * a.stride + (row >> 2)] = u8(m.use[t]);
    cluster_wait();                                                                // by now every block has what this one sent
}

// ------------------------------------------------------------------------------------------------ experts
G5D float gelu_tanh(float x) {                                                     // x (1 + tanh y) / 2 = x / (1 + exp(-2 y))
    const float y = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
    return x * rcp(1.f + ex2(-2.f * LOG2E * y));
}
struct Gemma {
    static constexpr int H = GH, EXPERTS = GEXPERTS, FFN = 704, WIDE = 2112, SCRATCH = 56 * H, AREA = 2 * 4 * 8 + 4 * 8;
    static constexpr bool AHEAD = true;                                            // the dense MLP's weights are loaded before the router is done
    static G5D u32 act(u32 g, u32 u) { return pack2(gelu_tanh(lo(g)) * lo(u), gelu_tanh(hi(g)) * hi(u)); }
    static G5D bool choose(ExpertArgs const&, char*, int) { return true; }         // ``gemma_route_kernel`` has done it
    // x = scalar (x + norm(norm(dense MLP) + norm(experts))), and x normalized for the next layer; 128 threads per row, two rows per block.
    // Shared memory: the norm weights, then for both rows the residual row, the nine outputs, and values in FP32.
    template <class F> static G5D void finish(ExpertArgs const& a, char* buf, float* area, int t, F const& all_done) {
        constexpr int UNITS = H / 8, ROW = 2 * H, ROWS_AT = 4 * ROW, PER = (1 + 9 + 2) * ROW;
        static_assert(ROWS_AT + 2 * PER <= SCRATCH);
        const int lane = t & 31, p = t & 127, half = t >> 7, r = 2 * blockIdx.x + half;
        const bool some = r < a.m;                                                 // (an even number of rows: both halves or none)
        char* mine = buf + ROWS_AT + half * PER;
        u64* there = reinterpret_cast<u64*>(area + 16);                            // of the residual rows and the weights; of the outputs
        if (p == 0) { mbar_init(there + half, 1); mbar_init(there + 2 + half, 1); }
        __syncthreads();
        if (p == 0 && some) {                                                      // what does not depend on the experts, before the wait
            mbar_expect(there + half, half ? ROW : 5 * ROW);
            bulk(mine, a.x + i64(r) * H, ROW, there + half);
#pragma unroll 1
            for (int k = half * 4; k < 4; ++k) bulk(buf + k * ROW, a.wn[k], ROW, there + half);
        }
        all_done();
        if (!some) return;
        if (p == 0) {
            proxy_fence_all();
            mbar_expect(there + 2 + half, 9 * ROW);
            bulk(mine + ROW, a.out + i64(r) * 9 * H, 9 * ROW, there + 2 + half);
        }
        mbar_wait(there, 0);
        mbar_wait(there + half, 0);
        mbar_wait(there + 2 + half, 0);
        uint4 const *z = reinterpret_cast<uint4 const*>(mine), *out = z + UNITS, *w = reinterpret_cast<uint4 const*>(buf);
        float4* e = reinterpret_cast<float4*>(mine + 10 * ROW);                    // 8 channels: two float4
        auto get = [&](int c, float (&y)[8]) { const float4 u = e[2 * c], v = e[2 * c + 1]; y[0] = u.x; y[1] = u.y; y[2] = u.z; y[3] = u.w; y[4] = v.x; y[5] = v.y; y[6] = v.z; y[7] = v.w; };
        auto put = [&](int c, float const (&y)[8]) { e[2 * c] = make_float4(y[0], y[1], y[2], y[3]); e[2 * c + 1] = make_float4(y[4], y[5], y[6], y[7]); };
        // rsqrt(mean + eps) of two sums of squares over the row
        auto factors = [&](float x, float y) {
            float2* part = reinterpret_cast<float2*>(area) + half * 4;
            x = shfl_sum<5>(x); y = shfl_sum<5>(y);
            if (lane == 0) part[p >> 5] = make_float2(x, y);
            bar(1 + half, 128);
            x = y = 0.f;
#pragma unroll 1
            for (int i = 0; i < 4; ++i) { x += part[i].x; y += part[i].y; }
            bar(1 + half, 128);
            return make_float2(gemma_norm(x), gemma_norm(y));
        };
        float x = 0.f, y = 0.f;
        float2 f;
#pragma unroll 1
        for (int c = p; c < UNITS; c += 128) {                                     // the sum of the experts
            float s[8] = {}, v[8];
#pragma unroll 1
            for (int k = 0; k <= TOP; ++k) {
                wide(out[k * UNITS + c], v);
                if (k == TOP) break;
#pragma unroll
                for (int i = 0; i < 8; ++i) s[i] += v[i];
            }
            put(c, s);
#pragma unroll
            for (int i = 0; i < 8; ++i) { x += v[i] * v[i]; y += s[i] * s[i]; }
        }
        f = factors(x, y);
        x = 0.f;
#pragma unroll 1
        for (int c = p; c < UNITS; c += 128) {                                     // norm(dense MLP) + norm(experts)
            float s[8], v[8], w0[8], w1[8];
            get(c, s); wide(out[TOP * UNITS + c], v); wide(w[c], w0); wide(w[UNITS + c], w1);
#pragma unroll
            for (int i = 0; i < 8; ++i) { s[i] = v[i] * f.x * w0[i] + s[i] * f.y * w1[i]; x += s[i] * s[i]; }
            put(c, s);
        }
        f = factors(x, 0.f);
        x = 0.f;
#pragma unroll 1
        for (int c = p; c < UNITS; c += 128) {
            float s[8], v[8], w2[8];
            get(c, s); wide(z[c], v); wide(w[2 * UNITS + c], w2);
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] = (s[i] * f.x * w2[i] + v[i]) * a.scalar;
            const uint4 n = make_uint4(pack2(s[0], s[1]), pack2(s[2], s[3]), pack2(s[4], s[5]), pack2(s[6], s[7]));
            x += sq8(n);
            *reinterpret_cast<uint4*>(e + 2 * c) = n;
            *reinterpret_cast<uint4*>(a.x + i64(r) * H + 8 * c) = n;
        }
        f = factors(x, 0.f);
#pragma unroll 1
        for (int c = p; c < UNITS; c += 128) *reinterpret_cast<uint4*>(a.h + i64(r) * H + 8 * c) = norm8_once(*reinterpret_cast<uint4 const*>(e + 2 * c), w[3 * UNITS + c], f.x);
        bar(1 + half, 128);
    }
};

// Queries, keys and values behind their product: RMS norm per head (values without weights), rotary embedding of dimensions i and i + D / 2, and
// K and V into vLLM's paged cache. All in FP32 with one rounding at the end. A warp takes eight rows of a head.
struct GemmaHeadsArgs {
    BF const *x, *wq, *wk, *cs;     // [rows][(16 + 2 nkv) D]; norm weights [D]; [position][cos: D / 2 | sin: D / 2]
    i64 const *pos, *slot;          // [rows] positions; places in the cache (negative: none)
    BF *q, *cache;                  // [rows][16][D]; [slot][nkv][K: D | V: D]
    i64 slots;
    int rows, nkv, most;            // ``most``: positions in ``cs``
};
template <int D> __global__ void __launch_bounds__(256, 1) gemma_heads_kernel(const __grid_constant__ GemmaHeadsArgs a) {
    constexpr int NH = 16, ROWS = 8, N = D / 256;                                  // a lane has channels c ... c + 7, and with D = 512 their partners, too
    const int lane = threadIdx.x & 31, task = blockIdx.x * 8 + (threadIdx.x >> 5), h = task / (a.rows / ROWS), r = task % (a.rows / ROWS) * ROWS;
    if (h >= NH + 2 * a.nkv) return;
    const int kind = h < NH ? 0 : h < NH + a.nkv ? 1 : 2, kv = (h - NH) % a.nkv, c = 8 * lane, other = c ^ (D / 2), pair = 8 * (lane & (D / 16 - 1));
    const bool upper = c >= D / 2;
    auto get = [](BF const* p) { return *reinterpret_cast<uint4 const*>(p); };
    i64 pos[ROWS], slot[ROWS];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) { pos[i] = a.pos[r + i]; slot[i] = kind ? a.slot[r + i] : 0; }
    BF const* weight = kind ? a.wk : a.wq;
    float w[8], u[8];                                                              // weights of the lane's channels and of their partners
    wide(get(weight + c), w); wide(get(weight + other), u);
    uint4 co[ROWS], si[ROWS], x[ROWS][N];
    if (kind < 2)
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            BF const* p = a.cs + max(i64(0), min(pos[i], i64(a.most - 1))) * D + pair;
            co[i] = get(p); si[i] = get(p + D / 2);
        }
    in_order();
#pragma unroll
    for (int i = 0; i < ROWS; ++i)
#pragma unroll
        for (int j = 0; j < N; ++j) x[i][j] = get(a.x + (i64(r + i) * (NH + 2 * a.nkv) + h) * D + c + j * D / 2);
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const float f = rsqrt(shfl_sum<5>(sq8(x[i][0]) + (N == 2 ? sq8(x[i][N - 1]) : 0.f)) / float(D) + 1e-6f);
        float y[8], z[8];                                                          // the lane's channels, their partners
        wide(x[i][0], y);
        if (N == 2) wide(x[i][N - 1], z);
        else wide(make_uint4(shx(x[i][0].x, 16), shx(x[i][0].y, 16), shx(x[i][0].z, 16), shx(x[i][0].w, 16)), z);
        if (kind < 2) {
            float e[8], g[8];
            wide(co[i], e); wide(si[i], g);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float m = y[j] * w[j], o = z[j] * u[j];
                y[j] = (upper ? m * e[j] + o * g[j] : m * e[j] - o * g[j]) * f;
                z[j] = (o * e[j] + m * g[j]) * f;                                  // (D = 512 only: the partners are the upper half)
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { y[j] *= f; z[j] *= f; }
        }
        BF* to = kind == 0 ? a.q + (i64(r + i) * NH + h) * D + c : a.cache + (slot[i] * a.nkv + kv) * 2 * D + (kind - 1) * D + c;
        if (kind && u64(slot[i]) >= u64(a.slots)) continue;
        *reinterpret_cast<uint4*>(to) = make_uint4(pack2(y[0], y[1]), pack2(y[2], y[3]), pack2(y[4], y[5]), pack2(y[6], y[7]));
        if (N == 2) *reinterpret_cast<uint4*>(to + D / 2) = make_uint4(pack2(z[0], z[1]), pack2(z[2], z[3]), pack2(z[4], z[5]), pack2(z[6], z[7]));
    }
}
}  // namespace g5

using namespace g5;
// See ``GemmaHeadsArgs``. ``x``: output of the q/k/v product, ``width``: of a head (256 or 512), ``slots``: tokens that the cache can hold.
extern "C" int g5_dg_heads(void const* x, void const* wq, void const* wk, void const* cs, int most, void const* pos, void const* slot, void* q, void* cache,
                           i64 slots, int rows, int nkv, int width, void* stream) {
    if (rows < 8 || rows % 8 || nkv < 1) return -1;
    const GemmaHeadsArgs a{static_cast<BF const*>(x), static_cast<BF const*>(wq), static_cast<BF const*>(wk), static_cast<BF const*>(cs), static_cast<i64 const*>(pos),
                           static_cast<i64 const*>(slot), static_cast<BF*>(q), static_cast<BF*>(cache), slots, rows, nkv, most};
    const dim3 grid((rows / 8 * (16 + 2 * nkv) + 7) / 8);
    auto s = static_cast<cudaStream_t>(stream);
    return width == 256 ? launch(gemma_heads_kernel<256>, grid, 256, 0, s, a) : width == 512 ? launch(gemma_heads_kernel<512>, grid, 256, 0, s, a) : -1;
}
// ``o``: attention output, ``x``: residual rows (in place), ``y1``, ``y2``: normalized inputs of the dense MLP and of the experts (out), ``n0``: norm
// weights for ``o``, ``n1``, ``n2``: for ``y1``, ``y2``, ``scale``: of the router's input, ``per``: [128] FP32. ``tid``, ``weight`` [rows][8] and ``use``
// [128][16 (rows / 32 + 1) / 2] are for the launch below. ``rows``: a multiple of 32, at most 256.
extern "C" int g5_dg_route(void const* o, void* x, void* y1, void* y2, void const* n0, void const* n1, void const* n2, void const* scale, void const* gate,
                           void const* per, void* tid, void* weight, void* use, float root, int rows, void* stream) {
    if (rows < 32 || rows > 256 || rows % 32) return -1;
    GemmaRouteArgs a{};
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    if (map2d(&a.w, gate, T, 2, GH, GEXPERTS, GH, 64) || map2d(&a.os, o, T, 2, GH, rows, GH, 32) || map2d(&a.xs, x, T, 2, GH, rows, GH, 32)) return -2;
    a.x = static_cast<BF*>(x); a.y1 = static_cast<BF*>(y1); a.y2 = static_cast<BF*>(y2);
    a.wn[0] = static_cast<BF const*>(n0); a.wn[1] = static_cast<BF const*>(n1); a.wn[2] = static_cast<BF const*>(n2); a.wn[3] = static_cast<BF const*>(scale);
    a.per = static_cast<float const*>(per); a.tid = static_cast<int*>(tid); a.weight = static_cast<float*>(weight); a.use = static_cast<u8*>(use);
    a.root = root; a.stride = 16 * ((rows / 32 + 1) / 2);
    return launch_in(Place{GemmaRoute::KQ, true}, gemma_route_kernel, dim3(GemmaRoute::KQ, rows / 32), 256, GemmaRoute::BYTES, static_cast<cudaStream_t>(stream), a);
}
// ``x`` = scalar (x + norm(norm(dense MLP(y1)) + norm(experts(y2)))), ``h`` = the next layer's normalized rows. ``wn1``, ``wn2``, ``wn3``, ``wn4``: norm weights of the
// two outputs, of their sum, of the next layer. ``up`` [128][1408][2816], ``down`` [128][2816][704], ``wup`` [4224][2816], ``wdown`` [2816][2112]. ``act``: room
// for ``max_items`` x ``cap`` rows of 704, ``wact`` [rows][2112], ``out`` [rows][9][2816]. ``state`` [5] and ``done`` [max_items] are 0 at first.
extern "C" int g5_dg_experts(void const* y1, void const* y2, void* x, void* h, void const* up, void const* down, void const* wup, void const* wdown,
                             void const* wn1, void const* wn2, void const* wn3, void const* wn4, float scalar, void const* use, void* state, void* done, void* act,
                             void* wact, void* out, void const* tid, void const* weight, int rows, int cap, int max_items, int blocks, void* stream) {
    if (blocks > sm_count()) return -3;
    if (rows < 32 || rows > 2 * blocks || rows > 256 || rows % 32 || max_items < GEXPERTS + 9 * rows / cap) return -1;
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    ExpertArgs a{};
    if (weight_maps<Gemma>(a, up, down, wup, wdown) || map2d(&a.row, y2, T, 2, GH, rows, GH, 1) || map2d(&a.rows, y2, T, 2, GH, rows, GH, 32) ||
        map2d(&a.wrows, y1, T, 2, GH, rows, GH, 32) || map2d(&a.acts, act, T, 2, Gemma::FFN, i64(max_items) * cap, Gemma::FFN, 32) ||
        map2d(&a.wacts, wact, T, 2, Gemma::WIDE, rows, Gemma::WIDE, 32))
        return -2;
    a.use = static_cast<u8*>(const_cast<void*>(use)); a.state = static_cast<int*>(state); a.done = static_cast<int*>(done);
    a.act = static_cast<BF*>(act); a.wact = static_cast<BF*>(wact); a.out = static_cast<BF*>(out);
    a.tid = static_cast<int*>(const_cast<void*>(tid)); a.weight = static_cast<float*>(const_cast<void*>(weight));
    a.x = static_cast<BF*>(x); a.h = static_cast<BF*>(h); a.m = rows; a.scalar = scalar;
    a.wn[0] = static_cast<BF const*>(wn1); a.wn[1] = static_cast<BF const*>(wn2); a.wn[2] = static_cast<BF const*>(wn3); a.wn[3] = static_cast<BF const*>(wn4);
    auto fire = [&](auto g) {
        using G = decltype(g);
        return launch(expert_kernel<G>, dim3(blocks), 256, G::BYTES, static_cast<cudaStream_t>(stream), a);
    };
    return cap == 64 ? fire(Ring<Gemma, 2, 8>{}) : -1;
}
