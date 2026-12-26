// SPDX-License-Identifier: Apache-2.0
// Mixture-of-experts layer of LLaDA2.2-mini for decode steps (32-token row blocks, 256 experts, width 2048 -> 512 -> 2048).
//
// A row block may use at most 48 experts and a token uses eight of them, so few tokens share an expert and almost all of the
// time goes into reading expert weights (6.3 MB each) from HBM. No weight can be read before the experts are known, so the way
// from the rows to the list of experts has to be short: it needs three exchanges between blocks and no single block does much.
// Two launches per layer:
//   route    RMS norm of the residual rows and their router scores (the FP32 router weights are split exactly into three BF16
//            terms, so WGMMA can be used). The eight blocks of a cluster multiply different parts of K and send the sums
//            straight to each other's shared memory.
//   experts  all blocks together find the 48 experts of every row block and the best eight per token with their weights (four
//            rows per block), and each block lists the active experts with their rows. Then the experts (``experts.cuh``), and the sum
//            over each token's experts, the shared expert, the residual, and the RMS norm for the next sublayer.
#include "experts.cuh"

namespace g5 {
constexpr int EXPERTS = 256, ALLOWED = 48, MH = 2048;
constexpr int GROUPS = MH / 64;                                                    // sums of squares per row

// ------------------------------------------------------------------------------------------------ router
struct RouteArgs {
    CUtensorMap w;                  // [3][256][2048] BF16 terms of the router weights
    BF const *x, *wn;               // residual rows [rows][2048], norm weights
    float const *sq, *bias;         // sums of squares of 64 channels of ``x`` [rows][32]; [256]
    BF* h;                          // normalized rows [rows][2048]
    float *score, *best;            // [rows][256] sigmoid of the router's logits; [rows / 4][256] largest score + bias of ``share_of`` rows
    int rows;
    bool once;                      // no weights are needed twice
};
constexpr int rows_of(int nb) { return nb == 1 ? 32 : nb <= 8 ? 64 : 128; }       // rows of a router block in a pass of ``nb`` row blocks
constexpr int share_of(int nb) { return rows_of(nb) / 8; }                         // rows it finishes; entry r / 4 of ``best`` is for rows r, r + 1 ...
template <int RW_> struct Route {                                                  // a block multiplies RW rows, 64 experts and 256 channels of K
    static constexpr int RW = RW_, KQ = 8, ST = 4, SHARE = RW / KQ, STAGE = 3 * 8192 + RW * 128;
    static constexpr int SUMS = ST * STAGE, BAR = SUMS + 2 * KQ * 64 * SHARE * 4, BYTES = BAR + (ST + 1) * 8;
    static_assert(BYTES <= SMEM_MAX);
};
template <class G> __global__ void __launch_bounds__(256, 1) route_kernel(const __grid_constant__ RouteArgs a) {
    constexpr int RW = G::RW, KQ = G::KQ, ST = G::ST, SHARE = G::SHARE, N = RW / 8;
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + G::BAR), *got = full + ST;
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5, q = blockIdx.x, tile = blockIdx.y, row0 = blockIdx.z * RW;
    if (t == 0) {                                                                  // the four K slices fit: no ring needed
        for (int s = 0; s < ST; ++s) mbar_init(full + s, 1);
        mbar_init(got, 8 * KQ);                                                    // every warp of the cluster
        init_fence();
        for (int s = 0; s < ST; ++s) {
            mbar_expect(full + s, 3 * 8192);
#pragma unroll
            for (int i = 0; i < 3; ++i) tma3(&a.w, buf + s * G::STAGE + i * 8192, full + s, (q * ST + s) * 64, tile * 64, i, a.once);
        }
    }
    __syncthreads();
    cluster_sync();
    in_order();
    {                                                                              // norm: a warp takes every eighth row
        uint4 v[N];
        float s[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int r = row0 + 8 * j + wp;
            const bool in = r < a.rows;
            v[j] = in ? *reinterpret_cast<uint4 const*>(a.x + i64(r) * MH + q * 256 + 8 * lane) : make_uint4(0, 0, 0, 0);
            s[j] = in ? a.sq[i64(r) * GROUPS + lane] : 0.f;
        }
        const uint4 w = reinterpret_cast<uint4 const*>(a.wn + q * 256)[lane];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int r = 8 * j + wp;
            const uint4 y = norm8(v[j], w, rsqrtf(shfl_sum<5>(s[j]) / float(MH) + 1e-6f));
            *reinterpret_cast<uint4*>(buf + (lane >> 3) * G::STAGE + 3 * 8192 + r * 128 + (((lane & 7) ^ (r & 7)) << 4)) = y;
            if (tile == 0 && row0 + r < a.rows) *reinterpret_cast<uint4*>(a.h + i64(row0 + r) * MH + q * 256 + 8 * lane) = y;
        }
        proxy_fence();
    }
    __syncthreads();
    auto sum = [&](int from, int e, int r) { return reinterpret_cast<float*>(buf + G::SUMS) + (from * 64 + e) * SHARE + r; };
    {                                                                              // each warpgroup multiplies two of the slices
        const int wg = t >> 7, w = wp & 3, t0 = lane & 3, t1 = lane >> 2;
        float A[RW / 2];                                                           // register v0 + 2 v1 + 4 v2: expert t1 + 8 v1 + 16 w, row v0 + 2 t0 + 8 v2
        pin(A);
#pragma unroll
        for (int i = 0; i < ST / 2; ++i) {
            const int s = wg * (ST / 2) + i;
            mbar_wait(full + s, 0);
            const u32 b = sp(buf) + s * G::STAGE;
            wg_fence();
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int j = 2; j >= 0; --j)                                       // the smallest term first
                    mma_ss<RW>(desc(b + j * 8192) + 2 * c, desc(b + 3 * 8192) + 2 * c, A, i || c || j != 2);
            wg_commit();
        }
        wg_wait<0>();
        pin(A);
#pragma unroll
        for (int i = 0; i < RW / 2; i += 2) {
            const int e = 16 * w + 8 * ((i >> 1) & 1) + t1, r = 8 * (i >> 2) + 2 * t0;
            store_at(sum(2 * q + wg, e, r % SHARE), r / SHARE, make_float2(A[i], A[i + 1]));
        }
        __syncwarp();
        if (lane == 0)
#pragma unroll
            for (int to = 0; to < KQ; ++to) mbar_sent(got, to);
    }
    mbar_received(got, 0);
#pragma unroll
    for (int i = t; i < 64 * SHARE; i += 256) {                                    // block q finishes rows [q SHARE, (q + 1) SHARE)
        const int e = i / SHARE, r = row0 + q * SHARE + i % SHARE;
        float x = 0.f;
#pragma unroll
        for (int from = 0; from < 2 * KQ; ++from) x += *sum(from, e, i % SHARE);
        const float s = 1.f / (1.f + expf(-x)), top = shfl_max<(SHARE == 4 ? 2 : SHARE == 8 ? 3 : 4)>(s + a.bias[tile * 64 + e]);
        if (r >= a.rows) continue;
        a.score[i64(r) * EXPERTS + tile * 64 + e] = s;
        if (i % SHARE == 0) a.best[i64(r >> 2) * EXPERTS + tile * 64 + e] = top;
    }
}

// ------------------------------------------------------------------------------------------------ experts
struct Decision {
    float score[4][EXPERTS], sum[4][EXPERTS], cand[4][ALLOWED];                    // sigmoid; with the bias; that of the allowed experts
    int sorted[8][32], allowed[ALLOWED], pick[4][TOP];
    u32 use[EXPERTS], word[8];
};
// Experts and weights of rows 4 x ... 4 x + 3 (all 256 threads). ``publish``: the block's own share; otherwise its instructions only stay in
// the cache for a pass in which they matter.
G5D void decide(ExpertArgs const& a, Decision& m, int x, int stride, bool publish, int t) {
    const int lane = t & 31, wp = t >> 5;
    m.use[t] = 0;
    float top = -INFINITY;
    {
        const int r = t >> 6, e = 4 * (t & 63), n = 32 / a.share;
        float b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = j < n ? a.best[i64((x & ~7) + j * (a.share >> 2)) * EXPERTS + t] : -INFINITY;
        const float4 s = *reinterpret_cast<float4 const*>(a.score + i64(4 * x + r) * EXPERTS + e), c = *reinterpret_cast<float4 const*>(a.bias + e);
#pragma unroll
        for (int j = 0; j < 8; ++j) top = fmaxf(top, b[j]);
        *reinterpret_cast<float4*>(&m.score[r][e]) = s;
        *reinterpret_cast<float4*>(&m.sum[r][e]) = make_float4(s.x + c.x, s.y + c.y, s.z + c.z, s.w + c.w);
    }
    // The 48 best experts of the row block, ties to the lower expert: rank inside the warp, then in the sorted lists of the others
    int key = __float_as_int(top + 0.f), rank = 0;
    key ^= (key >> 31) & 0x7fffffff;                                               // integers in the order of the floats
#pragma unroll 4
    for (int d = 0; d < 32; ++d) {
        const int o = (lane + d) & 31, y = __shfl_sync(0xffffffff, key, o);
        rank += y > key || (y == key && o < lane);
    }
    m.sorted[wp][rank] = key;
    __syncthreads();
    int n[7] = {};
    auto more = [&](int d, int i) { const int w = (wp + 1 + d) & 7; return m.sorted[w][i] > key - (w < wp); };
#pragma unroll 1
    for (int step = 16; step; step >>= 1)
#pragma unroll
        for (int d = 0; d < 7; ++d) n[d] += more(d, n[d] + step - 1) ? step : 0;
#pragma unroll
    for (int d = 0; d < 7; ++d) rank += n[d] + more(d, n[d]);
    const bool in = rank < ALLOWED;
    const u32 bits = __ballot_sync(0xffffffff, in);
    if (lane == 0) m.word[wp] = bits;
    __syncthreads();
    int at = __popc(bits & ((1u << lane) - 1));
#pragma unroll
    for (int w = 0; w < 7; ++w) at += w < wp ? __popc(m.word[w]) : 0;
    if (in) {                                                                      // in ascending order
        m.allowed[at] = t;
#pragma unroll
        for (int r = 0; r < 4; ++r) m.cand[r][at] = m.sum[r][t];
    }
    __syncthreads();
    {                                                                              // the best eight of each row: two warps count the better ones
        const int r = wp >> 1, i = (wp & 1) * 32 + lane;
        if (i < ALLOWED) {
            const float v = m.cand[r][i];
            int better = 0;
#pragma unroll 8
            for (int j = 0; j < ALLOWED; ++j) {
                const float y = m.cand[r][j];
                better += y > v || (y == v && j < i);
            }
            if (better < TOP) m.pick[r][better] = m.allowed[i];
        }
    }
    __syncthreads();
    if (t < 4 * TOP) {
        const int r = t >> 3, k = t & 7;
        if (a.fixed) m.pick[r][k] = a.fixed[(4 * x + r) * TOP + k];
        __syncwarp();
        const int e = m.pick[r][k];
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < TOP; ++j) s += m.score[r][m.pick[r][j]];
        if (publish) {
            a.tid[(4 * x + r) * TOP + k] = e;
            a.weight[(4 * x + r) * TOP + k] = m.score[r][e] / (s + 1e-20f) * 2.5f;
        }
        atomicOr(&m.use[e], 1u << r);
    }
    __syncthreads();
    if (publish) a.use[t * stride + x] = u8(m.use[t]);
}
struct Llada {
    static constexpr int H = MH, EXPERTS = g5::EXPERTS, FFN = 512, WIDE = 512, SCRATCH = sizeof(Decision), AREA = 32;
    static constexpr bool AHEAD = false;                                           // ``choose`` needs the shared memory
    static G5D u32 act(u32 g, u32 u) { return swiglu(g, u); }
    static G5D bool choose(ExpertArgs const& a, char* buf, int t) {
        Decision& m = *reinterpret_cast<Decision*>(buf);
        const int me = blockIdx.x, grid = gridDim.x, nb = a.m >> 5, shares = 8 * nb, stride = 16 * ((nb + 1) >> 1);
        const bool own = me < shares;
        int n = 0;
        for (int x = me % shares; n == 0 || (own && x < shares); x += grid, ++n) decide(a, m, x, stride, own, t);
        __threadfence();
        __syncthreads();
        if (t == 0) {
            if (own) atomicAdd(a.state + DECIDED, n);
            m.word[0] = until(a.state + DECIDED, shares, a.state + LOST);
        }
        __syncthreads();
        __threadfence();
        return m.word[0];
    }
    // The sum over the choices, the shared expert, the residual, the norm; 128 threads per row
    template <class F> static G5D void finish(ExpertArgs const& a, char*, float* area, int t, F const& all_done) {
        const int lane = t & 31, p = t & 127, grid = gridDim.x, first = 2 * blockIdx.x + (t >> 7);
        uint4 z[2], wn[2];
        auto old = [&](int r) {
#pragma unroll
            for (int i = 0; i < 2; ++i) z[i] = *reinterpret_cast<uint4 const*>(a.x + i64(r) * MH + 8 * (p + 128 * i));
        };
        if (first < a.m) {                                                         // what does not depend on the experts, before the wait
            old(first);
#pragma unroll
            for (int i = 0; i < 2; ++i) wn[i] = *reinterpret_cast<uint4 const*>(a.wn[0] + 8 * (p + 128 * i));
        }
        all_done();
        float* part = area + 4 * (t >> 7);
        for (int r = first; r < a.m; r += 2 * grid) {
            uint4 v[2];
            if (r != first) old(r);
            float f = 0.f;
            {
                uint4 o[2][TOP + 1];
                choices<2, MH / 8>(a, r, p, o);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    v[i] = add_rows(z[i], add_rows(sum_of(o[i]), o[i][TOP]));
                    f += sq8(v[i]);
                    *reinterpret_cast<uint4*>(a.x + i64(r) * MH + 8 * (p + 128 * i)) = v[i];
                }
            }
            f = shfl_sum<5>(f);
            if (lane == 0) part[p >> 5] = f;
            bar(1 + (t >> 7), 128);
            f = rsqrt(((part[0] + part[1]) + (part[2] + part[3])) / float(MH) + 1e-6f);
#pragma unroll
            for (int i = 0; i < 2; ++i) *reinterpret_cast<uint4*>(a.h + i64(r) * MH + 8 * (p + 128 * i)) = norm8(v[i], wn[i], f);
            bar(1 + (t >> 7), 128);
        }
    }
};
template <int NT, int MB> using LladaRing = Ring<Llada, NT, MB>;
}  // namespace g5

using namespace g5;
// ``x``: residual rows, ``wn``: norm weights of this sublayer, ``sq``: sums of squares of ``x`` over 64 channels, ``h``: normalized rows (out),
// ``score``, ``best``: for the launch below. ``nb``: row blocks (at most 32).
extern "C" int g5_route(void const* x, void const* wn, void const* sq, void* h, void const* gate3, void const* bias, void* score, void* best, int nb,
                        void* stream) {
    if (nb < 1 || nb > 32) return -1;
    RouteArgs a{};
    if (map3d(&a.w, gate3, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, MH, EXPERTS, 3, MH, MH * EXPERTS, 64)) return -2;
    a.x = static_cast<BF const*>(x); a.wn = static_cast<BF const*>(wn); a.sq = static_cast<float const*>(sq); a.h = static_cast<BF*>(h);
    a.bias = static_cast<float const*>(bias); a.score = static_cast<float*>(score); a.best = static_cast<float*>(best); a.rows = 32 * nb; a.once = nb == 1;
    auto fire = [&](auto g) {
        using G = decltype(g);
        return launch_in(Place{G::KQ, true}, route_kernel<G>, dim3(G::KQ, 4, (a.rows + G::RW - 1) / G::RW), 256, G::BYTES, static_cast<cudaStream_t>(stream), a);
    };
    return rows_of(nb) == 32 ? fire(Route<32>{}) : rows_of(nb) == 64 ? fire(Route<64>{}) : fire(Route<128>{});
}
// ``h``: normalized rows; on return those of the next sublayer (norm weights ``wn``). ``x`` += the layer's output. ``cap``: rows per item (32 or 64;
// ``act`` has room for ``max_items`` items). ``tid``, ``weight``: the experts of every row (out). ``use``: 256 x 16 bytes per two row blocks.
// ``state`` [5] and ``done`` [max_items] are 0 at first. The blocks wait for each other, so ``blocks`` must fit on the GPU together.
extern "C" int g5_experts(void* h, void* x, void const* wn, void const* up, void const* sup, void const* down, void const* sdown, void const* score,
                          void const* best, void const* bias, void const* fixed, void* use, void* state, void* done, void* act, void* out, void* tid,
                          void* weight, int nb, int cap, int max_items, int blocks, void* stream) {
    if (blocks > sm_count()) return -3;
    if (nb < 1 || nb > 32 || max_items < min(48 * nb, EXPERTS) + 9 * 32 * nb / cap) return -1;
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    const int rows = 32 * nb;
    ExpertArgs a{};
    if (weight_maps<Llada>(a, up, down, sup, sdown) || map2d(&a.row, h, T, 2, MH, rows, MH, 1) || map2d(&a.rows, h, T, 2, MH, rows, MH, 32) ||
        map2d(&a.acts, act, T, 2, Llada::FFN, i64(max_items) * cap, Llada::FFN, 32))
        return -2;
    a.wrows = a.rows; a.wacts = a.acts;                                            // the shared expert's items are the first ones
    a.score = static_cast<float const*>(score); a.best = static_cast<float const*>(best); a.bias = static_cast<float const*>(bias);
    a.fixed = static_cast<int const*>(fixed); a.use = static_cast<u8*>(use); a.state = static_cast<int*>(state); a.done = static_cast<int*>(done);
    a.act = a.wact = static_cast<BF*>(act); a.out = static_cast<BF*>(out); a.tid = static_cast<int*>(tid); a.weight = static_cast<float*>(weight);
    a.x = static_cast<BF*>(x); a.h = static_cast<BF*>(h); a.wn[0] = static_cast<BF const*>(wn); a.m = rows; a.share = share_of(nb); a.once = nb == 1;
    auto fire = [&](auto g) {
        using G = decltype(g);
        return launch(expert_kernel<G>, dim3(blocks), 256, G::BYTES, static_cast<cudaStream_t>(stream), a);
    };
    if (cap == 32) return nb == 1 ? fire(LladaRing<1, 1>{}) : nb <= 16 ? fire(LladaRing<1, 16>{}) : -1;
    if (cap == 64) return nb <= 16 ? fire(LladaRing<2, 16>{}) : fire(LladaRing<2, 32>{});
    return -1;
}
