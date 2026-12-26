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
//            rows per block), and each block lists the active experts with their rows. Then silu(x G^T) * (x U^T) and (...) D^T for
//            every active expert, on the rows of its tokens only; the sum over each token's experts, the shared expert, the
//            residual, and the RMS norm for the next sublayer.
// Blocks fetch units of work from a common counter, so they finish together although some experts serve many more rows than
// others; which block computes a unit does not change its result. A block goes from "up" units straight to "down" units and to the
// final sum, and waits for the units it needs with counters in device memory. The weight loads run ahead of these waits.
#include "g5.cuh"

namespace g5 {
constexpr int EXPERTS = 256, ALLOWED = 48, TOP = 8, MH = 2048, FFN = 512;
constexpr int GROUPS = MH / 64;                                                    // sums of squares per row

// ------------------------------------------------------------------------------------------------ router
struct RouteArgs {
    CUtensorMap w;                  // [3][256][2048] BF16 terms of the router weights
    BF const *x, *wn;               // residual rows [rows][2048], norm weights
    float const *sq, *bias;         // sums of squares of 64 channels of ``x`` [rows][32]; [256]
    BF* h;                          // normalized rows [rows][2048]
    float *score, *best;            // [rows][256] sigmoid of the router's logits; [rows / 4][256] largest score + bias of ``share_of`` rows
    int rows;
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
            for (int i = 0; i < 3; ++i) tma3(&a.w, buf + s * G::STAGE + i * 8192, full + s, (q * ST + s) * 64, tile * 64, i);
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
// Words of ``state``, all 0 between launches: shares of rows decided; units handed out; finished "down" units; blocks that have left
// the wait for them. The last one is set when a wait was given up.
enum { DECIDED = 0, NEXT = 1, DOWNS = 2, LEFT = 3, LOST = 4 };
struct ExpertArgs {
    CUtensorMap up, sup;            // [expert][1024][2048], gate lines and then up lines; the shared expert's
    CUtensorMap down, sdown;        // [expert][2048][512]
    CUtensorMap row, rows;          // normalized rows [rows][2048], one or 32 rows per load
    CUtensorMap acts;               // activations [items * cap][512], 32 rows per load
    float const *score, *best, *bias;       // see ``RouteArgs``
    int const* fixed;               // recorded experts [rows][8] or null (timing with a fixed assignment)
    u8* use;                        // [256][stride]: byte x = which of the rows 4 x ... 4 x + 3 use the expert, one bit each
    int *state, *done;              // see above; [item] finished "up" units, 0 between launches
    BF *act, *out;                  // [item][cap][512]; weighted expert outputs [rows][8 choices, shared][2048]
    int* tid;                       // [rows][8] experts, best first
    float* weight;                  // [rows][8]
    BF *x, *h;                      // residual rows (in place); normalized rows: input of the experts, then of the next sublayer
    BF const* wn;                   // norm weights of the next sublayer
    int m, share;                   // rows; rows per entry of ``best``
};
struct Decision {
    float score[4][EXPERTS], sum[4][EXPERTS], cand[4][ALLOWED];                    // sigmoid; with the bias; that of the allowed experts
    int sorted[8][32], allowed[ALLOWED], pick[4][TOP];
    u32 use[EXPERTS], word[8];
};
struct Share { int at; float w; };                                                 // row of ``out`` (-1: none) and weight of an item's row
struct Unit { int kind, i, rows, spare; };                                         // 0 up, 1 down, -1 no more; its item and rows
// Shared memory for items of up to 32 NT rows in passes of up to MB row blocks
template <int NT_, int MB_> struct Ring {
    static constexpr int NT = NT_, MB = MB_, CAP = 32 * NT, W = 16384, STAGE = W + NT * 4096, OUT = NT * 4096, INFO = CAP * 8;
    static constexpr int MOST = EXPERTS + (8 + 1) * 32 * MB / CAP, LISTS = EXPERTS * MB * 4 + (MOST + 1) / 2 * 8;
    static constexpr int FIT = (SMEM_MAX - OUT - LISTS - 128) / (STAGE + INFO + 32), ST = FIT < 16 ? FIT : 16;
    static constexpr int OUTS = ST * STAGE, ROWS = OUTS + OUT, ITEMS = ROWS + EXPERTS * MB * 4, INFOS = ROWS + LISTS, NEWS = INFOS + ST * INFO,
                         BAR = NEWS + ST * 16, SUM = BAR + 2 * ST * 8, CLAIMS = SUM + 8 * 4, BYTES = CLAIMS + 8 * 4;
    static_assert(BYTES <= SMEM_MAX && sizeof(Decision) <= OUTS);
};

G5D bool until(int const* p, int want, int* lost) {                                // a wrong table must not hang the device
    const long long t0 = clock64();
    while (int(fresh(reinterpret_cast<u32 const*>(p))) != want)
        if (clock64() - t0 > 2000000000ll) { *lost = 1; return false; }
    return true;
}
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
// Every active expert's rows as bit masks, and the items: up to CAP rows of an expert each, then the shared expert with every row. An
// item is packed as expert | piece << 10 | rows << 20. Returns their number.
template <class G> G5D int make_list(ExpertArgs const& a, char* buf, int stride, int t) {
    const int lane = t & 31, wp = t >> 5, nb = a.m >> 5;
    u32(*rows)[G::MB] = reinterpret_cast<u32(*)[G::MB]>(buf + G::ROWS);
    int *item = reinterpret_cast<int*>(buf + G::ITEMS), *base = reinterpret_cast<int*>(buf + G::SUM);
    int n = 0;
    {
        constexpr int LOADS = (G::MB + 1) / 2;
        uint4 y[LOADS];
#pragma unroll
        for (int j = 0; j < LOADS; ++j)
            if (2 * j < nb) y[j] = seen4(a.use + t * stride + 16 * j);
        auto four = [](u32 x) { x &= 0x0f0f0f0f; x = (x | x >> 4) & 0x00ff00ff; return (x | x >> 8) & 0xffff; };      // the low halves of 4 bytes
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            if (2 * j < nb) { const u32 z = four(y[j].x) | four(y[j].y) << 16; rows[t][2 * j] = z; n += __popc(z); }
            if (2 * j + 1 < nb) { const u32 z = four(y[j].z) | four(y[j].w) << 16; rows[t][2 * j + 1] = z; n += __popc(z); }
        }
    }
    if (nb == 1) n = n ? 32 : 0;                                                   // a single row block: all its rows, without a gap
    const int need = (n + G::CAP - 1) / G::CAP;
    int sum = need;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {                                             // inclusive scan over the warp
        const int y = __shfl_up_sync(0xffffffff, sum, d);
        if (lane >= d) sum += y;
    }
    if (lane == 31) base[wp] = sum;
    __syncthreads();
    int off = sum - need, all = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { if (w < wp) off += base[w]; all += base[w]; }
    for (int j = 0; j < need; ++j) item[off + j] = t | j << 10 | min(G::CAP, n - j * G::CAP) << 20;
    const int shared = (a.m + G::CAP - 1) / G::CAP;
    if (t < shared) item[all + t] = EXPERTS | t << 10 | min(G::CAP, a.m - t * G::CAP) << 20;
    __syncthreads();
    return all + shared;
}
G5D int nth_row(u32 const* w, int n, int words) {                                  // the row of set bit number ``n``
    int b = 0, at = 0;
    for (; b < words - 1; ++b) {
        const int c = __popc(w[b]);
        if (n < c) break;
        n -= c;
    }
    u32 x = w[b];
#pragma unroll
    for (int s = 16; s; s >>= 1) {
        const int c = __popc(x & ((1u << s) - 1));
        if (n >= c) { n -= c; x >>= s; at += s; }
    }
    return b * 32 + at;
}

template <class G> __global__ void __launch_bounds__(256, 1) expert_kernel(const __grid_constant__ ExpertArgs a) {
    constexpr int NT = G::NT, CAP = G::CAP, ST = G::ST;
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + G::BAR), *empty = full + ST;
    Unit* news = reinterpret_cast<Unit*>(buf + G::NEWS);                           // the unit that starts in a stage
    int volatile* claims = reinterpret_cast<int volatile*>(buf + G::CLAIMS);       // the block's units as the loader fetches them, tagged with their number
    const int t = threadIdx.x, lane = t & 31, me = blockIdx.x, grid = gridDim.x, nb = a.m >> 5, p = t & 127;
    if (t == 128)
        for (int s = 0; s < ST; ++s) { mbar_init(full + s, 4); mbar_init(empty + s, 4); }
    if (t < 8) claims[t] = -1;
    __syncthreads();
    in_order();
    // ---------------------------------------------------------------- which experts, for which rows
    const int shares = 8 * nb, stride = 16 * ((nb + 1) >> 1);
    int items;
    {
        Decision& m = *reinterpret_cast<Decision*>(buf);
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
        const bool ok = m.word[0];
        items = make_list<G>(a, buf, stride, t);
        if (!ok) items = 0;
    }
    int const* item = reinterpret_cast<int const*>(buf + G::ITEMS);
    int s = 0;
    u32 ph = 0;
    auto next = [&] { if (++s == ST) { s = 0; ph ^= 1; } };
    if (t >= 128) {                                                                // ---------------- loader
        // Units: an "up" unit makes 64 channels of an item (512 KB of weights), a "down" unit 128 output channels (128 KB). Blocks
        // fetch them in this order, one ahead of need, since the counter answers late.
        const int ups = 8 * items, units = 3 * ups, j = p >> 5, r = 4 * lane + j;
        int fetched = me, downs = 0;
        // The first warp issues the weight loads and never waits for anything but a free stage. The single rows of an "up"
        // unit are spread over all four warps, since a warp issues its loads one by one; the second warp loads activations.
        for (int k = 0;; ++k) {
            int u;
            if (t == 128) claims[k & 7] = k << 16 | min(fetched, units);
            if (lane == 0) while ((u = claims[k & 7]) >> 16 != k) {}
            u = __shfl_sync(0xffffffff, u, 0) & 0xffff;
            if (u >= units) break;
            if (t == 128) fetched = grid + atomicAdd(a.state + NEXT, 1);
            const bool down = u >= ups;
            const int i = down ? (u - ups) >> 4 : u >> 3, c = down ? (u - ups) & 15 : u & 7;
            const int z = item[i], e = z & 1023, first = (z >> 10 & 1023) * CAP, n = z >> 20, tiles = (n + 31) >> 5;
            const bool shared = e == EXPERTS, box = shared || nb == 1, live = r < n;             // ``box``: consecutive rows
            const int row = !live ? 0 : box ? first + r : nth_row(reinterpret_cast<u32 const*>(buf + G::ROWS) + e * G::MB, first + r, nb);
            const Unit unit{down, i, n, 0};
            if (!down) {
                CUtensorMap const* w = shared ? &a.sup : &a.up;
                const bool single = live && !box, many = box && lane == 0 && j < tiles;
#pragma unroll 1
                for (int ks = 0; ks < MH / 64; ++ks, next()) {
                    mbar_wait(empty + s, ph ^ 1);
                    char* b = buf + s * G::STAGE;
                    if (t == 128) {
                        if (ks == 0) { news[s] = unit; news[s].spare = c; }
                        mbar_expect(full + s, G::W + (box ? tiles * 4096 : n * 128));
                        tma3(w, b, full + s, ks * 64, c * 64, shared ? 0 : e);
                        tma3(w, b + 8192, full + s, ks * 64, FFN + c * 64, shared ? 0 : e);
                    }
                    if (single) tma2(&a.row, b + G::W + r * 128, full + s, ks * 64, row);
                    if (many) tma2(&a.rows, b + G::W + j * 4096, full + s, ks * 64, first + 32 * j);
                    if (j && lane == 0) mbar_arrive(full + s);
                }
            } else {
                CUtensorMap const* w = shared ? &a.sdown : &a.down;
                const uint4 e0 = seen4(a.tid + row * TOP), e1 = seen4(a.tid + row * TOP + 4);
                const float4 w0 = as_float4(seen4(a.weight + row * TOP)), w1 = as_float4(seen4(a.weight + row * TOP + 4));
                ++downs;
                if (j == 1) {                                                      // the activations must be complete
                    if (lane == 0) until(a.done + i, 8, a.state + LOST);
                    __syncwarp();
                    proxy_fence_all();
                }
#pragma unroll 1
                for (int ks = 0; ks < FFN / 64; ++ks, next()) {
                    mbar_wait(empty + s, ph ^ 1);
                    char* b = buf + s * G::STAGE;
                    if (t == 128) {
                        if (ks == 0) { news[s] = unit; news[s].spare = c; }
                        mbar_expect(full + s, G::W + tiles * 4096);
                        tma3(w, b, full + s, ks * 64, c * 128, shared ? 0 : e);
                        tma3(w, b + 8192, full + s, ks * 64, c * 128 + 64, shared ? 0 : e);
                    }
                    if (j == 1 && lane < tiles) tma2(&a.acts, b + G::W + lane * 4096, full + s, ks * 64, i * CAP + 32 * lane);
                    if (ks == FFN / 64 - 1 && r < CAP) {                           // where the rows of the result go
                        const u32 x[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
                        const float y[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                        Share z{shared ? row * 9 + TOP : -1, shared ? 1.f : 0.f};
#pragma unroll
                        for (int i = 0; i < TOP; ++i)
                            if (!shared && x[i] == u32(e)) { z.at = row * 9 + i; z.w = y[i]; }
                        if (!live) z.at = -1;
                        reinterpret_cast<Share*>(buf + G::INFOS + s * G::INFO)[r] = z;
                    }
                    __syncwarp();
                    if (j && lane == 0) mbar_arrive(full + s);
                }
            }
        }
        mbar_wait(empty + s, ph ^ 1);                                              // the end mark, with the number of "down" units
        if (t == 128) { news[s] = Unit{-1, 0, downs, 0}; mbar_arrive(full + s); }
        __syncwarp();
        if (j && lane == 0) mbar_arrive(full + s);
    } else {                                                                       // ---------------- consumers
        const int w = t >> 5, t0 = lane & 3, t1 = lane >> 2;
        u16* z = reinterpret_cast<u16*>(buf + G::OUTS);                            // [rows][64 channels] output staging
        auto release = [&](int x) { if (lane == 0) mbar_arrive(empty + x); };
        auto work = [&](auto down_, Unit const& u) {
            constexpr bool DOWN = decltype(down_)::value;
            const int c = u.spare;
            float A[16 * NT], B[16 * NT];                                          // the first or second 64 of the unit's channels
            int prev = -1;
            auto multiply = [&](auto rows_) {
                constexpr int N = decltype(rows_)::value;
                auto &a = reinterpret_cast<float(&)[N / 2]>(A), &b = reinterpret_cast<float(&)[N / 2]>(B);
                pin(a); pin(b);
#pragma unroll 1
                for (int ks = 0; ks < (DOWN ? FFN : MH) / 64; ++ks) {
                    mbar_wait(full + s, ph);
                    const u32 at = sp(buf) + s * G::STAGE;
                    const u64 da = desc(at), db = desc(at + 8192), dx = desc(at + G::W);
                    wg_fence();
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        mma_ss<N>(da + 2 * q, dx + 2 * q, a, ks | q);
                        mma_ss<N>(db + 2 * q, dx + 2 * q, b, ks | q);
                    }
                    wg_commit();
                    if (prev >= 0) {
                        wg_wait<1>();
                        release(prev);
                    }
                    prev = s;
                    next();
                }
                wg_wait<0>();
                pin(a); pin(b);
            };
            if (NT == 1 || u.rows <= 32) multiply(std::integral_constant<int, 32>{});
            else multiply(std::integral_constant<int, 32 * NT>{});
            Share const* info = reinterpret_cast<Share const*>(buf + G::INFOS + prev * G::INFO);
            if (!DOWN) release(prev);
#pragma unroll 1
            for (int from = 0;; from += 32) {                                      // 32 rows at a time
#pragma unroll
                for (int set = 0; set < (DOWN ? 2 : 1); ++set) {
#pragma unroll
                    for (int v2 = 0; v2 < 4; ++v2) {                               // rows 8 v2 + 2 t0 + {0, 1}, rounded to BF16
                        const int r = 8 * v2 + 2 * t0;
                        float f0 = 1.f, f1 = 1.f;
                        if (DOWN) { f0 = info[from + r].w; f1 = info[from + r + 1].w; }
#pragma unroll
                        for (int v1 = 0; v1 < 2; ++v1) {
                            const int q = 4 * v2 + 2 * v1, ch = 16 * w + 8 * v1 + t1;
                            u32 y;
                            if (DOWN) {
                                y = set ? pack2(B[q] * f0, B[q + 1] * f1) : pack2(A[q] * f0, A[q + 1] * f1);
                            } else {
                                y = swiglu(pack2(A[q], A[q + 1]), pack2(B[q], B[q + 1]));
                            }
                            z[r * 64 + ch] = u16(y);
                            z[r * 64 + 64 + ch] = u16(y >> 16);
                        }
                    }
                    bar(1, 128);
#pragma unroll
                    for (int y = t; y < 256; y += 128) {                             // 16 bytes at a time
                        const int r = from + (y >> 3), ch = 8 * (y & 7);
                        if (r >= u.rows) continue;
                        const uint4 v = reinterpret_cast<uint4 const*>(z)[y];
                        if constexpr (!DOWN) {
                            *reinterpret_cast<uint4*>(a.act + (i64(u.i) * CAP + r) * FFN + c * 64 + ch) = v;
                        } else {
                            const int at = info[r].at;
                            if (at >= 0) *reinterpret_cast<uint4*>(a.out + i64(at) * MH + c * 128 + set * 64 + ch) = v;
                        }
                    }
                    bar(1, 128);
                }
                if (NT == 1 || from + 32 >= u.rows) break;
                if constexpr (NT > 1) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { A[i] = A[i + 16]; B[i] = B[i + 16]; }
                }
            }
            if (DOWN) release(prev);
        };
        auto publish = [&](int* counter, int n) {                                  // other blocks may use what this one has written
            proxy_fence_all();
            __threadfence();
            bar(1, 128);
            if (t == 0) atomicAdd(counter, n);
        };
        for (;;) {
            mbar_wait(full + s, ph);
            const Unit u = news[s];
            if (u.kind < 0) {
                publish(a.state + DOWNS, u.rows);
                break;
            }
            if (u.kind) work(std::true_type{}, u);
            else work(std::false_type{}, u);
            if (!u.kind) publish(a.done + u.i, 1);
        }
    }
    // ---------------------------------------------------------------- the sum over the choices, the shared expert, the residual, the norm
    // What does not depend on the experts is read before the wait for them.
    const int first = 2 * me + (t >> 7);                                           // 128 threads per row
    uint4 z[2], wn[2];
    auto old = [&](int r) {
#pragma unroll
        for (int i = 0; i < 2; ++i) z[i] = *reinterpret_cast<uint4 const*>(a.x + i64(r) * MH + 8 * (p + 128 * i));
    };
    if (first < a.m) {
        old(first);
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = *reinterpret_cast<uint4 const*>(a.wn + 8 * (p + 128 * i));
    }
    __syncthreads();
    if (t == 0) until(a.state + DOWNS, 16 * items, a.state + LOST);
    __syncthreads();
    int left = 0;
    if (t == 0) left = atomicAdd(a.state + LEFT, 1);                               // (its answer is not needed before the end)
    float* part = reinterpret_cast<float*>(buf + G::SUM) + 4 * (t >> 7);
    for (int r = first; r < a.m; r += 2 * grid) {
        uint4 o[2][TOP + 1], v[2];
        if (r != first) old(r);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int k = 0; k <= TOP; ++k) o[i][k] = seen4(a.out + (i64(r) * 9 + k) * MH + 8 * (p + 128 * i));
        float f = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float y[8] = {};
#pragma unroll
            for (int k = 0; k < TOP; ++k) {
                y[0] += lo(o[i][k].x); y[1] += hi(o[i][k].x); y[2] += lo(o[i][k].y); y[3] += hi(o[i][k].y);
                y[4] += lo(o[i][k].z); y[5] += hi(o[i][k].z); y[6] += lo(o[i][k].w); y[7] += hi(o[i][k].w);
            }
            auto sum = [](u32 x, u32 y) { return pack2(lo(x) + lo(y), hi(x) + hi(y)); };
            const uint4 q = o[i][TOP];
            v[i] = make_uint4(sum(z[i].x, sum(pack2(y[0], y[1]), q.x)), sum(z[i].y, sum(pack2(y[2], y[3]), q.y)),
                              sum(z[i].z, sum(pack2(y[4], y[5]), q.z)), sum(z[i].w, sum(pack2(y[6], y[7]), q.w)));
            f += sq8(v[i]);
            *reinterpret_cast<uint4*>(a.x + i64(r) * MH + 8 * (p + 128 * i)) = v[i];
        }
        f = shfl_sum<5>(f);
        if (lane == 0) part[p >> 5] = f;
        bar(1 + (t >> 7), 128);
        f = rsqrt(((part[0] + part[1]) + (part[2] + part[3])) / float(MH) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 2; ++i) *reinterpret_cast<uint4*>(a.h + i64(r) * MH + 8 * (p + 128 * i)) = norm8(v[i], wn[i], f);
        bar(1 + (t >> 7), 128);
    }
    for (int i = t * grid + me; i < items; i += 256 * grid) a.done[i] = 0;
    if (t == 0 && left == grid - 1) a.state[LEFT] = a.state[DOWNS] = a.state[NEXT] = a.state[DECIDED] = 0;                  // nobody waits any more
}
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
    a.bias = static_cast<float const*>(bias); a.score = static_cast<float*>(score); a.best = static_cast<float*>(best); a.rows = 32 * nb;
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
    if (map3d(&a.up, up, T, 2, MH, 2 * FFN, EXPERTS, MH, i64(MH) * 2 * FFN, 64) || map3d(&a.sup, sup, T, 2, MH, 2 * FFN, 1, MH, i64(MH) * 2 * FFN, 64) ||
        map3d(&a.down, down, T, 2, FFN, MH, EXPERTS, FFN, i64(FFN) * MH, 64) || map3d(&a.sdown, sdown, T, 2, FFN, MH, 1, FFN, i64(FFN) * MH, 64) ||
        map2d(&a.row, h, T, 2, MH, rows, MH, 1) || map2d(&a.rows, h, T, 2, MH, rows, MH, 32) || map2d(&a.acts, act, T, 2, FFN, i64(max_items) * cap, FFN, 32))
        return -2;
    a.score = static_cast<float const*>(score); a.best = static_cast<float const*>(best); a.bias = static_cast<float const*>(bias);
    a.fixed = static_cast<int const*>(fixed); a.use = static_cast<u8*>(use); a.state = static_cast<int*>(state); a.done = static_cast<int*>(done);
    a.act = static_cast<BF*>(act); a.out = static_cast<BF*>(out); a.tid = static_cast<int*>(tid); a.weight = static_cast<float*>(weight);
    a.x = static_cast<BF*>(x); a.h = static_cast<BF*>(h); a.wn = static_cast<BF const*>(wn); a.m = rows; a.share = share_of(nb);
    auto fire = [&](auto g) {
        using G = decltype(g);
        return launch(expert_kernel<G>, dim3(blocks), 256, G::BYTES, static_cast<cudaStream_t>(stream), a);
    };
    if (cap == 32) return nb == 1 ? fire(Ring<1, 1>{}) : nb <= 16 ? fire(Ring<1, 16>{}) : -1;
    if (cap == 64) return nb <= 16 ? fire(Ring<2, 16>{}) : fire(Ring<2, 32>{});
    return -1;
}
