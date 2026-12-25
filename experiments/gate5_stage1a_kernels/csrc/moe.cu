// SPDX-License-Identifier: Apache-2.0
// Mixture-of-experts layer of LLaDA2.2-mini for decode steps (32-token row blocks, 256 experts, width 2048 -> 512 -> 2048).
//
// A row block may use at most 48 experts and a token uses eight of them, so few tokens share an expert and almost all of the
// time goes into reading expert weights (6.3 MB each) from HBM. Two launches per layer:
//   route    RMS norm of the residual rows, router logits (the FP32 router weights are split exactly into three BF16 terms, so
//            WGMMA can be used), the 48 experts of every row block, the best eight per token with their weights, and the list
//            of active experts with the tokens that use them
//   experts  silu(x G^T) * (x U^T) and then (...) D^T for every active expert, on the rows of its tokens only; the sum over
//            each token's experts, the shared expert, the residual, and the RMS norm for the next sublayer
// The second launch keeps all blocks on the GPU: a block goes from "up" units straight to "down" units and to the final sum, and
// waits for the units it needs with counters in device memory. The weight loads run ahead of these waits, so HBM never idles.
#include "g5.cuh"

namespace g5 {
constexpr int EXPERTS = 256, ALLOWED = 48, TOP = 8, MH = 2048, FFN = 512;
constexpr int GROUPS = MH / 64;                                                    // sums of squares per row
struct Item { int expert, rows, first, pad; };                                     // expert 256 = shared; ``first`` >= 0: consecutive rows
// Words of ``state``: list items; row blocks decided, finished "down" units, blocks that have left the wait for them (all 0
// between launches); set when a wait was given up
enum { ITEMS = 0, DECIDED = 1, DOWNS = 2, LEFT = 3, LOST = 4 };
G5D uint4 seen4(void const* p) {                                                   // not from a stale L1 line: written by another block of this launch
    uint4 x;
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(p) : "memory");
    return x;
}
G5D float4 as_float4(uint4 x) { return make_float4(__uint_as_float(x.x), __uint_as_float(x.y), __uint_as_float(x.z), __uint_as_float(x.w)); }

// ------------------------------------------------------------------------------------------------ router
struct RouteArgs {
    CUtensorMap w;                  // [3][256][2048] BF16 terms of the router weights
    BF const *x, *wn;               // residual rows [rows][2048], norm weights
    float const *sq, *bias;         // sums of squares of 64 channels of ``x`` [rows][32]; [256]
    BF* h;                          // normalized rows [rows][2048]
    float* part;                    // [row block][4 slices of K][32][256] router logits
    int* tid;                       // [rows][8] experts, best first
    float* weight;                  // [rows][8]
    u32* use;                       // [row block][256] rows that use an expert, one bit each
    int* arrived;                   // [row block] finished blocks; 0 between launches
    Item* items;
    u16* list;                      // [item][cap] rows
    int* state;
    int const* fixed;               // recorded routes [rows][8] or null (timing with a fixed assignment)
    int cap;                        // most rows of an item
};
struct Decision {
    float sr[32][EXPERTS], score[32][EXPERTS], best[EXPERTS];
    int sorted[8][32], allowed[ALLOWED], pick[32][TOP], base[8], last;
    u32 use[EXPERTS], word[8];
};
constexpr int T_ST = 8, T_STAGE = 3 * 8192 + 4096, T_BYTES = T_ST * T_STAGE + T_ST * 8 + 32 * 4;
static_assert(sizeof(Decision) <= T_ST * T_STAGE);

// Experts and weights of the 32 rows of row block ``rb`` (all 256 threads; every block of ``rb`` has written its logits)
G5D void decide(RouteArgs const& a, Decision& m, int rb, int t) {
    const int lane = t & 31, wp = t >> 5;
    if (t == 0) a.arrived[rb] = 0;
    m.use[t] = 0;
    {                                                                              // a thread takes four experts and eight rows
        const int e = wp * 32 + (lane & 7) * 4, r = (lane >> 3) * 8;
        float const* p = a.part + i64(rb) * 4 * 32 * EXPERTS + e;
        const float4 bias = *reinterpret_cast<float4 const*>(a.bias + e);
        const float b[4] = {bias.x, bias.y, bias.z, bias.w};
        float4 y[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) y[j][q] = as_float4(seen4(p + (q * 32 + r + j) * EXPERTS));
        float top[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x[4] = {(y[j][0].x + y[j][1].x) + (y[j][2].x + y[j][3].x), (y[j][0].y + y[j][1].y) + (y[j][2].y + y[j][3].y),
                                (y[j][0].z + y[j][1].z) + (y[j][2].z + y[j][3].z), (y[j][0].w + y[j][1].w) + (y[j][2].w + y[j][3].w)};
            float s[4], v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[i] = 1.f / (1.f + expf(-x[i]));
                v[i] = s[i] + b[i];
                top[i] = fmaxf(top[i], v[i]);
            }
            *reinterpret_cast<float4*>(&m.score[r + j][e]) = make_float4(s[0], s[1], s[2], s[3]);
            *reinterpret_cast<float4*>(&m.sr[r + j][e]) = make_float4(v[0], v[1], v[2], v[3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) top[i] = shfl_max<2>(top[i], 8);
        if (lane < 8) *reinterpret_cast<float4*>(&m.best[e]) = make_float4(top[0], top[1], top[2], top[3]);
    }
    __syncthreads();
    // The 48 best experts of the block, ties to the lower expert: rank inside the warp, then in the sorted lists of the others
    int key = __float_as_int(m.best[t] + 0.f);
    key ^= (key >> 31) & 0x7fffffff;                                               // integers in the order of the floats
    int rank = 0;
#pragma unroll
    for (int d = 1; d < 32; ++d) {
        const int o = (lane + d) & 31, y = __shfl_sync(0xffffffff, key, o);
        rank += y > key || (y == key && o < lane);
    }
    m.sorted[wp][rank] = key;
    __syncthreads();
#pragma unroll
    for (int d = 1; d < 8; ++d) {
        const int w = (wp + d) & 7, bound = key - (w < wp);                        // entries above ``bound`` come first
        int n = 0;
#pragma unroll
        for (int step = 16; step; step >>= 1) n += m.sorted[w][n + step - 1] > bound ? step : 0;
        rank += n + (m.sorted[w][n] > bound);
    }
    const bool in = rank < ALLOWED;
    const u32 bits = __ballot_sync(0xffffffff, in);
    if (lane == 0) m.word[wp] = bits;
    __syncthreads();
    int at = __popc(bits & ((1u << lane) - 1));
#pragma unroll
    for (int w = 0; w < 7; ++w) at += w < wp ? __popc(m.word[w]) : 0;
    if (in) m.allowed[at] = t;                                                     // in ascending order
    __syncthreads();
    {                                                                              // the best eight of each row; a warp takes four rows
        const int e0 = m.allowed[lane], e1 = m.allowed[32 + (lane & 15)];
        float v[4], w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = m.sr[4 * wp + i][e0];
            w[i] = lane < 16 ? m.sr[4 * wp + i][e1] : -INFINITY;
        }
        for (int k = 0; k < TOP; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float top = shfl_max<5>(fmaxf(v[i], w[i]));
                const u32 b0 = __ballot_sync(0xffffffff, v[i] == top), b1 = __ballot_sync(0xffffffff, w[i] == top);
                const int l = max(__ffs(b0 ? b0 : b1) - 1, 0);
                if (lane == l) {
                    m.pick[4 * wp + i][k] = b0 ? e0 : e1;
                    if (b0) v[i] = -INFINITY;
                    else w[i] = -INFINITY;
                }
            }
    }
    __syncthreads();
    if (a.fixed) {
        m.pick[t >> 3][t & 7] = a.fixed[(i64(rb) * 32 + (t >> 3)) * TOP + (t & 7)];
        __syncthreads();
    }
    {                                                                              // a thread per row and choice
        const int r = t >> 3, k = t & 7, e = m.pick[r][k];
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < TOP; ++j) s += m.score[r][m.pick[r][j]];
        a.tid[(i64(rb) * 32 + r) * TOP + k] = e;
        a.weight[(i64(rb) * 32 + r) * TOP + k] = m.score[r][e] / (s + 1e-20f) * 2.5f;
        atomicOr(&m.use[e], 1u << r);
    }
    __syncthreads();
    a.use[rb * EXPERTS + t] = m.use[t];
}

// The list of active experts with their rows, for all row blocks (the last one to be decided does it)
G5D void make_list(RouteArgs const& a, char* buf, int nb, int t) {
    const int lane = t & 31, wp = t >> 5, cap = a.cap;
    u32* use = reinterpret_cast<u32*>(buf);                                        // [row block][256]
    int* base = reinterpret_cast<int*>(buf + i64(nb) * EXPERTS * 4);
    {
        uint4 y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (t + 256 * j < nb * 64) y[j] = seen4(a.use + 4 * (t + 256 * j));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (t + 256 * j < nb * 64) reinterpret_cast<uint4*>(use)[t + 256 * j] = y[j];
    }
    __syncthreads();
    int n = 0;
    for (int b = 0; b < nb; ++b) n += __popc(use[b * EXPERTS + t]);
    if (nb == 1) n = n ? 32 : 0;                                                   // a single row block: all its rows, without a gap
    const int need = (n + cap - 1) / cap;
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
    for (int j = 0; j < need; ++j) a.items[off + j] = Item{t, min(cap, n - j * cap), nb == 1 ? 0 : -1, 0};
    u16* rows = a.list + i64(off) * cap;
    if (n)
        for (int b = 0; b < nb; ++b)
            for (u32 m = nb == 1 ? 0xffffffffu : use[b * EXPERTS + t]; m; m &= m - 1) *rows++ = u16(b * 32 + __ffs(m) - 1);
    const int shared = (nb * 32 + cap - 1) / cap;                                  // the shared expert: every row
    for (int j = t; j < shared; j += 256) a.items[all + j] = Item{EXPERTS, min(cap, nb * 32 - j * cap), j * cap, 0};
    for (int i = t; i < nb * 32; i += 256) a.list[i64(all) * cap + i] = u16(i);
    if (t == 0) {
        a.state[ITEMS] = all + shared;
        a.state[DECIDED] = 0;
    }
}

__global__ void __launch_bounds__(256, 1) route_kernel(const __grid_constant__ RouteArgs a) {
    extern __shared__ __align__(1024) char buf[];
    u64* full = reinterpret_cast<u64*>(buf + T_ST * T_STAGE);
    float* scale = reinterpret_cast<float*>(full + T_ST);                          // [32]
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5, tile = blockIdx.x, q = blockIdx.y, rb = blockIdx.z;
    if (t == 128) {                                                                // all eight K slices fit: no ring needed
        for (int s = 0; s < T_ST; ++s) mbar_init(full + s, 1);
        for (int s = 0; s < T_ST; ++s) {
            mbar_expect(full + s, 3 * 8192);
#pragma unroll
            for (int i = 0; i < 3; ++i) tma3(&a.w, buf + s * T_STAGE + i * 8192, full + s, (q * 8 + s) * 64, tile * 64, i);
        }
    }
    in_order();
    {                                                                              // norm of the rows, 512 channels per block
        const int c = t & 63;
        uint4 v[8];
        float s[4];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = *reinterpret_cast<uint4 const*>(a.x + (i64(rb) * 32 + 4 * j + (t >> 6)) * MH + q * 512 + 8 * c);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = a.sq[(i64(rb) * 32 + 4 * wp + i) * GROUPS + lane];
        const uint4 w = reinterpret_cast<uint4 const*>(a.wn + q * 512)[c];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = shfl_sum<5>(s[i]);
            if (lane == 0) scale[4 * wp + i] = rsqrtf(x / float(MH) + 1e-6f);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = 4 * j + (t >> 6);
            const uint4 y = norm8(v[j], w, scale[r]);
            *reinterpret_cast<uint4*>(buf + (c >> 3) * T_STAGE + 3 * 8192 + r * 128 + (((c & 7) ^ (r & 7)) << 4)) = y;
            if (tile == 0) *reinterpret_cast<uint4*>(a.h + (i64(rb) * 32 + r) * MH + q * 512 + 8 * c) = y;
        }
        proxy_fence();
    }
    __syncthreads();
    if (t < 128) {
        const int t0 = lane & 3, t1 = lane >> 2;
        float A[16], B[16], C[16];
        pin(A); pin(B); pin(C);
        for (int s = 0; s < T_ST; ++s) {
            mbar_wait(full + s, 0);
            const u32 b = sp(buf) + s * T_STAGE;
            const u64 d[3] = {desc(b), desc(b + 8192), desc(b + 16384)}, dx = desc(b + 24576);
            wg_fence();
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                mma_ss<32>(d[0] + 2 * c, dx + 2 * c, A, s | c);
                mma_ss<32>(d[1] + 2 * c, dx + 2 * c, B, s | c);
                mma_ss<32>(d[2] + 2 * c, dx + 2 * c, C, s | c);
            }
            wg_commit();
        }
        wg_wait<0>();
        pin(A); pin(B); pin(C);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int row = 8 * (i >> 2) + 2 * t0 + (i & 1), e = tile * 64 + 16 * wp + 8 * ((i >> 1) & 1) + t1;
            a.part[((i64(rb) * 4 + q) * 32 + row) * EXPERTS + e] = A[i] + (B[i] + C[i]);
        }
        __threadfence();
    }
    __syncthreads();
    Decision& m = *reinterpret_cast<Decision*>(buf);
    if (t == 0) m.last = atomicAdd(a.arrived + rb, 1);
    __syncthreads();
    if (m.last != int(gridDim.x * gridDim.y) - 1) return;                          // the last block of a row block goes on
    __syncthreads();
    decide(a, m, rb, t);
    __threadfence();
    __syncthreads();
    if (t == 0) m.last = atomicAdd(a.state + DECIDED, 1);
    __syncthreads();
    if (m.last != int(gridDim.z) - 1) return;                                      // the last row block goes on
    __syncthreads();
    make_list(a, buf, gridDim.z, t);
}

// ------------------------------------------------------------------------------------------------ experts
struct ExpertArgs {
    CUtensorMap up, sup;            // [expert][1024][2048], gate lines and then up lines; the shared expert's
    CUtensorMap down, sdown;        // [expert][2048][512]
    CUtensorMap row, rows;          // normalized rows [rows][2048], one or 32 rows per load
    CUtensorMap acts;               // activations [items * cap][512], 32 rows per load
    Item const* items;
    u16 const* list;
    int *state, *done;              // see above; [item] finished "up" units, 0 between launches
    BF *act, *out;                  // [item][cap][512]; weighted expert outputs [rows][8 choices, shared][2048]
    int const* tid;
    float const* weight;
    BF *x, *h;                      // residual rows (in place); normalized rows: input of the experts, then of the next sublayer
    BF const* wn;                   // norm weights of the next sublayer
    int m;                          // rows
};
struct Share { int at; float w; };                                                 // row of ``out`` (-1: none) and weight of an item's row
template <int NT_> struct Ring {                                                   // items of up to 32 NT rows
    static constexpr int NT = NT_, CAP = 32 * NT, W = 16384, INFO = W + NT * 4096, STAGE = INFO + 1024, OUT = NT * 4096;
    static constexpr int FIT = (SMEM_MAX - OUT - 512) / STAGE, ST = FIT < 16 ? FIT : 16;
    static constexpr int BAR = ST * STAGE + OUT, SUM = BAR + 2 * ST * 8, NEWS = SUM + 8 * 4, BYTES = NEWS + ST * 16;
    static_assert(BYTES <= SMEM_MAX);
};
struct Unit { int kind, i, c, rows; };                                             // 0 up, 1 down, -1 no more; item, channel tile, rows

G5D void until(int* p, int want, int* lost) {                                      // a wrong table must not hang the device
    const long long t0 = clock64();
    while (int(fresh(reinterpret_cast<u32*>(p))) != want)
        if (clock64() - t0 > 2000000000ll) { *lost = 1; return; }
}

template <class G> __global__ void __launch_bounds__(256, 1) expert_kernel(const __grid_constant__ ExpertArgs a) {
    constexpr int NT = G::NT, CAP = G::CAP, ST = G::ST;
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + G::BAR), *empty = full + ST;
    Unit* news = reinterpret_cast<Unit*>(buf + G::NEWS);                           // the unit that starts in a stage
    const int t = threadIdx.x, lane = t & 31, me = blockIdx.x, grid = gridDim.x;
    if (t == 128)
        for (int s = 0; s < ST; ++s) { mbar_init(full + s, 4); mbar_init(empty + s, 4); }
    __syncthreads();
    in_order();
    auto all_downs = [&] { return 16 * int(fresh(reinterpret_cast<u32*>(a.state + ITEMS))); };
    const int p = t & 127;
    int s = 0;
    u32 ph = 0;
    auto next = [&] { if (++s == ST) { s = 0; ph ^= 1; } };
    if (t >= 128) {                                                                // loader
        // An "up" unit makes 64 channels of an item (512 KB of weights), a "down" unit 128 output channels (128 KB). Both are dealt
        // in turn; blocks with one "up" unit less than the others first take four "down" units.
        const int downs = all_downs(), ups = downs / 2;
        const int mine = me < ups ? (ups - me + grid - 1) / grid : 0, extra = ups % grid, ahead = extra ? 4 * (grid - extra) : 0;
        const bool late = extra && me >= extra;
        auto locate = [&](int k) {
            if (k < mine) { const int x = me + k * grid; return Unit{0, x >> 3, x & 7, 0}; }
            const int j = k - mine, d = late && j < 4 ? (me - extra) * 4 + j : ahead + me + (late ? j - 4 : j) * grid;
            return d < downs ? Unit{1, d >> 4, d & 15, 0} : Unit{-1, 0, 0, 0};
        };
        // The first warp issues the weight loads and never waits for anything but a free stage. The single rows of an "up"
        // unit are spread over all four warps, since a warp issues its loads one by one; the second warp loads activations.
        const int j = p >> 5, r = 4 * lane + j;
        Unit u = locate(0);
        Item it = u.kind < 0 ? Item{} : a.items[u.i];
        int row = u.kind < 0 || r >= CAP ? 0 : a.list[i64(u.i) * CAP + r];
        int k = 1;
        for (; u.kind >= 0; ++k) {
            const Unit v = locate(k);                                              // the next one, read ahead
            const Item iv = v.kind < 0 ? it : a.items[v.i];
            const int rv = v.kind < 0 || r >= CAP ? 0 : a.list[i64(v.i) * CAP + r];
            const bool shared = it.expert == EXPERTS, live = r < it.rows;
            const int e = shared ? 0 : it.expert, tiles = (it.rows + 31) >> 5;
            if (u.kind == 0) {
                CUtensorMap const* w = shared ? &a.sup : &a.up;
                const bool single = live && it.first < 0, box = it.first >= 0 && lane == 0 && j < tiles;
                for (int ks = 0; ks < MH / 64; ++ks, next()) {
                    mbar_wait(empty + s, ph ^ 1);
                    char* b = buf + s * G::STAGE;
                    if (t == 128) {
                        if (ks == 0) news[s] = Unit{u.kind, u.i, u.c, it.rows};
                        mbar_expect(full + s, G::W + (it.first < 0 ? it.rows * 128 : tiles * 4096));
                        tma3(w, b, full + s, ks * 64, u.c * 64, e);
                        tma3(w, b + 8192, full + s, ks * 64, FFN + u.c * 64, e);
                    }
                    if (single) tma2(&a.row, b + G::W + r * 128, full + s, ks * 64, row);
                    if (box) tma2(&a.rows, b + G::W + j * 4096, full + s, ks * 64, it.first + 32 * j);
                    if (j && lane == 0) mbar_arrive(full + s);
                }
            } else {
                CUtensorMap const* w = shared ? &a.sdown : &a.down;
                const uint4 e0 = *reinterpret_cast<uint4 const*>(a.tid + row * TOP), e1 = *reinterpret_cast<uint4 const*>(a.tid + row * TOP + 4);
                const float4 w0 = *reinterpret_cast<float4 const*>(a.weight + row * TOP), w1 = *reinterpret_cast<float4 const*>(a.weight + row * TOP + 4);
                if (j == 1) {                                                      // the activations must be complete
                    if (lane == 0) until(a.done + u.i, 8, a.state + LOST);
                    __syncwarp();
                    proxy_fence_all();
                }
                for (int ks = 0; ks < FFN / 64; ++ks, next()) {
                    mbar_wait(empty + s, ph ^ 1);
                    char* b = buf + s * G::STAGE;
                    if (t == 128) {
                        if (ks == 0) news[s] = Unit{u.kind, u.i, u.c, it.rows};
                        mbar_expect(full + s, G::W + tiles * 4096);
                        tma3(w, b, full + s, ks * 64, u.c * 128, e);
                        tma3(w, b + 8192, full + s, ks * 64, u.c * 128 + 64, e);
                    }
                    if (j == 1 && lane < tiles) tma2(&a.acts, b + G::W + lane * 4096, full + s, ks * 64, u.i * CAP + 32 * lane);
                    if (ks == FFN / 64 - 1 && r < CAP) {                           // where the rows of the result go
                        const u32 x[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
                        const float y[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                        Share z{shared ? row * 9 + TOP : -1, shared ? 1.f : 0.f};
#pragma unroll
                        for (int i = 0; i < TOP; ++i)
                            if (!shared && x[i] == u32(e)) { z.at = row * 9 + i; z.w = y[i]; }
                        if (!live) z.at = -1;
                        reinterpret_cast<Share*>(b + G::INFO)[r] = z;
                    }
                    __syncwarp();
                    if (j && lane == 0) mbar_arrive(full + s);
                }
            }
            u = v; it = iv; row = rv;
        }
        mbar_wait(empty + s, ph ^ 1);                                              // the end mark
        if (t == 128) news[s] = Unit{-1, 0, 0, k - 1 - mine};                      // with the number of "down" units
        __syncwarp();
        if (lane == 0) mbar_arrive(full + s);
    } else {
        const int w = t >> 5, t0 = lane & 3, t1 = lane >> 2;
        u16* z = reinterpret_cast<u16*>(buf + ST * G::STAGE);                      // [rows][64 channels] output staging
        auto release = [&](int x) { if (lane == 0) mbar_arrive(empty + x); };
        auto work = [&](auto rows_, auto down_, Unit const& u) {
            constexpr int N = decltype(rows_)::value;
            constexpr bool DOWN = decltype(down_)::value;
            float A[N / 2], B[N / 2];
            pin(A); pin(B);
            int prev = -1;
            for (int ks = 0; ks < (DOWN ? FFN : MH) / 64; ++ks) {
                mbar_wait(full + s, ph);
                const u32 b = sp(buf) + s * G::STAGE;
                const u64 da = desc(b), db = desc(b + 8192), dx = desc(b + G::W);
                wg_fence();
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    mma_ss<N>(da + 2 * q, dx + 2 * q, A, ks | q);
                    mma_ss<N>(db + 2 * q, dx + 2 * q, B, ks | q);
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
            pin(A); pin(B);
            Share const* info = reinterpret_cast<Share const*>(buf + prev * G::STAGE + G::INFO);
            if (!DOWN) release(prev);
#pragma unroll
            for (int set = 0; set < (DOWN ? 2 : 1); ++set) {
#pragma unroll
                for (int v2 = 0; v2 < N / 8; ++v2) {                               // rows 8 v2 + 2 t0 + {0, 1}, rounded to BF16
                    const int r = 8 * v2 + 2 * t0;
                    float f0 = 1.f, f1 = 1.f;
                    if (DOWN) { f0 = info[r].w; f1 = info[r + 1].w; }
#pragma unroll
                    for (int v1 = 0; v1 < 2; ++v1) {
                        const int q = 4 * v2 + 2 * v1, ch = 16 * w + 8 * v1 + t1;
                        u32 y;
                        if (DOWN) {
                            y = set ? pack2(B[q] * f0, B[q + 1] * f1) : pack2(A[q] * f0, A[q + 1] * f1);
                        } else {
                            const float g0 = bf(A[q]), g1 = bf(A[q + 1]);
                            y = pack2(bf(g0 / (1.f + expf(-g0))) * bf(B[q]), bf(g1 / (1.f + expf(-g1))) * bf(B[q + 1]));
                        }
                        z[r * 64 + ch] = u16(y);
                        z[r * 64 + 64 + ch] = u16(y >> 16);
                    }
                }
                bar(1, 128);
                for (int y = t; y < u.rows * 8; y += 128) {                          // 16 bytes at a time
                    const int r = y >> 3, ch = 8 * (y & 7);
                    const uint4 v = reinterpret_cast<uint4 const*>(z)[y];
                    if constexpr (!DOWN) {
                        *reinterpret_cast<uint4*>(a.act + (i64(u.i) * CAP + r) * FFN + u.c * 64 + ch) = v;
                    } else {
                        const int at = info[r].at;
                        if (at >= 0) *reinterpret_cast<uint4*>(a.out + i64(at) * MH + u.c * 128 + set * 64 + ch) = v;
                    }
                }
                bar(1, 128);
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
            auto sized = [&](auto n) {
                if (u.kind) work(n, std::true_type{}, u);
                else work(n, std::false_type{}, u);
            };
            if (NT == 1 || u.rows <= 32) sized(std::integral_constant<int, 32>{});
            else if (NT == 2 || u.rows <= 64) sized(std::integral_constant<int, NT == 1 ? 32 : 64>{});
            else sized(std::integral_constant<int, NT == 4 ? 128 : 32>{});
            if (!u.kind) publish(a.done + u.i, 1);
        }
    }
    __syncthreads();
    if (t == 0) {
        until(a.state + DOWNS, all_downs(), a.state + LOST);
        if (atomicAdd(a.state + LEFT, 1) == grid - 1) a.state[LEFT] = a.state[DOWNS] = 0;                // nobody waits any more
    }
    __syncthreads();
    for (int i = t * grid + me; i < all_downs() >> 4; i += 256 * grid) a.done[i] = 0;
    // The sum over the choices, the shared expert, the residual, and the norm of the next sublayer: 128 threads per row
    float* part = reinterpret_cast<float*>(buf + G::SUM) + 4 * (t >> 7);
    for (int r = 2 * me + (t >> 7); r < a.m; r += 2 * grid) {
        uint4 o[2][TOP + 1], z[2], v[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = 8 * (p + 128 * i);
#pragma unroll
            for (int k = 0; k <= TOP; ++k) o[i][k] = seen4(a.out + (i64(r) * 9 + k) * MH + c);
            z[i] = *reinterpret_cast<uint4 const*>(a.x + i64(r) * MH + c);
        }
        float f = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = 8 * (p + 128 * i);
            float y[8] = {};
#pragma unroll
            for (int k = 0; k < TOP; ++k) {
                y[0] += lo(o[i][k].x); y[1] += hi(o[i][k].x); y[2] += lo(o[i][k].y); y[3] += hi(o[i][k].y);
                y[4] += lo(o[i][k].z); y[5] += hi(o[i][k].z); y[6] += lo(o[i][k].w); y[7] += hi(o[i][k].w);
            }
            const uint4 q = o[i][TOP];
            auto add = [](float y0, float y1, u32 q, u32 z) { return pack2(lo(z) + bf(bf(y0) + lo(q)), hi(z) + bf(bf(y1) + hi(q))); };
            v[i] = make_uint4(add(y[0], y[1], q.x, z[i].x), add(y[2], y[3], q.y, z[i].y), add(y[4], y[5], q.z, z[i].z), add(y[6], y[7], q.w, z[i].w));
            f += sq8(v[i]);
            *reinterpret_cast<uint4*>(a.x + i64(r) * MH + c) = v[i];
        }
        f = shfl_sum<5>(f);
        if (lane == 0) part[p >> 5] = f;
        bar(1 + (t >> 7), 128);
        f = rsqrtf(((part[0] + part[1]) + (part[2] + part[3])) / float(MH) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = 8 * (p + 128 * i);
            *reinterpret_cast<uint4*>(a.h + i64(r) * MH + c) = norm8(v[i], *reinterpret_cast<uint4 const*>(a.wn + c), f);
        }
        bar(1 + (t >> 7), 128);
    }
}

template <int NT> int fire(ExpertArgs& a, int blocks, cudaStream_t s) {
    return launch(expert_kernel<Ring<NT>>, dim3(blocks), 256, Ring<NT>::BYTES, s, a);
}
}  // namespace g5

using namespace g5;
// ``x``: residual rows, ``wn``: norm weights of this sublayer, ``sq``: sums of squares of ``x`` over 64 channels, ``h``: normalized rows (out).
// ``cap``: rows per list item (32, 64 or 128; 32 only for a single row block). ``state`` [5] and ``arrived`` [blocks] are 0 at first.
extern "C" int g5_route(void const* x, void const* wn, void const* sq, void* h, void const* gate3, void* part, void const* bias, void* tid,
                        void* weight, void* use, void* arrived, void* items, void* list, void* state, void const* fixed, int cap, int blocks, void* stream) {
    if (blocks < 1 || blocks > 32 || (cap != 32 && cap != 64 && cap != 128) || (cap == 32 && blocks > 1)) return -1;
    RouteArgs a{};
    if (map3d(&a.w, gate3, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, MH, EXPERTS, 3, MH, MH * EXPERTS, 64)) return -2;
    a.x = static_cast<BF const*>(x); a.wn = static_cast<BF const*>(wn); a.sq = static_cast<float const*>(sq); a.h = static_cast<BF*>(h);
    a.part = static_cast<float*>(part); a.bias = static_cast<float const*>(bias); a.tid = static_cast<int*>(tid); a.weight = static_cast<float*>(weight);
    a.use = static_cast<u32*>(use); a.arrived = static_cast<int*>(arrived); a.items = static_cast<Item*>(items); a.list = static_cast<u16*>(list);
    a.state = static_cast<int*>(state); a.fixed = static_cast<int const*>(fixed); a.cap = cap;
    return launch(route_kernel, dim3(4, 4, blocks), 256, T_BYTES, static_cast<cudaStream_t>(stream), a);
}
// ``h``: normalized rows; on return those of the next sublayer (norm weights ``wn``). ``x`` += the layer's output. ``max_items``: items that fit
// into ``act``; ``done`` [max_items] is 0 at first. The blocks wait for each other, so ``blocks`` must fit on the GPU together.
extern "C" int g5_experts(void* h, void* x, void const* wn, void const* up, void const* sup, void const* down, void const* sdown, void const* items,
                          void const* list, void* state, void* done, void* act, void* out, void const* tid, void const* weight, int rows, int cap,
                          int max_items, int blocks, void* stream) {
    if (blocks > sm_count()) return -3;
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    ExpertArgs a{};
    if (map3d(&a.up, up, T, 2, MH, 2 * FFN, EXPERTS, MH, i64(MH) * 2 * FFN, 64) || map3d(&a.sup, sup, T, 2, MH, 2 * FFN, 1, MH, i64(MH) * 2 * FFN, 64) ||
        map3d(&a.down, down, T, 2, FFN, MH, EXPERTS, FFN, i64(FFN) * MH, 64) || map3d(&a.sdown, sdown, T, 2, FFN, MH, 1, FFN, i64(FFN) * MH, 64) ||
        map2d(&a.row, h, T, 2, MH, rows, MH, 1) || map2d(&a.rows, h, T, 2, MH, rows, MH, 32) || map2d(&a.acts, act, T, 2, FFN, i64(max_items) * cap, FFN, 32))
        return -2;
    a.items = static_cast<Item const*>(items); a.list = static_cast<u16 const*>(list); a.state = static_cast<int*>(state); a.done = static_cast<int*>(done);
    a.act = static_cast<BF*>(act); a.out = static_cast<BF*>(out); a.tid = static_cast<int const*>(tid); a.weight = static_cast<float const*>(weight);
    a.x = static_cast<BF*>(x); a.h = static_cast<BF*>(h); a.wn = static_cast<BF const*>(wn); a.m = rows;
    const auto s = static_cast<cudaStream_t>(stream);
    return cap == 32 ? fire<1>(a, blocks, s) : cap == 64 ? fire<2>(a, blocks, s) : cap == 128 ? fire<4>(a, blocks, s) : -1;
}
