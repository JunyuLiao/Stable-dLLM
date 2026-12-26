// SPDX-License-Identifier: Apache-2.0
// Dense linear layers for decode steps with few rows (32 to a few hundred) and wide weights:
//     Y[M, N] = X[M, K] W[N, K]^T        BF16 in and out, FP32 accumulation.
//
// With few rows the time is spent reading W from HBM; with a few hundred rows it is spent moving tiles from L2 to the SMs
// (about 9 TB/s in total) and multiplying. Persistent blocks stream both operands, 64 values of K per stage, and work units
// are dealt cyclically, so the load pipeline never drains between units. ``Cut`` says how a product is divided: a block
// computes NWG * RW rows x CH * 64 weight lines, and CL neighbouring blocks either compute different rows with the same weight
// tile, which they read once and send to each other (TMA multicast), or (KC > 1) the same rows and lines over different parts of
// K, which puts more SMs to work when there are few output tiles. With KC > 1 an output is the sum of partial sums over K in a
// fixed order; otherwise it is one sum in steps of 16 values. So a row's result depends on the cut, i.e. on the number of rows
// in the pass, in its last bits only.
//
// RMS norm of X without a launch of its own: the norm's weights are multiplied into W beforehand, and the epilogue multiplies
// a row by rsqrt(mean(x^2) + eps), taken from the sums of squares that the kernel that wrote X has left (``sum``).
//
// Epilogues (no extra launch):  0 store Y;  1 Y = R + Y (residual);  2 SwiGLU: Y = silu(X G^T) * (X U^T) with W = [G; U];
//     3 LM head: per slice of the vocabulary and row only the three largest logits and the sum of exponentials are written;
//     4, 5 queries, keys and values: RMS norm, rotary embedding (all / the first 64 dimensions), then the queries of the pass
//     and the K, V and FP8 rows of the cache.
#include "g5.cuh"

namespace g5 {
struct alignas(64) GemmArgs {
    CUtensorMap w, x;
    BF* y;
    BF const* res;
    float const* sum;               // [m][k64] sums of squares of 64 channels of X, or null: X is used as it is
    float* sq;                      // mode 1: sums of squares of 64 output channels [m][n / 64], or null
    i64 ldy, ldr;
    int m, n, k64;                  // rows, output channels, K / 64
    int stack, units;               // row tiles, work units (row tiles x channel tiles) of the clusters
    // modes 4 and 5
    BF const *wq, *wk, *cs;         // norm weights [128]; [position][2][pairs] cos, sin
    BF *q, *k, *v;                  // [row block * nkv][4][32][128]; caches [slot * nkv][cap][128]
    u8* k8;                         // FP8 copy [slot * nkv][cap8][128] or null
    float const* chan;              // [slot * nkv][128] channel scales
    RowBlock const* rb;
    i64 ldkv, ldk8;
    int nh, nkv, head;              // ``head``: first head of W (0, or nh when only keys and values are computed)
};

// Norm factors of ROWS rows from row ``r`` on (1 without a norm), by a warpgroup. All loads are in flight together.
template <int ROWS> G5D void norm_factors(GemmArgs const& a, int r, float* fac) {
    const int tt = threadIdx.x & 127, row = tt >> 4, c = 4 * (tt & 15);
    const float share = 1.f / float(64 * a.k64);                                   // (exact: K is a power of two where a norm is used)
    float4 p[ROWS / 8];
#pragma unroll
    for (int j = 0; j < ROWS / 8; ++j)
        p[j] = a.sum && c < a.k64 ? *reinterpret_cast<float4 const*>(a.sum + i64(min(r + row + 8 * j, a.m - 1)) * a.k64 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int j = 0; j < ROWS / 8; ++j) {
        const float f = rsqrt(shfl_sum<4>((p[j].x + p[j].y) + (p[j].z + p[j].w)) * share + 1e-6f);
        if (!(tt & 15)) fac[row + 8 * j] = a.sum ? f : 1.f;
    }
}

// ------------------------------------------------------------------------------------------------ LM head epilogue
// A BF16 logit and its place in the slice as one integer that sorts by larger logit, then lower place.
constexpr u32 NO_LOGIT = 0x007f0000u;                                              // -infinity at the last place
G5D u32 logit_key(u32 bits, int place) {
    if (bits == 0x8000u) bits = 0;                                                 // -0 = 0
    return (bits & 0x8000u ? ~bits << 16 : (bits | 0x8000u) << 16) | u32(0xffff - place);
}
G5D float key_logit(u32 key) { return __uint_as_float(key & 0x80000000u ? key & 0x7fff0000u : ~key & 0xffff0000u); }
G5D void push(u32 (&k)[3], u32 x) {                                                // the three largest keys
    const u32 a = max(k[0], x), y = min(k[0], x), b = max(k[1], y), z = min(k[1], y);
    k[0] = a; k[1] = b; k[2] = max(k[2], z);
}
// Joins the keys and sums (relative to ``k[0]``) of 2, 4 ... ``lanes`` neighbouring lanes.
G5D void join(u32 (&k)[3], float& z, int lanes) {
    const float mine = key_logit(k[0]);
    for (int d = 1; d < lanes; d <<= 1) {
        const u32 x = shx(k[0], d), y = shx(k[1], d), w = shx(k[2], d);
        push(k, x); push(k, y); push(k, w);
    }
    z = mine > -INFINITY ? z * expf(mine - key_logit(k[0])) : 0.f;
    for (int d = 1; d < lanes; d <<= 1) z += __shfl_xor_sync(0xffffffff, z, d);
}
G5D Slice slice_of(u32 const (&k)[3], float z, int c) {                            // ``c``: first token of the slice
    Slice y;
    y.z = z; y.spare = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) { y.v[i] = key_logit(k[i]); y.id[i] = k[i] <= (NO_LOGIT | 0xffff) ? INT32_MAX : c + int(0xffff - (k[i] & 0xffff)); }
    return y;
}

// ------------------------------------------------------------------------------------------------ q / k / v epilogue
// What the epilogue needs from global memory, for the BLOCKS row blocks that a block's rows belong to. A warp of the producer copies it into shared
// memory while the product runs: read row by row, each with its own wait for memory, it took up to 9 us per launch.
template <int BLOCKS_, int PAIRS_> struct HeadData {
    static constexpr int BLOCKS = BLOCKS_, PAIRS = PAIRS_;
    char turn[BLOCKS][32][2][2 * PAIRS];                                           // cos and sin of the rows' positions, BF16
    float chan[BLOCKS][128];                                                       // FP8 scales of the channels
    uint4 norm[16];                                                                // norm weights
    int4 at[BLOCKS];                                                               // slot * nkv + head, position of the first row, FP8 copy wanted
};
G5D int head_kind(GemmArgs const& a, int h) { return h < a.nh ? 0 : h < a.nh + a.nkv ? 1 : 2; }        // queries, keys, values
template <class H> G5D void read_head(GemmArgs const& a, H* y, u64* ready, int h, int r, int j) {       // row block ``j`` of those from row ``r`` on
    const int kind = head_kind(a, h);
    const int4 rb = *reinterpret_cast<int4 const*>(a.rb + min((r >> 5) + j, (a.m >> 5) - 1));       // slot, start, len, flags
    const int kv = rb.x * a.nkv + ((h - a.nh) & (a.nkv - 1));
    const bool fp8 = kind == 1 && a.k8 && (rb.w & RB_STORE8);
    y->at[j] = make_int4(kv, rb.y, fp8, 0);
    if (kind == 2) { mbar_arrive(ready); return; }
    mbar_expect(ready, sizeof(y->turn[j]) + (fp8 ? sizeof(y->chan[j]) : 0) + (j ? 0 : sizeof(y->norm)));
    bulk(y->turn[j], a.cs + i64(rb.y) * 2 * H::PAIRS, sizeof(y->turn[j]), ready);
    if (fp8) bulk(y->chan[j], a.chan + i64(kv) * 128, sizeof(y->chan[j]), ready);
    if (j == 0) bulk(y->norm, kind ? a.wk : a.wq, sizeof(y->norm), ready);
}
G5D u32 rot2(u32 y, u32 z, u32 c, u32 s, bool first) {                              // z = partner half; BF16 after every operation
    const u32 p = pack2(lo(y) * lo(c), hi(y) * hi(c)), q = pack2(lo(z) * lo(s), hi(z) * hi(s));
    return first ? pack2(lo(p) - lo(q), hi(p) - hi(q)) : pack2(lo(p) + lo(q), hi(p) + hi(q));
}

// ``rows`` rows of head ``h`` from row ``r`` on, by a warpgroup; ``z``: their 128 channels. A thread takes 8 channels of every eighth row.
template <class H> G5D void qkv_rows(GemmArgs const& a, H const& y, int h, int top, int r, int rows, u16 const* z, int t) {      // ``top``: first row block of ``y``
    constexpr int PAIRS = H::PAIRS;
    const int c = t & 15, pc = c & (PAIRS / 8 - 1), kind = head_kind(a, h);
    const bool turn = c < PAIRS / 4, first = (c & (PAIRS / 8)) == 0;
    const uint4 w = y.norm[c];
#pragma unroll 1
    for (int i = 2 * (t >> 5) + ((t & 31) >> 4); i < rows; i += 8) {
        if (r + i >= a.m) break;                                                   // whole row blocks only
        const int j = ((r + i) >> 5) - top, row = (r + i) & 31;
        const int4 cache = y.at[j];
        const i64 at = i64(cache.x) * a.ldkv + (cache.y + row) * 128 + 8 * c;
        uint4 x = reinterpret_cast<uint4 const*>(z)[i * 16 + c];
        if (kind == 2) {
            *reinterpret_cast<uint4*>(a.v + at) = x;
            continue;
        }
        x = norm8(x, w, rsqrt(shfl_sum<4>(sq8(x)) / 128.f + 1e-6f));
        const uint4 p = make_uint4(shx(x.x, PAIRS / 8), shx(x.y, PAIRS / 8), shx(x.z, PAIRS / 8), shx(x.w, PAIRS / 8));
        if (turn) {
            const uint4 co = reinterpret_cast<uint4 const*>(y.turn[j][row][0])[pc], si = reinterpret_cast<uint4 const*>(y.turn[j][row][1])[pc];
            x = make_uint4(rot2(x.x, p.x, co.x, si.x, first), rot2(x.y, p.y, co.y, si.y, first),
                           rot2(x.z, p.z, co.z, si.z, first), rot2(x.w, p.w, co.w, si.w, first));
        }
        if (kind == 0) {
            *reinterpret_cast<uint4*>(a.q + ((i64((r + i) >> 5) * a.nkv + (h >> 2)) * 128 + (h & 3) * 32 + row) * 128 + 8 * c) = x;
            continue;
        }
        *reinterpret_cast<uint4*>(a.k + at) = x;
        if (!cache.z) continue;
        const u32 b[4] = {x.x, x.y, x.z, x.w};
        float const* scale = y.chan[j] + 8 * c;
        u32 e[2] = {0, 0};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 g = make_float2(fminf(fmaxf(lo(b[k]) / scale[2 * k], -448.f), 448.f), fminf(fmaxf(hi(b[k]) / scale[2 * k + 1], -448.f), 448.f));
            e[k >> 1] |= u32(__nv_cvt_float2_to_fp8x2(g, __NV_SATFINITE, __NV_E4M3)) << (16 * (k & 1));
        }
        *reinterpret_cast<uint2*>(a.k8 + i64(cache.x) * a.ldk8 + (cache.y + row) * 128 + 8 * c) = make_uint2(e[0], e[1]);
    }
}

// ------------------------------------------------------------------------------------------------ the product
G5D uint4 add_rows(uint4 o, uint4 x) {                                             // BF16 sum of 8 channels
    return make_uint4(pack2(lo(o.x) + lo(x.x), hi(o.x) + hi(x.x)), pack2(lo(o.y) + lo(x.y), hi(o.y) + hi(x.y)),
                      pack2(lo(o.z) + lo(x.z), hi(o.z) + hi(x.z)), pack2(lo(o.w) + lo(x.w), hi(o.w) + hi(x.w)));
}
template <int RW_, int NWG_, int CH_, int CL_, int KC_ = 1, int MORE_ = 0> struct Cut {      // MORE: shared memory for an epilogue
    static constexpr int RW = RW_, NWG = NWG_, CH = CH_, CL = CL_, KC = KC_;
    static constexpr int SH = CL / KC, R = RW / KC;                                // blocks that share weight tiles; rows a warpgroup finishes
    static constexpr int ROWS = NWG * RW, OUT = RW * 128;                          // rows of a block; bytes: outputs that a warpgroup stages
    static constexpr int W = 64 * 128, X = RW * 128, STAGE = CH * W + NWG * X, SUMS = KC > 1 ? CH * 256 * RW : 0;       // SUMS: partial sums
    static constexpr int MORE = MORE_, FIT = (SMEM_MAX - NWG * OUT - SUMS - MORE - 2048) / STAGE, ST = FIT < 16 ? FIT : 16;
    static constexpr int TRADE = ST * STAGE + NWG * OUT, BAR = TRADE + SUMS;
    static constexpr int FAC = BAR + 2 * ST * 8, GOT = FAC + NWG * RW * 4, OWN = (GOT + 24 + 15) & ~15, BYTES = OWN + MORE;      // FAC: norm factor of every row
    static constexpr int PART = CH * 64 / SH;                                      // weight lines a block loads per stage ...
    static constexpr int LINES = PART < 64 ? PART : 64, NW = PART / LINES;         // ... in NW loads of LINES lines
    static_assert(LINES >= 32 && ST >= 3 && (KC == 1 || (KC == CL && NWG == 1)));
    // Modes 4 and 5: the same cut with room for the data of the head epilogue
    template <int PAIRS> using Head = HeadData<(NWG * R + 31) / 32, PAIRS>;
    template <int PAIRS> using WithHead = Cut<RW, NWG, CH, CL, KC, int(sizeof(Head<PAIRS>))>;
};

// KC > 1: every block of the cluster has summed its part of K for all rows. Each finishes R of them: it sends every block (itself too)
// the sums of that block's rows and adds up what it gets, in the order of K.
template <class G> G5D void collect(float const (&A)[G::CH * G::RW / 2], float (&S)[G::CH * G::R / 2], float4* area, u64* got, int rank, int tt) {
    constexpr int V = G::R / 8, N = G::RW / 2;                                     // groups of 8 rows per block; registers per instruction
    auto at = [&](int from, int j, int v) { return area + ((from * G::CH + j) * V + v) * 128 + tt; };
#pragma unroll
    for (int to = 0; to < G::KC; ++to) {
#pragma unroll
        for (int i = 0; i < G::CH * V; ++i) {
            float const* x = A + (i / V) * N + 4 * (V * to + i % V);
            store_at(at(rank, i / V, i % V), to, make_float4(x[0], x[1], x[2], x[3]));
        }
        __syncwarp();
        if ((tt & 31) == 0) mbar_sent(got, to);
    }
    mbar_received(got, 0);
#pragma unroll
    for (int i = 0; i < G::CH * V; ++i) {
        float4 y = *at(0, i / V, i % V);
#pragma unroll
        for (int from = 1; from < G::KC; ++from) {
            const float4 x = *at(from, i / V, i % V);
            y = make_float4(y.x + x.x, y.y + x.y, y.z + x.z, y.w + x.w);
        }
        S[4 * i] = y.x; S[4 * i + 1] = y.y; S[4 * i + 2] = y.z; S[4 * i + 3] = y.w;
    }
}

template <class G, int MODE>
__global__ void __launch_bounds__((G::NWG + 1) * 128, 1) gemm_kernel(const __grid_constant__ GemmArgs a) {
    constexpr int RW = G::RW, NWG = G::NWG, ST = G::ST, CH = G::CH, CL = G::CL, KC = G::KC, SH = G::SH, R = G::R;
    constexpr int OUTS = MODE == 2 ? 64 : 64 * CH;                                 // output channels of a block's tile
    constexpr int WORDS = OUTS * R / 256;                                          // pairs of outputs per thread
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + G::BAR), *empty = full + ST, *got = reinterpret_cast<u64*>(buf + G::GOT), *ready = got + 1, *done = got + 2;
    using Head = typename G::template Head<MODE == 4 ? 64 : 32>;                   // modes 4, 5: ``ready`` when loaded, ``done`` after its use
    Head* head = reinterpret_cast<Head*>(buf + G::OWN);
    const int t = threadIdx.x, wg = t >> 7, rank = blockIdx.x % CL, mate = SH > 1 ? rank : 0;
    auto slices = [&] { return KC > 1 ? a.k64 / KC : a.k64; };                     // the block's part of K, in steps of 64 ...
    auto from = [&](int ks) { return KC > 1 ? rank * slices() + ks : ks; };        // ... and where it starts
    const int first = blockIdx.x / CL, clusters = gridDim.x / CL;
    auto chan0 = [&](int u) { return (u / a.stack) * OUTS; };
    auto row0 = [&](int u) { return ((u % a.stack) * SH + mate) * G::ROWS; };
    if (t == NWG * 128) {
        for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 4 * NWG * SH); }
        if (KC > 1) mbar_init(got, 4 * KC);
        if (MODE >= 4) { mbar_init(ready, Head::BLOCKS); mbar_init(done, 4 * NWG); }
        if (CL > 1) init_fence();
    }
    __syncthreads();
    if (CL > 1) cluster_sync();
    int s = 0;
    u32 ph = 0;
    auto next = [&] { if (++s == ST) { s = 0; ph ^= 1; } };
    if (wg == NWG) {                                                             // producer: one thread issues the loads
        if (NWG == 2) regs_dec<24>();
        if (t == NWG * 128) {
            auto weights = [&](int st, int c, int ks) {
                mbar_expect(full + st, G::STAGE);
#pragma unroll
                for (int i = 0; i < G::NW; ++i) {
                    const int j = (mate * G::NW + i) * G::LINES;                 // line of the tile
                    const int row = MODE == 2 ? c + j % OUTS + (j / OUTS) * a.n : c + j;
                    char* d = buf + st * G::STAGE + j * 128;
                    if (SH == 1) tma2(&a.w, d, full + st, from(ks) * 64, row);
                    else tma2_cast(&a.w, d, full + st, ks * 64, row, u16((1 << CL) - 1));
                }
            };
            auto inputs = [&](int st, int r, int ks) {
#pragma unroll
                for (int g = 0; g < NWG; ++g) tma2(&a.x, buf + st * G::STAGE + CH * G::W + g * G::X, full + st, from(ks) * 64, r + g * RW);
            };
            // the weights of the first stages can be on their way while the kernel before this one still computes ``x``
            const int early = min(slices(), ST);
            for (int ks = 0; ks < early; ++ks) weights(ks, chan0(first), ks);
            in_order();
            for (int u = first; u < a.units; u += clusters) {
                const int c = chan0(u), r = row0(u);
                for (int ks = 0; ks < slices(); ++ks) {
                    if (u != first || ks >= early) {
                        mbar_wait(empty + s, ph ^ 1);
                        weights(s, c, ks);
                    }
                    inputs(s, r, ks);
                    next();
                }
            }
        }
        if (const int j = t - (NWG * 128 + 32); MODE >= 4 && j >= 0 && j < Head::BLOCKS) {      // the second warp, a lane per row block
            dep_wait();
            u32 k = 0;
            for (int u = first; u < a.units; u += clusters, ++k) {
                if (k) mbar_wait(done, (k - 1) & 1);
                read_head(a, head, ready, a.head + (chan0(u) >> 7), row0(u) + (KC > 1 ? rank * R : 0), j);
            }
        }
        if (CL > 1) cluster_sync();                                              // nobody leaves while a peer may still send
        return;
    }
    if (NWG == 2) regs_inc<240>();
    const int tt = t & 127, lane = tt & 31, w = tt >> 5, t0 = lane & 3, t1 = lane >> 2;
    u16* z = reinterpret_cast<u16*>(buf + ST * G::STAGE + wg * G::OUT);            // [RW][64] output staging
    float* fac = reinterpret_cast<float*>(buf + G::FAC) + wg * RW;                 // [RW] norm factors
    int known = -1, unit = 0;                                                      // their first row; units done
    dep_wait();
    auto release = [&](int x) {
        if (lane) return;
        mbar_arrive(empty + x);
#pragma unroll
        for (int i = 1; i < SH; ++i) mbar_arrive_at(empty + x, (rank + i) % CL);
    };
    for (int u = first; u < a.units; u += clusters) {
        const int c = chan0(u), r = row0(u) + (KC > 1 ? rank * R : wg * RW);
        if (known < 0 || (a.sum && known != r)) {
            norm_factors<R>(a, r, fac);
            bar(1 + wg, 128);
            known = r;
        }
        // What the epilogue reads from global memory: before the product where the registers allow it, otherwise after it
        constexpr int COLS = 64, PASSES = OUTS / COLS, UNITS = COLS / 8;           // channels per pass; 8 per unit of 16 bytes
        constexpr int MINE = (R * UNITS + 127) / 128;                              // units of a thread per pass (of half the threads if R is 8)
        uint4 old[MODE == 1 ? PASSES * MINE : 1];                                   // mode 1: the residual
        auto place = [&](int g, int i) { return make_int2(r + 16 * i + (tt >> 3), c + g * COLS + 8 * (tt & 7)); };      // row and channel of a unit
        auto inside = [&](int2 x) { return x.x < a.m && x.y < a.n && (R > 8 || tt < R * UNITS); };
        auto read = [&] {
            if constexpr (MODE == 1)
#pragma unroll
                for (int g = 0; g < PASSES; ++g)
#pragma unroll
                    for (int i = 0; i < MINE; ++i)
                        if (inside(place(g, i))) old[g * MINE + i] = *reinterpret_cast<uint4 const*>(a.res + i64(place(g, i).x) * a.ldr + place(g, i).y);
        };
        if (R <= 64) read();
        float A[CH * (RW / 2)];
        auto step = [&](bool fresh) {                                               // one 64-wide slice of K
            mbar_wait(full + s, ph);
            const u32 b = sp(buf) + s * G::STAGE;
            const u64 dx = desc(b + CH * G::W + wg * G::X);
            wg_fence();
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int j = 0; j < CH; ++j)
                    mma_ss<RW>(desc(b + j * G::W) + 2 * q, dx + 2 * q, reinterpret_cast<float(&)[RW / 2]>(A[j * (RW / 2)]), !fresh || q);
            wg_commit();
        };
        pin(A);
        step(true);
        int prev = s;
        next();
        for (int ks = 1; ks < slices(); ++ks) {
            step(false);
            wg_wait<1>();
            release(prev);
            prev = s;
            next();
        }
        wg_wait<0>();
        pin(A);
        release(prev);
        // Register pair i holds two neighbouring outputs: rows 8 (i / 2) + 2 t0 + {0, 1} of one channel
        u32 P[WORDS];                                                              // rounded right away
        auto finish = [&](auto const& S) {
#pragma unroll
            for (int i = 0; i < WORDS; ++i) {
                const float2 f = reinterpret_cast<float2*>(fac)[4 * ((i % (R / 4)) >> 1) + t0];
                P[i] = pack2(S[2 * i] * f.x, S[2 * i + 1] * f.y);
                if constexpr (MODE == 2) P[i] = swiglu(P[i], pack2(S[2 * (i + WORDS)] * f.x, S[2 * (i + WORDS) + 1] * f.y));
            }
        };
        if constexpr (KC > 1) {
            float S[CH * R / 2];
            collect<G>(A, S, reinterpret_cast<float4*>(buf + G::TRADE), got, rank, tt);
            finish(S);
        } else {
            finish(A);
        }
        if (R > 64) read();
        if constexpr (MODE >= 4) {                                                 // all 128 channels of as many rows as fit
            constexpr int AT_ONCE = KC > 1 ? R : R / 2, N = AT_ONCE / 4;
            mbar_wait(ready, unit++ & 1);
#pragma unroll 1
            for (int from = 0; from < R; from += AT_ONCE) {
#pragma unroll
                for (int i = 0; i < 2 * N; ++i) {                                  // the pairs of outputs of the first or the last 64 channels
                    const int k = i % N, row = 8 * (k >> 1) + 2 * t0, ch = (i / N) * 64 + 16 * w + 8 * (k & 1) + t1;
                    const u32 p = P[(i / N) * (R / 4) + k];
                    z[row * 128 + ch] = u16(p);
                    z[row * 128 + 128 + ch] = u16(p >> 16);
                    if (AT_ONCE < R) P[(i / N) * (R / 4) + k] = P[(i / N) * (R / 4) + k + (AT_ONCE < R ? N : 0)];        // the next rows move up
                }
                bar(1 + wg, 128);
                qkv_rows(a, *head, a.head + (c >> 7), (r - (KC > 1 ? 0 : wg * RW)) >> 5, r + from, AT_ONCE, z, tt);
                bar(1 + wg, 128);
            }
            if (lane == 0) mbar_arrive(done);
            continue;
        }
        u32 best[3] = {NO_LOGIT, NO_LOGIT, NO_LOGIT};                              // mode 3
        float z0 = 0.f;
#pragma unroll
        for (int g = 0; g < PASSES; ++g) {
#pragma unroll
            for (int i = 0; i < WORDS / PASSES; ++i) {
                const u32 p = P[g * (WORDS / PASSES) + i];
                const int row = 8 * (i >> 1) + 2 * t0, ch = 16 * w + 8 * (i & 1) + t1;
                z[row * COLS + ch] = u16(p);
                z[row * COLS + COLS + ch] = u16(p >> 16);
            }
            bar(1 + wg, 128);
            if constexpr (MODE == 3) {                                      // ``PER`` neighbouring threads share a row
                constexpr int PER = 128 / RW, EACH = COLS / PER;
                const int row = tt / PER, col = tt % PER * EACH;
                const float old = key_logit(best[0]);
                float v[EACH];
#pragma unroll
                for (int i = 0; i < EACH; ++i) {
                    const u32 x = z[row * COLS + col + i];
                    push(best, logit_key(x, g * COLS + col + i));
                    v[i] = lo(x);
                }
                const float m = key_logit(best[0]);
                float e = 0.f;
#pragma unroll
                for (int i = 0; i < EACH; ++i) e += ex2((v[i] - m) * LOG2E);
                z0 = g ? z0 * expf(old - m) + e : e;
                if (g == PASSES - 1) {
                    join(best, z0, PER);
                    if (tt % PER == 0 && r + row < a.m && c < a.n) reinterpret_cast<Slice*>(a.y)[i64(c >> 7) * a.m + r + row] = slice_of(best, z0, c);
                }
            } else {
#pragma unroll
                for (int i = 0; i < MINE; ++i) {
                    const int2 at = place(g, i);
                    if (!inside(at)) continue;
                    uint4 o = reinterpret_cast<uint4 const*>(z)[128 * i + tt];
                    if constexpr (MODE == 1) {
                        o = add_rows(o, old[g * MINE + i]);
                        if (a.sq) {                                                // for the norm of the next sublayer
                            const float f = shfl_sum<3>(sq8(o));
                            if (!(tt & 7)) a.sq[i64(at.x) * (a.n >> 6) + (at.y >> 6)] = f;
                        }
                    }
                    *reinterpret_cast<uint4*>(a.y + i64(at.x) * a.ldy + at.y) = o;
                }
            }
            bar(1 + wg, 128);
        }
    }
    if (CL > 1) cluster_sync();
}

template <class G, int MODE> int fire(GemmArgs& a, void const* w, void const* x, int k, int lines, i64 ldx, int blocks, cudaStream_t s) {
    const int rows = G::ROWS * G::SH, outs = MODE == 2 ? 64 : 64 * G::CH;
    a.stack = (a.m + rows - 1) / rows;
    a.units = a.stack * ((a.n + outs - 1) / outs);
    if (map2d(&a.w, w, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, k, lines, k, G::LINES)) return -2;
    if (map2d(&a.x, x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, k, a.m, ldx, G::RW)) return -2;
    const auto fn = gemm_kernel<G, MODE>;
    static const int most = max_clusters(fn, G::CL, (G::NWG + 1) * 128, G::BYTES);
    int n = blocks / G::CL;
    if (G::CL > 1 && most < n) n = most;
    if (G::KC > 1 && (a.units > n || a.k64 % G::KC)) return -1;                    // one output tile per cluster
    return launch_in(Place{G::CL, true}, fn, dim3(G::CL * (a.units < n ? a.units : n)), (G::NWG + 1) * 128, G::BYTES, s, a);
}
template <class G> int run(GemmArgs& a, int mode, void const* w, void const* x, int k, int lines, i64 ldx, int blocks, cudaStream_t s) {
    if (mode == 0) return fire<G, 0>(a, w, x, k, lines, ldx, blocks, s);
    if (mode == 1) return fire<G, 1>(a, w, x, k, lines, ldx, blocks, s);
    if constexpr (G::CH == 2 && G::KC == 1) {
        if (mode == 2) return fire<G, 2>(a, w, x, k, lines, ldx, blocks, s);
    }
    if constexpr (G::CH == 2 && G::KC == 1) {
        if (mode == 3) return fire<G, 3>(a, w, x, k, lines, ldx, blocks, s);
    }
    if constexpr (G::CH == 2 && G::RW <= 64) {
        if (mode == 4) return fire<typename G::template WithHead<64>, 4>(a, w, x, k, lines, ldx, blocks, s);
        if (mode == 5) return fire<typename G::template WithHead<32>, 5>(a, w, x, k, lines, ldx, blocks, s);
    }
    return -1;
}
// The cuts, and where each one is the fastest in whole decode passes (measured on an H100 at 1755 MHz)
constexpr int SPLIT = 10;                                                          // from here on K is split over the blocks of a cluster
inline int cut_of(int mode, int m, int n) {
    static const int fastest[6][5] = {                                             // up to 32, 64, 128, 256 rows, more
        {1, 1, 1, 3, 4}, {10, 13, 5, 6, 8},                                        // store, residual: up to 2048 channels, more
        {2, 2, 6, 8, 9}, {2, 4, 7, 9, 9},                                          // SwiGLU; LM head
        {12, 11, 14, 4, 7}, {11, 2, 6, 7, 7}};                                     // q / k / v: up to 3072 channels, more
    return fastest[mode < 2 ? n > 2048 : mode < 4 ? mode : 4 + (n > 3072)][m <= 32 ? 0 : m <= 64 ? 1 : m <= 128 ? 2 : m <= 256 ? 3 : 4];
}
template <class F> int with_cut(int cut, F const& f) {
    switch (cut) {                                                                 // rows x channels of a block
        case 1: return f(Cut<32, 1, 1, 1>{});                                      // 32 x 64
        case 2: return f(Cut<32, 1, 2, 1>{});                                      // 32 x 128
        case 3: return f(Cut<64, 1, 1, 1>{});                                      // 64 x 64
        case 4: return f(Cut<64, 1, 2, 1>{});                                      // 64 x 128
        case 5: return f(Cut<64, 1, 1, 2>{});                                      // 64 x 64, pairs share weights
        case 6: return f(Cut<64, 1, 2, 2>{});                                      // 64 x 128, pairs
        case 7: return f(Cut<64, 2, 2, 1>{});                                      // 128 x 128
        case 8: return f(Cut<64, 2, 2, 2>{});                                      // 128 x 128, pairs
        case 9: return f(Cut<128, 2, 2, 1>{});                                     // 256 x 128
        case 10: return f(Cut<32, 1, 1, 2, 2>{});                                  // 32 x 64, K split over a pair of blocks
        case 11: return f(Cut<32, 1, 2, 2, 2>{});                                  // 32 x 128, pairs
        case 12: return f(Cut<32, 1, 2, 4, 4>{});                                  // 32 x 128, four blocks
        case 13: return f(Cut<64, 1, 1, 2, 2>{});                                  // 64 x 64, pairs
        case 14: return f(Cut<64, 1, 2, 2, 2>{});                                  // 64 x 128, pairs
    }
    return -1;
}
int product(GemmArgs& a, int cut, int mode, void const* w, void const* x, int k, int lines, i64 ldx, int blocks, void* stream) {
    auto go = [&](int c) { return with_cut(c, [&](auto g) { return run<decltype(g)>(a, mode, w, x, k, lines, ldx, blocks, static_cast<cudaStream_t>(stream)); }); };
    if (cut) return go(cut);
    const int best = cut_of(mode, a.m, a.n), rc = go(best);
    static const int whole[5] = {1, 2, 2, 3, 4};                                   // the same tiles without the split, for products with too many of them
    return rc == -1 && best >= SPLIT ? go(whole[best - SPLIT]) : rc;
}
}  // namespace g5

// ``n`` = output channels (SwiGLU: FFN width, with W holding the gate rows then the up rows). ``sum``: ``x`` is not normalized yet
// and W contains the norm's weights. ``cut`` 0 = the fastest one.
using g5::i64;
extern "C" int g5_gemm(int mode, void const* x, void const* sum, void const* w, void* y, void const* res, void* sq, int m, int n, int k, i64 ldx,
                       i64 ldy, i64 ldr, int blocks, int cut, void* stream) {
    using namespace g5;
    if (k % 64 || n % 128 || mode < 0 || mode > 3 || (mode == 1 && !res)) return -1;
    GemmArgs a{};
    a.y = static_cast<BF*>(y);
    a.res = static_cast<BF const*>(res);
    a.sum = static_cast<float const*>(sum);
    a.sq = static_cast<float*>(sq);
    a.ldy = ldy; a.ldr = ldr; a.m = m; a.n = n; a.k64 = k / 64;
    return product(a, cut, mode, w, x, k, mode == 2 ? 2 * n : n, ldx, blocks, stream);
}
// Queries, keys and values of ``rows`` row blocks. ``w``: [nh + 2 nkv heads][128][k]; ``only`` = 2: keys and values.
extern "C" int g5_qkv(void const* x, void const* sum, void const* w, void const* wq, void const* wk, void const* cs, void* q, void* k, void* v, void* k8,
                      void const* chan, void const* rb, int rows, int width, i64 cap, i64 cap8, int nh, int nkv, int pairs, int only,
                      int blocks, int cut, void* stream) {
    using namespace g5;
    if (width % 64 || (pairs != 64 && pairs != 32)) return -1;
    GemmArgs a{};
    a.sum = static_cast<float const*>(sum);
    a.head = only == 2 ? nh : 0;
    a.m = rows * 32; a.n = (nh + 2 * nkv - a.head) * 128; a.k64 = width / 64;
    a.wq = static_cast<BF const*>(wq); a.wk = static_cast<BF const*>(wk); a.cs = static_cast<BF const*>(cs);
    a.q = static_cast<BF*>(q); a.k = static_cast<BF*>(k); a.v = static_cast<BF*>(v); a.k8 = static_cast<u8*>(k8);
    a.chan = static_cast<float const*>(chan); a.rb = static_cast<RowBlock const*>(rb);
    a.ldkv = cap * 128; a.ldk8 = cap8 * 128; a.nh = nh; a.nkv = nkv;
    return product(a, cut, pairs == 64 ? 4 : 5, static_cast<BF const*>(w) + i64(a.head) * 128 * width, x, width, a.n, width, blocks, stream);
}
