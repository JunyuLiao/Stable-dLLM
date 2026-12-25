// SPDX-License-Identifier: Apache-2.0
// Dense linear layers for decode steps with few rows (32 to a few hundred) and wide weights:
//     Y[M, N] = X[M, K] W[N, K]^T        BF16 in and out, FP32 accumulation.
//
// With few rows the time is spent reading W from HBM; with a few hundred rows it is spent moving tiles from L2 to the SMs
// (about 9 TB/s in total) and multiplying. Persistent blocks stream both operands, 64 values of K per stage, and work units
// are dealt cyclically, so the load pipeline never drains between units. ``Cut`` says how a product is divided: a block
// computes NWG * RW rows x CH * 64 weight lines (a WGMMA instruction covers 64 lines and RW rows), and CL neighbouring blocks
// compute different rows with the same weight tile, which they read once and send to each other (TMA multicast).
// Every output element is one fixed sum over K in steps of 16, whatever the cut is, so a row's result does not depend on
// the batch it runs in.
//
// Epilogues (no extra launch):  0 store Y;  1 Y = R + Y (residual);  2 SwiGLU: Y = silu(X G^T) * (X U^T) with W = [G; U];
//     3 LM head: per 128-token slice and row only the three largest logits and the sum of exponentials are written;
//     4, 5 queries, keys and values: RMS norm, rotary embedding (all / the first 64 dimensions), then the queries of the pass
//     and the K, V and FP8 rows of the cache.
#include "g5.cuh"

namespace g5 {
struct alignas(64) GemmArgs {
    CUtensorMap w, x;
    BF* y;
    BF const* res;
    i64 ldy, ldr;
    int m, n, k64;                  // rows, output channels, K / 64
    int stack, units;               // row tiles, work units (row tiles x channel tiles) of the clusters
    int off_b;                      // line offset of the second 64-line set
    // modes 4 and 5
    BF const *wq, *wk, *cs;         // norm weights [128]; [position][2][pairs] cos, sin
    BF *q, *k, *v;                  // [row block * nkv][4][32][128]; caches [slot * nkv][cap][128]
    u8* k8;                         // FP8 copy [slot * nkv][cap8][128] or null
    float const* chan;              // [slot * nkv][128] channel scales
    RowBlock const* rb;
    i64 ldkv, ldk8;
    int nh, nkv, head;              // ``head``: first head of W (0, or nh when only keys and values are computed)
};

struct Slice { float v[3]; float z; int id[3]; int spare; };                       // z = sum exp(logit - v[0])
G5D void top_push(Slice& t, float x, int i) {                                      // ties: the lower token comes first
    if (x > t.v[0]) { t.v[2] = t.v[1]; t.id[2] = t.id[1]; t.v[1] = t.v[0]; t.id[1] = t.id[0]; t.v[0] = x; t.id[0] = i; }
    else if (x > t.v[1]) { t.v[2] = t.v[1]; t.id[2] = t.id[1]; t.v[1] = x; t.id[1] = i; }
    else if (x > t.v[2]) { t.v[2] = x; t.id[2] = i; }
}

// ------------------------------------------------------------------------------------------------ q / k / v epilogue
G5D u32 rot2(u32 y, u32 z, u32 c, u32 s, bool first) {                              // z = partner half
    const float a = first ? -lo(z) : lo(z), b = first ? -hi(z) : hi(z);
    return pack2(bf(lo(y) * lo(c)) + bf(a * lo(s)), bf(hi(y) * hi(c)) + bf(b * hi(s)));
}
G5D u32 shx(u32 x, int m) { return __shfl_xor_sync(0xffffffff, x, m); }

// ``rows`` rows (from row ``r`` of the pass) of head ``h``; ``z`` holds their 128 channels. A warp takes two rows at a time.
template <int PAIRS> G5D void qkv_rows(GemmArgs const& a, int h, int r, int rows, u16 const* z, int t) {
    const int lane = t & 31, c = lane & 15, pc = c & (PAIRS / 8 - 1);
    const int kind = h < a.nh ? 0 : h < a.nh + a.nkv ? 1 : 2;
    const bool turn = c < PAIRS / 4, first = (c & (PAIRS / 8)) == 0;
    const uint4 w = kind == 2 ? make_uint4(0, 0, 0, 0) : reinterpret_cast<uint4 const*>(kind ? a.wk : a.wq)[c];
    RowBlock rb;
    float ch[8];
    int kv = 0;
    bool fp8 = false;
#pragma unroll 1
    for (int it = 0; it < rows / 8; ++it) {
        const int i = it * 8 + (t >> 5) * 2 + (lane >> 4), row = (r + i) & 31, b = (r + i) >> 5;
        if (r + i >= a.m) return;                                                  // whole row blocks only
        if (!(it & 3)) {
            rb = a.rb[b];
            kv = rb.slot * a.nkv + (h - a.nh) % a.nkv;
            fp8 = kind == 1 && a.k8 && (rb.flags & RB_STORE8);
            if (fp8)
#pragma unroll
                for (int j = 0; j < 8; ++j) ch[j] = a.chan[i64(kv) * 128 + 8 * c + j];
        }
        const i64 pos = rb.start + row;
        uint4 x = reinterpret_cast<uint4 const*>(z)[i * 16 + c];
        if (kind == 2) {
            *reinterpret_cast<uint4*>(a.v + kv * a.ldkv + pos * 128 + 8 * c) = x;
            continue;
        }
        x = norm8(x, w, rsqrtf(shfl_sum<4>(sq8(x)) / 128.f + 1e-6f));
        const uint4 p = make_uint4(shx(x.x, PAIRS / 8), shx(x.y, PAIRS / 8), shx(x.z, PAIRS / 8), shx(x.w, PAIRS / 8));
        if (turn) {
            uint4 const* cs = reinterpret_cast<uint4 const*>(a.cs + pos * 2 * PAIRS);
            const uint4 co = cs[pc], si = cs[PAIRS / 8 + pc];
            x = make_uint4(rot2(x.x, p.x, co.x, si.x, first), rot2(x.y, p.y, co.y, si.y, first),
                           rot2(x.z, p.z, co.z, si.z, first), rot2(x.w, p.w, co.w, si.w, first));
        }
        if (kind == 0) {
            *reinterpret_cast<uint4*>(a.q + ((i64(b) * a.nkv + (h >> 2)) * 128 + (h & 3) * 32 + row) * 128 + 8 * c) = x;
            continue;
        }
        *reinterpret_cast<uint4*>(a.k + kv * a.ldkv + pos * 128 + 8 * c) = x;
        if (fp8) {
            const float f[8] = {lo(x.x), hi(x.x), lo(x.y), hi(x.y), lo(x.z), hi(x.z), lo(x.w), hi(x.w)};
            u32 y[2] = {0, 0};
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const float2 g = make_float2(fminf(fmaxf(f[j] / ch[j], -448.f), 448.f), fminf(fmaxf(f[j + 1] / ch[j + 1], -448.f), 448.f));
                const __nv_fp8x2_storage_t e = __nv_cvt_float2_to_fp8x2(g, __NV_SATFINITE, __NV_E4M3);
                y[j >> 2] |= u32(e) << (8 * (j & 2));
            }
            *reinterpret_cast<uint2*>(a.k8 + kv * a.ldk8 + pos * 128 + 8 * c) = make_uint2(y[0], y[1]);
        }
    }
}

// ------------------------------------------------------------------------------------------------ the product
template <int RW_, int NWG_, int CH_, int CL_> struct Cut {
    static constexpr int RW = RW_, NWG = NWG_, CH = CH_, CL = CL_;
    static constexpr int W = 64 * 128, X = RW * 128, STAGE = CH * W + NWG * X, OUT = NWG * X;
    static constexpr int FIT = (SMEM_MAX - OUT - 512) / STAGE, ST = FIT < 16 ? FIT : 16;
    static constexpr int BAR = ST * STAGE + OUT, BYTES = BAR + 2 * ST * 8;
    static constexpr int PART = CH * 64 / CL;                                      // weight lines a block loads per stage ...
    static constexpr int LINES = PART < 64 ? PART : 64, NW = PART / LINES;         // ... in NW loads of LINES lines
    static_assert(LINES >= 32);
};

template <class G, int MODE>
__global__ void __launch_bounds__((G::NWG + 1) * 128, 1) gemm_kernel(const __grid_constant__ GemmArgs a) {
    constexpr int RW = G::RW, NWG = G::NWG, ST = G::ST, CH = G::CH, CL = G::CL;
    constexpr int OUTS = MODE == 2 ? 64 : 64 * CH;                                 // output channels of a block's tile
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + G::BAR), *empty = full + ST;
    const int t = threadIdx.x, wg = t >> 7, rank = blockIdx.x % CL;
    const int first = blockIdx.x / CL, clusters = gridDim.x / CL;
    auto chan0 = [&](int u) { return (u / a.stack) * OUTS; };
    auto row0 = [&](int u) { return ((u % a.stack) * CL + rank) * (RW * NWG); };
    if (t == NWG * 128) {
        for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 4 * NWG * CL); }
        if (CL > 1) init_fence();
    }
    __syncthreads();
    if (CL > 1) cluster_sync();
    int s = 0;
    u32 ph = 0;
    if (wg == NWG) {                                                             // producer: one thread issues the loads
        if (NWG == 2) regs_dec<24>();
        if (t == NWG * 128) {
            auto weights = [&](int st, int c, int ks) {
                mbar_expect(full + st, G::STAGE);
#pragma unroll
                for (int i = 0; i < G::NW; ++i) {
                    const int j = (rank * G::NW + i) * G::LINES, set = j >> 6, line = j & 63;
                    char* d = buf + st * G::STAGE + j * 128;
                    if (CL == 1) tma2(&a.w, d, full + st, ks * 64, c + set * a.off_b + line);
                    else tma2_cast(&a.w, d, full + st, ks * 64, c + set * a.off_b + line, u16((1 << CL) - 1));
                }
            };
            auto inputs = [&](int st, int r, int ks) {
#pragma unroll
                for (int g = 0; g < NWG; ++g) tma2(&a.x, buf + st * G::STAGE + CH * G::W + g * G::X, full + st, ks * 64, r + g * RW);
            };
            // the weights of the first stages can be on their way while the kernel before this one still computes ``x``
            const int early = a.k64 < ST ? a.k64 : ST;
            for (int ks = 0; ks < early; ++ks) weights(ks, chan0(first), ks);
            in_order();
            for (int u = first; u < a.units; u += clusters) {
                const int c = chan0(u), r = row0(u);
                for (int ks = 0; ks < a.k64; ++ks) {
                    if (u != first || ks >= early) {
                        mbar_wait(empty + s, ph ^ 1);
                        weights(s, c, ks);
                    }
                    inputs(s, r, ks);
                    if (++s == ST) { s = 0; ph ^= 1; }
                }
            }
        }
        if (CL > 1) cluster_sync();                                              // nobody leaves while a peer may still send
        return;
    }
    if (NWG == 2) regs_inc<240>();
    const int tt = t & 127, lane = tt & 31, w = tt >> 5, t0 = lane & 3, t1 = lane >> 2;
    u16* z = reinterpret_cast<u16*>(buf + ST * G::STAGE + wg * G::X);              // [RW * 64] output staging
    auto release = [&](int x) {
        if (lane) return;
        mbar_arrive(empty + x);
#pragma unroll
        for (int i = 1; i < CL; ++i) mbar_arrive_at(empty + x, (rank + i) % CL);
    };
    for (int u = first; u < a.units; u += clusters) {
        const int c = chan0(u), r = row0(u) + wg * RW;
        float A[RW / 2], B[CH == 2 ? RW / 2 : 1];
        auto step = [&](bool fresh) {                                               // one 64-wide slice of K
            mbar_wait(full + s, ph);
            const u32 b = sp(buf) + s * G::STAGE;
            const u64 da = desc(b), db = desc(b + G::W), dx = desc(b + CH * G::W + wg * G::X);
            wg_fence();
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                mma_ss<RW>(da + 2 * q, dx + 2 * q, A, !fresh || q);
                if constexpr (CH == 2) mma_ss<RW>(db + 2 * q, dx + 2 * q, B, !fresh || q);
            }
            wg_commit();
        };
        auto hold = [&] { pin(A); if constexpr (CH == 2) pin(B); };
        auto next = [&] { if (++s == ST) { s = 0; ph ^= 1; } };
        hold();
        step(true);
        int prev = s;
        next();
        for (int ks = 1; ks < a.k64; ++ks) {
            step(false);
            wg_wait<1>();
            release(prev);
            prev = s;
            next();
        }
        wg_wait<0>();
        hold();
        release(prev);
        u32 P[MODE == 2 ? 1 : CH][RW / 4];                                         // rounded right away: 2 rows per word
#pragma unroll
        for (int i = 0; i < RW / 4; ++i) {
            if constexpr (MODE == 2) {
                const float g0 = bf(A[2 * i]), g1 = bf(A[2 * i + 1]);
                P[0][i] = pack2(bf(g0 / (1.f + expf(-g0))) * bf(B[2 * i]), bf(g1 / (1.f + expf(-g1))) * bf(B[2 * i + 1]));
            } else {
                P[0][i] = pack2(A[2 * i], A[2 * i + 1]);
                if constexpr (CH == 2) P[1][i] = pack2(B[2 * i], B[2 * i + 1]);
            }
        }
        if constexpr (MODE >= 4) {                                                 // half of the rows at a time, all 128 channels
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int i = 0; i < RW / 8; ++i)
#pragma unroll
                    for (int set = 0; set < 2; ++set) {
                        const int row = 8 * (i >> 1) + 2 * t0, ch = set * 64 + 16 * w + 8 * (i & 1) + t1;
                        const u32 p = P[set][half * (RW / 8) + i];
                        z[row * 128 + ch] = u16(p);
                        z[row * 128 + 128 + ch] = u16(p >> 16);
                    }
                bar(1 + wg, 128);
                qkv_rows<(MODE == 4 ? 64 : 32)>(a, a.head + (c >> 7), r + half * (RW / 2), RW / 2, z, tt);
                bar(1 + wg, 128);
            }
            continue;
        }
        Slice top;
        if (MODE == 3) {
            top.v[0] = top.v[1] = top.v[2] = -INFINITY;
            top.id[0] = top.id[1] = top.id[2] = INT32_MAX;
            top.z = 0.f; top.spare = 0;
        }
#pragma unroll
        for (int set = 0; set < (MODE == 2 ? 1 : CH); ++set) {
#pragma unroll
            for (int i = 0; i < RW / 4; ++i) {
                const int row = 8 * (i >> 1) + 2 * t0, ch = 16 * w + 8 * (i & 1) + t1;
                z[row * 64 + ch] = u16(P[set][i]);
                z[row * 64 + 64 + ch] = u16(P[set][i] >> 16);
            }
            bar(1 + wg, 128);
            if (MODE == 3) {                                                       // thread = row
                if (tt < RW) {
                    const float old = top.v[0];
                    float m = old, e = 0.f;
                    for (int i = 0; i < 64; ++i) {
                        const float x = lo(z[tt * 64 + i]);
                        top_push(top, x, c + set * 64 + i);
                        m = fmaxf(m, x);
                    }
                    for (int i = 0; i < 64; ++i) e += expf(lo(z[tt * 64 + i]) - m);
                    top.z = set ? top.z * expf(old - m) + e : e;
                    if (set && r + tt < a.m && c < a.n) reinterpret_cast<Slice*>(a.y)[i64(c >> 7) * a.m + r + tt] = top;
                }
                bar(1 + wg, 128);
                continue;
            }
            for (int i = tt; i < RW * 8 && c < a.n; i += 128) {
                const int row = r + (i >> 3), col = c + set * 64 + 8 * (i & 7);
                if (row >= a.m) continue;
                uint4 o = reinterpret_cast<uint4 const*>(z)[i];
                if (MODE == 1) {
                    const uint4 x = *reinterpret_cast<uint4 const*>(a.res + i64(row) * a.ldr + col);
                    o.x = pack2(lo(o.x) + lo(x.x), hi(o.x) + hi(x.x));
                    o.y = pack2(lo(o.y) + lo(x.y), hi(o.y) + hi(x.y));
                    o.z = pack2(lo(o.z) + lo(x.z), hi(o.z) + hi(x.z));
                    o.w = pack2(lo(o.w) + lo(x.w), hi(o.w) + hi(x.w));
                }
                *reinterpret_cast<uint4*>(a.y + i64(row) * a.ldy + col) = o;
            }
            bar(1 + wg, 128);
        }
    }
    if (CL > 1) cluster_sync();
}

template <class G, int MODE> int fire(GemmArgs& a, void const* w, void const* x, int k, int lines, i64 ldx, int blocks, cudaStream_t s) {
    const int rows = G::RW * G::NWG * G::CL, outs = MODE == 2 ? 64 : 64 * G::CH;
    a.stack = (a.m + rows - 1) / rows;
    a.units = a.stack * ((a.n + outs - 1) / outs);
    if (map2d(&a.w, w, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, k, lines, k, G::LINES)) return -2;
    if (map2d(&a.x, x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, k, a.m, ldx, G::RW)) return -2;
    const auto fn = gemm_kernel<G, MODE>;
    static const int most = max_clusters(fn, G::CL, (G::NWG + 1) * 128, G::BYTES);
    int n = blocks / G::CL;
    if (G::CL > 1 && most < n) n = most;
    return launch_in(Place{G::CL, true}, fn, dim3(G::CL * (a.units < n ? a.units : n)), (G::NWG + 1) * 128, G::BYTES, s, a);
}
template <class G> int run(GemmArgs& a, int mode, void const* w, void const* x, int k, int lines, i64 ldx, int blocks, cudaStream_t s) {
    if (mode == 0) return fire<G, 0>(a, w, x, k, lines, ldx, blocks, s);
    if (mode == 1) return fire<G, 1>(a, w, x, k, lines, ldx, blocks, s);
    if constexpr (G::CH == 2) {
        if (mode == 2) return fire<G, 2>(a, w, x, k, lines, ldx, blocks, s);
        if (mode == 3) return fire<G, 3>(a, w, x, k, lines, ldx, blocks, s);
        if (mode == 4) return fire<G, 4>(a, w, x, k, lines, ldx, blocks, s);
        if (mode == 5) return fire<G, 5>(a, w, x, k, lines, ldx, blocks, s);
    }
    return -1;
}
// The cuts and where each one is the fastest (measured on an H100 at 1755 MHz)
int product(GemmArgs& a, int cut, int mode, void const* w, void const* x, int k, int lines, i64 ldx, int blocks, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    if (!cut) {
        const int m = a.m, size = m <= 32 ? 0 : m <= 64 ? 1 : m <= 128 ? 2 : m <= 256 ? 3 : 4;
        static const int plain[5] = {1, 3, 5, 6, 8}, swiglu[5] = {2, 4, 4, 8, 9}, head[5] = {2, 4, 7, 9, 9}, qkv[5] = {2, 4, 4, 8, 9};
        cut = (mode < 2 ? plain : mode == 2 ? swiglu : mode == 3 ? head : qkv)[size];
    }
    switch (cut) {                          // rows x channels of a block
        case 1: return run<Cut<32, 1, 1, 1>>(a, mode, w, x, k, lines, ldx, blocks, s);        // 32 x 64
        case 2: return run<Cut<32, 1, 2, 1>>(a, mode, w, x, k, lines, ldx, blocks, s);        // 32 x 128
        case 3: return run<Cut<64, 1, 1, 1>>(a, mode, w, x, k, lines, ldx, blocks, s);        // 64 x 64
        case 4: return run<Cut<64, 1, 2, 1>>(a, mode, w, x, k, lines, ldx, blocks, s);        // 64 x 128
        case 5: return run<Cut<64, 1, 1, 2>>(a, mode, w, x, k, lines, ldx, blocks, s);        // 64 x 64, pairs share weights
        case 6: return run<Cut<64, 1, 2, 2>>(a, mode, w, x, k, lines, ldx, blocks, s);        // 64 x 128, pairs
        case 7: return run<Cut<64, 2, 2, 1>>(a, mode, w, x, k, lines, ldx, blocks, s);        // 128 x 128
        case 8: return run<Cut<64, 2, 2, 2>>(a, mode, w, x, k, lines, ldx, blocks, s);        // 128 x 128, pairs
        case 9: return run<Cut<128, 2, 2, 1>>(a, mode, w, x, k, lines, ldx, blocks, s);       // 256 x 128
    }
    return -1;
}
}  // namespace g5

// ``n`` = output channels (SwiGLU: FFN width, with W holding the gate rows then the up rows). ``cut`` 0 = by row count.
using g5::i64;
extern "C" int g5_gemm(int mode, void const* x, void const* w, void* y, void const* res, int m, int n, int k, i64 ldx, i64 ldy,
                       i64 ldr, int blocks, int cut, void* stream) {
    using namespace g5;
    if (k % 64 || n % 128 || mode < 0 || mode > 3 || (mode == 1 && !res)) return -1;
    GemmArgs a{};
    a.y = static_cast<BF*>(y);
    a.res = static_cast<BF const*>(res);
    a.ldy = ldy; a.ldr = ldr; a.m = m; a.n = n; a.k64 = k / 64;
    a.off_b = mode == 2 ? n : 64;
    return product(a, cut, mode, w, x, k, mode == 2 ? 2 * n : n, ldx, blocks, stream);
}
// Queries, keys and values of ``rows`` row blocks. ``w``: [nh + 2 nkv heads][128][k]; ``only`` = 2: keys and values.
extern "C" int g5_qkv(void const* x, void const* w, void const* wq, void const* wk, void const* cs, void* q, void* k, void* v, void* k8,
                      void const* chan, void const* rb, int rows, int width, i64 cap, i64 cap8, int nh, int nkv, int pairs, int only,
                      int blocks, int cut, void* stream) {
    using namespace g5;
    if (width % 64 || (pairs != 64 && pairs != 32)) return -1;
    GemmArgs a{};
    a.head = only == 2 ? nh : 0;
    a.m = rows * 32; a.n = (nh + 2 * nkv - a.head) * 128; a.k64 = width / 64; a.off_b = 64;
    a.wq = static_cast<BF const*>(wq); a.wk = static_cast<BF const*>(wk); a.cs = static_cast<BF const*>(cs);
    a.q = static_cast<BF*>(q); a.k = static_cast<BF*>(k); a.v = static_cast<BF*>(v); a.k8 = static_cast<u8*>(k8);
    a.chan = static_cast<float const*>(chan); a.rb = static_cast<RowBlock const*>(rb);
    a.ldkv = cap * 128; a.ldk8 = cap8 * 128; a.nh = nh; a.nkv = nkv;
    return product(a, cut, pairs == 64 ? 4 : 5, static_cast<BF const*>(w) + i64(a.head) * 128 * width, x, width, a.n, width, blocks, stream);
}
