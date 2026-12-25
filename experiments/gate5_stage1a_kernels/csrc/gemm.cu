// SPDX-License-Identifier: Apache-2.0
// Dense linear layers for decode steps with few rows (32 to a few hundred) and wide weights:
//     Y[M, N] = X[M, K] W[N, K]^T        BF16 in and out, FP32 accumulation.
//
// With so few rows the time is spent reading W from HBM, so the kernel streams W. The weight tile is the 64-line WGMMA
// operand (64 output channels per warpgroup and set), which leaves no part of an instruction empty for 32 rows. A block
// handles two 64-channel sets per unit, and the units are dealt cyclically to persistent blocks, so the load pipeline
// never drains between units. Every output element is one fixed sum over K in steps of 16, whatever M is, so a row's
// result does not depend on the batch it runs in.
//
// Epilogues (no extra launch):  0 store Y;  1 Y = R + Y (residual);  2 SwiGLU: Y = silu(X G^T) * (X U^T) with W = [G; U];
//     3 LM head: per 128-token slice and row only the three largest logits and the sum of exponentials are written.
#include "g5.cuh"

namespace g5 {
struct alignas(64) GemmArgs {
    CUtensorMap w, x;
    BF* y;
    BF const* res;
    i64 ldy, ldr;
    int m, k64, units, stack;       // rows, K / 64, work units, row tiles (neighbouring blocks take the row tiles of one
                                    // weight tile at the same time, so only one of them reads it from HBM)
    int off_b;                      // channel offset of the second 64-channel set
};

struct Slice { float v[3]; float z; int id[3]; int spare; };                       // z = sum exp(logit - v[0])
G5D void top_push(Slice& t, float x, int i) {                                      // ties: the lower token comes first
    if (x > t.v[0]) { t.v[2] = t.v[1]; t.id[2] = t.id[1]; t.v[1] = t.v[0]; t.id[1] = t.id[0]; t.v[0] = x; t.id[0] = i; }
    else if (x > t.v[1]) { t.v[2] = t.v[1]; t.id[2] = t.id[1]; t.v[1] = x; t.id[1] = i; }
    else if (x > t.v[2]) { t.v[2] = x; t.id[2] = i; }
}

template <int RW, int NWG, int ST> struct GemmMem {
    static constexpr int W = 64 * 128, X = RW * 128, STAGE = 2 * W + NWG * X;
    static constexpr int OUT = ST * STAGE, BAR = OUT + NWG * X, BYTES = BAR + 2 * ST * 8;
};

template <int RW, int NWG, int ST, int MODE>
__global__ void __launch_bounds__((NWG + 1) * 128, 1) gemm_kernel(const __grid_constant__ GemmArgs a) {
    using M = GemmMem<RW, NWG, ST>;
    extern __shared__ __align__(1024) char buf[];
    u64* full = reinterpret_cast<u64*>(buf + M::BAR);
    u64* empty = full + ST;
    const int t = threadIdx.x, wg = t >> 7;
    if (t == NWG * 128)
        for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 4 * NWG); }
    __syncthreads();
    int s = 0;
    u32 ph = 0;
    if (wg == NWG) {                                                             // producer: one thread issues the loads
        if (NWG == 2) regs_dec<24>();
        if (t != NWG * 128) return;
        auto weights = [&](int st, int c, int ks) {
            mbar_expect(full + st, M::STAGE);
            tma2(&a.w, buf + st * M::STAGE, full + st, ks * 64, c);
            tma2(&a.w, buf + st * M::STAGE + M::W, full + st, ks * 64, c + a.off_b);
        };
        // the weights of the first stages can be on their way while the kernel before this one still computes ``x``
        const int early = a.k64 < ST ? a.k64 : ST;
        for (int ks = 0; ks < early; ++ks) weights(ks, (blockIdx.x / a.stack) * (MODE == 2 ? 64 : 128), ks);
        in_order();
        for (int u = blockIdx.x; u < a.units; u += gridDim.x) {
            const int c = (u / a.stack) * (MODE == 2 ? 64 : 128), r = (u % a.stack) * (RW * NWG);
            for (int ks = 0; ks < a.k64; ++ks) {
                if (u != blockIdx.x || ks >= early) {
                    mbar_wait(empty + s, ph ^ 1);
                    weights(s, c, ks);
                }
                for (int g = 0; g < NWG; ++g) tma2(&a.x, buf + s * M::STAGE + 2 * M::W + g * M::X, full + s, ks * 64, r + g * RW);
                if (++s == ST) { s = 0; ph ^= 1; }
            }
        }
        return;
    }
    if (NWG == 2) regs_inc<240>();
    const int tt = t & 127, lane = tt & 31, w = tt >> 5, t0 = lane & 3, t1 = lane >> 2;
    u16* z = reinterpret_cast<u16*>(buf + M::OUT + wg * M::X);                     // [RW][64] output staging
    for (int u = blockIdx.x; u < a.units; u += gridDim.x) {
        const int c = (u / a.stack) * (MODE == 2 ? 64 : 128), r = (u % a.stack) * (RW * NWG) + wg * RW;
        float A[RW / 2], B[RW / 2];
        auto step = [&](bool first) {                                               // one 64-wide slice of K
            mbar_wait(full + s, ph);
            const u32 b = sp(buf) + s * M::STAGE;
            const u64 da = desc(b), db = desc(b + M::W), dx = desc(b + 2 * M::W + wg * M::X);
            wg_fence();
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                mma_ss<RW>(da + 2 * q, dx + 2 * q, A, !first || q);
                mma_ss<RW>(db + 2 * q, dx + 2 * q, B, !first || q);
            }
            wg_commit();
        };
        auto next = [&] { if (++s == ST) { s = 0; ph ^= 1; } };
        pin(A); pin(B);
        step(true);
        int prev = s;
        next();
        for (int ks = 1; ks < a.k64; ++ks) {
            step(false);
            wg_wait<1>();
            if (lane == 0) mbar_arrive(empty + prev);
            prev = s;
            next();
        }
        wg_wait<0>();
        pin(A); pin(B);
        if (lane == 0) mbar_arrive(empty + prev);
        u32 P[2][RW / 4];                                                          // rounded right away: 2 rows per word
#pragma unroll
        for (int i = 0; i < RW / 4; ++i) {
            if (MODE == 2) {
                const float g0 = bf(A[2 * i]), g1 = bf(A[2 * i + 1]);
                P[0][i] = pack2(bf(g0 / (1.f + expf(-g0))) * bf(B[2 * i]), bf(g1 / (1.f + expf(-g1))) * bf(B[2 * i + 1]));
            } else {
                P[0][i] = pack2(A[2 * i], A[2 * i + 1]);
                P[1][i] = pack2(B[2 * i], B[2 * i + 1]);
            }
        }
        Slice top;
        if (MODE == 3) {
            top.v[0] = top.v[1] = top.v[2] = -INFINITY;
            top.id[0] = top.id[1] = top.id[2] = INT32_MAX;
            top.z = 0.f; top.spare = 0;
        }
#pragma unroll
        for (int set = 0; set < (MODE == 2 ? 1 : 2); ++set) {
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
                    if (set && r + tt < a.m) reinterpret_cast<Slice*>(a.y)[i64(u / a.stack) * a.m + r + tt] = top;
                }
                bar(1 + wg, 128);
                continue;
            }
            for (int i = tt; i < RW * 8; i += 128) {
                const int row = r + (i >> 3), col = c + set * a.off_b + 8 * (i & 7);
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
}

template <int RW, int NWG, int ST> int run(GemmArgs& a, int mode, void const* w, void const* x, int m, int n, int k,
                                           int nw, i64 ldx, int blocks, cudaStream_t s) {
    const int cols = mode == 2 ? 64 : 128, rows = RW * NWG;
    a.stack = (m + rows - 1) / rows;
    a.units = a.stack * (n / cols);
    if (map2d(&a.w, w, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, k, nw, k, 64)) return -2;
    if (map2d(&a.x, x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, k, m, ldx, RW)) return -2;
    dim3 grid(a.units < blocks ? a.units : blocks);
    const size_t bytes = GemmMem<RW, NWG, ST>::BYTES;
    const int threads = (NWG + 1) * 128;
    if (mode == 0) return launch(gemm_kernel<RW, NWG, ST, 0>, grid, threads, bytes, s, a);
    if (mode == 1) return launch(gemm_kernel<RW, NWG, ST, 1>, grid, threads, bytes, s, a);
    if (mode == 2) return launch(gemm_kernel<RW, NWG, ST, 2>, grid, threads, bytes, s, a);
    return launch(gemm_kernel<RW, NWG, ST, 3>, grid, threads, bytes, s, a);
}
}  // namespace g5

// ``n`` = output channels (SwiGLU: FFN width, with W holding the gate rows then the up rows).
using g5::i64;
extern "C" int g5_gemm(int mode, void const* x, void const* w, void* y, void const* res, int m, int n, int k, i64 ldx, i64 ldy,
                       i64 ldr, int blocks, void* stream) {
    using namespace g5;
    if (k % 64 || n % 128 || mode < 0 || mode > 3 || (mode == 1 && !res)) return -1;
    GemmArgs a{};
    a.y = static_cast<BF*>(y);
    a.res = static_cast<BF const*>(res);
    a.ldy = ldy; a.ldr = ldr; a.m = m; a.k64 = k / 64;
    a.off_b = mode == 2 ? n : 64;
    const int nw = mode == 2 ? 2 * n : n;
    auto s = static_cast<cudaStream_t>(stream);
    if (m <= 32) return run<32, 1, 10>(a, mode, w, x, m, n, k, nw, ldx, blocks, s);
    if (m <= 64) return run<64, 1, 8>(a, mode, w, x, m, n, k, nw, ldx, blocks, s);
    if (m <= 128) return run<64, 2, 6>(a, mode, w, x, m, n, k, nw, ldx, blocks, s);
    return run<128, 2, 4>(a, mode, w, x, m, n, k, nw, ldx, blocks, s);
}
