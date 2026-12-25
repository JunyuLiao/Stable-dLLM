// SPDX-License-Identifier: Apache-2.0
// Mixture-of-experts layer of LLaDA2.2-mini for decode steps (32-token row blocks, 256 experts, width 2048 -> 512 -> 2048).
//
// A 32-token row block may use at most 48 experts, and about five tokens share one, so the time is spent reading expert
// weights from HBM. All kernels therefore stream weights: persistent blocks take fixed-size pieces of the active experts,
// and every piece multiplies the 32-token row blocks that use that expert. Launches per layer:
//   route   router logits (the FP32 router weights are split exactly into three BF16 terms, so WGMMA can be used)
//   assign  48 allowed experts per row block, best 8 per token, weights, and the list of active experts
//   act     silu(x G^T) * (x U^T) for every active expert and for the shared expert
//   down    bf16(weight * (act D^T)) per (token, choice)
//   reduce  sum over the choices, shared expert, residual, and the RMS norm of the next sublayer
#include "g5.cuh"

namespace g5 {
constexpr int EXPERTS = 256, ALLOWED = 48, TOP = 8, NT = 4;                         // NT = row blocks per list item
struct Item { int expert, n, rb[NT], pad[2]; };                                     // expert 256 = shared expert

// ------------------------------------------------------------------------------------------------ router logits
struct RouteArgs {
    CUtensorMap w, x;               // [3][256][2048] BF16 terms, [rows][2048]
    float* part;                    // [row block][4 slices of K][32][256]
};
constexpr int T_ST = 8, T_STAGE = 3 * 8192 + 4096;
__global__ void __launch_bounds__(256, 1) route_kernel(const __grid_constant__ RouteArgs a) {
    in_order();
    extern __shared__ __align__(1024) char buf[];
    u64* full = reinterpret_cast<u64*>(buf + T_ST * T_STAGE);
    const int t = threadIdx.x, rb = blockIdx.z, tile = blockIdx.x, q = blockIdx.y;
    if (t == 128) {
        for (int s = 0; s < T_ST; ++s) mbar_init(full + s, 1);
    }
    __syncthreads();
    if (t >= 128) {                                                                // all eight K slices fit: no ring needed
        if (t != 128) return;
        for (int s = 0; s < T_ST; ++s) {
            char* b = buf + s * T_STAGE;
            const int k = (q * 8 + s) * 64;
            mbar_expect(full + s, T_STAGE);
            for (int i = 0; i < 3; ++i) tma3(&a.w, b + i * 8192, full + s, k, tile * 64, i);
            tma2(&a.x, b + 24576, full + s, k, rb * 32);
        }
        return;
    }
    const int lane = t & 31, w = t >> 5, t0 = lane & 3, t1 = lane >> 2;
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
        const int row = 8 * (i >> 2) + 2 * t0 + (i & 1), e = tile * 64 + 16 * w + 8 * ((i >> 1) & 1) + t1;
        a.part[((i64(rb) * 4 + q) * 32 + row) * EXPERTS + e] = A[i] + (B[i] + C[i]);
    }
}

// ------------------------------------------------------------------------------------------------ routing decision
struct AssignArgs {
    float const *part, *bias;       // router logits, [256]
    int* tid;                       // [rows][8] experts, best first
    float* weight;                  // [rows][8]
    u8* pos;                        // [row block][257][32] choice index of a row, 255 = not used; expert 256 = shared
    u32* used;                      // [row block][8] bit mask of the used experts
    Item* items;
    int* state;                     // {number of items, arrivals}
    int const* fixed;               // recorded routes [rows][8] or null (timing with a fixed assignment)
};
struct AssignMem {
    float sr[32][EXPERTS], score[32][EXPERTS], best[EXPERTS];
    int allowed[EXPERTS], pick[32][TOP], mine, base[8];
    u32 mask[8];
};
__global__ void __launch_bounds__(256) assign_kernel(AssignArgs a) {
    in_order();
    extern __shared__ __align__(1024) char buf[];
    AssignMem& mem = *reinterpret_cast<AssignMem*>(buf);
    auto &sr = mem.sr, &score = mem.score;
    auto& pick = mem.pick;
    float* best = mem.best;
    int *allowed = mem.allowed, *base = mem.base;
    u32* mask = mem.mask;
    const int rb = blockIdx.x, t = threadIdx.x, lane = t & 31, wp = t >> 5;
    float top = -INFINITY;
    float const* p = a.part + i64(rb) * 4 * 32 * EXPERTS + t;
    const float bias = a.bias[t];
#pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        const float x = (p[r * EXPERTS] + p[(32 + r) * EXPERTS]) + (p[(64 + r) * EXPERTS] + p[(96 + r) * EXPERTS]);
        const float s = 1.f / (1.f + expf(-x));
        score[r][t] = s;
        sr[r][t] = s + bias;
        top = fmaxf(top, s + bias);
    }
    best[t] = top;
    if (t < 8) mask[t] = 0;
    __syncthreads();
    int rank = 0;                                                                  // 48 best experts of the block
    for (int e = 0; e < EXPERTS; ++e) rank += best[e] > top || (best[e] == top && e < t);
    if (rank < ALLOWED) allowed[rank] = t;
    __syncthreads();
    for (int i = t; i < 32 * ALLOWED; i += 256) {                                  // 8 best allowed experts of each row
        const int r = i / ALLOWED, e = allowed[i % ALLOWED];
        const float x = sr[r][e];
        int k = 0;
        for (int j = 0; j < ALLOWED; ++j) {
            const int f = allowed[j];
            k += sr[r][f] > x || (sr[r][f] == x && f < e);
        }
        if (k < TOP) pick[r][k] = e;
    }
    __syncthreads();
    if (a.fixed && t < 32 * TOP) pick[t >> 3][t & 7] = a.fixed[(i64(rb) * 32 + (t >> 3)) * TOP + (t & 7)];
    for (int i = t; i < 257 * 8; i += 256) reinterpret_cast<u32*>(a.pos + i64(rb) * 257 * 32)[i] = i < 2048 ? 0xffffffffu : 0x08080808u;
    __syncthreads();
    if (t < 32) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOP; ++k) s += score[t][pick[t][k]];
#pragma unroll
        for (int k = 0; k < TOP; ++k) {
            const int e = pick[t][k], m = rb * 32 + t;
            a.tid[m * TOP + k] = e;
            a.weight[m * TOP + k] = score[t][e] / (s + 1e-20f) * 2.5f;
            a.pos[(i64(rb) * 257 + e) * 32 + t] = u8(k);
            atomicOr(&mask[e >> 5], 1u << (e & 31));
        }
    }
    __syncthreads();
    if (t < 8) a.used[rb * 8 + t] = mask[t];
    __syncthreads();
    // the last row block to get here writes the list of active experts for all of them
    if (t == 0) {
        __threadfence();
        mem.mine = atomicAdd(a.state + 1, 1);
    }
    __syncthreads();
    const int nb = gridDim.x;
    if (mem.mine != nb - 1) return;
    __threadfence();
    int n = 0;
    for (int b = 0; b < nb; ++b) n += (fresh(a.used + b * 8 + (t >> 5)) >> lane) & 1;
    int need = (n + NT - 1) / NT, sum = need;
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
    auto fill = [&](int at, int expert, auto uses) {
        Item it{expert, 0, {0, 0, 0, 0}, {0, 0}};
        for (int b = 0; b < nb; ++b) {
            if (!uses(b)) continue;
            it.rb[it.n++] = b;
            if (it.n == NT) { a.items[at++] = it; it.n = 0; }
        }
        if (it.n) a.items[at] = it;
    };
    if (n) fill(off, t, [&](int b) { return (fresh(a.used + b * 8 + (t >> 5)) >> lane) & 1; });
    if (t == 0) {
        fill(all, EXPERTS, [](int) { return 1; });
        a.state[0] = all + (nb + NT - 1) / NT;
        a.state[1] = 0;
    }
}

// ------------------------------------------------------------------------------------------------ expert stages
struct ExpertArgs {
    CUtensorMap w, sw, x;           // expert weights [256][lines][K], shared expert [lines][K], input rows [..][K]
    Item const* items;
    int const* state;
    BF* out;                        // act: [item][NT][32][512];  down: [rows][9][2048]
    u8 const* pos;
    float const* weight;
};
constexpr int E_ST = 6, E_STAGE = 16384 + NT * 4096, E_OUT = E_ST * E_STAGE, E_BAR = E_OUT + NT * 4096, E_BYTES = E_BAR + 2 * E_ST * 8;

// DOWN = false: 64 gate + 64 up channels per unit, K = 2048.  DOWN = true: 128 output channels per unit, K = 512.
template <bool DOWN> __global__ void __launch_bounds__(384, 1) expert_kernel(const __grid_constant__ ExpertArgs a) {
    in_order();
    constexpr int KS = DOWN ? 8 : 32, UNITS = DOWN ? 16 : 8;
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + E_BAR), *empty = full + E_ST;
    const int t = threadIdx.x, wg = t >> 7;
    if (t == 256)
        for (int s = 0; s < E_ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 8); }
    __syncthreads();
    const int units = a.state[0] * UNITS;
    int s = 0;
    u32 ph = 0;
    auto next = [&] { if (++s == E_ST) { s = 0; ph ^= 1; } };
    if (wg == 2) {
        regs_dec<40>();
        if (t != 256) return;
        for (int u = blockIdx.x; u < units; u += gridDim.x) {
            const int i = u / UNITS, c = u % UNITS;
            const Item it = a.items[i];
            const bool shared = it.expert == EXPERTS;
            for (int ks = 0; ks < KS; ++ks, next()) {
                mbar_wait(empty + s, ph ^ 1);
                mbar_expect(full + s, 16384 + it.n * 4096);
                char* b = buf + s * E_STAGE;
                const int l0 = DOWN ? c * 128 : c * 64, l1 = DOWN ? l0 + 64 : 512 + l0;
                if (shared) {
                    tma2(&a.sw, b, full + s, ks * 64, l0);
                    tma2(&a.sw, b + 8192, full + s, ks * 64, l1);
                } else {
                    tma3(&a.w, b, full + s, ks * 64, l0, it.expert);
                    tma3(&a.w, b + 8192, full + s, ks * 64, l1, it.expert);
                }
                for (int j = 0; j < it.n; ++j)
                    tma2(&a.x, b + 16384 + j * 4096, full + s, ks * 64, (DOWN ? i * NT + j : it.rb[j]) * 32);
            }
        }
        return;
    }
    regs_inc<232>();
    const int tt = t & 127, lane = tt & 31, w = tt >> 5, t0 = lane & 3, t1 = lane >> 2;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const int i = u / UNITS, c = u % UNITS;
        const Item it = a.items[i];
        const int n = (it.n - wg + 1) >> 1;                                        // this warpgroup's row blocks: wg, wg + 2
        const bool shared = it.expert == EXPERTS;
        if (n <= 0) {                                                              // only release the stages
            for (int ks = 0; ks < KS; ++ks, next()) {
                mbar_wait(full + s, ph);
                if (lane == 0) mbar_arrive(empty + s);
            }
            continue;
        }
        float A[2][16], B[2][16];
        auto run = [&](auto two) {
            constexpr int NB = decltype(two)::value ? 2 : 1;
#pragma unroll
            for (int j = 0; j < NB; ++j) { pin(A[j]); pin(B[j]); }
            int prev = -1;
            for (int ks = 0; ks < KS; ++ks) {
                mbar_wait(full + s, ph);
                const u32 b = sp(buf) + s * E_STAGE;
                const u64 da = desc(b), db = desc(b + 8192);
                wg_fence();
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    const u64 dx = desc(b + 16384 + (wg + 2 * j) * 4096);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        mma_ss<32>(da + 2 * q, dx + 2 * q, A[j], ks | q);
                        mma_ss<32>(db + 2 * q, dx + 2 * q, B[j], ks | q);
                    }
                }
                wg_commit();
                if (prev >= 0) {
                    wg_wait<1>();
                    if (lane == 0) mbar_arrive(empty + prev);
                }
                prev = s;
                next();
            }
            wg_wait<0>();
#pragma unroll
            for (int j = 0; j < NB; ++j) { pin(A[j]); pin(B[j]); }
            if (lane == 0) mbar_arrive(empty + prev);
        };
        if (n == 2) run(std::true_type{});
        else run(std::false_type{});
        for (int j = 0; j < n; ++j) {
            const int tile = wg + 2 * j, rb = it.rb[tile];
            u16* z = reinterpret_cast<u16*>(buf + E_OUT + tile * 4096);            // [32 rows][64 channels]
            u8 const* pos = a.pos + (i64(rb) * 257 + it.expert) * 32;
            u32 P[2][8];
            if (!DOWN) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float g0 = bf(A[j][2 * q]), g1 = bf(A[j][2 * q + 1]);
                    P[0][q] = pack2(bf(g0 / (1.f + expf(-g0))) * bf(B[j][2 * q]), bf(g1 / (1.f + expf(-g1))) * bf(B[j][2 * q + 1]));
                }
            } else {
#pragma unroll
                for (int v2 = 0; v2 < 4; ++v2) {                                   // rows 8 v2 + 2 t0 + {0, 1}
                    float f[2] = {1.f, 1.f};
                    if (!shared)
#pragma unroll
                        for (int v0 = 0; v0 < 2; ++v0) {
                            const int row = 8 * v2 + 2 * t0 + v0, k = pos[row];
                            f[v0] = k < TOP ? a.weight[(rb * 32 + row) * TOP + k] : 0.f;
                        }
#pragma unroll
                    for (int v1 = 0; v1 < 2; ++v1) {
                        const int q = 2 * v2 + v1;
                        P[0][q] = pack2(A[j][2 * q] * f[0], A[j][2 * q + 1] * f[1]);
                        P[1][q] = pack2(B[j][2 * q] * f[0], B[j][2 * q + 1] * f[1]);
                    }
                }
            }
#pragma unroll
            for (int set = 0; set < (DOWN ? 2 : 1); ++set) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int row = 8 * (q >> 1) + 2 * t0, ch = 16 * w + 8 * (q & 1) + t1;
                    z[row * 64 + ch] = u16(P[set][q]);
                    z[row * 64 + 64 + ch] = u16(P[set][q] >> 16);
                }
                bar(1 + wg, 128);
#pragma unroll
                for (int r = 0; r < 2; ++r) {                                      // 32 rows x 8 pieces of 16 bytes
                    const int y = r * 128 + tt, row = y >> 3, ch = 8 * (y & 7);
                    const uint4 v = reinterpret_cast<uint4 const*>(z)[y];
                    if (!DOWN) {
                        *reinterpret_cast<uint4*>(a.out + ((i64(i) * NT + tile) * 32 + row) * 512 + c * 64 + ch) = v;
                    } else {
                        const int k = pos[row];                                    // the shared expert has choice 8
                        if (k <= TOP) *reinterpret_cast<uint4*>(a.out + (i64(rb * 32 + row) * 9 + k) * 2048 + c * 128 + set * 64 + ch) = v;
                    }
                }
                bar(1 + wg, 128);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ sum, residual, norm
struct ReduceArgs { BF const *out, *w; BF *x, *h; };
__global__ void __launch_bounds__(128) reduce_kernel(ReduceArgs a) {
    in_order();
    __shared__ float part[4];
    const int t = threadIdx.x, r = blockIdx.x;
    uint4 v[2];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = (t + 128 * i) * 8;
        float y[8] = {};
#pragma unroll
        for (int k = 0; k < TOP; ++k) {
            const uint4 o = *reinterpret_cast<uint4 const*>(a.out + (i64(r) * 9 + k) * 2048 + c);
            y[0] += lo(o.x); y[1] += hi(o.x); y[2] += lo(o.y); y[3] += hi(o.y);
            y[4] += lo(o.z); y[5] += hi(o.z); y[6] += lo(o.w); y[7] += hi(o.w);
        }
        const uint4 q = *reinterpret_cast<uint4 const*>(a.out + (i64(r) * 9 + TOP) * 2048 + c);
        const uint4 z = *reinterpret_cast<uint4 const*>(a.x + i64(r) * 2048 + c);
        auto add = [](float y0, float y1, u32 q, u32 z) {
            return pack2(lo(z) + bf(bf(y0) + lo(q)), hi(z) + bf(bf(y1) + hi(q)));
        };
        v[i] = make_uint4(add(y[0], y[1], q.x, z.x), add(y[2], y[3], q.y, z.y), add(y[4], y[5], q.z, z.z), add(y[6], y[7], q.w, z.w));
        const float e[8] = {lo(v[i].x), hi(v[i].x), lo(v[i].y), hi(v[i].y), lo(v[i].z), hi(v[i].z), lo(v[i].w), hi(v[i].w)};
        float f = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) f = fmaf(e[j], e[j], f);
        s += f;
        *reinterpret_cast<uint4*>(a.x + i64(r) * 2048 + c) = v[i];
    }
    s = shfl_sum<5>(s);
    if ((t & 31) == 0) part[t >> 5] = s;
    __syncthreads();
    s = (part[0] + part[1]) + (part[2] + part[3]);
    const float f = rsqrtf(s / 2048.f + 1e-6f);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = (t + 128 * i) * 8;
        const uint4 w = *reinterpret_cast<uint4 const*>(a.w + c);
        auto n = [&](u32 x, u32 y) { return pack2(bf(lo(x) * f) * lo(y), bf(hi(x) * f) * hi(y)); };
        *reinterpret_cast<uint4*>(a.h + i64(r) * 2048 + c) = make_uint4(n(v[i].x, w.x), n(v[i].y, w.y), n(v[i].z, w.z), n(v[i].w, w.w));
    }
}
}  // namespace g5

using namespace g5;
extern "C" int g5_route(void const* x, void const* gate3, void* part, int blocks, void* stream) {
    RouteArgs a{};
    if (map3d(&a.w, gate3, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 2048, EXPERTS, 3, 2048, 2048 * EXPERTS, 64)) return -2;
    if (map2d(&a.x, x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 2048, blocks * 32, 2048, 32)) return -2;
    a.part = static_cast<float*>(part);
    return launch(route_kernel, dim3(4, 4, blocks), 256, T_ST * T_STAGE + T_ST * 8, static_cast<cudaStream_t>(stream), a);
}
extern "C" int g5_assign(void const* part, void const* bias, void* tid, void* weight, void* pos, void* used, void* items,
                         void* state, void const* fixed, int blocks, void* stream) {
    AssignArgs a{static_cast<float const*>(part), static_cast<float const*>(bias), static_cast<int*>(tid), static_cast<float*>(weight),
                 static_cast<u8*>(pos), static_cast<u32*>(used), static_cast<Item*>(items), static_cast<int*>(state),
                 static_cast<int const*>(fixed)};
    return launch(assign_kernel, dim3(blocks), 256, sizeof(AssignMem), static_cast<cudaStream_t>(stream), a);
}
extern "C" int g5_experts(int down, void const* x, int xrows, void const* w, void const* sw, void const* items, void const* state,
                          void* out, void const* pos, void const* weight, int blocks, void* stream) {
    ExpertArgs a{};
    const int k = down ? 512 : 2048, lines = down ? 2048 : 1024;
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    if (map3d(&a.w, w, T, 2, k, lines, EXPERTS, k, i64(k) * lines, 64) || map2d(&a.sw, sw, T, 2, k, lines, k, 64) ||
        map2d(&a.x, x, T, 2, k, xrows, k, 32))
        return -2;
    a.items = static_cast<Item const*>(items); a.state = static_cast<int const*>(state); a.out = static_cast<BF*>(out);
    a.pos = static_cast<u8 const*>(pos); a.weight = static_cast<float const*>(weight);
    auto s = static_cast<cudaStream_t>(stream);
    return down ? launch(expert_kernel<true>, dim3(blocks), 384, E_BYTES, s, a) : launch(expert_kernel<false>, dim3(blocks), 384, E_BYTES, s, a);
}
extern "C" int g5_reduce(void const* out, void const* w, void* x, void* h, int rows, void* stream) {
    ReduceArgs a{static_cast<BF const*>(out), static_cast<BF const*>(w), static_cast<BF*>(x), static_cast<BF*>(h)};
    return launch(reduce_kernel, dim3(rows), 128, 0, static_cast<cudaStream_t>(stream), a);
}
