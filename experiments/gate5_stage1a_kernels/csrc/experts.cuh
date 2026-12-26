// SPDX-License-Identifier: Apache-2.0
// The expert launch of a mixture-of-experts layer for decode steps (``moe.cu``: LLaDA2.2-mini, ``gemma.cu``: DiffusionGemma).
//
// act(y G^T) * (y U^T) and (...) D^T for every active expert, on the rows of its tokens only, and for one more expert that gets every
// row (LLaDA's shared expert, Gemma's dense MLP); then row by row the sum over the token's experts and what the model does with it up
// to the normalized input of the next layer.
// Blocks fetch units of work from a common counter, so they finish together although some experts serve many more rows than
// others; which block computes a unit does not change its result. A block goes from "up" units straight to "down" units and to the
// final sum, and waits for the units it needs with counters in device memory. The weight loads run ahead of these waits.
//
// A model ``M`` gives its sizes (EXPERTS, H, FFN, WIDE: width of the expert for every row), the activation ``act``, the choice of the
// experts if it is made in this launch (``choose``), and the work on the finished rows (``finish``, which gets the shared memory of the ring).
#pragma once
#include "g5.cuh"

namespace g5 {
constexpr int TOP = 8;                                                             // experts per row
// Words of ``state``, all 0 between launches: shares of rows decided; units handed out; finished "down" units; blocks that have left
// the wait for them. The last one is set when a wait was given up.
enum { DECIDED = 0, NEXT = 1, DOWNS = 2, LEFT = 3, LOST = 4 };
struct ExpertArgs {
    CUtensorMap up, down;           // [expert][2 FFN][H], gate lines and then up lines; [expert][H][FFN]
    CUtensorMap wup, wdown;         // the expert for every row: [2 WIDE][H]; [H][WIDE]
    CUtensorMap row, rows, wrows;   // normalized rows [rows][H], one or 32 rows per load; those of the expert for every row
    CUtensorMap acts, wacts;        // activations [items * CAP][FFN] and [rows][WIDE], 32 rows per load
    u8* use;                        // [EXPERTS][stride]: byte x = which of the rows 4 x ... 4 x + 3 use the expert, one bit each
    int *state, *done;              // see above; [item] finished "up" units, 0 between launches
    BF *act, *wact, *out;           // ``acts``, ``wacts``; weighted expert outputs [rows][8 choices, the expert for every row][H]
    int* tid;                       // [rows][8] experts, best first
    float* weight;                  // [rows][8]
    BF *x, *h;                      // residual rows (in place); normalized rows for the next sublayer
    BF const* wn[4];                // norm weights: of the next sublayer; Gemma: of the MLP's and the experts' outputs, of their sum, of the next layer
    int m;                          // rows
    bool once;                      // no weights are needed twice
    // LLaDA
    float const *score, *best, *bias;       // see ``RouteArgs``
    int const* fixed;               // recorded experts [rows][8] or null (timing with a fixed assignment)
    int share;                      // rows per entry of ``best``
    // Gemma
    float scalar;                   // of the layer
};
struct Share { int at; float w; };                                                 // row of ``out`` (-1: none) and weight of an item's row
struct Unit { int kind, i, rows, c; };                                             // 0 up, 1 down, + 2: expert for every row, -1 no more; item, its rows; place
// Shared memory for items of up to 32 NT rows in passes of up to MB row blocks
template <class M_, int NT_, int MB_> struct Ring {
    using M = M_;
    static constexpr int NT = NT_, MB = MB_, CAP = 32 * NT, W = 16384, STAGE = W + NT * 4096, OUT = NT * 4096, INFO = CAP * 8;
    static constexpr int MOST = M::EXPERTS + (8 + 1) * 32 * MB / CAP, LISTS = M::EXPERTS * MB * 4 + (MOST + 1) / 2 * 8;
    static constexpr int FIT = (SMEM_MAX - OUT - LISTS - 128 - M::AREA) / (STAGE + INFO + 32), ST = FIT < 16 ? FIT : 16;
    static constexpr int OUTS = ST * STAGE, ROWS = OUTS + OUT, ITEMS = ROWS + M::EXPERTS * MB * 4, INFOS = ROWS + LISTS, NEWS = INFOS + ST * INFO,
                         BAR = NEWS + ST * 16, SUM = BAR + 2 * ST * 8, CLAIMS = SUM + M::AREA, BYTES = CLAIMS + 8 * 4;
    static_assert(BYTES <= SMEM_MAX && M::SCRATCH <= OUTS && M::AREA >= 32 && M::AREA % 8 == 0);
};

G5D bool until(int const* p, int want, int* lost) {                                // a wrong table must not hang the device
    const long long t0 = clock64();
    while (int(fresh(reinterpret_cast<u32 const*>(p))) != want)
        if (clock64() - t0 > 2000000000ll) { *lost = 1; return false; }
    return true;
}
// Every active expert's rows as bit masks, and the items: first the ``wide`` ones of the expert for every row, then up to CAP rows of an
// active expert each. An item is packed as expert | piece << 10 | rows << 20. Returns their number.
template <class G> G5D int make_list(ExpertArgs const& a, char* buf, int wide, int t) {
    constexpr int EXPERTS = G::M::EXPERTS;
    const int lane = t & 31, wp = t >> 5, nb = a.m >> 5, stride = 16 * ((nb + 1) >> 1);
    u32(*rows)[G::MB] = reinterpret_cast<u32(*)[G::MB]>(buf + G::ROWS);
    int *item = reinterpret_cast<int*>(buf + G::ITEMS), *base = reinterpret_cast<int*>(buf + G::SUM);
    int n = 0;
    if (t < EXPERTS) {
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
    int off = wide + sum - need, all = wide;
#pragma unroll
    for (int w = 0; w < 8; ++w) { if (w < wp) off += base[w]; all += base[w]; }
    for (int j = 0; j < need; ++j) item[off + j] = t | j << 10 | min(G::CAP, n - j * G::CAP) << 20;
    if (t < wide) item[t] = EXPERTS | t << 10 | min(G::CAP, a.m - t * G::CAP) << 20;
    __syncthreads();
    return all;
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

// The outputs of row ``r``: UNITS pieces of 8 channels, dealt to 128 threads (``p``), for each of the row's choices and the expert for every row
template <int N, int UNITS> G5D void choices(ExpertArgs const& a, int r, int p, uint4 (&o)[N][TOP + 1]) {
#pragma unroll
    for (int i = 0; i < N; ++i)
#pragma unroll
        for (int k = 0; k <= TOP; ++k)
            if (p + 128 * i < UNITS) o[i][k] = seen4(a.out + (i64(r) * 9 + k) * (8 * UNITS) + 8 * (p + 128 * i));
}
G5D uint4 sum_of(uint4 const (&o)[TOP + 1]) {                                     // over the choices, in FP32; the result in BF16
    float y[8] = {};
#pragma unroll
    for (int k = 0; k < TOP; ++k) {
        y[0] += lo(o[k].x); y[1] += hi(o[k].x); y[2] += lo(o[k].y); y[3] += hi(o[k].y);
        y[4] += lo(o[k].z); y[5] += hi(o[k].z); y[6] += lo(o[k].w); y[7] += hi(o[k].w);
    }
    return make_uint4(pack2(y[0], y[1]), pack2(y[2], y[3]), pack2(y[4], y[5]), pack2(y[6], y[7]));
}

template <class G> __global__ void __launch_bounds__(256, 1) expert_kernel(const __grid_constant__ ExpertArgs a) {
    using M = typename G::M;
    constexpr int NT = G::NT, CAP = G::CAP, ST = G::ST, H = M::H, UP = M::FFN / 64, WUP = M::WIDE / 64, DOWN_UNITS = H / 128;
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + G::BAR), *empty = full + ST;
    Unit* news = reinterpret_cast<Unit*>(buf + G::NEWS);                           // the unit that starts in a stage
    int volatile* claims = reinterpret_cast<int volatile*>(buf + G::CLAIMS);       // the block's units as the loader fetches them, tagged with their number
    const int t = threadIdx.x, lane = t & 31, me = blockIdx.x, grid = gridDim.x, nb = a.m >> 5, p = t & 127, wide = (a.m + CAP - 1) / CAP;
    if (t == 128)
        for (int s = 0; s < ST; ++s) { mbar_init(full + s, 4); mbar_init(empty + s, 4); }
    if (t < 8) claims[t] = -1;
    __syncthreads();
    // The first units belong to the expert for every row, so the blocks that get them know their weights already.
    const int early = M::AHEAD && me < wide * WUP ? min(ST, H / 64) : 0;
    auto load_up = [&](CUtensorMap const* w, int width, int s, int ks, int c, int e) {
        tma3(w, buf + s * G::STAGE, full + s, ks * 64, c * 64, e, a.once);
        tma3(w, buf + s * G::STAGE + 8192, full + s, ks * 64, width + c * 64, e, a.once);
    };
    if (t == 128)
#pragma unroll 1
        for (int s = 0; s < early; ++s) load_up(&a.wup, M::WIDE, s, s, me % WUP, 0);
    in_order();
    const bool ok = M::choose(a, buf, t);                                          // which experts, for which rows
    const int items = ok ? make_list<G>(a, buf, wide, t) : 0;
    int const* item = reinterpret_cast<int const*>(buf + G::ITEMS);
    int s = 0;
    u32 ph = 0;
    auto next = [&] { if (++s == ST) { s = 0; ph ^= 1; } };
    if (t >= 128) {                                                                // ---------------- loader
        // Units: an "up" unit makes 64 channels of an item's activations, a "down" unit 128 output channels. Blocks fetch them in this
        // order, one ahead of need, since the counter answers late.
        const int wups = min(items, wide) * WUP, ups = wups + (items - min(items, wide)) * UP, units = ups + items * DOWN_UNITS, j = p >> 5, r = 4 * lane + j;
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
            const int v = down ? u - ups : u < wups ? u : u - wups, per = down ? DOWN_UNITS : u < wups ? WUP : UP;
            const int i = v / per + (down || u < wups ? 0 : wide), c = v % per;
            const int z = item[i], e = z & 1023, first = (z >> 10 & 1023) * CAP, n = z >> 20, tiles = (n + 31) >> 5;
            const bool shared = i < wide, box = shared || nb == 1, live = r < n;                 // ``shared``: every row; ``box``: consecutive rows
            const int row = !live ? 0 : box ? first + r : nth_row(reinterpret_cast<u32 const*>(buf + G::ROWS) + e * G::MB, first + r, nb);
            const Unit unit{int(down) + 2 * int(shared), i, n, c};
            if (!down) {
                CUtensorMap const* w = shared ? &a.wup : &a.up;
                const bool single = live && !box, many = box && lane == 0 && j < tiles;
#pragma unroll 1
                for (int ks = 0; ks < H / 64; ++ks, next()) {
                    mbar_wait(empty + s, ph ^ 1);
                    char* b = buf + s * G::STAGE;
                    if (t == 128) {
                        if (ks == 0) news[s] = unit;
                        mbar_expect(full + s, G::W + (box ? tiles * 4096 : n * 128));
                        if (k > 0 || ks >= early) load_up(w, shared ? M::WIDE : M::FFN, s, ks, c, shared ? 0 : e);
                    }
                    if (single) tma2(&a.row, b + G::W + r * 128, full + s, ks * 64, row);
                    if (many) tma2(shared ? &a.wrows : &a.rows, b + G::W + j * 4096, full + s, ks * 64, first + 32 * j);
                    if (j && lane == 0) mbar_arrive(full + s);
                }
            } else {
                CUtensorMap const* w = shared ? &a.wdown : &a.down;
                const int steps = shared ? WUP : UP;
                const uint4 e0 = seen4(a.tid + row * TOP), e1 = seen4(a.tid + row * TOP + 4);
                const float4 w0 = as_float4(seen4(a.weight + row * TOP)), w1 = as_float4(seen4(a.weight + row * TOP + 4));
                ++downs;
                if (j == 1) {                                                      // the activations must be complete
                    if (lane == 0) until(a.done + i, steps, a.state + LOST);
                    __syncwarp();
                    proxy_fence_all();
                }
#pragma unroll 1
                for (int ks = 0; ks < steps; ++ks, next()) {
                    mbar_wait(empty + s, ph ^ 1);
                    char* b = buf + s * G::STAGE;
                    if (t == 128) {
                        if (ks == 0) news[s] = unit;
                        mbar_expect(full + s, G::W + tiles * 4096);
                        tma3(w, b, full + s, ks * 64, c * 128, shared ? 0 : e, a.once);
                        tma3(w, b + 8192, full + s, ks * 64, c * 128 + 64, shared ? 0 : e, a.once);
                    }
                    if (j == 1 && lane < tiles) tma2(shared ? &a.wacts : &a.acts, b + G::W + lane * 4096, full + s, ks * 64, i * CAP + 32 * lane);
                    if (ks == steps - 1 && r < CAP) {                           // where the rows of the result go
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
            const int steps = !DOWN ? H / 64 : u.kind & 2 ? WUP : UP;
            float A[16 * NT], B[16 * NT];                                          // the first or second 64 of the unit's channels
            int prev = -1;
            auto multiply = [&](auto rows_) {
                constexpr int N = decltype(rows_)::value;
                auto &a = reinterpret_cast<float(&)[N / 2]>(A), &b = reinterpret_cast<float(&)[N / 2]>(B);
                pin(a); pin(b);
#pragma unroll 1
                for (int ks = 0; ks < steps; ++ks) {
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
            BF* acts = (u.kind & 2 ? a.wact + i64(u.i) * CAP * M::WIDE : a.act + i64(u.i) * CAP * M::FFN) + u.c * 64;
            const int pitch = u.kind & 2 ? M::WIDE : M::FFN;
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
                                y = M::act(pack2(A[q], A[q + 1]), pack2(B[q], B[q + 1]));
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
                            *reinterpret_cast<uint4*>(acts + r * pitch + ch) = v;
                        } else {
                            const int at = info[r].at;
                            if (at >= 0) *reinterpret_cast<uint4*>(a.out + i64(at) * H + u.c * 128 + set * 64 + ch) = v;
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
            if (u.kind & 1) work(std::true_type{}, u);
            else work(std::false_type{}, u);
            if (!(u.kind & 1)) publish(a.done + u.i, 1);
        }
    }
    // ---------------------------------------------------------------- the finished rows, once all "down" units are done
    int left = 0;
    M::finish(a, buf, reinterpret_cast<float*>(buf + G::SUM), t, [&] {
        __syncthreads();
        if (t == 0) until(a.state + DOWNS, DOWN_UNITS * items, a.state + LOST);
        __syncthreads();
        if (t == 0) left = atomicAdd(a.state + LEFT, 1);                           // (its answer is not needed before the end)
    });
    for (int i = t * grid + me; i < items; i += 256 * grid) a.done[i] = 0;
    if (t == 0 && left == grid - 1) a.state[LEFT] = a.state[DOWNS] = a.state[NEXT] = a.state[DECIDED] = 0;                  // nobody waits any more
}
template <class M> int weight_maps(ExpertArgs& a, void const* up, void const* down, void const* wup, void const* wdown) {
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    constexpr i64 H = M::H, F = M::FFN, W = M::WIDE;
    return map3d(&a.up, up, T, 2, H, 2 * F, M::EXPERTS, H, H * 2 * F, 64) || map3d(&a.down, down, T, 2, F, H, M::EXPERTS, F, F * H, 64) ||
           map3d(&a.wup, wup, T, 2, H, 2 * W, 1, H, H * 2 * W, 64) || map3d(&a.wdown, wdown, T, 2, W, H, 1, W, W * H, 64);
}
}  // namespace g5
