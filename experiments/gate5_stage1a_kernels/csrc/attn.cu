// SPDX-License-Identifier: Apache-2.0
// Exact grouped-query attention for block-diffusion decode steps (head width 128, 4 query heads per KV head, 32 rows).
//
// A query group is the 4 heads x 32 rows = 128 rows that share a KV head, so every key and value tile (64 tokens) is read
// from HBM once per KV head, also when the four heads keep different tiles: a tile is loaded if any head keeps it, and a
// head that did not keep it gives it zero weight. The same kernel therefore runs
//   * dense passes          every tile, all heads;
//   * sparse passes         a list of (tile, 4-bit head mask) entries, with token 0 folded in exactly (no copy) for the
//                           heads that did not keep tile 0;
//   * token-masked passes   one 64-bit mask per tile, head and half block (16 rows), used only to evaluate other methods.
//
// Work arrives as a table of segments in device memory (``Seg``), so one captured graph serves any lengths, lists and mix
// of requests, and the host or the selection kernel can balance the load: a block runs the segments
// ``segs[block][0], segs[block][1], ...`` up to the first one with ``qg < 0``. A segment that covers its whole list writes
// the output directly; otherwise it writes a partial result that ``merge_kernel`` combines.
#include "g5.cuh"

namespace g5 {
struct AttnArgs {
    CUtensorMap q, k, v;            // [qgroup, 128, 128], [kv, cap, 128] x 2
    BF const *qp, *kp, *vp;
    Seg const* segs;                // [block][stride]
    u32 const* lists;               // [list][list_cap]  (tile << 4) | head mask
    u64 const* bits;                // [list][tile][8] token masks of (head, 16 rows) (token-masked mode)
    BF* out;                        // [row block][32][heads][128]
    float *part, *lse;              // [slot][128][128], [slot][128] (log2 units)
    i64 ldkv;                       // elements between KV heads
    int stride, list_cap, nkv;
    float scale2;                   // softmax scale * log2(e)
};
struct Stage { int entry, keys, pad[2]; u64 bits[8]; };

constexpr int A_ST = 5, A_KV = 32768, A_Q = A_ST * A_KV, A_META = A_Q + 2 * 32768, A_SEG = A_META + A_ST * int(sizeof(Stage)),
              A_BAR = A_SEG + 2 * int(sizeof(Seg)), A_BYTES = A_BAR + (2 * A_ST + 4) * 8;

template <int MODE> __global__ void __launch_bounds__(384, 1) attn_kernel(const __grid_constant__ AttnArgs a) {
    in_order();
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + A_BAR), *empty = full + A_ST, *qfull = empty + A_ST, *qempty = qfull + 2;
    Stage* meta = reinterpret_cast<Stage*>(buf + A_META);
    Seg* seg = reinterpret_cast<Seg*>(buf + A_SEG);
    const int t = threadIdx.x, wg = t >> 7;
    if (t == 256) {
        for (int s = 0; s < A_ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 8); }
        for (int s = 0; s < 2; ++s) { mbar_init(qfull + s, 1); mbar_init(qempty + s, 8); }
    }
    __syncthreads();
    int s = 0;
    u32 ph = 0;
    // ---------------------------------------------------------------- producer: one warp, lane 0 issues the loads
    if (wg == 2) {
        regs_dec<40>();
        if (t >= 288) return;
        const int lane = t & 31;
        for (int k = 0;; ++k) {
            const Seg w = a.segs[i64(blockIdx.x) * a.stride + k];
            const int b = k & 1;
            const u32 qph = (k >> 1) & 1;
            if (lane == 0) {
                mbar_wait(qempty + b, qph ^ 1);
                seg[b] = w;
                if (w.qg < 0) {
                    mbar_arrive(qfull + b);
                } else {
                    mbar_expect(qfull + b, 32768);
                    for (int i = 0; i < 4; ++i) tma3(&a.q, buf + A_Q + b * 32768 + i * 8192, qfull + b, (i & 1) * 64, (i >> 1) * 64, w.qg);
                }
            }
            if (w.qg < 0) return;
            for (int i = w.begin; i < w.end; i += 32) {
                u32 mine = 0;
                if (MODE && w.list >= 0 && i + lane < w.end) mine = a.lists[i64(w.list) * a.list_cap + i + lane];
                for (int j = 0; j < 32 && i + j < w.end; ++j) {
                    const u32 e = MODE && w.list >= 0 ? __shfl_sync(0xffffffff, mine, j) : (u32(i + j) << 4) | 15u;
                    if (lane == 0) {
                        const int key = int(e >> 4) * 64;
                        const bool masked = MODE == 2 && w.list >= 0;
                        mbar_wait(empty + s, ph ^ 1);
                        meta[s].entry = int(e);
                        meta[s].keys = min(64, w.len - key);
                        mbar_expect(full + s, A_KV + (masked ? 64 : 0));
                        char* d = buf + s * A_KV;
                        tma3(&a.k, d, full + s, 0, key, w.kv);
                        tma3(&a.k, d + 8192, full + s, 64, key, w.kv);
                        tma3(&a.v, d + 16384, full + s, 0, key, w.kv);
                        tma3(&a.v, d + 24576, full + s, 64, key, w.kv);
                        if (masked) bulk(meta[s].bits, a.bits + (i64(w.list) * a.list_cap + (e >> 4)) * 8, 64, full + s);
                    }
                    if (++s == A_ST) { s = 0; ph ^= 1; }
                }
            }
        }
    }
    // ---------------------------------------------------------------- consumers: two warpgroups of 2 heads x 32 rows
    regs_inc<232>();
    const int tt = t & 127, lane = tt & 31, wp = tt >> 5, t0 = lane & 3, t1 = lane >> 2;
    const int head = 2 * wg + (wp >> 1), pair = 3 << (2 * wg);                     // the head is constant within a warp
    for (int k = 0;; ++k) {
        const int b = k & 1;
        mbar_wait(qfull + b, (k >> 1) & 1);
        const Seg w = seg[b];
        if (w.qg < 0) return;
        const int n = w.end - w.begin;
        float O[64], m[2] = {-1e30f, -1e30f}, z[2] = {0.f, 0.f}, r[2] = {1.f, 1.f};
        if (MODE == 1 && (w.fold >> head) & 1) {                                   // token 0: first term of the softmax
            BF const *k0 = a.kp + w.kv * a.ldkv, *v0 = a.vp + w.kv * a.ldkv;
            BF const* q = a.qp + (i64(w.qg) * 128 + wg * 64 + wp * 16 + t1) * 128;
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int c = 8 * i + 2 * t0;
                const u32 kk = *reinterpret_cast<u32 const*>(k0 + c), vv = *reinterpret_cast<u32 const*>(v0 + c);
                const u32 qa = *reinterpret_cast<u32 const*>(q + c), qb = *reinterpret_cast<u32 const*>(q + 8 * 128 + c);
                d0 += lo(qa) * lo(kk) + hi(qa) * hi(kk);
                d1 += lo(qb) * lo(kk) + hi(qb) * hi(kk);
                O[4 * i] = O[4 * i + 2] = lo(vv);
                O[4 * i + 1] = O[4 * i + 3] = hi(vv);
            }
            m[0] = shfl_sum<2>(d0);
            m[1] = shfl_sum<2>(d1);
            z[0] = z[1] = 1.f;
        } else {
#pragma unroll
            for (int i = 0; i < 64; ++i) O[i] = 0.f;
        }
        const u32 q0 = sp(buf) + A_Q + b * 32768 + wg * 16384;
        const u64 dq[2] = {desc(q0), desc(q0 + 8192)};
        auto next = [&] { if (++s == A_ST) { s = 0; ph ^= 1; } };
        auto release = [&](int x) { if (lane == 0) mbar_arrive(empty + x); };
        // S = Q K^T for the tile in stage ``x``; O += P V for the tile in stage ``x``
        auto score = [&](float(&S)[32], int x) {
            const u32 y = sp(buf) + x * A_KV;
            const u64 dk[2] = {desc(y), desc(y + 8192)};
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q) mma_ss<64>(dq[h] + 2 * q, dk[h] + 2 * q, S, h | q);
            wg_commit();
        };
        auto gather = [&](u32 const* P, int x) {
            const u64 dv = desc(sp(buf) + x * A_KV + 16384, 8192);
#pragma unroll
            for (int c = 0; c < 4; ++c) mma_rs<128>(P + 4 * c, dv + c * 128, O);
            wg_commit();
        };
        // online softmax of one tile, in place: S becomes the weights relative to the new running maximum
        auto soft = [&](float(&S)[32], int x) {
            const int e = meta[x].entry, nk = meta[x].keys;
            r[0] = r[1] = 1.f;
            if (!((e >> head) & 1)) {
#pragma unroll
                for (int j = 0; j < 32; ++j) S[j] = 0.f;
                return;
            }
            if (MODE == 2 && w.list >= 0) {
                const u64 keep = meta[x].bits[4 * wg + wp];
#pragma unroll
                for (int j = 0; j < 32; ++j)
                    if (!((keep >> (8 * (j >> 2) + 2 * t0 + (j & 1))) & 1)) S[j] = -INFINITY;
            }
            if (nk < 64) {
#pragma unroll
                for (int j = 0; j < 32; ++j)
                    if (8 * (j >> 2) + 2 * t0 + (j & 1) >= nk) S[j] = -INFINITY;
            }
            if (MODE == 2 && w.fold > (e >> 4) * 64) {
#pragma unroll
                for (int j = 0; j < 32; ++j)
                    if ((e >> 4) * 64 + 8 * (j >> 2) + 2 * t0 + (j & 1) < w.fold) S[j] = -INFINITY;
            }
#pragma unroll
            for (int v1 = 0; v1 < 2; ++v1) {
                float mx = S[2 * v1];
#pragma unroll
                for (int j = 1; j < 16; ++j) mx = fmaxf(mx, S[4 * (j >> 1) + 2 * v1 + (j & 1)]);
                mx = fmaxf(shfl_max<2>(mx), m[v1]);
                r[v1] = ex2((m[v1] - mx) * a.scale2);
                m[v1] = mx;
                const float c = -mx * a.scale2;
                float y = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float& p = S[4 * (j >> 1) + 2 * v1 + (j & 1)];
                    p = ex2(fmaf(p, a.scale2, c));
                    y += p;
                }
                z[v1] = fmaf(z[v1], r[v1], shfl_sum<2>(y));
            }
        };
        auto settle = [&](float const(&S)[32], u32(&P)[16]) {                      // no WGMMA is in flight here
            if (r[0] != 1.f || r[1] != 1.f) {
#pragma unroll
                for (int v2 = 0; v2 < 16; ++v2) {
                    O[4 * v2] *= r[0]; O[4 * v2 + 1] *= r[0];
                    O[4 * v2 + 2] *= r[1]; O[4 * v2 + 3] *= r[1];
                }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) P[j] = pack2(S[2 * j], S[2 * j + 1]);
        };
        // stages that neither head of this warpgroup keeps are only released
        auto wanted = [&] {
            mbar_wait(full + s, ph);
            if (!MODE || (meta[s].entry & pair)) return true;
            release(s);
            next();
            return false;
        };
        for (int i = 0;;) {                                                        // one round = a chain of overlapped tiles
            while (i < n && !wanted()) ++i;
            if (i == n) break;
            u32 P[16];
            {
                float S[32];
                pin(S);
                wg_fence();
                score(S, s);
                wg_wait<0>();
                pin(S);
                soft(S, s);
                settle(S, P);
            }
            int prev = s;
            next();
            // The chain still holds stage ``prev``. When the ring comes back to it (only skipped tiles since), the loader waits
            // for that stage, so the chain ends here and releases it.
            for (++i; i < n && (!MODE || s != prev); ++i) {
                if (!wanted()) continue;
                float S[32];
                pin(S); pin(P); pin(O);
                wg_fence();
                score(S, s);
                gather(P, prev);
                wg_wait<1>();
                pin(S);
                soft(S, s);                                                        // P V of the previous tile is running
                wg_wait<0>();
                pin(O); pin(P);
                release(prev);
                settle(S, P);
                prev = s;
                next();
            }
            pin(P); pin(O);
            wg_fence();
            gather(P, prev);
            wg_wait<0>();
            pin(O);
            release(prev);
        }
        // -------------------------------------------------------- epilogue
        const float f0 = z[0] > 0.f ? 1.f / z[0] : 0.f, f1 = z[1] > 0.f ? 1.f / z[1] : 0.f;
        if (w.part < 0) {
            BF* y = reinterpret_cast<BF*>(buf + A_Q + b * 32768 + wg * 16384);     // this warpgroup's half of the Q buffer
            bar(1 + wg, 128);                                                      // no warp multiplies with these queries any more
#pragma unroll
            for (int j = 0; j < 64; j += 2) {
                const int v1 = (j >> 1) & 1, row = t1 + 8 * v1 + 16 * wp, col = 8 * (j >> 2) + 2 * t0;
                const float f = v1 ? f1 : f0;
                *reinterpret_cast<u32*>(y + row * 128 + col) = pack2(O[j] * f, O[j + 1] * f);
            }
            bar(1 + wg, 128);
            const int rb = w.qg / a.nkv, hv = w.qg % a.nkv;
            BF* o = a.out + (i64(rb) * 32 * a.nkv * 4 + hv * 4) * 128;
            for (int j = tt; j < 1024; j += 128) {                                 // 64 rows x 16 chunks of 16 bytes
                const int row = wg * 64 + (j >> 4), h = row >> 5, rr = row & 31;
                *reinterpret_cast<uint4*>(o + (i64(rr) * a.nkv * 4 + h) * 128 + 8 * (j & 15)) =
                    reinterpret_cast<uint4 const*>(y)[j];
            }
            proxy_fence();                                                         // the loader refills this buffer
            bar(1 + wg, 128);
        } else {
            float* o = a.part + (i64(w.part) * 128 + wg * 64) * 128;
#pragma unroll
            for (int j = 0; j < 64; j += 2) {
                const int v1 = (j >> 1) & 1, row = t1 + 8 * v1 + 16 * wp, col = 8 * (j >> 2) + 2 * t0;
                const float f = v1 ? f1 : f0;
                *reinterpret_cast<float2*>(o + row * 128 + col) = make_float2(O[j] * f, O[j + 1] * f);
            }
            if (t0 == 0)
#pragma unroll
                for (int v1 = 0; v1 < 2; ++v1)
                    a.lse[i64(w.part) * 128 + wg * 64 + t1 + 8 * v1 + 16 * wp] =
                        z[v1] > 0.f ? fmaf(m[v1], a.scale2, lg2(z[v1])) : -INFINITY;
        }
        if (lane == 0) mbar_arrive(qempty + b);
    }
}

// ------------------------------------------------------------------------------------------------ merge of partial results
struct MergeArgs {
    Span const* span;               // [qgroup]
    float const *part, *lse;
    BF* out;
    float* total;                   // [qgroup][128] log2 of the softmax sum of every row, or null
    int nkv;
};
__global__ void __launch_bounds__(128) merge_kernel(MergeArgs a) {
    in_order();
    const int qg = blockIdx.y, t = threadIdx.x, row = blockIdx.x * 8 + (t >> 4), c = t & 15;
    const Span sp = a.span[qg];
    if (!sp.pieces) return;
    auto at = [&](int s) { return i64(sp.first + s) * 128 + row; };
    float m = -INFINITY, z = 0.f, y[8] = {};
    for (int s = 0; s < sp.pieces; ++s) m = fmaxf(m, a.lse[at(s)]);
    for (int s = 0; s < sp.pieces; ++s) {
        const float l = a.lse[at(s)], w = l > -INFINITY ? ex2(l - m) : 0.f;
        float4 const* p = reinterpret_cast<float4 const*>(a.part + at(s) * 128 + c * 8);
        const float4 u = p[0], v = p[1];
        z += w;
        y[0] = fmaf(w, u.x, y[0]); y[1] = fmaf(w, u.y, y[1]); y[2] = fmaf(w, u.z, y[2]); y[3] = fmaf(w, u.w, y[3]);
        y[4] = fmaf(w, v.x, y[4]); y[5] = fmaf(w, v.y, y[5]); y[6] = fmaf(w, v.z, y[6]); y[7] = fmaf(w, v.w, y[7]);
    }
    const float f = z > 0.f ? 1.f / z : 0.f;
    if (a.total && c == 0) a.total[i64(qg) * 128 + row] = z > 0.f ? m + lg2(z) : -INFINITY;
    const int rb = qg / a.nkv, h = (qg % a.nkv) * 4 + (row >> 5);
    BF* o = a.out + ((i64(rb) * 32 + (row & 31)) * a.nkv * 4 + h) * 128 + c * 8;
    *reinterpret_cast<uint4*>(o) = make_uint4(pack2(y[0] * f, y[1] * f), pack2(y[2] * f, y[3] * f),
                                              pack2(y[4] * f, y[5] * f), pack2(y[6] * f, y[7] * f));
}
}  // namespace g5

using namespace g5;
extern "C" int g5_attn(int mode, void const* q, int qgroups, void const* k, void const* v, int kvs, i64 cap, void const* segs,
                       int stride, int blocks, void const* lists, void const* bits, int list_cap, void* out, void* part,
                       void* lse, int nkv, float scale2, void* stream) {
    AttnArgs a{};
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    if (map3d(&a.q, q, T, 2, 128, 128, qgroups, 128, 128 * 128, 64) || map3d(&a.k, k, T, 2, 128, cap, kvs, 128, cap * 128, 64) ||
        map3d(&a.v, v, T, 2, 128, cap, kvs, 128, cap * 128, 64))
        return -2;
    a.qp = static_cast<BF const*>(q); a.kp = static_cast<BF const*>(k); a.vp = static_cast<BF const*>(v);
    a.segs = static_cast<Seg const*>(segs);
    a.lists = static_cast<u32 const*>(lists); a.bits = static_cast<u64 const*>(bits);
    a.out = static_cast<BF*>(out); a.part = static_cast<float*>(part); a.lse = static_cast<float*>(lse);
    a.ldkv = cap * 128; a.stride = stride; a.list_cap = list_cap; a.nkv = nkv; a.scale2 = scale2;
    auto s = static_cast<cudaStream_t>(stream);
    if (mode == 0) return launch(attn_kernel<0>, dim3(blocks), 384, A_BYTES, s, a);
    if (mode == 1) return launch(attn_kernel<1>, dim3(blocks), 384, A_BYTES, s, a);
    return launch(attn_kernel<2>, dim3(blocks), 384, A_BYTES, s, a);
}
extern "C" int g5_merge(void const* span, void const* part, void const* lse, void* out, void* total, int qgroups, int nkv,
                        void* stream) {
    MergeArgs a{static_cast<Span const*>(span), static_cast<float const*>(part), static_cast<float const*>(lse),
                static_cast<BF*>(out), static_cast<float*>(total), nkv};
    // started early, these small blocks would pile up on the first SMs that the attention kernel leaves
    return launch_in(Place{1, false}, merge_kernel, dim3(16, qgroups), 128, 0, static_cast<cudaStream_t>(stream), a);
}
