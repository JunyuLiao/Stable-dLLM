// SPDX-License-Identifier: Apache-2.0
// Small per-layer kernels. Each one replaces a chain of generic tensor operations with one launch and keeps the model's
// own BF16 rounding after every operation, so results differ from the reference only by the order of FP32 sums.
#include "g5.cuh"

namespace g5 {
G5D float sq8(uint4 v) {
    float s = lo(v.x) * lo(v.x);
    s = fmaf(hi(v.x), hi(v.x), s);
    s = fmaf(lo(v.y), lo(v.y), s); s = fmaf(hi(v.y), hi(v.y), s);
    s = fmaf(lo(v.z), lo(v.z), s); s = fmaf(hi(v.z), hi(v.z), s);
    s = fmaf(lo(v.w), lo(v.w), s); s = fmaf(hi(v.w), hi(v.w), s);
    return s;
}
G5D u32 norm2(u32 x, u32 w, float f) { return pack2(bf(lo(x) * f) * lo(w), bf(hi(x) * f) * hi(w)); }
G5D uint4 norm8(uint4 x, uint4 w, float f) {
    return make_uint4(norm2(x.x, w.x, f), norm2(x.y, w.y, f), norm2(x.z, w.z, f), norm2(x.w, w.w, f));
}

// ------------------------------------------------------------------------------------------------ RMS norm of rows
struct RmsArgs { BF const *x, *w; BF* y; i64 ldx, ldy; int h; };
template <int CH> __global__ void __launch_bounds__(128) rms_kernel(RmsArgs a) {   // CH * 1024 = row width
    in_order();
    __shared__ float part[4];
    const int t = threadIdx.x, r = blockIdx.x;
    uint4 const* x = reinterpret_cast<uint4 const*>(a.x + i64(r) * a.ldx);
    uint4 v[CH];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < CH; ++i) v[i] = x[t + 128 * i];
#pragma unroll
    for (int i = 0; i < CH; ++i) s += sq8(v[i]);
    s = shfl_sum<5>(s);
    if ((t & 31) == 0) part[t >> 5] = s;
    __syncthreads();
    s = (part[0] + part[1]) + (part[2] + part[3]);
    const float f = rsqrtf(s / float(a.h) + 1e-6f);
    uint4 const* w = reinterpret_cast<uint4 const*>(a.w);
    uint4* y = reinterpret_cast<uint4*>(a.y + i64(r) * a.ldy);
#pragma unroll
    for (int i = 0; i < CH; ++i) y[t + 128 * i] = norm8(v[i], w[t + 128 * i], f);
}

// ------------------------------------------------------------------------------------------------ q / k / v epilogue
struct QkvArgs {
    BF const *qkv, *wq, *wk, *cs;   // [rows][heads_total * 128]; [128] x 2; [position][2][pairs] cos, sin
    BF *q, *k, *v;                  // [row block * nkv][4][32][128]; caches [slot * nkv][cap][128]
    u8* k8;                         // FP8 copy [slot * nkv][cap8][128] or null
    float const* chan;              // [slot * nkv][128] channel scales
    RowBlock const* rb;
    i64 ldkv, ldk8;
    int nh, nkv, pairs, only;       // only: 0 all heads, 1 queries only (qkv holds queries), 2 keys and values only
};
G5D u32 rot2(u32 y, u32 z, u32 c, u32 s, bool first) {                              // z = partner half
    const float a = first ? -lo(z) : lo(z), b = first ? -hi(z) : hi(z);
    return pack2(bf(lo(y) * lo(c)) + bf(a * lo(s)), bf(hi(y) * hi(c)) + bf(b * hi(s)));
}
G5D u32 shx(u32 x, int m) { return __shfl_xor_sync(0xffffffff, x, m); }

template <int PAIRS> __global__ void __launch_bounds__(128) qkv_kernel(QkvArgs a) {
    in_order();
    const int t = threadIdx.x, lane = t & 31, c = lane & 15, col = blockIdx.x, b = blockIdx.y;
    const RowBlock rb = a.rb[b];
    const int h = a.only == 2 ? col + a.nh : col, total = a.only == 1 ? a.nh : a.only == 2 ? 2 * a.nkv : a.nh + 2 * a.nkv;
    const int kind = h < a.nh ? 0 : h < a.nh + a.nkv ? 1 : 2;
    const int kv = rb.slot * a.nkv + (h - a.nh) % a.nkv, pc = c & (PAIRS / 8 - 1);
    const bool turn = c < PAIRS / 4, first = (c & (PAIRS / 8)) == 0;
    const uint4 w = kind == 2 ? make_uint4(0, 0, 0, 0) : reinterpret_cast<uint4 const*>(kind ? a.wk : a.wq)[c];
    float ch[8];
    const bool fp8 = kind == 1 && a.k8 && (rb.flags & RB_STORE8);
    if (fp8)
#pragma unroll
        for (int i = 0; i < 8; ++i) ch[i] = a.chan[i64(kv) * 128 + 8 * c + i];
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        const int row = it * 8 + (t >> 5) * 2 + (lane >> 4);
        const i64 pos = rb.start + row;
        uint4 x = *reinterpret_cast<uint4 const*>(a.qkv + (i64(b) * 32 + row) * total * 128 + col * 128 + 8 * c);
        if (kind == 2) {
            *reinterpret_cast<uint4*>(a.v + kv * a.ldkv + pos * 128 + 8 * c) = x;
            continue;
        }
        x = norm8(x, w, rsqrtf(shfl_sum<4>(sq8(x)) / 128.f + 1e-6f));
        const uint4 z = make_uint4(shx(x.x, PAIRS / 8), shx(x.y, PAIRS / 8), shx(x.z, PAIRS / 8), shx(x.w, PAIRS / 8));
        if (turn) {
            uint4 const* cs = reinterpret_cast<uint4 const*>(a.cs + pos * 2 * PAIRS);
            const uint4 co = cs[pc], si = cs[PAIRS / 8 + pc];
            x = make_uint4(rot2(x.x, z.x, co.x, si.x, first), rot2(x.y, z.y, co.y, si.y, first),
                           rot2(x.z, z.z, co.z, si.z, first), rot2(x.w, z.w, co.w, si.w, first));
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
            for (int i = 0; i < 8; i += 2) {
                const float2 g = make_float2(fminf(fmaxf(f[i] / ch[i], -448.f), 448.f),
                                             fminf(fmaxf(f[i + 1] / ch[i + 1], -448.f), 448.f));
                const __nv_fp8x2_storage_t p = __nv_cvt_float2_to_fp8x2(g, __NV_SATFINITE, __NV_E4M3);
                y[i >> 2] |= u32(p) << (8 * (i & 2));
            }
            *reinterpret_cast<uint2*>(a.k8 + kv * a.ldk8 + pos * 128 + 8 * c) = make_uint2(y[0], y[1]);
        }
    }
}

// ------------------------------------------------------------------------------------------------ head reduction
// gemm mode 3 leaves, per 128-token slice of the vocabulary and row, the three largest logits and the slice's sum of
// exponentials. This merges the slices of a row: top-3 (ties: lowest token) and the probability of the best token.
struct Slice { float v[3]; float z; int id[3]; int spare; };                       // z = sum exp(logit - v[0])
G5D void top_push(float (&v)[3], int (&id)[3], float x, int i) {
    if (x > v[0] || (x == v[0] && i < id[0])) { v[2] = v[1]; id[2] = id[1]; v[1] = v[0]; id[1] = id[0]; v[0] = x; id[0] = i; }
    else if (x > v[1] || (x == v[1] && i < id[1])) { v[2] = v[1]; id[2] = id[1]; v[1] = x; id[1] = i; }
    else if (x > v[2] || (x == v[2] && i < id[2])) { v[2] = x; id[2] = i; }
}
__global__ void __launch_bounds__(128) head_kernel(Slice const* in, int slices, int rows, int* ids, float* conf) {
    in_order();
    __shared__ Slice one[128];
    const int r = blockIdx.x, t = threadIdx.x;
    float v[3] = {-INFINITY, -INFINITY, -INFINITY}, z = 0.f, m = -INFINITY;
    int id[3] = {INT32_MAX, INT32_MAX, INT32_MAX};
    for (int s = t; s < slices; s += 128) {
        const Slice x = in[i64(s) * rows + r];
        const float mm = fmaxf(m, x.v[0]);
        z = z * expf(m - mm) + x.z * expf(x.v[0] - mm);
        if (m == -INFINITY) z = x.z;
        m = mm;
#pragma unroll
        for (int j = 0; j < 3; ++j) top_push(v, id, x.v[j], x.id[j]);
    }
    Slice y;
#pragma unroll
    for (int j = 0; j < 3; ++j) { y.v[j] = v[j]; y.id[j] = id[j]; }
    y.z = z; y.spare = 0;
    one[t] = y;
    __syncthreads();
    if (t) return;
    for (int s = 1; s < 128; ++s) {
        const Slice x = one[s];
        if (x.v[0] == -INFINITY) continue;
        const float mm = fmaxf(m, x.v[0]);
        z = z * expf(m - mm) + x.z * expf(x.v[0] - mm);
        m = mm;
        for (int j = 0; j < 3; ++j) top_push(v, id, x.v[j], x.id[j]);
    }
    for (int j = 0; j < 3; ++j) ids[r * 3 + j] = id[j];
    conf[r] = 1.f / z;
}
}  // namespace g5

using namespace g5;
extern "C" int g5_rms(void const* x, void const* w, void* y, int rows, int h, i64 ldx, i64 ldy, void* stream) {
    RmsArgs a{static_cast<BF const*>(x), static_cast<BF const*>(w), static_cast<BF*>(y), ldx, ldy, h};
    auto s = static_cast<cudaStream_t>(stream);
    if (h != 4096 && h != 2048) return -1;
    return launch(h == 4096 ? rms_kernel<4> : rms_kernel<2>, dim3(rows), 128, 0, s, a);
}
extern "C" int g5_qkv(void const* qkv, void const* wq, void const* wk, void const* cs, void* q, void* k, void* v, void* k8,
                      void const* chan, void const* rb, int blocks, i64 cap, i64 cap8, int nh, int nkv, int pairs, int only,
                      void* stream) {
    QkvArgs a{static_cast<BF const*>(qkv), static_cast<BF const*>(wq), static_cast<BF const*>(wk), static_cast<BF const*>(cs),
              static_cast<BF*>(q), static_cast<BF*>(k), static_cast<BF*>(v), static_cast<u8*>(k8),
              static_cast<float const*>(chan), static_cast<RowBlock const*>(rb), cap * 128, cap8 * 128, nh, nkv, pairs, only};
    const dim3 grid(only == 1 ? nh : only == 2 ? 2 * nkv : nh + 2 * nkv, blocks);
    auto s = static_cast<cudaStream_t>(stream);
    if (pairs != 64 && pairs != 32) return -1;
    return launch(pairs == 64 ? qkv_kernel<64> : qkv_kernel<32>, grid, 128, 0, s, a);
}
extern "C" int g5_head(void const* slices, int nslices, int rows, void* ids, void* conf, void* stream) {
    return launch(head_kernel, dim3(rows), 128, 0, static_cast<cudaStream_t>(stream), static_cast<Slice const*>(slices), nslices, rows, static_cast<int*>(ids), static_cast<float*>(conf));
}
// Whether kernels launched from now on may overlap with the one before them (default: yes). Used by the timing ablation.
extern "C" int g5_overlap(int on, void* stream) {
    overlap() = on;
    return 0;
}
