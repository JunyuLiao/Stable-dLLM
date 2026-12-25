// SPDX-License-Identifier: Apache-2.0
// Small per-layer kernels. Each one replaces a chain of generic tensor operations with one launch and keeps the model's
// own BF16 rounding after every operation, so results differ from the reference only by the order of FP32 sums.
#include "g5.cuh"

namespace g5 {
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

// ------------------------------------------------------------------------------------------------ head reduction
// gemm mode 3 leaves, per 128-token slice of the vocabulary and row, the three largest logits and the slice's sum of
// exponentials. This merges the slices of a row: top-3 (ties: lowest token) and the probability of the best token.
struct Slice { float v[3]; float z; int id[3]; int spare; };                       // z = sum exp(logit - v[0])
G5D void top_push(float (&v)[3], int (&id)[3], float x, int i) {
    if (x > v[0] || (x == v[0] && i < id[0])) { v[2] = v[1]; id[2] = id[1]; v[1] = v[0]; id[1] = id[0]; v[0] = x; id[0] = i; }
    else if (x > v[1] || (x == v[1] && i < id[1])) { v[2] = v[1]; id[2] = id[1]; v[1] = x; id[1] = i; }
    else if (x > v[2] || (x == v[2] && i < id[2])) { v[2] = x; id[2] = i; }
}
// One block per row: every thread takes a few slices, then the best three and the sum are combined along a tree.
__global__ void __launch_bounds__(256) head_kernel(Slice const* in, int slices, int rows, int* ids, float* conf) {
    in_order();
    __shared__ Slice part[8];                                                      // one per warp
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, wp = t >> 5;
    float v[3] = {-INFINITY, -INFINITY, -INFINITY}, top[8], sum[8], m = -INFINITY, z = 0.f;
    int id[3] = {INT32_MAX, INT32_MAX, INT32_MAX};
    for (int s0 = t; s0 < slices; s0 += 2048) {
        uint4 x[8], y[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int s = s0 + 256 * i;
            uint4 const* p = reinterpret_cast<uint4 const*>(in + i64(s) * rows + r);
            x[i] = s < slices ? p[0] : make_uint4(0xff800000u, 0xff800000u, 0xff800000u, 0);          // -inf: no candidates
            y[i] = s < slices ? p[1] : make_uint4(INT32_MAX, INT32_MAX, INT32_MAX, 0);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            top[i] = __uint_as_float(x[i].x); sum[i] = __uint_as_float(x[i].w);
            top_push(v, id, top[i], int(y[i].x));
            top_push(v, id, __uint_as_float(x[i].y), int(y[i].y));
            top_push(v, id, __uint_as_float(x[i].z), int(y[i].z));
        }
        const float old = m;
        m = v[0];
        z *= old > -INFINITY ? expf(old - m) : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) z += sum[i] * expf(top[i] - m);
    }
    const float mine = m;
    m = shfl_max<5>(m);
    z = shfl_sum<5>(mine > -INFINITY ? z * expf(mine - m) : 0.f);
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float w[3];
        int j[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) { w[k] = __shfl_xor_sync(0xffffffff, v[k], d); j[k] = __shfl_xor_sync(0xffffffff, id[k], d); }
#pragma unroll
        for (int k = 0; k < 3; ++k) top_push(v, id, w[k], j[k]);
    }
    if (lane == 0) part[wp] = {{v[0], v[1], v[2]}, z, {id[0], id[1], id[2]}, 0};
    __syncthreads();
    if (t) return;
#pragma unroll
    for (int w = 1; w < 8; ++w) {
#pragma unroll
        for (int k = 0; k < 3; ++k) top_push(v, id, part[w].v[k], part[w].id[k]);
    }
    z = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) z += part[w].z * expf(part[w].v[0] - v[0]);
#pragma unroll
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
extern "C" int g5_head(void const* slices, int nslices, int rows, void* ids, void* conf, void* stream) {
    return launch(head_kernel, dim3(rows), 256, 0, static_cast<cudaStream_t>(stream), static_cast<Slice const*>(slices), nslices, rows, static_cast<int*>(ids), static_cast<float*>(conf));
}
// Whether kernels launched from now on may overlap with the one before them (default: yes). Used by the timing ablation.
extern "C" int g5_overlap(int on, void* stream) {
    overlap() = on;
    return 0;
}
