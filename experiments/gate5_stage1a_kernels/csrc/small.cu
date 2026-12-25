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
extern "C" int g5_head(void const* slices, int nslices, int rows, void* ids, void* conf, void* stream) {
    return launch(head_kernel, dim3(rows), 128, 0, static_cast<cudaStream_t>(stream), static_cast<Slice const*>(slices), nslices, rows, static_cast<int*>(ids), static_cast<float*>(conf));
}
// Whether kernels launched from now on may overlap with the one before them (default: yes). Used by the timing ablation.
extern "C" int g5_overlap(int on, void* stream) {
    overlap() = on;
    return 0;
}
