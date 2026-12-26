// SPDX-License-Identifier: Apache-2.0
// Small kernels at the two ends of a pass: token embedding and the reduction of the LM head's logits.
#include "g5.cuh"

namespace g5 {
// ------------------------------------------------------------------------------------------------ embedding
// Rows of the embedding table, and the sums of squares of every 64 channels for the norm inside the first product.
template <int CH> __global__ void __launch_bounds__(128) embed_kernel(i64 const* ids, BF const* table, BF* x, float* sq) {
    in_order();                                                                    // CH * 1024 = row width; one block per row
    const int t = threadIdx.x, r = blockIdx.x;
    uint4 const* e = reinterpret_cast<uint4 const*>(table + ids[r] * (CH * 1024));
    uint4 *y = reinterpret_cast<uint4*>(x + i64(r) * (CH * 1024)), v[CH];
#pragma unroll
    for (int i = 0; i < CH; ++i) v[i] = e[t + 128 * i];
#pragma unroll
    for (int i = 0; i < CH; ++i) {
        y[t + 128 * i] = v[i];
        const float f = shfl_sum<3>(sq8(v[i]));
        if (!(t & 7)) sq[i64(r) * (CH * 16) + 16 * i + (t >> 3)] = f;
    }
}

// ------------------------------------------------------------------------------------------------ head reduction
// gemm mode 3 leaves, per slice of the vocabulary and row, the three largest logits and the slice's sum of exponentials.
// This merges the slices of a row: top-3 (ties: lowest token) and the probability of the best token.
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
// ``ids``: ``rows`` 64-bit token ids; ``h``: row width; ``sq``: [rows][h / 64].
extern "C" int g5_embed(void const* ids, void const* table, void* x, void* sq, int rows, int h, void* stream) {
    if (h != 4096 && h != 2048) return -1;
    return launch(h == 4096 ? embed_kernel<4> : embed_kernel<2>, dim3(rows), 128, 0, static_cast<cudaStream_t>(stream), static_cast<i64 const*>(ids),
                  static_cast<BF const*>(table), static_cast<BF*>(x), static_cast<float*>(sq));
}
// After a product of mode 3 with the same ``rows``. ``slices``: [n][rows].
extern "C" int g5_head(void const* slices, int n, int rows, void* ids, void* conf, void* stream) {
    return launch(head_kernel, dim3(rows), 256, 0, static_cast<cudaStream_t>(stream), static_cast<Slice const*>(slices), n, rows,
                  static_cast<int*>(ids), static_cast<float*>(conf));
}
// For the loader in Python: libraries and tables of different formats must not meet.
extern "C" int g5_format() { return FORMAT; }
// Whether kernels launched from now on may overlap with the one before them (default: yes). Used by the timing ablation.
extern "C" int g5_overlap(int on, void* stream) {
    overlap() = on;
    return 0;
}
