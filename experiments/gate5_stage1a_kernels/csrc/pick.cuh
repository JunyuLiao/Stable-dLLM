// SPDX-License-Identifier: Apache-2.0
// Pieces shared by the tile selection of the 128-wide models (select.cu) and of DiffusionGemma's 512-wide layers (dg.cu).
// Every sum follows the order of the frozen Triton kernels, so both chains reproduce the frozen selection bit by bit.
#pragma once
#include "g5.cuh"

namespace g5 {
// log2 of the summed exponentials of 64 scores for the two rows a thread holds; same operation order as the frozen kernel
template <bool EXACT> G5D void tile_lse(float const (&S)[32], float const (&rsc)[2], float (&v)[2]) {
#pragma unroll
    for (int v1 = 0; v1 < 2; ++v1) {
        float mx = S[2 * v1];
#pragma unroll
        for (int j = 1; j < 16; ++j) mx = fmaxf(mx, S[4 * (j >> 1) + 2 * v1 + (j & 1)]);
        mx = shfl_max<2>(mx);
        const float shift = !EXACT || mx > -INFINITY ? mx * rsc[v1] : 0.f;
        float y = ex2(fmaf(rsc[v1], S[2 * v1], -shift));
#pragma unroll
        for (int j = 1; j < 16; ++j) y += ex2(fmaf(rsc[v1], S[4 * (j >> 1) + 2 * v1 + (j & 1)], -shift));
        y += __shfl_xor_sync(0xffffffff, y, 2);
        y += __shfl_xor_sync(0xffffffff, y, 1);
        v[v1] = (EXACT ? shift + log2_ref(y) : fmaf(rsc[v1], mx, lg2(y))) * LN2;
    }
}

G5D float tree(float x) {                                                          // order of the frozen normalisation
    x += __shfl_xor_sync(0xffffffff, x, 4);
    x += __shfl_xor_sync(0xffffffff, x, 2);
    x += __shfl_xor_sync(0xffffffff, x, 1);
    x += __shfl_xor_sync(0xffffffff, x, 16);
    x += __shfl_xor_sync(0xffffffff, x, 8);
    return x;
}

// Descending bitonic sort of ``n`` (a power of two) keys by one block of ``threads`` threads. The first step of every merge
// compares mirrored positions, so all compare-exchanges point the same way.
G5D void sort_desc(i64* key, int n, int t, int threads) {
    for (int size = 2; size <= n; size <<= 1)
        for (int d = size >> 1; d; d >>= 1) {
            __syncthreads();
            const bool mirror = d == size >> 1;
            for (int i = t; i < n >> 1; i += threads) {
                const int off = i & (d - 1), base = (i - off) << 1, x = base + off, y = mirror ? base + size - 1 - off : x + d;
                const i64 p = key[x], q = key[y];
                if (q > p) { key[x] = q; key[y] = p; }
            }
        }
    __syncthreads();
}

// Which of a thread's entries are among the ``want`` best of the whole block (512 threads, entry ``e = i * 512 + t``)?
// ``x`` = float bits of the priorities, -1 = no entry. Ties are resolved in entry order. ``ws`` = 64 shared words.
template <int K> G5D u64 pick_best(int const (&x)[K], int want, int* ws) {
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
    int *vote = ws, *per = ws + 16;
    if (t < 4) vote[t] = 0;
    int top = -1, valid = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) { top = max(top, x[i]); valid += x[i] >= 0; }
#pragma unroll
    for (int d = 16; d; d >>= 1) top = max(top, __shfl_xor_sync(0xffffffff, top, d));
    if (lane == 0) per[wp] = top;
    __syncthreads();
    for (int w = 0; w < 16; ++w) top = max(top, per[w]);
    int round = 0;
    auto total = [&](int c) {                                                      // sum over the block's threads
#pragma unroll
        for (int d = 16; d; d >>= 1) c += __shfl_xor_sync(0xffffffff, c, d);
        int* cell = vote + round % 3;
        if (lane == 0) atomicAdd(cell, c);
        if (t == 0) vote[(round + 1) % 3] = 0;                                     // last read two rounds ago
        ++round;
        __syncthreads();
        return *cell;
    };
    auto count = [&](int v) {
        int c = 0;
#pragma unroll
        for (int i = 0; i < K; ++i) c += x[i] >= v;
        return total(c);
    };
    const int need = min(want, total(valid));
    if (need <= 0) return 0;
    // binary search for the need-th largest value ``v``; any value that separates exactly ``need`` entries ends it early
    int v = 0, up = top, extra = 0;
    bool split = false;
    while (v < up && !split) {
        const int mid = v + ((up - v + 1) >> 1), c = count(mid);
        if (c >= need) { v = mid; split = c == need; }
        else up = mid - 1;
    }
    if (!split) extra = need - count(v + 1);
    u64 chosen = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) chosen |= u64(split ? x[i] >= v : x[i] > v) << i;
    for (int i = 0; !split && extra > 0 && i < K; ++i) {                           // ties at ``v``
        const bool eq = x[i] == v;
        const int all = __syncthreads_count(eq);
        if (all <= extra) {
            chosen |= u64(eq) << i;
        } else {
            const u32 votes = __ballot_sync(0xffffffff, eq);
            if (lane == 0) per[wp] = __popc(votes);
            __syncthreads();
            int rank = __popc(votes & ((1u << lane) - 1));
            for (int w = 0; w < wp; ++w) rank += per[w];
            chosen |= u64(eq && rank < extra) << i;
            __syncthreads();
        }
        extra -= all;
    }
    return chosen;
}
}  // namespace g5
