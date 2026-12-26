// SPDX-License-Identifier: Apache-2.0
// Pieces shared by the tile selection of the 128-wide models (select.cu) and of DiffusionGemma's 512-wide layers (dg.cu).
// Every sum follows the order of the frozen Triton kernels, so both chains reproduce the frozen selection bit by bit.
#pragma once
#include "g5.cuh"

namespace g5 {
// log2 of the summed exponentials of 64 scores for the two rows a thread holds; same operation order as the frozen kernel
// (``exact``: also of the frozen kernel for the exact scan of the always-kept tiles, every row of which has at least one visible key).
G5D void tile_lse(float const (&S)[32], float const (&rsc)[2], float (&v)[2], bool exact) {
    float mx[2], y[2];                                                             // both rows side by side: their exponentials overlap
#pragma unroll
    for (int v1 = 0; v1 < 2; ++v1) {
        auto top2 = [&](int i) { return fmaxf(S[4 * i + 2 * v1], S[4 * i + 2 * v1 + 1]); };
        auto top4 = [&](int i) { return fmaxf(top2(i), top2(i + 1)); };
        mx[v1] = shfl_max<2>(fmaxf(fmaxf(top4(0), top4(2)), fmaxf(top4(4), top4(6))));
        const float shift = mx[v1] * rsc[v1];
        y[v1] = ex2(fmaf(rsc[v1], S[2 * v1], -shift));
#pragma unroll
        for (int j = 1; j < 16; ++j) y[v1] += ex2(fmaf(rsc[v1], S[4 * (j >> 1) + 2 * v1 + (j & 1)], -shift));
        y[v1] += __shfl_xor_sync(0xffffffff, y[v1], 2);
        y[v1] += __shfl_xor_sync(0xffffffff, y[v1], 1);
    }
    if (exact) {
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1) v[v1] = (mx[v1] * rsc[v1] + log2_ref(y[v1])) * LN2;
    } else {
#pragma unroll
        for (int v1 = 0; v1 < 2; ++v1) v[v1] = fmaf(rsc[v1], mx[v1], lg2(y[v1])) * LN2;
    }
}

// Waits until a counter in device memory, written by other blocks of the same launch, reaches ``want``.
G5D void wait_for(int const* p, int mask, int want, int* error) {                  // a wrong table must not hang the device
    const long long t0 = clock64();
    while ((int(fresh(reinterpret_cast<u32 const*>(p))) & mask) != want)
        if (clock64() - t0 > 2000000000ll) { *error = 1; return; }
}

G5D float tree(float x) {                                                          // order of the frozen normalisation
    x += __shfl_xor_sync(0xffffffff, x, 4);
    x += __shfl_xor_sync(0xffffffff, x, 2);
    x += __shfl_xor_sync(0xffffffff, x, 1);
    x += __shfl_xor_sync(0xffffffff, x, 16);
    x += __shfl_xor_sync(0xffffffff, x, 8);
    return x;
}

// Descending bitonic sort of ``n`` (a power of two) keys by the threads of a team. The first step of every merge compares
// mirrored positions, so all compare-exchanges point the same way.
G5D void sort_desc(i64* key, int n, int t, Team team) {
    for (int size = 2; size <= n; size <<= 1)
        for (int d = size >> 1; d; d >>= 1) {
            team.sync();
            const bool mirror = d == size >> 1;
            for (int i = t; i < n >> 1; i += team.n) {
                const int off = i & (d - 1), base = (i - off) << 1, x = base + off, y = mirror ? base + size - 1 - off : x + d;
                const i64 p = key[x], q = key[y];
                if (q > p) { key[x] = q; key[y] = p; }
            }
        }
    team.sync();
}

// Calls ``take(e)`` for the ``want`` best of ``n`` < 65536 priorities ``x`` in shared memory (bits of non-negative floats; a
// negative value is no entry). Equal priorities go to the lower entry. Thread ``t`` of the team looks after the entries
// ``t, t + team.n, ...``; ``ws`` = 64 words of shared memory.
// ``P``: probes per round (at most 8); fewer make smaller code.
template <int P, class F> G5D void pick_best(int const* x, int n, int want, int* ws, int t, Team team, F const& take) {
    const int lane = t & 31, wp = t >> 5;
    int *cell = ws, *per = ws + 12;
    if (t < 4) cell[t] = 0;
    team.sync();
    // the need-th largest value lies in [lo, hi]; every round counts with P probes, two 16-bit counters per word
    i64 lo = 0, hi = 0x7f7fffff;
    int need = want, above = 0;                                                    // ``above``: entries > hi
    bool split = false;                                                            // exactly ``need`` entries are >= lo
    for (int round = 0; !split && (round == 0 || lo < hi); ++round) {
        int p[P], y[P + 1], *c = cell + 4 * (round % 3);
        u32 k[P / 2] = {};
#pragma unroll
        for (int j = 0; j < P; ++j) p[j] = int(lo + ((hi - lo + 1) * j) / P);
#pragma unroll 1
        for (int e = t; e < n; e += team.n) {
            const int v = x[e];
#pragma unroll
            for (int j = 0; j < P; ++j) k[j >> 1] += u32(v >= p[j]) << (16 * (j & 1));
        }
#pragma unroll 1
        for (int d = 16; d; d >>= 1)
#pragma unroll
            for (int i = 0; i < P / 2; ++i) k[i] += __shfl_xor_sync(0xffffffff, k[i], d);
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < P / 2; ++i) atomicAdd(c + i, int(k[i]));
        if (t < 4) cell[4 * ((round + 1) % 3) + t] = 0;                            // last read two rounds ago
        team.sync();
#pragma unroll
        for (int i = 0; i < P / 2; ++i) { y[2 * i] = c[i] & 0xffff; y[2 * i + 1] = u32(c[i]) >> 16; }
        y[P] = above;
        if (round == 0) need = min(want, y[0]);
        if (need <= 0) return;
        const i64 end = hi + 1;
#pragma unroll
        for (int j = 0; j < P; ++j)                                                // the last probe with enough entries counts
            if (y[j] >= need) { lo = p[j]; hi = (j < P - 1 ? i64(p[j + 1]) : end) - 1; above = y[j + 1]; split = y[j] == need; }
    }
    const int v = int(lo);
#pragma unroll 1
    for (int e = t; e < n; e += team.n)
        if (split ? x[e] >= v : x[e] > v) take(e);
    int extra = split ? 0 : need - above;                                          // entries equal to ``v`` that still fit
    for (int first = 0; extra > 0 && first < n; first += team.n) {
        const int e = first + t;
        const bool eq = e < n && x[e] == v;
        const u32 votes = __ballot_sync(0xffffffff, eq);
        if (lane == 0) per[wp] = __popc(votes);
        team.sync();
        int rank = __popc(votes & ((1u << lane) - 1)), all = 0;
#pragma unroll 1
        for (int w = 0; w < team.n >> 5; ++w) {
            if (w < wp) rank += per[w];
            all += per[w];
        }
        if (eq && rank < extra) take(e);
        extra -= all;
        team.sync();
    }
}
}  // namespace g5
