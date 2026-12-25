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
// the output directly; otherwise it writes a partial result. When a block has no segments left it helps to merge: every
// warpgroup owns a few rows of the pass, waits until all partial results of their query group are there and combines them.
// (All blocks of the launch run at the same time, one per SM, so waiting for each other is safe.)
//
// Paired segments (``pair >= 0``, only in the kernels with PAIRS) serve the live block and the clean block of one request
// together: both read all of the same keys and values, so one load feeds 256 rows and a pass that commits a block while it
// starts the next one reads the cache once.
#include "g5.cuh"

namespace g5 {
struct AttnArgs {
    CUtensorMap q, k, v;            // [qgroup, 128, 128], [kv, cap, 128] x 2
    BF const *qp, *kp, *vp;
    Seg const* segs;                // [block][stride]
    Span const* span;               // [qgroup]
    u32* error;                     // set when a wait was given up
    u32* work;                      // [qgroup] finished half pieces (low 16 bits) and merged rows / 4 (high); 0 between launches
    u32 const* lists;               // [list][list_cap]  (tile << 4) | head mask
    u64 const* bits;                // [list][tile][8] token masks of (head, 16 rows) (token-masked mode)
    BF* out;                        // [row block][32][heads][128]
    float *part, *lse;              // [slot][128][128], [slot][128] (log2 units)
    float* total;                   // [qgroup][128] log2 of the softmax sum of every row, or null
    i64 ldkv;                       // elements between KV heads
    int stride, list_cap, nkv, qgroups;
    int early;                      // the work table is older than the kernel before this one: load old tiles at once
    float scale2;                   // softmax scale * log2(e)
};
template <int N> struct Int { static constexpr int value = N; };
G5D int again(int x) { asm volatile("" : "+r"(x)); return x; }                // derive values from ``x`` here instead of keeping them in registers
struct Stage { int entry, keys[2], last; u64 bits[8]; };                      // visible keys per row set; last tile of the segment

constexpr int A_ST = 5, A_KV = 32768, A_Q = A_ST * A_KV, A_META = A_Q + 2 * 32768, A_SEG = A_META + A_ST * int(sizeof(Stage)),
              A_BAR = (A_SEG + 3 * int(sizeof(Seg)) + 7) & ~7, A_LATE = A_BAR + (2 * A_ST + 4) * 8,
              A_BYTES = A_LATE + 8;

// Loads that must not come from a stale L1 line: another SM has just written the data.
G5D float seen(float const* p) { float x; asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(x) : "l"(p) : "memory"); return x; }
G5D float4 seen(float4 const* p) {
    float4 x;
    asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "l"(p) : "memory");
    return x;
}
// Combines the partial results of 4 rows of query group ``qg``; 128 threads (row, 4 channels) with barrier ``id``. A work
// table that does not match its spans must not hang the device: after about a second the rows become NaN. ``late``: a word
// of shared memory of this warpgroup.
G5D void merge_rows(AttnArgs const& a, int qg, int row0, int id, int t, int volatile* late) {
    const Span sp = a.span[qg];
    if (!sp.pieces) return;
    if (t == 0) {
        const long long t0 = clock64();
        *late = 0;
        while ((fresh(a.work + qg) & 0xffff) != 2 * sp.fresh)
            if (clock64() - t0 > 2000000000ll) { *late = 1; *a.error = 1; break; }
    }
    bar(id, 128);
    const int row = row0 + (t >> 5), c = t & 31;
    auto at = [&](int s) { return i64(sp.first + s) * 128 + row; };
    float m = -INFINITY, z = 0.f, y[4] = {};
    for (int s = 0; s < sp.pieces; s += 16) {                                      // all loads of a round are in flight together
        float l[16];
        float4 p[16];
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const bool on = s + i < sp.pieces;
#pragma unroll
            for (int j = i; j < i + 4; ++j) { l[j] = -INFINITY; p[j] = make_float4(0.f, 0.f, 0.f, 0.f); }
            if (on)
#pragma unroll
                for (int j = i; j < i + 4; ++j) {
                    const int x = min(s + j, sp.pieces - 1);
                    l[j] = seen(a.lse + at(x));
                    p[j] = seen(reinterpret_cast<float4 const*>(a.part + at(x) * 128 + c * 4));
                    if (x != s + j) l[j] = -INFINITY;
                }
        }
        float mx = m;
#pragma unroll
        for (int j = 0; j < 16; ++j) mx = fmaxf(mx, l[j]);
        if (!(mx > -INFINITY)) continue;
        const float r = m > -INFINITY ? ex2(m - mx) : 0.f;
        z *= r; y[0] *= r; y[1] *= r; y[2] *= r; y[3] *= r;
        m = mx;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float w = l[j] > -INFINITY ? ex2(l[j] - mx) : 0.f;
            z += w;
            y[0] = fmaf(w, p[j].x, y[0]); y[1] = fmaf(w, p[j].y, y[1]); y[2] = fmaf(w, p[j].z, y[2]); y[3] = fmaf(w, p[j].w, y[3]);
        }
    }
    const float f = *late ? NAN : z > 0.f ? 1.f / z : 0.f;
    if (a.total && c == 0) a.total[i64(qg) * 128 + row] = z > 0.f ? m + lg2(z) : -INFINITY;
    const int rb = qg / a.nkv, h = (qg % a.nkv) * 4 + (row >> 5);
    *reinterpret_cast<uint2*>(a.out + ((i64(rb) * 32 + (row & 31)) * a.nkv * 4 + h) * 128 + c * 4) =
        make_uint2(pack2(y[0] * f, y[1] * f), pack2(y[2] * f, y[3] * f));
    if (t == 0 && atomicAdd(a.work + qg, 1u << 16) >> 16 == 31) a.work[qg] = 0;     // the last of 32 shares cleans up
}

template <int MODE, bool PAIRS> __global__ void __launch_bounds__(384, 1) attn_kernel(const __grid_constant__ AttnArgs a) {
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
        regs_dec<(PAIRS ? 24 : 40)>();
        if (t >= 288) return;
        const int lane = t & 31;
        bool early = a.early, busy = false;                                        // this launch may still overlap the one before it
        if (!early) in_order();
        int volatile* own = reinterpret_cast<int*>(seg + 2);                       // the loader's copy of the segment record
        Seg const volatile& w = seg[2];
        constexpr int WORDS = sizeof(Seg) / 4;
        for (int k = 0, u = 0;; ++k) {
            __syncwarp();                                                          // every lane is done with the last record
            if (lane < WORDS) own[lane] = reinterpret_cast<int const*>(a.segs + i64(blockIdx.x) * a.stride + k)[lane];
            __syncwarp();
            // Opens the segment for the consumers: its record and its queries. The first tiles go ahead of them while the
            // kernel before this one computes the queries, and around pairs, which use both query buffers.
            const bool two = PAIRS && w.pair >= 0;
            bool closed = true;
            auto open = [&] {
                if (early) in_order();
                early = closed = false;
                mbar_wait(qempty + (u & 1), ((u >> 1) & 1) ^ 1);
                if (lane < WORDS) reinterpret_cast<int volatile*>(seg + (u & 1))[lane] = own[lane];
                __syncwarp();
                if (w.qg < 0) { if (lane == 0) mbar_arrive(qfull + (u & 1)); return; }
                for (int h = 0; h <= int(two); ++h, ++u) {
                    if (h) mbar_wait(qempty + (u & 1), ((u >> 1) & 1) ^ 1);
                    if (lane) continue;
                    mbar_expect(qfull + (u & 1), 32768);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        tma3(&a.q, buf + A_Q + (u & 1) * 32768 + i * 8192, qfull + (u & 1), (i & 1) * 64, (i >> 1) * 64, h ? w.pair : w.qg);
                }
            };
            if (w.qg < 0 || !(early || two || busy)) open();
            if (w.qg < 0) return;
            busy = two;
            u32 mine = 0;
            for (int i = w.begin; i < w.end; ++i) {
                u32 e = (u32(i) << 4) | 15u;
                if (MODE && !two && w.list >= 0) {                                         // the warp reads 32 entries at a time
                    const int j = (i - w.begin) & 31;
                    if (j == 0) mine = i + lane < w.end ? a.lists[i64(w.list) * a.list_cap + i + lane] : 0;
                    e = __shfl_sync(0xffffffff, mine, j);
                }
                const int key = int(e >> 4) * 64;
                // the kernel before this one writes at most the last 64 visible keys and values
                if (closed && (i - w.begin == A_ST || (early && key + 128 > w.len))) open();
                if (lane == 0) {
                    const bool masked = MODE == 2 && !two && w.list >= 0;
                    mbar_wait(empty + s, ph ^ 1);
                    meta[s].entry = int(e);
                    meta[s].keys[0] = min(64, w.len - key);
                    if (two) meta[s].keys[1] = min(64, w.fold - key);
                    meta[s].last = i + 1 == w.end;
                    mbar_expect(full + s, A_KV + (masked ? 64 : 0));
                    char* d = buf + s * A_KV;
#pragma unroll
                    for (int c = 0; c < 4; ++c) tma3(c < 2 ? &a.k : &a.v, d + c * 8192, full + s, (c & 1) * 64, key, w.kv);
                    if (masked) bulk(meta[s].bits, a.bits + (i64(w.list) * a.list_cap + (e >> 4)) * 8, 64, full + s);
                }
                if (++s == A_ST) { s = 0; ph ^= 1; }
            }
            if (closed) open();
        }
    }
    // ---------------------------------------------------------------- consumers: two warpgroups of 2 heads x 32 rows
    regs_inc<(PAIRS ? 240 : 232)>();
    const int tt = t & 127, lane = tt & 31, wp = tt >> 5, t0 = lane & 3, t1 = lane >> 2;
    const int head = t >> 6, mine = 3 << (head & 2);                               // the head is constant within a warp
    auto key_of = [&](int j) { return 8 * (j >> 2) + 2 * t0 + (j & 1); };           // key of accumulator register j
    auto segment = [&](auto sets, Seg const volatile& w, int u) {
        constexpr int SETS = decltype(sets)::value, M = SETS == 2 ? 0 : MODE;          // a pair reads every tile
        const int fold = M ? w.fold : 0;
        const bool masks = M == 2 && w.list >= 0;
        float O[SETS][64], m[SETS][2], z[SETS][2], r[2] = {1.f, 1.f};
#pragma unroll
        for (int h = 0; h < SETS; ++h) { m[h][0] = m[h][1] = -1e30f; z[h][0] = z[h][1] = 0.f; }
        if (M == 1 && (fold >> head) & 1) {                                     // token 0: first term of the softmax
            BF const *k0 = a.kp + w.kv * a.ldkv, *v0 = a.vp + w.kv * a.ldkv;
            BF const* q = a.qp + (i64(w.qg) * 128 + head * 32 + (wp & 1) * 16 + t1) * 128;
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int c = 8 * i + 2 * t0;
                const u32 kk = *reinterpret_cast<u32 const*>(k0 + c), vv = *reinterpret_cast<u32 const*>(v0 + c);
                const u32 qa = *reinterpret_cast<u32 const*>(q + c), qb = *reinterpret_cast<u32 const*>(q + 8 * 128 + c);
                d0 += lo(qa) * lo(kk) + hi(qa) * hi(kk);
                d1 += lo(qb) * lo(kk) + hi(qb) * hi(kk);
                O[0][4 * i] = O[0][4 * i + 2] = lo(vv);
                O[0][4 * i + 1] = O[0][4 * i + 3] = hi(vv);
            }
            m[0][0] = shfl_sum<2>(d0);
            m[0][1] = shfl_sum<2>(d1);
            z[0][0] = z[0][1] = 1.f;
        } else {
#pragma unroll
            for (int h = 0; h < SETS; ++h)
#pragma unroll
                for (int i = 0; i < 64; ++i) O[h][i] = 0.f;
        }
        const u32 q0 = sp(buf) + A_Q + (head >> 1) * 16384;
        auto next = [&] { if (++s == A_ST) { s = 0; ph ^= 1; } };
        auto release = [&](int x) { if (lane == 0) mbar_arrive(empty + x); };
        // S = Q K^T for the tile in stage ``x``; O += P V for the tile in stage ``x``
        auto score = [&](float(&S)[32], int x, int set) {
            u32 y = sp(buf) + x * A_KV, q1 = q0 + ((u + set) & 1) * 32768;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (SETS == 2) asm volatile("" : "+r"(y), "+r"(q1));                    // build the descriptors here, not ahead of time
                const u64 dk = desc(y + h * 8192), dq = desc(q1 + h * 8192);
#pragma unroll
                for (int q = 0; q < 4; ++q) mma_ss<64>(dq + 2 * q, dk + 2 * q, S, h | q);
            }
            wg_commit();
        };
        auto gather = [&](u32 const* P, int x, float(&A)[64]) {
            u32 y = sp(buf) + x * A_KV + 16384;
            if (SETS == 2) asm volatile("" : "+r"(y));
            const u64 dv = desc(y, 8192);
#pragma unroll
            for (int c = 0; c < 4; ++c) mma_rs<128>(P + 4 * c, dv + c * 128, A);
            wg_commit();
        };
        // online softmax of one tile, in place: S becomes the weights relative to the new running maximum
        auto soft = [&](float(&S)[32], int x, int set) {
            const int e = meta[x].entry, base = (e >> 4) * 64, nk = meta[x].keys[set];
            float(&mm)[2] = m[set], (&zz)[2] = z[set];
            r[0] = r[1] = 1.f;
            if (M && !((e >> head) & 1)) {
#pragma unroll
                for (int j = 0; j < 32; ++j) S[j] = 0.f;
                return;
            }
            if (masks) {
                const u64 keep = meta[x].bits[2 * head + (wp & 1)];
#pragma unroll
                for (int j = 0; j < 32; ++j)
                    if (!((keep >> key_of(j)) & 1)) S[j] = -INFINITY;
            }
            if (nk < 64) {
#pragma unroll
                for (int j = 0; j < 32; ++j)
                    if (key_of(j) >= nk) S[j] = -INFINITY;
            }
            if (M == 2 && fold > base) {
#pragma unroll
                for (int j = 0; j < 32; ++j)
                    if (base + key_of(j) < fold) S[j] = -INFINITY;
            }
#pragma unroll
            for (int v1 = 0; v1 < 2; ++v1) {
                float mx = S[2 * v1];
#pragma unroll
                for (int j = 1; j < 16; ++j) mx = fmaxf(mx, S[4 * (j >> 1) + 2 * v1 + (j & 1)]);
                mx = fmaxf(shfl_max<2>(mx), mm[v1]);
                r[v1] = ex2((mm[v1] - mx) * a.scale2);
                mm[v1] = mx;
                const float c = -mx * a.scale2;
                float y = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float& p = S[4 * (j >> 1) + 2 * v1 + (j & 1)];
                    p = ex2(fmaf(p, a.scale2, c));
                    y += p;
                }
                zz[v1] = fmaf(zz[v1], r[v1], shfl_sum<2>(y));
            }
        };
        auto settle = [&](float const(&S)[32], u32(&P)[16], float(&A)[64]) {        // no WGMMA is in flight here
            if (r[0] != 1.f || r[1] != 1.f) {
#pragma unroll
                for (int v2 = 0; v2 < 16; ++v2) {
                    A[4 * v2] *= r[0]; A[4 * v2 + 1] *= r[0];
                    A[4 * v2 + 2] *= r[1]; A[4 * v2 + 3] *= r[1];
                }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) P[j] = pack2(S[2 * j], S[2 * j + 1]);
        };
        // stages that neither head of this warpgroup keeps are only released
        bool more = true;
        auto wanted = [&] {
            mbar_wait(full + s, ph);
            more = !meta[s].last;
            if (!M || (meta[s].entry & mine)) return true;
            release(s);
            next();
            return false;
        };
        // weights of row set ``set`` for stage ``x`` while the values of the step before (stage ``px``, set ``ps``) are summed
        auto step = [&](u32(&P)[16], int x, int set, int px, int ps) {
            float S[32];
            pin(S); pin(P); pin(O[ps]);
            wg_fence();
            score(S, x, set);
            gather(P, px, O[ps]);
            wg_wait<1>();
            pin(S);
            soft(S, x, set);
            wg_wait<0>();
            pin(O[ps]); pin(P);
            settle(S, P, O[set]);
        };
        while (more) {                                                             // one round = a chain of overlapped tiles
            bool found = false;
            while (more && !found) found = wanted();
            if (!found) break;
            u32 P[16];
            {
                float S[32];
                pin(S);
                wg_fence();
                score(S, s, 0);
                wg_wait<0>();
                pin(S);
                soft(S, s, 0);
                settle(S, P, O[0]);
            }
            if constexpr (SETS == 2) step(P, s, 1, s, 0);
            int prev = s;
            next();
            // The chain still holds stage ``prev``. When the ring comes back to it (only skipped tiles since), the loader waits
            // for that stage, so the chain ends here and releases it.
            while (more && (!M || s != prev)) {
                if (!wanted()) continue;
                step(P, s, 0, prev, SETS - 1);
                release(prev);
                if constexpr (SETS == 2) step(P, s, 1, s, 0);
                prev = s;
                next();
            }
            pin(P); pin(O[SETS - 1]);
            wg_fence();
            gather(P, prev, O[SETS - 1]);
            wg_wait<0>();
            pin(O[SETS - 1]);
            release(prev);
        }
        // -------------------------------------------------------- epilogue
        const int wg = again(head) >> 1;
#pragma unroll
        for (int h = 0; h < SETS; ++h) {
            const int qg = h ? w.pair : w.qg, part = h ? w.list : w.part, b = (u + h) & 1;
            const float f0 = z[h][0] > 0.f ? 1.f / z[h][0] : 0.f, f1 = z[h][1] > 0.f ? 1.f / z[h][1] : 0.f;
            if (part < 0) {
                BF* y = reinterpret_cast<BF*>(buf + A_Q + b * 32768 + wg * 16384);   // this warpgroup's half of the Q buffer
                bar(1 + wg, 128);                                                  // no warp multiplies with these queries any more
#pragma unroll
                for (int j = 0; j < 64; j += 2) {
                    const int v1 = (j >> 1) & 1, row = t1 + 8 * v1 + 16 * wp, col = 8 * (j >> 2) + 2 * t0;
                    const float f = v1 ? f1 : f0;
                    *reinterpret_cast<u32*>(y + row * 128 + col) = pack2(O[h][j] * f, O[h][j + 1] * f);
                }
                bar(1 + wg, 128);
                const int rb = qg / a.nkv, hv = qg % a.nkv;
                BF* o = a.out + (i64(rb) * 32 * a.nkv * 4 + hv * 4) * 128;
                for (int j = tt; j < 1024; j += 128) {                             // 64 rows x 16 chunks of 16 bytes
                    const int row = wg * 64 + (j >> 4), hd = row >> 5, rr = row & 31;
                    *reinterpret_cast<uint4*>(o + (i64(rr) * a.nkv * 4 + hd) * 128 + 8 * (j & 15)) =
                        reinterpret_cast<uint4 const*>(y)[j];
                }
                proxy_fence();                                                     // the loader refills this buffer
                bar(1 + wg, 128);
            } else {
                float* o = a.part + (i64(part) * 128 + wg * 64) * 128;
#pragma unroll
                for (int j = 0; j < 64; j += 2) {
                    const int v1 = (j >> 1) & 1, row = t1 + 8 * v1 + 16 * wp, col = 8 * (j >> 2) + 2 * t0;
                    const float f = v1 ? f1 : f0;
                    *reinterpret_cast<float2*>(o + row * 128 + col) = make_float2(O[h][j] * f, O[h][j + 1] * f);
                }
                if (t0 == 0)
#pragma unroll
                    for (int v1 = 0; v1 < 2; ++v1)
                        a.lse[i64(part) * 128 + wg * 64 + t1 + 8 * v1 + 16 * wp] =
                            z[h][v1] > 0.f ? fmaf(m[h][v1], a.scale2, lg2(z[h][v1])) : -INFINITY;
                __threadfence();                                                   // the partial result first, then the count
                bar(1 + wg, 128);
                if (tt == 0) atomicAdd(a.work + qg, 1u);
            }
        }
    };
    for (int u = 0;;) {
        mbar_wait(qfull + (u & 1), (u >> 1) & 1);
        // the segment record stays in shared memory; only what the main loop needs is kept in registers
        Seg const volatile& w = seg[u & 1];
        if (w.qg < 0) break;
        const bool two = PAIRS && w.pair >= 0;
        if (two) mbar_wait(qfull + (~u & 1), ((u + 1) >> 1) & 1);
        if constexpr (PAIRS) {
            if (two) segment(Int<2>{}, w, u);
            else segment(Int<1>{}, w, u);
        } else {
            segment(Int<1>{}, w, u);
        }
        if (two && lane == 0) mbar_arrive(qempty + (~u & 1));
        if (lane == 0) mbar_arrive(qempty + (u & 1));                              // last: it frees the segment record
        u += 1 + int(two);
    }
    // ---------------------------------------------------------------- merge: this warpgroup's share of the rows
    const i64 shares = i64(a.qgroups) * 32, me = i64(blockIdx.x) * 2 + wg, all = i64(gridDim.x) * 2;
    for (int u = int(shares * me / all); u < int(shares * (me + 1) / all); ++u) merge_rows(a, u >> 5, (u & 31) * 4, 1 + wg, tt, reinterpret_cast<int*>(buf + A_LATE) + wg);
}
}  // namespace g5

using namespace g5;
// ``mode``: 0 every tile, 1 tile lists with token 0 folded in, 2 token masks; + 4: the table may hold pairs.
// ``work``: 1 + qgroups words, an error flag and the counters (all 0 before the first launch).
extern "C" int g5_attn(int mode, void const* q, int qgroups, void const* k, void const* v, int kvs, i64 cap, void const* segs, void const* span,
                       void* work, int stride, int blocks, void const* lists, void const* bits, int list_cap, void* out, void* part, void* lse,
                       void* total, int nkv, float scale2, int early, void* stream) {
    if (blocks > sm_count()) return -3;                                            // blocks wait for each other: all must fit at once
    AttnArgs a{};
    const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    if (map3d(&a.q, q, T, 2, 128, 128, qgroups, 128, 128 * 128, 64) || map3d(&a.k, k, T, 2, 128, cap, kvs, 128, cap * 128, 64) ||
        map3d(&a.v, v, T, 2, 128, cap, kvs, 128, cap * 128, 64))
        return -2;
    a.qp = static_cast<BF const*>(q); a.kp = static_cast<BF const*>(k); a.vp = static_cast<BF const*>(v);
    a.segs = static_cast<Seg const*>(segs); a.span = static_cast<Span const*>(span);
    a.error = static_cast<u32*>(work); a.work = a.error + 1;
    a.lists = static_cast<u32 const*>(lists); a.bits = static_cast<u64 const*>(bits);
    a.out = static_cast<BF*>(out); a.part = static_cast<float*>(part); a.lse = static_cast<float*>(lse); a.total = static_cast<float*>(total);
    a.ldkv = cap * 128; a.stride = stride; a.list_cap = list_cap; a.nkv = nkv; a.qgroups = qgroups; a.early = early; a.scale2 = scale2;
    auto s = static_cast<cudaStream_t>(stream);
    const auto fn = mode == 0 ? attn_kernel<0, false> : mode == 1 ? attn_kernel<1, false> : mode == 2 ? attn_kernel<2, false>
                  : mode == 4 ? attn_kernel<0, true> : mode == 5 ? attn_kernel<1, true> : attn_kernel<2, true>;
    return launch(fn, dim3(blocks), 384, A_BYTES, s, a);
}
