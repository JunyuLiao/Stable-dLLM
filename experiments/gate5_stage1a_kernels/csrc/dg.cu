// SPDX-License-Identifier: Apache-2.0
// Tile selection of a refresh step in DiffusionGemma's GLOBAL layers (head width 512, 16 query heads x 256 canvas rows, 2 KV
// heads, softmax scale 1, paged BF16 cache), in one launch. All lengths and budgets are read from a device table, so the
// launch can be captured once inside vLLM's FULL CUDA graph and replayed for any canvas position.
//
// A unit is (head, 128 rows); there are 32. Steps, and the blocks that do them:
//   store   all blocks: FP8 copy of the keys committed since the last refresh
//   scan    8 blocks per head: log-sum-exp of every optional KV64 tile and row from the FP8 keys (bound by the tensor cores)
//   exact   any block without a scan share, or done with it, takes the next unit: its canvas tiles, from the BF16 pages
//   norm    4 blocks per unit, 32 rows each: token 0 moves into a phantom always-kept column, totals, tile maxima
//   tail    one block per unit: sort the tiles, priorities of the first ``cap`` ranks
//   pack    one block: the best ``pick`` priorities over all units, page table entries of the FlashAttention-4 consumer
// All blocks run at the same time, one per SM; they wait for each other through counters in device memory.
//
// The consumer reads queries and page lists. In a held step ``g5_dg_qpack`` lays them out and appends the tiles ``[base, T)``
// that are always kept. ``base`` is the first canvas tile at the last refresh, so carrying a map to the next canvas needs
// nothing but a new table row: the tiles committed since then belong to the always-kept tail. Fields of the table row:
// ``pad[0]`` = base, ``pad[1]`` = tokens that already have an FP8 copy.
// Sums follow the order of the frozen Triton chain (``dg_fast_lse`` -> phantom -> ``select_principled``).
#include "pick.cuh"

namespace g5 {
constexpr int UNITS = 32, HEADS = 16, HK = 2, DW = 512, SCANS = 8;                  // SCANS: blocks per head in the scan

struct Pages {                      // paged BF16 cache: [page * kp + kv * kh + token * kt + d]
    BF const* cache;
    int const* table;               // page table of the request (32 tokens per page)
    i64 kp, kh, kt;
    G5D BF const* row(int kv, int x) const { return cache + table[x >> 5] * kp + kv * kh + (x & 31) * kt; }
};
struct DgSelectArgs {
    CUtensorMap k8;                 // [2][cap8][512] FP8 copy of the keys
    Pages keys;
    BF const* q;                    // [row * qs0 + head * qs1 + d]
    float const *chan, *bos;        // [2][512] scales of the FP8 keys; [32][128] logits of token 0
    RowBlock const* st;             // one entry: len, m0, pick, cap, pad
    u8* copy;                       // the memory behind ``k8``
    float *lm, *row, *pmax;         // [32][tcap][128] log-sum-exp; [32][3][128] total, always-kept share, log mass of tile 0
                                    // without token 0; [32][4][tcap] largest probability over 32 rows
    float* score;                   // [32][stride] priorities, one per rank
    int* tile;                      // [32][stride]
    u8* keep;                       // [32][tcap]
    BF* out;                        // [32][128][512] queries of the consumer
    int *pages, *count;             // [32][width] page ids; [32][2] = {optional tiles kept, tile 0 kept}
    int *lengths, *bosk;            // [32] tokens the consumer reads; [32] token 0 among them
    int *error, *stored, *ticket, *ranked, *scanned, *normed;                      // error flag; counters, 0 between launches
    i64 qs0, qs1, cap8;
    int steps, tcap, stride, width;                                                // ``steps``: bits 1 store + scan, 2 the rest
    float scale2;
};
constexpr int G_ST = 3, G_STAGE = 32768, G_Q = G_ST * G_STAGE, G_ROW = G_Q + 131072, G_BAR = G_ROW + 1024, G_TURN = G_BAR + 2 * G_ST * 8;
static_assert(G_TURN + 4 <= SMEM_MAX);

// ------------------------------------------------------------------------------------------------ store
G5D void dg_store(DgSelectArgs const& a, RowBlock const& st, int t) {
    const int lane = t & 31, from = st.pad[1], n = 64 * st.m0 - from, kv = blockIdx.x & 1, part = blockIdx.x >> 1, parts = gridDim.x >> 1;
    if (n <= 0 || part >= parts) return;
    const int r0 = from + int(i64(n) * part / parts), r1 = from + int(i64(n) * (part + 1) / parts);
    float ch[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) ch[j] = a.chan[kv * DW + 16 * lane + j];
    for (int x0 = r0 + (t >> 5); x0 < r1; x0 += 32) {                              // a warp copies one row, two rows in flight
        uint4 w0[2], w1[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (x0 + 16 * i < r1) {
                BF const* k = a.keys.row(kv, x0 + 16 * i) + 16 * lane;
                w0[i] = *reinterpret_cast<uint4 const*>(k);
                w1[i] = *reinterpret_cast<uint4 const*>(k + 8);
            }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int x = x0 + 16 * i;
            if (x >= r1) break;
            const u32 w[8] = {w0[i].x, w0[i].y, w0[i].z, w0[i].w, w1[i].x, w1[i].y, w1[i].z, w1[i].w};
            u32 y[4] = {0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                const float2 g = make_float2(fminf(fmaxf(lo(w[j >> 1]) / ch[j], -448.f), 448.f), fminf(fmaxf(hi(w[j >> 1]) / ch[j + 1], -448.f), 448.f));
                y[j >> 2] |= u32(__nv_cvt_float2_to_fp8x2(g, __NV_SATFINITE, __NV_E4M3)) << (8 * (j & 2));
            }
            *reinterpret_cast<uint4*>(a.copy + (i64(kv) * a.cap8 + x) * DW + 16 * lane) = make_uint4(y[0], y[1], y[2], y[3]);
        }
    }
    proxy_fence_all();                                                             // other blocks read these rows with TMA
    __threadfence();
    bar(1, 512);
    if (t == 0) atomicAdd(a.stored, r1 - r0);
}

// ------------------------------------------------------------------------------------------------ scan
// FP8 queries of head ``h``, one scale per row; a warp quantizes one row at a time. Block ``sp`` of the head also lays out 32
// of the rows for the consumer.
G5D void dg_queries(DgSelectArgs const& a, char* buf, int h, int sp, int t) {
    float* rs = reinterpret_cast<float*>(buf + G_ROW);
    const int lane = t & 31, kv = h >> 3;
    float ch[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) ch[j] = a.chan[kv * DW + 16 * lane + j];
    for (int r0 = t >> 5; r0 < 256; r0 += 64) {
        uint4 w0[4], w1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            BF const* q = a.q + (r0 + 16 * i) * a.qs0 + h * a.qs1 + 16 * lane;
            w0[i] = *reinterpret_cast<uint4 const*>(q);
            w1[i] = *reinterpret_cast<uint4 const*>(q + 8);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r0 + 16 * i;
            if (row >> 5 == sp) {
                uint4* o = reinterpret_cast<uint4*>(a.out + (i64(h) * 256 + row) * DW + 16 * lane);
                o[0] = w0[i];
                o[1] = w1[i];
            }
            const u32 w[8] = {w0[i].x, w0[i].y, w0[i].z, w0[i].w, w1[i].x, w1[i].y, w1[i].z, w1[i].w};
            float x[16], top = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                x[j] = ((j & 1) ? hi(w[j >> 1]) : lo(w[j >> 1])) * ch[j];
                top = fmaxf(top, fabsf(x[j]));
            }
            const float s = div_full(fmaxf(shfl_max<5>(top), 1e-30f), 448.f);
            if (lane == 0) rs[row] = s * a.scale2;
            u32 y[4] = {0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                const float2 g = make_float2(fminf(fmaxf(x[j] / s, -448.f), 448.f), fminf(fmaxf(x[j + 1] / s, -448.f), 448.f));
                y[j >> 2] |= u32(__nv_cvt_float2_to_fp8x2(g, __NV_SATFINITE, __NV_E4M3)) << (8 * (j & 2));
            }
            *reinterpret_cast<uint4*>(buf + G_Q + (lane >> 3) * 32768 + row * 128 + (((lane & 7) ^ (row & 7)) << 4)) = make_uint4(y[0], y[1], y[2], y[3]);
        }
    }
    proxy_fence();
    bar(1, 512);
}
// Loader of a scanning block. Older tiles were copied by an earlier step, so it may run ahead of the previous kernel.
G5D void dg_load(DgSelectArgs const& a, char* buf, RowBlock const& st, int kv, int first, int n) {
    u64 *full = reinterpret_cast<u64*>(buf + G_BAR), *empty = full + G_ST;
    int news = 2 * (64 * st.m0 - st.pad[1]);
    for (int i = 0; i < n; ++i) {
        const int s = i % G_ST;
        if (news > 0 && first + i >= st.pad[1] >> 6) {
            wait_for(a.stored, -1, news, a.error);
            proxy_fence_all();
            news = 0;
        }
        mbar_wait(empty + s, ((i / G_ST) & 1) ^ 1);
        mbar_expect(full + s, G_STAGE);
        for (int c = 0; c < 4; ++c) tma3(&a.k8, buf + s * G_STAGE + c * 8192, full + s, c * 128, (first + i) * 64, kv);
    }
}
G5D void dg_scan(DgSelectArgs const& a, char* buf, int h, int first, int n, int t) {
    u64 *full = reinterpret_cast<u64*>(buf + G_BAR), *empty = full + G_ST;
    float const* rs = reinterpret_cast<float const*>(buf + G_ROW);
    const int wg = t >> 7, lane = t & 31, t0 = lane & 3, r0 = wg * 64 + 16 * ((t & 127) >> 5) + (lane >> 2);
    const float rsc[2] = {rs[r0], rs[r0 + 8]};
    const u32 qs = sp(buf) + G_Q + wg * 8192;
    float* out = a.lm + (i64(h * 2 + (r0 >> 7)) * a.tcap + first) * 128 + (r0 & 127);
    for (int i = 0; i < n; ++i) {
        const int s = i % G_ST;
        mbar_wait(full + s, (i / G_ST) & 1);
        const u32 ks = sp(buf) + s * G_STAGE;
        float S[32], v[2];
        pin(S);
        wg_fence();
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_ss<64, true>(desc(qs + c * 32768) + 2 * j, desc(ks + c * 8192) + 2 * j, S, c | j);
        wg_commit();
        wg_wait<0>();
        pin(S);
        if (lane == 0) mbar_arrive(empty + s);
        tile_lse(S, rsc, v, false);
        if (t0 == 0) { out[i64(i) * 128] = v[0]; out[i64(i) * 128 + 8] = v[1]; }
    }
    __threadfence();
    bar(1, 512);
    if (t < 2) atomicAdd(a.scanned + 2 * h + t, n);
}

// ------------------------------------------------------------------------------------------------ exact
G5D void dg_exact(DgSelectArgs const& a, char* buf, RowBlock const& st, int u, int t) {
    const int h = u >> 1, kv = h >> 3, tiles = (st.len + 63) >> 6, wg = t >> 7, lane = t & 31, t0 = lane & 3;
    const int r0 = wg * 64 + 16 * ((t & 127) >> 5) + (lane >> 2);
    char *qx = buf, *kx = buf + 131072;                                            // [8 K chunks][128 rows], [8 K chunks][64 keys]
    for (int i0 = t; i0 < 8192; i0 += 4096) {                                      // 128 rows x 64 pieces of 16 bytes
        uint4 y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = i0 + 512 * j, row = (u & 1) * 128 + (i >> 6);
            y[j] = *reinterpret_cast<uint4 const*>(a.q + row * a.qs0 + h * a.qs1 + 8 * (i & 63));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = i0 + 512 * j, row = i >> 6, p = i & 63;
            *reinterpret_cast<uint4*>(qx + (p >> 3) * 16384 + row * 128 + (((p & 7) ^ (row & 7)) << 4)) = y[j];
        }
    }
    for (int k = st.m0; k < tiles; ++k) {
        uint4 y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = t + 512 * j, x = k * 64 + (i >> 6);
            y[j] = x < st.len ? *reinterpret_cast<uint4 const*>(a.keys.row(kv, x) + 8 * (i & 63)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = t + 512 * j, row = i >> 6, p = i & 63;
            *reinterpret_cast<uint4*>(kx + (p >> 3) * 8192 + row * 128 + (((p & 7) ^ (row & 7)) << 4)) = y[j];
        }
        proxy_fence();
        bar(1, 512);
        if (wg < 2) {
            float S[32], v[2];
            const float sc[2] = {a.scale2, a.scale2};
            const int nk = st.len - k * 64;
            pin(S);
            wg_fence();
#pragma unroll
            for (int c = 0; c < 8; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_ss<64>(desc(sp(qx) + c * 16384 + wg * 8192) + 2 * j, desc(sp(kx) + c * 8192) + 2 * j, S, c | j);
            wg_commit();
            wg_wait<0>();
            pin(S);
            if (nk < 64)
#pragma unroll
                for (int c = 0; c < 32; ++c)
                    if (8 * (c >> 2) + 2 * t0 + (c & 1) >= nk) S[c] = -INFINITY;
            tile_lse(S, sc, v, true);
            float* out = a.lm + (i64(u) * a.tcap + k) * 128 + r0;
            if (t0 == 0) { out[0] = v[0]; out[8] = v[1]; }
        }
        bar(1, 512);
    }
    __threadfence();
    bar(1, 512);
    if (t == 0) atomicAdd(a.scanned + u, tiles - st.m0);
}

// ------------------------------------------------------------------------------------------------ norm
// Rows ``32 g .. 32 g + 31`` of unit ``u``: a warp has two rows, a lane the tiles of one residue mod 32.
G5D void dg_norm(DgSelectArgs const& a, char* buf, RowBlock const& st, int u, int g, int t) {
    const int lane = t & 31, wp = t >> 5, tiles = (st.len + 63) >> 6, m0 = st.m0, r0 = g * 32 + 2 * wp;
    int* top = reinterpret_cast<int*>(buf);                                        // [m0] bits of the largest probability
    float2* copy = reinterpret_cast<float2*>(buf + ((m0 * 4 + 15) & ~15));         // [tiles][16 warps] log masses, if they fit
    const bool near = reinterpret_cast<char*>(copy + 16 * tiles) <= buf + SMEM_MAX;
    float const* lm = a.lm + i64(u) * a.tcap * 128 + r0;
    auto at = [&](int k) { return near ? copy[k * 16 + wp] : *reinterpret_cast<float2 const*>(lm + i64(k) * 128); };
    for (int k = t; k < m0; k += 512) top[k] = 0;
    if (t == 0) wait_for(a.scanned + u, 0xffff, tiles, a.error);
    bar(1, 512);
    __threadfence();
    const float2 a0 = *reinterpret_cast<float2 const*>(lm), b0 = *reinterpret_cast<float2 const*>(a.bos + u * 128 + r0);
    const float a1[2] = {a0.x, a0.y}, b1[2] = {b0.x, b0.y};
    float first[2], ph[2], shift[2] = {-INFINITY, -INFINITY}, all[2] = {}, kept[2] = {}, total[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {                                                  // ``bos_phantom_inplace``
        const float b = fminf(b1[r], a1[r]);
        const bool ok = isfinite(a1[r]);
        const float ratio = ok ? expf(b - a1[r]) : 0.f;
        ph[r] = ok ? b : a1[r];
        first[r] = ok ? a1[r] + log1pf(-fminf(ratio, 1.f - 9.5367431640625e-07f)) : a1[r];
    }
    for (int k0 = lane; k0 < tiles; k0 += 256) {
        float2 x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = k0 + 32 * i;
            x[i] = k < tiles ? *reinterpret_cast<float2 const*>(lm + i64(k) * 128) : make_float2(-INFINITY, -INFINITY);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = k0 + 32 * i;
            if (k) { shift[0] = fmaxf(shift[0], x[i].x); shift[1] = fmaxf(shift[1], x[i].y); }
            if (near && k < tiles) copy[k * 16 + wp] = x[i];
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        shift[r] = fmaxf(shfl_max<5>(shift[r]), fmaxf(first[r], ph[r]));
        if (shift[r] == -INFINITY) shift[r] = 0.f;
    }
    bar(1, 512);
    for (int k0 = lane; k0 <= tiles; k0 += 128) {                                  // column ``tiles`` is token 0
        float2 x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = k0 + 32 * i;
            x[i] = k >= tiles ? make_float2(ph[0], ph[1]) : k ? at(k) : make_float2(first[0], first[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = k0 + 32 * i;
            if (k > tiles) break;
            const float w0 = expn(x[i].x - shift[0]), w1 = expn(x[i].y - shift[1]);
            all[0] += w0; all[1] += w1;
            if (k >= m0) { kept[0] += w0; kept[1] += w1; }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float s = tree(all[r]), m = tree(kept[r]);
        total[r] = shift[r] + log_ref(s);
        if (lane == 0) {
            float* o = a.row + i64(u) * 384 + r0 + r;
            o[0] = total[r];
            o[128] = s > 0.f ? div_full(m, s) : 1.f;
            o[256] = first[r];
        }
        if (total[r] == -INFINITY) total[r] = 0.f;
    }
    for (int k0 = lane; k0 < m0; k0 += 128) {
        float2 x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = k0 + 32 * i;
            if (k < m0) x[i] = k ? at(k) : make_float2(first[0], first[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = k0 + 32 * i;
            if (k >= m0) break;
            const float p = fmaxf(fmaxf(0.f, expn(x[i].x - total[0])), expn(x[i].y - total[1]));
            atomicMax(top + k, __float_as_int(p));                                 // not negative: the bits sort like the values
        }
    }
    bar(1, 512);
    for (int k = t; k < m0; k += 512) a.pmax[(i64(u) * 4 + g) * a.tcap + k] = __int_as_float(top[k]);
    __threadfence();
    bar(1, 512);
    if (t == 0) {
        atomicAdd(a.normed + u, 1);
        if (atomicAdd(a.scanned + u, 1 << 16) >> 16 == 3) a.scanned[u] = 0;        // the last of the four blocks cleans up
    }
}

// ------------------------------------------------------------------------------------------------ tail
G5D void dg_tail(DgSelectArgs const& a, char* buf, RowBlock const& st, int u, int t) {
    const int lane = t & 31, wp = t >> 5, tiles = (st.len + 63) >> 6, m0 = st.m0, cap = min(st.cap, m0), groups = (cap + 3) >> 2;
    int n = 1;
    while (n < m0) n <<= 1;
    i64* key = reinterpret_cast<i64*>(buf);
    float *sums = reinterpret_cast<float*>(key + n), *near = sums + groups * 128;  // [groups of 4 ranks][128 rows]; probabilities of the
    const bool fits = reinterpret_cast<char*>(near + groups * 512) <= buf + SMEM_MAX;   // ranks [groups][4][128], if they fit
    if (t == 0) {
        wait_for(a.normed + u, -1, 4, a.error);
        a.normed[u] = 0;
    }
    bar(1, 512);
    __threadfence();
    for (int k = t; k < n; k += 512) {
        i64 y = -1;
        if (k < m0) {
            float top = 0.f;
#pragma unroll
            for (int g = 0; g < 4; ++g) top = fmaxf(top, a.pmax[(i64(u) * 4 + g) * a.tcap + k]);
            y = (i64(__float_as_int(top)) << 32) | (tiles - k);
        }
        key[k] = y;
    }
    float const *lm = a.lm + i64(u) * a.tcap * 128, *row = a.row + i64(u) * 384;
    float tot[4], md[4], first[4], den[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int r = g * 32 + lane;
        tot[g] = row[r]; md[g] = row[128 + r]; first[g] = row[256 + r];
        den[g] = ex2(0.5f * log2_ref(fmaxf(1.f - md[g], 1e-6f)));
    }
    sort_desc(key, n, t, Team{1, 512});
    auto probs = [&](int c, float(&p)[4][4]) {                                      // probabilities of ranks 4 c .. 4 c + 3 in four rows
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = c * 4 + i;
                p[g][i] = 0.f;
                if (r < cap && tot[g] > -INFINITY) {
                    const int k = tiles - int(key[r] & 0xffffffff);
                    p[g][i] = k ? lm[i64(k) * 128 + g * 32 + lane] : first[g];
                }
            }
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (c * 4 + i < cap && tot[g] > -INFINITY) p[g][i] = expn(p[g][i] - tot[g]);
    };
    auto ladder = [&](float const(&p)[4], float(&x)[4]) {                          // running sums within 4 ranks
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = i > 0 ? p[i] + p[i - 1] : p[i];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = i > 1 ? y[i] + y[i - 2] : y[i];
    };
    for (int c = wp; c < groups; c += 16) {
        float p[4][4];
        probs(c, p);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float x[4];
            ladder(p[g], x);
            sums[c * 128 + g * 32 + lane] = x[3];
            if (fits)
#pragma unroll
                for (int i = 0; i < 4; ++i) near[(c * 4 + i) * 128 + g * 32 + lane] = p[g][i];
        }
    }
    bar(1, 512);
    if (t < 128) {
        float run = sums[t];
        for (int c = 1; c < groups; ++c) {
            const float x = sums[c * 128 + t];
            sums[c * 128 + t] = run;
            run += x;
        }
    }
    bar(1, 512);
    for (int c = wp; c < groups; c += 16) {
        float best[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, p[4][4];
        if (fits)
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int i = 0; i < 4; ++i) p[g][i] = near[(c * 4 + i) * 128 + g * 32 + lane];
        else
            probs(c, p);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float x[4];
            ladder(p[g], x);
            const float before = sums[c * 128 + g * 32 + lane];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float cum = c ? x[i] + before : x[i];
                best[i] = fmaxf(best[i], tot[g] > -INFINITY ? div_full((1.f - md[g]) + (p[g][i] - cum), den[g]) : -INFINITY);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = c * 4 + i;
            const float s = fmaxf(shfl_max<5>(best[i]), 0.f);
            if (lane == i && r < cap) {
                a.score[i64(u) * a.stride + r] = s;
                a.tile[i64(u) * a.stride + r] = tiles - int(key[r] & 0xffffffff);
            }
        }
    }
    __threadfence();
    bar(1, 512);
    if (t == 0) atomicAdd(a.ranked, 1);
}

// ------------------------------------------------------------------------------------------------ pack
// Page ids address one KV head of the interleaved cache: ``page * (32 * HK) + kv`` (the read-only one-head view of
// ``gate3_dg_consumer.ResidentPagedFA4``).
G5D int page_id(int page, int kv) { return page * (32 * HK) + kv; }
G5D int tail_tokens(RowBlock const& st) { return st.len & 63 ? 64 - (st.len & 63) : 0; }                       // missing in the last tile
G5D void dg_pack(DgSelectArgs const& a, char* buf, RowBlock const& st, int t) {
    const int lane = t & 31, wp = t >> 5, tiles = (st.len + 63) >> 6, m0 = st.m0, cap = min(st.cap, m0), n = UNITS * cap;
    int* x = reinterpret_cast<int*>(buf);                                          // [ranks][32] priorities, at most 128 KB
    u16* pick = reinterpret_cast<u16*>(buf + 131072);                              // [ranks][32] their tiles
    u32* bits = reinterpret_cast<u32*>(buf + 196608);                              // [32][64] kept optional tiles
    int *page = reinterpret_cast<int*>(bits + 2048), *ws = page + 4096;            // [4096] page table; work space
    for (int i = t; i < 2048; i += 512) bits[i] = 0;
    for (int i = t; i < 2 * tiles; i += 512) page[i] = 32 * i < st.len ? a.keys.table[i] : 0;
    if (t == 0) {
        wait_for(a.ranked, -1, UNITS, a.error);
        wait_for(a.ticket, -1, UNITS + int(gridDim.x), a.error);                   // every block has seen that no unit is left
        *a.ranked = *a.ticket = *a.stored = 0;
    }
    bar(1, 512);
    __threadfence();
    for (int e0 = t; e0 < n; e0 += 2048) {
        int s[4], k[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = e0 + 512 * i;
            if (e < n) { s[i] = __float_as_int(a.score[i64(e % UNITS) * a.stride + e / UNITS]); k[i] = a.tile[i64(e % UNITS) * a.stride + e / UNITS]; }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (e0 + 512 * i < n) { x[e0 + 512 * i] = s[i]; pick[e0 + 512 * i] = u16(k[i]); }
    }
    bar(1, 512);
    pick_best<8>(x, n, st.pick, ws, t, Team{1, 512}, [&](int e) { atomicOr(bits + (e % UNITS) * 64 + (pick[e] >> 5), 1u << (pick[e] & 31)); });
    bar(1, 512);
    int* before = x;                                                               // [32][64] tiles kept before each word
    if (t < UNITS) {
        const int kv = t >> 4;
        int run = 0;
        for (int c = 0; c < 64; ++c) { before[t * 64 + c] = run; run += __popc(bits[t * 64 + c]); }
        a.count[2 * t] = run;
        a.count[2 * t + 1] = bits[t * 64] & 1;
        a.lengths[t] = (run + tiles - m0) * 64 - tail_tokens(st);
        a.bosk[t] = m0 == 0 || (bits[t * 64] & 1);
        int* pages = a.pages + i64(t) * a.width + 2 * run;
        for (int i = 0; i < 2 * (tiles - m0); ++i) pages[i] = page_id(page[2 * m0 + i], kv);
    }
    bar(1, 512);
    for (int c = wp; c < 2048; c += 16) {
        const u32 b = bits[c];
        if ((b >> lane) & 1) {
            const int u = c >> 6, k = (c & 63) * 32 + lane, at = before[c] + __popc(b & ((1u << lane) - 1));
            int* pages = a.pages + i64(u) * a.width + 2 * at;
            pages[0] = page_id(page[2 * k], u >> 4);
            pages[1] = page_id(page[2 * k + 1], u >> 4);
        }
    }
    for (int i = t; i < UNITS * 128; i += 512) {                                   // the map itself, 16 tiles per thread
        const int u = i >> 7, k0 = (i & 127) * 16;
        if (k0 >= a.tcap) continue;
        const u32 b = bits[u * 64 + (k0 >> 5)] >> (k0 & 31);
        u32 y[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int k = k0 + j;
            y[j >> 2] |= u32(k < m0 ? (b >> j) & 1 : k < tiles) << (8 * (j & 3));
        }
        *reinterpret_cast<uint4*>(a.keep + i64(u) * a.tcap + k0) = make_uint4(y[0], y[1], y[2], y[3]);
    }
}

__global__ void __launch_bounds__(544, 1) dg_select_kernel(const __grid_constant__ DgSelectArgs a) {
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + G_BAR), *empty = full + G_ST;
    const int t = threadIdx.x, x = blockIdx.x, h = x / SCANS, part = x % SCANS;
    const bool scans = x < HEADS * SCANS;
    const RowBlock st = *a.st;
    const int first = int(i64(st.m0) * part / SCANS), n = int(i64(st.m0) * (part + 1) / SCANS) - first;
    if (t == 512)
        for (int s = 0; s < G_ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 16); }
    __syncthreads();
    if (t >= 512) {
        if (t == 512 && scans) dg_load(a, buf, st, h >> 3, first, n);
        return;
    }
    in_order();
    dg_store(a, st, t);
    if (scans) {
        dg_queries(a, buf, h, part, t);
        dg_scan(a, buf, h, first, n, t);
    }
    for (int volatile* turn = reinterpret_cast<int*>(buf + G_TURN);;) {            // canvas tiles, unit by unit
        if (t == 0) *turn = atomicAdd(a.ticket, 1);
        bar(1, 512);
        const int u = *turn;
        if (u >= UNITS) break;
        dg_exact(a, buf, st, u, t);
    }
    if (a.steps & 2) {
        if (scans) dg_norm(a, buf, st, x >> 2, x & 3, t);
        if (scans && (x & 3) == 3) dg_tail(a, buf, st, x >> 2, t);
        if (x + 1 == gridDim.x) dg_pack(a, buf, st, t);
    } else if (x + 1 == gridDim.x && t == 0) {                                     // the scan alone, for timing
        for (int u = 0; u < UNITS; ++u) { wait_for(a.scanned + u, -1, (st.len + 63) >> 6, a.error); a.scanned[u] = 0; }
        wait_for(a.ticket, -1, UNITS + int(gridDim.x), a.error);
        *a.ticket = *a.stored = 0;
    }
}

// ------------------------------------------------------------------------------------------------ held steps
struct DgPackArgs {
    BF const* q;                    // [rows][16][512]
    int const* table;
    RowBlock const* st;
    int const* count;
    BF* out;                        // [32][128][512]
    int *pages, *lengths, *bosk;    // [32][width], [32], [32]
    i64 qs0, qs1;
    int width;
};
__global__ void __launch_bounds__(256) dg_qpack_kernel(DgPackArgs a) {
    in_order();
    const RowBlock st = *a.st;
    const int u = blockIdx.x, t = threadIdx.x, h = u >> 1, n = st.len - st.start, kv = u >> 4;
    const int base = st.pad[0], tiles = (st.len + 63) >> 6, cnt = a.count[2 * u];
    for (int i = t; i < 8192; i += 256) {                                          // 128 rows x 64 pieces of 16 bytes
        const int r = i >> 6, row = (u & 1) * 128 + r;
        uint4 x = make_uint4(0, 0, 0, 0);
        if (row < n) x = *reinterpret_cast<uint4 const*>(a.q + row * a.qs0 + h * a.qs1 + (i & 63) * 8);
        *reinterpret_cast<uint4*>(a.out + (i64(u) * 128 + r) * DW + (i & 63) * 8) = x;
    }
    int* pages = a.pages + i64(u) * a.width + 2 * cnt;
    for (int i = t; i < 2 * (tiles - base); i += 256) {
        const int x = 2 * base + i;                                                // page of 32 tokens
        pages[i] = page_id(32 * x < st.len ? a.table[x] : 0, kv);
    }
    if (t == 0) {
        a.lengths[u] = (cnt + tiles - base) * 64 - tail_tokens(st);
        a.bosk[u] = base == 0 || a.count[2 * u + 1];
    }
}

// ------------------------------------------------------------------------------------------------ scales of the FP8 keys
struct DgTopArgs { Pages keys; RowBlock const* st; float* top; };
__global__ void __launch_bounds__(256) dg_top_kernel(DgTopArgs a) {                // largest |key| per channel over the optional tiles
    in_order();
    const RowBlock st = *a.st;
    const int kv = blockIdx.x, t = threadIdx.x, lane = t & 31, n = 64 * st.m0;
    const int r0 = int(i64(n) * blockIdx.y / gridDim.y), r1 = int(i64(n) * (blockIdx.y + 1) / gridDim.y);
    float top[16] = {};
    for (int x = r0 + (t >> 5); x < r1; x += 8) {
        BF const* k = a.keys.row(kv, x) + 16 * lane;
        const uint4 q0 = *reinterpret_cast<uint4 const*>(k), q1 = *reinterpret_cast<uint4 const*>(k + 8);
        const u32 w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) top[j] = fmaxf(top[j], fabsf((j & 1) ? hi(w[j >> 1]) : lo(w[j >> 1])));
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) atomicMax(reinterpret_cast<int*>(a.top + kv * DW + 16 * lane + j), __float_as_int(top[j]));   // >= 0
}
}  // namespace g5

using namespace g5;
// ``work``: 68 words, an error flag and the counters (all 0 before the first launch). ``blocks`` must fit on the GPU together.
extern "C" int g5_dg_select(int steps, void const* q, i64 qs0, i64 qs1, void const* cache, i64 kp, i64 kh, i64 kt, void const* table, void* k8,
                            i64 cap8, void const* chan, void const* bos, void const* st, void* lm, void* work, void* row, void* pmax, void* score,
                            void* tile, void* keep, void* out, void* pages, void* count, void* lengths, void* bosk, int blocks, int tcap,
                            int stride, int width, float scale2, void* stream) {
    if (tcap > 2048 || tcap & 15 || stride > 1024) return -1;
    if (blocks > sm_count() || blocks <= HEADS * SCANS) return -3;
    DgSelectArgs a{};
    if (map3d(&a.k8, k8, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, DW, cap8, HK, DW, cap8 * DW, 64)) return -2;
    a.keys = {static_cast<BF const*>(cache), static_cast<int const*>(table), kp, kh, kt};
    a.q = static_cast<BF const*>(q); a.chan = static_cast<float const*>(chan); a.bos = static_cast<float const*>(bos);
    a.st = static_cast<RowBlock const*>(st); a.copy = static_cast<u8*>(k8); a.lm = static_cast<float*>(lm);
    a.row = static_cast<float*>(row); a.pmax = static_cast<float*>(pmax); a.score = static_cast<float*>(score); a.tile = static_cast<int*>(tile);
    a.keep = static_cast<u8*>(keep); a.out = static_cast<BF*>(out); a.pages = static_cast<int*>(pages); a.count = static_cast<int*>(count);
    a.lengths = static_cast<int*>(lengths); a.bosk = static_cast<int*>(bosk);
    a.error = static_cast<int*>(work); a.stored = a.error + 1; a.ticket = a.error + 2; a.ranked = a.error + 3;
    a.scanned = a.error + 4; a.normed = a.scanned + UNITS;
    a.qs0 = qs0; a.qs1 = qs1; a.cap8 = cap8; a.steps = steps; a.tcap = tcap; a.stride = stride; a.width = width; a.scale2 = scale2;
    return launch(dg_select_kernel, dim3(blocks), 544, SMEM_MAX, static_cast<cudaStream_t>(stream), a);
}
extern "C" int g5_dg_qpack(void const* q, i64 qs0, i64 qs1, void const* table, void const* st, void const* count, void* out,
                           void* pages, void* lengths, void* bosk, int width, void* stream) {
    DgPackArgs a{static_cast<BF const*>(q), static_cast<int const*>(table), static_cast<RowBlock const*>(st), static_cast<int const*>(count),
                 static_cast<BF*>(out), static_cast<int*>(pages), static_cast<int*>(lengths), static_cast<int*>(bosk), qs0, qs1, width};
    return launch(dg_qpack_kernel, dim3(UNITS), 256, 0, static_cast<cudaStream_t>(stream), a);
}
// Channel maxima of the optional keys (the caller zeroes ``top``)
extern "C" int g5_dg_top(void const* cache, i64 kp, i64 kh, i64 kt, void const* table, void const* st, void* top, int blocks, void* stream) {
    DgTopArgs a{{static_cast<BF const*>(cache), static_cast<int const*>(table), kp, kh, kt}, static_cast<RowBlock const*>(st), static_cast<float*>(top)};
    return launch(dg_top_kernel, dim3(HK, blocks), 256, 0, static_cast<cudaStream_t>(stream), a);
}
