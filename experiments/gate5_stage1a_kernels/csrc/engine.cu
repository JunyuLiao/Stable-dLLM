// SPDX-License-Identifier: Apache-2.0
// Decode-loop kernels: request state, the native block samplers, and the work table of passes that mix requests at
// different stages. They run inside the captured graph of a pass, so the host only reads one small record per request.
//
// The samplers are the models' own rules at temperature 0 (block of 32 tokens):
//   SDAR    accept every masked position whose best token has probability > 0.9, or else the single best one;
//   LLaDA   ``_joint_decode_block`` of the publisher's code: threshold 0.5 with a per-step floor, token rewrites, DELETE /
//           SPLIT edits, the anti-loop resampling and 16 refinement steps.
// A resampled or suppressed token is "the best token except one or two given ids", so the three best tokens of a row, which
// the LM-head kernel already returns, are enough and no logits leave the GPU. The anti-loop draw repeats
// ``torch.randint(n, (1,), device="cuda")``: word 0 of Philox4x32-10 at counter = draw index, modulo n.
#include "table.cuh"

namespace g5 {
constexpr int HIST = 1024;          // block states remembered per request (the rule stops after 1000 steps)
struct Slot {                       // one request, 112 words
    int rule;                       // 0 idle, 1 SDAR, 2 LLaDA
    int step, post, seen, draws;    // steps in this block, refinement steps, remembered states, random draws so far
    int done;                       // the block is finished
    u32 seed[2];
    int masks;                      // masked positions at block entry
    int load;                       // host command: 1 = new request, 2 = next block (seed and draw counter continue)
    int pad[6];
    int cur[32];                    // current tokens
    int orig[32];                   // 1: still one of the block's original masks (moves with edits)
    int prompt[32];                 // 1: prompt token, never written
};
struct TokenIds { int mask, del, split; };

G5D u32 philox(u32 k0, u32 k1, u32 n) {                                              // first output word for counter (n, 0, 0, 0)
    u32 c[4] = {n, 0, 0, 0};
    for (int r = 0; r < 10; ++r) {
        const u32 h0 = __umulhi(0xD2511F53u, c[0]), l0 = 0xD2511F53u * c[0], h1 = __umulhi(0xCD9E8D57u, c[2]), l1 = 0xCD9E8D57u * c[2];
        const u32 y0 = h1 ^ c[1] ^ k0, y2 = h0 ^ c[3] ^ k1;
        c[0] = y0; c[1] = l1; c[2] = y2; c[3] = l0;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    return c[0];
}
G5D u32 vote(bool x) { return __ballot_sync(0xffffffff, x); }

// Start of a pass. The host leaves its commands in pinned memory: the row-block table, new request records and the tokens of
// clean blocks. Block b < steps serves request b, the others copy the tokens of commit row b - steps.
__global__ void __launch_bounds__(32) begin_kernel(Slot const* cmd, int const* clean, RowBlock const* table, Slot* slots, i64* ids, RowBlock* rb, int steps) {
    in_order();
    const int b = blockIdx.x, t = threadIdx.x;
    if (t < int(sizeof(RowBlock) / 4)) reinterpret_cast<int*>(rb + b)[t] = reinterpret_cast<int const*>(table + b)[t];
    if (b >= steps) {
        ids[b * 32 + t] = clean[(b - steps) * 32 + t];
        return;
    }
    if (cmd[b].load) {
        int const* x = reinterpret_cast<int const*>(cmd + b);
        int* y = reinterpret_cast<int*>(slots + b);
        for (int i = t; i < int(sizeof(Slot) / 4); i += 32)
            if (i != offsetof(Slot, draws) / 4 || cmd[b].load == 1) y[i] = x[i];
    }
    __syncthreads();
    ids[b * 32 + t] = static_cast<Slot const volatile*>(slots)[b].cur[t];
}

// End of a pass: one sampler step per request. Thread = position in the block. ``top [row][3]``, ``conf [row]``. The host
// reads ``rec [request][64]`` (pinned): 32 tokens, then done and the number of steps.
__global__ void __launch_bounds__(32) sample_kernel(int const* top, float const* conf, Slot* slots, int* hist, u64* hash, int* rec, TokenIds id) {
    in_order();
    __shared__ int tok[64], org[64];
    const int b = blockIdx.x, i = threadIdx.x;
    Slot& s = slots[b];
    if (!s.rule || s.done) return;
    int const* best = top + (b * 32 + i) * 3;
    const float p = conf[b * 32 + i];
    const int old = s.cur[i], step = s.step;
    int x = best[0];
    if (s.rule == 1) {
        const bool m = old == id.mask;
        u32 take = vote(m && p > .9f);
        if (!take) {                                                               // the first position with the highest confidence
            const float q = m ? p : -INFINITY, hi = shfl_max<5>(q);
            take = vote(m && q == hi);
            take &= -take;
        }
        const int now = (take >> i) & 1 ? x : old;
        s.cur[i] = rec[b * 64 + i] = now;
        const u32 left = vote(now == id.mask);
        if (i == 0) { s.step = rec[b * 64 + 33] = step + 1; s.done = rec[b * 64 + 32] = !left; }
        return;
    }
    const bool fixed = s.prompt[i], mk = old == id.mask && !fixed;
    const int orig = s.orig[i];
    const u32 M = vote(mk);
    const int nm = __popc(M), fresh_masks = nm - __popc(vote(orig && old == id.mask)), post = s.post;
    u32 m = 0;
    if (nm) {                                                                      // masks to fill
        if (step < 32) {
            const int need = s.masks / 32 + (step < s.masks % 32) + fresh_masks;
            m = vote(mk && p > .5f);
            if (__popc(m) < need) {
                int rank = 0;                                                      // by confidence, ties to the lower position
                for (int j = 0; j < 32; ++j) {
                    const float q = __shfl_sync(0xffffffff, p, j);
                    rank += ((M >> j) & 1) && (q > p || (q == p && j < i));
                }
                m = vote(mk && rank < min(need, nm));
            }
        } else {
            m = M;
        }
    }
    const bool edit = !mk && !fixed && p > 0.f && old != x;                         // tokens to rewrite
    const u32 e = vote(edit);
    const bool final = post >= 16;
    if (final) {
        m = M;
        if (x == id.split || x == id.del) x = best[1] != id.split && best[1] != id.del ? best[1] : best[2];
    }
    int y = ((m >> i) & 1) || edit ? x : old;
    int n = s.seen;
    int* h = hist + i64(b) * HIST * 32;
    u64* hs = hash + i64(b) * HIST;
    // is this block state remembered? A 64-bit hash finds candidates, the tokens decide.
    u64 key = 0;
    auto known = [&] {
        key = (u64(u32(y)) + 0x9E3779B97F4A7C15ull * (i + 1)) * 0xD6E8FEB86659FD93ull;
        key = (key ^ (key >> 32)) * 0xD6E8FEB86659FD93ull;
        key ^= key >> 29;
#pragma unroll
        for (int d = 16; d; d >>= 1) key += __shfl_xor_sync(0xffffffff, key, d);
        for (int j = 0; j < n; j += 32) {
            u32 hit = vote(j + i < n && hs[j + i] == key);
            for (; hit; hit &= hit - 1)
                if (__all_sync(0xffffffff, h[(j + __ffs(hit) - 1) * 32 + i] == y)) return true;
        }
        return false;
    };
    bool old_state = known();
    int draws = s.draws;
    if ((m | e) && !final && old_state) {
        for (int k = 0; k < 5; ++k) {                                              // move one random changed position to its next best token
            u32 c = vote(y != old);
            if (!c) break;
            u32 r = philox(s.seed[0], s.seed[1], u32(draws++)) % u32(__popc(c));
            while (r--) c &= c - 1;
            if (i == __ffs(c) - 1) y = best[0] != y ? best[0] : best[1];
            old_state = known();
            if (!old_state) break;
        }
    }
    if (!old_state && n < HIST) {
        h[n * 32 + i] = y;
        if (i == 0) hs[n] = key;
        ++n;
    }
    // DELETE drops a token, SPLIT becomes [mask, old token]; the block keeps its length
    const u32 D = vote(y == id.del), S = vote(y == id.split), low = (1u << i) - 1;
    const int at = i - __popc(D & low) + __popc(S & low);
    tok[i] = tok[32 + i] = id.mask;                                                // what a shrunken block is padded with
    org[i] = org[32 + i] = 0;
    __syncthreads();
    if (y == id.split) { tok[at] = id.mask; org[at] = 0; tok[at + 1] = old; org[at + 1] = orig; }
    else if (y != id.del) { tok[at] = y; org[at] = orig; }
    __syncthreads();
    const int now = tok[i], o = org[i];
    s.cur[i] = rec[b * 64 + i] = now;
    s.orig[i] = o;
    const u32 left = vote(now == id.mask);
    const bool stable = __all_sync(0xffffffff, now == old) && !left;
    const int open = __popc(vote(o && now == id.mask)), next = stable ? post : open ? 0 : post + 1;
    if (i == 0) {
        s.step = rec[b * 64 + 33] = step + 1; s.seen = n; s.draws = draws; s.post = next;
        s.done = rec[b * 64 + 32] = stable || (!left && next > 16) || step + 1 >= 1000;
    }
}

// Work tables of a pass whose rows are at different stages, for several layers at once. Rows with RB_DENSE read every tile,
// commit rows as well (none in the last layer), RB_LIST rows the tile lists of their last selection, RB_MASK rows the tiles
// with a token-mask bit. All other rows keep their table.
constexpr int TABLES = 40;
struct TableArgs {
    RowBlock const* rb;
    int nkv, list_cap, seg_stride;
    int last;                       // commit rows read nothing in the tables from this one on
    struct {
        u64 const* bits;            // [list][tile][8]
        u32* lists;                 // [list][list_cap]
        int const* count;           // [list][2]
        Seg* segs;
        Span* span;
    } of[TABLES];
};
__global__ void __launch_bounds__(128) table_kernel(const __grid_constant__ TableArgs a) {
    in_order();
    __shared__ int n[16], fold[16], work[DEAL_WORDS];
    __shared__ u32 votes[4];
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, wp = t >> 5, nkv = a.nkv;
    auto const& y = a.of[blockIdx.y];
    const RowBlock rb = a.rb[b];
    const bool all = rb.flags & (RB_COMMIT | RB_DENSE), listed = rb.flags & RB_LIST, mask = rb.flags & RB_MASK;
    if (!all && !listed && !mask) return;
    const int tiles = int(blockIdx.y) >= a.last && (rb.flags & RB_COMMIT) ? 0 : (rb.len + 63) >> 6;
    if (t < nkv) {
        n[t] = all ? tiles : 0;
        fold[t] = 0;
        if (!all && listed) {
            const u32 e = y.lists[i64(b * nkv + t) * a.list_cap];
            n[t] = y.count[2 * (b * nkv + t)];
            fold[t] = rb.flags & RB_BOS ? 15 & ~(e >> 4 ? 0u : e) : 0;
        }
    }
    __syncthreads();
    if (!all && !listed)
        for (int kv = 0; kv < nkv; ++kv) {
            const i64 list = b * nkv + kv;
            int run = 0;
            for (int k0 = 0; k0 < tiles; k0 += 128) {
                const int k = k0 + t;
                u32 heads = 0;
                if (k < tiles)
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        u64 const* w = y.bits + (list * a.list_cap + k) * 8 + 2 * h;
                        heads |= u32((w[0] | w[1]) != 0) << h;
                    }
                const u32 v = vote(heads != 0);
                if (lane == 0) votes[wp] = v;
                __syncthreads();
                int at = run + __popc(v & ((1u << lane) - 1));
#pragma unroll
                for (int w = 0; w < 4; ++w) { if (w < wp) at += __popc(votes[w]); run += __popc(votes[w]); }
                if (heads) y.lists[list * a.list_cap + at] = (u32(k) << 4) | heads;
                __syncthreads();
            }
            if (t == 0) n[kv] = run;
        }
    __syncthreads();
    deal(Table{y.segs, y.span, nkv, a.seg_stride}, rb, b, t, Team{0, 128}, n, fold, !all, work);
}

// ------------------------------------------------------------------------------------------------ scans of other methods
// Evaluation only: exact BF16 scores of one query group (4 heads x 32 rows) against every visible key, reduced to what a
// published selection rule needs. All of them read each key once.
//   0  BLASST     largest score per row and 64-key tile                 out [head][tcap][32]
//   1  SparseD    log2 of the softmax mass per row and 32-key half tile   out [head][2 tcap][32]
//   2  Step-dLLM  largest score per (16 rows x 16 keys)                   out [head][2][4 tcap]
//   3  MAGE       softmax mass per key, summed over the 128 rows          out [qgroup][64 tcap]   (needs the row totals ``lse``)
// ``prefix`` 1: only keys before the live block, 2: only from tile pad[0] / 64 on (earlier entries are left as they are).
// Entries without a visible key are -inf (mode 3: 0).
struct ScanArgs {
    CUtensorMap q, k;
    RowBlock const* rb;
    float const* lse;               // [qgroup][128] log2 of the softmax sum of every row (mode 3)
    float* out;
    int nkv, splits, tcap, flag, prefix;
    float scale2;                   // softmax scale * log2(e)
};
constexpr int X_ST = 8, X_Q = X_ST * 16384, X_BAR = X_Q + 32768, X_SUM = X_BAR + 256, X_BYTES = X_SUM + 8 * 64 * 4;
template <int MODE> __global__ void __launch_bounds__(384, 1) scan_kernel(const __grid_constant__ ScanArgs a) {
    in_order();
    extern __shared__ __align__(1024) char buf[];
    u64 *full = reinterpret_cast<u64*>(buf + X_BAR), *empty = full + X_ST, *qfull = empty + X_ST;
    float* sums = reinterpret_cast<float*>(buf + X_SUM);
    const int t = threadIdx.x, wg = t >> 7, u = blockIdx.x / a.splits, part = blockIdx.x % a.splits;
    const RowBlock rb = a.rb[u / a.nkv];
    if (!(rb.flags & a.flag)) return;
    if (t == 256) {
        for (int s = 0; s < X_ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 8); }
        mbar_init(qfull, 1);
    }
    __syncthreads();
    const int len = a.prefix ? rb.start : rb.len, tiles = (len + 63) >> 6, skip = a.prefix == 2 ? rb.pad[0] >> 6 : 0;
    const int first = skip + int(i64(tiles - skip) * part / a.splits), n = skip + int(i64(tiles - skip) * (part + 1) / a.splits) - first;
    constexpr int PER = MODE == 0 ? 128 : MODE == 1 ? 256 : MODE == 2 ? 32 : 64;                      // values per tile of a query group
    if (wg == 2) {
        if (t == 256) {
            mbar_expect(qfull, 32768);
            for (int i = 0; i < 4; ++i) tma3(&a.q, buf + X_Q + i * 8192, qfull, (i & 1) * 64, (i >> 1) * 64, u);
            for (int i = 0; i < n; ++i) {
                const int s = i % X_ST, kv = rb.slot * a.nkv + u % a.nkv;
                mbar_wait(empty + s, ((i / X_ST) & 1) ^ 1);
                mbar_expect(full + s, 16384);
                tma3(&a.k, buf + s * 16384, full + s, 0, (first + i) * 64, kv);
                tma3(&a.k, buf + s * 16384 + 8192, full + s, 64, (first + i) * 64, kv);
            }
        } else if (part == a.splits - 1) {                                                             // nothing visible past the end
            const int runs = MODE == 3 ? 1 : MODE == 2 ? 8 : 4;                                          // runs of one tile's values
            for (int r = 0; r < runs; ++r) {
                const i64 row = i64(u) * PER * a.tcap + i64(r) * (PER / runs) * a.tcap;
                for (int i = tiles * (PER / runs) + t - 257; i < a.tcap * (PER / runs); i += 127) a.out[row + i] = MODE == 3 ? 0.f : -INFINITY;
            }
        }
        return;
    }
    const int tt = t & 127, lane = tt & 31, w = tt >> 5, t0 = lane & 3, t1 = lane >> 2;
    float z[2] = {};
    if (MODE == 3)
        for (int v1 = 0; v1 < 2; ++v1) z[v1] = a.lse[i64(u) * 128 + t1 + 8 * v1 + 16 * w + 64 * wg];
    mbar_wait(qfull, 0);
    const u32 q0 = sp(buf) + X_Q + wg * 16384;
    for (int i = 0; i < n; ++i) {
        const int s = i % X_ST, tile = first + i, nk = len - tile * 64;
        mbar_wait(full + s, (i / X_ST) & 1);
        const u32 y = sp(buf) + s * 16384;
        float S[32];
        pin(S);
        wg_fence();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const u64 dq = desc(q0 + h * 8192), dk = desc(y + h * 8192);
#pragma unroll
            for (int c = 0; c < 4; ++c) mma_ss<64>(dq + 2 * c, dk + 2 * c, S, h | c);
        }
        wg_commit();
        wg_wait<0>();
        pin(S);
        if (lane == 0) mbar_arrive(empty + s);
        if (nk < 64)
#pragma unroll
            for (int j = 0; j < 32; ++j)
                if (8 * (j >> 2) + 2 * t0 + (j & 1) >= nk) S[j] = -INFINITY;
        if (MODE == 0 || MODE == 1) {
#pragma unroll
            for (int v1 = 0; v1 < 2; ++v1) {
                const int row = t1 + 8 * v1 + 16 * w + 64 * wg;
                float* o = a.out + (i64(u) * 4 + (row >> 5)) * a.tcap * (MODE == 0 ? 32 : 64) + (row & 31);
                constexpr int H = MODE == 0 ? 1 : 2, N = 16 / H;
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    float x[N], mx = -INFINITY;
#pragma unroll
                    for (int j = 0; j < N; ++j) { x[j] = S[4 * ((h * N + j) >> 1) + 2 * v1 + (j & 1)]; mx = fmaxf(mx, x[j]); }
                    mx = shfl_max<2>(mx);
                    float r = mx * a.scale2;
                    if (MODE == 1) {
                        float sum = 0.f;
#pragma unroll
                        for (int j = 0; j < N; ++j) sum += ex2((x[j] - mx) * a.scale2);
                        sum = shfl_sum<2>(sum);
                        if (mx > -INFINITY) r += lg2(sum);
                    }
                    if (t0 == 0) o[i64(tile * H + h) * 32] = r;
                }
            }
        } else if (MODE == 2) {
            float* o = a.out + (i64(u) * 8 + wg * 4 + w) * 4 * a.tcap + 4 * tile;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 8; ++j) mx = fmaxf(mx, S[8 * h + j]);
                mx = shfl_max<5>(mx) * a.scale2;
                if (lane == 0) o[h] = mx;
            }
        } else {
            float* mine = sums + (wg * 4 + w) * 64;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float e = 0.f;
#pragma unroll
                for (int v1 = 0; v1 < 2; ++v1) e += ex2(S[4 * (j >> 1) + 2 * v1 + (j & 1)] * a.scale2 - z[v1]);
                e = shfl_sum<3>(e, 4);
                if (t1 == 0) mine[8 * (j >> 1) + 2 * t0 + (j & 1)] = e;
            }
            bar(1, 256);
            if (t < 64) {
                float e = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) e += sums[j * 64 + t];
                a.out[(i64(u) * a.tcap + tile) * 64 + t] = e;
            }
            bar(1, 256);
        }
    }
}
// BLASST's rule: going through the tiles in order, skip a tile for a head if in all its rows the tile's largest score is below
// the running maximum plus log(lambda).
__global__ void __launch_bounds__(32) skip_kernel(float const* mx, RowBlock const* rbs, u64* bits, int nkv, int tcap) {
    in_order();
    const int u = blockIdx.x, lane = threadIdx.x, qg = u >> 2, h = u & 3;
    const RowBlock rb = rbs[qg / nkv];
    if (!(rb.flags & RB_MASK)) return;
    const float limit = __int_as_float(rb.pad[0]);                                 // log2(lambda)
    float run = -INFINITY;
    for (int k = 0; k < (rb.len + 63) >> 6; ++k) {
        const float x = mx[(i64(u) * tcap + k) * 32 + lane];
        run = fmaxf(run, x);
        const bool skip = __all_sync(0xffffffff, x - run < limit);
        if (lane < 2) bits[(i64(qg) * tcap + k) * 8 + 2 * h + lane] = skip ? 0ull : ~0ull;
    }
}
}  // namespace g5

using namespace g5;
extern "C" int g5_begin(void const* cmd, void const* clean, void const* table, void* slots, void* ids, void* rb, int steps, int commits, void* stream) {
    return launch(begin_kernel, dim3(steps + commits), 32, 0, static_cast<cudaStream_t>(stream), static_cast<Slot const*>(cmd), static_cast<int const*>(clean),
                  static_cast<RowBlock const*>(table), static_cast<Slot*>(slots), static_cast<i64*>(ids), static_cast<RowBlock*>(rb), steps);
}
extern "C" int g5_sample(void const* top, void const* conf, void* slots, void* hist, void* hash, void* rec, int n, int mask, int del, int split, void* stream) {
    return launch(sample_kernel, dim3(n), 32, 0, static_cast<cudaStream_t>(stream), static_cast<int const*>(top), static_cast<float const*>(conf), static_cast<Slot*>(slots),
                  static_cast<int*>(hist), static_cast<u64*>(hash), static_cast<int*>(rec), TokenIds{mask, del, split});
}
// ``bits``, ``lists``, ``count``, ``segs``, ``span``: host arrays with one address per table (null: this input is not used).
extern "C" int g5_table(void const* rb, void const* bits, void const* lists, void const* count, void const* segs, void const* span, int tables,
                        int blocks, int nkv, int list_cap, int seg_stride, int last, void* stream) {
    if (tables > TABLES) return -1;
    TableArgs a{static_cast<RowBlock const*>(rb), nkv, list_cap, seg_stride, last};
    auto at = [](void const* host, int i) { return host ? static_cast<void* const*>(host)[i] : nullptr; };
    for (int i = 0; i < tables; ++i)
        a.of[i] = {static_cast<u64 const*>(at(bits, i)), static_cast<u32*>(at(lists, i)), static_cast<int const*>(at(count, i)),
                   static_cast<Seg*>(at(segs, i)), static_cast<Span*>(at(span, i))};
    return launch(table_kernel, dim3(blocks, tables), 128, 0, static_cast<cudaStream_t>(stream), a);
}
extern "C" int g5_scan(int mode, void const* q, int qgroups, void const* k, int kvs, i64 cap, void const* rb, void const* lse, void* out, int nkv,
                       int splits, int tcap, int flag, int prefix, float scale2, void* stream) {
    ScanArgs a{};
    if (map3d(&a.q, q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 128, 128, qgroups, 128, 128 * 128, 64)) return -2;
    if (map3d(&a.k, k, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 128, cap, kvs, 128, cap * 128, 64)) return -2;
    a.rb = static_cast<RowBlock const*>(rb); a.lse = static_cast<float const*>(lse); a.out = static_cast<float*>(out);
    a.nkv = nkv; a.splits = splits; a.tcap = tcap; a.flag = flag; a.prefix = prefix; a.scale2 = scale2;
    const auto fn = mode == 0 ? scan_kernel<0> : mode == 1 ? scan_kernel<1> : mode == 2 ? scan_kernel<2> : scan_kernel<3>;
    return launch(fn, dim3(qgroups * splits), 384, X_BYTES, static_cast<cudaStream_t>(stream), a);
}
extern "C" int g5_skip(void const* mx, void const* rb, void* bits, int qgroups, int nkv, int tcap, void* stream) {
    return launch(skip_kernel, dim3(qgroups * 4), 32, 0, static_cast<cudaStream_t>(stream), static_cast<float const*>(mx), static_cast<RowBlock const*>(rb), static_cast<u64*>(bits),
                  nkv, tcap);
}
