// SPDX-License-Identifier: Apache-2.0
// Gate 5 Stage 1A: small shared layer for native Hopper (sm_90a) kernels. It uses the public CuTe/CUTLASS headers for the
// WGMMA instruction wrappers and plain PTX for barriers and TMA loads.
//
// Conventions used by every kernel here
//   * all shared-memory operands use the 128-byte swizzled layout; one "line" is 128 bytes (64 BF16 or 128 FP8 values)
//     and every matrix block starts on a 1024-byte boundary;
//   * WGMMA accumulators for a 64 x N product: thread t = t0 + 4 t1 + 32 w and register v = v0 + 2 v1 + 4 v2 hold
//     element (m, n) = (t1 + 8 v1 + 16 w, v0 + 2 t0 + 8 v2)   (CuTe ``CLayout_64xN``);
//   * a producer warp issues TMA loads into a ring of stages guarded by one "full" and one "empty" barrier per stage.
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <utility>

#include <cute/arch/mma_sm90_gmma.hpp>

namespace g5 {
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using i64 = int64_t;
using BF = __nv_bfloat16;
namespace gm = cute::SM90::GMMA;

#define G5D __device__ __forceinline__

// ------------------------------------------------------------------------------------------------ barriers and fences
G5D u32 sp(void const* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }
G5D void mbar_init(u64* b, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sp(b)), "r"(n) : "memory"); }
G5D void mbar_expect(u64* b, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sp(b)), "r"(bytes) : "memory");
}
G5D void mbar_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sp(b)) : "memory"); }
G5D void mbar_wait(u64* b, u32 parity) {
    asm volatile(
        "{\n.reg .pred P1;\nLAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" ::"r"(sp(b)), "r"(parity) : "memory");
}
// Clusters: groups of blocks that run at the same time and can reach each other's shared memory.
G5D void init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
G5D void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }             // all threads of all blocks of the cluster
G5D void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
G5D void cluster_sync() { cluster_arrive(); cluster_wait(); }
G5D void mbar_arrive_at(u64* b, int rank) {                                        // the same barrier in block ``rank`` of the cluster
    asm volatile("{\n.reg .b32 far;\nmapa.shared::cluster.u32 far, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [far];\n}"
                 ::"r"(sp(b)), "r"(rank) : "memory");
}
// Barrier over ``threads`` threads that all execute this same instruction.
// Data for a block of the cluster: ordinary stores into its shared memory, then an arrival that makes them visible to its waiters.
G5D void store_at(float4* p, int rank, float4 const& v) {
    asm volatile("{\n.reg .b32 far;\nmapa.shared::cluster.u32 far, %0, %1;\nst.shared::cluster.v4.f32 [far], {%2, %3, %4, %5};\n}"
                 ::"r"(sp(p)), "r"(rank), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
G5D void store_at(float* p, int rank, float2 const& v) {
    asm volatile("{\n.reg .b32 far;\nmapa.shared::cluster.u32 far, %0, %1;\nst.shared::cluster.v2.f32 [far], {%2, %3};\n}"
                 ::"r"(sp(p)), "r"(rank), "f"(v.x), "f"(v.y) : "memory");
}
G5D void mbar_sent(u64* b, int rank) {
    asm volatile("{\n.reg .b32 far;\nmapa.shared::cluster.u32 far, %0, %1;\nmbarrier.arrive.release.cluster.shared::cluster.b64 _, [far];\n}"
                 ::"r"(sp(b)), "r"(rank) : "memory");
}
G5D void mbar_received(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nL_wait:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra.uni L_wait;\n}"
                 ::"r"(sp(b)), "r"(parity) : "memory");
}
G5D void bar(int id, int threads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
G5D void bar_arrive(int id, int threads) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory"); }        // without waiting
struct Team {                                                                      // threads that work together: barrier and size
    int id, n;
    G5D void sync() const { bar(id, n); }
};
// Generic-proxy writes to shared memory become visible to WGMMA / TMA (async proxy).
G5D void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
G5D void proxy_fence_all() { asm volatile("fence.proxy.async;" ::: "memory"); }                          // global memory too
G5D void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
G5D void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> G5D void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }

// Keeps the compiler from moving register definitions into the span of an asynchronous WGMMA.
template <class T, int N> G5D void pin(T (&x)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if constexpr (sizeof(T) == 4 && std::is_same_v<T, float>) asm volatile("" : "+f"(x[i])::"memory");
        else asm volatile("" : "+r"(x[i])::"memory");
    }
}

// Overlapping launches ("programmatic dependent launch"): a kernel may be placed on the GPU while the kernel before it is
// still running. Every block first waits until all earlier kernels are done and their results are visible, and only then lets
// the next kernel come in, so whatever was written two or more launches ago is complete when a block starts.
G5D void dep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
G5D void dep_next() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
G5D void in_order() { dep_wait(); dep_next(); }

// Register hand-over between warpgroups of one block (all four warps of a warpgroup execute it).
template <int N> G5D void regs_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N)); }
template <int N> G5D void regs_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N)); }

// ------------------------------------------------------------------------------------------------ TMA loads
// ``once``: nobody needs the data again soon, so it leaves the L2 cache before everything else, e.g. before the code of the kernels. This helps in
// passes of a single request, which stream every weight once; with more requests other blocks still want the same data.
G5D u64 once_policy() { u64 p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
G5D void tma2(CUtensorMap const* m, void* dst, u64* mb, int c0, int c1, bool once = false) {
    if (once) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
                     ::"r"(sp(dst)), "l"(reinterpret_cast<u64>(m)), "r"(sp(mb)), "r"(c0), "r"(c1), "l"(once_policy()) : "memory");
    } else {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
                     ::"r"(sp(dst)), "l"(reinterpret_cast<u64>(m)), "r"(sp(mb)), "r"(c0), "r"(c1) : "memory");
    }
}
G5D void tma3(CUtensorMap const* m, void* dst, u64* mb, int c0, int c1, int c2, bool once = false) {
    if (once) {
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"
                     ::"r"(sp(dst)), "l"(reinterpret_cast<u64>(m)), "r"(sp(mb)), "r"(c0), "r"(c1), "r"(c2), "l"(once_policy()) : "memory");
    } else {
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
                     ::"r"(sp(dst)), "l"(reinterpret_cast<u64>(m)), "r"(sp(mb)), "r"(c0), "r"(c1), "r"(c2) : "memory");
    }
}

// The same load delivered to the blocks ``mask`` of the cluster, at the same offset; each block's own barrier counts the bytes.
G5D void tma2_cast(CUtensorMap const* m, void* dst, u64* mb, int c0, int c1, u16 mask, bool once = false) {
    if (once) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1, {%4, %5}], [%2], %3, %6;"
                     ::"r"(sp(dst)), "l"(reinterpret_cast<u64>(m)), "r"(sp(mb)), "h"(mask), "r"(c0), "r"(c1), "l"(once_policy()) : "memory");
    } else {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%4, %5}], [%2], %3;"
                     ::"r"(sp(dst)), "l"(reinterpret_cast<u64>(m)), "r"(sp(mb)), "h"(mask), "r"(c0), "r"(c1) : "memory");
    }
}

// Plain asynchronous copy (16-byte aligned addresses, size a multiple of 16) that counts towards the same barrier.
G5D void bulk(void* dst, void const* src, u32 bytes, u64* mb) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(sp(dst)), "l"(reinterpret_cast<u64>(src)), "r"(bytes), "r"(sp(mb)) : "memory");
}

// ``bytes`` from this block's shared memory to the address ``dst`` in *another* block of the cluster, whose own barrier ``mb`` counts them. Much
// faster than remote stores whose lanes go to different places. After ordinary stores the source needs ``proxy_fence``, and the sender may not
// leave before the other block has received the data.
G5D void send(void* dst, int rank, void const* src, u32 bytes, u64* mb) {
    asm volatile("{\n.reg .b32 to, far;\nmapa.shared::cluster.u32 to, %0, %1;\nmapa.shared::cluster.u32 far, %2, %1;\n"
                 "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [to], [%3], %4, [far];\n}"
                 ::"r"(sp(dst)), "r"(rank), "r"(sp(mb)), "r"(sp(src)), "r"(bytes) : "memory");
}

// ------------------------------------------------------------------------------------------------ WGMMA
// Descriptor of a swizzled-128B operand. K-major operands ignore ``lbo``. ``sbo`` is the distance of 8-line groups. (In a cluster the
// address of a block's own shared memory has its rank in the upper bits, which must not end up in the other fields.)
G5D u64 desc(u32 addr, u32 lbo = 16, u32 sbo = 1024) {
    return static_cast<u64>((addr >> 4) & 0x3fff) | (static_cast<u64>(lbo >> 4) << 16) | (static_cast<u64>(sbo >> 4) << 32) | (1ull << 62);
}
template <int N, bool FP8> struct SSOp;
#define G5_SS(N)                                                                                                  \
    template <> struct SSOp<N, false> { using T = gm::MMA_64x##N##x16_F32BF16BF16_SS<gm::Major::K, gm::Major::K>; }; \
    template <> struct SSOp<N, true> { using T = gm::MMA_64x##N##x32_F32E4M3E4M3_SS_TN<>; };
template <int N> struct RSOp;
#define G5_RS(N) \
    template <> struct RSOp<N> { using T = gm::MMA_64x##N##x16_F32BF16BF16_RS<gm::Major::K, gm::Major::MN>; };
G5_SS(32) G5_SS(64) G5_SS(128) G5_SS(192)
G5_RS(64) G5_RS(128) G5_RS(256)
#undef G5_SS
#undef G5_RS
template <class Op, size_t... I> G5D void ss_(u64 a, u64 b, float (&d)[sizeof...(I)], bool acc, std::index_sequence<I...>) {
    Op::fma(a, b, d[I]..., acc ? gm::ScaleOut::One : gm::ScaleOut::Zero);
}
// acc (+)= A[64 lines] x B[N lines]^T over one K chunk (16 BF16 or 32 FP8 = 32 bytes of every line)
template <int N, bool FP8 = false> G5D void mma_ss(u64 a, u64 b, float (&d)[N / 2], bool acc) {
    ss_<typename SSOp<N, FP8>::T>(a, b, d, acc, std::make_index_sequence<N / 2>{});
}
template <class Op, size_t... I> G5D void rs_(u32 const* a, u64 b, float (&d)[sizeof...(I)], std::index_sequence<I...>) {
    Op::fma(a[0], a[1], a[2], a[3], b, d[I]..., gm::ScaleOut::One);
}
// acc += A[64 x 16, BF16 registers] x B[16 lines of N values]
template <int N> G5D void mma_rs(u32 const* a, u64 b, float (&d)[N / 2]) {
    rs_<typename RSOp<N>::T>(a, b, d, std::make_index_sequence<N / 2>{});
}

// ------------------------------------------------------------------------------------------------ arithmetic
G5D float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
G5D float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
G5D float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }           // round to BF16, keep as FP32
G5D u32 pack2(float a, float b) {
    u32 y;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(y) : "f"(b), "f"(a));                   // ``a`` in the low half
    return y;
}
G5D u32 half2(float a, float b) {                                                 // two 16-bit floats, ``a`` in the low half
    u32 y;
    asm("{ .reg .f16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(y) : "f"(a), "f"(b));
    return y;
}
G5D float half_at(u32 x, int i) {
    float y;
    if (i) asm("{ .reg .f16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, h; }" : "=f"(y) : "r"(x));
    else asm("{ .reg .f16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l; }" : "=f"(y) : "r"(x));
    return y;
}
G5D float lo(u32 x) { u32 y = x << 16; return *reinterpret_cast<float*>(&y); }
G5D float hi(u32 x) { u32 y = x & 0xffff0000u; return *reinterpret_cast<float*>(&y); }
G5D void wide(uint4 x, float (&y)[8]) {                                            // 8 BF16 values as FP32
    y[0] = lo(x.x); y[1] = hi(x.x); y[2] = lo(x.y); y[3] = hi(x.y); y[4] = lo(x.z); y[5] = hi(x.z); y[6] = lo(x.w); y[7] = hi(x.w);
}
G5D float sq8(uint4 v) {                                                            // sum of 8 squares
    float s = lo(v.x) * lo(v.x);
    s = fmaf(hi(v.x), hi(v.x), s);
    s = fmaf(lo(v.y), lo(v.y), s); s = fmaf(hi(v.y), hi(v.y), s);
    s = fmaf(lo(v.z), lo(v.z), s); s = fmaf(hi(v.z), hi(v.z), s);
    s = fmaf(lo(v.w), lo(v.w), s); s = fmaf(hi(v.w), hi(v.w), s);
    return s;
}
G5D u32 norm2(u32 x, u32 w, float f) { const u32 y = pack2(lo(x) * f, hi(x) * f); return pack2(lo(y) * lo(w), hi(y) * hi(w)); }      // BF16 after both
G5D uint4 norm8(uint4 x, uint4 w, float f) {
    return make_uint4(norm2(x.x, w.x, f), norm2(x.y, w.y, f), norm2(x.z, w.z, f), norm2(x.w, w.w, f));
}
G5D uint4 add_rows(uint4 o, uint4 x) {                                             // BF16 sum of 8 channels
    return make_uint4(pack2(lo(o.x) + lo(x.x), hi(o.x) + hi(x.x)), pack2(lo(o.y) + lo(x.y), hi(o.y) + hi(x.y)),
                      pack2(lo(o.z) + lo(x.z), hi(o.z) + hi(x.z)), pack2(lo(o.w) + lo(x.w), hi(o.w) + hi(x.w)));
}
G5D u32 shx(u32 x, int m) { return __shfl_xor_sync(0xffffffff, x, m); }
// Loads of data that another block of the same launch has written: not served from a stale L1 line
G5D u32 fresh(u32 const* p) { return *static_cast<u32 const volatile*>(p); }
// Waits until a counter in device memory, written by other blocks of the same launch, reaches ``want``.
G5D void wait_for(int const* p, int mask, int want, int* error) {                  // a wrong table must not hang the device
    const long long t0 = clock64();
    while ((int(fresh(reinterpret_cast<u32 const*>(p))) & mask) != want)
        if (clock64() - t0 > 2000000000ll) { *error = 1; return; }
}
G5D float2 seen2(void const* p) { float2 x; asm volatile("ld.relaxed.gpu.global.v2.f32 {%0, %1}, [%2];" : "=f"(x.x), "=f"(x.y) : "l"(p) : "memory"); return x; }
G5D uint4 seen4(void const* p) {
    uint4 x;
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(p) : "memory");
    return x;
}
G5D float4 as_float4(uint4 x) { return make_float4(__uint_as_float(x.x), __uint_as_float(x.y), __uint_as_float(x.z), __uint_as_float(x.w)); }
template <int STEPS> G5D float shfl_sum(float x, int first = 1) {
    for (int i = 0; i < STEPS; ++i) x += __shfl_xor_sync(0xffffffff, x, first << i);
    return x;
}
template <int STEPS> G5D float shfl_max(float x, int first = 1) {
    for (int i = 0; i < STEPS; ++i) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, first << i));
    return x;
}
constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
G5D float rsqrt(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }       // rsqrtf without the care for tiny ``x``
G5D float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
G5D int again(int x) { asm volatile("" : "+r"(x)); return x; }                // derive values from ``x`` here instead of keeping them in registers
G5D float silu(float x) { return x * rcp(1.f + ex2(-LOG2E * x)); }
G5D u32 swiglu(u32 g, u32 u) {                                                     // two outputs; BF16 after every operation, as the model code
    const u32 s = pack2(silu(lo(g)), silu(hi(g)));
    return pack2(lo(s) * lo(u), hi(s) * hi(u));
}

// The math functions below repeat, operation by operation, what Triton 3.6 emits for the frozen selection kernels, so the
// native selection chain is bit-identical to them.
G5D float ex2n(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }      // keeps subnormals
G5D float expn(float x) { return ex2n(x * LOG2E); }                                                       // tl.exp
G5D float div_full(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
// a / b, correctly rounded, for many ``a`` and one ``b``: the steps of the compiler's own division (which adds a check for the extremes of the
// number range: |a| and |b| must be above 2^-100 or so, or ``a`` = 0).
G5D float refined_rcp(float b) { const float r = rcp(b); return fmaf(r, fmaf(-b, r, 1.f), r); }
G5D float div_by(float a, float b, float r) { const float q = a * r; return fmaf(r, fmaf(-b, q, a), q); }
G5D float fmz(float a, float b, float c) { float y; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c)); return y; }
G5D float log_core(float x, int off, float& f) {                                                           // returns the exponent part
    const bool tiny = x < 1.1754943508222875e-38f;
    if (tiny) x = x * 8388608.f;
    const int i = __float_as_int(x), e = (i + off) & int(0xff800000);
    f = __int_as_float(i - e) + -1.f;
    return fmz(float(e), 1.1920928955078125e-7f, tiny ? -23.f : 0.f);
}
G5D float log_ref(float x) {                                                                               // tl.log
    float f;
    const float e = log_core(x, -1059760811, f);
    float r = fmz(__int_as_float(0xBE055027), f, __int_as_float(0x3E1039F6));
    r = fmz(r, f, __int_as_float(0xBDF8CDCC));
    r = fmz(r, f, __int_as_float(0x3E0F2955));
    r = fmz(r, f, __int_as_float(0xBE2AD8B9));
    r = fmz(r, f, __int_as_float(0x3E4CED0B));
    r = fmz(r, f, __int_as_float(0xBE7FFF22));
    r = fmz(r, f, __int_as_float(0x3EAAAA78));
    r = fmz(r, f, -0.5f);
    r = fmz(e, __int_as_float(0x3F317218), fmz(f * r, f, f));
    return x == 0.f ? -INFINITY : r;                                                                        // finite, x >= 0
}
G5D float log2_ref(float x) {                                                                              // tl.math.log2
    float f;
    const float e = log_core(x, -1060439283, f);
    float r = fmz(__int_as_float(0x3DC6B27F), f, __int_as_float(0xBE2C7F30));
    r = fmz(r, f, __int_as_float(0x3E2FCF2A));
    r = fmz(r, f, __int_as_float(0xBE374E43));
    r = fmz(r, f, __int_as_float(0x3E520BF4));
    r = fmz(r, f, __int_as_float(0xBE763C8B));
    r = fmz(r, f, __int_as_float(0x3E93BF99));
    r = fmz(r, f, __int_as_float(0xBEB8AA49));
    r = fmz(r, f, __int_as_float(0x3EF6384A));
    r = fmz(r, f, __int_as_float(0xBF38AA3B));
    r = e + fmz(f, __int_as_float(0x3FB8AA3B), f * (f * r));
    return x == 0.f ? -INFINITY : r;
}

// ------------------------------------------------------------------------------------------------ descriptors of a pass
constexpr int FORMAT = 2;           // number of their format: raise it (also in ``__init__.py``) when a table or the partial results change

// One 32-token block of one request in one forward pass. The table lives in device memory: a captured graph serves any
// request, position, length and budget.
struct RowBlock {
    int slot, start, len;           // cache slot, position of the first row, visible tokens
    int flags;                      // RB_* bits
    int m0;                         // tiles [0, m0) are optional, [m0, ceil(len / 64)) always kept
    int pick, cap;                  // tiles to keep per request (all heads together) and at most per head
    short c0, shift, nc, gap;       // its attention blocks c0, c0 + 1 + gap, ... (nc of them), and partial results from slot c0 + shift
                                    // + row block * KV heads on. ``shift`` and ``gap`` are 0 except for rows that share their keys.
    int pad[3];
};
enum { RB_STORE8 = 1,               // copy this block's keys to the FP8 cache
       RB_SELECT = 2, RB_BOS = 4,   // select tiles from this pass's queries; fold token 0 for heads that skip tile 0
       RB_DENSE = 8, RB_MASK = 16,  // work table over every tile / over the tiles with token-mask bits
       RB_COMMIT = 32,              // clean block: its hidden rows end with the last layer's keys and values
       RB_PART = 64,                // always write partial results (the merge step then also reports the row totals)
       RB_LIST = 128,               // deal the tile lists of the last selection again (the block shares changed)
       RB_ANCHOR = 256 };           // another method selects from this pass's queries (evaluation only)
struct Seg {
    int qg;                         // query group (row block * nkv + KV head), -1 ends the block's table
    int kv;                         // KV head in the cache (slot * nkv + KV head)
    int begin, end;                 // entries of the list, or tiles when ``list`` is -1
    int part;                       // partial result: its slot (12 bits), piece k of its query group (8), pieces of the group (8); -1: complete, write the output
    int len;                        // visible tokens
    int list;                       // list id or -1
    int fold;                       // 4-bit mask of heads that fold token 0 (token-masked mode: first visible token)
};
// Partial results of a query group: ``pieces`` consecutive slots (0: written directly), ``fresh`` of them from this launch.
struct Span { int first, pieces, fresh; };

// LM head: the best three tokens of a slice of the vocabulary and row, and z = sum exp(logit - v[0]).
struct Slice { float v[3]; float z; int id[3]; int spare; };

// ------------------------------------------------------------------------------------------------ host helpers
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline EncodeFn encode_fn() {
    static EncodeFn fn = [] {
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
        return lib ? reinterpret_cast<EncodeFn>(dlsym(lib, "cuTensorMapEncodeTiled")) : nullptr;
    }();
    return fn;
}
// Tensor map with a 128-byte wide, 128B-swizzled box. ``dim`` in elements, ``stride`` in bytes for dims 1..rank-1.
inline int make_map(CUtensorMap* m, void const* base, CUtensorMapDataType type, int rank, cuuint64_t const* dim,
                    cuuint64_t const* stride, cuuint32_t const* box) {
    cuuint32_t one[5] = {1, 1, 1, 1, 1};
    EncodeFn fn = encode_fn();
    if (!fn) return -1;
    CUresult r = fn(m, type, rank, const_cast<void*>(base), dim, stride, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) fprintf(stderr, "g5: cuTensorMapEncodeTiled failed (%d)\n", static_cast<int>(r));
    return static_cast<int>(r);
}
inline int map2d(CUtensorMap* m, void const* base, CUtensorMapDataType type, int esize, i64 cols, i64 rows, i64 ld,
                 int box_rows) {
    cuuint64_t dim[2] = {cuuint64_t(cols), cuuint64_t(rows)}, stride[1] = {cuuint64_t(ld * esize)};
    cuuint32_t box[2] = {cuuint32_t(128 / esize), cuuint32_t(box_rows)};
    return make_map(m, base, type, 2, dim, stride, box);
}
inline int map3d(CUtensorMap* m, void const* base, CUtensorMapDataType type, int esize, i64 cols, i64 rows, i64 planes,
                 i64 ld, i64 lp, int box_rows) {
    cuuint64_t dim[3] = {cuuint64_t(cols), cuuint64_t(rows), cuuint64_t(planes)};
    cuuint64_t stride[2] = {cuuint64_t(ld * esize), cuuint64_t(lp * esize)};
    cuuint32_t box[3] = {cuuint32_t(128 / esize), cuuint32_t(box_rows), 1};
    return make_map(m, base, type, 3, dim, stride, box);
}
constexpr int SMEM_MAX = 232448;                                                   // most shared memory of a block
inline int sm_count() {
    static const int n = [] {
        int device = 0;
        cudaDeviceProp p;
        return cudaGetDevice(&device) || cudaGetDeviceProperties(&p, device) ? 0 : p.multiProcessorCount;
    }();
    return n;
}
inline int& overlap() { static int on = 1; return on; }                                // set by ``g5_overlap``
struct Place { int cluster; bool overlap; };                                       // blocks per cluster; may start before the previous kernel ends
template <class... E, class... A> int launch_in(Place p, void (*fn)(E...), dim3 grid, int threads, size_t smem, cudaStream_t s, A&&... args) {
    if (smem) {
        const cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return static_cast<int>(e);
    }
    cudaLaunchAttribute at[2];
    unsigned n = 0;
    if (p.overlap && overlap()) {
        at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[n++].val.programmaticStreamSerializationAllowed = 1;
    }
    if (p.cluster > 1) {
        at[n].id = cudaLaunchAttributeClusterDimension;
        at[n].val.clusterDim.x = p.cluster;
        at[n].val.clusterDim.y = at[n].val.clusterDim.z = 1;
        ++n;
    }
    const cudaLaunchConfig_t config{grid, dim3(threads), smem, s, at, n};
    return static_cast<int>(cudaLaunchKernelEx(&config, fn, std::forward<A>(args)...));
}
template <class F, class... A> int launch(F fn, dim3 grid, int threads, size_t smem, cudaStream_t s, A&&... args) {
    return launch_in(Place{1, true}, fn, grid, threads, smem, s, std::forward<A>(args)...);
}
// Clusters of ``cluster`` blocks that this GPU can run at the same time.
template <class F> int max_clusters(F fn, int cluster, int threads, size_t smem) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchAttribute at;
    at.id = cudaLaunchAttributeClusterDimension;
    at.val.clusterDim.x = cluster;
    at.val.clusterDim.y = at.val.clusterDim.z = 1;
    const cudaLaunchConfig_t config{dim3(cluster), dim3(threads), smem, nullptr, &at, 1u};
    int n = 0;
    return cudaOccupancyMaxActiveClusters(&n, fn, &config) == cudaSuccess && n > 0 ? n : 1;
}
}  // namespace g5
