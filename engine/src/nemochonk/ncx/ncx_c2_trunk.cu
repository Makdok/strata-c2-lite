// ncx_c2_trunk.cu - trunk products of Contour C2-Lite for 1 to 8 rows per pass (see ncx_c2_trunk.hpp).
//
// The former kernel (k_gemv_iq_q8, ncx_iq_trunk.cuh) reads the codes byte by byte: 14 to 25 load instructions per block of
// 256 weights, which costs more than the memory itself.  Here a lane reads 16 bytes at a time, and a block asks for its first
// weights before the PDL wait and before it rounds the activations: the memory works meanwhile.
// The formats IQ1_S to IQ3_S are read four bytes at a time and decoded with tables, up to 32 KB for one format.  They stand in the
// shared memory of the block, so these products run in one large block per SM.
//
// Invariants:
//   * activations: iq_quant32_warp of ncx_iq_codec.cuh, unchanged (int8 per 32 values, (d, d * sum q)); BF16 matrices take them
//     as they are;
//   * a row is summed in the same order whatever the number of rows of the pass, the shape of the blocks or the number of
//     matrices per launch: the verification of proposed tokens needs the same bits for 1 to 8 rows.
#include "ncx_c2_trunk.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "ncx_iq_codec.cuh"
#include "ncx_pack.hpp"
#include "../nc_pdl.cuh"

namespace ncx::c2 {
namespace {

// ------------------------------------------------------------------------------------------------ loads of weights
// 16 bytes per lane, ld.global.cs: 430 GB/s on output.weight, 423 with ld.global.nc (RTX 5060)
// volatile: without it the compiler takes these lines for plain arithmetic and may move one above the test that says whether the row exists, so that the
// card reads past the end of the matrix
#ifndef NCX_C2_LD
#define NCX_C2_LD 1  // 0: ld.global.nc, 1: ld.global.cs
#endif
__device__ __forceinline__ uint4 ldw16(const uint8_t* p) {
#if NCX_C2_LD
    uint4 z;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w) : "l"(p));
    return z;
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}
__device__ __forceinline__ uint2 ldw8(const uint8_t* p) {
#if NCX_C2_LD
    uint2 z;
    asm volatile("ld.global.cs.v2.u32 {%0,%1},[%2];" : "=r"(z.x), "=r"(z.y) : "l"(p));
    return z;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}
__device__ __forceinline__ uint16_t ldw2(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
__device__ __forceinline__ float half_lo(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)(w & 0xFFFFu))); }
__device__ __forceinline__ float half_hi(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)(w >> 16))); }

// An int8 dot product accumulated on these bits is a float: exact below 2^22, no conversion instruction
constexpr int DOT0 = 0x4B400000;
__device__ __forceinline__ float dot_f(int s) { return __int_as_float(s) - 12582912.0f; }

// Rounded activations, in global memory or in the shared memory of the block (the compiler sees which after inlining)
struct Xi {
    const int8_t* q;
    const float2* s;
    int K;
    __device__ __forceinline__ int4 q16(int m, int i) const { return *reinterpret_cast<const int4*>(q + (size_t)m * K + i); }
    __device__ __forceinline__ int2 q8(int m, int i) const { return *reinterpret_cast<const int2*>(q + (size_t)m * K + i); }
    __device__ __forceinline__ float4 s2(int m, int blk) const { return *reinterpret_cast<const float4*>(s + (size_t)m * (K >> 5) + blk); }
    __device__ __forceinline__ float d1(int m, int blk) const { return *reinterpret_cast<const float*>(s + (size_t)m * (K >> 5) + blk); }
};

// The same in the shared memory of a block whose lanes own whole groups of 32: for each step of 32 groups, the first 16 codes of every group, then the
// last 16.  A warp reads 512 bytes in a row instead of 16 out of 32 (2 clocks instead of 4)
struct Xs {
    const int4* q;
    const float* d;
    int steps;      // of 1,024 values per row
};

// ------------------------------------------------------------------------------------------------ formats
// A format gives, for one lane and one step of CH weights: Raw (what it loads), Dec (codes as int8x4 words, scales),
// Xv (its activations) and the sum itself.
__device__ __forceinline__ float dot16(const uint4& q, const int4& x) {
    int i = __dp4a((int)q.x, x.x, DOT0);
    i = __dp4a((int)q.y, x.y, i);
    i = __dp4a((int)q.z, x.z, i);
    return dot_f(__dp4a((int)q.w, x.w, i));
}

// Q4_K (144 B per 256 weights) and Q5_K (176 B): a step is 4 blocks; the lane owns 16 weights of two neighbouring groups of 32
template <int CODE>
struct Q45K {
    static constexpr bool Q5 = CODE == DC_Q5_K;
    static constexpr int SBB = iq_sbb(CODE), CH = 1024;
    struct Raw { uint4 hd, hi, lo; };
    struct Dec { uint4 a, b; float s0, s1, m0, m1; };
    struct Xv { int4 a, b; float4 s; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 8) * SBB; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 3) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int, int c, int lane, Raw& r) {
        const uint8_t* p = rowp + (c * 4 + (lane >> 3)) * SBB;
        const int g = lane & 3, hf = (lane >> 2) & 1;
        r.hd = ldw16(p);
        if constexpr (Q5) r.hi = ldw16(p + 16 + 16 * hf);
        r.lo = ldw16(p + (Q5 ? 48 : 16) + 32 * g + 16 * hf);
    }
    static __device__ __forceinline__ uint32_t code(uint32_t lo, uint32_t hi, int bit) {
        if constexpr (Q5) return (lo & 0x0F0F0F0Fu) | (((hi >> bit) & 0x01010101u) << 4);
        else return lo & 0x0F0F0F0Fu;
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int g = lane & 3, hf = (lane >> 2) & 1, sh = (g & 1) * 16;
        const uint32_t a0 = r.hd.y >> sh, a1 = r.hd.z >> sh, a2 = r.hd.w >> sh;
        const uint32_t sc = g >= 2 ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mn = g >= 2 ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float ds = half_lo(r.hd.x), dm = hf == 0 ? half_hi(r.hd.x) : 0.0f;  // the minimum term is counted once per group of 32
        d.s0 = ds * (float)(sc & 0xFFu);
        d.s1 = ds * (float)((sc >> 8) & 0xFFu);
        d.m0 = dm * (float)(mn & 0xFFu);
        d.m1 = dm * (float)((mn >> 8) & 0xFFu);
        d.a.x = code(r.lo.x, r.hi.x, 2 * g);
        d.a.y = code(r.lo.y, r.hi.y, 2 * g);
        d.a.z = code(r.lo.z, r.hi.z, 2 * g);
        d.a.w = code(r.lo.w, r.hi.w, 2 * g);
        d.b.x = code(r.lo.x >> 4, r.hi.x, 2 * g + 1);
        d.b.y = code(r.lo.y >> 4, r.hi.y, 2 * g + 1);
        d.b.z = code(r.lo.z >> 4, r.hi.z, 2 * g + 1);
        d.b.w = code(r.lo.w >> 4, r.hi.w, 2 * g + 1);
    }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 32 + (lane >> 3) * 8 + 2 * (lane & 3), hf = (lane >> 2) & 1;
        v.s = x.s2(m, blk);
        v.a = x.q16(m, 32 * blk + 16 * hf);
        v.b = x.q16(m, 32 * blk + 32 + 16 * hf);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        acc = fmaf(dot16(d.a, v.a), d.s0 * v.s.x, acc);
        acc = fmaf(-d.m0, v.s.y, acc);
        acc = fmaf(dot16(d.b, v.b), d.s1 * v.s.z, acc);
        return fmaf(-d.m1, v.s.w, acc);
    }
};

__device__ __forceinline__ void q6_words(uint32_t a, uint32_t b, uint32_t h, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3) {
    q0 = iq_sub_bytes((a & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4), 0x20202020u);
    q1 = iq_sub_bytes((b & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4), 0x20202020u);
    q2 = iq_sub_bytes(((a >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4), 0x20202020u);
    q3 = iq_sub_bytes(((b >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4), 0x20202020u);
}

// Q6_K, layout L_Q6_K: a step is 8 blocks; the lane owns 16 weights in each of four groups of 32
struct Q6KL {
    static constexpr int CH = 2048;
    struct Raw { uint4 a, b, h; uint2 sc; uint32_t d; };
    struct Dec { uint4 q0, q1, q2, q3; float s0, s1, s2, s3; };
    struct Xv { int4 q0, q1, q2, q3; float4 s0, s1; };
    static __host__ __device__ size_t row_bytes(int K) { return ((size_t)(K >> 8) * 210 + 15) & ~(size_t)15; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 2) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int K, int c, int lane, Raw& r) {
        const int nsb = K >> 8, sb = c * 8 + (lane >> 2), n = (lane >> 1) & 1, hf = lane & 1;
        const uint8_t* p = rowp + sb * 192 + 16 * hf;
        r.a = ldw16(p + 64 * n);
        r.b = ldw16(p + 64 * n + 32);
        r.h = ldw16(p + 128 + 32 * n);
        r.sc = ldw8(rowp + 192 * nsb + 16 * sb + 8 * n);
        r.d = ldw2(rowp + 208 * nsb + 2 * sb);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int sh = 8 * (lane & 1);
        const float ds = half_lo(r.d);
        d.s0 = ds * (float)(int)(int8_t)(r.sc.x >> sh);
        d.s1 = ds * (float)(int)(int8_t)(r.sc.x >> (sh + 16));
        d.s2 = ds * (float)(int)(int8_t)(r.sc.y >> sh);
        d.s3 = ds * (float)(int)(int8_t)(r.sc.y >> (sh + 16));
        q6_words(r.a.x, r.b.x, r.h.x, d.q0.x, d.q1.x, d.q2.x, d.q3.x);
        q6_words(r.a.y, r.b.y, r.h.y, d.q0.y, d.q1.y, d.q2.y, d.q3.y);
        q6_words(r.a.z, r.b.z, r.h.z, d.q0.z, d.q1.z, d.q2.z, d.q3.z);
        q6_words(r.a.w, r.b.w, r.h.w, d.q0.w, d.q1.w, d.q2.w, d.q3.w);
    }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 64 + (lane >> 2) * 8 + 4 * ((lane >> 1) & 1), o = 32 * blk + 16 * (lane & 1);
        v.s0 = x.s2(m, blk);
        v.s1 = x.s2(m, blk + 2);
        v.q0 = x.q16(m, o);
        v.q1 = x.q16(m, o + 32);
        v.q2 = x.q16(m, o + 64);
        v.q3 = x.q16(m, o + 96);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        acc = fmaf(dot16(d.q0, v.q0), d.s0 * v.s0.x, acc);
        acc = fmaf(dot16(d.q1, v.q1), d.s1 * v.s0.z, acc);
        acc = fmaf(dot16(d.q2, v.q2), d.s2 * v.s1.x, acc);
        return fmaf(dot16(d.q3, v.q3), d.s3 * v.s1.z, acc);
    }
};

// IQ4_XS (136 B per 256 weights, 8-byte aligned): a step is 2 blocks; the lane owns 16 weights of one group of 32
struct IQ4X {
    static constexpr int CH = 512;
    struct Raw { uint2 hd, q; };
    struct Dec { uint4 q; float s; };
    struct Xv { int2 a, b; float d; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 8) * 136; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 4) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int, int c, int lane, Raw& r) {
        const uint8_t* p = rowp + (c * 2 + (lane >> 4)) * 136;
        r.hd = ldw8(p);
        r.q = ldw8(p + 8 + 8 * (lane & 15));
    }
    static __device__ __forceinline__ uint32_t nib(uint32_t t) {  // four bytes 0..15 -> their IQ4 values
        const uint32_t p = (t | (t >> 4)) & 0x00FF00FFu;
        return iq4nl_decode_nib4((p & 0xFFu) | (p >> 8));
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int ib = (lane >> 1) & 7;
        const uint32_t ls = ((r.hd.y >> (4 * ib)) & 15u) | (((r.hd.x >> (16 + 2 * ib)) & 3u) << 4);
        d.s = half_lo(r.hd.x) * (float)((int)ls - 32);
        d.q.x = nib(r.q.x & 0x0F0F0F0Fu);
        d.q.y = nib(r.q.y & 0x0F0F0F0Fu);
        d.q.z = nib((r.q.x >> 4) & 0x0F0F0F0Fu);
        d.q.w = nib((r.q.y >> 4) & 0x0F0F0F0Fu);
    }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 16 + (lane >> 1), o = 32 * blk + 8 * (lane & 1);
        v.d = x.d1(m, blk);
        v.a = x.q8(m, o);
        v.b = x.q8(m, o + 16);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        int i = __dp4a((int)d.q.x, v.a.x, DOT0);
        i = __dp4a((int)d.q.y, v.a.y, i);
        i = __dp4a((int)d.q.z, v.b.x, i);
        i = __dp4a((int)d.q.w, v.b.y, i);
        return fmaf(dot_f(i), d.s * v.d, acc);
    }
};

__device__ __forceinline__ uint32_t ldw4_a2(const uint8_t* p) { return (uint32_t)ldw2(p) | ((uint32_t)ldw2(p + 2) << 16); }
// Q6_K in GGUF order (210 B, 2-byte aligned): a step is 2 blocks; the lane owns 4 weights in each of four groups of 32
struct Q6KG {
    static constexpr int CH = 512;
    struct Raw { uint32_t a, b, h; uint16_t s0, s1, s2, s3, d; };
    struct Dec { uint32_t q0, q1, q2, q3; float s0, s1, s2, s3; };
    struct Xv { int q0, q1, q2, q3; float4 s0, s1; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 8) * 210; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 4) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int, int c, int lane, Raw& r) {
        const uint8_t* p = rowp + (c * 2 + (lane >> 4)) * 210;
        const int n = (lane >> 3) & 1, u = lane & 7;
        r.a = ldw4_a2(p + 64 * n + 4 * u);
        r.b = ldw4_a2(p + 64 * n + 32 + 4 * u);
        r.h = ldw4_a2(p + 128 + 32 * n + 4 * u);
        r.s0 = ldw2(p + 192 + 8 * n);
        r.s1 = ldw2(p + 194 + 8 * n);
        r.s2 = ldw2(p + 196 + 8 * n);
        r.s3 = ldw2(p + 198 + 8 * n);
        r.d = ldw2(p + 208);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int sh = 8 * ((lane >> 2) & 1);
        const float ds = half_lo(r.d);
        d.s0 = ds * (float)(int)(int8_t)(r.s0 >> sh);
        d.s1 = ds * (float)(int)(int8_t)(r.s1 >> sh);
        d.s2 = ds * (float)(int)(int8_t)(r.s2 >> sh);
        d.s3 = ds * (float)(int)(int8_t)(r.s3 >> sh);
        q6_words(r.a, r.b, r.h, d.q0, d.q1, d.q2, d.q3);
    }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 16 + (lane >> 4) * 8 + 4 * ((lane >> 3) & 1), o = 32 * blk + 4 * (lane & 7);
        v.s0 = x.s2(m, blk);
        v.s1 = x.s2(m, blk + 2);
        v.q0 = *reinterpret_cast<const int*>(x.q + (size_t)m * x.K + o);
        v.q1 = *reinterpret_cast<const int*>(x.q + (size_t)m * x.K + o + 32);
        v.q2 = *reinterpret_cast<const int*>(x.q + (size_t)m * x.K + o + 64);
        v.q3 = *reinterpret_cast<const int*>(x.q + (size_t)m * x.K + o + 96);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        acc = fmaf(dot_f(__dp4a((int)d.q0, v.q0, DOT0)), d.s0 * v.s0.x, acc);
        acc = fmaf(dot_f(__dp4a((int)d.q1, v.q1, DOT0)), d.s1 * v.s0.z, acc);
        acc = fmaf(dot_f(__dp4a((int)d.q2, v.q2, DOT0)), d.s2 * v.s1.x, acc);
        return fmaf(dot_f(__dp4a((int)d.q3, v.q3, DOT0)), d.s3 * v.s1.z, acc);
    }
};

// Q8_0 in GGUF order (34 B per group of 32, 2-byte aligned): a step is 16 groups; the lane owns 16 weights of one group
struct Q80G {
    static constexpr int CH = 512;
    struct Raw { uint4 a; uint16_t d; };
    struct Dec { uint4 a; float s; };
    struct Xv { int4 a; float d; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 5) * 34; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 1) * 32 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int, int c, int lane, Raw& r) {
        const uint8_t* p = rowp + (c * 16 + (lane >> 1)) * 34;
        r.d = ldw2(p);
        const uint8_t* q = p + 2 + 16 * (lane & 1);
        r.a.x = ldw4_a2(q);
        r.a.y = ldw4_a2(q + 4);
        r.a.z = ldw4_a2(q + 8);
        r.a.w = ldw4_a2(q + 12);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int, Dec& d) { d.a = r.a; d.s = half_lo(r.d); }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 16 + (lane >> 1);
        v.d = x.d1(m, blk);
        v.a = x.q16(m, 32 * blk + 16 * (lane & 1));
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) { return fmaf(dot16(d.a, v.a), d.s * v.d, acc); }
};

// ---- IQ1_S to IQ3_S, at any even address: a lane holds a whole group of 32 weights, a step is 4 blocks of one row, 8 lanes each.
// The codes become operands of dp4a through tables, made once in the memory of the card and copied by each block into its shared memory: random reads through
// the L1 cache, which the weights go through as well, cost more than twice as much.
//   T_S3, T_X3: four weights with their signs: code | signs << 8 | ninth bit of the code << 12
//   T_ONE, T_S2, T_XS, T_XXS: eight nibbles, the selectors of a byte permutation over the values of the format, weight 0 first: bits 0 and 1 of a nibble
//     give the magnitude, bit 2 the sign (T_ONE: which of the two deltas, bit 11 of the index)
//   T_SIGN8, T_SIGN7: the sign bits of such nibbles, from eight signs, or from seven and their parity
enum : int { T_S3 = 0, T_X3 = 8192, T_ONE = T_X3 + 4096, T_S2 = T_ONE + 4096, T_SIGN8 = T_S2 + 1024, T_XS = T_SIGN8 + 256, T_SIGN7 = T_XS + 512, T_XXS = T_SIGN7 + 128,
             T_WORDS = T_XXS + 256 };
__device__ __align__(16) uint32_t g_tab[T_WORDS];
__device__ __forceinline__ uint32_t look(const uint32_t* tb, int o, uint32_t at) { return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(tb + o) + at); }  // at: 4 x the index

__device__ __forceinline__ uint32_t lds4(const uint8_t* p) {
    uint32_t z;
    asm volatile("ld.global.cs.u32 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
__device__ __forceinline__ uint32_t lds2(const uint8_t* p) {
    uint32_t z;
    asm volatile("ld.global.cs.u16 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
__device__ __forceinline__ uint32_t lds1(const uint8_t* p) {
    uint32_t z;
    asm volatile("ld.global.cs.u8 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
__device__ uint32_t nibbles(const uint8_t (&v)[8]) {
    uint32_t n = 0;
    for (int i = 0; i < 8; ++i) n |= (uint32_t)v[i] << (4 * i);
    return n;
}
__global__ void k_tables() {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T_WORDS; i += gridDim.x * blockDim.x) {
        const int t = i >= T_XXS ? T_XXS : i >= T_SIGN7 ? T_SIGN7 : i >= T_XS ? T_XS : i >= T_SIGN8 ? T_SIGN8 : i >= T_S2 ? T_S2 : i >= T_ONE ? T_ONE : i >= T_X3 ? T_X3 : T_S3, k = i - t;
        uint8_t v[8] = {};
        uint32_t w = 0;
        if (t == T_S3 || t == T_X3) {
            const uint32_t g = t == T_S3 ? iqtab::iq3s_grid[(k & 255) | (k >> 12) << 8] : iqtab::iq3xxs_grid[k & 255];
            for (int j = 0; j < 4; ++j) {
                const int m = (g >> (8 * j)) & 255;
                w |= (uint32_t)(uint8_t)((k >> (8 + j)) & 1 ? -m : m) << (8 * j);
            }
        } else if (t == T_ONE) {
            for (int j = 0; j < 8; ++j) v[j] = ((iqtab::iq1s_grid_gpu[k & 2047] >> (8 * (j & 3) + 4 * (j >> 2))) & 3) | (k >> 11) << 2;  // weights 0 to 3 in the low nibbles
            w = nibbles(v);
        } else if (t == T_SIGN8 || t == T_SIGN7) {
            const int s = t == T_SIGN8 ? k : k | (__popc(k) & 1) << 7;
            for (int j = 0; j < 8; ++j) v[j] = ((s >> j) & 1) << 2;
            w = nibbles(v);
        } else {  // 8, 25, 43 -> 0, 1, 2
            const uint64_t g = t == T_S2 ? iqtab::iq2s_grid[k] : t == T_XS ? iqtab::iq2xs_grid[k] : iqtab::iq2xxs_grid[k];
            for (int j = 0; j < 8; ++j) v[j] = (uint32_t)(g >> (8 * j + 4)) & 3;
            w = nibbles(v);
        }
        g_tab[i] = w;
    }
}
// Four times seven signs in the low 28 bits of v (whatever is above) -> a byte each; bit 7 makes the count of minus signs of the byte even
__device__ __forceinline__ uint32_t signs_of_28(uint32_t v) {
    v += v & 0xFFFFFF80u;  // each addition moves the fields above a boundary up by one bit
    v += v & 0xFFFF8000u;
    v += v & 0xFF800000u;
    uint32_t p = v ^ (v << 4);
    p ^= p << 2;
    return v ^ ((p ^ (p << 1)) & 0x80808080u);  // the parity takes in what was in bit 7: it goes away
}

template <int CODE>
struct IQX {
    static constexpr bool XXS = CODE == DC_IQ2_XXS, XS = CODE == DC_IQ2_XS, S2 = CODE == DC_IQ2_S, X3 = CODE == DC_IQ3_XXS, S3 = CODE == DC_IQ3_S,
                          S1 = CODE == DC_IQ1_S, M1 = CODE == DC_IQ1_M;
    static_assert(XXS || XS || S2 || X3 || S3 || S1 || M1);
    static constexpr bool ONE = S1 || M1;                              // weights -1, 0, 1 and a delta
    static constexpr bool TWO = XS || S2 || M1;                        // a scale per 16 weights instead of 32
    static constexpr bool WIDE = XXS || XS || X3 || S3;                // 8 bytes of codes per group instead of 4
    static constexpr int SBB = iq_sbb(CODE), CH = 1024, STEP = 4 * SBB;
    // The part of g_tab the format needs: TAB words from T0 (IQ2_XXS: the signs of IQ2_XS come first)
    static constexpr int T0 = S3 ? T_S3 : X3 ? T_X3 : ONE ? T_ONE : S2 ? T_S2 : XS ? T_XS : T_SIGN7, TAB = S3 ? 8192 : X3 || ONE ? 4096 : S2 ? 1280 : XS ? 640 : 384;
    static __device__ __forceinline__ void fill(uint32_t* tb) {
        #pragma unroll 1
        for (int i = threadIdx.x; i < TAB / 4; i += blockDim.x) reinterpret_cast<uint4*>(tb)[i] = __ldg(reinterpret_cast<const uint4*>(g_tab + T0) + i);
    }
    struct At { const uint8_t *c, *t, *s, *s1, *f, *e, *d; };          // where the fields of the lane are in a step
    struct Raw { uint32_t c0, c1, c2, s0, s1, e, f, d; };
    struct Dec { uint4 a, b; float s0, s1; };
    struct Xv { int4 a, b; float d; };
    static __host__ __device__ constexpr size_t row_bytes(int K) { return (size_t)(K >> 8) * SBB; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 3) * 256 < K; }

    // The fields of a block that are read as words start 0 or 2 bytes after a multiple of 4, the same way for all of them, from a step to the next (4 blocks)
    // and, in one matrix, from a row to the next when K is a multiple of 512: they are read as aligned words, one more than they fill when they start at 2.
    // Every word holds bytes of the matrix
    static __device__ __forceinline__ uint32_t skew(const uint8_t* rowp, int lane) { return (uint32_t)(reinterpret_cast<uintptr_t>(rowp) + (lane >> 3) * SBB + (M1 ? 0 : 2)) & 2u; }
    static __device__ __forceinline__ At at(const uint8_t* p, int lane, uint32_t sk) {
        const uint32_t ib = lane & 7, b = (lane >> 3) * SBB;
        At a{};
        a.c = p + (b + (M1 ? 0u : 2u) + (WIDE ? 8u : 4u) * ib) - sk;
        if constexpr (XXS) a.t = p + (b + 2u + 4u + sk + 8u * ib);     // the last word, when there is one more; else the second again
        a.d = M1 ? p + (b + 48u) - sk : p + b;
        if constexpr (M1) a.t = p + (b + 48u + 4u + sk);               // the same
        if constexpr (M1 || S1) a.e = p + (b + (M1 ? 32u : 34u) + 2u * ib);
        if constexpr (XS) a.e = p + (b + 66u + ib);
        if constexpr (X3 || S2 || S3) a.s = p + (b + (X3 ? 66u : S2 ? 34u : 74u) + 4u * ib) - sk;
        if constexpr (X3) a.s1 = p + (b + 66u + 4u * ib + sk);         // the same
        if constexpr (S2 || S3) { a.f = p + (b + 66u + ib); a.e = p + (b + (S2 ? 74u + ib : 106u + (ib >> 1))); }
        return a;
    }
    static __device__ __forceinline__ void load(const At& a, size_t o, Raw& r) {  // o: from the step of a to the one to load
        r.c0 = lds4(a.c + o);
        r.c1 = lds4(a.c + o + 4);
        if constexpr (WIDE) r.c2 = lds4(XXS ? a.t + o : a.c + o + 8);
        if constexpr (X3 || S2 || S3) { r.s0 = lds4(a.s + o); r.s1 = lds4(X3 ? a.s1 + o : a.s + o + 4); }
        if constexpr (M1 || S1) r.e = lds2(a.e + o);
        if constexpr (XS || S2 || S3) r.e = lds1(a.e + o);
        if constexpr (S2 || S3) r.f = lds1(a.f + o);
        if constexpr (M1) { r.s0 = lds4(a.d + o); r.s1 = lds4(a.d + o + 4); r.d = lds4(a.t + o); }
        else r.d = lds2(a.d + o);
    }
    // d (2 s + 1) / 8 (IQ1, IQ2), / 4 (IQ3_XXS) or / 1, exact, without a conversion: 2 s + 1 is put below the leading bit of a float
    static __device__ __forceinline__ float scale(float d, uint32_t s) {
        constexpr uint32_t E = S3 ? 0x4B000001u : X3 ? 0x4A000001u : 0x49800001u;
        return d * (__uint_as_float(s * 2u + E) - (S3 ? 8388608.0f : X3 ? 2097152.0f : 1048576.0f));
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, uint32_t sk, const uint32_t* tb, Dec& v) {
        [[maybe_unused]] const uint32_t ib = lane & 7;
        const uint32_t pm = 0x3210u + sk * 0x1111u;
        const uint32_t g0 = __byte_perm(r.c0, r.c1, pm);
        [[maybe_unused]] const uint32_t g1 = WIDE ? __byte_perm(r.c1, r.c2, pm) : 0u, sg = X3 || S2 || S3 ? __byte_perm(r.s0, r.s1, pm) : 0u;
        uint32_t w[8];
        if constexpr (X3 || S3) {
            const float d = half_lo(r.d);
            v.s0 = v.s1 = scale(d, X3 ? sg >> 28 : (r.e >> (4 * (ib & 1))) & 15u);
            const uint32_t s = X3 ? signs_of_28(sg) : sg;
            uint32_t na = s & 0x0F0F0F0Fu, nb = (s >> 4) & 0x0F0F0F0Fu;  // the signs of the even words, of the odd ones
            if constexpr (S3) {
                na |= ((r.f & 0x55u) * 0x00410410u) & 0x10101010u;
                nb |= ((r.f & 0xAAu) * 0x00208208u) & 0x10101010u;
            }
            const uint32_t i0 = __byte_perm(g0, na, 0x5240u) << 2, i1 = __byte_perm(g0, nb, 0x5341u) << 2, i2 = __byte_perm(g1, na, 0x7260u) << 2, i3 = __byte_perm(g1, nb, 0x7361u) << 2;
            w[0] = look(tb, 0, i0 & 0xFFFFu); w[1] = look(tb, 0, i1 & 0xFFFFu); w[2] = look(tb, 0, i0 >> 16); w[3] = look(tb, 0, i1 >> 16);
            w[4] = look(tb, 0, i2 & 0xFFFFu); w[5] = look(tb, 0, i3 & 0xFFFFu); w[6] = look(tb, 0, i2 >> 16); w[7] = look(tb, 0, i3 >> 16);
        } else {
            uint32_t n[4];
            if constexpr (M1) {  // the scale of the block is shared out over its last four words, above the scales of 16 weights
                const uint32_t x = __byte_perm(r.s0, r.s1, pm), y = __byte_perm(r.s1, r.d, pm), s = ((ib & 4) ? y : x) >> (8 * (ib & 2) + 6 * (ib & 1));
                const float d = half_lo(((x >> 12) & 0xFu) | ((x >> 24) & 0xF0u) | ((y >> 4) & 0xF00u) | ((y >> 16) & 0xF000u));
                v.s0 = scale(d, s & 7u);
                v.s1 = scale(d, (s >> 3) & 7u);
            } else {
                const float d = half_lo(r.d);
                v.s0 = scale(d, S1 ? (r.e >> 12) & 7u : XXS ? g1 >> 28 : r.e & 15u);
                v.s1 = TWO ? scale(d, r.e >> 4) : v.s0;
            }
            if constexpr (XXS) {
                n[0] = look(tb, T_XXS - T0, (g0 << 2) & 0x3FCu) | look(tb, T_SIGN7 - T0, (g1 << 2) & 0x1FCu);
                n[1] = look(tb, T_XXS - T0, (g0 >> 6) & 0x3FCu) | look(tb, T_SIGN7 - T0, (g1 >> 5) & 0x1FCu);
                n[2] = look(tb, T_XXS - T0, (g0 >> 14) & 0x3FCu) | look(tb, T_SIGN7 - T0, (g1 >> 12) & 0x1FCu);
                n[3] = look(tb, T_XXS - T0, (g0 >> 22) & 0x3FCu) | look(tb, T_SIGN7 - T0, (g1 >> 19) & 0x1FCu);
            } else if constexpr (XS) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t c = h ? g1 : g0, i = (c << 2) & 0x07FC07FCu, j = (c >> 7) & 0x01FC01FCu;
                    n[2 * h] = look(tb, T_XS - T0, i & 0xFFFFu) | look(tb, T_SIGN7 - T0, j & 0xFFFFu);
                    n[2 * h + 1] = look(tb, T_XS - T0, i >> 16) | look(tb, T_SIGN7 - T0, j >> 16);
                }
            } else {  // two indexes per word: a byte of code each, and above it the bits kept apart (a product puts two fields in their places)
                uint32_t i0 = __byte_perm(g0, 0u, 0x4140u) << 2, i1 = __byte_perm(g0, 0u, 0x4342u) << 2;
                if constexpr (S2) {
                    i0 |= (r.f * 0x01000400u) & 0x0C000C00u;
                    i1 |= (r.f * 0x00100040u) & 0x0C000C00u;
                    n[0] = look(tb, T_S2 - T0, i0 & 0xFFFFu) | look(tb, T_SIGN8 - T0, (sg << 2) & 0x3FCu);
                    n[1] = look(tb, T_S2 - T0, i0 >> 16) | look(tb, T_SIGN8 - T0, (sg >> 6) & 0x3FCu);
                    n[2] = look(tb, T_S2 - T0, i1 & 0xFFFFu) | look(tb, T_SIGN8 - T0, (sg >> 14) & 0x3FCu);
                    n[3] = look(tb, T_S2 - T0, i1 >> 16) | look(tb, T_SIGN8 - T0, (sg >> 22) & 0x3FCu);
                } else {
                    if constexpr (M1) {
                        i0 |= ((r.e & 0x00FFu) * 0x00400400u) & 0x3C003C00u;
                        i1 |= ((r.e & 0xFF00u) * 0x00004004u) & 0x3C003C00u;
                    } else {
                        const uint32_t neg = (r.e >> 15) * 0x20002000u;
                        i0 |= (((r.e & 0x003Fu) * 0x00800400u) & 0x1C001C00u) | neg;
                        i1 |= (((r.e & 0x0FC0u) * 0x00020010u) & 0x1C001C00u) | neg;
                    }
                    n[0] = look(tb, T_ONE - T0, i0 & 0xFFFFu); n[1] = look(tb, T_ONE - T0, i0 >> 16);
                    n[2] = look(tb, T_ONE - T0, i1 & 0xFFFFu); n[3] = look(tb, T_ONE - T0, i1 >> 16);
                }
            }
            constexpr uint32_t A = ONE ? 0x110901F9u : 0x002B1908u, B = ONE ? 0x0F07FFF7u : 0x00D5E7F8u;  // 8 v - 7 | 8 v - 9 ; 8, 25, 43 | -8, -25, -43
            #pragma unroll
            for (int k = 0; k < 4; ++k) { w[2 * k] = __byte_perm(A, B, n[k]); w[2 * k + 1] = __byte_perm(A, B, n[k] >> 16); }
        }
        v.a = {w[0], w[1], w[2], w[3]};
        v.b = {w[4], w[5], w[6], w[7]};
    }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 32 + lane;
        v.d = x.d1(m, blk);
        v.a = x.q16(m, 32 * blk);
        v.b = x.q16(m, 32 * blk + 16);
    }
    static __device__ __forceinline__ void loadx(const Xs& x, int m, int c, int lane, Xv& v) {
        const int s = m * x.steps + c;
        v.d = (x.d + lane)[s * 32];
        v.a = (x.q + lane)[s * 64];
        v.b = (x.q + lane)[s * 64 + 32];
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        if constexpr (TWO) {
            acc = fmaf(dot16(d.a, v.a), d.s0 * v.d, acc);
            return fmaf(dot16(d.b, v.b), d.s1 * v.d, acc);
        } else {  // 32 products at once: 251,968 at most (IQ3_XXS)
            int i = __dp4a((int)d.a.x, v.a.x, DOT0);
            i = __dp4a((int)d.a.y, v.a.y, i);
            i = __dp4a((int)d.a.z, v.a.z, i);
            i = __dp4a((int)d.a.w, v.a.w, i);
            i = __dp4a((int)d.b.x, v.b.x, i);
            i = __dp4a((int)d.b.y, v.b.y, i);
            i = __dp4a((int)d.b.z, v.b.z, i);
            i = __dp4a((int)d.b.w, v.b.w, i);
            return fmaf(dot_f(i), d.s0 * v.d, acc);
        }
    }
};
template <class F> struct IsIq : std::false_type {};
template <int CODE> struct IsIq<IQX<CODE>> : std::true_type {};

// ------------------------------------------------------------------------------------------------ activations
struct XArgs {
    const void* x = nullptr;    // [M][K], BF16 or F32: read by k_quant, or by the block itself (OWN)
    int8_t* q = nullptr;        // rounded [M][K]
    float2* s = nullptr;        // their (d, d * sum q) [M][K / 32]
    int K = 0;
    int f32 = 0, act = 0;       // act: relu(cs * tanh(x / cs))^2 first
    float cs = 0;
};

// The same formula as act_relu2 of ncx_kernels.cu
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}

// 128 values held by one warp -> int8 + (d, d * sum q)
__device__ __forceinline__ void quant128(const XArgs& a, size_t i0, int lane, uint32_t& qw, float2& ds) {
    float v[4];
    if (a.f32) {
        const float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(a.x) + i0 + lane * 4);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
        const uint2 b = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(a.x) + i0 + lane * 4);
        v[0] = __uint_as_float(b.x << 16);
        v[1] = __uint_as_float(b.x & 0xFFFF0000u);
        v[2] = __uint_as_float(b.y << 16);
        v[3] = __uint_as_float(b.y & 0xFFFF0000u);
    }
    if (a.act) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = act_relu2(v[i], a.cs);
    }
    iq_quant32_warp(v, lane, qw, ds);
}

__global__ void __launch_bounds__(256) k_quant(const XArgs a, int M) {
    ncpdl::trigger();
    ncpdl::wait();
    const int lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= M * (a.K >> 7)) return;
    uint32_t qw;
    float2 ds;
    quant128(a, (size_t)i * 128, lane, qw, ds);
    reinterpret_cast<uint32_t*>(a.q)[(size_t)i * 32 + lane] = qw;
    if ((lane & 7) == 0) a.s[(size_t)i * 4 + (lane >> 3)] = ds;
}

// ------------------------------------------------------------------------------------------------ products
enum : int { Y_BF16 = 0, Y_F32 = 1, Y_RESIDUAL = 2 };
struct YArgs {
    void* y = nullptr;                      // [M][ld] BF16 or F32; Y_RESIDUAL: the wide streams [M][3][ld]
    int ld = 0, kind = Y_BF16;
    const float *wp = nullptr, *rp = nullptr;
    const __nv_bfloat16* extra = nullptr;   // [M][ld]
};

// The sums over the warp of acc[0 .. NC-1], added as v += shuffle(v, 16), 8, 4, 2, 1 would (the same bits: an addition does not
// depend on the order of its two terms), several rows per shuffle: at each of the first levels half of the lanes keep one row
// and half another.  Lane l returns the sum of row l >> lane_shift<NC>().
template <int NC>
__device__ __forceinline__ constexpr int lane_shift() { return NC > 4 ? 2 : NC > 2 ? 3 : NC > 1 ? 4 : 5; }
template <int NC>
__device__ __forceinline__ float warp_sums(const float (&acc)[NC], int lane) {
    constexpr int NP = 32 >> lane_shift<NC>();
    float v[NP];
    #pragma unroll
    for (int m = 0; m < NP; ++m) v[m] = m < NC ? acc[m < NC ? m : 0] : 0.0f;
    int o = 16;
    #pragma unroll
    for (int n = NP / 2; n > 0; n >>= 1, o >>= 1) {
        const bool up = (lane & o) != 0;
        #pragma unroll
        for (int m = 0; m < n; ++m) {
            const float keep = up ? v[m + n] : v[m], send = up ? v[m] : v[m + n];
            v[m] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    #pragma unroll
    for (int k = 32 / NP / 2; k > 0; k >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], k);
    return v[0];
}

// Row n of the matrix, all rows of the pass at once: v is the return of warp_sums
template <int NC>
__device__ __forceinline__ void put(const YArgs& y, int n, float v, int lane) {
    constexpr int S = lane_shift<NC>();
    const int m = lane >> S, i = lane & ((1 << S) - 1);
    if (m >= NC) return;
    if (y.kind == Y_RESIDUAL) {  // the arithmetic of k_wide_write_v4 (nc_kernels.cu) with prebaked factors, a lane per stream
        if (i > 2) return;
        float u = __bfloat162float(__float2bfloat16_rn(v));
        if (y.extra) u += __bfloat162float(y.extra[(size_t)m * y.ld + n]);
        float* s = static_cast<float*>(y.y) + ((size_t)m * 3 + i) * y.ld + n;
        *s = fmaf(*s, y.rp[i], y.wp[i] * u);
    } else if (i == 0) {
        if (y.kind == Y_F32) static_cast<float*>(y.y)[(size_t)m * y.ld + n] = v;
        else static_cast<__nv_bfloat16*>(y.y)[(size_t)m * y.ld + n] = __float2bfloat16_rn(v);
    }
}

// The rows of one block: L groups of W * R rows, a warp takes R rows of each group (N is a multiple of R).  NC: rows of
// activations.  U: steps of weights held in registers.  With several rows of activations their loads cost more than the weights:
// R rows of the matrix share them.  OWN: the block rounds the activations in its own shared memory (s_dyn), once, while its first
// weights arrive; otherwise there is nothing else to do and they are decoded before the PDL wait.
template <class F, int NC, int R, int W, int U, bool OWN>
__device__ __forceinline__ void block_rows(const XArgs& a, const YArgs& y, const uint8_t* raw, int N, int L, int blk, uint4* s_dyn) {
    const int lane = threadIdx.x & 31, K = a.K;
    const int nst = (K + F::CH - 1) / F::CH;
    const size_t rb = F::row_bytes(K);
    const int end = min(N, (blk + 1) * L * W * R);
    int row = (blk * L * W + (threadIdx.x >> 5)) * R;
    const uint8_t* rowp = raw + (size_t)row * rb;
    typename F::Raw rw[U][R];
    typename F::Dec dec[U][R];
    auto request = [&](const uint8_t* p, int c0) {
        #pragma unroll
        for (int u = 0; u < U; ++u)
            if (c0 + u < nst && F::on(c0 + u, lane, K)) {
                #pragma unroll
                for (int r = 0; r < R; ++r) F::load(p + (size_t)r * rb, K, c0 + u, lane, rw[u][r]);
            }
    };
    auto decode = [&](int c0) {
        #pragma unroll
        for (int u = 0; u < U; ++u)
            if (c0 + u < nst && F::on(c0 + u, lane, K)) {
                #pragma unroll
                for (int r = 0; r < R; ++r) F::decode(rw[u][r], lane, dec[u][r]);
            }
    };
    if (row < end) {
        request(rowp, 0);
        if constexpr (!OWN) decode(0);
    }
    ncpdl::wait();  // the activations come from an earlier kernel, the weights do not

    Xi xi;
    xi.K = K;
    if constexpr (OWN) {
        int8_t* sq = reinterpret_cast<int8_t*>(s_dyn);
        float2* ss = reinterpret_cast<float2*>(sq + NC * K);
        const int n = NC * (K >> 7);
        #pragma unroll 1
        for (int i = threadIdx.x >> 5; i < n; i += W) {
            uint32_t qw;
            float2 ds;
            quant128(a, (size_t)i * 128, lane, qw, ds);
            reinterpret_cast<uint32_t*>(sq)[i * 32 + lane] = qw;
            if ((lane & 7) == 0) ss[i * 4 + (lane >> 3)] = ds;
        }
        __syncthreads();
        xi.q = sq;
        xi.s = ss;
        if (row < end) decode(0);
    } else {
        xi.q = a.q;
        xi.s = a.s;
    }

    #pragma unroll 1
    while (row < end) {
        float acc[R][NC];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int m = 0; m < NC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int c0 = 0;;) {
            #pragma unroll
            for (int u = 0; u < U; ++u)
                if (c0 + u < nst && F::on(c0 + u, lane, K)) {
                    #pragma unroll
                    for (int m = 0; m < NC; ++m) {
                        typename F::Xv v;
                        F::loadx(xi, m, c0 + u, lane, v);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] = F::dot(dec[u][r], v, acc[r][m]);
                    }
                }
            c0 += U;
            if (c0 >= nst) break;
            request(rowp, c0);
            decode(c0);
        }
        const int done = row;
        row += W * R;
        rowp += (size_t)(W * R) * rb;
        if (row < end) request(rowp, 0);
        #pragma unroll
        for (int r = 0; r < R; ++r) put<NC>(y, done + r, warp_sums<NC>(acc[r], lane), lane);
        if (row < end) decode(0);
    }
}

template <class F, int NC, int R, int W, int U, bool OWN>
__global__ void __launch_bounds__(W * 32) k_lin(const XArgs a, const uint8_t* raw, int N, int L, const YArgs y) {
    ncpdl::trigger();
    extern __shared__ uint4 s_dyn[];
    block_rows<F, NC, R, W, U, OWN>(a, y, raw, N, L, blockIdx.x, s_dyn);
}

// ---- the rows a warp takes, R at a time
struct Spot { const uint8_t* p; int n, i; };  // where their weights are, the first row, the matrix
// row, row + step ... of one matrix
struct OneMat {
    const uint8_t* raw;
    int row, step, end;
    const YArgs& y;
    __device__ __forceinline__ int lane() const { return threadIdx.x & 31; }
    __device__ __forceinline__ bool first(Spot& s, size_t rb) const { s = {raw + (size_t)row * rb, row, 0}; return row < end; }
    __device__ __forceinline__ bool next(Spot& s, size_t rb) const { s.n += step; s.p += (size_t)step * rb; return s.n < end; }
    __device__ __forceinline__ const YArgs& out(const Spot&) const { return y; }
};
// Several matrices, the same activations
struct Part {
    const uint8_t* raw;
    __nv_bfloat16* y;       // [M][ld]
    int ld, N, layout, end; // end: the first block after this matrix (k_many)
    int shift, whole, rest; // k_mixed: the first SM to get rows of this matrix, the chunks each SM gets, how many SMs get one more
};
struct Parts { Part p[MANY_MAX]; int n, L, words, tab[7]; };  // k_mixed: where the table of each format is in shared memory, their words
// The rows of all the matrices of one layout: chunks of C groups of R rows go to each SM in turn, whose warps take the groups one by one as they are free
template <int R, int C>
struct SameLayout {
    const Parts& g;
    int layout, sm, sms;
    int* taken;  // in shared memory: groups given out so far
    // Read again for each format: what depends on it is then computed by the format that uses it, not ahead for all of them (they would fill the registers)
    __device__ __forceinline__ int lane() const {
        int l;
        asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
        return l & 31;
    }
    __device__ __forceinline__ bool next(Spot& s, size_t rb) const {
        bool past = true;
        #pragma unroll 1
        while (past) {
            past = false;
            int j = 0;
            if ((threadIdx.x & 31) == 0) j = atomicAdd(taken, 1);
            j = __shfl_sync(0xffffffffu, j, 0);
            #pragma unroll 1
            for (int i = 0; i < g.n; ++i) {
                const Part& p = g.p[i];
                if (p.layout != layout) continue;
                int b = sm - p.shift;
                if (b < 0) b += sms;
                const int mine = (p.whole + (b < p.rest)) * C;
                if (j < mine) {
                    s.i = i;
                    s.n = ((j / C * sms + b) * C + j % C) * R;
                    s.p = p.raw + (size_t)s.n * rb;
                    if (s.n < p.N) return true;
                    past = true;  // the last chunk of a matrix may be larger than what is left of it: the next group
                    break;
                }
                j -= mine;
            }
        }
        return false;
    }
    __device__ __forceinline__ bool first(Spot& s, size_t rb) const { return next(s, rb); }
    __device__ __forceinline__ YArgs out(const Spot& s) const {
        YArgs y;
        y.y = g.p[s.i].y;
        y.ld = g.p[s.i].ld;
        return y;
    }
};

// ---- the same product with P steps of R rows always on their way: a step is asked for again, P steps further or in the next rows, as soon as it is decoded.
// NC: rows of activations at most, M of them.  KC: K when it is known at compile time (its offsets go into the instructions), else 0.  ready(): called once
// the first weights are asked for, returns when the activations and the table tb of the format are there
template <class F, int KC, int NC, int R, int P, class Walk, class X, class Ready>
__device__ __forceinline__ void block_ring(const Walk& walk, const X& x, int K, int M, const uint32_t* tb, Ready&& ready) {
    constexpr bool IQ = IsIq<F>::value, WHOLE = KC && KC % (F::CH * P) == 0;
    [[maybe_unused]] constexpr bool SAME_SKEW = KC && KC % 512 == 0;
    if (KC) K = KC;
    const int lane = walk.lane();
    const int nst = (K + F::CH * P - 1) / (F::CH * P) * P;
    const size_t rb = F::row_bytes(K);
    typename F::Raw rw[P][R];
    uint32_t sk[R], nk[R];
    auto skews = [&](const uint8_t* p, uint32_t (&k)[R]) {
        if constexpr (IQ) {
            #pragma unroll
            for (int r = 0; r < R; ++r) k[r] = SAME_SKEW && r ? k[0] : F::skew(p + (size_t)r * rb, lane);
        }
    };
    auto request = [&](const uint8_t* p, const uint32_t (&k)[R], int c0, int u) {
        if (!WHOLE && !F::on(c0 + u, lane, K)) return;
        if constexpr (IQ) {
            const uint8_t* q = p + (size_t)c0 * F::STEP;
            if constexpr (SAME_SKEW) {
                const typename F::At a = F::at(q, lane, k[0]);
                #pragma unroll
                for (int r = 0; r < R; ++r) F::load(a, (size_t)r * rb + (size_t)u * F::STEP, rw[u][r]);
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) F::load(F::at(q + (size_t)r * rb, lane, k[r]), (size_t)u * F::STEP, rw[u][r]);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < R; ++r) F::load(p + (size_t)r * rb, K, c0 + u, lane, rw[u][r]);
        }
    };
    Spot at;
    bool some = walk.first(at, rb);
    skews(at.p, sk);
    if (some) {
        #pragma unroll
        for (int u = 0; u < P; ++u) request(at.p, sk, 0, u);
    }
    ready();
    #pragma unroll 1
    while (some) {
        float acc[R][NC];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int m = 0; m < NC; ++m) acc[r][m] = 0.0f;
        Spot then = at;
        const bool more = walk.next(then, rb);
        skews(then.p, nk);
        #pragma unroll 1
        for (int c0 = 0; c0 < nst; c0 += P) {
            const bool last = c0 + P >= nst;
            #pragma unroll
            for (int u = 0; u < P; ++u) {
                const bool on = WHOLE || F::on(c0 + u, lane, K);
                typename F::Dec dec[R];
                if (on) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if constexpr (IQ) F::decode(rw[u][r], lane, sk[r], tb, dec[r]);
                        else F::decode(rw[u][r], lane, dec[r]);
                    }
                }
                if (!last) request(at.p, sk, c0 + P, u);
                else if (more) request(then.p, nk, 0, u);
                if (on) {
                    #pragma unroll
                    for (int m = 0; m < NC; ++m) {
                        if (NC > 2 && m > NC / 2 && m >= M) break;  // NC / 2 < M <= NC
                        typename F::Xv v;
                        F::loadx(x, m, c0 + u, lane, v);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] = F::dot(dec[r], v, acc[r][m]);
                    }
                }
            }
        }
        const YArgs& y = walk.out(at);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = warp_sums<NC>(acc[r], lane);
            if (NC <= 2 || (lane >> lane_shift<NC>()) < M) put<NC>(y, at.n + r, v, lane);
        }
        at = then;
        some = more;
        #pragma unroll
        for (int r = 0; r < R; ++r) sk[r] = nk[r];
    }
}

// The rounded activations of a pass in the shared memory of the block, laid out as Xs: copied when there are some (a.q), else made here
__device__ __forceinline__ void fill_xs(const XArgs& a, int M, uint32_t* q, float* d) {
    const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, st = (a.K + 1023) >> 10;
    if (a.q) {
        const int e = a.K >> 4;
        #pragma unroll 1
        for (int i = tid; i < M * e; i += nt) {
            const int m = i / e, j = i - m * e;
            reinterpret_cast<uint4*>(q)[(m * st + (j >> 6)) * 64 + (j & 1) * 32 + ((j >> 1) & 31)] = reinterpret_cast<const uint4*>(a.q)[i];
        }
        #pragma unroll 1
        for (int i = tid; i < M * (e >> 1); i += nt) {
            const int m = i / (e >> 1);
            d[m * st * 32 + (i - m * (e >> 1))] = a.s[i].x;
        }
    } else {
        const int e = a.K >> 7;
        #pragma unroll 1
        for (int i = tid >> 5; i < M * e; i += nt >> 5) {
            const int m = i / e, g = (i - m * e) * 4 + (lane >> 3), w = lane & 7;
            uint32_t qw;
            float2 ds;
            quant128(a, (size_t)i * 128, lane, qw, ds);
            q[(m * st + (g >> 5)) * 256 + (w >> 2) * 128 + (g & 31) * 4 + (w & 3)] = qw;
            if (w == 0) d[m * st * 32 + g] = ds.x;
        }
    }
}

// Plain BF16: the weights as they are and the activations not rounded.  A step is 256 weights, the lane owns 8 of them
__device__ __forceinline__ uint4 ldw16_a2(const uint8_t* p) {  // any even address
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0) return ldw16(p);
    return make_uint4(ldw4_a2(p), ldw4_a2(p + 4), ldw4_a2(p + 8), ldw4_a2(p + 12));
}
__device__ __forceinline__ void load_x8(const XArgs& a, size_t i, float (&v)[8]) {
    if (a.f32) {
        const float4 *f = reinterpret_cast<const float4*>(static_cast<const float*>(a.x) + i), f0 = f[0], f1 = f[1];
        v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
        v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
    } else {
        const uint4 b = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(a.x) + i);
        const uint32_t w[4] = {b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) { v[2 * k] = __uint_as_float(w[k] << 16); v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u); }
    }
    if (a.act) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = act_relu2(v[k], a.cs);
    }
}
template <int NC, int P, class Walk, class Ready>
__device__ __forceinline__ void block_bf16(const Walk& walk, const XArgs& a, int M, Ready&& ready) {
    constexpr int CH = 256;
    const int lane = walk.lane(), K = a.K;
    const int nst = (K + CH * P - 1) / (CH * P) * P;
    const size_t rb = (size_t)K * 2;
    uint4 rw[P];
    Spot at;
    bool some = walk.first(at, rb);
    if (some) {
        #pragma unroll
        for (int u = 0; u < P; ++u)
            if (u * CH < K) rw[u] = ldw16_a2(at.p + u * 512 + lane * 16);
    }
    ready();
    #pragma unroll 1
    while (some) {
        float acc[NC];
        #pragma unroll
        for (int m = 0; m < NC; ++m) acc[m] = 0.0f;
        Spot then = at;
        const bool more = walk.next(then, rb);
        #pragma unroll 1
        for (int c0 = 0; c0 < nst; c0 += P) {
            const bool last = c0 + P >= nst, go = !last || more;
            const uint8_t* np = last ? then.p : at.p;
            const int n0 = last ? 0 : c0 + P;
            #pragma unroll
            for (int u = 0; u < P; ++u) {
                const int c = c0 + u;
                const uint32_t b[4] = {rw[u].x, rw[u].y, rw[u].z, rw[u].w};
                float w[8];
                #pragma unroll
                for (int k = 0; k < 4; ++k) { w[2 * k] = __uint_as_float(b[k] << 16); w[2 * k + 1] = __uint_as_float(b[k] & 0xFFFF0000u); }
                if (go && (n0 + u) * CH < K) rw[u] = ldw16_a2(np + (n0 + u) * 512 + lane * 16);
                if (c * CH < K) {
                    #pragma unroll
                    for (int m = 0; m < NC; ++m) {
                        if (NC > 1 && m >= M) break;
                        float x[8];
                        load_x8(a, (size_t)m * K + c * CH + lane * 8, x);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) acc[m] = fmaf(w[k], x[k], acc[m]);
                    }
                }
            }
        }
        const YArgs& y = walk.out(at);
        const float v = warp_sums<NC>(acc, lane);
        if (NC == 1 || (lane >> lane_shift<NC>()) < M) put<NC>(y, at.n, v, lane);
        at = then;
        some = more;
    }
}

// One product, a fixed grid: PER blocks per SM, which take groups of W * R rows in turn.  Each one rounds the activations for itself while its first
// weights arrive: one launch
template <class F, int KC, int NC, int R, int W, int P, int PER>
__global__ void __launch_bounds__(W * 32, PER) k_fixed(const XArgs a, const uint8_t* raw, int N, int M, const YArgs y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    constexpr int STEPS = P == 4 ? 2 : P;  // the compiler needs more registers for these cards: four steps would not fit
#else
    constexpr int STEPS = P;
#endif
    ncpdl::trigger();
    extern __shared__ uint4 s_all[];
    const int warp = threadIdx.x >> 5, b = blockIdx.x, st = ((KC ? KC : a.K) + 1023) >> 10;
    uint32_t *tb = reinterpret_cast<uint32_t*>(s_all), *q = tb + F::TAB;
    float* d = reinterpret_cast<float*>(q + M * st * 256);
    const Xs x{reinterpret_cast<const int4*>(q), d, st};
    block_ring<F, KC, NC, R, STEPS>(OneMat{raw, (b * W + warp) * R, (int)gridDim.x * W * R, N, y}, x, a.K, M, tb, [&] {
        F::fill(tb);
        ncpdl::wait();  // the activations come from an earlier kernel, the weights do not
        fill_xs(a, M, q, d);
        __syncthreads();
    });
}
// One product with a K beyond OWN_K: L groups of W * R rows per block, activations rounded before, in global memory
template <class F, int NC, int R, int W, int P, int PER>
__global__ void __launch_bounds__(W * 32, PER) k_ring(const XArgs a, const uint8_t* raw, int N, int M, int L, const YArgs y) {
    ncpdl::trigger();
    extern __shared__ uint4 s_all[];
    const int warp = threadIdx.x >> 5, b = blockIdx.x;
    uint32_t* tb = reinterpret_cast<uint32_t*>(s_all);
    block_ring<F, 0, NC, R, P>(OneMat{raw, (b * L * W + warp) * R, W * R, min(N, (b + 1) * L * W * R), y}, Xi{a.q, a.s, a.K}, a.K, M, tb, [&] {
        F::fill(tb);
        ncpdl::wait();
        __syncthreads();
    });
}
template <int NC, int W, int P, int PER>
__global__ void __launch_bounds__(W * 32, PER) k_bf16(const XArgs a, const uint8_t* raw, int N, int M, int L, const YArgs y) {
    ncpdl::trigger();
    const int warp = threadIdx.x >> 5, b = blockIdx.x;
    block_bf16<NC, P>(OneMat{raw, b * L * W + warp, W, min(N, (b + 1) * L * W), y}, a, M, [] { ncpdl::wait(); });
}

// Several matrices, the same activations: a block takes rows of one matrix
template <int NC, int R, int W, int UK, bool OWN>
__global__ void __launch_bounds__(W * 32) k_many(const XArgs a, const __grid_constant__ Parts g) {
    ncpdl::trigger();
    extern __shared__ uint4 s_dyn[];
    int i = 0, first = 0;
    while (i < g.n - 1 && (int)blockIdx.x >= g.p[i].end) first = g.p[i++].end;
    const uint8_t* raw = g.p[i].raw;
    YArgs y;
    y.y = g.p[i].y;
    y.ld = g.p[i].ld;
    const int N = g.p[i].N, L = g.L, code = g.p[i].layout, blk = (int)blockIdx.x - first;
    constexpr int KW = UK * 1024;
    if (code == DC_Q5_K) block_rows<Q45K<DC_Q5_K>, NC, R, W, UK, OWN>(a, y, raw, N, L, blk, s_dyn);
    else if (code == DC_Q4_K) block_rows<Q45K<DC_Q4_K>, NC, R, W, UK, OWN>(a, y, raw, N, L, blk, s_dyn);
    else if (code == L_Q6_K) block_rows<Q6KL, NC, R, W, (KW + Q6KL::CH - 1) / Q6KL::CH, OWN>(a, y, raw, N, L, blk, s_dyn);
    else if (code == DC_Q6_K) block_rows<Q6KG, NC, R, W, KW / Q6KG::CH, OWN>(a, y, raw, N, L, blk, s_dyn);
    else block_rows<Q80G, NC, R, W, KW / Q80G::CH, OWN>(a, y, raw, N, L, blk, s_dyn);
}

// The same for matrices of any formats, IQ1_S to IQ4_XS and BF16 included, when K is MIX_K (all the batches of the model).  A fixed grid of one block per
// SM: it holds the tables of all the formats of the batch and its warps take groups of rows in turn, through all the matrices
struct Turn { int R, P; };  // rows decoded together, steps on their way
constexpr int MIX_K = 3072, MIX_W = 16, MIX_C = 8;  // warps of a block, groups of rows per chunk
template <class F> __host__ __device__ constexpr Turn mixed_turn(int NC) {
    if (IsIq<F>::value) return NC == 1 ? Turn{1, 3} : NC <= 4 ? Turn{2, 3} : Turn{2, 1};
    if (std::is_same_v<F, IQ4X>) return NC == 1 ? Turn{1, 6} : NC == 2 ? Turn{2, 3} : NC <= 4 ? Turn{4, 2} : Turn{4, 1};
    if (std::is_same_v<F, Q80G>) return NC == 1 ? Turn{1, 6} : NC == 2 ? Turn{2, 2} : Turn{4, 1};
    if (std::is_same_v<F, Q6KL>) return NC == 1 ? Turn{1, 2} : NC <= 4 ? Turn{2, 1} : Turn{1, 1};
    return NC == 1 ? Turn{1, 3} : Turn{2, 1};
}
// f((F*)nullptr, its layout, the place of its table in Parts::tab or -1) for each format in turn
template <class Fn>
__host__ __device__ __forceinline__ void each_format(Fn&& f) {
    f((IQX<DC_IQ3_S>*)nullptr, DC_IQ3_S, 0);
    f((IQX<DC_IQ3_XXS>*)nullptr, DC_IQ3_XXS, 1);
    f((IQX<DC_IQ2_S>*)nullptr, DC_IQ2_S, 2);
    f((IQX<DC_IQ2_XS>*)nullptr, DC_IQ2_XS, 3);
    f((IQX<DC_IQ2_XXS>*)nullptr, DC_IQ2_XXS, 4);
    f((IQX<DC_IQ1_M>*)nullptr, DC_IQ1_M, 5);
    f((IQX<DC_IQ1_S>*)nullptr, DC_IQ1_S, 6);
    f((IQ4X*)nullptr, DC_IQ4_XS, -1);
    f((Q45K<DC_Q4_K>*)nullptr, DC_Q4_K, -1);
    f((Q45K<DC_Q5_K>*)nullptr, DC_Q5_K, -1);
    f((Q6KL*)nullptr, L_Q6_K, -1);
    f((Q80G*)nullptr, DC_Q8_0, -1);
}
__device__ __forceinline__ bool has(const Parts& g, int layout) {
    bool h = false;
    #pragma unroll 1
    for (int i = 0; i < g.n; ++i) h = h || g.p[i].layout == layout;
    return h;
}
template <int NC>
__global__ void __launch_bounds__(MIX_W * 32, 1) k_mixed(const XArgs a, int M, const __grid_constant__ Parts g) {
    ncpdl::trigger();
    extern __shared__ uint4 s_all[];
    constexpr int st = MIX_K / 1024;
    int* taken = reinterpret_cast<int*>(s_all);
    if (threadIdx.x < 16) taken[threadIdx.x] = 0;
    uint32_t *tb = reinterpret_cast<uint32_t*>(s_all + 4), *q = tb + g.words;
    float* d = reinterpret_cast<float*>(q + M * st * 256);
    each_format([&](auto* f, int layout, int k) {
        using F = std::remove_pointer_t<decltype(f)>;
        if constexpr (IsIq<F>::value)
            if (g.tab[k] >= 0) F::fill(tb + g.tab[k]);
    });
    ncpdl::wait();
    if (g.words) fill_xs(a, M, q, d);
    __syncthreads();
    if (has(g, L_BF16)) block_bf16<NC, NC == 1 ? 6 : 2>(SameLayout<1, 1>{g, L_BF16, (int)blockIdx.x, (int)gridDim.x, taken++}, a, M, [] {});
    each_format([&](auto* f, int layout, int k) {
        using F = std::remove_pointer_t<decltype(f)>;
        constexpr Turn t = mixed_turn<F>(NC);
        const SameLayout<t.R, MIX_C> walk{g, layout, (int)blockIdx.x, (int)gridDim.x, taken++};
        if constexpr (IsIq<F>::value) {
            if (g.tab[k] >= 0) block_ring<F, MIX_K, NC, t.R, t.P>(walk, Xs{reinterpret_cast<const int4*>(q), d, st}, MIX_K, M, tb + g.tab[k], [] {});
        } else if (has(g, layout)) block_ring<F, MIX_K, NC, t.R, t.P>(walk, Xi{a.q, a.s, MIX_K}, MIX_K, M, nullptr, [] {});
    });
}

// ------------------------------------------------------------------------------------------------ the layout of Q6_K
__global__ void k_layout(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int nsb) {
    const int row = blockIdx.x, rb = (int)Q6KL::row_bytes(nsb * 256);
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src + (size_t)row * nsb * 210);
    uint8_t* d = dst + (size_t)row * rb;
    for (int i = threadIdx.x; i < nsb * 105; i += blockDim.x) {
        const int sb = i / 105, h = i - sb * 105;
        const int o = h < 96 ? sb * 192 + h * 2 : h < 104 ? nsb * 192 + sb * 16 + (h - 96) * 2 : nsb * 208 + sb * 2;
        *reinterpret_cast<uint16_t*>(d + o) = s[i];
    }
    for (int i = nsb * 210 + threadIdx.x; i < rb; i += blockDim.x) d[i] = 0;
}

// One warp per block of 256 weights, 8 values per lane; the products are those of iq_sb_dec_dev
__global__ void k_layout_decode(const uint8_t* __restrict__ src, int64_t n, int K, __nv_bfloat16* __restrict__ out) {
    ncpdl::trigger();
    ncpdl::wait();
    const int nsb = K >> 8, lane = threadIdx.x & 31;
    const int64_t i = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= n) return;
    const int sb = (int)(i % nsb), ib = lane >> 2, t0 = (lane & 3) * 8;
    __nv_bfloat16* dst = out + (size_t)i * 256 + lane * 8;
    const uint8_t* p = src + (size_t)(i / nsb) * Q6KL::row_bytes(K);
    const uint8_t* q = p + sb * 192;
    const float d = half_lo(ldw2(p + nsb * 208 + sb * 2));
    const uint2 b = ldw8(q + ((ib >> 2) << 6) + ((ib & 1) << 5) + t0), h = ldw8(q + 128 + ((ib >> 2) << 5) + t0);
    const float sc = (float)(int)__ldg(reinterpret_cast<const int8_t*>(p + nsb * 192 + sb * 16 + 2 * ib + (t0 >> 4)));
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t bk = (k < 4 ? b.x : b.y) >> (8 * (k & 3)), hk = (k < 4 ? h.x : h.y) >> (8 * (k & 3));
        const uint32_t v = ((ib & 2) ? (bk >> 4) & 15u : bk & 15u) | (((hk >> (2 * (ib & 3))) & 3u) << 4);
        dst[k] = __float2bfloat16_rn(d * sc * (float)((int)v - 32));
    }
}

// ------------------------------------------------------------------------------------------------ launches
size_t own_bytes(int M, int K) { return (size_t)M * K * 5 / 4; }

template <class F, int R, int W, int U, bool OWN, int NC>
void go_nc(const XArgs& a, const uint8_t* raw, int N, int L, const YArgs& y, cudaStream_t st) {
    ncpdl::launch(k_lin<F, NC, R, W, U, OWN>, dim3((N + W * R * L - 1) / (W * R * L)), dim3(W * 32), OWN ? own_bytes(NC, a.K) : 0, st, a, raw, N, L, y);
}
template <int R, int W, int UK, bool OWN, int NC>
void go_many_nc(const XArgs& a, Parts& g, int L, cudaStream_t st) {
    int end = 0;
    for (int i = 0; i < g.n; ++i) end = g.p[i].end = end + (g.p[i].N + W * R * L - 1) / (W * R * L);
    g.L = L;
    ncpdl::launch(k_many<NC, R, W, UK, OWN>, dim3(end), dim3(W * 32), OWN ? own_bytes(NC, a.K) : 0, st, a, g);
}

size_t xs_bytes(int M, int K) { return (size_t)M * ((K + 1023) >> 10) * (1024 + 128); }
constexpr int SHARED_MAX = 99 * 1024;  // of one block, on every card since compute capability 8.6
// Without this a launch gets 48 KB at most.  What the kernel declares itself comes off
template <class K>
bool allow_shared(K* kernel) {
    cudaFuncAttributes at{};
    if (cudaFuncGetAttributes(&at, kernel) == cudaSuccess && cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_MAX - (int)at.sharedSizeBytes) == cudaSuccess) return true;
    std::fprintf(stderr, "[c2] a trunk kernel cannot have the shared memory it needs: %s\n", cudaGetErrorString(cudaGetLastError()));
    std::abort();
}
int sm_count() {
    static const int n = [] { int d = 0, v = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d); return v > 0 ? v : 1; }();
    return n;
}
// The tables of IQX: made once per device, whatever the streams are doing (a capture included: this launch goes to a stream of its own)
void need_tables() {
    static bool made[64] = {};
    int d = 0;
    cudaGetDevice(&d);
    if (d < 0 || d >= 64 || made[d]) return;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaStream_t st = nullptr;
    bool ok = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess;
    if (ok) {
        k_tables<<<8, 256, 0, st>>>();
        ok = cudaStreamSynchronize(st) == cudaSuccess && cudaStreamDestroy(st) == cudaSuccess;
    }
    ok = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess && ok;
    if (!ok) { std::fprintf(stderr, "[c2] the tables of the trunk products could not be made\n"); std::abort(); }
    made[d] = true;
}
template <class F, int KC, int R, int W, int P, int PER, int NC>
void go_fixed(const XArgs& a, const uint8_t* raw, int N, int M, const YArgs& y, cudaStream_t st) {
    if (IsIq<F>::value) need_tables();
    static const bool room = allow_shared(k_fixed<F, KC, NC, R, W, P, PER>);
    (void)room;
    ncpdl::launch(k_fixed<F, KC, NC, R, W, P, PER>, dim3(std::min(PER * sm_count(), (N + W * R - 1) / (W * R))), dim3(W * 32), F::TAB * 4 + xs_bytes(M, a.K), st, a, raw, N, M, y);
}
template <class F, int R, int W, int P, int PER, int NC>
void go_ring(const XArgs& a, const uint8_t* raw, int N, int M, int L, const YArgs& y, cudaStream_t st) {
    need_tables();
    ncpdl::launch(k_ring<F, NC, R, W, P, PER>, dim3((N + W * R * L - 1) / (W * R * L)), dim3(W * 32), F::TAB * 4, st, a, raw, N, M, L, y);
}
// Where each format of the batch finds its table; IQ1_S and IQ1_M have the same one.  Returns the shared memory a block needs
size_t place_tables(Parts& g, int M, int K) {
    int one = -1;
    g.words = 0;
    for (int& t : g.tab) t = -1;
    each_format([&](auto* f, int layout, int k) {
        using F = std::remove_pointer_t<decltype(f)>;
        if constexpr (IsIq<F>::value) {
            bool here = false;
            for (int i = 0; i < g.n; ++i) here = here || g.p[i].layout == layout;
            if (!here) return;
            if (F::ONE && one >= 0) { g.tab[k] = one; return; }
            g.tab[k] = g.words;
            g.words += F::TAB;
            if (F::ONE) one = g.tab[k];
        }
    });
    return 64 + (g.words ? (size_t)g.words * 4 + xs_bytes(M, K) : 0);
}
template <int NC>
void go_mixed(const XArgs& a, Parts& g, int M, cudaStream_t st) {
    need_tables();
    static const bool room = allow_shared(k_mixed<NC>);
    (void)room;
    const int sms = sm_count();
    int chunks = 0;
    for (int i = 0; i < g.n; ++i) {
        Part& p = g.p[i];
        int rows = 1;  // of a chunk
        each_format([&](auto* f, int layout, int) { if (p.layout == layout) rows = mixed_turn<std::remove_pointer_t<decltype(f)>>(NC).R * MIX_C; });
        const int n = (p.N + rows - 1) / rows;
        p.shift = chunks % sms;
        p.whole = n / sms;
        p.rest = n % sms;
        chunks += n;
    }
    const size_t shared = place_tables(g, M, a.K);
    ncpdl::launch(k_mixed<NC>, dim3(sms), dim3(MIX_W * 32), shared, st, a, M, g);
}
template <int W, int P, int PER, int NC>
void go_bf16(const XArgs& a, const uint8_t* raw, int N, int M, int L, const YArgs& y, cudaStream_t st) {
    ncpdl::launch(k_bf16<NC, W, P, PER>, dim3((N + W * L - 1) / (W * L)), dim3(W * 32), 0, st, a, raw, N, M, L, y);
}

void go_quant(const XArgs& a, int M, cudaStream_t st) {
    ncpdl::launch(k_quant, dim3((M * (a.K >> 7) + 7) / 8), dim3(256), 0, st, a, M);
}

// Scratch of the products whose activations are rounded by k_quant, one per stream
struct Slot { cudaStream_t st = nullptr; int8_t* q = nullptr; float2* s = nullptr; };
constexpr int SLOT_K = 12288;
Slot g_slot[4];
int g_slots = 0;
Slot& slot_for(cudaStream_t st) {
    for (int i = 0; i < g_slots; ++i)
        if (g_slot[i].st == st) return g_slot[i];
    if (g_slots == 4) { std::fprintf(stderr, "[c2] more than 4 streams use the wide trunk products\n"); std::abort(); }
    Slot& s = g_slot[g_slots];
    s.st = st;
    if (cudaMalloc(&s.q, (size_t)8 * SLOT_K) != cudaSuccess || cudaMalloc(&s.s, (size_t)8 * (SLOT_K / 32) * sizeof(float2)) != cudaSuccess) {
        std::fprintf(stderr, "[c2] no memory for the trunk scratch\n");
        std::abort();
    }
    ++g_slots;
    return s;
}

// K up to OWN_K: a block can round the activations itself.  Beyond, it would spend more time on them than on its weights.
constexpr int OWN_K = 4096;

XArgs xargs(const Act& x, int K) {
    if ((reinterpret_cast<uintptr_t>(x.x) | reinterpret_cast<uintptr_t>(x.rounded.q) | reinterpret_cast<uintptr_t>(x.rounded.s)) & 15) {
        std::fprintf(stderr, "[c2] trunk product: activations must stand at a multiple of 16 bytes\n");
        std::abort();
    }
    XArgs a;
    a.x = x.x;
    a.q = x.rounded.q;
    a.s = x.rounded.s;
    a.K = K;
    a.f32 = x.f32;
    a.act = x.relu2;
    a.cs = x.clamp;
    return a;
}

#ifndef NCX_C2_SWEEP  // defined by a program that includes this file to time other shapes of blocks; never in the engine
// ---- the shape of the blocks: measured for 1, 2, 4 and 8 rows on an RTX 5060
// One row of activations: the weights are the work, two steps of them wait in registers.  Several rows: loading the activations
// is, and the rows of the matrix share them.  far: K above OWN_K, or the output matrix (N above TALL)
struct Shape { int R, W, U, L; };
constexpr int TALL = 65536;
template <class F>
constexpr Shape shape(int NC, bool OWN, bool far) {
    if constexpr (std::is_same_v<F, Q45K<DC_Q5_K>>) return NC == 1 ? Shape{1, 8, 2, 1} : NC > 4 && far ? Shape{4, 4, 1, 4} : Shape{2, 8, 1, 1};
    else if constexpr (std::is_same_v<F, Q45K<DC_Q4_K>>) return NC == 1 ? Shape{1, OWN ? 8 : 4, 2, 1} : NC > 4 && far ? Shape{2, 4, 2, 1} : Shape{4, 4, 1, 1};
    else if constexpr (std::is_same_v<F, IQ4X>) return NC == 1 ? Shape{1, 4, 3, 1} : NC <= 4 ? Shape{2, 4, 3, 1} : Shape{4, 4, far ? 2 : 1, 1};
    else if constexpr (std::is_same_v<F, Q6KL>) return NC == 1 ? Shape{1, 8, 1, 1} : NC > 4 && !OWN ? Shape{4, 4, 1, 1} : Shape{2, 8, 1, 1};
    else return Shape{NC == 1 ? 1 : 2, 8, 2, 1};
}

// Who rounds the activations: the blocks (one launch) or k_quant before them (two)?  In a captured graph a second kernel costs next to
// nothing and the products start on weights that are already there: k_quant (Q8_0 excepted, one row).  In a stream a launch costs 3
// to 8 us under Windows: the blocks, unless several rows make them repeat too much rounding for the size of the matrix.
bool capturing(cudaStream_t st) {
    cudaStreamCaptureStatus s = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(st, &s) == cudaSuccess && s == cudaStreamCaptureStatusActive;
}
template <class F> constexpr bool HAS_OWN = !std::is_same_v<F, IQ4X>;
template <class F> constexpr bool HAS_OWN_MANY = std::is_same_v<F, Q6KL> || std::is_same_v<F, Q6KG> || std::is_same_v<F, Q80G>;
template <class F>
bool own_rounding(const Mat& w, int M, cudaStream_t st) {
    if (!HAS_OWN<F> || w.K > OWN_K || (M > 1 && !HAS_OWN_MANY<F>)) return false;
    if (capturing(st)) return M == 1 && std::is_same_v<F, Q80G>;
    return M == 1 || (int64_t)w.N * w.K <= 3072 * 2048;
}

template <class F, int NC>
void lin_nc(const Mat& w, XArgs& a, bool rounded, const YArgs& y, cudaStream_t st) {
    if (!rounded && own_rounding<F>(w, NC, st)) {
        if constexpr (HAS_OWN<F> && (NC == 1 || HAS_OWN_MANY<F>)) {
            constexpr Shape s = shape<F>(NC, true, false);
            go_nc<F, s.R, s.W, s.U, true, NC>(a, w.raw, w.N, NC > 1 && w.N >= 2048 ? 2 : s.L, y, st);
        }
        return;
    }
    if (!rounded) {
        const Slot& s = slot_for(st);
        a.q = s.q;
        a.s = s.s;
        go_quant(a, NC, st);
    }
    constexpr Shape s = shape<F>(NC, false, false), f = shape<F>(NC, false, true);
    if (w.K > OWN_K || w.N > TALL) go_nc<F, f.R, f.W, f.U, false, NC>(a, w.raw, w.N, f.L, y, st);
    else go_nc<F, s.R, s.W, s.U, false, NC>(a, w.raw, w.N, s.L, y, st);
}
template <class F>
void lin_rows(const Mat& w, XArgs& a, bool rounded, int M, const YArgs& y, cudaStream_t st) {
    switch (M) {
        case 1: lin_nc<F, 1>(w, a, rounded, y, st); break;
        case 2: lin_nc<F, 2>(w, a, rounded, y, st); break;
        case 3: lin_nc<F, 3>(w, a, rounded, y, st); break;
        case 4: lin_nc<F, 4>(w, a, rounded, y, st); break;
        case 5: lin_nc<F, 5>(w, a, rounded, y, st); break;
        case 6: lin_nc<F, 6>(w, a, rounded, y, st); break;
        case 7: lin_nc<F, 7>(w, a, rounded, y, st); break;
        default: lin_nc<F, 8>(w, a, rounded, y, st); break;
    }
}
// ---- IQ1_S to IQ3_S and BF16: kernels for 1, 2, up to 4 and up to 8 rows
template <class Fn>
void with_rows(int M, Fn&& f) {
    if (M == 1) f(std::integral_constant<int, 1>());
    else if (M == 2) f(std::integral_constant<int, 2>());
    else if (M <= 4) f(std::integral_constant<int, 4>());
    else f(std::integral_constant<int, 8>());
}
void round_first(XArgs& a, bool rounded, int M, cudaStream_t st) {
    if (rounded) return;
    const Slot& s = slot_for(st);
    a.q = s.q;
    a.s = s.s;
    go_quant(a, M, st);
}
template <int CODE, int KC, int NC>
void lin_iq_nc(const Mat& w, XArgs& a, bool rounded, int M, const YArgs& y, cudaStream_t st) {
    using F = IQX<CODE>;
    if constexpr (KC == 0)
        if (w.K > OWN_K) {
            round_first(a, rounded, M, st);
            go_ring<F, NC == 1 ? 1 : 2, 8, NC == 1 ? 3 : 1, NC == 1 ? 3 : 2, NC>(a, w.raw, w.N, M, 4, y, st);
            return;
        }
    // the blocks round the activations for themselves; from 3 rows on a kernel of its own is quicker in a captured graph, where it costs no launch
    if (NC > 2 && w.K > 1536 && !rounded && capturing(st)) round_first(a, rounded, M, st);
    // measured on an RTX 5060, among the shapes that keep everything in registers for compute capabilities 8.6, 8.9 and 12.0: a spill in the loop costs a third
    if constexpr (NC == 1) {
        if constexpr (KC == 1536) go_fixed<F, KC, 1, 16, 2, 2, NC>(a, w.raw, w.N, M, y, st);
        else if constexpr (KC == 3072) go_fixed<F, KC, 1, 32, 3, 1, NC>(a, w.raw, w.N, M, y, st);
        else if constexpr (KC == 4096) go_fixed<F, KC, 1, 28, 4, 1, NC>(a, w.raw, w.N, M, y, st);
        else go_fixed<F, KC, 1, 24, 3, 1, NC>(a, w.raw, w.N, M, y, st);
    } else if constexpr (NC == 8 || KC == 4096) go_fixed<F, KC, 2, 16, 1, 1, NC>(a, w.raw, w.N, M, y, st);
    else if (KC == 3072 && w.N > TALL) go_fixed<F, KC, 2, 16, 1, 1, NC>(a, w.raw, w.N, M, y, st);
    else go_fixed<F, KC, 2, 16, KC == 1536 ? 2 : 3, 1, NC>(a, w.raw, w.N, M, y, st);
}
template <int CODE, int KC>
void lin_iq_k(const Mat& w, XArgs& a, bool rounded, int M, const YArgs& y, cudaStream_t st) {
    with_rows(M, [&](auto nc) { lin_iq_nc<CODE, KC, decltype(nc)::value>(w, a, rounded, M, y, st); });
}
template <int CODE>
void lin_iq(const Mat& w, XArgs& a, bool rounded, int M, const YArgs& y, cudaStream_t st) {
    if (w.K == 3072) lin_iq_k<CODE, 3072>(w, a, rounded, M, y, st);
    else if (w.K == 1536) lin_iq_k<CODE, 1536>(w, a, rounded, M, y, st);
    else if (w.K == 4096) lin_iq_k<CODE, 4096>(w, a, rounded, M, y, st);
    else lin_iq_k<CODE, 0>(w, a, rounded, M, y, st);
}
void need_values(const XArgs& a) {
    if (a.x) return;
    std::fprintf(stderr, "[c2] a BF16 matrix needs the activations themselves, not only the rounded ones\n");
    std::abort();
}
void lin_bf16(const Mat& w, const XArgs& a, int M, const YArgs& y, cudaStream_t st) {
    need_values(a);
    with_rows(M, [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        go_bf16<8, NC == 1 ? 3 : 2, NC == 1 ? 4 : 3, NC>(a, w.raw, w.N, M, 1, y, st);
    });
}
// The kernels read the matrix 16, 8, 4 or 2 bytes at a time.  IQ1_M, IQ2_XXS and IQ3_XXS: at 2 bytes from a multiple of 4, the last read of the matrix would go 2 bytes past its end
void need_address(int layout, const uint8_t* raw) {
    const int a = layout == DC_Q4_K || layout == DC_Q5_K || layout == L_Q6_K ? 16 : layout == DC_IQ4_XS ? 8 : layout == DC_IQ1_M || layout == DC_IQ2_XXS || layout == DC_IQ3_XXS ? 4 : 2;
    if ((reinterpret_cast<uintptr_t>(raw) & (uintptr_t)(a - 1)) == 0) return;
    std::fprintf(stderr, "[c2] trunk product: a matrix of layout %d must stand at a multiple of %d bytes\n", layout, a);
    std::abort();
}
void lin(const Mat& w, const Act& x, int M, const YArgs& y, cudaStream_t st) {
    if (M < 1 || M > 8) { std::fprintf(stderr, "[c2] trunk product: %d rows\n", M); std::abort(); }
    need_address(w.layout, w.raw);
    XArgs a = xargs(x, w.K);
    const bool r = x.rounded.q != nullptr;
    switch (w.layout) {
        case DC_IQ1_S:   lin_iq<DC_IQ1_S>(w, a, r, M, y, st); break;
        case DC_IQ1_M:   lin_iq<DC_IQ1_M>(w, a, r, M, y, st); break;
        case DC_IQ2_XXS: lin_iq<DC_IQ2_XXS>(w, a, r, M, y, st); break;
        case DC_IQ2_XS:  lin_iq<DC_IQ2_XS>(w, a, r, M, y, st); break;
        case DC_IQ2_S:   lin_iq<DC_IQ2_S>(w, a, r, M, y, st); break;
        case DC_IQ3_XXS: lin_iq<DC_IQ3_XXS>(w, a, r, M, y, st); break;
        case DC_IQ3_S:   lin_iq<DC_IQ3_S>(w, a, r, M, y, st); break;
        case L_BF16:     lin_bf16(w, a, M, y, st); break;
        case DC_Q5_K:   lin_rows<Q45K<DC_Q5_K>>(w, a, r, M, y, st); break;
        case DC_Q4_K:   lin_rows<Q45K<DC_Q4_K>>(w, a, r, M, y, st); break;
        case DC_IQ4_XS: lin_rows<IQ4X>(w, a, r, M, y, st); break;
        case L_Q6_K:    lin_rows<Q6KL>(w, a, r, M, y, st); break;
        case DC_Q6_K:   lin_rows<Q6KG>(w, a, r, M, y, st); break;
        case DC_Q8_0:   lin_rows<Q80G>(w, a, r, M, y, st); break;
        default: std::fprintf(stderr, "[c2] trunk product: layout %d\n", w.layout); std::abort();
    }
}

template <int NC>
void many_nc(XArgs& a, Parts& g, bool rounded, cudaStream_t st) {
    if constexpr (NC == 1)
        if (!rounded && !capturing(st)) { go_many_nc<2, 8, 1, true, NC>(a, g, 1, st); return; }
    if (!rounded) {
        const Slot& s = slot_for(st);
        a.q = s.q;
        a.s = s.s;
        go_quant(a, NC, st);
    }
    if constexpr (NC <= 4) go_many_nc<2, 8, 1, false, NC>(a, g, 1, st);
    else go_many_nc<4, 4, 1, false, NC>(a, g, 1, st);
}
bool old_many(int l) { return l == DC_Q5_K || l == DC_Q4_K || l == L_Q6_K || l == DC_Q6_K || l == DC_Q8_0; }  // what k_many takes
// Any formats together: one launch, more when their tables and the activations do not fit in the shared memory of a block (only with five formats
// and more at once)
void mixed(XArgs& a, const Parts& g, bool rounded, int M, cudaStream_t st) {
    bool iq = false, global = false;  // global: formats that read the rounded activations in global memory
    for (int i = 0; i < g.n; ++i) {
        const int l = g.p[i].layout;
        if (l == L_BF16) need_values(a);
        else if (l == DC_IQ4_XS || old_many(l)) global = true;
        else iq = true;
    }
    if (global || (iq && M > 2 && capturing(st))) round_first(a, rounded, M, st);
    with_rows(M, [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        Parts part{};
        for (int i = 0; i < g.n; ++i) {
            part.p[part.n++] = g.p[i];
            if (place_tables(part, M, a.K) <= (size_t)SHARED_MAX) continue;
            --part.n;
            go_mixed<NC>(a, part, M, st);
            part.p[0] = g.p[i];
            part.n = 1;
        }
        go_mixed<NC>(a, part, M, st);
    });
}
#endif  // NCX_C2_SWEEP

}  // namespace

#ifndef NCX_C2_SWEEP
bool trunk_on() {
    static const bool on = !std::getenv("NCX_C2_TRUNK") || std::atoi(std::getenv("NCX_C2_TRUNK")) != 0;
    return on;
}
bool trunk_supported(int code, int64_t N, int64_t K) {
    switch (code) {
        case DC_IQ1_S: case DC_IQ1_M: case DC_IQ2_XXS: case DC_IQ2_XS: case DC_IQ2_S: case DC_IQ3_XXS: case DC_IQ3_S: case DC_IQ4_XS:
        case DC_Q4_K: case DC_Q5_K: case DC_Q6_K: case DC_Q8_0: case C_BF16: break;
        default: return false;
    }
    return N > 0 && (N & 7) == 0 && K >= 256 && K <= SLOT_K && (K & 255) == 0;
}
int layout_for(int code) { return code == DC_Q6_K ? (int)L_Q6_K : code == C_BF16 ? (int)L_BF16 : code; }
size_t layout_bytes(int layout, int64_t N, int64_t K) {
    if (layout == L_BF16 || layout == C_BF16) return (size_t)N * (size_t)K * 2;
    if (layout == L_Q6_K) return (size_t)N * Q6KL::row_bytes((int)K);
    return (size_t)N * (size_t)(K >> 8) * iq_sbb(layout);
}
void launch_relayout(int code, const uint8_t* src, uint8_t* dst, int64_t N, int64_t K, cudaStream_t st) {
    if (code == DC_Q6_K) k_layout<<<(unsigned)N, 256, 0, st>>>(src, dst, (int)(K >> 8));
    else cudaMemcpyAsync(dst, src, layout_bytes(code, N, K), cudaMemcpyDeviceToDevice, st);
}
void launch_layout_decode_bf16(const uint8_t* src, int64_t N, int64_t K, __nv_bfloat16* out, cudaStream_t st) {
    const int64_t n = N * (K >> 8);
    ncpdl::launch(k_layout_decode, dim3((unsigned)((n + 7) / 8)), dim3(256), 0, st, src, n, (int)K, out);
}

void launch_quant(const Act& x, int M, int K, const Quant& to, cudaStream_t st) {
    XArgs a = xargs(x, K);
    a.q = to.q;
    a.s = to.s;
    go_quant(a, M, st);
}
void launch_lin(const Mat& w, const Act& x, int M, __nv_bfloat16* y, cudaStream_t st) {
    YArgs o;
    o.y = y;
    o.ld = w.N;
    lin(w, x, M, o, st);
}
void launch_lin(const Mat& w, const Act& x, int M, float* y, cudaStream_t st) {
    YArgs o;
    o.y = y;
    o.ld = w.N;
    o.kind = Y_F32;
    lin(w, x, M, o, st);
}
void launch_lin_residual(const Mat& w, const Act& x, int M, const Residual& r, cudaStream_t st) {
    YArgs o;
    o.y = r.streams;
    o.ld = w.N;
    o.kind = Y_RESIDUAL;
    o.wp = r.wp;
    o.rp = r.rp;
    o.extra = r.extra;
    lin(w, x, M, o, st);
}
void launch_lin_many(const Mat* w, __nv_bfloat16* const* y, const int* ld, int n, const Act& x, int M, cudaStream_t st) {
    if (n < 1 || n > MANY_MAX || M < 1 || M > 8 || w[0].K > OWN_K) { std::fprintf(stderr, "[c2] trunk product of %d matrices, %d rows, K %d\n", n, M, w[0].K); std::abort(); }
    Parts g{};
    g.n = n;
    bool old = true, raw_q6 = false;  // raw_q6: Q6_K in its GGUF order
    for (int i = 0; i < n; ++i) {
        const int l = w[i].layout;
        if (w[i].K != w[0].K || !trunk_supported(l == L_Q6_K ? DC_Q6_K : l == L_BF16 ? C_BF16 : l, w[i].N, w[i].K)) { std::fprintf(stderr, "[c2] trunk product of several matrices: layout %d, K %d\n", l, w[i].K); std::abort(); }
        need_address(l, w[i].raw);
        old = old && old_many(l);
        raw_q6 = raw_q6 || l == DC_Q6_K;
        g.p[i] = Part{w[i].raw, y[i], ld[i], w[i].N, l};
    }
    if (!old && (w[0].K != MIX_K || raw_q6)) {  // not in the models so far: one after the other
        for (int i = 0; i < n; ++i) {
            YArgs o;
            o.y = y[i];
            o.ld = ld[i];
            lin(w[i], x, M, o, st);
        }
        return;
    }
    XArgs a = xargs(x, w[0].K);
    const bool r = x.rounded.q != nullptr;
    if (!old) { mixed(a, g, r, M, st); return; }
    switch (M) {
        case 1: many_nc<1>(a, g, r, st); break;
        case 2: many_nc<2>(a, g, r, st); break;
        case 3: many_nc<3>(a, g, r, st); break;
        case 4: many_nc<4>(a, g, r, st); break;
        case 5: many_nc<5>(a, g, r, st); break;
        case 6: many_nc<6>(a, g, r, st); break;
        case 7: many_nc<7>(a, g, r, st); break;
        default: many_nc<8>(a, g, r, st); break;
    }
}
void launch_gdp_inputs(const Mat w[6], const __nv_bfloat16* x, int M, __nv_bfloat16* dst, cudaStream_t st) {
    int total = 0, ld[6];
    __nv_bfloat16* y[6];
    for (int i = 0; i < 6; ++i) { y[i] = dst + total; total += w[i].N; }
    for (int& v : ld) v = total;
    launch_lin_many(w, y, ld, 6, Act(x), M, st);
}
void trunk_scratch(cudaStream_t st) { (void)slot_for(st); need_tables(); }
#endif  // NCX_C2_SWEEP

}  // namespace ncx::c2
