// ncx_gdp_rdna3_seq.cuh - GDP recurrence in FP32, token by token, 8 dv rows per wave.
// Same operations in the same order as k_gdp_scan_strided (the FP32 reference of the engine): the same bits.
// What changes: (1) sums over a wave with permlanex16 + DPP row_xmask instead of 5 ds_bpermute (round trips through LDS);
// (2) a wave holds 8 dv rows instead of 2, so 192 waves (one per SIMD32 on the 7900 XTX) instead of 768, and 8 sums in flight
// hide the VALU latency; (3) K, Q, V of 4 tokens in registers, read ahead; (4) decays and betas of 32 tokens computed at once
// (one token per lane), then read with v_readlane; (5) outputs kept in lane t & 31, rounded and written every 32 tokens.
// No LDS, no barrier, no scratch, no WMMA: valid from gfx103x to gfx12.
#pragma once
#include <utility>

namespace gdpseq {

constexpr int FUSED_STRIDE = 18528, Q_OFF = 0, K_OFF = 3072, V_OFF = 12288, D_OFF = 18432, B_OFF = 18456;

#if defined(__HIP__) || defined(STRATA_USE_HIP)
__device__ __forceinline__ float swap16(float x) {                       // value of lane ^ 16
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(x), 0x76543210, 0xfedcba98, true, true));
}
template <int M> __device__ __forceinline__ float xmask(float x) {       // value of lane ^ M (M < 16), DPP16 row_xmask
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x160 + M, 0xf, 0xf, true));
}
template <int J> __device__ __forceinline__ float part16(float x) {      // value of lane J of the half wave, DPP16 row_share
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x150 + J, 0xf, 0xf, true));
}
__device__ __forceinline__ float from_lane(float x, int l) { return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), l)); }
#else
template <int J> __device__ __forceinline__ float part16(float x) { return __shfl_sync(0xffffffffu, x, (threadIdx.x & 16) | J); }
__device__ __forceinline__ float swap16(float x) { return __shfl_xor_sync(0xffffffffu, x, 16); }
template <int M> __device__ __forceinline__ float xmask(float x) { return __shfl_xor_sync(0xffffffffu, x, M); }
__device__ __forceinline__ float from_lane(float x, int l) { return __shfl_sync(0xffffffffu, x, l); }
#endif

// Sum over the wave of N values at a time, in the order 16, 8, 4, 2, 1 of wsum32() of the engine (so the same bits).
// gfx11: `asm volatile` keeps the breadth-first order (the N values advance together, which hides the 5-cycle latency);
// with the builtins LLVM takes one row after the other and the wave stalls.
template <int N> __device__ __forceinline__ void wsum(float (&p)[N]) {
#if defined(__GFX11__) && !defined(GDPSEQ_NO_ASM)
    float q[N];
    #pragma unroll
    for (int r = 0; r < N; ++r) asm volatile("v_permlanex16_b32 %0, %1, %2, 0xfedcba98 op_sel:[1,1]" : "=v"(q[r]) : "v"(p[r]), "s"(0x76543210));
    #pragma unroll
    for (int r = 0; r < N; ++r) asm volatile("v_add_f32_e32 %0, %0, %1" : "+v"(p[r]) : "v"(q[r]));
#define GDPSEQ_STEP(M)                                                                                                                     _Pragma("unroll") for (int r = 0; r < N; ++r)                                                                                              asm volatile("v_add_f32_dpp %0, %0, %0 row_xmask:" #M " row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(p[r]));
    GDPSEQ_STEP(8) GDPSEQ_STEP(4) GDPSEQ_STEP(2) GDPSEQ_STEP(1)
#undef GDPSEQ_STEP
#else
    #pragma unroll
    for (int r = 0; r < N; ++r) p[r] += swap16(p[r]);
    #pragma unroll
    for (int r = 0; r < N; ++r) p[r] += xmask<8>(p[r]);
    #pragma unroll
    for (int r = 0; r < N; ++r) p[r] += xmask<4>(p[r]);
    #pragma unroll
    for (int r = 0; r < N; ++r) p[r] += xmask<2>(p[r]);
    #pragma unroll
    for (int r = 0; r < N; ++r) p[r] += xmask<1>(p[r]);
#endif
}
__device__ __forceinline__ float bf(const __nv_bfloat16& x) { return __bfloat162float(x); }
__device__ __forceinline__ float4 bfx4(uint2 u) {
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softp(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// Scheduling fences: the compiler does not mix the steps, the 8 rows advance together.
#if defined(__GFX11__) && !defined(GDPSEQ_NO_ASM)
#define GDPSEQ_FENCE() __builtin_amdgcn_sched_barrier(0)
#else
#define GDPSEQ_FENCE() ((void)0)
#endif

// 4 tokens. kq: K0, K1, K2, Q, 4 dk per lane. v: the 96 V values of the wave (4 tokens x 3 x 8 rows) spread over each half
// wave: lane l (0..15) holds, for token 2*jj + (l >> 3), row dv0 + (l & 7); read later with DPP row_share.
struct Block { uint2 kq[4][4]; __nv_bfloat16 v[2][3]; };
struct Raw { __nv_bfloat16 d, b[3]; };                     // raw inputs of g and beta: one token per lane

__device__ __forceinline__ void read_block(Block& o, const __nv_bfloat16* __restrict__ fused, int t, int T, int h, int dv0, int lane) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_bfloat16* row = fused + (size_t)min(t + j, T - 1) * FUSED_STRIDE;
        #pragma unroll
        for (int u = 0; u < 3; ++u) o.kq[j][u] = *reinterpret_cast<const uint2*>(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
        o.kq[j][3] = *reinterpret_cast<const uint2*>(row + Q_OFF + h * 128 + lane * 4);
    }
    #pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        const __nv_bfloat16* row = fused + (size_t)min(t + 2 * jj + ((lane >> 3) & 1), T - 1) * FUSED_STRIDE + V_OFF + h * 192 + dv0 + (lane & 7);
        #pragma unroll
        for (int u = 0; u < 3; ++u) o.v[jj][u] = row[u * 64];
    }
}
__device__ __forceinline__ void read_raw(Raw& o, const __nv_bfloat16* __restrict__ fused, int t, int T, int h) {
    const __nv_bfloat16* row = fused + (size_t)min(t, T - 1) * FUSED_STRIDE;
    o.d = row[D_OFF + h]; o.b[0] = row[B_OFF + h * 3]; o.b[1] = row[B_OFF + h * 3 + 1]; o.b[2] = row[B_OFF + h * 3 + 2];
}
// a . b with the FMA order written out. Left to the compiler, x*x + y*y + z*z + w*w is summed in another order from one version, or one line, to the next:
// a last bit of difference between this kernel and k_gdp_scan_strided, that `hiptest` reports.
__device__ __forceinline__ float dot4(const float4& a, const float4& b) { return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.x, b.x, a.y * b.y))); }
// p[r] = S[r] . k in the order of dot4(), then the sum over the wave.
__device__ __forceinline__ void dot8(float (&p)[8], const float4 (&S)[8], const float4 k) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) p[r] = S[r].y * k.y;
    GDPSEQ_FENCE();
    #pragma unroll
    for (int r = 0; r < 8; ++r) p[r] = fmaf(S[r].x, k.x, p[r]);
    GDPSEQ_FENCE();
    #pragma unroll
    for (int r = 0; r < 8; ++r) p[r] = fmaf(S[r].z, k.z, p[r]);
    GDPSEQ_FENCE();
    #pragma unroll
    for (int r = 0; r < 8; ++r) p[r] = fmaf(S[r].w, k.w, p[r]);
    GDPSEQ_FENCE();
    wsum(p);
    GDPSEQ_FENCE();
}
// p[r] = v(row r) - p[r], v being in lane J0 + r of the half wave: one DPP instruction per row
template <int J> __device__ __forceinline__ void v_minus1(float& p, float v) {
#if defined(__GFX11__) && !defined(GDPSEQ_NO_ASM)
    asm volatile("v_sub_f32_dpp %0, %1, %0 row_share:%2 row_mask:0xf bank_mask:0xf" : "+v"(p) : "v"(v), "n"(J));
#else
    p = part16<J>(v) - p;
#endif
}
template <int J0, int... R> __device__ __forceinline__ void v_minus(float (&p)[8], float v, std::integer_sequence<int, R...>) { (v_minus1<J0 + R>(p[R], v), ...); }
// Token j (0..3) of the block: S *= g; three reflections; read with q. o[r] = output of row dv0 + r (the same value in the 32 lanes).
template <int J>
__device__ __forceinline__ void one_token(float4 (&S)[8], const float4 (&k)[4], const float (&v)[3], float g, const float (&beta)[3], float (&o)[8]) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) { S[r].x *= g; S[r].y *= g; S[r].z *= g; S[r].w *= g; }
    GDPSEQ_FENCE();
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        float p[8];
        dot8(p, S, k[u]);
        v_minus<(J & 1) * 8>(p, v[u], std::make_integer_sequence<int, 8>{});
        GDPSEQ_FENCE();
        #pragma unroll
        for (int r = 0; r < 8; ++r) p[r] *= beta[u];
        GDPSEQ_FENCE();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S[r].x = fmaf(p[r], k[u].x, S[r].x); S[r].y = fmaf(p[r], k[u].y, S[r].y);
            S[r].z = fmaf(p[r], k[u].z, S[r].z); S[r].w = fmaf(p[r], k[u].w, S[r].w);
        }
        GDPSEQ_FENCE();
    }
    dot8(o, S, k[3]);
}
template <int J>
__device__ __forceinline__ void token_j(float4 (&S)[8], const float4 (&k)[4][4], const float (&v)[2][3], float g32, const float (&b32)[3], float (&O)[8], int s, int lane) {
    const float beta[3] = {from_lane(b32[0], s + J), from_lane(b32[1], s + J), from_lane(b32[2], s + J)};
    float o[8];
    one_token<J>(S, k[J], v[J >> 1], from_lane(g32, s + J), beta, o);
    const bool mine = lane == s + J;
    #pragma unroll
    for (int r = 0; r < 8; ++r) O[r] = mine ? o[r] : O[r];
}

// Grid: dim3(H, 8) groups of 32 lanes (24 x 8 = 192 waves). No LDS, no barrier.
__global__ void __launch_bounds__(32) k_gdp_r3_seq(
    const __nv_bfloat16* __restrict__ fused, const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out, int T, int H, float decay_lower_bound) {
    const int h = blockIdx.x, dv0 = blockIdx.y * 8, lane = threadIdx.x;
    float4* st = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128) + (size_t)dv0 * 32 + lane;
    float4 S[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) S[r] = st[(size_t)r * 32];
    const float neg_exp_a = -expf(A_log[h]), bias_h = dt_bias[h], q_scale = rsqrtf(128.0f);

    Block next; Raw br;
    read_block(next, fused, 0, T, h, dv0, lane);
    read_raw(br, fused, lane, T, h);
    float g32 = 1.f, b32[3] = {0.f, 0.f, 0.f}, O[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int t = 0; t < T; t += 4) {
        const int s = t & 31;
        if (s == 0) {                                       // g and beta of tokens t .. t+31, one per lane; past T: g = 1, beta = 0 (state unchanged)
            const bool in_range = t + lane < T;
            const float d_in = bf(br.d) + bias_h;
            g32 = in_range ? expf(fmaxf(neg_exp_a * softp(d_in), decay_lower_bound)) : 1.0f;
            #pragma unroll
            for (int u = 0; u < 3; ++u) b32[u] = in_range ? sigm(bf(br.b[u])) : 0.0f;
            read_raw(br, fused, t + 32 + lane, T, h);
        }
        // K and Q of the 4 tokens in FP32, 16 norms at once; then the next 4 tokens are read ahead
        float4 k[4][4]; float n[16], v[2][3];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                k[j][u] = bfx4(next.kq[j][u]);
                n[j * 4 + u] = dot4(k[j][u], k[j][u]);
            }
        }
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj)
            #pragma unroll
            for (int u = 0; u < 3; ++u) v[jj][u] = bf(next.v[jj][u]);
        read_block(next, fused, t + 4, T, h, dv0, lane);
        GDPSEQ_FENCE();
        wsum(n);
        GDPSEQ_FENCE();
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float inv = rsqrtf(n[j * 4 + u] + 1e-6f);
                if (u == 3) inv *= q_scale;
                k[j][u].x *= inv; k[j][u].y *= inv; k[j][u].z *= inv; k[j][u].w *= inv;
            }
        GDPSEQ_FENCE();
        token_j<0>(S, k, v, g32, b32, O, s, lane);
        if (t + 1 < T) token_j<1>(S, k, v, g32, b32, O, s, lane);  // the last block may be incomplete
        if (t + 2 < T) token_j<2>(S, k, v, g32, b32, O, s, lane);
        if (t + 3 < T) token_j<3>(S, k, v, g32, b32, O, s, lane);
        if (s == 28 || t + 4 >= T) {                        // 32 tokens ready: lane l writes the 8 outputs of token (t - s) + l
            const int tl = t - s + lane;
            if (tl < T) {
                uint4 w; unsigned* wp = reinterpret_cast<unsigned*>(&w);
                #pragma unroll
                for (int p = 0; p < 4; ++p)
                    wp[p] = (unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(O[2 * p])) | ((unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(O[2 * p + 1])) << 16);
                *reinterpret_cast<uint4*>(out + ((size_t)tl * H + h) * 64 + dv0) = w;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) st[(size_t)r * 32] = S[r];
}

}  // namespace gdpseq
